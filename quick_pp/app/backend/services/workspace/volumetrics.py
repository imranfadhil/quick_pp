"""Workspace compute submodule: volumetrics."""

import logging
import math
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
)

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    HTTPException,
)

from quick_pp.app.backend.services.database import _sanitize_for_json
from quick_pp.app.backend.services.provenance import record_project_calc_provenance
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.database import objects as db_objects
from quick_pp.ressum import (
    calc_reservoir_summary,
    flag_interval,
    select_tvd_for_thickness,
)
from quick_pp.uncertainty import sample_lhs_parameters

from ._common import (
    WorkspaceMultiWellCutoffsSensitivityRequest,
    _load_multi_well_dfs,
    _load_project_module_params,
    _resolve_basis_cutoffs,
    _resolve_project_basis_contract,
)
from ._schemas import WorkspaceMultiWellVolumetricsRequest

router = APIRouter()
logger = logging.getLogger(__name__)


def _calc_dist_summary(
    arr: np.ndarray,
    param: str,
    label: str,
    unit: str,
    dist_type: str = "Truncated Normal",
) -> Dict[str, Any]:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {}
    p90 = float(np.percentile(arr, 10.0))
    p50 = float(np.percentile(arr, 50.0))
    p10 = float(np.percentile(arr, 90.0))
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    counts, bin_edges = np.histogram(arr, bins=20)
    hist = [
        {
            "bin_start": round(float(bin_edges[i]), 4),
            "bin_end": round(float(bin_edges[i + 1]), 4),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]
    return {
        "param": param,
        "label": label,
        "unit": unit,
        "dist_type": dist_type,
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "min": round(min_val, 4),
        "max": round(max_val, 4),
        "p90": round(p90, 4),
        "p50": round(p50, 4),
        "p10": round(p10, 4),
        "histogram": hist,
    }


@router.post(
    "/multi_well_volumetrics/cutoffs_sensitivity",
    summary="Run empirical cutoffs sensitivity analysis (Vsh, Phi, Sw vs HCPV & Net Pay) across project wells",
)
def workspace_multi_well_cutoffs_sensitivity(
    project_id: int, req: WorkspaceMultiWellCutoffsSensitivityRequest
) -> Dict[str, Any]:
    """Perform cutoffs sensitivity analysis across multi-well evaluated logs using PRMS HCPV recovery percentiles."""
    try:
        well_dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
            fault_blocks=getattr(req, "fault_blocks", None),
            pressure_systems=getattr(req, "pressure_systems", None),
        )
        if not well_dfs:
            raise ValueError("No wells found or selected in project.")

        merged_df = pd.concat(well_dfs, ignore_index=True)
        from quick_pp.ressum import cutoffs_analysis

        active_sens_contract = _resolve_project_basis_contract(
            project_id, req.sat_basis
        )
        phi_name, sw_name = active_sens_contract.phi_col, active_sens_contract.sw_col
        sens = cutoffs_analysis(
            merged_df,
            percentile=req.percentile,
            plot=False,
            return_dict=True,
            porosity_col=phi_name,
            saturation_col=sw_name,
        )
        sens["sat_basis"] = active_sens_contract.basis
        sens["porosity_curve"] = phi_name
        sens["saturation_curve"] = sw_name
        return _sanitize_for_json(sens)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Failed cutoffs sensitivity analysis: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Cutoffs sensitivity analysis failed: {e}"
        ) from e


@router.post(
    "/multi_well_volumetrics",
    summary="Run multi-well volumetric assessment and Latin Hypercube Monte Carlo uncertainty across project wells",
)
@router.post(
    "/volumetrics",
    summary="Run multi-well volumetric assessment (alias)",
)
def workspace_multi_well_volumetrics(
    project_id: int, req: WorkspaceMultiWellVolumetricsRequest
) -> Dict[str, Any]:
    """Calculate multi-well reservoir summary aggregation, fluid contact partitioning, and Latin Hypercube probabilistic STOIIP/GIIP volumes."""
    try:
        well_dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
            fault_blocks=getattr(req, "fault_blocks", None),
            pressure_systems=getattr(req, "pressure_systems", None),
        )
        if not well_dfs:
            raise ValueError(
                "No wells with valid data found for volumetric evaluation."
            )

        active_vol_contract = _resolve_project_basis_contract(project_id, req.sat_basis)
        active_vol_basis = active_vol_contract.basis
        vol_cut_offs = req.cut_offs or {
            "VSHALE": 0.4,
            active_vol_contract.phi_col: 0.05,
            active_vol_contract.sw_col: 0.8,
        }
        cutoffs_dict, basis_phi_name, basis_sw_name = _resolve_basis_cutoffs(
            vol_cut_offs, active_vol_basis
        )
        vsh_cut = cutoffs_dict["VSHALE"]
        phi_cut = cutoffs_dict["PHIT"]
        sw_cut = cutoffs_dict["SWT"]

        # 0. Load SHF parameters, module_params, and well fluid contacts to inherit Step 5 SHF & FPT contacts
        anc_data: Dict[str, Any] = {}
        shf_mp_params: Dict[str, Any] = {}
        shf_mp_fits: Dict[str, Any] = {}
        well_contacts_map: Dict[str, Dict[str, float]] = {}
        try:
            with get_db() as session:
                proj_inst = db_objects.Project.load(session, project_id=project_id)
                anc_data = (
                    proj_inst.get_project_ancillary_data()
                    if hasattr(proj_inst, "get_project_ancillary_data")
                    else {}
                )
                if not isinstance(anc_data, dict):
                    anc_data = {}

                # Query database fluid contacts across project wells
                try:
                    all_wns = proj_inst.get_well_names()
                    for wn_item in all_wns:
                        try:
                            w_obj = proj_inst.get_well(wn_item)
                            fc_df = w_obj.get_fluid_contacts()
                            if isinstance(fc_df, pd.DataFrame) and not fc_df.empty:
                                for _, fc_row in fc_df.iterrows():
                                    c_t = (
                                        str(
                                            fc_row.get("contact_type")
                                            or fc_row.get("name")
                                            or ""
                                        )
                                        .strip()
                                        .upper()
                                    )
                                    c_d = fc_row.get("depth")
                                    c_z = str(fc_row.get("zone") or "").strip()
                                    if c_t and c_d is not None and pd.notna(c_d):
                                        well_contacts_map.setdefault(wn_item, {})[
                                            c_t
                                        ] = float(c_d)
                                        if c_z:
                                            well_contacts_map.setdefault(c_z, {})[
                                                c_t
                                            ] = float(c_d)
                        except Exception:
                            continue
                except Exception:
                    pass
        except Exception:
            pass

        # Load saved project module_params (where Step 5 SHF saves fwl, fwlByZone, fluidSystem, fits)
        try:
            mp_all, _ = _load_project_module_params(project_id)
            shf_mp_dict = mp_all.get("shf") if isinstance(mp_all, dict) else {}
            if isinstance(shf_mp_dict, dict) and shf_mp_dict:
                # Look for matching zone entry or 'ALL' or first available entry
                entry_candidates = []
                if req.zones:
                    for zk in req.zones:
                        entry_candidates.append(zk)
                        entry_candidates.append(f"zone:{zk}")
                entry_candidates.extend(["all", "ALL", "default"])
                chosen_entry = None
                for cand in entry_candidates:
                    if cand in shf_mp_dict:
                        chosen_entry = shf_mp_dict[cand]
                        break
                if not chosen_entry and shf_mp_dict:
                    chosen_entry = next(iter(shf_mp_dict.values()))
                if isinstance(chosen_entry, dict):
                    ep = chosen_entry.get("params") or {}
                    if isinstance(ep, dict):
                        shf_mp_params = ep.get("shfParams") or {}
                        shf_mp_fits = ep.get("fits") or chosen_entry.get("fits") or {}
        except Exception:
            pass

        # Combine SHF parameters prioritizing request payload, then saved module_params, then ancillary
        req_shf = req.shf_params or {}
        shf_anc = anc_data.get("shf_params") or {}
        shf_module_anc = anc_data.get("shf") or {}

        shf_global_fwl = (
            req_shf.get("fwl")
            if req_shf.get("fwl") is not None
            else (
                shf_mp_params.get("fwl")
                if shf_mp_params.get("fwl") is not None
                else shf_anc.get("fwl")
            )
        )
        if shf_global_fwl is not None:
            shf_global_fwl = float(shf_global_fwl)

        shf_zonal_fwl: Dict[str, float] = {}
        for z_src in (
            shf_anc.get("fwlByZone"),
            shf_mp_params.get("fwlByZone"),
            req_shf.get("fwl_by_zone"),
        ):
            if isinstance(z_src, dict):
                for zk, zv in z_src.items():
                    if zv is not None and pd.notna(zv):
                        try:
                            shf_zonal_fwl[str(zk).strip()] = float(zv)
                        except (ValueError, TypeError):
                            pass

        shf_fluid_system = (
            req_shf.get("fluid_system")
            or shf_mp_params.get("fluidSystem")
            or shf_anc.get("fluid_system")
            or (
                "gas"
                if req.reservoir_type == "gas_only"
                else ("oil" if req.reservoir_type == "oil_only" else "auto")
            )
        )

        shf_fits_anc = (
            req_shf.get("fits")
            or shf_mp_fits
            or shf_anc.get("fits")
            or (shf_module_anc.get("fits") if isinstance(shf_module_anc, dict) else {})
            or {}
        )
        shf_a_default = 0.35
        shf_b_default = -0.45
        shf_swirr_default = 0.12
        shf_ift_default = float(
            req_shf.get("ift") or shf_mp_params.get("ift") or shf_anc.get("ift", 30.0)
        )
        shf_theta_default = float(
            req_shf.get("theta")
            or shf_mp_params.get("theta")
            or shf_anc.get("theta", 30.0)
        )
        shf_gw_default = float(
            req_shf.get("gw") or shf_mp_params.get("gw") or shf_anc.get("gw", 1.05)
        )
        shf_ghc_default = float(
            req_shf.get("ghc")
            or shf_mp_params.get("ghc")
            or shf_anc.get("ghc", 0.80 if req.compute_oil else 0.20)
        )

        if isinstance(shf_fits_anc, dict) and shf_fits_anc:
            first_fit = next(iter(shf_fits_anc.values()), {})
            if isinstance(first_fit, dict):
                shf_a_default = float(first_fit.get("a", shf_a_default))
                shf_b_default = float(first_fit.get("b", shf_b_default))
        if req_shf.get("a") is not None:
            shf_a_default = float(req_shf["a"])
        if req_shf.get("b") is not None:
            shf_b_default = float(req_shf["b"])
        if req_shf.get("swirr") is not None:
            shf_swirr_default = float(req_shf["swirr"])
        elif shf_anc.get("swirr") is not None:
            shf_swirr_default = float(shf_anc["swirr"])
        elif shf_anc.get("swirr_params", {}).get("mean_swirr") is not None:
            shf_swirr_default = float(shf_anc["swirr_params"]["mean_swirr"])

        # Inherited database fluid contacts
        contacts_anc_raw = anc_data.get("fluid_contacts")
        inherited_contacts: Dict[str, float] = {}
        if isinstance(contacts_anc_raw, list):
            for c in contacts_anc_raw:
                if isinstance(c, dict):
                    c_name = str(c.get("name") or c.get("type") or "").strip().upper()
                    c_tvd = c.get("tvd") if c.get("tvd") is not None else c.get("depth")
                    if c_name and c_tvd is not None and pd.notna(c_tvd):
                        inherited_contacts[c_name] = float(c_tvd)
        elif isinstance(contacts_anc_raw, pd.DataFrame) and not contacts_anc_raw.empty:
            for _, c_row in contacts_anc_raw.iterrows():
                c_name = (
                    str(c_row.get("name") or c_row.get("type") or "").strip().upper()
                )
                c_tvd = c_row.get("tvd", c_row.get("depth"))
                if c_name and c_tvd is not None and pd.notna(c_tvd):
                    inherited_contacts[c_name] = float(c_tvd)

        # Merge well-level database contacts into inherited_contacts if not present
        for _, w_c_dict in well_contacts_map.items():
            for c_k, c_v in w_c_dict.items():
                if c_k not in inherited_contacts:
                    inherited_contacts[c_k] = c_v

        def _align_contact_depth(
            c_val: Optional[float], ref_arr: np.ndarray
        ) -> Optional[float]:
            """Ensure contact TVDSS sign matches the depth array sign (subsea negative vs absolute positive)."""
            if c_val is None or len(ref_arr) == 0:
                return c_val
            med = float(np.median(ref_arr))
            if med > 0 and c_val < 0:
                return abs(c_val)
            elif med < 0 and c_val > 0:
                return -abs(c_val)
            return c_val

        def _get_zone_contacts(z_n: str) -> Dict[str, Optional[float]]:
            z_override = req.contacts_by_zone.get(z_n) or {}
            if req.contact_source == "custom":
                owc_val = (
                    z_override.get("owc")
                    if z_override.get("owc") is not None
                    else req.owc
                )
                goc_val = (
                    z_override.get("goc")
                    if z_override.get("goc") is not None
                    else req.goc
                )
                gwc_val = (
                    z_override.get("gwc")
                    if z_override.get("gwc") is not None
                    else req.gwc
                )
                return {"owc": owc_val, "goc": goc_val, "gwc": gwc_val}

            # INHERIT (Step 5 SHF & FPT) MODE:
            # 1. Check zone-specific override if explicitly provided
            owc_val = z_override.get("owc")
            goc_val = z_override.get("goc")
            gwc_val = z_override.get("gwc")

            # 2. Check zonal FWL from Step 5 SHF
            z_fwl = shf_zonal_fwl.get(z_n)
            if z_fwl is None:
                z_fwl = shf_global_fwl

            # Check database contacts for this zone
            z_db = well_contacts_map.get(z_n, {})
            if z_fwl is None:
                z_fwl = z_db.get("FWL") or inherited_contacts.get("FWL")

            if goc_val is None:
                goc_val = z_db.get("GOC") or inherited_contacts.get("GOC")

            is_gas = (
                req.reservoir_type == "gas_only"
                or shf_fluid_system in ("gas", "gas_water")
                or (req.compute_gas and not req.compute_oil)
            )
            is_oil = (
                req.reservoir_type == "oil_only"
                or shf_fluid_system in ("oil", "oil_water")
                or (req.compute_oil and not req.compute_gas)
            )

            if is_gas:
                if gwc_val is None:
                    gwc_val = (
                        z_fwl
                        or z_db.get("GWC")
                        or inherited_contacts.get("GWC")
                        or z_db.get("OWC")
                        or inherited_contacts.get("OWC")
                    )
            elif is_oil:
                if owc_val is None:
                    owc_val = z_fwl or z_db.get("OWC") or inherited_contacts.get("OWC")
            else:
                # Dual / Auto regime:
                if goc_val is not None:
                    if owc_val is None:
                        owc_val = (
                            z_fwl or z_db.get("OWC") or inherited_contacts.get("OWC")
                        )
                else:
                    if owc_val is None and gwc_val is None:
                        if z_fwl is not None:
                            if req.compute_gas and not req.compute_oil:
                                gwc_val = z_fwl
                            else:
                                owc_val = z_fwl
                        elif "OWC" in inherited_contacts:
                            owc_val = inherited_contacts["OWC"]
                        elif "GWC" in inherited_contacts:
                            gwc_val = inherited_contacts["GWC"]

            return {"owc": owc_val, "goc": goc_val, "gwc": gwc_val}

        # 1. Compute per-well reservoir summary
        def _find_curve(candidates: tuple, df: pd.DataFrame) -> Optional[str]:
            for cand in candidates:
                for c in df.columns:
                    if c.strip().upper() == cand.upper():
                        if pd.to_numeric(df[c], errors="coerce").notna().any():
                            return c
            return None

        well_records: List[Dict[str, Any]] = []
        skipped_wells_basis: List[Dict[str, str]] = []
        md_fallback_wells: List[str] = []
        for wdf in well_dfs:
            wn = str(wdf["WELL_NAME"].iloc[0])

            # Robust depth column detection
            depth_col = next(
                (
                    c
                    for c in ("DEPTH", "DEPT", "MD")
                    if c in wdf.columns
                    and pd.to_numeric(wdf[c], errors="coerce").notna().any()
                ),
                "DEPTH",
            )
            depth = (
                pd.to_numeric(wdf[depth_col], errors="coerce")
                if depth_col in wdf.columns
                else pd.Series([], dtype=float)
            )

            # Robust TVDSS & TVD column detection (case-insensitive)
            tvdss_col = _find_curve(
                ("TVDSS", "DEPT_TVDSS", "DEPTH_TVDSS", "TVD_SS", "TVD_SUBSEA"),
                wdf,
            )
            tvd_col = _find_curve(
                ("TVD", "DEPT_TVD", "DEPTH_TVD"),
                wdf,
            )
            tvd = (
                pd.to_numeric(wdf[tvdss_col], errors="coerce")
                if tvdss_col is not None
                else (
                    pd.to_numeric(wdf[tvd_col], errors="coerce")
                    if tvd_col is not None
                    else depth
                )
            )

            # Prefer TVD over TVDSS for True Vertical Thickness (TVT) integration,
            # selecting whichever valid vertical-depth curve has higher sample coverage
            # so a sparse TVD curve never shadows a complete TVDSS curve.
            tvd_for_tvt, w_thickness_basis = select_tvd_for_thickness(
                [
                    (tvt_cand, wdf[tvt_cand])
                    for tvt_cand in (tvd_col, tvdss_col)
                    if tvt_cand is not None
                ]
            )
            if w_thickness_basis == "MD":
                md_fallback_wells.append(wn)
            # Robust Vclay / Vshale curve detection (picks up saved interpreted curve from Lithology step)
            vclay_candidates = (
                "VCLAY",
                "VSHALE",
                "VCL",
                "VSH",
                "VWCL",
                "VSH_GR",
                "VSHALE_COMP",
                "VCLAY_COMP",
                "VSH_STEIBER",
                "VSH_CLAVIER",
                "VSH_LARIONOV",
                "VSH_LINEAR",
            )
            vclay_col = _find_curve(vclay_candidates, wdf)
            vclay = (
                pd.to_numeric(wdf[vclay_col], errors="coerce")
                if vclay_col is not None
                else pd.Series(0.0, index=wdf.index, dtype=float)
            )

            # Robust Porosity curve detection (picks up saved interpreted curve from Porosity step)
            # Porosity follows the selected basis exactly (PHIE or PHIT); no cross-basis fallback.
            phi_col = _find_curve((basis_phi_name,), wdf)
            phit = (
                pd.to_numeric(wdf[phi_col], errors="coerce")
                if phi_col is not None
                else pd.Series(np.nan, index=wdf.index, dtype=float)
            )

            # Robust Water Saturation curve detection:
            # If saturation_method == "shf", prioritize saved SHF curve from Step 5 SHF!
            # Saturation follows the selected basis exactly (SWE or SWT); no cross-basis fallback.
            if req.saturation_method == "shf":
                sw_candidates = ("SHF", "SW_SHF", basis_sw_name)
            else:
                sw_candidates = (basis_sw_name,)
            sw_col = _find_curve(sw_candidates, wdf)
            swt = (
                pd.to_numeric(wdf[sw_col], errors="coerce")
                if sw_col is not None
                else pd.Series(np.nan, index=wdf.index, dtype=float)
            )

            # Robust Permeability curve detection (honors req.perm_source so PERM_TRANS can be bypassed)
            if getattr(req, "perm_source", "auto") == "perm":
                perm_candidates = (
                    "PERM",
                    "PERM_COMP",
                    "PERM_TIMUR",
                    "PERM_COATES",
                    "KLOGH",
                    "PERMEABILITY",
                    "K",
                    "PERM_TRANS",
                    "CPERM",
                    "CORE_PERM",
                )
            else:
                perm_candidates = (
                    "PERM_TRANS",
                    "PERM",
                    "PERM_COMP",
                    "PERM_TIMUR",
                    "PERM_COATES",
                    "KLOGH",
                    "PERMEABILITY",
                    "K",
                    "CPERM",
                    "CORE_PERM",
                )
            perm_col = _find_curve(perm_candidates, wdf)
            if perm_col is not None:
                perm = pd.to_numeric(wdf[perm_col], errors="coerce")
            else:
                # Fallback: empirical poro-perm estimate so permeability is not zero
                # k = 10^(14 * phit - 1.5) bounded to [0.01, 10000.0]
                perm = (10.0 ** (14.0 * phit.fillna(0.0) - 1.5)).clip(0.01, 10000.0)

            # SHF curve detection for dedicated Sw SHF column
            shf_candidates = (
                "SHF",
                "SW_SHF",
                "SW_J",
                "SW_HEIGHT",
                "SW_LAMBDA",
            )
            shf_col = _find_curve(shf_candidates, wdf)
            shf_series = (
                pd.to_numeric(wdf[shf_col], errors="coerce")
                if shf_col is not None
                else None
            )

            # If SHF curve is not directly in well data, evaluate SHF on the fly if Step 5 params exist
            if shf_series is None and shf_global_fwl is not None:
                try:
                    zc_fwl = (
                        _get_zone_contacts("ALL").get("owc")
                        or _get_zone_contacts("ALL").get("gwc")
                        or shf_global_fwl
                    )
                    if zc_fwl is not None and len(tvd) > 0:
                        ref_fwl = _align_contact_depth(
                            zc_fwl, tvd.to_numpy(dtype=float)
                        )
                        if ref_fwl is not None:
                            h_above_fwl = np.maximum(
                                0.0, ref_fwl - tvd.to_numpy(dtype=float)
                            )
                            shf_p = req.shf_params or shf_mp_params or {}
                            shf_a_val = float(
                                getattr(req, "shf_a", 0.0)
                                or shf_p.get("a", 0.0)
                                or shf_a_default
                            )
                            shf_b_val = float(
                                getattr(req, "shf_b", 0.0)
                                or shf_p.get("b", 0.0)
                                or shf_b_default
                            )
                            if shf_a_val > 0 and shf_b_val > 0:
                                h_safe = np.maximum(h_above_fwl, 0.01)
                                sw_eval = np.where(
                                    h_above_fwl > 0,
                                    np.clip(
                                        (h_safe / shf_a_val)
                                        ** (-1.0 / max(0.01, shf_b_val)),
                                        0.02,
                                        1.0,
                                    ),
                                    1.0,
                                )
                                shf_series = pd.Series(
                                    sw_eval, index=wdf.index, dtype=float
                                )
                except Exception:
                    pass

            zones_col = next(
                (
                    c
                    for c in ("ZONES", "ZONE")
                    if c.upper() in [x.upper() for x in wdf.columns]
                ),
                None,
            )
            zones = (
                wdf[zones_col].fillna("ALL").astype(str)
                if zones_col is not None
                else pd.Series("ALL", index=wdf.index, dtype=str)
            )

            if phit.isna().all() or swt.isna().all():
                skipped_wells_basis.append(
                    {
                        "well": wn,
                        "reason": f"{basis_phi_name} and/or {basis_sw_name} missing for sat_basis='{active_vol_basis}'",
                    }
                )
                continue

            try:
                rs_df = calc_reservoir_summary(
                    depth=depth,
                    vshale=vclay,
                    phit=phit,
                    swt=swt,
                    perm=perm.clip(lower=0.001),
                    zones=zones,
                    cutoffs=cutoffs_dict,
                    tvd=tvd_for_tvt,
                )
                if rs_df.empty:
                    continue

                rock_flag_arr, res_flag_arr, pay_flag_arr = flag_interval(
                    vshale=vclay,
                    phit=phit,
                    swt=swt,
                    cutoffs=cutoffs_dict,
                )
                rock_mask = pd.Series(rock_flag_arr == 1, index=wdf.index, dtype=bool)
                res_mask = pd.Series(res_flag_arr == 1, index=wdf.index, dtype=bool)
                pay_mask = pd.Series(pay_flag_arr == 1, index=wdf.index, dtype=bool)

                dz_ref = tvd_for_tvt if tvd_for_tvt is not None else depth
                depth_diffs = np.abs(np.diff(dz_ref.dropna().to_numpy(dtype=float)))
                depth_diffs = depth_diffs[depth_diffs > 0]
                sample_dz = (
                    float(np.median(depth_diffs)) if len(depth_diffs) > 0 else 0.1524
                )

                for _, row in rs_df.iterrows():
                    z_name = str(row.get("zones", row.get("ZONE", "ALL"))).strip()
                    if not z_name or z_name.lower() in ("nan", "none"):
                        continue
                    if req.zones and z_name not in req.zones:
                        continue

                    # 4 cutoff levels: ALL, ROCK (vshale cutoff), RES (vshale + phit cutoff), PAY (vshale + phit + swt cutoff)
                    raw_flag = str(row.get("flag", "pay")).strip().lower()
                    flag_label = {
                        "all": "ALL",
                        "rock": "ROCK",
                        "reservoir": "RES",
                        "pay": "PAY",
                    }.get(raw_flag, raw_flag.upper())

                    row_thickness_basis = (
                        str(row.get("thickness_basis") or w_thickness_basis)
                        .strip()
                        .upper()
                    )
                    if row_thickness_basis == "MD":
                        md_fallback_wells.append(wn)

                    top_raw = row.get("top")
                    bot_raw = row.get("bottom")
                    gross_raw = row.get("gross")
                    net_raw = row.get("net")
                    ntg_raw = row.get("ntg")

                    top_v = (
                        float(top_raw)
                        if top_raw is not None and pd.notna(top_raw)
                        else 0.0
                    )
                    bot_v = (
                        float(bot_raw)
                        if bot_raw is not None and pd.notna(bot_raw)
                        else 0.0
                    )
                    gross_v = (
                        float(gross_raw)
                        if gross_raw is not None and pd.notna(gross_raw)
                        else 0.0
                    )
                    net_v = (
                        float(net_raw)
                        if net_raw is not None and pd.notna(net_raw)
                        else 0.0
                    )
                    ntg_v = (
                        float(ntg_raw)
                        if ntg_raw is not None and pd.notna(ntg_raw)
                        else 0.0
                    )

                    # Extensive reservoir-engineering properties (zero when net == 0)
                    phi_raw = (
                        row.get("av_phit")
                        if pd.notna(row.get("av_phit")) and row.get("av_phit") > 0
                        else (
                            row.get("av_phit_pay")
                            if flag_label == "PAY"
                            and pd.notna(row.get("av_phit_pay"))
                            and row.get("av_phit_pay") > 0
                            else None
                        )
                    )
                    sw_raw = (
                        row.get("av_swt")
                        if pd.notna(row.get("av_swt"))
                        else (
                            row.get("av_sw_pay")
                            if flag_label == "PAY" and pd.notna(row.get("av_sw_pay"))
                            else None
                        )
                    )
                    perm_raw = (
                        row.get("av_perm_gm")
                        if pd.notna(row.get("av_perm_gm")) and row.get("av_perm_gm") > 0
                        else (
                            row.get("av_perm_geom_pay")
                            if flag_label == "PAY"
                            and pd.notna(row.get("av_perm_geom_pay"))
                            and row.get("av_perm_geom_pay") > 0
                            else (
                                row.get("av_perm_am")
                                if pd.notna(row.get("av_perm_am"))
                                and row.get("av_perm_am") > 0
                                else None
                            )
                        )
                    )

                    # Preserve null intensive averages on zero-net intervals so downstream
                    # aggregations are never biased by artificial 0 porosity / 1 Sw values.
                    if net_v > 0:
                        phi_v: Optional[float] = (
                            float(phi_raw) if phi_raw is not None else None
                        )
                        sw_v: Optional[float] = (
                            float(sw_raw) if sw_raw is not None else None
                        )
                        perm_v: Optional[float] = (
                            float(perm_raw) if perm_raw is not None else None
                        )
                        hcpt_default = (
                            net_v * phi_v * (1.0 - sw_v)
                            if phi_v is not None and sw_v is not None
                            else 0.0
                        )
                        hcpt_raw = row.get("hcpt", hcpt_default)
                        hcpt_v = (
                            float(hcpt_raw)
                            if hcpt_raw is not None and pd.notna(hcpt_raw)
                            else hcpt_default
                        )
                        phi_h_v = net_v * phi_v if phi_v is not None else 0.0
                        kh_v = net_v * perm_v if perm_v is not None else 0.0
                    else:
                        phi_v = None
                        sw_v = None
                        perm_v = None
                        hcpt_v = 0.0
                        phi_h_v = 0.0
                        kh_v = 0.0

                    # Per-flag cutoffs applied (SPE/SPWLA hierarchical flag progression matching flag_interval)
                    row_vsh_cut: Optional[float] = None
                    row_phi_cut: Optional[float] = None
                    row_sw_cut: Optional[float] = None
                    if flag_label == "ALL":
                        cutoffs_applied_str = "None"
                    elif flag_label == "ROCK":
                        row_vsh_cut = round(float(vsh_cut), 4)
                        cutoffs_applied_str = f"VSH <= {row_vsh_cut:.3g}"
                    elif flag_label == "RES":
                        row_vsh_cut = round(float(vsh_cut), 4)
                        row_phi_cut = round(float(phi_cut), 4)
                        cutoffs_applied_str = (
                            f"VSH <= {row_vsh_cut:.3g}, "
                            f"{basis_phi_name} >= {row_phi_cut:.3g}"
                        )
                    elif flag_label == "PAY":
                        row_vsh_cut = round(float(vsh_cut), 4)
                        row_phi_cut = round(float(phi_cut), 4)
                        row_sw_cut = round(float(sw_cut), 4)
                        cutoffs_applied_str = (
                            f"VSH <= {row_vsh_cut:.3g}, "
                            f"{basis_phi_name} >= {row_phi_cut:.3g}, "
                            f"{basis_sw_name} <= {row_sw_cut:.3g}"
                        )
                    else:
                        cutoffs_applied_str = "None"

                    # Average SHF water saturation for this flag interval (if available)
                    sw_shf_v = None
                    if shf_series is not None and net_v > 0:
                        flag_samples_mask = zones == z_name
                        if flag_label == "ROCK":
                            flag_samples_mask = flag_samples_mask & rock_mask
                        elif flag_label == "RES":
                            flag_samples_mask = flag_samples_mask & res_mask
                        elif flag_label == "PAY":
                            flag_samples_mask = flag_samples_mask & pay_mask

                        z_shf = shf_series[flag_samples_mask].to_numpy(dtype=float)
                        z_phi = phit[flag_samples_mask].to_numpy(dtype=float)
                        valid_shf = (
                            np.isfinite(z_shf) & np.isfinite(z_phi) & (z_shf > 0)
                        )
                        if np.any(valid_shf):
                            pv = np.maximum(0.0, z_phi[valid_shf])
                            pv_sum = float(np.sum(pv))
                            if pv_sum > 0:
                                sw_shf_v = float(np.sum(pv * z_shf[valid_shf]) / pv_sum)
                            else:
                                sw_shf_v = float(np.mean(z_shf[valid_shf]))
                            sw_shf_v = round(min(1.0, max(0.0, sw_shf_v)), 4)

                    # Fluid contact partitioning applies to PAY interval
                    oil_pay_m = 0.0
                    gas_pay_m = 0.0

                    if flag_label == "PAY" and net_v > 0:
                        zc = _get_zone_contacts(z_name)
                        owc_d = zc.get("owc")
                        goc_d = zc.get("goc")
                        gwc_d = zc.get("gwc")

                        z_mask = (zones == z_name) & pay_mask
                        z_tvd = (
                            tvd[z_mask].to_numpy(dtype=float)
                            if z_mask.any()
                            else np.array([])
                        )

                        ref_goc = _align_contact_depth(goc_d, z_tvd)
                        ref_owc = _align_contact_depth(owc_d, z_tvd)
                        ref_gwc = _align_contact_depth(gwc_d, z_tvd)

                        oil_count = 0
                        gas_count = 0
                        if len(z_tvd) > 0:
                            for d_val in z_tvd:
                                if ref_goc is not None and d_val <= ref_goc:
                                    gas_count += 1
                                elif (
                                    ref_goc is not None
                                    and ref_owc is not None
                                    and ref_goc < d_val <= ref_owc
                                ):
                                    oil_count += 1
                                elif ref_goc is None and ref_owc is not None:
                                    if d_val <= ref_owc:
                                        oil_count += 1
                                elif ref_goc is None and ref_gwc is not None:
                                    if d_val <= ref_gwc:
                                        gas_count += 1
                                else:
                                    if req.reservoir_type == "gas_only":
                                        gas_count += 1
                                    elif req.reservoir_type == "oil_only":
                                        oil_count += 1
                                    else:
                                        if req.compute_gas and not req.compute_oil:
                                            gas_count += 1
                                        else:
                                            oil_count += 1

                        oil_pay_m = round(oil_count * sample_dz, 2)
                        gas_pay_m = round(gas_count * sample_dz, 2)

                        tot_pay_calc = oil_pay_m + gas_pay_m
                        if tot_pay_calc > 0 and abs(tot_pay_calc - net_v) > 0.05:
                            oil_pay_m = round(oil_pay_m * (net_v / tot_pay_calc), 2)
                            gas_pay_m = round(net_v - oil_pay_m, 2)

                        if oil_pay_m == 0 and gas_pay_m == 0:
                            if req.reservoir_type == "gas_only":
                                gas_pay_m = net_v
                            elif req.reservoir_type == "oil_only":
                                oil_pay_m = net_v
                            else:
                                oil_pay_m = net_v if req.compute_oil else 0.0
                                gas_pay_m = (
                                    net_v
                                    if (req.compute_gas and not req.compute_oil)
                                    else 0.0
                                )

                    z_row_mask = zones == z_name
                    z_fb_val = None
                    if "FAULT_BLOCK" in wdf.columns and z_row_mask.any():
                        fb_vals = (
                            wdf.loc[z_row_mask, "FAULT_BLOCK"]
                            .dropna()
                            .astype(str)
                            .str.strip()
                        )
                        fb_vals = fb_vals[fb_vals != ""]
                        if not fb_vals.empty:
                            z_fb_val = str(fb_vals.iloc[0])
                    z_ps_val = None
                    if "PRESSURE_SYSTEM" in wdf.columns and z_row_mask.any():
                        ps_vals = (
                            wdf.loc[z_row_mask, "PRESSURE_SYSTEM"]
                            .dropna()
                            .astype(str)
                            .str.strip()
                        )
                        ps_vals = ps_vals[ps_vals != ""]
                        if not ps_vals.empty:
                            z_ps_val = str(ps_vals.iloc[0])

                    well_records.append(
                        {
                            "well_name": wn,
                            "zone": z_name,
                            "fault_block": z_fb_val,
                            "pressure_system": z_ps_val,
                            "flag": flag_label,
                            "cutoffs_applied": cutoffs_applied_str,
                            "vsh_cut": row_vsh_cut,
                            "phi_cut": row_phi_cut,
                            "sw_cut": row_sw_cut,
                            "sat_basis": active_vol_basis,
                            "phi_basis_col": basis_phi_name,
                            "sw_basis_col": basis_sw_name,
                            "depth_basis": row_thickness_basis,
                            "thickness_basis": row_thickness_basis,
                            "md_fallback": row_thickness_basis == "MD",
                            "top": round(top_v, 2),
                            "bottom": round(bot_v, 2),
                            "gross": round(gross_v, 2),
                            "net": round(net_v, 2),
                            "ntg": round(ntg_v, 4),
                            "net_oil_pay": oil_pay_m,
                            "net_gas_pay": gas_pay_m,
                            "phit": round(phi_v, 4) if phi_v is not None else None,
                            "sw": round(sw_v, 4) if sw_v is not None else None,
                            "sw_shf": sw_shf_v,
                            "perm_geom": round(perm_v, 2)
                            if perm_v is not None
                            else None,
                            "phi_h": round(phi_h_v, 2),
                            "kh": round(kh_v, 2),
                            "hcpt": round(hcpt_v, 2),
                            # Backward compatibility aliases
                            "net_res": round(net_v, 2),
                            "ntg_res": round(ntg_v, 4),
                            "net_pay": round(net_v, 2),
                            "ntg_pay": round(ntg_v, 4),
                            "phie": round(phi_v, 4) if phi_v is not None else None,
                            "curves_used": {
                                "vsh": vclay_col or "None",
                                "phi": phi_col or "None",
                                "sw": sw_col or "None",
                                "perm": perm_col
                                or ("Estimated (phi)" if perm_col is None else "None"),
                                "shf": shf_col
                                or (
                                    "Computed (Step 5)"
                                    if shf_series is not None
                                    else "None"
                                ),
                            },
                        }
                    )
            except Exception:
                continue

        if not well_records:
            raise ValueError(
                "No valid reservoir summary zones computed across selected wells."
            )

        # Deterministic stratigraphic & hierarchical flag ordering: ALL -> ROCK -> RES -> PAY
        _flag_order = {"ALL": 0, "ROCK": 1, "RES": 2, "PAY": 3}
        well_records.sort(
            key=lambda r: (
                str(r.get("well_name", "")),
                float(r.get("top", 0.0)) if r.get("top") is not None else 0.0,
                str(r.get("zone", "")),
                _flag_order.get(str(r.get("flag", "")).upper(), 99),
            )
        )

        # Group by zone
        zone_groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in well_records:
            z = r["zone"]
            zone_groups.setdefault(z, []).append(r)

        n_samples = max(100, min(int(req.n_samples), 50000))
        seed_base = req.seed if req.seed is not None else 42

        zonal_summaries: List[Dict[str, Any]] = []
        zone_reals_map: Dict[
            str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        field_stoiip_reals = np.zeros(n_samples, dtype=float)
        field_recoil_reals = np.zeros(n_samples, dtype=float)
        field_giip_reals = np.zeros(n_samples, dtype=float)
        field_recgas_reals = np.zeros(n_samples, dtype=float)
        field_assocgas_reals = np.zeros(n_samples, dtype=float)

        all_zone_lhs_dfs: List[pd.DataFrame] = []

        def _pct(arr: np.ndarray) -> Dict[str, float]:
            s = np.sort(arr)
            p90 = float(np.percentile(s, 10.0))
            p50 = float(np.percentile(s, 50.0))
            p10 = float(np.percentile(s, 90.0))
            return {
                "p90": round(p90, 2),
                "p50": round(p50, 2),
                "p10": round(p10, 2),
                "mean": round(float(np.mean(s)), 2),
                "std": round(float(np.std(s)), 2),
            }

        labels_map = {
            "area": ("Drainage Area", "acres"),
            "thickness": ("Net Pay Thickness", "ft"),
            "grv": ("Gross Rock Volume (GRV)", "10⁶ m³"),
            "ntg": ("Net-to-Gross (NTG)", "v/v"),
            "porosity": ("Porosity (Φe)", "v/v"),
            "water_saturation": ("Water Saturation (Sw)", "v/v"),
            "bo": ("Oil FVF (Bo)", "bbl/STB"),
            "bg": ("Gas FVF (Bg)", "rcf/scf"),
            "rf_oil": ("Oil Recovery Factor", "fraction"),
            "rf_gas": ("Gas Recovery Factor", "fraction"),
        }

        zone_names = sorted(zone_groups.keys())
        for z_idx, z_name in enumerate(zone_names):
            rows = zone_groups[z_name]
            w_count = len({r["well_name"] for r in rows})

            # For volumetric Monte Carlo distributions, strictly use the PAY rows (or RES if pay is 0)
            pay_rows = [r for r in rows if r.get("flag") == "PAY"]
            flag_used = "PAY"
            if not pay_rows:
                res_fallback = [r for r in rows if r.get("flag") == "RES"]
                if res_fallback:
                    pay_rows = res_fallback
                    flag_used = "RES"
                else:
                    pay_rows = rows
                    flag_used = "ALL"

            if flag_used == "PAY":
                zone_cutoffs_applied = (
                    f"{basis_phi_name} >= {float(phi_cut):.3g}, "
                    f"VSH <= {float(vsh_cut):.3g}, "
                    f"{basis_sw_name} <= {float(sw_cut):.3g}"
                )
            elif flag_used == "RES":
                zone_cutoffs_applied = (
                    f"{basis_phi_name} >= {float(phi_cut):.3g}, "
                    f"VSH <= {float(vsh_cut):.3g}"
                )
            else:
                zone_cutoffs_applied = "None"

            res_rows = [r for r in rows if r.get("flag") == "RES"]

            gross_vals = [
                r["gross"]
                for r in pay_rows
                if r.get("gross") is not None
                and math.isfinite(r["gross"])
                and r["gross"] > 0
            ]
            net_res_vals = (
                [
                    r["net"]
                    for r in res_rows
                    if r.get("net") is not None and math.isfinite(r["net"])
                ]
                if res_rows
                else [
                    r["net"]
                    for r in pay_rows
                    if r.get("net") is not None and math.isfinite(r["net"])
                ]
            )
            net_pay_vals = [
                r["net"]
                for r in pay_rows
                if r.get("net") is not None and math.isfinite(r["net"])
            ]
            net_oil_pay_vals = [r.get("net_oil_pay", r["net"]) for r in pay_rows]
            net_gas_pay_vals = [r.get("net_gas_pay", 0.0) for r in pay_rows]
            phie_vals = [
                r["phit"]
                for r in pay_rows
                if r.get("phit") is not None and r["phit"] > 0
            ]
            sw_vals = [
                r["sw"] for r in pay_rows if r.get("sw") is not None and r["sw"] > 0
            ]
            perm_vals = [
                r["perm_geom"]
                for r in pay_rows
                if r.get("perm_geom") is not None and r["perm_geom"] > 0
            ]
            phi_h_vals = [r.get("phi_h", 0.0) for r in pay_rows]
            kh_vals = [r.get("kh", 0.0) for r in pay_rows]
            hcpt_vals = [r["hcpt"] for r in pay_rows]

            mean_gross = float(np.mean(gross_vals)) if gross_vals else 0.0
            mean_net_res = float(np.mean(net_res_vals)) if net_res_vals else 0.0
            mean_net_pay = float(np.mean(net_pay_vals)) if net_pay_vals else 0.0
            mean_oil_pay = float(np.mean(net_oil_pay_vals)) if net_oil_pay_vals else 0.0
            mean_gas_pay = float(np.mean(net_gas_pay_vals)) if net_gas_pay_vals else 0.0

            ntg_res = mean_net_res / mean_gross if mean_gross > 0 else 0.0
            ntg_pay = mean_net_pay / mean_gross if mean_gross > 0 else 0.0
            mean_phie = float(np.mean(phie_vals)) if phie_vals else 0.15
            mean_sw = float(np.mean(sw_vals)) if sw_vals else 0.40
            mean_perm = float(np.mean(perm_vals)) if perm_vals else 10.0
            mean_phi_h = float(np.mean(phi_h_vals)) if phi_h_vals else 0.0
            mean_kh = float(np.mean(kh_vals)) if kh_vals else 0.0
            mean_hcpt = float(np.mean(hcpt_vals)) if hcpt_vals else 0.0

            # Regime
            if mean_oil_pay > 0 and mean_gas_pay > 0:
                regime_label = "Gas Cap + Oil Leg"
            elif mean_oil_pay > 0:
                regime_label = "Under-saturated Oil (with Solution Gas)"
            elif mean_gas_pay > 0:
                regime_label = "Gas Reservoir"
            else:
                regime_label = "Water Wet / Sub-economic"

            zc = _get_zone_contacts(z_name)

            zp = req.zone_params.get(z_name) or req.zone_params.get("ALL") or {}

            # Prepare bounds
            if req.mode == "grv":
                grv_spec = zp.get("grv") or [10.0, 120.0, 50.0, 15.0]
                ntg_mean_bound = max(
                    0.05, min(0.95, ntg_pay if ntg_pay > 0.05 else 0.50)
                )
                ntg_spec = zp.get("ntg") or [
                    max(0.02, ntg_mean_bound - 0.20),
                    min(1.0, ntg_mean_bound + 0.20),
                    ntg_mean_bound,
                    max(0.02, ntg_mean_bound * 0.15),
                ]
            else:
                area_spec = zp.get("area") or [200.0, 3000.0, 1200.0, 350.0]
                h_mean_ft = max(
                    1.0,
                    mean_net_pay * 3.28084
                    if mean_net_pay > 0
                    else mean_gross * 3.28084 * 0.5,
                )
                thick_spec = zp.get("thickness") or [
                    max(1.0, h_mean_ft * 0.6),
                    max(5.0, h_mean_ft * 1.4),
                    h_mean_ft,
                    max(1.0, h_mean_ft * 0.15),
                ]

            phi_spec = zp.get("porosity") or [
                max(0.02, mean_phie - 0.06),
                min(0.40, mean_phie + 0.06),
                mean_phie,
                max(0.01, mean_phie * 0.15),
            ]
            sw_spec = zp.get("water_saturation") or [
                max(0.05, mean_sw - 0.15),
                min(0.95, mean_sw + 0.15),
                mean_sw,
                max(0.02, mean_sw * 0.15),
            ]
            bo_spec = zp.get("bo") or [1.10, 1.45, 1.25, 0.05]
            bg_spec = zp.get("bg") or [0.0035, 0.0070, 0.0050, 0.0006]
            rs_val = float(zp.get("rs", 500.0))
            rf_oil_spec = zp.get("rf_oil") or [0.15, 0.45, 0.30, 0.06]
            rf_gas_spec = zp.get("rf_gas") or [0.50, 0.85, 0.70, 0.07]

            spec_dict: Dict[str, Any] = {
                "porosity": phi_spec,
                "water_saturation": sw_spec,
                "bo": bo_spec,
                "bg": bg_spec,
                "rf_oil": rf_oil_spec,
                "rf_gas": rf_gas_spec,
            }
            if req.mode == "grv":
                spec_dict["grv"] = grv_spec
                spec_dict["ntg"] = ntg_spec
            else:
                spec_dict["area"] = area_spec
                spec_dict["thickness"] = thick_spec

            lhs_df = sample_lhs_parameters(
                spec_dict, n_samples=n_samples, seed=seed_base + z_idx * 17
            )
            all_zone_lhs_dfs.append(lhs_df)

            poro_arr = np.clip(lhs_df["porosity"].to_numpy(dtype=float), 0.01, 0.50)
            sw_arr = np.clip(
                lhs_df["water_saturation"].to_numpy(dtype=float), 0.02, 0.98
            )

            z_shf_profile = []
            z_shf_comparison = None
            if req.saturation_method == "shf":
                well_tops = [
                    r["top"]
                    for r in rows
                    if r["top"] is not None and math.isfinite(r["top"])
                ]
                well_bottoms = [
                    r["bottom"]
                    for r in rows
                    if r["bottom"] is not None and math.isfinite(r["bottom"])
                ]
                min_top = float(np.min(well_tops)) if well_tops else -2400.0
                max_bot = (
                    float(np.max(well_bottoms)) if well_bottoms else min_top + 50.0
                )

                z_crest = (
                    float(req.crest_depth) if req.crest_depth is not None else min_top
                )
                z_fwl_mean = zc.get("owc") or zc.get("gwc") or shf_global_fwl
                if z_fwl_mean is None or pd.isna(z_fwl_mean):
                    z_fwl_mean = max_bot + 10.0
                else:
                    z_fwl_mean = float(z_fwl_mean)

                is_subsea = z_fwl_mean < 0 and z_crest < 0
                if is_subsea:
                    if z_crest > z_fwl_mean:
                        column_h = abs(z_crest - z_fwl_mean)
                    else:
                        z_crest = z_fwl_mean + 50.0
                        column_h = 50.0
                else:
                    if z_fwl_mean > z_crest:
                        column_h = z_fwl_mean - z_crest
                    else:
                        z_fwl_mean = z_crest + 50.0
                        column_h = 50.0

                column_h = max(10.0, column_h)
                fwl_sigma = max(0.5, float(req.fwl_uncertainty))

                fwl_samples = np.random.RandomState(seed_base + z_idx * 31).normal(
                    z_fwl_mean, fwl_sigma, n_samples
                )

                K_slices = 50
                xi = np.linspace(0.02, 0.98, K_slices)
                if req.hypsometry_model == "well_tracks":
                    area_weights = np.ones(K_slices)
                else:
                    area_weights = np.maximum(0.1, np.sqrt(xi))
                area_weights /= np.sum(area_weights)

                k_samples = np.maximum(
                    0.01, mean_perm * ((poro_arr / max(0.01, mean_phie)) ** 2.2)
                )

                h_columns = np.abs(fwl_samples - z_crest)
                H_matrix = np.maximum(0.0, h_columns[:, None] * (1.0 - xi[None, :]))

                conv = 1.4206
                delta_rho = max(0.05, shf_gw_default - shf_ghc_default)
                Pc_matrix = H_matrix * delta_rho * conv

                sigma_cos = max(
                    1.0, shf_ift_default * math.cos(math.radians(shf_theta_default))
                )
                sqrt_k_phi = np.sqrt(k_samples / poro_arr)[:, None]
                J_matrix = (
                    Config.LEVERETT_J_CONST * (Pc_matrix / sigma_cos) * sqrt_k_phi
                )

                b_abs = max(0.05, abs(shf_b_default))
                a_val = max(1e-4, shf_a_default)
                with np.errstate(divide="ignore", invalid="ignore"):
                    swn_matrix = np.where(
                        (J_matrix > 1e-4) & (H_matrix > 0),
                        (a_val / np.maximum(1e-4, J_matrix)) ** (1.0 / b_abs),
                        1.0,
                    )
                swn_matrix = np.clip(swn_matrix, 0.0, 1.0)
                sw_matrix = shf_swirr_default + (1.0 - shf_swirr_default) * swn_matrix
                sw_matrix = np.clip(sw_matrix, shf_swirr_default, 1.0)

                sw_arr = np.dot(sw_matrix, area_weights)
                sw_arr = np.clip(sw_arr, 0.02, 0.98)

                p50_fwl = float(np.median(fwl_samples))
                p50_k = float(np.median(k_samples))
                p50_phi = float(np.median(poro_arr))
                p50_H = np.maximum(0.0, abs(p50_fwl - z_crest) * (1.0 - xi))
                p50_Pc = p50_H * delta_rho * conv
                p50_J = (
                    Config.LEVERETT_J_CONST
                    * (p50_Pc / sigma_cos)
                    * math.sqrt(p50_k / p50_phi)
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    p50_swn = np.where(
                        (p50_J > 1e-4) & (p50_H > 0),
                        (a_val / np.maximum(1e-4, p50_J)) ** (1.0 / b_abs),
                        1.0,
                    )
                p50_sw = shf_swirr_default + (1.0 - shf_swirr_default) * np.clip(
                    p50_swn, 0.0, 1.0
                )
                p50_depths = (
                    z_crest - xi * abs(p50_fwl - z_crest)
                    if is_subsea
                    else z_crest + xi * abs(p50_fwl - z_crest)
                )

                z_shf_profile = [
                    {
                        "depth_tvd": round(float(p50_depths[k]), 2),
                        "height_above_fwl": round(float(p50_H[k]), 2),
                        "sw_shf": round(float(p50_sw[k]), 4),
                        "pc_psi": round(float(p50_Pc[k]), 2),
                        "area_fraction": round(float(area_weights[k]), 4),
                    }
                    for k in range(K_slices)
                ]

                shf_p50_sw_val = float(np.median(sw_arr))
                delta_sw = shf_p50_sw_val - mean_sw
                vol_delta_pct = (
                    ((1.0 - shf_p50_sw_val) - (1.0 - mean_sw))
                    / max(0.01, (1.0 - mean_sw))
                ) * 100.0

                z_shf_comparison = {
                    "log_mean_sw": round(mean_sw, 4),
                    "shf_p50_sw": round(shf_p50_sw_val, 4),
                    "delta_sw": round(delta_sw, 4),
                    "delta_volume_pct": round(vol_delta_pct, 1),
                    "model": "Leverett J (1D Hypsometric)",
                    "parameters": {
                        "a": round(a_val, 4),
                        "b": round(shf_b_default, 4),
                        "swirr": round(shf_swirr_default, 4),
                        "fwl_p50": round(p50_fwl, 1),
                        "crest": round(z_crest, 1),
                    },
                }

            bo_arr = np.maximum(1e-4, lhs_df["bo"].to_numpy(dtype=float))
            bg_arr = np.maximum(1e-6, lhs_df["bg"].to_numpy(dtype=float))
            rf_oil_arr = np.clip(lhs_df["rf_oil"].to_numpy(dtype=float), 0.0, 1.0)
            rf_gas_arr = np.clip(lhs_df["rf_gas"].to_numpy(dtype=float), 0.0, 1.0)

            # Fluid partition fractions
            total_pay_ref = mean_oil_pay + mean_gas_pay
            if total_pay_ref > 0:
                f_oil = mean_oil_pay / total_pay_ref
                f_gas = mean_gas_pay / total_pay_ref
            else:
                f_oil = 1.0 if req.compute_oil else 0.0
                f_gas = 1.0 if req.compute_gas else 0.0

            if req.mode == "grv":
                grv_arr = np.maximum(0.0, lhs_df["grv"].to_numpy(dtype=float))
                ntg_arr = np.clip(lhs_df["ntg"].to_numpy(dtype=float), 0.0, 1.0)
                stoiip_reals = (
                    grv_arr * f_oil * 6.28981 * ntg_arr * poro_arr * (1.0 - sw_arr)
                ) / bo_arr
                recoil_reals = stoiip_reals * rf_oil_arr
                free_giip_reals = (
                    grv_arr * f_gas * 35.3147 * ntg_arr * poro_arr * (1.0 - sw_arr)
                ) / (bg_arr * 1000.0)
            else:
                area_arr = np.maximum(0.0, lhs_df["area"].to_numpy(dtype=float))
                thick_arr = np.maximum(0.0, lhs_df["thickness"].to_numpy(dtype=float))
                h_oil_arr = thick_arr * f_oil
                stoiip_reals = (
                    7758.37 * area_arr * h_oil_arr * poro_arr * (1.0 - sw_arr) / bo_arr
                ) * 1e-6
                recoil_reals = stoiip_reals * rf_oil_arr
                h_gas_arr = thick_arr * f_gas
                free_giip_reals = (
                    43560.0 * area_arr * h_gas_arr * poro_arr * (1.0 - sw_arr) / bg_arr
                ) * 1e-9

            assocgas_reals = stoiip_reals * rs_val * 1e-3
            giip_reals = free_giip_reals + assocgas_reals
            recgas_reals = free_giip_reals * rf_gas_arr + assocgas_reals * rf_oil_arr

            # Add to field vectors and retain per-zone realization vectors for PRMS rollups
            zone_reals_map[z_name] = (
                stoiip_reals,
                recoil_reals,
                giip_reals,
                recgas_reals,
            )
            field_stoiip_reals += stoiip_reals
            field_recoil_reals += recoil_reals
            field_giip_reals += giip_reals
            field_recgas_reals += recgas_reals
            field_assocgas_reals += assocgas_reals

            st_p = _pct(stoiip_reals)
            ro_p = _pct(recoil_reals)
            gi_p = _pct(giip_reals)
            rg_p = _pct(recgas_reals)
            ag_p = _pct(assocgas_reals)

            # Exceedance Curve (100 points)
            active_exceed_reals = stoiip_reals if st_p["p50"] > 0 else giip_reals
            sorted_st = np.sort(active_exceed_reals)
            prob_st = 1.0 - np.linspace(0, 1.0, len(sorted_st))
            step_idx = np.linspace(0, len(sorted_st) - 1, 100, dtype=int)
            exceedance_st = [
                {
                    "volume": round(float(sorted_st[i]), 2),
                    "prob": round(float(prob_st[i]), 4),
                }
                for i in step_idx
            ]

            # Histogram
            counts, bin_edges = np.histogram(active_exceed_reals, bins=25)
            hist_st = [
                {
                    "bin_start": round(float(bin_edges[i]), 2),
                    "bin_end": round(float(bin_edges[i + 1]), 2),
                    "count": int(counts[i]),
                }
                for i in range(len(counts))
            ]

            # Tornado Sensitivity
            tornado_items = []
            med_vals = {col: float(np.median(lhs_df[col])) for col in lhs_df.columns}

            def _eval_vol(
                params_dict: Dict[str, float],
                f_oil: float = f_oil,
                f_gas: float = f_gas,
            ) -> float:
                p = params_dict.get("porosity", 0.15)
                sw = params_dict.get("water_saturation", 0.40)
                bo = max(1e-4, params_dict.get("bo", 1.25))
                bg = max(1e-6, params_dict.get("bg", 0.005))
                if req.mode == "grv":
                    grv = params_dict.get("grv", 50.0)
                    ntg = params_dict.get("ntg", 0.5)
                    if f_oil > 0:
                        return float(grv * f_oil * 6.28981 * ntg * p * (1.0 - sw) / bo)
                    else:
                        return float(
                            grv * f_gas * 35.3147 * ntg * p * (1.0 - sw) / (bg * 1000.0)
                        )
                else:
                    a = params_dict.get("area", 1000.0)
                    h = params_dict.get("thickness", 50.0)
                    if f_oil > 0:
                        return float(
                            7758.37 * (a * (h * f_oil) * p * (1.0 - sw)) / bo * 1e-6
                        )
                    else:
                        return float(
                            43560.0 * (a * (h * f_gas) * p * (1.0 - sw)) / bg * 1e-9
                        )

            base_stoiip = _eval_vol(med_vals)
            eval_cols = (
                [
                    "area",
                    "thickness",
                    "porosity",
                    "water_saturation",
                    "bo" if f_oil > 0 else "bg",
                ]
                if req.mode == "area"
                else [
                    "grv",
                    "ntg",
                    "porosity",
                    "water_saturation",
                    "bo" if f_oil > 0 else "bg",
                ]
            )

            for col in eval_cols:
                low_p = float(np.percentile(lhs_df[col], 10.0))
                high_p = float(np.percentile(lhs_df[col], 90.0))

                mod_low = dict(med_vals)
                mod_low[col] = low_p
                vol_low = _eval_vol(mod_low)

                mod_high = dict(med_vals)
                mod_high[col] = high_p
                vol_high = _eval_vol(mod_high)

                lbl, unit = labels_map.get(col, (col.capitalize(), ""))
                tornado_items.append(
                    {
                        "param": col,
                        "label": lbl,
                        "unit": unit,
                        "low_param": round(low_p, 3),
                        "high_param": round(high_p, 3),
                        "vol_at_low": round(min(vol_low, vol_high), 2),
                        "vol_at_high": round(max(vol_low, vol_high), 2),
                        "base_vol": round(base_stoiip, 2),
                        "swing": round(abs(vol_high - vol_low), 2),
                    }
                )

            tornado_items.sort(key=lambda x: x["swing"], reverse=True)

            # Summarize input distributions
            input_dists: Dict[str, Any] = {}
            if req.mode == "grv":
                input_dists["grv"] = _calc_dist_summary(
                    lhs_df["grv"].to_numpy(), "grv", "Gross Rock Volume (GRV)", "10⁶ m³"
                )
                input_dists["ntg"] = _calc_dist_summary(
                    lhs_df["ntg"].to_numpy(), "ntg", "Net-to-Gross (NTG)", "v/v"
                )
            else:
                input_dists["area"] = _calc_dist_summary(
                    lhs_df["area"].to_numpy(), "area", "Drainage Area", "acres"
                )
                input_dists["thickness"] = _calc_dist_summary(
                    lhs_df["thickness"].to_numpy(),
                    "thickness",
                    "Net Pay Thickness (h)",
                    "ft",
                )

            input_dists["porosity"] = _calc_dist_summary(
                lhs_df["porosity"].to_numpy(),
                "porosity",
                "Effective Porosity (Φe)",
                "v/v",
            )
            input_dists["water_saturation"] = _calc_dist_summary(
                sw_arr,
                "water_saturation",
                "Water Saturation (Sw)",
                "v/v",
                dist_type="1D Hypsometric SHF"
                if req.saturation_method == "shf"
                else "Truncated Normal",
            )
            input_dists["bo"] = _calc_dist_summary(
                lhs_df["bo"].to_numpy(), "bo", "Oil FVF (Bo)", "bbl/STB"
            )
            input_dists["bg"] = _calc_dist_summary(
                lhs_df["bg"].to_numpy(), "bg", "Gas FVF (Bg)", "rcf/scf"
            )
            input_dists["rf_oil"] = _calc_dist_summary(
                lhs_df["rf_oil"].to_numpy(), "rf_oil", "Oil Recovery Factor", "fraction"
            )
            input_dists["rf_gas"] = _calc_dist_summary(
                lhs_df["rf_gas"].to_numpy(), "rf_gas", "Gas Recovery Factor", "fraction"
            )

            z_fbs = sorted(
                {
                    str(r["fault_block"]).strip()
                    for r in well_records
                    if r.get("zone") == z_name
                    and r.get("fault_block")
                    and str(r["fault_block"]).strip()
                }
            )
            z_pss = sorted(
                {
                    str(r["pressure_system"]).strip()
                    for r in well_records
                    if r.get("zone") == z_name
                    and r.get("pressure_system")
                    and str(r["pressure_system"]).strip()
                }
            )
            z_bases = {str(r.get("thickness_basis", "MD")) for r in rows}
            z_md_wells = sorted(
                {str(r["well_name"]) for r in rows if r.get("thickness_basis") == "MD"}
            )
            z_thickness_basis = (
                "TVT"
                if z_bases == {"TVT"}
                else ("MD" if z_bases == {"MD"} else "MIXED")
            )
            zonal_summaries.append(
                {
                    "zone": z_name,
                    "fault_block": ", ".join(z_fbs) if z_fbs else None,
                    "pressure_system": ", ".join(z_pss) if z_pss else None,
                    "well_count": w_count,
                    "flag_used": flag_used,
                    "sat_basis": active_vol_basis,
                    "saturation_method": req.saturation_method,
                    "thickness_basis": z_thickness_basis,
                    "md_fallback_wells": z_md_wells,
                    "vsh_cut": round(float(vsh_cut), 4)
                    if flag_used in ("RES", "PAY")
                    else None,
                    "phi_cut": round(float(phi_cut), 4)
                    if flag_used in ("ROCK", "RES", "PAY")
                    else None,
                    "sw_cut": round(float(sw_cut), 4) if flag_used == "PAY" else None,
                    "cutoffs_applied": zone_cutoffs_applied,
                    "regime": regime_label,
                    "contacts": zc,
                    "mean_gross": round(mean_gross, 2),
                    "mean_net_res": round(mean_net_res, 2),
                    "ntg_res": round(ntg_res, 3),
                    "mean_net_pay": round(mean_net_pay, 2),
                    "mean_oil_pay": round(mean_oil_pay, 2),
                    "mean_gas_pay": round(mean_gas_pay, 2),
                    "ntg_pay": round(ntg_pay, 3),
                    "mean_phie": round(mean_phie, 3),
                    "mean_phit": round(mean_phie, 3),
                    "mean_sw": round(mean_sw, 3),
                    "mean_perm_geom": round(mean_perm, 2),
                    "mean_phi_h": round(mean_phi_h, 2),
                    "mean_kh": round(mean_kh, 2),
                    "mean_hcpt": round(mean_hcpt, 2),
                    "mode": req.mode,
                    "area_mean": round(float(np.mean(lhs_df["area"])), 1)
                    if req.mode == "area"
                    else None,
                    "grv_mean": round(float(np.mean(lhs_df["grv"])), 1)
                    if req.mode == "grv"
                    else None,
                    "stoiip": st_p,
                    "rec_oil": ro_p,
                    "giip": gi_p,
                    "rec_gas": rg_p,
                    "assoc_gas": ag_p,
                    "exceedance_curve": exceedance_st,
                    "histogram": hist_st,
                    "tornado": tornado_items,
                    "input_distributions": input_dists,
                    "shf_profile": z_shf_profile,
                    "shf_comparison": z_shf_comparison,
                }
            )

        # Field Totals
        field_st = _pct(field_stoiip_reals)
        field_ro = _pct(field_recoil_reals)
        field_gi = _pct(field_giip_reals)
        field_rg = _pct(field_recgas_reals)
        field_ag = _pct(field_assocgas_reals)
        field_tg = _pct(field_giip_reals)

        field_active_reals = (
            field_stoiip_reals if field_st["p50"] > 0 else field_giip_reals
        )
        sorted_f_st = np.sort(field_active_reals)
        prob_f_st = 1.0 - np.linspace(0, 1.0, len(sorted_f_st))
        step_f = np.linspace(0, len(sorted_f_st) - 1, 100, dtype=int)
        exceedance_f_st = [
            {
                "volume": round(float(sorted_f_st[i]), 2),
                "prob": round(float(prob_f_st[i]), 4),
            }
            for i in step_f
        ]

        f_counts, f_bin_edges = np.histogram(field_active_reals, bins=25)
        hist_f_st = [
            {
                "bin_start": round(float(f_bin_edges[i]), 2),
                "bin_end": round(float(f_bin_edges[i + 1]), 2),
                "count": int(f_counts[i]),
            }
            for i in range(len(f_counts))
        ]

        # Field Tornado
        field_tornado_items = []
        if zonal_summaries:
            param_swings: Dict[str, Dict[str, Any]] = {}
            for z in zonal_summaries:
                for t in z.get("tornado", []):
                    p_key = t["param"]
                    if p_key not in param_swings:
                        param_swings[p_key] = {
                            "param": p_key,
                            "label": t["label"],
                            "unit": t["unit"],
                            "swing": 0.0,
                            "vol_at_low": 0.0,
                            "vol_at_high": 0.0,
                            "base_vol": field_st["p50"]
                            if field_st["p50"] > 0
                            else field_gi["p50"],
                        }
                    param_swings[p_key]["swing"] += t["swing"]
                    param_swings[p_key]["vol_at_low"] += t["vol_at_low"]
                    param_swings[p_key]["vol_at_high"] += t["vol_at_high"]

            field_tornado_items = list(param_swings.values())
            field_tornado_items.sort(key=lambda x: x["swing"], reverse=True)

        # Field input distributions
        field_input_dists: Dict[str, Any] = {}
        if all_zone_lhs_dfs:
            combined_lhs = pd.concat(all_zone_lhs_dfs, ignore_index=True)
            for c_name in combined_lhs.columns:
                c_lbl = labels_map.get(c_name, (c_name.capitalize(), ""))[0]
                c_unit = labels_map.get(c_name, ("", ""))[1]
                field_input_dists[c_name] = _calc_dist_summary(
                    combined_lhs[c_name].to_numpy(), c_name, c_lbl, c_unit
                )

        all_bases = {str(r.get("thickness_basis", "MD")) for r in well_records}
        field_thickness_basis = (
            "TVT"
            if all_bases == {"TVT"}
            else ("MD" if all_bases == {"MD"} else "MIXED")
        )
        field_md_fallback_wells = sorted(set(md_fallback_wells))

        field_totals = {
            "total_wells": len({r["well_name"] for r in well_records}),
            "total_zones": len(zonal_summaries),
            "sat_basis": active_vol_basis,
            "thickness_basis": field_thickness_basis,
            "md_fallback_wells": field_md_fallback_wells,
            "vsh_cut": round(float(vsh_cut), 4),
            "phi_cut": round(float(phi_cut), 4),
            "sw_cut": round(float(sw_cut), 4),
            "cutoffs_applied": (
                f"{basis_phi_name} >= {float(phi_cut):.3g}, "
                f"VSH <= {float(vsh_cut):.3g}, "
                f"{basis_sw_name} <= {float(sw_cut):.3g}"
            ),
            "stoiip": field_st,
            "rec_oil": field_ro,
            "giip": field_gi,
            "rec_gas": field_rg,
            "assoc_gas": field_ag,
            "total_gas": field_tg,
            "exceedance_curve": exceedance_f_st,
            "histogram": hist_f_st,
            "tornado": field_tornado_items,
            "input_distributions": field_input_dists,
            "saturation_method": req.saturation_method,
            "shf_profile": zonal_summaries[0].get("shf_profile", [])
            if zonal_summaries
            else [],
            "shf_comparison": zonal_summaries[0].get("shf_comparison")
            if zonal_summaries
            else None,
        }

        # Basis of Estimate & Assumptions Register
        is_gas_regime = (
            req.reservoir_type == "gas_only"
            or shf_fluid_system in ("gas", "gas_water")
            or (req.compute_gas and not req.compute_oil)
        )
        is_oil_regime = (
            req.reservoir_type == "oil_only"
            or shf_fluid_system in ("oil", "oil_water")
            or (req.compute_oil and not req.compute_gas)
        )

        if req.contact_source == "custom":
            primary_owc = req.owc
            primary_goc = req.goc
            primary_gwc = req.gwc
        else:
            # Inherit from Step 5 SHF & FPT / well contacts
            if is_gas_regime:
                primary_gwc = (
                    shf_global_fwl
                    or inherited_contacts.get("GWC")
                    or inherited_contacts.get("FWL")
                    or inherited_contacts.get("OWC")
                )
                primary_owc = None
                primary_goc = inherited_contacts.get("GOC")
            elif is_oil_regime:
                primary_owc = (
                    shf_global_fwl
                    or inherited_contacts.get("OWC")
                    or inherited_contacts.get("FWL")
                )
                primary_gwc = None
                primary_goc = inherited_contacts.get("GOC")
            else:
                primary_owc = inherited_contacts.get("OWC") or shf_global_fwl
                primary_goc = inherited_contacts.get("GOC")
                primary_gwc = inherited_contacts.get("GWC")

        # If a single zone was evaluated, reflect its specific contacts
        if len(zonal_summaries) == 1:
            z_c_first = zonal_summaries[0].get("contacts") or {}
            if z_c_first.get("owc") is not None:
                primary_owc = z_c_first["owc"]
            if z_c_first.get("goc") is not None:
                primary_goc = z_c_first["goc"]
            if z_c_first.get("gwc") is not None:
                primary_gwc = z_c_first["gwc"]

        assumptions_register = {
            "standard": "SPE-PRMS (2018) Guidelines for Evaluation of Petroleum Reserves and Resources",
            "saturation_method": "1D Hypsometric Saturation-Height Function"
            if req.saturation_method == "shf"
            else "Log-Derived Average Sw (Lumped Distribution Mode 1)",
            "structural_mode": "Drainage Area (Acres × Net Pay)"
            if req.mode == "area"
            else "Gross Rock Volume (10^6 m^3 × NTG)",
            "shf_specifications": {
                "active": req.saturation_method == "shf",
                "model": "Leverett J-Function",
                "hypsometry": req.hypsometry_model,
                "fwl_uncertainty_m": req.fwl_uncertainty,
                "a": shf_a_default,
                "b": shf_b_default,
                "swirr": shf_swirr_default,
            },
            "cutoffs": {
                "vsh_max": vsh_cut,
                "phit_min": phi_cut,
                "swt_max": sw_cut,
            },
            "contacts": {
                "source": "Inherited from Step 5 SHF"
                if (
                    req.contact_source == "inherit"
                    and (shf_global_fwl is not None or shf_zonal_fwl)
                )
                else (
                    "Inherited from FPT / Database"
                    if req.contact_source == "inherit"
                    else "Custom In-Situ TVDSS"
                ),
                "fwl": round(float(shf_global_fwl), 1)
                if shf_global_fwl is not None
                else None,
                "owc": round(float(primary_owc), 1)
                if primary_owc is not None
                else None,
                "goc": round(float(primary_goc), 1)
                if primary_goc is not None
                else None,
                "gwc": round(float(primary_gwc), 1)
                if primary_gwc is not None
                else None,
                "fluid_system": shf_fluid_system,
                "field_regime": (
                    "Gas Reservoir"
                    if req.reservoir_type == "gas_only"
                    else (
                        "Oil Reservoir (Solution Gas)"
                        if req.reservoir_type == "oil_only"
                        else (
                            "Gas Cap + Oil Leg"
                            if (
                                field_st["p50"] > 0
                                and field_gi["p50"] > field_ag["p50"]
                            )
                            else (
                                "Oil Reservoir (Solution Gas)"
                                if field_st["p50"] > 0
                                else "Gas Reservoir"
                            )
                        )
                    )
                ),
            },
            "simulation": {
                "sampler": "Latin Hypercube Quasi-Monte Carlo (QMC)",
                "n_samples": n_samples,
                "seed": seed_base,
                "field_aggregation": "Realization array summation (preserves physical percentile non-additivity)",
            },
            "parameters": [
                {
                    "name": "Drainage Area"
                    if req.mode == "area"
                    else "Gross Rock Volume",
                    "symbol": "A" if req.mode == "area" else "GRV",
                    "distribution": "Truncated Normal",
                    "unit": "acres" if req.mode == "area" else "10⁶ m³",
                    "basis": "Seismic closure mapping & fault compartment interpretation",
                },
                {
                    "name": "Net Pay Thickness"
                    if req.mode == "area"
                    else "Net-to-Gross",
                    "symbol": "h_pay" if req.mode == "area" else "NTG",
                    "distribution": "Truncated Normal",
                    "unit": "ft" if req.mode == "area" else "v/v",
                    "basis": f"Wireline log cut-off integration (Vsh <= {vsh_cut}, Phi >= {phi_cut}, Sw <= {sw_cut})",
                },
                {
                    "name": "Effective Porosity",
                    "symbol": "Φe",
                    "distribution": "Truncated Normal",
                    "unit": "v/v",
                    "basis": "Pay-weighted log porosity calibrated to core plug grain density",
                },
                {
                    "name": "Water Saturation",
                    "symbol": "Sw",
                    "distribution": "Truncated Normal",
                    "unit": "v/v",
                    "basis": "Archie / Waxman-Smits resistivity model & Capillary Pressure SHF fit",
                },
                {
                    "name": "Formation Volume Factor",
                    "symbol": "Bo / Bg",
                    "distribution": "Truncated Normal",
                    "unit": "bbl/STB / rcf/scf",
                    "basis": "Laboratory PVT fluid study (differential liberation / separator test)",
                },
                {
                    "name": "Recovery Factor",
                    "symbol": "RF",
                    "distribution": "Truncated Normal",
                    "unit": "fraction",
                    "basis": "Analogue recovery under active water drive / gas cap expansion",
                },
            ],
        }

        # Optional save to project
        if req.save_to_project:
            try:
                with get_db() as session:
                    proj = db_objects.Project.load(session, project_id=project_id)
                    anc = (
                        proj.get_project_ancillary_data()
                        if hasattr(proj, "get_project_ancillary_data")
                        else {}
                    )
                    if not isinstance(anc, dict):
                        anc = {}
                    anc["volumetric_params"] = {
                        "mode": req.mode,
                        "sat_basis": active_vol_basis,
                        "cut_offs": vol_cut_offs,
                        "contact_source": req.contact_source,
                        "reservoir_type": req.reservoir_type,
                        "owc": req.owc,
                        "goc": req.goc,
                        "gwc": req.gwc,
                        "contacts_by_zone": req.contacts_by_zone,
                        "zone_params": req.zone_params,
                        "n_samples": n_samples,
                        "seed": req.seed,
                    }
                    anc["volumetric_summary"] = {
                        "field_totals": field_totals,
                        "zonal_summaries": [
                            {
                                k: v
                                for k, v in z.items()
                                if k not in ("exceedance_curve", "histogram")
                            }
                            for z in zonal_summaries
                        ],
                    }
                    if hasattr(proj, "set_project_ancillary_data"):
                        proj.set_project_ancillary_data(session, anc)
            except Exception:
                pass

        # Empirical cutoffs sensitivity analysis (PRMS / SEC HCPV recovery)
        cutoffs_sens_data = None
        try:
            from quick_pp.ressum import cutoffs_analysis

            merged_all_df = pd.concat(well_dfs, ignore_index=True)
            cutoffs_sens_data = cutoffs_analysis(
                merged_all_df,
                percentile=95.0,
                plot=False,
                return_dict=True,
                porosity_col=basis_phi_name,
                saturation_col=basis_sw_name,
            )
        except Exception as exc:
            logger.debug(f"cutoffs_analysis in multi_well_volumetrics skipped: {exc}")

        # Rollups by Fault Block, Pressure System, and (Fault Block × Pressure System)
        def _build_vol_rollup(
            key_fn,
            require_tagged: bool = True,
        ) -> List[Dict[str, Any]]:
            pay_recs = [r for r in well_records if (r.get("flag") or "PAY") == "PAY"]
            src_recs = pay_recs if pay_recs else well_records
            buckets: Dict[str, List[Dict[str, Any]]] = {}
            has_any_tag = False
            for r in src_recs:
                k = key_fn(r)
                if k:
                    has_any_tag = True
                    buckets.setdefault(k, []).append(r)
                else:
                    buckets.setdefault("Unassigned", []).append(r)
            if require_tagged and not has_any_tag:
                return []

            z_by_name = {z["zone"]: z for z in zonal_summaries}
            out_rows: List[Dict[str, Any]] = []
            for label in sorted(buckets.keys(), key=lambda x: (x == "Unassigned", x)):
                rows = buckets[label]
                w_set = sorted({r["well_name"] for r in rows if r.get("well_name")})
                z_set = sorted({r["zone"] for r in rows if r.get("zone")})
                # Aggregate per-zone Monte Carlo realization arrays (preserves SPE-PRMS P90/P10 non-additivity)
                b_st_reals = np.zeros(n_samples, dtype=float)
                b_ro_reals = np.zeros(n_samples, dtype=float)
                b_gi_reals = np.zeros(n_samples, dtype=float)
                b_rg_reals = np.zeros(n_samples, dtype=float)
                has_reals = False
                for zn in z_set:
                    zs = z_by_name.get(zn)
                    if not zs:
                        continue
                    total_z_wells = max(
                        1,
                        len({r["well_name"] for r in src_recs if r.get("zone") == zn}),
                    )
                    bucket_z_wells = len(
                        {r["well_name"] for r in rows if r.get("zone") == zn}
                    )
                    share = bucket_z_wells / total_z_wells
                    z_reals = zone_reals_map.get(zn)
                    if z_reals is not None:
                        b_st_reals += z_reals[0] * share
                        b_ro_reals += z_reals[1] * share
                        b_gi_reals += z_reals[2] * share
                        b_rg_reals += z_reals[3] * share
                        has_reals = True
                if has_reals:
                    st_roll = _pct(b_st_reals)
                    ro_roll = _pct(b_ro_reals)
                    gi_roll = _pct(b_gi_reals)
                    rg_roll = _pct(b_rg_reals)
                else:
                    st_roll = {"p90": 0.0, "p50": 0.0, "p10": 0.0, "mean": 0.0}
                    ro_roll = {"p90": 0.0, "p50": 0.0, "p10": 0.0, "mean": 0.0}
                    gi_roll = {"p90": 0.0, "p50": 0.0, "p10": 0.0, "mean": 0.0}
                    rg_roll = {"p90": 0.0, "p50": 0.0, "p10": 0.0, "mean": 0.0}
                phi_vals_b = [
                    float(r["phie"])
                    for r in rows
                    if r.get("phie") is not None and math.isfinite(float(r["phie"]))
                ]
                sw_vals_b = [
                    float(r["sw"])
                    for r in rows
                    if r.get("sw") is not None and math.isfinite(float(r["sw"]))
                ]
                out_rows.append(
                    {
                        "label": label,
                        "well_count": len(w_set),
                        "zone_count": len(z_set),
                        "zones": z_set,
                        "mean_gross": round(
                            float(
                                np.mean([float(r.get("gross") or 0.0) for r in rows])
                            ),
                            2,
                        ),
                        "mean_net_pay": round(
                            float(
                                np.mean([float(r.get("net_pay") or 0.0) for r in rows])
                            ),
                            2,
                        ),
                        "ntg_pay": round(
                            float(
                                np.mean([float(r.get("ntg_pay") or 0.0) for r in rows])
                            ),
                            3,
                        ),
                        "mean_phie": round(float(np.mean(phi_vals_b)), 3)
                        if phi_vals_b
                        else None,
                        "mean_sw": round(float(np.mean(sw_vals_b)), 3)
                        if sw_vals_b
                        else None,
                        "mean_hcpt": round(
                            float(np.mean([float(r.get("hcpt") or 0.0) for r in rows])),
                            2,
                        ),
                        "stoiip": {
                            "p90": round(float(st_roll["p90"]), 2),
                            "p50": round(float(st_roll["p50"]), 2),
                            "p10": round(float(st_roll["p10"]), 2),
                            "mean": round(float(st_roll["mean"]), 2),
                        },
                        "rec_oil": {
                            "p90": round(float(ro_roll["p90"]), 2),
                            "p50": round(float(ro_roll["p50"]), 2),
                            "p10": round(float(ro_roll["p10"]), 2),
                            "mean": round(float(ro_roll["mean"]), 2),
                        },
                        "giip": {
                            "p90": round(float(gi_roll["p90"]), 2),
                            "p50": round(float(gi_roll["p50"]), 2),
                            "p10": round(float(gi_roll["p10"]), 2),
                            "mean": round(float(gi_roll["mean"]), 2),
                        },
                        "rec_gas": {
                            "p90": round(float(rg_roll["p90"]), 2),
                            "p50": round(float(rg_roll["p50"]), 2),
                            "p10": round(float(rg_roll["p10"]), 2),
                            "mean": round(float(rg_roll["mean"]), 2),
                        },
                    }
                )
            return out_rows

        block_summary = _build_vol_rollup(lambda r: r.get("fault_block"))
        pressure_system_summary = _build_vol_rollup(lambda r: r.get("pressure_system"))
        compartment_summary = _build_vol_rollup(
            lambda r: (
                f"{r['fault_block']} · {r['pressure_system']}"
                if r.get("fault_block") and r.get("pressure_system")
                else (r.get("pressure_system") or r.get("fault_block"))
            )
        )

        vol_warnings: List[str] = []
        if skipped_wells_basis:
            vol_warnings.append(
                f"Skipped {len(skipped_wells_basis)} well(s) missing active basis curves ({basis_phi_name}/{basis_sw_name})."
            )
        vol_provenance = record_project_calc_provenance(
            project_id=project_id,
            module="volumetrics",
            method=f"lhs_volumetrics_{req.mode}",
            persist=bool(getattr(req, "save_to_project", False)),
            ssot_anchor="mw-step-6-volumetrics",
            ssot_anchors=["mw-step-6-volumetrics", "method-volumetrics-and-lhs"],
            params_used={
                "mode": {"value": req.mode, "origin": "user"},
                "n_samples": {"value": int(n_samples), "origin": "user"},
                "vsh_cutoff": {"value": vol_cut_offs.get("vshale"), "origin": "user"},
                "phi_cutoff": {"value": vol_cut_offs.get("phit"), "origin": "user"},
                "sw_cutoff": {"value": vol_cut_offs.get("swt"), "origin": "user"},
                "porosity_curve": {"value": basis_phi_name, "origin": "project"},
                "saturation_curve": {"value": basis_sw_name, "origin": "project"},
                "zones_evaluated": {
                    "value": len(zonal_summaries),
                    "origin": "calibrated",
                },
            },
            units={
                "vsh_cutoff": "v/v",
                "phi_cutoff": "v/v",
                "sw_cutoff": "v/v",
                "STOIIP": "MMbbl",
                "GIIP": "Bscf",
            },
            qc={
                "n_total": len(well_records),
                "n_valid": len(well_records),
                "n_nan": 0,
                "n_clipped": 0,
            },
            warnings=vol_warnings,
            basis=active_vol_basis,
            scope={
                "mode": "zones" if req.zones else "full_well",
                "zones": list(req.zones or []),
                "n_rows": len(well_records),
            },
        )

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "mode": req.mode,
                "sat_basis": active_vol_basis,
                "porosity_curve": basis_phi_name,
                "saturation_curve": basis_sw_name,
                "skipped_wells": skipped_wells_basis,
                "cut_offs": vol_cut_offs,
                "n_samples": n_samples,
                "well_summary": well_records,
                "zonal_summary": zonal_summaries,
                "block_summary": block_summary,
                "pressure_system_summary": pressure_system_summary,
                "compartment_summary": compartment_summary,
                "field_totals": field_totals,
                "contacts": assumptions_register["contacts"],
                "assumptions_register": assumptions_register,
                "cutoffs_sensitivity": cutoffs_sens_data,
                "provenance": vol_provenance,
            }
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Multi-well volumetrics failed: {e}"
        ) from e
