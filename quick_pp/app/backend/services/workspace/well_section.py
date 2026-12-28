"""Workspace compute submodule: well_section."""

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

from quick_pp.app.backend.services.database import (
    _ephemeral_well_headers,
    _get_merged_dataframe_sync,
    _sanitize_for_json,
    get_project_summary,
    resolve_db_well_name,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.database import objects as db_objects
from quick_pp.las_handler import extract_las_metadata
from quick_pp.machine_learning.feature_engineering import coal_flagging_from_df
from quick_pp.saturation import swt_from_swe

from ._common import (
    _basis_curve_names,
    _ephemeral_well_configs,
    _filter_df_by_block_and_system,
    _resolve_project_basis_contract,
    _resolve_well_tvd_array,
)
from ._schemas import WorkspaceStickPlotRequest
from .qaqc_imputation import _parse_well_date_str

router = APIRouter()


_SECTION_PRESET_CURVES: Dict[str, set[str]] = {
    "geological": {"gr", "vclay", "vcoal", "nphi", "rhob", "rt", "badhole"},
    "qaqc": {"gr", "qaqc_raw", "qaqc_norm", "badhole"},
    "reservoir": {
        "gr",
        "vclay",
        "phi",
        "perm",
        "perm_trans",
        "rock_flag",
        "net_res",
        "net_pay",
        "badhole",
    },
    "fluid": {
        "gr",
        "vcoal",
        "rt",
        "phi",
        "sw",
        "shf",
        "bvo",
        "bvg",
        "bvo_pure",
        "bvoh",
        "gas_flag",
        "oil_flag",
        "fluid_flag",
        "badhole",
    },
    "composite": {
        "gr",
        "vclay",
        "vcoal",
        "nphi",
        "rhob",
        "rt",
        "phi",
        "sw",
        "shf",
        "bvo",
        "bvg",
        "bvo_pure",
        "bvoh",
        "perm",
        "perm_trans",
        "rock_flag",
        "net_res",
        "net_pay",
        "gas_flag",
        "oil_flag",
        "fluid_flag",
        "badhole",
    },
}


def _envelope_downsample_indices(
    n_rows: int,
    max_pts: int,
    envelope_arrays: List[np.ndarray],
    zone_values: Optional[np.ndarray] = None,
    preserve_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Multi-curve min-max envelope bucket decimation that preserves peaks across all active preset curves, thin beds, and zone transitions."""
    if n_rows <= max_pts:
        return np.arange(n_rows, dtype=int)

    active_arrays = [
        arr for arr in envelope_arrays if arr is not None and len(arr) == n_rows
    ][:3]
    # Allocate bucket count inversely to number of curves so multi-curve extrema stay within budget
    pts_per_bucket = max(2, 2 * max(1, len(active_arrays)))
    n_buckets = max(25, max_pts // pts_per_bucket)
    edges = np.linspace(0, n_rows, n_buckets + 1, dtype=int)
    picked: List[int] = [0, n_rows - 1]

    for b in range(n_buckets):
        lo = int(edges[b])
        hi = int(edges[b + 1])
        if hi <= lo:
            continue
        if hi - lo <= pts_per_bucket:
            picked.extend(range(lo, hi))
            continue

        chosen_local: List[int] = []
        for arr in active_arrays:
            seg = arr[lo:hi]
            finite = np.isfinite(seg)
            if finite.any():
                valid_idx = np.flatnonzero(finite)
                valid_vals = seg[valid_idx]
                chosen_local.append(lo + int(valid_idx[int(np.argmin(valid_vals))]))
                chosen_local.append(lo + int(valid_idx[int(np.argmax(valid_vals))]))
        if not chosen_local:
            chosen_local.append(lo + (hi - lo) // 2)
        picked.extend(chosen_local)

    # Preserve exact zone boundary rows so formation contacts never drift
    if zone_values is not None and len(zone_values) == n_rows:
        z_changes = np.flatnonzero(zone_values[1:] != zone_values[:-1])
        if len(z_changes) > 0:
            picked.extend(z_changes.tolist())
            picked.extend((z_changes + 1).tolist())

    # Preserve thin critical intervals (coal beds, HC flags, pay transitions) up to budget
    if preserve_mask is not None and len(preserve_mask) == n_rows:
        p_idx = np.flatnonzero(preserve_mask)
        if len(p_idx) > 0:
            cap = max(50, max_pts // 2)
            if len(p_idx) > cap:
                p_idx = p_idx[np.linspace(0, len(p_idx) - 1, cap, dtype=int)]
            picked.extend(p_idx.tolist())

    keep = np.unique(np.asarray(picked, dtype=int))
    max_allowed = int(max_pts * 1.45)
    if len(keep) > max_allowed:
        sel = np.linspace(0, len(keep) - 1, max_allowed, dtype=int)
        keep = keep[sel]
    return keep


def _resolve_well_date_info(
    project_id: int, well_name: str, proj: Optional[Any] = None
) -> Dict[str, Optional[str]]:
    """Extract spud_date and log_date from well header/config and format Month & Year (preferring spud_date)."""
    raw_db_header: Dict[str, Any] = {}
    well_config: Dict[str, Any] = {}
    if proj is not None:
        try:
            db_wn = resolve_db_well_name(project_id, well_name)
            well_obj = proj.get_well(db_wn)
            if (
                well_obj is not None
                and getattr(well_obj, "_orm_well", None) is not None
            ):
                if isinstance(well_obj._orm_well.header_data, dict):
                    raw_db_header = dict(well_obj._orm_well.header_data)
                if isinstance(well_obj._orm_well.config_data, dict):
                    well_config = dict(well_obj._orm_well.config_data)
        except Exception:
            pass

    eph_cfg = _ephemeral_well_configs.get(
        (project_id, well_name)
    ) or _ephemeral_well_configs.get(
        (project_id, resolve_db_well_name(project_id, well_name))
    )
    if isinstance(eph_cfg, dict):
        well_config = {**well_config, **eph_cfg}

    eph_hdr = _ephemeral_well_headers.get(
        (project_id, well_name)
    ) or _ephemeral_well_headers.get(
        (project_id, resolve_db_well_name(project_id, well_name))
    )
    base_hdr_source = raw_db_header if raw_db_header else (eph_hdr or {})
    meta = dict(extract_las_metadata(base_hdr_source, fallback_well_name=well_name))

    hdr_overrides = (
        raw_db_header.get("header_overrides")
        if isinstance(raw_db_header.get("header_overrides"), dict)
        else {}
    )
    for ovr_src in (well_config, hdr_overrides, eph_hdr or {}):
        if isinstance(ovr_src, dict):
            for k in ("spud_date", "log_date"):
                val = ovr_src.get(k)
                if val is not None and str(val).strip():
                    meta[k] = str(val).strip()

    spud_raw = str(meta.get("spud_date") or "").strip() or None
    log_raw = str(meta.get("log_date") or "").strip() or None

    spud_disp, spud_iso = _parse_well_date_str(spud_raw)
    log_disp, log_iso = _parse_well_date_str(log_raw)

    if spud_disp:
        return {
            "spud_date": spud_raw,
            "log_date": log_raw,
            "well_date": spud_disp,
            "well_date_source": "spud",
            "well_date_iso": spud_iso,
        }
    if log_disp:
        return {
            "spud_date": spud_raw,
            "log_date": log_raw,
            "well_date": log_disp,
            "well_date_source": "log",
            "well_date_iso": log_iso,
        }
    return {
        "spud_date": spud_raw,
        "log_date": log_raw,
        "well_date": None,
        "well_date_source": None,
        "well_date_iso": None,
    }


@router.post(
    "/well_section",
    summary="Compute lean multi-well correlation section data (geological, QAQC, reservoir quality, and fluid/SHF presets)",
)
@router.post(
    "/stick_plot",
    summary="Compute multi-well TVD stick plot / correlation section data",
)
def workspace_stick_plot(
    project_id: int, req: WorkspaceStickPlotRequest
) -> Dict[str, Any]:
    """Return multi-well correlation section data with selective curve loading, SSOT basis compliance, and adaptive min-max decimation."""
    try:
        from quick_pp.plotter.plotter import update_fluid_contacts

        preset_key = str(req.preset or "fluid").strip().lower()
        if preset_key not in _SECTION_PRESET_CURVES:
            preset_key = "fluid"

        requested_curves: set[str] = (
            {str(c).strip().lower() for c in req.curves if str(c).strip()}
            if req.curves
            else set(_SECTION_PRESET_CURVES[preset_key])
        )
        # Always allow base phit/swt/bvo aliases when fluid/reservoir/composite requested
        if "bvo" in requested_curves or "bvoh" in requested_curves:
            requested_curves.update({"phi", "sw"})

        # Resolve SSOT porosity-saturation basis contract
        basis_contract = _resolve_project_basis_contract(project_id, req.basis)
        eff_basis = basis_contract.basis  # 'total' or 'effective'
        phi_col_name, sw_col_name = _basis_curve_names(
            eff_basis
        )  # ('PHIT','SWT') or ('PHIE','SWE')

        proj_summary = get_project_summary(project_id)
        target_wells = [w["name"] for w in proj_summary.get("wells", [])]
        if req.well_names:
            allowed_w = {str(w).strip() for w in req.well_names if str(w).strip()}
            if allowed_w:
                target_wells = [w for w in target_wells if w in allowed_w]
        if not target_wells:
            raise ValueError("No wells found or remaining after filters.")

        allowed_zones = (
            {str(z).strip() for z in req.zones if str(z).strip()} if req.zones else None
        )
        req_blocks = getattr(req, "fault_blocks", None)
        req_systems = getattr(req, "pressure_systems", None)

        max_pts = max(100, int(req.max_points_per_well))
        wells_payload: List[Dict[str, Any]] = []
        skipped_no_tvd_wells: List[str] = []
        all_zones_set: set[str] = set()
        global_min_tvd = float("inf")
        global_max_tvd = float("-inf")
        global_min_md = float("inf")
        global_max_md = float("-inf")
        qaqc_target_curve = str(req.qaqc_curve or "GR").strip().upper() or "GR"
        qaqc_lens_key = str(req.qaqc_lens or "norm").strip().lower() or "norm"

        def _clean_float_list(series_in: pd.Series, decimals: int = 4) -> list:
            s_num = pd.to_numeric(series_in, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            return [
                round(float(x), decimals) if pd.notna(x) else None
                for x in s_num.tolist()
            ]

        def _first_present(
            df_in: pd.DataFrame, candidates: Tuple[str, ...]
        ) -> Optional[str]:
            for cand in candidates:
                if cand in df_in.columns and df_in[cand].notna().any():
                    return cand
            return None

        with get_db() as session:
            try:
                proj = db_objects.Project.load(session, project_id=project_id)
            except Exception:
                proj = None

            for wn in target_wells:
                full_well_ref_df = _get_merged_dataframe_sync(project_id, wn)
                if (
                    full_well_ref_df is None
                    or full_well_ref_df.empty
                    or "DEPTH" not in full_well_ref_df.columns
                ):
                    continue

                anc: Dict[str, Any] = {}
                if proj is not None:
                    try:
                        anc = (
                            proj.get_well_ancillary_data(
                                resolve_db_well_name(project_id, wn)
                            )
                            or {}
                        )
                    except Exception:
                        anc = {}

                # Extract formation tops once
                tops_raw = anc.get("formation_tops")
                if isinstance(tops_raw, pd.DataFrame):
                    tops_list = (
                        tops_raw.to_dict(orient="records") if not tops_raw.empty else []
                    )
                elif isinstance(tops_raw, list):
                    tops_list = tops_raw
                else:
                    tops_list = []

                wdf = full_well_ref_df.sort_values("DEPTH").reset_index(drop=True)
                # Populate ZONES from formation tops if missing
                if "ZONES" not in wdf.columns or not wdf["ZONES"].notna().any():
                    if tops_list:
                        wdf = wdf.copy()
                        wdf["ZONES"] = pd.NA
                        for top in tops_list:
                            try:
                                top_depth = float(top.get("depth"))
                                top_name = str(top.get("name")).strip()
                            except Exception:
                                continue
                            if not top_name:
                                continue
                            nearest_idx = (wdf["DEPTH"] - top_depth).abs().idxmin()
                            wdf.at[nearest_idx, "ZONES"] = top_name
                        wdf["ZONES"] = wdf["ZONES"].ffill().bfill()
                if "ZONES" not in wdf.columns:
                    wdf = wdf.copy()
                    wdf["ZONES"] = "ALL"
                else:
                    wdf = wdf.copy()
                    wdf["ZONES"] = (
                        wdf["ZONES"]
                        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
                        .fillna("ALL")
                        .astype(str)
                    )

                # Apply optional server-side filters
                if req.min_depth is not None:
                    wdf = wdf[wdf["DEPTH"] >= float(req.min_depth)]
                if req.max_depth is not None:
                    wdf = wdf[wdf["DEPTH"] <= float(req.max_depth)]
                if allowed_zones:
                    wdf = wdf[wdf["ZONES"].isin(allowed_zones)]
                if req_blocks or req_systems:
                    wdf = _filter_df_by_block_and_system(
                        wdf, fault_blocks=req_blocks, pressure_systems=req_systems
                    )
                if wdf.empty:
                    continue

                wdf_sorted = wdf.reset_index(drop=True)
                md_full = pd.to_numeric(wdf_sorted["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )

                surveys_df = (
                    anc.get("well_surveys")
                    if "well_surveys" in anc
                    else anc.get("directional_surveys")
                )
                if isinstance(surveys_df, list):
                    surveys_df = pd.DataFrame(surveys_df)

                tvd_full = _resolve_well_tvd_array(md_full, wdf_sorted, surveys_df)
                has_tvd = bool(np.isfinite(tvd_full).sum() >= 2)
                if not has_tvd:
                    skipped_no_tvd_wells.append(wn)
                    if not req.include_md_only:
                        continue

                wdf_sorted["TVD"] = tvd_full if has_tvd else np.nan
                wdf_sorted["TVDSS"] = tvd_full if has_tvd else np.nan

                # Extract wellhead coordinates if available in summary/header
                well_meta = next(
                    (
                        item
                        for item in proj_summary.get("wells", [])
                        if item.get("name") == wn
                    ),
                    {},
                )
                surf_x = (
                    well_meta.get("surface_x")
                    or well_meta.get("x")
                    or well_meta.get("lon")
                )
                surf_y = (
                    well_meta.get("surface_y")
                    or well_meta.get("y")
                    or well_meta.get("lat")
                )

                # --- Selective curve resolution (only compute curves needed by preset) ---
                need_phi = bool(
                    requested_curves.intersection({"phi", "phit", "bvo", "bvoh"})
                )
                need_sw = bool(requested_curves.intersection({"sw", "swt", "bvo"}))
                need_shf = bool(requested_curves.intersection({"shf", "bvoh"}))
                need_bvo = bool(requested_curves.intersection({"bvo", "bvoh"}))

                # Resolve porosity strictly honoring SSOT basis (PHIT for total, PHIE for effective)
                phit_s = pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                phi_s = pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                if need_phi:
                    if eff_basis == "effective":
                        if (
                            "PHIE" in wdf_sorted.columns
                            and wdf_sorted["PHIE"].notna().any()
                        ):
                            phi_s = pd.to_numeric(
                                wdf_sorted["PHIE"], errors="coerce"
                            ).clip(0.0, 0.5)
                        # Keep PHIT available for total-basis reference if present
                        if (
                            "PHIT" in wdf_sorted.columns
                            and wdf_sorted["PHIT"].notna().any()
                        ):
                            phit_s = pd.to_numeric(
                                wdf_sorted["PHIT"], errors="coerce"
                            ).clip(0.0, 0.5)
                        else:
                            phit_s = phi_s
                    else:
                        for c in ("PHIT", "CPORE", "POROSITY", "POR"):
                            if c in wdf_sorted.columns and wdf_sorted[c].notna().any():
                                phit_s = phit_s.combine_first(
                                    pd.to_numeric(wdf_sorted[c], errors="coerce").clip(
                                        0.0, 0.5
                                    )
                                )
                        if phit_s.isna().all():
                            if (
                                "RHOB" in wdf_sorted.columns
                                and wdf_sorted["RHOB"].notna().any()
                            ):
                                rhob_s_tmp = pd.to_numeric(
                                    wdf_sorted["RHOB"], errors="coerce"
                                )
                                phit_s = ((2.65 - rhob_s_tmp) / 1.65).clip(0.0, 0.45)
                            elif (
                                "NPHI" in wdf_sorted.columns
                                and wdf_sorted["NPHI"].notna().any()
                            ):
                                phit_s = pd.to_numeric(
                                    wdf_sorted["NPHI"], errors="coerce"
                                ).clip(0.0, 0.45)
                        phi_s = phit_s

                # Resolve water saturation strictly honoring SSOT basis (never cross-pair PHIE/SWT or PHIT/SWE)
                swt_s = pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                sw_s = pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                if need_sw:
                    if eff_basis == "effective":
                        for c in ("SWE", "SWE_INDONESIAN", "SWE_SIMANDOUX"):
                            if c in wdf_sorted.columns and wdf_sorted[c].notna().any():
                                sw_s = sw_s.combine_first(
                                    pd.to_numeric(wdf_sorted[c], errors="coerce").clip(
                                        0.0, 1.0
                                    )
                                )
                        if (
                            "SWT" in wdf_sorted.columns
                            and wdf_sorted["SWT"].notna().any()
                        ):
                            swt_s = pd.to_numeric(
                                wdf_sorted["SWT"], errors="coerce"
                            ).clip(0.0, 1.0)
                        else:
                            swt_s = sw_s
                    else:
                        for c in ("SWT", "SW", "SWT_WS", "SWT_ARCHIE", "SWT_WAXMAN"):
                            if c in wdf_sorted.columns and wdf_sorted[c].notna().any():
                                swt_s = swt_s.combine_first(
                                    pd.to_numeric(wdf_sorted[c], errors="coerce").clip(
                                        0.0, 1.0
                                    )
                                )
                        if (
                            swt_s.isna().all()
                            and all(
                                c in wdf_sorted.columns for c in ("SWE", "PHIE", "PHIT")
                            )
                            and wdf_sorted["SWE"].notna().any()
                        ):
                            swt_s = pd.Series(
                                swt_from_swe(
                                    pd.to_numeric(
                                        wdf_sorted["SWE"], errors="coerce"
                                    ).to_numpy(dtype=float),
                                    pd.to_numeric(
                                        wdf_sorted["PHIT"], errors="coerce"
                                    ).to_numpy(dtype=float),
                                    pd.to_numeric(
                                        wdf_sorted["PHIE"], errors="coerce"
                                    ).to_numpy(dtype=float),
                                ),
                                index=wdf_sorted.index,
                                dtype=float,
                            )
                        if swt_s.isna().all():
                            rt_col_fb = _first_present(
                                wdf_sorted,
                                tuple(
                                    Config.CANONICAL_CURVE_ALIASES.get(
                                        "RT",
                                        (
                                            "RT",
                                            "RD",
                                            "RDEP",
                                            "RDEEP",
                                            "LLD",
                                            "RILD",
                                            "RESD",
                                            "ILD",
                                        ),
                                    )
                                ),
                            )
                            if rt_col_fb and phit_s.notna().any():
                                rt_s_tmp = pd.to_numeric(
                                    wdf_sorted[rt_col_fb], errors="coerce"
                                ).clip(lower=0.1)
                                swt_s = np.sqrt(
                                    0.05 / (rt_s_tmp * (phit_s.clip(lower=0.01) ** 2))
                                ).clip(0.02, 1.0)
                        sw_s = swt_s

                shf_s = (
                    pd.to_numeric(wdf_sorted["SHF"], errors="coerce").clip(0.0, 1.0)
                    if (
                        need_shf
                        and "SHF" in wdf_sorted.columns
                        and wdf_sorted["SHF"].notna().any()
                    )
                    else pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                )

                bvo_s = (
                    (phi_s * (1.0 - sw_s)).clip(0.0, 1.0)
                    if need_bvo
                    else pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                )
                bvoh_s = (
                    (phi_s * (1.0 - shf_s)).clip(0.0, 1.0)
                    if (need_bvo and shf_s.notna().any())
                    else pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                )

                # Fluid typing flags
                gas_flag_s = pd.Series(0, index=wdf_sorted.index, dtype=int)
                oil_flag_s = pd.Series(0, index=wdf_sorted.index, dtype=int)
                if "gas_flag" in requested_curves or "bvo" in requested_curves:
                    if (
                        "GAS_FLAG" in wdf_sorted.columns
                        and wdf_sorted["GAS_FLAG"].notna().any()
                    ):
                        gas_flag_s = (
                            pd.to_numeric(wdf_sorted["GAS_FLAG"], errors="coerce")
                            .fillna(0)
                            .astype(int)
                        )
                    elif (
                        "FLUID_TYPE" in wdf_sorted.columns
                        and wdf_sorted["FLUID_TYPE"].notna().any()
                    ):
                        gas_flag_s = (
                            wdf_sorted["FLUID_TYPE"].astype(str).str.upper() == "GAS"
                        ).astype(int)
                    elif (
                        "VGAS" in wdf_sorted.columns
                        and wdf_sorted["VGAS"].notna().any()
                    ):
                        gas_flag_s = (
                            pd.to_numeric(wdf_sorted["VGAS"], errors="coerce").fillna(
                                0.0
                            )
                            > 0.01
                        ).astype(int)
                if "oil_flag" in requested_curves or "bvo" in requested_curves:
                    if (
                        "OIL_FLAG" in wdf_sorted.columns
                        and wdf_sorted["OIL_FLAG"].notna().any()
                    ):
                        oil_flag_s = (
                            pd.to_numeric(wdf_sorted["OIL_FLAG"], errors="coerce")
                            .fillna(0)
                            .astype(int)
                        )
                    elif (
                        "FLUID_TYPE" in wdf_sorted.columns
                        and wdf_sorted["FLUID_TYPE"].notna().any()
                    ):
                        oil_flag_s = (
                            wdf_sorted["FLUID_TYPE"].astype(str).str.upper() == "OIL"
                        ).astype(int)
                    elif (
                        "VOIL" in wdf_sorted.columns
                        and wdf_sorted["VOIL"].notna().any()
                    ):
                        oil_flag_s = (
                            pd.to_numeric(wdf_sorted["VOIL"], errors="coerce").fillna(
                                0.0
                            )
                            > 0.01
                        ).astype(int)

                # Ancillary extraction (contacts, tops, perforations, core, pressure tests)
                contacts_raw = anc.get("fluid_contacts")
                contacts_list = (
                    contacts_raw.to_dict(orient="records")
                    if isinstance(contacts_raw, pd.DataFrame) and not contacts_raw.empty
                    else (contacts_raw if isinstance(contacts_raw, list) else [])
                )
                contact_items: List[Dict[str, Any]] = []
                contact_dict_tvd: Dict[str, float] = {}
                ancillary_mds: List[float] = []
                for c in contacts_list:
                    c_depth = c.get("depth")
                    if c_depth is None or pd.isna(c_depth):
                        continue
                    c_md = float(c_depth)
                    c_type = (
                        str(
                            c.get("contact_type")
                            or c.get("type")
                            or c.get("name")
                            or "CONTACT"
                        )
                        .strip()
                        .upper()
                    )
                    contact_items.append(
                        {"type": c_type, "name": c_type, "depth": round(c_md, 2)}
                    )
                    ancillary_mds.append(c_md)

                top_items: List[Dict[str, Any]] = []
                top_base_mds: List[Optional[float]] = []
                for t in tops_list:
                    t_depth = t.get("depth")
                    if t_depth is None or pd.isna(t_depth):
                        continue
                    t_md = float(t_depth)
                    t_name = str(t.get("name") or "").strip()
                    if not t_name:
                        continue
                    t_base_raw = t.get("base_depth")
                    t_base_md = (
                        float(t_base_raw)
                        if t_base_raw is not None and not pd.isna(t_base_raw)
                        else None
                    )
                    t_fb = (
                        str(t.get("fault_block")).strip()
                        if t.get("fault_block") is not None
                        and not pd.isna(t.get("fault_block"))
                        and str(t.get("fault_block")).strip()
                        else None
                    )
                    t_ps = (
                        str(t.get("pressure_system")).strip()
                        if t.get("pressure_system") is not None
                        and not pd.isna(t.get("pressure_system"))
                        and str(t.get("pressure_system")).strip()
                        else None
                    )
                    top_entry: Dict[str, Any] = {
                        "name": t_name,
                        "depth": round(t_md, 2),
                    }
                    if t_base_md is not None:
                        top_entry["base_depth"] = round(t_base_md, 2)
                    if t_fb is not None:
                        top_entry["fault_block"] = t_fb
                    if t_ps is not None:
                        top_entry["pressure_system"] = t_ps
                    top_items.append(top_entry)
                    top_base_mds.append(t_base_md)
                    ancillary_mds.append(t_md)
                    if t_base_md is not None:
                        ancillary_mds.append(t_base_md)
                    all_zones_set.add(t_name)

                perfs_raw = anc.get("perforations")
                perfs_list = (
                    perfs_raw.to_dict(orient="records")
                    if isinstance(perfs_raw, pd.DataFrame) and not perfs_raw.empty
                    else (perfs_raw if isinstance(perfs_raw, list) else [])
                )
                perf_items: List[Dict[str, Any]] = []
                for p_idx, p in enumerate(perfs_list):
                    p_top = p.get("top")
                    p_bot = p.get("bottom", p_top)
                    if p_top is None or pd.isna(p_top):
                        continue
                    t_md = float(p_top)
                    b_md = (
                        float(p_bot)
                        if (p_bot is not None and not pd.isna(p_bot))
                        else t_md
                    )
                    if b_md < t_md:
                        t_md, b_md = b_md, t_md
                    perf_items.append(
                        {
                            "name": str(p.get("name") or f"Perf-{p_idx + 1}").strip(),
                            "top": round(t_md, 2),
                            "bottom": round(b_md, 2),
                            "description": str(p.get("description") or "").strip(),
                        }
                    )
                    ancillary_mds.extend((t_md, b_md))

                # Optional preset-relevant core_samples & pressure_tests markers
                core_marker_items: List[Dict[str, Any]] = []
                if req.include_markers and preset_key in (
                    "reservoir",
                    "composite",
                    "geological",
                ):
                    cs_raw = anc.get("core_samples")
                    cs_list = (
                        cs_raw.to_dict(orient="records")
                        if isinstance(cs_raw, pd.DataFrame) and not cs_raw.empty
                        else (cs_raw if isinstance(cs_raw, list) else [])
                    )
                    for cs in cs_list:
                        d_val = cs.get("depth")
                        if d_val is None or pd.isna(d_val):
                            continue
                        c_md = float(d_val)
                        poro_v = (
                            cs.get("porosity")
                            if cs.get("porosity") is not None
                            else cs.get("cpore")
                        )
                        perm_v = (
                            cs.get("permeability")
                            if cs.get("permeability") is not None
                            else cs.get("cperm")
                        )
                        p_num = (
                            float(poro_v)
                            if poro_v is not None and not pd.isna(poro_v)
                            else None
                        )
                        k_num = (
                            float(perm_v)
                            if perm_v is not None and not pd.isna(perm_v)
                            else None
                        )
                        if p_num is not None and p_num > 1.0:
                            p_num = p_num / 100.0
                        if p_num is None and k_num is None:
                            continue
                        core_marker_items.append(
                            {
                                "sample": str(
                                    cs.get("sample_name") or cs.get("sample") or ""
                                ).strip(),
                                "depth": round(c_md, 2),
                                "cpore": round(p_num, 4) if p_num is not None else None,
                                "cperm": round(k_num, 3) if k_num is not None else None,
                            }
                        )
                        ancillary_mds.append(c_md)

                pressure_marker_items: List[Dict[str, Any]] = []
                if req.include_markers and preset_key in ("fluid", "composite"):
                    pt_raw = anc.get("pressure_tests")
                    pt_list = (
                        pt_raw.to_dict(orient="records")
                        if isinstance(pt_raw, pd.DataFrame) and not pt_raw.empty
                        else (pt_raw if isinstance(pt_raw, list) else [])
                    )
                    for pt in pt_list:
                        d_val = (
                            pt.get("depth")
                            if pt.get("depth") is not None
                            else pt.get("md")
                        )
                        if d_val is None or pd.isna(d_val):
                            continue
                        p_md = float(d_val)
                        pres_v = (
                            pt.get("pressure")
                            if pt.get("pressure") is not None
                            else pt.get("formation_pressure")
                        )
                        mob_v = pt.get("mobility")
                        pressure_marker_items.append(
                            {
                                "depth": round(p_md, 2),
                                "pressure": round(float(pres_v), 2)
                                if pres_v is not None and not pd.isna(pres_v)
                                else None,
                                "mobility": round(float(mob_v), 2)
                                if mob_v is not None and not pd.isna(mob_v)
                                else None,
                                "fluid_type": str(pt.get("fluid_type") or "")
                                .strip()
                                .upper()
                                or None,
                                "test_quality": str(
                                    pt.get("test_quality") or ""
                                ).strip()
                                or None,
                            }
                        )
                        ancillary_mds.append(p_md)

                # Single batch MD -> TVD resolution for all ancillary markers
                if has_tvd and ancillary_mds:
                    ancillary_tvd_arr = _resolve_well_tvd_array(
                        np.asarray(ancillary_mds, dtype=float),
                        full_well_ref_df,
                        surveys_df,
                    )
                    ancillary_tvd = iter(ancillary_tvd_arr)
                    for item in contact_items:
                        v = next(ancillary_tvd)
                        item["tvd"] = round(float(v), 2) if np.isfinite(v) else None
                        if item["tvd"] is not None:
                            contact_dict_tvd[item["name"]] = item["tvd"]
                    for item, b_md in zip(top_items, top_base_mds, strict=False):
                        v = next(ancillary_tvd)
                        item["tvd"] = round(float(v), 2) if np.isfinite(v) else None
                        if b_md is not None:
                            vb = next(ancillary_tvd)
                            item["base_tvd"] = (
                                round(float(vb), 2) if np.isfinite(vb) else None
                            )
                    for item in perf_items:
                        t_tvd = next(ancillary_tvd)
                        b_tvd = next(ancillary_tvd)
                        t_v = float(t_tvd) if np.isfinite(t_tvd) else None
                        b_v = float(b_tvd) if np.isfinite(b_tvd) else None
                        if t_v is not None and b_v is not None and b_v < t_v:
                            t_v, b_v = b_v, t_v
                        item["top_tvd"] = round(t_v, 2) if t_v is not None else None
                        item["bottom_tvd"] = round(b_v, 2) if b_v is not None else None
                    for item in core_marker_items:
                        v = next(ancillary_tvd)
                        item["tvd"] = round(float(v), 2) if np.isfinite(v) else None
                    for item in pressure_marker_items:
                        v = next(ancillary_tvd)
                        item["tvd"] = round(float(v), 2) if np.isfinite(v) else None
                else:
                    for item in contact_items:
                        item["tvd"] = None
                    for item in top_items:
                        item["tvd"] = None
                        if "base_depth" in item:
                            item["base_tvd"] = None
                    for item in perf_items:
                        item["top_tvd"] = None
                        item["bottom_tvd"] = None
                    for item in core_marker_items:
                        item["tvd"] = None
                    for item in pressure_marker_items:
                        item["tvd"] = None

                top_items.sort(key=lambda x: x["depth"])
                perf_items.sort(key=lambda x: (x["top"], x["bottom"]))

                # Compute fluid_flag only when fluid preset requires it
                wdf_sorted["PHIT"] = phit_s
                wdf_sorted["SWT"] = swt_s
                wdf_sorted["PHI_BASIS"] = phi_s
                wdf_sorted["SW_BASIS"] = sw_s
                wdf_sorted["BVO"] = bvo_s
                wdf_sorted["BVOH"] = bvoh_s
                wdf_sorted["GAS_FLAG"] = gas_flag_s
                wdf_sorted["OIL_FLAG"] = oil_flag_s
                if has_tvd and "fluid_flag" in requested_curves:
                    try:
                        wdf_sorted = update_fluid_contacts(wdf_sorted, contact_dict_tvd)
                    except Exception:
                        wdf_sorted["FLUID_FLAG"] = -1
                else:
                    wdf_sorted["FLUID_FLAG"] = -1

                # Depth bounds & KPIs computed on full-resolution well data before decimation
                valid_md = md_full[np.isfinite(md_full)]
                w_min_md = float(np.min(valid_md)) if len(valid_md) > 0 else 0.0
                w_max_md = float(np.max(valid_md)) if len(valid_md) > 0 else 1000.0
                global_min_md = min(global_min_md, w_min_md)
                global_max_md = max(global_max_md, w_max_md)

                w_min_tvd: Optional[float] = None
                w_max_tvd: Optional[float] = None
                if has_tvd:
                    valid_tvd = tvd_full[np.isfinite(tvd_full)]
                    w_min_tvd = float(np.min(valid_tvd)) if len(valid_tvd) > 0 else 0.0
                    w_max_tvd = (
                        float(np.max(valid_tvd)) if len(valid_tvd) > 0 else 1000.0
                    )
                    global_min_tvd = min(global_min_tvd, w_min_tvd)
                    global_max_tvd = max(global_max_tvd, w_max_tvd)

                # Cumulative HCPV (basis-invariant: PHIT*(1-SWT) == PHIE*(1-SWE))
                cum_hcpv = 0.0
                depth_axis_kpi = tvd_full if has_tvd else md_full
                if need_bvo:
                    valid_bvo = bvo_s.notna() & np.isfinite(depth_axis_kpi)
                    if valid_bvo.sum() >= 2:
                        d_v = depth_axis_kpi[valid_bvo.to_numpy()]
                        bvo_v = bvo_s.to_numpy(dtype=float)[valid_bvo.to_numpy()]
                        dd = np.clip(np.diff(d_v, prepend=d_v[0]), 0.0, 2.0)
                        cum_hcpv = float(np.nansum(bvo_v * dd))

                # Reservoir quality KPIs (avg phi, kh, badhole %)
                avg_phi = (
                    round(float(phi_s.dropna().mean()), 4)
                    if need_phi and phi_s.notna().any()
                    else None
                )
                perm_col = _first_present(wdf_sorted, ("PERM_TRANS", "PERM", "K"))
                cum_kh: Optional[float] = None
                if perm_col and (
                    "perm" in requested_curves or "perm_trans" in requested_curves
                ):
                    k_vals = pd.to_numeric(wdf_sorted[perm_col], errors="coerce").clip(
                        lower=0.0
                    )
                    valid_k = k_vals.notna() & np.isfinite(depth_axis_kpi)
                    if valid_k.sum() >= 2:
                        dk = np.clip(
                            np.diff(
                                depth_axis_kpi[valid_k.to_numpy()],
                                prepend=depth_axis_kpi[valid_k.to_numpy()][0],
                            ),
                            0.0,
                            2.0,
                        )
                        cum_kh = round(
                            float(
                                np.nansum(
                                    k_vals.to_numpy(dtype=float)[valid_k.to_numpy()]
                                    * dk
                                )
                            ),
                            1,
                        )

                badhole_col = _first_present(
                    wdf_sorted, ("BADHOLE_FLAG", "BADHOLE", "BH_FLAG")
                )
                badhole_pct: Optional[float] = None
                if badhole_col:
                    bh_arr = pd.to_numeric(
                        wdf_sorted[badhole_col], errors="coerce"
                    ).fillna(0.0)
                    badhole_pct = round(float((bh_arr > 0.5).mean() * 100.0), 1)

                # Structural top reservoir depth
                res_mask = (
                    (phi_s >= 0.06)
                    if need_phi
                    else pd.Series(False, index=wdf_sorted.index)
                )
                top_res_tvd: Optional[float] = None
                if has_tvd:
                    rm_tvd = res_mask & np.isfinite(tvd_full)
                    if rm_tvd.any():
                        top_res_tvd = float(np.min(tvd_full[rm_tvd.to_numpy()]))
                    elif top_items and top_items[0].get("tvd") is not None:
                        top_res_tvd = float(top_items[0]["tvd"])
                    else:
                        top_res_tvd = w_min_tvd

                rm_md = res_mask & np.isfinite(md_full)
                if rm_md.any():
                    top_res_md = float(np.min(md_full[rm_md.to_numpy()]))
                elif top_items:
                    top_res_md = float(top_items[0]["depth"])
                else:
                    top_res_md = w_min_md

                for z_val in wdf_sorted["ZONES"].dropna().unique():
                    z_str = str(z_val).strip()
                    if z_str and z_str != "ALL":
                        all_zones_set.add(z_str)

                # Trim empty unlogged margins while preserving tops
                eval_mask = phi_s.notna() | sw_s.notna() | shf_s.notna()
                for c_check in (
                    "GR",
                    "GR_EDTC",
                    "SGR",
                    "RT",
                    "RHOB",
                    "NPHI",
                    "PERM",
                    "PERM_TRANS",
                    "VCLAY",
                    "VSH",
                    "ROCK_FLAG",
                    "VCOAL",
                    "V_COAL",
                ):
                    if c_check in wdf_sorted.columns:
                        eval_mask = eval_mask | wdf_sorted[c_check].notna()
                sub = wdf_sorted
                # Apply Tier-2 viewport depth windowing (per-well or global TVDSS) before decimation
                win_bounds: Optional[Tuple[float, float]] = None
                win_axis_use = (
                    "tvd"
                    if (str(req.window_axis or "tvd").lower() == "tvd" and has_tvd)
                    else "md"
                )
                if req.per_well_windows and wn in req.per_well_windows:
                    pair = req.per_well_windows[wn]
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        try:
                            lo_w, hi_w = float(pair[0]), float(pair[1])
                            if math.isfinite(lo_w) and math.isfinite(hi_w):
                                win_bounds = (min(lo_w, hi_w), max(lo_w, hi_w))
                        except Exception:
                            win_bounds = None
                elif has_tvd and (req.min_tvd is not None or req.max_tvd is not None):
                    lo_w = float(req.min_tvd) if req.min_tvd is not None else -1e12
                    hi_w = float(req.max_tvd) if req.max_tvd is not None else 1e12
                    win_bounds = (min(lo_w, hi_w), max(lo_w, hi_w))
                    win_axis_use = "tvd"

                if win_bounds is not None:
                    axis_series = tvd_full if win_axis_use == "tvd" else md_full
                    win_mask = (
                        np.isfinite(axis_series)
                        & (axis_series >= win_bounds[0])
                        & (axis_series <= win_bounds[1])
                    )
                    if win_mask.any():
                        sub = wdf_sorted.loc[win_mask].reset_index(drop=True)
                    else:
                        sub = wdf_sorted.iloc[0:0].reset_index(drop=True)
                elif eval_mask.any():
                    eval_mds = md_full[eval_mask.to_numpy()]
                    min_eval_md = float(np.nanmin(eval_mds))
                    max_eval_md = float(np.nanmax(eval_mds))
                    if top_items:
                        min_eval_md = min(
                            min_eval_md, min(float(t["depth"]) for t in top_items)
                        )
                        max_eval_md = max(
                            max_eval_md, max(float(t["depth"]) for t in top_items)
                        )
                    trim_mask = (md_full >= (min_eval_md - 25.0)) & (
                        md_full <= (max_eval_md + 25.0)
                    )
                    if trim_mask.sum() >= 20:
                        sub = wdf_sorted.loc[trim_mask].reset_index(drop=True)

                raw_row_count = int(len(sub))

                # Resolve VCOAL once (before decimation so thin coal seams are preserved)
                vcoal_series_full: Optional[pd.Series] = None
                if "vcoal" in requested_curves and len(sub) > 0:
                    vcoal_col = _first_present(
                        sub, ("VCOAL", "V_COAL", "COAL", "VCOAL_FINAL")
                    )
                    if vcoal_col:
                        vcoal_series_full = pd.to_numeric(
                            sub[vcoal_col], errors="coerce"
                        ).fillna(0.0)
                    else:
                        coal_mask_v, _ = coal_flagging_from_df(
                            sub,
                            rhob_threshold=2.05,
                            nphi_threshold=0.35,
                            window_size=41,
                            trend_factor=0.0,
                            buffer_pts=0,
                            bridge_gap=0,
                            adaptive_shoulder=False,
                        )
                        vcoal_series_full = coal_mask_v.astype(float)

                # Multi-curve adaptive min-max envelope decimation (preserves thin beds, peaks across active preset curves, and zone transitions)
                is_downsampled = False
                if len(sub) > max_pts:
                    is_downsampled = True
                    env_arrays: List[np.ndarray] = []
                    gr_c_tmp = _first_present(sub, ("GR", "GR_EDTC", "SGR", "GAMMA"))
                    if preset_key == "geological":
                        if gr_c_tmp:
                            env_arrays.append(
                                pd.to_numeric(sub[gr_c_tmp], errors="coerce").to_numpy(
                                    dtype=float
                                )
                            )
                        rhob_c_tmp = _first_present(
                            sub, ("RHOB", "RHOZ", "ZDEN", "DEN")
                        )
                        if rhob_c_tmp:
                            env_arrays.append(
                                pd.to_numeric(
                                    sub[rhob_c_tmp], errors="coerce"
                                ).to_numpy(dtype=float)
                            )
                        nphi_c_tmp = _first_present(
                            sub, ("NPHI", "TNPH", "NPOR", "NEU")
                        )
                        if nphi_c_tmp:
                            env_arrays.append(
                                pd.to_numeric(
                                    sub[nphi_c_tmp], errors="coerce"
                                ).to_numpy(dtype=float)
                            )
                        rt_c_geo = _first_present(
                            sub,
                            ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD", "RESD", "ILD"),
                        )
                        if rt_c_geo:
                            rt_pos_geo = pd.to_numeric(
                                sub[rt_c_geo], errors="coerce"
                            ).clip(lower=1e-3)
                            env_arrays.append(
                                np.log10(rt_pos_geo.to_numpy(dtype=float))
                            )
                    elif preset_key == "fluid":
                        if "BVO" in sub.columns:
                            env_arrays.append(
                                pd.to_numeric(sub["BVO"], errors="coerce").to_numpy(
                                    dtype=float
                                )
                            )
                        rt_c_tmp = _first_present(
                            sub,
                            ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD", "RESD", "ILD"),
                        )
                        if rt_c_tmp:
                            rt_pos = pd.to_numeric(sub[rt_c_tmp], errors="coerce").clip(
                                lower=1e-3
                            )
                            env_arrays.append(np.log10(rt_pos.to_numpy(dtype=float)))
                        if gr_c_tmp:
                            env_arrays.append(
                                pd.to_numeric(sub[gr_c_tmp], errors="coerce").to_numpy(
                                    dtype=float
                                )
                            )
                    elif preset_key == "reservoir":
                        if "PHI_BASIS" in sub.columns:
                            env_arrays.append(
                                pd.to_numeric(
                                    sub["PHI_BASIS"], errors="coerce"
                                ).to_numpy(dtype=float)
                            )
                        k_c_tmp = _first_present(sub, ("PERM_TRANS", "PERM", "K"))
                        if k_c_tmp:
                            k_pos = pd.to_numeric(sub[k_c_tmp], errors="coerce").clip(
                                lower=1e-4
                            )
                            env_arrays.append(np.log10(k_pos.to_numpy(dtype=float)))
                        if gr_c_tmp:
                            env_arrays.append(
                                pd.to_numeric(sub[gr_c_tmp], errors="coerce").to_numpy(
                                    dtype=float
                                )
                            )
                    elif preset_key == "qaqc":
                        from quick_pp.app.backend.api.v1.routers.conditioning_audit import (
                            resolve_overlay_curve_names,
                        )

                        if qaqc_target_curve in sub.columns:
                            env_arrays.append(
                                pd.to_numeric(
                                    sub[qaqc_target_curve], errors="coerce"
                                ).to_numpy(dtype=float)
                            )
                        ov_map = resolve_overlay_curve_names(
                            qaqc_target_curve, list(sub.columns)
                        )
                        lens_col_map = {
                            "norm": ov_map["norm_curve"],
                            "env_corr": ov_map["corr_curve"],
                            "env_delta": ov_map["corr_curve"],
                            "bh_recon": ov_map["bh_recon_curve"],
                            "imputation": ov_map["imp_curve"],
                        }
                        lens_c_tmp = (
                            lens_col_map.get(qaqc_lens_key) or ov_map["norm_curve"]
                        )
                        if lens_c_tmp and lens_c_tmp in sub.columns:
                            env_arrays.append(
                                pd.to_numeric(
                                    sub[lens_c_tmp], errors="coerce"
                                ).to_numpy(dtype=float)
                            )
                    else:
                        # composite
                        if "BVO" in sub.columns:
                            env_arrays.append(
                                pd.to_numeric(sub["BVO"], errors="coerce").to_numpy(
                                    dtype=float
                                )
                            )
                        if gr_c_tmp:
                            env_arrays.append(
                                pd.to_numeric(sub[gr_c_tmp], errors="coerce").to_numpy(
                                    dtype=float
                                )
                            )
                        rt_c_tmp = _first_present(
                            sub,
                            ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD", "RESD", "ILD"),
                        )
                        if rt_c_tmp:
                            rt_pos = pd.to_numeric(sub[rt_c_tmp], errors="coerce").clip(
                                lower=1e-3
                            )
                            env_arrays.append(np.log10(rt_pos.to_numpy(dtype=float)))

                    preserve_mask = np.zeros(len(sub), dtype=bool)
                    if vcoal_series_full is not None:
                        preserve_mask |= vcoal_series_full.to_numpy(dtype=float) > 0.05
                    if "BVO" in sub.columns and need_bvo:
                        bvo_np = (
                            pd.to_numeric(sub["BVO"], errors="coerce")
                            .fillna(0.0)
                            .to_numpy(dtype=float)
                        )
                        preserve_mask |= bvo_np > 0.005

                    keep_idx = _envelope_downsample_indices(
                        len(sub),
                        max_pts,
                        env_arrays,
                        zone_values=sub["ZONES"].to_numpy(),
                        preserve_mask=preserve_mask,
                    )
                    sub = sub.iloc[keep_idx].reset_index(drop=True)
                    if vcoal_series_full is not None:
                        vcoal_series_full = vcoal_series_full.iloc[
                            keep_idx
                        ].reset_index(drop=True)

                # Build well payload with only requested curves
                tvdss_clean_list = (
                    _clean_float_list(sub["TVD"], 2) if has_tvd else [None] * len(sub)
                )
                date_info = _resolve_well_date_info(project_id, wn, proj)
                well_entry: Dict[str, Any] = {
                    "well_name": wn,
                    "has_tvd": has_tvd,
                    "raw_row_count": raw_row_count,
                    "returned_row_count": int(len(sub)),
                    "is_downsampled": is_downsampled,
                    "spud_date": date_info["spud_date"],
                    "log_date": date_info["log_date"],
                    "well_date": date_info["well_date"],
                    "well_date_source": date_info["well_date_source"],
                    "well_date_iso": date_info["well_date_iso"],
                    "surface_x": float(surf_x)
                    if surf_x is not None and pd.notna(surf_x)
                    else None,
                    "surface_y": float(surf_y)
                    if surf_y is not None and pd.notna(surf_y)
                    else None,
                    "min_md": round(w_min_md, 2),
                    "max_md": round(w_max_md, 2),
                    "min_tvd": round(w_min_tvd, 2) if w_min_tvd is not None else None,
                    "max_tvd": round(w_max_tvd, 2) if w_max_tvd is not None else None,
                    "top_reservoir_md": round(top_res_md, 2),
                    "top_reservoir_tvd": round(top_res_tvd, 2)
                    if top_res_tvd is not None
                    else None,
                    "cum_hcpv": round(cum_hcpv, 3),
                    "avg_phi": avg_phi,
                    "cum_kh": cum_kh,
                    "badhole_pct": badhole_pct,
                    "contacts": contact_items,
                    "tops": top_items,
                    "perforations": perf_items,
                    "core_samples": core_marker_items,
                    "pressure_tests": pressure_marker_items,
                    "depths": _clean_float_list(sub["DEPTH"], 2),
                    "tvd": tvdss_clean_list,
                    "tvdss": tvdss_clean_list,
                    "zones": sub["ZONES"].fillna("ALL").astype(str).tolist(),
                }

                # Attach requested curve series cleanly
                if "gr" in requested_curves:
                    gr_col = _first_present(sub, ("GR", "GR_EDTC", "SGR", "GAMMA"))
                    well_entry["gr"] = (
                        _clean_float_list(sub[gr_col], 2)
                        if gr_col
                        else [None] * len(sub)
                    )
                if "vcoal" in requested_curves:
                    well_entry["vcoal"] = (
                        _clean_float_list(vcoal_series_full, 4)
                        if vcoal_series_full is not None
                        else [None] * len(sub)
                    )
                if "vclay" in requested_curves:
                    vcl_col = _first_present(sub, ("VCLAY", "VSH", "VSHALE"))
                    well_entry["vclay"] = (
                        _clean_float_list(
                            pd.to_numeric(sub[vcl_col], errors="coerce").clip(0.0, 1.0),
                            4,
                        )
                        if vcl_col
                        else [None] * len(sub)
                    )
                if "nphi" in requested_curves:
                    nphi_col = _first_present(sub, ("NPHI", "TNPH", "NPOR", "NEU"))
                    well_entry["nphi"] = (
                        _clean_float_list(sub[nphi_col], 4)
                        if nphi_col
                        else [None] * len(sub)
                    )
                if "rhob" in requested_curves:
                    rhob_col = _first_present(sub, ("RHOB", "RHOZ", "ZDEN", "DEN"))
                    well_entry["rhob"] = (
                        _clean_float_list(sub[rhob_col], 4)
                        if rhob_col
                        else [None] * len(sub)
                    )
                if "rt" in requested_curves:
                    rt_col = _first_present(
                        sub,
                        tuple(
                            Config.CANONICAL_CURVE_ALIASES.get(
                                "RT",
                                (
                                    "RT",
                                    "RD",
                                    "RDEP",
                                    "RDEEP",
                                    "LLD",
                                    "RILD",
                                    "RESD",
                                    "ILD",
                                ),
                            )
                        ),
                    )
                    well_entry["rt"] = (
                        _clean_float_list(sub[rt_col], 3)
                        if rt_col
                        else [None] * len(sub)
                    )
                if "badhole" in requested_curves:
                    bh_c = _first_present(sub, ("BADHOLE_FLAG", "BADHOLE", "BH_FLAG"))
                    well_entry["badhole"] = (
                        [
                            1 if (pd.notna(x) and float(x) > 0.5) else 0
                            for x in pd.to_numeric(sub[bh_c], errors="coerce").tolist()
                        ]
                        if bh_c
                        else [0] * len(sub)
                    )
                if "qaqc_raw" in requested_curves or "qaqc_norm" in requested_curves:
                    from quick_pp.app.backend.api.v1.routers.conditioning_audit import (
                        extract_well_section_qaqc_lens,
                    )

                    lens_payload = extract_well_section_qaqc_lens(
                        sub,
                        qaqc_target_curve,
                        lens=qaqc_lens_key,
                        use_imputed=bool(req.use_imputed_logs),
                        use_env_corrected=bool(req.use_env_corrected),
                        use_bh_recon=bool(req.use_bh_recon),
                        use_normalized=bool(req.use_normalized_logs),
                    )
                    well_entry.update(lens_payload)
                if need_phi:
                    well_entry["phi"] = _clean_float_list(sub["PHI_BASIS"], 4)
                    well_entry["phit"] = _clean_float_list(sub["PHIT"], 4)
                if need_sw:
                    well_entry["sw"] = _clean_float_list(sub["SW_BASIS"], 4)
                    well_entry["swt"] = _clean_float_list(sub["SWT"], 4)
                if need_shf:
                    well_entry["shf"] = (
                        _clean_float_list(sub["SHF"], 4)
                        if "SHF" in sub.columns
                        else [None] * len(sub)
                    )
                if need_bvo:
                    well_entry["bvo"] = _clean_float_list(sub["BVO"], 4)
                    well_entry["bvg"] = (
                        _clean_float_list(sub["BVG"], 4)
                        if "BVG" in sub.columns
                        else [0.0] * len(sub)
                    )
                    well_entry["bvo_pure"] = (
                        _clean_float_list(sub["BVO_PURE"], 4)
                        if "BVO_PURE" in sub.columns
                        else _clean_float_list(sub["BVO"], 4)
                    )
                    well_entry["bvoh"] = _clean_float_list(sub["BVOH"], 4)
                if "perm" in requested_curves:
                    p_col = _first_present(sub, ("PERM", "K"))
                    well_entry["perm"] = (
                        _clean_float_list(sub[p_col], 3) if p_col else [None] * len(sub)
                    )
                if "perm_trans" in requested_curves:
                    pt_col = _first_present(sub, ("PERM_TRANS",))
                    well_entry["perm_trans"] = (
                        _clean_float_list(sub[pt_col], 3)
                        if pt_col
                        else [None] * len(sub)
                    )
                if "rock_flag" in requested_curves:
                    rf_col = _first_present(
                        sub, ("ROCK_FLAG", "DRT", "RT_PRED", "FACIES")
                    )
                    well_entry["rock_flag"] = (
                        [
                            int(round(float(x))) if pd.notna(x) else None
                            for x in pd.to_numeric(
                                sub[rf_col], errors="coerce"
                            ).tolist()
                        ]
                        if rf_col
                        else [None] * len(sub)
                    )
                if "net_res" in requested_curves:
                    nr_col = _first_present(
                        sub, ("RES_FLAG", "NET_RES", "NET_RESERVOIR")
                    )
                    well_entry["net_res"] = (
                        [
                            1 if (pd.notna(x) and float(x) > 0.5) else 0
                            for x in pd.to_numeric(
                                sub[nr_col], errors="coerce"
                            ).tolist()
                        ]
                        if nr_col
                        else [0] * len(sub)
                    )
                if "net_pay" in requested_curves:
                    np_col = _first_present(sub, ("PAY_FLAG", "NET_PAY"))
                    well_entry["net_pay"] = (
                        [
                            1 if (pd.notna(x) and float(x) > 0.5) else 0
                            for x in pd.to_numeric(
                                sub[np_col], errors="coerce"
                            ).tolist()
                        ]
                        if np_col
                        else [0] * len(sub)
                    )
                if "gas_flag" in requested_curves or need_bvo:
                    well_entry["gas_flag"] = [
                        int(x) if pd.notna(x) else 0 for x in sub["GAS_FLAG"].tolist()
                    ]
                if "oil_flag" in requested_curves or need_bvo:
                    well_entry["oil_flag"] = [
                        int(x) if pd.notna(x) else 0 for x in sub["OIL_FLAG"].tolist()
                    ]
                if "fluid_flag" in requested_curves:
                    well_entry["fluid_flag"] = [
                        int(x) if pd.notna(x) else -1
                        for x in sub["FLUID_FLAG"].tolist()
                    ]

                wells_payload.append(well_entry)

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "preset": preset_key,
                "basis": eff_basis,
                "phi_curve": phi_col_name,
                "sw_curve": sw_col_name,
                "min_md": round(global_min_md, 2)
                if math.isfinite(global_min_md)
                else 0.0,
                "max_md": round(global_max_md, 2)
                if math.isfinite(global_max_md)
                else 1000.0,
                "min_tvd": round(global_min_tvd, 2)
                if math.isfinite(global_min_tvd)
                else 0.0,
                "max_tvd": round(global_max_tvd, 2)
                if math.isfinite(global_max_tvd)
                else 1000.0,
                "available_zones": sorted(all_zones_set),
                "wells": wells_payload,
                "skipped_no_tvd_wells": skipped_no_tvd_wells,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Well section computation failed: {e}"
        ) from e


ENV_QC_OUTPUT_CURVES = ("GR", "NPHI", "RHOB", "PEF", "RT", "DT")


ENV_QC_SUFFIXES = ("_ENV_CORR", "_CORR_DELTA", "_SIGMA", "_QC_CONF", "_QC_STATUS")


ENV_QC_SHARED_COLS = (
    "ENV_QC_REASON",
    "HOLE_SEVERITY",
    "ENV_TEMP_C",
    "ENV_BS",
    "ENV_RM",
    "ENV_RMF",
    "ENV_RW",
    "INVASION_FLAG",
    "INVASION_PROFILE",
    "RXO_EST",
    "DI_EST",
)


def _evaluate_env_qc_assertions(
    df: pd.DataFrame,
    corr_df: pd.DataFrame,
    vendor_detected: Optional[Dict[str, List[str]]] = None,
    skip_curves: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """Run automated physical and diagnostic QC checks on borehole environmental corrections."""
    assertions: List[Dict[str, str]] = []
    skip_norm = {str(c).strip().upper() for c in (skip_curves or ()) if c}
    raw_rhob = (
        pd.to_numeric(df["RHOB"], errors="coerce") if "RHOB" in df.columns else None
    )
    non_coal_mask = (
        (raw_rhob >= 1.80) & (raw_rhob <= 3.05)
        if raw_rhob is not None
        else pd.Series(True, index=corr_df.index)
    )

    if "RHOB_ENV_CORR" in corr_df.columns:
        rhob_c = pd.to_numeric(corr_df["RHOB_ENV_CORR"], errors="coerce")
        valid = rhob_c.notna() & non_coal_mask
        nv = int(valid.sum())
        if nv > 0:
            oob = int(((rhob_c[valid] < 1.80) | (rhob_c[valid] > 3.05)).sum())
            pct = (oob / nv) * 100.0
            status = "pass" if oob == 0 else ("warn" if pct <= 2.0 else "fail")
            assertions.append(
                {
                    "id": "rhob_bounds",
                    "label": "RHOB_ENV_CORR physical bounds (1.80–3.05 g/cc)",
                    "status": status,
                    "detail": (
                        f"All {nv} non-coal samples within range."
                        if oob == 0
                        else f"{oob}/{nv} ({pct:.1f}%) non-coal samples outside [1.80, 3.05] g/cc."
                    ),
                }
            )

    if "NPHI_ENV_CORR" in corr_df.columns:
        nphi_c = pd.to_numeric(corr_df["NPHI_ENV_CORR"], errors="coerce")
        valid = nphi_c.notna() & non_coal_mask
        nv = int(valid.sum())
        if nv > 0:
            oob = int(((nphi_c[valid] < -0.05) | (nphi_c[valid] > 0.60)).sum())
            pct = (oob / nv) * 100.0
            status = "pass" if oob == 0 else ("warn" if pct <= 2.0 else "fail")
            assertions.append(
                {
                    "id": "nphi_bounds",
                    "label": "NPHI_ENV_CORR physical bounds (-0.05–0.60 v/v)",
                    "status": status,
                    "detail": (
                        f"All {nv} non-coal samples within range."
                        if oob == 0
                        else f"{oob}/{nv} ({pct:.1f}%) non-coal samples outside [-0.05, 0.60] v/v."
                    ),
                }
            )

    if (
        "NPHI_CORR_DELTA" in corr_df.columns
        and "NPHI" not in skip_norm
        and "CALI" in df.columns
        and "BS" in corr_df.columns
    ):
        cali = pd.to_numeric(df["CALI"], errors="coerce")
        bs = pd.to_numeric(corr_df["BS"], errors="coerce")
        dnphi = pd.to_numeric(corr_df["NPHI_CORR_DELTA"], errors="coerce")
        enlarged = ((cali - bs) > 0.5) & dnphi.notna()
        ne = int(enlarged.sum())
        if ne > 0:
            mean_d = float(dnphi[enlarged].mean())
            status = "pass" if mean_d <= 0.015 else "warn"
            assertions.append(
                {
                    "id": "nphi_enlarged_dir",
                    "label": "NPHI shift direction in enlarged hole",
                    "status": status,
                    "detail": f"Mean ΔNPHI = {mean_d:+.4f} v/v across {ne} enlarged-hole samples (CALI − BS > 0.5 in).",
                }
            )

    if (
        "GR_CORR_DELTA" in corr_df.columns
        and "GR" not in skip_norm
        and "CALI" in df.columns
        and "BS" in corr_df.columns
    ):
        cali = pd.to_numeric(df["CALI"], errors="coerce")
        bs = pd.to_numeric(corr_df["BS"], errors="coerce")
        dgr = pd.to_numeric(corr_df["GR_CORR_DELTA"], errors="coerce")
        enlarged = ((cali - bs) > 0.5) & dgr.notna()
        ne = int(enlarged.sum())
        if ne > 0:
            mean_d = float(dgr[enlarged].mean())
            assertions.append(
                {
                    "id": "gr_enlarged_dir",
                    "label": "GR borehole shift in enlarged hole",
                    "status": "pass",
                    "detail": f"Mean ΔGR = {mean_d:+.2f} API across {ne} enlarged-hole samples (positive = mud attenuation restored; negative = KCl subtraction).",
                }
            )

    if "ENV_QC_REASON" in corr_df.columns and "PEF_ENV_CORR" in corr_df.columns:
        reason = (
            pd.to_numeric(corr_df["ENV_QC_REASON"], errors="coerce")
            .fillna(0)
            .astype(np.int64)
        )
        barite_hits = int(((reason & 2048) > 0).sum())
        if barite_hits > 0:
            assertions.append(
                {
                    "id": "barite_pef",
                    "label": "Barite / high-PEF invalidation",
                    "status": "warn",
                    "detail": f"PEF masked to NaN (status=2) on {barite_hits} sample(s) due to barite mud or PEF > 10 b/e⁻; auto-excluded from mineral solver.",
                }
            )
        else:
            assertions.append(
                {
                    "id": "barite_pef",
                    "label": "Barite / high-PEF invalidation",
                    "status": "pass",
                    "detail": "No barite or extreme PEF (>10 b/e⁻) contamination flagged.",
                }
            )

    unskipped_vendor = {
        k: v for k, v in (vendor_detected or {}).items() if k not in skip_norm
    }
    if unskipped_vendor:
        desc = ", ".join(
            f"{k} ({'/'.join(v)})" for k, v in sorted(unskipped_vendor.items())
        )
        assertions.append(
            {
                "id": "vendor_double_corr",
                "label": "Vendor pre-correction double-correction check",
                "status": "warn",
                "detail": f"Probable vendor-corrected curve(s) not skipped: {desc}. Add to Skip Curves if already environmentally corrected.",
            }
        )
    else:
        assertions.append(
            {
                "id": "vendor_double_corr",
                "label": "Vendor pre-correction double-correction check",
                "status": "pass",
                "detail": "No unskipped vendor-corrected curve mnemonics detected.",
            }
        )

    return assertions
