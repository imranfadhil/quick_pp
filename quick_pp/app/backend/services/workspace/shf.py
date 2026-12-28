"""Workspace compute submodule: shf."""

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

from quick_pp.app.backend.services.ancillary import _canonical_well_token
from quick_pp.app.backend.services.database import (
    get_project_poro_sat_basis,
    resolve_db_well_name,
)
from quick_pp.app.backend.services.provenance import (
    compute_qc_counts,
    record_project_calc_provenance,
)
from quick_pp.app.backend.services.rock_typing import _compute_fzi_data_sync
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.core_analysis import (
    CHOO_SWB_MIN,
    auto_cuddy_params,
    auto_j_params,
    auto_skelt_harrison_params,
    bootstrap_j_band,
    calc_pseudo_j,
    choo_iso_swb_curves,
    cuddy_func,
    fit_pseudo_j_params,
    inv_power_law_func,
    j_fit_residual_by_group,
    leverett_j,
    skelt_harrison_func,
    sw_shf_choo,
    sw_shf_cuddy,
    sw_shf_leverett_j,
    sw_shf_pseudo_j,
    sw_skelt_harrison,
)
from quick_pp.database import objects as db_objects
from quick_pp.rock_type import rock_typing

from ._common import (
    SCAL_CYCLE_KEYS,
    SCAL_METHOD_KEYS,
    _eval_drt_indicator_scalar_or_array,
    _eval_swirr_scalar_from_config,
    _expand_shf_zone_group_maps,
    _filter_fzi_data_by_wells,
    _get_filtered_well_df,
    _load_multi_well_dfs,
    _normalize_scal_choice_set,
    _normalize_scal_cycle,
    _normalize_scal_id_key,
    _normalize_scal_method,
    _resolve_project_basis_contract,
    _resolve_scal_fluid_system,
    _resolve_scal_sample_zone,
    _resolve_well_tvd_array,
    _save_curves_to_well,
    _update_in_memory_well_cache,
)
from ._schemas import WorkspaceShfRequest

router = APIRouter()
logger = logging.getLogger(__name__)


def _lookup_shf_compartment_value(
    val_map: Optional[Dict[str, Any]],
    zn: str,
    fb: Optional[str] = None,
    ps: Optional[str] = None,
) -> Any:
    """Resolve an FWL/GOC/fluid-system override by most-specific compartment key first."""
    if not val_map:
        return None
    fb_c = (
        str(fb).strip()
        if (fb is not None and not pd.isna(fb) and str(fb).strip())
        else ""
    )
    ps_c = (
        str(ps).strip()
        if (ps is not None and not pd.isna(ps) and str(ps).strip())
        else ""
    )
    zn_c = str(zn or "").strip()
    candidates: List[str] = []
    if fb_c and ps_c:
        candidates.append(f"{fb_c} · {ps_c}")
    if fb_c and zn_c:
        candidates.append(f"{fb_c}::{zn_c}")
        candidates.append(f"{fb_c} · {zn_c}")
    if ps_c:
        candidates.append(ps_c)
    if zn_c:
        candidates.append(zn_c)
    if fb_c:
        candidates.append(fb_c)
    for cand in candidates:
        if cand in val_map:
            return val_map[cand]
    lower_map = {str(k).strip().upper(): v for k, v in val_map.items()}
    for cand in candidates:
        v = lower_map.get(cand.upper())
        if v is not None:
            return v
    return None


def _resolve_sample_3phase_props(
    tvd_f: float,
    eff_fwl: float,
    zone_fl_mode: str,
    eff_goc: Optional[float],
    gw: float,
    goil: float,
    ggas: float,
    ift_oil: float,
    ift_gas: float,
    use_fluid_typing: bool,
    gas_v: int,
    rho_v: Any,
) -> Tuple[float, float]:
    """Resolve effective hydrocarbon density & IFT at a single depth, supporting 2-phase and continuous 3-phase GOC."""
    if zone_fl_mode in (
        "gas_oil_water",
        "3phase",
        "3_phase",
        "oil_gas",
        "gas-oil-water",
    ):
        if eff_goc is not None and math.isfinite(eff_goc) and tvd_f < eff_goc:
            if eff_goc >= eff_fwl:
                return float(ggas), float(ift_gas)
            h_tot = max(eff_fwl - tvd_f, 1e-6)
            h_oil = eff_fwl - eff_goc
            h_gas = max(eff_goc - tvd_f, 0.0)
            eff_delta_rho = (h_oil * (gw - goil) + h_gas * (gw - ggas)) / h_tot
            return float(gw - eff_delta_rho), float(ift_gas)
        return float(goil), float(ift_oil)

    if zone_fl_mode in ("gas", "gas_water", "gas-water"):
        is_gas = True
    elif zone_fl_mode in ("oil", "oil_water", "oil-water"):
        is_gas = False
    else:
        is_gas = bool(use_fluid_typing) and (
            (gas_v == 1) or (pd.notna(rho_v) and 0.02 < float(rho_v) <= 0.40)
        )
    sample_ghc = float(ggas) if is_gas else float(goil)
    if bool(use_fluid_typing) and pd.notna(rho_v) and 0.05 <= float(rho_v) <= 0.95:
        sample_ghc = float(rho_v)
    sample_ift = float(ift_gas) if is_gas else float(ift_oil)
    return sample_ghc, sample_ift


def _sw_fit_entry(param: Dict[str, Any]) -> Dict[str, Any]:
    """Fit record for a Sw-domain Leverett-J fit, keeping the fitted Swr and its diagnostics."""
    entry: Dict[str, Any] = {
        "a": float(param["a"]),
        "b": float(param["b"]),
        "rmse": float(param["rmse"]),
        "r2": float(param.get("r2", 0.0)),
        "count": int(param.get("count", 0)),
        "swr": float(param.get("swr", 0.0) or 0.0),
    }
    for key in ("swr_lo", "swr_hi", "swr_prior"):
        if param.get(key) is not None:
            entry[key] = float(param[key])
    for key in ("swr_resolved", "swr_fixed"):
        if key in param:
            entry[key] = bool(param[key])
    if param.get("n_plugs") is not None:
        entry["n_plugs"] = int(param["n_plugs"])
    return entry


def _build_j_fit_qc(
    scal_df_fit: pd.DataFrame,
    fits_swn: Dict[str, Dict[str, float]],
    fit_scope: str,
    swirr_by_rt: Dict[str, float],
    ift: float,
    theta_deg: float,
    swirr_source: str,
    free_info: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[str]]:
    """Per-RT quality control for the Swn-domain Leverett-J fits.

    Reports support (points, plugs), bootstrap uncertainty, per-test-type bias and an extrapolated
    entry pressure ``Pd = a * sigma * |cos(theta)| / (C * sqrt(k/phi))`` where ``a`` is J at Swn = 1.
    ``Pd`` is the fit's extrapolated threshold, not a measured MICP/porous-plate entry pressure.
    """
    qc: Dict[str, Any] = {}
    warnings: List[str] = []
    cos_t = abs(math.cos(math.radians(theta_deg)))
    is_global = fit_scope == "global"
    keys = sorted(fits_swn.keys(), key=lambda k: (not str(k).isdigit(), str(k)))
    if is_global:
        keys = keys[:1]
    low_pd_pairs: List[Tuple[str, float, float]] = []
    for key in keys:
        fit = fits_swn[key]
        a_f, b_f = float(fit.get("a", 0.0)), abs(float(fit.get("b", 0.0)))
        if a_f <= 0 or b_f <= 0:
            continue
        if is_global:
            sub = scal_df_fit
        else:
            try:
                sub = scal_df_fit[scal_df_fit["ROCK_FLAG"] == int(key)]
            except ValueError:
                continue
        if sub.empty:
            continue
        label = "Global" if is_global else f"RT {key}"
        n_pts = int(len(sub))
        plug_col = "PLUG_ID" if "PLUG_ID" in sub.columns else None
        n_plugs = int(sub[plug_col].nunique()) if plug_col else n_pts
        swirr_rt = swirr_by_rt.get("_global" if is_global else str(key))
        if swirr_rt is None:
            swirr_rt = swirr_by_rt.get("_global")

        skp = None
        if "PERM" in sub.columns and "PHIT" in sub.columns:
            per_plug = (
                sub.groupby(plug_col)[["PERM", "PHIT"]].median()
                if plug_col
                else sub[["PERM", "PHIT"]]
            )
            ratio = (
                per_plug["PERM"].clip(lower=1e-6) / per_plug["PHIT"].clip(lower=1e-3)
            ).to_numpy(dtype=float)
            ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
            if ratio.size:
                skp = float(np.sqrt(np.median(ratio)))
        pd_psi = (
            a_f * ift * cos_t / (Config.LEVERETT_J_CONST * skp)
            if (skp and skp > 0)
            else None
        )

        band = bootstrap_j_band(sub, sat_col="SWN", cluster_col="PLUG_ID")
        methods = (
            j_fit_residual_by_group(sub, a_f, b_f, sat_col="SWN", group_col="TEST_TYPE")
            if "TEST_TYPE" in sub.columns
            else {}
        )
        finfo = free_info.get(str(key), {})
        entry = {
            "label": label,
            "count": n_pts,
            "n_plugs": n_plugs,
            "swirr": round(float(swirr_rt), 4) if swirr_rt is not None else None,
            "sqrt_k_phi": round(skp, 4) if skp else None,
            "j_entry": round(a_f, 4),
            "pd_extrapolated": round(float(pd_psi), 3) if pd_psi else None,
            "band": band,
            "methods": methods,
            "ordering_forced": bool(finfo.get("ordering_forced", False)),
            "a_free": finfo.get("a_free"),
            "b_free": finfo.get("b_free"),
        }
        qc[str(key)] = entry

        if n_plugs < 3:
            warnings.append(
                f"{label}: only {n_plugs} plug(s) / {n_pts} points; fit and uncertainty band are weakly supported."
            )
        elif n_pts < 8:
            warnings.append(
                f"{label}: only {n_pts} points; treat the curve as indicative."
            )
        if band and band["a_p95"] / max(band["a_p05"], 1e-6) > 2.0:
            warnings.append(
                f"{label}: J-entry 90% interval {band['a_p05']:.3g}-{band['a_p95']:.3g} is wider than 2x; collect or review plugs."
            )
        if entry["ordering_forced"]:
            warnings.append(
                f"{label}: non-crossing constraint moved the curve >25% from its independent fit "
                f"(free a={finfo.get('a_free')}, b={finfo.get('b_free')}); the data do not support the imposed RT ordering."
            )
        resid = {m: v for m, v in methods.items() if v["n"] >= 3}
        if len(resid) >= 2:
            meds = [v["median_ln_resid"] for v in resid.values()]
            if max(meds) - min(meds) > 0.5:
                detail = ", ".join(
                    f"{m} {v['median_ln_resid']:+.2f}" for m, v in resid.items()
                )
                warnings.append(
                    f"{label}: test types disagree by >0.5 ln(J) units ({detail}); consider fitting one method or excluding outliers."
                )
        if skp and pd_psi:
            low_pd_pairs.append((label, skp, float(pd_psi)))

    if not is_global and len(low_pd_pairs) >= 2:
        ordered = sorted(
            low_pd_pairs, key=lambda t: -t[1]
        )  # best (highest sqrt(k/phi)) first
        for (l1, _, p1), (l2, _, p2) in zip(ordered[:-1], ordered[1:], strict=False):
            if p2 < p1 * 0.9:
                warnings.append(
                    f"Extrapolated entry pressure of tighter {l2} ({p2:.3g}) is below {l1} ({p1:.3g}); check Pc normalisation or RT assignment."
                )
    if swirr_source != "poro_perm":
        warnings.append(
            "Swirr is taken as 0.96 x the lowest measured Sw of each plug; this underestimates Swirr when a test stopped before irreducible saturation (e.g. limited porous-plate pressure)."
        )
    return qc, warnings


def _build_pseudo_j_dataset(
    project_id: int,
    req: WorkspaceShfRequest,
    well_dfs: List[pd.DataFrame],
    proj_shf: Any,
    fwl_zone_map: Dict[str, float],
    highest_flag: Optional[int],
    allowed_zones_set: Optional[set[str]],
    min_d_filter: Optional[float],
    max_d_filter: Optional[float],
    conv: float,
    max_plot_points: int = 3500,
    fluid_zone_map: Optional[Dict[str, str]] = None,
    goc_zone_map: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Build log-derived Pseudo-J dataset strictly from PERM_TRANS and PHIE-SWE (or PHIT-SWT).

    Enforces core-calibrated PERM_TRANS permeability to avoid resistivity-derived permeability
    circularity. Returns filtered log DataFrame, downsampled plot payload, and diagnostic warnings.
    """
    pair = _resolve_project_basis_contract(
        project_id, getattr(req, "pseudo_j_pair", None)
    ).pseudo_j_pair
    form = (
        "height"
        if str(getattr(req, "pseudo_j_form", "leverett_pc") or "leverett_pc")
        .strip()
        .lower()
        in ("height", "simplified", "h_sqrt_k_phi")
        else "leverett_pc"
    )
    poro_candidates = (
        ("PHIE", "PHIE_EFF") if pair == "phie_swe" else ("PHIT", "POROSITY", "POR")
    )
    sw_candidates = (
        ("SWE", "SWE_WS", "SWE_ARCHIE")
        if pair == "phie_swe"
        else ("SWT", "SW", "SW_WS", "SW_ARCHIE")
    )
    poro_label = "PHIE" if pair == "phie_swe" else "PHIT"
    sw_label = "SWE" if pair == "phie_swe" else "SWT"

    vsh_max = float(getattr(req, "pseudo_j_vsh_max", 0.45))
    phi_min = float(getattr(req, "pseudo_j_phi_min", 0.03))
    perm_min = float(getattr(req, "pseudo_j_perm_min", 0.01))
    sw_min = float(getattr(req, "pseudo_j_sw_min", 0.03))
    sw_max = float(getattr(req, "pseudo_j_sw_max", 0.92))
    h_min = max(float(getattr(req, "pseudo_j_h_min", 0.5)), 1e-4)

    rows: List[Dict[str, Any]] = []
    warnings: List[str] = []
    wells_missing_perm_trans: List[str] = []
    wells_missing_poro: List[str] = []
    wells_missing_sw: List[str] = []
    wells_with_valid_inputs = 0

    for w_df in well_dfs:
        if w_df.empty or "DEPTH" not in w_df.columns:
            continue
        wn = str(w_df["WELL_NAME"].iloc[0])
        w_sorted = w_df.sort_values("DEPTH").reset_index(drop=True)
        md_arr = pd.to_numeric(w_sorted["DEPTH"], errors="coerce").to_numpy(dtype=float)

        anc_w: Dict[str, Any] = {}
        if proj_shf is not None:
            try:
                anc_w = (
                    proj_shf.get_well_ancillary_data(
                        resolve_db_well_name(project_id, wn)
                    )
                    or {}
                )
            except Exception:
                anc_w = {}

        surveys_df = (
            anc_w.get("well_surveys")
            if "well_surveys" in anc_w
            else anc_w.get("directional_surveys")
        )
        if isinstance(surveys_df, list):
            surveys_df = pd.DataFrame(surveys_df)

        tvd_arr_w = _resolve_well_tvd_array(md_arr, w_sorted, surveys_df)
        if np.isfinite(tvd_arr_w).sum() < 2:
            continue

        # Strictly require PERM_TRANS (Step 4 Perm Transform) — never resistivity-derived PERM
        if "PERM_TRANS" not in w_sorted.columns:
            wells_missing_perm_trans.append(wn)
            continue
        k_s = pd.to_numeric(w_sorted["PERM_TRANS"], errors="coerce").where(
            lambda s: s > 0, np.nan
        )
        if not k_s.notna().any():
            wells_missing_perm_trans.append(wn)
            continue

        # Active porosity pair (PHIE or PHIT)
        p_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        for pcol in poro_candidates:
            if pcol in w_sorted.columns:
                ps = pd.to_numeric(w_sorted[pcol], errors="coerce").where(
                    lambda s: s > 0, np.nan
                )
                if ps.notna().any() and float(ps.median()) > 1.0:
                    ps = ps / 100.0
                p_s = p_s.combine_first(ps)
        if not p_s.notna().any():
            wells_missing_poro.append(wn)
            continue

        # Active saturation pair (SWE or SWT)
        sw_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        for scol in sw_candidates:
            if scol in w_sorted.columns:
                ss = pd.to_numeric(w_sorted[scol], errors="coerce")
                if ss.notna().any() and float(ss.median()) > 1.5:
                    ss = ss / 100.0
                sw_s = sw_s.combine_first(ss)
        if not sw_s.notna().any():
            wells_missing_sw.append(wn)
            continue

        wells_with_valid_inputs += 1

        # Optional VSHALE filter curve
        vsh_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        for vcol in ("VSHALE", "VSH", "VCLAY"):
            if vcol in w_sorted.columns:
                vsh_s = vsh_s.combine_first(
                    pd.to_numeric(w_sorted[vcol], errors="coerce")
                )

        # Optional SWIRR curve for Swn normalization
        swirr_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        if "SWIRR" in w_sorted.columns:
            swirr_s = pd.to_numeric(w_sorted["SWIRR"], errors="coerce")

        # Continuous rock flag
        rf_src = str(req.rock_flag_source or "").strip().lower()
        rf_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        if rf_src == "cutoff_only":
            rf_cols = ("ROCK_FLAG_CUTOFF", "ROCK_FLAG", "DRT")
        elif rf_src == "full_ml":
            rf_cols = ("ROCK_FLAG_ML", "ROCK_FLAG", "ROCK_FLAG_CUTOFF", "DRT")
        else:
            rf_cols = ("ROCK_FLAG", "ROCK_FLAG_ML", "ROCK_FLAG_CUTOFF", "DRT")
        for rcol in rf_cols:
            if rcol in w_sorted.columns:
                rs = pd.to_numeric(w_sorted[rcol], errors="coerce").where(
                    lambda s: s >= 1, np.nan
                )
                rf_s = rf_s.combine_first(rs)

        need_rf = rf_s.isna() & (p_s > 0) & (p_s < 1.0) & (k_s > 0)
        if need_rf.any():
            ind_v, hib_w, _ = _eval_drt_indicator_scalar_or_array(
                p_s[need_rf].to_numpy(dtype=float),
                k_s[need_rf].to_numpy(dtype=float),
                req.drt_method,
            )
            rf_calc = rock_typing(ind_v, cut_offs=req.cutoffs, higher_is_better=hib_w)
            rf_s.loc[need_rf] = pd.Series(
                np.asarray(rf_calc, dtype=float), index=w_sorted.index[need_rf]
            ).where(lambda s: s >= 1, np.nan)

        z_list_w = (
            w_sorted["ZONES"].fillna("Unknown").astype(str).tolist()
            if "ZONES" in w_sorted.columns
            else ["Unknown"] * len(w_sorted)
        )
        fb_list_w = (
            w_sorted["FAULT_BLOCK"]
            .where(w_sorted["FAULT_BLOCK"].notna(), None)
            .tolist()
            if "FAULT_BLOCK" in w_sorted.columns
            else [None] * len(w_sorted)
        )
        ps_list_w = (
            w_sorted["PRESSURE_SYSTEM"]
            .where(w_sorted["PRESSURE_SYSTEM"].notna(), None)
            .tolist()
            if "PRESSURE_SYSTEM" in w_sorted.columns
            else [None] * len(w_sorted)
        )

        # Zone-level FWL overrides from formation tops
        top_fwl_intervals: List[Tuple[float, float, float]] = []
        if fwl_zone_map:
            tops_raw_w = anc_w.get("formation_tops")
            if isinstance(tops_raw_w, pd.DataFrame) and not tops_raw_w.empty:
                t_recs = tops_raw_w.to_dict(orient="records")
            elif isinstance(tops_raw_w, list):
                t_recs = tops_raw_w
            else:
                t_recs = []
            u_depths = sorted(
                {
                    float(tr["depth"])
                    for tr in t_recs
                    if tr.get("depth") is not None and not pd.isna(tr.get("depth"))
                }
            )
            for tr in t_recs:
                tn = str(tr.get("name") or "").strip()
                td = tr.get("depth")
                if tn in fwl_zone_map and td is not None and not pd.isna(td):
                    td_f = float(td)
                    nxt_d = next(
                        (ud for ud in u_depths if ud > td_f + 0.5), float("inf")
                    )
                    top_fwl_intervals.append((td_f, nxt_d, fwl_zone_map[tn]))

        gas_flag_s_w = pd.Series(0, index=w_sorted.index, dtype=int)
        if "GAS_FLAG" in w_sorted.columns:
            gas_flag_s_w = (
                pd.to_numeric(w_sorted["GAS_FLAG"], errors="coerce")
                .fillna(0)
                .astype(int)
            )
        elif "FLUID_TYPE" in w_sorted.columns:
            gas_flag_s_w = (
                w_sorted["FLUID_TYPE"].astype(str).str.upper() == "GAS"
            ).astype(int)
        elif "VGAS" in w_sorted.columns:
            gas_flag_s_w = (
                pd.to_numeric(w_sorted["VGAS"], errors="coerce").fillna(0.0) > 0.01
            ).astype(int)

        rho_hc_s_w = (
            pd.to_numeric(w_sorted["RHO_HC"], errors="coerce")
            if "RHO_HC" in w_sorted.columns
            else pd.Series(np.nan, index=w_sorted.index, dtype=float)
        )

        for (
            md_v,
            tvd_v,
            p_v,
            k_v,
            sw_v,
            vsh_v,
            swirr_v,
            rf_v,
            zn_v,
            fb_v,
            ps_v,
            gas_v,
            rho_v,
        ) in zip(
            md_arr.tolist(),
            tvd_arr_w.tolist(),
            p_s.tolist(),
            k_s.tolist(),
            sw_s.tolist(),
            vsh_s.tolist(),
            swirr_s.tolist(),
            rf_s.tolist(),
            z_list_w,
            fb_list_w,
            ps_list_w,
            gas_flag_s_w.tolist(),
            rho_hc_s_w.tolist(),
            strict=False,
        ):
            if (
                md_v is None
                or pd.isna(md_v)
                or tvd_v is None
                or pd.isna(tvd_v)
                or p_v is None
                or pd.isna(p_v)
                or k_v is None
                or pd.isna(k_v)
                or sw_v is None
                or pd.isna(sw_v)
            ):
                continue
            md_f = float(md_v)
            tvd_f = float(tvd_v)
            p_f = float(p_v)
            k_f = float(k_v)
            sw_f = float(sw_v)
            if not (
                math.isfinite(md_f)
                and math.isfinite(tvd_f)
                and math.isfinite(p_f)
                and math.isfinite(k_f)
                and math.isfinite(sw_f)
            ):
                continue

            zn_clean = str(zn_v or "Unknown").strip()
            if allowed_zones_set is not None and zn_clean not in allowed_zones_set:
                continue
            if min_d_filter is not None and md_f < min_d_filter:
                continue
            if max_d_filter is not None and md_f > max_d_filter:
                continue

            if p_f < phi_min or p_f >= 1.0 or k_f < perm_min:
                continue
            if sw_f < sw_min or sw_f > sw_max:
                continue
            if vsh_v is not None and not pd.isna(vsh_v) and math.isfinite(float(vsh_v)):
                if float(vsh_v) > vsh_max:
                    continue

            rf_int_v = (
                int(round(float(rf_v)))
                if (
                    rf_v is not None
                    and not pd.isna(rf_v)
                    and math.isfinite(float(rf_v))
                )
                else 1
            )
            if rf_int_v < 1:
                rf_int_v = 1
            if highest_flag is not None and rf_int_v == highest_flag:
                continue

            eff_fwl = _lookup_shf_compartment_value(fwl_zone_map, zn_clean, fb_v, ps_v)
            if eff_fwl is None and top_fwl_intervals:
                for t_start, t_end, fwl_ov in top_fwl_intervals:
                    if t_start <= md_f < t_end:
                        eff_fwl = fwl_ov
                        break
            if eff_fwl is None:
                eff_fwl = float(req.fwl)

            h_f = eff_fwl - tvd_f
            if h_f < h_min:
                continue

            zone_fl_mode = (
                _lookup_shf_compartment_value(fluid_zone_map, zn_clean, fb_v, ps_v)
                or str(getattr(req, "fluid_system", "auto") or "auto").strip().lower()
            )
            eff_goc = _lookup_shf_compartment_value(goc_zone_map, zn_clean, fb_v, ps_v)
            if eff_goc is None and getattr(req, "goc", None) is not None:
                eff_goc = float(req.goc)
            sample_ghc, sample_ift = _resolve_sample_3phase_props(
                tvd_f=tvd_f,
                eff_fwl=eff_fwl,
                zone_fl_mode=zone_fl_mode,
                eff_goc=eff_goc,
                gw=float(req.gw),
                goil=float(req.ghc),
                ggas=float(getattr(req, "ggas", 0.15)),
                ift_oil=float(req.ift),
                ift_gas=float(getattr(req, "ift_gas", 70.0)),
                use_fluid_typing=bool(getattr(req, "use_fluid_typing", True)),
                gas_v=int(gas_v),
                rho_v=rho_v,
            )

            pc_f = float(h_f * max(float(req.gw) - sample_ghc, 1e-4) * conv)
            j_f = float(
                calc_pseudo_j(
                    depth=tvd_f,
                    fwl=eff_fwl,
                    perm=k_f,
                    poro=p_f,
                    gw=req.gw,
                    ghc=sample_ghc,
                    ift=sample_ift,
                    theta=req.theta,
                    unit=req.unit,
                    formulation=form,
                )
            )
            if not (math.isfinite(j_f) and j_f > 0.0):
                continue

            if (
                swirr_v is not None
                and not pd.isna(swirr_v)
                and math.isfinite(float(swirr_v))
            ):
                eff_swirr = float(np.clip(float(swirr_v), 0.01, 0.85))
            else:
                eff_swirr = float(
                    np.clip(
                        _eval_swirr_scalar_from_config(
                            p_f, k_f, rf_int_v, getattr(req, "swirr_config", None)
                        ),
                        0.01,
                        0.85,
                    )
                )
            swn_f = float(
                np.clip((sw_f - eff_swirr) / max(1.0 - eff_swirr, 0.05), 0.005, 0.995)
            )

            rows.append(
                {
                    "ROCK_FLAG": rf_int_v,
                    "J_PSEUDO": round(j_f, 5),
                    "PC": round(pc_f, 4),
                    "H": round(h_f, 3),
                    "SW": round(sw_f, 4),
                    "SWN": round(swn_f, 4),
                    "SWIRR_CALC": round(eff_swirr, 4),
                    "PORO": round(p_f, 4),
                    "PERM": round(k_f, 4),
                    "Well": wn,
                    "DEPTH": round(md_f, 2),
                    "TVD": round(tvd_f, 2),
                    "ZONE": zn_clean,
                }
            )

    if wells_missing_perm_trans:
        if (
            wells_with_valid_inputs == 0
            and not wells_missing_poro
            and not wells_missing_sw
        ):
            raise ValueError(
                "Pseudo-J requires core-calibrated PERM_TRANS (Step 4 Perm Transform) to avoid "
                "resistivity-derived permeability circularity. Run and save Step 4 Perm Transform "
                f"for the selected well(s) first (missing in: {', '.join(wells_missing_perm_trans)})."
            )
        warnings.append(
            f"Skipped well(s) missing PERM_TRANS: {', '.join(wells_missing_perm_trans)}."
        )
    if wells_missing_poro:
        if wells_with_valid_inputs == 0:
            alt_pair = "PHIT-SWT" if pair == "phie_swe" else "PHIE-SWE"
            raise ValueError(
                f"Pseudo-J ({poro_label}–{sw_label}) requires {poro_label}, which is missing in "
                f"{', '.join(wells_missing_poro)}. Compute {poro_label} or switch to {alt_pair}."
            )
        warnings.append(
            f"Skipped well(s) missing {poro_label}: {', '.join(wells_missing_poro)}."
        )
    if wells_missing_sw:
        if wells_with_valid_inputs == 0:
            alt_pair = "PHIT-SWT" if pair == "phie_swe" else "PHIE-SWE"
            raise ValueError(
                f"Pseudo-J ({poro_label}–{sw_label}) requires {sw_label}, which is missing in "
                f"{', '.join(wells_missing_sw)}. Compute {sw_label} in Saturation or switch to {alt_pair}."
            )
        warnings.append(
            f"Skipped well(s) missing {sw_label}: {', '.join(wells_missing_sw)}."
        )

    pseudo_df = pd.DataFrame(rows)
    if pseudo_df.empty:
        raise ValueError(
            f"No valid log points passed Pseudo-J filters ({poro_label}–{sw_label}, PERM_TRANS, "
            f"HAFWL ≥ {h_min}, Sw ∈ [{sw_min}, {sw_max}], Vsh ≤ {vsh_max}, φ ≥ {phi_min}). "
            "Check FWL depth (TVDSS) or relax log cutoffs."
        )

    # Stratified deterministic downsampling for fast interactive plotting
    if len(pseudo_df) > max_plot_points:
        sampled_parts = []
        n_groups = max(1, pseudo_df["ROCK_FLAG"].nunique())
        per_group_cap = max(250, max_plot_points // n_groups)
        for _, grp in pseudo_df.groupby("ROCK_FLAG"):
            if len(grp) > per_group_cap:
                idx_lin = np.linspace(0, len(grp) - 1, per_group_cap, dtype=int)
                sampled_parts.append(grp.iloc[idx_lin])
            else:
                sampled_parts.append(grp)
        plot_df = pd.concat(sampled_parts, ignore_index=True)
    else:
        plot_df = pseudo_df

    return {
        "df": pseudo_df,
        "plot_df": plot_df,
        "pair": pair,
        "formulation": form,
        "poro_col": poro_label,
        "sw_col": sw_label,
        "perm_col": "PERM_TRANS",
        "warnings": warnings,
    }


@router.post(
    "/shf/compute",
    summary="Compute Saturation Height Function (Leverett-J, Skelt-Harrison, Cuddy, or Log Pseudo-J) across project wells",
)
def workspace_shf_compute(project_id: int, req: WorkspaceShfRequest) -> Dict[str, Any]:
    """Compute SHF curves and SCAL or Log-Derived Pseudo-J capillary pressure fits across project wells."""
    try:
        raw_cal_src = (
            str(getattr(req, "calibration_source", "scal") or "scal").strip().lower()
        )
        if raw_cal_src in ("choo", "choo_shf", "choo_analytical"):
            calibration_source = "choo"
        elif raw_cal_src in ("pseudo_j", "pseudo-j", "pseudoj", "log"):
            calibration_source = "pseudo_j"
        else:
            calibration_source = "scal"
        choo_b0 = float(getattr(req, "choo_b0", 0.4) or 0.4)
        pseudo_j_form = (
            "height"
            if str(getattr(req, "pseudo_j_form", "leverett_pc") or "leverett_pc")
            .strip()
            .lower()
            in ("height", "simplified", "h_sqrt_k_phi")
            else "leverett_pc"
        )
        pseudo_j_pair = _resolve_project_basis_contract(
            project_id, getattr(req, "pseudo_j_pair", None)
        ).pseudo_j_pair
        model = str(req.model or "leverett_j").strip().lower()
        if calibration_source == "choo":
            model = "choo"
        elif calibration_source == "pseudo_j" or model not in (
            "leverett_j",
            "skelt_harrison",
            "cuddy",
        ):
            model = "leverett_j"

        fzi_data = _filter_fzi_data_by_wells(
            _compute_fzi_data_sync(project_id), req.well_names
        )
        phit_arr = np.asarray(fzi_data["phit"], dtype=float)
        perm_arr = np.asarray(fzi_data["perm"], dtype=float)
        rock_flags = fzi_data["rock_flags"]
        well_names = fzi_data["well_names"]
        depths = fzi_data["depths"]

        # If ROCK_FLAG not yet saved in wells, compute on the fly from req.cutoffs
        if not any(rf is not None for rf in rock_flags):
            valid_mask = (phit_arr > 0) & (phit_arr < 1.0) & (perm_arr > 0)
            vsh_raw_shf = fzi_data.get("vsh")
            vsh_arr_shf = (
                np.asarray(
                    [v if v is not None else np.nan for v in vsh_raw_shf], dtype=float
                )
                if vsh_raw_shf and len(vsh_raw_shf) == len(phit_arr)
                else np.full_like(phit_arr, np.nan, dtype=float)
            )
            ind_arr = np.full_like(phit_arr, np.nan, dtype=float)
            ind_vals, hib, _ = _eval_drt_indicator_scalar_or_array(
                phit_arr[valid_mask],
                perm_arr[valid_mask],
                req.drt_method,
                vsh=vsh_arr_shf[valid_mask],
            )
            ind_arr[valid_mask] = ind_vals
            rf_arr = rock_typing(ind_arr, cut_offs=req.cutoffs, higher_is_better=hib)
            rock_flags = [
                int(v) if not np.isnan(v) else None for v in np.asarray(rf_arr)
            ]

        valid_flags = sorted({int(rf) for rf in rock_flags if rf is not None})
        highest_flag = max(valid_flags) if len(valid_flags) > 1 else None
        reservoir_flags = [
            rf for rf in valid_flags if highest_flag is None or rf < highest_flag
        ] or ([1] if not valid_flags else valid_flags)

        conv = (
            0.433 * 3.28084
            if str(req.unit).strip().lower() in ("metric", "m")
            else 0.433
        )
        grad_psi = max((req.gw - req.ghc) * conv, 1e-4)

        # Extract core SCAL capillary pressure points across project wells
        swirr_cfg_dict = getattr(req, "swirr_config", None) or {}
        excl_plug_set = {
            str(pid).strip()
            for pid in (
                swirr_cfg_dict.get("excludedPlugIds")
                or swirr_cfg_dict.get("excluded_plug_ids")
                or []
            )
            if str(pid).strip()
        }
        excl_plug_set = set()
        for pid in (
            swirr_cfg_dict.get("excludedPlugIds")
            or swirr_cfg_dict.get("excluded_plug_ids")
            or []
        ):
            p_str = str(pid).strip()
            if p_str:
                excl_plug_set.add(p_str)
                if "::" in p_str:
                    excl_plug_set.add(p_str.replace("::", ":", 1))
                elif ":" in p_str:
                    excl_plug_set.add(p_str.replace(":", "::", 1))
        excl_pt_set = set()
        for ptid in (
            swirr_cfg_dict.get("excludedScalPointIds")
            or swirr_cfg_dict.get("excluded_scal_point_ids")
            or []
        ):
            pt_str = str(ptid).strip()
            if pt_str:
                excl_pt_set.add(pt_str)
                if pt_str.count("::") == 1 and ":" in pt_str.split("::")[0]:
                    p_part, idx_part = pt_str.split("::", 1)
                    excl_pt_set.add(f"{p_part.replace(':', '::', 1)}::{idx_part}")
        plug_rt_overrides: Dict[str, int] = {}
        for k_ov, v_ov in (
            swirr_cfg_dict.get("plugRtOverrides")
            or swirr_cfg_dict.get("plug_rt_overrides")
            or {}
        ).items():
            nk = _normalize_scal_id_key(k_ov)
            try:
                rv = int(v_ov)
                if nk and rv >= 1:
                    plug_rt_overrides[nk] = rv
            except (TypeError, ValueError):
                pass
        point_rt_overrides: Dict[str, int] = {}
        for k_ov, v_ov in (
            swirr_cfg_dict.get("pointRtOverrides")
            or swirr_cfg_dict.get("point_rt_overrides")
            or {}
        ).items():
            nk = _normalize_scal_id_key(k_ov)
            try:
                rv = int(v_ov)
                if nk and rv >= 1:
                    point_rt_overrides[nk] = rv
            except (TypeError, ValueError):
                pass
        plug_fluid_overrides: Dict[str, str] = {}
        for k_ov, v_ov in (
            swirr_cfg_dict.get("plugFluidOverrides")
            or swirr_cfg_dict.get("plug_fluid_overrides")
            or {}
        ).items():
            nk = _normalize_scal_id_key(k_ov)
            sv = str(v_ov or "").strip().lower()
            if nk and sv in ("micp", "air_brine", "lab_oil_brine", "reservoir"):
                plug_fluid_overrides[nk] = sv
        methods_filter = _normalize_scal_choice_set(
            swirr_cfg_dict.get("methods"),
            _normalize_scal_method,
            SCAL_METHOD_KEYS,
        )
        cycles_filter = _normalize_scal_choice_set(
            swirr_cfg_dict.get("cycles"),
            _normalize_scal_cycle,
            SCAL_CYCLE_KEYS,
        )
        raw_lab_ov = (
            getattr(req, "fluid_lab_overrides", None)
            if getattr(req, "fluid_lab_overrides", None) is not None
            else (
                getattr(req, "fluidLabOverrides", None)
                or swirr_cfg_dict.get("fluid_lab_overrides")
                or swirr_cfg_dict.get("fluidLabOverrides")
                or {}
            )
        )
        _valid_sys = {"micp", "air_brine", "lab_oil_brine", "reservoir"}
        norm_lab_ov: Dict[str, Dict[str, float]] = {}
        for sys_k, sys_v in (raw_lab_ov or {}).items():
            sk = str(sys_k or "").strip().lower()
            if sk in _valid_sys and isinstance(sys_v, dict):
                entry_ov: Dict[str, float] = {}
                ift_raw = sys_v.get("ift_lab", sys_v.get("iftLab"))
                if ift_raw is not None:
                    try:
                        entry_ov["ift_lab"] = float(ift_raw)
                    except (TypeError, ValueError):
                        pass
                theta_raw = sys_v.get("theta_lab", sys_v.get("thetaLab"))
                if theta_raw is not None:
                    try:
                        entry_ov["theta_lab"] = float(theta_raw)
                    except (TypeError, ValueError):
                        pass
                if entry_ov:
                    norm_lab_ov[sk] = entry_ov
        fit_scope = (
            str(
                getattr(req, "fitScope", None)
                or getattr(req, "fit_scope", "per_rt")
                or "per_rt"
            )
            .strip()
            .lower()
        )
        if fit_scope not in ("global", "per_rt"):
            fit_scope = "per_rt"
        allowed_zones_set = (
            {str(z).strip() for z in req.zones if str(z).strip()} if req.zones else None
        )
        min_d_filter = float(req.min_depth) if req.min_depth is not None else None
        max_d_filter = float(req.max_depth) if req.max_depth is not None else None
        core_rows: List[Dict[str, Any]] = []
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            allowed_wn_tokens = (
                {
                    _canonical_well_token(w)
                    for w in req.well_names
                    if _canonical_well_token(w)
                }
                if req.well_names
                else None
            )
            for wn in proj.get_well_names():
                if (
                    allowed_wn_tokens
                    and _canonical_well_token(wn) not in allowed_wn_tokens
                ):
                    continue
                try:
                    anc = proj.get_well_ancillary_data(wn)
                except Exception:
                    continue
                core_data = (anc or {}).get("core_data") or {}
                well_df_cache: Optional[pd.DataFrame] = None
                for sname, sample in core_data.items():
                    if (
                        f"{wn}::{sname}" in excl_plug_set
                        or f"{wn}:{sname}" in excl_plug_set
                    ):
                        continue
                    pc_df = sample.get("pc")
                    if pc_df is None or pc_df.empty:
                        continue
                    s_depth = float(sample.get("depth") or 0.0)
                    if (
                        min_d_filter is not None
                        and s_depth > 0
                        and s_depth < min_d_filter
                    ):
                        continue
                    if (
                        max_d_filter is not None
                        and s_depth > 0
                        and s_depth > max_d_filter
                    ):
                        continue
                    meas = sample.get("measurements")
                    cperm = None
                    cpore = None
                    s_raw_depth = s_depth
                    if (
                        isinstance(meas, pd.DataFrame)
                        and not meas.empty
                        and "property" in meas.columns
                    ):
                        perm_r = meas[
                            meas["property"]
                            .astype(str)
                            .str.upper()
                            .isin(["CPERM", "PERM", "PERMEABILITY"])
                        ]
                        phit_r = meas[
                            meas["property"]
                            .astype(str)
                            .str.upper()
                            .isin(["CPORE", "POR", "POROSITY"])
                        ]
                        raw_d_r = meas[
                            meas["property"]
                            .astype(str)
                            .str.upper()
                            .isin(["RAW_DEPTH", "CORE_DEPTH_RAW"])
                        ]
                        if not perm_r.empty and pd.notna(perm_r["value"].iloc[0]):
                            cperm = float(perm_r["value"].iloc[0])
                        if not phit_r.empty and pd.notna(phit_r["value"].iloc[0]):
                            cpore = float(phit_r["value"].iloc[0])
                        if not raw_d_r.empty and pd.notna(raw_d_r["value"].iloc[0]):
                            s_raw_depth = float(raw_d_r["value"].iloc[0])

                    # Fallback 1: check companion RCA core sample in this well by sister sample name (e.g. 1A -> 1)
                    # or nearest depth (matching against both shifted depth and RAW_DEPTH / CORE_DEPTH_RAW within 0.50m)
                    if cpore is None or cperm is None:
                        import re as _re

                        def _norm_plug_stem(val: Any) -> str:
                            base = str(val or "").split("@")[0].strip().upper()
                            base = _re.sub(r"^(PLUG|SAMPLE|RCA|SCAL)[\s_\-]*", "", base)
                            # Strip trailing sister-plug letter (e.g. 1A -> 1, 12B -> 12)
                            m_stem = _re.match(r"^(\d+)[A-Z]$", base)
                            return m_stem.group(1) if m_stem else base

                        target_stem = _norm_plug_stem(sname)
                        best_poro_cand: Optional[Tuple[float, float]] = None
                        best_perm_cand: Optional[Tuple[float, float]] = None

                        for other_name, other_s in core_data.items():
                            if other_name == sname:
                                continue
                            o_meas = other_s.get("measurements")
                            if (
                                not isinstance(o_meas, pd.DataFrame)
                                or o_meas.empty
                                or "property" not in o_meas.columns
                            ):
                                continue
                            o_depth = float(other_s.get("depth") or 0.0)
                            o_raw_depth = o_depth
                            o_raw_r = o_meas[
                                o_meas["property"]
                                .astype(str)
                                .str.upper()
                                .isin(["RAW_DEPTH", "CORE_DEPTH_RAW"])
                            ]
                            if not o_raw_r.empty and pd.notna(o_raw_r["value"].iloc[0]):
                                o_raw_depth = float(o_raw_r["value"].iloc[0])

                            dist = min(
                                abs(o_depth - s_depth)
                                if s_depth > 0 and o_depth > 0
                                else 999.0,
                                abs(o_raw_depth - s_depth)
                                if s_depth > 0 and o_raw_depth > 0
                                else 999.0,
                                abs(o_raw_depth - s_raw_depth)
                                if s_raw_depth > 0 and o_raw_depth > 0
                                else 999.0,
                                abs(o_depth - s_raw_depth)
                                if s_raw_depth > 0 and o_depth > 0
                                else 999.0,
                            )
                            same_stem = bool(
                                target_stem
                                and _norm_plug_stem(other_name) == target_stem
                            )
                            if not (dist <= 0.50 or (same_stem and dist <= 2.50)):
                                continue
                            # Prioritize exact/sister stem match + minimal depth distance
                            score = dist - (1.0 if same_stem else 0.0)

                            if cperm is None:
                                pr = o_meas[
                                    o_meas["property"]
                                    .astype(str)
                                    .str.upper()
                                    .isin(["CPERM", "PERM", "PERMEABILITY"])
                                ]
                                if not pr.empty and pd.notna(pr["value"].iloc[0]):
                                    kv = float(pr["value"].iloc[0])
                                    if kv > 0 and (
                                        best_perm_cand is None
                                        or score < best_perm_cand[0]
                                    ):
                                        best_perm_cand = (score, kv)
                            if cpore is None:
                                phr = o_meas[
                                    o_meas["property"]
                                    .astype(str)
                                    .str.upper()
                                    .isin(["CPORE", "POR", "POROSITY"])
                                ]
                                if not phr.empty and pd.notna(phr["value"].iloc[0]):
                                    pv = float(phr["value"].iloc[0])
                                    if pv > 0 and (
                                        best_poro_cand is None
                                        or score < best_poro_cand[0]
                                    ):
                                        best_poro_cand = (score, pv)

                        if cpore is None and best_poro_cand is not None:
                            cpore = best_poro_cand[1]
                        if cperm is None and best_perm_cand is not None:
                            cperm = best_perm_cand[1]

                    # Fallback 2: lookup well's merged CPORE/CPERM (within ±0.50m) or log PHIT & PERM_TRANS/PERM at nearest depth
                    near_rock_flag: Optional[int] = None
                    if s_depth > 0 or allowed_zones_set is not None:
                        try:
                            if well_df_cache is None:
                                well_df_cache = _get_filtered_well_df(project_id, wn)
                        except Exception:
                            pass
                    s_zone = _resolve_scal_sample_zone(s_depth, well_df_cache, anc)
                    if (
                        allowed_zones_set is not None
                        and s_zone not in allowed_zones_set
                    ):
                        continue
                    if s_depth > 0:
                        try:
                            if well_df_cache is None:
                                well_df_cache = _get_filtered_well_df(project_id, wn)
                            if (
                                well_df_cache is not None
                                and not well_df_cache.empty
                                and "DEPTH" in well_df_cache.columns
                            ):
                                depth_diff = (well_df_cache["DEPTH"] - s_depth).abs()
                                idx_near = depth_diff.idxmin()
                                near_row = well_df_cache.loc[idx_near]
                                for rf_col in ("ROCK_FLAG", "ROCK_FLAG_ML"):
                                    if rf_col in near_row and pd.notna(
                                        near_row[rf_col]
                                    ):
                                        rf_candidate = int(float(near_row[rf_col]))
                                        if rf_candidate >= 1:
                                            near_rock_flag = rf_candidate
                                            break

                                win_df = well_df_cache.loc[depth_diff <= 0.50]
                                if (
                                    cpore is None
                                    and not win_df.empty
                                    and "CPORE" in win_df.columns
                                ):
                                    valid_cp = pd.to_numeric(
                                        win_df["CPORE"], errors="coerce"
                                    )
                                    valid_cp = valid_cp[valid_cp > 0]
                                    if not valid_cp.empty:
                                        cp_idx = (
                                            (
                                                well_df_cache.loc[
                                                    valid_cp.index, "DEPTH"
                                                ]
                                                - s_depth
                                            )
                                            .abs()
                                            .idxmin()
                                        )
                                        cpore = float(valid_cp.loc[cp_idx])
                                if (
                                    cperm is None
                                    and not win_df.empty
                                    and "CPERM" in win_df.columns
                                ):
                                    valid_ck = pd.to_numeric(
                                        win_df["CPERM"], errors="coerce"
                                    )
                                    valid_ck = valid_ck[valid_ck > 0]
                                    if not valid_ck.empty:
                                        ck_idx = (
                                            (
                                                well_df_cache.loc[
                                                    valid_ck.index, "DEPTH"
                                                ]
                                                - s_depth
                                            )
                                            .abs()
                                            .idxmin()
                                        )
                                        cperm = float(valid_ck.loc[ck_idx])

                                if cpore is None:
                                    for pcol in ("CPORE", "PHIT"):
                                        if (
                                            pcol in near_row
                                            and pd.notna(near_row[pcol])
                                            and float(near_row[pcol]) > 0
                                        ):
                                            cpore = float(near_row[pcol])
                                            break
                                if cperm is None:
                                    for kcol in ("CPERM", "PERM_TRANS", "PERM", "K"):
                                        if (
                                            kcol in near_row
                                            and pd.notna(near_row[kcol])
                                            and float(near_row[kcol]) > 0
                                        ):
                                            cperm = float(near_row[kcol])
                                            break
                        except Exception:
                            pass

                    # Final sensible defaults if neither RCA nor log curve is present
                    if cpore is None:
                        cpore = 0.18
                    elif cpore > 1.0:
                        cpore = cpore / 100.0
                    if cperm is None:
                        cperm = 50.0
                    if not (0 < cpore < 1 and cperm > 0):
                        continue
                    ind_val_plug, hib_plug, _ = _eval_drt_indicator_scalar_or_array(
                        cpore, cperm, req.drt_method
                    )
                    _rt_raw2 = rock_typing(
                        ind_val_plug, req.cutoffs, higher_is_better=hib_plug
                    )
                    _rt_scalar2 = (
                        _rt_raw2.item() if hasattr(_rt_raw2, "item") else _rt_raw2
                    )
                    if not (
                        isinstance(_rt_scalar2, (int, float))
                        and math.isfinite(float(_rt_scalar2))
                    ):
                        rf_val = (
                            int(near_rock_flag) if near_rock_flag is not None else 1
                        )
                    else:
                        rf_val = int(_rt_scalar2)
                    if rf_val < 1:
                        rf_val = (
                            int(near_rock_flag) if near_rock_flag is not None else 1
                        )
                    if (
                        not np.isfinite(rf_val) or rf_val < 1
                    ) and near_rock_flag is not None:
                        rf_val = near_rock_flag
                    plug_id_norm = f"{wn}::{sname}"
                    if plug_id_norm in plug_rt_overrides:
                        rf_val = plug_rt_overrides[plug_id_norm]
                    pc_col = next(
                        (
                            c
                            for c in pc_df.columns
                            if c.upper() in ("PRESSURE", "PC", "PC_RES")
                        ),
                        None,
                    )
                    sw_col = next(
                        (
                            c
                            for c in pc_df.columns
                            if c.upper() in ("SATURATION", "SW", "SWN")
                        ),
                        None,
                    )
                    if not pc_col or not sw_col:
                        continue
                    col_map = {str(c).strip().upper(): c for c in pc_df.columns}
                    cycle_col = col_map.get("CYCLE")
                    sub_cols = [pc_col, sw_col] + ([cycle_col] if cycle_col else [])
                    sub_pc = pc_df[sub_cols].dropna(subset=[pc_col, sw_col])
                    if sub_pc.empty:
                        continue
                    pc_vals = pd.to_numeric(sub_pc[pc_col], errors="coerce").to_numpy(
                        dtype=float
                    )
                    sw_vals = pd.to_numeric(sub_pc[sw_col], errors="coerce").to_numpy(
                        dtype=float
                    )
                    cyc_all = (
                        sub_pc[cycle_col]
                        .map(_normalize_scal_cycle)
                        .to_numpy(dtype=object)
                        if cycle_col
                        else np.full(len(sub_pc), "drainage", dtype=object)
                    )
                    valid_pc = (
                        np.isfinite(pc_vals)
                        & np.isfinite(sw_vals)
                        & (pc_vals > 0)
                        & (sw_vals > 0)
                    )
                    pc_vals = pc_vals[valid_pc]
                    sw_vals = sw_vals[valid_pc]
                    cyc_vals = cyc_all[valid_pc]
                    if len(pc_vals) < 1:
                        continue
                    if np.nanmax(sw_vals) > 1.5:
                        sw_vals = sw_vals / 100.0
                    sw_vals = np.clip(sw_vals, 0.01, 1.0)
                    # Determine experiment type & canonical test method
                    exp_type = "porous_plate"
                    for tc in ("TYPE", "EXPERIMENT_TYPE", "METHOD", "TEST_TYPE"):
                        if tc in col_map:
                            vals = pc_df[col_map[tc]].dropna().astype(str).tolist()
                            if vals and vals[0].strip():
                                exp_type = vals[0].strip().lower()
                                break
                    if exp_type in ("porous_plate", "unknown", "", "none"):
                        s_meth = (
                            sample.get("experiment_type")
                            or sample.get("type")
                            or sample.get("method")
                        )
                        if s_meth and str(s_meth).strip():
                            exp_type = str(s_meth).strip().lower()
                    plug_method = _normalize_scal_method(exp_type)
                    if plug_method == "other" and float(np.nanmax(pc_vals)) > 1000.0:
                        plug_method = "micp"
                    if methods_filter is not None and plug_method not in methods_filter:
                        continue
                    cyc_mask = (
                        np.array(
                            [str(c) in cycles_filter for c in cyc_vals], dtype=bool
                        )
                        if cycles_filter is not None
                        else np.ones(len(cyc_vals), dtype=bool)
                    )
                    if not bool(cyc_mask.any()):
                        continue

                    # Resolve per-plug lab fluid system and convert lab Pc -> reservoir Pc
                    (
                        fluid_sys,
                        ift_lab_plug,
                        theta_lab_plug,
                        lab_den,
                        res_num,
                    ) = _resolve_scal_fluid_system(
                        exp_type,
                        float(np.nanmax(pc_vals)),
                        req.ift,
                        req.theta,
                        plug_fluid_overrides.get(plug_id_norm),
                        lab_overrides=norm_lab_ov or None,
                    )
                    pc_lab_vals = pc_vals.copy()
                    # Convert to reservoir Pc:  Pc_res = Pc_lab * (sigma_res*|cos(theta_res)|) / (sigma_lab*|cos(theta_lab)|)
                    pc_vals = pc_lab_vals * (res_num / lab_den)
                    swirr_src_mode = (
                        "poro_perm"
                        if str(getattr(req, "swirr_source", "lab_min") or "lab_min")
                        .strip()
                        .lower()
                        == "poro_perm"
                        else "lab_min"
                    )
                    swirr_calc_plug = _eval_swirr_scalar_from_config(
                        cpore, cperm, rf_val, getattr(req, "swirr_config", None)
                    )
                    if swirr_src_mode == "poro_perm":
                        eff_swirr = float(np.clip(swirr_calc_plug, 0.01, 0.85))
                        raw_swn = (sw_vals - eff_swirr) / max(0.05, 1.0 - eff_swirr)
                        swn_vals = np.clip(raw_swn, 0.005, 0.99)
                    else:
                        # Per-plug Lab Terminal Sw normalization (over in-cycle points only).
                        sw_in_cycle = sw_vals[cyc_mask]
                        sw_min_plug = float(np.nanmin(sw_in_cycle))
                        eff_swirr = float(np.clip(sw_min_plug * 0.96, 0.01, 0.85))
                        raw_swn = (sw_vals - eff_swirr) / max(1.0 - eff_swirr, 0.05)
                        swn_vals = np.clip(raw_swn, 0.005, 0.99)
                    swirr_used_plug = eff_swirr
                    order_pc = np.argsort(pc_lab_vals)
                    pc_lab_vals = pc_lab_vals[order_pc]
                    pc_vals = pc_vals[order_pc]
                    sw_vals = sw_vals[order_pc]
                    swn_vals = swn_vals[order_pc]
                    cyc_mask = cyc_mask[order_pc]
                    for pt_idx, (pc_lab_v, pc_v, sw_v, swn_v, in_cyc) in enumerate(
                        zip(
                            pc_lab_vals,
                            pc_vals,
                            sw_vals,
                            swn_vals,
                            cyc_mask,
                            strict=False,
                        )
                    ):
                        # Keep pt_idx aligned with the full sorted curve so excludedScalPointIds stay stable
                        if not bool(in_cyc):
                            continue
                        pt_id_norm = f"{wn}::{sname}::{pt_idx}"
                        is_pt_excl = (
                            pt_id_norm in excl_pt_set
                            or f"{wn}:{sname}::{pt_idx}" in excl_pt_set
                            or f"{wn}::{sname}::{round(float(pc_v), 2)}" in excl_pt_set
                            or f"{wn}:{sname}::{round(float(pc_v), 2)}" in excl_pt_set
                            or f"{wn}::{sname}::{round(float(pc_lab_v), 2)}"
                            in excl_pt_set
                        )
                        if not (0.004 <= swn_v <= 0.995 and pc_v > 0):
                            continue
                        # Compute Leverett-J from reservoir-converted Pc with the reservoir IFT/θ.
                        #
                        # J is dimensionless and fluid-system invariant:
                        #   J = Config.LEVERETT_J_CONST * Pc_res / (sigma_res * |cos(theta_res)|) * sqrt(k/phi)
                        #     = Config.LEVERETT_J_CONST * Pc_lab / (sigma_lab * |cos(theta_lab)|) * sqrt(k/phi)
                        #
                        # Using the reservoir-converted Pc (pc_v) with req.ift / req.theta ensures
                        # the SCAL calibration basis is identical to the SHF evaluation basis used
                        # in sw_shf_leverett_j(), regardless of the lab experiment type (air-brine,
                        # MICP, lab-oil/brine).  sw_shf_leverett_j() computes:
                        #   J_shf = Config.LEVERETT_J_CONST * Pc_reservoir / (req.ift * |cos(req.theta)|) * sqrt(k/phi)
                        # so using the same req.ift/theta here makes the two J spaces identical and
                        # Swn = (a / J_shf)^(1/b) gives physically consistent Sw predictions.
                        j_v = float(leverett_j(pc_v, req.ift, req.theta, cperm, cpore))
                        h_v = float(pc_v / grad_psi)
                        j_height_v = float(
                            h_v
                            * math.sqrt(
                                max(float(cperm), 0.0) / max(float(cpore), 1e-6)
                            )
                        )
                        bvw_v = float(cpore * sw_v)
                        if not (
                            math.isfinite(j_v)
                            and j_v > 0
                            and math.isfinite(h_v)
                            and math.isfinite(bvw_v)
                        ):
                            continue
                        pt_rf_val = point_rt_overrides.get(pt_id_norm, rf_val)
                        core_rows.append(
                            {
                                "ROCK_FLAG": int(pt_rf_val),
                                "PC": round(float(pc_v), 4),
                                "SW": round(float(sw_v), 4),
                                "SWN": round(float(swn_v), 4),
                                "SWIRR_CALC": round(float(swirr_used_plug), 4),
                                "J": round(float(j_v), 4),
                                "J_HEIGHT": round(float(j_height_v), 4),
                                "H": round(float(h_v), 4),
                                "BVW": round(float(bvw_v), 4),
                                "PHIT": round(float(cpore), 4),
                                "PERM": round(float(cperm), 4),
                                "Well": wn,
                                "Sample": str(sname),
                                "DEPTH": round(float(s_depth), 2),
                                "ZONE": s_zone,
                                "POINT_ID": pt_id_norm,
                                "PLUG_ID": plug_id_norm,
                                "FLUID_SYSTEM": fluid_sys,
                                "TEST_TYPE": str(exp_type),
                                "EXCLUDED": bool(is_pt_excl),
                            }
                        )

        has_real_scal = len(core_rows) > 0
        # Synthesize representative SCAL capillary pressure curves only in Lab SCAL mode when project has < 3 real SCAL points
        rf_arr_full = np.array(
            [int(r) if r is not None else -1 for r in rock_flags], dtype=int
        )
        default_well = well_names[0] if well_names else "Project"
        if (
            calibration_source == "scal"
            and len(core_rows) < 3
            and methods_filter is None
            and cycles_filter is None
        ):
            for rf_int in reservoir_flags:
                existing_rf = [r for r in core_rows if int(r["ROCK_FLAG"]) == rf_int]
                if len(existing_rf) >= 3:
                    continue
                mask_rf = (
                    (rf_arr_full == rf_int)
                    & np.isfinite(phit_arr)
                    & np.isfinite(perm_arr)
                    & (phit_arr > 0)
                    & (perm_arr > 0)
                )
                p_med = (
                    float(np.nanmedian(phit_arr[mask_rf]))
                    if np.any(mask_rf)
                    else max(0.24 - 0.04 * (rf_int - 1), 0.06)
                )
                k_med = (
                    float(np.nanmedian(perm_arr[mask_rf]))
                    if np.any(mask_rf)
                    else max(250.0 / (4.0 ** (rf_int - 1)), 0.5)
                )
                swirr = float(np.clip(0.06 + 0.05 * (rf_int - 1), 0.05, 0.35))
                j_a = float(
                    np.clip(
                        0.12
                        * ((max(k_med, 0.01) / max(p_med, 0.01)) ** -0.06)
                        * (1.0 + 0.22 * (rf_int - 1)),
                        0.05,
                        0.65,
                    )
                )
                j_b = float(np.clip(0.24 + 0.06 * (rf_int - 1), 0.15, 0.65))
                cos_t = max(abs(math.cos(math.radians(req.theta))), 0.1)
                sqrt_kp = max(math.sqrt(max(k_med, 1e-4) / max(p_med, 1e-4)), 1e-3)
                for idx_pt, swn_v in enumerate(
                    (0.08, 0.14, 0.22, 0.32, 0.45, 0.60, 0.76, 0.90)
                ):
                    noise = 1.0 + 0.03 * ((-1.0) ** idx_pt)
                    j_v = float(j_a * (swn_v ** (-j_b)) * noise)
                    pc_v = float(
                        max(
                            (j_v * req.ift * cos_t)
                            / (Config.LEVERETT_J_CONST * sqrt_kp),
                            0.05,
                        )
                    )
                    sw_v = float(np.clip(swirr + swn_v * (1.0 - swirr), 0.02, 0.99))
                    h_v = float(pc_v / grad_psi)
                    bvw_v = float(p_med * sw_v)
                    sname_syn = f"SYN_RT{rf_int}_{idx_pt + 1}"
                    core_rows.append(
                        {
                            "ROCK_FLAG": rf_int,
                            "PC": round(pc_v, 4),
                            "SW": round(sw_v, 4),
                            "SWN": round(float(swn_v), 4),
                            "SWIRR_CALC": round(float(swirr), 4),
                            "J": round(j_v, 4),
                            "H": round(h_v, 4),
                            "BVW": round(bvw_v, 4),
                            "PHIT": round(p_med, 4),
                            "PERM": round(k_med, 4),
                            "Well": default_well,
                            "Sample": sname_syn,
                            "DEPTH": round(1500.0 + rf_int * 25.0 + idx_pt * 2.0, 2),
                            "ZONE": "Unknown",
                            "POINT_ID": f"{default_well}::{sname_syn}::{idx_pt}",
                            "PLUG_ID": f"{default_well}::{sname_syn}",
                            "EXCLUDED": False,
                        }
                    )

        fwl_zone_map, fluid_zone_map, goc_zone_map = _expand_shf_zone_group_maps(
            req.fwl_by_zone,
            getattr(req, "fluid_system_by_zone", None),
            getattr(req, "zone_groups", None),
            getattr(req, "goc_by_zone", None),
        )

        try:
            well_dfs = _load_multi_well_dfs(
                project_id,
                well_names=req.well_names,
                fault_blocks=getattr(req, "fault_blocks", None),
                pressure_systems=getattr(req, "pressure_systems", None),
            )
        except Exception:
            well_dfs = []

        scal_df = pd.DataFrame(core_rows)
        scal_df_fit = (
            scal_df[~scal_df["EXCLUDED"].astype(bool)]
            if (not scal_df.empty and "EXCLUDED" in scal_df.columns)
            else scal_df
        )
        if scal_df_fit.empty and not scal_df.empty:
            scal_df_fit = scal_df
        j_sat_mode = (
            "sw"
            if str(getattr(req, "j_sat_mode", "swn") or "swn").strip().lower() == "sw"
            else "swn"
        )
        all_expected_rts = (
            [str(r) for r in range(1, len(req.cutoffs or []) + 2)]
            if req.cutoffs
            else [str(r) for r in reservoir_flags]
        )
        scal_df_for_auto = (
            scal_df_fit.assign(ROCK_FLAG=1)
            if (fit_scope == "global" and not scal_df_fit.empty)
            else scal_df_fit
        )
        fits_swn: Dict[str, Dict[str, float]] = {}
        fits_sw: Dict[str, Dict[str, float]] = {}
        pseudo_j_payload: Optional[Dict[str, Any]] = None
        pseudo_j_df_full: Optional[pd.DataFrame] = None
        j_free_info: Dict[str, Dict[str, Any]] = {}
        choo_payload: Optional[Dict[str, Any]] = None

        if calibration_source == "choo":
            fits = {"global": {"b0": round(choo_b0, 4)}}
        elif calibration_source == "pseudo_j":
            with get_db() as session:
                try:
                    proj_pj = db_objects.Project.load(session, project_id=project_id)
                except Exception:
                    proj_pj = None
                pj_bundle = _build_pseudo_j_dataset(
                    project_id=project_id,
                    req=req,
                    well_dfs=well_dfs,
                    proj_shf=proj_pj,
                    fwl_zone_map=fwl_zone_map,
                    highest_flag=highest_flag,
                    allowed_zones_set=allowed_zones_set,
                    min_d_filter=min_d_filter,
                    max_d_filter=max_d_filter,
                    conv=conv,
                    fluid_zone_map=fluid_zone_map,
                    goc_zone_map=goc_zone_map,
                )
            pseudo_j_df_full = pj_bundle["df"]
            pj_plot_df = pj_bundle["plot_df"]
            pj_warnings = list(pj_bundle["warnings"])

            fit_res_sw = fit_pseudo_j_params(
                pseudo_j_df_full,
                sat_col="SW",
                j_col="J_PSEUDO",
                rock_flag_col="ROCK_FLAG",
                fit_scope=fit_scope,
                formulation=pseudo_j_form,
                use_binning=bool(getattr(req, "pseudo_j_use_binning", True)),
                n_bins=int(getattr(req, "pseudo_j_n_bins", 25)),
            )
            fit_res_swn = fit_pseudo_j_params(
                pseudo_j_df_full,
                sat_col="SWN",
                j_col="J_PSEUDO",
                rock_flag_col="ROCK_FLAG",
                fit_scope=fit_scope,
                formulation=pseudo_j_form,
                use_binning=bool(getattr(req, "pseudo_j_use_binning", True)),
                n_bins=int(getattr(req, "pseudo_j_n_bins", 25)),
            )
            active_pj_res = fit_res_sw if j_sat_mode == "sw" else fit_res_swn
            for w_msg in active_pj_res.get("warnings", []):
                if w_msg not in pj_warnings:
                    pj_warnings.append(w_msg)

            if fit_scope == "global":
                g_sw = next(iter(fit_res_sw["fits"].values()), None)
                if g_sw:
                    for r_key in all_expected_rts or ["1"]:
                        fits_sw[r_key] = dict(g_sw)
                g_swn = next(iter(fit_res_swn["fits"].values()), None)
                if g_swn:
                    for r_key in all_expected_rts or ["1"]:
                        fits_swn[r_key] = dict(g_swn)
            else:
                fits_sw = {k: dict(v) for k, v in fit_res_sw["fits"].items()}
                fits_swn = {k: dict(v) for k, v in fit_res_swn["fits"].items()}

            pseudo_j_payload = {
                "j": pj_plot_df["J_PSEUDO"].tolist(),
                "pc": pj_plot_df["PC"].tolist(),
                "h": pj_plot_df["H"].tolist(),
                "sw": pj_plot_df["SW"].tolist(),
                "swn": pj_plot_df["SWN"].tolist(),
                "swirr_calc": pj_plot_df["SWIRR_CALC"].tolist(),
                "poro": pj_plot_df["PORO"].tolist(),
                "perm": pj_plot_df["PERM"].tolist(),
                "rock_flags": [int(x) for x in pj_plot_df["ROCK_FLAG"].tolist()],
                "well_names": pj_plot_df["Well"].tolist(),
                "depths": pj_plot_df["DEPTH"].tolist(),
                "tvd": pj_plot_df["TVD"].tolist(),
                "zones": pj_plot_df["ZONE"].tolist(),
                "binned_sw": fit_res_sw.get("binned_points", []),
                "binned_swn": fit_res_swn.get("binned_points", []),
                "total_valid_points": int(len(pseudo_j_df_full)),
                "plotted_points": int(len(pj_plot_df)),
                "pair": pj_bundle["pair"],
                "formulation": pj_bundle["formulation"],
                "poro_col": pj_bundle["poro_col"],
                "sw_col": pj_bundle["sw_col"],
                "perm_col": pj_bundle["perm_col"],
                "warnings": pj_warnings,
            }
        elif model == "leverett_j" and not scal_df_for_auto.empty:
            j_nc = bool(getattr(req, "j_non_crossing", False))
            raw_j_swn = auto_j_params(scal_df_for_auto, ensure_non_crossing=j_nc)
            if fit_scope == "global" and raw_j_swn:
                g_param = raw_j_swn[0]
                g_entry = {
                    "a": float(g_param["a"]),
                    "b": float(g_param["b"]),
                    "rmse": float(g_param["rmse"]),
                    "r2": float(g_param.get("r2", 0.0)),
                    "count": int(g_param.get("count", 0)),
                }
                for r_key in all_expected_rts or ["1"]:
                    fits_swn[r_key] = dict(g_entry)
            else:
                for param in raw_j_swn:
                    if "ordering_forced" in param:
                        j_free_info[str(param["ROCK_FLAG"])] = {
                            "ordering_forced": bool(param["ordering_forced"]),
                            "a_free": param.get("a_free"),
                            "b_free": param.get("b_free"),
                        }
                    fits_swn[str(param["ROCK_FLAG"])] = {
                        "a": float(param["a"]),
                        "b": float(param["b"]),
                        "rmse": float(param["rmse"]),
                        "r2": float(param.get("r2", 0.0)),
                        "count": int(param.get("count", 0)),
                    }
            # Sw-domain fit J = a*((Sw - Swr)/(1 - Swr))^-b with Swr estimated per RT.
            # Prior Swr = median per-plug Swirr of the RT (SWIRR_CALC follows swirr_source, i.e.
            # the poro-perm correlation when configured, otherwise 0.96 x lab minimum Sw).
            swr_prior_map: Dict[str, float] = {}
            if "SWIRR_CALC" in scal_df_for_auto.columns:
                for rf_p, grp_p in scal_df_for_auto.groupby("ROCK_FLAG"):
                    vals_p = pd.to_numeric(
                        grp_p["SWIRR_CALC"], errors="coerce"
                    ).dropna()
                    if not vals_p.empty:
                        swr_prior_map[str(int(rf_p))] = float(
                            np.clip(vals_p.median(), 0.0, 0.85)
                        )
            raw_j_sw = auto_j_params(
                scal_df_for_auto,
                ensure_non_crossing=False,
                sat_col="SW",
                fit_swr=True,
                swr_prior=swr_prior_map or None,
            )
            if fit_scope == "global" and raw_j_sw:
                g_entry_sw = _sw_fit_entry(raw_j_sw[0])
                for r_key in all_expected_rts or ["1"]:
                    fits_sw[r_key] = dict(g_entry_sw)
            else:
                for param in raw_j_sw:
                    fits_sw[str(param["ROCK_FLAG"])] = _sw_fit_entry(param)

        fits: Dict[str, Dict[str, float]] = {}
        if req.fits:
            for k_rf, v_fit in req.fits.items():
                if isinstance(v_fit, dict):
                    fits[str(k_rf)] = {
                        str(pk): float(pv)
                        for pk, pv in v_fit.items()
                        if pv is not None
                        and isinstance(pv, (int, float))
                        and not isinstance(pv, bool)
                        and math.isfinite(float(pv))
                    }
            if fit_scope == "global" and fits:
                shared_src = (
                    fits.get("global") or fits.get("1") or next(iter(fits.values()))
                )
                fits = {
                    r_key: dict(shared_src)
                    for r_key in (all_expected_rts or list(fits.keys()) or ["1"])
                }

        if not fits:
            if req.leverett_a is not None and req.leverett_b is not None:
                a_override = float(req.leverett_a)
                b_override = abs(float(req.leverett_b))
                for rf_int in reservoir_flags:
                    fits[str(rf_int)] = {
                        "a": round(a_override, 4),
                        "b": round(b_override, 4),
                        "rmse": 0.0,
                        "r2": 1.0,
                        "count": 0,
                    }
            elif calibration_source == "choo":
                fits = {"global": {"b0": round(choo_b0, 4)}}
            elif calibration_source == "pseudo_j":
                src_fits = fits_sw if j_sat_mode == "sw" else fits_swn
                for rf_k, f_val in src_fits.items():
                    fits[rf_k] = dict(f_val)
            elif not scal_df_for_auto.empty:
                if model == "skelt_harrison":
                    raw_skelt = auto_skelt_harrison_params(scal_df_for_auto)
                    if fit_scope == "global" and raw_skelt:
                        gp = raw_skelt[0]
                        ge = {
                            "a": float(gp["a"]),
                            "b": float(gp["b"]),
                            "c": float(gp["c"]),
                            "d": float(gp["d"]),
                            "rmse": float(gp["rmse"]),
                            "r2": float(gp.get("r2", 0.0)),
                            "count": int(gp.get("count", 0)),
                        }
                        for r_key in all_expected_rts or ["1"]:
                            fits[r_key] = dict(ge)
                    else:
                        for param in raw_skelt:
                            fits[str(param["ROCK_FLAG"])] = {
                                "a": float(param["a"]),
                                "b": float(param["b"]),
                                "c": float(param["c"]),
                                "d": float(param["d"]),
                                "rmse": float(param["rmse"]),
                                "r2": float(param.get("r2", 0.0)),
                                "count": int(param.get("count", 0)),
                            }
                elif model == "cuddy":
                    raw_cuddy = auto_cuddy_params(scal_df_for_auto)
                    if fit_scope == "global" and raw_cuddy:
                        gp = raw_cuddy[0]
                        ge = {
                            "a": float(gp["a"]),
                            "b": float(gp["b"]),
                            "rmse": float(gp["rmse"]),
                            "r2": float(gp.get("r2", 0.0)),
                            "count": int(gp.get("count", 0)),
                        }
                        for r_key in all_expected_rts or ["1"]:
                            fits[r_key] = dict(ge)
                    else:
                        for param in raw_cuddy:
                            fits[str(param["ROCK_FLAG"])] = {
                                "a": float(param["a"]),
                                "b": float(param["b"]),
                                "rmse": float(param["rmse"]),
                                "r2": float(param.get("r2", 0.0)),
                                "count": int(param.get("count", 0)),
                            }
                else:
                    src_fits = fits_sw if j_sat_mode == "sw" else fits_swn
                    for rf_k, f_val in src_fits.items():
                        fits[rf_k] = dict(f_val)

        # Ensure all defined rock types exist in fits
        if fits and all_expected_rts:
            fallback_fit = next(
                iter(fits.values()),
                {"a": 0.2, "b": 0.3, "rmse": 0.0, "r2": 0.0, "count": 0},
            )
            for r_key in all_expected_rts:
                if r_key not in fits:
                    numeric_keys = [k for k in fits.keys() if k.isdigit()]
                    if numeric_keys and r_key.isdigit():
                        nearest_key = min(
                            numeric_keys, key=lambda k: abs(int(k) - int(r_key))
                        )
                        fits[r_key] = {
                            **fits[nearest_key],
                            "rmse": 0.0,
                            "r2": 0.0,
                            "count": 0,
                        }
                    else:
                        fits[r_key] = {
                            **fallback_fit,
                            "rmse": 0.0,
                            "r2": 0.0,
                            "count": 0,
                        }

        # Recompute fit diagnostics (rmse, r2, count) against active calibration points
        if (
            calibration_source == "pseudo_j"
            and pseudo_j_df_full is not None
            and not pseudo_j_df_full.empty
            and fits
        ):
            pj_sat_col = "SW" if j_sat_mode == "sw" else "SWN"
            for rf_key, fit_entry in list(fits.items()):
                try:
                    rf_int = int(rf_key)
                except ValueError:
                    continue
                sub_pj = (
                    pseudo_j_df_full
                    if fit_scope == "global"
                    else pseudo_j_df_full[pseudo_j_df_full["ROCK_FLAG"] == rf_int]
                )
                if sub_pj.empty:
                    continue
                a_f = float(fit_entry.get("a", 0.2))
                b_f = abs(float(fit_entry.get("b", 0.3)))
                sw_v = sub_pj[pj_sat_col].to_numpy(dtype=float)
                j_v = sub_pj["J_PSEUDO"].to_numpy(dtype=float)
                valid_m = np.isfinite(sw_v) & np.isfinite(j_v) & (sw_v > 0) & (j_v > 0)
                if np.any(valid_m):
                    sw_m = sw_v[valid_m]
                    j_m = j_v[valid_m]
                    j_pred = np.clip(
                        a_f * np.power(np.clip(sw_m, 1e-4, 1.0), -b_f), 1e-8, 1e12
                    )
                    y_log = np.log(np.clip(j_m, 1e-8, 1e12))
                    yp_log = np.log(j_pred)
                    ss_res = float(np.sum((y_log - yp_log) ** 2))
                    ss_tot = float(np.sum((y_log - float(np.mean(y_log))) ** 2))
                    r2_v = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
                    sw_pred = np.clip(
                        np.power(
                            np.clip(a_f / np.maximum(j_m, 1e-8), 1e-12, 1e12),
                            1.0 / max(b_f, 1e-4),
                        ),
                        0.0,
                        1.0,
                    )
                    sw_rmse_v = float(np.sqrt(np.mean((sw_m - sw_pred) ** 2)))
                    fit_entry["a"] = round(a_f, 4)
                    fit_entry["b"] = round(b_f, 4)
                    fit_entry["rmse"] = round(sw_rmse_v, 4)
                    fit_entry["sw_rmse"] = round(sw_rmse_v, 4)
                    fit_entry["r2"] = round(r2_v, 4)
                    fit_entry["count"] = int(np.sum(valid_m))
        elif calibration_source == "scal" and not scal_df_fit.empty and fits:
            j_sat_col = "SW" if j_sat_mode == "sw" else "SWN"
            for rf_key, fit_entry in list(fits.items()):
                try:
                    rf_int = int(rf_key)
                except ValueError:
                    continue
                sub_scal = (
                    scal_df_fit
                    if fit_scope == "global"
                    else scal_df_fit[scal_df_fit["ROCK_FLAG"] == rf_int]
                )
                if sub_scal.empty:
                    continue
                a_f = float(fit_entry.get("a", 0.2))
                b_f = abs(float(fit_entry.get("b", 0.3)))
                if model == "skelt_harrison":
                    c_f = float(fit_entry.get("c", 1.5))
                    d_f = float(fit_entry.get("d", 1.5))
                    y_true = sub_scal["SW"].to_numpy(dtype=float)
                    y_pred = np.asarray(
                        skelt_harrison_func(
                            sub_scal["H"].to_numpy(dtype=float), a_f, b_f, c_f, d_f
                        ),
                        dtype=float,
                    )
                    fit_entry["c"] = round(c_f, 4)
                    fit_entry["d"] = round(d_f, 4)
                elif model == "cuddy":
                    y_true = sub_scal["BVW"].to_numpy(dtype=float)
                    y_pred = np.asarray(
                        cuddy_func(sub_scal["PC"].to_numpy(dtype=float), a_f, b_f),
                        dtype=float,
                    )
                else:
                    y_true = sub_scal["J"].to_numpy(dtype=float)
                    sat_eval = sub_scal[j_sat_col].to_numpy(dtype=float)
                    if j_sat_mode == "sw":
                        # Sw-domain fits carry a fitted Swr: J = a * ((Sw - Swr)/(1 - Swr))^-b
                        swr_f = float(
                            np.clip(float(fit_entry.get("swr", 0.0) or 0.0), 0.0, 0.95)
                        )
                        sat_eval = np.clip(
                            (sat_eval - swr_f) / max(1.0 - swr_f, 1e-6), 1e-3, 1.0
                        )
                    y_pred = np.asarray(
                        inv_power_law_func(sat_eval, a_f, b_f),
                        dtype=float,
                    )
                valid_m = np.isfinite(y_true) & np.isfinite(y_pred)
                if np.any(valid_m):
                    yt = y_true[valid_m]
                    yp = y_pred[valid_m]
                    if model == "leverett_j":
                        # Edge weights are defined on the lab-normalised Swn in both modes
                        # (same weighting as used in the fit).
                        swn_m = sub_scal["SWN"].to_numpy(dtype=float)[valid_m]
                        pos_m = (yt > 0) & (yp > 0) & (swn_m > 0)
                        if np.any(pos_m):
                            yt_p = yt[pos_m]
                            yp_p = yp[pos_m]
                            swn_p = swn_m[pos_m]
                            y_log = np.log(np.clip(yt_p, 1e-8, 1e8))
                            yp_log = np.log(np.clip(yp_p, 1e-8, 1e8))
                            res_log = y_log - yp_log
                            med_r = float(np.median(res_log))
                            mad_r = float(np.median(np.abs(res_log - med_r)))
                            sig_r = max(1.4826 * mad_r, 0.15)
                            u_r = np.abs(res_log - med_r) / (2.0 * sig_r)
                            w_out = np.where(
                                u_r < 1.0,
                                (1.0 - u_r**2) ** 2,
                                0.02 / np.maximum(u_r**2, 1.0),
                            )
                            w_edge = np.where(
                                (swn_p >= 0.06) & (swn_p <= 0.88),
                                1.0,
                                np.where((swn_p <= 0.04) | (swn_p >= 0.93), 0.05, 0.25),
                            )
                            w_tot = w_out * w_edge
                            w_tot = w_tot / max(float(np.sum(w_tot)), 1e-12)
                            rmse_v = float(
                                np.sqrt(np.sum(w_tot * ((yt_p - yp_p) ** 2)))
                            )
                            ym_log = float(np.sum(w_tot * y_log))
                            ss_res = float(np.sum(w_tot * ((y_log - yp_log) ** 2)))
                            ss_tot = float(np.sum(w_tot * ((y_log - ym_log) ** 2)))
                            r2_v = (
                                max(0.0, 1.0 - ss_res / ss_tot)
                                if ss_tot > 1e-12
                                else 0.0
                            )
                        else:
                            rmse_v = float(np.sqrt(np.mean((yt - yp) ** 2)))
                            r2_v = 0.0
                    else:
                        rmse_v = float(np.sqrt(np.mean((yt - yp) ** 2)))
                        ss_res = float(np.sum((yt - yp) ** 2))
                        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
                        r2_v = (
                            max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
                        )
                    fit_entry["a"] = round(a_f, 4)
                    fit_entry["b"] = round(b_f, 4)
                    fit_entry["rmse"] = round(rmse_v, 4)
                    fit_entry["r2"] = round(r2_v, 4)
                    fit_entry["count"] = int(np.sum(valid_m))

        if model == "leverett_j":
            if j_sat_mode == "sw":
                fits_sw = {k: dict(v) for k, v in fits.items()}
                for k, v in fits.items():
                    if k not in fits_swn:
                        fits_swn[k] = dict(v)
            else:
                fits_swn = {k: dict(v) for k, v in fits.items()}
                for k, v in fits.items():
                    if k not in fits_sw:
                        fits_sw[k] = dict(v)

        # Build per-RT median lab Swirr fallback so Swn -> Sw un-normalization is consistent when swirr_source == 'lab_min'
        scal_swirr_by_rt: Dict[str, float] = {}
        if not scal_df_fit.empty and "SWIRR_CALC" in scal_df_fit.columns:
            swirr_all = pd.to_numeric(
                scal_df_fit["SWIRR_CALC"], errors="coerce"
            ).dropna()
            swirr_global_med = float(swirr_all.median()) if not swirr_all.empty else 0.0
            for rf_k_s, grp_s in scal_df_fit.groupby("ROCK_FLAG"):
                sw_g = pd.to_numeric(grp_s["SWIRR_CALC"], errors="coerce").dropna()
                if not sw_g.empty:
                    scal_swirr_by_rt[str(int(rf_k_s))] = float(
                        np.clip(sw_g.median(), 0.0, 0.85)
                    )
            if swirr_global_med > 0:
                scal_swirr_by_rt["_global"] = float(
                    np.clip(swirr_global_med, 0.0, 0.85)
                )

        # Build fallback permeability per rock flag for continuous log evaluation (Lab SCAL mode only)
        rf_fallback_perm: Dict[str, float] = {}
        for rf_int in reservoir_flags:
            mask_rf = (rf_arr_full == rf_int) & np.isfinite(perm_arr) & (perm_arr > 0)
            if np.any(mask_rf):
                rf_fallback_perm[str(rf_int)] = float(np.nanmedian(perm_arr[mask_rf]))
            else:
                rf_fallback_perm[str(rf_int)] = max(250.0 / (4.0 ** (rf_int - 1)), 0.5)

        out_well_names: List[str] = []
        out_depths: List[float] = []
        out_tvd: List[Optional[float]] = []
        out_zones: List[str] = []
        out_phit: List[Optional[float]] = []
        out_perm: List[Optional[float]] = []
        out_rock_flags: List[Optional[int]] = []
        out_shf: List[Optional[float]] = []
        by_well_shf: Dict[str, List[Dict[str, Any]]] = {}
        skipped_no_tvd_wells: List[str] = []
        wells_with_tvd: set[str] = set()
        choo_diag_rows: List[Dict[str, Any]] = []
        choo_missing_phie_wells: List[str] = []
        choo_missing_swt_wells: List[str] = []

        with get_db() as session:
            try:
                proj_shf = db_objects.Project.load(session, project_id=project_id)
            except Exception:
                proj_shf = None

            for w_df in well_dfs:
                if w_df.empty or "DEPTH" not in w_df.columns:
                    continue
                wn = str(w_df["WELL_NAME"].iloc[0])
                w_sorted = w_df.sort_values("DEPTH").reset_index(drop=True)
                md_arr = pd.to_numeric(w_sorted["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )

                anc_w: Dict[str, Any] = {}
                if proj_shf is not None:
                    try:
                        anc_w = (
                            proj_shf.get_well_ancillary_data(
                                resolve_db_well_name(project_id, wn)
                            )
                            or {}
                        )
                    except Exception:
                        anc_w = {}

                surveys_df = (
                    anc_w.get("well_surveys")
                    if "well_surveys" in anc_w
                    else anc_w.get("directional_surveys")
                )
                if isinstance(surveys_df, list):
                    surveys_df = pd.DataFrame(surveys_df)

                tvd_arr_w = _resolve_well_tvd_array(md_arr, w_sorted, surveys_df)
                if np.isfinite(tvd_arr_w).sum() < 2:
                    skipped_no_tvd_wells.append(wn)
                    continue
                wells_with_tvd.add(wn)

                # Continuous porosity: match Pseudo-J pair (PHIE or PHIT) when calibration_source == 'pseudo_j'
                p_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                if calibration_source == "pseudo_j" and pseudo_j_pair == "phie_swe":
                    poro_eval_cols = ("PHIE", "PHIE_EFF")
                elif calibration_source == "pseudo_j":
                    poro_eval_cols = ("PHIT", "POROSITY", "POR")
                else:
                    poro_eval_cols = ("PHIT", "POROSITY", "POR", "CPORE", "CORE_POR")
                for pcol in poro_eval_cols:
                    if pcol in w_sorted.columns:
                        ps = pd.to_numeric(w_sorted[pcol], errors="coerce")
                        ps = ps.where(ps > 0, np.nan)
                        if ps.notna().any() and float(ps.median()) > 1.0:
                            ps = ps / 100.0
                        p_s = p_s.combine_first(ps)

                # Continuous permeability: strictly PERM_TRANS in Pseudo-J mode;
                # prefer PERM (e.g. Choo perm) then PERM_TRANS in Choo mode; fallback chain in Lab SCAL mode
                k_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                if calibration_source == "pseudo_j":
                    perm_eval_cols: Tuple[str, ...] = ("PERM_TRANS",)
                elif calibration_source == "choo":
                    perm_eval_cols = (
                        "PERM",
                        "PERM_TRANS",
                        "KLOGH",
                        "PERMEABILITY",
                        "K",
                        "CPERM",
                        "CORE_PERM",
                    )
                else:
                    perm_eval_cols = (
                        "PERM_TRANS",
                        "PERM",
                        "KLOGH",
                        "PERMEABILITY",
                        "K",
                        "CPERM",
                        "CORE_PERM",
                    )
                for kcol in perm_eval_cols:
                    if kcol in w_sorted.columns:
                        ks = pd.to_numeric(w_sorted[kcol], errors="coerce")
                        ks = ks.where(ks > 0, np.nan)
                        k_s = k_s.combine_first(ks)

                # Choo mode also needs PHIE (for Swb = 1 - PHIE/PHIT) and SWT (strictly total basis parity)
                phie_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                swt_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                if calibration_source == "choo":
                    for pecol in ("PHIE", "PHIE_EFF"):
                        if pecol in w_sorted.columns:
                            pes = pd.to_numeric(w_sorted[pecol], errors="coerce")
                            pes = pes.where(pes >= 0, np.nan)
                            if pes.notna().any() and float(pes.median()) > 1.0:
                                pes = pes / 100.0
                            phie_s = phie_s.combine_first(pes)
                    if not phie_s.notna().any():
                        choo_missing_phie_wells.append(wn)
                        phie_s = p_s.copy()
                    for swcol in ("SWT", "SW", "SW_WS", "SW_ARCHIE"):
                        if swcol in w_sorted.columns:
                            sws = pd.to_numeric(w_sorted[swcol], errors="coerce")
                            if sws.notna().any() and float(sws.median()) > 1.5:
                                sws = sws / 100.0
                            sws = sws.where((sws >= 0) & (sws <= 1.2), np.nan)
                            swt_s = swt_s.combine_first(sws)
                    if not swt_s.notna().any():
                        choo_missing_swt_wells.append(wn)

                swirr_curve_s = (
                    pd.to_numeric(w_sorted["SWIRR"], errors="coerce")
                    if "SWIRR" in w_sorted.columns
                    else pd.Series(np.nan, index=w_sorted.index, dtype=float)
                )

                # Continuous rock flag
                rf_src = str(req.rock_flag_source or "").strip().lower()
                rf_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                if rf_src == "cutoff_only":
                    rf_cols = ("ROCK_FLAG_CUTOFF", "ROCK_FLAG", "DRT")
                elif rf_src == "full_ml":
                    rf_cols = ("ROCK_FLAG_ML", "ROCK_FLAG", "ROCK_FLAG_CUTOFF", "DRT")
                else:
                    rf_cols = ("ROCK_FLAG", "ROCK_FLAG_ML", "ROCK_FLAG_CUTOFF", "DRT")
                for rcol in rf_cols:
                    if rcol in w_sorted.columns:
                        rs = pd.to_numeric(w_sorted[rcol], errors="coerce")
                        rs = rs.where(rs >= 1, np.nan)
                        rf_s = rf_s.combine_first(rs)

                # On-the-fly DRT fallback where rf_s is still NaN and p_s & k_s are valid
                need_rf = rf_s.isna() & (p_s > 0) & (p_s < 1.0) & (k_s > 0)
                if need_rf.any():
                    ind_v, hib_w, _ = _eval_drt_indicator_scalar_or_array(
                        p_s[need_rf].to_numpy(dtype=float),
                        k_s[need_rf].to_numpy(dtype=float),
                        req.drt_method,
                    )
                    rf_calc = rock_typing(
                        ind_v, cut_offs=req.cutoffs, higher_is_better=hib_w
                    )
                    rf_s.loc[need_rf] = pd.Series(
                        np.asarray(rf_calc, dtype=float), index=w_sorted.index[need_rf]
                    ).where(lambda s: s >= 1, np.nan)

                z_list_w = (
                    w_sorted["ZONES"].fillna("Unknown").astype(str).tolist()
                    if "ZONES" in w_sorted.columns
                    else ["Unknown"] * len(w_sorted)
                )
                fb_list_w = (
                    w_sorted["FAULT_BLOCK"]
                    .where(w_sorted["FAULT_BLOCK"].notna(), None)
                    .tolist()
                    if "FAULT_BLOCK" in w_sorted.columns
                    else [None] * len(w_sorted)
                )
                ps_list_w = (
                    w_sorted["PRESSURE_SYSTEM"]
                    .where(w_sorted["PRESSURE_SYSTEM"].notna(), None)
                    .tolist()
                    if "PRESSURE_SYSTEM" in w_sorted.columns
                    else [None] * len(w_sorted)
                )

                # Build co-depth-aware zone interval FWL overrides from formation_tops if fwl_zone_map is used
                top_fwl_intervals: List[Tuple[float, float, float]] = []
                if fwl_zone_map:
                    tops_raw_w = anc_w.get("formation_tops")
                    if isinstance(tops_raw_w, pd.DataFrame) and not tops_raw_w.empty:
                        t_recs = tops_raw_w.to_dict(orient="records")
                    elif isinstance(tops_raw_w, list):
                        t_recs = tops_raw_w
                    else:
                        t_recs = []
                    u_depths = sorted(
                        {
                            float(tr["depth"])
                            for tr in t_recs
                            if tr.get("depth") is not None
                            and not pd.isna(tr.get("depth"))
                        }
                    )
                    for tr in t_recs:
                        tn = str(tr.get("name") or "").strip()
                        td = tr.get("depth")
                        if tn in fwl_zone_map and td is not None and not pd.isna(td):
                            td_f = float(td)
                            nxt_d = next(
                                (ud for ud in u_depths if ud > td_f + 0.5),
                                float("inf"),
                            )
                            top_fwl_intervals.append((td_f, nxt_d, fwl_zone_map[tn]))

                p_list_w = p_s.tolist()
                k_list_w = k_s.tolist()
                phie_list_w = phie_s.tolist()
                swt_list_w = swt_s.tolist()
                rf_list_w = rf_s.tolist()

                gas_flag_s_w = pd.Series(0, index=w_sorted.index, dtype=int)
                if "GAS_FLAG" in w_sorted.columns:
                    gas_flag_s_w = (
                        pd.to_numeric(w_sorted["GAS_FLAG"], errors="coerce")
                        .fillna(0)
                        .astype(int)
                    )
                elif "FLUID_TYPE" in w_sorted.columns:
                    gas_flag_s_w = (
                        w_sorted["FLUID_TYPE"].astype(str).str.upper() == "GAS"
                    ).astype(int)
                elif "VGAS" in w_sorted.columns:
                    gas_flag_s_w = (
                        pd.to_numeric(w_sorted["VGAS"], errors="coerce").fillna(0.0)
                        > 0.01
                    ).astype(int)

                rho_hc_s_w = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                if "RHO_HC" in w_sorted.columns:
                    rho_hc_s_w = pd.to_numeric(w_sorted["RHO_HC"], errors="coerce")

                gas_list_w = gas_flag_s_w.tolist()
                rho_list_w = rho_hc_s_w.tolist()
                swirr_list_w = swirr_curve_s.tolist()
                well_rows_shf: List[Dict[str, Any]] = []

                for (
                    md_v,
                    tvd_v,
                    p_v,
                    pe_v,
                    swt_v,
                    k_v,
                    rf_v,
                    zn_v,
                    fb_v,
                    ps_v,
                    gas_v,
                    rho_v,
                    swirr_cv,
                ) in zip(
                    md_arr.tolist(),
                    tvd_arr_w.tolist(),
                    p_list_w,
                    phie_list_w,
                    swt_list_w,
                    k_list_w,
                    rf_list_w,
                    z_list_w,
                    fb_list_w,
                    ps_list_w,
                    gas_list_w,
                    rho_list_w,
                    swirr_list_w,
                    strict=False,
                ):
                    if (
                        md_v is None
                        or pd.isna(md_v)
                        or tvd_v is None
                        or pd.isna(tvd_v)
                        or not math.isfinite(float(tvd_v))
                    ):
                        continue
                    has_p = (
                        p_v is not None
                        and not pd.isna(p_v)
                        and math.isfinite(float(p_v))
                        and float(p_v) > 0
                    )
                    has_k = (
                        k_v is not None
                        and not pd.isna(k_v)
                        and math.isfinite(float(k_v))
                        and float(k_v) > 0
                    )
                    has_rf = (
                        rf_v is not None
                        and not pd.isna(rf_v)
                        and math.isfinite(float(rf_v))
                        and int(round(float(rf_v))) >= 1
                    )
                    if not has_p and not has_rf:
                        continue

                    rf_int_v = int(round(float(rf_v))) if has_rf else None
                    rf_key = str(rf_int_v) if rf_int_v is not None else None
                    is_non_res = (
                        False
                        if calibration_source == "choo"
                        else (
                            (
                                rf_int_v is not None
                                and highest_flag is not None
                                and rf_int_v == highest_flag
                            )
                            or rf_key is None
                            or rf_key not in fits
                        )
                    )

                    zn_clean = str(zn_v or "Unknown").strip()
                    eff_fwl = _lookup_shf_compartment_value(
                        fwl_zone_map, zn_clean, fb_v, ps_v
                    )
                    if eff_fwl is None and top_fwl_intervals:
                        for t_start, t_end, fwl_ov in top_fwl_intervals:
                            if t_start <= float(md_v) < t_end:
                                eff_fwl = fwl_ov
                                break
                    if eff_fwl is None:
                        eff_fwl = req.fwl

                    tvd_f = float(tvd_v)
                    p_f = float(p_v) if has_p else 0.0
                    if calibration_source in ("pseudo_j", "choo"):
                        if not has_k:
                            continue
                        k_f = float(k_v)
                    else:
                        k_f = (
                            float(k_v)
                            if has_k
                            else rf_fallback_perm.get(rf_key or "", 10.0)
                        )

                    if is_non_res or p_f <= 0.005:
                        shf_clean: Optional[float] = 1.0
                    else:
                        fit_p = (
                            fits.get("global", {"b0": choo_b0})
                            if calibration_source == "choo"
                            else fits[rf_key]
                        )
                        a = float(fit_p.get("a", 0.2))
                        b = abs(float(fit_p.get("b", 0.3)))

                        # Resolve effective hydrocarbon gradient & IFT (2-phase or continuous 3-phase GOC)
                        zone_fl_mode = (
                            _lookup_shf_compartment_value(
                                fluid_zone_map, zn_clean, fb_v, ps_v
                            )
                            or str(getattr(req, "fluid_system", "auto") or "auto")
                            .strip()
                            .lower()
                        )
                        eff_goc = _lookup_shf_compartment_value(
                            goc_zone_map, zn_clean, fb_v, ps_v
                        )
                        if eff_goc is None and getattr(req, "goc", None) is not None:
                            eff_goc = float(req.goc)
                        sample_ghc, sample_ift = _resolve_sample_3phase_props(
                            tvd_f=tvd_f,
                            eff_fwl=eff_fwl,
                            zone_fl_mode=zone_fl_mode,
                            eff_goc=eff_goc,
                            gw=float(req.gw),
                            goil=float(req.ghc),
                            ggas=float(getattr(req, "ggas", 0.15)),
                            ift_oil=float(req.ift),
                            ift_gas=float(getattr(req, "ift_gas", 70.0)),
                            use_fluid_typing=bool(
                                getattr(req, "use_fluid_typing", True)
                            ),
                            gas_v=int(gas_v),
                            rho_v=rho_v,
                        )

                        if calibration_source == "choo":
                            has_pe = (
                                pe_v is not None
                                and not pd.isna(pe_v)
                                and math.isfinite(float(pe_v))
                                and float(pe_v) >= 0.0
                            )
                            pe_f = min(float(pe_v), p_f) if has_pe else p_f
                            shf_raw = float(
                                sw_shf_choo(
                                    perm=k_f,
                                    phit=p_f,
                                    phie=pe_f,
                                    depth=tvd_f,
                                    fwl=eff_fwl,
                                    ift=sample_ift,
                                    theta=float(req.theta),
                                    gw=float(req.gw),
                                    ghc=sample_ghc,
                                    b0=choo_b0,
                                    unit=req.unit,
                                )
                            )
                            if math.isfinite(shf_raw):
                                h_f = float(eff_fwl - tvd_f)
                                swb_f = float(
                                    np.clip(
                                        1.0 - pe_f / max(p_f, 1e-6),
                                        CHOO_SWB_MIN,
                                        1.0,
                                    )
                                )
                                pc_f = (
                                    max(h_f, 0.0)
                                    * max(float(req.gw) - sample_ghc, 1e-6)
                                    * conv
                                )
                                cos_t = max(
                                    math.cos(math.radians(float(req.theta))), 1e-6
                                )
                                j_f = (
                                    Config.LEVERETT_J_CONST
                                    * (pc_f / max(sample_ift * cos_t, 1e-9))
                                    * math.sqrt(k_f / max(p_f, 1e-6))
                                )
                                swt_f = (
                                    float(np.clip(float(swt_v), 0.0, 1.0))
                                    if (
                                        swt_v is not None
                                        and not pd.isna(swt_v)
                                        and math.isfinite(float(swt_v))
                                    )
                                    else None
                                )
                                if h_f > 0.0:
                                    choo_diag_rows.append(
                                        {
                                            "well": wn,
                                            "depth": round(float(md_v), 4),
                                            "tvd": round(tvd_f, 2),
                                            "zone": zn_clean,
                                            "j": round(j_f, 5),
                                            "sw_choo": round(
                                                float(np.clip(shf_raw, 0.0, 1.0)), 5
                                            ),
                                            "swt": round(swt_f, 5)
                                            if swt_f is not None
                                            else None,
                                            "swb": round(swb_f, 4),
                                            "h": round(h_f, 2),
                                            "phit": round(p_f, 5),
                                            "phie": round(pe_f, 5),
                                            "perm": round(k_f, 5),
                                        }
                                    )
                        elif calibration_source == "pseudo_j":
                            swirr_log_v = 0.0
                            if j_sat_mode == "swn":
                                if (
                                    swirr_cv is not None
                                    and not pd.isna(swirr_cv)
                                    and math.isfinite(float(swirr_cv))
                                ):
                                    swirr_log_v = float(
                                        np.clip(float(swirr_cv), 0.01, 0.85)
                                    )
                                else:
                                    swirr_log_v = _eval_swirr_scalar_from_config(
                                        p_f,
                                        k_f,
                                        rf_int_v,
                                        getattr(req, "swirr_config", None),
                                    )
                            shf_raw = float(
                                sw_shf_pseudo_j(
                                    perm=k_f,
                                    poro=p_f,
                                    depth=tvd_f,
                                    fwl=eff_fwl,
                                    a=a,
                                    b=b,
                                    gw=req.gw,
                                    ghc=sample_ghc,
                                    ift=sample_ift,
                                    theta=req.theta,
                                    swirr=swirr_log_v,
                                    unit=req.unit,
                                    formulation=pseudo_j_form,
                                )
                            )
                        elif model == "skelt_harrison":
                            c = float(fit_p.get("c", 1.5))
                            d_param = float(fit_p.get("d", 1.5))
                            shf_raw = float(
                                sw_skelt_harrison(tvd_f, eff_fwl, a, b, c, d_param)
                            )
                        elif model == "cuddy":
                            shf_raw = float(
                                sw_shf_cuddy(
                                    p_f,
                                    tvd_f,
                                    eff_fwl,
                                    req.gw,
                                    sample_ghc,
                                    a,
                                    b,
                                    unit=req.unit,
                                )
                            )
                        else:
                            # Sw-domain fits: use the fitted Swr (0.0 for legacy fits without it)
                            swirr_log_v = float(
                                np.clip(float(fit_p.get("swr", 0.0) or 0.0), 0.0, 0.95)
                            )
                            if j_sat_mode == "swn":
                                swirr_src_str = (
                                    str(
                                        getattr(req, "swirr_source", "lab_min")
                                        or "lab_min"
                                    )
                                    .strip()
                                    .lower()
                                )
                                if swirr_src_str == "poro_perm":
                                    swirr_log_v = _eval_swirr_scalar_from_config(
                                        p_f,
                                        k_f,
                                        rf_int_v,
                                        getattr(req, "swirr_config", None),
                                    )
                                else:
                                    swirr_log_v = scal_swirr_by_rt.get(
                                        rf_key or "",
                                        scal_swirr_by_rt.get("_global", 0.0),
                                    )
                            shf_raw = float(
                                sw_shf_leverett_j(
                                    k_f,
                                    p_f,
                                    tvd_f,
                                    eff_fwl,
                                    sample_ift,
                                    req.theta,
                                    req.gw,
                                    sample_ghc,
                                    a,
                                    b,
                                    swirr=swirr_log_v,
                                    unit=req.unit,
                                )
                            )
                        shf_clean = (
                            round(float(np.clip(shf_raw, 0.0, 1.0)), 5)
                            if math.isfinite(shf_raw)
                            else None
                        )

                    if shf_clean is not None:
                        if calibration_source == "choo":
                            row_entry: Dict[str, Any] = {
                                "DEPTH": round(float(md_v), 4),
                                "SW_CHOO": shf_clean,
                            }
                            if bool(getattr(req, "choo_save_as_shf", False)):
                                row_entry["SHF"] = shf_clean
                            well_rows_shf.append(row_entry)
                        else:
                            well_rows_shf.append(
                                {"DEPTH": round(float(md_v), 4), "SHF": shf_clean}
                            )
                        out_well_names.append(wn)
                        out_depths.append(round(float(md_v), 4))
                        out_tvd.append(round(tvd_f, 2))
                        out_zones.append(zn_clean)
                        out_phit.append(round(p_f, 5) if has_p else None)
                        out_perm.append(round(k_f, 5) if has_k else None)
                        out_rock_flags.append(rf_int_v)
                        out_shf.append(shf_clean)

                if well_rows_shf:
                    by_well_shf[wn] = well_rows_shf

        # Fallback to fzi_data if well_dfs produced no TVD rows
        if not wells_with_tvd:
            zones = fzi_data.get("zones") or ["Unknown"] * len(depths)
            tvd_list = fzi_data.get("tvd") or [None] * len(depths)
            if len(tvd_list) != len(depths):
                tvd_list = [None] * len(depths)
            has_any_tvd = any(
                tvd_v is not None and math.isfinite(float(tvd_v)) for tvd_v in tvd_list
            )
            if not has_any_tvd:
                raise ValueError(
                    "TVD is required for Saturation Height Function (SHF) calculation. "
                    "None of the selected wells have a TVD curve or directional survey."
                )
            for wn_f, p, k, d, tvd_v, rf, zn in zip(
                well_names,
                phit_arr,
                perm_arr,
                depths,
                tvd_list,
                rock_flags,
                zones,
                strict=False,
            ):
                if tvd_v is None or not math.isfinite(float(tvd_v)):
                    continue
                rf_key = str(int(rf)) if rf is not None else None
                is_non_res = (
                    (
                        rf is not None
                        and highest_flag is not None
                        and int(rf) == highest_flag
                    )
                    or rf_key is None
                    or rf_key not in fits
                )
                if is_non_res:
                    shf_v = 1.0
                else:
                    fit_p = fits[rf_key]
                    a = float(fit_p.get("a", 0.2))
                    b = abs(float(fit_p.get("b", 0.3)))
                    if model == "skelt_harrison":
                        c = float(fit_p.get("c", 1.5))
                        d_param = float(fit_p.get("d", 1.5))
                        shf_v = float(
                            sw_skelt_harrison(float(tvd_v), req.fwl, a, b, c, d_param)
                        )
                    elif model == "cuddy":
                        shf_v = float(
                            sw_shf_cuddy(
                                float(p) if p is not None else 0.0,
                                float(tvd_v),
                                req.fwl,
                                req.gw,
                                req.ghc,
                                a,
                                b,
                                unit=req.unit,
                            )
                        )
                    else:
                        shf_v = float(
                            sw_shf_leverett_j(
                                float(k) if k is not None else 10.0,
                                float(p) if p is not None else 0.0,
                                float(tvd_v),
                                req.fwl,
                                req.ift,
                                req.theta,
                                req.gw,
                                req.ghc,
                                a,
                                b,
                                unit=req.unit,
                            )
                        )
                shf_c = (
                    round(float(np.clip(shf_v, 0.0, 1.0)), 5)
                    if math.isfinite(shf_v)
                    else None
                )
                if shf_c is not None and d is not None:
                    by_well_shf.setdefault(str(wn_f), []).append(
                        {"DEPTH": float(d), "SHF": shf_c}
                    )
                    out_well_names.append(str(wn_f))
                    out_depths.append(float(d))
                    out_tvd.append(round(float(tvd_v), 2))
                    out_zones.append(str(zn))
                    out_phit.append(float(p) if math.isfinite(float(p)) else None)
                    out_perm.append(float(k) if math.isfinite(float(k)) else None)
                    out_rock_flags.append(int(rf) if rf is not None else None)
                    out_shf.append(shf_c)

        saved_wells = 0
        for wn, rows in by_well_shf.items():
            if req.save:
                _save_curves_to_well(project_id, wn, pd.DataFrame(rows))
            else:
                _update_in_memory_well_cache(project_id, wn, pd.DataFrame(rows))
        if req.save:
            saved_wells = len(by_well_shf)

        fit_qc: Dict[str, Any] = {}
        fit_warnings: List[str] = []
        if (
            model == "leverett_j"
            and calibration_source == "scal"
            and has_real_scal
            and not scal_df_fit.empty
            and fits_swn
        ):
            try:
                fit_qc, fit_warnings = _build_j_fit_qc(
                    scal_df_fit=scal_df_fit,
                    fits_swn=fits_swn,
                    fit_scope=fit_scope,
                    swirr_by_rt=scal_swirr_by_rt,
                    ift=float(req.ift),
                    theta_deg=float(req.theta),
                    swirr_source=str(
                        getattr(req, "swirr_source", "lab_min") or "lab_min"
                    )
                    .strip()
                    .lower(),
                    free_info=j_free_info,
                )
            except Exception as qc_err:  # QC must never break the calibration response
                logger.warning("J-fit QC failed: %s", qc_err)
            if j_sat_mode == "sw":
                sw_keys = sorted(fits_sw, key=lambda k: (not str(k).isdigit(), str(k)))
                if fit_scope == "global":
                    sw_keys = sw_keys[:1]
                for k_sw in sw_keys:
                    f_sw = fits_sw[k_sw]
                    if "swr" not in f_sw:
                        continue
                    lbl = "Global" if fit_scope == "global" else f"RT {k_sw}"
                    if f_sw.get("swr_fixed"):
                        fit_warnings.append(
                            f"{lbl}: too few plugs/points to estimate Swr; fixed at the prior Swr {f_sw['swr']:.3f}."
                        )
                    elif not f_sw.get("swr_resolved", True):
                        fit_warnings.append(
                            f"{lbl}: fitted Swr {f_sw['swr']:.3f} is poorly constrained "
                            f"(95% range {f_sw.get('swr_lo', 0):.3f}-{f_sw.get('swr_hi', 0):.3f}); "
                            "the data do not reach Swirr, so Swr and b trade off."
                        )
                    if (
                        f_sw.get("swr_prior") is not None
                        and abs(f_sw["swr"] - f_sw["swr_prior"]) > 0.10
                    ):
                        fit_warnings.append(
                            f"{lbl}: fitted Swr {f_sw['swr']:.3f} differs from the lab/poro-perm Swirr "
                            f"{f_sw['swr_prior']:.3f} by more than 0.10; review Swirr source or plug QC."
                        )

        scal_payload = {
            "pc": scal_df["PC"].tolist() if not scal_df.empty else [],
            "sw": scal_df["SW"].tolist() if not scal_df.empty else [],
            "swn": scal_df["SWN"].tolist() if not scal_df.empty else [],
            "swirr_calc": (
                scal_df["SWIRR_CALC"].tolist()
                if (not scal_df.empty and "SWIRR_CALC" in scal_df.columns)
                else []
            ),
            "j": scal_df["J"].tolist() if not scal_df.empty else [],
            "j_height": (
                scal_df["J_HEIGHT"].tolist()
                if (not scal_df.empty and "J_HEIGHT" in scal_df.columns)
                else []
            ),
            "h": scal_df["H"].tolist() if not scal_df.empty else [],
            "bvw": scal_df["BVW"].tolist() if not scal_df.empty else [],
            "phit": scal_df["PHIT"].tolist() if not scal_df.empty else [],
            "perm": scal_df["PERM"].tolist() if not scal_df.empty else [],
            "rock_flags": [int(x) for x in scal_df["ROCK_FLAG"].tolist()]
            if not scal_df.empty
            else [],
            "well_names": scal_df["Well"].tolist() if not scal_df.empty else [],
            "samples": scal_df["Sample"].tolist() if not scal_df.empty else [],
            "depths": (
                scal_df["DEPTH"].tolist()
                if (not scal_df.empty and "DEPTH" in scal_df.columns)
                else []
            ),
            "zones": (
                scal_df["ZONE"].tolist()
                if (not scal_df.empty and "ZONE" in scal_df.columns)
                else []
            ),
            "point_ids": (
                scal_df["POINT_ID"].tolist()
                if (not scal_df.empty and "POINT_ID" in scal_df.columns)
                else []
            ),
            "plug_ids": (
                scal_df["PLUG_ID"].tolist()
                if (not scal_df.empty and "PLUG_ID" in scal_df.columns)
                else []
            ),
            "fluid_systems": (
                scal_df["FLUID_SYSTEM"].tolist()
                if (not scal_df.empty and "FLUID_SYSTEM" in scal_df.columns)
                else []
            ),
            "excluded": (
                [bool(x) for x in scal_df["EXCLUDED"].tolist()]
                if (not scal_df.empty and "EXCLUDED" in scal_df.columns)
                else []
            ),
        }

        if calibration_source == "choo":
            if choo_missing_phie_wells:
                fit_warnings.append(
                    f"PHIE missing on {len(choo_missing_phie_wells)} well(s) ({', '.join(choo_missing_phie_wells[:5])}) — fell back to clean-sand limit (Swb = {CHOO_SWB_MIN})."
                )
            if choo_missing_swt_wells:
                fit_warnings.append(
                    f"SWT missing on {len(choo_missing_swt_wells)} well(s) ({', '.join(choo_missing_swt_wells[:5])}) — SW_CHOO computed without SWT parity metrics for those wells."
                )

            def _calc_parity(pairs: List[Tuple[float, float]]) -> Dict[str, Any]:
                if not pairs:
                    return {
                        "n": 0,
                        "rmse": None,
                        "mae": None,
                        "bias": None,
                        "r2": None,
                    }
                arr = np.asarray(pairs, dtype=float)
                pred = arr[:, 0]
                obs = arr[:, 1]
                diff = pred - obs
                rmse = float(np.sqrt(np.mean(diff**2)))
                mae = float(np.mean(np.abs(diff)))
                bias = float(np.mean(diff))
                ss_res = float(np.sum(diff**2))
                ss_tot = float(np.sum((obs - float(np.mean(obs))) ** 2))
                r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
                return {
                    "n": int(len(pairs)),
                    "rmse": round(rmse, 4),
                    "mae": round(mae, 4),
                    "bias": round(bias, 4),
                    "r2": round(r2, 4) if r2 is not None else None,
                }

            all_pairs: List[Tuple[float, float]] = []
            by_well_pairs: Dict[str, List[Tuple[float, float]]] = {}
            by_well_swb: Dict[str, List[float]] = {}
            for r in choo_diag_rows:
                w_k = r["well"]
                by_well_swb.setdefault(w_k, []).append(float(r["swb"]))
                if r["swt"] is not None:
                    pair = (float(r["sw_choo"]), float(r["swt"]))
                    all_pairs.append(pair)
                    by_well_pairs.setdefault(w_k, []).append(pair)

            parity_overall = _calc_parity(all_pairs)
            parity_by_well: List[Dict[str, Any]] = []
            for w_k in sorted(by_well_swb.keys()):
                pm = _calc_parity(by_well_pairs.get(w_k, []))
                swb_vals = by_well_swb[w_k]
                parity_by_well.append(
                    {
                        "well": w_k,
                        **pm,
                        "mean_swb": round(float(np.mean(swb_vals)), 4)
                        if swb_vals
                        else None,
                    }
                )

            max_pts = 6000
            if len(choo_diag_rows) > max_pts:
                idx_sample = np.linspace(0, len(choo_diag_rows) - 1, max_pts, dtype=int)
                plot_rows = [choo_diag_rows[int(i)] for i in idx_sample]
            else:
                plot_rows = choo_diag_rows

            choo_payload = {
                "b0": round(choo_b0, 4),
                "basis": "phit_swt",
                "total_points": len(choo_diag_rows),
                "iso_swb_curves": choo_iso_swb_curves(b0=choo_b0),
                "parity_overall": parity_overall,
                "parity_by_well": parity_by_well,
                "well_names": [r["well"] for r in plot_rows],
                "depths": [r["depth"] for r in plot_rows],
                "tvd": [r["tvd"] for r in plot_rows],
                "zones": [r["zone"] for r in plot_rows],
                "j": [r["j"] for r in plot_rows],
                "sw_choo": [r["sw_choo"] for r in plot_rows],
                "swt": [r["swt"] for r in plot_rows],
                "swb": [r["swb"] for r in plot_rows],
                "h": [r["h"] for r in plot_rows],
                "phit": [r["phit"] for r in plot_rows],
                "phie": [r["phie"] for r in plot_rows],
                "perm": [r["perm"] for r in plot_rows],
            }

        shf_anchors = [
            "mw-step-5-shf",
            "method-shf-choo"
            if calibration_source == "choo"
            else (
                "method-shf-pseudo-j"
                if calibration_source == "pseudo_j"
                else "method-shf-scal-models"
            ),
            "method-fwl-contact-optimizer",
        ]
        shf_warnings = list(fit_warnings or [])
        if skipped_no_tvd_wells:
            shf_warnings.append(
                f"Skipped {len(skipped_no_tvd_wells)} well(s) lacking directional TVD/TVDSS (MD is never substituted): {', '.join(skipped_no_tvd_wells[:5])}."
            )
        shf_output_curves = (
            (
                ["SW_CHOO", "SHF"]
                if bool(getattr(req, "choo_save_as_shf", False))
                else ["SW_CHOO"]
            )
            if calibration_source == "choo"
            else ["SW_SHF"]
        )
        shf_provenance = record_project_calc_provenance(
            project_id=project_id,
            module="shf",
            method=f"{model}_{calibration_source}",
            persist=bool(req.save),
            ssot_anchor=shf_anchors[0],
            ssot_anchors=shf_anchors,
            params_used={
                "model": {"value": model, "origin": "user"},
                "calibration_source": {"value": calibration_source, "origin": "user"},
                "fit_scope": {"value": fit_scope, "origin": "user"},
                "j_sat_mode": {"value": j_sat_mode, "origin": "user"},
                "fwl_tvdss": {
                    "value": fwl_zone_map or getattr(req, "fwl", None),
                    "origin": "calibrated" if fwl_zone_map else "user",
                },
                "fitted_rts": {"value": len(fits or {}), "origin": "calibrated"},
                **(
                    {"choo_b0": {"value": choo_b0, "origin": "user"}}
                    if calibration_source == "choo"
                    else {}
                ),
                **(
                    {"pseudo_j_pair": {"value": pseudo_j_pair, "origin": "project"}}
                    if calibration_source == "pseudo_j"
                    else {}
                ),
            },
            output_curve_names=shf_output_curves,
            units={"fwl_tvdss": "m TVDSS", "SW_SHF": "v/v", "SW_CHOO": "v/v"},
            qc=compute_qc_counts(out_shf, clip_min=0.0, clip_max=1.0),
            warnings=shf_warnings,
            basis="total"
            if calibration_source == "choo"
            else get_project_poro_sat_basis(project_id),
            scope={
                "mode": "zones" if req.zones else "full_well",
                "zones": list(req.zones or []),
                "n_rows": len(out_shf),
            },
            datum={"tvd_source": "TVDSS (directional survey / TVD curve required)"},
        )

        return {
            "project_id": project_id,
            "model": model,
            "calibration_source": calibration_source,
            "pseudo_j_form": pseudo_j_form,
            "pseudo_j_pair": pseudo_j_pair,
            "has_real_scal": has_real_scal,
            "fit_scope": fit_scope,
            "j_sat_mode": j_sat_mode,
            "fits": fits,
            "fits_swn": fits_swn if model == "leverett_j" else fits,
            "fits_sw": fits_sw if model == "leverett_j" else fits,
            "swirr_by_rt": scal_swirr_by_rt,
            "fit_qc": fit_qc,
            "fit_warnings": fit_warnings,
            "fwl_by_zone": fwl_zone_map,
            "scal_data": scal_payload,
            "pseudo_j_data": pseudo_j_payload,
            "choo_data": choo_payload,
            "saved": req.save,
            "saved_wells": saved_wells,
            "skipped_no_tvd_wells": skipped_no_tvd_wells,
            "provenance": shf_provenance,
            "data": {
                "well_names": out_well_names,
                "depths": out_depths,
                "tvd": out_tvd,
                "zones": out_zones,
                "phit": out_phit,
                "perm": out_perm,
                "rock_flags": out_rock_flags,
                "shf": out_shf,
            },
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"SHF computation failed: {e}"
        ) from e
