"""Workspace compute submodule: swirr."""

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
    _sanitize_for_json,
    get_project_poro_sat_basis,
)
from quick_pp.app.backend.services.provenance import (
    compute_qc_counts,
    record_project_calc_provenance,
)
from quick_pp.app.backend.services.rock_typing import _compute_fzi_data_sync
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import objects as db_objects
from quick_pp.rock_type import rock_typing
from quick_pp.saturation import (
    fit_swirr_correlation,
    swirr_rqi,
    swirr_semilog_k,
    swirr_timur,
)

from ._common import (
    SCAL_CYCLE_KEYS,
    SCAL_METHOD_KEYS,
    _eval_drt_indicator_scalar_or_array,
    _eval_swirr_scalar_from_config,
    _filter_fzi_data_by_wells,
    _get_filtered_well_df,
    _load_multi_well_dfs,
    _normalize_scal_choice_set,
    _normalize_scal_cycle,
    _normalize_scal_id_key,
    _normalize_scal_method,
    _record_well_model_config,
    _resolve_project_basis_contract,
    _resolve_scal_fluid_system,
    _resolve_scal_sample_zone,
    _save_curves_to_well,
    _update_in_memory_well_cache,
)
from ._schemas import (
    WorkspaceSwirrApplyRequest,
    WorkspaceSwirrFitRequest,
)

router = APIRouter()


def _extract_plug_swirr_at_ref_pc(
    pc_vals: np.ndarray,
    sw_vals: np.ndarray,
    extraction_mode: str,
    ref_pc_psi: float,
) -> Tuple[float, bool, float, float]:
    """Extract reference Swirr for a single SCAL plug at ref_pc_psi.

    Returns:
        Tuple of (extracted_swirr, valid_pc, max_pc, sw_at_max_pc)
    """
    order = np.argsort(pc_vals)
    pc_s = pc_vals[order]
    sw_s = sw_vals[order]
    max_pc = float(np.nanmax(pc_s))
    idx_max = int(np.nanargmax(pc_s))
    sw_min = float(np.nanmin(sw_s))
    sw_at_max = float(min(sw_s[idx_max], sw_min))

    mode = str(extraction_mode or "cutoff_pc").strip().lower()
    ref_pc = max(float(ref_pc_psi or 50.0), 0.1)

    if mode == "interp_pc":
        valid_pc = len(pc_s) >= 2
        if len(pc_s) >= 2:
            ln_pc = np.log(np.maximum(pc_s, 1e-4))
            ln_sw = np.log(np.clip(sw_s, 1e-3, 0.999))
            if float(np.std(ln_pc)) > 1e-6:
                slope, intercept = np.polyfit(ln_pc, ln_sw, 1)
                # Ensure physically non-increasing Sw with increasing Pc
                slope = min(float(slope), -0.01)
                sw_interp = float(np.exp(intercept + slope * math.log(ref_pc)))
                extracted = float(np.clip(sw_interp, 0.01, 0.99))
            else:
                extracted = float(np.clip(sw_min, 0.01, 0.99))
        else:
            extracted = float(np.clip(sw_min, 0.01, 0.99))
        return extracted, valid_pc, max_pc, sw_at_max

    # Default Mode A: cutoff_pc
    valid_pc = bool(max_pc >= ref_pc)
    extracted = float(np.clip(sw_min, 0.01, 0.99))
    return extracted, valid_pc, max_pc, sw_at_max


def _extract_project_scal_plugs_for_swirr(
    project_id: int,
    well_names: Optional[List[str]] = None,
    drt_method: str = "fzi",
    cutoffs: Optional[List[float]] = None,
    ift: float = 30.0,
    theta: float = 30.0,
    zones: Optional[List[str]] = None,
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
    pc_domain: str = "lab",
    plug_rt_overrides: Optional[Dict[str, int]] = None,
    plug_fluid_overrides: Optional[Dict[str, str]] = None,
    fluid_lab_overrides: Optional[Dict[str, Dict[str, float]]] = None,
    methods: Optional[List[str]] = None,
    cycles: Optional[List[str]] = None,
    group_counts_out: Optional[Dict[str, Dict[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """Extract plug-level SCAL drainage curves and matched CPORE/CPERM/ROCK_FLAG across project wells."""
    cutoffs_list = sorted(float(c) for c in (cutoffs or [0.5, 1.2, 2.5, 5.0]))
    fzi_data = _filter_fzi_data_by_wells(_compute_fzi_data_sync(project_id), well_names)
    phit_arr = np.asarray(fzi_data["phit"], dtype=float)
    perm_arr = np.asarray(fzi_data["perm"], dtype=float)
    rock_flags = fzi_data["rock_flags"]
    fzi_wells = fzi_data["well_names"]

    if not any(rf is not None for rf in rock_flags) and len(phit_arr) > 0:
        valid_mask = (phit_arr > 0) & (phit_arr < 1.0) & (perm_arr > 0)
        vsh_raw_sw = fzi_data.get("vsh")
        vsh_arr_sw = (
            np.asarray(
                [v if v is not None else np.nan for v in vsh_raw_sw], dtype=float
            )
            if vsh_raw_sw and len(vsh_raw_sw) == len(phit_arr)
            else np.full_like(phit_arr, np.nan, dtype=float)
        )
        ind_arr = np.full_like(phit_arr, np.nan, dtype=float)
        ind_vals, hib, _ = _eval_drt_indicator_scalar_or_array(
            phit_arr[valid_mask],
            perm_arr[valid_mask],
            drt_method,
            vsh=vsh_arr_sw[valid_mask],
        )
        ind_arr[valid_mask] = ind_vals
        rf_arr = rock_typing(ind_arr, cut_offs=cutoffs_list, higher_is_better=hib)
        rock_flags = [int(v) if not np.isnan(v) else None for v in np.asarray(rf_arr)]

    valid_flags = sorted({int(rf) for rf in rock_flags if rf is not None})
    highest_flag = max(valid_flags) if len(valid_flags) > 1 else None
    reservoir_flags = [
        rf for rf in valid_flags if highest_flag is None or rf < highest_flag
    ] or ([1, 2, 3] if not valid_flags else valid_flags)

    # Vshale DRT: pre-compute per-RT poro-perm trendlines from log background.
    # Fit log10(k) = m*phi + c for each RT using the well-log background points.
    # Used to classify SCAL plugs by proximity when VSH is unavailable on plugs.
    _vsh_rt_trends: Dict[int, Tuple[float, float]] = {}
    _is_vshale_drt = str(drt_method or "fzi").strip().lower() == "vshale"
    if _is_vshale_drt and len(phit_arr) > 0:
        valid_bg = (
            (phit_arr > 0.001)
            & (phit_arr < 1.0)
            & (perm_arr > 1e-4)
            & np.isfinite(phit_arr)
            & np.isfinite(perm_arr)
        )
        phi_bg = phit_arr[valid_bg]
        logk_bg = np.log10(np.maximum(perm_arr[valid_bg], 1e-4))
        rf_bg = np.array(
            [int(rf) if rf is not None else -1 for rf in rock_flags], dtype=float
        )[valid_bg]
        for _rt in sorted({int(r) for r in rf_bg if r >= 1}):
            _mask = rf_bg == _rt
            if _mask.sum() < 2:
                _vsh_rt_trends[_rt] = (
                    0.0,
                    float(np.median(logk_bg[_mask])) if _mask.any() else 0.0,
                )
                continue
            try:
                _m, _c = np.polyfit(phi_bg[_mask], logk_bg[_mask], 1)
                _vsh_rt_trends[_rt] = (float(_m), float(_c))
            except Exception:
                _vsh_rt_trends[_rt] = (0.0, float(np.median(logk_bg[_mask])))

    allowed_zones_set = (
        {str(z).strip() for z in zones if str(z).strip()} if zones else None
    )
    min_d_filter = float(min_depth) if min_depth is not None else None
    max_d_filter = float(max_depth) if max_depth is not None else None
    methods_filter = _normalize_scal_choice_set(
        methods, _normalize_scal_method, SCAL_METHOD_KEYS
    )
    cycles_filter = _normalize_scal_choice_set(
        cycles, _normalize_scal_cycle, SCAL_CYCLE_KEYS
    )

    plug_records: List[Dict[str, Any]] = []
    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=project_id)
        allowed_wn_tokens = (
            {_canonical_well_token(w) for w in well_names if _canonical_well_token(w)}
            if well_names
            else None
        )
        for wn in proj.get_well_names():
            if allowed_wn_tokens and _canonical_well_token(wn) not in allowed_wn_tokens:
                continue
            try:
                anc = proj.get_well_ancillary_data(wn)
            except Exception:
                continue
            core_data = (anc or {}).get("core_data") or {}
            well_df_cache: Optional[pd.DataFrame] = None
            for sname, sample in core_data.items():
                pc_df = sample.get("pc")
                if pc_df is None or pc_df.empty:
                    continue
                s_depth = float(sample.get("depth") or 0.0)
                if min_d_filter is not None and s_depth > 0 and s_depth < min_d_filter:
                    continue
                if max_d_filter is not None and s_depth > 0 and s_depth > max_d_filter:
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

                if cpore is None or cperm is None:
                    import re as _re

                    def _norm_stem(val: Any) -> str:
                        base = str(val or "").split("@")[0].strip().upper()
                        base = _re.sub(r"^(PLUG|SAMPLE|RCA|SCAL)[\s_\-]*", "", base)
                        m_s = _re.match(r"^(\d+)[A-Z]$", base)
                        return m_s.group(1) if m_s else base

                    target_stem = _norm_stem(sname)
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
                            target_stem and _norm_stem(other_name) == target_stem
                        )
                        if not (dist <= 0.50 or (same_stem and dist <= 2.50)):
                            continue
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
                                    best_perm_cand is None or score < best_perm_cand[0]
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
                                    best_poro_cand is None or score < best_poro_cand[0]
                                ):
                                    best_poro_cand = (score, pv)
                    if cpore is None and best_poro_cand is not None:
                        cpore = best_poro_cand[1]
                    if cperm is None and best_perm_cand is not None:
                        cperm = best_perm_cand[1]

                near_rock_flag: Optional[int] = None
                if s_depth > 0 or allowed_zones_set is not None:
                    try:
                        if well_df_cache is None:
                            well_df_cache = _get_filtered_well_df(project_id, wn)
                    except Exception:
                        pass
                s_zone = _resolve_scal_sample_zone(s_depth, well_df_cache, anc)
                if allowed_zones_set is not None and s_zone not in allowed_zones_set:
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
                                if rf_col in near_row and pd.notna(near_row[rf_col]):
                                    rf_cand = int(float(near_row[rf_col]))
                                    if rf_cand >= 1:
                                        near_rock_flag = rf_cand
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
                                            well_df_cache.loc[valid_cp.index, "DEPTH"]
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
                                            well_df_cache.loc[valid_ck.index, "DEPTH"]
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

                if cpore is None:
                    cpore = 0.18
                elif cpore > 1.0:
                    cpore = cpore / 100.0
                if cperm is None:
                    cperm = 50.0
                if not (0 < cpore < 1 and cperm > 0):
                    continue

                if _is_vshale_drt and _vsh_rt_trends:
                    # Vshale DRT: classify plug by nearest poro-perm trendline.
                    # VSH not available on SCAL plugs; use log10(k) proximity.
                    _plug_logk = math.log10(max(cperm, 1e-4))
                    _best_rt, _best_dist = 1, float("inf")
                    for _rt_key, (_m_t, _c_t) in _vsh_rt_trends.items():
                        _pred_logk = _m_t * cpore + _c_t
                        _dist = abs(_plug_logk - _pred_logk)
                        if _dist < _best_dist:
                            _best_dist = _dist
                            _best_rt = _rt_key
                    rf_val = _best_rt
                else:
                    ind_val_plug, hib_plug, _ = _eval_drt_indicator_scalar_or_array(
                        cpore, cperm, drt_method
                    )
                    _rt_raw = rock_typing(
                        ind_val_plug, cutoffs_list, higher_is_better=hib_plug
                    )
                    _rt_scalar = _rt_raw.item() if hasattr(_rt_raw, "item") else _rt_raw
                    if not (
                        isinstance(_rt_scalar, (int, float))
                        and math.isfinite(float(_rt_scalar))
                    ):
                        rf_val = near_rock_flag if near_rock_flag is not None else 1
                    else:
                        rf_val = int(_rt_scalar)
                    if rf_val < 1:
                        rf_val = near_rock_flag if near_rock_flag is not None else 1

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

                # Detect experiment type / test method before any group filtering so
                # the pre-filter counts reported to the UI are complete.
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
                raw_max_pc = float(
                    np.nanmax(
                        pd.to_numeric(sub_pc[pc_col], errors="coerce").to_numpy(
                            dtype=float
                        )
                    )
                )
                plug_method = _normalize_scal_method(exp_type)
                if plug_method == "other" and raw_max_pc > 1000.0:
                    # Untyped curves reaching >1000 psi are almost always mercury injection
                    plug_method = "micp"

                # Per-point cycle labels. Plugs and points are never dropped by the
                # method/cycle group filter: every plug is returned with `in_group` and a
                # point-aligned `cycle_curve`, so the UI always holds the full dataset and
                # point ids (index-based) stay stable when the filter changes.
                cyc_all = (
                    sub_pc[cycle_col].map(_normalize_scal_cycle).to_numpy(dtype=object)
                    if cycle_col
                    else np.full(len(sub_pc), "drainage", dtype=object)
                )
                pc_vals = pd.to_numeric(sub_pc[pc_col], errors="coerce").to_numpy(
                    dtype=float
                )
                sw_vals = pd.to_numeric(sub_pc[sw_col], errors="coerce").to_numpy(
                    dtype=float
                )
                valid_pc_mask = (
                    np.isfinite(pc_vals)
                    & np.isfinite(sw_vals)
                    & (pc_vals > 0)
                    & (sw_vals > 0)
                )
                pc_vals = pc_vals[valid_pc_mask]
                sw_vals = sw_vals[valid_pc_mask]
                cyc_vals = cyc_all[valid_pc_mask]
                if len(pc_vals) < 1:
                    continue
                present_cycles = sorted({str(c) for c in cyc_vals})
                plug_cycle = present_cycles[0] if len(present_cycles) == 1 else "mixed"
                in_group = methods_filter is None or plug_method in methods_filter
                if in_group and cycles_filter is not None:
                    in_group = any(c in cycles_filter for c in present_cycles)
                if group_counts_out is not None:
                    m_counts = group_counts_out.setdefault("methods", {})
                    m_counts[plug_method] = m_counts.get(plug_method, 0) + 1
                    c_counts = group_counts_out.setdefault("cycles", {})
                    for cyc in present_cycles:
                        c_counts[cyc] = c_counts.get(cyc, 0) + 1
                if np.nanmax(sw_vals) > 1.5:
                    sw_vals = sw_vals / 100.0
                sw_vals = np.clip(sw_vals, 0.01, 1.0)

                # Resolve per-plug lab fluid system and compute both lab and reservoir Pc curves
                plug_id_norm = f"{wn}::{sname}"
                pc_dom = str(pc_domain or "lab").strip().lower()
                (
                    fluid_sys,
                    ift_lab,
                    theta_lab,
                    lab_den,
                    res_num,
                ) = _resolve_scal_fluid_system(
                    exp_type,
                    float(np.nanmax(pc_vals)),
                    ift,
                    theta,
                    (plug_fluid_overrides or {}).get(plug_id_norm),
                    lab_overrides=fluid_lab_overrides,
                )
                pc_lab_vals = pc_vals.copy()
                pc_res_vals = pc_lab_vals * (res_num / lab_den)
                active_pc_vals = pc_res_vals if pc_dom == "reservoir" else pc_lab_vals

                order = np.argsort(pc_lab_vals)
                pc_sorted = [round(float(x), 4) for x in active_pc_vals[order]]
                pc_lab_sorted = [round(float(x), 4) for x in pc_lab_vals[order]]
                pc_res_sorted = [round(float(x), 4) for x in pc_res_vals[order]]
                sw_sorted = [round(float(x), 4) for x in sw_vals[order]]
                cycle_sorted = [str(c) for c in cyc_vals[order]]

                auto_rt_val = int(rf_val)
                eff_rt_val = int(
                    (plug_rt_overrides or {}).get(plug_id_norm, auto_rt_val)
                )

                plug_records.append(
                    {
                        "plug_id": plug_id_norm,
                        "well": str(wn),
                        "sample": str(sname),
                        "depth": round(float(s_depth), 2),
                        "zone": s_zone,
                        "rt": eff_rt_val,
                        "auto_rt": auto_rt_val,
                        "cpore": round(float(cpore), 4),
                        "cperm": round(float(cperm), 4),
                        "experiment_type": exp_type,
                        "method": plug_method,
                        "cycle": plug_cycle,
                        "cycle_curve": cycle_sorted,
                        "in_group": bool(in_group),
                        "fluid_system": fluid_sys,
                        "ift_lab": round(float(ift_lab), 2),
                        "theta_lab": round(float(theta_lab), 2),
                        "ift_cos_lab": round(float(lab_den), 4),
                        "ift_cos_res": round(float(res_num), 4),
                        "scale_factor": round(float(res_num / lab_den), 4),
                        "pc_domain": pc_dom,
                        "pc_curve": pc_sorted,
                        "pc_lab_curve": pc_lab_sorted,
                        "pc_res_curve": pc_res_sorted,
                        "sw_curve": sw_sorted,
                    }
                )

    # Synthesize representative SCAL plugs for reservoir rock types if project has < 3 plugs
    rf_arr_full = np.array(
        [int(r) if r is not None else -1 for r in rock_flags], dtype=int
    )
    default_well = fzi_wells[0] if fzi_wells else "Project"
    if len(plug_records) < 3 and not allowed_zones_set:
        for rf_int in reservoir_flags:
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
                else max(0.24 - 0.04 * (rf_int - 1), 0.08)
            )
            k_med = (
                float(np.nanmedian(perm_arr[mask_rf]))
                if np.any(mask_rf)
                else max(250.0 / (4.0 ** (rf_int - 1)), 1.0)
            )
            for p_idx, mult in enumerate((0.75, 1.0, 1.30)):
                p_plug = float(np.clip(p_med * (0.92 + 0.08 * p_idx), 0.05, 0.36))
                k_plug = float(max(k_med * mult, 0.05))
                rqi_ratio = math.sqrt(k_plug / p_plug)
                swirr_true = float(
                    np.clip(
                        0.28 * (rqi_ratio**-0.32) * (1.0 + 0.04 * (p_idx - 1)),
                        0.04,
                        0.65,
                    )
                )
                pc_grid = [2.0, 5.0, 12.0, 25.0, 45.0, 75.0, 120.0]
                sw_grid = [
                    round(
                        float(
                            np.clip(
                                swirr_true
                                + (1.0 - swirr_true) * ((pc_v / 1.5) ** -0.42),
                                swirr_true,
                                0.99,
                            )
                        ),
                        4,
                    )
                    for pc_v in pc_grid
                ]
                sname_syn = f"SYN_RT{rf_int}_{p_idx + 1}"
                syn_pid = f"{default_well}::{sname_syn}"
                eff_syn_rt = int((plug_rt_overrides or {}).get(syn_pid, rf_int))
                plug_records.append(
                    {
                        "plug_id": syn_pid,
                        "well": str(default_well),
                        "sample": sname_syn,
                        "depth": round(1500.0 + rf_int * 25.0 + p_idx * 3.5, 2),
                        "zone": "Unknown",
                        "rt": eff_syn_rt,
                        "auto_rt": int(rf_int),
                        "cpore": round(p_plug, 4),
                        "cperm": round(k_plug, 4),
                        "experiment_type": "reservoir",
                        "fluid_system": "reservoir",
                        "ift_lab": round(float(ift), 2),
                        "theta_lab": round(float(theta), 2),
                        "pc_domain": str(pc_domain or "lab").strip().lower(),
                        "pc_curve": pc_grid,
                        "pc_lab_curve": pc_grid,
                        "pc_res_curve": pc_grid,
                        "sw_curve": sw_grid,
                    }
                )

    return plug_records


@router.post(
    "/swirr/fit",
    summary="Extract SCAL plug reference Swirr and fit multi-well Swirr correlations (RQI, Semi-Log k, or Timur)",
)
def workspace_swirr_fit(
    project_id: int, req: WorkspaceSwirrFitRequest
) -> Dict[str, Any]:
    """Extract SCAL plug Swirr at reference Pc and fit global or per-rock-type correlation coefficients."""
    try:
        extraction_mode = (
            str(req.extraction_mode or req.extractionMode or "cutoff_pc")
            .strip()
            .lower()
        )
        if extraction_mode not in ("cutoff_pc", "interp_pc"):
            extraction_mode = "cutoff_pc"

        ref_pc = float(
            req.reference_pc_psi
            if req.reference_pc_psi is not None
            else (req.referencePcPsi if req.referencePcPsi is not None else 50.0)
        )
        pc_domain = str(req.pc_domain or req.pcDomain or "lab").strip().lower()
        if pc_domain not in ("lab", "reservoir"):
            pc_domain = "lab"
        equation_type = (
            str(req.equation_type or req.equationType or "rqi_power").strip().lower()
        )
        if equation_type not in ("rqi_power", "semilog_k", "timur"):
            equation_type = "rqi_power"

        fit_scope = str(req.fit_scope or req.fitScope or "global").strip().lower()
        if fit_scope not in ("global", "per_rt"):
            fit_scope = "global"

        swirr_min = float(
            req.swirr_min
            if req.swirr_min is not None
            else (req.swirrMin if req.swirrMin is not None else 0.03)
        )
        swirr_max = float(
            req.swirr_max
            if req.swirr_max is not None
            else (req.swirrMax if req.swirrMax is not None else 0.85)
        )
        if swirr_max <= swirr_min:
            swirr_max = min(0.99, swirr_min + 0.20)

        excl_raw = (
            req.excluded_plug_ids
            if req.excluded_plug_ids is not None
            else (req.excludedPlugIds or [])
        )
        excluded_set = set()
        for x in excl_raw:
            x_s = str(x).strip()
            if x_s:
                if "::" not in x_s and ":" in x_s:
                    excluded_set.add(x_s.replace(":", "::", 1))
                else:
                    excluded_set.add(x_s)

        raw_rt_ov = (
            req.plug_rt_overrides
            if req.plug_rt_overrides is not None
            else (req.plugRtOverrides or {})
        )
        norm_rt_ov: Dict[str, int] = {}
        for k_ov, v_ov in (raw_rt_ov or {}).items():
            nk = _normalize_scal_id_key(k_ov)
            try:
                rv = int(v_ov)
                if nk and rv >= 1:
                    norm_rt_ov[nk] = rv
            except (TypeError, ValueError):
                pass

        raw_fl_ov = (
            req.plug_fluid_overrides
            if req.plug_fluid_overrides is not None
            else (req.plugFluidOverrides or {})
        )
        norm_fl_ov: Dict[str, str] = {}
        for k_ov, v_ov in (raw_fl_ov or {}).items():
            nk = _normalize_scal_id_key(k_ov)
            sv = str(v_ov or "").strip().lower()
            if nk and sv in ("micp", "air_brine", "lab_oil_brine", "reservoir"):
                norm_fl_ov[nk] = sv

        # Normalise per-system lab IFT/theta overrides
        raw_lab_ov = (
            req.fluid_lab_overrides
            if req.fluid_lab_overrides is not None
            else (req.fluidLabOverrides or {})
        )
        _valid_sys = {"micp", "air_brine", "lab_oil_brine", "reservoir"}
        norm_lab_ov: Dict[str, Dict[str, float]] = {}
        for sys_k, sys_v in (raw_lab_ov or {}).items():
            sk = str(sys_k or "").strip().lower()
            if sk in _valid_sys and isinstance(sys_v, dict):
                entry: Dict[str, float] = {}
                if "ift_lab" in sys_v and sys_v["ift_lab"] is not None:
                    try:
                        entry["ift_lab"] = float(sys_v["ift_lab"])
                    except (TypeError, ValueError):
                        pass
                if "theta_lab" in sys_v and sys_v["theta_lab"] is not None:
                    try:
                        entry["theta_lab"] = float(sys_v["theta_lab"])
                    except (TypeError, ValueError):
                        pass
                if entry:
                    norm_lab_ov[sk] = entry

        cutoffs_list = sorted(
            float(c) for c in (req.cutoffs or [0.5, 1.2, 2.5, 5.0]) if c is not None
        )
        group_counts: Dict[str, Dict[str, int]] = {"methods": {}, "cycles": {}}
        raw_plugs = _extract_project_scal_plugs_for_swirr(
            project_id,
            well_names=req.well_names,
            drt_method=req.drt_method,
            cutoffs=req.cutoffs,
            ift=req.ift,
            theta=req.theta,
            zones=req.zones,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            pc_domain=pc_domain,
            plug_rt_overrides=norm_rt_ov,
            plug_fluid_overrides=norm_fl_ov,
            fluid_lab_overrides=norm_lab_ov or None,
            methods=req.methods,
            cycles=req.cycles,
            group_counts_out=group_counts,
        )

        plug_rows: List[Dict[str, Any]] = []
        cycles_sel = _normalize_scal_choice_set(
            req.cycles, _normalize_scal_cycle, SCAL_CYCLE_KEYS
        )
        for p in raw_plugs:
            pc_full = np.asarray(p["pc_curve"], dtype=float)
            sw_full = np.asarray(p["sw_curve"], dtype=float)
            cyc_curve = p.get("cycle_curve") or ["drainage"] * len(pc_full)
            pt_mask = np.ones(len(pc_full), dtype=bool)
            if cycles_sel is not None and len(cyc_curve) == len(pc_full):
                pt_mask = np.array([c in cycles_sel for c in cyc_curve], dtype=bool)
            in_group = bool(p.get("in_group", True)) and bool(pt_mask.any())
            # Extract Swirr from the in-cycle points only (all points if none match, so
            # out-of-group plugs still get display values).
            pc_arr = pc_full[pt_mask] if pt_mask.any() else pc_full
            sw_arr = sw_full[pt_mask] if pt_mask.any() else sw_full
            ext_swirr, valid_pc, max_pc, sw_at_max = _extract_plug_swirr_at_ref_pc(
                pc_arr, sw_arr, extraction_mode, ref_pc
            )
            cpore = float(p["cpore"])
            cperm = float(p["cperm"])
            rqi_ratio = math.sqrt(cperm / max(0.001, cpore))
            rqi_um = 0.0314 * rqi_ratio
            phiz = cpore / max(1e-4, 1.0 - cpore)
            fzi_um = rqi_um / max(1e-6, phiz)
            pid = str(p["plug_id"])
            is_excl = pid in excluded_set or pid.replace("::", ":", 1) in excluded_set
            is_incl = bool(valid_pc and not is_excl and in_group)

            method = p.get("method") or _normalize_scal_method(p.get("experiment_type"))
            fluid_sys_p = str(p.get("fluid_system") or "")
            qc_flags: List[str] = []
            if (method == "micp") != (fluid_sys_p == "micp") and method != "other":
                qc_flags.append("fluid_mismatch")
            if not valid_pc:
                qc_flags.append("max_pc_below_ref")
            n_pts = len(pc_arr)
            if method == "porous_plate" and n_pts >= 3:
                # Hint only: Sw still dropping at the last pressure step suggests the plate
                # was not left to equilibrium.
                if float(sw_arr[-2] - sw_arr[-1]) > 0.03:
                    qc_flags.append("no_equilibrium_end")
            if method == "centrifuge" and n_pts < 5:
                qc_flags.append("few_speeds")
            if method == "micp" and n_pts >= 3 and float(sw_arr[0]) < 0.85:
                # Hint only: first intrusion point already well below 1.0 suggests
                # surface conformance / closure was not corrected.
                qc_flags.append("no_closure_correction")

            plug_rows.append(
                {
                    **p,
                    "method": method,
                    "cycle": p.get("cycle") or "drainage",
                    "cycle_curve": list(cyc_curve),
                    "in_group": in_group,
                    "qc_flags": qc_flags,
                    "rqi_ratio": round(rqi_ratio, 4),
                    "rqi": round(rqi_um, 4),
                    "fzi": round(fzi_um, 3),
                    "max_pc": round(max_pc, 2),
                    "sw_at_max_pc": round(sw_at_max, 4),
                    "extracted_swirr": round(ext_swirr, 4),
                    "valid_pc": valid_pc,
                    "excluded": is_excl,
                    "included": is_incl,
                }
            )

        # Fit global and per-RT rules on included plugs
        incl_plugs = [p for p in plug_rows if p["included"]]
        if not incl_plugs:
            # Fallback to non-excluded plugs if the Pc cutoff filtered everything out,
            # but never pull in plugs outside the selected method/cycle group.
            grp = [p for p in plug_rows if p["in_group"]]
            incl_plugs = [p for p in grp if not p["excluded"]] or grp

        def _fit_subset(subset: List[Dict[str, Any]], scope_key: str) -> Dict[str, Any]:
            if (
                not req.auto_fit
                and isinstance(req.rules, dict)
                and scope_key in req.rules
                and isinstance(req.rules[scope_key], dict)
            ):
                man = req.rules[scope_key]
                a_m = float(man.get("a", 0.28))
                b_m = float(man.get("b", 0.35))
                c_m = (
                    float(man.get("c", 0.50))
                    if (equation_type == "timur" and man.get("c") is not None)
                    else (0.50 if equation_type == "timur" else None)
                )
                if not subset:
                    return {
                        "scope": scope_key,
                        "a": round(a_m, 4),
                        "b": round(b_m, 4),
                        "c": round(c_m, 4) if c_m is not None else None,
                        "r2": 0.0,
                        "rmse": 0.0,
                        "count": 0,
                    }
                phi_s = np.array([float(x["cpore"]) for x in subset], dtype=float)
                k_s = np.array([float(x["cperm"]) for x in subset], dtype=float)
                sw_s = np.array(
                    [float(x["extracted_swirr"]) for x in subset], dtype=float
                )
                if equation_type == "semilog_k":
                    pred_s = np.asarray(
                        swirr_semilog_k(k_s, a_m, b_m, swirr_min, swirr_max),
                        dtype=float,
                    )
                elif equation_type == "timur":
                    pred_s = np.asarray(
                        swirr_timur(
                            phi_s, k_s, a_m, b_m, c_m or 0.5, swirr_min, swirr_max
                        ),
                        dtype=float,
                    )
                else:
                    pred_s = np.asarray(
                        swirr_rqi(phi_s, k_s, a_m, b_m, swirr_min, swirr_max),
                        dtype=float,
                    )
                res = sw_s - pred_s
                rmse_v = float(np.sqrt(np.mean(res**2)))
                ss_res = float(np.sum(res**2))
                ss_tot = float(np.sum((sw_s - np.mean(sw_s)) ** 2))
                r2_v = (
                    max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0
                )
                return {
                    "scope": scope_key,
                    "a": round(a_m, 4),
                    "b": round(b_m, 4),
                    "c": round(c_m, 4) if c_m is not None else None,
                    "r2": round(r2_v, 4),
                    "rmse": round(rmse_v, 4),
                    "count": len(subset),
                }

            phi_s = [float(x["cpore"]) for x in subset]
            k_s = [float(x["cperm"]) for x in subset]
            sw_s = [float(x["extracted_swirr"]) for x in subset]
            fit_res = fit_swirr_correlation(
                phi_s,
                k_s,
                sw_s,
                equation_type=equation_type,
                swirr_min=swirr_min,
                swirr_max=swirr_max,
            )
            return {
                "scope": scope_key,
                **fit_res,
            }

        rules_out: Dict[str, Dict[str, Any]] = {}
        global_rule = _fit_subset(incl_plugs, "global")
        rules_out["global"] = global_rule

        # Ensure all rock types defined by cutoffs are included even if zero plugs fall into them
        cutoff_rts = set(range(1, len(cutoffs_list) + 2))
        plug_rts = {int(p["rt"]) for p in plug_rows if p.get("rt") is not None}
        all_rts = sorted(cutoff_rts | plug_rts)
        for rt_val in all_rts:
            rt_key = str(rt_val)
            rt_subset = [p for p in incl_plugs if int(p["rt"]) == rt_val]
            if len(rt_subset) >= 1:
                rules_out[rt_key] = _fit_subset(rt_subset, rt_key)
            elif (
                isinstance(req.rules, dict)
                and rt_key in req.rules
                and isinstance(req.rules[rt_key], dict)
            ):
                rules_out[rt_key] = _fit_subset(rt_subset, rt_key)
            else:
                rules_out[rt_key] = {
                    **global_rule,
                    "scope": rt_key,
                    "count": 0,
                    "r2": None,
                    "rmse": None,
                    "is_fallback": True,
                }

        cfg_eval = {
            "extractionMode": extraction_mode,
            "pcDomain": pc_domain,
            "referencePcPsi": ref_pc,
            "equationType": equation_type,
            "fitScope": fit_scope,
            "swirrMin": swirr_min,
            "swirrMax": swirr_max,
            "rules": rules_out,
            "excludedPlugIds": sorted(excluded_set),
            "plugRtOverrides": norm_rt_ov,
            "plugFluidOverrides": norm_fl_ov,
            "methods": sorted(req.methods or []),
            "cycles": sorted(req.cycles or []),
        }

        for p in plug_rows:
            mod_swirr = _eval_swirr_scalar_from_config(
                p["cpore"], p["cperm"], p["rt"], cfg_eval
            )
            p["modeled_swirr"] = round(float(mod_swirr), 4)
            p["residual"] = round(float(p["extracted_swirr"]) - float(mod_swirr), 4)

        valid_count = sum(1 for p in plug_rows if p["valid_pc"])
        incl_count = sum(1 for p in plug_rows if p["included"])
        swirr_fit_prov = record_project_calc_provenance(
            project_id=project_id,
            module="swirr_corr",
            method=f"swirr_{equation_type}",
            persist=False,
            ssot_anchor="mw-standalone-scal-relperm",
            ssot_anchors=[
                "mw-standalone-scal-relperm",
                "method-scal-pc-swirr",
                "method-relperm-and-swof",
            ],
            params_used={
                "equation_type": {"value": equation_type, "origin": "user"},
                "extraction_mode": {"value": extraction_mode, "origin": "user"},
                "pc_domain": {"value": pc_domain, "origin": "user"},
                "reference_pc_psi": {"value": float(ref_pc), "origin": "user"},
                "fit_scope": {"value": fit_scope, "origin": "user"},
                "included_plugs": {
                    "value": f"{incl_count}/{len(plug_rows)}",
                    "origin": "calibrated",
                },
            },
            units={"reference_pc_psi": "psi"},
            qc={
                "n_total": len(plug_rows),
                "n_valid": valid_count,
                "n_nan": len(plug_rows) - valid_count,
                "n_clipped": 0,
            },
            warnings=[],
            basis=get_project_poro_sat_basis(project_id),
        )

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "config": cfg_eval,
                "rules": rules_out,
                "plugs": plug_rows,
                "valid_plug_count": valid_count,
                "included_plug_count": incl_count,
                "total_plug_count": len(plug_rows),
                "group_counts": group_counts,
                "provenance": swirr_fit_prov,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Swirr correlation fit failed: {e}"
        ) from e


@router.post(
    "/swirr/apply",
    summary="Apply fitted Swirr correlation model to well logs across project wells and compute SWIRR curve",
)
def workspace_swirr_apply(
    project_id: int, req: WorkspaceSwirrApplyRequest
) -> Dict[str, Any]:
    """Evaluate continuous SWIRR curve across project wells from porosity, permeability, and rock type logs."""
    try:
        cfg = dict(req.config or {})
        eq = (
            str(cfg.get("equationType") or cfg.get("equation_type") or "rqi_power")
            .strip()
            .lower()
        )
        scope = (
            str(cfg.get("fitScope") or cfg.get("fit_scope") or "global").strip().lower()
        )
        s_min = float(cfg.get("swirrMin") or cfg.get("swirr_min") or 0.03)
        s_max = float(cfg.get("swirrMax") or cfg.get("swirr_max") or 0.85)
        rules = cfg.get("rules") or {}

        well_dfs = _load_multi_well_dfs(project_id, well_names=req.well_names)
        if not well_dfs:
            raise ValueError("No wells found in project to apply SWIRR.")

        phie_pref = _resolve_project_basis_contract(project_id, req.phie_col).phi_col
        perm_pref = str(req.perm_col or "PERM_TRANS").strip().upper()
        rt_pref = str(req.rt_col or "ROCK_FLAG").strip().upper()
        cutoffs_list = sorted(float(c) for c in (req.cutoffs or [0.5, 1.2, 2.5, 5.0]))

        out_well_names: List[str] = []
        out_depths: List[float] = []
        out_phit: List[Optional[float]] = []
        out_perm: List[Optional[float]] = []
        out_rock_flags: List[Optional[int]] = []
        out_swirr: List[Optional[float]] = []
        well_summaries: List[Dict[str, Any]] = []
        saved_wells = 0

        for w_df in well_dfs:
            if w_df.empty or "DEPTH" not in w_df.columns:
                continue
            wn = str(w_df["WELL_NAME"].iloc[0])
            w_sorted = w_df.sort_values("DEPTH").reset_index(drop=True)
            d_s = pd.to_numeric(w_sorted["DEPTH"], errors="coerce")

            # Resolve porosity column
            p_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
            p_candidates = [phie_pref] + [
                c
                for c in ("PHIE", "PHIT", "POROSITY", "POR", "CPORE")
                if c != phie_pref
            ]
            for pcol in p_candidates:
                if pcol in w_sorted.columns:
                    ps = pd.to_numeric(w_sorted[pcol], errors="coerce")
                    ps = ps.where(ps > 0, np.nan)
                    if ps.notna().any() and float(ps.median()) > 1.0:
                        ps = ps / 100.0
                    p_s = p_s.combine_first(ps)

            # Resolve permeability column & track dominant driver for provenance/circularity checks
            k_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
            k_col_counts: Dict[str, int] = {}
            k_candidates = [perm_pref] + [
                c
                for c in ("PERM_TRANS", "PERM", "KLOGH", "PERMEABILITY", "K", "CPERM")
                if c != perm_pref
            ]
            for kcol in k_candidates:
                if kcol in w_sorted.columns:
                    ks = pd.to_numeric(w_sorted[kcol], errors="coerce")
                    ks = ks.where(ks > 0, np.nan)
                    added_mask = k_s.isna() & ks.notna()
                    n_added = int(added_mask.sum())
                    if n_added > 0:
                        k_col_counts[kcol] = k_col_counts.get(kcol, 0) + n_added
                    k_s = k_s.combine_first(ks)
            dominant_k_col = (
                max(k_col_counts.items(), key=lambda kv: kv[1])[0]
                if k_col_counts
                else perm_pref
            )

            # Resolve rock type column
            rf_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
            rt_candidates = [rt_pref] + [
                c
                for c in ("ROCK_FLAG", "ROCK_FLAG_ML", "ROCK_FLAG_CUTOFF", "DRT")
                if c != rt_pref
            ]
            for rcol in rt_candidates:
                if rcol in w_sorted.columns:
                    rs = pd.to_numeric(w_sorted[rcol], errors="coerce")
                    rs = rs.where(rs >= 1, np.nan)
                    rf_s = rf_s.combine_first(rs)

            need_rf = rf_s.isna() & (p_s > 0) & (p_s < 1.0) & (k_s > 0)
            if need_rf.any():
                ind_v, hib_w, _ = _eval_drt_indicator_scalar_or_array(
                    p_s[need_rf].to_numpy(dtype=float),
                    k_s[need_rf].to_numpy(dtype=float),
                    req.drt_method,
                )
                rf_calc = rock_typing(
                    ind_v, cut_offs=cutoffs_list, higher_is_better=hib_w
                )
                rf_s.loc[need_rf] = pd.Series(
                    np.asarray(rf_calc, dtype=float), index=w_sorted.index[need_rf]
                ).where(lambda s: s >= 1, np.nan)

            phi_arr = p_s.to_numpy(dtype=float)
            k_arr = k_s.to_numpy(dtype=float)
            rf_arr = rf_s.to_numpy(dtype=float)

            # Evaluate global rule as baseline array
            g_rule = (
                rules.get("global")
                or (next(iter(rules.values()), None) if rules else None)
                or {}
            )
            a_g = float(g_rule.get("a", 0.28))
            b_g = float(g_rule.get("b", 0.35))
            c_g = float(g_rule.get("c", 0.50)) if g_rule.get("c") is not None else 0.50

            if eq == "semilog_k":
                swirr_arr = np.asarray(
                    swirr_semilog_k(
                        k_arr, a=a_g, b=b_g, swirr_min=s_min, swirr_max=s_max
                    ),
                    dtype=float,
                )
            elif eq == "timur":
                swirr_arr = np.asarray(
                    swirr_timur(
                        phi_arr,
                        k_arr,
                        a=a_g,
                        b=b_g,
                        c=c_g,
                        swirr_min=s_min,
                        swirr_max=s_max,
                    ),
                    dtype=float,
                )
            else:
                swirr_arr = np.asarray(
                    swirr_rqi(
                        phi_arr, k_arr, a=a_g, b=b_g, swirr_min=s_min, swirr_max=s_max
                    ),
                    dtype=float,
                )

            if scope == "per_rt" and isinstance(rules, dict):
                for rk, r_dict in rules.items():
                    if rk == "global" or not isinstance(r_dict, dict):
                        continue
                    try:
                        rt_int = int(rk)
                    except ValueError:
                        continue
                    rt_mask = np.isfinite(rf_arr) & (
                        np.round(rf_arr).astype(int) == rt_int
                    )
                    if not np.any(rt_mask):
                        continue
                    a_r = float(r_dict.get("a", a_g))
                    b_r = float(r_dict.get("b", b_g))
                    c_r = (
                        float(r_dict.get("c", c_g))
                        if r_dict.get("c") is not None
                        else c_g
                    )
                    if eq == "semilog_k":
                        sub_vals = swirr_semilog_k(
                            k_arr[rt_mask],
                            a=a_r,
                            b=b_r,
                            swirr_min=s_min,
                            swirr_max=s_max,
                        )
                    elif eq == "timur":
                        sub_vals = swirr_timur(
                            phi_arr[rt_mask],
                            k_arr[rt_mask],
                            a=a_r,
                            b=b_r,
                            c=c_r,
                            swirr_min=s_min,
                            swirr_max=s_max,
                        )
                    else:
                        sub_vals = swirr_rqi(
                            phi_arr[rt_mask],
                            k_arr[rt_mask],
                            a=a_r,
                            b=b_r,
                            swirr_min=s_min,
                            swirr_max=s_max,
                        )
                    swirr_arr[rt_mask] = np.asarray(sub_vals, dtype=float)

            sub_df = pd.DataFrame(
                {
                    "DEPTH": d_s,
                    "SWIRR": pd.Series(
                        swirr_arr, index=w_sorted.index, dtype=float
                    ).round(5),
                }
            ).dropna(subset=["DEPTH"])

            if req.save:
                _save_curves_to_well(project_id, wn, sub_df)
                saved_wells += 1
            else:
                _update_in_memory_well_cache(project_id, wn, sub_df)

            _record_well_model_config(
                project_id,
                wn,
                {
                    "swirr_provenance": {
                        "source": "scal_swirr_apply",
                        "equation": eq,
                        "fit_scope": scope,
                        "perm_col_used": dominant_k_col,
                        "phi_col_used": phie_pref,
                        "sat_basis": "effective" if phie_pref == "PHIE" else "total",
                    }
                },
                persist_db=bool(req.save),
            )

            # Swirr correlation config is persisted once at project level
            # (`/module_params`), not duplicated into every well's config.

            valid_sw = swirr_arr[np.isfinite(swirr_arr)]
            well_summaries.append(
                {
                    "well_name": wn,
                    "count": int(len(valid_sw)),
                    "mean_swirr": round(float(np.mean(valid_sw)), 4)
                    if len(valid_sw) > 0
                    else None,
                    "min_swirr": round(float(np.min(valid_sw)), 4)
                    if len(valid_sw) > 0
                    else None,
                    "max_swirr": round(float(np.max(valid_sw)), 4)
                    if len(valid_sw) > 0
                    else None,
                }
            )

            for d_v, p_v, k_v, rf_v, sw_v in zip(
                d_s.tolist(),
                phi_arr.tolist(),
                k_arr.tolist(),
                rf_arr.tolist(),
                swirr_arr.tolist(),
                strict=False,
            ):
                if d_v is None or pd.isna(d_v) or not math.isfinite(float(d_v)):
                    continue
                if sw_v is None or pd.isna(sw_v) or not math.isfinite(float(sw_v)):
                    continue
                out_well_names.append(wn)
                out_depths.append(round(float(d_v), 4))
                out_phit.append(
                    round(float(p_v), 5)
                    if (p_v is not None and math.isfinite(float(p_v)))
                    else None
                )
                out_perm.append(
                    round(float(k_v), 5)
                    if (k_v is not None and math.isfinite(float(k_v)))
                    else None
                )
                out_rock_flags.append(
                    int(round(float(rf_v)))
                    if (rf_v is not None and math.isfinite(float(rf_v)))
                    else None
                )
                out_swirr.append(round(float(sw_v), 5))

        all_valid = [x for x in out_swirr if x is not None]
        swirr_apply_prov = record_project_calc_provenance(
            project_id=project_id,
            module="swirr_corr",
            method="swirr_apply_project",
            persist=bool(req.save),
            ssot_anchor="mw-standalone-scal-relperm",
            ssot_anchors=[
                "mw-standalone-scal-relperm",
                "method-scal-pc-swirr",
                "method-relperm-and-swof",
            ],
            params_used={
                "wells_applied": {"value": len(well_summaries), "origin": "project"},
                "mean_swirr": {
                    "value": round(float(np.mean(all_valid)), 4) if all_valid else None,
                    "origin": "calibrated",
                },
            },
            output_curve_names=["SWIRR"],
            units={"mean_swirr": "v/v", "SWIRR": "v/v"},
            qc=compute_qc_counts(out_swirr, clip_min=0.0, clip_max=1.0),
            warnings=[],
            basis=get_project_poro_sat_basis(project_id),
        )
        return _sanitize_for_json(
            {
                "project_id": project_id,
                "saved": req.save,
                "saved_wells": saved_wells,
                "mean_swirr": round(float(np.mean(all_valid)), 4)
                if all_valid
                else None,
                "min_swirr": round(float(np.min(all_valid)), 4) if all_valid else None,
                "max_swirr": round(float(np.max(all_valid)), 4) if all_valid else None,
                "well_summaries": well_summaries,
                "provenance": swirr_apply_prov,
                "data": {
                    "well_names": out_well_names,
                    "depths": out_depths,
                    "phit": out_phit,
                    "perm": out_perm,
                    "rock_flags": out_rock_flags,
                    "swirr": out_swirr,
                },
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Swirr application failed: {e}"
        ) from e
