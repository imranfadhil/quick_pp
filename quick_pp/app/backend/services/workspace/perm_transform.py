"""Workspace compute submodule: perm_transform."""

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
    _get_merged_dataframe_sync,
    get_project_poro_sat_basis,
)
from quick_pp.app.backend.services.provenance import (
    compute_qc_counts,
    record_project_calc_provenance,
)
from quick_pp.app.backend.services.rock_typing import (
    _compute_fzi_data_sync,
    _resolve_vsh_series,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.core_analysis import (
    MULTIVARIATE_PREDICTOR_ORDER,
    eval_multivariate_poroperm,
    fit_multivariate_poroperm,
    fit_poroperm_curve,
)
from quick_pp.database import objects as db_objects
from quick_pp.geostatistics import (
    CloudTransformModel,
    _stable_well_seed,
    _variogram_gamma,
    compute_cloud_qc_metrics,
    fit_cloud_transform,
    fit_vertical_variogram,
    normal_score_transform,
    simulate_pfield_1d,
)
from quick_pp.rock_type import rock_typing

from ._common import (
    _compute_well_non_res_mask,
    _eval_drt_indicator_scalar_or_array,
    _filter_fzi_data_by_wells,
    _resolve_project_basis_contract,
    _save_curves_to_well,
    _update_in_memory_well_cache,
)
from ._schemas import WorkspacePermTransformRequest

router = APIRouter()


@router.post(
    "/perm_transform/compute",
    summary="Fit poro-perm curves per ROCK_FLAG and compute/save PERM_TRANS across project wells",
)
def workspace_perm_transform_compute(
    project_id: int, req: WorkspacePermTransformRequest
) -> Dict[str, Any]:
    """Fit univariate or multivariate log-linear permeability transforms per ROCK_FLAG and optionally save PERM_TRANS."""
    try:
        data_source = (
            "log" if str(req.data_source or "core").strip().lower() == "log" else "core"
        )
        log_poro_curve = _resolve_project_basis_contract(
            project_id, req.log_poro_curve
        ).phi_col
        vsh_curve = str(req.vsh_curve or "auto").strip() or "auto"
        constrain_physical = bool(req.constrain_physical)
        eq_raw_req = str(req.equation_type or "power_law").strip().lower()
        is_cloud_transform = eq_raw_req in (
            "cloud_transform",
            "cloud",
            "geostat",
            "pfield",
        )
        pred_alias = {
            "VSH": "VSHALE",
            "VSHALE": "VSHALE",
            "VCLAY": "VSHALE",
            "VCL": "VSHALE",
            "SWIRR": "SWIRR",
            "SWI": "SWIRR",
            "SW_IRR": "SWIRR",
            "SWIR": "SWIRR",
            "DT": "DT",
            "DTC": "DT",
            "DTCO": "DT",
            "AC": "DT",
            "DT4P": "DT",
        }
        raw_extra_preds = (
            set()
            if is_cloud_transform
            else {
                pred_alias.get(str(p or "").strip().upper(), "")
                for p in (req.extra_predictors or [])
            }
        )
        extra_predictors = [
            p for p in MULTIVARIATE_PREDICTOR_ORDER if p in raw_extra_preds
        ]
        is_multivariate = (not is_cloud_transform) and len(extra_predictors) > 0

        raw_fzi_pt = _compute_fzi_data_sync(
            project_id,
            data_source=data_source,
            vsh_curve=vsh_curve,
            log_poro_curve=log_poro_curve,
        )
        poro_label = (
            log_poro_curve
            if is_multivariate
            else (
                "CPORE"
                if data_source == "core"
                else str(raw_fzi_pt.get("poro_label") or log_poro_curve)
            )
        )
        perm_label = "CPERM" if data_source == "core" else "PERM"
        vsh_label_resolved = str(raw_fzi_pt.get("vsh_label") or "VSHALE")
        fzi_data = _filter_fzi_data_by_wells(raw_fzi_pt, req.well_names)
        allowed_z_pt = (
            {str(z).strip() for z in req.zones if str(z).strip()}
            if req.zones
            else set()
        )
        if req.zones or req.min_depth is not None or req.max_depth is not None:
            w_arr_pt = fzi_data.get("well_names") or []
            d_arr_pt = fzi_data.get("depths") or []
            z_arr_pt = fzi_data.get("zones") or []
            keep_idx_pt: List[int] = []
            for idx_pt, (dv_pt, zv_pt) in enumerate(
                zip(d_arr_pt, z_arr_pt, strict=False)
            ):
                if dv_pt is None:
                    continue
                d_flt_pt = float(dv_pt)
                if req.min_depth is not None and d_flt_pt < float(req.min_depth):
                    continue
                if req.max_depth is not None and d_flt_pt > float(req.max_depth):
                    continue
                if allowed_z_pt and str(zv_pt or "Unknown").strip() not in allowed_z_pt:
                    continue
                keep_idx_pt.append(idx_pt)
            filtered_fzi_pt: Dict[str, Any] = {}
            for k_pt, arr_pt in fzi_data.items():
                if isinstance(arr_pt, list) and len(arr_pt) == len(w_arr_pt):
                    filtered_fzi_pt[k_pt] = [arr_pt[i] for i in keep_idx_pt]
                else:
                    filtered_fzi_pt[k_pt] = arr_pt
            fzi_data = filtered_fzi_pt

        # Resolve target wells and preload per-well log predictors once (used for both
        # multivariate fitting—including CPERM vs log at core depths—and continuous prediction).
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                all_proj_wells = [str(w) for w in proj.get_well_names()]
        except Exception:
            all_proj_wells = []
        if req.well_names:
            allowed_set = {str(w) for w in req.well_names}
            all_proj_wells = [w for w in all_proj_wells if w in allowed_set]
        fzi_well_names_raw = fzi_data.get("well_names") or []
        target_wells = list(
            dict.fromkeys(
                all_proj_wells + [str(w) for w in fzi_well_names_raw if w is not None]
            )
        )

        log_poro_order = (
            ("PHIT", "PHIE", "POROSITY", "POR")
            if log_poro_curve == "PHIT"
            else ("PHIE", "PHIT", "POROSITY", "POR")
        )

        def _resolve_log_poro_series(df_w: pd.DataFrame) -> pd.Series:
            out_s = pd.Series(np.nan, index=df_w.index, dtype=float)
            primary_col: Optional[str] = None
            for pcol in log_poro_order:
                if pcol in df_w.columns:
                    ps = pd.to_numeric(df_w[pcol], errors="coerce")
                    if ps.notna().any():
                        if float(ps.dropna().median()) > 1.0:
                            ps = ps / 100.0
                        ps_pos = ps.where(ps > 0, np.nan)
                        if primary_col is None:
                            primary_col = pcol
                            out_s = ps_pos
                        elif not (
                            (primary_col == "PHIE" and pcol == "PHIT")
                            or (primary_col == "PHIT" and pcol == "PHIE")
                        ):
                            out_s = out_s.combine_first(ps_pos)
            return out_s

        def _resolve_swirr_series(df_w: pd.DataFrame) -> Tuple[pd.Series, str]:
            for scol in ("SWIRR", "SWI", "SW_IRR", "SWIR"):
                if scol in df_w.columns:
                    ss = pd.to_numeric(df_w[scol], errors="coerce")
                    valid_s = ss.dropna()
                    valid_pos = valid_s[valid_s > 0]
                    if not valid_pos.empty:
                        if float(valid_pos.quantile(0.98)) > 1.5:
                            ss = ss / 100.0
                        ss = ss.where(ss > 0, np.nan).clip(1e-3, 1.0)
                        return ss, scol
            return pd.Series(np.nan, index=df_w.index, dtype=float), "SWIRR"

        def _resolve_dt_series(df_w: pd.DataFrame) -> Tuple[pd.Series, str]:
            for dcol in ("DT", "DTC", "DTCO", "AC", "DT4P"):
                if dcol in df_w.columns:
                    ds = pd.to_numeric(df_w[dcol], errors="coerce")
                    valid_pos = ds.dropna()
                    valid_pos = valid_pos[valid_pos > 0]
                    if not valid_pos.empty:
                        ds = ds.where(ds > 0, np.nan)
                        if float(valid_pos.median()) > 135.0:
                            ds = ds / 3.28084
                        return ds, dcol
            return pd.Series(np.nan, index=df_w.index, dtype=float), "DT"

        predictor_labels: Dict[str, str] = {
            "VSHALE": vsh_label_resolved,
            "SWIRR": "SWIRR",
            "DT": "DT",
        }
        well_resolved_cache: List[Tuple[str, Dict[str, Any]]] = []
        log_pred_lookup: Dict[
            Tuple[str, float],
            Tuple[Optional[float], Optional[float], Optional[float], Optional[float]],
        ] = {}
        nr_pred_lookup: Dict[Tuple[str, float], bool] = {}

        rf_src = str(req.rock_flag_source or "").strip().lower()
        for wn in target_wells:
            w_df = _get_merged_dataframe_sync(project_id, str(wn))
            if w_df.empty or "DEPTH" not in w_df.columns:
                continue

            d_series = pd.to_numeric(w_df["DEPTH"], errors="coerce")
            phit_s = _resolve_log_poro_series(w_df)
            if phit_s.isna().all():
                if "RHOB" in w_df.columns and w_df["RHOB"].notna().any():
                    rhob_s = pd.to_numeric(w_df["RHOB"], errors="coerce")
                    est_phit = ((2.65 - rhob_s) / (2.65 - 1.0)).clip(0.001, 0.45)
                    if "NPHI" in w_df.columns and w_df["NPHI"].notna().any():
                        nphi_s = pd.to_numeric(w_df["NPHI"], errors="coerce").clip(
                            0.001, 0.6
                        )
                        est_phit = ((est_phit + nphi_s) / 2.0).clip(0.001, 0.45)
                    phit_s = est_phit
                elif "NPHI" in w_df.columns and w_df["NPHI"].notna().any():
                    phit_s = pd.to_numeric(w_df["NPHI"], errors="coerce").clip(
                        0.001, 0.45
                    )
                for ccol in ("CPORE", "CORE_POR"):
                    if ccol in w_df.columns:
                        phit_s = phit_s.combine_first(
                            pd.to_numeric(w_df[ccol], errors="coerce")
                        )

            vsh_s, vsh_lbl_w = _resolve_vsh_series(
                w_df, w_df.index, vsh_curve=vsh_curve
            )
            if vsh_s.notna().any():
                predictor_labels["VSHALE"] = vsh_lbl_w
                vsh_label_resolved = vsh_lbl_w
            swirr_s, swirr_lbl_w = _resolve_swirr_series(w_df)
            if swirr_s.notna().any():
                predictor_labels["SWIRR"] = swirr_lbl_w
            dt_s, dt_lbl_w = _resolve_dt_series(w_df)
            if dt_s.notna().any():
                predictor_labels["DT"] = dt_lbl_w

            # Raw measured core curves (CPORE / CPERM), resolved independently of the
            # fitting data source so the Core Parity calibration can pair core K with
            # PERM_TRANS even when the transform is fitted on calculated logs.
            core_phit_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            core_perm_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            for pcol in ("CPORE", "CORE_POR"):
                if pcol in w_df.columns:
                    ps = pd.to_numeric(w_df[pcol], errors="coerce")
                    core_phit_s = core_phit_s.combine_first(ps.where(ps > 0, np.nan))
            if core_phit_s.notna().any() and float(core_phit_s.median()) > 1.0:
                core_phit_s = core_phit_s / 100.0
            for kcol in ("CPERM", "CORE_PERM"):
                if kcol in w_df.columns:
                    ks = pd.to_numeric(w_df[kcol], errors="coerce")
                    core_perm_s = core_perm_s.combine_first(ks.where(ks > 0, np.nan))

            # Resolve crossplot & R^2 porosity/permeability according to data_source & mode.
            # In multivariate core mode, CPERM is fitted against continuous log PHIE/PHIT (+ extra logs)
            # at core depths, so scatter_phit_s carries log porosity at core-perm rows.
            scatter_phit_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            scatter_perm_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            if data_source == "core":
                scatter_perm_s = core_perm_s.copy()
                if is_multivariate:
                    scatter_phit_s = phit_s.where(core_perm_s.notna(), np.nan)
                else:
                    scatter_phit_s = core_phit_s.copy()
            else:
                scatter_phit_s = _resolve_log_poro_series(w_df)
                for kcol in ("PERM", "KLOGH", "PERMEABILITY", "K", "PERM_TRANS"):
                    if kcol in w_df.columns:
                        ks = pd.to_numeric(w_df[kcol], errors="coerce")
                        ks = ks.where(ks > 0, np.nan)
                        scatter_perm_s = scatter_perm_s.combine_first(ks)

            # Resolve ROCK_FLAG according to rock_flag_source ('cutoff_only', 'fill_missing', 'full_ml') or active ROCK_FLAG
            rf_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            if rf_src == "cutoff_only":
                for rcol in ("ROCK_FLAG_CUTOFF", "ROCK_FLAG", "DRT"):
                    if rcol in w_df.columns:
                        rs = pd.to_numeric(w_df[rcol], errors="coerce")
                        rs = rs.where(rs >= 0, np.nan)
                        if rs.notna().any():
                            rf_s = rf_s.combine_first(rs)
                            break
            elif rf_src == "full_ml":
                for rcol in ("ROCK_FLAG_ML", "ROCK_FLAG", "ROCK_FLAG_CUTOFF", "DRT"):
                    if rcol in w_df.columns:
                        rs = pd.to_numeric(w_df[rcol], errors="coerce")
                        rs = rs.where(rs >= 0, np.nan)
                        rf_s = rf_s.combine_first(rs)
            elif "ROCK_FLAG" in w_df.columns and rf_src != "fill_missing":
                rs = pd.to_numeric(w_df["ROCK_FLAG"], errors="coerce")
                rf_s = rs.where(rs >= 0, np.nan)
            else:
                for rcol in ("ROCK_FLAG", "ROCK_FLAG_CUTOFF", "ROCK_FLAG_ML", "DRT"):
                    if rcol in w_df.columns:
                        rs = pd.to_numeric(w_df[rcol], errors="coerce")
                        rs = rs.where(rs >= 0, np.nan)
                        rf_s = rf_s.combine_first(rs)

            zone_vals = (
                w_df["ZONES"].fillna("Unknown").astype(str).tolist()
                if "ZONES" in w_df.columns
                else ["Unknown"] * len(w_df)
            )
            coal_s = (
                pd.to_numeric(w_df["COAL_FLAG"], errors="coerce").fillna(0).astype(int)
                if "COAL_FLAG" in w_df.columns
                else pd.Series(0, index=w_df.index, dtype=int)
            )
            nr_mask_s = (
                _compute_well_non_res_mask(
                    w_df,
                    phit_cutoff=req.non_res_phit_cutoff,
                    vsh_cutoff=req.non_res_vsh_cutoff,
                    perm_cutoff=req.non_res_perm_cutoff,
                    log_poro_curve=log_poro_curve,
                )
                if req.include_non_reservoir
                else pd.Series(False, index=w_df.index, dtype=bool)
            )

            for d_v, p_v, v_v, s_v, dt_v, nr_v in zip(
                d_series.tolist(),
                phit_s.tolist(),
                vsh_s.tolist(),
                swirr_s.tolist(),
                dt_s.tolist(),
                nr_mask_s.tolist(),
                strict=False,
            ):
                if d_v is None or pd.isna(d_v):
                    continue
                dk_w = round(float(d_v), 4)
                p_clean = (
                    float(p_v)
                    if (
                        p_v is not None
                        and not pd.isna(p_v)
                        and math.isfinite(float(p_v))
                        and float(p_v) > 0
                    )
                    else None
                )
                v_clean = (
                    float(v_v)
                    if (
                        v_v is not None
                        and not pd.isna(v_v)
                        and math.isfinite(float(v_v))
                    )
                    else None
                )
                s_clean = (
                    float(s_v)
                    if (
                        s_v is not None
                        and not pd.isna(s_v)
                        and math.isfinite(float(s_v))
                        and float(s_v) > 0
                    )
                    else None
                )
                dt_clean = (
                    float(dt_v)
                    if (
                        dt_v is not None
                        and not pd.isna(dt_v)
                        and math.isfinite(float(dt_v))
                        and float(dt_v) > 0
                    )
                    else None
                )
                log_pred_lookup[(str(wn), dk_w)] = (p_clean, v_clean, s_clean, dt_clean)
                if bool(nr_v):
                    nr_pred_lookup[(str(wn), dk_w)] = True

            well_resolved_cache.append(
                (
                    str(wn),
                    {
                        "d_series": d_series,
                        "phit_s": phit_s,
                        "vsh_s": vsh_s,
                        "swirr_s": swirr_s,
                        "dt_s": dt_s,
                        "scatter_phit_s": scatter_phit_s,
                        "scatter_perm_s": scatter_perm_s,
                        "core_phit_s": core_phit_s,
                        "core_perm_s": core_perm_s,
                        "rf_s": rf_s,
                        "zone_vals": zone_vals,
                        "coal_s": coal_s,
                        "nr_mask_s": nr_mask_s,
                    },
                )
            )

        phit_list_fit = list(fzi_data["phit"])
        perm_list_fit = list(fzi_data["perm"])
        rock_flags = list(fzi_data["rock_flags"])
        well_names = list(fzi_data["well_names"])
        depths = list(fzi_data["depths"])
        zones = list(fzi_data.get("zones") or [None] * len(depths))
        coal_list_fit = list(fzi_data.get("coal_flags") or [0] * len(phit_list_fit))
        vsh_fzi_list = list(fzi_data.get("vsh") or [None] * len(phit_list_fit))

        # In multivariate core mode, also include core rows that have CPERM + log porosity even
        # when CPORE was absent, and replace CPORE with continuous log porosity at core depths.
        if is_multivariate and data_source == "core":
            seen_core_keys = {
                (str(w), round(float(d), 4))
                for w, d in zip(well_names, depths, strict=False)
                if w is not None and d is not None
            }
            for wn_w, wd in well_resolved_cache:
                for d_v, k_v, p_v, rf_v, z_v, c_v, v_v in zip(
                    wd["d_series"].tolist(),
                    wd["core_perm_s"].tolist(),
                    wd["phit_s"].tolist(),
                    wd["rf_s"].tolist(),
                    wd["zone_vals"],
                    wd["coal_s"].tolist(),
                    wd["vsh_s"].tolist(),
                    strict=False,
                ):
                    if (
                        d_v is None
                        or pd.isna(d_v)
                        or k_v is None
                        or pd.isna(k_v)
                        or float(k_v) <= 0
                    ):
                        continue
                    d_flt = float(d_v)
                    if req.min_depth is not None and d_flt < float(req.min_depth):
                        continue
                    if req.max_depth is not None and d_flt > float(req.max_depth):
                        continue
                    if (
                        allowed_z_pt
                        and str(z_v or "Unknown").strip() not in allowed_z_pt
                    ):
                        continue
                    key_wd = (wn_w, round(d_flt, 4))
                    if key_wd in seen_core_keys:
                        continue
                    if p_v is None or pd.isna(p_v) or float(p_v) <= 0:
                        continue
                    seen_core_keys.add(key_wd)
                    well_names.append(wn_w)
                    depths.append(d_flt)
                    zones.append(z_v)
                    phit_list_fit.append(float(p_v))
                    perm_list_fit.append(float(k_v))
                    rock_flags.append(
                        int(round(float(rf_v)))
                        if (rf_v is not None and not pd.isna(rf_v) and float(rf_v) >= 0)
                        else None
                    )
                    coal_list_fit.append(int(c_v) if c_v is not None else 0)
                    vsh_fzi_list.append(
                        float(v_v)
                        if (
                            v_v is not None
                            and not pd.isna(v_v)
                            and math.isfinite(float(v_v))
                        )
                        else None
                    )

        # Build aligned fitting arrays: when multivariate + core, substitute log PHIE/PHIT at core depths.
        fit_phit_vals: List[float] = []
        fit_vsh_vals: List[float] = []
        fit_swirr_vals: List[float] = []
        fit_dt_vals: List[float] = []
        for wn_f, d_f, p_f, v_f in zip(
            well_names, depths, phit_list_fit, vsh_fzi_list, strict=False
        ):
            lk = (
                log_pred_lookup.get((str(wn_f), round(float(d_f), 4)))
                if (wn_f is not None and d_f is not None)
                else None
            )
            if is_multivariate and data_source == "core":
                p_use = lk[0] if (lk and lk[0] is not None) else np.nan
            else:
                p_use = (
                    float(p_f)
                    if (p_f is not None and math.isfinite(float(p_f)))
                    else np.nan
                )
            v_use = (
                lk[1]
                if (lk and lk[1] is not None)
                else (
                    float(v_f)
                    if (v_f is not None and math.isfinite(float(v_f)))
                    else np.nan
                )
            )
            s_use = lk[2] if (lk and lk[2] is not None) else np.nan
            dt_use = lk[3] if (lk and lk[3] is not None) else np.nan
            fit_phit_vals.append(float(p_use))
            fit_vsh_vals.append(float(v_use))
            fit_swirr_vals.append(float(s_use))
            fit_dt_vals.append(float(dt_use))

        phit_arr = np.asarray(fit_phit_vals, dtype=float)
        perm_arr = np.asarray(perm_list_fit, dtype=float)
        fit_extra_arrays: Dict[str, np.ndarray] = {
            "VSHALE": np.asarray(fit_vsh_vals, dtype=float),
            "SWIRR": np.asarray(fit_swirr_vals, dtype=float),
            "DT": np.asarray(fit_dt_vals, dtype=float),
        }

        has_existing_zero = any(rf is not None and int(rf) == 0 for rf in rock_flags)
        use_non_res = bool(req.include_non_reservoir or has_existing_zero)
        pt_method = str(req.method or "fzi").strip().lower()
        sorted_cuts = sorted(float(c) for c in req.cutoffs)
        worst_bin_val = len(sorted_cuts) + 1
        use_worst_bin_gate = bool(use_non_res and pt_method != "vshale")
        coal_arr_pt = (
            np.asarray(
                [int(v) if v is not None else 0 for v in coal_list_fit], dtype=int
            )
            if len(coal_list_fit) == len(phit_arr)
            else np.zeros_like(phit_arr, dtype=int)
        )
        vsh_arr_pt = fit_extra_arrays["VSHALE"]
        nr_well_arr_pt = np.asarray(
            [
                bool(
                    wn_f is not None
                    and d_f is not None
                    and nr_pred_lookup.get((str(wn_f), round(float(d_f), 4)), False)
                )
                for wn_f, d_f in zip(well_names, depths, strict=False)
            ],
            dtype=bool,
        )

        if not all(rf is not None for rf in rock_flags) and len(phit_arr) > 0:
            valid_mask = (
                np.isfinite(phit_arr)
                & (phit_arr > 0)
                & (phit_arr < 1.0)
                & np.isfinite(perm_arr)
                & (perm_arr > 0)
            )
            ind_arr = np.full_like(phit_arr, np.nan, dtype=float)
            if np.any(valid_mask):
                ind_vals, hib, _ = _eval_drt_indicator_scalar_or_array(
                    phit_arr[valid_mask],
                    perm_arr[valid_mask],
                    req.method,
                    vsh=vsh_arr_pt[valid_mask],
                )
                ind_arr[valid_mask] = ind_vals
            else:
                hib = True
            rf_arr = np.asarray(
                rock_typing(
                    ind_arr,
                    cut_offs=sorted_cuts,
                    higher_is_better=hib,
                ),
                dtype=float,
            )
            if use_non_res:
                worst_gate_arr = (
                    (rf_arr >= float(worst_bin_val))
                    if use_worst_bin_gate
                    else np.zeros_like(valid_mask, dtype=bool)
                )
                high_vsh_arr = (
                    np.isfinite(vsh_arr_pt)
                    & (vsh_arr_pt > float(req.non_res_vsh_cutoff))
                    if req.include_non_reservoir
                    else np.zeros_like(valid_mask, dtype=bool)
                )
                nr_fallback = valid_mask & (
                    worst_gate_arr
                    | (phit_arr <= float(req.non_res_phit_cutoff))
                    | (perm_arr <= float(req.non_res_perm_cutoff))
                    | high_vsh_arr
                    | (coal_arr_pt >= 1)
                    | nr_well_arr_pt
                )
                rf_arr = np.where(nr_fallback, 0.0, rf_arr)
            rock_flags = [
                rf_existing
                if rf_existing is not None
                else (int(rf_calc) if not np.isnan(rf_calc) else None)
                for rf_existing, rf_calc in zip(rock_flags, rf_arr, strict=False)
            ]

        if use_non_res and len(phit_arr) > 0:
            rock_flags = [
                0
                if (
                    (rf_v is not None or bool(nr_w))
                    and (
                        (
                            use_worst_bin_gate
                            and rf_v is not None
                            and int(rf_v) >= worst_bin_val
                        )
                        or (np.isfinite(p_v) and p_v <= float(req.non_res_phit_cutoff))
                        or (np.isfinite(k_v) and k_v <= float(req.non_res_perm_cutoff))
                        or (
                            req.include_non_reservoir
                            and np.isfinite(v_v)
                            and v_v > float(req.non_res_vsh_cutoff)
                        )
                        or int(c_v) >= 1
                        or bool(nr_w)
                    )
                )
                else rf_v
                for rf_v, p_v, k_v, v_v, c_v, nr_w in zip(
                    rock_flags,
                    phit_arr,
                    perm_arr,
                    vsh_arr_pt,
                    coal_arr_pt,
                    nr_well_arr_pt,
                    strict=False,
                )
            ]

        fit_scope = (
            "global"
            if str(req.fit_scope or "per_rt").strip().lower() == "global"
            else "per_rt"
        )
        if is_cloud_transform:
            equation_type = "cloud_transform"
        elif eq_raw_req in ("semilog_exp", "semilog", "exponential"):
            equation_type = "semilog_exp"
        else:
            equation_type = "power_law"

        def _extract_custom_extra_coeffs(
            custom_entry: Dict[str, Any],
        ) -> Dict[str, float]:
            out_c: Dict[str, float] = dict.fromkeys(extra_predictors, 0.0)
            raw_ec = custom_entry.get("extra_coeffs")
            if isinstance(raw_ec, dict):
                for p in extra_predictors:
                    if p in raw_ec and raw_ec[p] is not None:
                        try:
                            val_c = float(raw_ec[p])
                            if math.isfinite(val_c):
                                out_c[p] = val_c
                        except (TypeError, ValueError):
                            pass
            if "VSHALE" in out_c and (
                not isinstance(raw_ec, dict) or "VSHALE" not in raw_ec
            ):
                c_direct = custom_entry.get("c")
                if c_direct is not None:
                    try:
                        val_c = float(c_direct)
                        if math.isfinite(val_c):
                            out_c["VSHALE"] = val_c
                    except (TypeError, ValueError):
                        pass
            return out_c

        def _eval_perm_eq(
            p_val: float,
            a_c: float,
            b_c: float,
            extra_vals_row: Optional[Dict[str, Optional[float]]] = None,
            extra_coeffs_map: Optional[Dict[str, float]] = None,
        ) -> Optional[float]:
            if not is_multivariate or not extra_coeffs_map:
                if equation_type == "semilog_exp":
                    exp_arg = max(-20.0, min(20.0, b_c * float(p_val)))
                    return a_c * (10.0**exp_arg)
                return a_c * (float(p_val) ** b_c)

            # For multivariate evaluation, every predictor with a non-zero coefficient must be valid
            row_clean: Dict[str, float] = {}
            for p_name in extra_predictors:
                c_p = float(extra_coeffs_map.get(p_name, 0.0))
                if not math.isfinite(c_p) or c_p == 0.0:
                    continue
                v_p = extra_vals_row.get(p_name) if extra_vals_row else None
                if v_p is None or not math.isfinite(float(v_p)):
                    return None
                if p_name in ("SWIRR", "DT") and float(v_p) <= 0:
                    return None
                row_clean[p_name] = float(v_p)

            val_k = eval_multivariate_poroperm(
                float(p_val),
                a_c,
                b_c,
                equation_type=equation_type,
                extra_values=row_clean,
                extra_coeffs=extra_coeffs_map,
            )
            return float(val_k) if math.isfinite(float(val_k)) else None

        def _eval_perm_arr(
            p_sub: np.ndarray,
            a_c: float,
            b_c: float,
            extra_sub: Optional[Dict[str, np.ndarray]] = None,
            extra_coeffs_map: Optional[Dict[str, float]] = None,
        ) -> np.ndarray:
            if is_multivariate and extra_coeffs_map:
                return eval_multivariate_poroperm(
                    p_sub,
                    a_c,
                    b_c,
                    equation_type=equation_type,
                    extra_values=extra_sub,
                    extra_coeffs=extra_coeffs_map,
                )
            if equation_type == "semilog_exp":
                return a_c * (10.0 ** np.clip(b_c * p_sub, -20.0, 20.0))
            return a_c * (np.clip(p_sub, 1e-6, None) ** b_c)

        def _fit_poroperm_subset(
            mask_sub: np.ndarray,
            custom_entry: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            eff_mask = mask_sub.copy()
            if is_multivariate:
                for p_name in extra_predictors:
                    arr_p = fit_extra_arrays[p_name]
                    eff_mask = eff_mask & np.isfinite(arr_p)
                    if p_name in ("SWIRR", "DT"):
                        eff_mask = eff_mask & (arr_p > 0)

            count_n = int(eff_mask.sum())
            p_sub = phit_arr[eff_mask]
            k_sub = perm_arr[eff_mask]
            extra_sub = (
                {
                    p_name: fit_extra_arrays[p_name][eff_mask]
                    for p_name in extra_predictors
                }
                if is_multivariate
                else {}
            )

            if is_multivariate:
                if (
                    custom_entry is not None
                    and "a" in custom_entry
                    and "b" in custom_entry
                ):
                    a_val = float(custom_entry["a"])
                    b_val = float(custom_entry["b"])
                    extra_coeffs_val = _extract_custom_extra_coeffs(custom_entry)
                    pred_medians = {
                        p_name: round(float(np.median(arr)), 4)
                        for p_name, arr in extra_sub.items()
                        if len(arr) > 0
                    }
                    r2_val: Optional[float] = None
                    r2_adj_val: Optional[float] = None
                    rmse_val: Optional[float] = None
                    if count_n >= 2:
                        log_k_true = np.log10(np.clip(k_sub, 1e-6, None))
                        log_k_pred = np.log10(
                            np.clip(
                                _eval_perm_arr(
                                    p_sub,
                                    a_val,
                                    b_val,
                                    extra_sub=extra_sub,
                                    extra_coeffs_map=extra_coeffs_val,
                                ),
                                1e-6,
                                None,
                            )
                        )
                        ss_res = float(np.sum((log_k_true - log_k_pred) ** 2))
                        ss_tot = float(np.sum((log_k_true - np.mean(log_k_true)) ** 2))
                        r2_val = (
                            round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else 0.0
                        )
                        rmse_val = round(float(np.sqrt(ss_res / count_n)), 4)
                        n_pred = 1 + len(extra_predictors)
                        if count_n > n_pred + 1 and ss_tot > 1e-12:
                            r2_adj_val = round(
                                1.0
                                - (1.0 - (1.0 - ss_res / ss_tot))
                                * (count_n - 1)
                                / (count_n - n_pred - 1),
                                4,
                            )
                        else:
                            r2_adj_val = r2_val
                    phys_warn = bool(
                        b_val < 0.0
                        or extra_coeffs_val.get("VSHALE", 0.0) > 0.0
                        or extra_coeffs_val.get("SWIRR", 0.0) > 0.0
                    )
                    return {
                        "a": a_val,
                        "b": b_val,
                        "c": extra_coeffs_val.get("VSHALE"),
                        "extra_coeffs": extra_coeffs_val,
                        "predictor_medians": pred_medians,
                        "r2": r2_val,
                        "r2_adj": r2_adj_val,
                        "rmse": rmse_val,
                        "count": count_n,
                        "physical_warning": phys_warn,
                    }

                return fit_multivariate_poroperm(
                    p_sub,
                    k_sub,
                    equation_type=equation_type,
                    extra_values=extra_sub,
                    constrain_physical=constrain_physical,
                )

            if custom_entry is not None and "a" in custom_entry and "b" in custom_entry:
                a_val = float(custom_entry["a"])
                b_val = float(custom_entry["b"])
            elif count_n >= 2:
                try:
                    log_k = np.log10(np.clip(k_sub, 1e-6, None))
                    if equation_type == "semilog_exp":
                        if float(np.std(p_sub)) <= 1e-8:
                            a_val = float(f"{float(np.median(k_sub)):.4g}")
                            b_val = 0.0
                        else:
                            b_slope, log10_a = np.polyfit(p_sub, log_k, 1)
                            a_raw = float(np.clip(10.0**log10_a, 1e-8, 1e8))
                            a_val = float(f"{a_raw:.4g}")
                            b_val = round(float(b_slope), 3)
                    else:
                        log_p = np.log10(np.clip(p_sub, 1e-6, None))
                        if float(np.std(log_p)) <= 1e-8:
                            a_val = round(float(np.median(k_sub)), 2)
                            b_val = 0.0
                        else:
                            b_log, log10_a = np.polyfit(log_p, log_k, 1)
                            a_raw = float(10.0**log10_a)
                            a_val = (
                                round(a_raw, 2)
                                if a_raw >= 1.0
                                else float(f"{max(1e-8, a_raw):.4g}")
                            )
                            b_val = round(float(b_log), 3)
                except Exception:
                    try:
                        a_fit, b_fit = fit_poroperm_curve(
                            p_sub, k_sub, equation_type=equation_type
                        )
                        a_val = float(a_fit)
                        b_val = float(b_fit)
                    except Exception:
                        a_val, b_val = (
                            (0.05, 14.0)
                            if equation_type == "semilog_exp"
                            else (1.0, 1.0)
                        )
            elif count_n == 1:
                a_val = float(f"{float(k_sub[0]):.4g}")
                b_val = 0.0
            else:
                a_val, b_val = (
                    (0.05, 14.0) if equation_type == "semilog_exp" else (1.0, 1.0)
                )

            r2_val = None
            rmse_val = None
            if count_n >= 2:
                log_k_true = np.log10(np.clip(k_sub, 1e-6, None))
                log_k_pred = np.log10(
                    np.clip(_eval_perm_arr(p_sub, a_val, b_val), 1e-6, None)
                )
                ss_res = float(np.sum((log_k_true - log_k_pred) ** 2))
                ss_tot = float(np.sum((log_k_true - np.mean(log_k_true)) ** 2))
                r2_val = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else 0.0
                rmse_val = round(float(np.sqrt(ss_res / count_n)), 4)

            return {
                "a": a_val,
                "b": b_val,
                "r2": r2_val,
                "r2_adj": r2_val,
                "rmse": rmse_val,
                "count": count_n,
                "physical_warning": bool(b_val < 0.0),
            }

        unique_flags = sorted(
            {int(rf) for rf in rock_flags if rf is not None and int(rf) >= 1}
        )
        global_mask = np.array(
            [
                (
                    (r is not None and int(r) >= 1)
                    if unique_flags
                    else (r is None or int(r) != 0)
                )
                and np.isfinite(p)
                and (p > 0)
                and np.isfinite(k)
                and (k > 0)
                and (
                    not use_non_res
                    or (
                        p > float(req.non_res_phit_cutoff)
                        and k > float(req.non_res_perm_cutoff)
                        and (
                            not req.include_non_reservoir
                            or not np.isfinite(v)
                            or v <= float(req.non_res_vsh_cutoff)
                        )
                        and int(c) == 0
                        and not bool(nr_w)
                    )
                )
                for r, p, k, v, c, nr_w in zip(
                    rock_flags,
                    phit_arr,
                    perm_arr,
                    vsh_arr_pt,
                    coal_arr_pt,
                    nr_well_arr_pt,
                    strict=False,
                )
            ],
            dtype=bool,
        )
        if fit_scope == "per_rt" and not unique_flags and not req.fits:
            raise ValueError(
                "No reservoir ROCK_FLAG (>= 1) values found in project wells. Run Rock Typing first."
            )
        if fit_scope == "global" and int(global_mask.sum()) == 0 and not req.fits:
            raise ValueError(
                "No valid porosity-permeability samples found in project wells."
            )

        if is_multivariate and not req.fits:
            missing_preds: List[str] = []
            for p_name in extra_predictors:
                arr_p = fit_extra_arrays[p_name]
                p_ok = global_mask & np.isfinite(arr_p)
                if p_name in ("SWIRR", "DT"):
                    p_ok = p_ok & (arr_p > 0)
                if int(p_ok.sum()) == 0:
                    missing_preds.append(p_name)
            if missing_preds:
                raise ValueError(
                    f"No valid reservoir samples found with selected predictor curve(s): {', '.join(missing_preds)}. "
                    f"Compute or load {', '.join(missing_preds)} first, or deselect it."
                )

        cloud_diagnostics: Optional[Dict[str, Any]] = None
        global_cloud_model: Optional[CloudTransformModel] = None
        rt_cloud_models: Dict[str, CloudTransformModel] = {}
        cloud_eff_range = max(0.05, float(req.cloud_vertical_range or 3.0))
        cloud_eff_nugget = float(
            np.clip(
                float(req.cloud_nugget if req.cloud_nugget is not None else 0.1),
                0.0,
                0.85,
            )
        )
        cloud_var_model = (
            str(req.cloud_variogram_model or "exponential").strip().lower()
        )
        if cloud_var_model not in ("exponential", "spherical", "gaussian"):
            cloud_var_model = "exponential"
        cloud_est_raw = str(req.cloud_estimator or "power_law").strip().lower()
        cloud_estimator = (
            cloud_est_raw
            if cloud_est_raw in ("power_law", "kernel", "binned")
            else "power_law"
        )
        cloud_n_bins = max(2, min(int(req.cloud_n_bins or 10), 25))
        cloud_bandwidth = (
            float(req.cloud_bandwidth)
            if (
                req.cloud_bandwidth is not None
                and math.isfinite(float(req.cloud_bandwidth))
                and float(req.cloud_bandwidth) > 0
            )
            else None
        )
        cloud_auto_variogram = bool(req.cloud_auto_variogram)
        cloud_n_realizations = max(5, min(int(req.cloud_n_realizations or 25), 100))
        cloud_realization_index = int(
            req.cloud_realization_index
            if req.cloud_realization_index is not None
            else 0
        )
        cloud_seed = int(req.cloud_seed if req.cloud_seed is not None else 42)
        cloud_condition_to_core = bool(req.cloud_condition_to_core)
        cloud_variance_scale = float(
            np.clip(
                float(
                    req.cloud_variance_scale
                    if req.cloud_variance_scale is not None
                    else 1.0
                ),
                0.25,
                1.25,
            )
        )
        cloud_co_variable = pred_alias.get(
            str(req.cloud_co_variable or "none").strip().upper(), "none"
        )
        cloud_aux_rho = 0.0

        def _cloud_model_to_fit_entry(
            cm: CloudTransformModel,
            fallback_flag: bool = False,
        ) -> Dict[str, Any]:
            a_raw = float(np.clip(10.0**cm.trend_intercept, 1e-8, 1e8))
            return {
                "a": float(f"{a_raw:.4g}"),
                "b": round(float(cm.trend_slope), 3),
                "r2": cm.r2_p50,
                "r2_adj": cm.r2_p50,
                "rmse": cm.rmse_p50,
                "count": int(cm.n_samples),
                "physical_warning": bool(cm.trend_slope < 0.0),
                "cloud_bins": int(cm.n_bins),
                "cloud_bandwidth": round(float(cm.bandwidth), 4),
                "cloud_resid_std": round(float(cm.global_resid_std), 4),
                "fallback_to_global": bool(fallback_flag),
            }

        if is_cloud_transform:
            if int(global_mask.sum()) == 0:
                raise ValueError(
                    "No valid reservoir porosity-permeability samples found for Cloud Transform."
                )
            global_cloud_model = fit_cloud_transform(
                phit_arr[global_mask],
                perm_arr[global_mask],
                estimator=cloud_estimator,
                n_bins=cloud_n_bins,
                bandwidth=cloud_bandwidth,
                constrain_physical=constrain_physical,
            )
            global_fit = _cloud_model_to_fit_entry(global_cloud_model, False)
            fits = {}
            target_flags = unique_flags
            if fit_scope == "global":
                effective_flags = target_flags if target_flags else [1]
                for rf in effective_flags:
                    fits[str(rf)] = dict(global_fit)
                    rt_cloud_models[str(rf)] = global_cloud_model
            else:
                for rf in target_flags:
                    rf_key = str(rf)
                    mask = np.array(
                        [
                            (r == rf)
                            and np.isfinite(p)
                            and (p > 0)
                            and np.isfinite(k)
                            and (k > 0)
                            for r, p, k in zip(
                                rock_flags, phit_arr, perm_arr, strict=False
                            )
                        ],
                        dtype=bool,
                    )
                    if int(mask.sum()) >= 5:
                        rt_cm = fit_cloud_transform(
                            phit_arr[mask],
                            perm_arr[mask],
                            estimator=cloud_estimator,
                            n_bins=cloud_n_bins,
                            bandwidth=cloud_bandwidth,
                            constrain_physical=constrain_physical,
                        )
                        rt_cloud_models[rf_key] = rt_cm
                        fits[rf_key] = _cloud_model_to_fit_entry(rt_cm, False)
                    else:
                        rt_cloud_models[rf_key] = global_cloud_model
                        fb_entry = _cloud_model_to_fit_entry(global_cloud_model, True)
                        fb_entry["count"] = int(mask.sum())
                        fits[rf_key] = fb_entry

            # Compute normal-scored conditional residuals on training data for variogram & co-variable rho
            train_norm_scores = np.full(len(phit_arr), np.nan, dtype=float)
            if fit_scope == "global":
                train_norm_scores[global_mask] = global_cloud_model.score_to_normal(
                    phit_arr[global_mask], perm_arr[global_mask]
                )
            else:
                for rf in target_flags:
                    rf_key = str(rf)
                    cm_rf = rt_cloud_models.get(rf_key, global_cloud_model)
                    m_rf = global_mask & np.array(
                        [r == rf for r in rock_flags], dtype=bool
                    )
                    if np.any(m_rf):
                        train_norm_scores[m_rf] = cm_rf.score_to_normal(
                            phit_arr[m_rf], perm_arr[m_rf]
                        )
                still_missing = global_mask & ~np.isfinite(train_norm_scores)
                if np.any(still_missing):
                    train_norm_scores[still_missing] = (
                        global_cloud_model.score_to_normal(
                            phit_arr[still_missing], perm_arr[still_missing]
                        )
                    )

            # Group training (depth, normal_score) per well for 1D vertical variogram fitting
            well_var_map: Dict[str, Tuple[List[float], List[float]]] = {}
            for wn_t, d_t, y_t in zip(
                well_names, depths, train_norm_scores.tolist(), strict=False
            ):
                if (
                    wn_t is not None
                    and d_t is not None
                    and np.isfinite(float(d_t))
                    and np.isfinite(float(y_t))
                ):
                    entry_w = well_var_map.setdefault(str(wn_t), ([], []))
                    entry_w[0].append(float(d_t))
                    entry_w[1].append(float(y_t))
            well_var_series = [
                (np.asarray(ds, dtype=float), np.asarray(ys, dtype=float))
                for ds, ys in well_var_map.values()
            ]
            variogram_res = fit_vertical_variogram(
                well_var_series,
                model=cloud_var_model,
                default_range=cloud_eff_range,
                default_nugget=cloud_eff_nugget,
            )
            if cloud_auto_variogram and variogram_res.get("auto_fitted"):
                cloud_eff_range = max(0.05, float(variogram_res["vertical_range"]))
                cloud_eff_nugget = float(
                    np.clip(float(variogram_res["nugget"]), 0.0, 0.85)
                )
            else:
                # Re-evaluate model_gamma at the user-specified active parameters for plotting
                m_lags = np.asarray(
                    variogram_res.get("model_lags")
                    or np.linspace(0.0, max(cloud_eff_range * 2.5, 5.0), 40),
                    dtype=float,
                )
                variogram_res["model_gamma"] = [
                    round(float(v), 4)
                    for v in _variogram_gamma(
                        m_lags,
                        cloud_var_model,
                        cloud_eff_nugget,
                        max(0.05, 1.0 - cloud_eff_nugget),
                        cloud_eff_range,
                    )
                ]
            variogram_res["active_range"] = round(cloud_eff_range, 3)
            variogram_res["active_nugget"] = round(cloud_eff_nugget, 4)

            # Optional auxiliary log correlation rho for collocated co-simulation
            if cloud_co_variable in ("VSHALE", "SWIRR", "DT"):
                aux_train_arr = fit_extra_arrays[cloud_co_variable]
                ok_aux_t = np.isfinite(train_norm_scores) & np.isfinite(aux_train_arr)
                if cloud_co_variable in ("SWIRR", "DT"):
                    ok_aux_t = ok_aux_t & (aux_train_arr > 0)
                if int(ok_aux_t.sum()) >= 6:
                    z_aux_t = normal_score_transform(aux_train_arr[ok_aux_t])
                    y_sub_t = train_norm_scores[ok_aux_t]
                    if float(np.std(z_aux_t)) > 1e-6 and float(np.std(y_sub_t)) > 1e-6:
                        rho_est = float(np.corrcoef(z_aux_t, y_sub_t)[0, 1])
                        if math.isfinite(rho_est):
                            if constrain_physical and cloud_co_variable in (
                                "VSHALE",
                                "SWIRR",
                            ):
                                rho_est = min(0.0, rho_est)
                            cloud_aux_rho = float(np.clip(rho_est, -0.85, 0.85))
        else:
            custom_global: Optional[Dict[str, Any]] = None
            if req.fits:
                if "global" in req.fits:
                    custom_global = req.fits["global"]
                elif fit_scope == "global":
                    first_custom = next(iter(req.fits.values()), None)
                    if isinstance(first_custom, dict):
                        custom_global = first_custom
            global_fit = _fit_poroperm_subset(global_mask, custom_global)

            fits = {}
            target_flags = (
                sorted(
                    {
                        int(k)
                        for k in req.fits.keys()
                        if str(k).isdigit()
                        and int(k) >= 1
                        and (not use_worst_bin_gate or int(k) < worst_bin_val)
                    }
                    | set(unique_flags)
                )
                if req.fits
                else unique_flags
            )
            if fit_scope == "global":
                effective_flags = target_flags if target_flags else [1]
                for rf in effective_flags:
                    fits[str(rf)] = dict(global_fit)
            else:
                for rf in target_flags:
                    rf_key = str(rf)
                    mask = np.array(
                        [
                            (r == rf)
                            and np.isfinite(p)
                            and (p > 0)
                            and np.isfinite(k)
                            and (k > 0)
                            for r, p, k in zip(
                                rock_flags, phit_arr, perm_arr, strict=False
                            )
                        ],
                        dtype=bool,
                    )
                    custom_rf = req.fits.get(rf_key) if req.fits else None
                    fits[rf_key] = _fit_poroperm_subset(mask, custom_rf)

        core_lookup: Dict[
            Tuple[str, float],
            Tuple[Optional[float], Optional[float], Optional[int], Optional[str]],
        ] = {}
        for wn_c, d_c, p_c, k_c, rf_c, z_c in zip(
            well_names, depths, phit_arr, perm_arr, rock_flags, zones, strict=False
        ):
            if wn_c is not None and d_c is not None:
                dk_c = round(float(d_c), 4)
                p_v = float(p_c) if np.isfinite(p_c) else None
                k_v = float(k_c) if np.isfinite(k_c) else None
                rf_v = int(rf_c) if rf_c is not None else None
                core_lookup[(str(wn_c), dk_c)] = (p_v, k_v, rf_v, z_c)

        out_well_names: List[str] = []
        out_depths: List[float] = []
        out_zones: List[Optional[str]] = []
        out_phit: List[Optional[float]] = []
        out_log_phit: List[Optional[float]] = []
        out_perm: List[Optional[float]] = []
        out_vsh: List[Optional[float]] = []
        out_log_vsh: List[Optional[float]] = []
        out_swirr: List[Optional[float]] = []
        out_log_swirr: List[Optional[float]] = []
        out_dt: List[Optional[float]] = []
        out_log_dt: List[Optional[float]] = []
        out_rock_flags: List[Optional[int]] = []
        out_perm_trans: List[Optional[float]] = []
        out_perm_p10: List[Optional[float]] = []
        out_perm_p50: List[Optional[float]] = []
        out_perm_p90: List[Optional[float]] = []
        # Raw measured core curves for the primary Core Parity calibration, independent
        # of the selected fitting data source (core vs log).
        out_phit_core: List[Optional[float]] = []
        out_perm_core: List[Optional[float]] = []
        by_well: Dict[str, List[Dict[str, Any]]] = {}

        # Pre-simulate vertically correlated p-fields per well when equation_type == 'cloud_transform'
        cloud_pred_lookup: Dict[
            Tuple[str, float],
            Tuple[Optional[float], Optional[float], Optional[float], Optional[float]],
        ] = {}
        if is_cloud_transform and global_cloud_model is not None:
            for wn_s, wd_s in well_resolved_cache:
                d_s_arr = pd.to_numeric(wd_s["d_series"], errors="coerce").to_numpy(
                    dtype=float
                )
                p_s_arr = pd.to_numeric(wd_s["phit_s"], errors="coerce").to_numpy(
                    dtype=float
                )
                rf_s_arr = pd.to_numeric(wd_s["rf_s"], errors="coerce").to_numpy(
                    dtype=float
                )
                nr_s_arr = wd_s["nr_mask_s"].to_numpy(dtype=bool)
                cp_s_arr = pd.to_numeric(wd_s["core_phit_s"], errors="coerce").to_numpy(
                    dtype=float
                )
                ck_s_arr = pd.to_numeric(wd_s["core_perm_s"], errors="coerce").to_numpy(
                    dtype=float
                )

                valid_d_idx = np.where(np.isfinite(d_s_arr))[0]
                if valid_d_idx.size == 0:
                    continue
                d_w = d_s_arr[valid_d_idx]
                p_w = p_s_arr[valid_d_idx].copy()
                rf_w = rf_s_arr[valid_d_idx].copy()
                nr_w = nr_s_arr[valid_d_idx]

                # Fill log porosity and rock flags from core_lookup if missing at core depths
                for loc_i, _orig_i in enumerate(valid_d_idx):
                    dk_loc = round(float(d_w[loc_i]), 4)
                    c_hit = core_lookup.get((str(wn_s), dk_loc))
                    if (not np.isfinite(p_w[loc_i]) or p_w[loc_i] <= 0) and (
                        c_hit and c_hit[0] is not None and c_hit[0] > 0
                    ):
                        p_w[loc_i] = float(c_hit[0])
                    if (not np.isfinite(rf_w[loc_i]) or rf_w[loc_i] < 0) and (
                        c_hit and c_hit[2] is not None
                    ):
                        rf_w[loc_i] = float(c_hit[2])
                    if (
                        use_worst_bin_gate
                        and np.isfinite(rf_w[loc_i])
                        and int(round(rf_w[loc_i])) >= worst_bin_val
                    ):
                        rf_w[loc_i] = 0.0
                    if req.include_non_reservoir and bool(nr_w[loc_i]):
                        rf_w[loc_i] = 0.0

                # Build optional auxiliary log normal scores for collocated co-simulation
                aux_scores_w: Optional[np.ndarray] = None
                if (
                    cloud_co_variable in ("VSHALE", "SWIRR", "DT")
                    and abs(cloud_aux_rho) > 1e-3
                ):
                    aux_col_map = {
                        "VSHALE": "vsh_s",
                        "SWIRR": "swirr_s",
                        "DT": "dt_s",
                    }
                    aux_raw_w = pd.to_numeric(
                        wd_s[aux_col_map[cloud_co_variable]], errors="coerce"
                    ).to_numpy(dtype=float)[valid_d_idx]
                    if cloud_co_variable in ("SWIRR", "DT"):
                        aux_raw_w = np.where(aux_raw_w > 0, aux_raw_w, np.nan)
                    if np.isfinite(aux_raw_w).sum() >= 3:
                        aux_scores_w = normal_score_transform(aux_raw_w)

                # Build optional core conditioning (depths, normal scores) within this well
                cond_d_w: Optional[np.ndarray] = None
                cond_y_w: Optional[np.ndarray] = None
                if cloud_condition_to_core:
                    c_phi_w = cp_s_arr[valid_d_idx]
                    c_k_w = ck_s_arr[valid_d_idx]
                    # Use log porosity at cored depths when CPORE is missing
                    phi_for_cond = np.where(
                        np.isfinite(c_phi_w) & (c_phi_w > 0), c_phi_w, p_w
                    )
                    cond_mask = (
                        np.isfinite(phi_for_cond)
                        & (phi_for_cond > 0)
                        & np.isfinite(c_k_w)
                        & (c_k_w > 0)
                        & ~(np.isfinite(rf_w) & (np.round(rf_w) == 0))
                    )
                    if np.any(cond_mask):
                        c_idx_arr = np.where(cond_mask)[0]
                        c_scores = np.full(c_idx_arr.size, np.nan, dtype=float)
                        if fit_scope == "global":
                            c_scores = global_cloud_model.score_to_normal(
                                phi_for_cond[c_idx_arr], c_k_w[c_idx_arr]
                            )
                        else:
                            for j_c, idx_loc in enumerate(c_idx_arr):
                                rf_j = rf_w[idx_loc]
                                cm_j = (
                                    rt_cloud_models.get(str(int(round(rf_j))))
                                    if (np.isfinite(rf_j) and int(round(rf_j)) >= 1)
                                    else None
                                ) or global_cloud_model
                                c_scores[j_c] = float(
                                    cm_j.score_to_normal(
                                        np.array([phi_for_cond[idx_loc]]),
                                        np.array([c_k_w[idx_loc]]),
                                    )[0]
                                )
                        ok_cs = np.isfinite(c_scores)
                        if np.any(ok_cs):
                            cond_d_w = d_w[c_idx_arr[ok_cs]]
                            cond_y_w = c_scores[ok_cs]

                p_fields_w, _ = simulate_pfield_1d(
                    d_w,
                    variogram_model=cloud_var_model,
                    vertical_range=cloud_eff_range,
                    nugget=cloud_eff_nugget,
                    n_realizations=cloud_n_realizations,
                    seed=_stable_well_seed(cloud_seed, str(wn_s), fit_scope),
                    cond_depths=cond_d_w,
                    cond_scores=cond_y_w,
                    aux_scores=aux_scores_w,
                    aux_rho=cloud_aux_rho,
                )

                k_reals_w = np.full_like(p_fields_w, np.nan, dtype=float)
                if fit_scope == "global":
                    res_mask_w = (
                        np.isfinite(p_w)
                        & (p_w > 0)
                        & ~(np.isfinite(rf_w) & (np.round(rf_w) == 0))
                        & (
                            (not use_non_res)
                            | (p_w > float(req.non_res_phit_cutoff))
                            | (np.isfinite(rf_w) & (np.round(rf_w) >= 1))
                        )
                    )
                    if np.any(res_mask_w):
                        k_reals_w[:, res_mask_w] = global_cloud_model.sample(
                            p_w[res_mask_w],
                            p_fields_w[:, res_mask_w],
                            variance_scale=cloud_variance_scale,
                        )
                else:
                    for rf_k, cm_rt in rt_cloud_models.items():
                        rf_int = int(rf_k)
                        m_rt_w = (
                            np.isfinite(p_w)
                            & (p_w > 0)
                            & np.isfinite(rf_w)
                            & (np.round(rf_w) == rf_int)
                        )
                        if np.any(m_rt_w):
                            k_reals_w[:, m_rt_w] = cm_rt.sample(
                                p_w[m_rt_w],
                                p_fields_w[:, m_rt_w],
                                variance_scale=cloud_variance_scale,
                            )

                valid_k_cols = np.any(np.isfinite(k_reals_w), axis=0)
                if np.any(valid_k_cols):
                    k_sub_cols = k_reals_w[:, valid_k_cols]
                    k_p10_sub = np.nanpercentile(k_sub_cols, 10, axis=0)
                    k_p50_sub = np.nanpercentile(k_sub_cols, 50, axis=0)
                    k_p90_sub = np.nanpercentile(k_sub_cols, 90, axis=0)
                    if cloud_realization_index < 0:
                        k_sel_sub = k_p50_sub
                    else:
                        r_idx_use = cloud_realization_index % cloud_n_realizations
                        k_sel_sub = k_sub_cols[r_idx_use]

                    col_indices = np.where(valid_k_cols)[0]
                    for j_col, loc_i in enumerate(col_indices):
                        dk_loc = round(float(d_w[loc_i]), 4)
                        ks_v = k_sel_sub[j_col]
                        p10_v = k_p10_sub[j_col]
                        p50_v = k_p50_sub[j_col]
                        p90_v = k_p90_sub[j_col]
                        cloud_pred_lookup[(str(wn_s), dk_loc)] = (
                            round(float(ks_v), 6) if np.isfinite(ks_v) else None,
                            round(float(p10_v), 6) if np.isfinite(p10_v) else None,
                            round(float(p50_v), 6) if np.isfinite(p50_v) else None,
                            round(float(p90_v), 6) if np.isfinite(p90_v) else None,
                        )

        for wn, wd in well_resolved_cache:
            for (
                d_v,
                p_v,
                sp_v,
                sk_v,
                rf_v,
                z_v,
                cp_v,
                ck_v,
                v_v,
                s_v,
                dt_v,
                nr_v,
            ) in zip(
                wd["d_series"].tolist(),
                wd["phit_s"].tolist(),
                wd["scatter_phit_s"].tolist(),
                wd["scatter_perm_s"].tolist(),
                wd["rf_s"].tolist(),
                wd["zone_vals"],
                wd["core_phit_s"].tolist(),
                wd["core_perm_s"].tolist(),
                wd["vsh_s"].tolist(),
                wd["swirr_s"].tolist(),
                wd["dt_s"].tolist(),
                wd["nr_mask_s"].tolist(),
                strict=False,
            ):
                if d_v is None or pd.isna(d_v):
                    continue
                dk = round(float(d_v), 4)
                core_hit = core_lookup.get((str(wn), dk))

                p_log = (
                    round(float(p_v), 5)
                    if (
                        p_v is not None
                        and not pd.isna(p_v)
                        and math.isfinite(float(p_v))
                        and float(p_v) > 0
                    )
                    else (core_hit[0] if (core_hit and not is_multivariate) else None)
                )
                p_scatter = (
                    round(float(sp_v), 5)
                    if (
                        sp_v is not None
                        and not pd.isna(sp_v)
                        and math.isfinite(float(sp_v))
                        and float(sp_v) > 0
                    )
                    else (core_hit[0] if core_hit else None)
                )
                k_scatter = (
                    round(float(sk_v), 5)
                    if (
                        sk_v is not None
                        and not pd.isna(sk_v)
                        and math.isfinite(float(sk_v))
                        and float(sk_v) > 0
                    )
                    else (core_hit[1] if core_hit else None)
                )
                v_log = (
                    round(float(v_v), 5)
                    if (
                        v_v is not None
                        and not pd.isna(v_v)
                        and math.isfinite(float(v_v))
                    )
                    else None
                )
                s_log = (
                    round(float(s_v), 5)
                    if (
                        s_v is not None
                        and not pd.isna(s_v)
                        and math.isfinite(float(s_v))
                        and float(s_v) > 0
                    )
                    else None
                )
                dt_log = (
                    round(float(dt_v), 3)
                    if (
                        dt_v is not None
                        and not pd.isna(dt_v)
                        and math.isfinite(float(dt_v))
                        and float(dt_v) > 0
                    )
                    else None
                )

                rf_clean: Optional[int] = None
                if (
                    rf_v is not None
                    and not pd.isna(rf_v)
                    and math.isfinite(float(rf_v))
                    and int(round(float(rf_v))) >= 0
                ):
                    rf_clean = int(round(float(rf_v)))
                elif core_hit and core_hit[2] is not None:
                    rf_clean = core_hit[2]
                if (
                    use_worst_bin_gate
                    and rf_clean is not None
                    and rf_clean >= worst_bin_val
                ):
                    rf_clean = 0
                if req.include_non_reservoir and bool(nr_v):
                    rf_clean = 0

                z_clean = (
                    z_v
                    if (z_v and z_v != "Unknown")
                    else (core_hit[3] if (core_hit and core_hit[3]) else z_v)
                )

                rf_key = (
                    str(rf_clean) if (rf_clean is not None and rf_clean >= 1) else None
                )
                row_extra_vals = {
                    "VSHALE": v_log,
                    "SWIRR": s_log,
                    "DT": dt_log,
                }
                pt_val: Optional[float] = None
                p10_val: Optional[float] = None
                p50_val: Optional[float] = None
                p90_val: Optional[float] = None
                if is_cloud_transform:
                    c_pred = cloud_pred_lookup.get((str(wn), dk))
                    if c_pred is not None and rf_clean != 0:
                        pt_val, p10_val, p50_val, p90_val = c_pred
                elif fit_scope == "global":
                    if (
                        rf_clean != 0
                        and p_log is not None
                        and p_log > 0
                        and (
                            not use_non_res
                            or float(p_log) > float(req.non_res_phit_cutoff)
                            or (rf_clean is not None and rf_clean >= 1)
                        )
                    ):
                        val = _eval_perm_eq(
                            float(p_log),
                            global_fit["a"],
                            global_fit["b"],
                            extra_vals_row=row_extra_vals,
                            extra_coeffs_map=global_fit.get("extra_coeffs"),
                        )
                        if val is not None and math.isfinite(val):
                            pt_val = round(float(val), 6)
                elif rf_key and rf_key in fits and p_log is not None and p_log > 0:
                    val = _eval_perm_eq(
                        float(p_log),
                        fits[rf_key]["a"],
                        fits[rf_key]["b"],
                        extra_vals_row=row_extra_vals,
                        extra_coeffs_map=fits[rf_key].get("extra_coeffs"),
                    )
                    if val is not None and math.isfinite(val):
                        pt_val = round(float(val), 6)

                # Always write every depth row into by_well (with NaN where nullified) so
                # in-memory cache and DB overwrite any stale PERM_TRANS remnants from prior runs.
                row_save: Dict[str, Any] = {
                    "DEPTH": float(d_v),
                    "PERM_TRANS": pt_val if pt_val is not None else np.nan,
                }
                if is_cloud_transform:
                    row_save["PERM_CLOUD_P10"] = (
                        p10_val if p10_val is not None else np.nan
                    )
                    row_save["PERM_CLOUD_P50"] = (
                        p50_val if p50_val is not None else np.nan
                    )
                    row_save["PERM_CLOUD_P90"] = (
                        p90_val if p90_val is not None else np.nan
                    )
                by_well.setdefault(str(wn), []).append(row_save)

                if (
                    p_log is None
                    and p_scatter is None
                    and k_scatter is None
                    and rf_clean is None
                ):
                    continue

                out_well_names.append(str(wn))
                out_depths.append(dk)
                out_zones.append(z_clean)
                out_phit.append(p_scatter)
                out_log_phit.append(p_log)
                out_perm.append(k_scatter)
                out_vsh.append(v_log if k_scatter is not None else None)
                out_log_vsh.append(v_log)
                out_swirr.append(s_log if k_scatter is not None else None)
                out_log_swirr.append(s_log)
                out_dt.append(dt_log if k_scatter is not None else None)
                out_log_dt.append(dt_log)
                out_rock_flags.append(rf_clean)
                out_perm_trans.append(pt_val)
                out_perm_p10.append(p10_val)
                out_perm_p50.append(p50_val)
                out_perm_p90.append(p90_val)
                out_phit_core.append(
                    round(float(cp_v), 5)
                    if (
                        cp_v is not None
                        and not pd.isna(cp_v)
                        and math.isfinite(float(cp_v))
                        and float(cp_v) > 0
                    )
                    else None
                )
                out_perm_core.append(
                    round(float(ck_v), 5)
                    if (
                        ck_v is not None
                        and not pd.isna(ck_v)
                        and math.isfinite(float(ck_v))
                        and float(ck_v) > 0
                    )
                    else None
                )

        if not out_well_names:
            for idx_fb, (wn_c, d_c, z_c, p_c, k_c, rf_c) in enumerate(
                zip(
                    well_names,
                    depths,
                    zones,
                    phit_arr.tolist(),
                    perm_arr.tolist(),
                    rock_flags,
                    strict=False,
                )
            ):
                rf_key = str(rf_c) if (rf_c is not None and int(rf_c) >= 1) else None
                v_fb = (
                    float(fit_extra_arrays["VSHALE"][idx_fb])
                    if np.isfinite(fit_extra_arrays["VSHALE"][idx_fb])
                    else None
                )
                s_fb = (
                    float(fit_extra_arrays["SWIRR"][idx_fb])
                    if np.isfinite(fit_extra_arrays["SWIRR"][idx_fb])
                    else None
                )
                dt_fb = (
                    float(fit_extra_arrays["DT"][idx_fb])
                    if np.isfinite(fit_extra_arrays["DT"][idx_fb])
                    else None
                )
                row_extra_fb = {"VSHALE": v_fb, "SWIRR": s_fb, "DT": dt_fb}
                pt_val = None
                p_ok = p_c is not None and math.isfinite(float(p_c)) and float(p_c) > 0
                if fit_scope == "global":
                    if rf_c != 0 and p_ok:
                        val = _eval_perm_eq(
                            float(p_c),
                            global_fit["a"],
                            global_fit["b"],
                            extra_vals_row=row_extra_fb,
                            extra_coeffs_map=global_fit.get("extra_coeffs"),
                        )
                        if val is not None and math.isfinite(val):
                            pt_val = round(float(val), 6)
                elif rf_key and rf_key in fits and p_ok:
                    val = _eval_perm_eq(
                        float(p_c),
                        fits[rf_key]["a"],
                        fits[rf_key]["b"],
                        extra_vals_row=row_extra_fb,
                        extra_coeffs_map=fits[rf_key].get("extra_coeffs"),
                    )
                    if val is not None and math.isfinite(val):
                        pt_val = round(float(val), 6)
                out_well_names.append(str(wn_c))
                out_depths.append(float(d_c))
                out_zones.append(z_c)
                out_phit.append(float(p_c) if p_ok else None)
                out_log_phit.append(float(p_c) if p_ok else None)
                out_perm.append(
                    float(k_c)
                    if (k_c is not None and math.isfinite(float(k_c)))
                    else None
                )
                out_vsh.append(v_fb)
                out_log_vsh.append(v_fb)
                out_swirr.append(s_fb)
                out_log_swirr.append(s_fb)
                out_dt.append(dt_fb)
                out_log_dt.append(dt_fb)
                out_rock_flags.append(rf_c)
                out_perm_trans.append(pt_val)
                out_perm_p10.append(None)
                out_perm_p50.append(None)
                out_perm_p90.append(None)
                if data_source == "core":
                    out_phit_core.append(round(float(p_c), 5) if p_ok else None)
                    out_perm_core.append(
                        round(float(k_c), 5)
                        if (
                            k_c is not None
                            and math.isfinite(float(k_c))
                            and float(k_c) > 0
                        )
                        else None
                    )
                else:
                    out_phit_core.append(None)
                    out_perm_core.append(None)
                if d_c is not None:
                    by_well.setdefault(str(wn_c), []).append(
                        {
                            "DEPTH": float(d_c),
                            "PERM_TRANS": pt_val if pt_val is not None else np.nan,
                        }
                    )

        if is_cloud_transform and global_cloud_model is not None:
            # Build envelopes (global + per-RT) and distribution/heterogeneity QC metrics
            sim_phi_qc: List[float] = []
            sim_k_qc: List[float] = []
            for p_o, k_o, z_o, d_o in zip(
                out_log_phit, out_perm_trans, out_zones, out_depths, strict=False
            ):
                if p_o is None or k_o is None or p_o <= 0 or k_o <= 0:
                    continue
                if req.min_depth is not None and d_o < float(req.min_depth):
                    continue
                if req.max_depth is not None and d_o > float(req.max_depth):
                    continue
                if allowed_z_pt and str(z_o or "Unknown").strip() not in allowed_z_pt:
                    continue
                sim_phi_qc.append(float(p_o))
                sim_k_qc.append(float(k_o))

            train_idx_mask = np.where(global_mask)[0]
            k_p10_at_train = np.full(train_idx_mask.size, np.nan, dtype=float)
            k_p50_at_train = np.full(train_idx_mask.size, np.nan, dtype=float)
            k_p90_at_train = np.full(train_idx_mask.size, np.nan, dtype=float)
            for j_t, orig_t in enumerate(train_idx_mask):
                p_t = float(phit_arr[orig_t])
                rf_t = rock_flags[orig_t]
                cm_t = (
                    rt_cloud_models.get(str(int(rf_t)))
                    if (fit_scope == "per_rt" and rf_t is not None and int(rf_t) >= 1)
                    else None
                ) or global_cloud_model
                q_vals = cm_t.sample(
                    np.array([p_t]),
                    np.array([[0.10], [0.50], [0.90]]),
                    variance_scale=cloud_variance_scale,
                )
                k_p10_at_train[j_t] = float(q_vals[0, 0])
                k_p50_at_train[j_t] = float(q_vals[1, 0])
                k_p90_at_train[j_t] = float(q_vals[2, 0])

            cloud_qc = compute_cloud_qc_metrics(
                phi_core=phit_arr[global_mask],
                k_core=perm_arr[global_mask],
                k_sim=np.asarray(sim_k_qc, dtype=float),
                phi_sim=np.asarray(sim_phi_qc, dtype=float),
                k_p10_at_core=k_p10_at_train,
                k_p50_at_core=k_p50_at_train,
                k_p90_at_core=k_p90_at_train,
            )

            envelopes_by_rt: Dict[str, Dict[str, List[float]]] = {}
            if fit_scope == "per_rt":
                for rf_k, cm_rt in rt_cloud_models.items():
                    envelopes_by_rt[rf_k] = cm_rt.compute_envelope(
                        variance_scale=cloud_variance_scale
                    )

            cloud_diagnostics = {
                "estimator": cloud_estimator,
                "n_bins": int(global_cloud_model.n_bins),
                "bandwidth": float(global_cloud_model.bandwidth),
                "variogram_model": cloud_var_model,
                "auto_variogram": cloud_auto_variogram,
                "vertical_range": round(cloud_eff_range, 3),
                "nugget": round(cloud_eff_nugget, 4),
                "n_realizations": cloud_n_realizations,
                "realization_index": cloud_realization_index,
                "seed": cloud_seed,
                "condition_to_core": cloud_condition_to_core,
                "variance_scale": round(cloud_variance_scale, 3),
                "co_variable": cloud_co_variable,
                "aux_rho": round(cloud_aux_rho, 4),
                "variogram": variogram_res,
                "global_envelope": global_cloud_model.compute_envelope(
                    variance_scale=cloud_variance_scale
                ),
                "envelopes": envelopes_by_rt,
                "qc": cloud_qc,
            }

        for wn, rows in by_well.items():
            _update_in_memory_well_cache(project_id, wn, pd.DataFrame(rows))

        saved_wells = 0
        if req.save:
            for wn, rows in by_well.items():
                _save_curves_to_well(
                    project_id, wn, pd.DataFrame(rows), clear_nulls=True
                )
            saved_wells = len(by_well)

        pt_warnings: List[str] = []
        for rf_k, fit_entry in (fits or {}).items():
            if isinstance(fit_entry, dict) and fit_entry.get("physical_warning"):
                pt_warnings.append(
                    f"DRT {rf_k}: negative porosity–permeability slope detected."
                )
        pt_anchors = ["mw-step-4-perm-transform", "method-perm-transform-models"]
        if is_cloud_transform:
            pt_anchors.append("method-cloud-transform")
        pt_params_used: Dict[str, Any] = {
            "equation_type": {"value": equation_type, "origin": "user"},
            "data_source": {"value": data_source, "origin": "user"},
            "fit_scope": {"value": fit_scope, "origin": "user"},
            "porosity_curve": {"value": log_poro_curve, "origin": "project"},
            "constrain_physical": {"value": bool(constrain_physical), "origin": "user"},
            "extra_predictors": {"value": extra_predictors or "none", "origin": "user"},
            "fitted_classes": {"value": len(fits or {}), "origin": "calibrated"},
        }
        if isinstance(cloud_diagnostics, dict) and cloud_diagnostics:
            if cloud_diagnostics.get("variance_ratio") is not None:
                pt_params_used["cloud_variance_ratio"] = {
                    "value": round(float(cloud_diagnostics["variance_ratio"]), 3),
                    "origin": "calibrated",
                }
            if cloud_diagnostics.get("seed") is not None:
                pt_params_used["cloud_seed"] = {
                    "value": int(cloud_diagnostics["seed"]),
                    "origin": "user",
                }
        pt_core_parity = None
        if isinstance(global_fit, dict) and global_fit.get("count"):
            pt_core_parity = {
                "curve": perm_label,
                "n": global_fit.get("count"),
                "r2": global_fit.get("r2"),
                "rmse": global_fit.get("rmse"),
                "basis": "log10(mD)" if data_source == "core" else "log",
            }
        pt_provenance = record_project_calc_provenance(
            project_id=project_id,
            module="perm_transform",
            method=str(equation_type),
            persist=bool(req.save),
            ssot_anchor=pt_anchors[0],
            ssot_anchors=pt_anchors,
            params_used=pt_params_used,
            output_curve_names=["PERM_TRANS"]
            + (["PERM_P10", "PERM_P50", "PERM_P90"] if is_cloud_transform else []),
            units={"PERM_TRANS": "mD"},
            qc=compute_qc_counts(out_perm_trans, clip_min=1e-4, clip_max=1e5),
            warnings=pt_warnings,
            basis=get_project_poro_sat_basis(project_id),
            scope={
                "mode": "zones" if req.zones else "full_well",
                "zones": list(req.zones or []),
                "n_rows": len(out_perm_trans),
            },
            core_parity=pt_core_parity,
        )

        return {
            "project_id": project_id,
            "data_source": data_source,
            "log_poro_curve": log_poro_curve,
            "fit_scope": fit_scope,
            "equation_type": equation_type,
            "extra_predictors": extra_predictors,
            "vsh_curve": vsh_curve,
            "vsh_label": vsh_label_resolved,
            "constrain_physical": constrain_physical,
            "predictor_labels": predictor_labels,
            "poro_label": poro_label,
            "perm_label": perm_label,
            "global_fit": global_fit,
            "fits": fits,
            "cloud_diagnostics": cloud_diagnostics,
            "saved": req.save,
            "saved_wells": saved_wells,
            "provenance": pt_provenance,
            "data": {
                "data_source": data_source,
                "log_poro_curve": log_poro_curve,
                "fit_scope": fit_scope,
                "equation_type": equation_type,
                "extra_predictors": extra_predictors,
                "vsh_curve": vsh_curve,
                "vsh_label": vsh_label_resolved,
                "constrain_physical": constrain_physical,
                "predictor_labels": predictor_labels,
                "poro_label": poro_label,
                "perm_label": perm_label,
                "well_names": out_well_names,
                "depths": out_depths,
                "zones": out_zones,
                "phit": out_phit,
                "log_phit": out_log_phit,
                "perm": out_perm,
                "vsh": out_vsh,
                "log_vsh": out_log_vsh,
                "swirr": out_swirr,
                "log_swirr": out_log_swirr,
                "dt": out_dt,
                "log_dt": out_log_dt,
                "phit_core": out_phit_core,
                "perm_core": out_perm_core,
                "rock_flags": out_rock_flags,
                "perm_trans": out_perm_trans,
                "perm_pred": out_perm_trans,
                "perm_p10": out_perm_p10 if is_cloud_transform else None,
                "perm_p50": out_perm_p50 if is_cloud_transform else None,
                "perm_p90": out_perm_p90 if is_cloud_transform else None,
                "cloud_diagnostics": cloud_diagnostics,
            },
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Permeability transform computation failed: {e}"
        ) from e
