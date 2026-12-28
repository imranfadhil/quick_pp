"""Workspace compute submodule: qaqc_imputation."""

import re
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
    dataframe_to_columnar,
)
from quick_pp.qaqc import anchor_and_splice_curve

from ._common import (
    _curve_summary_stats,
    _load_multi_well_dfs,
    _save_curves_to_well,
)
from ._schemas import (
    WorkspaceImputationRequest,
    WorkspaceMissingMatrixRequest,
    WorkspaceMissingSummaryRequest,
)

router = APIRouter()


@router.post("/qaqc/missing_matrix")
def workspace_missing_matrix(
    project_id: int, req: WorkspaceMissingMatrixRequest
) -> Dict[str, Any]:
    """Return numeric-curve missing fractions in up to 300 depth bins."""
    from quick_pp.imputation import (
        ALL_ELIGIBLE_IMPUTATION_TARGETS,
        IMPUTATION_PREDICTOR_POOL,
    )

    try:
        dfs = _load_multi_well_dfs(
            project_id, [req.well_name], req.min_depth, req.max_depth, req.zones
        )
        if not dfs:
            raise ValueError("No samples in the selected well and filters.")
        df = dfs[0]
        depth = pd.to_numeric(df["DEPTH"], errors="coerce")
        valid = np.isfinite(depth)
        if not valid.any():
            raise ValueError("The selected well has no valid depths.")
        df = df.loc[valid]
        depth = depth.loc[valid]
        all_numeric = [
            c
            for c in df.columns
            if c not in {"DEPTH", "DEPT", "WELL_NAME", "ZONES"}
            and pd.to_numeric(df[c], errors="coerce")[df[c].notna()].notna().all()
        ]
        if req.raw_only:
            priority = list(
                dict.fromkeys(
                    list(ALL_ELIGIBLE_IMPUTATION_TARGETS)
                    + list(IMPUTATION_PREDICTOR_POOL)
                    + ["CALI", "DRHO", "SP", "RM", "RS", "RXO"]
                )
            )
            columns = [c for c in priority if c in all_numeric]
            if not columns:
                columns = all_numeric
        else:
            columns = all_numeric
        if not columns:
            raise ValueError("No numeric curves are available for this well.")
        low, high = float(depth.min()), float(depth.max())
        count = min(300, len(df))
        d_np = depth.to_numpy(dtype=float)
        if low == high:
            bins = np.zeros(len(df), dtype=int)
            count = 1
        elif req.depth_order == "ascending":
            bins = np.minimum(
                ((d_np - low) / (high - low) * count).astype(int),
                count - 1,
            )
        else:
            bins = np.minimum(
                ((high - d_np) / (high - low) * count).astype(int),
                count - 1,
            )
        samples = np.bincount(bins, minlength=count)
        matrix = []
        tail_matrix = []
        imputed_matrix = []
        for column in columns:
            values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
            obs = np.isfinite(values)
            missing = np.bincount(bins, weights=(~obs).astype(int), minlength=count)
            matrix.append(
                [
                    float(missing[i] / samples[i]) if samples[i] else None
                    for i in range(count)
                ]
            )
            # Mark unlogged top/bottom tail samples vs internal gaps
            if obs.any():
                d_obs_min = float(np.min(d_np[obs]))
                d_obs_max = float(np.max(d_np[obs]))
                is_tail = (~obs) & ((d_np < d_obs_min) | (d_np > d_obs_max))
            else:
                is_tail = ~obs
            tail_cnt = np.bincount(bins, weights=is_tail.astype(int), minlength=count)
            tail_matrix.append(
                [
                    float(tail_cnt[i] / samples[i]) if samples[i] else None
                    for i in range(count)
                ]
            )
            flag_col = f"{column}_IMP_FLAG"
            if flag_col in df.columns:
                fv = (
                    pd.to_numeric(df[flag_col], errors="coerce").fillna(0.0).to_numpy()
                    >= 0.5
                )
                imp_cnt = np.bincount(bins, weights=fv.astype(int), minlength=count)
                imputed_matrix.append(
                    [
                        float(imp_cnt[i] / samples[i]) if samples[i] else None
                        for i in range(count)
                    ]
                )
            else:
                imputed_matrix.append(
                    [0.0 if samples[i] else None for i in range(count)]
                )

        return {
            "well_name": req.well_name,
            "curves": columns,
            "matrix": matrix,
            "tail_matrix": tail_matrix,
            "imputed_matrix": imputed_matrix,
            "depth_order": req.depth_order,
            "min_depth": low,
            "max_depth": high,
            "samples": samples.tolist(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/qaqc/missing_summary")
def workspace_missing_summary(
    project_id: int, req: WorkspaceMissingSummaryRequest
) -> Dict[str, Any]:
    """Summarize missingness & gap inventory for eligible raw petrophysical curves."""
    from quick_pp.imputation import (
        ALL_ELIGIBLE_IMPUTATION_TARGETS,
        CONDITIONAL_IMPUTATION_TARGETS,
        CORE_IMPUTATION_TARGETS,
        IMPUTATION_PREDICTOR_POOL,
        classify_curve_gaps,
    )

    try:
        dfs = _load_multi_well_dfs(
            project_id, req.well_names, req.min_depth, req.max_depth, req.zones
        )
        if not dfs:
            return {
                "wells": [],
                "total_rows": 0,
                "has_zones": False,
                "zones_present": [],
                "targets": [],
                "predictors": [],
            }

        total_rows = int(sum(len(df) for df in dfs))
        well_names = [str(df["WELL_NAME"].iloc[0]) for df in dfs]
        zones_set: List[str] = []
        for df in dfs:
            if "ZONES" in df.columns:
                for z in pd.unique(df["ZONES"].dropna().astype(str)):
                    if z and z != "ALL" and z not in zones_set:
                        zones_set.append(z)

        targets_out: List[Dict[str, Any]] = []
        for mnem in ALL_ELIGIBLE_IMPUTATION_TARGETS:
            present_any = any(mnem in df.columns for df in dfs)
            if not present_any:
                continue
            total_miss = 0
            internal_miss = 0
            tail_miss = 0
            fillable_miss = 0
            gap_count = 0
            max_gap_seen = 0.0
            has_imp = False
            imp_filled_existing = 0
            wells_missing: List[Dict[str, Any]] = []
            for df, wn in zip(dfs, well_names, strict=True):
                depths_w = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                vals_w = (
                    pd.to_numeric(df[mnem], errors="coerce").to_numpy(dtype=float)
                    if mnem in df.columns
                    else np.full(len(df), np.nan, dtype=float)
                )
                ginfo = classify_curve_gaps(
                    vals_w,
                    depths_w,
                    gap_scope=req.gap_scope,
                    max_gap_m=req.max_gap_m,
                )
                total_miss += ginfo["total_missing"]
                internal_miss += ginfo["internal_missing"]
                tail_miss += ginfo["tail_missing"]
                f_cnt = int(ginfo["fillable_mask"].sum())
                fillable_miss += f_cnt
                gap_count += len(ginfo["gap_intervals"])
                for gi in ginfo["gap_intervals"]:
                    if gi["kind"] == "internal":
                        max_gap_seen = max(max_gap_seen, float(gi["length_m"]))
                if f"{mnem}_IMP" in df.columns:
                    has_imp = True
                if f"{mnem}_IMP_FLAG" in df.columns:
                    imp_filled_existing += int(
                        (
                            pd.to_numeric(df[f"{mnem}_IMP_FLAG"], errors="coerce")
                            .fillna(0.0)
                            .to_numpy()
                            >= 0.5
                        ).sum()
                    )
                if ginfo["total_missing"] > 0:
                    wells_missing.append(
                        {
                            "well_name": wn,
                            "total_missing": ginfo["total_missing"],
                            "internal_missing": ginfo["internal_missing"],
                            "tail_missing": ginfo["tail_missing"],
                            "fillable": f_cnt,
                            "all_missing": ginfo["all_missing"],
                        }
                    )

            targets_out.append(
                {
                    "curve": mnem,
                    "tier": "conditional"
                    if mnem in CONDITIONAL_IMPUTATION_TARGETS
                    else "core",
                    "total_missing": int(total_miss),
                    "internal_missing": int(internal_miss),
                    "tail_missing": int(tail_miss),
                    "fillable_missing": int(fillable_miss),
                    "missing_pct": round(100.0 * total_miss / max(total_rows, 1), 2),
                    "gap_count": int(gap_count),
                    "max_internal_gap_m": round(max_gap_seen, 2),
                    "has_imp": has_imp,
                    "existing_imp_count": int(imp_filled_existing),
                    "wells_with_gaps": wells_missing,
                }
            )

        predictors_out: List[Dict[str, Any]] = []
        for pred in IMPUTATION_PREDICTOR_POOL:
            obs_cnt = 0
            has_norm = False
            for df in dfs:
                if pred in df.columns:
                    v = pd.to_numeric(df[pred], errors="coerce").to_numpy(dtype=float)
                    obs_cnt += int(np.isfinite(v).sum())
                if f"{pred}_NORM" in df.columns:
                    has_norm = True
            if obs_cnt > 0:
                predictors_out.append(
                    {
                        "curve": pred,
                        "coverage_pct": round(100.0 * obs_cnt / max(total_rows, 1), 1),
                        "has_norm": has_norm,
                    }
                )

        return {
            "wells": well_names,
            "total_rows": total_rows,
            "has_zones": len(zones_set) > 1,
            "zones_present": zones_set,
            "core_targets": list(CORE_IMPUTATION_TARGETS),
            "conditional_targets": list(CONDITIONAL_IMPUTATION_TARGETS),
            "targets": targets_out,
            "predictors": predictors_out,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/qaqc/impute")
def workspace_impute(
    project_id: int, req: WorkspaceImputationRequest
) -> Dict[str, Any]:
    """Impute selected curves with preview-before-save QC or legacy batch mode.

    When ``target_curves`` is supplied (or ``method`` is ``'pchip'`` /
    ``'extra_trees'``), runs the petrophysical imputation engine with strict
    target/predictor separation, gap-scope & max-gap guardrails, RT-in-HC guard,
    contiguous-block holdout CV, and non-destructive ``*_IMP`` + ``*_IMP_FLAG``
    data lineage.
    """
    from quick_pp.imputation import run_petrophysical_imputation

    try:
        use_petro_engine = bool(req.target_curves) or req.method in {
            "pchip",
            "extra_trees",
        }
        if use_petro_engine:
            targets = [
                c.strip().upper()
                for c in (req.target_curves or req.curves or [])
                if c and c.strip()
            ]
            if not targets:
                raise ValueError("Select at least one target curve to impute.")
            if any(c in {"DEPTH", "DEPT", "WELL_NAME", "ZONES"} for c in targets):
                raise ValueError(
                    "Select valid numeric log curves, not depth or metadata."
                )
            if len(set(targets)) != len(targets):
                raise ValueError("Each target curve may only be selected once.")
            predictors = [
                c.strip().upper()
                for c in (req.predictor_curves or [])
                if c and c.strip()
            ]
            if req.method not in {"linear", "pchip"} and not predictors:
                # Auto-fill predictors from other curves if caller omitted predictor_curves
                predictors = [
                    c for c in (req.curves or []) if c.strip().upper() not in targets
                ]
                if not predictors:
                    raise ValueError(
                        "Multivariate imputation requires at least one predictor curve."
                    )

            dfs = _load_multi_well_dfs(
                project_id, req.well_names, req.min_depth, req.max_depth, req.zones
            )
            if not dfs:
                raise ValueError("No samples in the selected wells and filters.")
            for df in dfs:
                wn = str(df["WELL_NAME"].iloc[0])
                if (
                    "DEPTH" not in df
                    or not np.isfinite(
                        pd.to_numeric(df["DEPTH"], errors="coerce")
                    ).all()
                ):
                    raise ValueError(f"Invalid depth values in {wn}.")
                if req.save and not req.overwrite_existing:
                    for curve in targets:
                        if f"{curve}_IMP" in df.columns:
                            raise ValueError(
                                f"{curve}_IMP already exists in {wn}; enable overwrite or delete it before saving."
                            )

            gap_scope_eff = "internal_only" if req.gap_scope == "all" else req.gap_scope
            engine_res = run_petrophysical_imputation(
                dfs,
                target_curves=targets,
                predictor_curves=predictors,
                method=req.method,
                neighbors=req.neighbors,
                gap_scope=gap_scope_eff,
                max_gap_m=req.max_gap_m,
                fit_scope=req.fit_scope,
                exclude_badhole_coal=req.exclude_badhole_coal,
                exclude_rt_in_hc=req.exclude_rt_in_hc,
                log_transform_resistivity=req.log_transform_resistivity,
                include_depth_trend=req.include_depth_trend,
                tie_boundaries=req.tie_boundaries,
                taper_depth_ft=req.taper_depth_ft,
            )

            per_well_outputs = engine_res["per_well_outputs"]
            preview_data: Optional[Dict[str, Any]] = None
            preview_stats: Dict[str, Any] = {}
            preview_well: Optional[str] = None

            for df in dfs:
                wn = str(df["WELL_NAME"].iloc[0])
                w_out = per_well_outputs.get(wn, {})
                if not w_out:
                    continue
                save_df = pd.DataFrame({"DEPTH": df["DEPTH"].to_numpy()})
                preview_df = pd.DataFrame({"DEPTH": df["DEPTH"].to_numpy()})
                for target in targets:
                    imp_col = f"{target}_IMP"
                    flag_col = f"{target}_IMP_FLAG"
                    syn_col = f"{target}_IMP_SYN"
                    if imp_col in w_out:
                        save_df[imp_col] = w_out[imp_col]
                        preview_df[imp_col] = w_out[imp_col]
                    if flag_col in w_out:
                        save_df[flag_col] = w_out[flag_col]
                        preview_df[flag_col] = w_out[flag_col]
                    if syn_col in w_out:
                        preview_df[syn_col] = w_out[syn_col]

                if req.save and len(save_df.columns) > 1:
                    _save_curves_to_well(project_id, wn, save_df)

                if req.return_preview_data and preview_data is None:
                    preview_well = wn
                    preview_data = dataframe_to_columnar(preview_df).get("data", {})
                    for col in preview_df.columns:
                        if col != "DEPTH":
                            preview_stats[col] = _curve_summary_stats(preview_df[col])

            resp: Dict[str, Any] = {
                "saved": bool(req.save),
                "summaries": engine_res["summaries"],
            }
            if preview_data is not None:
                resp["preview_well"] = preview_well
                resp["data"] = preview_data
                resp["stats"] = preview_stats
            return resp

        if not req.curves:
            raise ValueError("Select at least one curve to impute.")
        curves = [c.strip().upper() for c in req.curves]
        if any(not c or c in {"DEPTH", "DEPT", "WELL_NAME", "ZONES"} for c in curves):
            raise ValueError("Select valid numeric log curves, not depth or metadata.")
        if len(set(curves)) != len(curves):
            raise ValueError("Each curve may only be selected once.")
        if req.replace_original and any(c.endswith("_ORI") for c in curves):
            raise ValueError("Backup curves ending in _ORI cannot be replaced.")
        dfs = _load_multi_well_dfs(
            project_id, req.well_names, req.min_depth, req.max_depth, req.zones
        )
        if not dfs:
            raise ValueError("No samples in the selected wells and filters.")
        for df in dfs:
            if (
                "DEPTH" not in df
                or not np.isfinite(pd.to_numeric(df["DEPTH"], errors="coerce")).all()
            ):
                raise ValueError(f"Invalid depth values in {df['WELL_NAME'].iloc[0]}.")
            for curve in curves:
                if (
                    not req.replace_original
                    and not req.overwrite_existing
                    and f"{curve}_IMP" in df.columns
                ):
                    raise ValueError(
                        f"{curve}_IMP already exists in {df['WELL_NAME'].iloc[0]}; rename or delete it before running."
                    )
                if (
                    curve in df
                    and not pd.to_numeric(df[curve], errors="coerce")[df[curve].notna()]
                    .notna()
                    .all()
                ):
                    raise ValueError(f"{curve} is not a numeric curve.")
                if req.replace_original and curve not in df:
                    raise ValueError(
                        f"{curve} does not exist in {df['WELL_NAME'].iloc[0]}; "
                        "use separate output curves instead."
                    )

        backups: Dict[str, pd.DataFrame] = {}
        if req.replace_original:
            for df in dfs:
                wn = str(df["WELL_NAME"].iloc[0])
                full_df = _get_merged_dataframe_sync(project_id, wn)
                depths = pd.to_numeric(full_df["DEPTH"], errors="coerce")
                if not np.isfinite(depths).all() or depths.duplicated().any():
                    raise ValueError(
                        f"Invalid or duplicate depths in {wn}; cannot safely back up curves."
                    )
                backup = pd.DataFrame({"DEPTH": depths.to_numpy()})
                for curve in curves:
                    if f"{curve}_ORI" not in full_df.columns:
                        source = full_df[curve]
                        numeric = pd.to_numeric(source, errors="coerce")
                        if numeric[source.notna()].isna().any():
                            raise ValueError(
                                f"{curve} contains non-numeric values in {wn}; cannot safely back it up."
                            )
                        backup[f"{curve}_ORI"] = numeric.to_numpy()
                backups[wn] = backup

        frames = [
            pd.DataFrame(
                {
                    c: pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
                    for c in curves
                },
                index=df.index,
            )
            .replace([np.inf, -np.inf], np.nan)
            .reset_index(drop=True)
            for df in dfs
        ]
        pooled = pd.concat(frames, ignore_index=True)
        empty = [c for c in curves if pooled[c].notna().sum() == 0]
        if empty:
            raise ValueError(f"No observed values for: {', '.join(empty)}.")
        if req.method in {"knn", "iterative"} and len(curves) < 2:
            raise ValueError("Multivariate imputation requires at least two curves.")

        if req.method in {"ffill", "bfill", "linear"}:
            outputs = []
            for df, frame in zip(dfs, frames, strict=True):
                depths = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy()
                if req.method == "linear" and pd.Index(depths).has_duplicates:
                    raise ValueError(
                        f"Duplicate depths in {df['WELL_NAME'].iloc[0]} prevent linear interpolation."
                    )
                order = np.argsort(depths, kind="stable")
                ordered = frame.iloc[order]
                if req.method == "linear":
                    filled = ordered.copy()
                    sorted_depths = depths[order]
                    for curve in curves:
                        values = ordered[curve].to_numpy(dtype=float, copy=True)
                        observed = np.isfinite(values)
                        if observed.sum() >= 2:
                            missing = (
                                ~observed
                                & (sorted_depths >= sorted_depths[observed][0])
                                & (sorted_depths <= sorted_depths[observed][-1])
                            )
                            values[missing] = np.interp(
                                sorted_depths[missing],
                                sorted_depths[observed],
                                values[observed],
                            )
                        filled[curve] = values
                else:
                    filled = (
                        ordered.ffill() if req.method == "ffill" else ordered.bfill()
                    )
                outputs.append(filled.iloc[np.argsort(order)].reset_index(drop=True))
        else:
            _res_mnemonics = {
                "RT",
                "RD",
                "RDEP",
                "LLD",
                "ILD",
                "RESD",
                "AT90",
                "HDRS",
                "RXO",
                "RM",
                "RS",
                "MSFL",
                "MLL",
                "SFLU",
                "RLLD",
                "RTRUE",
                "RT_HRLT",
            }
            log_cols = (
                [c for c in curves if c in _res_mnemonics]
                if (
                    req.log_transform_resistivity and req.method in {"knn", "iterative"}
                )
                else []
            )
            pooled_work = pooled.copy()
            for lc in log_cols:
                vals_l = pooled_work[lc].to_numpy(dtype=float)
                pooled_work[lc] = np.where(
                    np.isfinite(vals_l) & (vals_l > 0.0),
                    np.log10(np.clip(vals_l, 0.05, 1e5)),
                    np.nan,
                )

            # Exclude BADHOLE / COAL rows from multivariate imputer fitting so washouts never poison gaps
            fit_mask = np.ones(len(pooled_work), dtype=bool)
            if req.exclude_badhole_coal and req.method in {"knn", "iterative"}:
                bh_parts = []
                for df_w in dfs:
                    m_bad = np.zeros(len(df_w), dtype=bool)
                    for bcol in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG", "COAL_FLAG"):
                        if bcol in df_w.columns:
                            bv = (
                                pd.to_numeric(df_w[bcol], errors="coerce")
                                .fillna(0.0)
                                .to_numpy()
                            )
                            m_bad |= bv >= 0.5
                    if "VCOAL" in df_w.columns:
                        vc = (
                            pd.to_numeric(df_w["VCOAL"], errors="coerce")
                            .fillna(0.0)
                            .to_numpy()
                        )
                        m_bad |= vc >= 0.5
                    bh_parts.append(~m_bad)
                cand_fit = np.concatenate(bh_parts) if bh_parts else fit_mask
                if int(cand_fit.sum()) >= max(req.neighbors + 2, 10):
                    # Ensure every curve still has at least one observed value in clean fit rows
                    if all(pooled_work.loc[cand_fit, c].notna().any() for c in curves):
                        fit_mask = cand_fit

            if req.method == "knn":
                from sklearn.impute import KNNImputer
                from sklearn.preprocessing import StandardScaler

                imputer = KNNImputer(n_neighbors=req.neighbors)
                scaler = StandardScaler()
            elif req.method == "iterative":
                from sklearn.experimental import enable_iterative_imputer  # noqa: F401
                from sklearn.impute import IterativeImputer

                imputer = IterativeImputer(random_state=0)
            else:
                from sklearn.impute import SimpleImputer

                imputer = SimpleImputer(strategy=req.method)

            if req.method == "knn":
                scaler.fit(pooled_work.loc[fit_mask])
                imputer.fit(scaler.transform(pooled_work.loc[fit_mask]))
                filled_work = scaler.inverse_transform(
                    imputer.transform(scaler.transform(pooled_work))
                )
            elif req.method == "iterative":
                imputer.fit(pooled_work.loc[fit_mask])
                filled_work = imputer.transform(pooled_work)
            else:
                filled_work = imputer.fit_transform(pooled_work)

            filled_df_work = pd.DataFrame(filled_work, columns=curves)
            for lc in log_cols:
                filled_df_work[lc] = np.power(
                    10.0, np.clip(filled_df_work[lc].to_numpy(dtype=float), -1.301, 5.0)
                )
            filled = pooled.combine_first(filled_df_work)

            outputs = []
            edge_qc_by_well_curve: Dict[Tuple[str, str], Dict[str, Any]] = {}
            start = 0
            for df_w, frame in zip(dfs, frames, strict=True):
                end = start + len(frame)
                wn = str(df_w["WELL_NAME"].iloc[0])
                out_w = filled.iloc[start:end].reset_index(drop=True).copy()
                work_w = pooled_work.iloc[start:end].reset_index(drop=True)

                # Apply shared inside-interval residual tie-in for multivariate imputers
                if req.tie_boundaries and req.method in {"knn", "iterative"}:
                    depths_w = pd.to_numeric(df_w["DEPTH"], errors="coerce").to_numpy(
                        dtype=float
                    )
                    bh_w = (
                        pd.to_numeric(df_w["BADHOLE"], errors="coerce")
                        .fillna(0.0)
                        .to_numpy()
                        >= 0.5
                        if "BADHOLE" in df_w.columns
                        else None
                    )
                    coal_w = (
                        pd.to_numeric(df_w["COAL_FLAG"], errors="coerce")
                        .fillna(0.0)
                        .to_numpy()
                        >= 0.5
                        if "COAL_FLAG" in df_w.columns
                        else None
                    )
                    gr_w = (
                        pd.to_numeric(df_w["GR"], errors="coerce").to_numpy(dtype=float)
                        if "GR" in df_w.columns
                        else None
                    )
                    dtc_w = (
                        pd.to_numeric(df_w["DTC"], errors="coerce").to_numpy(
                            dtype=float
                        )
                        if "DTC" in df_w.columns
                        else None
                    )
                    for c_idx, curve in enumerate(curves):
                        raw_c = frame[curve].to_numpy(dtype=float)
                        imp_c = out_w[curve].to_numpy(dtype=float)
                        miss_c = (~np.isfinite(raw_c)) & np.isfinite(imp_c)
                        if not miss_c.any():
                            continue
                        # Evaluate out-of-sample imputer predictions on shoulder rows around gaps
                        shoulder_idx_set: set[int] = set()
                        n_w = len(frame)
                        i_s = 0
                        while i_s < n_w:
                            if miss_c[i_s]:
                                j_s = i_s
                                while j_s + 1 < n_w and miss_c[j_s + 1]:
                                    j_s += 1
                                for off in range(1, 5):
                                    if i_s - off >= 0 and np.isfinite(raw_c[i_s - off]):
                                        shoulder_idx_set.add(i_s - off)
                                    if j_s + off < n_w and np.isfinite(
                                        raw_c[j_s + off]
                                    ):
                                        shoulder_idx_set.add(j_s + off)
                                i_s = j_s + 1
                            else:
                                i_s += 1
                        syn_c = imp_c.copy()
                        if shoulder_idx_set:
                            sh_rows = sorted(shoulder_idx_set)
                            probe = work_w.iloc[sh_rows].copy()
                            probe[curve] = np.nan
                            if req.method == "knn":
                                p_vals = scaler.inverse_transform(
                                    imputer.transform(scaler.transform(probe))
                                )[:, c_idx]
                            else:
                                p_vals = imputer.transform(probe)[:, c_idx]
                            if curve in log_cols:
                                p_vals = np.power(10.0, np.clip(p_vals, -1.301, 5.0))
                            syn_c[sh_rows] = p_vals
                        clip_c = (
                            (1.65, 2.98)
                            if curve == "RHOB"
                            else ((-0.05, 0.60) if curve == "NPHI" else None)
                        )
                        tied_c, eqc = anchor_and_splice_curve(
                            raw_c,
                            syn_c,
                            miss_c,
                            depth=depths_w,
                            badhole_mask=bh_w,
                            coal_mask=coal_w,
                            gr=gr_w,
                            dtc=dtc_w,
                            splice_mode="anchored_taper",
                            taper_depth_ft=float(req.taper_depth_ft),
                            default_max_shift=(
                                0.18
                                if curve == "RHOB"
                                else (
                                    0.10
                                    if curve == "NPHI"
                                    else float(np.nanstd(raw_c)) * 1.5
                                    if np.isfinite(raw_c).sum() > 2
                                    else 1e6
                                )
                            ),
                            clip_bounds=clip_c,
                        )
                        out_w[curve] = tied_c
                        edge_qc_by_well_curve[(wn, curve)] = eqc

                outputs.append(out_w)
                start = end

        summaries = []
        for df, before, after in zip(dfs, frames, outputs, strict=True):
            wn = str(df["WELL_NAME"].iloc[0])
            out = pd.DataFrame({"DEPTH": df["DEPTH"].to_numpy()})
            for curve in curves:
                target = curve if req.replace_original else f"{curve}_IMP"
                filled_mask = before[curve].isna() & after[curve].notna()
                out[target] = after[curve].to_numpy()
                out[f"{curve}_IMP_FLAG"] = np.where(filled_mask.to_numpy(), 1.0, 0.0)
                eqc_item = (
                    edge_qc_by_well_curve.get((wn, curve), {})
                    if req.method not in {"ffill", "bfill", "linear"}
                    else {}
                )
                summaries.append(
                    {
                        "well_name": wn,
                        "curve": curve,
                        "target_curve": target,
                        "flag_curve": f"{curve}_IMP_FLAG",
                        "filled": int(filled_mask.sum()),
                        "remaining": int(after[curve].isna().sum()),
                        "max_edge_step": eqc_item.get("max_edge_step"),
                        "anchored_edges_count": eqc_item.get("anchored_edges_count", 0),
                    }
                )
            if req.replace_original and len(backups[wn].columns) > 1:
                _save_curves_to_well(project_id, wn, backups[wn])
            _save_curves_to_well(project_id, wn, out)
        return {"saved": True, "summaries": summaries}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _parse_well_date_str(raw_val: Any) -> Tuple[Optional[str], Optional[str]]:
    """Parse a raw LAS/well header date string into ('MMM YYYY', 'YYYY-MM-DD') for display and sorting."""
    if raw_val is None:
        return None, None
    s = str(raw_val).strip()
    if not s or s.upper() in (
        "NONE",
        "NULL",
        "N/A",
        "NA",
        "UNKNOWN",
        "-999.25",
        "-999",
        "0",
    ):
        return None, None
    from datetime import datetime

    # 4-digit year only
    if re.fullmatch(r"(19\d\d|20\d\d)", s):
        return s, f"{s}-01-01"

    # Try common explicit date formats first (avoids pandas ambiguity warnings)
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%d/%b/%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d.%m.%Y",
        "%Y%m%d",
        "%d-%b-%y",
        "%d/%b/%y",
        "%b-%Y",
        "%B-%Y",
        "%b %Y",
        "%B %Y",
        "%Y-%m",
        "%Y/%m",
    ):
        try:
            dt = datetime.strptime(
                s[:19].split("T")[0].split(" ")[0] if "T" in s else s, fmt
            )
            return dt.strftime("%b %Y"), dt.strftime("%Y-%m-%d")
        except Exception:
            pass

    # Fallback: pandas to_datetime
    try:
        dt_pd = pd.to_datetime(s, errors="coerce")
        if pd.notna(dt_pd) and 1900 <= dt_pd.year <= 2100:
            return dt_pd.strftime("%b %Y"), dt_pd.strftime("%Y-%m-%d")
    except Exception:
        pass

    # Regex fallback for month + 4-digit year anywhere in string
    m_yr = re.search(r"(19\d\d|20\d\d)", s)
    if m_yr:
        yr = m_yr.group(1)
        m_mon = re.search(
            r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\b",
            s.upper(),
        )
        if m_mon:
            mon_str = m_mon.group(1).capitalize()
            try:
                dt = datetime.strptime(f"{mon_str} {yr}", "%b %Y")
                return dt.strftime("%b %Y"), dt.strftime("%Y-%m-%d")
            except Exception:
                return f"{mon_str} {yr}", f"{yr}-01-01"
        return yr, f"{yr}-01-01"

    return s[:14], None
