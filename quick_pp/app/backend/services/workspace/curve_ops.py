"""Workspace compute submodule: curve_ops."""

import math
import time
from typing import (
    Any,
    Dict,
    List,
    Optional,
)

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    HTTPException,
)
from sqlalchemy import select

from quick_pp.app.backend.services.database import (
    _ephemeral_wells,
    _get_merged_dataframe_sync,
    _merged_data_cache,
    dataframe_to_columnar,
    invalidate_well_cache,
    resolve_db_well_name,
)
from quick_pp.app.backend.utils.auth import is_demo_mode
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects

from ._common import (
    ALL_CALCULATED_CURVE_MNEMONICS,
    CALCULATED_CURVES_BY_GROUP,
    _curve_summary_stats,
    _get_filtered_well_df,
    _preserve_ori_backups_for_well,
    _record_well_model_config,
    _save_curves_to_well,
    _sync_well_curve_provenance_and_staleness,
    _update_in_memory_well_cache,
)
from ._schemas import (
    WorkspaceClearCalculatedRequest,
    WorkspaceCurveEditRequest,
    WorkspaceSaveComputedRequest,
    WorkspaceSaveMultiWellComputedRequest,
)

router = APIRouter()


def _update_cached_well_column(
    project_id: int,
    well_name: str,
    action: str,
    curve: str,
    target_curve: Optional[str] = None,
) -> None:
    """Apply rename or delete directly to in-memory cached / ephemeral DataFrames."""

    src = curve.strip().upper()
    dst = target_curve.strip().upper() if target_curve else None

    for key, (_ts, cdf) in list(_merged_data_cache.items()):
        if key.startswith(f"{project_id}_{well_name}_"):
            updated = cdf.copy()
            if action == "delete" and src in updated.columns:
                updated = updated.drop(columns=[src], errors="ignore")
            elif action == "rename" and dst and src in updated.columns:
                if dst in updated.columns and dst != src:
                    updated = updated.drop(columns=[dst], errors="ignore")
                updated = updated.rename(columns={src: dst})
            _merged_data_cache[key] = (time.time(), updated)

    eph_proj = _ephemeral_wells.get(project_id, {})
    if well_name in eph_proj:
        updated_eph = eph_proj[well_name].copy()
        if action == "delete" and src in updated_eph.columns:
            updated_eph = updated_eph.drop(columns=[src], errors="ignore")
        elif action == "rename" and dst and src in updated_eph.columns:
            if dst in updated_eph.columns and dst != src:
                updated_eph = updated_eph.drop(columns=[dst], errors="ignore")
            updated_eph = updated_eph.rename(columns={src: dst})
        eph_proj[well_name] = updated_eph

    if not is_demo_mode():
        with get_db() as session:
            well_orm = session.scalar(
                select(db_models.Well).filter_by(project_id=project_id, name=well_name)
            )
            if well_orm:
                src_curve = session.scalar(
                    select(db_models.Curve).filter_by(
                        well_id=well_orm.well_id, mnemonic=src
                    )
                )
                if action == "delete" and src_curve:
                    session.delete(src_curve)
                    session.flush()
                elif action == "rename" and dst and src_curve:
                    existing_dst = session.scalar(
                        select(db_models.Curve).filter_by(
                            well_id=well_orm.well_id, mnemonic=dst
                        )
                    )
                    if existing_dst and existing_dst.curve_id != src_curve.curve_id:
                        session.delete(existing_dst)
                        session.flush()
                    src_curve.mnemonic = dst
                    session.flush()
        invalidate_well_cache(project_id=project_id, well_name=well_name)


@router.post(
    "/wells/{well_name}/curve_edit",
    summary="Edit, transform, duplicate, rename, or delete a well curve",
)
def workspace_curve_edit(
    project_id: int, well_name: str, req: WorkspaceCurveEditRequest
) -> Dict[str, Any]:
    """Perform curve arithmetic/conditioning (shift, scale, clip, depth-shift, smooth) or curve management (duplicate, rename, delete)."""
    try:
        act = req.action.strip().lower()
        src = req.curve.strip().upper()
        dst = req.target_curve.strip().upper() if req.target_curve else src

        protected = {"DEPTH", "DEPT", "WELL_NAME", "ZONES"}
        if act == "delete":
            if src in protected:
                raise ValueError(f"Cannot delete protected index column '{src}'")
            _update_cached_well_column(project_id, well_name, "delete", src)
            prov_view, stale_names, _warnings = (
                _sync_well_curve_provenance_and_staleness(
                    project_id,
                    well_name,
                    deletes=[src],
                    changed_curves=[src],
                    persist=req.save,
                )
            )
            return {
                "well_name": well_name,
                "action": "delete",
                "deleted_curve": src,
                "saved": True,
                "curve_provenance": prov_view,
                "stale_curves": stale_names,
            }

        if act == "rename":
            if src in protected or dst in protected:
                raise ValueError("Cannot rename to or from a protected index column")
            if not dst:
                raise ValueError("Target curve name is required for rename")
            created_ori: Optional[str] = None
            if req.preserve_ori and dst != src:
                backed = _preserve_ori_backups_for_well(
                    project_id, well_name, [dst], save=req.save
                )
                if f"{dst}_ORI" in backed:
                    created_ori = f"{dst}_ORI"
            _update_cached_well_column(project_id, well_name, "rename", src, dst)

            # Update canonical curve_provenance without mutating immutable curve_lineage
            prov_view, stale_names, unit_warnings = (
                _sync_well_curve_provenance_and_staleness(
                    project_id,
                    well_name,
                    updates=[
                        {
                            "target_curve": dst,
                            "origin": "rename",
                            "sources": [src],
                            "operation": req.operation_summary or f"Renamed from {src}",
                            "backup_curve": created_ori,
                            "drop_source_keys": [src],
                        }
                    ],
                    changed_curves=[src, dst],
                    persist=req.save,
                )
            )

            full_df = _get_merged_dataframe_sync(project_id, well_name)
            stats = (
                {
                    dst: _curve_summary_stats(
                        full_df[dst],
                        full_df["DEPTH"] if "DEPTH" in full_df.columns else None,
                    )
                }
                if dst in full_df.columns
                else {}
            )
            return {
                "well_name": well_name,
                "action": "rename",
                "curve": src,
                "target_curve": dst,
                "ori_curve": created_ori,
                "saved": True,
                "stats": stats,
                "curve_provenance": prov_view,
                "unit_warning": unit_warnings[0] if unit_warnings else None,
                "stale_curves": stale_names,
            }

        if act == "save_values" and req.depths is not None and req.values is not None:
            if dst in protected:
                raise ValueError(f"Cannot overwrite protected column '{dst}'")
            cols_dict: Dict[str, Any] = {
                "DEPTH": pd.to_numeric(pd.Series(req.depths), errors="coerce"),
                dst: pd.to_numeric(pd.Series(req.values), errors="coerce"),
            }
            ori_name = (
                req.ori_curve.strip().upper()
                if req.ori_curve and req.ori_curve.strip()
                else None
            )
            if (
                ori_name
                and ori_name not in protected
                and ori_name != dst
                and req.ori_values is not None
                and len(req.ori_values) == len(req.depths)
            ):
                cols_dict[ori_name] = pd.to_numeric(
                    pd.Series(req.ori_values), errors="coerce"
                )
            out_df = pd.DataFrame(cols_dict).dropna(subset=["DEPTH"])
            saved_rows = 0
            if req.save:
                saved_rows = _save_curves_to_well(
                    project_id, well_name, out_df, clear_nulls=True
                )
            else:
                _update_in_memory_well_cache(project_id, well_name, out_df)

            prov_sources = (
                [c.strip().upper() for c in req.source_curves if c and c.strip()]
                if req.source_curves
                else [src]
            )
            prov_origin = (
                req.provenance_origin.strip().lower()
                if req.provenance_origin and req.provenance_origin.strip()
                else ("splice" if len(prov_sources) > 1 else "transform")
            )
            prov_view, stale_names, unit_warnings = (
                _sync_well_curve_provenance_and_staleness(
                    project_id,
                    well_name,
                    updates=[
                        {
                            "target_curve": dst,
                            "origin": prov_origin,
                            "sources": prov_sources,
                            "operation": req.operation_summary
                            or (
                                f"Splice ({req.overlap_mode or 'blend'})"
                                if prov_origin == "splice"
                                else (req.operation or "Curve edit")
                            ),
                            "backup_curve": ori_name
                            if (ori_name and ori_name in out_df.columns)
                            else None,
                        }
                    ],
                    changed_curves=[dst],
                    persist=req.save,
                )
            )
            stats_out = {dst: _curve_summary_stats(out_df[dst], out_df["DEPTH"])}
            if ori_name and ori_name in out_df.columns:
                stats_out[ori_name] = _curve_summary_stats(
                    out_df[ori_name], out_df["DEPTH"]
                )
            return {
                "well_name": well_name,
                "action": "save_values",
                "target_curve": dst,
                "ori_curve": ori_name
                if (ori_name and ori_name in out_df.columns)
                else None,
                "saved": req.save,
                "saved_rows": saved_rows,
                "stats": stats_out,
                "curve_provenance": prov_view,
                "unit_warning": unit_warnings[0] if unit_warnings else None,
                "stale_curves": stale_names,
                **dataframe_to_columnar(out_df),
            }

        full_df = _get_merged_dataframe_sync(project_id, well_name)
        if full_df.empty:
            raise ValueError(f"No data found in well '{well_name}'")

        if act == "splice":
            src_list = [
                c.strip().upper()
                for c in (req.source_curves or [src])
                if c and c.strip()
            ]
            valid_srcs = [c for c in src_list if c in full_df.columns]
            if len(valid_srcs) < 2:
                raise ValueError(
                    "At least two valid curves are required to splice runs."
                )
            if not dst or dst in protected:
                raise ValueError("Valid target curve mnemonic is required for splice.")

            depth_arr = pd.to_numeric(full_df["DEPTH"], errors="coerce").to_numpy(
                dtype=float
            )
            acc = (
                pd.to_numeric(full_df[valid_srcs[0]], errors="coerce")
                .to_numpy(dtype=float)
                .copy()
            )
            ov_mode = (req.overlap_mode or "blend").strip().lower()

            for next_col in valid_srcs[1:]:
                nxt = (
                    pd.to_numeric(full_df[next_col], errors="coerce")
                    .to_numpy(dtype=float)
                    .copy()
                )
                valid_a = np.isfinite(acc) & np.isfinite(depth_arr)
                valid_b = np.isfinite(nxt) & np.isfinite(depth_arr)
                overlap = valid_a & valid_b

                if req.auto_level_overlap and np.any(overlap):
                    bias_delta = float(np.mean(acc[overlap] - nxt[overlap]))
                    nxt[valid_b] = nxt[valid_b] + bias_delta

                only_b = (~valid_a) & valid_b
                if ov_mode == "keep_first":
                    acc[only_b] = nxt[only_b]
                elif ov_mode == "keep_last":
                    acc[valid_b] = nxt[valid_b]
                elif ov_mode == "mean":
                    acc[only_b] = nxt[only_b]
                    acc[overlap] = 0.5 * (acc[overlap] + nxt[overlap])
                elif ov_mode == "splice_depth":
                    top_a = (
                        float(np.min(depth_arr[valid_a])) if np.any(valid_a) else 0.0
                    )
                    top_b = (
                        float(np.min(depth_arr[valid_b])) if np.any(valid_b) else 0.0
                    )
                    if req.splice_depth is not None and math.isfinite(
                        float(req.splice_depth)
                    ):
                        cutoff = float(req.splice_depth)
                    elif np.any(overlap):
                        cutoff = 0.5 * (
                            float(np.min(depth_arr[overlap]))
                            + float(np.max(depth_arr[overlap]))
                        )
                    else:
                        cutoff = 0.5 * (top_a + top_b)
                    upper_arr = acc if top_a <= top_b else nxt
                    lower_arr = nxt if top_a <= top_b else acc
                    u_valid = np.isfinite(upper_arr)
                    l_valid = np.isfinite(lower_arr)
                    combined = np.full_like(acc, np.nan)
                    above = depth_arr <= cutoff
                    below = ~above
                    combined[above] = np.where(
                        u_valid[above], upper_arr[above], lower_arr[above]
                    )
                    combined[below] = np.where(
                        l_valid[below], lower_arr[below], upper_arr[below]
                    )
                    acc = combined
                else:  # blend (linear feather across overlap)
                    acc[only_b] = nxt[only_b]
                    if np.any(overlap):
                        ov_d = depth_arr[overlap]
                        d_min = float(np.min(ov_d))
                        d_max = float(np.max(ov_d))
                        top_a = (
                            float(np.min(depth_arr[valid_a]))
                            if np.any(valid_a)
                            else d_min
                        )
                        top_b = (
                            float(np.min(depth_arr[valid_b]))
                            if np.any(valid_b)
                            else d_min
                        )
                        span = d_max - d_min
                        if span > 1e-6:
                            w = (ov_d - d_min) / span
                            if top_a <= top_b:
                                acc[overlap] = (1.0 - w) * acc[overlap] + w * nxt[
                                    overlap
                                ]
                            else:
                                acc[overlap] = (
                                    w * acc[overlap] + (1.0 - w) * nxt[overlap]
                                )
                        else:
                            acc[overlap] = 0.5 * (acc[overlap] + nxt[overlap])

            s_spliced = pd.Series(acc, index=full_df.index, dtype=float)
            if req.interpolate_gaps:
                s_spliced = s_spliced.interpolate(
                    method="linear",
                    limit=max(1, int(round(float(req.max_gap_m) / 0.1524))),
                    limit_area="inside",
                )

            out_df = pd.DataFrame({"DEPTH": full_df["DEPTH"], dst: s_spliced})
            created_ori: Optional[str] = None
            if dst in full_df.columns and not dst.endswith("_ORI"):
                backed = _preserve_ori_backups_for_well(
                    project_id, well_name, [dst], save=req.save
                )
                if f"{dst}_ORI" in backed:
                    created_ori = f"{dst}_ORI"
            saved_rows = 0
            if req.save:
                saved_rows = _save_curves_to_well(
                    project_id, well_name, out_df, clear_nulls=True
                )
            else:
                _update_in_memory_well_cache(project_id, well_name, out_df)

            prov_view, stale_names, unit_warnings = (
                _sync_well_curve_provenance_and_staleness(
                    project_id,
                    well_name,
                    updates=[
                        {
                            "target_curve": dst,
                            "origin": "splice",
                            "sources": valid_srcs,
                            "operation": req.operation_summary or f"Splice ({ov_mode})",
                            "backup_curve": created_ori,
                        }
                    ],
                    changed_curves=[dst],
                    persist=req.save,
                )
            )
            return {
                "well_name": well_name,
                "action": "splice",
                "source_curves": valid_srcs,
                "target_curve": dst,
                "ori_curve": created_ori,
                "saved": req.save,
                "saved_rows": saved_rows,
                "stats": {dst: _curve_summary_stats(out_df[dst], out_df["DEPTH"])},
                "curve_provenance": prov_view,
                "unit_warning": unit_warnings[0] if unit_warnings else None,
                "stale_curves": stale_names,
                **dataframe_to_columnar(out_df),
            }

        if src not in full_df.columns:
            raise ValueError(f"Curve '{src}' not found in well '{well_name}'")

        if act == "duplicate":
            if not dst or dst in protected:
                raise ValueError(
                    "Valid target curve mnemonic is required for duplicate"
                )
            created_ori_dup: Optional[str] = None
            if req.preserve_ori and dst != src and dst in full_df.columns:
                backed = _preserve_ori_backups_for_well(
                    project_id, well_name, [dst], save=req.save
                )
                if f"{dst}_ORI" in backed:
                    created_ori_dup = f"{dst}_ORI"
            out_df = pd.DataFrame(
                {
                    "DEPTH": full_df["DEPTH"],
                    dst: pd.to_numeric(full_df[src], errors="coerce"),
                }
            )
            saved_rows = 0
            if req.save:
                saved_rows = _save_curves_to_well(
                    project_id, well_name, out_df, clear_nulls=True
                )
            else:
                _update_in_memory_well_cache(project_id, well_name, out_df)

            prov_view, stale_names, unit_warnings = (
                _sync_well_curve_provenance_and_staleness(
                    project_id,
                    well_name,
                    updates=[
                        {
                            "target_curve": dst,
                            "origin": "duplicate",
                            "sources": [src],
                            "operation": req.operation_summary
                            or f"Duplicated from {src}",
                            "backup_curve": created_ori_dup,
                        }
                    ],
                    changed_curves=[dst],
                    persist=req.save,
                )
            )
            return {
                "well_name": well_name,
                "action": "duplicate",
                "curve": src,
                "target_curve": dst,
                "ori_curve": created_ori_dup,
                "saved": req.save,
                "saved_rows": saved_rows,
                "stats": {dst: _curve_summary_stats(out_df[dst], out_df["DEPTH"])},
                "curve_provenance": prov_view,
                "unit_warning": unit_warnings[0] if unit_warnings else None,
                "stale_curves": stale_names,
                **dataframe_to_columnar(out_df),
            }

        # Transform operation on full or filtered interval
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        s = pd.to_numeric(df[src], errors="coerce").copy()
        op = (req.operation or "shift").strip().lower()

        if op in ("shift", "add"):
            s = s + float(req.value)
        elif op == "subtract":
            s = s - float(req.value)
        elif op in ("scale", "multiply"):
            s = s * float(req.value)
        elif op == "divide":
            if abs(float(req.value)) < 1e-12:
                raise ValueError("Cannot divide by zero")
            s = s / float(req.value)
        elif op == "linear":
            s = s * float(req.scale) + float(req.offset)
        elif op == "clip":
            lo = float(req.min_val) if req.min_val is not None else None
            hi = float(req.max_val) if req.max_val is not None else None
            s = s.clip(lower=lo, upper=hi)
        elif op == "null_outside":
            if req.min_val is not None:
                s = s.where(s >= float(req.min_val), np.nan)
            if req.max_val is not None:
                s = s.where(s <= float(req.max_val), np.nan)
        elif op == "nullify":
            s = pd.Series(np.nan, index=df.index, dtype=float)
        elif op == "depth_shift":
            from quick_pp.core.depth_interval import gap_safe_depth_shift

            depth_arr = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                dtype=float
            )
            val_arr = s.to_numpy(dtype=float)
            interp_vals = gap_safe_depth_shift(depth_arr, val_arr, float(req.value))
            s = pd.Series(interp_vals, index=df.index, dtype=float)
        elif op == "smooth":
            win = max(3, int(req.window))
            s = s.rolling(window=win, center=True, min_periods=1).mean()
        else:
            raise ValueError(f"Unsupported curve transform operation: {op}")

        out_df = pd.DataFrame({"DEPTH": df["DEPTH"], dst: s})
        created_ori_tx: Optional[str] = None
        if dst == src and not dst.endswith("_ORI"):
            backed = _preserve_ori_backups_for_well(
                project_id, well_name, [dst], save=req.save
            )
            if f"{dst}_ORI" in backed:
                created_ori_tx = f"{dst}_ORI"
        saved_rows = 0
        if req.save:
            saved_rows = _save_curves_to_well(
                project_id, well_name, out_df, clear_nulls=True
            )
        else:
            _update_in_memory_well_cache(project_id, well_name, out_df)

        prov_view, stale_names, unit_warnings = (
            _sync_well_curve_provenance_and_staleness(
                project_id,
                well_name,
                updates=[
                    {
                        "target_curve": dst,
                        "origin": "transform",
                        "sources": [src],
                        "operation": req.operation_summary or op,
                        "backup_curve": created_ori_tx,
                    }
                ],
                changed_curves=[dst],
                persist=req.save,
            )
        )

        return {
            "well_name": well_name,
            "action": "transform",
            "operation": op,
            "curve": src,
            "target_curve": dst,
            "ori_curve": created_ori_tx,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": {dst: _curve_summary_stats(s, df["DEPTH"])},
            "curve_provenance": prov_view,
            "unit_warning": unit_warnings[0] if unit_warnings else None,
            "stale_curves": stale_names,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Curve edit failed: {e}") from e


@router.post(
    "/wells/{well_name}/save_computed",
    summary="Save already-computed single-well curves directly without recalculating",
)
def workspace_save_computed_curves(
    project_id: int,
    well_name: str,
    req: WorkspaceSaveComputedRequest,
) -> Dict[str, Any]:
    """Directly persist already-computed curves to the well without re-running petrophysical calculations."""
    try:
        if not req.depths or not req.curves:
            raise ValueError("No computed curve values provided to save.")

        depth_series = pd.to_numeric(pd.Series(req.depths), errors="coerce")
        cols: Dict[str, Any] = {"DEPTH": depth_series}
        saved_curve_names: List[str] = []

        for raw_col, vals in req.curves.items():
            col = str(raw_col or "").strip().upper()
            if not col or col in ("DEPTH", "DEPT", "WELL_NAME", "ZONES"):
                continue
            if len(vals) != len(req.depths):
                raise ValueError(
                    f"Curve '{col}' length ({len(vals)}) does not match depths length ({len(req.depths)})"
                )
            if col == "FLUID_TYPE" or any(
                isinstance(v, str)
                and not v.replace(".", "", 1).replace("-", "", 1).isdigit()
                for v in vals
                if v is not None
            ):
                cols[col] = pd.Series(vals, dtype=object)
            else:
                cols[col] = pd.to_numeric(pd.Series(vals), errors="coerce")
            saved_curve_names.append(col)

        if not saved_curve_names:
            raise ValueError("No valid curve columns found to save.")

        out_df = pd.DataFrame(cols).dropna(subset=["DEPTH"]).reset_index(drop=True)
        saved_rows = _save_curves_to_well(
            project_id, well_name, out_df, clear_nulls=True
        )

        prov_updates: List[Dict[str, Any]] = []
        if isinstance(req.curve_provenance, dict):
            for p_col, p_meta in req.curve_provenance.items():
                pc = str(p_col or "").strip().upper()
                if (
                    not pc
                    or pc not in saved_curve_names
                    or not isinstance(p_meta, dict)
                ):
                    continue
                prov_updates.append(
                    {
                        "target_curve": pc,
                        "origin": p_meta.get("origin") or "transform",
                        "sources": p_meta.get("sources") or [pc],
                        "operation": p_meta.get("operation"),
                        "backup_curve": p_meta.get("backup_curve"),
                        "backup_source": p_meta.get("backup_source"),
                        "stored_unit": p_meta.get("stored_unit"),
                    }
                )
        non_ori_saved = [c for c in saved_curve_names if not c.endswith("_ORI")]
        if req.module:
            from quick_pp.core.lineage_dag import resolve_run_stages_and_curves

            _, staleness_changed = resolve_run_stages_and_curves(
                str(req.module), non_ori_saved
            )
        else:
            staleness_changed = non_ori_saved
        prov_view, stale_names, unit_warnings = (
            _sync_well_curve_provenance_and_staleness(
                project_id,
                well_name,
                updates=prov_updates,
                changed_curves=staleness_changed,
                persist=True,
            )
        )

        return {
            "well_name": well_name,
            "module": req.module,
            "saved": True,
            "saved_rows": saved_rows,
            "saved_curves": saved_curve_names,
            "curve_provenance": prov_view,
            "unit_warnings": unit_warnings,
            "stale_curves": stale_names,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save computed curves: {e}"
        ) from e


@router.post(
    "/save_multi_well_computed",
    summary="Save already-computed multi-well curves across project wells without recalculating",
)
def workspace_save_multi_well_computed_curves(
    project_id: int,
    req: WorkspaceSaveMultiWellComputedRequest,
) -> Dict[str, Any]:
    """Directly persist already-computed multi-well curves to each well without re-running calculations."""
    try:
        n_rows = len(req.depths)
        if n_rows == 0 or len(req.well_names) != n_rows or not req.curves:
            raise ValueError(
                "No valid multi-well computed curve values provided to save."
            )

        cols: Dict[str, Any] = {
            "WELL_NAME": [str(w).strip() for w in req.well_names],
            "DEPTH": pd.to_numeric(pd.Series(req.depths), errors="coerce"),
        }
        saved_curve_names: List[str] = []

        for raw_col, vals in req.curves.items():
            col = str(raw_col or "").strip().upper()
            if not col or col in ("DEPTH", "DEPT", "WELL_NAME", "ZONES"):
                continue
            if len(vals) != n_rows:
                raise ValueError(
                    f"Curve '{col}' length ({len(vals)}) does not match depths length ({n_rows})"
                )
            if col == "FLUID_TYPE" or any(
                isinstance(v, str)
                and not v.replace(".", "", 1).replace("-", "", 1).isdigit()
                for v in vals
                if v is not None
            ):
                cols[col] = pd.Series(vals, dtype=object)
            else:
                cols[col] = pd.to_numeric(pd.Series(vals), errors="coerce")
            saved_curve_names.append(col)

        if not saved_curve_names:
            raise ValueError("No valid curve columns found to save.")

        full_df = pd.DataFrame(cols).dropna(subset=["WELL_NAME", "DEPTH"])
        saved_wells = 0
        is_perm_transform_mod = (
            str(req.module or "").strip().lower() == "perm-transform"
        )
        for wn, group_df in full_df.groupby("WELL_NAME", sort=False):
            well_df = group_df.drop(columns=["WELL_NAME"]).reset_index(drop=True)
            if is_perm_transform_mod:
                base_df = _get_merged_dataframe_sync(project_id, str(wn))
                if not base_df.empty and "DEPTH" in base_df.columns:
                    full_grid = pd.DataFrame(
                        {"DEPTH": pd.to_numeric(base_df["DEPTH"], errors="coerce")}
                    ).dropna(subset=["DEPTH"])
                    if not full_grid.empty:
                        full_grid["_DK"] = full_grid["DEPTH"].round(4)
                        upd_g = well_df.copy()
                        upd_g["_DK"] = pd.to_numeric(
                            upd_g["DEPTH"], errors="coerce"
                        ).round(4)
                        upd_g = upd_g.dropna(subset=["_DK"]).drop_duplicates(
                            subset=["_DK"], keep="last"
                        )
                        merged_g = full_grid.merge(
                            upd_g.drop(columns=["DEPTH"], errors="ignore"),
                            on="_DK",
                            how="left",
                        ).drop(columns=["_DK"], errors="ignore")
                        well_df = merged_g.reset_index(drop=True)
            if not well_df.empty:
                _save_curves_to_well(project_id, str(wn), well_df, clear_nulls=True)
                saved_wells += 1

        return {
            "project_id": project_id,
            "module": req.module,
            "saved": True,
            "saved_wells": saved_wells,
            "saved_curves": saved_curve_names,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save multi-well computed curves: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/clear_calculated",
    summary="Clear calculated curves top-to-bottom or for selected formations/depth intervals",
)
def workspace_clear_calculated_curves(
    project_id: int,
    well_name: str,
    req: WorkspaceClearCalculatedRequest,
) -> Dict[str, Any]:
    """Clear all or selected calculated petrophysical curves either top-to-bottom (full well) or within specific formations/depth intervals."""
    try:
        import time

        from sqlalchemy import bindparam, text

        protected = {"DEPTH", "DEPT", "WELL_NAME", "ZONES"}
        if req.curves:
            target_candidates = [
                str(c).strip().upper()
                for c in req.curves
                if str(c).strip() and str(c).strip().upper() not in protected
            ]
        elif req.groups:
            target_candidates = []
            for g in req.groups:
                g_key = str(g).strip().lower().replace("-", "_")
                for col in CALCULATED_CURVES_BY_GROUP.get(g_key, ()):
                    if col not in target_candidates:
                        target_candidates.append(col)
        else:
            target_candidates = list(ALL_CALCULATED_CURVE_MNEMONICS)

        if not target_candidates:
            return {
                "well_name": well_name,
                "scope": req.scope,
                "cleared_curves": [],
                "dropped_curves": [],
                "cleared_rows": 0,
                "saved": req.save,
                "stats": {},
            }

        full_df = _get_merged_dataframe_sync(project_id, well_name)
        present_targets = (
            [c for c in target_candidates if c in full_df.columns]
            if not full_df.empty
            else list(target_candidates)
        )

        scope_norm = (req.scope or "full").strip().lower()
        valid_zones = (
            [str(z).strip() for z in (req.zones or []) if str(z).strip()]
            if req.zones
            else []
        )
        has_partial_filter = scope_norm in (
            "formation",
            "filtered",
            "depth_range",
        ) and (
            bool(valid_zones)
            or req.min_depth is not None
            or req.max_depth is not None
            or bool(req.depths)
        )

        # Case 1: Full-well (Top to Bottom) clear -> drop calculated curve columns completely
        if not has_partial_filter:
            preserved_cache: Dict[str, pd.DataFrame] = {}
            for key, (_, cdf) in list(_merged_data_cache.items()):
                if key.startswith(f"{project_id}_{well_name}_"):
                    updated = cdf.drop(columns=target_candidates, errors="ignore")
                    _merged_data_cache[key] = (time.time(), updated)
                    preserved_cache[key] = updated.copy()

            eph_proj = _ephemeral_wells.get(project_id, {})
            if well_name in eph_proj:
                eph_entry = eph_proj[well_name]
                if isinstance(eph_entry, pd.DataFrame):
                    eph_proj[well_name] = eph_entry.drop(
                        columns=target_candidates, errors="ignore"
                    )
                elif isinstance(eph_entry, dict) and isinstance(
                    eph_entry.get("data"), pd.DataFrame
                ):
                    eph_entry["data"] = eph_entry["data"].drop(
                        columns=target_candidates, errors="ignore"
                    )

            if req.save and not is_demo_mode():
                db_name = resolve_db_well_name(project_id, well_name)
                with get_db() as session:
                    well_orm = session.scalar(
                        select(db_models.Well).filter_by(
                            project_id=project_id, name=db_name
                        )
                    )
                    if well_orm:
                        cids = [
                            c.curve_id
                            for c in well_orm.curves
                            if str(c.mnemonic).upper() in set(target_candidates)
                            and c.curve_id is not None
                        ]
                        if cids:
                            session.execute(
                                text(
                                    "DELETE FROM curve_data WHERE curve_id IN :cids"
                                ).bindparams(bindparam("cids", expanding=True)),
                                {"cids": cids},
                            )
                            session.execute(
                                text(
                                    "DELETE FROM curves WHERE curve_id IN :cids"
                                ).bindparams(bindparam("cids", expanding=True)),
                                {"cids": cids},
                            )
                            session.flush()
                invalidate_well_cache(project_id=project_id, well_name=well_name)
                # Restore non-cleared unsaved in-memory curves (e.g. COAL_FLAG, BADHOLE, PHIT)
                # so clearing one subset (such as Reset TS) does not silently wipe other preview curves.
                restore_ts = time.time() + 1e-6
                for key, preserved_df in preserved_cache.items():
                    _merged_data_cache[key] = (restore_ts, preserved_df)

            if set(target_candidates) & {"PHIT_SAND", "VSH_LAM", "RT_MOD"}:
                _record_well_model_config(
                    project_id,
                    well_name,
                    {"thomas_stieber_enabled": False},
                    persist_db=bool(req.save),
                )

            prov_view, stale_names, _warnings = (
                _sync_well_curve_provenance_and_staleness(
                    project_id,
                    well_name,
                    changed_curves=present_targets,
                    persist=req.save,
                )
            )

            return {
                "well_name": well_name,
                "scope": "full",
                "cleared_curves": present_targets,
                "dropped_curves": present_targets,
                "cleared_rows": int(len(full_df)) if not full_df.empty else 0,
                "saved": req.save,
                "stats": {},
                "curve_provenance": prov_view,
                "stale_curves": stale_names,
            }

        # Case 2: Partial clear (by formation/zone, depth interval, or explicit depths)
        if full_df.empty or "DEPTH" not in full_df.columns:
            raise ValueError(f"No depth data found for well '{well_name}'")

        depth_s = pd.to_numeric(full_df["DEPTH"], errors="coerce")
        clear_mask = pd.Series(True, index=full_df.index, dtype=bool) & depth_s.notna()

        if req.depths:
            req_d_arr = np.round(
                pd.to_numeric(pd.Series(req.depths), errors="coerce")
                .dropna()
                .to_numpy(dtype=float),
                4,
            )
            full_d_round = np.round(depth_s.fillna(-999999.0).to_numpy(dtype=float), 4)
            clear_mask = clear_mask & pd.Series(
                np.isin(full_d_round, req_d_arr), index=full_df.index
            )
        else:
            if req.min_depth is not None:
                clear_mask = clear_mask & (depth_s >= float(req.min_depth))
            if req.max_depth is not None:
                clear_mask = clear_mask & (depth_s <= float(req.max_depth))
            if valid_zones:
                allowed_z = {z.upper() for z in valid_zones}
                zone_col_s = (
                    full_df["ZONES"].astype(str).str.strip().str.upper()
                    if "ZONES" in full_df.columns
                    else pd.Series("", index=full_df.index, dtype=str)
                )
                zone_match = zone_col_s.isin(allowed_z)

                # Also check formation_tops intervals in case ZONES column was not pre-filled
                if not zone_match.any():
                    try:
                        db_name = resolve_db_well_name(project_id, well_name)
                        with get_db() as session:
                            proj = db_objects.Project.load(
                                session, project_id=project_id
                            )
                            well_obj = proj.get_well(db_name)
                            tops_df = well_obj.get_formation_tops()
                            if tops_df is not None and not tops_df.empty:
                                tops_sorted = tops_df.sort_values("depth").reset_index(
                                    drop=True
                                )
                                for idx_t, trow in tops_sorted.iterrows():
                                    tname = str(trow.get("name") or "").strip().upper()
                                    if tname in allowed_z:
                                        top_d = float(trow["depth"])
                                        bot_d = (
                                            float(tops_sorted.iloc[idx_t + 1]["depth"])
                                            if idx_t + 1 < len(tops_sorted)
                                            else float(depth_s.max()) + 1.0
                                        )
                                        if idx_t + 1 < len(tops_sorted):
                                            zone_match = zone_match | (
                                                (depth_s >= top_d) & (depth_s < bot_d)
                                            )
                                        else:
                                            zone_match = zone_match | (
                                                (depth_s >= top_d) & (depth_s <= bot_d)
                                            )
                    except Exception:
                        pass
                clear_mask = clear_mask & zone_match

        cleared_row_count = int(clear_mask.sum())
        if cleared_row_count == 0:
            return {
                "well_name": well_name,
                "scope": scope_norm,
                "cleared_curves": [],
                "dropped_curves": [],
                "cleared_rows": 0,
                "saved": req.save,
                "stats": {},
            }

        cleared_depths_list = [
            round(float(d), 4) for d in depth_s.loc[clear_mask].tolist()
        ]
        dropped_curves: List[str] = []
        remaining_stats: Dict[str, Any] = {}

        # Update in-memory DataFrame
        updated_full = full_df.copy()
        for col in present_targets:
            col_s = pd.to_numeric(updated_full[col], errors="coerce")
            col_s.loc[clear_mask] = np.nan
            if col_s.notna().any():
                updated_full[col] = col_s
                remaining_stats[col] = _curve_summary_stats(col_s, depth_s)
            else:
                updated_full = updated_full.drop(columns=[col], errors="ignore")
                dropped_curves.append(col)

        for key in list(_merged_data_cache.keys()):
            if key.startswith(f"{project_id}_{well_name}_"):
                _merged_data_cache[key] = (time.time(), updated_full.copy())

        eph_proj = _ephemeral_wells.get(project_id, {})
        if well_name in eph_proj:
            eph_entry = eph_proj[well_name]
            if isinstance(eph_entry, pd.DataFrame):
                eph_proj[well_name] = updated_full.copy()
            elif isinstance(eph_entry, dict) and isinstance(
                eph_entry.get("data"), pd.DataFrame
            ):
                eph_entry["data"] = updated_full.copy()
        elif is_demo_mode():
            _ephemeral_wells.setdefault(project_id, {})[well_name] = updated_full.copy()

        if req.save and not is_demo_mode():
            db_name = resolve_db_well_name(project_id, well_name)
            with get_db() as session:
                well_orm = session.scalar(
                    select(db_models.Well).filter_by(
                        project_id=project_id, name=db_name
                    )
                )
                if well_orm:
                    target_set = set(present_targets)
                    dropped_set = set(dropped_curves)
                    matching_curves = [
                        c
                        for c in well_orm.curves
                        if str(c.mnemonic).upper() in target_set
                        and c.curve_id is not None
                    ]
                    drop_cids = [
                        c.curve_id
                        for c in matching_curves
                        if str(c.mnemonic).upper() in dropped_set
                    ]
                    partial_cids = [
                        c.curve_id
                        for c in matching_curves
                        if str(c.mnemonic).upper() not in dropped_set
                    ]
                    if drop_cids:
                        session.execute(
                            text(
                                "DELETE FROM curve_data WHERE curve_id IN :cids"
                            ).bindparams(bindparam("cids", expanding=True)),
                            {"cids": drop_cids},
                        )
                        session.execute(
                            text(
                                "DELETE FROM curves WHERE curve_id IN :cids"
                            ).bindparams(bindparam("cids", expanding=True)),
                            {"cids": drop_cids},
                        )
                    if partial_cids and cleared_depths_list:
                        min_d = float(min(cleared_depths_list)) - 0.01
                        max_d = float(max(cleared_depths_list)) + 0.01
                        cleared_depths_set = set(cleared_depths_list)
                        candidate_rows = session.execute(
                            text(
                                "SELECT curve_data_id, depth FROM curve_data "
                                "WHERE curve_id IN :cids AND depth >= :min_d AND depth <= :max_d"
                            ).bindparams(bindparam("cids", expanding=True)),
                            {"cids": partial_cids, "min_d": min_d, "max_d": max_d},
                        ).fetchall()
                        cd_ids_to_delete = [
                            int(row[0])
                            for row in candidate_rows
                            if row[1] is not None
                            and round(float(row[1]), 4) in cleared_depths_set
                        ]
                        if cd_ids_to_delete:
                            del_stmt = text(
                                "DELETE FROM curve_data WHERE curve_data_id IN :cd_ids"
                            ).bindparams(bindparam("cd_ids", expanding=True))
                            chunk_sz = 900
                            for i in range(0, len(cd_ids_to_delete), chunk_sz):
                                id_chunk = cd_ids_to_delete[i : i + chunk_sz]
                                session.execute(del_stmt, {"cd_ids": id_chunk})
                    session.flush()
            invalidate_well_cache(project_id=project_id, well_name=well_name)
            _merged_data_cache[f"{project_id}_{well_name}_0.16"] = (
                time.time() + 1e-6,
                updated_full.copy(),
            )

        if set(dropped_curves) & {"PHIT_SAND", "VSH_LAM", "RT_MOD"}:
            _record_well_model_config(
                project_id,
                well_name,
                {"thomas_stieber_enabled": False},
                persist_db=bool(req.save),
            )

        return {
            "well_name": well_name,
            "scope": scope_norm,
            "zones": valid_zones,
            "cleared_curves": present_targets,
            "dropped_curves": dropped_curves,
            "cleared_rows": cleared_row_count,
            "saved": req.save,
            "stats": remaining_stats,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to clear calculated curves: {e}"
        ) from e
