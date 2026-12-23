"""Service layer for v1 depth-interval preview, deletion/trimming, and Parquet restore.

All depth-unit conversions delegate to ``quick_pp.core.units`` via
``quick_pp.core.depth_interval`` so unrecognized units raise structured RFC 7807
errors rather than silently assuming metres or feet.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import and_, delete, or_
from sqlalchemy.orm.attributes import flag_modified

from quick_pp.app.backend.services.database import (
    _ephemeral_wells,
    _get_merged_dataframe_sync,
    invalidate_well_cache,
    is_demo_mode,
)
from quick_pp.app.backend.services.workspace import (
    _sync_well_curve_provenance_and_staleness,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.core.depth_interval import (
    DepthIntervalCondition,
    build_depth_interval_mask,
    depth_matches_condition,
    detect_stray_depth_islands,
    resolve_depth_interval_bounds_m,
)
from quick_pp.core.errors import InsufficientDataError, PhysicalBoundsError
from quick_pp.database import models as db_models
from quick_pp.database.parquet_store import get_parquet_curve_store

DepthIntervalMode = Literal["nullify_curves", "trim_well"]

PROTECTED_COLUMNS = frozenset({"DEPTH", "DEPT", "WELL_NAME", "ZONES", "TOP_NAME"})
# Ephemeral demo-mode in-memory pre-trim snapshots: (project_id, well_id) -> {version: df}
_DEMO_SNAPSHOTS: Dict[Tuple[int, int], Dict[int, pd.DataFrame]] = {}
_DEMO_SNAPSHOT_META: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}


def _sql_depth_predicate(
    column: Any,
    condition: DepthIntervalCondition,
    top_m: Optional[float],
    bottom_m: Optional[float],
    *,
    inclusive: bool = False,
) -> Any:
    """Build a parameterized SQLAlchemy filter expression for ``column``."""
    if condition == "below":
        if top_m is None:
            raise PhysicalBoundsError("Condition 'below' requires top_depth.")
        return column >= top_m if inclusive else column > top_m
    if condition == "above":
        if bottom_m is None:
            raise PhysicalBoundsError("Condition 'above' requires bottom_depth.")
        return column <= bottom_m if inclusive else column < bottom_m
    if condition == "between":
        if top_m is None or bottom_m is None:
            raise PhysicalBoundsError(
                "Condition 'between' requires top_depth and bottom_depth."
            )
        return and_(column >= top_m, column <= bottom_m)
    if condition == "outside":
        if top_m is None or bottom_m is None:
            raise PhysicalBoundsError(
                "Condition 'outside' requires top_depth and bottom_depth."
            )
        return or_(column < top_m, column > bottom_m)
    raise PhysicalBoundsError(f"Unsupported condition: {condition}")


def _interval_matches_condition(
    rec_top: float,
    rec_bottom: Optional[float],
    condition: DepthIntervalCondition,
    top_m: Optional[float],
    bottom_m: Optional[float],
    *,
    inclusive: bool = False,
) -> bool:
    """Return True if a point or interval ancillary record overlaps the targeted region."""
    bot = rec_bottom if rec_bottom is not None else rec_top
    lo, hi = (rec_top, bot) if rec_top <= bot else (bot, rec_top)
    if depth_matches_condition(lo, condition, top_m, bottom_m, inclusive=inclusive):
        return True
    if depth_matches_condition(hi, condition, top_m, bottom_m, inclusive=inclusive):
        return True
    # Interval straddles a 'between' window
    if (
        condition == "between"
        and top_m is not None
        and bottom_m is not None
        and lo <= top_m
        and hi >= bottom_m
    ):
        return True
    return False


def _get_stored_curve_mnemonics(well_id: int) -> Optional[set[str]]:
    """Return the uppercase set of real DB ORMCurve mnemonics for a well (None in demo mode)."""
    if is_demo_mode():
        return None
    with get_db() as session:
        rows = (
            session.query(db_models.Curve.mnemonic)
            .filter(db_models.Curve.well_id == well_id)
            .all()
        )
        return {str(r[0]).strip().upper() for r in rows if r[0]}


def _resolve_target_curves(
    df: pd.DataFrame,
    mode: DepthIntervalMode,
    curves: Optional[Sequence[str]],
    include_ori_backups: bool,
    *,
    stored_mnemonics: Optional[set[str]] = None,
) -> List[str]:
    """Resolve the concrete list of DataFrame column names targeted for deletion."""
    col_map = {str(c).strip().upper(): str(c) for c in df.columns}
    available = [
        up
        for up in col_map
        if up not in PROTECTED_COLUMNS
        and (stored_mnemonics is None or up in stored_mnemonics)
    ]

    if mode == "trim_well":
        if include_ori_backups:
            return sorted(available)
        return sorted(c for c in available if not c.endswith("_ORI"))

    # mode == "nullify_curves"
    requested = [str(c).strip().upper() for c in (curves or []) if str(c).strip()]
    if not requested:
        raise PhysicalBoundsError(
            "Select at least one curve when mode is 'nullify_curves'.",
            context={"mode": mode},
        )
    invalid_protected = [c for c in requested if c in PROTECTED_COLUMNS]
    if invalid_protected:
        raise PhysicalBoundsError(
            f"Cannot nullify protected column(s): {', '.join(invalid_protected)}.",
            context={"protected_columns": invalid_protected},
        )
    matched: List[str] = []
    missing: List[str] = []
    for c in requested:
        if c in col_map:
            if c not in matched:
                matched.append(c)
            if include_ori_backups and not c.endswith("_ORI"):
                ori = f"{c}_ORI"
                if ori in col_map and ori not in matched:
                    matched.append(ori)
        else:
            missing.append(c)
    if not matched:
        raise PhysicalBoundsError(
            f"Requested curve(s) not found in well: {', '.join(missing)}.",
            context={"missing_curves": missing},
        )
    return sorted(matched)


def _compute_active_depth_bounds(
    depths: np.ndarray,
    col_valid_masks: Dict[str, np.ndarray],
    *,
    include_ori: bool = False,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute min/max finite depth across curves with at least one valid sample."""
    combined = np.zeros(depths.shape, dtype=bool)
    for col, mask in col_valid_masks.items():
        if not include_ori and col.endswith("_ORI"):
            continue
        combined |= mask
    active_depths = depths[combined & np.isfinite(depths)]
    if active_depths.size == 0:
        return None, None
    return float(np.min(active_depths)), float(np.max(active_depths))


def _scan_ancillary_in_interval(
    well_id: int,
    condition: DepthIntervalCondition,
    top_m: Optional[float],
    bottom_m: Optional[float],
    *,
    inclusive: bool = False,
) -> Dict[str, Any]:
    """Count ancillary records falling inside the targeted deletion interval."""
    counts: Dict[str, int] = {
        "formation_tops": 0,
        "core_samples": 0,
        "pressure_tests": 0,
        "fluid_contacts": 0,
        "perforations": 0,
        "mud_gas_peaks": 0,
        "hole_sections": 0,
        "survey_points": 0,
    }
    examples: Dict[str, List[str]] = {
        "formation_tops": [],
        "fluid_contacts": [],
    }
    if is_demo_mode():
        return {"counts": counts, "total": 0, "prunable_total": 0, "examples": examples}

    with get_db() as session:
        for top in (
            session.query(db_models.FormationTop)
            .filter(db_models.FormationTop.well_id == well_id)
            .all()
        ):
            if depth_matches_condition(
                float(top.depth), condition, top_m, bottom_m, inclusive=inclusive
            ):
                counts["formation_tops"] += 1
                if len(examples["formation_tops"]) < 5:
                    examples["formation_tops"].append(str(top.name))

        for sample in (
            session.query(db_models.CoreSample)
            .filter(db_models.CoreSample.well_id == well_id)
            .all()
        ):
            if depth_matches_condition(
                float(sample.depth), condition, top_m, bottom_m, inclusive=inclusive
            ):
                counts["core_samples"] += 1

        for pt in (
            session.query(db_models.PressureTest)
            .filter(db_models.PressureTest.well_id == well_id)
            .all()
        ):
            if depth_matches_condition(
                float(pt.depth), condition, top_m, bottom_m, inclusive=inclusive
            ):
                counts["pressure_tests"] += 1

        for fc in (
            session.query(db_models.FluidContact)
            .filter(db_models.FluidContact.well_id == well_id)
            .all()
        ):
            if depth_matches_condition(
                float(fc.depth), condition, top_m, bottom_m, inclusive=inclusive
            ):
                counts["fluid_contacts"] += 1
                if len(examples["fluid_contacts"]) < 5:
                    examples["fluid_contacts"].append(str(fc.name))

        for perf in (
            session.query(db_models.Perforation)
            .filter(db_models.Perforation.well_id == well_id)
            .all()
        ):
            if _interval_matches_condition(
                float(perf.top),
                float(perf.bottom),
                condition,
                top_m,
                bottom_m,
                inclusive=inclusive,
            ):
                counts["perforations"] += 1

        for peak in (
            session.query(db_models.MudGasPeak)
            .filter(db_models.MudGasPeak.well_id == well_id)
            .all()
        ):
            if _interval_matches_condition(
                float(peak.depth),
                float(peak.depth_bottom) if peak.depth_bottom is not None else None,
                condition,
                top_m,
                bottom_m,
                inclusive=inclusive,
            ):
                counts["mud_gas_peaks"] += 1

        for hs in (
            session.query(db_models.HoleSection)
            .filter(db_models.HoleSection.well_id == well_id)
            .all()
        ):
            if _interval_matches_condition(
                float(hs.top),
                float(hs.bottom),
                condition,
                top_m,
                bottom_m,
                inclusive=inclusive,
            ):
                counts["hole_sections"] += 1

        for sv in (
            session.query(db_models.WellSurvey)
            .filter(db_models.WellSurvey.well_id == well_id)
            .all()
        ):
            if depth_matches_condition(
                float(sv.md), condition, top_m, bottom_m, inclusive=inclusive
            ):
                counts["survey_points"] += 1

    prunable_total = (
        counts["formation_tops"]
        + counts["core_samples"]
        + counts["pressure_tests"]
        + counts["fluid_contacts"]
        + counts["perforations"]
        + counts["mud_gas_peaks"]
    )
    total = prunable_total + counts["hole_sections"] + counts["survey_points"]
    return {
        "counts": counts,
        "total": total,
        "prunable_total": prunable_total,
        "examples": examples,
    }


def list_depth_snapshots(project_id: int, well_id: int) -> List[Dict[str, Any]]:
    """Return available pre-trim snapshots with metadata for a well."""
    if is_demo_mode():
        return list(_DEMO_SNAPSHOT_META.get((project_id, well_id), []))

    store = get_parquet_curve_store()
    disk_versions = set(store.list_versions(project_id, well_id))
    meta_by_ver: Dict[int, Dict[str, Any]] = {}

    with get_db() as session:
        well = (
            session.query(db_models.Well)
            .filter(db_models.Well.well_id == well_id)
            .first()
        )
        cfg = (
            dict(well.config_data)
            if well and isinstance(well.config_data, dict)
            else {}
        )
        stored_list = cfg.get("depth_trim_snapshots", [])
        if isinstance(stored_list, list):
            for entry in stored_list:
                if isinstance(entry, dict) and entry.get("curve_version") is not None:
                    v = int(entry["curve_version"])
                    if v in disk_versions:
                        meta_by_ver[v] = dict(entry)

    out: List[Dict[str, Any]] = []
    for ver in sorted(disk_versions, reverse=True):
        if ver in meta_by_ver:
            out.append(meta_by_ver[ver])
        else:
            out.append(
                {
                    "curve_version": ver,
                    "created_at": None,
                    "mode": "snapshot",
                    "summary": f"Parquet snapshot v{ver}",
                }
            )
    return out


def preview_depth_interval(
    project_id: int,
    well_id: int,
    well_name: str,
    *,
    mode: DepthIntervalMode,
    condition: DepthIntervalCondition,
    top_depth: Optional[float] = None,
    bottom_depth: Optional[float] = None,
    depth_unit: str = "m",
    inclusive: bool = False,
    curves: Optional[Sequence[str]] = None,
    include_ori_backups: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute a deterministic dry-run impact preview for a depth-interval delete/trim."""
    top_m, bottom_m = resolve_depth_interval_bounds_m(
        condition,
        top_depth=top_depth,
        bottom_depth=bottom_depth,
        depth_unit=depth_unit,
    )
    df = _get_merged_dataframe_sync(project_id, well_name)
    if df is None or df.empty or "DEPTH" not in df.columns:
        raise InsufficientDataError(
            f"No log curves found for well '{well_name}'.",
            context={"project_id": project_id, "well_name": well_name},
        )

    eff_include_ori = (
        bool(include_ori_backups)
        if include_ori_backups is not None
        else (mode == "trim_well")
    )
    stored_mnemonics = _get_stored_curve_mnemonics(well_id)
    target_curves = _resolve_target_curves(
        df, mode, curves, eff_include_ori, stored_mnemonics=stored_mnemonics
    )
    target_set = set(target_curves)

    depths = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=np.float64)
    del_mask = build_depth_interval_mask(
        depths, condition, top_m, bottom_m, inclusive=inclusive
    )

    col_map = {str(c).strip().upper(): str(c) for c in df.columns}
    old_valid_by_col: Dict[str, np.ndarray] = {}
    new_valid_by_col: Dict[str, np.ndarray] = {}
    numeric_curves_for_islands: Dict[str, np.ndarray] = {}
    affected_curves: List[Dict[str, Any]] = []
    total_samples_removed = 0

    for col_up, raw_col in col_map.items():
        if col_up in PROTECTED_COLUMNS:
            continue
        if stored_mnemonics is not None and col_up not in stored_mnemonics:
            continue
        series = df[raw_col]
        if pd.api.types.is_numeric_dtype(series):
            arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            valid = np.isfinite(arr)
            if not col_up.endswith("_ORI"):
                numeric_curves_for_islands[col_up] = arr
        else:
            valid = series.notna().to_numpy(dtype=bool)

        old_valid_by_col[col_up] = valid
        if col_up in target_set:
            removed_mask = valid & del_mask
            rem_count = int(np.sum(removed_mask))
            kept_mask = valid & (~del_mask)
            new_valid_by_col[col_up] = kept_mask
            if rem_count > 0:
                total_samples_removed += rem_count
                old_d = depths[valid & np.isfinite(depths)]
                new_d = depths[kept_mask & np.isfinite(depths)]
                affected_curves.append(
                    {
                        "curve": col_up,
                        "samples_removed": rem_count,
                        "remaining_samples": int(np.sum(kept_mask)),
                        "old_top_m": float(np.min(old_d)) if old_d.size else None,
                        "old_bottom_m": float(np.max(old_d)) if old_d.size else None,
                        "new_top_m": float(np.min(new_d)) if new_d.size else None,
                        "new_bottom_m": float(np.max(new_d)) if new_d.size else None,
                    }
                )
        else:
            new_valid_by_col[col_up] = valid

    affected_curves.sort(key=lambda r: (-r["samples_removed"], r["curve"]))

    prev_min_m, prev_max_m = _compute_active_depth_bounds(
        depths, old_valid_by_col, include_ori=False
    )
    new_min_m, new_max_m = _compute_active_depth_bounds(
        depths, new_valid_by_col, include_ori=False
    )
    prev_all_min_m, prev_all_max_m = _compute_active_depth_bounds(
        depths, old_valid_by_col, include_ori=True
    )
    new_all_min_m, new_all_max_m = _compute_active_depth_bounds(
        depths, new_valid_by_col, include_ori=True
    )

    old_any_row = np.zeros(depths.shape, dtype=bool)
    new_any_row = np.zeros(depths.shape, dtype=bool)
    for col_up in old_valid_by_col:
        old_any_row |= old_valid_by_col[col_up]
        new_any_row |= new_valid_by_col[col_up]
    rows_removed = int(np.sum(old_any_row & (~new_any_row)))
    remaining_rows = int(np.sum(new_any_row))
    would_empty_well = remaining_rows == 0

    ancillary = _scan_ancillary_in_interval(
        well_id, condition, top_m, bottom_m, inclusive=inclusive
    )
    stray_islands = detect_stray_depth_islands(depths, numeric_curves_for_islands)

    return {
        "project_id": project_id,
        "well_id": well_id,
        "well_name": well_name,
        "mode": mode,
        "condition": condition,
        "inclusive": inclusive,
        "resolved_bounds_m": {"top_m": top_m, "bottom_m": bottom_m},
        "include_ori_backups": eff_include_ori,
        "target_curves_count": len(target_curves),
        "affected_curves": affected_curves,
        "total_samples_removed": total_samples_removed,
        "rows_removed": rows_removed,
        "remaining_rows": remaining_rows,
        "would_empty_well": would_empty_well,
        "previous_range_m": {
            "min": prev_min_m,
            "max": prev_max_m,
            "all_curves_min": prev_all_min_m,
            "all_curves_max": prev_all_max_m,
        },
        "new_range_m": {
            "min": new_min_m,
            "max": new_max_m,
            "all_curves_min": new_all_min_m,
            "all_curves_max": new_all_max_m,
        },
        "ancillary_in_interval": ancillary,
        "stray_islands": stray_islands,
        "existing_snapshots": list_depth_snapshots(project_id, well_id),
    }


def apply_depth_interval(
    project_id: int,
    well_id: int,
    well_name: str,
    *,
    mode: DepthIntervalMode,
    condition: DepthIntervalCondition,
    top_depth: Optional[float] = None,
    bottom_depth: Optional[float] = None,
    depth_unit: str = "m",
    inclusive: bool = False,
    curves: Optional[Sequence[str]] = None,
    include_ori_backups: Optional[bool] = None,
    snapshot_before_delete: bool = True,
    prune_ancillary: bool = False,
    confirm: bool = False,
) -> Dict[str, Any]:
    """Execute depth-interval deletion/trimming with pre-delete Parquet snapshot & lineage sync."""
    if not confirm:
        raise PhysicalBoundsError(
            "Explicit confirmation ('confirm: true') is required before deleting depth-interval data.",
            context={"confirm": False},
        )

    preview = preview_depth_interval(
        project_id,
        well_id,
        well_name,
        mode=mode,
        condition=condition,
        top_depth=top_depth,
        bottom_depth=bottom_depth,
        depth_unit=depth_unit,
        inclusive=inclusive,
        curves=curves,
        include_ori_backups=include_ori_backups,
    )

    if preview["would_empty_well"]:
        raise PhysicalBoundsError(
            "The specified interval would delete all remaining curve data in the well. "
            "Adjust the depth bounds or delete the well explicitly if intended.",
            context={
                "mode": mode,
                "condition": condition,
                "resolved_bounds_m": preview["resolved_bounds_m"],
            },
        )

    if preview["total_samples_removed"] == 0:
        return {
            **preview,
            "applied": False,
            "snapshot_version": None,
            "ancillary_pruned": {},
            "stale_curves": [],
            "message": "No curve samples matched the specified depth interval.",
        }

    top_m = preview["resolved_bounds_m"]["top_m"]
    bottom_m = preview["resolved_bounds_m"]["bottom_m"]
    affected_curve_names = [row["curve"] for row in preview["affected_curves"]]
    affected_set = set(affected_curve_names)

    full_df = _get_merged_dataframe_sync(project_id, well_name)
    stored_mnemonics = _get_stored_curve_mnemonics(well_id)
    if stored_mnemonics is not None:
        keep_snap_cols = [
            c
            for c in full_df.columns
            if str(c).strip().upper() == "DEPTH"
            or (
                str(c).strip().upper() in stored_mnemonics
                and str(c).strip().upper() not in PROTECTED_COLUMNS
            )
        ]
        snap_source_df = full_df[keep_snap_cols].copy()
    else:
        snap_source_df = full_df.copy()

    snapshot_version: Optional[int] = None
    now_iso = datetime.now(timezone.utc).isoformat()
    snapshot_record: Optional[Dict[str, Any]] = None

    if snapshot_before_delete:
        if is_demo_mode():
            key = (project_id, well_id)
            vers = _DEMO_SNAPSHOTS.setdefault(key, {})
            snapshot_version = (max(vers.keys()) + 1) if vers else 1
            vers[snapshot_version] = snap_source_df.copy()
        else:
            store = get_parquet_curve_store()
            meta = store.write_well_curves(project_id, well_id, snap_source_df)
            snapshot_version = int(meta.curve_version)

        snapshot_record = {
            "curve_version": snapshot_version,
            "created_at": now_iso,
            "mode": mode,
            "condition": condition,
            "top_m": top_m,
            "bottom_m": bottom_m,
            "removed_samples": int(preview["total_samples_removed"]),
            "affected_curves": affected_curve_names[:25],
            "affected_curve_count": len(affected_curve_names),
            "previous_range_m": {
                "min": preview["previous_range_m"]["min"],
                "max": preview["previous_range_m"]["max"],
            },
            "new_range_m": {
                "min": preview["new_range_m"]["min"],
                "max": preview["new_range_m"]["max"],
            },
        }

    ancillary_pruned: Dict[str, int] = {}

    if is_demo_mode():
        df_mut = full_df.copy()
        depths = pd.to_numeric(df_mut["DEPTH"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        del_mask = build_depth_interval_mask(
            depths, condition, top_m, bottom_m, inclusive=inclusive
        )
        for col in df_mut.columns:
            if str(col).strip().upper() in affected_set:
                df_mut.loc[del_mask, col] = np.nan
        # Drop completely empty rows across all non-protected columns
        data_cols = [
            c for c in df_mut.columns if str(c).strip().upper() not in PROTECTED_COLUMNS
        ]
        if data_cols:
            keep_rows = df_mut[data_cols].notna().any(axis=1)
            df_mut = df_mut.loc[keep_rows].reset_index(drop=True)
        _ephemeral_wells.setdefault(project_id, {})[well_name] = df_mut
        if snapshot_record is not None:
            hist = _DEMO_SNAPSHOT_META.setdefault((project_id, well_id), [])
            hist.append(snapshot_record)
            _DEMO_SNAPSHOT_META[(project_id, well_id)] = hist[-20:]
        invalidate_well_cache(project_id=project_id, well_name=well_name)
    else:
        with get_db() as session:
            well = (
                session.query(db_models.Well)
                .filter(db_models.Well.well_id == well_id)
                .first()
            )
            if well is None:
                raise InsufficientDataError(f"Well '{well_name}' not found.")

            target_curves = [
                c
                for c in well.curves
                if str(c.mnemonic).strip().upper() in affected_set
            ]
            target_curve_ids = [int(c.curve_id) for c in target_curves]
            if target_curve_ids:
                depth_pred = _sql_depth_predicate(
                    db_models.CurveData.depth,
                    condition,
                    top_m,
                    bottom_m,
                    inclusive=inclusive,
                )
                session.execute(
                    delete(db_models.CurveData).where(
                        db_models.CurveData.curve_id.in_(target_curve_ids),
                        depth_pred,
                    )
                )
                now_utc = datetime.now(timezone.utc)
                for curve in target_curves:
                    curve.version = int(getattr(curve, "version", 0) or 0) + 1
                    curve.updated_at_utc = now_utc

            if prune_ancillary:
                # Never auto-delete WellSurvey or HoleSection (TVDSS / borehole context)
                ancillary_pruned = _prune_non_survey_ancillary(
                    session, well_id, condition, top_m, bottom_m, inclusive=inclusive
                )

            # Update well config_data (snapshot ledger + clamp working depth filter)
            cfg = dict(well.config_data) if isinstance(well.config_data, dict) else {}
            if snapshot_record is not None:
                snaps = list(cfg.get("depth_trim_snapshots", []))
                snaps.append(snapshot_record)
                cfg["depth_trim_snapshots"] = snaps[-20:]

            new_min_m = preview["new_range_m"]["min"]
            new_max_m = preview["new_range_m"]["max"]
            if new_min_m is not None and new_max_m is not None:
                fmin = cfg.get("focus_min_depth")
                fmax = cfg.get("focus_max_depth")
                if isinstance(fmin, (int, float)) or isinstance(fmax, (int, float)):
                    c_min = (
                        max(float(fmin), new_min_m)
                        if isinstance(fmin, (int, float))
                        else new_min_m
                    )
                    c_max = (
                        min(float(fmax), new_max_m)
                        if isinstance(fmax, (int, float))
                        else new_max_m
                    )
                    if c_min >= c_max or (
                        abs(c_min - new_min_m) < 0.05 and abs(c_max - new_max_m) < 0.05
                    ):
                        cfg.pop("focus_min_depth", None)
                        cfg.pop("focus_max_depth", None)
                    else:
                        cfg["focus_min_depth"] = c_min
                        cfg["focus_max_depth"] = c_max

            well.config_data = cfg
            flag_modified(well, "config_data")

            # Record effective depth range in header_data without mutating raw LAS start/stop
            hdr = dict(well.header_data) if isinstance(well.header_data, dict) else {}
            if new_min_m is not None and new_max_m is not None:
                hdr["effective_start_depth_m"] = new_min_m
                hdr["effective_stop_depth_m"] = new_max_m
            well.header_data = hdr
            flag_modified(well, "header_data")
            session.commit()

        get_parquet_curve_store().invalidate_read_cache(project_id, well_id)
        invalidate_well_cache(project_id=project_id, well_name=well_name)

    non_ori_affected = [c for c in affected_curve_names if not c.endswith("_ORI")]
    prov_view, stale_names, _warnings = _sync_well_curve_provenance_and_staleness(
        project_id,
        well_name,
        changed_curves=non_ori_affected,
        persist=True,
    )

    return {
        **preview,
        "applied": True,
        "snapshot_version": snapshot_version,
        "ancillary_pruned": ancillary_pruned,
        "stale_curves": stale_names,
        "curve_provenance": prov_view,
        "existing_snapshots": list_depth_snapshots(project_id, well_id),
        "message": (
            f"Removed {preview['total_samples_removed']:,} samples across "
            f"{len(affected_curve_names)} curve(s)."
        ),
    }


def _prune_non_survey_ancillary(
    session: Any,
    well_id: int,
    condition: DepthIntervalCondition,
    top_m: Optional[float],
    bottom_m: Optional[float],
    *,
    inclusive: bool = False,
) -> Dict[str, int]:
    """Delete opted-in non-survey ancillary rows inside the targeted deletion interval."""
    pruned: Dict[str, int] = {
        "formation_tops": 0,
        "core_samples": 0,
        "pressure_tests": 0,
        "fluid_contacts": 0,
        "perforations": 0,
        "mud_gas_peaks": 0,
    }
    point_models = [
        ("formation_tops", db_models.FormationTop),
        ("core_samples", db_models.CoreSample),
        ("pressure_tests", db_models.PressureTest),
        ("fluid_contacts", db_models.FluidContact),
    ]
    for key, model_cls in point_models:
        rows = session.query(model_cls).filter(model_cls.well_id == well_id).all()
        for row in rows:
            if depth_matches_condition(
                float(row.depth), condition, top_m, bottom_m, inclusive=inclusive
            ):
                session.delete(row)
                pruned[key] += 1

    for perf in (
        session.query(db_models.Perforation)
        .filter(db_models.Perforation.well_id == well_id)
        .all()
    ):
        if _interval_matches_condition(
            float(perf.top),
            float(perf.bottom),
            condition,
            top_m,
            bottom_m,
            inclusive=inclusive,
        ):
            session.delete(perf)
            pruned["perforations"] += 1

    for peak in (
        session.query(db_models.MudGasPeak)
        .filter(db_models.MudGasPeak.well_id == well_id)
        .all()
    ):
        if _interval_matches_condition(
            float(peak.depth),
            float(peak.depth_bottom) if peak.depth_bottom is not None else None,
            condition,
            top_m,
            bottom_m,
            inclusive=inclusive,
        ):
            session.delete(peak)
            pruned["mud_gas_peaks"] += 1

    return pruned


def restore_depth_snapshot(
    project_id: int,
    well_id: int,
    well_name: str,
    *,
    curve_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Restore a well's curves from a versioned pre-trim Parquet snapshot."""
    if is_demo_mode():
        vers = _DEMO_SNAPSHOTS.get((project_id, well_id), {})
        if not vers:
            raise InsufficientDataError(
                f"No pre-trim snapshots available for well '{well_name}'."
            )
        used_ver = curve_version if curve_version is not None else max(vers.keys())
        if used_ver not in vers:
            raise InsufficientDataError(
                f"Snapshot v{used_ver} not found for well '{well_name}'."
            )
        snap_df = vers[used_ver].copy()
        _ephemeral_wells.setdefault(project_id, {})[well_name] = snap_df
        invalidate_well_cache(project_id=project_id, well_name=well_name)
        restored_cols = [
            str(c).strip().upper()
            for c in snap_df.columns
            if str(c).strip().upper() not in PROTECTED_COLUMNS
        ]
        return {
            "project_id": project_id,
            "well_id": well_id,
            "well_name": well_name,
            "restored_version": used_ver,
            "row_count": int(len(snap_df)),
            "restored_curves": restored_cols,
            "message": f"Restored well '{well_name}' from snapshot v{used_ver}.",
        }

    store = get_parquet_curve_store()
    versions = store.list_versions(project_id, well_id)
    if not versions:
        raise InsufficientDataError(
            f"No Parquet snapshots stored for well '{well_name}'."
        )
    used_ver = int(curve_version) if curve_version is not None else versions[-1]
    try:
        snap_df = store.read_well_curves(project_id, well_id, curve_version=used_ver)
    except FileNotFoundError as exc:
        raise InsufficientDataError(str(exc)) from exc

    if snap_df.empty or "DEPTH" not in snap_df.columns:
        raise InsufficientDataError(
            f"Snapshot v{used_ver} for well '{well_name}' contains no depth data."
        )

    depths = pd.to_numeric(snap_df["DEPTH"], errors="coerce").to_numpy(dtype=np.float64)
    restored_cols: List[str] = []

    with get_db() as session:
        well = (
            session.query(db_models.Well)
            .filter(db_models.Well.well_id == well_id)
            .first()
        )
        if well is None:
            raise InsufficientDataError(f"Well '{well_name}' not found.")

        existing_curves = {str(c.mnemonic).strip().upper(): c for c in well.curves}
        for raw_col in snap_df.columns:
            col_up = str(raw_col).strip().upper()
            if col_up in PROTECTED_COLUMNS:
                continue
            series = snap_df[raw_col]
            is_num = pd.api.types.is_numeric_dtype(series)
            data_type = "numeric" if is_num else "text"

            orm_curve = existing_curves.get(col_up)
            if orm_curve is None:
                orm_curve = db_models.Curve(
                    well_id=well_id, mnemonic=col_up, data_type=data_type
                )
                session.add(orm_curve)
                session.flush()
                existing_curves[col_up] = orm_curve
            else:
                orm_curve.data_type = data_type
                session.execute(
                    delete(db_models.CurveData).where(
                        db_models.CurveData.curve_id == orm_curve.curve_id
                    )
                )

            rows_to_insert: List[Dict[str, Any]] = []
            seen_depths: set[float] = set()
            if is_num:
                vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
                for d_val, v_val in zip(depths, vals, strict=True):
                    if not (np.isfinite(d_val) and np.isfinite(v_val)):
                        continue
                    d_f = float(d_val)
                    if d_f in seen_depths:
                        continue
                    seen_depths.add(d_f)
                    rows_to_insert.append(
                        {
                            "curve_id": int(orm_curve.curve_id),
                            "depth": d_f,
                            "value_numeric": float(v_val),
                            "value_text": None,
                        }
                    )
            else:
                for d_val, v_val in zip(depths, series.tolist(), strict=True):
                    if not np.isfinite(d_val) or v_val is None or pd.isna(v_val):
                        continue
                    d_f = float(d_val)
                    if d_f in seen_depths:
                        continue
                    seen_depths.add(d_f)
                    rows_to_insert.append(
                        {
                            "curve_id": int(orm_curve.curve_id),
                            "depth": d_f,
                            "value_numeric": None,
                            "value_text": str(v_val),
                        }
                    )

            if rows_to_insert:
                session.bulk_insert_mappings(db_models.CurveData, rows_to_insert)
            orm_curve.version = int(getattr(orm_curve, "version", 0) or 0) + 1
            orm_curve.updated_at_utc = datetime.now(timezone.utc)
            restored_cols.append(col_up)

        finite_d = depths[np.isfinite(depths)]
        hdr = dict(well.header_data) if isinstance(well.header_data, dict) else {}
        if finite_d.size > 0:
            hdr["effective_start_depth_m"] = float(np.min(finite_d))
            hdr["effective_stop_depth_m"] = float(np.max(finite_d))
        well.header_data = hdr
        flag_modified(well, "header_data")
        session.commit()

    get_parquet_curve_store().invalidate_read_cache(project_id, well_id)
    invalidate_well_cache(project_id=project_id, well_name=well_name)
    non_ori = [c for c in restored_cols if not c.endswith("_ORI")]
    _sync_well_curve_provenance_and_staleness(
        project_id, well_name, changed_curves=non_ori, persist=True
    )

    return {
        "project_id": project_id,
        "well_id": well_id,
        "well_name": well_name,
        "restored_version": used_ver,
        "row_count": int(len(snap_df)),
        "restored_curves": sorted(restored_cols),
        "message": f"Restored well '{well_name}' from Parquet snapshot v{used_ver}.",
    }
