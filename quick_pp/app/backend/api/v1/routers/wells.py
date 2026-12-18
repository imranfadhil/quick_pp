"""Modular v1 Wells, Columnar Apache Parquet & Depth-Interval Router."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedWellContext,
    require_well_read_access,
    require_well_write_access,
)
from quick_pp.app.backend.api.v1.depth_interval_service import (
    apply_depth_interval,
    list_depth_snapshots,
    preview_depth_interval,
    restore_depth_snapshot,
)
from quick_pp.app.backend.services.database import _get_merged_dataframe_sync
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.database.parquet_store import get_parquet_curve_store

router = APIRouter(prefix="/wells", tags=["Wells v1"])


class DepthIntervalPreviewRequest(BaseModel):
    """Dry-run impact request for depth-interval nullification or well trimming."""

    mode: Literal["nullify_curves", "trim_well"] = Field(
        default="trim_well",
        description="nullify_curves removes samples from selected curves; trim_well crops all curves on the well depth grid",
    )
    condition: Literal["below", "above", "between", "outside"] = Field(
        default="below",
        description="Interval rule: below (> top_depth), above (< bottom_depth), between [top, bottom], or outside [top, bottom]",
    )
    top_depth: Optional[float] = Field(
        default=None,
        description="Upper/cutoff depth in depth_unit (required for below, between, outside)",
    )
    bottom_depth: Optional[float] = Field(
        default=None,
        description="Lower/cutoff depth in depth_unit (required for above, between, outside)",
    )
    depth_unit: str = Field(
        default="m",
        min_length=1,
        description="Explicit depth unit validated via Energistics UoM registry (e.g. 'm', 'ft')",
    )
    inclusive: bool = Field(
        default=False,
        description="Include exact boundary depth for 'below' (>=) / 'above' (<=) rules",
    )
    curves: Optional[List[str]] = Field(
        default=None,
        description="Target curve mnemonics when mode='nullify_curves'",
    )
    include_ori_backups: Optional[bool] = Field(
        default=None,
        description="Whether to also remove matching depths from *_ORI backup curves (defaults true for trim_well, false for nullify_curves)",
    )


class DepthIntervalApplyRequest(DepthIntervalPreviewRequest):
    """Confirmed mutation request for depth-interval nullification or well trimming."""

    snapshot_before_delete: bool = Field(
        default=True,
        description="Write a versioned pre-delete Apache Parquet snapshot before mutating curve_data",
    )
    prune_ancillary: bool = Field(
        default=False,
        description="Opt-in: also delete non-survey ancillary records (tops, core, pressure, contacts, perfs, mud gas) inside the interval",
    )
    confirm: bool = Field(
        default=False,
        description="Explicit destructive-action confirmation gate (must be true)",
    )


class DepthSnapshotRestoreRequest(BaseModel):
    """Restore a well's curves from a versioned pre-trim Parquet snapshot."""

    curve_version: Optional[int] = Field(
        default=None,
        ge=1,
        description="Snapshot version to restore (defaults to latest snapshot)",
    )


@router.post(
    "/projects/{project_id}/wells/{well_name}/parquet/snapshot",
    summary="Snapshot a well's bulk log curves into versioned Apache Parquet storage",
    operation_id="snapshot_well_parquet_v1",
)
def snapshot_well_parquet(
    ctx: AuthorizedWellContext = Depends(require_well_write_access),
) -> Dict[str, Any]:
    """Persist the well's merged curve dataframe as a new versioned Parquet snapshot."""
    df = _get_merged_dataframe_sync(ctx.project_id, ctx.well_name)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail="No log curves found for well.")
    store = get_parquet_curve_store()
    meta = store.write_well_curves(ctx.project_id, ctx.well_id, df)
    return {"snapshot": meta.to_dict(), "well_name": ctx.well_name}


@router.get(
    "/projects/{project_id}/wells/{well_name}/parquet",
    summary="Read well curves from columnar Apache Parquet storage with selective column pushdown",
    operation_id="read_well_parquet_v1",
)
def read_well_parquet(
    columns: Optional[List[str]] = Query(
        None, description="Optional column subset for Parquet pushdown"
    ),
    version: Optional[int] = Query(
        None, ge=1, description="Optional snapshot version (latest by default)"
    ),
    ctx: AuthorizedWellContext = Depends(require_well_read_access),
) -> Dict[str, Any]:
    """Read a well's Parquet curve snapshot with optional column pushdown and version selection."""
    store = get_parquet_curve_store()
    versions = store.list_versions(ctx.project_id, ctx.well_id)
    if not versions:
        raise HTTPException(
            status_code=404,
            detail=f"No Parquet snapshots stored for well '{ctx.well_name}'.",
        )
    used_ver = version if version is not None else versions[-1]
    try:
        df = store.read_well_curves(
            ctx.project_id, ctx.well_id, curve_version=used_ver, columns=columns
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    columnar = {col: df[col].tolist() for col in df.columns}
    return sanitize_json_value(
        {
            "project_id": ctx.project_id,
            "well_id": ctx.well_id,
            "well_name": ctx.well_name,
            "curve_version": used_ver,
            "available_versions": versions,
            "row_count": int(len(df)),
            "curves": columnar,
        }
    )


@router.post(
    "/projects/{project_id}/wells/{well_name}/depth-interval/preview",
    summary="Preview impact of deleting or nullifying log data over a depth interval",
    operation_id="preview_well_depth_interval_v1",
)
def preview_well_depth_interval(
    req: DepthIntervalPreviewRequest,
    ctx: AuthorizedWellContext = Depends(require_well_read_access),
) -> Dict[str, Any]:
    """Compute a non-destructive dry-run preview for depth-interval nullification or trimming."""
    result = preview_depth_interval(
        ctx.project_id,
        ctx.well_id,
        ctx.well_name,
        mode=req.mode,
        condition=req.condition,
        top_depth=req.top_depth,
        bottom_depth=req.bottom_depth,
        depth_unit=req.depth_unit,
        inclusive=req.inclusive,
        curves=req.curves,
        include_ori_backups=req.include_ori_backups,
    )
    return sanitize_json_value(result)


@router.post(
    "/projects/{project_id}/wells/{well_name}/depth-interval/apply",
    summary="Delete or nullify well curve data over a depth interval with pre-trim Parquet snapshot",
    operation_id="apply_well_depth_interval_v1",
)
def apply_well_depth_interval(
    req: DepthIntervalApplyRequest,
    ctx: AuthorizedWellContext = Depends(require_well_write_access),
) -> Dict[str, Any]:
    """Apply confirmed depth-interval nullification or well trimming with optional pre-trim snapshot."""
    result = apply_depth_interval(
        ctx.project_id,
        ctx.well_id,
        ctx.well_name,
        mode=req.mode,
        condition=req.condition,
        top_depth=req.top_depth,
        bottom_depth=req.bottom_depth,
        depth_unit=req.depth_unit,
        inclusive=req.inclusive,
        curves=req.curves,
        include_ori_backups=req.include_ori_backups,
        snapshot_before_delete=req.snapshot_before_delete,
        prune_ancillary=req.prune_ancillary,
        confirm=req.confirm,
    )
    return sanitize_json_value(result)


@router.get(
    "/projects/{project_id}/wells/{well_name}/depth-interval/snapshots",
    summary="List available pre-trim Parquet snapshots for a well",
    operation_id="list_well_depth_snapshots_v1",
)
def list_well_depth_snapshots(
    ctx: AuthorizedWellContext = Depends(require_well_read_access),
) -> Dict[str, Any]:
    """List stored pre-trim Parquet snapshots available for restoring the well."""
    return sanitize_json_value(
        {
            "project_id": ctx.project_id,
            "well_id": ctx.well_id,
            "well_name": ctx.well_name,
            "snapshots": list_depth_snapshots(ctx.project_id, ctx.well_id),
        }
    )


@router.post(
    "/projects/{project_id}/wells/{well_name}/depth-interval/restore",
    summary="Restore well curves from a versioned pre-trim Parquet snapshot",
    operation_id="restore_well_depth_snapshot_v1",
)
def restore_well_depth_snapshot(
    req: DepthSnapshotRestoreRequest,
    ctx: AuthorizedWellContext = Depends(require_well_write_access),
) -> Dict[str, Any]:
    """Restore a well's curves from a previously recorded versioned Parquet snapshot."""
    result = restore_depth_snapshot(
        ctx.project_id,
        ctx.well_id,
        ctx.well_name,
        curve_version=req.curve_version,
    )
    return sanitize_json_value(result)
