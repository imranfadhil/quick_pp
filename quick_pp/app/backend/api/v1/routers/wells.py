"""Modular v1 Wells & Columnar Apache Parquet Curve Router."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedWellContext,
    require_well_read_access,
    require_well_write_access,
)
from quick_pp.app.backend.services.database import _get_merged_dataframe_sync
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.database.parquet_store import get_parquet_curve_store

router = APIRouter(prefix="/wells", tags=["Wells v1"])


@router.post(
    "/projects/{project_id}/wells/{well_name}/parquet/snapshot",
    summary="Snapshot a well's bulk log curves into versioned Apache Parquet storage",
    operation_id="snapshot_well_parquet_v1",
)
def snapshot_well_parquet(
    ctx: AuthorizedWellContext = Depends(require_well_write_access),
) -> Dict[str, Any]:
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
