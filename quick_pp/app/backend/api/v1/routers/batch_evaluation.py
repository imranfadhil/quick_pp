"""Domain v1 Router: Hardened Multi-Well Batch Evaluation.

Provides RBAC-protected endpoints under ``/api/v1/projects/{project_id}/batch-evaluation``:
- Well x Zone availability matrix (including core plug counts)
- Named project-level parameter templates backed by append-only ``ParameterSet``
- Durable Parquet-backed background preview jobs with live progress and cancellation
- Full-resolution before/after profile retrieval and fingerprint-verified apply
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedProjectContext,
    require_project_role,
)
from quick_pp.app.backend.services.batch_preview_store import (
    PREVIEW_ID_RE,
    batch_preview_store,
)
from quick_pp.app.backend.services.workspace import (
    BatchEvaluationApplyRequest,
    BatchEvaluationRequest,
    WorkspaceModuleParamsEntry,
    _batch_evaluate_zone,
    _batch_fingerprint,
    _get_filtered_well_df,
    _resolve_batch_zone_request,
    _save_batch_evaluation,
    dataframe_to_records,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.database import models as db_models

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/projects/{project_id}/batch-evaluation",
    tags=["Multi-Well Batch Evaluation"],
)

_BATCH_TEMPLATE_MODULE = "batch_template"
_PROFILE_BASELINE_COLS = (
    "DEPTH",
    "VCLAY",
    "PHIT",
    "PHIE",
    "PERM",
    "SWT",
    "SWE",
    "CPORE",
    "CPERM",
    "COAL_FLAG",
    "COAL",
    "BADHOLE",
    "BADHOLE_BASE",
    "BAD_HOLE",
    "TIGHT_FLAG",
)


class BatchTemplateCreateRequest(BaseModel):
    """Create a new append-only version of a named batch parameter template."""

    name: str = Field(min_length=1, max_length=120)
    comment: Optional[str] = Field(default=None, max_length=500)
    payload: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Template name must not be blank")
        return cleaned


def _validate_preview_id(preview_id: str) -> str:
    if not PREVIEW_ID_RE.match(preview_id or ""):
        raise HTTPException(status_code=400, detail="Invalid batch preview identifier")
    return preview_id


def _load_manifest_or_404(project_id: int, preview_id: str) -> Dict[str, Any]:
    _validate_preview_id(preview_id)
    manifest = batch_preview_store.read_manifest(project_id, preview_id)
    if manifest is None:
        raise HTTPException(
            status_code=404,
            detail="Preview expired or is unavailable; preview again",
        )
    return manifest


def _serialize_job_status(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return sanitize_json_value(
        {
            "preview_id": manifest["preview_id"],
            "project_id": manifest["project_id"],
            "status": manifest["status"],
            "total": manifest["total"],
            "completed": manifest["completed"],
            "current_well": manifest.get("current_well"),
            "current_zone": manifest.get("current_zone"),
            "cancel_requested": bool(manifest.get("cancel_requested", False)),
            "error": manifest.get("error"),
            "results": manifest.get("results", []),
            "warnings": manifest.get("warnings", []),
            "expires_at": manifest.get("expires_at"),
        }
    )


def _run_batch_preview_job(
    project_id: int,
    preview_id: str,
    req: BatchEvaluationRequest,
) -> None:
    """Worker thread executing preview pairs sequentially into durable Parquet store."""
    pairs = [
        (well_name, zone)
        for well_name in dict.fromkeys(req.well_names)
        for zone in dict.fromkeys(req.zones)
    ]
    try:
        for pair_idx, (well_name, zone) in enumerate(pairs):
            if batch_preview_store.is_cancelled(project_id, preview_id):
                batch_preview_store.update_manifest(
                    project_id,
                    preview_id,
                    status="cancelled",
                    current_well=None,
                    current_zone=None,
                )
                return
            batch_preview_store.update_manifest(
                project_id,
                preview_id,
                current_well=well_name,
                current_zone=zone,
            )
            try:
                result, computed, baseline = _batch_evaluate_zone(
                    project_id, well_name, zone, req
                )
                profile_baseline = baseline.reindex(
                    columns=[
                        c
                        for c in _PROFILE_BASELINE_COLS
                        if c in baseline.columns
                        or c in ("DEPTH", "VCLAY", "PHIT", "PERM", "SWT")
                    ]
                ).copy()
                warnings: List[str] = []
                if result.get("warning"):
                    warnings.append(f"{well_name} / {zone}: {result['warning']}")
                batch_preview_store.save_pair(
                    project_id=project_id,
                    preview_id=preview_id,
                    well_name=well_name,
                    zone=zone,
                    fingerprint=str(result["fingerprint"]),
                    computed=computed,
                    baseline=profile_baseline,
                    result_entry=sanitize_json_value(result),
                    pair_idx=pair_idx,
                    warnings=warnings,
                )
            except HTTPException as exc:
                batch_preview_store.record_pair_error(
                    project_id,
                    preview_id,
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": str(exc.detail),
                    },
                )
            except ValueError as exc:
                batch_preview_store.record_pair_error(
                    project_id,
                    preview_id,
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": str(exc),
                    },
                )
            except Exception:
                logger.exception(
                    "Batch evaluation job %s failed for well %s zone %s",
                    preview_id,
                    well_name,
                    zone,
                )
                batch_preview_store.record_pair_error(
                    project_id,
                    preview_id,
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": "Unexpected evaluation error; see server logs",
                    },
                )
        final_status = (
            "cancelled"
            if batch_preview_store.is_cancelled(project_id, preview_id)
            else "completed"
        )
        batch_preview_store.update_manifest(
            project_id,
            preview_id,
            status=final_status,
            current_well=None,
            current_zone=None,
        )
    except Exception as exc:
        logger.exception("Fatal error in batch preview job %s", preview_id)
        batch_preview_store.update_manifest(
            project_id,
            preview_id,
            status="failed",
            current_well=None,
            current_zone=None,
            error=str(exc),
        )


@router.get("/availability", summary="Well x Zone coverage matrix for batch evaluation")
def get_batch_availability(
    well_names: List[str] = Query(default=[]),
    zones: List[str] = Query(default=[]),
    ctx: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Return sample counts and core plug presence for each requested well/zone pair."""
    matrix: Dict[str, Dict[str, Dict[str, Any]]] = {}
    unique_wells = list(dict.fromkeys(w.strip() for w in well_names if w.strip()))
    unique_zones = list(dict.fromkeys(z.strip() for z in zones if z.strip()))
    for well_name in unique_wells:
        well_entry: Dict[str, Dict[str, Any]] = {}
        for zone in unique_zones:
            try:
                df = _get_filtered_well_df(ctx.project_id, well_name, zones=[zone])
                rows = int(len(df))
                has_core = bool(
                    ("CPORE" in df.columns and df["CPORE"].notna().any())
                    or ("CPERM" in df.columns and df["CPERM"].notna().any())
                )
                well_entry[zone] = {
                    "available": rows > 0,
                    "rows": rows,
                    "has_core": has_core,
                }
            except (HTTPException, ValueError):
                well_entry[zone] = {
                    "available": False,
                    "rows": 0,
                    "has_core": False,
                }
        matrix[well_name] = well_entry
    return {"project_id": ctx.project_id, "matrix": matrix}


@router.get("/templates", summary="List named batch evaluation parameter templates")
def list_batch_templates(
    ctx: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Return the latest append-only version of each named template in this project."""
    with get_db() as session:
        rows = session.scalars(
            select(db_models.ParameterSet)
            .where(
                db_models.ParameterSet.project_id == ctx.project_id,
                db_models.ParameterSet.well_id.is_(None),
                db_models.ParameterSet.module == _BATCH_TEMPLATE_MODULE,
            )
            .order_by(db_models.ParameterSet.ts_utc.desc())
        ).all()
    latest_by_name: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        params = row.params_json if isinstance(row.params_json, dict) else {}
        name = str(params.get("name") or "").strip()
        if not name or name in latest_by_name:
            continue
        latest_by_name[name] = {
            "param_set_id": row.param_set_id,
            "name": name,
            "version": row.version,
            "comment": row.comment,
            "ts_utc": row.ts_utc.isoformat() if row.ts_utc else None,
            "payload": params.get("payload", {}),
        }
    templates = sorted(latest_by_name.values(), key=lambda item: item["name"].lower())
    return {"templates": sanitize_json_value(templates)}


@router.post("/templates", summary="Save a named batch evaluation parameter template")
def create_batch_template(
    req: BatchTemplateCreateRequest,
    ctx: AuthorizedProjectContext = Depends(require_project_role("editor")),
) -> Dict[str, Any]:
    """Append a new versioned project-level template to ``parameter_sets``."""
    user_id = None
    if isinstance(ctx.user, dict) and ctx.user.get("user_id") is not None:
        try:
            user_id = int(ctx.user["user_id"])
        except (TypeError, ValueError):
            user_id = None

    with get_db() as session:
        existing_max = session.scalar(
            select(func.max(db_models.ParameterSet.version)).where(
                db_models.ParameterSet.project_id == ctx.project_id,
                db_models.ParameterSet.well_id.is_(None),
                db_models.ParameterSet.module == _BATCH_TEMPLATE_MODULE,
            )
        )
        next_version = int(existing_max or 0) + 1
        record = db_models.ParameterSet(
            project_id=ctx.project_id,
            well_id=None,
            module=_BATCH_TEMPLATE_MODULE,
            version=next_version,
            params_json={
                "name": req.name,
                "payload": sanitize_json_value(req.payload),
            },
            origin="project",
            user_id=user_id,
            triggered_by="api",
            comment=req.comment,
        )
        session.add(record)
        session.flush()
        result = {
            "param_set_id": record.param_set_id,
            "name": req.name,
            "version": record.version,
            "comment": record.comment,
            "ts_utc": record.ts_utc.isoformat() if record.ts_utc else None,
            "payload": sanitize_json_value(req.payload),
        }
    return {"template": result}


_LOCAL_BATCH_PREVIEW_POOL: Optional[ThreadPoolExecutor] = None
_LOCAL_BATCH_PREVIEW_POOL_LOCK = threading.Lock()


def _get_local_batch_preview_pool() -> ThreadPoolExecutor:
    """Return a bounded thread pool for non-Redis/local batch preview execution."""
    global _LOCAL_BATCH_PREVIEW_POOL
    if _LOCAL_BATCH_PREVIEW_POOL is None:
        with _LOCAL_BATCH_PREVIEW_POOL_LOCK:
            if _LOCAL_BATCH_PREVIEW_POOL is None:
                raw = os.environ.get("QPP_LOCAL_BATCH_PREVIEW_WORKERS", "").strip()
                workers = max(1, min(4, int(raw))) if raw.isdigit() else 2
                _LOCAL_BATCH_PREVIEW_POOL = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="qpp-batch-preview",
                )
    return _LOCAL_BATCH_PREVIEW_POOL


@router.post("/preview", summary="Start a durable batch evaluation preview job")
def start_batch_evaluation_preview(
    req: BatchEvaluationRequest,
    sync: bool = Query(
        default=False,
        description="When true, wait for completion before returning.",
    ),
    ctx: AuthorizedProjectContext = Depends(require_project_role("editor")),
) -> Dict[str, Any]:
    """Create a durable Parquet-backed preview job and run evaluations."""
    if req.stages.litho_poro and req.lithology.model.lower() == "vsh_bulk":
        raise HTTPException(
            status_code=400,
            detail="Bulk-shale evaluation is currently single-well only",
        )
    if not (req.stages.litho_poro or req.stages.saturation or req.stages.permeability):
        raise HTTPException(
            status_code=400,
            detail="Enable at least one evaluation stage before previewing",
        )

    pairs_count = len(dict.fromkeys(req.well_names)) * len(dict.fromkeys(req.zones))
    preview_id = secrets.token_urlsafe(24)
    req_dump = req.model_dump(mode="json")
    batch_preview_store.create(
        preview_id=preview_id,
        project_id=ctx.project_id,
        request_payload=req_dump,
        total=pairs_count,
        status="running",
    )

    if sync:
        _run_batch_preview_job(ctx.project_id, preview_id, req)
    else:
        from quick_pp.app.backend.services.job_manager import get_job_manager

        mgr = get_job_manager()
        if mgr.uses_redis:
            mgr.submit_task(
                project_id=ctx.project_id,
                job_type="batch_evaluation_preview",
                task_name="batch_evaluation_preview",
                task_payload={"preview_id": preview_id, "request": req_dump},
                initial_stage="Queued multi-well batch evaluation preview...",
            )
        else:
            _get_local_batch_preview_pool().submit(
                _run_batch_preview_job,
                ctx.project_id,
                preview_id,
                req.model_copy(deep=True),
            )

    manifest = _load_manifest_or_404(ctx.project_id, preview_id)
    return _serialize_job_status(manifest)


@router.get("/jobs/{preview_id}", summary="Poll batch evaluation preview job status")
def get_batch_evaluation_job(
    preview_id: str,
    ctx: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Return progress, status, warnings, and completed well/zone results."""
    manifest = _load_manifest_or_404(ctx.project_id, preview_id)
    return _serialize_job_status(manifest)


@router.post("/jobs/{preview_id}/cancel", summary="Cancel an in-flight preview job")
def cancel_batch_evaluation_job(
    preview_id: str,
    ctx: AuthorizedProjectContext = Depends(require_project_role("editor")),
) -> Dict[str, Any]:
    """Request graceful cancellation for a running batch evaluation preview job."""
    _load_manifest_or_404(ctx.project_id, preview_id)
    batch_preview_store.request_cancel(ctx.project_id, preview_id)
    manifest = _load_manifest_or_404(ctx.project_id, preview_id)
    return _serialize_job_status(manifest)


@router.get(
    "/jobs/{preview_id}/profile",
    summary="Load full-resolution before/after profile from durable preview store",
)
def get_batch_evaluation_profile(
    preview_id: str,
    well_name: str = Query(..., min_length=1),
    zone: str = Query(..., min_length=1),
    ctx: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Return full-resolution before/after profiles for one previewed well/zone."""
    _load_manifest_or_404(ctx.project_id, preview_id)
    loaded = batch_preview_store.load_pair(ctx.project_id, preview_id, well_name, zone)
    if loaded is None:
        raise HTTPException(status_code=404, detail="Well/zone not in this preview")
    _, computed, baseline = loaded
    base = baseline.set_index("DEPTH")
    comp = computed.set_index("DEPTH")
    profiles: Dict[str, Any] = {}
    for curve in ("VCLAY", "PHIT", "PHIE", "PERM", "SWT", "SWE"):
        if curve not in comp.columns:
            continue
        values = pd.to_numeric(comp[curve], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        previous = (
            pd.to_numeric(base[curve], errors="coerce")
            .reindex(values.index)
            .replace([np.inf, -np.inf], np.nan)
            if curve in base.columns
            else pd.Series(np.nan, index=values.index)
        )
        profiles[curve] = dataframe_to_records(
            pd.DataFrame(
                {
                    "DEPTH": values.index,
                    "before": previous.to_numpy(),
                    "after": values.to_numpy(),
                }
            )
        )
    if "CPORE" in base.columns:
        cp_s = (
            pd.to_numeric(base["CPORE"], errors="coerce")
            .reindex(comp.index)
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if not cp_s.empty:
            cp_vals = cp_s.to_numpy(dtype=float)
            cp_vals = np.where(cp_vals > 1.0, cp_vals / 100.0, cp_vals)
            profiles["CPORE"] = dataframe_to_records(
                pd.DataFrame({"DEPTH": cp_s.index, "value": cp_vals})
            )
    if "CPERM" in base.columns:
        ck_s = (
            pd.to_numeric(base["CPERM"], errors="coerce")
            .reindex(comp.index)
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        ck_s = ck_s[ck_s > 0.0]
        if not ck_s.empty:
            profiles["CPERM"] = dataframe_to_records(
                pd.DataFrame({"DEPTH": ck_s.index, "value": ck_s.to_numpy(dtype=float)})
            )

    def _flag_depths(cols: tuple[str, ...]) -> List[float]:
        mask = pd.Series(False, index=comp.index, dtype=bool)
        for col in cols:
            if col in base.columns:
                s = (
                    pd.to_numeric(base[col], errors="coerce")
                    .reindex(comp.index)
                    .fillna(0.0)
                )
                mask |= s >= 0.5
        return [
            float(d) for d in comp.index[mask].to_numpy(dtype=float) if np.isfinite(d)
        ]

    flags = {
        "coal": _flag_depths(("COAL_FLAG", "COAL")),
        "badhole": _flag_depths(("BADHOLE", "BADHOLE_BASE", "BAD_HOLE")),
        "tight": _flag_depths(("TIGHT_FLAG",)),
    }
    return {"profiles": profiles, "flags": flags}


@router.post("/apply", summary="Apply reviewed durable batch evaluation results")
def apply_batch_evaluation(
    req: BatchEvaluationApplyRequest,
    ctx: AuthorizedProjectContext = Depends(require_project_role("editor")),
) -> Dict[str, Any]:
    """Save checked previewed results after verifying input fingerprints remain current."""
    manifest = _load_manifest_or_404(ctx.project_id, req.preview_id)
    base_request = BatchEvaluationRequest.model_validate(manifest["request"])
    results: List[Dict[str, Any]] = []
    saved_pairs: List[Dict[str, str]] = []

    for well_name, zones in req.fingerprints.items():
        for zone, fingerprint in zones.items():
            try:
                loaded = batch_preview_store.load_pair(
                    ctx.project_id, req.preview_id, well_name, zone
                )
                if loaded is None:
                    raise ValueError("Well/zone was not in this preview")
                meta, computed, _ = loaded
                if meta.get("saved"):
                    raise ValueError("This result was already saved; preview again")
                baseline = _get_filtered_well_df(
                    ctx.project_id, well_name, zones=[zone]
                )
                effective_req = _resolve_batch_zone_request(base_request, zone)
                if (
                    fingerprint != meta["fingerprint"]
                    or _batch_fingerprint(
                        ctx.project_id, well_name, zone, effective_req, baseline
                    )
                    != meta["fingerprint"]
                ):
                    raise ValueError("Input data changed; preview again")

                selection = {"zones": [zone], "min_depth": None, "max_depth": None}
                entries: List[WorkspaceModuleParamsEntry] = []
                for module, params in base_request.parameter_snapshots.items():
                    if module not in ("litho-poro", "perm", "saturation"):
                        continue
                    if module == "litho-poro" and not base_request.stages.litho_poro:
                        continue
                    if module == "saturation" and not base_request.stages.saturation:
                        continue
                    if module == "perm" and not base_request.stages.permeability:
                        continue
                    clean_params = dict(params)
                    if module in ("saturation", "litho-poro"):
                        clean_params.pop("manualOverrides", None)
                        clean_params.pop("manual_overrides", None)
                        if "litho" in clean_params and isinstance(
                            clean_params["litho"], dict
                        ):
                            clean_params["litho"] = dict(clean_params["litho"])
                            clean_params["litho"].pop("manualOverrides", None)
                            clean_params["litho"].pop("manual_overrides", None)
                    entries.append(
                        WorkspaceModuleParamsEntry(
                            module=module,
                            key=f"zone:{zone}",
                            selection=selection,
                            label=f"Zone {zone}",
                            params=clean_params,
                        )
                    )

                _save_batch_evaluation(ctx.project_id, well_name, computed, entries)
                batch_preview_store.mark_pair_saved(
                    ctx.project_id, req.preview_id, well_name, zone
                )
                saved_pairs.append({"well_name": well_name, "zone": zone})
                results.append(
                    {"well_name": well_name, "zone": zone, "status": "saved"}
                )
            except (ValueError, HTTPException) as exc:
                results.append(
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": str(
                            exc.detail if isinstance(exc, HTTPException) else exc
                        ),
                    }
                )
            except Exception:
                logger.exception(
                    "Batch apply failed for well %s zone %s", well_name, zone
                )
                results.append(
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": "Unexpected apply error; check saved data and server logs",
                    }
                )

    run_id: Optional[str] = None
    if saved_pairs:
        try:
            run_id = str(uuid.uuid4())
            with get_db() as session:
                session.add(
                    db_models.CalcRun(
                        run_id=run_id,
                        project_id=ctx.project_id,
                        well_id=None,
                        module="batch_evaluation",
                        method="multi_well_batch_evaluation",
                        triggered_by="api",
                        params_resolved=sanitize_json_value(
                            {
                                "template_name": base_request.template_name,
                                "stages": base_request.stages.model_dump(),
                                "conditioning": {
                                    "use_raw_ori_logs": getattr(
                                        base_request.lithology, "use_raw_ori_logs", None
                                    ),
                                    "use_imputed_logs": getattr(
                                        base_request.lithology, "use_imputed_logs", None
                                    ),
                                    "use_normalized_logs": getattr(
                                        base_request.lithology,
                                        "use_normalized_logs",
                                        None,
                                    ),
                                    "use_enhanced_logs": getattr(
                                        base_request.lithology,
                                        "use_enhanced_logs",
                                        None,
                                    ),
                                },
                                "zone_overrides": list(
                                    base_request.zone_overrides.keys()
                                ),
                                "saved_pairs": saved_pairs,
                                "applied_at_utc": datetime.now(
                                    timezone.utc
                                ).isoformat(),
                            }
                        ),
                        qc_summary={"saved_count": len(saved_pairs)},
                    )
                )
        except Exception as exc:
            logger.warning(
                "Could not stamp CalcRun provenance for batch apply %s: %s",
                req.preview_id,
                exc,
            )
            run_id = None

    return {"results": results, "calc_run_id": run_id}


@router.delete("/jobs/{preview_id}", summary="Release durable batch preview")
def delete_batch_evaluation_job(
    preview_id: str,
    ctx: AuthorizedProjectContext = Depends(require_project_role("editor")),
) -> Dict[str, str]:
    """Delete a durable preview directory and its Parquet artifacts."""
    _load_manifest_or_404(ctx.project_id, preview_id)
    batch_preview_store.delete(ctx.project_id, preview_id)
    return {"status": "released"}
