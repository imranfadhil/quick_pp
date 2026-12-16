"""Provenance, Calculation Envelope, Append-Only ParameterSet, Manual Override Audit,
and Curve Dependency DAG Stale-Detection Service.

Implements:
- Standardized self-describing calculation response envelope (`build_calculation_envelope`)
- Immutable `CalcRun` + append-only `ParameterSet` persistence (`record_calc_run`)
- Automatic downstream DAG staleness flagging (`get_well_staleness_report`)
- Audited manual depth-interval curve overrides (`record_manual_override`)
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from quick_pp import __version__
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.core.lineage_dag import (
    compute_staleness_from_runs,
    get_downstream_curves,
    get_stage_for_curve,
)
from quick_pp.database import objects as db_objects
from quick_pp.database.models import CalcRun, Curve, ParameterSet

TriggeredBy = Literal["ui", "api", "cli", "mcp_agent"]
ParamOrigin = Literal["user", "zone", "calibrated", "project", "default", "mcp_agent"]

_CACHED_GIT_SHA: Optional[str] = None


def get_git_sha() -> Optional[str]:
    """Resolve current repository commit SHA once (cached per process)."""
    global _CACHED_GIT_SHA
    if _CACHED_GIT_SHA is not None:
        return _CACHED_GIT_SHA or None
    env_sha = os.environ.get("QPP_GIT_SHA") or os.environ.get("GITHUB_SHA")
    if env_sha:
        _CACHED_GIT_SHA = env_sha.strip()[:40]
        return _CACHED_GIT_SHA
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        )
        _CACHED_GIT_SHA = out.decode("utf-8").strip()
        return _CACHED_GIT_SHA or None
    except Exception:
        _CACHED_GIT_SHA = ""
        return None


def hash_curve_array(values: Iterable[Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over a numeric/nullable curve array.

    Non-finite floats (NaN / ±Inf) and None are encoded canonically as ``"null"``
    and finite floats as 8-decimal formatted strings so Python and TypeScript
    produce identical digests on identical curves.
    """
    h = hashlib.sha256()
    for v in values:
        if v is None or isinstance(v, bool):
            token = "null"
        else:
            try:
                f = float(v)
                token = f"{f:.8f}" if np.isfinite(f) else "null"
            except (TypeError, ValueError):
                token = str(v)
        h.update(token.encode("utf-8"))
        h.update(b",")
    return h.hexdigest()


def compute_qc_counts(
    values: Any,
    *,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> Dict[str, int]:
    """Compute standardized QC counts (``n_valid``, ``n_nan``, ``n_clipped``)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite_mask = np.isfinite(arr)
    n_valid = int(finite_mask.sum())
    n_nan = int(arr.size - n_valid)
    n_clipped = 0
    if n_valid > 0 and (clip_min is not None or clip_max is not None):
        fin = arr[finite_mask]
        clipped = np.zeros(fin.size, dtype=bool)
        if clip_min is not None:
            clipped |= fin <= float(clip_min) + 1e-12
        if clip_max is not None:
            clipped |= fin >= float(clip_max) - 1e-12
        n_clipped = int(clipped.sum())
    return {
        "n_total": int(arr.size),
        "n_valid": n_valid,
        "n_nan": n_nan,
        "n_clipped": n_clipped,
    }


def build_calculation_envelope(
    *,
    values: Dict[str, Any],
    method: str,
    ssot_anchor: Optional[str] = None,
    params_used: Optional[Dict[str, Dict[str, Any]]] = None,
    inputs: Optional[Dict[str, Any]] = None,
    units: Optional[Dict[str, str]] = None,
    diagnostic_curves: Optional[Dict[str, Any]] = None,
    qc: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    run_id: Optional[str] = None,
    triggered_by: TriggeredBy = "api",
    stale_downstream: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Construct the standardized self-describing calculation JSON envelope."""
    rid = run_id or str(uuid.uuid4())
    computed_qc = dict(qc or {})
    if not computed_qc and values:
        first_curve = next(iter(values.values()))
        if isinstance(first_curve, (list, tuple, np.ndarray)):
            computed_qc = compute_qc_counts(first_curve)
    return sanitize_json_value(
        {
            "run_id": rid,
            "method": method,
            "ssot_anchor": ssot_anchor,
            "code_version": __version__,
            "git_sha": get_git_sha(),
            "triggered_by": triggered_by,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "values": values,
            "diagnostic_curves": diagnostic_curves or {},
            "params_used": params_used or {},
            "inputs": inputs or {},
            "units": units or {},
            "qc": computed_qc,
            "warnings": list(warnings or []),
            "stale_downstream": list(stale_downstream or []),
        }
    )


def record_calc_run(
    session: Any,
    *,
    project_id: Optional[int],
    well_id: Optional[int],
    module: str,
    method: str,
    params_resolved: Optional[Dict[str, Any]] = None,
    output_curve_names: Optional[List[str]] = None,
    input_curve_hashes: Optional[Dict[str, str]] = None,
    output_curve_hashes: Optional[Dict[str, str]] = None,
    ssot_anchor: Optional[str] = None,
    user_id: Optional[int] = None,
    triggered_by: TriggeredBy = "api",
    agent_tool_call_id: Optional[str] = None,
    seed: Optional[int] = None,
    qc_summary: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    override_metadata: Optional[Dict[str, Any]] = None,
    param_origin: ParamOrigin = "user",
    param_comment: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist an immutable ``CalcRun``, append-only ``ParameterSet``, and DAG staleness flags."""
    rid = run_id or str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    out_names = [
        str(c).strip().upper() for c in (output_curve_names or []) if str(c).strip()
    ]
    out_hashes = {
        str(k).strip().upper(): str(v) for k, v in (output_curve_hashes or {}).items()
    }

    output_curve_ids: List[int] = []
    stale_downstream_names: List[str] = []

    if well_id is not None:
        well_curves = session.query(Curve).filter(Curve.well_id == well_id).all()
        by_mnem = {str(c.mnemonic).strip().upper(): c for c in well_curves}

        # Increment version & clear stale flag on curves produced by this run
        for mnem in out_names:
            c_obj = by_mnem.get(mnem)
            if c_obj is not None:
                c_obj.version = int(c_obj.version or 0) + 1
                c_obj.last_calc_run_id = rid
                c_obj.is_stale = False
                c_obj.updated_at_utc = now
                if mnem in out_hashes:
                    c_obj.content_sha256 = out_hashes[mnem]
                output_curve_ids.append(int(c_obj.curve_id))

        # Mark all transitive downstream curves stale via lineage DAG
        if out_names and by_mnem:
            downstream_map = get_downstream_curves(out_names, by_mnem.keys())
            for d_mnem in downstream_map:
                c_down = by_mnem.get(d_mnem)
                if c_down is not None:
                    c_down.is_stale = True
                    stale_downstream_names.append(d_mnem)

    run_row = CalcRun(
        run_id=rid,
        project_id=project_id,
        well_id=well_id,
        user_id=user_id,
        triggered_by=triggered_by,
        agent_tool_call_id=agent_tool_call_id,
        ts_utc=now,
        module=str(module),
        method=str(method),
        ssot_anchor=ssot_anchor,
        params_resolved=sanitize_json_value(params_resolved or {}),
        input_curve_hashes=dict(input_curve_hashes or {}),
        output_curve_names=out_names,
        output_curve_ids=output_curve_ids,
        seed=seed,
        code_version=__version__,
        git_sha=get_git_sha(),
        qc_summary=sanitize_json_value(qc_summary or {}),
        warnings=list(warnings or []),
        override_metadata=sanitize_json_value(override_metadata)
        if override_metadata is not None
        else None,
    )
    session.add(run_row)

    param_set_version: Optional[int] = None
    if params_resolved:
        prev_q = session.query(ParameterSet).filter(ParameterSet.module == str(module))
        if well_id is not None:
            prev_q = prev_q.filter(ParameterSet.well_id == well_id)
        elif project_id is not None:
            prev_q = prev_q.filter(ParameterSet.project_id == project_id)
        latest = prev_q.order_by(ParameterSet.version.desc()).first()
        param_set_version = int(latest.version) + 1 if latest is not None else 1

        ps_row = ParameterSet(
            project_id=project_id,
            well_id=well_id,
            module=str(module),
            version=param_set_version,
            params_json=sanitize_json_value(params_resolved),
            origin=param_origin,
            user_id=user_id,
            triggered_by=triggered_by,
            calc_run_id=rid,
            ts_utc=now,
            comment=param_comment,
        )
        session.add(ps_row)

    session.commit()
    return {
        "run_id": rid,
        "ts_utc": now.isoformat(),
        "module": str(module),
        "method": str(method),
        "triggered_by": triggered_by,
        "agent_tool_call_id": agent_tool_call_id,
        "parameter_set_version": param_set_version,
        "output_curve_names": out_names,
        "stale_downstream": sorted(stale_downstream_names),
        "code_version": __version__,
        "git_sha": get_git_sha(),
    }


def _serialize_calc_run(r: CalcRun) -> Dict[str, Any]:
    return {
        "run_id": r.run_id,
        "project_id": r.project_id,
        "well_id": r.well_id,
        "user_id": r.user_id,
        "triggered_by": r.triggered_by,
        "agent_tool_call_id": r.agent_tool_call_id,
        "ts_utc": r.ts_utc.isoformat()
        if hasattr(r.ts_utc, "isoformat")
        else str(r.ts_utc),
        "module": r.module,
        "method": r.method,
        "ssot_anchor": r.ssot_anchor,
        "params_resolved": r.params_resolved or {},
        "input_curve_hashes": r.input_curve_hashes or {},
        "output_curve_names": r.output_curve_names or [],
        "output_curve_ids": r.output_curve_ids or [],
        "seed": r.seed,
        "code_version": r.code_version,
        "git_sha": r.git_sha,
        "qc_summary": r.qc_summary or {},
        "warnings": r.warnings or [],
        "override_metadata": r.override_metadata,
    }


# ---------------------------------------------------------------------------
# Pydantic Schemas & REST Endpoints
# ---------------------------------------------------------------------------
class ManualIntervalOverrideRequest(BaseModel):
    curve_name: str = Field(..., min_length=1, description="Target curve mnemonic")
    md_top: float = Field(
        ..., description="Top measured depth of override interval (m)"
    )
    md_bottom: float = Field(
        ..., description="Bottom measured depth of override interval (m)"
    )
    operation: Literal[
        "constant", "multiplier", "offset", "splice", "flag_override"
    ] = Field("constant", description="Type of interval override applied")
    value: Optional[float] = Field(
        None, description="Scalar value / multiplier / offset applied"
    )
    reason_comment: str = Field(
        ...,
        min_length=3,
        description="Mandatory analyst rationale explaining the manual interval override",
    )
    prior_curve_hash: str = Field(
        ...,
        min_length=8,
        description="SHA-256 hash of the curve prior to applying the manual override",
    )
    post_curve_hash: Optional[str] = Field(
        None, description="Optional SHA-256 hash of the curve after the manual override"
    )
    user_id: Optional[int] = Field(None, description="Optional authenticated user ID")


def _build_provenance_router(*, operation_suffix: str = "") -> APIRouter:
    r = APIRouter(prefix="/provenance", tags=["Provenance"])

    @r.get(
        "/projects/{project_id}/wells/{well_name}/runs",
        summary="List immutable CalcRun provenance history for a well",
        operation_id=f"list_well_calc_runs{operation_suffix}",
    )
    def list_well_calc_runs(
        project_id: int,
        well_name: str,
        module: Optional[str] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                q = session.query(CalcRun).filter(CalcRun.well_id == wid)
                if module:
                    q = q.filter(CalcRun.module == module)
                rows = (
                    q.order_by(CalcRun.ts_utc.desc())
                    .limit(max(1, min(limit, 500)))
                    .all()
                )
                return {
                    "project_id": project_id,
                    "well_name": well_name,
                    "well_id": wid,
                    "runs": [_serialize_calc_run(row) for row in rows],
                }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.get(
        "/projects/{project_id}/wells/{well_name}/parameter_sets",
        summary="List append-only ParameterSet history for a well",
        operation_id=f"list_well_parameter_sets{operation_suffix}",
    )
    def list_well_parameter_sets(
        project_id: int,
        well_name: str,
        module: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                q = session.query(ParameterSet).filter(ParameterSet.well_id == wid)
                if module:
                    q = q.filter(ParameterSet.module == module)
                rows = q.order_by(ParameterSet.version.desc()).all()
                return {
                    "project_id": project_id,
                    "well_name": well_name,
                    "parameter_sets": [
                        {
                            "param_set_id": ps.param_set_id,
                            "module": ps.module,
                            "version": ps.version,
                            "origin": ps.origin,
                            "triggered_by": ps.triggered_by,
                            "calc_run_id": ps.calc_run_id,
                            "ts_utc": ps.ts_utc.isoformat()
                            if hasattr(ps.ts_utc, "isoformat")
                            else str(ps.ts_utc),
                            "params": ps.params_json,
                            "comment": ps.comment,
                        }
                        for ps in rows
                    ],
                }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.get(
        "/projects/{project_id}/wells/{well_name}/stale",
        summary="Get curve dependency DAG staleness report for a well",
        operation_id=f"get_well_stale_curves{operation_suffix}",
    )
    def get_well_stale_curves(project_id: int, well_name: str) -> Dict[str, Any]:
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                curves = session.query(Curve).filter(Curve.well_id == wid).all()
                avail = [str(c.mnemonic).strip().upper() for c in curves]
                runs = (
                    session.query(CalcRun)
                    .filter(CalcRun.well_id == wid)
                    .order_by(CalcRun.ts_utc.asc())
                    .all()
                )
                dag_report = compute_staleness_from_runs(
                    [_serialize_calc_run(r_row) for r_row in runs], avail
                )
                # Merge explicit DB `Curve.is_stale` flags so both sources agree
                for c in curves:
                    c_up = str(c.mnemonic).strip().upper()
                    if c.is_stale and c_up not in dag_report["stale_curves"]:
                        dag_report["stale_curves"][c_up] = {
                            "curve": c_up,
                            "stage": get_stage_for_curve(c_up),
                            "is_stale": True,
                            "last_run_id": c.last_calc_run_id,
                            "stale_reasons": [],
                        }
                dag_report["stale_curve_names"] = sorted(
                    dag_report["stale_curves"].keys()
                )
                dag_report["stale_count"] = len(dag_report["stale_curve_names"])
                dag_report["project_id"] = project_id
                dag_report["well_name"] = well_name
                return dag_report
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @r.post(
        "/projects/{project_id}/wells/{well_name}/manual_override",
        summary="Record an audited manual depth-interval override as a CalcRun",
        operation_id=f"record_manual_interval_override{operation_suffix}",
    )
    def post_manual_interval_override(
        project_id: int,
        well_name: str,
        req: ManualIntervalOverrideRequest,
    ) -> Dict[str, Any]:
        top = min(float(req.md_top), float(req.md_bottom))
        bot = max(float(req.md_top), float(req.md_bottom))
        curve_up = req.curve_name.strip().upper()
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well = proj.get_well(well_name)
                wid = int(well.well_id)
                out_hashes = (
                    {curve_up: req.post_curve_hash} if req.post_curve_hash else {}
                )
                rec = record_calc_run(
                    session,
                    project_id=project_id,
                    well_id=wid,
                    module="manual_override",
                    method="manual_interval_override",
                    params_resolved={
                        "curve_name": curve_up,
                        "md_top": top,
                        "md_bottom": bot,
                        "operation": req.operation,
                        "value": req.value,
                    },
                    output_curve_names=[curve_up],
                    input_curve_hashes={curve_up: req.prior_curve_hash},
                    output_curve_hashes=out_hashes,
                    user_id=req.user_id,
                    triggered_by="ui",
                    override_metadata={
                        "source_type": "manual_override",
                        "md_top": top,
                        "md_bottom": bot,
                        "operation": req.operation,
                        "value": req.value,
                        "reason_comment": req.reason_comment.strip(),
                        "prior_curve_hash": req.prior_curve_hash,
                        "post_curve_hash": req.post_curve_hash,
                    },
                    param_origin="user",
                    param_comment=req.reason_comment.strip(),
                )
                return rec
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    return r


router = _build_provenance_router()
v1_router = _build_provenance_router(operation_suffix="_v1")

__all__ = [
    "router",
    "v1_router",
    "build_calculation_envelope",
    "compute_qc_counts",
    "get_git_sha",
    "hash_curve_array",
    "record_calc_run",
    "ManualIntervalOverrideRequest",
]
