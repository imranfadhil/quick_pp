"""Domain v1 Router: Asynchronous Background Jobs for Heavy Subsurface Workloads.

Provides RBAC-protected, disk-backed job submission, progress polling,
cooperative cancellation, and streaming artifact downloads under
``/api/v1/projects/{project_id}/jobs``:

- ``POST /projects/{project_id}/jobs/export-preflight`` — Deliverables pre-flight
  (fast lightweight path for ``project_archive``/``interpretation``; async full
  validation for Static/Dynamic/PRMS/Complete packages).
- ``POST /projects/{project_id}/jobs/export-deliverables`` — Streaming disk-backed
  handover ``.zip`` export (eliminates Cloudflare HTTP 524 timeouts and peak RAM spikes).
- ``POST /projects/{project_id}/jobs/import-handover`` — Async handover ``.zip`` import
  into an existing project.
- ``POST /projects/{project_id}/jobs/multi-well-compute`` — Async multi-well compute
  (SHF fitting, multi-well FWL optimization, multi-well Conformal ML training).
- ``GET /projects/{project_id}/jobs/{job_id}`` — Poll job status, progress, and JSON result.
- ``GET /projects/{project_id}/jobs/{job_id}/download`` — Stream completed artifact file.
- ``POST /projects/{project_id}/jobs/{job_id}/cancel`` — Request cooperative cancellation.
"""

from __future__ import annotations

import logging
import shutil
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedProjectContext,
    require_project_role,
)
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services.demo_guard import is_demo_mode
from quick_pp.app.backend.services.job_manager import (
    JOB_ID_RE,
    JobContext,
    get_job_manager,
)
from quick_pp.app.backend.utils.auth import check_project_permission
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.core.errors import TenantAccessDeniedError
from quick_pp.database import models as db_models

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/projects/{project_id}/jobs",
    tags=["Async Heavy Jobs v1"],
)


class AsyncJobStatusResponse(BaseModel):
    """Unified status/progress payload returned by async job submit and poll routes."""

    job_id: str
    project_id: int
    job_type: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: int = Field(ge=0, le=100)
    stage: str = ""
    cancel_requested: bool = False
    download_ready: bool = False
    artifact_filename: Optional[str] = None
    artifact_size_bytes: Optional[int] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    created_at: Optional[float] = None
    updated_at: Optional[float] = None
    expires_at: Optional[float] = None


class MultiWellComputeJobRequest(BaseModel):
    """Request wrapper for launching heavy multi-well compute asynchronously."""

    operation: Literal["shf_compute", "optimize_fwl", "ml_train"]
    payload: Dict[str, Any] = Field(default_factory=dict)


def _validate_job_id_or_400(job_id: str) -> str:
    if not JOB_ID_RE.match(job_id or ""):
        raise HTTPException(status_code=400, detail="Invalid job identifier.")
    return job_id


def _parse_well_filter(raw_wells: Any) -> Optional[List[str]]:
    if isinstance(raw_wells, list) and raw_wells:
        cleaned = [str(w).strip() for w in raw_wells if str(w).strip()]
        return cleaned or None
    if isinstance(raw_wells, str) and raw_wells.strip():
        cleaned = [w.strip() for w in raw_wells.split(",") if w.strip()]
        return cleaned or None
    return None


def _run_lightweight_archive_preflight(
    project_id: int,
    body: Dict[str, Any],
) -> Dict[str, Any]:
    """Fast (<1 s) metadata-only pre-flight for Project Archive / Interpretation packages.

    Avoids loading all wells' 200+ curves and building Static/Dynamic/PRMS models
    when the user only needs a round-trip backup or interpretation archive.
    """
    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.basis import (
        DEFAULT_PORO_SAT_BASIS,
        get_basis_contract,
        parse_explicit_basis,
    )
    from quick_pp.deliverables.units import get_unit_spec

    filter_list = _parse_well_filter(body.get("wells"))
    allowed = set(filter_list) if filter_list else None
    opts = db_service._parse_deliverables_options(body)

    deleted_w_set = db_service._demo_deleted_wells.get(project_id, set())
    renamed_w_map = db_service._demo_well_renames.get(project_id, {})
    ephemeral_cfgs = getattr(ws_service, "_ephemeral_well_configs", {})
    ephemeral_hdrs = getattr(db_service, "_ephemeral_well_headers", {})

    well_names: List[str] = []
    unsaved_wells: List[str] = []
    with get_db() as session:
        proj = session.get(db_models.Project, project_id)
        if proj is None:
            raise ValueError(f"Project {project_id} not found.")
        ovr = db_service._demo_project_overrides.get(project_id, {})
        proj_name = str(ovr.get("name", proj.name))
        proj_cfg: Dict[str, Any] = dict(getattr(proj, "config_data", None) or {})
        eph_proj_cfg = ephemeral_cfgs.get((project_id, "__PROJECT__"))
        if isinstance(eph_proj_cfg, dict):
            proj_cfg.update(eph_proj_cfg)

        orm_wells = (
            session.query(db_models.Well)
            .filter(db_models.Well.project_id == project_id)
            .order_by(db_models.Well.name)
            .all()
        )
        seen: set[str] = set()
        for ow in orm_wells:
            curr_name = renamed_w_map.get(ow.name, ow.name)
            if ow.name in deleted_w_set or curr_name in deleted_w_set:
                continue
            if allowed and curr_name not in allowed and ow.name not in allowed:
                continue
            seen.add(curr_name)
            well_names.append(curr_name)
            if ephemeral_cfgs.get((project_id, curr_name)) or ephemeral_hdrs.get(
                (project_id, curr_name)
            ):
                unsaved_wells.append(curr_name)

        for eph_name in db_service._ephemeral_wells.get(project_id, {}):
            if eph_name in seen or eph_name in deleted_w_set:
                continue
            if allowed and eph_name not in allowed:
                continue
            well_names.append(eph_name)

    if not well_names:
        raise ValueError("No matching wells found for pre-flight check.")

    db_service._apply_export_scope(opts, project_id, filter_list, len(well_names))
    saved_deliv = (
        dict(proj_cfg.get("deliverables"))
        if isinstance(proj_cfg.get("deliverables"), dict)
        else {}
    )
    basis_parsed = (
        parse_explicit_basis(opts.poro_sat_basis)
        or parse_explicit_basis(proj_cfg.get("poro_sat_basis"))
        or parse_explicit_basis(saved_deliv.get("poro_sat_basis"))
        or DEFAULT_PORO_SAT_BASIS
    )
    basis_contract = get_basis_contract(basis_parsed)
    unit_sys = str(saved_deliv.get("unit_system") or opts.unit_system or "FIELD")
    tvdss_sign = str(
        saved_deliv.get("tvdss_sign") or opts.tvdss_sign or "positive_down"
    )
    units = get_unit_spec(unit_system=unit_sys, tvdss_sign=tvdss_sign)

    gate_09_status = "WARN" if unsaved_wells else "PASS"
    gate_09_msg = (
        f"{len(unsaved_wells)} well(s) have unsaved live edits ({', '.join(unsaved_wells[:5])}); "
        "export includes live edits, save workspace to persist to DB."
        if unsaved_wells
        else f"All {len(well_names)} well(s) ready for round-trip archive packaging."
    )
    checks = [
        {
            "code": "GATE-09",
            "category": "Interpretation Freshness",
            "status": gate_09_status,
            "message": gate_09_msg,
            "mitigation": (
                "Click 'Re-Run Pre-Flight' or switch to Static/Dynamic/PRMS profile to run all 10 subsurface deliverables gates."
            ),
        }
    ]
    satnum_raw = saved_deliv.get("satnum_mapping")
    satnum_map = (
        {str(k): int(v) for k, v in satnum_raw.items()}
        if isinstance(satnum_raw, dict)
        else {}
    )
    return sanitize_json_value(
        {
            "project_id": project_id,
            "project_name": proj_name,
            "wells_count": len(well_names),
            "well_names": well_names,
            "scope": opts.scope,
            "project_well_count": opts.project_well_count,
            "unit_system": units.unit_system,
            "tvdss_sign": units.tvdss_sign,
            "poro_sat_basis": basis_contract.label,
            "basis_contract_banner": basis_contract.banner,
            "satnum_map": satnum_map,
            "rt_satnum_rows": [],
            "equil_compartments": [],
            "rock_compressibility": list(saved_deliv.get("rock_compressibility") or []),
            "prms_readiness": None,
            "saved_deliverables_config": saved_deliv,
            "lightweight_mode": True,
            "validation": {
                "overall_status": gate_09_status,
                "pass_count": 1 if gate_09_status == "PASS" else 0,
                "warn_count": 1 if gate_09_status == "WARN" else 0,
                "fail_count": 0,
                "checks": checks,
                "reconciliation_rows": [],
            },
        }
    )


@router.post(
    "/export-preflight",
    response_model=AsyncJobStatusResponse,
    summary="Run Deliverables Pre-Flight asynchronously (avoids reverse-proxy 524 timeouts)",
    operation_id="start_export_preflight_job_v1",
)
def start_export_preflight_job_v1(
    payload: Optional[Dict[str, Any]] = None,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Start a background deliverables pre-flight check and return a pollable job handle."""
    body = dict(payload or {})
    project_id = auth.project_id
    opts = db_service._parse_deliverables_options(body)
    profile = opts.normalized_profile()
    full_validation = bool(body.get("full_validation", False))
    lightweight = (
        profile in ("project_archive", "interpretation") and not full_validation
    )

    def _worker(job_ctx: JobContext) -> Dict[str, Any]:
        job_ctx.check_cancelled()
        if lightweight:
            job_ctx.update_progress(
                35, "Checking project archive inventory & freshness...", force=True
            )
            return _run_lightweight_archive_preflight(project_id, body)

        from quick_pp.deliverables import (
            build_dynamic_model_deliverables,
            build_resource_assessment_deliverables,
            build_rt_to_satnum_mapping,
            build_static_model_deliverables,
            resolve_deliverables_context,
            run_preflight_validation,
        )

        filter_list = _parse_well_filter(body.get("wells"))
        job_ctx.update_progress(10, "Loading well curves & ancillary tables...", force=True)
        proj_name, proj_desc, wells_bundle, proj_cfg = (
            db_service._collect_project_handover_bundles(
                project_id=project_id, well_names_filter=filter_list
            )
        )
        if not wells_bundle:
            raise ValueError("No matching wells found for pre-flight check.")
        job_ctx.check_cancelled()

        run_opts = db_service._parse_deliverables_options(body)
        db_service._apply_export_scope(
            run_opts, project_id, filter_list, len(wells_bundle)
        )
        run_opts.include_qc_plots = False

        job_ctx.update_progress(35, "Resolving SSOT deliverables context...", force=True)
        ctx = resolve_deliverables_context(
            project_name=proj_name,
            project_description=proj_desc,
            wells_bundle=wells_bundle,
            project_config=proj_cfg,
            options=run_opts,
        )
        job_ctx.check_cancelled()

        job_ctx.update_progress(50, "Building static model deliverables...", force=True)
        satnum_map, _ = build_rt_to_satnum_mapping(ctx)
        static_bundle = build_static_model_deliverables(ctx, satnum_map=satnum_map)
        job_ctx.check_cancelled()

        job_ctx.update_progress(70, "Building dynamic model & SATNUM tables...", force=True)
        dynamic_bundle = build_dynamic_model_deliverables(
            ctx, shf_df=static_bundle.shf_table_df
        )
        job_ctx.check_cancelled()

        job_ctx.update_progress(85, "Evaluating 10 subsurface QA/QC gates...", force=True)
        report = run_preflight_validation(ctx, static_bundle, dynamic_bundle)
        resource_bundle = build_resource_assessment_deliverables(
            ctx, static_bundle, dynamic_bundle
        )
        return sanitize_json_value(
            {
                "project_id": project_id,
                "project_name": proj_name,
                "wells_count": len(ctx.wells),
                "well_names": [w.name for w in ctx.wells],
                "scope": run_opts.scope,
                "project_well_count": run_opts.project_well_count,
                "unit_system": ctx.units.unit_system,
                "tvdss_sign": ctx.units.tvdss_sign,
                "poro_sat_basis": ctx.poro_sat_basis,
                "basis_contract_banner": ctx.basis_contract_banner,
                "satnum_map": {
                    str(k): int(v) for k, v in dynamic_bundle.satnum_map.items()
                },
                "rt_satnum_rows": dynamic_bundle.rt_satnum_df.replace(
                    {np.nan: None}
                ).to_dict(orient="records"),
                "equil_compartments": dynamic_bundle.equil_df.replace(
                    {np.nan: None}
                ).to_dict(orient="records"),
                "rock_compressibility": dynamic_bundle.rock_comp_df.replace(
                    {np.nan: None}
                ).to_dict(orient="records"),
                "prms_readiness": resource_bundle.readiness_dict(),
                "saved_deliverables_config": ctx.deliverables_config,
                "lightweight_mode": False,
                "validation": report.to_dict(),
            }
        )

    return get_job_manager().submit(
        project_id=project_id,
        job_type="export_preflight",
        fn=_worker,
        initial_stage=(
            "Queued lightweight archive pre-flight..."
            if lightweight
            else "Queued subsurface pre-flight checks..."
        ),
    )


@router.post(
    "/export-deliverables",
    response_model=AsyncJobStatusResponse,
    summary="Build a Deliverables / Project Archive (.zip) asynchronously on disk",
    operation_id="start_export_deliverables_job_v1",
)
def start_export_deliverables_job_v1(
    payload: Optional[Dict[str, Any]] = None,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Enqueue a streaming disk-backed handover/deliverables `.zip` build job."""
    body = dict(payload or {})
    project_id = auth.project_id
    can_persist = auth.effective_role in ("editor", "admin")

    def _worker(job_ctx: JobContext) -> Dict[str, Any]:
        from quick_pp.handover import build_handover_archive_to_path

        job_ctx.check_cancelled()
        filter_list = _parse_well_filter(body.get("wells"))
        opts = db_service._parse_deliverables_options(body)

        if body.get("persist_settings", True) and can_persist:
            persist_patch: Dict[str, Any] = {
                "unit_system": opts.unit_system,
                "tvdss_sign": opts.tvdss_sign,
                "simulator": opts.simulator,
                "poro_sat_basis": opts.poro_sat_basis,
                "curve_set": opts.curve_set,
                "cell_size": opts.cell_size,
                "prms_classification": opts.prms_classification,
                "prms_subclass": opts.prms_subclass,
            }
            if opts.satnum_mapping is not None:
                persist_patch["satnum_mapping"] = {
                    str(k): int(v) for k, v in opts.satnum_mapping.items()
                }
            if opts.rock_compressibility is not None:
                persist_patch["rock_compressibility"] = opts.rock_compressibility
            if opts.dst_well_tests is not None:
                persist_patch["dst_well_tests"] = opts.dst_well_tests
            db_service._persist_project_deliverables_config(project_id, persist_patch)

        job_ctx.update_progress(6, "Loading project wells & curves...", force=True)
        proj_name, proj_desc, wells_bundle, proj_cfg = (
            db_service._collect_project_handover_bundles(
                project_id=project_id, well_names_filter=filter_list
            )
        )
        if not wells_bundle:
            raise ValueError("No matching wells found to export.")
        job_ctx.check_cancelled()
        db_service._apply_export_scope(opts, project_id, filter_list, len(wells_bundle))

        filename = db_service._package_filename(proj_name, opts.normalized_profile())
        out_path = job_ctx.artifact_path(filename)
        build_handover_archive_to_path(
            out_path,
            project_name=proj_name,
            project_description=proj_desc,
            wells_bundle=wells_bundle,
            include_las=opts.include_las,
            include_excel=opts.include_excel,
            project_config=proj_cfg,
            options=opts,
            fluid_systems=db_service._load_project_fluid_systems(project_id),
            electrical_zones=db_service._load_project_electrical_zones(project_id),
            progress_cb=lambda pct, stage: job_ctx.update_progress(pct, stage),
            cancel_check=job_ctx.check_cancelled,
        )
        job_ctx.register_artifact(
            out_path,
            download_filename=filename,
            media_type="application/zip",
        )
        return {
            "filename": filename,
            "wells_count": len(wells_bundle),
            "profile": opts.normalized_profile(),
            "size_bytes": int(out_path.stat().st_size),
        }

    return get_job_manager().submit(
        project_id=project_id,
        job_type="export_deliverables",
        fn=_worker,
        initial_stage="Queued archive export...",
    )


@router.post(
    "/import-handover",
    response_model=AsyncJobStatusResponse,
    summary="Import a Handover Package (.zip) into an existing project asynchronously",
    operation_id="start_import_handover_job_v1",
)
def start_import_handover_job_v1(
    file: UploadFile = File(...),
    project_name: Optional[str] = Form(None),
    overwrite_existing: bool = Form(True),
    auth: AuthorizedProjectContext = Depends(require_project_role("editor")),
) -> Dict[str, Any]:
    """Persist uploaded archive to disk and ingest it asynchronously to avoid 524 timeouts."""
    if is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Importing full database handover archives is disabled in the read-only live demo.",
        )

    project_id = auth.project_id
    user_id = int(auth.user["user_id"]) if auth.user and auth.user.get("user_id") else None
    cleaned_name = (
        project_name.strip()
        if isinstance(project_name, str) and project_name.strip()
        else None
    )

    # Stream uploaded zip into a temp file before returning so request body stays valid after return
    manager = get_job_manager()
    manager.root_dir.mkdir(parents=True, exist_ok=True)
    import tempfile

    tmp_fd, tmp_zip_str = tempfile.mkstemp(
        prefix="qpp_import_", suffix=".zip", dir=str(manager.root_dir)
    )
    try:
        with open(tmp_fd, "wb") as out_fh:
            shutil.copyfileobj(file.file, out_fh, length=1024 * 1024)
    except Exception:
        from pathlib import Path

        Path(tmp_zip_str).unlink(missing_ok=True)
        raise

    def _worker(job_ctx: JobContext) -> Dict[str, Any]:
        from pathlib import Path

        from quick_pp.handover import import_handover_archive

        zip_path = Path(tmp_zip_str)
        try:
            job_ctx.check_cancelled()
            job_ctx.update_progress(15, "Extracting & validating handover archive...", force=True)
            with get_db() as session:
                res = import_handover_archive(
                    db_session=session,
                    zip_source=zip_path,
                    target_project_name=cleaned_name,
                    target_project_id=project_id,
                    created_by_user_id=user_id,
                    overwrite_existing_wells=overwrite_existing,
                )
            job_ctx.update_progress(92, "Refreshing project caches...", force=True)
            if res.get("project_id") is not None:
                db_service.invalidate_well_cache(project_id=int(res["project_id"]))
            return sanitize_json_value(res)
        finally:
            zip_path.unlink(missing_ok=True)

    return manager.submit(
        project_id=project_id,
        job_type="import_handover",
        fn=_worker,
        initial_stage="Queued handover archive import...",
    )


@router.post(
    "/multi-well-compute",
    response_model=AsyncJobStatusResponse,
    summary="Execute heavy multi-well computation (SHF, FWL optimization, ML training) asynchronously",
    operation_id="start_multi_well_compute_job_v1",
)
def start_multi_well_compute_job_v1(
    req: MultiWellComputeJobRequest,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Run heavy project-wide compute asynchronously on the bounded job pool."""
    project_id = auth.project_id
    body = dict(req.payload or {})
    if bool(body.get("save", False)):
        with get_db() as session:
            try:
                check_project_permission(
                    session, auth.user, project_id, min_role="editor"
                )
            except HTTPException as exc:
                if exc.status_code == 403:
                    raise TenantAccessDeniedError(
                        str(exc.detail),
                        context={"project_id": project_id, "required_role": "editor"},
                    ) from exc
                raise

    op = req.operation
    stage_labels = {
        "shf_compute": "Computing multi-well Saturation Height Function...",
        "optimize_fwl": "Optimizing multi-well Free Water Levels (FWL)...",
        "ml_train": "Training multi-well Conformal PIML model...",
    }

    def _worker(job_ctx: JobContext) -> Dict[str, Any]:
        from quick_pp.app.backend.services import workspace as ws_service

        job_ctx.check_cancelled()
        job_ctx.update_progress(15, stage_labels[op], force=True)
        if op == "shf_compute":
            parsed = ws_service.WorkspaceShfRequest.model_validate(body)
            res = ws_service.workspace_shf_compute(project_id, parsed)
        elif op == "optimize_fwl":
            parsed = ws_service.WorkspaceOptimizeFwlRequest.model_validate(body)
            res = ws_service.workspace_optimize_fwl(project_id, parsed)
        elif op == "ml_train":
            parsed = ws_service.WorkspaceMlTrainRequest.model_validate(body)
            res = ws_service.workspace_ml_train(project_id, parsed)
        else:
            raise ValueError(f"Unsupported multi-well compute operation: {op}")
        job_ctx.check_cancelled()
        return sanitize_json_value(res)

    return get_job_manager().submit(
        project_id=project_id,
        job_type=f"multi_well_{op}",
        fn=_worker,
        initial_stage=f"Queued: {stage_labels[op]}",
    )


@router.get(
    "/{job_id}",
    response_model=AsyncJobStatusResponse,
    summary="Poll status, progress, and result for an asynchronous project job",
    operation_id="get_project_job_status_v1",
)
def get_project_job_status_v1(
    job_id: str,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Return current status, progress percentage, and completed payload for ``job_id``."""
    _validate_job_id_or_400(job_id)
    manager = get_job_manager()
    manifest = manager.read_manifest(auth.project_id, job_id)
    if manifest is None:
        raise HTTPException(
            status_code=404, detail=f"Job '{job_id}' not found or expired."
        )
    return manager.serialize_status(manifest)


@router.get(
    "/{job_id}/download",
    summary="Download completed binary artifact (e.g. .zip) for an asynchronous project job",
    operation_id="download_project_job_artifact_v1",
)
def download_project_job_artifact_v1(
    job_id: str,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> FileResponse:
    """Stream a completed job's disk artifact directly to the client."""
    _validate_job_id_or_400(job_id)
    artifact = get_job_manager().get_artifact(auth.project_id, job_id)
    if artifact is None:
        raise HTTPException(
            status_code=404,
            detail=f"Completed artifact for job '{job_id}' not found or expired.",
        )
    art_path, download_filename, media_type = artifact
    return FileResponse(
        path=str(art_path),
        media_type=media_type,
        filename=download_filename,
    )


@router.post(
    "/{job_id}/cancel",
    response_model=AsyncJobStatusResponse,
    summary="Request cooperative cancellation of a queued or running project job",
    operation_id="cancel_project_job_v1",
)
def cancel_project_job_v1(
    job_id: str,
    auth: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Mark an active job as cancelled."""
    _validate_job_id_or_400(job_id)
    cancelled = get_job_manager().request_cancel(auth.project_id, job_id)
    if cancelled is None:
        raise HTTPException(
            status_code=404, detail=f"Job '{job_id}' not found or expired."
        )
    return cancelled
