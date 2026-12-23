"""JSON-Serializable Heavy Job Task Registry for In-Process and Redis Worker Execution.

All heavy subsurface jobs registered here accept pure JSON payloads (zero pickle)
and an execution :class:`~quick_pp.app.backend.services.job_manager.JobContext`,
so the exact same handlers run seamlessly either inside the web process's bounded
thread pool (local/desktop/pytest) or inside a dedicated ``qpp-worker`` container
pulling from Redis.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services.job_manager import JobContext, JobFailureError
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.database import models as db_models

logger = logging.getLogger(__name__)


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
    """Fast (<1 s) metadata-only pre-flight for Project Archive / Interpretation packages."""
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


def task_export_preflight(
    job_ctx: JobContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Execute lightweight or full 10-gate deliverables pre-flight validation."""
    project_id = job_ctx.project_id
    body = dict(payload.get("body") or {})
    lightweight = bool(payload.get("lightweight", False))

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
    db_service._apply_export_scope(run_opts, project_id, filter_list, len(wells_bundle))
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


def task_export_deliverables(
    job_ctx: JobContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Stream a profile-specific handover/deliverables `.zip` directly to the job artifact path."""
    from quick_pp.handover import build_handover_archive_to_path

    project_id = job_ctx.project_id
    body = dict(payload.get("body") or {})
    can_persist = bool(payload.get("can_persist", False))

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


def task_import_handover(
    job_ctx: JobContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Ingest a staged handover `.zip` file into an existing project."""
    from quick_pp.handover import import_handover_archive

    project_id = job_ctx.project_id
    staged_name = str(payload.get("staged_zip_name") or "").strip()
    if not staged_name:
        raise ValueError("Missing staged handover archive filename.")
    zip_path = (job_ctx.job_dir / Path(staged_name).name).resolve()
    if zip_path.parent != job_ctx.job_dir.resolve() or not zip_path.is_file():
        raise ValueError("Staged handover archive is missing or invalid.")

    cleaned_name = payload.get("project_name")
    user_id = payload.get("user_id")
    overwrite_existing = bool(payload.get("overwrite_existing", True))

    try:
        job_ctx.check_cancelled()
        job_ctx.update_progress(
            15, "Extracting & validating handover archive...", force=True
        )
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


def task_multi_well_compute(
    job_ctx: JobContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Run heavy project-wide compute (SHF fitting, FWL optimization, ML training)."""
    from quick_pp.app.backend.services import workspace as ws_service

    project_id = job_ctx.project_id
    op = str(payload.get("operation") or "")
    body = dict(payload.get("body") or {})
    stage_labels = {
        "shf_compute": "Computing multi-well Saturation Height Function...",
        "optimize_fwl": "Optimizing multi-well Free Water Levels (FWL)...",
        "ml_train": "Training multi-well Conformal PIML model...",
    }
    if op not in stage_labels:
        raise ValueError(f"Unsupported multi-well compute operation: {op}")

    job_ctx.check_cancelled()
    job_ctx.update_progress(15, stage_labels[op], force=True)
    if op == "shf_compute":
        parsed = ws_service.WorkspaceShfRequest.model_validate(body)
        res = ws_service.workspace_shf_compute(project_id, parsed)
    elif op == "optimize_fwl":
        parsed = ws_service.WorkspaceOptimizeFwlRequest.model_validate(body)
        res = ws_service.workspace_optimize_fwl(project_id, parsed)
    else:
        parsed = ws_service.WorkspaceMlTrainRequest.model_validate(body)
        res = ws_service.workspace_ml_train(project_id, parsed)
    job_ctx.check_cancelled()
    return sanitize_json_value(res)


def task_report_generate(
    job_ctx: JobContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Generate a Single-Well CPI or Multi-Well FDP report on the shared worker queue."""
    from quick_pp.app.backend.schemas.report import ReportGenerationRequest
    from quick_pp.app.backend.services.report import (
        ReportPrerequisiteError,
        generate_petrophysical_report_service,
    )

    job_ctx.check_cancelled()
    job_ctx.update_progress(
        12, "Generating petrophysical evaluation report...", force=True
    )
    req_data = dict(payload.get("request") or {})
    req_data["project_id"] = job_ctx.project_id
    req = ReportGenerationRequest.model_validate(req_data)
    try:
        res = generate_petrophysical_report_service(req)
        job_ctx.check_cancelled()
        return sanitize_json_value(res.model_dump())
    except ReportPrerequisiteError as exc:
        raise JobFailureError(
            str(exc),
            error_code="REPORT_PREREQUISITES_MISSING",
            extra={
                "sat_basis": exc.sat_basis,
                "missing": exc.missing,
            },
        ) from exc


def task_batch_evaluation_preview(
    job_ctx: JobContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Execute a multi-well batch evaluation preview job on the shared worker queue."""
    from quick_pp.app.backend.api.v1.routers.batch_evaluation import (
        _run_batch_preview_job,
    )
    from quick_pp.app.backend.services.workspace import BatchEvaluationRequest

    preview_id = str(payload.get("preview_id") or "")
    req_data = dict(payload.get("request") or {})
    if not preview_id:
        raise ValueError("Missing preview_id for batch_evaluation_preview task.")
    req = BatchEvaluationRequest.model_validate(req_data)
    job_ctx.check_cancelled()
    job_ctx.update_progress(
        10, f"Running batch evaluation preview {preview_id[:8]}...", force=True
    )
    _run_batch_preview_job(job_ctx.project_id, preview_id, req)
    job_ctx.update_progress(100, "Batch evaluation preview completed.", force=True)
    return {"preview_id": preview_id, "project_id": job_ctx.project_id}


def task_cohort_provision_projects(
    job_ctx: JobContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Clone a Master Template project for each student or lab group in a cohort."""
    from sqlalchemy import select

    from quick_pp.database.project_clone import clone_project

    cohort_id = int(payload["cohort_id"])
    template_project_id = int(payload["template_project_id"])
    mode = str(payload.get("mode") or "per_student").lower()
    name_prefix = str(payload.get("name_prefix") or "").strip()
    skip_existing = bool(payload.get("skip_existing", True))

    created: List[Dict[str, Any]] = []
    skipped: List[str] = []

    with get_db() as session:
        cohort = session.get(db_models.Cohort, cohort_id)
        if cohort is None:
            raise JobFailureError(
                f"Cohort {cohort_id} not found.", error_code="COHORT_NOT_FOUND"
            )
        template = session.get(db_models.Project, template_project_id)
        if template is None:
            raise JobFailureError(
                f"Template project {template_project_id} not found.",
                error_code="TEMPLATE_NOT_FOUND",
            )
        prefix = name_prefix or f"{cohort.code} - {template.name}"

        member_rows = session.execute(
            select(db_models.CohortMember, db_models.User)
            .join(
                db_models.User,
                db_models.CohortMember.user_id == db_models.User.user_id,
            )
            .where(db_models.CohortMember.cohort_id == cohort_id)
            .order_by(db_models.User.username)
        ).all()

        staff_ids = [
            int(u.user_id)
            for cm, u in member_rows
            if cm.role in ("instructor", "ta") and u.is_active
        ]
        students = [
            (cm, u) for cm, u in member_rows if cm.role == "student" and u.is_active
        ]

        existing_names = {
            str(n).strip().lower()
            for (n,) in session.execute(select(db_models.Project.name)).all()
        }

        targets: List[tuple[str, List[tuple[int, str]], Optional[int]]] = []
        if mode == "per_group":
            groups: Dict[str, List[db_models.User]] = {}
            for cm, u in students:
                g_key = (cm.group_label or "").strip() or f"Student-{u.username}"
                groups.setdefault(g_key, []).append(u)
            for g_label, g_users in sorted(groups.items()):
                target_name = f"{prefix} ({g_label})"
                m_roles = [(int(u.user_id), "editor") for u in g_users] + [
                    (sid, "admin") for sid in staff_ids
                ]
                owner_id = staff_ids[0] if staff_ids else int(g_users[0].user_id)
                targets.append((target_name, m_roles, owner_id))
        else:
            for _, u in students:
                target_name = f"{prefix} ({u.username})"
                m_roles = [(int(u.user_id), "editor")] + [
                    (sid, "admin") for sid in staff_ids
                ]
                owner_id = staff_ids[0] if staff_ids else int(u.user_id)
                targets.append((target_name, m_roles, owner_id))

        total = max(1, len(targets))
        for idx, (target_name, m_roles, owner_id) in enumerate(targets, start=1):
            job_ctx.check_cancelled()
            if skip_existing and target_name.lower() in existing_names:
                skipped.append(target_name)
            else:
                cloned = clone_project(
                    session,
                    source_project_id=template_project_id,
                    target_name=target_name,
                    owner_user_id=owner_id,
                    cohort_id=cohort_id,
                    member_roles=m_roles,
                )
                existing_names.add(target_name.lower())
                created.append(cloned)
            pct = min(99, int(round((idx / total) * 95)) + 2)
            job_ctx.update_progress(
                pct, f"Provisioned {idx}/{len(targets)} workspace(s)...", force=True
            )

    job_ctx.update_progress(100, "Cohort workspace provisioning complete.", force=True)
    return {
        "cohort_id": cohort_id,
        "template_project_id": template_project_id,
        "mode": mode,
        "created_count": len(created),
        "skipped_count": len(skipped),
        "created_projects": created,
        "skipped_names": skipped,
    }


def task_cohort_batch_export(
    job_ctx: JobContext, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Compile a grading bundle (.zip) containing cohort project metadata and per-well summaries."""
    import csv
    import io
    import json
    import zipfile

    from sqlalchemy import select

    cohort_id = int(payload["cohort_id"])
    with get_db() as session:
        cohort = session.get(db_models.Cohort, cohort_id)
        if cohort is None:
            raise JobFailureError(
                f"Cohort {cohort_id} not found.", error_code="COHORT_NOT_FOUND"
            )
        projects = (
            session.execute(
                select(db_models.Project)
                .where(
                    db_models.Project.cohort_id == cohort_id,
                    db_models.Project.is_template == 0,
                )
                .order_by(db_models.Project.name)
            )
            .scalars()
            .all()
        )
        summary_rows: List[Dict[str, Any]] = []
        zip_path = job_ctx.artifact_path(f"{cohort.code}_grading_bundle.zip")
        total = max(1, len(projects))

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, proj in enumerate(projects, start=1):
                job_ctx.check_cancelled()
                wells = (
                    session.execute(
                        select(db_models.Well).where(
                            db_models.Well.project_id == proj.project_id
                        )
                    )
                    .scalars()
                    .all()
                )
                runs = (
                    session.execute(
                        select(db_models.CalcRun).where(
                            db_models.CalcRun.project_id == proj.project_id
                        )
                    )
                    .scalars()
                    .all()
                )
                modules = sorted({str(r.module) for r in runs if r.module})
                row = {
                    "project_id": int(proj.project_id),
                    "project_name": proj.name,
                    "is_locked": bool(getattr(proj, "is_locked", 0)),
                    "well_count": len(wells),
                    "well_names": ", ".join(w.name for w in wells),
                    "calc_runs_count": len(runs),
                    "completed_modules": ", ".join(modules),
                    "updated_at": str(proj.updated_at or ""),
                }
                summary_rows.append(row)
                safe_proj = "".join(
                    c if c.isalnum() or c in ("-", "_") else "_" for c in proj.name
                )[:80]
                zf.writestr(
                    f"projects/{proj.project_id}_{safe_proj}/summary.json",
                    json.dumps(
                        sanitize_json_value(
                            {
                                **row,
                                "poro_sat_basis": db_service.get_project_poro_sat_basis(
                                    int(proj.project_id), session=session
                                ),
                                "config_data": proj.config_data or {},
                            }
                        ),
                        indent=2,
                    ),
                )
                pct = min(95, int(round((idx / total) * 90)) + 5)
                job_ctx.update_progress(
                    pct, f"Bundled {idx}/{len(projects)} student project(s)..."
                )

            csv_buf = io.StringIO()
            fieldnames = [
                "project_id",
                "project_name",
                "is_locked",
                "well_count",
                "well_names",
                "calc_runs_count",
                "completed_modules",
                "updated_at",
            ]
            writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
            zf.writestr(f"{cohort.code}_cohort_summary.csv", csv_buf.getvalue())

        job_ctx.register_artifact(
            zip_path,
            download_filename=f"{cohort.code}_grading_bundle.zip",
            media_type="application/zip",
        )

    job_ctx.update_progress(100, "Cohort grading bundle ready.", force=True)
    return {
        "cohort_id": cohort_id,
        "exported_projects": len(summary_rows),
    }


TaskHandler = Callable[[JobContext, Dict[str, Any]], Optional[Dict[str, Any]]]

TASK_REGISTRY: Dict[str, TaskHandler] = {
    "export_preflight": task_export_preflight,
    "export_deliverables": task_export_deliverables,
    "import_handover": task_import_handover,
    "multi_well_compute": task_multi_well_compute,
    "report_generate": task_report_generate,
    "batch_evaluation_preview": task_batch_evaluation_preview,
    "cohort_provision_projects": task_cohort_provision_projects,
    "cohort_batch_export": task_cohort_batch_export,
}


def dispatch_registered_task(
    task_name: str,
    job_ctx: JobContext,
    payload: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Invoke a named JSON task handler from :data:`TASK_REGISTRY`."""
    handler = TASK_REGISTRY.get(str(task_name or ""))
    if handler is None:
        raise ValueError(f"Unknown background task '{task_name}'.")
    return handler(job_ctx, payload)


__all__ = [
    "TASK_REGISTRY",
    "dispatch_registered_task",
    "task_batch_evaluation_preview",
    "task_cohort_batch_export",
    "task_cohort_provision_projects",
    "task_export_deliverables",
    "task_export_preflight",
    "task_import_handover",
    "task_multi_well_compute",
    "task_report_generate",
]
