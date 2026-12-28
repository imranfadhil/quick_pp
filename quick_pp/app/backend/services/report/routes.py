"""Report service submodule: routes."""

import json
from pathlib import Path
from typing import (
    Any,
    Dict,
    Optional,
)
from uuid import uuid4

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
)
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
)

from quick_pp import logger
from quick_pp.app.backend.schemas.report import (
    ReportAiEnhanceRequest,
    ReportFullMarkdownUpdateRequest,
    ReportGenerationRequest,
    ReportGenerationResponse,
    ReportSectionUpdateRequest,
)

from ._common import (
    REPORTS_STATIC_ROOT,
    ReportPrerequisiteError,
    _iter_project_reports_disk_and_mem,
)
from .context import get_compact_report_context
from .rendering import (
    _load_report_state,
    compile_report_to_pdf,
    render_report_print_html,
)
from .service import (
    enhance_report_with_ai_service,
    generate_petrophysical_report_service,
    update_full_report_markdown_service,
    update_report_section_service,
)

router = APIRouter()


@router.get(
    "/projects/{project_id}/reports/context",
    summary="Get compact petrophysical report context for a project",
)
def api_get_project_report_context(
    project_id: int,
    wells: Optional[str] = Query(None, description="Comma-separated well names or ALL"),
    zones: Optional[str] = Query(None, description="Comma-separated zone names"),
):
    """Return compact JSON digest of project parameters, QA/QC flags, and zonal reservoir summary."""
    try:
        well_list = (
            [w.strip() for w in wells.split(",") if w.strip()] if wells else None
        )
        zone_list = (
            [z.strip() for z in zones.split(",") if z.strip()] if zones else None
        )
        return get_compact_report_context(
            project_id, well_names=well_list, zones=zone_list
        )
    except ReportPrerequisiteError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to build report context: {e}"
        ) from e


_REPORT_JOBS: Dict[str, Dict[str, Any]] = {}


# Job state is also written to disk. The backend runs several gunicorn workers on Linux, and a status poll
# can reach a different worker than the one that started the job, so an in-memory dict alone returns 404.
_REPORT_JOBS_DIR = REPORTS_STATIC_ROOT / "_jobs"


def _job_path(job_id: str) -> Path:
    safe = "".join(c for c in str(job_id) if c.isalnum() or c in ("_", "-"))
    return _REPORT_JOBS_DIR / f"{safe}.json"


def _save_job(job_id: str, state: Dict[str, Any]) -> None:
    from quick_pp.app.backend.services.demo_guard import get_current_demo_session_id

    sid = get_current_demo_session_id()
    if sid and not state.get("demo_session_id"):
        state["demo_session_id"] = sid
    _REPORT_JOBS[job_id] = state
    try:
        _REPORT_JOBS_DIR.mkdir(parents=True, exist_ok=True)
        path = _job_path(job_id)
        tmp = path.with_suffix(f".{uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(state, default=str), encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:
        logger.warning(f"Could not persist report job {job_id} to disk: {exc}")


def _load_job(job_id: str) -> Optional[Dict[str, Any]]:
    path = _job_path(job_id)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"Could not read report job {job_id} from disk: {exc}")
    return _REPORT_JOBS.get(job_id)


def _run_report_job(job_id: str, req: ReportGenerationRequest) -> None:
    try:
        res = generate_petrophysical_report_service(req)
        _save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "completed",
                "report": res.model_dump(),
                "error": None,
            },
        )
    except ReportPrerequisiteError as e:
        # Expected user-fixable condition: log without a stack trace and return a structured failure.
        logger.warning(f"Background report job {job_id} blocked: {e}")
        _save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "failed",
                "report": None,
                "error": str(e),
                "error_code": "REPORT_PREREQUISITES_MISSING",
                "sat_basis": e.sat_basis,
                "missing": e.missing,
            },
        )
    except Exception as e:
        logger.exception(f"Background report job {job_id} failed: {e}")
        _save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "failed",
                "report": None,
                "error": str(e),
            },
        )


@router.post(
    "/projects/{project_id}/reports/generate",
    summary="Generate an FDP Petrophysical Evaluation Report (Markdown + Plots + optional PDF)",
)
def api_generate_project_report(
    project_id: int,
    req: ReportGenerationRequest,
    async_job: bool = Query(
        False,
        description="Run report generation in background and return job_id immediately to prevent reverse-proxy HTTP 524 timeouts",
    ),
):
    """Generate a standardized 10-section FDP Petrophysical Report for the specified project and wells."""
    req.project_id = project_id
    if async_job:
        from quick_pp.app.backend.services.job_manager import get_job_manager

        submitted = get_job_manager().submit_task(
            project_id=project_id,
            job_type="report_generate",
            task_name="report_generate",
            task_payload={"request": req.model_dump(mode="json")},
            initial_stage="Queued report generation...",
        )
        return {
            "job_id": submitted["job_id"],
            "status": "running",
            "queue_position": submitted.get("queue_position"),
        }

    try:
        return generate_petrophysical_report_service(req)
    except ReportPrerequisiteError as e:
        logger.warning(f"Report blocked for project {project_id}: {e}")
        raise HTTPException(status_code=422, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        logger.exception(f"Report generation error for project {project_id}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to generate report: {e}"
        ) from e


@router.get(
    "/projects/{project_id}/reports/jobs/{job_id}",
    summary="Poll background report generation job status",
)
def api_get_report_job_status(project_id: int, job_id: str):
    """Return status and completed payload for an asynchronous report generation job."""
    from quick_pp.app.backend.services.job_manager import get_job_manager

    mgr = get_job_manager()
    manifest = mgr.read_manifest(project_id, job_id)
    if manifest is not None:
        raw_status = str(manifest.get("status") or "running")
        mapped_status = (
            "running"
            if raw_status in ("queued", "running")
            else "completed"
            if raw_status == "completed"
            else "failed"
        )
        payload_out: Dict[str, Any] = {
            "job_id": manifest["job_id"],
            "status": mapped_status,
            "progress": int(manifest.get("progress", 0)),
            "stage": str(manifest.get("stage") or ""),
            "queue_position": (
                mgr.get_queue_position(job_id) if raw_status == "queued" else None
            ),
            "report": manifest.get("result") if mapped_status == "completed" else None,
            "error": manifest.get("error"),
        }
        if manifest.get("error_code"):
            payload_out["error_code"] = manifest["error_code"]
        extra_details = manifest.get("error_details")
        if isinstance(extra_details, dict):
            for k, v in extra_details.items():
                payload_out.setdefault(k, v)
        return payload_out

    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Report job '{job_id}' not found.")
    return job


@router.get(
    "/projects/{project_id}/reports",
    summary="List generated reports for a project",
)
def api_list_project_reports(project_id: int):
    """Return metadata for reports generated in this project across all workers."""
    pid_str = str(project_id)
    items = []
    for data in _iter_project_reports_disk_and_mem(project_id):
        rpt_id = str(data.get("report_id") or "")
        items.append(
            {
                "report_id": rpt_id,
                "project_id": pid_str,
                "title": data.get("title"),
                "author": data.get("author"),
                "report_type": data.get("report_type"),
                "well_names": data.get("well_names", []),
                "created_at": data.get("created_at"),
                "updated_at": data.get("updated_at"),
                "pdf_download_url": data.get("pdf_download_url"),
                "print_html_url": data.get("print_html_url"),
            }
        )
    items.sort(
        key=lambda x: str(x.get("updated_at") or x.get("created_at") or ""),
        reverse=True,
    )
    return {"project_id": project_id, "reports": items}


@router.get(
    "/projects/{project_id}/reports/{report_id}",
    response_model=ReportGenerationResponse,
    summary="Retrieve a generated petrophysical report by ID",
)
def api_get_report(project_id: int, report_id: str):
    """Retrieve the full Markdown content, section breakdowns, and asset URLs for a report."""
    try:
        state = _load_report_state(report_id)
        return ReportGenerationResponse(**state)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.put(
    "/projects/{project_id}/reports/{report_id}",
    response_model=ReportGenerationResponse,
    summary="Update full Markdown content of a report",
)
def api_update_full_report(
    project_id: int,
    report_id: str,
    req: ReportFullMarkdownUpdateRequest,
):
    """Save edited Markdown content back to the report store."""
    try:
        return update_full_report_markdown_service(report_id, req)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.patch(
    "/projects/{project_id}/reports/{report_id}/sections/{section_id}",
    response_model=ReportGenerationResponse,
    summary="Update a specific section of a petrophysical report",
)
@router.put(
    "/projects/{project_id}/reports/{report_id}/sections/{section_id}",
    response_model=ReportGenerationResponse,
    summary="Update a specific section of a petrophysical report",
)
def api_update_report_section(
    project_id: int,
    report_id: str,
    section_id: str,
    req: ReportSectionUpdateRequest,
):
    """Update a single section's Markdown content and re-compile the master Markdown document."""
    try:
        return update_report_section_service(
            report_id=report_id,
            section_id=section_id,
            markdown_content=req.markdown_content,
            title=req.title,
            custom_notes=req.custom_notes,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.post(
    "/projects/{project_id}/reports/{report_id}/enhance",
    response_model=ReportGenerationResponse,
    summary="Enhance report sections with AI technical interpretation narrative",
)
def api_enhance_report_with_ai(
    project_id: int,
    report_id: str,
    req: ReportAiEnhanceRequest,
):
    """Synthesize or refine grounded Lead Petrophysicist commentary across the report."""
    try:
        return enhance_report_with_ai_service(report_id, req)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"AI enhancement failed: {e}"
        ) from e


@router.get(
    "/projects/{project_id}/reports/{report_id}/pdf",
    summary="Compile and download the FDP Petrophysical Report as a PDF file",
)
def api_download_report_pdf(project_id: int, report_id: str):
    """Compile the current report state into a multi-page PDF and stream it as a file download."""
    try:
        state = _load_report_state(report_id)
        pdf_path = compile_report_to_pdf(report_id)
        safe_proj = "".join(
            c if c.isalnum() or c in ("-", "_") else "_"
            for c in str(state.get("project_name", "project"))
        )
        if state.get("report_type") == "SINGLE_WELL_CPI":
            w_str = (state.get("well_names") or ["Well"])[0]
            safe_well = "".join(
                c if c.isalnum() or c in ("-", "_") else "_" for c in str(w_str)
            )
            filename = f"Well_CPI_Dossier_{safe_well}_{report_id}.pdf"
        else:
            filename = f"FDP_Petrophysical_Report_{safe_proj}_{report_id}.pdf"
        return FileResponse(
            path=str(pdf_path),
            media_type="application/pdf",
            filename=filename,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        logger.exception(f"PDF export failed for {report_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to export PDF: {e}") from e


@router.get(
    "/projects/{project_id}/reports/{report_id}/print",
    response_class=HTMLResponse,
    summary="Render A4 print-styled HTML report with KaTeX math and embedded figures",
)
def api_print_report_html(
    project_id: int,
    report_id: str,
    auto_print: bool = Query(
        False, description="Automatically trigger browser Print-to-PDF dialog"
    ),
):
    """Serve a print-ready A4 HTML document with KaTeX math rendering and corporate print CSS."""
    try:
        html_doc = render_report_print_html(report_id, auto_print=auto_print)
        return HTMLResponse(content=html_doc)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
