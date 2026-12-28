"""Report service submodule: service."""

from datetime import datetime
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Union,
)
from uuid import uuid4

from quick_pp.app.backend.schemas.report import (
    ReportAiEnhanceRequest,
    ReportFullMarkdownUpdateRequest,
    ReportGenerationRequest,
    ReportGenerationResponse,
    ReportSectionConfig,
)

from ._common import (
    _iter_project_reports_disk_and_mem,
    _normalize_section_id,
)
from .ai_commentary import synthesize_domain_ai_commentary
from .context import build_report_context
from .plots import (
    _build_sections_config,
    _generate_all_report_plots,
)
from .rendering import (
    _load_report_state,
    _persist_report_state,
    _render_sections_and_base_markdown,
    compile_report_to_pdf,
)


def get_latest_project_report(project_id: Union[int, str]) -> Optional[Dict[str, Any]]:
    matching = _iter_project_reports_disk_and_mem(project_id)
    if not matching:
        return None
    matching.sort(
        key=lambda x: str(x.get("updated_at") or x.get("created_at") or ""),
        reverse=True,
    )
    return matching[0]


def generate_petrophysical_report_service(
    req: ReportGenerationRequest,
) -> ReportGenerationResponse:
    """Orchestrate full FDP Petrophysical Report generation."""
    report_id = f"rpt_{uuid4().hex[:10]}"
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M")

    effective_ai = (
        req.include_ai_summary
        if req.include_ai_summary is not None
        else req.include_ai_commentary
    )

    sections_cfg = _build_sections_config(
        report_type=req.report_type,
        requested_sections=req.sections,
        include_ai_commentary=effective_ai,
    )
    enabled_ids = {s.section_id for s in sections_cfg if s.enabled}

    context = build_report_context(
        project_id=req.project_id,
        well_names=req.well_names,
        cutoffs=req.cutoffs,
        zones=req.zones,
        target_zones=req.target_zones,
        fwl_tvdss=req.fwl_tvdss,
        min_depth=req.min_depth,
        max_depth=req.max_depth,
        enabled_section_ids=enabled_ids,
        model_params=req.model_params,
        sat_basis=req.sat_basis,
        depth_unit=req.depth_unit,
    )

    effective_title = req.report_title or req.title
    if req.report_type == "SINGLE_WELL_CPI" and effective_title in (
        "Field Development Plan (FDP) Petrophysical Evaluation Report",
        "Field Development Plan - Petrophysical Evaluation Report",
        "Single-Well Petrophysical CPI & Evaluation Dossier",
        "",
    ):
        focal_w = context["well_names"][0] if context["well_names"] else "Active Well"
        effective_title = f"Well {focal_w} — Petrophysical CPI & Evaluation Dossier"

    assets = _generate_all_report_plots(
        report_id, context, enabled_ids, report_type=req.report_type
    )
    ai_commentary = (
        synthesize_domain_ai_commentary(
            context,
            provider=req.provider or "native_mcp",
            model=req.model,
            api_key=req.api_key,
            base_url=req.base_url,
            report_type=req.report_type,
        )
        if effective_ai
        else {}
    )

    full_md, section_contents = _render_sections_and_base_markdown(
        title=effective_title,
        author=req.author,
        report_type=req.report_type,
        generation_date=now_iso,
        context=context,
        sections_cfg=sections_cfg,
        ai_commentary=ai_commentary,
        assets=assets,
    )

    flat_asset_urls: Dict[str, Any] = {}
    for k, v in assets.items():
        if v:
            flat_asset_urls[k] = v

    pid_str = str(context["project_id"])
    print_html_url = f"/quick_pp/projects/{pid_str}/reports/{report_id}/print"
    pdf_url = f"/quick_pp/projects/{pid_str}/reports/{report_id}/pdf"

    compact_ctx = {k: v for k, v in context.items() if not k.startswith("_")}
    report_state: Dict[str, Any] = {
        "report_id": report_id,
        "project_id": pid_str,
        "project_name": context["project_name"],
        "title": effective_title,
        "author": req.author,
        "report_type": req.report_type,
        "well_names": context["well_names"],
        "sections": [s.model_dump() for s in sections_cfg],
        "section_contents": section_contents,
        "markdown_content": full_md,
        "asset_urls": flat_asset_urls,
        "pdf_download_url": pdf_url,
        "print_html_url": print_html_url,
        "context_summary": compact_ctx,
        "ai_commentary": ai_commentary,
        "created_at": now_iso,
        "updated_at": now_iso,
    }
    _persist_report_state(report_state)

    if req.export_format in ("pdf", "both"):
        compile_report_to_pdf(report_id)

    return ReportGenerationResponse(**report_state)


def update_report_section_service(
    report_id: str,
    section_id: str,
    markdown_content: str,
    title: Optional[str] = None,
    custom_notes: Optional[str] = None,
) -> ReportGenerationResponse:
    """Update a single section's Markdown content in an existing report and re-assemble the document."""
    state = _load_report_state(report_id)
    norm_sid = _normalize_section_id(section_id)
    sec_contents: Dict[str, str] = dict(state.get("section_contents") or {})
    sec_contents[norm_sid] = markdown_content.strip()

    sections_raw = state.get("sections") or []
    updated_sections: List[ReportSectionConfig] = []
    found = False
    for s_dict in sections_raw:
        s_cfg = ReportSectionConfig(**s_dict) if isinstance(s_dict, dict) else s_dict
        if _normalize_section_id(s_cfg.section_id) == norm_sid:
            s_cfg.section_id = norm_sid
            s_cfg.enabled = True
            if title:
                s_cfg.title = title
            if custom_notes is not None:
                s_cfg.custom_notes = custom_notes
            found = True
        updated_sections.append(s_cfg)

    if not found:
        updated_sections.append(
            ReportSectionConfig(
                section_id=norm_sid,
                title=title or norm_sid.replace("_", " ").title(),
                enabled=True,
                custom_notes=custom_notes,
            )
        )

    # Re-assemble full markdown preserving YAML frontmatter
    rendered_blocks = []
    for s_cfg in updated_sections:
        if s_cfg.enabled and s_cfg.section_id in sec_contents:
            rendered_blocks.append(sec_contents[s_cfg.section_id])

    frontmatter = (
        f"---\n"
        f'title: "{state.get("title", "Field Development Plan Report")}"\n'
        f'project: "{state.get("project_name", "")}"\n'
        f'date: "{state.get("created_at", "")}"\n'
        f'author: "{state.get("author", "quick_pp Petrophysical Team")}"\n'
        f'report_type: "{state.get("report_type", "FDP_FULL")}"\n'
        f'platform: "Prepared with quick_pp — Quantitative Petrophysics & Reservoir Evaluation Suite"\n'
        f'version: "1.0"\n'
        f"---\n\n"
    )
    full_md = frontmatter + '\n\n<div class="page-break"></div>\n\n'.join(
        rendered_blocks
    )

    state["sections"] = [s.model_dump() for s in updated_sections]
    state["section_contents"] = sec_contents
    state["markdown_content"] = full_md
    state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    _persist_report_state(state)

    return ReportGenerationResponse(**state)


def update_full_report_markdown_service(
    report_id: str,
    req: ReportFullMarkdownUpdateRequest,
) -> ReportGenerationResponse:
    """Update the full Markdown content of an existing report."""
    state = _load_report_state(report_id)
    state["markdown_content"] = req.markdown_content
    if req.title:
        state["title"] = req.title
    if req.author:
        state["author"] = req.author
    state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    _persist_report_state(state)
    return ReportGenerationResponse(**state)


def enhance_report_with_ai_service(
    report_id: str,
    req: ReportAiEnhanceRequest,
) -> ReportGenerationResponse:
    """Enhance report sections with AI domain narrative."""
    state = _load_report_state(report_id)
    ctx = state.get("context_summary") or build_report_context(
        int(state["project_id"]), state.get("well_names")
    )
    ai_commentary = synthesize_domain_ai_commentary(
        ctx,
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
        base_url=req.base_url,
        custom_instruction=req.instruction,
        report_type=state.get("report_type", "FDP_FULL"),
    )
    state["ai_commentary"] = ai_commentary

    sections_cfg = [
        ReportSectionConfig(**s) if isinstance(s, dict) else s
        for s in (state.get("sections") or [])
    ]
    for s in sections_cfg:
        if req.section_ids is None or s.section_id in req.section_ids:
            s.include_ai_commentary = True

    # Re-render sections that are in req.section_ids (or all if None)
    existing_overrides = dict(state.get("section_contents") or {})
    if req.section_ids:
        for sid in req.section_ids:
            existing_overrides.pop(sid, None)
    else:
        existing_overrides.clear()

    full_md, sec_contents = _render_sections_and_base_markdown(
        title=state["title"],
        author=state["author"],
        report_type=state.get("report_type", "FDP_FULL"),
        generation_date=state["created_at"],
        context=ctx,
        sections_cfg=sections_cfg,
        ai_commentary=ai_commentary,
        assets=state.get("asset_urls") or {},
        existing_section_overrides=existing_overrides,
    )

    state["sections"] = [s.model_dump() for s in sections_cfg]
    state["section_contents"] = sec_contents
    state["markdown_content"] = full_md
    state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    _persist_report_state(state)
    return ReportGenerationResponse(**state)
