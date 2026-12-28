"""Petrophysical Report Generation Service package."""

import sys
import types

from fastapi import APIRouter

from quick_pp.app.backend.services.database import (
    _get_merged_dataframe_sync,
    get_project_summary,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import objects as db_objects
from quick_pp.ressum import calc_reservoir_summary

from . import _common as _mod__common
from . import ai_commentary as _mod_ai_commentary
from . import context as _mod_context
from . import data_loaders as _mod_data_loaders
from . import plots as _mod_plots
from . import rendering as _mod_rendering
from . import routes as _mod_routes
from . import service as _mod_service
from . import validation as _mod_validation
from ._common import (
    _ENV_CURVE_ORDER,
    _ENV_CURVE_UNITS,
    _ENV_REASON_LABELS,
    _PERM_TRANS_COLS,
    _REPORT_TIGHT_CEMENT_COLS,
    _REPORTS_STORE,
    _REPORTS_STORE_LOCK,
    _REPORTS_STORE_MAX_ENTRIES,
    _STRATIGRAPHIC_CORRECTIONS,
    BACKEND_DIR,
    GENERIC_PLACEHOLDER_ZONES,
    REPORT_TYPE_PRESETS,
    REPORTS_STATIC_ROOT,
    REPORTS_TEMPLATE_DIR,
    SECTION_ID_ALIASES,
    SECTION_TEMPLATE_MAP,
    ReportPrerequisiteError,
    _classify_curve_provenance,
    _col_series,
    _compute_perm_parity,
    _compute_porosity_parity,
    _dominant_env_reason,
    _ensure_evaluated_curves,
    _iter_project_reports_disk_and_mem,
    _jinja_env,
    _load_saved_project_module_entry,
    _missing_report_curves,
    _normalize_section_id,
    _normalize_zone_name,
    _pluralize,
    _reports_cache_put,
    _resolve_perm_series,
    _resolve_perm_trans_series,
    _resolve_report_litho_model_key,
    _safe_float,
    _sat_basis_names,
    _select_conditioned_curve,
)
from .ai_commentary import (
    synthesize_domain_ai_commentary,
)
from .context import (
    _collect_calc_run_provenance,
    build_report_context,
    get_compact_report_context,
)
from .data_loaders import (
    _build_rock_typing_narrative,
    _build_shf_reconciliation_sentence,
    _collect_relperm_summary,
    _compute_field_summary,
    _gather_and_analyze_fpt_data,
    _load_project_wells_fast,
)
from .plots import (
    SINGLE_WELL_DEFAULT_SECTIONS,
    _build_sections_config,
    _generate_all_report_plots,
    _generate_all_report_plots_scoped,
)
from .rendering import (
    _LATEX_SYMBOLS,
    _PDF_RENDER_SEMAPHORE,
    _PDF_RENDER_SEMAPHORE_LOCK,
    _extract_braced,
    _find_browser_executable,
    _get_pdf_render_semaphore,
    _latex_to_html,
    _load_report_state,
    _localize_static_urls,
    _persist_report_state,
    _render_markdown_body_to_html,
    _render_pdf_with_browser,
    _render_sections_and_base_markdown,
    _strip_latex_for_pdf_text,
    compile_report_to_pdf,
    render_report_print_html,
)
from .routes import (
    _REPORT_JOBS,
    _REPORT_JOBS_DIR,
    _job_path,
    _load_job,
    _run_report_job,
    _save_job,
    api_download_report_pdf,
    api_enhance_report_with_ai,
    api_generate_project_report,
    api_get_project_report_context,
    api_get_report,
    api_get_report_job_status,
    api_list_project_reports,
    api_print_report_html,
    api_update_full_report,
    api_update_report_section,
)
from .service import (
    enhance_report_with_ai_service,
    generate_petrophysical_report_service,
    get_latest_project_report,
    update_full_report_markdown_service,
    update_report_section_service,
)
from .validation import (
    _GATE_BLOCKING_STATUSES,
    _GATE_REVIEW_STATUSES,
    summarize_gate_checks,
    validate_fdp_report_payload,
)

__all__ = [
    "BACKEND_DIR",
    "GENERIC_PLACEHOLDER_ZONES",
    "REPORTS_STATIC_ROOT",
    "REPORTS_TEMPLATE_DIR",
    "REPORT_TYPE_PRESETS",
    "ReportPrerequisiteError",
    "SECTION_ID_ALIASES",
    "SECTION_TEMPLATE_MAP",
    "SINGLE_WELL_DEFAULT_SECTIONS",
    "_ENV_CURVE_ORDER",
    "_ENV_CURVE_UNITS",
    "_ENV_REASON_LABELS",
    "_GATE_BLOCKING_STATUSES",
    "_GATE_REVIEW_STATUSES",
    "_LATEX_SYMBOLS",
    "_PDF_RENDER_SEMAPHORE",
    "_PDF_RENDER_SEMAPHORE_LOCK",
    "_PERM_TRANS_COLS",
    "_REPORTS_STORE",
    "_REPORTS_STORE_LOCK",
    "_REPORTS_STORE_MAX_ENTRIES",
    "_REPORT_JOBS",
    "_REPORT_JOBS_DIR",
    "_REPORT_TIGHT_CEMENT_COLS",
    "_STRATIGRAPHIC_CORRECTIONS",
    "_build_rock_typing_narrative",
    "_build_sections_config",
    "_build_shf_reconciliation_sentence",
    "_classify_curve_provenance",
    "_col_series",
    "_collect_calc_run_provenance",
    "_collect_relperm_summary",
    "_compute_field_summary",
    "_compute_perm_parity",
    "_compute_porosity_parity",
    "_dominant_env_reason",
    "_ensure_evaluated_curves",
    "_extract_braced",
    "_find_browser_executable",
    "_gather_and_analyze_fpt_data",
    "_generate_all_report_plots",
    "_generate_all_report_plots_scoped",
    "_get_merged_dataframe_sync",
    "_get_pdf_render_semaphore",
    "_iter_project_reports_disk_and_mem",
    "_jinja_env",
    "_job_path",
    "_latex_to_html",
    "_load_job",
    "_load_project_wells_fast",
    "_load_report_state",
    "_load_saved_project_module_entry",
    "_localize_static_urls",
    "_missing_report_curves",
    "_normalize_section_id",
    "_normalize_zone_name",
    "_persist_report_state",
    "_pluralize",
    "_render_markdown_body_to_html",
    "_render_pdf_with_browser",
    "_render_sections_and_base_markdown",
    "_reports_cache_put",
    "_resolve_perm_series",
    "_resolve_perm_trans_series",
    "_resolve_report_litho_model_key",
    "_run_report_job",
    "_safe_float",
    "_sat_basis_names",
    "_save_job",
    "_select_conditioned_curve",
    "_strip_latex_for_pdf_text",
    "api_download_report_pdf",
    "api_enhance_report_with_ai",
    "api_generate_project_report",
    "api_get_project_report_context",
    "api_get_report",
    "api_get_report_job_status",
    "api_list_project_reports",
    "api_print_report_html",
    "api_update_full_report",
    "api_update_report_section",
    "build_report_context",
    "calc_reservoir_summary",
    "compile_report_to_pdf",
    "db_objects",
    "enhance_report_with_ai_service",
    "generate_petrophysical_report_service",
    "get_compact_report_context",
    "get_db",
    "get_latest_project_report",
    "get_project_summary",
    "render_report_print_html",
    "router",
    "summarize_gate_checks",
    "synthesize_domain_ai_commentary",
    "update_full_report_markdown_service",
    "update_report_section_service",
    "validate_fdp_report_payload",
]

router = APIRouter()
router.include_router(_mod_routes.router)

_SUBMODULES = (
    _mod__common,
    _mod_data_loaders,
    _mod_validation,
    _mod_context,
    _mod_ai_commentary,
    _mod_plots,
    _mod_rendering,
    _mod_service,
    _mod_routes,
)


class _ReportFacadeModule(types.ModuleType):
    """Propagate module-level monkeypatches to report submodules."""

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if name.startswith("__") and name.endswith("__"):
            return
        for _sub in _SUBMODULES:
            if name in _sub.__dict__:
                setattr(_sub, name, value)


sys.modules[__name__].__class__ = _ReportFacadeModule
