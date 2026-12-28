"""Domain v1 Router: Single-Well Workflow Basis of Evaluation Summary.

Aggregates the latest executed ``CalcRun``, append-only ``ParameterSet`` metadata,
lineage DAG staleness report, elevation datum completeness, API RP 40 core basis
summary, and audited manual depth-interval overrides into a single lightweight
read-only endpoint for peer review and day-to-day petrophysical QC.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedWellContext,
    require_well_read_access,
)
from quick_pp.app.backend.services.provenance import (
    _serialize_calc_run,
    classify_curve_conditioning_tier,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.core.lineage_dag import (
    compute_staleness_from_runs,
    get_stage_for_curve,
)
from quick_pp.database.models import (
    CalcRun,
    CoreMeasurement,
    CoreSample,
    Curve,
    ParameterSet,
    Well,
    WellSurvey,
)

router = APIRouter(prefix="/projects", tags=["Provenance"])

# Canonical single-well workflow stage order matching WorkflowStepper.svelte
_STAGE_SPECS: Sequence[Dict[str, Any]] = (
    {
        "stage_key": "qaqc-env",
        "step_id": "qaqc",
        "step_num": 2,
        "label": "Environmental Corrections",
        "group_label": "Data & QAQC",
    },
    {
        "stage_key": "qaqc-badhole",
        "step_id": "qaqc",
        "step_num": 2,
        "label": "Badhole Detection",
        "group_label": "Data & QAQC",
    },
    {
        "stage_key": "qaqc-rhob-recon",
        "step_id": "qaqc",
        "step_num": 2,
        "label": "Bulk Density Reconstruction",
        "group_label": "Data & QAQC",
    },
    {
        "stage_key": "qaqc-enhance",
        "step_id": "qaqc",
        "step_num": 2,
        "label": "Log Resolution Enhancement",
        "group_label": "Data & QAQC",
    },
    {
        "stage_key": "hc_correction",
        "step_id": "qaqc",
        "step_num": 2,
        "label": "Hydrocarbon Correction",
        "group_label": "Data & QAQC",
    },
    {
        "stage_key": "qaqc-align",
        "step_id": "qaqc",
        "step_num": 2,
        "label": "Core-to-Log Depth Shift",
        "group_label": "Data & QAQC",
    },
    {
        "stage_key": "lithology",
        "step_id": "litho-poro",
        "step_num": 3,
        "label": "Lithology & Shale Volume",
        "group_label": "Lithology & Porosity",
    },
    {
        "stage_key": "porosity",
        "step_id": "litho-poro",
        "step_num": 3,
        "label": "Porosity Evaluation",
        "group_label": "Lithology & Porosity",
        "aliases": ("porosity", "litho-poro"),
    },
    {
        "stage_key": "saturation",
        "step_id": "saturation",
        "step_num": 4,
        "label": "Water Saturation",
        "group_label": "Saturation",
    },
    {
        "stage_key": "permeability",
        "step_id": "perm",
        "step_num": 5,
        "label": "Permeability Estimation",
        "group_label": "Permeability",
    },
    {
        "stage_key": "source_rock",
        "step_id": "litho-poro",
        "step_num": 3,
        "label": "Source Rock / TOC",
        "group_label": "Source Rock",
    },
    {
        "stage_key": "ressum",
        "step_id": "ressum",
        "step_num": 6,
        "label": "Reservoir Summary & Net Pay",
        "group_label": "Reservoir Summary",
    },
    {
        "stage_key": "fpt",
        "step_id": "ancillary",
        "step_num": 1,
        "label": "Fluid Pressure Testing (FPT)",
        "group_label": "Well & Ancillary",
    },
)

_PERM_BASIS_MARKERS: Dict[str, str] = {
    "CPERM_AIR": "Ambient Air",
    "CPERM_KLINK": "Klinkenberg",
    "CPERM_NOBP": "NOBP Stress",
    "CPERM": "Unspecified / Core Perm",
    "CPORE_NOBP": "NOBP Porosity",
    "CPORE": "Core Porosity",
}

_ZONE_PARAM_HINT_KEYS = (
    "zone_params",
    "zone_overrides",
    "electrical_zones",
    "by_zone",
    "per_zone",
    "fluid_systems",
)


class DatumSummary(BaseModel):
    """Elevation datum & depth reference metadata for a well."""

    depth_uom: Optional[str] = None
    kb_elev: Optional[float] = None
    df_elev: Optional[float] = None
    gl_elev: Optional[float] = None
    water_depth: Optional[float] = None
    air_gap: Optional[float] = None
    depth_reference: Optional[str] = None
    has_survey: bool = False
    survey_point_count: int = 0
    missing_datum_warning: bool = False


class CoreBasisSummary(BaseModel):
    """API RP 40 core measurement & permeability basis homogeneity summary."""

    total_samples: int = 0
    drying_methods: List[str] = Field(default_factory=list)
    property_names: List[str] = Field(default_factory=list)
    perm_bases_detected: List[str] = Field(default_factory=list)
    mixed_perm_basis_warning: bool = False


class WorkflowBasisStage(BaseModel):
    """Summary of the latest executed CalcRun for one single-well workflow stage."""

    stage_key: str
    step_id: str
    step_num: int
    label: str
    group_label: str
    status: Literal["executed", "stale", "not_run"]
    run_count: int = 0
    param_set_version: Optional[int] = None
    param_origin: Optional[str] = None
    zone_override_count: int = 0
    zone_override_keys: List[str] = Field(default_factory=list)
    input_tiers: List[str] = Field(default_factory=list)
    stale_curves: List[str] = Field(default_factory=list)
    stale_reasons: List[str] = Field(default_factory=list)
    latest_run: Optional[Dict[str, Any]] = None
    previous_run: Optional[Dict[str, Any]] = None


class ManualOverrideSummary(BaseModel):
    """Audited manual depth-interval curve override entry."""

    run_id: str
    ts_utc: str
    triggered_by: Optional[str] = None
    curve_names: List[str] = Field(default_factory=list)
    top_depth: Optional[float] = None
    bottom_depth: Optional[float] = None
    reason: Optional[str] = None
    override_metadata: Optional[Dict[str, Any]] = None


class StaleSummary(BaseModel):
    """Aggregated DAG staleness metrics for the well."""

    stale_count: int = 0
    stale_curve_names: List[str] = Field(default_factory=list)
    stale_stage_keys: List[str] = Field(default_factory=list)


class WorkflowBasisCounts(BaseModel):
    """High-level execution counters for the single-well workflow."""

    executed_stages: int = 0
    stale_stages: int = 0
    not_run_stages: int = 0
    total_runs: int = 0
    manual_override_count: int = 0


class WorkflowBasisResponse(BaseModel):
    """Lightweight single-well Basis of Evaluation summary payload."""

    project_id: int
    well_id: int
    well_name: str
    uwi: str
    datum: DatumSummary
    core_basis: CoreBasisSummary
    stages: List[WorkflowBasisStage]
    manual_overrides: List[ManualOverrideSummary]
    stale_summary: StaleSummary
    summary_counts: WorkflowBasisCounts
    generated_at_utc: str


def _optional_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _extract_zone_override_keys(params: Dict[str, Any]) -> List[str]:
    found: List[str] = []
    for k in _ZONE_PARAM_HINT_KEYS:
        raw = params.get(k)
        if isinstance(raw, dict) and raw:
            found.extend(str(zk) for zk in raw.keys())
        elif isinstance(raw, list) and raw:
            found.append(f"{k}({len(raw)})")
    # Preserve order while deduplicating
    return list(dict.fromkeys(found))


def _extract_input_tiers(latest_run: Dict[str, Any]) -> List[str]:
    tiers: List[str] = []
    for inp in latest_run.get("inputs_used") or []:
        if not isinstance(inp, dict):
            continue
        tier = inp.get("tier") or classify_curve_conditioning_tier(
            str(inp.get("mnemonic") or inp.get("curve") or "")
        )
        if tier and tier != "unknown" and tier not in tiers:
            tiers.append(str(tier))
    return tiers


def _build_datum_summary(well: Well, survey_count: int) -> DatumSummary:
    hdr = well.header_data if isinstance(well.header_data, dict) else {}
    kb = _optional_finite_float(hdr.get("kb_elev") or hdr.get("kb") or hdr.get("ekb"))
    df = _optional_finite_float(hdr.get("df_elev") or hdr.get("df") or hdr.get("edf"))
    gl = _optional_finite_float(hdr.get("gl_elev") or hdr.get("gl") or hdr.get("egl"))
    wd = _optional_finite_float(hdr.get("water_depth") or hdr.get("water_depth_m"))
    ag = _optional_finite_float(hdr.get("air_gap") or hdr.get("air_gap_m"))
    depth_ref = (
        str(hdr.get("depth_reference") or hdr.get("elevation_ref")).strip()
        if hdr.get("depth_reference") or hdr.get("elevation_ref")
        else None
    )
    missing_datum = kb is None and df is None and gl is None
    return DatumSummary(
        depth_uom=well.depth_uom,
        kb_elev=kb,
        df_elev=df,
        gl_elev=gl,
        water_depth=wd,
        air_gap=ag,
        depth_reference=depth_ref,
        has_survey=survey_count > 0,
        survey_point_count=survey_count,
        missing_datum_warning=missing_datum,
    )


def _build_core_basis_summary(
    samples: Sequence[CoreSample],
    prop_names: Sequence[str],
) -> CoreBasisSummary:
    drying_methods = sorted(
        {
            str(s.drying_method).strip()
            for s in samples
            if s.drying_method and str(s.drying_method).strip()
        }
    )
    props_sorted = sorted(
        {str(p).strip().upper() for p in prop_names if str(p).strip()}
    )
    perm_bases: List[str] = []
    for p in props_sorted:
        label = _PERM_BASIS_MARKERS.get(p)
        if label and p.startswith("CPERM") and label not in perm_bases:
            perm_bases.append(label)
    distinct_explicit = [b for b in perm_bases if b != "Unspecified / Core Perm"]
    mixed_warning = len(distinct_explicit) > 1
    return CoreBasisSummary(
        total_samples=len(samples),
        drying_methods=drying_methods,
        property_names=props_sorted,
        perm_bases_detected=perm_bases,
        mixed_perm_basis_warning=mixed_warning,
    )


@router.get(
    "/{project_id}/wells/{well_name}/workflow-basis",
    response_model=WorkflowBasisResponse,
    summary="Get lightweight single-well Basis of Evaluation summary",
    operation_id="get_well_workflow_basis_v1",
)
def get_well_workflow_basis(
    ctx: AuthorizedWellContext = Depends(require_well_read_access),
) -> WorkflowBasisResponse:
    """Return latest executed CalcRun per stage, DAG staleness, datum, core basis, and overrides."""
    with get_db() as session:
        well = (
            session.query(Well)
            .filter(
                Well.well_id == ctx.well_id,
                Well.project_id == ctx.project_id,
            )
            .one()
        )
        curves = session.query(Curve).filter(Curve.well_id == ctx.well_id).all()
        avail_curves = [str(c.mnemonic).strip().upper() for c in curves]

        runs_asc = (
            session.query(CalcRun)
            .filter(CalcRun.well_id == ctx.well_id)
            .order_by(CalcRun.ts_utc.asc())
            .all()
        )
        serialized_asc = [_serialize_calc_run(r) for r in runs_asc]

        dag_report = compute_staleness_from_runs(serialized_asc, avail_curves)
        stale_curves_map: Dict[str, Dict[str, Any]] = dict(
            dag_report.get("stale_curves") or {}
        )
        for c in curves:
            c_up = str(c.mnemonic).strip().upper()
            if c.is_stale and c_up not in stale_curves_map:
                stale_curves_map[c_up] = {
                    "curve": c_up,
                    "stage": get_stage_for_curve(c_up),
                    "is_stale": True,
                    "last_run_id": c.last_calc_run_id,
                    "stale_reasons": [],
                }

        param_sets = (
            session.query(ParameterSet)
            .filter(ParameterSet.well_id == ctx.well_id)
            .order_by(ParameterSet.version.desc())
            .all()
        )
        latest_ps_by_module: Dict[str, tuple[int, Optional[str]]] = {}
        for ps in param_sets:
            if ps.module not in latest_ps_by_module:
                latest_ps_by_module[ps.module] = (
                    int(ps.version),
                    str(ps.origin) if ps.origin else None,
                )

        survey_count = (
            session.query(WellSurvey).filter(WellSurvey.well_id == ctx.well_id).count()
        )
        samples = (
            session.query(CoreSample).filter(CoreSample.well_id == ctx.well_id).all()
        )
        prop_rows = (
            session.query(CoreMeasurement.property_name)
            .join(CoreSample, CoreMeasurement.sample_id == CoreSample.sample_id)
            .filter(CoreSample.well_id == ctx.well_id)
            .distinct()
            .all()
        )
        prop_names = [row[0] for row in prop_rows if row and row[0]]

        well_uwi = str(well.uwi or "")
        datum_summary = _build_datum_summary(well, survey_count)
        core_basis_summary = _build_core_basis_summary(samples, prop_names)

    # Group runs by module preserving latest run per module
    runs_by_module: Dict[str, List[Dict[str, Any]]] = {}
    manual_override_runs: List[Dict[str, Any]] = []
    for run in serialized_asc:
        mod = str(run.get("module") or "").strip()
        if mod == "manual_override":
            manual_override_runs.append(run)
            continue
        runs_by_module.setdefault(mod, []).append(run)

    stages: List[WorkflowBasisStage] = []
    stale_stage_keys: List[str] = []
    executed_count = 0
    stale_stage_count = 0
    not_run_count = 0

    for spec in _STAGE_SPECS:
        key = str(spec["stage_key"])
        aliases = tuple(spec.get("aliases") or (key,))
        mod_runs: List[Dict[str, Any]] = []
        for alias in aliases:
            mod_runs.extend(runs_by_module.get(str(alias), []))
        mod_runs.sort(key=lambda r: str(r.get("ts_utc") or ""))
        latest = mod_runs[-1] if mod_runs else None
        previous = mod_runs[-2] if len(mod_runs) >= 2 else None
        ps = next(
            (latest_ps_by_module[a] for a in aliases if a in latest_ps_by_module),
            None,
        )

        stale_for_stage: List[str] = []
        stale_reasons: List[str] = []
        if latest:
            out_curves = [
                str(c).strip().upper() for c in (latest.get("output_curve_names") or [])
            ]
            for c_up in out_curves:
                if c_up in stale_curves_map:
                    stale_for_stage.append(c_up)
                    for reason in stale_curves_map[c_up].get("stale_reasons") or []:
                        if isinstance(reason, dict):
                            src = (
                                reason.get("module")
                                or reason.get("stage")
                                or reason.get("upstream_stage")
                                or reason.get("trigger")
                            )
                            detail = reason.get("reason") or reason.get("message")
                            txt = (
                                f"{src}: {detail}"
                                if src and detail
                                else (
                                    f"invalidated by {src}"
                                    if src
                                    else str(detail or reason)
                                )
                            )
                        else:
                            txt = str(reason)
                        if txt and txt not in stale_reasons:
                            stale_reasons.append(txt)

        if latest is None:
            status: Literal["executed", "stale", "not_run"] = "not_run"
            not_run_count += 1
        elif stale_for_stage:
            status = "stale"
            stale_stage_count += 1
            stale_stage_keys.append(key)
        else:
            status = "executed"
            executed_count += 1

        params_resolved = (
            latest.get("params_resolved")
            if isinstance(latest, dict)
            and isinstance(latest.get("params_resolved"), dict)
            else {}
        )
        zone_keys = _extract_zone_override_keys(params_resolved)
        input_tiers = _extract_input_tiers(latest) if latest else []

        stages.append(
            WorkflowBasisStage(
                stage_key=key,
                step_id=str(spec["step_id"]),
                step_num=int(spec["step_num"]),
                label=str(spec["label"]),
                group_label=str(spec["group_label"]),
                status=status,
                run_count=len(mod_runs),
                param_set_version=ps[0] if ps is not None else None,
                param_origin=ps[1] if ps is not None else None,
                zone_override_count=len(zone_keys),
                zone_override_keys=zone_keys,
                input_tiers=input_tiers,
                stale_curves=sorted(set(stale_for_stage)),
                stale_reasons=stale_reasons,
                latest_run=sanitize_json_value(latest) if latest is not None else None,
                previous_run=sanitize_json_value(previous)
                if previous is not None
                else None,
            )
        )

    manual_overrides: List[ManualOverrideSummary] = []
    for ov in reversed(manual_override_runs):
        meta = (
            ov.get("override_metadata")
            if isinstance(ov.get("override_metadata"), dict)
            else {}
        )
        manual_overrides.append(
            ManualOverrideSummary(
                run_id=str(ov.get("run_id") or ""),
                ts_utc=str(ov.get("ts_utc") or ""),
                triggered_by=str(ov.get("triggered_by"))
                if ov.get("triggered_by")
                else None,
                curve_names=[str(c) for c in (ov.get("output_curve_names") or [])],
                top_depth=_optional_finite_float(
                    meta.get("top_depth") or meta.get("start_depth")
                ),
                bottom_depth=_optional_finite_float(
                    meta.get("bottom_depth") or meta.get("end_depth")
                ),
                reason=str(meta.get("reason") or meta.get("comment"))
                if (meta.get("reason") or meta.get("comment"))
                else None,
                override_metadata=sanitize_json_value(meta) if meta else None,
            )
        )

    stale_curve_names = sorted(stale_curves_map.keys())
    return WorkflowBasisResponse(
        project_id=ctx.project_id,
        well_id=ctx.well_id,
        well_name=ctx.well_name,
        uwi=well_uwi,
        datum=datum_summary,
        core_basis=core_basis_summary,
        stages=stages,
        manual_overrides=manual_overrides,
        stale_summary=StaleSummary(
            stale_count=len(stale_curve_names),
            stale_curve_names=stale_curve_names,
            stale_stage_keys=stale_stage_keys,
        ),
        summary_counts=WorkflowBasisCounts(
            executed_stages=executed_count,
            stale_stages=stale_stage_count,
            not_run_stages=not_run_count,
            total_runs=len(serialized_asc),
            manual_override_count=len(manual_overrides),
        ),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )
