"""Static and Dynamic Subsurface Deliverables Package for `quick_pp`.

Provides a shared Single Source of Truth (SSOT) context, consistent `FIELD` / `METRIC`
unit conversions, Static Geomodeling handover builders, Dynamic Reservoir Simulation
handover builders, and pre-flight QA/QC gate validators.
"""

from quick_pp.deliverables.context import (
    DeliverablesContext,
    DeliverablesOptions,
    resolve_deliverables_context,
)
from quick_pp.deliverables.dynamic_model import (
    DynamicDeliverablesBundle,
    build_dynamic_model_deliverables,
    build_equil_and_contacts_table,
    build_k_phi_and_rock_comp,
    build_kh_reconciliation_table,
    build_rock_fluid_tables,
    build_rt_to_satnum_mapping,
)
from quick_pp.deliverables.resource_assessment import (
    ResourceAssessmentBundle,
    build_resource_assessment_deliverables,
)
from quick_pp.deliverables.static_model import (
    StaticDeliverablesBundle,
    build_blocked_logs_and_bias_qc,
    build_core_calibration_audit,
    build_shf_compartments_table,
    build_shf_parameter_table,
    build_static_model_deliverables,
    build_static_reservoir_summaries,
    condition_curves_for_geomodel,
    generate_upscaling_qc_spec_md,
    select_clean_cpi_columns,
)
from quick_pp.deliverables.uncertainty_matrix import (
    UncertaintyDeliverablesBundle,
    build_petrophysical_uncertainty_matrix,
)
from quick_pp.deliverables.units import (
    UnitSpec,
    get_unit_spec,
)
from quick_pp.deliverables.validators import (
    GateCheck,
    ValidationReport,
    compute_static_dynamic_reconciliation,
    run_preflight_validation,
)

__all__ = [
    "DeliverablesContext",
    "DeliverablesOptions",
    "DynamicDeliverablesBundle",
    "GateCheck",
    "ResourceAssessmentBundle",
    "StaticDeliverablesBundle",
    "UncertaintyDeliverablesBundle",
    "UnitSpec",
    "ValidationReport",
    "build_blocked_logs_and_bias_qc",
    "build_core_calibration_audit",
    "build_dynamic_model_deliverables",
    "build_equil_and_contacts_table",
    "build_k_phi_and_rock_comp",
    "build_kh_reconciliation_table",
    "build_petrophysical_uncertainty_matrix",
    "build_resource_assessment_deliverables",
    "build_rock_fluid_tables",
    "build_rt_to_satnum_mapping",
    "build_shf_compartments_table",
    "build_shf_parameter_table",
    "build_static_model_deliverables",
    "build_static_reservoir_summaries",
    "condition_curves_for_geomodel",
    "compute_static_dynamic_reconciliation",
    "generate_upscaling_qc_spec_md",
    "get_unit_spec",
    "resolve_deliverables_context",
    "run_preflight_validation",
    "select_clean_cpi_columns",
]
