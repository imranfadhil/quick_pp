"""Pure, stateless petrophysical core kernels (zero DB/HTTP/plotting dependencies)."""

from quick_pp.core.errors import (
    ConvergenceError,
    CoreBasisMismatchError,
    DeckValidationError,
    DepthAlignmentError,
    InsufficientDataError,
    MissingDatumError,
    PetrophysicsDomainError,
    PhysicalBoundsError,
    TenantAccessDeniedError,
    UnitConversionError,
)
from quick_pp.core.lineage_dag import (
    STAGE_EDGES,
    STAGE_ORDER,
    compute_staleness_from_runs,
    get_downstream_curves,
    get_downstream_stages,
    get_stage_for_curve,
    get_stage_for_module,
)
from quick_pp.core.units import (
    CANONICAL_UNITS,
    UnrecognizedUnitError,
    convert_unit,
    convert_values_to_canonical,
    get_uom_registry_payload,
    normalize_unit_symbol,
    resolve_dimension_for_mnemonic,
    validate_unit_map,
)
from quick_pp.core.zone_resolver import (
    PRECEDENCE_ORDER,
    CascadeResolution,
    resolve_parameter_cascade,
)

__all__ = [
    "CANONICAL_UNITS",
    "UnrecognizedUnitError",
    "convert_unit",
    "convert_values_to_canonical",
    "get_uom_registry_payload",
    "normalize_unit_symbol",
    "resolve_dimension_for_mnemonic",
    "validate_unit_map",
    "STAGE_ORDER",
    "STAGE_EDGES",
    "get_stage_for_curve",
    "get_stage_for_module",
    "get_downstream_stages",
    "get_downstream_curves",
    "compute_staleness_from_runs",
    "PRECEDENCE_ORDER",
    "CascadeResolution",
    "resolve_parameter_cascade",
]
