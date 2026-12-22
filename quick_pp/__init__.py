"""quick_pp: End-to-end petrophysical evaluation, reservoir characterization, and web workspace.

Uses PEP 562 lazy attribute loading so importing lightweight pure-core submodules
(``quick_pp.constants``, ``quick_pp.core.units``, ``quick_pp.core.errors``) does not
eagerly initialize optional plotting (Matplotlib/Plotly) or ML (MLflow/scikit-learn)
dependencies, while maintaining 100% backwards compatibility with top-level imports.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

from loguru import logger

# Load .env from the current working directory upwards (like Git).
try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

if load_dotenv is not None:
    current_dir = Path(os.getcwd())
    env_file = None
    for parent in [current_dir] + list(current_dir.parents):
        candidate = parent / ".env"
        if candidate.exists():
            env_file = candidate
            break
    if env_file:
        try:
            load_dotenv(dotenv_path=str(env_file))
        except Exception:
            pass

# Configure loguru stdout handler once
logger.remove()
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>[{time:YYYY-MM-DD HH:mm:ss}]</green> <level>{level: <8}</level> | <cyan>{name}</cyan> | "
    "<level>{message}</level>",
    level="INFO",
)

logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("mlflow").setLevel(logging.WARNING)

__author__ = """Imran M. Fadhil"""
__email__ = "imranfadhil@gmail.com"
__version__ = "0.3.11"

# Lazy submodule map: top-level attribute -> target submodule path
_LAZY_SUBMODULES: Tuple[str, ...] = (
    "basis",
    "conditioning",
    "constants",
    "core",
    "core_parity",
    "depth_alignment",
    "fluid_type",
    "geostatistics",
    "handover",
    "imputation",
    "lithology",
    "porosity",
    "qaqc",
    "rock_type",
    "saturation",
    "scal",
    "source_rock",
    "synthetic_benchmark",
    "uncertainty",
    "upscaling",
)

# Lazy symbol map: top-level attribute -> (module_path, attr_name)
_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {}


def _register(mod: str, names: Tuple[str, ...]) -> None:
    for n in names:
        _LAZY_EXPORTS[n] = (mod, n)


_register(
    "quick_pp.basis",
    (
        "DEFAULT_PORO_SAT_BASIS",
        "EFFECTIVE_BASIS",
        "TOTAL_BASIS",
        "BasisContract",
        "basis_curve_names",
        "extract_project_basis",
        "get_basis_contract",
        "native_saturation_basis",
        "normalize_basis",
        "parse_explicit_basis",
        "resolve_basis_cutoffs",
    ),
)
_register(
    "quick_pp.conditioning",
    (
        "DEFAULT_LEGACY_SPECS",
        "CurveDeconvDiagnostics",
        "HarmonizationResult",
        "ToolResolutionSpec",
        "apply_vrf_adjoint",
        "apply_vrf_forward",
        "build_vrf_kernel",
        "check_interlog_depth_alignment",
        "compute_borehole_weights",
        "deconvolve_curve_1d",
        "deconvolve_curve_wiener",
        "estimate_noise_mad",
        "harmonize_nuclear_logs",
        "plot_resolution_qc",
    ),
)
_register(
    "quick_pp.core_analysis",
    ("calc_pseudo_j", "fit_pseudo_j_params", "sw_shf_pseudo_j"),
)
_register(
    "quick_pp.depth_alignment", ("apply_depth_alignment", "evaluate_depth_alignment")
)
_register(
    "quick_pp.fluid_type",
    (
        "HAWORTH_HC_TYPES",
        "FluidContactResult",
        "FluidGradientResult",
        "FormationPressureAnalyzer",
        "classify_fluid_types",
        "density_to_gradient",
        "fix_fluid_segregation",
        "gas_composition_analysis",
        "gradient_to_density",
    ),
)
_register(
    "quick_pp.geostatistics",
    (
        "CloudTransformModel",
        "compute_cloud_qc_metrics",
        "fit_cloud_transform",
        "fit_vertical_variogram",
        "normal_score_transform",
        "simulate_pfield_1d",
    ),
)
_register(
    "quick_pp.handover",
    (
        "build_handover_archive_bytes",
        "collect_well_handover_dict",
        "import_handover_archive",
        "inspect_handover_archive",
    ),
)
_register("quick_pp.lithology", ("shale_volume_sp",))
_register(
    "quick_pp.porosity",
    (
        "density_porosity",
        "effective_porosity",
        "estimate_continuous_rho_fluid",
        "neu_den_xplot_poro",
        "salinity_from_rmf",
        "solve_continuous_rho_fluid_and_phid",
        "sonic_porosity_hunt_raymer",
        "sonic_porosity_wyllie",
    ),
)
_register(
    "quick_pp.qaqc",
    (
        "anchor_and_splice_curve",
        "apply_environmental_corrections",
        "assess_sp_qc",
        "badhole_flagging",
        "neu_correction",
        "normalize_by_zone",
        "reconstruct_badhole_dtc",
        "reconstruct_badhole_dts",
        "reconstruct_badhole_nd",
        "reconstruct_badhole_rhob",
        "resolve_badhole_dtc_mask",
        "resolve_badhole_dts_mask",
        "resolve_badhole_nphi_mask",
        "sp_baseline_shift",
        "stratigraphic_normalization",
        "sxo_hc_correction",
    ),
)
_register(
    "quick_pp.rock_type",
    (
        "compute_facies_drt_comparison",
        "compute_rock_flag_comparison",
        "predict_with_saved_rt_classifier",
        "train_and_validate_rock_type_classifier",
    ),
)
_register(
    "quick_pp.saturation",
    (
        "SXO_TIER_OBM",
        "SXO_TIER_POUPON",
        "SXO_TIER_RXO",
        "ContactOptimizer",
        "analyze_transition_zone",
        "calibrate_water_leg_m",
        "compute_bulk_volumes",
        "compute_continuous_m",
        "dual_water_saturation",
        "estimate_flushed_zone_saturation",
        "estimate_m_borai",
        "estimate_m_byrnes_cluff",
        "estimate_m_humble",
        "estimate_m_sethi",
        "estimate_m_shell",
        "estimate_m_shell_lucia",
        "estimate_m_tixier",
        "estimate_m_unconsolidated",
        "estimate_mdt_fwl",
        "estimate_rw_from_sp",
        "estimate_rwb",
        "estimate_swb",
        "extract_fluid_contacts_and_limits",
        "fit_swirr_correlation",
        "hingle_plot",
        "optimize_fwl",
        "plot_fwl_reconciliation",
        "predict_sw_shm",
        "swe_from_swt",
        "swirr_rqi",
        "swirr_semilog_k",
        "swirr_timur",
        "swt_from_swe",
    ),
)
_register(
    "quick_pp.scal",
    (
        "CoreyRelPerm",
        "brooks_corey_relperm",
        "corey_relperm",
        "correct_core_data",
        "dean_stark_cbw_correction",
        "dean_stark_saturation_correction",
        "estimate_cbw_from_qv",
        "fit_grain_density_correlation",
        "fit_grain_density_correlation_multivariate",
        "fit_relperm",
        "generate_swof_table",
        "grain_density_from_correlation",
        "grain_density_from_correlation_multivariate",
        "humidity_to_total_porosity",
        "klinkenberg_permeability_correction",
        "let_relperm",
        "normalize_water_saturation",
        "overburden_permeability_correction",
        "overburden_poroperm_correction",
        "overburden_porosity_correction",
        "pc_lab_to_reservoir",
    ),
)
_register(
    "quick_pp.source_rock",
    (
        "auto_detect_shale_baseline",
        "calibrate_toc_to_core",
        "estimate_toc_passey",
        "hood_lom_to_ro",
        "hood_ro_to_lom",
        "passey_delta_log_r",
    ),
)
_register(
    "quick_pp.uncertainty",
    (
        "calc_stochastic_reservoir_summary",
        "mc_volumetric_uncertainty",
        "run_cpi_uncertainty",
        "run_log_uncertainty",
        "sample_lhs_parameters",
    ),
)
_register(
    "quick_pp.upscaling",
    (
        "arith_upscale",
        "block_logs",
        "cardwell_parsons_bounds",
        "expand_blocked_logs",
        "geom_upscale",
        "harm_upscale",
        "majority_upscale",
        "plot_upscaled_logs",
        "pore_volume_upscale",
        "power_law_upscale",
        "upscale_logs",
        "upscale_permeability",
    ),
)

_OPTIONAL_ML_EXPORTS = (
    "ConformalMultiOutputRegressor",
    "ConformalRegressor",
    "EnforceMineralSum",
    "enforce_physical_constraints",
    "physics_informed_loss",
)

__all__ = sorted(
    {
        "__author__",
        "__email__",
        "__version__",
        "logger",
        *_LAZY_SUBMODULES,
        *_LAZY_EXPORTS.keys(),
        *_OPTIONAL_ML_EXPORTS,
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"quick_pp.{name}")
        globals()[name] = mod
        return mod
    if name in _LAZY_EXPORTS:
        mod_path, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_path)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    if name in _OPTIONAL_ML_EXPORTS:
        try:
            mod = importlib.import_module("quick_pp.machine_learning.utils")
            val = getattr(mod, name)
        except ImportError:
            val = None
        globals()[name] = val
        return val
    raise AttributeError(f"module 'quick_pp' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
