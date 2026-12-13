"""quick_pp: End-to-end petrophysical evaluation, reservoir characterization, and web workspace."""

import logging
import os
import sys
from pathlib import Path

from loguru import logger

# Load .env from the current working directory upwards (like Git).
# This ensures any import of `quick_pp` picks up project-level environment
# variables from the closest .env file. If `python-dotenv` isn't installed, this is a no-op.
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
            # don't fail package import for dotenv parsing errors
            pass

# Remove default loguru handler
logger.remove()

# Add a new handler with custom formatting and color
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>[{time:YYYY-MM-DD HH:mm:ss}]</green> <level>{level: <8}</level> | <cyan>{name}</cyan> | "
    "<level>{message}</level>",
    level="INFO",
)

# Silence overly verbose loggers from dependencies (if needed, using stdlib logging)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("mlflow").setLevel(logging.WARNING)

__author__ = """Imran Fadhil"""
__email__ = "imranfadhil@gmail.com"
__version__ = "0.3.10"  # Need to be updated manually when releasing a new version/ change in pyproject.toml

# Expose core petrophysical submodules and key public functions at top-level package namespace
from quick_pp import (  # noqa: E402
    basis,
    conditioning,
    depth_alignment,
    fluid_type,
    geostatistics,
    handover,
    lithology,
    porosity,
    qaqc,
    rock_type,
    saturation,
    scal,
    source_rock,
    uncertainty,
    upscaling,
)
from quick_pp.basis import (  # noqa: E402
    DEFAULT_PORO_SAT_BASIS,
    EFFECTIVE_BASIS,
    TOTAL_BASIS,
    BasisContract,
    basis_curve_names,
    extract_project_basis,
    get_basis_contract,
    native_saturation_basis,
    normalize_basis,
    parse_explicit_basis,
    resolve_basis_cutoffs,
)
from quick_pp.conditioning import (  # noqa: E402
    DEFAULT_LEGACY_SPECS,
    CurveDeconvDiagnostics,
    HarmonizationResult,
    ToolResolutionSpec,
    apply_vrf_adjoint,
    apply_vrf_forward,
    build_vrf_kernel,
    check_interlog_depth_alignment,
    compute_borehole_weights,
    deconvolve_curve_1d,
    deconvolve_curve_wiener,
    estimate_noise_mad,
    harmonize_nuclear_logs,
    plot_resolution_qc,
)
from quick_pp.core_analysis import (  # noqa: E402
    calc_pseudo_j,
    fit_pseudo_j_params,
    sw_shf_pseudo_j,
)
from quick_pp.depth_alignment import (  # noqa: E402
    apply_depth_alignment,
    evaluate_depth_alignment,
)
from quick_pp.fluid_type import (  # noqa: E402
    HAWORTH_HC_TYPES,
    FluidContactResult,
    FluidGradientResult,
    FormationPressureAnalyzer,
    classify_fluid_types,
    density_to_gradient,
    fix_fluid_segregation,
    gas_composition_analysis,
    gradient_to_density,
)
from quick_pp.geostatistics import (  # noqa: E402
    CloudTransformModel,
    compute_cloud_qc_metrics,
    fit_cloud_transform,
    fit_vertical_variogram,
    normal_score_transform,
    simulate_pfield_1d,
)
from quick_pp.handover import (  # noqa: E402
    build_handover_archive_bytes,
    collect_well_handover_dict,
    import_handover_archive,
    inspect_handover_archive,
)
from quick_pp.lithology import shale_volume_sp  # noqa: E402
from quick_pp.porosity import (  # noqa: E402
    density_porosity,
    effective_porosity,
    estimate_continuous_rho_fluid,
    neu_den_xplot_poro,
    salinity_from_rmf,
    solve_continuous_rho_fluid_and_phid,
    sonic_porosity_hunt_raymer,
    sonic_porosity_wyllie,
)
from quick_pp.qaqc import (  # noqa: E402
    anchor_and_splice_curve,
    apply_environmental_corrections,
    assess_sp_qc,
    badhole_flagging,
    neu_correction,
    normalize_by_zone,
    reconstruct_badhole_dtc,
    reconstruct_badhole_dts,
    reconstruct_badhole_nd,
    reconstruct_badhole_rhob,
    resolve_badhole_dtc_mask,
    resolve_badhole_dts_mask,
    resolve_badhole_nphi_mask,
    sp_baseline_shift,
    stratigraphic_normalization,
    sxo_hc_correction,
)
from quick_pp.rock_type import (  # noqa: E402
    compute_facies_drt_comparison,
    compute_rock_flag_comparison,
    predict_with_saved_rt_classifier,
    train_and_validate_rock_type_classifier,
)
from quick_pp.saturation import (  # noqa: E402
    SXO_TIER_OBM,
    SXO_TIER_POUPON,
    SXO_TIER_RXO,
    ContactOptimizer,
    analyze_transition_zone,
    calibrate_water_leg_m,
    compute_bulk_volumes,
    compute_continuous_m,
    dual_water_saturation,
    estimate_flushed_zone_saturation,
    estimate_m_borai,
    estimate_m_byrnes_cluff,
    estimate_m_humble,
    estimate_m_sethi,
    estimate_m_shell,
    estimate_m_shell_lucia,
    estimate_m_tixier,
    estimate_m_unconsolidated,
    estimate_mdt_fwl,
    estimate_rw_from_sp,
    estimate_rwb,
    estimate_swb,
    extract_fluid_contacts_and_limits,
    fit_swirr_correlation,
    hingle_plot,
    optimize_fwl,
    plot_fwl_reconciliation,
    predict_sw_shm,
    swe_from_swt,
    swirr_rqi,
    swirr_semilog_k,
    swirr_timur,
    swt_from_swe,
)
from quick_pp.scal import (  # noqa: E402
    CoreyRelPerm,
    brooks_corey_relperm,
    corey_relperm,
    correct_core_data,
    dean_stark_cbw_correction,
    dean_stark_saturation_correction,
    estimate_cbw_from_qv,
    fit_grain_density_correlation,
    fit_grain_density_correlation_multivariate,
    fit_relperm,
    generate_swof_table,
    grain_density_from_correlation,
    grain_density_from_correlation_multivariate,
    humidity_to_total_porosity,
    klinkenberg_permeability_correction,
    let_relperm,
    normalize_water_saturation,
    overburden_permeability_correction,
    overburden_poroperm_correction,
    overburden_porosity_correction,
    pc_lab_to_reservoir,
)
from quick_pp.source_rock import (  # noqa: E402
    auto_detect_shale_baseline,
    calibrate_toc_to_core,
    estimate_toc_passey,
    hood_lom_to_ro,
    hood_ro_to_lom,
    passey_delta_log_r,
)
from quick_pp.uncertainty import (  # noqa: E402
    calc_stochastic_reservoir_summary,
    mc_volumetric_uncertainty,
    run_cpi_uncertainty,
    run_log_uncertainty,
    sample_lhs_parameters,
)

try:
    from quick_pp.machine_learning.utils import (  # noqa: E402
        ConformalMultiOutputRegressor,
        ConformalRegressor,
        EnforceMineralSum,
        enforce_physical_constraints,
        physics_informed_loss,
    )
except ImportError:
    ConformalMultiOutputRegressor = None  # type: ignore[assignment]
    ConformalRegressor = None  # type: ignore[assignment]
    EnforceMineralSum = None  # type: ignore[assignment]
    enforce_physical_constraints = None  # type: ignore[assignment]
    physics_informed_loss = None  # type: ignore[assignment]
from quick_pp.upscaling import (  # noqa: E402
    arith_upscale,
    block_logs,
    cardwell_parsons_bounds,
    expand_blocked_logs,
    geom_upscale,
    harm_upscale,
    majority_upscale,
    plot_upscaled_logs,
    pore_volume_upscale,
    power_law_upscale,
    upscale_logs,
    upscale_permeability,
)

__all__ = [
    "CloudTransformModel",
    "ConformalMultiOutputRegressor",
    "ConformalRegressor",
    "ContactOptimizer",
    "CoreyRelPerm",
    "CurveDeconvDiagnostics",
    "DEFAULT_LEGACY_SPECS",
    "EnforceMineralSum",
    "FluidContactResult",
    "FluidGradientResult",
    "FormationPressureAnalyzer",
    "HarmonizationResult",
    "ToolResolutionSpec",
    "__author__",
    "__email__",
    "__version__",
    "analyze_transition_zone",
    "apply_depth_alignment",
    "apply_environmental_corrections",
    "apply_vrf_adjoint",
    "apply_vrf_forward",
    "arith_upscale",
    "assess_sp_qc",
    "badhole_flagging",
    "block_logs",
    "brooks_corey_relperm",
    "build_handover_archive_bytes",
    "build_vrf_kernel",
    "calc_pseudo_j",
    "calc_stochastic_reservoir_summary",
    "calibrate_water_leg_m",
    "cardwell_parsons_bounds",
    "check_interlog_depth_alignment",
    "classify_fluid_types",
    "collect_well_handover_dict",
    "compute_borehole_weights",
    "compute_cloud_qc_metrics",
    "compute_continuous_m",
    "compute_facies_drt_comparison",
    "compute_rock_flag_comparison",
    "conditioning",
    "corey_relperm",
    "correct_core_data",
    "deconvolve_curve_1d",
    "deconvolve_curve_wiener",
    "dean_stark_cbw_correction",
    "dean_stark_saturation_correction",
    "density_porosity",
    "density_to_gradient",
    "depth_alignment",
    "dual_water_saturation",
    "effective_porosity",
    "enforce_physical_constraints",
    "estimate_cbw_from_qv",
    "estimate_continuous_rho_fluid",
    "estimate_m_borai",
    "estimate_m_byrnes_cluff",
    "estimate_m_humble",
    "estimate_m_sethi",
    "estimate_m_shell",
    "estimate_m_shell_lucia",
    "estimate_m_tixier",
    "estimate_m_unconsolidated",
    "estimate_mdt_fwl",
    "estimate_noise_mad",
    "estimate_rw_from_sp",
    "estimate_rwb",
    "estimate_swb",
    "evaluate_depth_alignment",
    "extract_fluid_contacts_and_limits",
    "DEFAULT_PORO_SAT_BASIS",
    "EFFECTIVE_BASIS",
    "TOTAL_BASIS",
    "BasisContract",
    "basis",
    "basis_curve_names",
    "extract_project_basis",
    "get_basis_contract",
    "native_saturation_basis",
    "normalize_basis",
    "parse_explicit_basis",
    "resolve_basis_cutoffs",
    "expand_blocked_logs",
    "fit_cloud_transform",
    "fit_grain_density_correlation",
    "fit_grain_density_correlation_multivariate",
    "fit_pseudo_j_params",
    "fit_relperm",
    "fit_swirr_correlation",
    "fit_vertical_variogram",
    "fix_fluid_segregation",
    "gas_composition_analysis",
    "HAWORTH_HC_TYPES",
    "fluid_type",
    "generate_swof_table",
    "geom_upscale",
    "geostatistics",
    "gradient_to_density",
    "grain_density_from_correlation",
    "grain_density_from_correlation_multivariate",
    "handover",
    "harm_upscale",
    "harmonize_nuclear_logs",
    "hingle_plot",
    "humidity_to_total_porosity",
    "import_handover_archive",
    "inspect_handover_archive",
    "klinkenberg_permeability_correction",
    "let_relperm",
    "lithology",
    "logger",
    "majority_upscale",
    "mc_volumetric_uncertainty",
    "neu_correction",
    "neu_den_xplot_poro",
    "normal_score_transform",
    "normalize_by_zone",
    "normalize_water_saturation",
    "optimize_fwl",
    "overburden_permeability_correction",
    "overburden_poroperm_correction",
    "overburden_porosity_correction",
    "pc_lab_to_reservoir",
    "physics_informed_loss",
    "plot_fwl_reconciliation",
    "plot_resolution_qc",
    "plot_upscaled_logs",
    "pore_volume_upscale",
    "porosity",
    "power_law_upscale",
    "predict_sw_shm",
    "predict_with_saved_rt_classifier",
    "qaqc",
    "anchor_and_splice_curve",
    "reconstruct_badhole_dtc",
    "reconstruct_badhole_dts",
    "reconstruct_badhole_nd",
    "reconstruct_badhole_rhob",
    "resolve_badhole_dtc_mask",
    "resolve_badhole_dts_mask",
    "resolve_badhole_nphi_mask",
    "rock_type",
    "run_cpi_uncertainty",
    "run_log_uncertainty",
    "salinity_from_rmf",
    "sample_lhs_parameters",
    "saturation",
    "scal",
    "shale_volume_sp",
    "simulate_pfield_1d",
    "solve_continuous_rho_fluid_and_phid",
    "sonic_porosity_hunt_raymer",
    "sonic_porosity_wyllie",
    "source_rock",
    "sp_baseline_shift",
    "auto_detect_shale_baseline",
    "calibrate_toc_to_core",
    "estimate_toc_passey",
    "hood_lom_to_ro",
    "hood_ro_to_lom",
    "passey_delta_log_r",
    "stratigraphic_normalization",
    "sw_shf_pseudo_j",
    "SXO_TIER_OBM",
    "SXO_TIER_POUPON",
    "SXO_TIER_RXO",
    "compute_bulk_volumes",
    "estimate_flushed_zone_saturation",
    "swe_from_swt",
    "swirr_rqi",
    "swirr_semilog_k",
    "swirr_timur",
    "swt_from_swe",
    "sxo_hc_correction",
    "train_and_validate_rock_type_classifier",
    "uncertainty",
    "upscale_logs",
    "upscale_permeability",
    "upscaling",
]
