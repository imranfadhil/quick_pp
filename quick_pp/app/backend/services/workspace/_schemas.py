"""Workspace compute submodule: _schemas."""

from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
)

from pydantic import (
    BaseModel,
    Field,
    field_validator,
)

from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
from quick_pp.conditioning import DEFAULT_NOISE_CAP_MULT


class WorkspaceFilterBase(BaseModel):
    min_depth: Optional[float] = Field(None, description="Minimum depth filter")
    max_depth: Optional[float] = Field(None, description="Maximum depth filter")
    zones: Optional[List[str]] = Field(None, description="List of zone names to filter")
    fault_blocks: Optional[List[str]] = Field(
        None, description="Optional fault block / compartment filter"
    )
    pressure_systems: Optional[List[str]] = Field(
        None, description="Optional pressure system filter"
    )
    save: bool = Field(
        False, description="Persist computed curves to the database immediately"
    )


class QcWeightedInputsMixin(BaseModel):
    """Input conditioning & bypass flags (raw _ORI backups, *_IMP, *_NORM, *_ENV_CORR, and *_QC_CONF weighting)."""

    confidence_weighting: bool = Field(
        True,
        description="Blend GR/NPHI/RHOB/RT/DTC toward a local high-confidence trend by <LOG>_QC_CONF",
    )
    use_env_corrected: bool = Field(
        True,
        description="Use <LOG>_ENV_CORR as the input curve when it exists",
    )
    use_raw_ori_logs: bool = Field(
        False,
        description="Bypass in-place curve edits by substituting <LOG>_ORI backup curves when present",
    )
    use_imputed_logs: bool = Field(
        False,
        description="Substitute Step-2 imputed *_IMP gap-filled curves when present",
    )
    use_normalized_logs: bool = Field(
        False,
        description="Substitute stratigraphic normalized <LOG>_NORM curves when present",
    )
    qc_good_conf: float = Field(0.8, ge=0.0, le=1.0)
    qc_min_conf: float = Field(0.2, ge=0.0, le=1.0)


class WorkspaceBadholeRequest(WorkspaceFilterBase):
    use_hole_sections: bool = Field(
        True,
        description="Use nominal bit sizes per depth interval from Hole Sections table when available (False = manual/auto override)",
    )
    use_cali: bool = Field(
        True, description="Flag badhole using Differential Caliper (CALI - BS)"
    )
    cali_threshold: float = Field(
        2.0,
        description="Max allowable washout (CALI - BS) before flagging badhole (inches)",
    )
    undergauge_thold: float = Field(
        0.0,
        ge=0.0,
        description="Optional undergauge/tight-hole threshold (BS - CALI >= undergauge_thold, inches; 0 disables)",
    )
    auto_bitsize: bool = Field(
        True,
        description="Auto-estimate bit size per hole section from CALI when BS is absent",
    )
    bitsize_default: float = Field(
        8.5, description="Nominal/fallback bit size (inches)"
    )
    use_drho: bool = Field(
        True, description="Flag badhole using Density Correction (DRHO)"
    )
    drho_threshold: float = Field(
        0.15, description="Max allowable positive DRHO before flagging badhole (g/cc)"
    )
    drho_neg_threshold: Optional[float] = Field(
        None,
        ge=0.0,
        description="Max allowable negative |DRHO| before flagging (DRHO < -drho_neg_threshold, g/cc; None = symmetric drho_threshold)",
    )
    use_rhob_nphi: bool = Field(
        False, description="Flag badhole using RHOB/NPHI pad standoff bounds"
    )
    rhob_min: float = Field(1.95, description="Min valid bulk density (g/cc)")
    rhob_max: float = Field(2.95, description="Max valid bulk density (g/cc)")
    nphi_max: float = Field(0.45, description="Max valid neutron porosity (v/v)")
    exclude_coal: bool = Field(
        True,
        description="Exclude coal seams from RHOB/NPHI, rugosity, and RHOB-DTC badhole flags",
    )
    use_rugosity: bool = Field(
        False,
        description="Flag local borehole rugosity spikes from rolling RHOB/CALI trends",
    )
    rugosity_window: int = Field(
        21, description="Rolling window size (samples) for rugosity spike detection"
    )
    rhob_trend_factor: float = Field(
        0.05,
        description="Fractional drop below rolling RHOB median to flag washout spike",
    )
    cali_spike_threshold: float = Field(
        0.5, description="Local caliper spike deviation from rolling median (inches)"
    )
    cali_deriv_threshold: float = Field(
        0.0,
        ge=0.0,
        description="Depth-normalized |d(CALI)/d(DEPTH)| rugosity threshold (in/m); 0 disables",
    )
    use_rhob_dtc: bool = Field(
        False,
        description="Flag washout where RHOB drops significantly below locally calibrated DTC-predicted density",
    )
    rhob_dtc_threshold: float = Field(
        0.15,
        gt=0.0,
        description="Minimum negative RHOB drop below DTC trend (RHOB_pred - RHOB > threshold, g/cc)",
    )
    rhob_dtc_gas_guard: bool = Field(
        True,
        description="Protect clean gas-crossover intervals (RHOB↓ + NPHI↓) from false RHOB-DTC washout flagging",
    )
    rhob_dtc_salt_guard: bool = Field(
        True,
        description="Protect halite/salt beds from false RHOB-DTC washout flagging",
    )
    rhob_dtc_min_run: int = Field(
        2,
        ge=1,
        le=10,
        description="Minimum consecutive samples required for RHOB-DTC flagging (suppresses bed-boundary spikes)",
    )
    use_ovality: bool = Field(
        False,
        description="Flag borehole breakout/ovality where dual-axis calipers diverge (|CAL1 - CAL2| >= ovality_threshold)",
    )
    ovality_threshold: float = Field(
        1.5,
        gt=0.0,
        description="Dual-axis caliper divergence threshold for breakout flagging (inches)",
    )
    use_corroborated: bool = Field(
        False,
        description="Flag intervals where >= 2 mild washout indicators corroborate (soft 2-of-N rule)",
    )
    depth_unit: Literal["auto", "m", "ft"] = Field(
        "auto",
        description="Depth unit of DEPTH column for caliper derivative normalization",
    )
    buffer_pts: int = Field(
        0,
        ge=0,
        le=10,
        description="Optional shoulder dilation (samples on each side of flagged washout)",
    )
    bridge_gap: int = Field(
        0,
        ge=0,
        le=10,
        description="Optional maximum unflagged sample gap to bridge between adjacent washouts",
    )

    @field_validator("cali_deriv_threshold", mode="before")
    @classmethod
    def _none_deriv_threshold_disables(cls, value: Any) -> Any:
        # Clients send null when the derivative check is off; treat as disabled.
        return 0.0 if value is None else value


class WorkspaceBadholeBrushRequest(BaseModel):
    action: Literal["mark", "clear", "reset_to_base"] = Field(
        ...,
        description="Manual override action on BADHOLE: 'mark' (set=1), 'clear' (set=0), or 'reset_to_base' (restore BADHOLE_BASE)",
    )
    depths: List[float] = Field(
        default_factory=list,
        description="Target DEPTH values (meters) for 'mark' or 'clear' actions",
    )
    save: bool = Field(
        False, description="Persist updated BADHOLE directly to the database"
    )


class VshBaselineInterval(BaseModel):
    top_depth: float = Field(..., description="Top MD of baseline interval")
    bottom_depth: float = Field(..., description="Bottom MD of baseline interval")
    gr_clean_top: float = Field(
        ..., description="Clean endpoint at interval top (gAPI)"
    )
    gr_clean_bottom: Optional[float] = Field(
        None,
        description="Clean endpoint at interval bottom (gAPI); defaults to gr_clean_top",
    )
    gr_shale_top: float = Field(
        ..., description="Shale endpoint at interval top (gAPI)"
    )
    gr_shale_bottom: Optional[float] = Field(
        None,
        description="Shale endpoint at interval bottom (gAPI); defaults to gr_shale_top",
    )
    zone: Optional[str] = Field(None, description="Optional zone name label")
    transform: Optional[str] = Field(
        None, description="Optional per-interval nonlinear transform override"
    )


class GammaParameters(BaseModel):
    gamma_source: str = Field(
        "GR",
        description="Shale indicator source: GR, CGR, derived_cgr, sp, or min_gr_sp",
    )
    gamma_curve: str = Field("CGR", description="Explicit CGR curve mnemonic")
    thorium_curve: str = Field("THOR", description="Thorium curve in ppm")
    potassium_curve: str = Field("POTA", description="Potassium curve in percent")
    gamma_clean: float = Field(20.0)
    gamma_shale: float = Field(120.0)
    gamma_clean_bottom: Optional[float] = Field(
        None, description="Clean spectral gamma endpoint at interval bottom (gAPI)"
    )
    gamma_shale_bottom: Optional[float] = Field(
        None, description="Shale spectral gamma endpoint at interval bottom (gAPI)"
    )
    cgr_th_coefficient: float = Field(
        4.0, description="gAPI per ppm Th; verify calibration"
    )
    cgr_k_coefficient: float = Field(
        16.0, description="gAPI per percent K; verify calibration"
    )
    sp_curve: str = Field("SP", description="SP curve mnemonic (mV)")
    sp_clean: Optional[float] = Field(
        None, description="Clean-sand SP endpoint (SSP) in mV"
    )
    sp_shale: Optional[float] = Field(
        None, description="Shale baseline SP endpoint in mV"
    )
    sp_detrend: bool = Field(
        True, description="Remove linear SP shale-baseline drift before Vsh calculation"
    )
    sp_polarity: str = Field(
        "normal",
        description="SP polarity: 'normal' (Rmf > Rw) or 'reversed' (Rmf < Rw)",
    )
    vsh_gr_transform: str = Field(
        "linear",
        description=(
            "Vsh-from-GR transform: 'linear', 'larionov_tertiary', 'larionov_older', "
            "'clavier', 'steiber', or 'density_ratio'"
        ),
    )
    vsh_gr_baseline_mode: Literal["constant", "top_bottom", "intervals"] = Field(
        "constant",
        description="Baseline mode: 'constant', 'top_bottom' linear trend, or piecewise 'intervals'",
    )
    gr_clean_bottom: Optional[float] = Field(
        None,
        description="Clean GR endpoint at interval bottom (gAPI) for top_bottom mode",
    )
    gr_shale_bottom: Optional[float] = Field(
        None,
        description="Shale GR endpoint at interval bottom (gAPI) for top_bottom mode",
    )
    vsh_gr_intervals: List[VshBaselineInterval] = Field(
        default_factory=list,
        description="Piecewise depth intervals with independent top/bottom GR baselines",
    )
    vsh_gr_depth_basis: Literal["md", "tvd"] = Field(
        "md",
        description="Coordinate used to interpolate sloped baselines: 'md' or 'tvd'",
    )
    vsh_gr_composite_mode: Literal["none", "min_gr_dn"] = Field(
        "none",
        description="Optional guarded composite: 'min_gr_dn' takes min(VSH_GR, VSH_DN) outside badhole/gas",
    )
    vsh_gr_rho_shale: float = Field(
        2.65,
        gt=1.0,
        le=3.5,
        description="Reference shale bulk density (g/cc) for density_ratio transform",
    )


class TightStreakParameters(BaseModel):
    enable_tight_flagging: bool = Field(
        False,
        description="Auto-flag low-porosity, high-matrix-density tight/cement streaks (TIGHT_FLAG)",
    )
    tight_mineral: str = Field(
        "CALCITE",
        description="Default cement mineral for flagged tight streaks: CALCITE, DOLOMITE, ANHYDRITE, ANKERITE, SIDERITE, KEEP, or AUTO",
    )
    tight_rhob_min: float = Field(
        2.66,
        ge=2.2,
        le=4.0,
        description="Min bulk density RHOB (g/cc) for tight streaks",
    )
    tight_nphi_max: float = Field(
        0.10,
        ge=-0.05,
        le=0.35,
        description="Max neutron porosity NPHI (v/v) for tight streaks",
    )
    tight_rhomaa_min: float = Field(
        2.68,
        ge=2.4,
        le=4.0,
        description="Min apparent matrix density RHOMAA (g/cc) for tight streaks",
    )
    tight_exclude_badhole: bool = Field(
        True, description="Exclude BADHOLE depths from auto tight streak flagging"
    )
    tight_gr_max: Optional[float] = Field(
        75.0,
        gt=0.0,
        le=300.0,
        description="Optional max Gamma Ray / CGR (gAPI) guard to avoid flagging dense shales",
    )
    tight_gr_shale_nphi_min: Optional[float] = Field(
        None,
        ge=0.0,
        le=0.40,
        description=(
            "Optional shale-neutron confirmation (v/v) for the GR guard: when set (e.g. 0.12), "
            "GR > tight_gr_max only rejects rows with NPHI >= tight_gr_shale_nphi_min, preserving "
            "low-NPHI micaceous/sub-arkosic calcite-cemented sandstones"
        ),
    )
    tight_pef_min: Optional[float] = Field(
        None,
        ge=0.0,
        le=20.0,
        description="Optional min non-barite PEF (b/e) guard for tight/cement streaks",
    )
    tight_rt_min: Optional[float] = Field(
        None,
        ge=0.0,
        le=1000.0,
        description="Optional min deep RT (ohm-m) guard to prevent conductive pyrite false positives",
    )
    tight_dtc_max: Optional[float] = Field(
        None,
        gt=30.0,
        le=150.0,
        description="Optional max compressional slowness DTC (us/ft) guard or sonic-cement threshold for tight streaks",
    )
    tight_sonic_candidate: bool = Field(
        False,
        description=(
            "Promote fast-sonic dense beds (DTC <= tight_dtc_max, NPHI <= tight_nphi_max, "
            "RHOB >= tight_rhob_sonic_min) as tight-cement candidates even when K-feldspar suppresses RHOB below tight_rhob_min"
        ),
    )
    tight_rhob_sonic_min: float = Field(
        2.52,
        ge=2.2,
        le=3.5,
        description="Min bulk density RHOB (g/cc) floor for the sonic-cement candidate path",
    )
    tight_bridge_gap: int = Field(
        1,
        ge=0,
        le=10,
        description="Maximum interior sample gap to bridge between adjacent tight streak samples",
    )
    tight_litho_mode: Literal[
        "replace_matrix",
        "pore_filling_fixed",
        "pore_filling_sonic_density",
        "keep",
    ] = Field(
        "replace_matrix",
        description=(
            "How flagged tight streaks update matrix volumes: 'replace_matrix' (legacy 100% non-clay cement), "
            "'pore_filling_fixed' (fixed pre-compactional IGV cement fraction preserving VSAND), "
            "'pore_filling_sonic_density' (closed-form RHOB+DTC cement fraction with fixed-IGV fallback), "
            "or 'keep' (flag only)"
        ),
    )
    tight_cement_fraction: float = Field(
        0.35,
        ge=0.05,
        le=1.0,
        description="Fixed pre-compactional IGV cement fraction (v/v of non-clay matrix) for fixed-IGV mode and sonic-density fallback",
    )
    tight_cement_max_fraction: float = Field(
        0.45,
        ge=0.15,
        le=1.0,
        description="Upper cement fraction bound (v/v of non-clay matrix) for sonic-density pore-fill partitioning (raise up to 1.0 for grain-replacive carbonate)",
    )
    tight_force_zero_phi: bool = Field(
        False,
        description="Optionally force PHIT/PHIE/PHID = 0 in flagged tight streaks (default computes porosity naturally from updated RHOM)",
    )
    tight_sonic_poro_cap: bool = Field(
        False,
        description="Cap PHIT/PHIE in flagged tight streaks by Raymer-Hunt-Gardner sonic porosity when DTC is available (prevents shoulder-averaged RHOB phantom porosity)",
    )


class WorkspaceHCCorrectionRequest(
    WorkspaceFilterBase, GammaParameters, TightStreakParameters, QcWeightedInputsMixin
):
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_silt_point: Optional[Tuple[float, float]] = Field(None)
    dry_clay_point: Tuple[float, float] = Field((0.33, 2.7))
    water_point: Tuple[float, float] = Field((1.0, 1.0))
    model: str = Field(
        "sand_shale", description="Lithology model ('sand_shale' or 'ssc')"
    )
    corr_angle: Optional[float] = Field(
        None,
        description="Explicit correction angle (degrees). If omitted, calculated from rho_water, rho_hc, hi_hc.",
    )
    rho_water: float = Field(1.0, description="Water density (g/cc)")
    rho_hc: float = Field(0.8, description="Hydrocarbon density (g/cc)")
    hi_hc_override: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Explicit user override for hydrocarbon hydrogen index (v/v). "
            "When omitted, HI_hc is computed authoritatively on the backend "
            "from rho_hc and hc_fluid_type."
        ),
    )
    hi_hc: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Deprecated alias for hi_hc_override. Prefer omitting hi_hc so the "
            "backend computes HI_hc authoritatively from rho_hc and hc_fluid_type."
        ),
    )
    hc_fluid_type: Literal["auto", "gas", "oil"] = Field(
        "auto",
        description=(
            "HC phase selection: in constant mode, estimates hi_hc from rho_hc when "
            "hi_hc is omitted; in dynamic mode, 'auto' resolves oil vs gas from Fluid "
            "Systems/contacts and log flags (oil fallback), while 'oil'/'gas' force "
            "that phase explicitly."
        ),
    )
    mode: Literal["constant", "dynamic"] = Field(
        "constant", description="Constant fluid properties or dynamic P-T EOS modeling"
    )
    correction_method: Literal[
        "crossplot", "invaded_zone_standard", "sxo_flushed_zone"
    ] = Field("crossplot", description="Hydrocarbon correction formulation")
    mud_type: Optional[Literal["WBM", "OBM", "SBM"]] = Field(
        None,
        description="Mud type override ('WBM', 'OBM', 'SBM') for invaded-zone / Sxo HC correction",
    )
    hi_mf: Optional[float] = Field(
        None, gt=0, description="Optional mud-filtrate hydrogen index override (v/v)"
    )
    shale_cutoff: Optional[float] = Field(
        0.50,
        ge=0.0,
        le=1.0,
        description="Vsh cutoff above which HC correction leaves non-reservoir shales unchanged",
    )
    max_shc: float = Field(
        0.85,
        gt=0.0,
        le=1.0,
        description="Maximum physically plausible flushed-zone HC saturation cap for crossplot & invaded-zone HC correction",
    )
    use_filtrate_in_crossplot: bool = Field(
        True,
        description=(
            "Dynamic crossplot mode: use mud-filtrate density and HI (Hole Sections / Well Header) "
            "for flushed-zone correction angles, falling back to formation brine when filtrate metadata is absent."
        ),
    )
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced NPHI/RHOB inputs when available",
    )
    fluid_density: Optional[FluidDensityConfig] = Field(
        None,
        description="Optional continuous RHO_FL config shared with Flushed (Sxo) HC correction for fresh Simandoux/OBM SXO_EST",
    )
    mud_filtrate_density: Optional[float] = Field(
        None, gt=0, description="Mud-filtrate density from well metadata (g/cc)"
    )
    mud_filtrate_salinity: Optional[float] = Field(
        None,
        ge=0,
        le=1_000_000,
        description="Mud-filtrate salinity from well metadata (ppm)",
    )
    lithology_coeff: float = Field(
        1.0, ge=0, description="Lithology coefficient for neutron excavation effect"
    )
    use_apparent_elec_density: bool = Field(
        False,
        description="Use apparent electron density when deriving correction angles",
    )
    allow_md_as_tvd: bool = Field(
        False,
        description=(
            "When true, allows falling back to measured depth (DEPTH) as TVD for "
            "vertical wells that have neither a TVD/TVDSS curve nor a directional survey."
        ),
    )
    temp_grad: float = Field(
        30.0, ge=5.0, le=100.0, description="Temperature gradient (°C/km)"
    )
    surf_temp: float = Field(
        25.0, ge=0.0, le=60.0, description="Surface temperature (°C)"
    )
    pres_grad: float = Field(
        10.2, ge=5.0, le=25.0, description="Pressure gradient (MPa/km)"
    )
    surf_pres: float = Field(
        0.1013, ge=0.0, le=5.0, description="Absolute surface pressure (MPa)"
    )
    gas_gravity: float = Field(0.65, ge=0.55, le=1.5)
    oil_api: float = Field(35.0, ge=5.0, le=70.0)
    gor: float = Field(100.0, ge=0.0, le=5000.0, description="Solution GOR (Sm³/Sm³)")
    salinity_ppm: float = Field(30000.0, ge=0.0, le=350000.0)
    use_fluid_systems: bool = Field(
        True,
        description=(
            "Dynamic mode: use project Fluids (salinity, oil API, GOR, gas SG) per pressure "
            "system, and fluid contacts / single-phase systems to pick oil vs gas. Request "
            "values stay the fallback for untagged or blank intervals."
        ),
    )
    buffer: float = Field(
        0.0,
        description="Flagging tolerance (crossplot distance along matrix-clay line); only widens HC flagging",
    )
    flag_mode: str = Field(
        "strict",
        description=(
            "'strict': flag only points beyond the clean-sand line; "
            "'vsh_gr': also flag points whose crossplot clay estimate in target_mode "
            "is below VSH_GR - vsh_tol (shaly gas sands)"
        ),
    )
    vsh_tol: float = Field(
        0.05, description="Vshale tolerance used when flag_mode='vsh_gr'"
    )
    target_mode: str = Field(
        "bulk",
        description="Interpret VSH_GR as 'bulk' clay volume (default) or 'solid' clay fraction of solids",
    )
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    enable_coal_flagging: bool = Field(
        False, description="Flag coal beds and exclude them from HC shift"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    coal_exclude_washout: bool = Field(
        True,
        description="Exclude caliper/DRHO-confirmed washouts from auto coal flagging unless jointly confirmed by low GR, high RT, and slow coal DTC",
    )
    coal_washout_dcali: float = Field(
        1.5,
        ge=0.5,
        le=12.0,
        description="Minimum caliper excess (in) to treat low-RHOB/high-NPHI intervals as washout rather than coal",
    )
    coal_drho_max: Optional[float] = Field(
        0.15,
        gt=0.0,
        le=1.0,
        description="Maximum |DRHO| (g/cc) before treating low-RHOB/high-NPHI intervals as density pad standoff badhole",
    )
    coal_gr_max: Optional[float] = Field(
        85.0,
        gt=0.0,
        le=300.0,
        description="Optional max Gamma Ray / CGR (API) for auto coal flagging; intervals above this are treated as shale/washout",
    )
    coal_rt_min: Optional[float] = Field(
        5.0,
        ge=0.0,
        le=1000.0,
        description="Optional min deep resistivity RT (ohm-m) for auto coal flagging; intervals below this without local RT contrast are rejected as non-coal",
    )
    coal_rt_contrast_min: float = Field(
        1.5,
        ge=0.0,
        le=20.0,
        description="Minimum local RT / rolling-median(RT) ratio to preserve thin coal seams in conductive shales",
    )
    coal_dtc_min: Optional[float] = Field(
        105.0,
        gt=40.0,
        le=220.0,
        description="Optional min compressional slowness DTC (us/ft) used as positive sonic confirmation for coal",
    )
    badhole_treatment: str = Field(
        "none",
        description="How to treat BADHOLE intervals: 'none', 'vsh_gr', 'interpolate', or 'ignore'",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional interval manual overrides for coal and badhole flagging: [{'id': str, 'top': float, 'bottom': float, 'coal_mode': Optional[str], 'badhole_mode': Optional[str], 'target': Optional[str], 'action': Optional[str], 'enabled': Optional[bool], 'comment': Optional[str]}]",
    )


class WorkspaceDenCorrectionRequest(
    WorkspaceFilterBase, GammaParameters, QcWeightedInputsMixin
):
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_clay_point: Tuple[float, float] = Field((0.33, 2.7))
    rho_water: float = Field(1.0, description="Water density (g/cc)")
    sync_endpoints: bool = Field(
        True,
        description="Synchronize rho_ma, phin_sh, and phid_sh with dry_sand_point and dry_clay_point",
    )
    rho_ma: float = Field(2.65, description="Matrix density override (g/cc)")
    phin_sh: float = Field(0.33, description="Shale neutron porosity override (v/v)")
    phid_sh: float = Field(0.05, description="Shale density porosity override (v/v)")
    scope: str = Field(
        "vsh_mismatch",
        description="Correction scope: 'vsh_mismatch', 'badhole_only', or 'full'",
    )
    vsh_mismatch_threshold: float = Field(
        0.15,
        description="Min |VSH_DN - VSH_GR| to trigger density reconstruction when scope=='vsh_mismatch'",
    )
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    enable_coal_flagging: bool = Field(
        False, description="Flag coal beds and exclude them from density reconstruction"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    coal_exclude_washout: bool = Field(
        True,
        description="Exclude caliper/DRHO-confirmed washouts from auto coal flagging unless jointly confirmed by low GR, high RT, and slow coal DTC",
    )
    coal_washout_dcali: float = Field(
        1.5,
        ge=0.5,
        le=12.0,
        description="Minimum caliper excess (in) to treat low-RHOB/high-NPHI intervals as washout rather than coal",
    )
    coal_drho_max: Optional[float] = Field(
        0.15,
        gt=0.0,
        le=1.0,
        description="Maximum |DRHO| (g/cc) before treating low-RHOB/high-NPHI intervals as density pad standoff badhole",
    )
    coal_gr_max: Optional[float] = Field(
        85.0,
        gt=0.0,
        le=300.0,
        description="Optional max Gamma Ray / CGR (API) for auto coal flagging; intervals above this are treated as shale/washout",
    )
    coal_rt_min: Optional[float] = Field(
        5.0,
        ge=0.0,
        le=1000.0,
        description="Optional min deep resistivity RT (ohm-m) for auto coal flagging; intervals below this without local RT contrast are rejected as non-coal",
    )
    coal_rt_contrast_min: float = Field(
        1.5,
        ge=0.0,
        le=20.0,
        description="Minimum local RT / rolling-median(RT) ratio to preserve thin coal seams in conductive shales",
    )
    coal_dtc_min: Optional[float] = Field(
        105.0,
        gt=40.0,
        le=220.0,
        description="Optional min compressional slowness DTC (us/ft) used as positive sonic confirmation for coal",
    )
    protect_hc_rows: bool = Field(
        True,
        description=(
            "Skip samples already flagged by hydrocarbon correction (HC_FLAG == 1) and "
            "preserve their NPHI_HC/RHOB_HC/HC_FLAG values"
        ),
    )


class WorkspaceBadholeRhobReconstructRequest(
    WorkspaceFilterBase, GammaParameters, QcWeightedInputsMixin
):
    """QAQC curve-level bulk density (RHOB) reconstruction across badhole / washout intervals."""

    method: Literal["auto", "multivariate", "gardner", "den_correction"] = Field(
        "auto",
        description=(
            "Reconstruction method: 'auto' (Ridge -> Calibrated Gardner -> NPHI+VSH_GR), "
            "'multivariate' (good-hole Ridge regression), 'gardner' (calibrated sonic), "
            "or 'den_correction' (physics NPHI + VSH_GR)."
        ),
    )
    include_nphi: bool = Field(
        False,
        description=(
            "Include NPHI as a predictor in multivariate Ridge regression. Off by default "
            "to prevent borehole-inflated NPHI in severe washouts from biasing RHOB."
        ),
    )
    ridge_alpha: float = Field(
        1.0,
        gt=0.0,
        le=1000.0,
        description="L2 regularization strength for multivariate Ridge",
    )
    use_enhanced_logs: bool = Field(
        False, description="Prefer *_ENH curves when present"
    )
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_clay_point: Tuple[float, float] = Field((0.33, 2.7))
    rho_water: float = Field(1.0, description="Water density (g/cc)")
    sync_endpoints: bool = Field(
        True,
        description="Synchronize rho_ma, phin_sh, and phid_sh with dry_sand_point and dry_clay_point",
    )
    rho_ma: float = Field(2.65, description="Matrix density override (g/cc)")
    phin_sh: float = Field(0.33, description="Shale neutron porosity override (v/v)")
    phid_sh: float = Field(0.05, description="Shale density porosity override (v/v)")
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    enable_coal_flagging: bool = Field(
        True, description="Exclude flagged coal seams from badhole RHOB reconstruction"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    coal_exclude_washout: bool = Field(
        True,
        description="Exclude caliper/DRHO-confirmed washouts from auto coal flagging unless jointly confirmed by low GR, high RT, and slow coal DTC",
    )
    coal_washout_dcali: float = Field(
        1.5,
        ge=0.5,
        le=12.0,
        description="Minimum caliper excess (in) to treat low-RHOB/high-NPHI intervals as washout rather than coal",
    )
    coal_drho_max: Optional[float] = Field(
        0.15,
        gt=0.0,
        le=1.0,
        description="Maximum |DRHO| (g/cc) before treating low-RHOB/high-NPHI intervals as density pad standoff badhole",
    )
    coal_gr_max: Optional[float] = Field(
        85.0,
        gt=0.0,
        le=300.0,
        description="Optional max Gamma Ray / CGR (API) for auto coal flagging; intervals above this are treated as shale/washout",
    )
    coal_rt_min: Optional[float] = Field(
        5.0,
        ge=0.0,
        le=1000.0,
        description="Optional min deep resistivity RT (ohm-m) for auto coal flagging; intervals below this without local RT contrast are rejected as non-coal",
    )
    coal_rt_contrast_min: float = Field(
        1.5,
        ge=0.0,
        le=20.0,
        description="Minimum local RT / rolling-median(RT) ratio to preserve thin coal seams in conductive shales",
    )
    coal_dtc_min: Optional[float] = Field(
        105.0,
        gt=40.0,
        le=220.0,
        description="Optional min compressional slowness DTC (us/ft) used as positive sonic confirmation for coal",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional manual coal/badhole interval overrides",
    )
    nphi_scope: Literal["severe_only", "all_badhole", "rhob_only"] = Field(
        "severe_only",
        description=(
            "NPHI badhole treatment scope: 'severe_only' (default — reconstructs NPHI only where "
            "DCALI >= nphi_dcali_threshold, NPHI > nphi_max_threshold, or NPHI_QC_CONF < threshold; "
            "uses NPHI_ENV_CORR in mild badhole), 'all_badhole', or 'rhob_only'."
        ),
    )
    nphi_method: Optional[
        Literal["auto", "multivariate", "sonic_vsh", "neu_from_rhob"]
    ] = Field(
        None,
        description=(
            "Optional override for NPHI reconstruction method. When omitted, follows the primary "
            "RHOB method (auto -> auto, multivariate -> joint Ridge, gardner -> sonic_vsh, "
            "den_correction -> neu_from_rhob)."
        ),
    )
    nphi_dcali_threshold: float = Field(
        3.5,
        ge=0.5,
        le=12.0,
        description="Differential caliper threshold (in) above which NPHI is treated as severely washed out",
    )
    nphi_max_threshold: float = Field(
        0.45,
        ge=0.25,
        le=0.70,
        description="Upper NPHI bound (v/v) indicating borehole-fluid inflation in severe badhole",
    )
    nphi_conf_threshold: float = Field(
        0.50,
        ge=0.0,
        le=1.0,
        description="Minimum environmental QC confidence (NPHI_QC_CONF) before severe badhole NPHI replacement",
    )
    use_env_corr_in_mild: bool = Field(
        True,
        description="Use NPHI_ENV_CORR on mild badhole intervals when nphi_scope == 'severe_only'",
    )
    dtc_scope: Literal["off", "sonic_qc", "all_badhole"] = Field(
        "off",
        description=(
            "Optional compressional sonic (DTC) badhole repair scope: 'off' (default), "
            "'sonic_qc' (cycle skips, mud arrivals, out-of-bounds, badhole dropouts, severe washout), "
            "or 'all_badhole'."
        ),
    )
    dtc_method: Literal["auto", "multivariate", "faust", "despike"] = Field(
        "auto",
        description="DTC reconstruction method: 'auto', 'multivariate', 'faust', or 'despike'",
    )
    dtc_dcali_threshold: float = Field(
        4.5,
        ge=0.5,
        le=12.0,
        description="Differential caliper threshold (in) for severe-washout DTC anomaly repair",
    )
    dts_scope: Literal["off", "sonic_qc", "all_badhole"] = Field(
        "off",
        description=(
            "Optional dipole shear sonic (DTS) badhole repair scope: 'off' (default), "
            "'sonic_qc' (unphysical Vp/Vs, spikes, out-of-bounds, washout DCALI >= threshold), "
            "or 'all_badhole'."
        ),
    )
    dts_method: Literal["auto", "multivariate", "castagna"] = Field(
        "auto",
        description="DTS reconstruction method: 'auto', 'multivariate', or 'castagna'",
    )
    dts_dcali_threshold: float = Field(
        2.5,
        ge=0.5,
        le=12.0,
        description="Differential caliper threshold (in) for washout DTS repair",
    )
    feather_pts: int = Field(
        0,
        ge=0,
        le=3,
        description="Optional legacy outside-edge cosine feathering samples (0-3) used only in 'hard_splice' mode",
    )
    splice_mode: Literal["anchored_taper", "hard_splice"] = Field(
        "anchored_taper",
        description="Boundary connection mode: 'anchored_taper' (inside-interval clean shoulder tie-in) or 'hard_splice'",
    )
    taper_depth_ft: float = Field(
        3.0,
        ge=0.5,
        le=15.0,
        description="Inside-interval cosine residual taper length (ft, auto-scaled for metric depth logs)",
    )
    infill_missing_nd: bool = Field(
        True,
        description="Also reconstruct missing (NaN) RHOB/NPHI gaps whenever washout-tolerant predictors are valid",
    )
    max_missing_gap_ft: float = Field(
        50.0,
        ge=5.0,
        le=500.0,
        description="Continuous missing-data gap length guardrail (ft) for QC warning",
    )
    nphi_coupling: Literal["physics_prior", "independent"] = Field(
        "physics_prior",
        description="Joint NPHI modeling mode: 'physics_prior' (neu_correction prior + shrunk residual) or 'independent'",
    )
    exclude_hc_from_calibration: bool = Field(
        False,
        description="Exclude HC_FLAG intervals from good-hole Ridge/Gardner/Faust calibration",
    )
    exclude_rt_in_hc: Union[bool, Literal["auto"]] = Field(
        "auto",
        description="Drop log10(RT) from Ridge predictors: 'auto' (drop when HC_FLAG >15% of good hole), True, or False",
    )
    fit_by_zone: bool = Field(
        False,
        description="Calibrate separate good-hole reconstruction models per ZONES formation (falling back to global fit when sparse)",
    )


class MultiMineralZoneConfig(BaseModel):
    minerals: Optional[List[str]] = Field(
        None,
        description="Zone-specific active mineral list overriding well-wide minerals",
    )
    mineral_bounds: Optional[Dict[str, Tuple[float, float]]] = Field(
        None,
        description="Zone-specific per-mineral (min, max) volume bounds in [0, 1]",
    )
    mineral_gates: Optional[Dict[str, Literal["always", "tight_only", "coal_only"]]] = (
        Field(
            None,
            description="Zone-specific per-mineral flag gates ('always', 'tight_only', 'coal_only')",
        )
    )
    mineral_endpoints: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="Zone-specific per-mineral log response overrides (RHOB, NPHI, DTC, GR)",
    )
    input_logs: Optional[List[str]] = Field(
        None,
        description="Zone-specific input log subset overriding well-wide input_logs",
    )
    tool_uncertainties: Optional[Dict[str, float]] = Field(
        None,
        description="Zone-specific tool uncertainty overrides (sigma_k)",
    )
    sonic_model: Optional[Literal["wyllie", "rhg"]] = Field(
        None,
        description="Zone-specific sonic forward model ('wyllie' or 'rhg')",
    )
    phi_max: Optional[float] = Field(
        None,
        ge=0.01,
        le=0.60,
        description="Zone-specific maximum total porosity ceiling (v/v)",
    )
    gate_coal_flag: Optional[bool] = Field(
        None,
        description="Zone-specific coal sub-model toggle",
    )
    gate_tight_flag: Optional[bool] = Field(
        None,
        description="Zone-specific tight calcite gating toggle",
    )


class WorkspaceLithologyRequest(
    WorkspaceFilterBase, GammaParameters, TightStreakParameters, QcWeightedInputsMixin
):
    model: str = Field(
        "ssc",
        description="Lithology model: 'ssc', 'sand_shale', 'carbonate', 'multi_mineral', or 'vsh_gr'",
    )
    carbonate_model: Literal["single", "double"] = Field(
        "double",
        description="Carbonate sub-model: 'single' (limestone or dolostone + clay) or 'double' (calcite + dolomite + clay)",
    )
    carbonate_type: Literal["limestone", "dolostone"] = Field(
        "limestone",
        description="Dominant carbonate lithology for single-mineral carbonate model",
    )
    carbonate_method: Literal["neu_den", "den_pef"] = Field(
        "neu_den",
        description="Crossplot method for double-mineral carbonate model: 'neu_den' or 'den_pef'",
    )
    carbonate_vclay_source: Literal["gamma", "neu_den"] = Field(
        "gamma",
        description="Clay volume source for single-mineral carbonate model: 'gamma' (GR/CGR) or 'neu_den'",
    )
    carbonate_linearize_pef: bool = Field(
        True,
        description="Linearize PEF via U = PEF * RHOB in carbonate 'den_pef' mode",
    )
    dry_calc_point: Tuple[float, float] = Field((0.0, 2.71))
    dry_dolo_point: Tuple[float, float] = Field((0.01, 2.87))
    pef_calc: float = Field(5.08, gt=0.0)
    pef_dolo: float = Field(3.14, gt=0.0)
    pef_clay: float = Field(2.2, gt=0.0)
    pef_fluid: float = Field(0.36, gt=0.0)
    use_hc_corrected: bool = Field(
        False, description="Use NPHI_HC and RHOB_HC curves if present"
    )
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced GR_ENH/NPHI_ENH/RHOB_ENH curves when present",
    )
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_silt_point: Tuple[Optional[float], Optional[float]] = Field((None, 2.68))
    dry_clay_point: Tuple[Optional[float], Optional[float]] = Field((0.33, 2.7))
    fluid_point: Tuple[float, float] = Field((1.0, 1.0))
    wet_clay_point: Tuple[Optional[float], Optional[float]] = Field((None, None))
    silt_line_angle: float = Field(119.0)
    minerals: List[str] = Field(
        default_factory=lambda: ["QUARTZ", "CALCITE", "DOLOMITE", "SHALE"]
    )
    mineral_preset: Literal["standard", "brent_subarkose_calcite_4log"] = Field(
        "standard",
        description=(
            "Multi-mineral parameterization preset: 'standard' uses Config.MINERALS_LOG_VALUE; "
            "'brent_subarkose_calcite_4log' configures a parsimonious 3-solid + fluid model "
            "(sub-arkose host QUARTZ [2.64 g/cc, 57.5 us/ft], CALCITE [2.71 g/cc, 47.5 us/ft], SHALE) "
            "over GR/NPHI/RHOB/DTC (5 equations, 4 unknowns, no PEF required)."
        ),
    )
    input_logs: Optional[List[str]] = Field(
        None,
        description=(
            "Log curves fed to the multi-mineral inversion (e.g. ['PEF', 'THOR', 'POTA']). "
            "Defaults to every available curve among GR, NPHI, RHOB, PEF, DTC, POTA, THOR, URAN. "
            "Use this to exclude logs affected by heavy minerals or hot sand (e.g. drop GR/NPHI/RHOB)."
        ),
    )
    phi_max: float = Field(
        0.40,
        description="Maximum total porosity ceiling (v/v) for multi-mineral simplex",
        ge=0.05,
        le=0.60,
    )
    mineral_bounds: Optional[Dict[str, Tuple[float, float]]] = Field(
        None,
        description="Optional per-mineral (min, max) volume fraction bounds in [0, 1], e.g. {'KFELD': (0.0, 0.35)}",
    )
    mineral_gates: Optional[Dict[str, Literal["always", "tight_only", "coal_only"]]] = (
        Field(
            None,
            description="Optional per-mineral flag gate: 'always', 'tight_only' (active only where TIGHT_FLAG=1), or 'coal_only' (active only where COAL_FLAG=1)",
        )
    )
    mineral_endpoints: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="Optional per-mineral log response overrides (e.g. {'SHALE': {'RHOB': 2.68, 'NPHI': 0.34}})",
    )
    tool_uncertainties: Optional[Dict[str, float]] = Field(
        None,
        description="Optional per-log measurement uncertainty overrides (sigma_k) for chi-squared weighting",
    )
    sonic_model: Literal["wyllie", "rhg"] = Field(
        "wyllie",
        description="Compressional slowness forward model for multi-mineral inversion: 'wyllie' (linear time-average) or 'rhg' (Raymer-Hunt-Gardner 1980)",
    )
    gate_coal_flag: bool = Field(
        False,
        description="When True, run a dedicated low-porosity coal sub-model (COAL/SHALE/QUARTZ, phi_max<=0.02) on COAL_FLAG rows",
    )
    gate_tight_flag: bool = Field(
        False,
        description="When True, restrict CALCITE (and any tight_only minerals) to TIGHT_FLAG rows so porous sand keeps higher degrees of freedom",
    )
    zone_configs: Optional[Dict[str, MultiMineralZoneConfig]] = Field(
        None,
        description="Optional per-zone multi-mineral overrides keyed by formation zone name (e.g. {'Ness': {...}, 'Rannoch': {...}}). Unspecified fields inherit from the well-wide request.",
    )
    linearize_pef: bool = Field(
        False,
        description="Linearize PEF via volumetric cross-section U = PEF * RHOB",
    )
    rt_curve: Optional[str] = Field(
        None,
        description="Deep resistivity curve mnemonic override (e.g. 'RT', 'RD', 'RDEP', 'LLD')",
    )
    porosity_method: str = Field("density")
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    auto_scale: bool = Field(True)
    enable_coal_flagging: bool = Field(
        False, description="Flag coal intervals and assign VCOAL=1, other minerals=0"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    coal_exclude_washout: bool = Field(
        True,
        description="Exclude caliper/DRHO-confirmed washouts from auto coal flagging unless jointly confirmed by low GR, high RT, and slow coal DTC",
    )
    coal_washout_dcali: float = Field(
        1.5,
        ge=0.5,
        le=12.0,
        description="Minimum caliper excess (in) to treat low-RHOB/high-NPHI intervals as washout rather than coal",
    )
    coal_drho_max: Optional[float] = Field(
        0.15,
        gt=0.0,
        le=1.0,
        description="Maximum |DRHO| (g/cc) before treating low-RHOB/high-NPHI intervals as density pad standoff badhole",
    )
    coal_gr_max: Optional[float] = Field(
        85.0,
        gt=0.0,
        le=300.0,
        description="Optional max Gamma Ray / CGR (API) for auto coal flagging; intervals above this are treated as shale/washout",
    )
    coal_rt_min: Optional[float] = Field(
        5.0,
        ge=0.0,
        le=1000.0,
        description="Optional min deep resistivity RT (ohm-m) for auto coal flagging; intervals below this without local RT contrast are rejected as non-coal",
    )
    coal_rt_contrast_min: float = Field(
        1.5,
        ge=0.0,
        le=20.0,
        description="Minimum local RT / rolling-median(RT) ratio to preserve thin coal seams in conductive shales",
    )
    coal_dtc_min: Optional[float] = Field(
        105.0,
        gt=40.0,
        le=220.0,
        description="Optional min compressional slowness DTC (us/ft) used as positive sonic confirmation for coal",
    )
    badhole_treatment: str = Field(
        "none",
        description="How to treat BADHOLE intervals: 'none', 'reconstruct', 'vsh_gr', 'interpolate', or 'ignore'",
    )
    badhole_rhob_method: Literal[
        "auto", "multivariate", "gardner", "den_correction"
    ] = Field(
        "auto",
        description="RHOB reconstruction method when badhole_treatment == 'reconstruct'",
    )
    badhole_rhob_include_nphi: bool = Field(
        False,
        description="Allow NPHI as predictor in multivariate badhole RHOB reconstruction (auto-disabled on active NPHI badhole intervals)",
    )
    badhole_nphi_scope: Literal["severe_only", "all_badhole", "rhob_only"] = Field(
        "severe_only",
        description="NPHI badhole treatment scope when badhole_treatment == 'reconstruct': 'severe_only', 'all_badhole', or 'rhob_only'",
    )
    badhole_nphi_method: Optional[
        Literal["auto", "multivariate", "sonic_vsh", "neu_from_rhob"]
    ] = Field(
        None,
        description="Optional NPHI reconstruction method override when badhole_treatment == 'reconstruct'",
    )
    badhole_nphi_dcali_threshold: float = Field(
        3.5,
        ge=0.5,
        le=12.0,
        description="Differential caliper threshold (in) for severe badhole NPHI reconstruction",
    )
    badhole_nphi_max_threshold: float = Field(
        0.45,
        ge=0.25,
        le=0.70,
        description="Upper NPHI bound (v/v) for severe badhole NPHI reconstruction",
    )
    badhole_use_env_corr_in_mild: bool = Field(
        True,
        description="Use NPHI_ENV_CORR on mild badhole depths when badhole_nphi_scope == 'severe_only'",
    )
    badhole_splice_mode: Literal["anchored_taper", "hard_splice"] = Field(
        "anchored_taper",
        description="Boundary connection mode for badhole reconstruction: 'anchored_taper' or 'hard_splice'",
    )
    badhole_taper_depth_ft: float = Field(
        3.0,
        ge=0.5,
        le=15.0,
        description="Inside-interval cosine residual taper length (ft) for anchored boundary tie-in",
    )
    badhole_infill_missing_nd: bool = Field(
        True,
        description="Also reconstruct missing (NaN) RHOB/NPHI gaps when washout-tolerant predictors exist",
    )
    badhole_nphi_coupling: Literal["physics_prior", "independent"] = Field(
        "physics_prior",
        description="Joint NPHI coupling mode: 'physics_prior' or 'independent'",
    )
    badhole_exclude_hc_from_calibration: bool = Field(
        False,
        description="Exclude HC_FLAG intervals from good-hole badhole reconstruction calibration",
    )
    badhole_exclude_rt_in_hc: Union[bool, Literal["auto"]] = Field(
        "auto",
        description="Resistivity guard in HC wells: 'auto' (drop RT when HC >15% of good hole), True, or False",
    )
    badhole_fit_by_zone: bool = Field(
        False,
        description="Calibrate separate badhole reconstruction models per ZONES formation",
    )
    use_qaqc_rhob_recon: bool = Field(
        False,
        description="Reuse QAQC RHOB_DEN_CORR / NPHI_NEU_CORR curves when present and covering all active badhole depths",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional interval manual overrides for coal and badhole flagging: [{'id': str, 'top': float, 'bottom': float, 'coal_mode': Optional[str], 'badhole_mode': Optional[str], 'target': Optional[str], 'action': Optional[str], 'enabled': Optional[bool], 'comment': Optional[str]}]",
    )


class GrainDensityCorrelation(BaseModel):
    """Project-scoped calibrated grain/matrix density correlation.

    Applies a core-calibrated trend to override the mineral-model matrix density when
    computing density porosity. Two forms are supported:

    1. Single anchored driver (``driver_col`` + ``k``)::

           rho_ma(z) = rho_ma_clean + k * (driver(z) - driver_clean)

    2. Multi-log ridge/Huber fit (``driver_cols`` + ``coef``/``center``/``scale``)::

           rho_ma(z) = intercept + sum_j coef_j * (driver_j(z) - center_j) / scale_j

    Use the multivariate form when the gamma driver is heteroscedastic (GR/CGR/SGR mix
    K/Th/U sources), adding RHOB, NPHI, the Burke M-parameter, or acoustic impedance as
    co-drivers. Calibrated once per project via the SCAL
    ``/scal/grain_density_correlation(_multivariate)`` endpoints.
    """

    enabled: bool = Field(
        False, description="Apply the calibrated grain density correlation to rho_ma."
    )
    driver_col: str = Field(
        "CGR",
        description=(
            "Single-driver log curve for the anchored correlation. Resolved case-insensitively "
            "with fallbacks CGR, SGR, GR, GAMMA. Ignored when ``driver_cols`` is populated."
        ),
    )
    driver_cols: List[str] = Field(
        default_factory=list,
        description=(
            "Multi-log driver columns for the ridge/Huber correlation, in the same order as "
            "``coef``/``center``/``scale``. When non-empty, overrides ``driver_col``."
        ),
    )
    coef: List[float] = Field(
        default_factory=list,
        description="Standardized ridge coefficients per driver (g/cc per standardized unit).",
    )
    center: List[float] = Field(
        default_factory=list,
        description="Robust driver centers used for standardization.",
    )
    scale: List[float] = Field(
        default_factory=list,
        description="Robust driver IQR scales used for standardization.",
    )
    intercept: Optional[float] = Field(
        None,
        description=(
            "Fitted clean-sand intercept for the multi-log form (g/cc). Defaults to "
            "``rho_ma_clean`` when omitted."
        ),
    )
    rho_ma_clean: float = Field(
        2.65, gt=0.0, description="Clean-sand grain density anchor (g/cc)."
    )
    k: float = Field(
        0.0, description="Calibrated single-driver slope (g/cc per driver unit)."
    )
    driver_clean: float = Field(
        0.0, description="Driver reading of the clean/low-clay end member."
    )
    rho_ma_min: float = Field(
        2.55, gt=0.0, description="Lower physical clamp for predicted rho_ma (g/cc)."
    )
    rho_ma_max: float = Field(
        3.00, gt=0.0, description="Upper physical clamp for predicted rho_ma (g/cc)."
    )


class WorkspacePorosityRequest(
    WorkspaceFilterBase, GammaParameters, TightStreakParameters, QcWeightedInputsMixin
):
    method: Literal[
        "den",
        "neu_den",
        "sonic_wyllie",
        "sonic_hunt_raymer",
        "avg_weighted",
        "avg_arithmetic",
        "avg_gaymard",
    ] = Field("den", description="Total porosity calculation method")
    sonic_fluid_dt: float = Field(
        190.0, gt=0, allow_inf_nan=False, description="Fluid sonic transit time (us/ft)"
    )
    phit_source: Literal["method", "multi_mineral"] = Field(
        "method",
        description=(
            "Source of PHIT: 'method' uses the selected porosity method; 'multi_mineral' "
            "uses the solver-constructed PHIT_CONSTRUCTED curve (falls back to the method "
            "result where it is missing)"
        ),
    )

    @field_validator("method", mode="before")
    @classmethod
    def normalize_method(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip().lower()
            return {
                "density": "den",
                "neutron_density": "neu_den",
                "xplot": "neu_den",
            }.get(value, value)
        return value

    lithology_model: Optional[str] = Field(
        None,
        description="Active lithology model ('ssc', 'sand_shale', 'carbonate', 'multi_mineral', 'vsh_gr') so porosity uses matching mineral volumes",
    )
    carbonate_model: Literal["single", "double"] = Field("double")
    carbonate_type: Literal["limestone", "dolostone"] = Field("limestone")
    carbonate_method: Literal["neu_den", "den_pef"] = Field("neu_den")
    carbonate_vclay_source: Literal["gamma", "neu_den"] = Field("gamma")
    carbonate_linearize_pef: bool = Field(True)
    dry_calc_point: Tuple[float, float] = Field((0.0, 2.71))
    dry_dolo_point: Tuple[float, float] = Field((0.01, 2.87))
    pef_calc: float = Field(5.08, gt=0.0)
    pef_dolo: float = Field(3.14, gt=0.0)
    pef_clay: float = Field(2.2, gt=0.0)
    pef_fluid: float = Field(0.36, gt=0.0)
    compute_vug_porosity: bool = Field(
        True,
        description="When lithology_model='carbonate' and DTC/DT is present, compute PHIS and separate-vug porosity PHI_VUG",
    )
    vug_poro_model: Literal["base", "power", "quadratic"] = Field(
        "power",
        description="Separate-vug porosity model: 'base' (Lucia-Conti), 'power' or 'quadratic' (Wang-Lucia)",
    )
    vug_alpha: float = Field(2.0, gt=0.0, le=5.0)
    vug_p: float = Field(0.1, ge=0.0, le=2.0)
    crossplot_model: str = Field(
        "ssc", description="Crossplot model passed to neu_den_xplot_poro"
    )
    use_hc_corrected: bool = Field(
        False, description="Use NPHI_HC and RHOB_HC curves if present"
    )
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced GR_ENH/NPHI_ENH/RHOB_ENH curves when present",
    )
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_silt_point: Tuple[Optional[float], Optional[float]] = Field((None, 2.68))
    dry_clay_point: Tuple[Optional[float], Optional[float]] = Field((0.33, 2.7))
    fluid_point: Tuple[float, float] = Field((1.0, 1.0))
    wet_clay_point: Tuple[Optional[float], Optional[float]] = Field((None, None))
    silt_line_angle: float = Field(119.0)
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    enable_coal_flagging: bool = Field(
        False, description="Zero out PHIT and PHIE in flagged coal intervals"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    coal_exclude_washout: bool = Field(
        True,
        description="Exclude caliper/DRHO-confirmed washouts from auto coal flagging unless jointly confirmed by low GR, high RT, and slow coal DTC",
    )
    coal_washout_dcali: float = Field(
        1.5,
        ge=0.5,
        le=12.0,
        description="Minimum caliper excess (in) to treat low-RHOB/high-NPHI intervals as washout rather than coal",
    )
    coal_drho_max: Optional[float] = Field(
        0.15,
        gt=0.0,
        le=1.0,
        description="Maximum |DRHO| (g/cc) before treating low-RHOB/high-NPHI intervals as density pad standoff badhole",
    )
    coal_gr_max: Optional[float] = Field(
        85.0,
        gt=0.0,
        le=300.0,
        description="Optional max Gamma Ray / CGR (API) for auto coal flagging; intervals above this are treated as shale/washout",
    )
    coal_rt_min: Optional[float] = Field(
        5.0,
        ge=0.0,
        le=1000.0,
        description="Optional min deep resistivity RT (ohm-m) for auto coal flagging; intervals below this without local RT contrast are rejected as non-coal",
    )
    coal_rt_contrast_min: float = Field(
        1.5,
        ge=0.0,
        le=20.0,
        description="Minimum local RT / rolling-median(RT) ratio to preserve thin coal seams in conductive shales",
    )
    coal_dtc_min: Optional[float] = Field(
        105.0,
        gt=40.0,
        le=220.0,
        description="Optional min compressional slowness DTC (us/ft) used as positive sonic confirmation for coal",
    )
    badhole_treatment: str = Field(
        "none",
        description="How to treat BADHOLE intervals: 'none', 'reconstruct', 'vsh_gr', 'interpolate', or 'ignore'",
    )
    badhole_rhob_method: Literal[
        "auto", "multivariate", "gardner", "den_correction"
    ] = Field(
        "auto",
        description="RHOB reconstruction method when badhole_treatment == 'reconstruct'",
    )
    badhole_rhob_include_nphi: bool = Field(
        False,
        description="Allow NPHI as predictor in multivariate badhole RHOB reconstruction (auto-disabled on active NPHI badhole intervals)",
    )
    badhole_nphi_scope: Literal["severe_only", "all_badhole", "rhob_only"] = Field(
        "severe_only",
        description="NPHI badhole treatment scope when badhole_treatment == 'reconstruct': 'severe_only', 'all_badhole', or 'rhob_only'",
    )
    badhole_nphi_method: Optional[
        Literal["auto", "multivariate", "sonic_vsh", "neu_from_rhob"]
    ] = Field(
        None,
        description="Optional NPHI reconstruction method override when badhole_treatment == 'reconstruct'",
    )
    badhole_nphi_dcali_threshold: float = Field(
        3.5,
        ge=0.5,
        le=12.0,
        description="Differential caliper threshold (in) for severe badhole NPHI reconstruction",
    )
    badhole_nphi_max_threshold: float = Field(
        0.45,
        ge=0.25,
        le=0.70,
        description="Upper NPHI bound (v/v) for severe badhole NPHI reconstruction",
    )
    badhole_use_env_corr_in_mild: bool = Field(
        True,
        description="Use NPHI_ENV_CORR on mild badhole depths when badhole_nphi_scope == 'severe_only'",
    )
    badhole_splice_mode: Literal["anchored_taper", "hard_splice"] = Field(
        "anchored_taper",
        description="Boundary connection mode for badhole reconstruction: 'anchored_taper' or 'hard_splice'",
    )
    badhole_taper_depth_ft: float = Field(
        3.0,
        ge=0.5,
        le=15.0,
        description="Inside-interval cosine residual taper length (ft) for anchored boundary tie-in",
    )
    badhole_infill_missing_nd: bool = Field(
        True,
        description="Also reconstruct missing (NaN) RHOB/NPHI gaps when washout-tolerant predictors exist",
    )
    badhole_nphi_coupling: Literal["physics_prior", "independent"] = Field(
        "physics_prior",
        description="Joint NPHI coupling mode: 'physics_prior' or 'independent'",
    )
    badhole_exclude_hc_from_calibration: bool = Field(
        False,
        description="Exclude HC_FLAG intervals from good-hole badhole reconstruction calibration",
    )
    badhole_exclude_rt_in_hc: Union[bool, Literal["auto"]] = Field(
        "auto",
        description="Resistivity guard in HC wells: 'auto' (drop RT when HC >15% of good hole), True, or False",
    )
    badhole_fit_by_zone: bool = Field(
        False,
        description="Calibrate separate badhole reconstruction models per ZONES formation",
    )
    use_qaqc_rhob_recon: bool = Field(
        False,
        description="Reuse QAQC RHOB_DEN_CORR / NPHI_NEU_CORR curves when present and covering all active badhole depths",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional interval manual overrides for coal and badhole flagging: [{'id': str, 'top': float, 'bottom': float, 'coal_mode': Optional[str], 'badhole_mode': Optional[str], 'target': Optional[str], 'action': Optional[str], 'enabled': Optional[bool], 'comment': Optional[str]}]",
    )
    fluid_density: Optional[FluidDensityConfig] = Field(
        None,
        description=(
            "Continuous apparent fluid density (RHO_FL) engine configuration. "
            "When omitted or mode='static', the legacy scalar fluid_point density is used."
        ),
    )
    grain_density_correlation: Optional[GrainDensityCorrelation] = Field(
        None,
        description=(
            "Project-scoped calibrated grain density correlation. When enabled, overrides the "
            "mineral-model matrix density (rho_ma) with the calibrated trend before computing "
            "density porosity. Supports a single anchored driver or a multi-log ridge/Huber fit."
        ),
    )
    apply_kerogen_correction: bool = Field(
        True,
        description=(
            "Account for solid kerogen volume (VKERO, derived from TOC when not already solved by "
            "multi-mineral) in matrix density and total porosity across organic-rich shales"
        ),
    )
    kerogen_rho: float = Field(
        1.20,
        gt=0.8,
        le=1.8,
        description="Solid kerogen grain density (g/cc) for kerogen matrix correction",
    )
    kerogen_k_oc: float = Field(
        0.80,
        gt=0.4,
        le=1.0,
        description="Organic carbon mass fraction of kerogen (k_oc, typically 0.75-0.85)",
    )
    kerogen_vsh_min: float = Field(
        0.40,
        ge=0.0,
        le=1.0,
        description="Minimum shale volume gate when deriving VKERO from Passey TOC (prevents stripping HC sand porosity)",
    )
    kerogen_toc_min: float = Field(
        1.0,
        ge=0.0,
        le=50.0,
        description="Minimum TOC (wt%) above which kerogen matrix correction is applied",
    )


class WorkspaceThomasStieberZoneParams(BaseModel):
    enabled: bool = Field(
        True,
        description="Whether Thomas-Stieber is active in this zone (False nullifies TS curves in this zone)",
    )
    dry_sand_poro: float = Field(0.28, description="Clean sand endpoint porosity (v/v)")
    dry_shale_poro: float = Field(
        0.10, description="Pure shale endpoint porosity (v/v)"
    )
    rsand: float = Field(
        20.0, description="Hagiwara sand lamina resistivity Rsand (ohm.m)"
    )
    rv_shale: float = Field(
        4.0, description="Hagiwara vertical shale resistivity Rv_shale (ohm.m)"
    )
    rh_shale: float = Field(
        1.5, description="Hagiwara horizontal shale resistivity Rh_shale (ohm.m)"
    )
    theta: float = Field(
        0.0, description="Relative dip / wellbore deviation angle theta (degrees)"
    )


class WorkspaceThomasStieberRequest(WorkspaceFilterBase, QcWeightedInputsMixin):
    use_hc_corrected: bool = Field(
        True, description="Use NPHI_HC and RHOB_HC curves if present"
    )
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced NPHI_ENH/RHOB_ENH/GR_ENH curves when present",
    )
    use_existing_phit_vsh: bool = Field(
        True,
        description="Use existing evaluated PHIT and Vshale/Vclay curves if present",
    )
    vsh_source: Literal["auto", "vsh_gr", "vshale", "vclay", "vclay_norm"] = Field(
        "auto",
        description=(
            "Shale volume basis for Thomas-Stieber (1975) partitioning: "
            "'auto' (VSH_GR -> VSHALE -> VCLAY -> NPHI/RHOB), "
            "'vsh_gr' (independent GR/CGR wet-shale VSH_GR), "
            "'vshale' (SSC VCLAY+VSILT or bulk VSHALE), "
            "'vclay' (raw dry clay VCLAY), or "
            "'vclay_norm' (shale-normalized VCLAY / VCLAY_shale)."
        ),
    )
    vclay_shale_endpoint: Optional[float] = Field(
        None,
        gt=0.05,
        le=1.0,
        description=(
            "Optional pure-shale dry clay fraction VCLAY_shale (v/v) used when "
            "vsh_source='vclay_norm'. When omitted, auto-estimated from P95 of valid VCLAY."
        ),
    )
    dry_sand_poro: float = Field(0.28, description="Clean sand endpoint porosity (v/v)")
    dry_shale_poro: float = Field(
        0.10, description="Pure shale endpoint porosity (v/v)"
    )
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_clay_point: Tuple[float, float] = Field((0.33, 2.7))
    fluid_point: Tuple[float, float] = Field((1.0, 1.0))
    rsand: float = Field(
        20.0, description="Hagiwara sand lamina resistivity Rsand (ohm.m)"
    )
    rv_shale: float = Field(
        4.0, description="Hagiwara vertical shale resistivity Rv_shale (ohm.m)"
    )
    rh_shale: float = Field(
        1.5, description="Hagiwara horizontal shale resistivity Rh_shale (ohm.m)"
    )
    theta: float = Field(
        0.0, description="Relative dip / wellbore deviation angle theta (degrees)"
    )
    estimate_structural_shale: bool = Field(
        True,
        description="Classify grain-replacing (structural) shale above the laminated line and emit VSH_STR / PHIT_TS / PHIE_TS / PHISAND_TS",
    )
    depths: Optional[List[float]] = Field(
        None,
        description="Optional explicit depth sample list (e.g. brushed selection) constraining calculation, summary KPIs, and cache updates",
    )
    exclude_coal_badhole: bool = Field(
        True,
        description="Exclude flagged tight and badhole rows from Thomas-Stieber calculation and summary metrics (coal rows are always nullified)",
    )
    client_depths: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional depth grid aligning with client-side unsaved curve/flag overrides (phit, vclay, coal_flag, tight_flag, badhole_flag)",
    )
    phit: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side PHIT array override aligned to client_depths",
    )
    vclay: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side VCLAY array override aligned to client_depths",
    )
    vshale: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side VSHALE array override aligned to client_depths",
    )
    vsh_gr: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side VSH_GR array override aligned to client_depths",
    )
    coal_flag: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side COAL_FLAG/VCOAL indicator (>=0.5 = coal) aligned to client_depths",
    )
    tight_flag: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side TIGHT_FLAG indicator (>=0.5 = tight) aligned to client_depths",
    )
    badhole_flag: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side BADHOLE indicator (>=0.5 = badhole) aligned to client_depths",
    )
    client_zones: Optional[List[Optional[str]]] = Field(
        None,
        description="Optional client-side zone labels aligned to client_depths for zone-by-zone Thomas-Stieber evaluation",
    )
    zone_params: Optional[Dict[str, WorkspaceThomasStieberZoneParams]] = Field(
        None,
        description="Optional zone-specific Thomas-Stieber and Hagiwara parameters keyed by zone name; disabled zones are nullified",
    )
    use_triaxial_rt: bool = Field(
        True,
        description="Use triaxial RV/RH inversion (Hagiwara 1997) for RSAND_TS when both vertical and horizontal resistivity curves are present",
    )
    rv_curve: Optional[str] = Field(
        None,
        description="Optional explicit vertical resistivity mnemonic (auto-detects RV, RV_1D, RV_2D, RV_INV, RT_V, RTV, RV90, RV60)",
    )
    rh_curve: Optional[str] = Field(
        None,
        description="Optional explicit horizontal resistivity mnemonic (auto-detects RH, RH_1D, RH_2D, RH_INV, RT_H, RTH, RH90, RH60)",
    )
    auto_pick_zonal: bool = Field(
        False,
        description="Auto-pick Thomas-Stieber and Hagiwara endpoints per zone with hierarchical well-level fallback",
    )


class WorkspaceResolutionEnhancementRequest(WorkspaceFilterBase, QcWeightedInputsMixin):
    """1D constrained deconvolution and inter-sensor resolution harmonization settings."""

    mode: Literal["enhance_all", "match_finest"] = Field(
        "enhance_all",
        description="'enhance_all' sharpens every curve onto the Nyquist floor; 'match_finest' matches the finest intrinsic tool resolution",
    )
    method: Literal["constrained_huber", "wiener"] = Field(
        "constrained_huber",
        description="'constrained_huber' (production, edge-preserving) or 'wiener' (fast preview)",
    )
    target_fwhm_m: Optional[float] = Field(
        None,
        gt=0,
        description="Explicit target vertical resolution (m); overrides mode",
    )
    curves: Optional[List[str]] = Field(
        None,
        description="Restrict processing to these mnemonics (default GR, NPHI, RHOB)",
    )
    nyquist_factor: float = Field(
        2.0,
        gt=0,
        description="Multiplier applied to the depth step for the target-resolution floor",
    )
    lambda_reg: Optional[float] = Field(
        None,
        ge=0,
        description="Explicit Huber regularization weight; auto-tuned per curve when omitted",
    )
    lambda_vol: float = Field(
        0.05, ge=0, description="Rolling bulk-volume conservation tether weight"
    )
    morozov_tau: float = Field(
        1.05, gt=0, description="Morozov discrepancy target multiplier"
    )
    huber_delta_mult: float = Field(
        2.0,
        gt=0,
        description="Huber threshold multiplier applied to the noise estimate",
    )
    volume_window_m: float = Field(
        3.0, gt=0, description="Rolling bulk-volume averaging window (m)"
    )
    noise_cap_mult: Optional[float] = Field(
        DEFAULT_NOISE_CAP_MULT,
        gt=0,
        description=(
            "Cap on the MAD noise estimate as a multiple of the tool noise floor; "
            "omit or null to disable the cap"
        ),
    )
    resample_nonuniform: bool = Field(
        True,
        description="Linearly resample onto a uniform grid when the depth step is not uniform",
    )
    check_alignment: bool = Field(
        True,
        description="Run the inter-log micro-depth alignment diagnostic on the outputs",
    )


class WorkspaceSourceRockRequest(WorkspaceFilterBase, QcWeightedInputsMixin):
    res_curve: Optional[str] = Field(
        None, description="Resistivity curve mnemonic (default 'RD')"
    )
    poro_curve: Optional[str] = Field(
        None, description="Porosity curve mnemonic (default 'DT', 'RHOB', or 'NPHI')"
    )
    porosity_type: str = Field(
        "sonic", description="Porosity log type: 'sonic', 'density', or 'neutron'"
    )
    r_baseline: float = Field(
        2.0, description="Baseline resistivity in lean shale (ohm.m)"
    )
    poro_baseline: float = Field(
        80.0,
        description="Baseline porosity log value in lean shale (us/ft, g/cc, or v/v)",
    )
    scaling_coeff: Optional[float] = Field(
        None, description="Custom scaling coefficient"
    )
    maturity_mode: str = Field("lom", description="Maturity input mode: 'lom' or 'ro'")
    lom: Optional[float] = Field(
        10.5, description="Level of Organic Metamorphism (typically 6 - 14)"
    )
    ro: Optional[float] = Field(None, description="Vitrinite reflectance (Ro %)")
    toc_baseline: float = Field(
        0.8, description="Background non-source TOC in lean shale (wt%)"
    )
    clamp_negative: bool = Field(
        True, description="Clamp TOC to toc_baseline when Delta Log R is negative"
    )
    use_enhanced_logs: bool = Field(
        False, description="Use resolution-enhanced logs if present"
    )
    auto_detect_baseline: bool = Field(
        False, description="Whether to auto-detect shale baseline values"
    )
    rho_kerogen: float = Field(
        1.20,
        gt=0.8,
        le=1.8,
        description="Kerogen grain density (g/cc) used to convert TOC (wt%) to bulk VKERO (v/v)",
    )
    k_oc: float = Field(
        0.80,
        gt=0.4,
        le=1.0,
        description="Organic carbon mass fraction of kerogen (k_oc, typically 0.75-0.85)",
    )
    source_rock_toc_cutoff: float = Field(
        2.0,
        ge=0.0,
        le=50.0,
        description="Minimum TOC (wt%) to flag SOURCE_ROCK_FLAG (Peters & Cassa 1994)",
    )
    source_rock_vsh_min: float = Field(
        0.40,
        ge=0.0,
        le=1.0,
        description="Minimum Vshale/Vclay gate for VKERO and SOURCE_ROCK_FLAG",
    )


class WorkspacePermeabilityRequest(WorkspaceFilterBase):
    lithology_model: Optional[str] = Field(None, description="Active lithology model")
    method: str = Field(
        "choo",
        description="Permeability model: 'choo', 'timur', 'tixier', 'coates', 'morris_biggs', or 'kozeny_carman'",
    )
    m: float = Field(
        2.0, description="Choo cementation exponent (used when auto_B is True)"
    )
    A: float = Field(1e6, description="Choo prefactor constant A")
    B: Optional[float] = Field(
        3.0,
        description="Choo porosity exponent B (ignored when auto_B is True or B is None)",
    )
    C: float = Field(
        1.78, description="Choo pore-geometry constant C (used when auto_B is True)"
    )
    auto_B: bool = Field(
        False,
        description="Compute Choo porosity exponent B = m * ((2 / C) + 1) + 2 from m and C",
    )
    use_continuous_m: bool = Field(
        False,
        description="When auto_B is True and M_CALC is available from Step 4 Saturation, use depth-varying M_CALC instead of constant m (falling back to m on null/invalid rows)",
    )
    choo_prefactor_source: Literal["A", "rg_constant", "rg_curve"] = Field(
        "A",
        description="Choo prefactor source: 'A' (constant A in mD), 'rg_constant' (A = 0.125 rg^2/10 from constant grain radius rg_um, Choo 2010 eq. 9), or 'rg_curve' (depth-varying A(z) from a grain-size curve)",
    )
    rg_um: float = Field(
        200.0,
        gt=0.0,
        le=10000.0,
        description="Dominant grain RADIUS rg (um) for 'rg_constant', and fallback for null rows in 'rg_curve' when rg_fallback='constant' (Choo 2010 field example: 200 um)",
    )
    rg_curve: Optional[str] = Field(
        None,
        description="Grain-size curve mnemonic for 'rg_curve' (e.g. RG, GRAIN_SIZE)",
    )
    rg_curve_unit: str = Field(
        "um",
        description="Declared unit of rg_curve ('um', 'nm', 'mm') used when the stored curve unit is missing; a stored unit takes precedence",
    )
    rg_curve_is_diameter: bool = Field(
        False,
        description="True when rg_curve holds grain DIAMETER (converted to radius = d/2 for Choo eq. 9)",
    )
    rg_fallback: Literal["constant", "null"] = Field(
        "constant",
        description="Null/invalid rg_curve rows: 'constant' (use rg_um) or 'null' (PERM left null)",
    )
    rg_values: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side rg_curve array fallback (same unit as rg_curve_unit)",
    )
    c_clay: float = Field(6.0, description="Choo clay log10 attenuation coefficient")
    c_silt: float = Field(3.0, description="Choo silt log10 attenuation coefficient")
    s: float = Field(0.01, description="Kozeny-Carman specific surface area factor")
    timur_a: float = Field(0.136, gt=0.0, description="Timur (1968) prefactor a")
    timur_b: float = Field(4.4, gt=0.0, description="Timur (1968) porosity exponent b")
    timur_c: float = Field(2.0, gt=0.0, description="Timur (1968) Swirr exponent c")
    coates_a: float = Field(1.0, gt=0.0, description="Coates (1974) constant a")
    coates_b: float = Field(2.0, gt=0.0, description="Coates inner porosity exponent b")
    coates_c: float = Field(2.0, gt=0.0, description="Coates outer exponent c")
    tixier_c: float = Field(250.0, gt=0.0, description="Tixier (1949) prefactor C")
    mb_fluid: Literal["oil", "gas", "auto", "custom"] = Field(
        "oil",
        description="Morris-Biggs fluid preset: 'oil' (C=250), 'gas' (C=79), 'auto' (from GAS_FLAG/FLUID_TYPE), or 'custom'",
    )
    mb_c: float = Field(
        250.0, gt=0.0, description="Morris-Biggs (1967) prefactor C (250 oil, 79 gas)"
    )
    mbm_c: float = Field(
        100.0,
        gt=0.0,
        description="Modified Morris-Biggs (1967) shaly-sand bound-water prefactor C",
    )
    swirr: float = Field(
        0.2,
        gt=0.0,
        lt=1.0,
        description="Constant or fallback irreducible water saturation (fraction v/v)",
    )
    swirr_mode: Literal["constant", "curve", "buckles"] = Field(
        "buckles",
        description="Swirr source: 'buckles' (BVW_irr / phi, default), 'curve' (SWIRR/SWI log), or 'constant'",
    )
    swirr_curve: Optional[str] = Field(
        None,
        description="Optional curve name when swirr_mode='curve' (auto-detects SWIRR/SWI/SW_IRR/SWIR if omitted)",
    )
    swirr_values: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side SWIRR array fallback"
    )
    swirr_fallback: Literal["constant", "null"] = Field(
        "constant",
        description="Handling of null/missing rows when swirr_mode='curve': 'constant' (fill with swirr) or 'null'",
    )
    swirr_basis: Literal["auto", "total", "effective"] = Field(
        "auto",
        description="Porosity basis of input SWIRR/BVW_irr ('auto' detects from provenance or assumes active porosity basis)",
    )
    enforce_swb_floor: bool = Field(
        True,
        description="Enforce physical clay-bound water floor Swirr_t >= SWB = 1 - PHIE/PHIT when evaluating in total-porosity basis",
    )
    save_swirr_curve: bool = Field(
        True,
        description="Emit/save SWIRR_BUCKLES curve when swirr_mode='buckles' (never overwrites measured/SCAL SWIRR)",
    )
    use_matrix_porosity: bool = Field(
        False,
        description="When lithology_model='carbonate' and PHI_VUG is available, evaluate empirical permeability on matrix porosity max(phi - PHI_VUG, 0)",
    )
    swirr_min: float = Field(
        0.02, gt=0.0, lt=0.5, description="Lower physical clamp for Swirr"
    )
    swirr_max: float = Field(
        0.99, gt=0.5, le=0.999, description="Upper physical clamp for Swirr"
    )
    bvw_irr: float = Field(
        0.04,
        gt=0.0,
        lt=0.5,
        description="Constant bulk volume irreducible water (v/v) for swirr_mode='buckles'",
    )
    perm_min: Optional[float] = Field(
        1e-4, description="Lower physical clamp for PERM (mD), None to disable"
    )
    perm_max: Optional[float] = Field(
        1e5, description="Upper physical clamp for PERM (mD), None to disable"
    )
    depths: Optional[List[float]] = Field(
        None, description="Optional client-side depth array fallback"
    )
    rt: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side RT (resistivity) array fallback"
    )
    phit: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIT array fallback"
    )
    phie: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIE array fallback"
    )
    m_calc: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional client-side continuous cementation exponent M_CALC array fallback",
    )
    sat_basis: Optional[Literal["effective", "total"]] = Field(
        None,
        description="Optional basis override ('total' PHIT or 'effective' PHIE); defaults to project SSOT basis.",
    )
    vclay: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VCLAY array fallback"
    )
    vshale: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side bulk VSHALE array fallback"
    )
    vsilt: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSILT array fallback"
    )
    use_thomas_stieber: bool = Field(
        False,
        description="Use Thomas-Stieber sand-lamina porosity (PHIT_SAND) and dispersed clay (VSH_DIS) weighted by (1 - VSH_LAM)",
    )
    phit_sand: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIT_SAND array fallback"
    )
    vsh_lam: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_LAM array fallback"
    )
    vsh_dis: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_DIS array fallback"
    )
    vsh_str: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_STR array fallback"
    )


class WorkspaceSaturationRequest(WorkspaceFilterBase, QcWeightedInputsMixin):
    lithology_model: Optional[str] = Field(None, description="Active lithology model")
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced GR_ENH/NPHI_ENH/RHOB_ENH curves when present",
    )
    method: Literal[
        "archie", "waxman_smits", "simandoux", "indonesian", "dual_water"
    ] = Field(
        "archie",
        description="Primary saturation curve to save: 'archie', 'waxman_smits', 'simandoux', 'indonesian', or 'dual_water'",
    )
    rw_mode: str = Field(
        "salinity_temp",
        description="Rw source mode: 'salinity_temp' (from salinity & geothermal gradient) or 'pickett' (constant Rw override)",
    )
    meas_system: str = Field("metric", description="'metric' or 'imperial'")
    water_salinity: float = Field(35000.0, description="Formation water salinity (ppm)")
    use_fluid_systems: bool = Field(
        True,
        description=(
            "Use project Fluids salinity / measured Rw_ref per pressure system (via formation tops); "
            "water_salinity is the fallback for untagged/blank intervals"
        ),
    )
    fluid_fallback_mode: Literal["default", "nearest_salinity"] = Field(
        "default",
        description=(
            "How untagged/blank intervals resolve salinity when use_fluid_systems=True: "
            "'default' (use water_salinity fallback) or 'nearest_salinity' (salinity-only ffill/bfill "
            "from the nearest tagged pressure system without propagating hydrocarbon PVT)"
        ),
    )
    use_fpt_temp: bool = Field(
        True,
        description=(
            "Calibrate formation temperature profile to FPT/MDT static temperature measurements when present"
        ),
    )
    temp_gradient: float = Field(
        30.0, description="Geothermal temperature gradient (Â°C/km or Â°F/kft)"
    )
    surface_temp: float = Field(25.0, description="Surface temperature (Â°C or Â°F)")
    m: float = Field(2.0, description="Archie/Waxman-Smits cementation exponent m")
    a: float = Field(1.0, description="Tortuosity factor a")
    n: float = Field(2.0, description="Saturation exponent n")
    m_slope: float = Field(
        0.0, description="Optional Waxman-Smits m* slope vs VCLAY/PHIT"
    )
    water_leg_slope: Optional[float] = Field(
        None, description="Optional linear slope a for continuous m = a*phi + b"
    )
    water_leg_intercept: Optional[float] = Field(
        None, description="Optional linear intercept b for continuous m = a*phi + b"
    )
    continuous_m_model: str = Field(
        "calibrated",
        description=(
            "Continuous m model: 'calibrated' (water-leg fit), "
            "'sethi' (1979 general sandstone), 'humble' (Winsauer/Humble a=1 eq.), "
            "'tixier' (consolidated sandstone a=1 eq.), 'unconsolidated' (loose high-phi sand), "
            "'byrnes_cluff' (2009 tight gas sand), 'borai' (1987 carbonate), "
            "'shell' / 'shell_lucia' (Shell tight carbonate), "
            "'nugent' (1984 vuggy carbonate from PHIS & PHIT), "
            "'lucia_vug' (1983/2007 separate-vug ratio from PHI_VUG/PHIT), "
            "'rasmus' (1983 fractured carbonate from PHIS & PHIT), or 'curve' (external M_LOG)"
        ),
    )
    apply_continuous_m: bool = Field(
        False,
        description="Apply continuous m(phi) = slope*phi + intercept across models",
    )
    use_zone_electrical: bool = Field(
        True,
        description=(
            "Use project-level Electrical Zone parameters (a, m_mode, m, n per stratigraphic zone); "
            "unset/untagged intervals fall back according to electrical_fallback_mode"
        ),
    )
    electrical_fallback_mode: Literal["auto", "constant", "correlation"] = Field(
        "auto",
        description=(
            "How unset/untagged zones resolve a, m, n when use_zone_electrical=True: "
            "'auto' (follows apply_continuous_m), 'constant' (scalar a, m, n), or "
            "'correlation' (continuous_m_model for m + scalar fallback n)"
        ),
    )
    m_curve: Optional[str] = Field(
        None,
        description="Optional external continuous m(z) curve mnemonic (e.g. M_LOG, M_DIEL, M_NMR) used when m_mode='curve'",
    )
    rw: Optional[float] = Field(None, description="Explicit Rw override (ohm.m)")
    b_intercept: Optional[float] = Field(
        None, description="Optional Waxman-Smits m* intercept override (defaults to m)"
    )
    qv_method: Literal["cec", "qvn", "crossplot", "dual_water"] = Field(
        "cec",
        description=(
            "Qv estimation method: 'cec' (from cec_clay & rho_dry_clay), 'qvn' (Juhasz normalized Qvn), "
            "'crossplot' (crossplot-calibrated effective CEC), or 'dual_water' (Clavier Qv = Swb / vQ)"
        ),
    )
    cec_clay: float = Field(0.1, description="Clay cation exchange capacity (meq/g)")
    rho_dry_clay: float = Field(2.71, description="Dry clay bulk density (g/cc)")
    rsh: float = Field(
        2.0,
        gt=0,
        description="Shale resistivity used by Simandoux, Indonesian, and Dual Water 'shale' mode (ohm.m)",
    )
    simandoux_variant: Literal["original", "bardon_pied", "modified"] = Field(
        "original",
        description=(
            "Simandoux form: 'original' (Simandoux 1963, shale term Vsh/Rsh independent of Sw), "
            "'bardon_pied' (Bardon & Pied 1969, shale term Vsh*Sw/Rsh), or 'modified' "
            "(clean-sand term divided by (1 - Vsh), shale term Vsh*Sw/Rsh)"
        ),
    )
    swb_mode: Literal["phie_phit", "vsh_phish", "constant"] = Field(
        "phie_phit",
        description=(
            "Bound-water saturation source for Dual Water: 'phie_phit' (depth-varying 1 - PHIE/PHIT), "
            "'vsh_phish' (depth-varying VCLAY_wet * PHIT_SH / PHIT), or 'constant' (scalar swb)"
        ),
    )
    swb: float = Field(
        0.2,
        ge=0,
        le=1,
        description="Constant bound-water saturation override for Dual Water when swb_mode='constant' (fraction)",
    )
    rwb_mode: Literal["shale", "shale_trend", "clavier_temp", "constant"] = Field(
        "shale",
        description=(
            "Bound-water resistivity source for Dual Water: 'shale' (PHIT_SH^m * Rsh / a), "
            "'shale_trend' (depth-varying PHIT_SH(z)^m * Rsh(z) / a paired on pure-shale beds), "
            "'clavier_temp' (Clavier temperature-shifted Rwb(T)), or 'constant' (scalar rwb)"
        ),
    )
    rwb: float = Field(
        0.1,
        gt=0,
        description="Constant bound-water resistivity override for Dual Water when rwb_mode='constant' (ohm.m)",
    )
    depths: Optional[List[float]] = Field(
        None, description="Optional client-side depth array fallback"
    )
    rt: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side RT (resistivity) array fallback"
    )
    phit: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIT array fallback"
    )
    phie: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIE array fallback"
    )
    vclay: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VCLAY array fallback"
    )
    vshale: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side bulk VSHALE array fallback"
    )
    sat_basis: Optional[Literal["effective", "total"]] = Field(
        None,
        description=(
            "Saturation basis for fluid-typing cutoffs and manual overrides: 'effective' (PHIE / SWE) "
            "or 'total' (PHIT / SWT). Defaults to the chosen model's native basis ('effective' for "
            "Simandoux/Indonesian, 'total' for Archie/Waxman-Smits/Dual Water). Both SWT and SWE are "
            "always saved via HCPV conservation so Reservoir Summary can apply cutoffs on either pair."
        ),
    )
    use_thomas_stieber: bool = Field(
        False,
        description="Use Thomas-Stieber thin-bed inputs (PHIT_SAND, VSH_DIS, RSAND_TS) for saturation evaluation",
    )
    phit_sand: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIT_SAND array fallback"
    )
    vsh_lam: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_LAM array fallback"
    )
    vsh_dis: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_DIS array fallback"
    )
    vsh_str: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_STR array fallback"
    )
    rsand_ts: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side RSAND_TS array fallback"
    )
    fluid_typing_method: Optional[str] = Field(
        "neutron_density",
        description="Log-based fluid typing method: 'neutron_density', 'rho_hc', 'sonic_vp_vs', 'mud_gas', 'oil_only', 'gas_only', or 'none'",
    )
    gas_crossover_cutoff: float = Field(
        0.04,
        description="Neutron-density crossover cutoff (Delta_Phi = Phi_D - Phi_N) for gas identification",
    )
    fluid_typing_rho_ma: Optional[float] = Field(
        None,
        ge=1.5,
        le=3.5,
        description="Matrix density (g/cc) for fluid typing (crossover and apparent HC density). Defaults to 2.65 when omitted.",
    )
    fluid_typing_rho_fl: Optional[float] = Field(
        None,
        ge=0.5,
        le=1.5,
        description="Fluid-point density (g/cc) for the neutron-density crossover. Defaults to 1.0 when omitted.",
    )
    rho_hc_cutoff: float = Field(
        0.40,
        description="Apparent hydrocarbon density cutoff (g/cc) below which fluid is gas",
    )
    vp_vs_cutoff: float = Field(
        1.60,
        description="Compressional to shear velocity ratio (Vp/Vs) cutoff below which fluid is gas",
    )
    mud_gas_min_total: float = Field(
        0.0,
        description="Minimum total mud-gas concentration (ppm) for Haworth gas composition classification",
    )
    mud_gas_source: str = Field(
        "auto",
        description="Mud-gas data source when fluid_typing_method='mud_gas': 'auto' (log curves with ancillary peak fallback), 'log', or 'ancillary'",
    )
    mud_gas_peak_window_m: float = Field(
        5.0,
        description="Half-window (m) around single-depth ancillary mud-gas peaks when projecting onto log depths",
    )
    sw_pay_cutoff: float = Field(
        0.65,
        description="Maximum water saturation for hydrocarbon pay (SWE when sat_basis='effective', SWT when 'total')",
    )
    phit_cutoff: float = Field(
        0.05,
        description="Minimum porosity for reservoir rock (PHIE when sat_basis='effective', PHIT when 'total')",
    )
    vsh_cutoff: float = Field(
        0.50, description="Maximum shale volume for reservoir rock"
    )
    enforce_fluid_segregation: bool = Field(
        True, description="Enforce physical gravity segregation (gas above oil)"
    )
    allow_unconfirmed: bool = Field(
        True,
        description="Cater for unconfirmed fluid types in ambiguous crossover/density/sonic intervals",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional interval manual overrides for FLUID_TYPE and SWT: [{'id': str, 'top': float, 'bottom': float, 'fluid_type': Optional[str], 'swt_mode': Optional[str], 'swt_value': Optional[float], 'comment': Optional[str]}]",
    )
    flush_exponent: float = Field(
        0.20,
        ge=0.05,
        le=0.50,
        description="Poupon exponent c in Sxo = Swe^c used for Tier 2 flushed-zone fallback when Rxo/Rmf is unavailable or in badhole.",
    )
    rxo_curve: Optional[str] = Field(
        None,
        description="Optional flushed-zone resistivity mnemonic (e.g. RXO, MSFL, RXOZ, RXO_EST). None/'AUTO' auto-selects; 'NONE' disables Tier 1.",
    )
    enforce_swb_floor: bool = Field(
        False,
        description=(
            "Enforce physical clay-bound water floor SWT >= SWB (1 - PHIE/PHIT) so hydrocarbons "
            "cannot displace immobile clay-bound water and HCPV is conserved across Total and Effective bases."
        ),
    )
    exclude_source_rock_pay: bool = Field(
        True,
        description=(
            "Exclude organic-rich source rock intervals (SOURCE_ROCK_FLAG=1 or high-TOC shale) "
            "from conventional reservoir/hydrocarbon fluid typing."
        ),
    )


class WorkspaceReservoirSummaryRequest(WorkspaceFilterBase):
    lithology_model: Optional[str] = Field(None, description="Active lithology model")
    sat_basis: Optional[Literal["effective", "total"]] = Field(
        None,
        description="Cut-off and averaging basis: 'total' (PHIT/SWT) or 'effective' (PHIE/SWE); defaults to project SSOT basis.",
    )
    cut_offs: Optional[Dict[str, float]] = Field(
        None,
        description="Cut-offs keyed VSHALE plus PHIT/SWT (total) or PHIE/SWE (effective), and optional PERM",
    )
    perm_source: Literal["auto", "perm_trans", "perm"] = Field(
        "auto",
        description="Permeability curve preference: 'auto' (PERM_TRANS then PERM), 'perm_trans', or 'perm' (bypass PERM_TRANS)",
    )
    include_upscaling: bool = Field(False)
    cell_size: float = Field(1.0)
    by_zone: bool = Field(True)
    perm_method: str = Field("geometric")
    omega: float = Field(0.33)
    include_uncertainty: bool = Field(False)
    n_samples: int = Field(100)
    saturation_method: Optional[str] = Field(
        None,
        description="Active saturation method ('waxman_smits', 'archie', etc.) for CPI uncertainty propagation",
    )
    param_bounds: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional LHS parameter uncertainty bounds for a, m, n, rw, rw_scale, rho_ma, rho_sh",
    )
    water_salinity: Optional[float] = Field(
        None,
        description="Formation water salinity [ppm NaCl] when Rw is derived from temperature & salinity",
    )
    save: bool = Field(False, description="Persist cutoffs into well config")


class WorkspaceMultiWellVolumetricsRequest(WorkspaceFilterBase):
    sat_basis: Optional[Literal["effective", "total"]] = Field(
        None,
        description="Cut-off and averaging basis: 'total' (PHIT/SWT) or 'effective' (PHIE/SWE); defaults to project SSOT basis.",
    )
    cut_offs: Optional[Dict[str, float]] = Field(
        None,
        description="Cut-offs keyed VSHALE plus PHIT/SWT (total) or PHIE/SWE (effective)",
    )
    mode: str = Field(
        "area",
        description="Volumetric calculation mode: 'area' (acres & ft) or 'grv' (10^6 m^3 & NTG)",
    )
    compute_oil: bool = Field(True, description="Compute STOIIP and recoverable oil")
    compute_gas: bool = Field(
        True, description="Compute GIIP, associated gas, and recoverable gas"
    )
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )
    zone_params: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Zone-specific volumetric and PVT bounds (area/grv, bo, bg, rs, rf_oil, rf_gas)",
    )
    n_samples: int = Field(
        5000,
        ge=100,
        le=50000,
        description="Number of Latin Hypercube Monte Carlo realizations",
    )
    seed: Optional[int] = Field(42, description="Random seed")
    contact_source: str = Field(
        "inherit",
        description="Fluid contact source: 'inherit' (from Step 5 SHF/FPT), 'custom' (user specified), or 'manual'",
    )
    reservoir_type: str = Field(
        "auto",
        description="Reservoir fluid type: 'auto' (determined from contacts), 'oil_only', 'gas_only', or 'oil_and_gas'",
    )
    owc: Optional[float] = Field(None, description="Oil-Water Contact (TVDSS, m)")
    goc: Optional[float] = Field(None, description="Gas-Oil Contact (TVDSS, m)")
    gwc: Optional[float] = Field(None, description="Gas-Water Contact (TVDSS, m)")
    contacts_by_zone: Dict[str, Dict[str, Optional[float]]] = Field(
        default_factory=dict,
        description="Per-zone fluid contact overrides {zone: {'owc': val, 'goc': val, 'gwc': val}}",
    )
    saturation_method: str = Field(
        "log_average",
        description="Water saturation calculation method: 'log_average' (lumped log distribution) or 'shf' (1D Hypsometric Saturation-Height Function)",
    )
    perm_source: Literal["auto", "perm_trans", "perm"] = Field(
        "auto",
        description="Permeability curve source: 'auto' (PERM_TRANS then PERM), 'perm_trans', or 'perm' (bypass PERM_TRANS)",
    )
    fwl_uncertainty: float = Field(
        5.0,
        description="Free Water Level 1-sigma uncertainty in meters for LHS sampling",
    )
    crest_depth: Optional[float] = Field(
        None,
        description="Optional structural crest depth (TVDSS, m). If None, inferred from minimum well top.",
    )
    hypsometry_model: str = Field(
        "structural_dome",
        description="Structural hypsometric model: 'structural_dome' (conical/dome area vs depth) or 'well_tracks' (multi-well depth track integration)",
    )
    shf_params: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional explicit SHF parameters override {a, b, swirr, ift, theta, gw, ghc, fwl}",
    )
    save_to_project: bool = Field(
        False, description="Whether to persist parameters into project ancillary"
    )


class WorkspaceCutoffsSensitivityRequest(WorkspaceFilterBase):
    sat_basis: Optional[Literal["effective", "total"]] = Field(
        None,
        description="Sweep basis: 'total' (PHIT/SWT) or 'effective' (PHIE/SWE); defaults to project SSOT basis.",
    )
    lithology_model: Optional[str] = Field(
        None,
        description="Active lithology model (e.g. 'ssc', 'carbonate', 'vsh_bulk') so calibration uses the exact same VCLAY/VSHALE curve as Reservoir Summary.",
    )
    percentile: float = Field(
        95.0,
        ge=50.0,
        le=99.9,
        description="Target recovery percentile of maximum hydrocarbon pore volume (HCPV) (default heuristic: 95%; not a PRMS mandate — calibrate to core/flow/test data)",
    )


class WorkspaceRockTypingRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )
    data_source: str = Field(
        "core",
        description="Input data source for rock typing & RT classifier target labels: 'core' (CPORE & CPERM) or 'log' (PHIE/PHIT & PERM)",
    )
    log_poro_curve: Optional[str] = Field(
        None,
        description="Preferred calculated log porosity curve ('PHIT' or 'PHIE'); defaults to project SSOT basis.",
    )
    exclude_badhole_core: bool = Field(
        True,
        description="Exclude core points located in BADHOLE-flagged intervals (core source only)",
    )
    exclude_poro_mismatch: bool = Field(
        False,
        description="Exclude core points where |CPORE - log porosity| exceeds poro_mismatch_threshold",
    )
    poro_mismatch_curve: Optional[str] = Field(
        None,
        description="Log porosity curve for mismatch QC ('PHIT' or 'PHIE'); defaults to project SSOT basis.",
    )
    poro_mismatch_threshold: float = Field(
        0.05, description="Max allowed |CPORE - log porosity| (v/v)"
    )
    method: str = Field(
        "fzi",
        description="Rock typing method: 'fzi' (Kozeny-Carman FZI), 'winland' (Winland R35), 'lucia' (Lucia RFN), or 'vshale' (Shale/Clay Volume Vshale)",
    )
    vsh_curve: str = Field(
        "auto",
        description="Preferred shale/clay volume curve for Vshale DRT and shading: 'auto', 'VSHALE', 'VCLAY', 'VSH_GR', or 'VSH_DN'",
    )
    propagate_vsh_cutoff_to_logs: bool = Field(
        False,
        description="When method=='vshale', optionally apply Vshale cutoffs directly across full well logs (ROCK_FLAG_CUTOFF) without requiring ML",
    )
    cutoffs: List[float] = Field(default_factory=lambda: [0.5, 1.0, 2.5])
    higher_is_better: Optional[bool] = Field(
        None,
        description="Whether higher value of indicator is better rock quality (DRT 1). Defaults to True for FZI/Winland and False for Lucia RFN.",
    )
    auto_find_cutoffs: bool = Field(False)
    cutoff_method: str = Field(
        "gmm",
        description="Automated cutoff detection method: 'gmm' (Gaussian Mixture Model with BIC/Silhouette), 'lorenz' (Cumulative Probability / Modified Lorenz inflection points), or 'kmeans'",
    )
    auto_k: bool = Field(
        True,
        description="Automatically determine optimal number of rock type groups (k) using Silhouette/BIC scoring or Lorenz inflection knee",
    )
    gmm_criterion: str = Field(
        "combined",
        description="Criterion for selecting optimal k in GMM: 'combined' (Silhouette + BIC), 'bic', or 'silhouette'",
    )
    max_clusters: int = Field(
        7,
        description="Maximum number of rock type groups (clusters) to evaluate when auto_k is True (2..max_clusters)",
    )
    use_interparticle_porosity: bool = Field(
        True,
        description="When computing Lucia RFN, use interparticle porosity phi_ip = phi_T - phi_sec (where phi_sec = max(0, phi_T - phi_sonic)) when sonic porosity is available",
    )
    lucia_vuggy_override: bool = Field(
        False,
        description="Override primary DRT rock typing with Lucia RFN in vuggy carbonate intervals where secondary porosity phi_sec = phi_T - phi_sonic >= phi_sec_cutoff",
    )
    phi_sec_cutoff: float = Field(
        0.02,
        description="Secondary/vuggy porosity threshold (phi_sec = phi_T - phi_sonic >= phi_sec_cutoff, v/v) to trigger Lucia RFN carbonate override",
    )
    lucia_cutoffs: List[float] = Field(
        default_factory=lambda: [1.5, 2.5, 3.5],
        description="Lucia RFN boundary cutoffs used when method=='lucia' or when lucia_vuggy_override is active",
    )
    dt_matrix: float = Field(
        47.6,
        description="Matrix sonic transit time (us/ft) for Wyllie sonic porosity when DT/DTC log is used (47.6 = Limestone, 43.5 = Dolomite, 55.5 = Sandstone)",
    )
    dt_fluid: float = Field(
        189.0,
        description="Fluid sonic transit time (us/ft) for Wyllie sonic porosity",
    )
    include_non_reservoir: bool = Field(
        False,
        description="Flag non-reservoir intervals as ROCK_FLAG = 0 using porosity, permeability, and shale/clay volume cutoffs",
    )
    non_res_phit_cutoff: float = Field(
        0.05,
        description="Minimum porosity (PHIT/CPORE, v/v) cutoff below which rock is flagged as Non-Reservoir (ROCK_FLAG = 0)",
    )
    non_res_vsh_cutoff: float = Field(
        0.50,
        description="Maximum shale/clay volume (VSHALE/VCLAY, v/v) cutoff above which rock is flagged as Non-Reservoir (ROCK_FLAG = 0)",
    )
    non_res_perm_cutoff: float = Field(
        0.01,
        description="Minimum permeability (PERM/CPERM, mD) cutoff below which rock is flagged as Non-Reservoir (ROCK_FLAG = 0)",
    )
    train_classifier: bool = Field(
        False,
        description="Train a supervised Rock Type classifier on selectable log features and evaluate via Contingency Table (Confusion Matrix)",
    )
    apply_classifier_propagation: bool = Field(
        False,
        description="Accept the validated classifier and propagate predicted ROCK_FLAG along the cutoff-binned rock types",
    )
    propagation_mode: str = Field(
        "fill_missing",
        description="Active ROCK_FLAG selection / propagation mode: 'cutoff_only' (pure cutoffs), 'fill_missing' (keep cutoff-binned DRTs and fill uncored/unbinned depths in focused interval with ML), or 'full_ml' (use ML predicted DRTs across focused interval)",
    )
    classifier_model: str = Field(
        "random_forest",
        description="Classification algorithm: 'random_forest', 'extra_trees', or 'gradient_boosting'",
    )
    selected_features: Optional[List[str]] = Field(
        None,
        description="Explicit list of log input features to use for ML classification: subset of ['GR', 'NPHI', 'RHOB', 'LOG_RT', 'PEF', 'VDL', 'PHIT', 'VSAND', 'VSHALE', 'VSILT', 'VCLAY']",
    )
    include_pef: bool = Field(
        True,
        description="Include Photoelectric Factor (PEF) log as an input feature if available",
    )
    include_vdl: bool = Field(
        True,
        description="Compute and include Velocity Deviation Log (VDL) as an input feature",
    )
    test_size: float = Field(
        0.25,
        description="Validation holdout split fraction (0.10..0.50) for Contingency Table evaluation",
    )
    zones: Optional[List[str]] = Field(
        None,
        description="Optional list of zone names to focus/filter ML propagation",
    )
    min_depth: Optional[float] = Field(
        None,
        description="Optional minimum depth for focused interval ML propagation",
    )
    max_depth: Optional[float] = Field(
        None,
        description="Optional maximum depth for focused interval ML propagation",
    )
    propagate_focused_only: bool = Field(
        True,
        description="Restrict ML propagation to focused/filtered intervals only (selected zones, depth filter, per-well focus depth, and evaluated porosity intervals)",
    )
    saved_model_key: Optional[str] = Field(
        None,
        description="Optional key of a previously saved Rock Type classifier model to run inference/propagation without retraining",
    )
    save_classifier_model: bool = Field(
        False,
        description="Save the trained Rock Type classifier model (with its performance metrics and CM) to disk",
    )
    classifier_model_key: Optional[str] = Field(
        None,
        description="Identifier key when saving the trained Rock Type classifier model",
    )
    classifier_model_name: Optional[str] = Field(
        None,
        description="Human-readable display name when saving the trained Rock Type classifier model",
    )
    no_of_cutoffs: int = Field(3)
    facies_rank_map: Optional[Dict[str, int]] = Field(
        None,
        description="Optional manual ordinal mapping {facies_string: rank} (1..N, lower is better reservoir quality)",
    )
    facies_auto_rank_by: str = Field(
        "fzi",
        description="Metric used to auto-rank unmapped geological facies strings (1 = best): 'fzi' or 'perm'",
    )
    save_core_facies_code: bool = Field(
        False,
        description="When save=True, also persist mapped ordinal CORE_FACIES_CODE (1..N, lower is better) curve to wells",
    )
    save: bool = Field(False)


class WorkspaceRtSaveModelRequest(BaseModel):
    model_key: str = Field(
        "rt_custom",
        description="Model identifier key in the saved Rock Type classifier registry",
    )
    model_name: Optional[str] = Field(
        None,
        description="Human-readable display name for the saved Rock Type classifier",
    )
    drt_method: Optional[str] = Field(None)
    cutoffs: Optional[List[float]] = Field(None)
    data_source: Optional[str] = Field(
        None,
        description="Whether target DRT labels were derived from 'core' (CPORE & CPERM) or 'log' (PHIT & PERM)",
    )


class WorkspacePermTransformRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )
    data_source: str = Field(
        "core",
        description="Input data source for fitting poro-perm curves: 'core' (CPORE & CPERM) or 'log' (PHIE/PHIT & PERM)",
    )
    log_poro_curve: Optional[str] = Field(
        None,
        description="Preferred calculated log porosity curve ('PHIT' or 'PHIE'); defaults to project SSOT basis.",
    )
    fit_scope: str = Field(
        "per_rt",
        description="Fit scope: 'per_rt' (separate regression per ROCK_FLAG >= 1) or 'global' (single shared curve across all reservoir samples)",
    )
    equation_type: str = Field(
        "power_law",
        description="Transform method: 'power_law' (K = a * Phi^b), 'semilog_exp' (K = a * 10^(b * Phi)), or 'cloud_transform' (geostatistical p-field Cloud Transform).",
    )
    cloud_estimator: str = Field(
        "power_law",
        description="Conditional CDF estimator for cloud_transform: 'power_law' (smooth power-law backbone + conditional residual cloud), 'kernel' (smooth monotonic locally weighted CCDF), or 'binned' (equal-frequency quantile bins).",
    )
    cloud_n_bins: int = Field(
        10,
        description="Target number of porosity bins when cloud_estimator=='binned' (2..25).",
    )
    cloud_bandwidth: Optional[float] = Field(
        None,
        description="Optional Gaussian kernel bandwidth in porosity fraction (v/v) when cloud_estimator=='kernel'. Auto-estimated if None.",
    )
    cloud_variogram_model: str = Field(
        "exponential",
        description="1D vertical variogram model for p-field simulation: 'exponential', 'spherical', or 'gaussian'.",
    )
    cloud_auto_variogram: bool = Field(
        True,
        description="Automatically fit vertical correlation range & nugget from normal-scored core/log residuals along depth.",
    )
    cloud_vertical_range: float = Field(
        3.0,
        description="Manual 1D vertical correlation range (in depth units) when cloud_auto_variogram is False (or fallback).",
    )
    cloud_nugget: float = Field(
        0.1,
        description="Manual nugget variance ratio in [0, 0.85] when cloud_auto_variogram is False (or fallback).",
    )
    cloud_n_realizations: int = Field(
        25,
        description="Number of stochastic p-field realizations to generate for P10/P50/P90 bounds (5..100).",
    )
    cloud_realization_index: int = Field(
        0,
        description="Selected realization index (0..n_realizations-1) to write as PERM_TRANS, or -1 to output the P50 median curve.",
    )
    cloud_seed: int = Field(
        42,
        description="Deterministic random seed for reproducible stochastic cloud realizations.",
    )
    cloud_condition_to_core: bool = Field(
        True,
        description="Condition simulated 1D p-fields to measured core CPERM via Simple Kriging so cored depths honor core measurements.",
    )
    cloud_variance_scale: float = Field(
        1.0,
        description="Support-volume variance scaling factor in [0.25, 1.25] (1.0 = plug-scale scatter, <1.0 = log/grid-cell variance reduction).",
    )
    cloud_co_variable: str = Field(
        "none",
        description="Optional auxiliary log to guide the p-field mean via collocated co-simulation: 'none', 'VSHALE', 'SWIRR', or 'DT'.",
    )
    extra_predictors: List[str] = Field(
        default_factory=list,
        description="Optional auxiliary log predictors for multivariate perm transform: any subset of ['VSHALE', 'SWIRR', 'DT']. Empty list runs univariate poro-perm fit.",
    )
    vsh_curve: str = Field(
        "auto",
        description="Preferred shale/clay volume curve when 'VSHALE' is an active predictor: 'auto', 'VSHALE', 'VCLAY', 'VSH_GR', or 'VSH_DN'.",
    )
    constrain_physical: bool = Field(
        True,
        description="Enforce physical sign bounds (b >= 0, c_VSHALE <= 0, c_SWIRR <= 0; DT unconstrained) during multivariate regression.",
    )
    method: str = Field(
        "fzi",
        description="Fallback rock typing method if ROCK_FLAG is not yet saved: 'fzi', 'winland', or 'lucia'",
    )
    cutoffs: List[float] = Field(default_factory=lambda: [0.5, 1.2, 2.5, 5.0])
    include_non_reservoir: bool = Field(
        False,
        description="Whether ROCK_FLAG = 0 (Non-Reservoir) is enabled for the lowest cutoff bin and non-reservoir gate",
    )
    non_res_phit_cutoff: float = Field(0.05)
    non_res_vsh_cutoff: float = Field(0.50)
    non_res_perm_cutoff: float = Field(0.01)
    rock_flag_source: Optional[str] = Field(
        None,
        description="Which ROCK_FLAG source to use: 'cutoff_only', 'fill_missing', or 'full_ml'",
    )
    zones: Optional[List[str]] = Field(
        None,
        description="Optional list of active zone names to restrict input datapoints",
    )
    min_depth: Optional[float] = Field(
        None,
        description="Optional minimum depth filter for input datapoints",
    )
    max_depth: Optional[float] = Field(
        None,
        description="Optional maximum depth filter for input datapoints",
    )
    fits: Optional[Dict[str, Dict[str, Any]]] = Field(
        None,
        description="Optional manual fits per ROCK_FLAG ({a, b, c?, extra_coeffs?}). If None, auto-fitted from well data.",
    )
    save: bool = Field(False)


class ShfZoneGroupSpec(BaseModel):
    name: str = Field(..., description="Hydraulic system / zone group display name")
    zones: List[str] = Field(
        default_factory=list,
        description="Member zone names sharing one FWL and fluid column",
    )
    fluid_system: Optional[str] = Field(
        None,
        description="Optional per-system fluid override: 'auto', 'oil', 'gas', or 'gas_oil_water'",
    )
    mdt_fwl: Optional[float] = Field(
        None,
        description="Optional per-system MDT/FPT FWL prior (m TVDSS)",
    )
    mdt_tolerance: Optional[float] = Field(
        None,
        description="Optional per-system MDT/FPT half-band tolerance (m, e.g. |P90-P10|/2)",
    )
    goc: Optional[float] = Field(
        None,
        description="Optional per-system Gas-Oil Contact depth (m TVDSS) for 3-phase systems",
    )
    fault_block: Optional[str] = Field(
        None,
        description="Optional fault block / compartment scope so identical zone names in different blocks do not collide",
    )
    pressure_system: Optional[str] = Field(
        None,
        description="Optional pressure system tag associated with this hydraulic group",
    )


class WorkspaceShfRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )
    model: str = Field(
        "leverett_j",
        description="SHF model: 'leverett_j', 'skelt_harrison', or 'cuddy'",
    )
    fit_scope: str = Field(
        "per_rt",
        description="SCAL curve fit scope: 'global' (aggregate all RTs into 1 shared curve) or 'per_rt'",
    )
    fitScope: Optional[str] = Field(None)
    j_sat_mode: str = Field(
        "swn",
        description="Saturation variable for Leverett-J curve fitting: 'swn' (normalized water saturation) or 'sw' (water saturation)",
    )
    j_non_crossing: bool = Field(
        False,
        description="Enforce non-crossing ordering of per-RT J curves during auto-fit. When False each RT is fitted independently.",
    )
    drt_method: str = Field(
        "fzi",
        description="Rock typing method for SCAL core plug and fallback log classification: 'fzi', 'winland', or 'lucia'",
    )
    rock_flag_source: Optional[str] = Field(
        None,
        description="Which ROCK_FLAG source to use: 'cutoff_only', 'fill_missing', or 'full_ml'",
    )
    unit: str = Field("metric", description="Depth unit: 'metric' or 'imperial'")
    cutoffs: List[float] = Field(default_factory=lambda: [0.1, 1.0, 3.0])
    fwl: float = Field(1000.0)
    fwl_by_zone: Optional[Dict[str, float]] = Field(
        None,
        description="Optional per-zone FWL mapping (zone -> FWL depth). Overrides global `fwl` per zone.",
    )
    zone_groups: Optional[List[ShfZoneGroupSpec]] = Field(
        None,
        description="Optional hydraulic zone groups sharing one FWL and fluid system",
    )
    fluid_system_by_zone: Optional[Dict[str, str]] = Field(
        None,
        description="Optional per-zone/system fluid regime overrides ('auto', 'oil', 'gas', 'gas_oil_water')",
    )
    goc: Optional[float] = Field(
        None,
        description="Optional global Gas-Oil Contact depth (m TVDSS) for 3-phase gas-oil-water systems",
    )
    goc_by_zone: Optional[Dict[str, float]] = Field(
        None,
        description="Optional per-zone/system Gas-Oil Contact depth mapping (m TVDSS)",
    )
    ift: float = Field(30.0)
    theta: float = Field(30.0)
    gw: float = Field(1.05)
    ghc: float = Field(0.8)
    fluid_system: str = Field(
        "auto",
        description="Fluid system: 'auto' (inherit from well curves), 'gas', or 'oil'",
    )
    ggas: float = Field(0.15, description="Gas density (g/cc) for gas intervals")
    ift_gas: float = Field(
        70.0, description="Interfacial tension for gas-water systems (dyn/cm)"
    )
    use_fluid_typing: bool = Field(
        True,
        description="Whether to inherit single-well FLUID_TYPE, GAS_FLAG, and RHO_HC for interval buoyancy",
    )
    leverett_a: Optional[float] = Field(
        None, description="Optional global override for 'a' parameter"
    )
    leverett_b: Optional[float] = Field(
        None, description="Optional global override for 'b' parameter"
    )
    fits: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="Optional SHF curve fits per ROCK_FLAG. If None, auto-fitted from core SCAL data.",
    )
    swirr_source: str = Field(
        "lab_min",
        description="Swirr normalization method for Swn: 'lab_min' (Lab Terminal Sw per-plug) or 'poro_perm' (Poro-Perm Correlation modeled)",
    )
    swirr_config: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional SwirrModelConfig dict used when swirr_source == 'poro_perm'",
    )
    fluid_lab_overrides: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="Optional per-fluid-system lab IFT/theta overrides (micp, air_brine, lab_oil_brine, reservoir)",
    )
    fluidLabOverrides: Optional[Dict[str, Dict[str, float]]] = Field(None)
    zones: Optional[List[str]] = Field(
        None,
        description="Optional subset of zones to filter SCAL core data",
    )
    fault_blocks: Optional[List[str]] = Field(
        None,
        description="Optional fault block / compartment filter",
    )
    pressure_systems: Optional[List[str]] = Field(
        None,
        description="Optional pressure system filter",
    )
    min_depth: Optional[float] = Field(
        None,
        description="Optional minimum depth filter for SCAL core data",
    )
    max_depth: Optional[float] = Field(
        None,
        description="Optional maximum depth filter for SCAL core data",
    )
    calibration_source: str = Field(
        "scal",
        description="SHF calibration source: 'scal' (laboratory core Pc/J), 'pseudo_j' (log-derived Pseudo-J), or 'choo' (Choo 2010 analytical dual-water SHF)",
    )
    choo_b0: float = Field(
        0.4,
        gt=0.0,
        le=1.0,
        description="Choo (2010) clean-rock desaturation exponent b0 (typical clastic range 0.3-0.5)",
    )
    choo_save_as_shf: bool = Field(
        False,
        description="When True in Choo mode, also save SW_CHOO values to the SHF curve (default saves SW_CHOO only)",
    )
    pseudo_j_form: str = Field(
        "leverett_pc",
        description="Pseudo-J formulation: 'leverett_pc' (0.2166 * Pc/(sigma*cos(theta)) * sqrt(k/phi)) or 'height' (h * sqrt(k/phi))",
    )
    pseudo_j_pair: Optional[str] = Field(
        None,
        description="Porosity-saturation curve pair for Pseudo-J: 'phit_swt' or 'phie_swe'; defaults to project SSOT basis.",
    )
    pseudo_j_vsh_max: float = Field(
        0.45,
        ge=0.0,
        le=1.0,
        description="Maximum VSHALE cutoff for Pseudo-J log regression samples",
    )
    pseudo_j_phi_min: float = Field(
        0.03,
        ge=0.0,
        le=0.5,
        description="Minimum porosity cutoff for Pseudo-J log regression samples",
    )
    pseudo_j_perm_min: float = Field(
        0.01,
        ge=0.0,
        description="Minimum PERM_TRANS cutoff (mD) for Pseudo-J log regression samples",
    )
    pseudo_j_sw_min: float = Field(
        0.03,
        ge=0.001,
        le=0.95,
        description="Minimum Sw cutoff for Pseudo-J log regression samples",
    )
    pseudo_j_sw_max: float = Field(
        0.92,
        ge=0.05,
        le=1.0,
        description="Maximum Sw cutoff for Pseudo-J log regression samples (strips water-leg Sw=1 pile-up)",
    )
    pseudo_j_h_min: float = Field(
        0.5,
        ge=0.0,
        description="Minimum height above FWL cutoff (depth units) for Pseudo-J log regression samples",
    )
    pseudo_j_use_binning: bool = Field(
        True,
        description="Use equal-count quantile binning in log(J_pseudo) space before fitting",
    )
    pseudo_j_n_bins: int = Field(
        25,
        ge=6,
        le=60,
        description="Number of log(J_pseudo) quantile bins when binning is enabled",
    )
    save: bool = Field(False)


class BatchEvaluationStages(BaseModel):
    """Selective execution toggles for the multi-well evaluation pipeline."""

    litho_poro: bool = True
    saturation: bool = True
    permeability: bool = True


class BatchEvaluationRequest(BaseModel):
    """Single-well model settings to preview for selected well/zone combinations.

    Well and zone lists must each contain 1-100 non-blank names. Optional correction,
    Thomas-Stieber, stage toggles, and per-zone overrides are applied independently
    per well and zone; parameter snapshots are persisted per zone only when applied.
    """

    well_names: List[str] = Field(min_length=1, max_length=100)
    zones: List[str] = Field(min_length=1, max_length=100)
    lithology: WorkspaceLithologyRequest
    porosity: WorkspacePorosityRequest
    permeability: WorkspacePermeabilityRequest
    saturation: WorkspaceSaturationRequest
    hc_correction: Optional[WorkspaceHCCorrectionRequest] = None
    den_correction: Optional[WorkspaceDenCorrectionRequest] = None
    thomas_stieber: Optional[WorkspaceThomasStieberRequest] = None
    stages: BatchEvaluationStages = Field(default_factory=BatchEvaluationStages)
    zone_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    template_name: Optional[str] = Field(default=None, max_length=120)
    parameter_snapshots: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    @field_validator("well_names", "zones")
    @classmethod
    def validate_names(cls, names: List[str]) -> List[str]:
        if any(not name.strip() for name in names):
            raise ValueError("Well and zone names must not be blank")
        return [name.strip() for name in names]


class BatchEvaluationApplyRequest(BaseModel):
    """Select previewed well/zone results and provide their input fingerprints."""

    preview_id: str
    fingerprints: Dict[str, Dict[str, str]]


class WorkspaceDstKhRequest(BaseModel):
    use_net: bool = Field(
        True, description="Sum log kh over net samples only (else gross interval)"
    )
    use_tvd: bool = Field(
        True,
        description="Integrate log kh along TVD when a survey/TVD curve is available (else MD)",
    )
    phie_min: Optional[float] = Field(
        0.05, description="Net cutoff: PHIE/PHIT >= value"
    )
    vsh_max: Optional[float] = Field(
        0.5, description="Net cutoff: VSHALE/VCLAY <= value"
    )
    sw_max: Optional[float] = Field(
        None, description="Optional net-pay cutoff: SWT/SWE <= value"
    )
    sat_basis: Optional[str] = Field(
        None,
        description="Optional porosity/saturation basis ('total' or 'effective'); defaults to project SSOT",
    )
    perforations: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional client-side perforation/test rows; defaults to the stored perforations",
    )
    perm_values: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional current in-memory PERM curve aligned to the well depth grid",
    )
    perm_depths: Optional[List[Optional[float]]] = Field(
        None,
        description="Depths aligned to perm_values, used to validate the current curve grid",
    )
    apply_names: Optional[List[str]] = Field(
        None,
        description="Test names whose kh multiplier is applied to PERM inside the test interval",
    )
    save: bool = Field(
        False, description="Persist the adjusted curve as PERM_DST (PERM is untouched)"
    )


class EnvMudIntervalModel(BaseModel):
    """One hole section of the mud program (depths in the log depth unit)."""

    top: float
    bottom: float
    bit_size_in: Optional[float] = None
    mud_type: Literal["WBM", "OBM", "SBM"] = "WBM"
    mud_weight_ppg: Optional[float] = None
    rm: Optional[float] = None
    rm_temp_c: Optional[float] = None
    rmf: Optional[float] = None
    rmf_temp_c: Optional[float] = None
    rmc: Optional[float] = None
    rmc_temp_c: Optional[float] = None
    salinity_ppm: Optional[float] = None
    filtrate_density: Optional[float] = None
    kcl_pct: Optional[float] = None
    barite: Optional[bool] = None


class EnvBhtRecordModel(BaseModel):
    depth_m: float
    temp_c: float


class WorkspaceEnvCorrectionRequest(WorkspaceFilterBase):
    """Environmental correction settings.

    ``None`` means "take it from the well header / config, otherwise use a
    documented default". Legacy scalar fields (``surface_temp`` degF,
    ``temp_grad`` degF/100 ft, ``mud_weight`` ppg) are still accepted.
    """

    bitsize_default: float = Field(8.5)
    mud_weight: Optional[float] = Field(None, description="Mud weight (ppg or g/cc)")
    surface_temp: Optional[float] = Field(
        None, description="Surface temperature (degF)"
    )
    temp_grad: Optional[float] = Field(
        None, description="Geothermal gradient (degF/100 ft)"
    )
    salinity_ppm: Optional[float] = Field(
        None, description="Borehole mud salinity (ppm NaCl)"
    )
    rho_mudcake: float = Field(1.5)
    tool_type: Literal["WL", "LWD"] = Field("WL")
    mud_type: Optional[Literal["WBM", "OBM", "SBM"]] = Field(None)
    res_tool: Optional[Literal["induction", "laterolog", "propagation"]] = Field(None)
    depth_unit: Optional[Literal["m", "ft"]] = Field(
        None, description="Log depth unit; defaults to the well depth unit"
    )
    water_depth: Optional[float] = Field(
        None,
        description="Water depth (in water_depth_unit or log depth unit); > 0 = offshore, 0 = onshore",
    )
    water_depth_unit: Optional[Literal["m", "ft"]] = Field(
        None,
        description="Unit for water_depth ('m' or 'ft'); defaults to log depth unit",
    )
    seabed_temp_c: Optional[float] = Field(None)
    temp_gradient_c_per_km: Optional[float] = Field(None)
    bht_records: Optional[List[EnvBhtRecordModel]] = Field(None)
    formation_salinity_ppm: Optional[float] = Field(None)
    use_fluid_systems: bool = Field(
        True,
        description=(
            "Use project Fluids salinity per pressure system for the neutron formation-salinity "
            "term and Rw; formation_salinity_ppm stays the fallback"
        ),
    )
    rm: Optional[float] = Field(None)
    rm_temp_c: Optional[float] = Field(None)
    rmf: Optional[float] = Field(None)
    rmf_temp_c: Optional[float] = Field(None)
    mud_program: Optional[List[EnvMudIntervalModel]] = Field(None)
    use_hole_sections: bool = Field(
        True,
        description="Use mud program intervals from Hole Sections table when available (False = manual scalar override)",
    )
    kcl_pct: Optional[float] = Field(
        None, ge=0.0, description="Manual KCl mud concentration (% by weight)"
    )
    barite: Optional[bool] = Field(
        None, description="Manual barite-weighted mud flag (invalidates PEF)"
    )
    drho_limit: float = Field(
        0.15, gt=0.0, description="DRHO threshold for density QC penalty (g/cc)"
    )
    standoff_in: float = Field(
        0.0, ge=0.0, description="Neutron tool standoff (inches)"
    )
    gr_ref_hole_in: Optional[float] = Field(
        None,
        gt=0.0,
        description="Optional GR calibration reference hole diameter (in); None uses bit size",
    )
    nphi_matrix_from: Optional[Literal["limestone", "sandstone", "dolomite"]] = Field(
        None, description="Source matrix scale of raw NPHI curve"
    )
    nphi_matrix_to: Optional[Literal["limestone", "sandstone", "dolomite"]] = Field(
        None, description="Target matrix scale of corrected NPHI curve"
    )
    skip_curves: Optional[List[str]] = Field(
        None,
        description="Curves to bypass borehole correction (e.g. already vendor-corrected ['GR', 'NPHI'])",
    )
    washout_thold: float = Field(2.0, gt=0)
    good_conf: float = Field(0.8, ge=0, le=1)
    unreliable_conf: float = Field(0.4, ge=0, le=1)
    use_imputed_logs: bool = Field(
        False,
        description="Prefer Step-2 imputed *_IMP curves when available",
    )


class WorkspaceDepthAlignmentRequest(WorkspaceFilterBase):
    """Inter-log raw curve depth alignment QC and bulk/dynamic/hybrid/tie-point shift conditioning."""

    reference_curve: str = Field(
        "GR", description="Reference curve mnemonic (e.g. 'GR', 'RHOB')"
    )
    target_curves: Optional[List[str]] = Field(None)
    max_shift: float = Field(3.0, gt=0, description="Maximum search lag")
    shift_unit: Literal["m", "ft"] = Field(
        "m",
        description="Unit of max_shift, window_size, manual_shifts, and manual_tie_points",
    )
    window_size: float = Field(40.0, gt=0, description="Sliding window height")
    window_step: float = Field(10.0, gt=0, description="Sliding window step")
    exclude_badhole: bool = Field(True)
    apply: bool = Field(False, description="Apply shifts to misaligned/selected curves")
    shift_mode: Literal["auto", "hybrid", "bulk", "dynamic", "tie_points"] = Field(
        "auto"
    )
    curves_to_shift: Optional[List[str]] = Field(None)
    manual_shifts: Optional[Dict[str, float]] = Field(None)
    per_curve_modes: Optional[
        Dict[str, Literal["auto", "hybrid", "bulk", "dynamic", "tie_points"]]
    ] = Field(None)
    manual_tie_points: Optional[Dict[str, List[Tuple[float, float]]]] = Field(
        None,
        description="Per-curve piecewise-linear (source_depth, reference_depth) tie-point knots",
    )
    linked_groups: Optional[Dict[str, str]] = Field(
        None,
        description="Optional {slave_curve: master_curve} toolstring links sharing one shift profile",
    )
    max_strain_pct: float = Field(
        8.0,
        gt=0,
        le=50.0,
        description="Maximum allowed dynamic stretch/squeeze strain (%)",
    )
    use_ori_source: bool = Field(
        True,
        description="Resample idempotently from <CURVE>_ORI when present to avoid double-interpolation",
    )


class WorkspaceStratNormalizationRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    key_well: Optional[str] = Field(None)
    logs: List[str] = Field(default_factory=lambda: ["GR", "NPHI"])
    method: str = Field("quantile")
    quantiles: Tuple[float, float] = Field((0.05, 0.95))
    by_zone: bool = Field(True)
    exclude_badhole: bool = Field(True)
    use_imputed_logs: bool = Field(
        False,
        description="Prefer Step-2 imputed *_IMP curves when available",
    )
    use_env_corrected: bool = Field(
        False,
        description="Normalize on borehole-corrected *_ENV_CORR curves when available",
    )
    save: bool = Field(False)


class WorkspaceMultiWellDistributionsRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    fault_blocks: Optional[List[str]] = Field(None)
    pressure_systems: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    active_curve: str = Field("GR")
    curves: List[str] = Field(
        default_factory=lambda: ["GR", "RT", "NPHI", "RHOB", "DTC", "CALI", "PEF"]
    )
    group_by: str = Field(
        "well",
        description="Grouping mode: 'well', 'zone', 'well_zone', 'fault_block', 'pressure_system', or 'block_system'",
    )
    exclude_badhole: bool = Field(False)
    max_points_per_well: int = Field(800, ge=100, le=5000)


class WorkspaceMultiWellCoreParityRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    fault_blocks: Optional[List[str]] = Field(None)
    pressure_systems: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    poro_curve: str = Field(
        "PHIT", description="Primary log porosity curve: 'PHIT' or 'PHIE'"
    )
    perm_curve: str = Field(
        "AUTO",
        description="Log permeability curve: 'AUTO', 'PERM_TRANS', 'PERM', or 'PERM_CLOUD_P50'",
    )
    exclude_badhole: bool = Field(True)
    exclude_coal: bool = Field(True)
    exclude_shoulder_beds: bool = Field(
        False,
        description="Exclude core plugs sitting on steep bed-boundary log gradients",
    )
    smooth_core_window_m: float = Field(
        0.0,
        ge=0.0,
        le=2.0,
        description="Optional Gaussian vertical-resolution smoothing window on core plugs (m); 0 = raw plugs",
    )
    run_lag_scan: bool = Field(True)
    max_shift_m: float = Field(5.0, ge=0.5, le=20.0)
    lag_step_m: float = Field(0.1, ge=0.05, le=0.5)
    bias_warn: float = Field(0.02, ge=0.005, le=0.1)
    rmse_warn: float = Field(0.025, ge=0.005, le=0.15)
    rmse_bad: float = Field(0.04, ge=0.01, le=0.25)
    ccc_warn: float = Field(0.65, ge=0.1, le=0.98)
    min_samples: int = Field(5, ge=2, le=50)


class WorkspaceWellCoreShiftItem(BaseModel):
    well_name: str
    delta_m: float = Field(..., ge=-25.0, le=25.0)
    zone: Optional[str] = Field(
        None,
        description="Optional zone name; if omitted, shifts all core plugs in the well",
    )


class WorkspaceBatchCoreShiftRequest(BaseModel):
    shifts: List[WorkspaceWellCoreShiftItem] = Field(..., min_length=1)
    poro_curve: str = Field("PHIT")
    incremental: bool = Field(
        True,
        description="True adds delta_m to current core depths; False applies delta_m relative to unshifted raw depths",
    )
    save: bool = Field(True)


class WorkspaceMultiWellBadholeRequest(WorkspaceBadholeRequest):
    well_names: Optional[List[str]] = Field(None)


class WorkspaceMultiWellEnvCorrectionRequest(WorkspaceEnvCorrectionRequest):
    well_names: Optional[List[str]] = Field(None)


class WorkspaceMultiWellConditioningRequest(BaseModel):
    action: str = Field(
        ...,
        description="Conditioning action: 'harmonize_aliases', 'outer_limits', or 'unit_scale'",
    )
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    fill: bool = Field(
        False,
        description="For 'outer_limits': True clamps to min/max, False replaces out-of-range with NaN",
    )
    curves: Optional[List[str]] = Field(
        None, description="Target curves for 'outer_limits'"
    )
    alias_map: Optional[Dict[str, List[str]]] = Field(
        None,
        description="Optional custom target -> [alias1, alias2] map for 'harmonize_aliases'",
    )
    source_curve: Optional[str] = Field(
        None, description="Explicit source curve for single-alias or unit_scale"
    )
    target_curve: Optional[str] = Field(
        None, description="Explicit target curve for single-alias or unit_scale"
    )
    scale: float = Field(1.0, description="Multiplier for 'unit_scale'")
    offset: float = Field(0.0, description="Additive offset for 'unit_scale'")
    overwrite_existing: bool = Field(
        False,
        description="For explicit 'harmonize_aliases' (source_curve -> target_curve): overwrite existing target curve while preserving <TARGET>_ORI backup",
    )
    save: bool = Field(False)


class WorkspaceImputationRequest(BaseModel):
    """Choose curve imputation, optional well/zone/depth filters, and preview/save mode.

    Supports both the petrophysical target/predictor workflow (``target_curves`` +
    ``predictor_curves``, non-destructive ``*_IMP`` + ``*_IMP_FLAG`` lineage,
    preview-before-save, gap-scope & max-gap guardrails, RT-in-HC guard, and
    contiguous-block holdout CV) and legacy ``curves`` callers for backward
    compatibility.
    """

    well_names: Optional[List[str]] = None
    zones: Optional[List[str]] = None
    min_depth: Optional[float] = None
    max_depth: Optional[float] = None
    curves: Optional[List[str]] = None
    target_curves: Optional[List[str]] = None
    predictor_curves: Optional[List[str]] = None
    method: Literal[
        "mean",
        "median",
        "most_frequent",
        "ffill",
        "bfill",
        "linear",
        "pchip",
        "knn",
        "iterative",
        "extra_trees",
    ] = "extra_trees"
    neighbors: int = Field(5, ge=1, le=100)
    replace_original: bool = Field(False)
    save: bool = Field(
        True,
        description="Persist imputed *_IMP and *_IMP_FLAG curves to DB (False = preview & QC only)",
    )
    overwrite_existing: bool = Field(
        False,
        description="Allow overwriting existing *_IMP curves on iterative re-runs",
    )
    return_preview_data: bool = Field(
        False,
        description="Return columnar preview curves (*_IMP, *_IMP_FLAG, *_IMP_SYN) for the first/active well",
    )
    gap_scope: Literal["all", "internal_only", "include_tails", "full_synthesis"] = (
        Field(
            "all",
            description="Restrict imputation to internal gaps only, include unlogged tails, or allow full-well synthesis from offset wells",
        )
    )
    max_gap_m: Optional[float] = Field(
        None,
        gt=0.0,
        description="Optional maximum physical gap length (meters) eligible to fill",
    )
    fit_scope: Literal["pooled", "whole_well", "by_zone", "per_well"] = Field(
        "pooled",
        description="Stratification scope for multivariate model fitting",
    )
    exclude_badhole_coal: bool = Field(
        True,
        description="Exclude BADHOLE and COAL_FLAG rows when fitting multivariate imputers",
    )
    exclude_rt_in_hc: Literal["auto", "true", "false"] = Field(
        "auto",
        description="Exclude RT from predictors of non-RT targets in hydrocarbon-bearing intervals",
    )
    include_depth_trend: bool = Field(
        False,
        description="Include TVDSS/DEPTH as a compaction-trend predictor when span >= 50 m",
    )
    log_transform_resistivity: bool = Field(
        True,
        description="Apply log10 scaling to resistivity curves during multivariate imputation",
    )
    tie_boundaries: bool = Field(
        True,
        description="Smoothly anchor multivariate imputed segments to clean shoulders via inside-interval residual tie-in",
    )
    taper_depth_ft: float = Field(
        3.0,
        ge=0.5,
        le=15.0,
        description="Inside-interval cosine residual taper length (ft) when tie_boundaries is True",
    )


class WorkspaceMissingMatrixRequest(BaseModel):
    """Select one well and optional zone/depth filters for its missing-data matrix."""

    well_name: str
    zones: Optional[List[str]] = None
    min_depth: Optional[float] = None
    max_depth: Optional[float] = None
    depth_order: Literal["descending", "ascending"] = Field(
        "descending",
        description="'ascending' puts shallower depths at top (standard petrophysical well-log view); 'descending' is legacy order",
    )
    raw_only: bool = Field(
        False,
        description="When True, restrict matrix columns to raw petrophysical input curves",
    )


class WorkspaceMissingSummaryRequest(BaseModel):
    """Request gap inventory for eligible raw petrophysical imputation curves."""

    well_names: Optional[List[str]] = None
    zones: Optional[List[str]] = None
    min_depth: Optional[float] = None
    max_depth: Optional[float] = None
    gap_scope: Literal["internal_only", "include_tails", "full_synthesis"] = (
        "internal_only"
    )
    max_gap_m: Optional[float] = None


class WorkspaceStickPlotRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    fault_blocks: Optional[List[str]] = Field(None)
    pressure_systems: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    min_tvd: Optional[float] = Field(
        None, description="Optional global TVDSS window lower bound for Tier-2 HD slice"
    )
    max_tvd: Optional[float] = Field(
        None, description="Optional global TVDSS window upper bound for Tier-2 HD slice"
    )
    per_well_windows: Optional[Dict[str, List[float]]] = Field(
        None,
        description="Optional per-well [min, max] depth windows (works in structural, flattened-top, flattened-fwl, and MD modes)",
    )
    window_axis: str = Field(
        "tvd",
        description="Axis for per_well_windows ('tvd' or 'md')",
    )
    max_points_per_well: int = Field(1200, ge=100, le=10000)
    preset: str = Field(
        "fluid",
        description="Track preset: 'geological' | 'qaqc' | 'reservoir' | 'fluid' | 'composite'",
    )
    curves: Optional[List[str]] = Field(
        None,
        description="Optional explicit curve keys to include (overrides preset curve set)",
    )
    qaqc_curve: Optional[str] = Field(
        None,
        description="Active curve mnemonic for QAQC comparison (e.g. GR, RHOB, NPHI, RT, DTC)",
    )
    qaqc_lens: Optional[str] = Field(
        None,
        description="QAQC conditioning lens: 'norm' | 'env_corr' | 'env_delta' | 'bh_recon' | 'imputation' | 'badhole_causes' | 'net_stack'",
    )
    use_imputed_logs: bool = Field(
        False,
        description="Whether *_IMP is active when qaqc_lens == 'net_stack'",
    )
    use_env_corrected: bool = Field(
        False,
        description="Whether *_ENV_CORR is active when qaqc_lens == 'net_stack'",
    )
    use_bh_recon: bool = Field(
        False,
        description="Whether BH Recon curves are active when qaqc_lens == 'net_stack'",
    )
    use_normalized_logs: bool = Field(
        False,
        description="Whether *_NORM is active when qaqc_lens == 'net_stack'",
    )
    basis: Optional[str] = Field(
        None,
        description="SSOT porosity-saturation basis ('total' | 'effective'); defaults to project basis",
    )
    include_md_only: bool = Field(
        False,
        description="Include wells without TVDSS/surveys (has_tvd=False, tvd=None) for MD/Top-flattened views without equating MD==TVDSS",
    )
    include_markers: bool = Field(
        True,
        description="Include preset-relevant ancillary markers (core_samples, pressure_tests)",
    )


class WorkspaceOptimizeFwlRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    fault_blocks: Optional[List[str]] = Field(None)
    pressure_systems: Optional[List[str]] = Field(None)
    model: str = Field("leverett_j")
    shm_params: Optional[Dict[str, Any]] = Field(None)
    ift: float = Field(30.0)
    theta: float = Field(30.0)
    gw: float = Field(1.05)
    ghc: float = Field(0.80)
    fluid_system: str = Field(
        "auto",
        description="Fluid system: 'auto' (inherit from well curves), 'gas', or 'oil'",
    )
    ggas: float = Field(0.15, description="Gas density (g/cc) for gas intervals")
    ift_gas: float = Field(
        70.0, description="Interfacial tension for gas-water systems (dyn/cm)"
    )
    use_fluid_typing: bool = Field(
        True,
        description="Whether to inherit single-well FLUID_TYPE, GAS_FLAG, and RHO_HC for interval buoyancy",
    )
    loss: str = Field("bvw")
    pore_volume_weighted: bool = Field(False)
    equal_well_weights: bool = Field(False)
    mdt_fwl: Optional[float] = Field(None)
    mdt_tolerance: Optional[float] = Field(None)
    mdt_penalty_weight: float = Field(0.0)
    mdt_weight: Optional[float] = Field(None)
    solve_per_well: bool = Field(True)
    solve_per_zone: bool = Field(True)
    zone_groups: Optional[List[ShfZoneGroupSpec]] = Field(
        None,
        description="Optional hydraulic zone groups sharing one FWL and fluid column",
    )
    fluid_system_by_zone: Optional[Dict[str, str]] = Field(
        None,
        description="Optional per-zone/system fluid regime overrides ('auto', 'oil', 'gas', 'gas_oil_water')",
    )
    goc: Optional[float] = Field(
        None,
        description="Optional global Gas-Oil Contact depth (m TVDSS) for 3-phase systems",
    )
    goc_by_zone: Optional[Dict[str, float]] = Field(
        None,
        description="Optional per-zone/system Gas-Oil Contact depth mapping (m TVDSS)",
    )
    mdt_priors_by_zone: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="Optional per-zone/system MDT/FPT priors mapping to {'fwl': p50_m, 'tolerance': half_band_m}",
    )
    pay_weighted: bool = Field(True)
    optimize_shm_params: bool = Field(False)
    pseudo_j_pair: Optional[str] = Field(
        None,
        description="Optional porosity-saturation pair ('phie_swe' or 'phit_swt') to align FWL optimization with Pseudo-J",
    )
    choo_b0: Optional[float] = Field(
        None,
        gt=0.0,
        le=1.0,
        description="Choo (2010) clean-rock desaturation exponent b0 when model == 'choo'",
    )
    unit: str = Field("metric")
    save: bool = Field(False)


class WorkspaceQaqcResetRequest(BaseModel):
    action: Literal["restore_ori", "clear_curves"] = Field(
        ...,
        description="'restore_ori' restores edited curves from *_ORI backups; 'clear_curves' drops calculated/conditioned curves",
    )
    well_names: Optional[List[str]] = Field(
        None, description="Target well names (None = all project wells)"
    )
    curves: Optional[List[str]] = Field(
        None,
        description="Base curve names to restore (for restore_ori) or explicit curve mnemonics to drop (for clear_curves)",
    )
    suffixes: Optional[List[str]] = Field(
        None,
        description="Curve suffixes to match for clear_curves (e.g. ['_NORM'], ['_IMP'], ['_ENV_CORR'])",
    )
    groups: Optional[List[str]] = Field(
        None,
        description="Calculated curve groups to clear (e.g. ['qaqc', 'perm'])",
    )
    drop_ori: bool = Field(
        True,
        description="Drop *_ORI backup columns after restoring base curves so curves return to clean Raw state",
    )
    save: bool = Field(True, description="Persist reset to database")


class WorkspaceExtractContactsRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None, description="Subset of wells to extract contacts for"
    )
    zones: Optional[List[str]] = Field(None, description="Subset of zones")
    save: bool = Field(
        True,
        description="Save extracted contacts into each well's ancillary data table",
    )
    replace: bool = Field(
        False, description="Replace existing contacts for target wells"
    )
    clean_slate: bool = Field(
        True,
        description="Clean slate: delete existing contacts for the zones under purview before inserting new ones",
    )
    sw_pay_cutoff: float = Field(0.65, description="Max Sw for hydrocarbon pay")
    sw_water_cutoff: float = Field(0.90, description="Min Sw for 100% water leg")
    phit_cutoff: float = Field(0.05, description="Min porosity for reservoir rock")
    vsh_cutoff: float = Field(0.50, description="Max Vshale for reservoir rock")
    min_sand_thickness: float = Field(
        1.0,
        description="Min cumulative sand thickness (m) to consider a zone reservoir-bearing",
    )
    require_pay: bool = Field(
        True,
        description="Only extract contacts for zones containing confirmed hydrocarbon pay",
    )
    fluid_system: Optional[str] = Field(
        "auto", description="Fluid system: 'auto', 'gas_water', or 'oil_water'"
    )
    fwl: Optional[float] = Field(None, description="Global Free Water Level TVDSS")
    fwl_by_zone: Optional[Dict[str, float]] = Field(
        None, description="Per-zone Free Water Level mapping"
    )
    zone_groups: Optional[List[ShfZoneGroupSpec]] = Field(
        None,
        description="Optional hydraulic zone groups so contacts are extracted & saved per communicating system",
    )
    fluid_system_by_zone: Optional[Dict[str, str]] = Field(
        None,
        description="Optional per-zone/system fluid regime overrides ('auto', 'oil', 'gas', 'gas_oil_water')",
    )
    goc: Optional[float] = Field(
        None, description="Optional global Gas-Oil Contact TVDSS (m)"
    )
    goc_by_zone: Optional[Dict[str, float]] = Field(
        None, description="Optional per-zone/system Gas-Oil Contact mapping (m TVDSS)"
    )
    preserve_non_shf_contacts: bool = Field(
        True,
        description="When clean_slate is enabled, preserve FPT/MDT/Pressure/Manual contacts instead of deleting them",
    )
    selected_systems: Optional[List[str]] = Field(
        None,
        description="Optional subset of extracted system/zone names to commit",
    )


class WorkspaceMlInferenceRequest(WorkspaceFilterBase, QcWeightedInputsMixin):
    model_config_key: str = Field(
        "clastic",
        alias="model_config",
        description="Pre-trained model suite key from the loaded `.joblib` bundle (e.g. 'clastic', 'carbonate')",
    )
    alpha: float = Field(
        0.20,
        description="Conformal significance level (0.20 -> P10 to P90 interval)",
    )


class WorkspaceMlTrainRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None,
        description="Selected well names to include in training (None = all project wells)",
    )
    zones: Optional[List[str]] = Field(
        None, description="Optional list of ZONES to include"
    )
    architecture: str = Field(
        "clastic",
        description="Restricted target preset architecture: 'clastic' or 'carbonate'",
    )
    suite_key: str = Field(
        "clastic",
        description="Model suite identifier in the global `.joblib` bundle (e.g., 'clastic', 'carbonate', 'volve_v2')",
    )
    suite_label: Optional[str] = Field(
        None, description="Human-readable display name for the model suite"
    )
    exclude_coal: bool = Field(
        True, description="Exclude intervals flagged as coal (COAL_FLAG=1 or VCOAL>0.5)"
    )
    exclude_tight: bool = Field(
        False, description="Exclude intervals flagged as tight rock (TIGHT_FLAG=1)"
    )
    exclude_bad_hole: bool = Field(
        True, description="Exclude intervals flagged as bad hole (BAD_HOLE=1)"
    )
    rock_flags: Optional[List[int]] = Field(
        None, description="Optional list of discrete ROCK_FLAG values to keep"
    )
    test_size: float = Field(
        0.20, ge=0.10, le=0.45, description="Validation holdout fraction"
    )
    alpha: float = Field(
        0.20,
        ge=0.05,
        le=0.45,
        description="Conformal significance level (0.20 -> P10 to P90)",
    )
    n_estimators: int = Field(
        50, ge=10, le=300, description="Number of Random Forest trees"
    )
    max_depth: int = Field(10, ge=3, le=30, description="Max tree depth")
    save: bool = Field(
        False,
        description="Save the trained model suite to the global `.joblib` bundle for use across all projects",
    )


class WorkspaceMlSaveRequest(BaseModel):
    suite_key: str = Field(
        "clastic",
        description="Model suite identifier in the global `.joblib` bundle (e.g., 'clastic', 'carbonate', 'volve_v2')",
    )
    suite_label: Optional[str] = Field(
        None, description="Human-readable display name for the model suite"
    )


class WorkspaceWellConfigRequest(BaseModel):
    focus_min_depth: Optional[float] = Field(
        None, description="Persistent working top depth for this well"
    )
    focus_max_depth: Optional[float] = Field(
        None, description="Persistent working bottom depth for this well"
    )
    clear_focus_depth: bool = Field(
        False, description="Clear persistent working depth range back to full well"
    )
    header: Optional[Dict[str, Any]] = Field(
        None, description="Well header metadata updates"
    )
    extra: Optional[Dict[str, Any]] = Field(
        None, description="Additional per-well configuration parameters"
    )


class WorkspaceModuleParamsEntry(BaseModel):
    module: str = Field(
        ..., description="Single-well workflow module key (e.g. 'litho-poro')"
    )
    key: str = Field(
        ...,
        description="Selection key: 'zone:<Z1+Z2>', 'depth:<min>-<max>' or 'well'",
    )
    selection: Dict[str, Any] = Field(
        default_factory=dict,
        description="Active selection at compute time (zones, min_depth, max_depth)",
    )
    label: Optional[str] = Field(None, description="Human-readable selection label")
    params: Dict[str, Any] = Field(
        default_factory=dict, description="Full module parameter snapshot"
    )


class WorkspaceModuleParamsRequest(BaseModel):
    entries: List[WorkspaceModuleParamsEntry] = Field(default_factory=list)


class WorkspaceCurveEditRequest(WorkspaceFilterBase):
    action: str = Field(
        "transform",
        description="Action: 'transform', 'duplicate', 'rename', 'delete', 'splice', or 'save_values'",
    )
    curve: str = Field(..., description="Source curve mnemonic")
    target_curve: Optional[str] = Field(
        None,
        description="Target curve mnemonic (defaults to source curve for in-place transform)",
    )
    source_curves: Optional[List[str]] = Field(
        None,
        description="Ordered list of curve mnemonics to splice when action='splice'",
    )
    overlap_mode: Optional[str] = Field(
        "blend",
        description="Overlap resolution mode for 'splice': 'blend', 'splice_depth', 'keep_first', 'keep_last', or 'mean'",
    )
    splice_depth: Optional[float] = Field(
        None,
        description="Explicit splice tie-in depth (m) when overlap_mode='splice_depth'",
    )
    auto_level_overlap: bool = Field(
        False,
        description="Automatically shift secondary run to match primary run mean in overlap interval",
    )
    interpolate_gaps: bool = Field(
        False,
        description="Linearly interpolate small gaps between spliced runs",
    )
    max_gap_m: float = Field(
        2.0,
        description="Maximum gap width (m) to linearly interpolate when interpolate_gaps=True",
    )
    operation: Optional[str] = Field(
        None,
        description="Transform operation: 'shift', 'scale', 'linear', 'clip', 'null_outside', 'depth_shift', 'smooth'",
    )
    value: float = Field(
        0.0, description="Shift offset, scale factor, or depth shift (m)"
    )
    scale: float = Field(
        1.0, description="Multiplier for 'linear' (Y = scale * X + offset)"
    )
    offset: float = Field(
        0.0, description="Offset for 'linear' (Y = scale * X + offset)"
    )
    min_val: Optional[float] = Field(
        None, description="Minimum bound for 'clip' or 'null_outside'"
    )
    max_val: Optional[float] = Field(
        None, description="Maximum bound for 'clip' or 'null_outside'"
    )
    window: int = Field(
        5, description="Window size (samples) for 'smooth' median/moving average"
    )
    depths: Optional[List[float]] = Field(
        None, description="Optional explicit depth array when action='save_values'"
    )
    values: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional explicit curve values array when action='save_values'",
    )
    ori_curve: Optional[str] = Field(
        None, description="Optional backup original curve mnemonic (e.g. GR_ORI)"
    )
    ori_values: Optional[List[Optional[float]]] = Field(
        None, description="Optional backup original curve values array"
    )
    preserve_ori: bool = Field(
        False,
        description="When overwriting an existing target curve via duplicate or rename, preserve the overwritten curve as <TARGET>_ORI if not already backed up",
    )
    provenance_origin: Optional[str] = Field(
        None,
        description="Optional provenance origin override when action='save_values' (e.g. 'transform', 'splice', 'manual_override')",
    )
    operation_summary: Optional[str] = Field(
        None,
        description="Optional human-readable operation summary recorded in curve provenance",
    )


class WorkspaceSaveComputedRequest(BaseModel):
    """Persist already-computed in-memory curves for a single-well module without re-running calculations."""

    module: Optional[str] = Field(
        default=None,
        description="Module identifier (e.g. litho-poro, perm, saturation, ressum, qaqc-edit, qaqc-env)",
    )
    depths: List[Optional[float]] = Field(
        default_factory=list,
        description="Depth array aligned with the provided curves",
    )
    curves: Dict[str, List[Any]] = Field(
        default_factory=dict,
        description="Map of curve mnemonic -> values array aligned with depths",
    )
    curve_provenance: Optional[Dict[str, Dict[str, Any]]] = Field(
        default=None,
        description="Optional per-curve provenance metadata updates to persist alongside saved curves",
    )


class WorkspaceSaveMultiWellComputedRequest(BaseModel):
    """Persist already-computed in-memory curves across multiple wells without re-running calculations."""

    module: Optional[str] = Field(
        default=None,
        description="Multi-well module identifier (e.g. rock-typing, perm-transform, shf)",
    )
    well_names: List[str] = Field(
        default_factory=list,
        description="Well names array aligned with depths and curves",
    )
    depths: List[Optional[float]] = Field(
        default_factory=list,
        description="Depth array aligned with well_names and curves",
    )
    curves: Dict[str, List[Any]] = Field(
        default_factory=dict,
        description="Map of curve mnemonic -> values array aligned with well_names and depths",
    )


class WorkspaceClearCalculatedRequest(BaseModel):
    """Clear calculated/evaluated curves for a well either top-to-bottom or by formation/depth interval."""

    scope: str = Field(
        default="full",
        description="Clear scope: 'full' (top to bottom across entire well), 'formation' (selected zones), or 'filtered' (zones and/or depth interval)",
    )
    groups: Optional[List[str]] = Field(
        default=None,
        description="Optional subset of calculated curve groups to clear: 'qaqc', 'litho_poro', 'perm', 'saturation', 'ressum'. Defaults to all groups.",
    )
    curves: Optional[List[str]] = Field(
        default=None,
        description="Optional explicit list of curve mnemonics to clear. Overrides `groups` if provided.",
    )
    zones: Optional[List[str]] = Field(
        default=None,
        description="Formation/zone names to clear when scope is 'formation' or 'filtered'.",
    )
    min_depth: Optional[float] = Field(
        default=None,
        description="Minimum depth (m) to clear when clearing a depth interval.",
    )
    max_depth: Optional[float] = Field(
        default=None,
        description="Maximum depth (m) to clear when clearing a depth interval.",
    )
    depths: Optional[List[float]] = Field(
        default=None,
        description="Optional explicit depth values to clear (nullify) for partial-well clear.",
    )
    save: bool = Field(
        default=True,
        description="Persist the cleared state to the database (and in-memory cache).",
    )


class WorkspaceSwirrFitRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    extraction_mode: Optional[str] = Field(None)
    extractionMode: Optional[str] = Field(None)
    pc_domain: Optional[str] = Field("lab")
    pcDomain: Optional[str] = Field(None)
    reference_pc_psi: Optional[float] = Field(None)
    referencePcPsi: Optional[float] = Field(None)
    equation_type: Optional[str] = Field(None)
    equationType: Optional[str] = Field(None)
    fit_scope: Optional[str] = Field(None)
    fitScope: Optional[str] = Field(None)
    swirr_min: Optional[float] = Field(None)
    swirrMin: Optional[float] = Field(None)
    swirr_max: Optional[float] = Field(None)
    swirrMax: Optional[float] = Field(None)
    excluded_plug_ids: Optional[List[str]] = Field(None)
    excludedPlugIds: Optional[List[str]] = Field(None)
    plug_rt_overrides: Optional[Dict[str, int]] = Field(None)
    plugRtOverrides: Optional[Dict[str, int]] = Field(None)
    plug_fluid_overrides: Optional[Dict[str, str]] = Field(None)
    plugFluidOverrides: Optional[Dict[str, str]] = Field(None)
    fluid_lab_overrides: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="Per-system IFT/theta lab overrides. Keys: micp, air_brine, lab_oil_brine, reservoir. "
        "Each value is a dict with optional ift_lab and theta_lab keys.",
    )
    fluidLabOverrides: Optional[Dict[str, Dict[str, float]]] = Field(None)
    methods: Optional[List[str]] = Field(
        None,
        description="Restrict plugs to these test methods: micp, porous_plate, centrifuge, other. Empty = all.",
    )
    cycles: Optional[List[str]] = Field(
        None,
        description="Restrict Pc points to these cycles: drainage, imbibition. Empty = all.",
    )
    rules: Optional[Dict[str, Dict[str, Any]]] = Field(None)
    auto_fit: bool = Field(True)
    drt_method: str = Field("fzi")
    cutoffs: List[float] = Field(default_factory=lambda: [0.5, 1.2, 2.5, 5.0])
    ift: float = Field(30.0)
    theta: float = Field(30.0)


class WorkspaceSwirrApplyRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    config: Dict[str, Any] = Field(default_factory=dict)
    phie_col: Optional[str] = Field(None)
    perm_col: str = Field("PERM_TRANS")
    rt_col: str = Field("ROCK_FLAG")
    drt_method: str = Field("fzi")
    cutoffs: List[float] = Field(default_factory=lambda: [0.5, 1.2, 2.5, 5.0])
    save: bool = Field(False)
