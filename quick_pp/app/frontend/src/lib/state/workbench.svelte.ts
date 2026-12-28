import { resolveCrossplot, type CrossplotContext, type CrossplotId } from '../utils/crossplots';
import {
	familyOf,
	lastViewKey,
	resolveFamilyView,
	type FamilyId
} from '../utils/crossplotFamilies';
import type { EnvQcTrackFilter, EnvQcViewMode } from '../utils/envCorrQc';
import type { HcQcImpactTrack, HcQcSummaryTab, HcQcViewMode } from '../utils/hcCorrQc';
import type { RhobReconQcImpactTrack, RhobReconQcViewMode } from '../utils/rhobReconQc';
import type { DepthAlignViewMode } from '../utils/depthAlignmentQc';
import type { PressureDisplayUnit, TempDisplayUnit } from '../utils/tempPressureProfile';
import { normalizeAndSortOverrides } from '../utils/manualOverrides';
import type { ContinuousMModel } from '../utils/continuousM';
import type { ThomasStieberZoneEntry } from '../utils/thomasStieberZones';
import type { ExportProfileId } from '../api/client';
import type {
	DepthIndexKind,
	DepthNavMode,
	DepthNavRequest,
	RowDepthTarget
} from '../utils/depthNavigation';
import {
	presetForMultiWellStep,
	type WellSectionDatumMode,
	type WellSectionPreset,
	type WellSectionQaqcLens,
	type WellSectionRhobScale,
	type WellSectionSortMode,
	type WellSectionSpacingMode,
	type WellSectionZoneDisplayMode
} from '../utils/multiWellSection';

export type SingleWellStep =
	| 'ancillary'
	| 'qaqc'
	| 'litho-poro'
	| 'perm'
	| 'saturation'
	| 'ressum'
	| 'scal'
	| 'toc'
	| 'report';
export type MultiWellStep =
	| 'inventory'
	| 'batch-evaluation'
	| 'qaqc'
	| 'rock-typing'
	| 'perm-transform'
	| 'swirr-corr'
	| 'shf'
	| 'rt-classifier'
	| 'ml-training'
	| 'fpt'
	| 'volumetrics'
	| 'report';

export type ReportType = 'FDP_FULL' | 'SINGLE_WELL_CPI' | 'QAQC_SUMMARY' | 'RESSUM_ONLY';

export interface ReportSectionConfig {
	section_id: string;
	title: string;
	enabled: boolean;
	include_plots: boolean;
	include_tables: boolean;
	custom_notes: string;
}

export interface ReportConfigParams {
	reportType: ReportType;
	reportTitle: string;
	author: string;
	company: string;
	fieldName: string;
	includeAiSummary: boolean;
	cutoffs: { vsh: number; phie: number; sw: number };
	sections: ReportSectionConfig[];
}

export interface ActiveReportState {
	report_id: string;
	project_id: string;
	project_name?: string;
	title: string;
	author: string;
	report_type: string;
	well_names: string[];
	sections: Array<{
		section_id: string;
		title: string;
		enabled: boolean;
		include_ai_commentary?: boolean;
		custom_notes?: string | null;
	}>;
	section_contents: Record<string, string>;
	markdown_content: string;
	html_content: string;
	asset_urls: Record<string, any>;
	pdf_download_url?: string | null;
	print_html_url?: string | null;
	context_summary: Record<string, any>;
	created_at: string;
	updated_at?: string | null;
}

export type BadholeTreatmentMode = 'reconstruct' | 'interpolate' | 'ignore' | 'none';
export type BadholeRhobReconstructMethod = 'auto' | 'multivariate' | 'gardner' | 'den_correction';
export type BadholeNphiScope = 'severe_only' | 'all_badhole' | 'rhob_only';
export type BadholeNphiReconstructMethod = 'auto' | 'multivariate' | 'sonic_vsh' | 'neu_from_rhob';
export type BadholeSonicScope = 'off' | 'sonic_qc' | 'all_badhole';
export type BadholeDtcReconstructMethod = 'auto' | 'multivariate' | 'faust' | 'despike';
export type BadholeDtsReconstructMethod = 'auto' | 'multivariate' | 'castagna';

export interface BadholeRhobReconstructParams {
	method: BadholeRhobReconstructMethod;
	includeNphi: boolean;
	ridgeAlpha: number;
	syncEndpoints: boolean;
	rhoMa: number;
	phinSh: number;
	phidSh: number;
	rhoWater: number;
	excludeCoal: boolean;
	nphiScope: BadholeNphiScope;
	nphiMethod: BadholeNphiReconstructMethod | null;
	nphiDcaliThreshold: number;
	nphiMaxThreshold: number;
	useEnvCorrInMild: boolean;
	dtcScope: BadholeSonicScope;
	dtcMethod: BadholeDtcReconstructMethod;
	dtcDcaliThreshold: number;
	dtsScope: BadholeSonicScope;
	dtsMethod: BadholeDtsReconstructMethod;
	dtsDcaliThreshold: number;
	featherPts: number;
	spliceMode: 'anchored_taper' | 'hard_splice';
	taperDepthFt: number;
	infillMissingNd: boolean;
	nphiCoupling: 'physics_prior' | 'independent';
	excludeHcFromCalibration: boolean;
	excludeRtInHc: boolean | 'auto';
	fitByZone: boolean;
}

export interface BadholeFlaggingParams {
	useCali: boolean;
	caliThreshold: number;
	undergaugeThold: number;
	useHoleSections: boolean;
	autoBitsize: boolean;
	bitsizeDefault: number;
	useDrho: boolean;
	drhoThreshold: number;
	drhoNegThreshold: number;
	useRhobNphi: boolean;
	rhobMin: number;
	rhobMax: number;
	nphiMax: number;
	excludeCoal: boolean;
	useRugosity: boolean;
	rugosityWindow: number;
	rhobTrendFactor: number;
	caliSpikeThreshold: number;
	caliDerivThreshold: number;
	useRhobDtc: boolean;
	rhobDtcThreshold: number;
	rhobDtcGasGuard: boolean;
	rhobDtcSaltGuard: boolean;
	rhobDtcMinRun: number;
	useOvality: boolean;
	ovalityThreshold: number;
	useCorroborated: boolean;
	bufferPts: number;
	bridgeGap: number;
}

export type VshGrTransform =
	| 'linear'
	| 'larionov_tertiary'
	| 'larionov_older'
	| 'clavier'
	| 'steiber'
	| 'density_ratio';

export type VshGrBaselineMode = 'constant' | 'top_bottom' | 'intervals';
export type VshGrDepthBasis = 'md' | 'tvd';
export type VshGrCompositeMode = 'none' | 'min_gr_dn';

export interface VshBaselineInterval {
	top_depth: number;
	bottom_depth: number;
	gr_clean_top: number;
	gr_clean_bottom: number;
	gr_shale_top: number;
	gr_shale_bottom: number;
	zone?: string | null;
	transform?: VshGrTransform | null;
}

export interface LithoEndpointParams {
	model: 'ssc' | 'sand_shale' | 'vsh_nd' | 'carbonate' | 'multi_mineral' | 'vsh_gr' | 'vsh_bulk';
	carbonateModel: 'single' | 'double';
	carbonateType: 'limestone' | 'dolostone';
	carbonateMethod: 'neu_den' | 'den_pef';
	carbonateVclaySource: 'gamma' | 'neu_den';
	carbonateLinearizePef: boolean;
	dryCalcNphi: number;
	dryCalcRhob: number;
	dryDoloNphi: number;
	dryDoloRhob: number;
	pefCalc: number;
	pefDolo: number;
	pefClay: number;
	pefFluid: number;
	computeVugPorosity: boolean;
	vugPoroModel: 'base' | 'power' | 'quadratic';
	vugAlpha: number;
	vugP: number;
	gammaSource: 'gr' | 'cgr' | 'derived_cgr' | 'sp' | 'min_gr_sp';
	gammaCurve: string;
	thoriumCurve: string;
	potassiumCurve: string;
	gammaClean: number;
	gammaShale: number;
	gammaCleanBottom: number | null;
	gammaShaleBottom: number | null;
	gammaEndpoints: Record<string, { clean: number; shale: number }>;
	vshGrTransform: VshGrTransform;
	vshGrBaselineMode: VshGrBaselineMode;
	grCleanBottom: number | null;
	grClayBottom: number | null;
	vshGrIntervals: VshBaselineInterval[];
	vshGrDepthBasis: VshGrDepthBasis;
	vshGrCompositeMode: VshGrCompositeMode;
	vshGrRhoShale: number;
	spCurve: string;
	spClean: number | null;
	spShale: number | null;
	spDetrend: boolean;
	spPolarity: 'normal' | 'reversed';
	bulkGrClean: number;
	bulkGrShale: number;
	cgrThCoefficient: number;
	cgrKCoefficient: number;
	shaleSolidDensity: number;
	shalePorosity: number;
	shaleIneffectiveFraction: number;
	phitSource: 'method' | 'multi_mineral';
	porosityMethod: 'neu_den' | 'den' | 'sonic_wyllie' | 'sonic_hunt_raymer' | 'avg_weighted' | 'avg_arithmetic' | 'avg_gaymard';
	sonicFluidDt: number;
	logCorrectionMode: 'none' | 'hc' | 'den';
	useHcCorrected: boolean;
	enableHcCorrection: boolean;
	/** When false, downstream calculations bypass in-place edits and use *_ORI raw backups. */
	useEditedLogs: boolean;
	/** When true, downstream calculations prefer stratigraphically normalized *_NORM curves. */
	useNormalizedLogs: boolean;
	/** Temporarily bypass all manual coal/badhole interval overrides without deleting them. */
	bypassManualOverrides?: boolean;
	rhoWater: number;
	rhoHc: number;
	/** Manual HC hydrogen index; only used when `hcHiAuto` is false. */
	hiHc: number;
	/** When true (default), HC hydrogen index is estimated from `rhoHc` and `hcFluidType`. */
	hcHiAuto: boolean;
	/** HC phase selection: constant-mode HI estimate, or dynamic-mode phase ('auto' = contacts/flags/oil fallback, 'gas', 'oil'). */
	hcFluidType: 'auto' | 'gas' | 'oil';
	hcFluidMode: 'constant' | 'dynamic';
	hcCorrectionMethod: 'crossplot' | 'invaded_zone_standard' | 'sxo_flushed_zone';
	hcLithologyCoeff: number;
	hcShaleCutoff: number;
	hcMaxShc: number;
	hcUseFiltrateInCrossplot: boolean;
	hcUseApparentDensity: boolean;
	hcAssumeVerticalMd: boolean;
	/** Dynamic mode: when true, project Fluid Systems override matching pressure-system rows. */
	hcUseFluidSystems: boolean;
	fluidTempGrad: number;
	fluidSurfTemp: number;
	fluidPresGrad: number;
	fluidSurfPres: number;
	fluidGasGravity: number;
	fluidOilApi: number;
	fluidGor: number;
	fluidSalinityPpm: number;
	hcBuffer: number;
	hcFlagMode: 'strict' | 'vsh_gr';
	hcVshTol: number;
	denCorrScope: 'full' | 'badhole_only' | 'vsh_mismatch';
	denCorrSyncEndpoints: boolean;
	denCorrRhoMa: number;
	denCorrPhinSh: number;
	denCorrPhidSh: number;
	denCorrMismatchThreshold: number;
	drySandNphi: number;
	drySandRhob: number;
	drySiltNphi: number;
	drySiltRhob: number;
	dryClayNphi: number;
	dryClayRhob: number;
	fluidNphi: number;
	fluidRhob: number;
	siltLineAngle: number;
	grClean: number;
	grClay: number;
	minerals: string[];
	/** Log curves fed to the multi-mineral inversion; empty means "all available". */
	inputLogs: string[];
	/** Maximum physical total porosity ceiling (v/v) for multi-mineral simplex. */
	phiMax: number;
	/** Whether to linearize Photoelectric Factor via volumetric cross-section U = PEF * RHOB. */
	linearizePef: boolean;
	enableCoalFlagging: boolean;
	coalRhobMax: number;
	coalNphiMin: number;
	coalWindowSize: number;
	coalTrendFactor: number;
	coalBufferPts: number;
	coalBridgeGap: number;
	coalAdaptiveShoulder: boolean;
	coalExcludeWashout: boolean;
	coalWashoutDcali: number;
	coalDrhoMax: number;
	coalUseGrGuard: boolean;
	coalGrMax: number;
	coalUseRtGuard: boolean;
	coalRtMin: number;
	coalRtContrastMin: number;
	coalDtcMin: number;
	enableTightFlagging: boolean;
	tightMineral: TightCementMineral;
	tightLithoMode: TightLithoMode;
	tightCementFraction: number;
	tightCementMaxFraction: number;
	tightRhobMin: number;
	tightNphiMax: number;
	tightRhomaaMin: number;
	tightExcludeBadhole: boolean;
	tightUseGrGuard: boolean;
	tightGrMax: number;
	tightUseGrShaleNphi: boolean;
	tightGrShaleNphiMin: number;
	tightUsePefGuard: boolean;
	tightPefMin: number;
	tightUseRtGuard: boolean;
	tightRtMin: number;
	tightUseDtcGuard: boolean;
	tightDtcMax: number;
	tightSonicCandidate: boolean;
	tightRhobSonicMin: number;
	tightBridgeGap: number;
	tightForceZeroPhi: boolean;
	tightSonicPoroCap: boolean;
	mineralPreset: MultiMineralPreset;
	mineralBounds: Record<string, [number, number]>;
	mineralGates: Record<string, MultiMineralGate>;
	mineralEndpoints: Record<string, MultiMineralEndpointOverride>;
	toolUncertainties: Record<string, number>;
	sonicModel: MultiMineralSonicModel;
	gateCoalFlag: boolean;
	gateTightFlag: boolean;
	mmActiveZone: string | null;
	mmZoneConfigs: Record<string, MultiMineralZoneConfig>;
	badholeTreatment: BadholeTreatmentMode;
	badholeRhobMethod: BadholeRhobReconstructMethod;
	badholeRhobIncludeNphi: boolean;
	badholeRhobUseQaqc: boolean;
	badholeNphiScope: BadholeNphiScope;
	badholeNphiMethod: BadholeNphiReconstructMethod | null;
	badholeNphiDcaliThreshold: number;
	badholeNphiMaxThreshold: number;
	badholeUseEnvCorrInMild: boolean;
	badholeSpliceMode: 'anchored_taper' | 'hard_splice';
	badholeTaperDepthFt: number;
	badholeInfillMissingNd: boolean;
	badholeNphiCoupling: 'physics_prior' | 'independent';
	badholeExcludeHcFromCalibration: boolean;
	badholeExcludeRtInHc: boolean | 'auto';
	badholeFitByZone: boolean;
	useImputedLogs: boolean;
	/** Account for solid kerogen (VKERO from TOC) in matrix density and porosity in organic shales. */
	applyKerogenCorrection: boolean;
	/** Continuous apparent fluid density (RHO_FL) engine mode. */
	fluidDensityMode: 'static' | 'zonal_coupled' | 'iterative_sxo';
	fluidDensityUseHoleSections: boolean;
	fluidDensityMudType: 'WBM' | 'OBM' | 'SBM';
	fluidDensitySalinityPpm: number;
	fluidDensityRmf: number;
	fluidDensityRmfTempC: number;
	/** Which WBM filtrate input defines the fallback/manual filtrate (the other is derived). */
	fluidDensityFiltratePrimary: 'rmf' | 'salinity';
	fluidDensityObmBase: number;
	fluidDensityRxoCurve: string;
	fluidDensityRtCurve: string;
	fluidDensityFlushExponent: number;
	fluidDensityShrGas: number;
	fluidDensityShrOil: number;
	manualOverrides?: LithoOverride[];
}

export type TightCementMineral =
	| 'CALCITE'
	| 'DOLOMITE'
	| 'ANHYDRITE'
	| 'ANKERITE'
	| 'SIDERITE'
	| 'KEEP'
	| 'AUTO';

export type TightLithoMode =
	| 'replace_matrix'
	| 'pore_filling_fixed'
	| 'pore_filling_sonic_density'
	| 'keep';

export type MultiMineralPreset = 'standard' | 'brent_subarkose_calcite_4log';
export type MultiMineralGate = 'always' | 'tight_only' | 'coal_only';
export type MultiMineralSonicModel = 'wyllie' | 'rhg';
export interface MultiMineralEndpointOverride {
	RHOB?: number;
	NPHI?: number;
	DTC?: number;
	GR?: number;
}
export interface MultiMineralZoneConfig {
	minerals?: string[];
	mineralBounds?: Record<string, [number, number]>;
	mineralGates?: Record<string, MultiMineralGate>;
	mineralEndpoints?: Record<string, MultiMineralEndpointOverride>;
	inputLogs?: string[];
	toolUncertainties?: Record<string, number>;
	sonicModel?: MultiMineralSonicModel;
	phiMax?: number;
	gateCoalFlag?: boolean;
	gateTightFlag?: boolean;
}

export type ManualTightMineral = Exclude<TightCementMineral, 'AUTO'>;

export interface LithoOverride {
	id: string;
	top: number;
	bottom: number;
	coalMode?: 'keep' | 'flag' | 'clear';
	badholeMode?: 'keep' | 'flag' | 'clear';
	tightMode?: 'keep' | 'flag' | 'clear';
	tightMineral?: ManualTightMineral;
	target?: 'COAL' | 'BADHOLE' | 'BOTH' | 'TIGHT' | 'CALCITE' | 'CEMENT';
	action?: 'flag' | 'clear';
	enabled?: boolean;
	comment?: string;
}

export interface LithoQuickFlagRequest {
	nonce: number;
	coalMode?: 'keep' | 'flag' | 'clear';
	badholeMode?: 'keep' | 'flag' | 'clear';
	tightMode?: 'keep' | 'flag' | 'clear';
	tightMineral?: ManualTightMineral;
	clearSelectionAfter?: boolean;
}

export type TsMode = 'single' | 'by_zone';
export type TsXplotColorBy = 'gr' | 'rt' | 'zone';
export type TsVshSource = 'auto' | 'vsh_gr' | 'vshale' | 'vclay' | 'vclay_norm';

export interface ThomasStieberParams {
	enabled: boolean;
	mode: TsMode;
	vshSource: TsVshSource;
	vclayShaleEndpoint: number | null;
	activeZone: string | null;
	zoneParams: Record<string, ThomasStieberZoneEntry>;
	showContextZones: boolean;
	xplotColorBy: TsXplotColorBy;
	showOverlay: boolean;
	excludeCoalBadhole: boolean;
	useTriaxialRt: boolean;
	useInPerm: boolean;
	useInSaturation: boolean;
	drySandPoro: number;
	dryShalePoro: number;
	rsand: number;
	rvShale: number;
	rhShale: number;
	theta: number;
}

export type ImputationMethod = 'extra_trees' | 'iterative' | 'knn' | 'pchip' | 'linear';
export type ImputationGapScope = 'internal_only' | 'include_tails' | 'full_synthesis';
export type ImputationFitScope = 'by_zone' | 'whole_well' | 'pooled' | 'per_well';
export type ImputationQcViewMode = 'depth' | 'parity' | 'distributions' | 'matrix';

export interface ImputationGapInterval {
	top: number;
	bottom: number;
	length_m: number;
	count: number;
	kind: 'internal' | 'tail' | 'all_missing';
	fillable: boolean;
	skip_reason: string | null;
}

export interface ImputationCvMetrics {
	n_eval: number;
	rmse: number | null;
	mae: number | null;
	bias: number | null;
	r2: number | null;
	ccc: number | null;
	source?: string;
}

export interface ImputationRunSummary {
	well_name: string;
	curve: string;
	target_curve: string;
	flag_curve?: string;
	syn_curve?: string;
	filled: number;
	remaining: number;
	skipped_tail?: number;
	skipped_max_gap?: number;
	gap_count?: number;
	gap_intervals?: ImputationGapInterval[];
	max_edge_step?: number | null;
	edge_qc_status?: 'ok' | 'warn' | 'fail';
	anchored_edges_count?: number;
	predictors_used?: string[];
	rt_auto_dropped?: boolean;
	fit_scope_used?: string;
	cv_metrics?: ImputationCvMetrics | null;
	distribution?: {
		raw_p10: number | null;
		raw_p50: number | null;
		raw_p90: number | null;
		imp_p10: number | null;
		imp_p50: number | null;
		imp_p90: number | null;
	};
	warnings?: string[];
}

export interface ImputationParams {
	method: ImputationMethod;
	neighbors: number;
	gapScope: ImputationGapScope;
	maxGapM: number | null;
	fitScope: ImputationFitScope;
	excludeBadholeCoal: boolean;
	excludeRtInHc: 'auto' | 'true' | 'false';
	logTransformResistivity: boolean;
	includeDepthTrend: boolean;
	tieBoundaries: boolean;
	taperDepthFt: number;
	includeConditionalTargets: boolean;
}

export interface ResolutionEnhancementParams {
	/** Opt in to feeding <CURVE>_ENH into downstream non-linear transforms. */
	useEnhancedLogs: boolean;
	mode: 'enhance_all' | 'match_finest';
	method: 'constrained_huber' | 'wiener';
	targetFwhm: number | null;
	nyquistFactor: number;
	lambdaVol: number;
	morozovTau: number;
	huberDeltaMult: number;
	volumeWindow: number;
	noiseCapMult: number;
}

export type FluidTypingMethod =
	| 'neutron_density'
	| 'rho_hc'
	| 'sonic_vp_vs'
	| 'mud_gas'
	| 'oil_only'
	| 'gas_only'
	| 'none';

export interface SaturationModelParams {
	fwl: number;
	method: 'waxman_smits' | 'archie' | 'simandoux' | 'indonesian' | 'dual_water';
	rwMode: 'salinity_temp' | 'pickett';
	measSystem: 'metric' | 'imperial';
	waterSalinity: number;
	/** Use project Fluids salinity / measured Rw_ref per pressure system (default true). */
	useFluidSystems: boolean;
	/** Fallback behavior for untagged intervals when useFluidSystems is enabled. */
	fluidFallbackMode: 'default' | 'nearest_salinity';
	/** Calibrate formation temperature to FPT/MDT static temperatures when present (default true). */
	useFptTemp: boolean;
	rwPickett: number;
	a: number;
	m: number;
	n: number;
	/** Use project-level Electrical Zone parameters (a, m_mode, m, n per stratigraphic zone). */
	useZoneElectrical: boolean;
	/** Fallback behavior for unset/untagged zones when useZoneElectrical is enabled. */
	electricalFallbackMode: 'auto' | 'constant' | 'correlation';
	/** Optional external continuous m(z) curve mnemonic when continuousMModel === 'curve'. */
	mCurve: string;
	tempGradient: number;
	surfaceTemp: number;
	bMethod: string;
	qvMethod: 'cec' | 'qvn' | 'crossplot' | 'dual_water';
	cecClay: number;
	rhoDryClay: number;
	bqvFitMode: 'auto' | 'manual';
	bqvManualSlope: number;
	bqvManualIntercept: number;
	bqvReferenceDepth: number | null;
	bqvIntervalMode: 'selection' | 'zone' | 'depth';
	bqvSelectedZone: string | null;
	bqvTopDepth: number | null;
	bqvBottomDepth: number | null;
	bqvPinnedIndices: number[] | null;
	bqvAppliedSlope: number | null;
	bqvAppliedRefDepth: number | null;
	bqvAppliedRhoClay: number | null;
	bqvBelowFwlOnly: boolean;
	rsh: number;
	swbMode: 'phie_phit' | 'vsh_phish' | 'constant';
	swb: number;
	rwbMode: 'shale' | 'shale_trend' | 'clavier_temp' | 'constant';
	rwb: number;
	fluidTypingMethod: FluidTypingMethod;
	gasCrossoverCutoff: number;
	rhoHcCutoff: number;
	vpVsCutoff: number;
	mudGasMinTotal: number;
	mudGasSource: 'auto' | 'log' | 'ancillary';
	mudGasPeakWindowM: number;
	swPayCutoff: number;
	phitCutoff: number;
	vshCutoff: number;
	enforceSegregation: boolean;
	allowUnconfirmed: boolean;
	/** Enforce physical Dual-Water clay-bound water floor SWT >= SWB (1 - PHIE/PHIT). */
	enforceSwbFloor: boolean;
	/** Exclude organic-rich source rock shales (SOURCE_ROCK_FLAG=1) from conventional pay fluid typing. */
	excludeSourceRockPay: boolean;
	flushExponent: number;
	rxoCurve: string;
	waterLegIntervalMode: 'zone' | 'depth';
	waterLegSelectedZone: string | null;
	waterLegTopDepth: number | null;
	waterLegBottomDepth: number | null;
	waterLegMethod: 'archie' | 'indonesian' | 'dual_water';
	waterLegVshCutoff: number;
	waterLegCalibratedM: number | null;
	waterLegFitSlope: number | null;
	waterLegFitIntercept: number | null;
	continuousMModel: ContinuousMModel;
	applyContinuousM: boolean;
	bypassManualOverrides?: boolean;
	manualOverrides?: FluidSwtOverride[];
}

export interface FluidSwtOverride {
	id: string;
	top: number;
	bottom: number;
	fluidType?: 'AUTO' | 'GAS' | 'OIL' | 'WATER' | 'UNCONFIRMED' | 'NON_RESERVOIR';
	swtMode?: 'keep' | 'force_water_leg' | 'fixed_value' | 'cap_max' | 'floor_min';
	swtValue?: number | null;
	enabled?: boolean;
	comment?: string;
}

export interface ScalModelParams {
	model: 'let' | 'corey' | 'brooks_corey';
	swirr: number;
	swcr: number | null;
	sor: number;
	krw_max: number;
	kro_max: number;
	nw: number;
	no: number;
	lam: number;
	lw: number;
	ew: number;
	tw: number;
	lo: number;
	eo: number;
	to: number;
	// Gas-Oil & Gas-Water parameters
	sgc: number;
	sorg: number;
	sgr: number;
	krg_max: number;
	krog_max: number;
	ng: number;
	nog: number;
	lg: number;
	eg: number;
	tg: number;
	log: number;
	eog: number;
	tog: number;
	mu_w: number;
	mu_o: number;
	mu_g: number;
	pc_entry: number;
	pc_exponent: number;
	pc_max: number;
	allow_negative_pc: boolean;
	skj_cw: number;
	skj_aw: number;
	skj_co: number;
	skj_ao: number;
	pcog_entry: number;
	pcog_exponent: number;
	pcog_max: number;
	ift_og: number;
	theta_og: number;
	n_points: number;
	// Core Overburden & Klinkenberg Correction Parameters
	core_lithology: 'sandstone' | 'friable_sandstone' | 'carbonate';
	net_confining_stress: number;
	use_log_stress_profile: boolean;
	stress_tvd_curve: string;
	stress_rhob_curve: string;
	stress_dtc_curve: string;
	stress_dts_curve: string;
	stress_depth_unit: 'm' | 'ft';
	stress_pore_pressure_gradient: number;
	stress_biot_coefficient: number;
	stress_poisson_ratio: number;
	mean_pore_pressure: number;
	compaction_coeff: number;
	perm_compaction_coeff: number;
	klinkenberg_method: 'jones' | 'heithaus';
	core_corrected: boolean;
	core_poro_amb_mean: number | null;
	core_poro_res_mean: number | null;
	core_perm_air_mean: number | null;
	core_perm_liq_mean: number | null;
	// Lab-to-Reservoir Pc Scaling Parameters
	pc_lab_input: number;
	ift_lab: number;
	theta_lab: number;
	ift_res: number;
	theta_res: number;
	pc_res_output: number | null;
	pc_scale_factor: number | null;
	pc_scaling_applied: boolean;
	// Project-scoped Grain / Matrix Density Correlation
		// Single driver: rho_ma(z) = gd_rho_ma_clean + gd_k * (driver(z) - gd_driver_clean)
		// Multi-log:    rho_ma(z) = gd_intercept + sum_j gd_coef_j * (driver_j - gd_center_j)/gd_scale_j
	gd_enabled: boolean;
		gd_mode: 'single' | 'multivariate';
	gd_driver_col: string;
		gd_driver_cols: string[];
		/** Driver plotted on the crossplot X axis; null = auto (first selected driver). */
		gd_plot_driver_col: string | null;
		gd_coef: number[];
		/** Per-driver slopes re-expressed in g/cc per native log unit. */
		gd_native_slopes: number[];
		gd_center: number[];
		gd_scale: number[];
		gd_intercept: number | null;
		gd_alpha: number;
		gd_robust: boolean;
		gd_vif: Record<string, number>;
		gd_breusch_pagan_p: number | null;
		gd_resid_mad: number | null;
	gd_rho_ma_clean: number;
	gd_k: number;
	gd_driver_clean: number;
	gd_rho_ma_min: number;
	gd_rho_ma_max: number;
	gd_r2: number | null;
	gd_rmse: number | null;
	gd_count: number | null;
	gd_calibrated: boolean;
}

export interface ScalWelgeDiagnostics {
	sw_f: number | null;
	fw_f: number | null;
	sw_avg_bt: number | null;
	ed_bt: number | null;
	mobility_ratio: number | null;
	sat_crossover: number | null;
	tangent_x: number[];
	tangent_y: number[];
}

export interface ScalCraigWettability {
	craig_class: string;
	lab_class: string | null;
	wettability_mismatch: boolean;
	sw_crossover: number | null;
	krw_at_sor: number | null;
}

export interface ScalThreePhaseResult {
	model: string;
	swl: number;
	sw: number[];
	sg: number[];
	so: number[];
	kro: number[];
	krow_at_swc: number;
	krog_at_sg0: number;
	endpoint_delta: number;
	consistent: boolean;
	negative_intermediate_count: number;
}

export interface ScalUncertaintyResult {
	fluid_system: string;
	provenance: string;
	n_samples: number;
	pessimistic: Record<string, any>;
	base: Record<string, any>;
	optimistic: Record<string, any>;
	envelopes: Record<string, Record<string, number[]>>;
}

export interface ScalHysteresisResult {
	land: {
		land_c: number;
		sgt_max: number;
		r2: number;
		rmse: number;
		count: number;
		source: string;
	};
	model: string;
	s_rev: number;
	s_trapped: number;
	s_trapped_max: number;
	s: number[];
	kr_drainage: number[];
	kr_imbibition: number[];
	s_scan: number[];
	kr_scan: number[];
	land_curve_si: number[];
	land_curve_st: number[];
}

export interface ScalComputedResult {
	fluid_system?: 'water_oil' | 'gas_oil' | 'gas_water';
	sw: number[];
	se: number[];
	krw: number[];
	kro: number[];
	fw: number[];
	sg?: number[];
	sl?: number[];
	sgn?: number[];
	krg?: number[];
	krog?: number[];
	fg?: number[];
	welge?: ScalWelgeDiagnostics | null;
	craig?: ScalCraigWettability | null;
	swofTable: Array<{ SW: number; KRW: number; KROW: number; PCOW: number }>;
	swofKeyword: string;
	sgofTable?: Array<{ SG: number; KRG: number; KROG: number; PCOG: number }>;
	sgofKeyword?: string;
	swgfKeyword?: string;
	threePhase?: ScalThreePhaseResult | null;
	uncertainty?: ScalUncertaintyResult | null;
	hysteresis?: ScalHysteresisResult | null;
}

export interface EnvCorrectionParams {
	/** Feed <LOG>_ENV_CORR into downstream Litho, Porosity & Saturation when present. */
	useEnvCorrected: boolean;
	/** Blend logs toward high-confidence trend by <LOG>_QC_CONF in washouts. */
	confidenceWeighting: boolean;
	useHoleSections: boolean;
	bitsizeDefault: number;
	mudWeight: number;
	surfaceTemp: number;
	tempGrad: number;
	/** Borehole mud salinity (ppm NaCl); ignored for OBM/SBM. */
	salinityPpm: number;
	toolType: 'WL' | 'LWD';
	mudType: 'WBM' | 'OBM' | 'SBM';
	resTool: 'auto' | 'induction' | 'laterolog' | 'propagation';
	depthUnit: 'auto' | 'm' | 'ft';
	offshore: boolean;
	/** Water depth in meters (offshore only; displayed in active depthDisplay.unit). */
	waterDepth: number;
	seabedTempC: number;
	/** 0 = not provided (estimated from salinity). */
	rmf: number;
	rmfTempC: number;
	rm: number;
	rmTempC: number;
	kclPct: number;
	barite: boolean;
	overrideTemp: boolean;
	drhoLimit: number;
	standoffIn: number;
	grRefHoleIn: number;
	nphiMatrixFrom: 'none' | 'limestone' | 'sandstone' | 'dolomite';
	nphiMatrixTo: 'none' | 'limestone' | 'sandstone' | 'dolomite';
	skipCurves: string[];
	formationSalinityPpm: number;
	useFluidSystems: boolean;
	rhoMudcake: number;
	washoutThold: number;
}

export interface PermModelParams {
	method:
		| 'choo'
		| 'timur'
		| 'tixier'
		| 'coates'
		| 'morris_biggs'
		| 'morris_biggs_modified'
		| 'kozeny_carman';
	m: number;
	A: number;
	B: number;
	C: number;
	autoB: boolean;
	useContinuousM: boolean;
	/** Choo (2010) eq. 9 prefactor source: constant A [mD], constant grain radius, or grain-size curve. */
	chooPrefactorSource: 'A' | 'rg_constant' | 'rg_curve';
	/** Dominant grain RADIUS r_g [µm] (constant mode, and null-row fallback in curve mode). */
	rgUm: number;
	rgCurve: string;
	rgCurveUnit: 'um' | 'nm' | 'mm';
	rgCurveIsDiameter: boolean;
	rgFallback: 'constant' | 'null';
	cClay: number;
	cSilt: number;
	s: number;
	timurA: number;
	timurB: number;
	timurC: number;
	coatesA: number;
	coatesB: number;
	coatesC: number;
	tixierC: number;
	mbFluid: 'oil' | 'gas' | 'auto' | 'custom';
	mbC: number;
	mbmC: number;
	swirr: number;
	swirrMode: 'constant' | 'curve' | 'buckles';
	swirrCurve: string;
	swirrFallback: 'constant' | 'null';
	swirrBasis: 'auto' | 'total' | 'effective';
	bvwIrr: number;
	enforceSwbFloor: boolean;
	saveSwirrCurve: boolean;
	useMatrixPorosity: boolean;
	clampPerm: boolean;
	permMin: number;
	permMax: number;
}

export interface TocModelParams {
	resCurve: string;
	poroCurve: string;
	porosityType: 'sonic' | 'density' | 'neutron';
	rBaseline: number;
	poroBaseline: number;
	scalingCoeff: number | null;
	maturityMode: 'lom' | 'ro';
	lom: number;
	ro: number;
	tocBaseline: number;
	clampNegative: boolean;
}

export interface ResSumParams {
	/** Cutoff & volumetric basis pair: 'effective' (PHIE / SWE) or 'total' (PHIT / SWT). */
	satBasis: 'effective' | 'total';
	vshMax: number;
	phitMin: number;
	swtMax: number;
	permSource: 'auto' | 'perm_trans' | 'perm';
	applyPermCutoff: boolean;
	permMin: number;
	includeUpscaling: boolean;
	byZone: boolean;
	cellSize: number;
	permMethod: 'geometric' | 'arithmetic' | 'harmonic' | 'power_law';
	omega: number;
	includeUncertainty: boolean;
	nSamples: number;
	uncMetric: 'hcpv' | 'net' | 'ntg' | 'phit' | 'swt' | 'bvhc';
	/** Relative ±% uncertainty around Step 4 Rw (or salinity-derived Rw(z)). */
	uncRwRelPct: number;
	/** ± half-range uncertainty around Step 4 cementation exponent m. */
	uncMHalf: number;
	/** ± half-range uncertainty around Step 4 saturation exponent n. */
	uncNHalf: number;
	/** ± half-range uncertainty [g/cc] around Step 3 matrix density rho_ma. */
	uncRhoMaHalf: number;
	/** ± half-range uncertainty [g/cc] around Step 3 shale density rho_sh. */
	uncRhoShHalf: number;
}

export interface VolumetricPercentiles {
	p90: number;
	p50: number;
	p10: number;
	mean: number;
	std: number;
}

export interface TornadoItem {
	param: string;
	label: string;
	unit: string;
	low_param?: number;
	high_param?: number;
	vol_at_low: number;
	vol_at_high: number;
	base_vol: number;
	swing: number;
}

export interface ExceedancePoint {
	volume: number;
	prob: number;
}

export interface HistBin {
	bin_start: number;
	bin_end: number;
	count: number;
}

export interface ShfProfilePoint {
	depth_tvd: number;
	height_above_fwl: number;
	sw_shf: number;
	pc_psi: number;
	area_fraction: number;
}

export interface ShfComparison {
	log_mean_sw: number;
	shf_p50_sw: number;
	delta_sw: number;
	delta_volume_pct: number;
	model: string;
	parameters: {
		a: number;
		b: number;
		swirr: number;
		fwl_p50: number;
		crest: number;
	};
}

export interface InputDistSummary {
	param: string;
	label: string;
	unit: string;
	dist_type: string;
	n_samples?: number;
	mean: number;
	std: number;
	min: number;
	max: number;
	p90: number;
	p50: number;
	p10: number;
	histogram: HistBin[];
}

export interface AssumptionsRegister {
	evaluation_standard: string;
	reservoir_type_applied: string;
	contact_source_applied: string;
	fluid_contacts: {
		goc_tvdss: number | null;
		owc_tvdss: number | null;
		gwc_tvdss: number | null;
		source: string;
	};
	cut_offs: {
		vsh_max: number;
		phit_min: number;
		swt_max: number;
	};
	monte_carlo_engine: {
		method: string;
		realizations: number;
		random_seed: number;
	};
	parameter_assumptions: Array<{
		parameter: string;
		distribution: string;
		justification: string;
	}>;
}

export interface ZonalVolumetricSummary {
	zone: string;
	fault_block?: string | null;
	pressure_system?: string | null;
	well_count: number;
	flag_used?: 'ALL' | 'ROCK' | 'RES' | 'PAY';
	sat_basis?: string;
	thickness_basis?: 'TVT' | 'MD' | 'MIXED';
	md_fallback_wells?: string[];
	vsh_cut?: number | null;
	phi_cut?: number | null;
	sw_cut?: number | null;
	cutoffs_applied?: string;
	mean_gross: number;
	mean_net_res: number;
	ntg_res: number;
	mean_net_pay: number;
	ntg_pay: number;
	mean_phie: number;
	mean_sw: number;
	mean_perm_geom: number;
	mean_phi_h?: number;
	mean_kh?: number;
	mean_hcpt: number;
	mode: 'area' | 'grv';
	area_mean?: number | null;
	grv_mean?: number | null;
	stoiip: VolumetricPercentiles;
	rec_oil: VolumetricPercentiles;
	giip: VolumetricPercentiles;
	rec_gas: VolumetricPercentiles;
	assoc_gas: VolumetricPercentiles;
	exceedance_curve: ExceedancePoint[];
	histogram: HistBin[];
	tornado: TornadoItem[];
	input_distributions?: Record<string, InputDistSummary>;
	assumptions_register?: AssumptionsRegister;
	contacts?: {
		goc: number | null;
		owc: number | null;
		gwc: number | null;
		reservoir_type: string;
		source: string;
	};
	shf_profile?: ShfProfilePoint[];
	shf_comparison?: ShfComparison | null;
	saturation_method?: 'log_average' | 'shf';
}

export interface FieldVolumetricTotals {
	total_wells: number;
	total_zones: number;
	sat_basis?: string;
	thickness_basis?: 'TVT' | 'MD' | 'MIXED';
	md_fallback_wells?: string[];
	vsh_cut?: number | null;
	phi_cut?: number | null;
	sw_cut?: number | null;
	cutoffs_applied?: string;
	stoiip: VolumetricPercentiles;
	rec_oil: VolumetricPercentiles;
	giip: VolumetricPercentiles;
	rec_gas: VolumetricPercentiles;
	assoc_gas: VolumetricPercentiles;
	total_gas: VolumetricPercentiles;
	exceedance_curve: ExceedancePoint[];
	histogram: HistBin[];
	tornado: TornadoItem[];
	input_distributions?: Record<string, InputDistSummary>;
	assumptions_register?: AssumptionsRegister;
	shf_profile?: ShfProfilePoint[];
	shf_comparison?: ShfComparison | null;
	saturation_method?: 'log_average' | 'shf';
}

export interface VolumetricRollupRow {
	label: string;
	well_count: number;
	zone_count: number;
	zones: string[];
	mean_gross: number;
	mean_net_pay: number;
	ntg_pay: number;
	mean_phie: number | null;
	mean_sw: number | null;
	mean_hcpt: number;
	stoiip: { p90: number; p50: number; p10: number };
	rec_oil: { p50: number };
	giip: { p90: number; p50: number; p10: number };
	rec_gas: { p50: number };
}

export interface MultiWellVolumetricResult {
	project_id: number;
	mode: 'area' | 'grv';
	cut_offs: Record<string, number>;
	n_samples: number;
	well_summary: Array<{
		well_name: string;
		zone: string;
		fault_block?: string | null;
		pressure_system?: string | null;
		flag?: 'ALL' | 'ROCK' | 'RES' | 'PAY';
		cutoffs_applied?: string;
		vsh_cut?: number | null;
		phi_cut?: number | null;
		sw_cut?: number | null;
		sat_basis?: string;
		phi_basis_col?: string;
		sw_basis_col?: string;
		depth_basis?: string;
		thickness_basis?: 'TVT' | 'MD';
		md_fallback?: boolean;
		top: number;
		bottom: number;
		gross: number;
		net?: number;
		ntg?: number;
		net_res: number;
		ntg_res: number;
		net_pay: number;
		ntg_pay: number;
		net_oil_pay?: number;
		net_gas_pay?: number;
		phit?: number | null;
		phie: number | null;
		sw: number | null;
		sw_shf?: number | null;
		perm_geom: number | null;
		phi_h?: number;
		kh?: number;
		hcpt: number;
		curves_used?: {
			vsh?: string;
			phi?: string;
			sw?: string;
			perm?: string;
			shf?: string | null;
		};
	}>;
	zonal_summary: ZonalVolumetricSummary[];
	block_summary?: VolumetricRollupRow[];
	pressure_system_summary?: VolumetricRollupRow[];
	compartment_summary?: VolumetricRollupRow[];
	field_totals: FieldVolumetricTotals;
	contacts?: {
		goc: number | null;
		owc: number | null;
		gwc: number | null;
		source: string;
	};
	assumptions_register?: AssumptionsRegister;
	cutoffs_sensitivity?: {
		optimal_cutoffs: {
			vshale: number;
			phit: number;
			swt: number;
		};
		percentile: number;
		total_gross: number;
		total_hcpv: number;
		vsh_sensitivity: Array<{
			cutoff: number;
			hcpv: number;
			hcpv_pct: number;
			net_pay: number;
			ntg: number;
		}>;
		phi_sensitivity: Array<{
			cutoff: number;
			hcpv: number;
			hcpv_pct: number;
			net_pay: number;
			ntg: number;
		}>;
		sw_sensitivity: Array<{
			cutoff: number;
			hcpv: number;
			hcpv_pct: number;
			net_pay: number;
			ntg: number;
		}>;
	};
}

export interface VolumetricZoneParamConfig {
	areaMean: number;
	areaStd: number;
	grvMean: number;
	grvStd: number;
	thickMean: number;
	thickStd: number;
	ntgMean: number;
	ntgStd: number;
	poroMean: number;
	swMean: number;
	boP50: number;
	bgP50: number;
	rs: number;
	rfOil: number;
	rfGas: number;
}

export const DEFAULT_VOLUMETRIC_ZONE_CONFIG: VolumetricZoneParamConfig = {
	areaMean: 1200.0,
	areaStd: 300.0,
	grvMean: 50.0,
	grvStd: 15.0,
	thickMean: 25.0,
	thickStd: 5.0,
	ntgMean: 0.65,
	ntgStd: 0.10,
	poroMean: 0.18,
	swMean: 0.35,
	boP50: 1.25,
	bgP50: 0.005,
	rs: 500.0,
	rfOil: 0.30,
	rfGas: 0.70
};

export interface MultiWellVolumetricsState {
	mode: 'area' | 'grv';
	computeOil: boolean;
	computeGas: boolean;
	contactSource: 'inherit' | 'custom';
	reservoirType: 'auto' | 'oil_only' | 'gas_only' | 'oil_and_gas';
	owc: number;
	goc: number;
	gwc: number;
	contactsByZone: Record<string, { owc?: number | null; goc?: number | null; gwc?: number | null }>;
	saturationMethod: 'log_average' | 'shf';
	permSource: 'auto' | 'perm_trans' | 'perm';
	fwlUncertainty: number;
	crestDepth: number | null;
	hypsometryModel: 'structural_dome' | 'well_tracks';
	shfA: number;
	shfB: number;
	shfSwirr: number;
	vshMax: number;
	phitMin: number;
	swtMax: number;
	nSamples: number;
	seed: number;
	activeTab: 'exceedance' | 'inputs' | 'shf_profile' | 'assumptions' | 'tornado' | 'summary' | 'well_matrix';
	rightTab: 'crossplot' | 'tornado' | 'summary' | 'well_matrix';
	selectedZone: string;
	fluidMetric: 'oil' | 'gas';
	zoneConfigs: Record<string, VolumetricZoneParamConfig>;
}

const DRY_SILT_RHOB = 2.68;

/** Calculates the silt-line intersection with the configured dry-silt RHOB. */
export function computeSiltIntersection(
	fluid: [number, number],
	siltLineAngleDeg: number,
	targetRhob: number = DRY_SILT_RHOB
): [number, number] {
	const rad = (siltLineAngleDeg * Math.PI) / 180;
	const sinAngle = Math.sin(rad);
	if (Math.abs(sinAngle) < 1e-12) {
		throw new Error(
			'Cannot calculate dry silt point: silt line is parallel to the RHOB target'
		);
	}

	const distance = (targetRhob - fluid[1]) / sinAngle;
	return [fluid[0] + distance * Math.cos(rad), targetRhob];
}

class WorkbenchState {
	projectId = $state<string | null>(null);
	wellId = $state<string | null>(null);
	scope = $state<'single-well' | 'multi-well'>('single-well');
	singleWellStep = $state<SingleWellStep>('ancillary');
	ancillarySubTab = $state<
		| 'hole_sections'
		| 'tops'
		| 'fluids'
		| 'electrical'
		| 'contacts'
		| 'perfs'
		| 'mud_gas'
		| 'core'
		| 'scal'
		| 'scal_kr'
		| 'pressure'
		| 'survey'
	>('hole_sections');
	multiWellStep = $state<MultiWellStep>('inventory');
	batchEvaluationAffectedProjects = $state<string[]>([]);

	// Scope-isolated depth filter:
	// - singleWellDepthFilter holds the active well's persistent working interval (focus_min/max_depth)
	// - multiWellDepthFilter holds an explicit field-wide depth filter set in Multi-Well mode
	// Keeping them separate ensures loading a well's single-well MD focus interval never silently
	// filters multi-well field views (e.g. Core Parity QC) by one well's MD range.
	singleWellDepthFilter = $state<{ min: number; max: number } | null>(null);
	multiWellDepthFilter = $state<{ min: number; max: number } | null>(null);

	get depthFilter(): { min: number; max: number } | null {
		return this.scope === 'multi-well'
			? this.multiWellDepthFilter
			: this.singleWellDepthFilter;
	}

	set depthFilter(value: { min: number; max: number } | null) {
		if (this.scope === 'multi-well') {
			this.multiWellDepthFilter = value;
		} else {
			this.singleWellDepthFilter = value;
		}
	}

	setSingleWellDepthFilter(value: { min: number; max: number } | null) {
		this.singleWellDepthFilter = value;
	}

	resetAllDepthFilters() {
		this.singleWellDepthFilter = null;
		this.multiWellDepthFilter = null;
	}
	selectedZones = $state<string[]>([]);
	/** Single-well occurrence-specific zone keys (e.g. `S7.4B@1613.92`) for fault-repeated picks. */
	selectedZoneKeys = $state<string[]>([]);
	/** Well ID owning `selectedZoneKeys` so switching wells never applies stale depth keys. */
	selectedZoneKeysWellId = $state<string | null>(null);
	selectedBlocks = $state<string[]>([]);
	selectedPressureSystems = $state<string[]>([]);

	setSingleWellZoneSelection(
		wellId: string | null,
		keys: string[],
		zoneNames: string[]
	) {
		this.selectedZoneKeys = keys;
		this.selectedZoneKeysWellId = keys.length > 0 ? wellId : null;
		this.selectedZones = zoneNames;
	}

	setZoneNames(zoneNames: string[]) {
		this.selectedZones = zoneNames;
		this.selectedZoneKeys = [];
		this.selectedZoneKeysWellId = null;
	}

	// Synchronized cursor & crossplot lasso brushing
	cursorDepth = $state<number | null>(null);
	brushedDepthIndices = $state<Set<number>>(new Set());
	useBrushedCalculationFilter = $state<boolean>(false);
	targetScrollDepth = $state<number | null>(null);
	targetScrollInterval = $state<{ top: number; bottom: number } | null>(null);
	depthNavRequest = $state<DepthNavRequest | null>(null);
	focusedTableDepth = $state<RowDepthTarget | null>(null);
	/** Opt-in auto-pan for editable ancillary tables (persists across tabs within the session, off by default). */
	editableGridSyncPlot = $state<boolean>(false);
	private depthNavSeq = 0;

	// Interactive Core Depth-Matching tie-point picking & plot overlay state
	coreTiePick = $state<{
		active: boolean;
		step: 'core' | 'log';
		pendingCoreRawDepth: number | null;
		pendingCoreDisplayDepth: number | null;
		pendingPlugLabel: string | null;
		pendingPlugSource: 'shifted' | 'ghost' | null;
		pendingDotXPct: number | null;
		editingIdx: number | null;
		editingField: 'coreDepth' | 'logDepth' | null;
		hoveredIdx: number | null;
		showUnshiftedGhost: boolean;
		showTieOverlay: boolean;
	}>({
		active: false,
		step: 'core',
		pendingCoreRawDepth: null,
		pendingCoreDisplayDepth: null,
		pendingPlugLabel: null,
		pendingPlugSource: null,
		pendingDotXPct: null,
		editingIdx: null,
		editingField: null,
		hoveredIdx: null,
		showUnshiftedGhost: false,
		showTieOverlay: false
	});

	// Right pane view mode
	rightPaneTab = $state<'crossplot' | 'grid' | 'split'>('split');
	/** Incremented after any Single-Well or Multi-Well conditioning write/reset so both scopes stay in sync. */
	conditioningRevision = $state(0);
	missingMatrixRevision = $state(0);

	// Pane layout state — driven by auto-presets and collapse toggles
	/** Which named preset is currently active (null if user dragged manually). */
	activeLayoutPreset = $state<string | null>(null);
	/** Whether the left Inspector pane is collapsed to zero-width. */
	leftPaneCollapsed = $state<boolean>(false);
	/** Whether the right Crossplot/Grid pane is collapsed to zero-width. */
	rightPaneCollapsed = $state<boolean>(false);
	/** Sub-tab within the right bottom data dock: 'data' (Step Data / QC), 'params' (Parameters & Fits), or 'basis' (Basis of Evaluation). */
	rightGridSubTab = $state<'data' | 'params' | 'basis'>('data');

	openParametersTab() {
		this.rightGridSubTab = 'params';
		if (this.rightPaneTab === 'crossplot') {
			this.rightPaneTab = 'split';
		}
	}

	openBasisTab() {
		this.rightGridSubTab = 'basis';
		if (this.rightPaneTab === 'crossplot') {
			this.rightPaneTab = 'split';
		}
	}
	crossplotTemplateOverride = $state<CrossplotId | 'auto'>('auto');

	/**
	 * Fluid Typing crossplot view. View-only: it never changes the classification method
	 * (`saturationParams.fluidTypingMethod`). 'auto' follows the active method.
	 */
	fluidTypingView = $state<'auto' | 'neutron_density' | 'rho_hc' | 'sonic_vp_vs'>('auto');

	/** Curve focused by the 'enhanced-vs-raw' crossplot; null shows every enhanced curve. */
	enhanceCompareCurve = $state<string | null>(null);

	/** Controls for the 'depth-alignment-qc' Inter-Log Depth Alignment QC view. */
	depthAlignViewMode = $state<DepthAlignViewMode>('drift');
	depthAlignFocusCurve = $state<string | null>(null);
	depthAlignParams = $state<{
		referenceCurve: string;
		maxShiftM: number;
		windowSizeM: number;
		excludeBadhole: boolean;
		shiftMode: 'auto' | 'bulk' | 'dynamic' | 'tie_points';
		maxStrainPct: number;
		perCurveModes: Record<string, 'auto' | 'bulk' | 'dynamic' | 'tie_points'>;
		manualShiftsM: Record<string, number>;
		manualTiePoints: Record<string, Array<{ sourceDepthM: number; refDepthM: number }>>;
		linkedGroups: Record<string, string>;
	}>({
		referenceCurve: 'GR',
		maxShiftM: 3.0,
		windowSizeM: 40.0,
		excludeBadhole: true,
		shiftMode: 'auto',
		maxStrainPct: 8.0,
		perCurveModes: {},
		manualShiftsM: {},
		manualTiePoints: {},
		linkedGroups: {}
	});

	/** Interactive 2-click tie-point picker on the log track for inter-log depth alignment. */
	logAlignTiePick = $state<{
		active: boolean;
		targetCurve: string | null;
		step: 'idle' | 'pick_source' | 'pick_ref';
		pendingSourceDepthM: number | null;
	}>({
		active: false,
		targetCurve: null,
		step: 'idle',
		pendingSourceDepthM: null
	});

	startLogAlignTiePick(curve: string) {
		this.cancelCoreTiePick();
		this.logAlignTiePick = {
			active: true,
			targetCurve: curve.toUpperCase(),
			step: 'pick_source',
			pendingSourceDepthM: null
		};
	}

	cancelLogAlignTiePick() {
		this.logAlignTiePick = {
			active: false,
			targetCurve: null,
			step: 'idle',
			pendingSourceDepthM: null
		};
	}

	addLogAlignTiePoint(curve: string, sourceDepthM: number, refDepthM: number) {
		const key = curve.toUpperCase();
		const existing = this.depthAlignParams.manualTiePoints[key] ?? [];
		const next = [
			...existing,
			{
				sourceDepthM: Number(sourceDepthM.toFixed(3)),
				refDepthM: Number(refDepthM.toFixed(3))
			}
		].sort((a, b) => a.sourceDepthM - b.sourceDepthM);
		this.depthAlignParams.manualTiePoints = {
			...this.depthAlignParams.manualTiePoints,
			[key]: next
		};
		this.depthAlignParams.perCurveModes = {
			...this.depthAlignParams.perCurveModes,
			[key]: 'tie_points'
		};
	}

	/** Controls for the 'env-corr-qc' Borehole Environmental Correction QC multi-track view. */
	envQcViewMode = $state<EnvQcViewMode>('overlay');
	envQcTrackFilter = $state<EnvQcTrackFilter>('all');
	envQcShowSigma = $state<boolean>(true);
	envQcShowFluidRes = $state<boolean>(false);

	/** Controls for the 'hc-corr-qc' NPHI–RHOB Hydrocarbon / Log Correction QC view. */
	hcQcViewMode = $state<HcQcViewMode>('crossover');
	hcQcImpactTrack = $state<HcQcImpactTrack>('phit');
	hcQcShowFluidProps = $state<boolean>(false);
	hcQcSummaryTab = $state<HcQcSummaryTab>('curves');

	/** Controls for the 'rhob-recon-qc' Badhole RHOB/NPHI/DTC/DTS Reconstruction QC view. */
	rhobReconQcViewMode = $state<RhobReconQcViewMode>('depth');
	rhobReconQcImpactTrack = $state<RhobReconQcImpactTrack>('phit');
	rhobReconQcDepthTrackGroup = $state<'nuclear' | 'sonic'>('nuclear');
	rhobReconQcCurve = $state<'rhob' | 'nphi' | 'dtc' | 'dts'>('rhob');
	badholeRhobLastMeta = $state<{
		wellId: string | null;
		methodUsed: string;
		predictorsUsed: string[];
		source?: string;
		nphiMethodUsed?: string;
		nphiPredictorsUsed?: string[];
		nphiScope?: BadholeNphiScope;
		dtcMethodUsed?: string;
		dtcPredictorsUsed?: string[];
		dtcScope?: BadholeSonicScope;
		dtsMethodUsed?: string;
		dtsPredictorsUsed?: string[];
		dtsScope?: BadholeSonicScope;
		jointMultivariate?: boolean;
	} | null>(null);

	/** Controls for the 'imputation-qc' Missing Data Imputation QC view. */
	imputationQcViewMode = $state<ImputationQcViewMode>('depth');
	imputationQcTargetCurve = $state<string>('');
	imputationQcShowSyn = $state<boolean>(true);
	imputationQcActiveGapIdx = $state<number>(0);
	imputationPreviewActive = $state<boolean>(false);
	imputationSummaries = $state<ImputationRunSummary[]>([]);

	/** Display units for the 'temp-pressure' Temperature & Pressure Profile plot. */
	tempPlotUnit = $state<TempDisplayUnit>('degC');
	presPlotUnit = $state<PressureDisplayUnit>('psi');

	get crossplotContext(): CrossplotContext {
		return this.scope === 'single-well'
			? { scope: 'single-well', step: this.singleWellStep }
			: { scope: 'multi-well', step: this.multiWellStep };
	}

	get effectiveCrossplot(): CrossplotId | null {
		return resolveCrossplot(this.crossplotContext, this.crossplotTemplateOverride);
	}

	/**
	 * Last view chosen per crossplot family, keyed `${scope}:${family}`. Recorded by
	 * `rememberCrossplotView` whenever `crossplotTemplateOverride` holds a concrete view, so
	 * inspector buttons that set the override directly also update it.
	 */
	crossplotLastView = $state<Record<string, CrossplotId>>({});

	/** Family of the view currently shown, or null when nothing is shown. */
	get effectiveFamily(): FamilyId | null {
		const view = this.effectiveCrossplot;
		return view ? familyOf(view, this.scope) : null;
	}

	/** Record `view` as the remembered view of its family in the active scope. */
	rememberCrossplotView(view: CrossplotId) {
		const family = familyOf(view, this.scope);
		if (family) this.crossplotLastView[lastViewKey(this.scope, family)] = view;
	}

	/** Show a family, on its remembered view when one is available. */
	selectCrossplotFamily(family: FamilyId, isAvailable?: (view: CrossplotId) => boolean) {
		const view = resolveFamilyView(
			this.crossplotContext,
			family,
			this.crossplotLastView,
			isAvailable
		);
		this.crossplotTemplateOverride = view;
		this.rememberCrossplotView(view);
	}

	/** Show a specific view (a segment of the family toggle). */
	selectCrossplotView(view: CrossplotId) {
		this.crossplotTemplateOverride = view;
		this.rememberCrossplotView(view);
	}

	/** Shared backend payload flags for non-destructive upstream log conditioning / bypass toggles. */
	get qcInputFlags() {
		return {
			use_env_corrected: this.envCorrParams.useEnvCorrected,
			confidence_weighting: this.envCorrParams.confidenceWeighting,
			use_raw_ori_logs: !this.lithoParams.useEditedLogs,
			use_imputed_logs: this.lithoParams.useImputedLogs,
			use_normalized_logs: this.lithoParams.useNormalizedLogs
		};
	}

	// Active curve selected in QAQC for histogram / multi-well distribution inspection
	selectedQaqcCurve = $state<string>('GR');
	qaqcEditorMode = $state<'math' | 'splice' | 'trim' | 'manage'>('math');
	qaqcSpliceRuns = $state<string[]>([]);
	/** Red-hatched deletion preview bands (canonical metres MD) displayed on LogTrackCanvas. */
	qaqcTrimPreviewBands = $state<Array<{ top: number; bottom: number; label?: string }>>([]);
	qaqcEditComparison = $state<{
		projectId: string | null;
		wellId: string | null;
		wellLoadGeneration: number;
		target: string;
		sources: string[];
		kind: 'math' | 'splice';
	} | null>(null);
	scalSubMode = $state<'static' | 'relperm'>('static');
	/** Rel-perm set being edited on the multi-well page: a rock type number as string, or `all`. */
	relpermActiveRt = $state<string>('all');
	swirrCrossplotTab = $state<
		'swirr-corr' | 'pc-qc' | 'scal-fit' | 'pore-throat' | 'scal-drt' | 'relperm'
	>('swirr-corr');
	/** Pore Throat by PRT: clip the shared y axis at the 98th percentile of all densities. */
	poreThroatClipY = $state<boolean>(false);
	/** Pore Throat by PRT: shade micro / meso / macro radius classes. */
	poreThroatShowClasses = $state<boolean>(true);
	/** Pore Throat by PRT: class cutoffs in µm (micro|meso and meso|macro). */
	poreThroatMicroMesoUm = $state<number>(0.5);
	poreThroatMesoMacroUm = $state<number>(2);
	coreQcView = $state<'dual' | 'poro' | 'perm' | 'depth-error'>('dual');
	corePoroCurve = $state<'PHIE' | 'PHIT'>('PHIT');
	vshQcView = $state<'dual' | 'gr-fit' | 'depth-error' | 'histogram'>('dual');
	vshCalibScope = $state<'shale_sand' | 'shale_only' | 'all' | 'brushed'>('shale_sand');
	vshShaleCutoff = $state<number>(0.6);
	vshSandCutoff = $state<number>(0.2);

	// Multi-well QAQC distribution & visualization controls
	mwQaqcMode = $state<'raw-logs' | 'core-parity' | 'kh-parity'>('raw-logs');
	mwKhParitySelectedTestKey = $state<string | null>(null);
	mwKhParityZoneFilter = $state<string>('ALL');
	mwKhParityColorBy = $state<'zone' | 'confidence' | 'diagnosis'>('zone');
	mwKhParityPermCurve = $state<'AUTO' | 'PERM_TRANS' | 'PERM' | 'PERM_DST'>('AUTO');
	mwCoreParityProperty = $state<'poro' | 'perm' | 'cgd'>('poro');
	mwCoreParityCenterView = $state<'dashboard' | 'well-section'>('dashboard');
	mwInventoryCenterView = $state<'well-section' | 'coverage'>('well-section');
	mwCoreParityChartTab = $state<'crossplot' | 'forest' | 'lag'>('crossplot');
	mwCoreParityColorBy = $state<'diagnosis' | 'well' | 'zone' | 'zone-well' | 'well-zone'>(
		'diagnosis'
	);
	mwCoreParityMatrixMetric = $state<'status' | 'bias' | 'rmse' | 'ccc' | 'lag'>('status');
	mwCoreParityFilter = $state<
		'all' | 'attention' | 'depth_shift' | 'bias' | 'badhole' | 'aligned'
	>('all');
	mwCoreParitySelectedCell = $state<{ well_name: string; zone: string } | null>(null);
	mwQaqcGroupBy = $state<
		'well' | 'zone' | 'well_zone' | 'fault_block' | 'pressure_system' | 'block_system'
	>('well');
	mwQaqcPlotType = $state<'box' | 'violin' | 'histogram' | 'cdf' | 'nphi-rhob'>('box');
	mwQaqcCompareMode = $state<'none' | 'norm' | 'corr' | 'imp' | 'bh_recon'>('norm');
	mwQaqcExcludeBadhole = $state<boolean>(false);
	mwQaqcLogScale = $state<boolean>(false);

	// Multi-well Center Pane view ('well-section' | 'logs' | 'stick-plot') & Well Section controls
	centerPaneMultiWellView = $state<'well-section' | 'stick-plot' | 'logs'>('well-section');
	/** When set in multi-well scope, expands full single-well logs inline without leaving Multi-Well workbench. */
	expandedSectionWell = $state<string | null>(null);
	sectionPreset = $state<'auto' | WellSectionPreset>('auto');
	effectiveSectionPreset = $derived<WellSectionPreset>(
		this.sectionPreset === 'auto' ? presetForMultiWellStep(this.multiWellStep) : this.sectionPreset
	);
	sectionDatumMode = $state<WellSectionDatumMode>('structural');
	sectionZoneDisplayMode = $state<WellSectionZoneDisplayMode>('context');
	/** Dimmed context padding (m) above/below selected zones in Context mode; 0 = full logged well. */
	sectionContextPaddingM = $state<number>(50);
	sectionSortMode = $state<WellSectionSortMode>('crest-tvd');
	sectionSpacingMode = $state<WellSectionSpacingMode>('equal');
	/** Compatible RHOB scale for Neutron-Density overlay ('1.95-2.95' limestone or '1.85-2.85' sandstone). */
	sectionRhobScale = $state<WellSectionRhobScale>('1.95-2.95');
	/** Show logarithmic Deep Resistivity (RT) track in Geological correlation preset (Triple-Combo). */
	sectionShowGeologicalRt = $state<boolean>(true);
	sectionShowCorrelationLines = $state<boolean>(true);
	sectionShowZoneShading = $state<boolean>(true);
	sectionShowRt = $state<boolean>(true);
	sectionShowMarkers = $state<boolean>(true);
	sectionBreakFaultBlocks = $state<boolean>(true);
	sectionQaqcCurve = $state<string>('GR');
	sectionQaqcLens = $state<WellSectionQaqcLens>('norm');

	stickPlotSortMode = $state<'project' | 'crest-tvd' | 'chronological' | 'fault-block' | 'custom'>('crest-tvd');
	stickPlotCustomOrder = $state<string[]>([]);
	stickPlotZoneFilter = $state<string>('ALL');
	stickPlotShowPhit = $state<boolean>(false);
	stickPlotShowLogs = $state<boolean>(true);
	stickPlotDatumMode = $state<'structural' | 'flattened'>('structural');
	stickPlotFlattenTop = $state<string>('');
	stickPlotShowContacts = $state<boolean>(true);
	stickPlotShowTops = $state<boolean>(true);
	stickPlotShowPerfs = $state<boolean>(true);
	logShowContacts = $state<boolean>(true);
	logShowUncertainty = $state<boolean>(true);

	expandSectionWell(wellName: string) {
		this.expandedSectionWell = wellName;
		this.centerPaneMultiWellView = 'logs';
	}

	collapseExpandedSectionWell() {
		this.expandedSectionWell = null;
		this.centerPaneMultiWellView = 'well-section';
	}

	// Global modal / drawer flags
	importerOpen = $state<boolean>(false);
	importerTab = $state<
		| 'las'
		| 'hole_sections'
		| 'formation_tops'
		| 'fluid_contacts'
		| 'perforations'
		| 'mud_gas_peaks'
		| 'core_samples'
		| 'scal_pc'
		| 'scal_kr'
		| 'pressure_tests'
		| 'well_surveys'
		| 'handover'
	>('las');
	aiDrawerOpen = $state<boolean>(false);
	workflowGuideOpen = $state<boolean>(false);
	workflowGuideScope = $state<'single-well' | 'multi-well'>('single-well');
	workflowGuideTargetAnchor = $state<string | null>(null);
	deliverablesExportOpen = $state<boolean>(false);
	deliverablesExportDefaultProfile = $state<ExportProfileId | null>(null);

	openDeliverablesExport(defaultProfile?: ExportProfileId) {
		this.deliverablesExportDefaultProfile = defaultProfile ?? null;
		this.deliverablesExportOpen = true;
	}

	openWorkflowGuide(scope?: 'single-well' | 'multi-well', anchor?: string) {
		this.workflowGuideScope = scope ?? this.scope;
		this.workflowGuideTargetAnchor = anchor ?? null;
		this.workflowGuideOpen = true;
	}

	closeWorkflowGuide() {
		this.workflowGuideOpen = false;
		this.workflowGuideTargetAnchor = null;
	}

	openImporter(
		tab?:
			| 'las'
			| 'hole_sections'
			| 'formation_tops'
			| 'fluid_contacts'
			| 'perforations'
			| 'mud_gas_peaks'
			| 'core_samples'
			| 'scal_pc'
			| 'scal_kr'
			| 'pressure_tests'
			| 'well_surveys'
			| 'handover'
	) {
		if (tab) {
			this.importerTab = tab;
		}
		this.importerOpen = true;
	}

	// Single-well left pane section collapse / expand / focus controls
	sectionFocusMode = $state<boolean>(true);
	focusedSectionTitle = $state<string | null>(null);
	sectionBulkAction = $state<{
		type: 'expand-all' | 'collapse-all' | 'focus';
		seq: number;
	}>({ type: 'collapse-all', seq: 0 });

	// Shared interactive parameters between Left Pane Inspectors & Right Pane Crossplot
	lithoParams = $state<LithoEndpointParams>({
		model: 'ssc',
		carbonateModel: 'double',
		carbonateType: 'limestone',
		carbonateMethod: 'neu_den',
		carbonateVclaySource: 'gamma',
		carbonateLinearizePef: true,
		dryCalcNphi: 0.0,
		dryCalcRhob: 2.71,
		dryDoloNphi: 0.01,
		dryDoloRhob: 2.87,
		pefCalc: 5.08,
		pefDolo: 3.14,
		pefClay: 2.2,
		pefFluid: 0.36,
		computeVugPorosity: true,
		vugPoroModel: 'power',
		vugAlpha: 2.0,
		vugP: 0.1,
		gammaSource: 'gr',
		gammaCurve: 'CGR',
		thoriumCurve: 'THOR',
		potassiumCurve: 'POTA',
		gammaClean: 20,
		gammaShale: 120,
		gammaCleanBottom: null,
		gammaShaleBottom: null,
		gammaEndpoints: {},
		vshGrTransform: 'linear',
		vshGrBaselineMode: 'constant',
		grCleanBottom: null,
		grClayBottom: null,
		vshGrIntervals: [],
		vshGrDepthBasis: 'md',
		vshGrCompositeMode: 'none',
		vshGrRhoShale: 2.65,
		spCurve: 'SP',
		spClean: null,
		spShale: null,
		spDetrend: true,
		spPolarity: 'normal',
		bulkGrClean: 20,
		bulkGrShale: 120,
		cgrThCoefficient: 4,
		cgrKCoefficient: 16,
		shaleSolidDensity: 2.7,
		shalePorosity: 0.2,
		shaleIneffectiveFraction: 1,
		phitSource: 'method',
		porosityMethod: 'den',
		sonicFluidDt: 190,
		logCorrectionMode: 'none',
		useHcCorrected: false,
		enableHcCorrection: false,
		useEditedLogs: true,
		useNormalizedLogs: false,
		bypassManualOverrides: false,
		rhoWater: 1.0,
		rhoHc: 0.8,
		hiHc: 0.9,
		hcHiAuto: true,
		hcFluidType: 'auto',
		hcFluidMode: 'constant',
		hcCorrectionMethod: 'crossplot',
		hcLithologyCoeff: 1.0,
		hcShaleCutoff: 0.5,
		hcMaxShc: 0.85,
		hcUseFiltrateInCrossplot: true,
		hcUseApparentDensity: false,
		hcAssumeVerticalMd: true,
		hcUseFluidSystems: true,
		fluidTempGrad: 30.0,
		fluidSurfTemp: 25.0,
		fluidPresGrad: 10.2,
		fluidSurfPres: 0.1013,
		fluidGasGravity: 0.65,
		fluidOilApi: 35.0,
		fluidGor: 100.0,
		fluidSalinityPpm: 30000.0,
		hcBuffer: 0.0,
		hcFlagMode: 'strict',
		hcVshTol: 0.05,
		denCorrScope: 'vsh_mismatch',
		denCorrSyncEndpoints: true,
		denCorrRhoMa: 2.65,
		denCorrPhinSh: 0.33,
		denCorrPhidSh: 0.05,
		denCorrMismatchThreshold: 0.15,
		drySandNphi: -0.02,
		drySandRhob: 2.65,
		drySiltNphi: 0.069,
		drySiltRhob: DRY_SILT_RHOB,
		dryClayNphi: 0.33,
		dryClayRhob: 2.7,
		fluidNphi: 1.0,
		fluidRhob: 1.0,
		siltLineAngle: 119.0,
		grClean: 15.0,
		grClay: 115.0,
		minerals: ['QUARTZ', 'CALCITE', 'DOLOMITE', 'SHALE'],
		inputLogs: [],
		phiMax: 0.40,
		linearizePef: false,
		enableCoalFlagging: true,
		coalRhobMax: 2.0,
		coalNphiMin: 0.3,
		coalWindowSize: 41,
		coalTrendFactor: 0.05,
		coalBufferPts: 1,
		coalBridgeGap: 2,
		coalAdaptiveShoulder: true,
		coalExcludeWashout: true,
		coalWashoutDcali: 1.5,
		coalDrhoMax: 0.15,
		coalUseGrGuard: true,
		coalGrMax: 85,
		coalUseRtGuard: true,
		coalRtMin: 5.0,
		coalRtContrastMin: 1.5,
		coalDtcMin: 105,
		enableTightFlagging: false,
		tightMineral: 'CALCITE',
		tightLithoMode: 'replace_matrix',
		tightCementFraction: 0.35,
		tightCementMaxFraction: 0.45,
		tightRhobMin: 2.66,
		tightNphiMax: 0.1,
		tightRhomaaMin: 2.68,
		tightExcludeBadhole: true,
		tightUseGrGuard: true,
		tightGrMax: 75,
		tightUseGrShaleNphi: false,
		tightGrShaleNphiMin: 0.12,
		tightUsePefGuard: false,
		tightPefMin: 2.6,
		tightUseRtGuard: false,
		tightRtMin: 5.0,
		tightUseDtcGuard: false,
		tightDtcMax: 62,
		tightSonicCandidate: false,
		tightRhobSonicMin: 2.52,
		tightBridgeGap: 1,
		tightForceZeroPhi: false,
		tightSonicPoroCap: false,
		mineralPreset: 'standard',
		mineralBounds: {},
		mineralGates: {},
		mineralEndpoints: {},
		toolUncertainties: {},
		sonicModel: 'wyllie',
		gateCoalFlag: false,
		gateTightFlag: false,
		mmActiveZone: null,
		mmZoneConfigs: {},
		badholeTreatment: 'reconstruct',
		badholeRhobMethod: 'auto',
		badholeRhobIncludeNphi: false,
		badholeRhobUseQaqc: true,
		badholeNphiScope: 'severe_only',
		badholeNphiMethod: null,
		badholeNphiDcaliThreshold: 3.5,
		badholeNphiMaxThreshold: 0.45,
		badholeUseEnvCorrInMild: true,
		badholeSpliceMode: 'anchored_taper',
		badholeTaperDepthFt: 3.0,
		badholeInfillMissingNd: true,
		badholeNphiCoupling: 'physics_prior',
		badholeExcludeHcFromCalibration: false,
		badholeExcludeRtInHc: 'auto',
		badholeFitByZone: false,
		useImputedLogs: false,
		applyKerogenCorrection: true,
		fluidDensityMode: 'static',
		fluidDensityUseHoleSections: true,
		fluidDensityMudType: 'WBM',
		fluidDensitySalinityPpm: 30000,
		fluidDensityRmf: 0.5,
		fluidDensityRmfTempC: 25,
		fluidDensityFiltratePrimary: 'rmf',
		fluidDensityObmBase: 0.82,
		fluidDensityRxoCurve: '',
		fluidDensityRtCurve: 'RT',
		fluidDensityFlushExponent: 0.2,
		fluidDensityShrGas: 0.25,
		fluidDensityShrOil: 0.15,
		manualOverrides: []
	});

	tsParams = $state<ThomasStieberParams>({
		enabled: false,
		mode: 'single',
		vshSource: 'auto',
		vclayShaleEndpoint: null,
		activeZone: null,
		zoneParams: {},
		showContextZones: true,
		xplotColorBy: 'gr',
		showOverlay: true,
		excludeCoalBadhole: true,
		useTriaxialRt: true,
		useInPerm: true,
		useInSaturation: true,
		drySandPoro: 0.32,
		dryShalePoro: 0.1,
		rsand: 20.0,
		rvShale: 4.0,
		rhShale: 1.5,
		theta: 0.0
	});

	imputationParams = $state<ImputationParams>({
		method: 'extra_trees',
		neighbors: 5,
		gapScope: 'internal_only',
		maxGapM: 25.0,
		fitScope: 'by_zone',
		excludeBadholeCoal: true,
		excludeRtInHc: 'auto',
		logTransformResistivity: true,
		includeDepthTrend: false,
		tieBoundaries: true,
		taperDepthFt: 3.0,
		includeConditionalTargets: false
	});

	enhanceParams = $state<ResolutionEnhancementParams>({
		useEnhancedLogs: false,
		mode: 'enhance_all',
		method: 'constrained_huber',
		targetFwhm: null,
		nyquistFactor: 2.0,
		lambdaVol: 0.05,
		morozovTau: 1.05,
		huberDeltaMult: 2.0,
		volumeWindow: 3.0,
		noiseCapMult: 3.0
	});

	/** Optional hint to auto-expand a specific Step-2 QAQC panel when jumping from another step. */
	qaqcFocusSection = $state<'badhole-recon' | 'badhole-flag' | null>(null);

	badholeParams = $state<BadholeFlaggingParams>({
		useCali: true,
		caliThreshold: 2.0,
		undergaugeThold: 0.0,
		useHoleSections: true,
		autoBitsize: true,
		bitsizeDefault: 8.5,
		useDrho: true,
		drhoThreshold: 0.15,
		drhoNegThreshold: 0.10,
		useRhobNphi: false,
		rhobMin: 1.95,
		rhobMax: 2.95,
		nphiMax: 0.45,
		excludeCoal: true,
		useRugosity: false,
		rugosityWindow: 21,
		rhobTrendFactor: 0.05,
		caliSpikeThreshold: 0.5,
		caliDerivThreshold: 0.0,
		useRhobDtc: false,
		rhobDtcThreshold: 0.15,
		rhobDtcGasGuard: true,
		rhobDtcSaltGuard: true,
		rhobDtcMinRun: 2,
		useOvality: false,
		ovalityThreshold: 1.5,
		useCorroborated: false,
		bufferPts: 0,
		bridgeGap: 0
	});

	badholeRhobParams = $state<BadholeRhobReconstructParams>({
		method: 'auto',
		includeNphi: false,
		ridgeAlpha: 1.0,
		syncEndpoints: true,
		rhoMa: 2.65,
		phinSh: 0.33,
		phidSh: 0.05,
		rhoWater: 1.0,
		excludeCoal: true,
		nphiScope: 'severe_only',
		nphiMethod: null,
		nphiDcaliThreshold: 3.5,
		nphiMaxThreshold: 0.45,
		useEnvCorrInMild: true,
		dtcScope: 'off',
		dtcMethod: 'auto',
		dtcDcaliThreshold: 4.5,
		dtsScope: 'off',
		dtsMethod: 'auto',
		dtsDcaliThreshold: 2.5,
		featherPts: 0,
		spliceMode: 'anchored_taper',
		taperDepthFt: 3.0,
		infillMissingNd: true,
		nphiCoupling: 'physics_prior',
		excludeHcFromCalibration: false,
		excludeRtInHc: 'auto',
		fitByZone: false
	});

	saturationParams = $state<SaturationModelParams>({
		method: 'archie',
		rwMode: 'salinity_temp',
		measSystem: 'metric',
		waterSalinity: 35000,
		useFluidSystems: true,
		fluidFallbackMode: 'default',
		useFptTemp: true,
		rwPickett: 0.08,
		a: 1.0,
		m: 2.0,
		n: 2.0,
		useZoneElectrical: true,
		electricalFallbackMode: 'auto',
		mCurve: '',
		tempGradient: 30.0,
		surfaceTemp: 25.0,
		bMethod: 'waxman_smits',
		qvMethod: 'cec',
		cecClay: 0.1,
		rhoDryClay: 2.71,
		bqvFitMode: 'auto',
		bqvManualSlope: 0.1,
		bqvManualIntercept: 0,
		bqvReferenceDepth: null,
		bqvIntervalMode: 'selection',
		bqvSelectedZone: null,
		bqvTopDepth: null,
		bqvBottomDepth: null,
		bqvPinnedIndices: null,
		bqvAppliedSlope: null,
		bqvAppliedRefDepth: null,
		bqvAppliedRhoClay: null,
		bqvBelowFwlOnly: true,
		rsh: 2.0,
		swbMode: 'phie_phit',
		swb: 0.2,
		rwbMode: 'shale',
		rwb: 0.1,
		fwl: 0,
		fluidTypingMethod: 'neutron_density',
		gasCrossoverCutoff: 0.04,
		rhoHcCutoff: 0.40,
		vpVsCutoff: 1.60,
		mudGasMinTotal: 0,
		mudGasSource: 'auto',
		mudGasPeakWindowM: 5.0,
		swPayCutoff: 0.65,
		phitCutoff: 0.05,
		vshCutoff: 0.50,
		enforceSegregation: true,
		allowUnconfirmed: true,
		enforceSwbFloor: true,
		excludeSourceRockPay: true,
		flushExponent: 0.2,
		rxoCurve: '',
		waterLegIntervalMode: 'zone',
		waterLegSelectedZone: null,
		waterLegTopDepth: null,
		waterLegBottomDepth: null,
		waterLegMethod: 'archie',
		waterLegVshCutoff: 0.30,
		waterLegCalibratedM: null,
		waterLegFitSlope: null,
		waterLegFitIntercept: null,
		continuousMModel: 'calibrated',
		applyContinuousM: false,
		bypassManualOverrides: false,
		manualOverrides: []
	});

	scalParams = $state<ScalModelParams>({
		model: 'let',
		swirr: 0.15,
		swcr: null,
		sor: 0.2,
		krw_max: 0.45,
		kro_max: 0.9,
		nw: 2.5,
		no: 2.5,
		lam: 2.0,
		lw: 2.0,
		ew: 1.5,
		tw: 2.0,
		lo: 2.0,
		eo: 1.5,
		to: 2.0,
		sgc: 0.05,
		sorg: 0.15,
		sgr: 0.2,
		krg_max: 0.85,
		krog_max: 0.9,
		ng: 2.5,
		nog: 2.5,
		lg: 2.0,
		eg: 1.5,
		tg: 2.0,
		log: 2.0,
		eog: 1.5,
		tog: 2.0,
		mu_w: 0.5,
		mu_o: 1.5,
		mu_g: 0.02,
		pc_entry: 1.5,
		pc_exponent: 2.0,
		pc_max: 50.0,
		allow_negative_pc: false,
		skj_cw: 2.0,
		skj_aw: 0.5,
		skj_co: -1.5,
		skj_ao: 0.5,
		pcog_entry: 0.5,
		pcog_exponent: 1.5,
		pcog_max: 35.0,
		ift_og: 20.0,
		theta_og: 0.0,
		n_points: 25,
		core_lithology: 'sandstone',
		net_confining_stress: 3500,
		use_log_stress_profile: false,
		stress_tvd_curve: 'TVD',
		stress_rhob_curve: 'RHOB',
		stress_dtc_curve: 'DTC',
		stress_dts_curve: 'DTS',
		stress_depth_unit: 'm',
		stress_pore_pressure_gradient: 1.42,
		stress_biot_coefficient: 1.0,
		stress_poisson_ratio: 0.25,
		mean_pore_pressure: 45,
		compaction_coeff: 6e-6,
		perm_compaction_coeff: 3e-5,
		klinkenberg_method: 'jones',
		core_corrected: false,
		core_poro_amb_mean: null,
		core_poro_res_mean: null,
		core_perm_air_mean: null,
		core_perm_liq_mean: null,
		pc_lab_input: 25.0,
		ift_lab: 480.0,
		theta_lab: 140.0,
		ift_res: 30.0,
		theta_res: 30.0,
		pc_res_output: null,
		pc_scale_factor: null,
		pc_scaling_applied: false,
		gd_enabled: false,
				gd_mode: 'multivariate',
		gd_driver_col: 'CGR',
				gd_driver_cols: ['CGR', 'GR', 'RHOB', 'NPHI'],
				gd_plot_driver_col: null,
				gd_coef: [],
				gd_native_slopes: [],
				gd_center: [],
				gd_scale: [],
				gd_intercept: null,
				gd_alpha: 1.0,
				gd_robust: true,
				gd_vif: {},
				gd_breusch_pagan_p: null,
				gd_resid_mad: null,
		gd_rho_ma_clean: 2.65,
		gd_k: 0.0,
		gd_driver_clean: 0.0,
		gd_rho_ma_min: 2.55,
		gd_rho_ma_max: 3.0,
		gd_r2: null,
		gd_rmse: null,
		gd_count: null,
		gd_calibrated: false
	});

	scalResult = $state<ScalComputedResult | null>(null);

	envCorrParams = $state<EnvCorrectionParams>({
		useEnvCorrected: true,
		confidenceWeighting: true,
		useHoleSections: true,
		bitsizeDefault: 8.5,
		mudWeight: 9.5,
		surfaceTemp: 77.0,
		tempGrad: 1.64592,
		salinityPpm: 30000.0,
		toolType: 'WL',
		mudType: 'WBM',
		resTool: 'auto',
		depthUnit: 'auto',
		offshore: false,
		waterDepth: 0,
		seabedTempC: 4.0,
		rmf: 0,
		rmfTempC: 25.0,
		rm: 0,
		rmTempC: 25.0,
		kclPct: 0,
		barite: false,
		overrideTemp: false,
		drhoLimit: 0.15,
		standoffIn: 0,
		grRefHoleIn: 0,
		nphiMatrixFrom: 'none',
		nphiMatrixTo: 'none',
		skipCurves: [],
		formationSalinityPpm: 35000,
		useFluidSystems: true,
		rhoMudcake: 1.5,
		washoutThold: 2.0
	});

	permParams = $state<PermModelParams>({
		method: 'choo',
		m: 2.0,
		A: 1000000,
		B: 3.0,
		C: 1.78,
		autoB: false,
		useContinuousM: false,
		chooPrefactorSource: 'A',
		rgUm: 200.0,
		rgCurve: '',
		rgCurveUnit: 'um',
		rgCurveIsDiameter: false,
		rgFallback: 'constant',
		cClay: 6.0,
		cSilt: 3.0,
		s: 0.01,
		timurA: 0.136,
		timurB: 4.4,
		timurC: 2.0,
		coatesA: 1.0,
		coatesB: 2.0,
		coatesC: 2.0,
		tixierC: 250.0,
		mbFluid: 'oil',
		mbC: 250.0,
		mbmC: 100.0,
		swirr: 0.2,
		swirrMode: 'buckles',
		swirrCurve: '',
		swirrFallback: 'constant',
		swirrBasis: 'auto',
		bvwIrr: 0.04,
		enforceSwbFloor: true,
		saveSwirrCurve: true,
		useMatrixPorosity: false,
		clampPerm: true,
		permMin: 0.0001,
		permMax: 100000
	});

	tocParams = $state<TocModelParams>({
		resCurve: 'RD',
		poroCurve: 'DT',
		porosityType: 'sonic',
		rBaseline: 2.0,
		poroBaseline: 80.0,
		scalingCoeff: null,
		maturityMode: 'lom',
		lom: 10.5,
		ro: 0.8,
		tocBaseline: 0.8,
		clampNegative: true
	});

	/** Per-basis cutoff memory so switching between PHIT/SWT and PHIE/SWE preserves basis-appropriate cutoffs. */
	resSumCutoffsByBasis: Record<'total' | 'effective', { phitMin: number; swtMax: number }> = {
		total: { phitMin: 0.08, swtMax: 0.75 },
		effective: { phitMin: 0.05, swtMax: 0.75 }
	};
	mwVolCutoffsByBasis: Record<'total' | 'effective', { phitMin: number; swtMax: number }> = {
		total: { phitMin: 0.08, swtMax: 0.75 },
		effective: { phitMin: 0.05, swtMax: 0.75 }
	};

	setSatBasis(nextBasis: 'effective' | 'total') {
		const prev = this.resSumParams.satBasis;
		if (prev !== nextBasis) {
			this.resSumCutoffsByBasis[prev] = {
				phitMin: this.resSumParams.phitMin,
				swtMax: this.resSumParams.swtMax
			};
			this.mwVolCutoffsByBasis[prev] = {
				phitMin: this.multiWellVolumetrics.phitMin,
				swtMax: this.multiWellVolumetrics.swtMax
			};
			this.resSumParams.satBasis = nextBasis;
			const nextRs = this.resSumCutoffsByBasis[nextBasis];
			this.resSumParams.phitMin = nextRs.phitMin;
			this.resSumParams.swtMax = nextRs.swtMax;
			const nextMv = this.mwVolCutoffsByBasis[nextBasis];
			this.multiWellVolumetrics.phitMin = nextMv.phitMin;
			this.multiWellVolumetrics.swtMax = nextMv.swtMax;
		}
		this.corePoroCurve = nextBasis === 'effective' ? 'PHIE' : 'PHIT';
	}

	resSumParams = $state<ResSumParams>({
		satBasis: 'total',
		vshMax: 0.4,
		phitMin: 0.08,
		swtMax: 0.75,
		permSource: 'auto',
		applyPermCutoff: false,
		permMin: 1.0,
		includeUpscaling: true,
		byZone: false,
		cellSize: 2.0,
		permMethod: 'geometric',
		omega: 0.33,
		includeUncertainty: false,
		nSamples: 200,
		uncMetric: 'hcpv',
		uncRwRelPct: 20,
		uncMHalf: 0.15,
		uncNHalf: 0.15,
		uncRhoMaHalf: 0.03,
		uncRhoShHalf: 0.06
	});

	multiWellVolumetrics = $state<MultiWellVolumetricsState>({
		mode: 'area',
		computeOil: true,
		computeGas: true,
		contactSource: 'inherit',
		reservoirType: 'auto',
		owc: -2500,
		goc: -2400,
		gwc: -2500,
		contactsByZone: {},
		saturationMethod: 'log_average',
		permSource: 'auto',
		fwlUncertainty: 5.0,
		crestDepth: null,
		hypsometryModel: 'structural_dome',
		shfA: 0.35,
		shfB: -0.45,
		shfSwirr: 0.12,
		vshMax: 0.4,
		phitMin: 0.05,
		swtMax: 0.8,
		nSamples: 5000,
		seed: 42,
		activeTab: 'exceedance',
		rightTab: 'crossplot',
		selectedZone: 'ALL',
		fluidMetric: 'oil',
		zoneConfigs: {
			ALL: { ...DEFAULT_VOLUMETRIC_ZONE_CONFIG }
		}
	});

	// FDP Petrophysical Report Generation Workbench State
	reportConfig = $state<ReportConfigParams>({
		reportType: 'FDP_FULL',
		reportTitle: 'Field Development Plan (FDP) Petrophysical Evaluation Report',
		author: 'Petrophysics Team',
		company: 'Subsurface Asset Team',
		fieldName: '',
		includeAiSummary: true,
		cutoffs: { vsh: 0.4, phie: 0.08, sw: 0.65 },
		sections: [
			{
				section_id: 'exec_summary',
				title: '1. Executive Summary',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'data_inventory',
				title: '2. Well & Data Inventory',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'qaqc',
				title: '3. Log QAQC & Conditioning',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'litho_poro',
				title: '4. Lithology & Porosity Evaluation',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'rock_perm',
				title: '5. Rock Typing & Permeability Modeling',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'saturation',
				title: '6. Water Saturation & Fluid Contacts',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'shf_scal',
				title: '7. Saturation Height Function (SHF) & SCAL',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'ressum_uncert',
				title: '8. Reservoir Summary (Net Pay) & Uncertainty',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'upscaling',
				title: '9. Geocellular Model Handover & Upscaling',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'gate_checks',
				title: '10. Petrophysical QA/QC Gate-Check & Audit Log',
				enabled: true,
				include_plots: false,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'appendix_cpi',
				title: 'Appendix A: Composite Petrophysical Evaluation Logs (CPI)',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			}
		]
	});

	// Single-Well CPI Dossier Configuration (7 chapters including QA/QC Gate-Check Audit)
	singleWellReportConfig = $state<ReportConfigParams>({
		reportType: 'SINGLE_WELL_CPI',
		reportTitle: 'Single-Well Petrophysical CPI & Evaluation Dossier',
		author: 'Petrophysics Team',
		company: 'Subsurface Asset Team',
		fieldName: '',
		includeAiSummary: true,
		cutoffs: { vsh: 0.4, phie: 0.08, sw: 0.65 },
		sections: [
			{
				section_id: 'exec_summary',
				title: '1. Well Evaluation Summary',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'qaqc',
				title: '2. Borehole QA/QC & Log Conditioning',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'litho_poro',
				title: '3. Lithology, Porosity & Core Parity',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'saturation',
				title: '4. Water Saturation & Fluid Contacts',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'ressum_uncert',
				title: '5. Zonal Net Pay Summary & Cutoffs',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'appendix_cpi',
				title: '6. 6-Track Composite CPI Log',
				enabled: true,
				include_plots: true,
				include_tables: true,
				custom_notes: ''
			},
			{
				section_id: 'gate_checks',
				title: '7. QA/QC Gate-Check & Peer-Review Audit Log',
				enabled: true,
				include_plots: false,
				include_tables: true,
				custom_notes: ''
			}
		]
	});

	singleWellReport = $state<ActiveReportState | null>(null);
	multiWellReport = $state<ActiveReportState | null>(null);

	get activeReport(): ActiveReportState | null {
		return this.scope === 'single-well' ? this.singleWellReport : this.multiWellReport;
	}

	set activeReport(val: ActiveReportState | null) {
		if (this.scope === 'single-well') {
			this.singleWellReport = val;
		} else {
			this.multiWellReport = val;
		}
	}

	reportViewMode = $state<'preview' | 'markdown' | 'split'>('preview');
	selectedReportSectionId = $state<string>('exec_summary');
	isGeneratingReport = $state<boolean>(false);

	clearFilters() {
		this.depthFilter = null;
		this.selectedZones = [];
		this.selectedZoneKeys = [];
		this.selectedZoneKeysWellId = null;
		this.selectedBlocks = [];
		this.selectedPressureSystems = [];
		this.brushedDepthIndices = new Set();
		this.useBrushedCalculationFilter = false;
	}

	setBrushedIndices(indices: number[]) {
		this.brushedDepthIndices = new Set(indices);
		if (this.brushedDepthIndices.size === 0) {
			this.useBrushedCalculationFilter = false;
		} else if (this.scope === 'single-well') {
			// Selecting an interval implies the user wants calculations scoped to it,
			// so turn "Apply to selection" on by default. They can still opt out.
			this.useBrushedCalculationFilter = true;
		}
	}

	panToDepth(
		depth: number,
		opts?: { index?: DepthIndexKind; label?: string; pulse?: boolean }
	) {
		if (!Number.isFinite(depth)) return;
		this.depthNavSeq += 1;
		this.depthNavRequest = {
			seq: this.depthNavSeq,
			kind: 'point',
			mode: 'pan',
			depth,
			index: opts?.index ?? 'MD',
			label: opts?.label,
			pulse: opts?.pulse ?? true
		};
		if ((opts?.index ?? 'MD') === 'MD') {
			this.cursorDepth = depth;
		}
	}

	locateDepth(
		depth: number,
		opts?: { index?: DepthIndexKind; label?: string; pulse?: boolean; tight?: boolean }
	) {
		if (!Number.isFinite(depth)) return;
		this.depthNavSeq += 1;
		this.depthNavRequest = {
			seq: this.depthNavSeq,
			kind: 'point',
			mode: opts?.tight ? 'zoom' : 'locate',
			depth,
			index: opts?.index ?? 'MD',
			label: opts?.label,
			pulse: opts?.pulse ?? true
		};
		if ((opts?.index ?? 'MD') === 'MD') {
			this.cursorDepth = depth;
		}
	}

	scrollToDepth(
		depth: number,
		opts?: { index?: DepthIndexKind; label?: string; mode?: DepthNavMode; pulse?: boolean }
	) {
		if (!Number.isFinite(depth)) return;
		this.depthNavSeq += 1;
		this.depthNavRequest = {
			seq: this.depthNavSeq,
			kind: 'point',
			mode: opts?.mode ?? 'locate',
			depth,
			index: opts?.index ?? 'MD',
			label: opts?.label,
			pulse: opts?.pulse ?? true
		};
		if ((opts?.index ?? 'MD') === 'MD') {
			this.cursorDepth = depth;
		}
	}

	zoomToDepthInterval(
		top: number,
		bottom: number,
		opts?: { index?: DepthIndexKind; label?: string; pulse?: boolean }
	) {
		if (!Number.isFinite(top) || !Number.isFinite(bottom)) return;
		const t = Math.min(top, bottom);
		const b = Math.max(top, bottom);
		this.depthNavSeq += 1;
		this.depthNavRequest = {
			seq: this.depthNavSeq,
			kind: 'interval',
			mode: 'zoom',
			depth: (t + b) / 2,
			top: t,
			bottom: b,
			index: opts?.index ?? 'MD',
			label: opts?.label,
			pulse: opts?.pulse ?? true
		};
		if ((opts?.index ?? 'MD') === 'MD') {
			this.cursorDepth = (t + b) / 2;
		}
	}

	setFocusedTableDepth(target: RowDepthTarget | null) {
		this.focusedTableDepth = target;
	}

	startCoreTiePick() {
		this.coreTiePick = {
			...this.coreTiePick,
			active: true,
			step: 'core',
			pendingCoreRawDepth: null,
			pendingCoreDisplayDepth: null,
			pendingPlugLabel: null,
			pendingPlugSource: null,
			pendingDotXPct: null,
			editingIdx: null,
			editingField: null,
			showTieOverlay: true
		};
	}

	startCoreTieRepick(idx: number, field: 'coreDepth' | 'logDepth') {
		this.coreTiePick = {
			...this.coreTiePick,
			active: true,
			step: field === 'coreDepth' ? 'core' : 'log',
			pendingCoreRawDepth: null,
			pendingCoreDisplayDepth: null,
			pendingPlugLabel: null,
			pendingPlugSource: null,
			pendingDotXPct: null,
			editingIdx: idx,
			editingField: field,
			showTieOverlay: true
		};
	}

	cancelCoreTiePick() {
		if (
			!this.coreTiePick.active &&
			this.coreTiePick.pendingCoreRawDepth === null &&
			this.coreTiePick.editingIdx === null
		) {
			return;
		}
		this.coreTiePick = {
			...this.coreTiePick,
			active: false,
			step: 'core',
			pendingCoreRawDepth: null,
			pendingCoreDisplayDepth: null,
			pendingPlugLabel: null,
			pendingPlugSource: null,
			pendingDotXPct: null,
			editingIdx: null,
			editingField: null
		};
	}

	setCoreTieHovered(idx: number | null) {
		if (this.coreTiePick.hoveredIdx === idx) return;
		this.coreTiePick = { ...this.coreTiePick, hoveredIdx: idx };
	}

	updateSiltEndpointFromAngle() {
		const [siltNphi, siltRhob] = computeSiltIntersection(
			[this.lithoParams.fluidNphi, this.lithoParams.fluidRhob],
			this.lithoParams.siltLineAngle
		);
		this.lithoParams.drySiltNphi = Number(siltNphi.toFixed(3));
		this.lithoParams.drySiltRhob = Number(siltRhob.toFixed(3));
	}

	expandAllSections() {
		this.sectionFocusMode = false;
		this.sectionBulkAction = {
			type: 'expand-all',
			seq: this.sectionBulkAction.seq + 1
		};
	}

	collapseAllSections() {
		this.focusedSectionTitle = null;
		this.sectionBulkAction = {
			type: 'collapse-all',
			seq: this.sectionBulkAction.seq + 1
		};
	}

	toggleFocusMode() {
		this.sectionFocusMode = !this.sectionFocusMode;
		if (this.sectionFocusMode) {
			this.sectionBulkAction = {
				type: 'focus',
				seq: this.sectionBulkAction.seq + 1
			};
		}
	}

	triggerSectionFocus(title: string) {
		this.focusedSectionTitle = title;
		this.sectionBulkAction = {
			type: 'focus',
			seq: this.sectionBulkAction.seq + 1
		};
	}

	/** Per-well cache of saturation manual overrides so they are strictly well-specific and isolated. */
	wellManualOverrides = $state<Record<string, FluidSwtOverride[]>>({});

	getWellManualOverrides(wellName?: string | null): FluidSwtOverride[] {
		if (!wellName) return [];
		const list = this.wellManualOverrides[wellName];
		return Array.isArray(list) ? normalizeAndSortOverrides(JSON.parse(JSON.stringify(list))) : [];
	}

	setWellManualOverrides(wellName: string, overrides: FluidSwtOverride[]) {
		if (!wellName) return;
		this.wellManualOverrides[wellName] = normalizeAndSortOverrides(
			JSON.parse(JSON.stringify(overrides ?? []))
		);
	}

	/** Per-well cache of lithology & porosity manual overrides so they are strictly well-specific and isolated. */
	wellLithoManualOverrides = $state<Record<string, LithoOverride[]>>({});
	pendingLithoQuickFlag = $state<LithoQuickFlagRequest | null>(null);

	requestLithoQuickFlag(req: Omit<LithoQuickFlagRequest, 'nonce'>) {
		this.pendingLithoQuickFlag = {
			...req,
			nonce: Date.now() + Math.random()
		};
	}

	clearPendingLithoQuickFlag() {
		this.pendingLithoQuickFlag = null;
	}

	getWellLithoManualOverrides(wellName?: string | null): LithoOverride[] {
		if (!wellName) return [];
		const list = this.wellLithoManualOverrides[wellName];
		return Array.isArray(list) ? normalizeAndSortOverrides(JSON.parse(JSON.stringify(list))) : [];
	}

	setWellLithoManualOverrides(wellName: string, overrides: LithoOverride[]) {
		if (!wellName) return;
		this.wellLithoManualOverrides[wellName] = normalizeAndSortOverrides(
			JSON.parse(JSON.stringify(overrides ?? []))
		);
	}
}

export const workbench = new WorkbenchState();
