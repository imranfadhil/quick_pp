import { API_BASE, api, authHeaders, deleteFluidContacts, deleteJson, deleteProjectModuleParams, fetchProjectCalcRunsSilent, getElectricalZones, getFluidSystems, getJson, patchJson, postJson, recordProjectCalcRun, updateProjectBasis, type ElectricalZone, type FluidSystem } from '$lib/api/client';
import {
	normalizeProvenanceModuleKey,
	type CalculationProvenanceEnvelope
} from '$lib/utils/provenanceHelpers';
import { normalizeSatBasis, satBasisCurves, type SatBasis } from '$lib/utils/satBasis';
import type {
	FieldZoneInventorySummary,
	ProjectSummaryResponse,
	WellSummaryItem,
	ZoneAncillarySummary
} from '$lib/api/schema';
import { appStatus } from './status.svelte';
import { wellData } from './wellData.svelte';
import { workbench, type MultiWellVolumetricResult } from './workbench.svelte';
import { assignKnown, clone } from './moduleParams.svelte';
import {
	normalizedScalSaturation,
	resolvePlugLabAndResPc,
	type ScalFluidSystem
} from '$lib/utils/poreThroat';
import {
	buildOrderedZones,
	collectTopMetadataValues,
	deriveCompartmentGroupsFromTops,
	topMatchesBlockSystemFilter,
	type OrderedZoneItem,
	type TopMetadataSummary,
	type TopsDerivedCompartmentGroup
} from '$lib/utils/zoneFilter';
import {
	DEFAULT_SECTION_WELL_CAP,
	loadSavedSectionWells,
	resolveInitialSectionWells,
	saveSectionWells,
	type HighResSliceEntry,
	type WellSectionPreset,
	type WellSectionQaqcLens,
	type WellSectionResult,
	type WellSectionWellData
} from '$lib/utils/multiWellSection';
import {
	isProjectParamModuleKey,
	PROJECT_PARAM_MODULE_KEYS,
	projectParams,
	resolveMatchingProjectParamsEntry,
	zoneSelectionKey,
	zoneSelectionLabel,
	type ProjectModuleParamsMap,
	type ProjectParamModuleKey,
	type ProjectParamsSnapshot
} from './projectParams.svelte';

export interface MultiWellQaqcParams {
	normMethod: 'quantile' | 'histogram';
	normByZone: boolean;
	normKeyWell: string;
	normLowQ: number;
	normHighQ: number;
	normExcludeBadhole: boolean;
	normLogs: string[];
	outerLimitFill: boolean;
	batchScaleFactor: number;
	batchOffset: number;
	envUseHoleSections: boolean;
	envOverrideHeaders: boolean;
	envToolType: 'WL' | 'LWD';
	envMudType: 'WBM' | 'OBM' | 'SBM';
	envResTool: 'auto' | 'induction' | 'laterolog' | 'propagation';
	envBitsize: number;
	envMudWeight: number;
	envSurfaceTemp: number;
	envTempGrad: number;
	envSalinity: number;
	envKclPct: number;
	envBarite: boolean;
	envSkipCurves: string[];
	envRhoMudcake: number;
	badhole: {
		useCali: boolean;
		caliThreshold: number;
		autoBitsize: boolean;
		bitsizeDefault: number;
		useDrho: boolean;
		drhoThreshold: number;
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
	};
}

export type ShfFluidSystemMode = 'auto' | 'oil' | 'gas' | 'gas_oil_water';

export interface ShfMdtPrior {
	fwl: number;
	p10?: number;
	p90?: number;
	tolerance?: number;
	source?: string;
}

export interface ShfZoneGroup {
	id: string;
	name: string;
	zones: string[];
	fault_block?: string | null;
	pressure_system?: string | null;
}

export interface ShfOptimizerParams {
	optLoss: 'rmse' | 'mae' | 'huber' | 'bvw' | 'bvo';
	solvePerZone: boolean;
	useMdtPrior: boolean;
	mdtFwl: number;
	mdtTolerance?: number | null;
	mdtWeight: number;
	poreVolumeWeighted: boolean;
	equalWellWeights: boolean;
	payWeighted?: boolean;
	iterativePseudoJ?: boolean;
}

export interface MlTrainerParams {
	architecture: 'clastic' | 'carbonate';
	suiteKey: string;
	suiteLabel: string;
	selectedWells: string[];
	excludeCoal: boolean;
	excludeTight: boolean;
	excludeBadHole: boolean;
	selectedRockFlags: number[];
	conformalAlpha: number;
	testSize: number;
	nEstimators: number;
	maxDepth: number;
}

const ROCK_TYPING_PARAM_KEYS = [
	'drtDataSource',
	'drtLogPoroCurve',
	'drtMethod',
	'fziCutoffs',
	'winlandCutoffs',
	'luciaCutoffs',
	'vshaleCutoffs',
	'drtVshCurve',
	'drtPropagateVshToLogs',
	'rockTypingColorBy',
	'neudenSandNphi',
	'neudenSandRhob',
	'neudenShaleNphi',
	'neudenShaleRhob',
	'drtCutoffMethod',
	'drtAutoK',
	'drtGmmCriterion',
	'drtMaxClusters',
	'useInterparticlePorosity',
	'luciaVuggyOverride',
	'phiSecCutoff',
	'dtMatrix',
	'dtFluid',
	'drtPropagationMode',
	'drtPropagateFocusedOnly',
	'drtSelectedSavedModelKey',
	'drtIncludeNonReservoir',
	'drtNonResPhitCutoff',
	'drtNonResVshCutoff',
	'drtNonResPermCutoff',
	'drtExcludeBadholeCore',
	'drtExcludePoroMismatch',
	'drtPoroMismatchCurve',
	'drtPoroMismatchThreshold',
	'faciesRankMap',
	'faciesAutoRankBy',
	'saveCoreFaciesCode'
] as const;

const RT_CLASSIFIER_PARAM_KEYS = [
	'drtClassifierModel',
	'drtSelectedFeatures',
	'drtIncludePef',
	'drtIncludeVdl',
	'drtClassifierTestSize',
	'drtPropagationMode',
	'drtPropagateFocusedOnly',
	'drtSelectedSavedModelKey',
	'drtIncludeNonReservoir',
	'drtNonResPhitCutoff',
	'drtNonResVshCutoff',
	'drtNonResPermCutoff',
	'drtExcludeBadholeCore',
	'drtExcludePoroMismatch',
	'drtPoroMismatchCurve',
	'drtPoroMismatchThreshold',
	'faciesRankMap',
	'faciesAutoRankBy',
	'saveCoreFaciesCode'
] as const;

export interface CoreParityLagPoint {
	lag_m: number;
	rmse: number | null;
	unbiased_rmse: number | null;
	pearson_r: number | null;
	ccc: number | null;
	count: number;
}

export interface CoreParityLagInfo {
	evaluated: boolean;
	best_lag_m: number;
	zero_lag_rmse: number | null;
	best_rmse: number | null;
	zero_lag_unbiased_rmse: number | null;
	best_unbiased_rmse: number | null;
	rmse_reduction_pct: number;
	zero_lag_r: number | null;
	best_r: number | null;
	r_gain: number;
	zero_lag_ccc: number | null;
	best_ccc: number | null;
	overlap_count: number;
	contrast_pct?: number;
	confidence: 'high' | 'medium' | 'low';
	profile: CoreParityLagPoint[];
}

export interface CoreParityRunLag {
	run_index: number;
	label: string;
	top_depth: number;
	bottom_depth: number;
	plug_count: number;
	evaluated: boolean;
	best_lag_m: number;
	rmse_reduction_pct: number;
	r_gain: number;
	confidence: 'high' | 'medium' | 'low';
}

export interface CoreParityDiagnosis {
	status: 'ALIGNED' | 'REVIEW' | 'MISALIGNED' | 'LOW_N' | 'NO_DATA';
	primary_diagnosis: string;
	diagnosis_label: string;
	recommended_action: string;
	sub_hints: string[];
}

export interface CoreParityCell {
	well_name: string;
	zone: string;
	top_depth: number | null;
	bottom_depth: number | null;
	poro: {
		curve: string;
		count: number;
		total_count: number;
		excluded_count: number;
		rmse: number | null;
		unbiased_rmse: number | null;
		mae: number | null;
		bias: number | null;
		bias_mse_pct: number | null;
		r2: number | null;
		ccc: number | null;
		pearson_r: number | null;
		std_core: number | null;
		narrow_range: boolean;
		within_2pu_pct: number | null;
		slope: number;
		intercept: number;
		rma_slope: number;
		median_err: number | null;
		p25_err: number | null;
		p75_err: number | null;
		iqr_err: number | null;
		mean_core: number | null;
		mean_log: number | null;
	};
	alt_poro: {
		curve: string;
		count: number;
		rmse: number | null;
		bias: number | null;
		ccc: number | null;
		within_2pu_pct: number | null;
	};
	perm: {
		curve: string;
		count: number;
		total_count: number;
		excluded_count: number;
		log10_rmse: number | null;
		unbiased_log10_rmse: number | null;
		log10_mae: number | null;
		log10_bias: number | null;
		factor_error: number | null;
		bias_factor: number | null;
		r2: number | null;
		ccc: number | null;
		within_half_dec_pct: number | null;
		within_one_dec_pct: number | null;
		p25_err: number | null;
		median_err: number | null;
		p75_err: number | null;
	};
	cgd: {
		count: number;
		mean_cgd: number | null;
		mean_rho_ma: number | null;
		bias_gcc: number | null;
		rmse_gcc: number | null;
		implied_phi_bias_pu: number | null;
	};
	diagnosis: CoreParityDiagnosis;
	perm_diagnosis: CoreParityDiagnosis;
	lag: CoreParityLagInfo | null;
	core_runs: CoreParityRunLag[];
	provenance: {
		shift_applied: boolean;
		applied_shift_m: number;
		overburden_applied: boolean;
		drying_method: string | null;
		shoulder_plug_pct: number;
	};
}

export interface KhParityQualityNote {
	code: string;
	category?: string;
	severity: 'info' | 'warning' | 'critical';
	title: string;
	detail: string;
	remediation: string;
}

export interface KhParitySubInterval {
	top: number;
	bottom: number;
	gross_thickness: number;
	gross_thickness_md: number;
	net_thickness: number | null;
	kh_log: number | null;
	kh_log_gross: number | null;
	kh_log_net: number | null;
	kh_share: number | null;
}

export interface KhParityTestRow {
	test_key: string;
	well_name: string;
	perm_curve: string;
	alt_perm_curve: string | null;
	alt_kh_log: number | null;
	alt_ratio: number | null;
	zone: string;
	zone_display?: string;
	zones_spanned: string[];
	name: string | null;
	top: number;
	bottom: number;
	interval_count: number;
	is_commingled: boolean;
	dominant_kh_share: number | null;
	envelope_thickness: number;
	thickness_basis: 'TVD' | 'MD';
	kh_basis: 'absolute' | 'effective_kr';
	kr_source: string;
	mean_kr_applied: number | null;
	tvd_md_ratio: number | null;
	intervals: KhParitySubInterval[];
	test_type: string | null;
	test_date: string | null;
	test_quality: string;
	fluid_type: string | null;
	q_oil: number | null;
	q_gas: number | null;
	q_water: number | null;
	water_cut_frac: number | null;
	gor_scf_stb: number | null;
	is_multiphase: boolean;
	skin: number | null;
	h_reported: number | null;
	mean_sw: number | null;
	perm_coverage_pct: number | null;
	badhole_pct: number | null;
	partial_penetration_ratio: number | null;
	kh_dst: number | null;
	kh_source: 'REPORTED' | 'K_X_H' | 'ESTIMATED' | null;
	kh_log: number | null;
	kh_log_abs: number | null;
	kh_log_gross: number | null;
	kh_log_net: number | null;
	basis: 'NET' | 'GROSS';
	gross_thickness: number;
	gross_thickness_md: number;
	net_thickness: number | null;
	ntg: number | null;
	ratio: number | null;
	ratio_abs: number | null;
	ratio_gross?: number | null;
	ratio_net?: number | null;
	dst_to_core_ratio?: number | null;
	log10_residual: number | null;
	multiplier: number | null;
	usable: boolean;
	confidence: 'HIGH' | 'MEDIUM' | 'LOW' | 'EXCLUDED';
	confidence_reasons: string[];
	diagnosis: string;
	quality_notes: KhParityQualityNote[];
	warnings: string[];
	kh_core: number | null;
	kh_log_cored: number | null;
	core_to_log_ratio: number | null;
	kh_mdt: number | null;
	mdt_to_log_ratio: number | null;
}

export interface KhParitySummaryStats {
	n_tests_total: number;
	n_tests_usable: number;
	n_tests_high_med: number;
	n_tests_in_stats: number;
	n_tests_excluded: number;
	used_low_confidence_fallback: boolean;
	geom_mean_ratio: number | null;
	median_ratio: number | null;
	min_ratio: number | null;
	max_ratio: number | null;
	log10_bias: number | null;
	log10_rmse: number | null;
	factor_error: number | null;
	pct_within_2x: number | null;
	pct_within_half_dec: number | null;
	recommended_multiplier: number | null;
	multiplier_confidence: 'HIGH' | 'MEDIUM' | 'LOW' | 'NONE';
}

export interface KhParityZoneSummary extends KhParitySummaryStats {
	zone: string;
	wells: string[];
}

export interface MultiWellKhParityResult {
	tests: KhParityTestRow[];
	zone_summaries: KhParityZoneSummary[];
	field_summary: KhParitySummaryStats;
	field_summary_all?: KhParitySummaryStats;
	field_quality_notes: KhParityQualityNote[];
	wells_evaluated: string[];
	wells_with_tests: string[];
	well_attrition?: {
		n_evaluated: number;
		n_with_tests: number;
		n_perfs_no_kh: number;
		n_no_perm: number;
		n_untested: number;
		wells_perfs_no_kh: string[];
		wells_no_perm: string[];
		wells_untested: string[];
	};
	zones: string[];
	available_perm_curves?: string[];
	config: {
		perm_curve?: string;
		use_net: boolean;
		use_tvd: boolean;
		phie_min: number | null;
		vsh_max: number | null;
		sw_max: number | null;
		apply_kr: boolean;
		exclude_low_confidence_from_summary: boolean;
	};
}

export interface MultiWellCoreParityResult {
	project_id: number;
	poro_curve: 'PHIT' | 'PHIE';
	alt_poro_curve: 'PHIT' | 'PHIE';
	perm_curve: string;
	wells: string[];
	zones: string[];
	field_summary: {
		cored_wells: number;
		evaluated_cells: number;
		status_counts: Record<string, number>;
		diagnosis_counts: Record<string, number>;
		poro: CoreParityCell['poro'];
		perm: CoreParityCell['perm'];
		cgd: CoreParityCell['cgd'];
	};
	well_summaries: Array<{
		well_name: string;
		poro: CoreParityCell['poro'];
		alt_poro: CoreParityCell['alt_poro'];
		perm: CoreParityCell['perm'];
		cgd: CoreParityCell['cgd'];
		diagnosis: CoreParityDiagnosis;
		perm_diagnosis: CoreParityDiagnosis;
		lag: CoreParityLagInfo | null;
		core_runs: CoreParityRunLag[];
		provenance: {
			shift_applied: boolean;
			applied_shift_m: number;
			overburden_applied: boolean;
			drying_method: string | null;
			badhole_plug_pct: number;
			shoulder_plug_pct: number;
			n_runs: number;
		};
	}>;
	cells: CoreParityCell[];
	scatter_points: Array<{
		well_name: string;
		zone: string;
		depth: number;
		core: number;
		log: number;
		err: number;
		excluded: boolean;
		badhole: boolean;
		shoulder: boolean;
		diagnosis: string;
		status: string;
	}>;
	perm_scatter_points: Array<{
		well_name: string;
		zone: string;
		depth: number;
		core: number;
		log: number;
		excluded: boolean;
		diagnosis: string;
		status: string;
	}>;
}

export interface MultiWellCoreParityParams {
	poroCurve: 'AUTO' | 'PHIT' | 'PHIE';
	permCurve: 'AUTO' | 'PERM_TRANS' | 'PERM' | 'PERM_CLOUD_P50';
	excludeBadhole: boolean;
	excludeCoal: boolean;
	excludeShoulderBeds: boolean;
	smoothCoreWindowM: number;
	runLagScan: boolean;
	maxShiftM: number;
	biasWarn: number;
	rmseWarn: number;
	rmseBad: number;
	cccWarn: number;
	minSamples: number;
}

export interface ProjectListItem {
	project_id: number;
	name: string;
	description?: string;
	poro_sat_basis?: SatBasis;
	user_role?: 'admin' | 'editor' | 'viewer';
	is_locked?: boolean;
	is_template?: boolean;
	cohort_id?: number | null;
	created_at?: string;
}

export type MultiWellSaveModule = 'rock-typing' | 'perm-transform' | 'swirr-corr' | 'shf';

export type RelpermFluidSystem = 'water_oil' | 'gas_oil' | 'gas_water';
export type RelpermViewSystem = RelpermFluidSystem | 'three_phase';
export type RelpermFitObjective = 'linear' | 'log' | 'hybrid';

/** One saved rel-perm parameter set (per rock type or field-wide). */
export interface RelpermRtSet {
	fluid_system?: RelpermFluidSystem;
	model: 'corey' | 'let' | 'brooks_corey';
	objective?: RelpermFitObjective;
	swirr: number;
	swcr?: number | null;
	sor: number;
	sgc?: number;
	sorg?: number;
	sgr?: number;
	krw_max: number;
	kro_max: number;
	krg_max?: number;
	krog_max?: number;
	nw?: number;
	no?: number;
	ng?: number;
	nog?: number;
	lam?: number;
	lw?: number;
	ew?: number;
	tw?: number;
	lo?: number;
	eo?: number;
	to?: number;
	lg?: number;
	eg?: number;
	tg?: number;
	log?: number;
	eog?: number;
	tog?: number;
	n_samples?: number;
	n_points_krw?: number;
	n_points_kro?: number;
	n_points_krg?: number;
	n_points_krog?: number;
	rmse_krw_norm?: number;
	rmse_kro_norm?: number;
	rmse_krg_norm?: number;
	rmse_krog_norm?: number;
	log_rmse_krw_norm?: number | null;
	log_rmse_kro_norm?: number | null;
	log_rmse_krg_norm?: number | null;
	log_rmse_krog_norm?: number | null;
	warnings?: string[];
	samples?: string[];
	process?: string;
	source: 'lab_fit' | 'edited';
	saved_at?: string;
}
export type SwirrExtractionMode = 'cutoff_pc' | 'interp_pc';
export type SwirrPcDomain = 'lab' | 'reservoir';
export type SwirrEquationType = 'rqi_power' | 'semilog_k' | 'timur';
export type SwirrFitScope = 'global' | 'per_rt';

export interface SwirrCorrelationRule {
	scope: 'global' | number | string;
	a: number;
	b: number;
	c?: number | null;
	r2: number;
	rmse: number;
	count: number;
}

export interface SwirrModelConfig {
	extractionMode: SwirrExtractionMode;
	pcDomain?: SwirrPcDomain;
	referencePcPsi: number;
	equationType: SwirrEquationType;
	fitScope: SwirrFitScope;
	swirrMin: number;
	swirrMax: number;
	rules: Record<string, SwirrCorrelationRule>;
	excludedPlugIds: string[];
	excludedScalPointIds?: string[];
	plugRtOverrides?: Record<string, number>;
	pointRtOverrides?: Record<string, number>;
	plugFluidOverrides?: Record<string, ScalFluidSystem>;
	/** Test methods included in the fit. Empty = all methods. */
	methods?: ScalMethod[];
	/** Pc cycles included in the fit. Empty = all cycles. */
	cycles?: ScalCycle[];
}

export type ScalMethod = 'micp' | 'porous_plate' | 'centrifuge' | 'other';
export type ScalCycle = 'drainage' | 'imbibition';
export type ScalQcFlag =
	| 'fluid_mismatch'
	| 'max_pc_below_ref'
	| 'no_equilibrium_end'
	| 'few_speeds'
	| 'no_closure_correction';

export const SCAL_METHOD_OPTIONS: Array<{ key: ScalMethod; label: string }> = [
	{ key: 'micp', label: 'MICP' },
	{ key: 'porous_plate', label: 'Porous plate' },
	{ key: 'centrifuge', label: 'Centrifuge' },
	{ key: 'other', label: 'Other' }
];

export const SCAL_METHOD_ORDER: ScalMethod[] = ['micp', 'porous_plate', 'centrifuge', 'other'];

export const SCAL_METHOD_LABEL: Record<ScalMethod, string> = {
	micp: 'MICP',
	porous_plate: 'Porous plate',
	centrifuge: 'Centrifuge',
	other: 'Other'
};

/** Plotly marker symbol per test method (colour is kept for rock type). */
export const SCAL_METHOD_SYMBOL: Record<ScalMethod, string> = {
	micp: 'diamond',
	porous_plate: 'circle',
	centrifuge: 'triangle-up',
	other: 'square'
};

export type KrMethod = 'steady_state' | 'unsteady_state' | 'centrifuge' | 'other';

export const KR_METHOD_LABEL: Record<KrMethod, string> = {
	steady_state: 'Steady state',
	unsteady_state: 'Unsteady state',
	centrifuge: 'Centrifuge',
	other: 'Other'
};

/** Canonical rel-perm test method from free text (SS / USS / JBN / centrifuge). */
export function normalizeKrMethod(raw?: string | null): KrMethod {
	const t = String(raw ?? '')
		.trim()
		.toLowerCase()
		.replace(/[\s-]+/g, '_');
	if (t.includes('centrifuge')) return 'centrifuge';
	if (t.includes('unsteady') || t === 'uss' || t.includes('jbn')) return 'unsteady_state';
	if (t.includes('steady') || t === 'ss') return 'steady_state';
	return 'other';
}

export const SCAL_CYCLE_OPTIONS: Array<{ key: ScalCycle; label: string }> = [
	{ key: 'drainage', label: 'Drainage' },
	{ key: 'imbibition', label: 'Imbibition' }
];

export const SCAL_QC_FLAG_LABELS: Record<ScalQcFlag, string> = {
	fluid_mismatch: 'Lab fluid pair does not match the test method (e.g. MICP not set to Hg-air)',
	max_pc_below_ref: 'Max Pc is below the reference Pc, so Swirr is extrapolated',
	no_equilibrium_end: 'Sw was still dropping at the last pressure step (equilibrium not reached?)',
	few_speeds: 'Fewer than 5 centrifuge speeds; Hassler-Brunner correction is poorly constrained',
	no_closure_correction: 'First MICP point is well below Sw=1 (closure / conformance not corrected?)'
};

/** Canonical test method for a free-text experiment type (mirrors the backend helper). */
export function normalizeScalMethod(raw?: string | null): ScalMethod {
	const t = String(raw ?? '')
		.trim()
		.toLowerCase()
		.replace(/[\s-]+/g, '_')
		.replace(/_?res_scaled/g, '');
	if (t.includes('micp') || t.includes('mercury') || t.includes('hg')) return 'micp';
	if (t.includes('centrifuge')) return 'centrifuge';
	if (t.includes('porous_plate') || t.includes('porousplate') || t.includes('air_brine'))
		return 'porous_plate';
	return 'other';
}

/**
 * Method/cycle group membership for one plug. `ptMask[i]` says whether Pc point i belongs to
 * the selected cycles. Plugs and points are masked, never dropped, so point ids stay stable.
 */
export function scalPlugGroupMask(
	p: Pick<SwirrPlugRow, 'method' | 'experiment_type' | 'cycle' | 'cycle_curve' | 'sw_curve'>,
	methods: readonly string[] | undefined,
	cycles: readonly string[] | undefined
): { method: ScalMethod; inGroup: boolean; ptMask: boolean[] } {
	const method = p.method ?? normalizeScalMethod(p.experiment_type);
	const n = (p.sw_curve ?? []).length;
	const fallbackCycle = p.cycle === 'imbibition' ? 'imbibition' : 'drainage';
	const cyc =
		Array.isArray(p.cycle_curve) && p.cycle_curve.length === n
			? p.cycle_curve
			: Array.from({ length: n }, () => fallbackCycle);
	const ptMask =
		cycles && cycles.length > 0
			? cyc.map((c) => cycles.includes(c))
			: Array.from({ length: n }, () => true);
	const methodOk = !methods || methods.length === 0 || methods.includes(method);
	return { method, inGroup: methodOk && ptMask.some(Boolean), ptMask };
}

export interface SwirrPlugRow {
	plug_id: string;
	well: string;
	sample: string;
	depth: number;
	zone?: string;
	rt: number;
	auto_rt?: number;
	cpore: number;
	cperm: number;
	rqi_ratio: number;
	rqi: number;
	fzi?: number;
	max_pc: number;
	experiment_type?: string;
	method?: ScalMethod;
	cycle?: ScalCycle | 'mixed';
	/** Cycle label per Pc point, aligned with pc_curve / sw_curve. */
	cycle_curve?: string[];
	/** Plug matches the active method/cycle group filter (computed client-side). */
	in_group?: boolean;
	qc_flags?: ScalQcFlag[];
	fluid_system?: ScalFluidSystem;
	ift_lab?: number;
	theta_lab?: number;
	ift_cos_lab?: number;
	ift_cos_res?: number;
	scale_factor?: number;
	pc_domain?: string;
	sw_at_max_pc: number;
	extracted_swirr: number;
	modeled_swirr: number;
	residual: number;
	valid_pc: boolean;
	excluded: boolean;
	included: boolean;
	pc_curve: number[];
	pc_lab_curve?: number[];
	pc_res_curve?: number[];
	sw_curve: number[];
}

export interface SwirrFitResult {
	project_id: number;
	config: SwirrModelConfig;
	rules: Record<string, SwirrCorrelationRule>;
	plugs: SwirrPlugRow[];
	valid_plug_count: number;
	included_plug_count: number;
	total_plug_count: number;
	/** Plug counts per test method / cycle before the method & cycle filters were applied. */
	group_counts?: {
		methods?: Partial<Record<ScalMethod, number>>;
		cycles?: Partial<Record<ScalCycle, number>>;
	};
}

export interface SwirrApplyResult {
	project_id: number;
	saved: boolean;
	saved_wells: number;
	mean_swirr: number | null;
	min_swirr: number | null;
	max_swirr: number | null;
	well_summaries: Array<{
		well_name: string;
		count: number;
		mean_swirr: number | null;
		min_swirr: number | null;
		max_swirr: number | null;
	}>;
	data: {
		well_names: string[];
		depths: number[];
		phit: (number | null)[];
		perm: (number | null)[];
		rock_flags: (number | null)[];
		swirr: (number | null)[];
	};
}
export type PhiKDataSource = 'core' | 'log';
export type LogPoroCurve = 'PHIE' | 'PHIT';
export type PermTransformFitScope = 'global' | 'per_rt';
export type PermTransformEquationType = 'power_law' | 'semilog_exp' | 'cloud_transform';
export type PermTransformExtraPredictor = 'VSHALE' | 'SWIRR' | 'DT';
export type CloudEstimatorType = 'power_law' | 'kernel' | 'binned';
export type CloudVariogramModel = 'exponential' | 'spherical' | 'gaussian';
export type CloudCoVariable = 'none' | 'VSHALE' | 'SWIRR' | 'DT';
export type PermTransformPlotView = 'phi-k' | 'cloud-qc';
export interface CloudEnvelope {
	phi: number[];
	p10: number[];
	p25: number[];
	p50: number[];
	p75: number[];
	p90: number[];
}
export interface CloudVariogramDiagnostics {
	model: CloudVariogramModel;
	nugget: number;
	sill: number;
	vertical_range: number;
	active_range?: number;
	active_nugget?: number;
	auto_fitted: boolean;
	pair_count: number;
	warning?: string | null;
	lags: number[];
	semivariance: number[];
	lag_counts: number[];
	model_lags: number[];
	model_gamma: number[];
}
export interface CloudQcMetrics {
	core_count: number;
	sim_count: number;
	core_log_std: number | null;
	sim_log_std: number | null;
	variance_ratio: number | null;
	mean_log_bias: number | null;
	ks_stat: number | null;
	ks_pvalue: number | null;
	lorenz_core: number | null;
	lorenz_sim: number | null;
	p10_p90_coverage: number | null;
	r2_p50: number | null;
	rmse_p50: number | null;
	histogram?: {
		log_k_centers: number[];
		core_density: number[];
		sim_density: number[];
		core_cdf: number[];
		sim_cdf: number[];
	};
}
export interface CloudTransformDiagnostics {
	estimator: CloudEstimatorType;
	n_bins: number;
	bandwidth: number;
	variogram_model: CloudVariogramModel;
	auto_variogram: boolean;
	vertical_range: number;
	nugget: number;
	n_realizations: number;
	realization_index: number;
	seed: number;
	condition_to_core: boolean;
	variance_scale: number;
	co_variable: CloudCoVariable;
	aux_rho: number;
	variogram: CloudVariogramDiagnostics;
	global_envelope: CloudEnvelope;
	envelopes?: Record<string, CloudEnvelope>;
	qc: CloudQcMetrics;
}
export interface PermTransformSavedFit {
	a: number;
	b: number;
	c?: number | null;
	extra_coeffs?: Record<string, number>;
}
export interface PermTransformFitEntry {
	a: number;
	b: number;
	c?: number | null;
	extra_coeffs?: Record<string, number>;
	predictor_medians?: Record<string, number>;
	r2: number | null;
	r2_adj?: number | null;
	ccc?: number | null;
	rmse?: number | null;
	count: number;
	physical_warning?: boolean;
	cloud_bins?: number;
	cloud_bandwidth?: number;
	cloud_resid_std?: number;
	fallback_to_global?: boolean;
}
export type DrtMethod = 'fzi' | 'winland' | 'lucia' | 'vshale';
export type DrtVshCurve = 'auto' | 'VSHALE' | 'VCLAY' | 'VSH_GR' | 'VSH_DN';
export type RockTypingColorBy = 'drt' | 'vshale' | 'facies';
export type DrtCutoffMethod = 'gmm' | 'lorenz' | 'kmeans';
export type GmmCriterion = 'combined' | 'bic' | 'silhouette';
export type RockTypingPlotView =
	| 'phi-k'
	| 'vsh-k'
	| 'neuden-vsh'
	| 'lorenz'
	| 'gmm'
	| 'carbonate'
	| 'classifier'
	| 'explain'
	| 'facies';
export type DrtClassifierModel = 'random_forest' | 'extra_trees' | 'gradient_boosting';
export type DrtPropagationMode = 'cutoff_only' | 'fill_missing' | 'full_ml';
export type DrtFeatureKey =
	| 'GR'
	| 'NPHI'
	| 'RHOB'
	| 'NPHI_HC'
	| 'RHOB_HC'
	| 'RHOB_DEN_CORR'
	| 'NPHI_NEU_CORR'
	| 'LOG_RT'
	| 'PEF'
	| 'VDL'
	| 'PHIT'
	| 'VSAND'
	| 'VSHALE'
	| 'VSILT'
	| 'VCLAY';

class ProjectDataState {
	projects = $state<ProjectListItem[]>([]);
	summary = $state<ProjectSummaryResponse | null>(null);
	isLoading = $state<boolean>(false);
	isComputingMultiWell = $state<boolean>(false);
	isSavingMultiWell = $state<boolean>(false);
	error = $state<string | null>(null);

	// Track which multi-well modules have unsaved computed results / parameter edits
	pendingMultiWellModules = $state<Record<string, boolean>>({});

	// Canonical Project-Level SSOT Porosity–Saturation Basis Contract ('total' PHIT/SWT default | 'effective' PHIE/SWE)
	poroSatBasis = $state<SatBasis>('total');
	isUpdatingBasis = $state<boolean>(false);

	// Field-level Multi-Well Parameters & Results
	inventorySelectedZone = $state<string>('');
	drtDataSource = $state<PhiKDataSource>('core');
	drtLogPoroCurve = $state<LogPoroCurve>('PHIT');
	permTransformDataSource = $state<PhiKDataSource>('core');
	permTransformLogPoroCurve = $state<LogPoroCurve>('PHIT');
	onRockTypingRecompute: (() => Promise<void> | void) | null = null;
	onPermTransformRecompute: (() => Promise<void> | void) | null = null;
	permTransformFitScope = $state<PermTransformFitScope>('per_rt');
	permTransformEquationType = $state<PermTransformEquationType>('power_law');
	permTransformExtraPredictors = $state<PermTransformExtraPredictor[]>([]);
	permTransformVshCurve = $state<DrtVshCurve>('auto');
	permTransformConstrainPhysical = $state<boolean>(true);
	permTransformCloudEstimator = $state<CloudEstimatorType>('power_law');
	permTransformCloudNBins = $state<number>(10);
	permTransformCloudBandwidth = $state<number>(0);
	permTransformCloudVariogramModel = $state<CloudVariogramModel>('exponential');
	permTransformCloudAutoVariogram = $state<boolean>(true);
	permTransformCloudVerticalRange = $state<number>(3.0);
	permTransformCloudNugget = $state<number>(0.1);
	permTransformCloudNRealizations = $state<number>(25);
	permTransformCloudRealizationIndex = $state<number>(0);
	permTransformCloudSeed = $state<number>(42);
	permTransformCloudConditionToCore = $state<boolean>(true);
	permTransformCloudVarianceScale = $state<number>(1.0);
	permTransformCloudCoVariable = $state<CloudCoVariable>('none');
	permTransformCloudShowSimOverlay = $state<boolean>(true);
	permTransformPlotView = $state<PermTransformPlotView>('phi-k');
	drtMethod = $state<DrtMethod>('fzi');
	fziCutoffs = $state<number[]>([0.5, 1.2, 2.5, 5.0]);
	winlandCutoffs = $state<number[]>([0.5, 2.0, 5.0, 10.0]);
	luciaCutoffs = $state<number[]>([1.5, 2.5, 3.5]);
	vshaleCutoffs = $state<number[]>([0.12, 0.25, 0.4]);
	drtVshCurve = $state<DrtVshCurve>('auto');
	drtPropagateVshToLogs = $state<boolean>(false);
	rockTypingColorBy = $state<RockTypingColorBy>('drt');
	neudenSandNphi = $state<number>(-0.035);
	neudenSandRhob = $state<number>(2.65);
	neudenShaleNphi = $state<number>(0.45);
	neudenShaleRhob = $state<number>(2.55);
	drtCutoffMethod = $state<DrtCutoffMethod>('gmm');
	drtAutoK = $state<boolean>(true);
	drtGmmCriterion = $state<GmmCriterion>('combined');
	drtMaxClusters = $state<number>(7);
	useInterparticlePorosity = $state<boolean>(true);
	luciaVuggyOverride = $state<boolean>(false);
	phiSecCutoff = $state<number>(0.02);
	dtMatrix = $state<number>(47.6);
	dtFluid = $state<number>(189.0);
	rockTypingPlotView = $state<RockTypingPlotView>('phi-k');
	drtClassifierModel = $state<DrtClassifierModel>('random_forest');
	drtSelectedFeatures = $state<DrtFeatureKey[]>(['GR', 'NPHI', 'RHOB', 'LOG_RT', 'PEF', 'VDL']);
	drtIncludePef = $state<boolean>(true);
	drtIncludeVdl = $state<boolean>(true);
	drtClassifierTestSize = $state<number>(0.25);
	drtPropagationMode = $state<DrtPropagationMode>('fill_missing');
	drtPropagateFocusedOnly = $state<boolean>(true);
	drtClassifierPropagated = $state<boolean>(false);
	drtSelectedSavedModelKey = $state<string>('');
	drtIncludeNonReservoir = $state<boolean>(true);
	drtNonResPhitCutoff = $state<number>(0.05);
	drtNonResVshCutoff = $state<number>(0.50);
	drtNonResPermCutoff = $state<number>(0.01);
	drtExcludeBadholeCore = $state<boolean>(true);
	drtExcludePoroMismatch = $state<boolean>(false);
	drtPoroMismatchCurve = $state<'PHIE' | 'PHIT'>('PHIE');
	drtPoroMismatchThreshold = $state<number>(0.05);
	/** Project-level manual core exclusions (persisted server-side in project config). */
	coreManualExclusions = $state<
		Array<{ well_name: string; depth: number; tol?: number; note?: string }>
	>([]);
	faciesRankMap = $state<Record<string, number>>({});
	faciesAutoRankBy = $state<'fzi' | 'perm'>('fzi');
	saveCoreFaciesCode = $state<boolean>(false);
	rtSavedModelsStatus = $state.raw<{
		has_saved_models: boolean;
		count: number;
		bundle_path: string | null;
		models: Array<{
			model_key: string;
			model_name: string;
			model_type: DrtClassifierModel;
			features_used: string[];
			labels: number[];
			contingency_table: number[][];
			metrics: Record<string, any>;
			class_metrics: Array<Record<string, any>>;
			feature_importances: Record<string, number>;
			saved_at: string | null;
			drt_method?: string | null;
			data_source?: PhiKDataSource | null;
			cutoffs?: number[] | null;
			project_id?: number | null;
		}>;
	} | null>(null);
	selectedWellNames = $state<string[]>([]);

	get activeDrtCutoffs(): number[] {
		if (this.drtMethod === 'winland') return this.winlandCutoffs;
		if (this.drtMethod === 'lucia') return this.luciaCutoffs;
		if (this.drtMethod === 'vshale') return this.vshaleCutoffs;
		return this.fziCutoffs;
	}

	set activeDrtCutoffs(vals: number[]) {
		if (this.drtMethod === 'winland') {
			this.winlandCutoffs = vals;
		} else if (this.drtMethod === 'lucia') {
			this.luciaCutoffs = vals;
		} else if (this.drtMethod === 'vshale') {
			this.vshaleCutoffs = vals;
		} else {
			this.fziCutoffs = vals;
		}
		if (this.swirrResult?.plugs?.length) {
			this.recomputeSwirrClientSide(!this.swirrManualRuleOverride);
		}
	}

	multiWellCoreParityResult = $state.raw<MultiWellCoreParityResult | null>(null);
	isComputingCoreParity = $state<boolean>(false);
	multiWellKhParityResult = $state.raw<MultiWellKhParityResult | null>(null);
	isComputingKhParity = $state<boolean>(false);
	khParityError = $state<string | null>(null);
	mwCoreParityParams = $state<MultiWellCoreParityParams>({
		poroCurve: 'AUTO',
		permCurve: 'AUTO',
		excludeBadhole: true,
		excludeCoal: true,
		excludeShoulderBeds: false,
		smoothCoreWindowM: 0.0,
		runLagScan: true,
		maxShiftM: 5.0,
		biasWarn: 0.02,
		rmseWarn: 0.025,
		rmseBad: 0.04,
		cccWarn: 0.65,
		minSamples: 5
	});

	multiWellQaqcResult = $state.raw<{
		active_curve: string;
		norm_curve: string | null;
		corr_curve: string | null;
		imp_curve?: string | null;
		bh_recon_curve?: string | null;
		group_by: 'well' | 'zone' | 'well_zone';
		exclude_badhole: boolean;
		available_curves: string[];
		available_zones: string[];
		field_stats: Record<
			string,
			{
				count: number;
				min: number | null;
				p05: number | null;
				p10: number | null;
				p25: number | null;
				p50: number | null;
				mean: number | null;
				std: number | null;
				p75: number | null;
				p90: number | null;
				p95: number | null;
				max: number | null;
			}
		>;
		group_stats: Array<{
			WELL_NAME: string;
			ZONE: string;
			CURVE: string;
			COUNT: number;
			BADHOLE_PCT: number;
			MIN: number | null;
			P10: number | null;
			P25: number | null;
			P50: number | null;
			MEAN: number | null;
			STD: number | null;
			P75: number | null;
			P90: number | null;
			MAX: number | null;
			NORM_P50: number | null;
			DRIFT: number | null;
			STATUS: string;
		}>;
		anomalies: Array<{
			well_name: string;
			curve: string;
			type: 'alias' | 'unit_scale' | 'outer_limits';
			source_curve?: string;
			target_curve?: string;
			scale?: number;
			count?: number;
			message: string;
		}>;
		plot_data: {
			well_names: string[];
			zones: string[];
			depths: (number | null)[];
			badhole: number[];
			values: (number | null)[];
			norm_values: (number | null)[];
			corr_values: (number | null)[];
			imp_values?: (number | null)[];
			bh_recon_values?: (number | null)[];
			nphi: (number | null)[];
			rhob: (number | null)[];
			gr: (number | null)[];
		};
	} | null>(null);

	stratNormReport = $state.raw<Record<string, any>[]>([]);
	mwBadholeSummaries = $state.raw<Record<string, any>[]>([]);
	mwConditioningChanges = $state.raw<Record<string, any>[]>([]);

	rockTypingResult = $state.raw<{
		method?: DrtMethod;
		data_source?: PhiKDataSource;
		log_poro_curve?: LogPoroCurve;
		poro_label?: string;
		perm_label?: string;
		vsh_label?: string;
		litho_endpoints?: Record<string, any> | null;
		well_names: string[];
		depths: number[];
		zones?: (string | null)[];
		facies?: (string | null)[];
		facies_codes?: (number | null)[];
		phit: number[];
		perm: number[];
		vsh?: (number | null)[];
		nphi?: (number | null)[];
		rhob?: (number | null)[];
		fzi: (number | null)[];
		r35?: (number | null)[];
		rfn?: (number | null)[];
		phis?: (number | null)[];
		phi_sec?: (number | null)[];
		phi_ip?: (number | null)[];
		vuggy_flags?: number[];
		vdl?: (number | null)[];
		rock_flags_cutoff?: (number | null)[];
		rock_flags_binned?: (number | null)[];
		rock_flags_ml?: (number | null)[];
		rock_prob_ml?: (number | null)[];
		log_well_names?: string[];
		log_depths?: number[];
		log_rock_flags?: (number | null)[];
		log_rock_flags_cutoff?: (number | null)[];
		log_rock_flags_ml?: (number | null)[];
		log_vdl?: (number | null)[];
		drt_value?: (number | null)[];
		optimal_k?: number;
		selected_k?: number;
		cutoff_method?: DrtCutoffMethod;
		diagnostics?: Record<string, any>;
		rqi?: (number | null)[];
		phiz?: (number | null)[];
		rock_flags: (number | null)[];
		rock_type_counts: Record<string, number>;
	} | null>(null);

	permTransformResult = $state.raw<{
		data_source?: PhiKDataSource;
		log_poro_curve?: LogPoroCurve;
		fit_scope?: PermTransformFitScope;
		equation_type?: PermTransformEquationType;
		extra_predictors?: PermTransformExtraPredictor[];
		vsh_curve?: string;
		vsh_label?: string;
		constrain_physical?: boolean;
		predictor_labels?: Record<string, string>;
		poro_label?: string;
		perm_label?: string;
		global_fit?: PermTransformFitEntry | null;
		fits: Record<string, PermTransformFitEntry>;
		well_names: string[];
		depths: number[];
		zones?: (string | null)[];
		phit: (number | null)[];
		perm: (number | null)[];
		log_phit?: (number | null)[];
		vsh?: (number | null)[];
		log_vsh?: (number | null)[];
		swirr?: (number | null)[];
		log_swirr?: (number | null)[];
		dt?: (number | null)[];
		log_dt?: (number | null)[];
		phit_core?: (number | null)[];
		perm_core?: (number | null)[];
		rock_flags: (number | null)[];
		perm_pred: (number | null)[];
		perm_p10?: (number | null)[] | null;
		perm_p50?: (number | null)[] | null;
		perm_p90?: (number | null)[] | null;
		cloud_diagnostics?: CloudTransformDiagnostics | null;
	} | null>(null);

	shfParams = $state({
		calibrationSource: 'scal' as 'scal' | 'pseudo_j' | 'choo',
		chooB0: 0.4,
		chooSaveAsShf: false,
		chooColorBy: 'well' as 'well' | 'zone' | 'swb',
		chooPlotView: 'j_swb' as 'j_swb' | 'parity',
		pseudoJForm: 'leverett_pc' as 'leverett_pc' | 'height',
		pseudoJPair: 'phit_swt' as 'phie_swe' | 'phit_swt',
		pseudoJVshMax: 0.45,
		pseudoJPhiMin: 0.03,
		pseudoJPermMin: 0.01,
		pseudoJSwMin: 0.03,
		pseudoJSwMax: 0.92,
		pseudoJHMin: 0.5,
		pseudoJUseBinning: true,
		pseudoJNBins: 25,
		pseudoJOverlayScal: true,
		model: 'leverett_j' as 'leverett_j' | 'skelt_harrison' | 'cuddy',
		fitScope: 'per_rt' as 'global' | 'per_rt',
		jSatMode: 'swn' as 'swn' | 'sw',
		/** Force per-RT J curves not to cross (off by default: J already scales by sqrt(k/phi)). */
		jNonCrossing: false,
		swirrSource: 'lab_min' as 'lab_min' | 'poro_perm',
		unit: 'metric' as 'metric' | 'imperial',
		fwl: 2500.0,
		fwlByZone: {} as Record<string, number>,
		goc: null as number | null,
		gocByZone: {} as Record<string, number>,
		mdtPriorsByZone: {} as Record<string, ShfMdtPrior>,
		zoneGroups: [] as ShfZoneGroup[],
		activeSystem: 'ALL' as string,
		fluidSystemByZone: {} as Record<string, ShfFluidSystemMode>,
		ift: 30.0,
		theta: 30.0,
		gw: 1.05,
		ghc: 0.8,
		fluidSystem: 'auto' as
			| 'auto'
			| 'gas'
			| 'oil'
			| 'gas_water'
			| 'oil_water'
			| 'gas_oil_water',
		useFluidTyping: true,
		ggas: 0.15,
		iftGas: 70.0
	});

	swirrConfig = $state<SwirrModelConfig>({
		extractionMode: 'cutoff_pc',
		pcDomain: 'lab',
		referencePcPsi: 50.0,
		equationType: 'rqi_power',
		fitScope: 'global',
		swirrMin: 0.03,
		swirrMax: 0.85,
		rules: {
			global: {
				scope: 'global',
				a: 0.28,
				b: 0.35,
				c: null,
				r2: 0.0,
				rmse: 0.0,
				count: 0
			}
		},
		excludedPlugIds: [],
		excludedScalPointIds: [],
		plugRtOverrides: {},
		pointRtOverrides: {},
		plugFluidOverrides: {},
		methods: [],
		cycles: []
	});

	selectedScalPointIds = $state<string[]>([]);
	scalClickFilterTarget = $state<'point' | 'plug'>('point');
	scalGroupMode = $state<'rt' | 'sample'>('sample');
	scalConnectPlugs = $state<boolean>(true);
	scalShowSampleLabels = $state<boolean>(false);
	focusedScalPlugId = $state<string | null>(null);
	scalFilterRockType = $state<number | 'all'>('all');

	swirrInputCols = $state<{ phieCol: string; permCol: string; rtCol: string }>({
		phieCol: 'PHIT',
		permCol: 'PERM_TRANS',
		rtCol: 'ROCK_FLAG'
	});

	swirrResult = $state.raw<SwirrFitResult | null>(null);
	swirrApplyResult = $state.raw<SwirrApplyResult | null>(null);

	/** Per-system lab IFT/theta overrides. Keys are ScalFluidSystem values.
	 * Each entry overrides the hard-coded lab constants for that fluid system.
	 * The 'reservoir' entry also overrides the res-side Pc conversion scale.
	 */
	scalFluidLabOverrides = $state<
		Partial<Record<string, { iftLab: number; thetaLab: number }>>
	>({});

	// Manual-override flags live in shared state so they persist with saved project parameters
	swirrManualRuleOverride = $state<boolean>(false);
	shfManualFitOverride = $state<boolean>(false);
	permTransformManualEdits = $state<boolean>(false);
	/** Restored manually-edited perm-transform fits, consumed by the next perm-transform run. */
	permTransformSavedFits: Record<string, PermTransformSavedFit> | null = null;
	/** Restored SHF fits, consumed by the next SHF run when no in-memory SHF result exists. */
	shfSavedFits: {
		model: string;
		calibration_source?: 'scal' | 'pseudo_j' | 'choo';
		pseudo_j_form?: 'leverett_pc' | 'height';
		pseudo_j_pair?: 'phie_swe' | 'phit_swt';
		fit_scope?: 'global' | 'per_rt';
		j_sat_mode: string;
		fits: Record<string, any>;
	} | null = null;

	mwQaqcParams = $state<MultiWellQaqcParams>({
		normMethod: 'quantile',
		normByZone: true,
		normKeyWell: '',
		normLowQ: 0.05,
		normHighQ: 0.95,
		normExcludeBadhole: true,
		normLogs: ['GR', 'NPHI'],
		outerLimitFill: false,
		batchScaleFactor: 0.01,
		batchOffset: 0.0,
		envUseHoleSections: true,
		envOverrideHeaders: false,
		envToolType: 'WL',
		envMudType: 'WBM',
		envResTool: 'auto',
		envBitsize: 8.5,
		envMudWeight: 9.5,
		envSurfaceTemp: 75.0,
		envTempGrad: 1.5,
		envSalinity: 30000.0,
		envKclPct: 0.0,
		envBarite: false,
		envSkipCurves: [],
		envRhoMudcake: 1.5,
		badhole: {
			useCali: true,
			caliThreshold: 2.0,
			autoBitsize: true,
			bitsizeDefault: 8.5,
			useDrho: true,
			drhoThreshold: 0.15,
			useRhobNphi: false,
			rhobMin: 1.95,
			rhobMax: 2.95,
			nphiMax: 0.45,
			excludeCoal: true,
			useRugosity: false,
			rugosityWindow: 21,
			rhobTrendFactor: 0.05,
			caliSpikeThreshold: 0.5,
			caliDerivThreshold: 0.0
		}
	});

	shfOptParams = $state<ShfOptimizerParams>({
		optLoss: 'bvw',
		solvePerZone: false,
		useMdtPrior: false,
		mdtFwl: 3925.0,
		mdtTolerance: null,
		mdtWeight: 1.0,
		poreVolumeWeighted: true,
		equalWellWeights: true,
		payWeighted: true,
		iterativePseudoJ: false
	});

	/** Latest multi-well FWL & contact optimization diagnostics (shared with CrossplotCanvas). */
	shfOptResult = $state.raw<any>(null);

	mlTrainerParams = $state<MlTrainerParams>({
		architecture: 'clastic',
		suiteKey: 'clastic_custom',
		suiteLabel: 'Custom Clastic PIML',
		selectedWells: [],
		excludeCoal: true,
		excludeTight: false,
		excludeBadHole: true,
		selectedRockFlags: [],
		conformalAlpha: 0.2,
		testSize: 0.2,
		nEstimators: 50,
		maxDepth: 10
	});

	/**
	 * Rel-perm parameter sets per rock type (key = rock type number as string, or `all` for the
	 * field-wide set), fitted on the multi-well SCAL & Rel Perm page and saved under module `relperm`.
	 * Deliverables uses them for per-SATNUM SWOF and SGOF tables.
	 */
	relpermRtSets = $state<Record<string, RelpermRtSet>>({});
	relpermGasOilRtSets = $state<Record<string, RelpermRtSet>>({});
	relpermGasWaterRtSets = $state<Record<string, RelpermRtSet>>({});
	/** Active SCAL rel-perm fluid system / view tab. */
	relpermFluidSystem = $state<RelpermViewSystem>('water_oil');
	/** Residual objective for rel-perm fitting (Hybrid default per approved plan). */
	relpermFitObjective = $state<RelpermFitObjective>('hybrid');
	/** Rebase lab kr curves to k_abs using per-plug base_perm_md / k_abs_md. */
	relpermRebaseKabs = $state<boolean>(false);
	/** Lock KROG(Sg=0) == KROW(Swc) for 3-phase simulator consistency (PHY-02). */
	relpermSyncKroEndpoint = $state<boolean>(true);
	/** Plot display toggles (toolbar above CrossplotCanvas). */
	relpermPlotScale = $state<'linear' | 'semilog'>('linear');
	relpermPlotSpace = $state<'actual' | 'normalized'>('actual');
	relpermGasXAxis = $state<'sg' | 'sl'>('sg');
	relpermShowWelge = $state<boolean>(false);
	relpermShowUncertainty = $state<boolean>(false);
	relpermThreePhaseModel = $state<'stone1' | 'stone2' | 'baker'>('stone1');
	/** Hysteresis Land trapping constant C (saved for calibrated EHYSTR export). */
	relpermHysteresisLandC = $state<number>(1.5);
	relpermHysteresisModel = $state<'killough' | 'carlson'>('killough');
	relpermShowHysteresis = $state<boolean>(false);
	/** Measured Kr tests (`well|sample|depth|process[|fs]`) left out of the rock-type fit and plot. */
	relpermExcludedTests = $state<string[]>([]);
	/** Displacement process used for the rock-type fit. */
	relpermProcess = $state<'imbibition' | 'drainage'>('imbibition');
	relpermEndpointStat = $state<'mean' | 'median'>('mean');
	/** Kr test methods used in the rock-type fit (canonical keys, see normalizeKrMethod). Empty = all. */
	relpermMethods = $state<KrMethod[]>([]);

	/** Saved project-level module parameters (`projects.config_data.module_params`). */
	projectModuleParams = $state.raw<ProjectModuleParamsMap>({});
	/** Parameter + zone snapshots captured when each multi-well module was last computed. */
	pendingProjectParamSnapshots: Partial<Record<ProjectParamModuleKey, ProjectParamsSnapshot>> = {};

	volumetricResult = $state.raw<MultiWellVolumetricResult | null>(null);

	/**
	 * Real lab SCAL J / Pc fit state computed from `swirrResult.plugs`. Always populated when SCAL
	 * plugs are loaded, even if Step 5 SHF is currently set to `calibrationSource = 'pseudo_j'`.
	 */
	scalFitResult = $state.raw<{
		model?: 'leverett_j' | 'skelt_harrison' | 'cuddy';
		fit_scope?: 'global' | 'per_rt';
		j_sat_mode?: 'swn' | 'sw';
		fits: Record<
			string,
			{
				a: number;
				b: number;
				c?: number;
				d?: number;
				rmse?: number;
				sw_rmse?: number;
				j_rmse?: number;
				r2?: number;
				count?: number;
				sw_iqr?: number;
				sw_span?: number;
				swr?: number;
				swr_lo?: number;
				swr_hi?: number;
				swr_prior?: number | null;
				swr_resolved?: boolean;
				swr_fixed?: boolean;
				n_plugs?: number;
			}
		>;
		fits_swn?: Record<
			string,
			{
				a: number;
				b: number;
				c?: number;
				d?: number;
				rmse?: number;
				sw_rmse?: number;
				j_rmse?: number;
				r2?: number;
				count?: number;
				sw_iqr?: number;
				sw_span?: number;
			}
		>;
		fits_sw?: Record<
			string,
			{
				a: number;
				b: number;
				c?: number;
				d?: number;
				rmse?: number;
				sw_rmse?: number;
				j_rmse?: number;
				r2?: number;
				count?: number;
				sw_iqr?: number;
				sw_span?: number;
				swr?: number;
				swr_lo?: number;
				swr_hi?: number;
				swr_prior?: number | null;
				swr_resolved?: boolean;
				swr_fixed?: boolean;
				n_plugs?: number;
			}
		>;
		swirr_by_rt?: Record<string, number>;
		fit_qc?: Record<
			string,
			{
				label: string;
				count: number;
				n_plugs: number;
				swirr: number | null;
				sqrt_k_phi: number | null;
				j_entry: number;
				pd_extrapolated: number | null;
				band: {
					grid: number[];
					lo: number[];
					hi: number[];
					a_p05: number;
					a_p95: number;
					b_p05: number;
					b_p95: number;
					n_clusters: number;
					n_boot: number;
				} | null;
				methods: Record<
					string,
					{ n: number; median_ln_resid: number; mad_ln_resid: number }
				>;
				ordering_forced: boolean;
				a_free?: number | null;
				b_free?: number | null;
			}
		>;
		fit_warnings?: string[];
		scal_data?: {
			pc: number[];
			pc_lab?: number[];
			sw: number[];
			swn: number[];
			swirr_calc?: number[];
			j: number[];
			j_height?: number[];
			h: number[];
			bvw: number[];
			phit: number[];
			perm: number[];
			rock_flags: number[];
			well_names: string[];
			samples: string[];
			depths?: number[];
			zones?: string[];
			point_ids?: string[];
			plug_ids?: string[];
			fluid_systems?: string[];
			excluded?: boolean[];
		};
	} | null>(null);

	shfResult = $state.raw<{
		model?: 'leverett_j' | 'skelt_harrison' | 'cuddy' | 'choo';
		calibration_source?: 'scal' | 'pseudo_j' | 'choo';
		pseudo_j_form?: 'leverett_pc' | 'height';
		pseudo_j_pair?: 'phie_swe' | 'phit_swt';
		has_real_scal?: boolean;
		fit_scope?: 'global' | 'per_rt';
		j_sat_mode?: 'swn' | 'sw';
		fits: Record<
			string,
			{
				a: number;
				b: number;
				c?: number;
				d?: number;
				rmse?: number;
				sw_rmse?: number;
				j_rmse?: number;
				r2?: number;
				count?: number;
				sw_iqr?: number;
				sw_span?: number;
				swr?: number;
				swr_lo?: number;
				swr_hi?: number;
				swr_prior?: number | null;
				swr_resolved?: boolean;
				swr_fixed?: boolean;
				n_plugs?: number;
			}
		>;
		fits_swn?: Record<
			string,
			{
				a: number;
				b: number;
				c?: number;
				d?: number;
				rmse?: number;
				sw_rmse?: number;
				j_rmse?: number;
				r2?: number;
				count?: number;
				sw_iqr?: number;
				sw_span?: number;
			}
		>;
		fits_sw?: Record<
			string,
			{
				a: number;
				b: number;
				c?: number;
				d?: number;
				rmse?: number;
				sw_rmse?: number;
				j_rmse?: number;
				r2?: number;
				count?: number;
				sw_iqr?: number;
				sw_span?: number;
				/** Fitted Swr of the Sw-domain model J = a*((Sw-Swr)/(1-Swr))^-b */
				swr?: number;
				swr_lo?: number;
				swr_hi?: number;
				swr_prior?: number | null;
				swr_resolved?: boolean;
				swr_fixed?: boolean;
				n_plugs?: number;
			}
		>;
		/** Median Swirr per rock type (key '_global' = all RTs); used to map Swn fits onto the Sw axis. */
		swirr_by_rt?: Record<string, number>;
		fit_qc?: Record<
			string,
			{
				label: string;
				count: number;
				n_plugs: number;
				swirr: number | null;
				sqrt_k_phi: number | null;
				j_entry: number;
				pd_extrapolated: number | null;
				band: {
					grid: number[];
					lo: number[];
					hi: number[];
					a_p05: number;
					a_p95: number;
					b_p05: number;
					b_p95: number;
					n_clusters: number;
					n_boot: number;
				} | null;
				methods: Record<
					string,
					{ n: number; median_ln_resid: number; mad_ln_resid: number }
				>;
				ordering_forced: boolean;
				a_free?: number | null;
				b_free?: number | null;
			}
		>;
		fit_warnings?: string[];
		fwl_by_zone?: Record<string, number>;
		fwl_by_group?: Record<string, number>;
		owc?: number | null;
		gwc?: number | null;
		contact?: number | null;
		contact_type?: string | null;
		scal_data?: {
			pc: number[];
			pc_lab?: number[];
			sw: number[];
			swn: number[];
			swirr_calc?: number[];
			j: number[];
			j_height?: number[];
			h: number[];
			bvw: number[];
			phit: number[];
			perm: number[];
			rock_flags: number[];
			well_names: string[];
			samples: string[];
			depths?: number[];
			zones?: string[];
			point_ids?: string[];
			plug_ids?: string[];
			fluid_systems?: string[];
			excluded?: boolean[];
		};
		pseudo_j_data?: {
			j: number[];
			pc: number[];
			h: number[];
			sw: number[];
			swn: number[];
			swirr_calc?: number[];
			poro: number[];
			perm: number[];
			rock_flags: number[];
			well_names: string[];
			depths: number[];
			tvd?: number[];
			zones?: string[];
			binned_sw?: Array<{ rock_flag: number; sw: number; j: number; count: number }>;
			binned_swn?: Array<{ rock_flag: number; sw: number; j: number; count: number }>;
			total_valid_points?: number;
			plotted_points?: number;
			pair?: 'phie_swe' | 'phit_swt';
			formulation?: 'leverett_pc' | 'height';
			poro_col?: string;
			sw_col?: string;
			perm_col?: string;
			warnings?: string[];
		} | null;
		choo_data?: {
			b0: number;
			basis: 'phit_swt';
			total_points: number;
			iso_swb_curves: Array<{
				swb: number;
				je: number;
				b: number;
				j_entry: number;
				sw: number[];
				j: number[];
			}>;
			parity_overall: {
				n: number;
				rmse: number | null;
				mae: number | null;
				bias: number | null;
				r2: number | null;
			};
			parity_by_well: Array<{
				well: string;
				n: number;
				rmse: number | null;
				mae: number | null;
				bias: number | null;
				r2: number | null;
				mean_swb: number | null;
			}>;
			well_names: string[];
			depths: number[];
			tvd: number[];
			zones: string[];
			j: number[];
			sw_choo: number[];
			swt: Array<number | null>;
			swb: number[];
			h: number[];
			phit: number[];
			phie: number[];
			perm: number[];
		} | null;
		well_names: string[];
		depths: number[];
		tvd?: (number | null)[];
		zones?: string[];
		phit: number[];
		perm: number[];
		rock_flags: (number | null)[];
		shf: (number | null)[];
	} | null>(null);

	stickPlotResult = $state.raw<WellSectionResult | null>(null);
	isLoadingStickPlot = $state<boolean>(false);
	/** Wells pinned to the Multi-Well Section visual viewport (decoupled from analysis scope `selectedWellNames`). */
	sectionDisplayWells = $state<string[]>([]);
	/** True when `sectionDisplayWells` came from persisted/explicit user selection rather than the default cap. */
	sectionHasUserSelection = $state<boolean>(false);
	sectionLoadedPreset = $state<WellSectionPreset | null>(null);
	sectionHighResSlices = $state.raw<Map<string, HighResSliceEntry>>(new Map());
	isRefiningSectionLod = $state<boolean>(false);
	#sectionWellCache = new Map<string, Map<string, WellSectionWellData>>();
	#sectionMetaCache = new Map<string, Omit<WellSectionResult, 'wells'>>();
	#sectionReqSeq = 0;
	#sectionLodReqSeq = 0;

	mlTrainingResult = $state.raw<{
		suite_key: string;
		suite_label: string;
		architecture: string;
		saved: boolean;
		model_path: string | null;
		trained_at: string;
		inputs: { raw_features: string[]; fe_features: string[] };
		outputs: { regression_targets: string[]; classification_targets: string[] };
		data_summary: {
			total_rows_raw: number;
			filtered_rows: number;
			train_rows: number;
			test_rows: number;
			wells_used: string[];
			zones_used: string[];
		};
		overall_metrics: {
			r2_score: number;
			mae: number;
			rmse: number;
			physics_loss: number;
			p10_p90_coverage_pct: number;
			confidence_level_pct: number;
		};
		target_metrics: Array<{
			Target: string;
			R2: number;
			MAE: number;
			RMSE: number;
			CoveragePct: number;
			MeanWidth: number;
		}>;
		classifier_metrics: Record<string, { target: string; accuracy: number; f1_score: number }>;
		parity_rows: Array<Record<string, any>>;
		models_status?: any;
	} | null>(null);

	wells = $derived<WellSummaryItem[]>(
		[...(this.summary?.wells ?? [])].sort((a, b) =>
			(a.name || '').localeCompare(b.name || '', undefined, { numeric: true, sensitivity: 'base' })
		)
	);
	allZones = $derived<string[]>(this.summary?.all_zones ?? []);
	topMetadata = $derived<TopMetadataSummary>(
		collectTopMetadataValues({
			wellTops: wellData.tops,
			projectWells: this.wells,
			includeProjectWells: true
		})
	);
	allBlocks = $derived<string[]>(this.topMetadata.blocks);
	allPressureSystems = $derived<string[]>(this.topMetadata.pressureSystems);
	/** Project-level Fluids (salinity, Rw_ref, oil API, GOR, gas SG) keyed by pressure system. */
	fluidSystems = $state<FluidSystem[]>([]);
	fluidSystemsProjectId = $state<string | null>(null);
	/** Project-level (multi-well) CalcRun provenance envelopes & immutable history. */
	latestProvenanceByModule = $state.raw<Record<string, CalculationProvenanceEnvelope>>({});
	projectCalcRunHistory = $state.raw<CalculationProvenanceEnvelope[]>([]);

	setModuleProvenance(
		moduleKey: string,
		envelope: CalculationProvenanceEnvelope | null | undefined
	): void {
		if (!envelope || typeof envelope !== 'object') return;
		const norm = normalizeProvenanceModuleKey(moduleKey);
		this.latestProvenanceByModule = {
			...this.latestProvenanceByModule,
			[norm]: { ...envelope, module: norm }
		};
	}

	getModuleProvenance(moduleKey: string): CalculationProvenanceEnvelope | null {
		const norm = normalizeProvenanceModuleKey(moduleKey);
		return this.latestProvenanceByModule[norm] ?? null;
	}

	getModuleRunHistory(moduleKeys: string | string[]): CalculationProvenanceEnvelope[] {
		const keys = new Set(
			(Array.isArray(moduleKeys) ? moduleKeys : [moduleKeys]).map(normalizeProvenanceModuleKey)
		);
		return this.projectCalcRunHistory.filter((r) =>
			keys.has(normalizeProvenanceModuleKey(String(r.module ?? '')))
		);
	}

	async refreshCalcRunHistory(
		projectId?: string | number | null
	): Promise<CalculationProvenanceEnvelope[]> {
		const pid = projectId ?? workbench.projectId;
		if (!pid) {
			this.projectCalcRunHistory = [];
			this.latestProvenanceByModule = {};
			return [];
		}
		try {
			const res = await fetchProjectCalcRunsSilent(pid);
			const runs = Array.isArray(res?.runs) ? (res.runs as CalculationProvenanceEnvelope[]) : [];
			this.projectCalcRunHistory = runs;
			const nextMap = { ...this.latestProvenanceByModule };
			for (const run of runs) {
				const norm = normalizeProvenanceModuleKey(String(run.module ?? ''));
				if (!norm) continue;
				const existing = nextMap[norm];
				if (existing && existing.saved === false) continue;
				if (!existing) {
					nextMap[norm] = { ...run, module: norm, saved: true };
				}
			}
			this.latestProvenanceByModule = nextMap;
			return runs;
		} catch {
			return this.projectCalcRunHistory;
		}
	}

	async loadFluidSystems(projectId?: string | number | null, force = false): Promise<FluidSystem[]> {
		const pid = projectId ?? workbench.projectId;
		if (!pid) {
			this.fluidSystems = [];
			this.fluidSystemsProjectId = null;
			return [];
		}
		const pidStr = String(pid);
		if (!force && this.fluidSystemsProjectId === pidStr) {
			return this.fluidSystems;
		}
		try {
			const rows = await getFluidSystems(pidStr);
			if (String(workbench.projectId ?? pidStr) === pidStr) {
				this.fluidSystems = rows;
				this.fluidSystemsProjectId = pidStr;
			}
			return rows;
		} catch {
			return this.fluidSystems;
		}
	}

	setFluidSystems(rows: FluidSystem[], projectId?: string | number | null) {
		const pid = projectId ?? workbench.projectId;
		this.fluidSystems = rows.map((r) => ({ ...r }));
		this.fluidSystemsProjectId = pid ? String(pid) : null;
	}

	/** Project-level Electrical rock parameters (a, m_mode, m, n, provenance) keyed by stratigraphic zone. */
	electricalZones = $state<ElectricalZone[]>([]);
	electricalZonesProjectId = $state<string | null>(null);

	async loadElectricalZones(
		projectId?: string | number | null,
		force = false
	): Promise<ElectricalZone[]> {
		const pid = projectId ?? workbench.projectId;
		if (!pid) {
			this.electricalZones = [];
			this.electricalZonesProjectId = null;
			return [];
		}
		const pidStr = String(pid);
		if (!force && this.electricalZonesProjectId === pidStr) {
			return this.electricalZones;
		}
		try {
			const rows = await getElectricalZones(pidStr);
			if (String(workbench.projectId ?? pidStr) === pidStr) {
				this.electricalZones = rows;
				this.electricalZonesProjectId = pidStr;
			}
			return rows;
		} catch {
			return this.electricalZones;
		}
	}

	setElectricalZones(rows: ElectricalZone[], projectId?: string | number | null) {
		const pid = projectId ?? workbench.projectId;
		this.electricalZones = rows.map((r) => ({ ...r }));
		this.electricalZonesProjectId = pid ? String(pid) : null;
	}
	topsCompartmentGroups = $derived<TopsDerivedCompartmentGroup[]>(
		deriveCompartmentGroupsFromTops(this.wells, {
			mode: 'block_system',
			selectedBlocks: workbench.selectedBlocks,
			selectedPressureSystems: workbench.selectedPressureSystems
		})
	);
	allCurves = $derived<string[]>(this.summary?.all_curves ?? []);

	static readonly COMPUTED_CURVE_KEYS = [
		'VCLAY',
		'PHIT',
		'PERM',
		'SWT',
		'ROCK_FLAG',
		'PERM_TRANS',
		'SWIRR',
		'SHF'
	] as const;

	getWellZoneCurves(w: WellSummaryItem | undefined | null, zoneName: string): string[] | null {
		if (!w || !zoneName) return null;
		const zNorm = zoneName.trim().toLowerCase();
		const zMap = w.zone_curves ?? {};
		for (const [k, crvs] of Object.entries(zMap)) {
			if (k.trim().toLowerCase() === zNorm && Array.isArray(crvs)) {
				return crvs;
			}
		}
		const foundTop = (w.formation_tops ?? []).find(
			(t) => t.name.trim().toLowerCase() === zNorm
		);
		if (foundTop && Array.isArray(foundTop.curves)) {
			return foundTop.curves;
		}
		return null;
	}

	getWellZoneAncillary(
		w: WellSummaryItem | undefined | null,
		zoneName: string
	): ZoneAncillarySummary | null {
		if (!w || !zoneName) return null;
		const zaMap = w.zone_ancillary ?? {};
		if (zoneName in zaMap) {
			return zaMap[zoneName] ?? null;
		}
		const zNorm = zoneName.trim().toLowerCase();
		for (const [k, val] of Object.entries(zaMap)) {
			if (k.trim().toLowerCase() === zNorm) {
				return val ?? null;
			}
		}
		return null;
	}

	getFieldZoneInventory(zoneName: string): FieldZoneInventorySummary | null {
		const map = this.summary?.zone_inventory_summary ?? {};
		if (zoneName in map) {
			return map[zoneName] ?? null;
		}
		const zNorm = zoneName.trim().toLowerCase();
		for (const [k, val] of Object.entries(map)) {
			if (k.trim().toLowerCase() === zNorm) {
				return val ?? null;
			}
		}
		return null;
	}

	wellHasCurveInZone(
		w: WellSummaryItem | undefined | null,
		curve: string,
		zoneName?: string | null
	): boolean {
		if (!w) return false;
		const cUp = curve.toUpperCase();
		if (zoneName && zoneName.trim().length > 0) {
			const zCurves = this.getWellZoneCurves(w, zoneName);
			if (!zCurves) return false;
			return zCurves.includes(cUp);
		}
		const rawCurves = w.curves ?? (w as any).available_curves ?? [];
		if (cUp === 'TVD' || cUp === 'TVDSS') return this.wellHasTvd(w);
		if (cUp === 'VCLAY') {
			return (
				rawCurves.includes('VCLAY') ||
				rawCurves.includes('VSH') ||
				rawCurves.includes('VSHALE') ||
				rawCurves.includes('VCL') ||
				rawCurves.includes('VSH_GR')
			);
		}
		if (cUp === 'SHF') {
			return rawCurves.includes('SHF') || rawCurves.includes('SW_SHF');
		}
		return rawCurves.includes(cUp);
	}

	getWellZoneComputedCurves(w: WellSummaryItem | undefined | null, zoneName: string): string[] {
		const zCurves = this.getWellZoneCurves(w, zoneName);
		if (!zCurves) return [];
		return ProjectDataState.COMPUTED_CURVE_KEYS.filter((ck) => zCurves.includes(ck));
	}

	wellHasTvd(w: WellSummaryItem | undefined | null): boolean {
		if (!w) return false;
		const curves = w.curves ?? (w as any).available_curves ?? [];
		return (
			curves.includes('TVD') ||
			curves.includes('TVDSS') ||
			curves.includes('DEPT_TVD') ||
			curves.includes('DEPTH_TVD') ||
			(w.survey_count ?? 0) >= 2
		);
	}

	wellHasCorePhiK(w: WellSummaryItem | undefined | null): boolean {
		if (!w) return false;
		const curves = w.curves ?? (w as any).available_curves ?? [];
		const hasCoreCurve =
			(curves.includes('CPORE') || curves.includes('CORE_POR')) &&
			(curves.includes('CPERM') || curves.includes('CORE_PERM'));
		return hasCoreCurve || (w.core_sample_count ?? w.core_samples_count ?? 0) > 0;
	}

	wellHasLogPhiK(w: WellSummaryItem | undefined | null): boolean {
		if (!w) return false;
		const curves = w.curves ?? (w as any).available_curves ?? [];
		const hasPhi =
			curves.includes('PHIE') ||
			curves.includes('PHIT') ||
			curves.includes('POROSITY') ||
			curves.includes('POR');
		const hasPerm =
			curves.includes('PERM') ||
			curves.includes('KLOGH') ||
			curves.includes('PERMEABILITY');
		return hasPhi && hasPerm;
	}

	wellHasLogPhiKFor(w: WellSummaryItem | undefined | null, curve: LogPoroCurve): boolean {
		if (!w) return false;
		const curves = w.curves ?? (w as any).available_curves ?? [];
		const hasPerm =
			curves.includes('PERM') ||
			curves.includes('KLOGH') ||
			curves.includes('PERMEABILITY');
		return curves.includes(curve) && hasPerm;
	}

	activeWells = $derived<WellSummaryItem[]>(
		this.selectedWellNames.length > 0
			? this.wells.filter((w) => this.selectedWellNames.includes(w.name))
			: this.wells
	);
	orderedZones = $derived<OrderedZoneItem[]>(
		buildOrderedZones({
			scope: 'multi-well',
			wellTops: wellData.tops,
			projectWells: this.activeWells,
			allZones:
				this.selectedWellNames.length > 0 &&
				this.selectedWellNames.length < this.wells.length
					? []
					: this.allZones
		})
	);
	wellsWithCorePhiK = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => this.wellHasCorePhiK(w))
	);
	wellsWithLogPhiK = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => this.wellHasLogPhiK(w))
	);
	wellsWithPhiePhiK = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => this.wellHasLogPhiKFor(w, 'PHIE'))
	);
	wellsWithPhitPhiK = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => this.wellHasLogPhiKFor(w, 'PHIT'))
	);
	wellsWithVsh = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => {
			const curves = w.curves ?? (w as any).available_curves ?? [];
			return ['VSHALE', 'VSH', 'VSH_GR', 'VSH_DN', 'VSH_TS', 'VCLAY', 'VCL'].some((c) =>
				curves.includes(c)
			);
		})
	);
	wellsWithSwirr = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => {
			const curves = w.curves ?? (w as any).available_curves ?? [];
			return ['SWIRR', 'SWI', 'SW_IRR', 'SWIR'].some((c) => curves.includes(c));
		})
	);
	wellsWithDt = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => {
			const curves = w.curves ?? (w as any).available_curves ?? [];
			return ['DT', 'DTC', 'DTCO', 'AC', 'DT4P'].some((c) => curves.includes(c));
		})
	);
	totalCorePlugCount = $derived<number>(
		this.activeWells.reduce(
			(sum, w) => sum + (w.core_sample_count ?? w.core_samples_count ?? 0),
			0
		)
	);
	wellsWithTvd = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => this.wellHasTvd(w))
	);
	wellsWithoutTvd = $derived<WellSummaryItem[]>(
		this.activeWells.filter((w) => !this.wellHasTvd(w))
	);
	activeWellHasTvd = $derived<boolean>(
		Boolean(
			(wellData.curves['TVD'] &&
				wellData.curves['TVD'].some((v) => v !== null && Number.isFinite(v))) ||
				(wellData.curves['TVDSS'] &&
					wellData.curves['TVDSS'].some((v) => v !== null && Number.isFinite(v))) ||
				this.wellHasTvd(this.wells.find((w) => w.name === workbench.wellId))
		)
	);

	markMultiWellComputed(moduleKey: MultiWellSaveModule) {
		this.pendingMultiWellModules = {
			...this.pendingMultiWellModules,
			[moduleKey]: true
		};
		this.pendingProjectParamSnapshots[moduleKey] = this.snapshotProjectParams(moduleKey);
	}

	// ---------------------------------------------------------------------------
	// Project-level (multi-well) parameter persistence keyed by zone selection
	// ---------------------------------------------------------------------------

	private pickFields(keys: readonly string[]): Record<string, any> {
		const self = this as unknown as Record<string, any>;
		return Object.fromEntries(keys.map((k) => [k, clone(self[k])]));
	}

	private assignFields(keys: readonly string[], src: Record<string, any> | null | undefined) {
		if (!src || typeof src !== 'object') return;
		const self = this as unknown as Record<string, any>;
		for (const k of keys) {
			if (!(k in src)) continue;
			const nv = src[k];
			const cur = self[k];
			if (nv === undefined || nv === null) continue;
			if (Array.isArray(cur) ? Array.isArray(nv) : typeof cur === typeof nv) {
				if (typeof nv === 'number' && !Number.isFinite(nv)) continue;
				self[k] = clone(nv);
			}
		}
	}

	getProjectParams(module: ProjectParamModuleKey): Record<string, any> {
		switch (module) {
			case 'mw-qaqc':
				return clone(this.mwQaqcParams);
			case 'rock-typing':
				return this.pickFields(ROCK_TYPING_PARAM_KEYS);
			case 'perm-transform': {
				const fits = this.permTransformResult?.fits;
				const globalFit = this.permTransformResult?.global_fit;
				const savedFits: Record<string, PermTransformSavedFit> = {};
				const serializeFit = (v: PermTransformFitEntry): PermTransformSavedFit => {
					const out: PermTransformSavedFit = { a: Number(v.a), b: Number(v.b) };
					if (v.extra_coeffs && Object.keys(v.extra_coeffs).length > 0) {
						out.extra_coeffs = Object.fromEntries(
							Object.entries(v.extra_coeffs)
								.filter(([, cv]) => Number.isFinite(Number(cv)))
								.map(([pk, cv]) => [pk, Number(cv)])
						);
					}
					if (v.c !== undefined && v.c !== null && Number.isFinite(Number(v.c))) {
						out.c = Number(v.c);
					}
					return out;
				};
				if (this.permTransformManualEdits) {
					if (fits) {
						for (const [k, v] of Object.entries(fits)) {
							if (v && Number.isFinite(Number(v.a)) && Number.isFinite(Number(v.b))) {
								savedFits[k] = serializeFit(v);
							}
						}
					}
					if (
						globalFit &&
						Number.isFinite(Number(globalFit.a)) &&
						Number.isFinite(Number(globalFit.b))
					) {
						savedFits['global'] = serializeFit(globalFit);
					}
				}
				return {
					permTransformDataSource: this.permTransformDataSource,
					permTransformLogPoroCurve: this.permTransformLogPoroCurve,
					permTransformFitScope: this.permTransformFitScope,
					permTransformEquationType: this.permTransformEquationType,
					permTransformExtraPredictors: clone(this.permTransformExtraPredictors),
					permTransformVshCurve: this.permTransformVshCurve,
					permTransformConstrainPhysical: this.permTransformConstrainPhysical,
					permTransformCloudEstimator: this.permTransformCloudEstimator,
					permTransformCloudNBins: this.permTransformCloudNBins,
					permTransformCloudBandwidth: this.permTransformCloudBandwidth,
					permTransformCloudVariogramModel: this.permTransformCloudVariogramModel,
					permTransformCloudAutoVariogram: this.permTransformCloudAutoVariogram,
					permTransformCloudVerticalRange: this.permTransformCloudVerticalRange,
					permTransformCloudNugget: this.permTransformCloudNugget,
					permTransformCloudNRealizations: this.permTransformCloudNRealizations,
					permTransformCloudRealizationIndex: this.permTransformCloudRealizationIndex,
					permTransformCloudSeed: this.permTransformCloudSeed,
					permTransformCloudConditionToCore: this.permTransformCloudConditionToCore,
					permTransformCloudVarianceScale: this.permTransformCloudVarianceScale,
					permTransformCloudCoVariable: this.permTransformCloudCoVariable,
					manualEdits: this.permTransformManualEdits,
					fits:
						this.permTransformManualEdits && Object.keys(savedFits).length > 0
							? savedFits
							: null
				};
			}
			case 'swirr-corr':
				return {
					swirrConfig: clone(this.swirrConfig),
					swirrInputCols: clone(this.swirrInputCols),
					swirrManualRuleOverride: this.swirrManualRuleOverride,
					shfManualFitOverride: this.shfManualFitOverride,
					scalFluidLabOverrides: clone(this.scalFluidLabOverrides)
				};
			case 'shf': {
				const sr = this.shfResult;
				return {
					shfParams: clone(this.shfParams),
					shfOpt: clone(this.shfOptParams),
					fits:
						sr?.fits && Object.keys(sr.fits).length > 0
							? {
									model: sr.model ?? this.shfParams.model,
									calibration_source:
										sr.calibration_source ?? this.shfParams.calibrationSource,
									pseudo_j_form:
										sr.pseudo_j_form ?? this.shfParams.pseudoJForm,
									pseudo_j_pair:
										sr.pseudo_j_pair ?? this.shfParams.pseudoJPair,
									fit_scope: sr.fit_scope ?? this.shfParams.fitScope ?? 'per_rt',
									j_sat_mode: sr.j_sat_mode ?? this.shfParams.jSatMode,
									fits: clone(sr.fits)
								}
							: null
				};
			}
			case 'rt-classifier':
				return this.pickFields(RT_CLASSIFIER_PARAM_KEYS);
			case 'ml-training':
				return clone(this.mlTrainerParams);
			case 'relperm':
				return {
					relperm_rt_sets: clone(this.relpermRtSets),
					relperm_gas_oil_rt_sets: clone(this.relpermGasOilRtSets),
					relperm_gas_water_rt_sets: clone(this.relpermGasWaterRtSets),
					relperm_fit_objective: this.relpermFitObjective,
					relperm_rebase_kabs: this.relpermRebaseKabs,
					relperm_sync_kro_endpoint: this.relpermSyncKroEndpoint,
					hysteresis_land_c: this.relpermHysteresisLandC,
					hysteresis_model: this.relpermHysteresisModel,
					ift_og: workbench.scalParams.ift_og,
					theta_og: workbench.scalParams.theta_og,
					excluded_tests: [...this.relpermExcludedTests],
					process: this.relpermProcess,
					endpoint_stat: this.relpermEndpointStat,
					methods: [...this.relpermMethods]
				};
		}
	}

	applyProjectParams(module: ProjectParamModuleKey, p: Record<string, any>) {
		if (!p || typeof p !== 'object') return;
		switch (module) {
			case 'mw-qaqc':
				assignKnown(this.mwQaqcParams, p);
				if (p.badhole) assignKnown(this.mwQaqcParams.badhole, p.badhole);
				break;
			case 'rock-typing':
				this.assignFields(ROCK_TYPING_PARAM_KEYS, p);
				break;
			case 'perm-transform':
				this.assignFields(
					[
						'permTransformDataSource',
						'permTransformLogPoroCurve',
						'permTransformFitScope',
						'permTransformEquationType',
						'permTransformExtraPredictors',
						'permTransformVshCurve',
						'permTransformConstrainPhysical',
						'permTransformCloudEstimator',
						'permTransformCloudNBins',
						'permTransformCloudBandwidth',
						'permTransformCloudVariogramModel',
						'permTransformCloudAutoVariogram',
						'permTransformCloudVerticalRange',
						'permTransformCloudNugget',
						'permTransformCloudNRealizations',
						'permTransformCloudRealizationIndex',
						'permTransformCloudSeed',
						'permTransformCloudConditionToCore',
						'permTransformCloudVarianceScale',
						'permTransformCloudCoVariable'
					],
					p
				);
				if (p.manualEdits && p.fits && typeof p.fits === 'object') {
					this.permTransformSavedFits = clone(p.fits);
					this.permTransformManualEdits = true;
				} else {
					this.permTransformSavedFits = null;
					this.permTransformManualEdits = false;
				}
				break;
			case 'swirr-corr':
				assignKnown(this.swirrConfig, p.swirrConfig);
				// Sanitise the restored group filter (older saves may lack it or use raw labels).
				this.swirrConfig.methods = Array.isArray(this.swirrConfig.methods)
					? [...new Set(this.swirrConfig.methods.map((m) => normalizeScalMethod(String(m))))]
					: [];
				this.swirrConfig.cycles = Array.isArray(this.swirrConfig.cycles)
					? [
							...new Set(
								this.swirrConfig.cycles
									.map((c) => String(c).trim().toLowerCase())
									.map((c) => (c.startsWith('imb') ? 'imbibition' : 'drainage') as ScalCycle)
							)
						]
					: [];
				assignKnown(this.swirrInputCols, p.swirrInputCols);
				if (typeof p.swirrManualRuleOverride === 'boolean') {
					this.swirrManualRuleOverride = p.swirrManualRuleOverride;
				}
				if (typeof p.shfManualFitOverride === 'boolean') {
					this.shfManualFitOverride = p.shfManualFitOverride;
				}
				if (p.scalFluidLabOverrides && typeof p.scalFluidLabOverrides === 'object') {
					Object.assign(this.scalFluidLabOverrides, p.scalFluidLabOverrides);
				}
				break;
			case 'shf':
				this.shfParams.zoneGroups = [];
				this.shfParams.fluidSystemByZone = {};
				this.shfParams.goc = null;
				this.shfParams.gocByZone = {};
				this.shfParams.mdtPriorsByZone = {};
				this.shfParams.activeSystem = 'ALL';
				assignKnown(this.shfParams, p.shfParams);
				if (Array.isArray(p.shfParams?.zoneGroups)) {
					this.shfParams.zoneGroups = p.shfParams.zoneGroups
						.filter(
							(g: any) =>
								g && typeof g.name === 'string' && Array.isArray(g.zones)
						)
						.map((g: any, idx: number) => ({
							id:
								typeof g.id === 'string' && g.id
									? g.id
									: `shf_grp_restored_${idx}`,
							name: String(g.name).trim(),
							zones: g.zones.map((z: any) => String(z).trim()).filter(Boolean)
						}));
				} else {
					this.shfParams.zoneGroups = [];
				}
				if (
					p.shfParams?.fluidSystemByZone &&
					typeof p.shfParams.fluidSystemByZone === 'object'
				) {
					const cleanFl: Record<string, ShfFluidSystemMode> = {};
					for (const [k, v] of Object.entries(p.shfParams.fluidSystemByZone)) {
						const norm = String(v || '').trim().toLowerCase();
						if (
							k &&
							(norm === 'auto' ||
								norm === 'oil' ||
								norm === 'gas' ||
								norm === 'gas_oil_water')
						) {
							cleanFl[k] = norm as ShfFluidSystemMode;
						}
					}
					this.shfParams.fluidSystemByZone = cleanFl;
				} else {
					this.shfParams.fluidSystemByZone = {};
				}
				if (p.shfParams?.gocByZone && typeof p.shfParams.gocByZone === 'object') {
					const cleanGoc: Record<string, number> = {};
					for (const [k, v] of Object.entries(p.shfParams.gocByZone)) {
						const n = Number(v);
						if (k && Number.isFinite(n)) cleanGoc[k] = n;
					}
					this.shfParams.gocByZone = cleanGoc;
				}
				if (
					p.shfParams?.mdtPriorsByZone &&
					typeof p.shfParams.mdtPriorsByZone === 'object'
				) {
					const cleanPriors: Record<string, ShfMdtPrior> = {};
					for (const [k, v] of Object.entries(p.shfParams.mdtPriorsByZone)) {
						const pv = v as any;
						if (k && pv && typeof pv === 'object' && Number.isFinite(Number(pv.fwl))) {
							cleanPriors[k] = {
								fwl: Number(pv.fwl),
								...(Number.isFinite(Number(pv.p10)) ? { p10: Number(pv.p10) } : {}),
								...(Number.isFinite(Number(pv.p90)) ? { p90: Number(pv.p90) } : {}),
								...(Number.isFinite(Number(pv.tolerance))
									? { tolerance: Number(pv.tolerance) }
									: {}),
								...(typeof pv.source === 'string' ? { source: pv.source } : {})
							};
						}
					}
					this.shfParams.mdtPriorsByZone = cleanPriors;
				}
				if (!this.shfParams.activeSystem) {
					this.shfParams.activeSystem = 'ALL';
				}
				assignKnown(this.shfOptParams, p.shfOpt);
				this.shfSavedFits = p.fits && typeof p.fits === 'object' ? clone(p.fits) : null;
				break;
			case 'rt-classifier':
				this.assignFields(RT_CLASSIFIER_PARAM_KEYS, p);
				break;
			case 'ml-training':
				assignKnown(this.mlTrainerParams, p);
				break;
			case 'relperm':
				this.relpermRtSets =
					p.relperm_rt_sets && typeof p.relperm_rt_sets === 'object'
						? clone(p.relperm_rt_sets)
						: {};
				this.relpermGasOilRtSets =
					p.relperm_gas_oil_rt_sets && typeof p.relperm_gas_oil_rt_sets === 'object'
						? clone(p.relperm_gas_oil_rt_sets)
						: {};
				this.relpermGasWaterRtSets =
					p.relperm_gas_water_rt_sets && typeof p.relperm_gas_water_rt_sets === 'object'
						? clone(p.relperm_gas_water_rt_sets)
						: {};
				if (
					p.relperm_fit_objective === 'linear' ||
					p.relperm_fit_objective === 'log' ||
					p.relperm_fit_objective === 'hybrid'
				) {
					this.relpermFitObjective = p.relperm_fit_objective;
				}
				if (typeof p.relperm_rebase_kabs === 'boolean') {
					this.relpermRebaseKabs = p.relperm_rebase_kabs;
				}
				if (typeof p.relperm_sync_kro_endpoint === 'boolean') {
					this.relpermSyncKroEndpoint = p.relperm_sync_kro_endpoint;
				}
				if (typeof p.hysteresis_land_c === 'number' && Number.isFinite(p.hysteresis_land_c)) {
					this.relpermHysteresisLandC = p.hysteresis_land_c;
				}
				if (p.hysteresis_model === 'killough' || p.hysteresis_model === 'carlson') {
					this.relpermHysteresisModel = p.hysteresis_model;
				}
				if (typeof p.ift_og === 'number' && Number.isFinite(p.ift_og)) {
					workbench.scalParams.ift_og = p.ift_og;
				}
				if (typeof p.theta_og === 'number' && Number.isFinite(p.theta_og)) {
					workbench.scalParams.theta_og = p.theta_og;
				}
				this.relpermExcludedTests = Array.isArray(p.excluded_tests)
					? p.excluded_tests.map((t: any) => String(t))
					: [];
				if (p.process === 'imbibition' || p.process === 'drainage') {
					this.relpermProcess = p.process;
				}
				if (p.endpoint_stat === 'mean' || p.endpoint_stat === 'median') {
					this.relpermEndpointStat = p.endpoint_stat;
				}
				this.relpermMethods = Array.isArray(p.methods)
					? (p.methods as unknown[])
							.map((m) => normalizeKrMethod(String(m)))
							.filter((m, i, arr) => arr.indexOf(m) === i)
					: [];
				break;
		}
		// Enforce project-level SSOT basis contract over any legacy per-module parameter snapshot
		this.syncAllModulesToBasis(this.poroSatBasis);
	}

	snapshotProjectParams(module: ProjectParamModuleKey): ProjectParamsSnapshot {
		const zones = workbench.selectedZones.length > 0 ? [...workbench.selectedZones] : null;
		const wells =
			module === 'ml-training' && this.mlTrainerParams.selectedWells.length > 0
				? [...this.mlTrainerParams.selectedWells]
				: this.selectedWellNames.length > 0
					? [...this.selectedWellNames]
					: null;
		return {
			key: zoneSelectionKey(zones),
			label: zoneSelectionLabel(zones),
			selection: { zones, well_names: wells },
			params: this.getProjectParams(module)
		};
	}

	resetProjectParamState() {
		this.projectModuleParams = {};
		this.pendingProjectParamSnapshots = {};
		this.permTransformSavedFits = null;
		this.shfSavedFits = null;
		this.relpermRtSets = {};
		this.relpermExcludedTests = [];
		this.shfParams.zoneGroups = [];
		this.shfParams.fluidSystemByZone = {};
		this.shfParams.activeSystem = 'ALL';
		this.shfParams.fwlByZone = {};
		this.shfParams.goc = null;
		this.shfParams.gocByZone = {};
		this.shfParams.mdtPriorsByZone = {};
		this.shfOptParams.mdtTolerance = null;
		projectParams.reset();
	}

	/** Load saved project-level module parameters for `pid` from the backend. */
	async loadProjectModuleParams(pid: string): Promise<void> {
		try {
			const res = await getJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/module_params`
			);
			if (workbench.projectId !== pid) return;
			this.projectModuleParams = (res?.module_params ?? {}) as ProjectModuleParamsMap;
		} catch {
			if (workbench.projectId !== pid) return;
			this.projectModuleParams = {};
		}
		projectParams.setCounts(this.projectModuleParams);
		projectParams.loadGeneration += 1;
		this.applyGrainDensityCorrelation();
	}

	/**
	 * Apply the project-scoped grain density correlation (stored under the `grain_density`
	 * module key) into `workbench.scalParams` so it is shared across all wells in the project
	 * and consumed by the Lithology & Porosity density-porosity calculation.
	 */
	applyGrainDensityCorrelation() {
		const modMap = (this.projectModuleParams || {})['grain_density' as ProjectParamModuleKey];
		const resolved = resolveMatchingProjectParamsEntry(modMap, workbench.selectedZones);
		const p = resolved?.entry?.params;
		if (!p || typeof p !== 'object') return;
		const sp = workbench.scalParams;
		if (typeof p.gd_driver_col === 'string') sp.gd_driver_col = p.gd_driver_col;
		if (Number.isFinite(Number(p.gd_rho_ma_clean))) sp.gd_rho_ma_clean = Number(p.gd_rho_ma_clean);
		if (Number.isFinite(Number(p.gd_k))) sp.gd_k = Number(p.gd_k);
		if (Number.isFinite(Number(p.gd_driver_clean))) sp.gd_driver_clean = Number(p.gd_driver_clean);
		if (Number.isFinite(Number(p.gd_rho_ma_min))) sp.gd_rho_ma_min = Number(p.gd_rho_ma_min);
		if (Number.isFinite(Number(p.gd_rho_ma_max))) sp.gd_rho_ma_max = Number(p.gd_rho_ma_max);
		sp.gd_r2 = p.gd_r2 ?? null;
		sp.gd_rmse = p.gd_rmse ?? null;
		sp.gd_count = p.gd_count ?? null;
		sp.gd_calibrated = Boolean(p.gd_calibrated);
		sp.gd_enabled = Boolean(p.gd_enabled);
	}

	/** Apply zone-key matches (exact, bundle subset, or fallback) from saved project parameters to all multi-well modules. */
	applyProjectParamsForCurrentSelection() {
		const mp = this.projectModuleParams || {};
		const key = zoneSelectionKey();
		const label = zoneSelectionLabel();
		for (const module of PROJECT_PARAM_MODULE_KEYS) {
			const modMap = mp[module];
			const resolved = resolveMatchingProjectParamsEntry(modMap, workbench.selectedZones);
			if (resolved?.entry?.params) {
				try {
					this.applyProjectParams(module, resolved.entry.params);
				} catch {
					// Ignore malformed saved entry; keep current values
				}
			}
			projectParams.setStatus(
				module,
				key,
				label,
				resolved?.entry ?? null,
				resolved?.matchType ?? 'exact'
			);
		}
		projectParams.setCounts(mp);
		// Saved params can land after the SCAL plugs were fetched (e.g. hard refresh). The group
		// filter and overrides are applied client-side, so re-run that pipeline on loaded data.
		if (
			this.swirrResult?.plugs?.length &&
			this.swirrResultProjectId === String(workbench.projectId)
		) {
			this.recomputeSwirrClientSide(!this.swirrManualRuleOverride, !this.shfManualFitOverride);
		}
	}

	/**
	 * Persist parameter snapshots for the given multi-well modules to the project config. Modules
	 * without a compute-time snapshot are skipped unless listed in `forceCurrent`.
	 */
	async persistProjectParams(
		modules: string[],
		forceCurrent: ProjectParamModuleKey[] = []
	): Promise<boolean> {
		const pid = workbench.projectId;
		if (!pid) return false;
		const entries: Array<{ module: ProjectParamModuleKey } & ProjectParamsSnapshot> = [];
		for (const m of new Set([...modules, ...forceCurrent])) {
			if (!isProjectParamModuleKey(m)) continue;
			const snap =
				this.pendingProjectParamSnapshots[m] ??
				(forceCurrent.includes(m) ? this.snapshotProjectParams(m) : undefined);
			if (snap) entries.push({ module: m, ...snap });
		}
		if (entries.length === 0) return false;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/module_params`,
				{
					entries: entries.map((e) => ({
						module: e.module,
						key: e.key,
						label: e.label,
						selection: e.selection,
						params: e.params
					}))
				}
			);
			if (workbench.projectId !== pid) return false;
			const mp = (res?.module_params ?? {}) as ProjectModuleParamsMap;
			this.projectModuleParams = mp;
			const curKey = zoneSelectionKey();
			for (const e of entries) {
				delete this.pendingProjectParamSnapshots[e.module];
				if (e.key === curKey) {
					projectParams.setStatus(e.module, e.key, e.label, mp[e.module]?.[e.key] ?? null);
				}
			}
			projectParams.setCounts(mp);
			return true;
		} catch (e: any) {
			appStatus.warn(`Parameters could not be saved: ${e?.message ?? e}`);
			return false;
		}
	}

	/** Execute a project-wide or subset QA/QC curve reset (restore *_ORI backups or clear derived curves). */
	async resetProjectQaqc(opts: {
		action: 'restore_ori' | 'clear_curves';
		wellNames?: string[] | null;
		curves?: string[];
		suffixes?: string[];
		groups?: string[];
		dropOri?: boolean;
		save?: boolean;
		successMessage?: string;
	}): Promise<{
		affected_wells: string[];
		wells_count: number;
		restored_curves: string[];
		cleared_curves: string[];
	} | null> {
		const pid = workbench.projectId;
		if (!pid) return null;
		this.isComputingMultiWell = true;
		this.error = null;
		try {
			const res = await postJson<{
				affected_wells: string[];
				wells_count: number;
				restored_curves: string[];
				cleared_curves: string[];
			}>(`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/qaqc/reset`, {
				action: opts.action,
				well_names: opts.wellNames ?? null,
				curves: opts.curves ?? null,
				suffixes: opts.suffixes ?? null,
				groups: opts.groups ?? null,
				drop_ori: opts.dropOri ?? true,
				save: opts.save ?? true
			});
			await this.refreshSummary(pid);
			this.notifyConditioningChanged({ refreshSummary: false, reloadActiveWell: false });
			if (workbench.wellId) {
				await wellData.loadWellBundle(pid, workbench.wellId);
			}
			const msg =
				opts.successMessage ??
				(opts.action === 'restore_ori'
					? `Restored ${res.restored_curves.join(', ') || 'raw curves'} across ${res.wells_count} well(s) ✓`
					: `Cleared ${res.cleared_curves.join(', ') || 'derived curves'} across ${res.wells_count} well(s) ✓`);
			wellData.lastSavedMessage = msg;
			appStatus.success(msg);
			return res;
		} catch (e: any) {
			this.error = e?.message || 'Reset failed';
			appStatus.error(this.error ?? 'Reset failed');
			return null;
		} finally {
			this.isComputingMultiWell = false;
		}
	}

	/** Reset rock typing and classifier results and saved parameters to defaults (optionally clearing saved DRT curves). */
	async resetRockTyping(clearWellCurves: boolean = false): Promise<void> {
		this.rockTypingResult = null;
		this.drtClassifierPropagated = false;
		if (workbench.projectId) {
			await projectParams.deleteAllForModule(workbench.projectId, 'rock-typing', this.projectModuleParams);
			await projectParams.deleteAllForModule(workbench.projectId, 'rt-classifier', this.projectModuleParams);
			if (clearWellCurves) {
				await this.resetProjectQaqc({
					action: 'clear_curves',
					curves: ['ROCK_FLAG', 'ROCK_FLAG_ML', 'FZI', 'R35', 'RFN'],
					save: true,
					successMessage: 'Rock typing parameters and saved DRT curves cleared ✓'
				});
				return;
			}
		}
		appStatus.success('Rock typing and classifier reset to regional defaults');
	}

	/** Reset Perm Transform fits and optionally clear saved PERM_TRANS curves across wells. */
	async resetPermTransform(clearWellCurves: boolean = false): Promise<void> {
		this.permTransformFitScope = 'per_rt';
		this.permTransformEquationType = 'power_law';
		this.permTransformExtraPredictors = [];
		this.permTransformVshCurve = 'auto';
		this.permTransformConstrainPhysical = true;
		this.permTransformManualEdits = false;
		this.permTransformSavedFits = null;
		this.permTransformResult = null;
		if (workbench.projectId) {
			await projectParams.deleteAllForModule(workbench.projectId, 'perm-transform', this.projectModuleParams);
			if (clearWellCurves) {
				await this.resetProjectQaqc({
					action: 'clear_curves',
					curves: ['PERM_TRANS'],
					save: true,
					successMessage: 'Perm transform reset and PERM_TRANS cleared across wells ✓'
				});
				return;
			}
		}
		appStatus.success('Perm transform reset to regional defaults');
	}

	/** Reset SCAL plug fittings, Swirr correlation, and SWOF simulation deck (optionally clearing SWIRR curves). */
	async resetScalFits(clearWellCurves: boolean = false): Promise<void> {
		this.swirrConfig.referencePcPsi = 100.0;
		this.swirrConfig.extractionMode = 'cutoff_pc';
		this.swirrConfig.equationType = 'rqi_power';
		this.swirrConfig.fitScope = 'global';
		this.swirrConfig.excludedPlugIds = [];
		this.swirrConfig.excludedScalPointIds = [];
		this.swirrConfig.methods = [];
		this.swirrConfig.cycles = [];
		this.swirrResult = null;
		this.swirrResultProjectId = null;
		this.swirrApplyResult = null;
		this.scalFitResult = null;
		workbench.scalResult = null;
		this.focusedScalPlugId = null;
		this.selectedScalPointIds = [];
		if (workbench.projectId) {
			await projectParams.deleteAllForModule(workbench.projectId, 'swirr-corr', this.projectModuleParams);
			if (clearWellCurves) {
				await this.resetProjectQaqc({
					action: 'clear_curves',
					curves: ['SWIRR'],
					save: true,
					successMessage: 'SCAL fits reset and SWIRR curves cleared across wells ✓'
				});
				return;
			}
		}
		appStatus.success('SCAL & Swirr fittings reset to regional defaults');
	}

	/** Synchronize all single-well and multi-well modules strictly to the project SSOT basis contract. */
	syncAllModulesToBasis(basis: SatBasis) {
		const norm = normalizeSatBasis(basis);
		const c = satBasisCurves(norm);
		this.poroSatBasis = norm;
		workbench.setSatBasis(norm);
		this.drtLogPoroCurve = c.phi;
		this.permTransformLogPoroCurve = c.phi;
		this.shfParams.pseudoJPair = c.pseudoJPair;
		this.swirrInputCols.phieCol = c.phi;
	}

	/** Persist a new project-level SSOT basis contract ('total' PHIT/SWT or 'effective' PHIE/SWE). */
	async setProjectBasis(nextBasis: SatBasis): Promise<void> {
		const norm = normalizeSatBasis(nextBasis);
		const prev = this.poroSatBasis;
		this.syncAllModulesToBasis(norm);
		const pid = workbench.projectId;
		if (!pid) return;
		this.isUpdatingBasis = true;
		try {
			const res = await updateProjectBasis(pid, norm);
			const confirmed = normalizeSatBasis(res.poro_sat_basis);
			this.syncAllModulesToBasis(confirmed);
			if (this.summary) {
				this.summary = {
					...this.summary,
					poro_sat_basis: confirmed
				} as any;
			}
			const existing = this.projects.find((p) => String(p.project_id) === String(pid));
			if (existing) {
				this.upsertProject({ ...existing, poro_sat_basis: confirmed });
			}
			const c = satBasisCurves(confirmed);
			if (prev !== confirmed) {
				this.invalidateWellSectionCache();
				appStatus.info(
					`Project basis contract set to ${c.basisLabel}. Re-run saved fits/summaries if previously computed on ${c.otherPhi}/${c.otherSw}.`
				);
			}
		} catch (e: any) {
			this.syncAllModulesToBasis(prev);
			appStatus.error(e?.message || 'Failed to update project basis contract');
		} finally {
			this.isUpdatingBasis = false;
		}
	}

	/** Reset SHF model parameters, Leverett-J fits, and FWL datum (optionally clearing SHF / SW_SHF curves). */
	async resetShf(clearWellCurves: boolean = false): Promise<void> {
		this.shfParams.calibrationSource = 'scal';
		this.shfParams.pseudoJForm = 'leverett_pc';
		this.shfParams.pseudoJPair = satBasisCurves(this.poroSatBasis).pseudoJPair;
		this.shfParams.pseudoJVshMax = 0.45;
		this.shfParams.pseudoJPhiMin = 0.03;
		this.shfParams.pseudoJPermMin = 0.01;
		this.shfParams.pseudoJSwMin = 0.03;
		this.shfParams.pseudoJSwMax = 0.92;
		this.shfParams.pseudoJHMin = 0.5;
		this.shfParams.pseudoJUseBinning = true;
		this.shfParams.pseudoJNBins = 25;
		this.shfParams.pseudoJOverlayScal = true;
		this.shfParams.model = 'leverett_j';
		this.shfParams.fitScope = 'per_rt';
		this.shfParams.jSatMode = 'swn';
		this.shfParams.jNonCrossing = false;
		this.shfParams.swirrSource = 'lab_min';
		this.shfParams.unit = 'metric';
		this.shfParams.fwl = 2500.0;
		this.shfParams.fwlByZone = {};
		this.shfParams.goc = null;
		this.shfParams.gocByZone = {};
		this.shfParams.mdtPriorsByZone = {};
		this.shfParams.zoneGroups = [];
		this.shfParams.activeSystem = 'ALL';
		this.shfParams.fluidSystemByZone = {};
		this.shfOptParams.mdtTolerance = null;
		this.shfParams.ift = 30.0;
		this.shfParams.theta = 30.0;
		this.shfParams.gw = 1.05;
		this.shfParams.ghc = 0.8;
		this.shfParams.fluidSystem = 'auto';
		this.shfParams.useFluidTyping = true;
		this.shfParams.ggas = 0.15;
		this.shfParams.iftGas = 70.0;
		this.shfOptParams.solvePerZone = false;
		this.shfOptParams.iterativePseudoJ = false;
		this.shfResult = null;
		this.scalFitResult = null;
		this.shfOptResult = null;
		this.shfSavedFits = null;
		if (workbench.projectId) {
			await projectParams.deleteAllForModule(workbench.projectId, 'shf', this.projectModuleParams);
			if (clearWellCurves) {
				await this.resetProjectQaqc({
					action: 'clear_curves',
					curves: ['SHF', 'SW_SHF'],
					save: true,
					successMessage: 'SHF model reset and SHF / SW_SHF curves cleared across wells ✓'
				});
				return;
			}
		}
		appStatus.success('SHF model and FWL reset to regional defaults');
	}

	/** Delete auto-generated / optimized fluid contacts across project wells. */
	async deleteAutoContacts(zone?: string): Promise<number> {
		const pid = workbench.projectId;
		if (!pid) return 0;
		try {
			const res = await deleteFluidContacts(pid, { autoOnly: true, zone });
			const count = res?.deleted_count ?? 0;
			const autoNames = new Set(['GUT', 'GDT', 'OUT', 'ODT', 'WUT']);
			wellData.contacts = wellData.contacts.filter((c: any) => {
				if (zone && c.zone && c.zone !== zone) return true;
				const cName = c.name || c.type;
				if (autoNames.has(cName)) return false;
				const src = String(c.source || '').toLowerCase();
				if (src.includes('log evaluation') || src.includes('calculated') || src.includes('optimizer') || src.includes('fpt')) return false;
				return true;
			});
			for (const w of this.wells) {
				if (Array.isArray(w.fluid_contacts)) {
					w.fluid_contacts = w.fluid_contacts.filter((c: any) => {
						const cName = c.name || c.type;
						if (autoNames.has(cName)) return false;
						const src = String(c.source || '').toLowerCase();
						if (src.includes('log evaluation') || src.includes('calculated') || src.includes('optimizer') || src.includes('fpt')) return false;
						return true;
					});
				}
			}
			appStatus.success(`Deleted ${count} auto-generated fluid contact(s) across project`);
			return count;
		} catch (e: any) {
			appStatus.error(`Failed to delete fluid contacts: ${e?.message ?? e}`);
			return 0;
		}
	}

	private static readonly MULTI_WELL_PIPELINE: MultiWellSaveModule[] = [
		'rock-typing',
		'perm-transform',
		'swirr-corr',
		'shf'
	];

	hasPendingMultiWell(moduleKey: MultiWellSaveModule): boolean {
		return Boolean(this.pendingMultiWellModules[moduleKey]);
	}

	hasAnyPendingMultiWell(): boolean {
		return ProjectDataState.MULTI_WELL_PIPELINE.some((m) => Boolean(this.pendingMultiWellModules[m]));
	}

	async saveMultiWellComputed(
		moduleKey: MultiWellSaveModule,
		savePrecedingPending: boolean = true
	): Promise<boolean> {
		const pid = workbench.projectId;
		if (!pid) return false;

		const pipeline = ProjectDataState.MULTI_WELL_PIPELINE;
		const targetIdx = pipeline.indexOf(moduleKey);
		const modulesToSave: MultiWellSaveModule[] = [];

		if (savePrecedingPending && targetIdx >= 0) {
			for (let i = 0; i <= targetIdx; i++) {
				const m = pipeline[i];
				if (this.hasPendingMultiWell(m)) {
					modulesToSave.push(m);
				}
			}
		} else if (this.hasPendingMultiWell(moduleKey)) {
			modulesToSave.push(moduleKey);
		}

		if (modulesToSave.length === 0) return false;

		const savedLabels: string[] = [];
		let lastWellsCount = 0;
		for (const m of modulesToSave) {
			const res = await this.saveSingleMultiWellModule(pid, m);
			if (res) {
				savedLabels.push(res.curveLabel);
				lastWellsCount = res.savedWells;
			}
		}
		if (savedLabels.length === 0) return false;

		// Persist parameters for all saved pipeline modules
		await this.persistProjectParams(modulesToSave);
		for (const mk of modulesToSave) {
			const norm = normalizeProvenanceModuleKey(mk);
			const prevEnv = this.latestProvenanceByModule[norm];
			if (prevEnv && prevEnv.saved === false) {
				try {
					const persisted = await recordProjectCalcRun(pid, {
						module: norm,
						method: prevEnv.method || norm,
						ssot_anchor: prevEnv.ssot_anchor ?? null,
						ssot_anchors: prevEnv.ssot_anchors ?? [],
						params_used: prevEnv.params_used ?? {},
						output_curves: prevEnv.output_curves ?? [],
						input_curve_hashes: prevEnv.inputs ?? {},
						inputs_used: prevEnv.inputs_used ?? [],
						units: prevEnv.units ?? {},
						qc: prevEnv.qc ?? {},
						warnings: prevEnv.warnings ?? [],
						basis: prevEnv.basis ?? null,
						scope: prevEnv.scope ?? null,
						closure_checks: prevEnv.closure_checks ?? [],
						core_parity: prevEnv.core_parity ?? null,
						datum: prevEnv.datum ?? null,
						triggered_by: 'ui',
						param_origin: 'project'
					});
					this.setModuleProvenance(norm, persisted as CalculationProvenanceEnvelope);
				} catch {
					// Non-fatal provenance persistence error
				}
			}
		}
		const msg = `Saved ${savedLabels.join(', ')} (${lastWellsCount} wells) ✓`;
		wellData.lastSavedMessage = msg;
		appStatus.success(msg);
		void this.refreshSummary(pid);
		void this.refreshCalcRunHistory(pid);
		return true;
	}

	/**
	 * Robust log-space IRLS + non-crossing joint power-law fit y = a * x^(-b) across Rock Types.
	 * Guarantees that Rock Type curves do not cross anywhere on x in [0.01, 1.0]:
	 * In log-log space u = -ln(x) in [0, u_max], ln(y) = ln(a) + b*u is linear in u,
	 * so curve k lies strictly above curve k-1 on [0.01, 1.0] iff:
	 *   1) At x = 1.0 (u = 0): ln(a_k) >= ln(a_{k-1}) + delta
	 *   2) At x = 0.01 (u = u_max): ln(a_k) + b_k * u_max >= ln(a_{k-1}) + b_{k-1} * u_max + delta
	 */
	fitNonCrossingPowerLawByRf(
		xVals: number[],
		yVals: number[],
		rfVals: number[],
		excludedMask?: boolean[],
		ensureNonCrossing: boolean = true,
		isSaturationX: boolean = true,
		/**
		 * Normalised saturation (Swn) of each point. The Swirr / entry asymptote dampening is defined
		 * on Swn, so when fitting against raw Sw pass Swn here; otherwise raw Sw values near Swirr
		 * are treated as interior points and push the exponent to its upper clamp.
		 */
		edgeRef?: number[]
	): Record<string, { a: number; b: number; rmse?: number; r2?: number; count?: number }> {
		const byRf = new Map<
			number,
			{ lx: number[]; ly: number[]; x: number[]; e: number[]; y: number[]; w: number[] }
		>();
		for (let i = 0; i < xVals.length; i++) {
			if (excludedMask && excludedMask[i]) continue;
			const xv = xVals[i];
			const yv = yVals[i];
			const rf = rfVals[i] ?? 1;
			const minX = isSaturationX ? 0.005 : 1e-4;
			const maxX = isSaturationX ? 1.0 : 1e9;
			if (
				typeof xv === 'number' &&
				typeof yv === 'number' &&
				Number.isFinite(xv) &&
				Number.isFinite(yv) &&
				xv > minX &&
				xv <= maxX &&
				yv > 0
			) {
				if (!byRf.has(rf)) byRf.set(rf, { lx: [], ly: [], x: [], e: [], y: [], w: [] });
				const g = byRf.get(rf)!;
				const ev = edgeRef && Number.isFinite(edgeRef[i]) ? edgeRef[i] : xv;
				g.lx.push(-Math.log(xv));
				g.ly.push(Math.log(yv));
				g.x.push(xv);
				g.e.push(ev);
				g.y.push(yv);
				let wPrior = 1.0;
				if (isSaturationX) {
					if (ev <= 0.055) {
						wPrior = Math.pow(Math.max(0.05, (ev - 0.015) / 0.04), 2);
					} else if (ev >= 0.9) {
						wPrior = Math.pow(Math.max(0.15, (0.99 - ev) / 0.09), 2);
					}
				}
				g.w.push(wPrior);
			}
		}

		const sortedEntries = Array.from(byRf.entries())
			.filter(([, g]) => g.lx.length >= 2)
			.sort((a, b) => a[0] - b[0]);

		const out: Record<
			string,
			{ a: number; b: number; rmse?: number; r2?: number; count?: number }
		> = {};
		if (sortedEntries.length === 0) return out;

		const median = (arr: number[]): number => {
			if (arr.length === 0) return 0;
			const s = [...arr].sort((p, q) => p - q);
			const mid = Math.floor(s.length / 2);
			return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
		};

		// Step 1: Robust per-RT IRLS fit in log-space: ly = alpha + b * lx
		const indivFits: Array<{
			rf: number;
			alpha: number;
			b: number;
			a: number;
			weights: number[];
			lx: number[];
			ly: number[];
			x: number[];
			y: number[];
		}> = [];

		for (const [rf, g] of sortedEntries) {
			const n = g.lx.length;
			const coreSlopes: number[] = [];
			for (let i = 0; i < n; i++) {
				for (let j = i + 1; j < n; j++) {
					if (isSaturationX && (g.e[i] < 0.05 || g.e[i] > 0.9 || g.e[j] < 0.05 || g.e[j] > 0.9)) {
						continue;
					}
					const dx = g.lx[j] - g.lx[i];
					if (Math.abs(dx) > 0.08) {
						const sl = (g.ly[j] - g.ly[i]) / dx;
						if (sl > 0.05 && sl < 2.8) coreSlopes.push(sl);
					}
				}
			}

			let b = coreSlopes.length >= 3 ? median(coreSlopes) : 0.4;
			b = Math.min(2.6, Math.max(0.08, b));
			let alpha = median(g.ly.map((yv, idx) => yv - b * g.lx[idx]));

			let w = [...g.w];
			for (let iter = 0; iter < 8; iter++) {
				const resid = g.ly.map((yv, idx) => yv - (alpha + b * g.lx[idx]));
				const medR = median(resid);
				const absDev = resid.map((r) => Math.abs(r - medR));
				const mad = median(absDev);
				const scale = Math.max(1.4826 * mad, 0.12);

				w = g.w.map((wp, idx) => {
					const u = Math.abs(resid[idx]) / (3.2 * scale);
					const wTukey = u < 1.0 ? Math.pow(1.0 - u * u, 2) : 0.0;
					const wHuber =
						Math.abs(resid[idx]) <= 1.345 * scale
							? 1.0
							: (1.345 * scale) / Math.max(Math.abs(resid[idx]), 1e-8);
					return Math.max(wp * (0.65 * wTukey + 0.35 * wHuber), 1e-5);
				});

				const wSum = w.reduce((acc, v) => acc + v, 0);
				if (wSum <= 1e-8) break;
				const mx = w.reduce((acc, v, idx) => acc + v * g.lx[idx], 0) / wSum;
				const my = w.reduce((acc, v, idx) => acc + v * g.ly[idx], 0) / wSum;
				let num = 0;
				let den = 0;
				for (let k = 0; k < n; k++) {
					num += w[k] * (g.lx[k] - mx) * (g.ly[k] - my);
					den += w[k] * (g.lx[k] - mx) * (g.lx[k] - mx);
				}
				if (den > 1e-8) {
					b = Math.min(2.6, Math.max(0.08, num / den));
					alpha = my - b * mx;
				}
			}

			const a = Math.min(50.0, Math.max(1e-4, Math.exp(alpha)));
			indivFits.push({
				rf,
				alpha: Math.log(a),
				b,
				a,
				weights: w,
				lx: g.lx,
				ly: g.ly,
				x: g.x,
				y: g.y
			});
		}

		// Step 2: Enforce strict non-crossing across Rock Types over x in [0.01, 1.0]
		if (ensureNonCrossing && indivFits.length >= 2) {
			const uMax = -Math.log(0.01); // ~4.605170186
			const delta = 0.045; // minimum log-J separation (~4.6%) at both x=1.0 and x=0.01

			// Order Rock Types by their mid-range log-J value at x = 0.30 (u = -ln(0.30) ~ 1.204)
			// In standard DRT/FZI ordering, lower Rock Type index = higher permeability = lower J curve,
			// and higher Rock Type index = tighter rock = higher J curve.
			// Check whether the general trend with rf is increasing or decreasing, and enforce monotonic ordering.
			const uMid = -Math.log(0.3);
			let trendScore = 0;
			for (let k = 1; k < indivFits.length; k++) {
				const prevMid = indivFits[k - 1].alpha + indivFits[k - 1].b * uMid;
				const curMid = indivFits[k].alpha + indivFits[k].b * uMid;
				trendScore += curMid - prevMid;
			}
			// Order curves from lowest J curve to highest J curve
			const ordered =
				trendScore >= -0.05 ? [...indivFits] : [...indivFits].reverse();

			const m = ordered.length;
			// Compute weighted shared slope bShared as regularizer
			let bWeightedSum = 0;
			let bWeightTot = 0;
			for (const f of ordered) {
				const wt = Math.sqrt(f.lx.length);
				bWeightedSum += wt * f.b;
				bWeightTot += wt;
			}
			const bShared = Math.min(
				2.4,
				Math.max(0.12, bWeightTot > 0 ? bWeightedSum / bWeightTot : 0.4)
			);

			// Endpoints R_k = ln(a_k) at u=0 (x=1.0), and L_k = ln(a_k) + b_k * uMax at u=uMax (x=0.01)
			const R = ordered.map((f) => f.alpha);
			const L = ordered.map((f) => f.alpha + f.b * uMax);

			// Alternating projection + weighted coordinate descent on (R_k, L_k)
			// Subject to:
			//   R_k - R_{k-1} >= delta   (non-crossing at x = 1.0)
			//   L_k - L_{k-1} >= delta   (non-crossing at x = 0.01)
			//   0.08 * uMax <= L_k - R_k <= 2.6 * uMax  (valid positive slope b_k)
			const projectIsotonicWithGap = (vals: number[], gap: number): number[] => {
				// Shift z_k = vals[k] - k * gap, apply Pool Adjacent Violators (PAVA), then unshift
				const z = vals.map((v, idx) => v - idx * gap);
				const blocks: Array<{ sum: number; count: number; indices: number[] }> = [];
				for (let k = 0; k < z.length; k++) {
					blocks.push({ sum: z[k], count: 1, indices: [k] });
					while (
						blocks.length >= 2 &&
						blocks[blocks.length - 2].sum / blocks[blocks.length - 2].count >
							blocks[blocks.length - 1].sum / blocks[blocks.length - 1].count
					) {
						const last = blocks.pop()!;
						const prev = blocks[blocks.length - 1];
						prev.sum += last.sum;
						prev.count += last.count;
						prev.indices.push(...last.indices);
					}
				}
				const res = new Array<number>(vals.length);
				for (const blk of blocks) {
					const avg = blk.sum / blk.count;
					for (const idx of blk.indices) {
						res[idx] = avg + idx * gap;
					}
				}
				return res;
			};

			// Compute unconstrained weighted normal equation targets for each curve k in terms of (R_k, L_k)
			// Since ln J(u) = R_k * (1 - u/uMax) + L_k * (u/uMax)
			for (let iter = 0; iter < 45; iter++) {
				// Step A: Gradient / optimal update toward IRLS-weighted data + slope regularization
				const stepSize = 0.45 / (1 + 0.04 * iter);
				for (let k = 0; k < m; k++) {
					const f = ordered[k];
					const wSum = Math.max(
						1e-6,
						f.weights.reduce((acc, v) => acc + v, 0)
					);
					let gradR = 0;
					let gradL = 0;
					for (let i = 0; i < f.lx.length; i++) {
						const t = f.lx[i] / uMax; // in [0, 1]
						const pred = R[k] * (1.0 - t) + L[k] * t;
						const err = pred - f.ly[i];
						const wi = f.weights[i] / wSum;
						gradR += 2.0 * wi * err * (1.0 - t);
						gradL += 2.0 * wi * err * t;
					}
					// Regularization toward shared slope bShared so noisy curves stay sub-parallel
					const curB = (L[k] - R[k]) / uMax;
					const regSlope = 0.14 * (curB - bShared) / uMax;
					gradR -= regSlope;
					gradL += regSlope;

					R[k] -= stepSize * gradR;
					L[k] -= stepSize * gradL;

					// Clamp slope b_k in [0.08, 2.6]
					const diff = L[k] - R[k];
					const minDiff = 0.08 * uMax;
					const maxDiff = 2.6 * uMax;
					if (diff < minDiff) {
						const mid = 0.5 * (L[k] + R[k]);
						R[k] = mid - 0.5 * minDiff;
						L[k] = mid + 0.5 * minDiff;
					} else if (diff > maxDiff) {
						const mid = 0.5 * (L[k] + R[k]);
						R[k] = mid - 0.5 * maxDiff;
						L[k] = mid + 0.5 * maxDiff;
					}
				}

				// Step B: Exact isotonic projection on both R (at x=1.0) and L (at x=0.01)
				const projR = projectIsotonicWithGap(R, delta);
				const projL = projectIsotonicWithGap(L, delta);
				for (let k = 0; k < m; k++) {
					R[k] = Math.min(Math.log(50.0), Math.max(Math.log(1e-4), projR[k]));
					L[k] = Math.max(R[k] + 0.08 * uMax, Math.min(R[k] + 2.6 * uMax, projL[k]));
				}
			}

			// Final strict pass after 4-decimal rounding to guarantee zero crossing at both x=1.0 and x=0.01
			const finalR = projectIsotonicWithGap(R, delta);
			const finalL = projectIsotonicWithGap(L, delta);
			let prevA = 0;
			let prevJ001 = 0;
			for (let k = 0; k < m; k++) {
				const f = ordered[k];
				let rk = finalR[k];
				let lk = Math.max(rk + 0.08 * uMax, finalL[k]);
				let ak = Number(Math.min(50.0, Math.max(1e-4, Math.exp(rk))).toFixed(4));
				if (k > 0 && ak <= prevA) {
					ak = Number((prevA + 0.001).toFixed(4));
					rk = Math.log(ak);
				}
				let bk = Number(
					Math.min(2.6, Math.max(0.08, (lk - rk) / uMax)).toFixed(4)
				);
				let j001 = ak * Math.pow(0.01, -bk);
				if (k > 0 && j001 <= prevJ001 * 1.01) {
					const reqJ001 = prevJ001 * 1.02 + 0.01;
					const reqB = Math.log(reqJ001 / ak) / uMax;
					bk = Number(Math.min(2.8, Math.max(bk, reqB + 0.0002)).toFixed(4));
					j001 = ak * Math.pow(0.01, -bk);
				}
				prevA = ak;
				prevJ001 = j001;
				f.a = ak;
				f.b = bk;
				f.alpha = Math.log(ak);
			}
		}

		// Step 3: Populate output metrics per Rock Type
		for (const f of indivFits) {
			const n = f.lx.length;
			const my = f.ly.reduce((acc, v) => acc + v, 0) / n;
			let ssRes = 0;
			let ssTot = 0;
			let sqErr = 0;
			for (let k = 0; k < n; k++) {
				const ypLog = Math.log(f.a) + f.b * f.lx[k];
				ssRes += (f.ly[k] - ypLog) ** 2;
				ssTot += (f.ly[k] - my) ** 2;
				const yp = f.a * Math.pow(f.x[k], -f.b);
				sqErr += (f.y[k] - yp) ** 2;
			}
			out[String(f.rf)] = {
				a: Number(f.a.toFixed(4)),
				b: Number(f.b.toFixed(4)),
				rmse: Number(Math.sqrt(sqErr / n).toFixed(4)),
				r2: Number((ssTot > 1e-12 ? Math.max(0, 1 - ssRes / ssTot) : 0).toFixed(4)),
				count: n
			};
		}

		return out;
	}

	/**
	 * Sw-domain Leverett-J fit with a fitted residual saturation, per rock type:
	 *   J = a * ((Sw - Swr) / (1 - Swr))^-b
	 * Mirrors quick_pp.core_analysis.fit_j_sw_with_swr (profile likelihood over Swr):
	 *  - point weights from the lab-normalised Swn (fixed, NOT recomputed per Swr candidate),
	 *  - weighted Huber line fit in log space with a fixed residual scale (losses comparable),
	 *  - grid over Swr in [0, min(Sw) - 0.01], objective = loss + 0.5*((Swr - prior)/sd)^2,
	 *  - ~95% interval = Swr with loss within 1.92 * (nPoints / nPlugs) of the minimum,
	 *  - Swr fixed at the prior when < 3 plugs or < 6 points.
	 */
	fitSwDomainJWithSwr(
		swVals: number[],
		jVals: number[],
		swnRef: number[] | undefined,
		rfVals: number[],
		excludedMask: boolean[] | undefined,
		plugIds: string[] | undefined,
		priorByRt: Record<string, number>,
		priorSd = 0.1
	): Record<
		string,
		{
			a: number;
			b: number;
			rmse: number;
			r2: number;
			count: number;
			swr: number;
			swr_lo: number;
			swr_hi: number;
			swr_prior: number | null;
			swr_resolved: boolean;
			swr_fixed: boolean;
			n_plugs: number;
		}
	> {
		type Grp = { sw: number[]; j: number[]; ref: number[]; plug: string[] };
		const byRf = new Map<number, Grp>();
		for (let i = 0; i < swVals.length; i++) {
			if (excludedMask && excludedMask[i]) continue;
			const sw = swVals[i];
			const jv = jVals[i];
			if (!Number.isFinite(sw) || !Number.isFinite(jv) || sw <= 0 || sw > 1 || jv <= 0) continue;
			const rf = rfVals[i] ?? 1;
			if (!byRf.has(rf)) byRf.set(rf, { sw: [], j: [], ref: [], plug: [] });
			const g = byRf.get(rf)!;
			g.sw.push(sw);
			g.j.push(jv);
			const r = swnRef?.[i];
			g.ref.push(typeof r === 'number' && Number.isFinite(r) ? r : NaN);
			g.plug.push(plugIds?.[i] ?? String(i));
		}

		const median = (arr: number[]) => {
			const s = [...arr].sort((p, q) => p - q);
			const m = Math.floor(s.length / 2);
			return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
		};
		const huberLine = (x: number[], y: number[], w0: number[], scale: number) => {
			const k = 1.345;
			const s = Math.max(scale, 1e-6);
			const wls = (w: number[]): [number, number] | null => {
				let ws = 0;
				let xb = 0;
				let yb = 0;
				for (let i = 0; i < x.length; i++) {
					ws += w[i];
					xb += w[i] * x[i];
					yb += w[i] * y[i];
				}
				if (ws <= 1e-12) return null;
				xb /= ws;
				yb /= ws;
				let num = 0;
				let den = 0;
				for (let i = 0; i < x.length; i++) {
					num += w[i] * (x[i] - xb) * (y[i] - yb);
					den += w[i] * (x[i] - xb) ** 2;
				}
				const b = den > 1e-12 ? num / den : 0;
				return [yb - b * xb, b];
			};
			let res = wls(w0);
			if (!res) return { alpha: 0, b: 0, loss: Infinity };
			let [alpha, b] = res;
			for (let it = 0; it < 25; it++) {
				const w = w0.map((wi, i) => {
					const u = Math.abs(y[i] - (alpha + b * x[i])) / s;
					return wi * (u <= k ? 1 : k / Math.max(u, 1e-12));
				});
				res = wls(w);
				if (!res) break;
				const done = Math.abs(res[0] - alpha) < 1e-9 && Math.abs(res[1] - b) < 1e-9;
				[alpha, b] = res;
				if (done) break;
			}
			let loss = 0;
			for (let i = 0; i < x.length; i++) {
				const u = Math.abs(y[i] - (alpha + b * x[i])) / s;
				loss += w0[i] * (u <= k ? 0.5 * u * u : k * u - 0.5 * k * k);
			}
			return { alpha, b, loss };
		};

		const out: ReturnType<typeof this.fitSwDomainJWithSwr> = {};
		for (const [rf, g] of Array.from(byRf.entries()).sort((p, q) => p[0] - q[0])) {
			const n = g.sw.length;
			if (n < 3) continue;
			const y = g.j.map((v) => Math.log(Math.min(Math.max(v, 1e-8), 1e12)));
			const swMin = Math.min(...g.sw);
			const swrMax = Math.max(0, swMin - 0.01);
			const priorRaw = priorByRt[String(rf)] ?? priorByRt['_global'];
			const prior =
				typeof priorRaw === 'number' && Number.isFinite(priorRaw)
					? Math.min(Math.max(priorRaw, 0), swrMax)
					: null;
			const toSwn = (swr: number) =>
				g.sw.map((v) => Math.min(Math.max((v - swr) / Math.max(1 - swr, 1e-6), 1e-6), 1));
			const refW = g.ref.every((v) => Number.isFinite(v)) ? g.ref : toSwn(prior ?? 0);
			let w0 = refW.map((r) =>
				r >= 0.06 && r <= 0.88 ? 1 : r <= 0.04 || r >= 0.93 ? 0.05 : 0.25
			);
			if (w0.filter((w) => w >= 1).length < 3) w0 = w0.map(() => 1);

			const xP = toSwn(prior ?? 0).map((v) => -Math.log(v));
			const pilot = huberLine(xP, y, w0, 0.25);
			const rP = y.map((yv, i) => yv - (pilot.alpha + pilot.b * xP[i]));
			const medR = median(rP);
			const scale = Math.max(1.4826 * median(rP.map((r) => Math.abs(r - medR))), 0.05);

			const nPlugs = new Set(g.plug).size;
			const swrFixed = nPlugs < 3 || n < 6 || swrMax <= 0;
			const fitAt = (swr: number) => {
				const x = toSwn(swr).map((v) => -Math.log(v));
				return huberLine(x, y, w0, scale);
			};

			let swrBest = prior ?? 0;
			let swrLo = swrBest;
			let swrHi = swrBest;
			let resolved = false;
			if (!swrFixed) {
				const grid: number[] = [];
				for (let s = 0; s <= swrMax + 1e-12; s += 0.0025) grid.push(s);
				if (grid[grid.length - 1] < swrMax) grid.push(swrMax);
				const losses = grid.map((s) => {
					const f = fitAt(s);
					return f.b > 0.02 ? f.loss : Infinity;
				});
				const finite = losses.filter((l) => Number.isFinite(l));
				if (finite.length > 0) {
					let iBest = 0;
					let best = Infinity;
					for (let i = 0; i < grid.length; i++) {
						const pen = prior !== null ? 0.5 * ((grid[i] - prior) / Math.max(priorSd, 1e-3)) ** 2 : 0;
						const o = losses[i] + pen;
						if (o < best) {
							best = o;
							iBest = i;
						}
					}
					swrBest = grid[iBest];
					const minLoss = Math.min(...finite);
					const deff = Math.max(1, n / Math.max(nPlugs, 1));
					const inside = grid.filter((_, i) => losses[i] <= minLoss + 1.92 * deff);
					swrLo = Math.min(...inside);
					swrHi = Math.max(...inside);
					const spansAll = swrLo <= grid[0] + 1e-9 && swrHi >= grid[grid.length - 1] - 1e-9;
					resolved = swrHi - swrLo <= 0.15 && !spansAll;
				}
			}
			const fin = fitAt(swrBest);
			const a = Math.min(50, Math.max(1e-4, Math.exp(fin.alpha)));
			const b = Math.min(5, Math.max(0.05, fin.b));

			// Metrics on the fitted model (weighted by the same edge weights)
			const swnFin = toSwn(swrBest);
			const wSum = w0.reduce((p, q) => p + q, 0);
			let ssRes = 0;
			let ssTot = 0;
			let sqErr = 0;
			const yMean = y.reduce((p, q, i) => p + w0[i] * q, 0) / Math.max(wSum, 1e-12);
			for (let i = 0; i < n; i++) {
				const yp = Math.log(a) - b * Math.log(swnFin[i]);
				ssRes += w0[i] * (y[i] - yp) ** 2;
				ssTot += w0[i] * (y[i] - yMean) ** 2;
				sqErr += w0[i] * (g.j[i] - a * Math.pow(swnFin[i], -b)) ** 2;
			}
			out[String(rf)] = {
				a: Number(a.toFixed(4)),
				b: Number(b.toFixed(4)),
				rmse: Number(Math.sqrt(sqErr / Math.max(wSum, 1e-12)).toFixed(4)),
				r2: Number((ssTot > 1e-12 ? Math.max(0, 1 - ssRes / ssTot) : 0).toFixed(4)),
				count: n,
				swr: Number(swrBest.toFixed(4)),
				swr_lo: Number(swrLo.toFixed(4)),
				swr_hi: Number(swrHi.toFixed(4)),
				swr_prior: prior !== null ? Number(prior.toFixed(4)) : null,
				swr_resolved: resolved,
				swr_fixed: swrFixed,
				n_plugs: nPlugs
			};
		}
		return out;
	}

	/** Median SWIRR_CALC per rock type (and '_global') from SCAL points, excluding flagged points. */
	scalSwirrPriorByRt(
		swirrCalc: number[] | undefined,
		rfVals: number[],
		excludedMask?: boolean[]
	): Record<string, number> {
		const out: Record<string, number> = {};
		if (!swirrCalc || swirrCalc.length === 0) return out;
		const byRt = new Map<string, number[]>();
		const all: number[] = [];
		swirrCalc.forEach((v, i) => {
			if (!Number.isFinite(v) || (excludedMask && excludedMask[i])) return;
			const k = String(rfVals[i] ?? 1);
			if (!byRt.has(k)) byRt.set(k, []);
			byRt.get(k)!.push(v);
			all.push(v);
		});
		const med = (arr: number[]) => {
			const s = [...arr].sort((p, q) => p - q);
			const m = Math.floor(s.length / 2);
			return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
		};
		for (const [k, arr] of byRt) out[k] = Math.min(Math.max(med(arr), 0), 0.85);
		if (all.length) out['_global'] = Math.min(Math.max(med(all), 0), 0.85);
		return out;
	}

	setShfJSatMode(mode: 'swn' | 'sw') {
		const isPseudoJ = this.shfParams.calibrationSource === 'pseudo_j';
		const scalAlreadySynced = !this.scalFitResult || this.scalFitResult.j_sat_mode === mode;
		const shfAlreadySynced = !this.shfResult || this.shfResult.j_sat_mode === mode;
		if (this.shfParams.jSatMode === mode && scalAlreadySynced && shfAlreadySynced) return;
		this.shfParams.jSatMode = mode;

		if (!this.scalFitResult && this.swirrResult?.plugs?.length) {
			this.recomputeScalFitsFromPlugs(true);
			return;
		}

		// Legacy Sw-domain fits without a fitted Swr are pinned at Swr = 0 and are refitted.
		const hasSwr = (f?: Record<string, { swr?: number }>) =>
			!!f && Object.values(f).some((v) => typeof v?.swr === 'number');

		const switchResultMode = <
			T extends {
				model?: string;
				fit_scope?: 'global' | 'per_rt';
				j_sat_mode?: 'swn' | 'sw';
				fits: Record<string, any>;
				fits_swn?: Record<string, any>;
				fits_sw?: Record<string, any>;
				scal_data?: any;
			}
		>(
			sr: T,
			allowRefitFromScal: boolean
		): T | null => {
			if ((sr.model ?? this.shfParams.model) !== 'leverett_j') return null;
			let nextFits =
				mode === 'sw'
					? sr.fits_sw &&
						Object.keys(sr.fits_sw).length > 0 &&
						(!allowRefitFromScal || hasSwr(sr.fits_sw))
						? sr.fits_sw
						: null
					: sr.fits_swn && Object.keys(sr.fits_swn).length > 0
						? sr.fits_swn
						: null;

			if (!nextFits && allowRefitFromScal && sr.scal_data && Array.isArray(sr.scal_data.j)) {
				const jArr = sr.scal_data.j || [];
				const rawRfArr = sr.scal_data.rock_flags || [];
				const isGlobal = (this.shfParams.fitScope ?? sr.fit_scope ?? 'per_rt') === 'global';
				const rfArr = isGlobal ? rawRfArr.map(() => 1) : rawRfArr;
				const exclArr = sr.scal_data.excluded;
				const computed: Record<string, any> =
					mode === 'sw'
						? this.fitSwDomainJWithSwr(
								sr.scal_data.sw || [],
								jArr,
								sr.scal_data.swn,
								rfArr,
								exclArr,
								sr.scal_data.plug_ids,
								this.scalSwirrPriorByRt(sr.scal_data.swirr_calc, rfArr, exclArr)
							)
						: this.fitNonCrossingPowerLawByRf(
								sr.scal_data.swn || [],
								jArr,
								rfArr,
								exclArr,
								!isGlobal && !!this.shfParams.jNonCrossing,
								true
							);
				if (Object.keys(computed).length > 0) {
					if (isGlobal && computed['1']) {
						const rtKeys = Object.keys(sr.fits || {});
						nextFits = Object.fromEntries(
							(rtKeys.length > 0 ? rtKeys : ['1', '2', '3']).map((k) => [
								k,
								{ ...computed['1'] }
							])
						);
					} else {
						nextFits = computed;
					}
				}
			}

			if (!nextFits) return null;
			return {
				...sr,
				j_sat_mode: mode,
				fits: nextFits,
				fits_swn: mode === 'swn' ? nextFits : (sr.fits_swn ?? sr.fits),
				fits_sw: mode === 'sw' ? nextFits : sr.fits_sw
			};
		};

		if (this.scalFitResult) {
			const updatedScal = switchResultMode(this.scalFitResult, true);
			if (updatedScal) this.scalFitResult = updatedScal;
		}
		if (this.shfResult) {
			const updatedShf = switchResultMode(this.shfResult, !isPseudoJ);
			if (updatedShf) {
				this.shfResult = updatedShf;
				if (!isPseudoJ) {
					this.shfSavedFits = {
						model: updatedShf.model ?? this.shfParams.model,
						calibration_source: 'scal',
						fit_scope: updatedShf.fit_scope ?? this.shfParams.fitScope ?? 'per_rt',
						j_sat_mode: mode,
						fits: { ...updatedShf.fits }
					};
				}
			}
		}
	}

	evalSwirrValue(cpore: number, cperm: number, rt?: number | null): number {
		const cfg = this.swirrConfig;
		const phi = Math.max(0.001, Number.isFinite(cpore) ? cpore : 0.15);
		const k = Math.max(0.0001, Number.isFinite(cperm) ? cperm : 10.0);
		const sMin = Number.isFinite(cfg.swirrMin) ? cfg.swirrMin : 0.03;
		const sMax = Number.isFinite(cfg.swirrMax) ? cfg.swirrMax : 0.85;
		const rules = cfg.rules || {};
		let rule: SwirrCorrelationRule | undefined;
		if (cfg.fitScope === 'per_rt' && rt !== null && rt !== undefined && rules[String(rt)]) {
			rule = rules[String(rt)];
		}
		if (!rule) {
			rule = rules['global'] ?? Object.values(rules)[0];
		}
		const a = rule?.a ?? 0.28;
		const b = rule?.b ?? 0.35;
		const c = rule?.c ?? 0.5;
		let raw = 0.2;
		if (cfg.equationType === 'semilog_k') {
			raw = a - b * Math.log10(k);
		} else if (cfg.equationType === 'timur') {
			raw = a * (Math.pow(phi, b) / Math.pow(k, c));
		} else {
			const rqiRatio = Math.sqrt(k / phi);
			raw = a * Math.pow(Math.max(1e-6, rqiRatio), -b);
		}
		return Math.min(sMax, Math.max(sMin, Number.isFinite(raw) ? raw : sMin));
	}

	classifyRockType(
		cpore: number | null | undefined,
		cperm: number | null | undefined,
		vsh?: number | null | undefined
	): number | null {
		const phi = Number(cpore);
		const k = Number(cperm);
		if (this.drtMethod === 'vshale') {
			const vshVal = Number(vsh);
			if (!Number.isFinite(vshVal) || vshVal < 0 || vshVal > 1) {
				return null;
			}
			const rawCutoffs = this.activeDrtCutoffs || [0.12, 0.25, 0.4];
			const cutoffs = Array.from(
				new Set(
					[...rawCutoffs]
						.map(Number)
						.filter((c) => Number.isFinite(c) && c >= 0.01 && c <= 0.99)
				)
			).sort((a, b) => a - b);
			const nCut = cutoffs.length;
			if (nCut === 0) return 1;
			let rt = nCut + 1;
			for (let i = 0; i < nCut; i++) {
				if (vshVal < cutoffs[i]) {
					rt = i + 1;
					break;
				}
			}
			return rt;
		}
		if (!Number.isFinite(phi) || !Number.isFinite(k) || phi <= 0 || phi >= 1 || k <= 0) {
			return null;
		}
		let indVal = 0;
		let higherIsBetter = true;
		if (this.drtMethod === 'winland') {
			indVal = Math.pow(10, 0.732 + 0.588 * Math.log10(k) - 0.864 * Math.log10(phi * 100));
			higherIsBetter = true;
		} else if (this.drtMethod === 'lucia') {
			const phiEff = Math.min(0.99, Math.max(0.04, phi));
			const logPhi = Math.log10(phiEff);
			const logK = Math.log10(Math.max(1e-6, k));
			const logRfn = (9.7892 + 8.6711 * logPhi - logK) / (12.0838 + 8.2965 * logPhi);
			indVal = Math.min(10.0, Math.max(0.1, Math.pow(10, logRfn)));
			higherIsBetter = false;
		} else {
			// FZI
			const rqi = 0.0314 * Math.sqrt(k / phi);
			const phiz = phi / (1.0 - phi);
			indVal = phiz > 1e-6 ? rqi / phiz : 0;
			higherIsBetter = true;
		}
		const rawCutoffs = this.activeDrtCutoffs || [0.5, 1.2, 2.5, 5.0];
		const cutoffs = [...rawCutoffs].map(Number).filter(Number.isFinite).sort((a, b) => a - b);
		const nCut = cutoffs.length;
		if (nCut === 0) return 1;
		let rt = 1;
		if (higherIsBetter) {
			rt = nCut + 1;
			for (let i = 0; i < nCut; i++) {
				if (indVal < cutoffs[i]) {
					rt = nCut + 1 - i;
					break;
				}
				if (i === nCut - 1) {
					rt = 1;
				}
			}
		} else {
			rt = nCut + 1;
			for (let i = 0; i < nCut; i++) {
				if (indVal < cutoffs[i]) {
					rt = i + 1;
					break;
				}
			}
		}
		return rt;
	}

	normalizeScalPlugId(id: string | undefined | null, well?: string, sample?: string): string {
		const raw = String(id || '').trim();
		if (raw.includes('::')) return raw;
		if (raw.includes(':')) return raw.replace(':', '::');
		if (well && sample) return `${well}::${sample}`;
		return raw;
	}

	resolveScalSampleZone(
		wellName: string | undefined | null,
		depth: number | undefined | null,
		rawZone?: string | null
	): string {
		const rz = String(rawZone || '').trim();
		if (rz && rz !== 'Unknown' && rz !== 'None' && rz !== 'nan') {
			return rz;
		}
		const wn = String(wellName || '').trim();
		const d = Number(depth);
		if (!wn || !Number.isFinite(d) || d <= 0) return rz || 'Unknown';
		const wMeta = this.wells.find((w) => w.name === wn) as any;
		const stickWell = this.stickPlotResult?.wells?.find((w) => w.well_name === wn);
		const tops =
			wMeta?.ancillary_data?.formation_tops ??
			stickWell?.tops ??
			(wn === workbench.wellId ? wellData.tops : null);
		if (Array.isArray(tops) && tops.length > 0) {
			const sorted = [...tops]
				.filter((t) => Number.isFinite(Number(t?.depth)) && (t?.name || (t as any)?.zone))
				.sort((a, b) => Number(a.depth) - Number(b.depth));
			let chosen = 'Unknown';
			for (const t of sorted) {
				if (d >= Number(t.depth)) {
					chosen = String(t.name || (t as any).zone).trim();
				} else {
					break;
				}
			}
			if (chosen !== 'Unknown') return chosen;
		}
		const shf = this.shfResult;
		if (shf?.well_names?.length && shf?.depths?.length && shf?.zones?.length) {
			let bestDist = 5.0;
			let bestZone = '';
			for (let i = 0; i < shf.well_names.length; i++) {
				if (shf.well_names[i] !== wn) continue;
				const dist = Math.abs((shf.depths[i] ?? 0) - d);
				if (dist <= bestDist && shf.zones[i] && shf.zones[i] !== 'Unknown') {
					bestDist = dist;
					bestZone = shf.zones[i];
				}
			}
			if (bestZone) return bestZone;
		}
		return rz || 'Unknown';
	}

	isScalItemInActiveFilter(
		wellName: string | undefined | null,
		depth?: number | null,
		rawZone?: string | null
	): boolean {
		const wn = String(wellName || '').trim();
		if (wn) {
			const wnTok = wn
				.toLowerCase()
				.replace(/(?<![0-9])0+([1-9])/g, '$1')
				.replace(/[^a-z0-9]/g, '');
			if (workbench.scope === 'single-well' && workbench.wellId) {
				const activeTok = workbench.wellId
					.toLowerCase()
					.replace(/(?<![0-9])0+([1-9])/g, '$1')
					.replace(/[^a-z0-9]/g, '');
				if (wnTok !== activeTok) return false;
			} else if (this.selectedWellNames.length > 0) {
				const hasMatch = this.selectedWellNames.some((sel) => {
					if (sel === wn) return true;
					const selTok = sel
						.toLowerCase()
						.replace(/(?<![0-9])0+([1-9])/g, '$1')
						.replace(/[^a-z0-9]/g, '');
					return selTok === wnTok;
				});
				if (!hasMatch) return false;
			}
		}
		const d = typeof depth === 'number' && Number.isFinite(depth) ? depth : null;
		if (workbench.depthFilter && d !== null && d > 0) {
			if (d < workbench.depthFilter.min || d > workbench.depthFilter.max) return false;
		}
		if (workbench.selectedZones.length > 0) {
			const zn = this.resolveScalSampleZone(wn, d, rawZone);
			if (zn && zn !== 'Unknown') {
				if (!workbench.selectedZones.includes(zn)) return false;
			} else if (d !== null && d > 0) {
				return false;
			}
		}
		return true;
	}

	toggleFocusedScalPlug(plugId: string | null) {
		if (!plugId) {
			this.focusedScalPlugId = null;
			return;
		}
		const norm = this.normalizeScalPlugId(plugId);
		this.focusedScalPlugId = this.focusedScalPlugId === norm ? null : norm;
	}

	recomputeSwirrClientSide(autoFit: boolean = true, resetShfFits: boolean = true) {
		const sr = this.swirrResult;
		if (!sr || !Array.isArray(sr.plugs) || sr.plugs.length === 0) return;
		const cfg = this.swirrConfig;
		const refPc = Math.max(0.1, Number(cfg.referencePcPsi) || 50.0);
		const sMin = Number(cfg.swirrMin) || 0.03;
		const sMax = Math.max(sMin + 0.05, Number(cfg.swirrMax) || 0.85);
		const exclSet = new Set(
			(cfg.excludedPlugIds || []).map((id) => this.normalizeScalPlugId(id))
		);

		// 1. Re-extract Swirr per plug at referencePcPsi and respect active Well/Zone/Depth filters & overrides
		const plugRtOverrides = cfg.plugRtOverrides || {};
		const plugFluidOverrides = cfg.plugFluidOverrides || {};
		const groupMethods = cfg.methods ?? [];
		const groupCycles = cfg.cycles ?? [];
		const pcDom = (cfg.pcDomain ?? 'lab') === 'reservoir' ? 'reservoir' : 'lab';
		const updatedPlugs: SwirrPlugRow[] = sr.plugs.map((p) => {
			const normPid = this.normalizeScalPlugId(p.plug_id, p.well, p.sample);
			const legacyPid = `${p.well}:${p.sample}`;
			const resolvedZone = this.resolveScalSampleZone(p.well, p.depth, p.zone);
			const flOv = plugFluidOverrides[normPid] ?? plugFluidOverrides[legacyPid];
			const { fluid, pcLabCurve, pcResCurve } = resolvePlugLabAndResPc(
				p,
				this.shfParams.ift || 30.0,
				this.shfParams.theta ?? 30.0,
				flOv,
				this.scalFluidLabOverrides
			);
			const pcArrFull = pcDom === 'reservoir' ? pcResCurve : pcLabCurve;
			const swArrFull = p.sw_curve || [];
			const grp = scalPlugGroupMask(p, groupMethods, groupCycles);
			// Extract from in-cycle points only; out-of-group plugs keep full-curve display values.
			const useMask = grp.ptMask.some(Boolean) && grp.ptMask.length === swArrFull.length;
			const pcArr = useMask ? pcArrFull.filter((_, i) => grp.ptMask[i]) : pcArrFull;
			const swArr = useMask ? swArrFull.filter((_, i) => grp.ptMask[i]) : swArrFull;
			const maxPc = pcArr.length > 0 ? Math.max(...pcArr) : p.max_pc;
			const minSw = swArr.length > 0 ? Math.min(...swArr) : p.sw_at_max_pc;
			let extSwirr = minSw;
			let validPc = maxPc >= refPc;
			if (cfg.extractionMode === 'interp_pc') {
				validPc = pcArr.length >= 2;
				if (pcArr.length >= 2) {
					const n = pcArr.length;
					const lnPc = pcArr.map((v) => Math.log(Math.max(1e-4, v)));
					const lnSw = swArr.map((v) => Math.log(Math.min(0.999, Math.max(1e-3, v))));
					const mx = lnPc.reduce((a, b) => a + b, 0) / n;
					const my = lnSw.reduce((a, b) => a + b, 0) / n;
					let num = 0;
					let den = 0;
					for (let i = 0; i < n; i++) {
						num += (lnPc[i] - mx) * (lnSw[i] - my);
						den += (lnPc[i] - mx) * (lnPc[i] - mx);
					}
					if (den > 1e-8) {
						const slope = Math.min(-0.01, num / den);
						const intercept = my - slope * mx;
						extSwirr = Math.min(
							0.99,
							Math.max(0.01, Math.exp(intercept + slope * Math.log(refPc)))
						);
					}
				}
			}
			const isExcl = exclSet.has(normPid) || exclSet.has(p.plug_id);
			const inFilter = this.isScalItemInActiveFilter(p.well, p.depth, resolvedZone);
			const autoRt =
				p.cpore && p.cperm
					? (this.classifyRockType(p.cpore, p.cperm) ?? p.auto_rt ?? p.rt ?? 1)
					: (p.auto_rt ?? p.rt ?? 1);
			const rtOv =
				plugRtOverrides[normPid] ?? plugRtOverrides[p.plug_id] ?? plugRtOverrides[legacyPid];
			const dynRt = typeof rtOv === 'number' && Number.isFinite(rtOv) && rtOv >= 1 ? rtOv : autoRt;
			const phiCl = Math.max(1e-4, p.cpore || 0.15);
			const kCl = Math.max(1e-4, p.cperm || 10.0);
			const rqiCl = 0.0314 * Math.sqrt(kCl / phiCl);
			const phizCl = phiCl / Math.max(1e-4, 1.0 - phiCl);
			const fziCl = phizCl > 1e-6 ? rqiCl / phizCl : 0;
			return {
				...p,
				plug_id: normPid,
				zone: resolvedZone,
				auto_rt: autoRt,
				rt: dynRt,
				fluid_system: fluid.system,
				ift_lab: fluid.iftLab,
				theta_lab: fluid.thetaLab,
				pc_domain: pcDom,
				method: grp.method,
				in_group: grp.inGroup,
				pc_curve: pcArrFull.map((v) => Number(v.toFixed(4))),
				pc_lab_curve: pcLabCurve.map((v) => Number(v.toFixed(4))),
				pc_res_curve: pcResCurve.map((v) => Number(v.toFixed(4))),
				fzi: Number(fziCl.toFixed(3)),
				max_pc: Number(maxPc.toFixed(2)),
				sw_at_max_pc: Number(minSw.toFixed(4)),
				extracted_swirr: Number(extSwirr.toFixed(4)),
				valid_pc: validPc,
				excluded: isExcl,
				included: validPc && !isExcl && inFilter && grp.inGroup
			};
		});

		// Fit fallbacks stay inside the active method/cycle group.
		const filterMatchedPlugs = updatedPlugs.filter(
			(p) => p.in_group !== false && this.isScalItemInActiveFilter(p.well, p.depth, p.zone)
		);
		let inclPlugs = filterMatchedPlugs.filter((p) => p.included);
		if (inclPlugs.length === 0) {
			inclPlugs = filterMatchedPlugs.filter((p) => !p.excluded);
		}
		if (inclPlugs.length === 0) {
			const hasGroupFilter = groupMethods.length > 0 || groupCycles.length > 0;
			// With a group filter active, an empty group must fit nothing rather than every plug.
			inclPlugs =
				filterMatchedPlugs.length > 0 || hasGroupFilter ? filterMatchedPlugs : updatedPlugs;
		}

		const fitSubset = (subset: SwirrPlugRow[], scopeKey: string): SwirrCorrelationRule => {
			const existing = cfg.rules?.[scopeKey];
			let aVal = existing?.a ?? (cfg.equationType === 'timur' ? 0.8 : 0.28);
			let bVal =
				existing?.b ??
				(cfg.equationType === 'semilog_k' ? 0.08 : cfg.equationType === 'timur' ? 1.2 : 0.35);
			let cVal: number | null =
				cfg.equationType === 'timur' ? (existing?.c ?? 0.45) : null;

			if (autoFit && subset.length >= 2) {
				const n = subset.length;
				if (cfg.equationType === 'semilog_k') {
					const x = subset.map((p) => Math.log10(Math.max(1e-4, p.cperm)));
					const y = subset.map((p) => p.extracted_swirr);
					const mx = x.reduce((s, v) => s + v, 0) / n;
					const my = y.reduce((s, v) => s + v, 0) / n;
					let num = 0;
					let den = 0;
					for (let i = 0; i < n; i++) {
						num += (x[i] - mx) * (y[i] - my);
						den += (x[i] - mx) * (x[i] - mx);
					}
					if (den > 1e-9) {
						const slope = num / den;
						const intercept = my - slope * mx;
						aVal = Math.min(2.0, Math.max(0.01, intercept));
						bVal = Math.min(1.0, Math.max(0.001, -slope));
					}
					cVal = null;
				} else if (cfg.equationType === 'timur') {
					// Fix b = existing?.b or 1.2 for stable 2-parameter log fit on client, or 2D OLS if n >= 3
					const lnSw = subset.map((p) => Math.log(Math.max(1e-3, p.extracted_swirr)));
					const lnPhi = subset.map((p) => Math.log(Math.max(1e-4, p.cpore)));
					const lnK = subset.map((p) => Math.log(Math.max(1e-4, p.cperm)));
					bVal = existing?.b && existing.b > 0.1 && existing.b < 3.5 ? existing.b : 1.2;
					const yAdj = lnSw.map((v, i) => v - bVal * lnPhi[i]);
					const mx = lnK.reduce((s, v) => s + v, 0) / n;
					const my = yAdj.reduce((s, v) => s + v, 0) / n;
					let num = 0;
					let den = 0;
					for (let i = 0; i < n; i++) {
						num += (lnK[i] - mx) * (yAdj[i] - my);
						den += (lnK[i] - mx) * (lnK[i] - mx);
					}
					if (den > 1e-8) {
						const slope = num / den;
						const intercept = my - slope * mx;
						aVal = Math.min(100.0, Math.max(1e-4, Math.exp(intercept)));
						cVal = Math.min(2.0, Math.max(0.01, -slope));
					} else {
						cVal = 0.45;
					}
				} else {
					const x = subset.map((p) => Math.log(Math.max(1e-6, p.rqi_ratio)));
					const y = subset.map((p) => Math.log(Math.max(1e-3, p.extracted_swirr)));
					const mx = x.reduce((s, v) => s + v, 0) / n;
					const my = y.reduce((s, v) => s + v, 0) / n;
					let num = 0;
					let den = 0;
					for (let i = 0; i < n; i++) {
						num += (x[i] - mx) * (y[i] - my);
						den += (x[i] - mx) * (x[i] - mx);
					}
					if (den > 1e-9) {
						const slope = num / den;
						const intercept = my - slope * mx;
						aVal = Math.min(10.0, Math.max(0.005, Math.exp(intercept)));
						bVal = Math.min(3.0, Math.max(0.01, -slope));
					}
					cVal = null;
				}
			}

			const evalRule = (p: SwirrPlugRow) => {
				const phi = Math.max(0.001, p.cpore);
				const k = Math.max(0.0001, p.cperm);
				let raw = 0.2;
				if (cfg.equationType === 'semilog_k') {
					raw = aVal - bVal * Math.log10(k);
				} else if (cfg.equationType === 'timur') {
					raw = aVal * (Math.pow(phi, bVal) / Math.pow(k, cVal ?? 0.5));
				} else {
					raw = aVal * Math.pow(Math.max(1e-6, Math.sqrt(k / phi)), -bVal);
				}
				return Math.min(sMax, Math.max(sMin, raw));
			};

			const n = subset.length;
			let rmse = 0;
			let r2 = 0;
			if (n > 0) {
				const yTrue = subset.map((p) => p.extracted_swirr);
				const yPred = subset.map(evalRule);
				const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
				let ssRes = 0;
				let ssTot = 0;
				for (let i = 0; i < n; i++) {
					ssRes += (yTrue[i] - yPred[i]) ** 2;
					ssTot += (yTrue[i] - meanY) ** 2;
				}
				rmse = Math.sqrt(ssRes / n);
				r2 = ssTot > 1e-12 ? Math.max(0, Math.min(1, 1 - ssRes / ssTot)) : 0;
			}

			return {
				scope: scopeKey,
				a: Number(aVal.toFixed(4)),
				b: Number(bVal.toFixed(4)),
				c: cVal !== null ? Number(cVal.toFixed(4)) : null,
				r2: Number(r2.toFixed(4)),
				rmse: Number(rmse.toFixed(4)),
				count: n
			};
		};

		const nextRules: Record<string, SwirrCorrelationRule> = {};
		const globalRule = fitSubset(inclPlugs, 'global');
		nextRules['global'] = globalRule;

		const numCutoffs = (this.activeDrtCutoffs || []).length;
		const cutoffRts = Array.from({ length: Math.max(3, numCutoffs + 1) }, (_, i) => i + 1);
		const plugRts = updatedPlugs
			.map((p) => p.rt)
			.filter((r) => r != null && Number.isFinite(r));
		const allRts = Array.from(new Set([...cutoffRts, ...plugRts])).sort((a, b) => a - b);
		for (const rt of allRts) {
			const rtKey = String(rt);
			const sub = inclPlugs.filter((p) => p.rt === rt);
			if (sub.length >= 1) {
				nextRules[rtKey] = fitSubset(sub, rtKey);
			} else if (
				cfg.rules?.[rtKey] &&
				(cfg.rules[rtKey].a != null || cfg.rules[rtKey].b != null)
			) {
				// User manually specified or copied parameters for this RT without samples
				nextRules[rtKey] = {
					...cfg.rules[rtKey],
					scope: rtKey,
					count: 0
				};
			} else {
				nextRules[rtKey] = { ...globalRule, scope: rtKey, count: 0, r2: 0, rmse: 0 };
			}
		}

		this.swirrConfig.rules = nextRules;

		const finalPlugs = updatedPlugs.map((p) => {
			const mod = this.evalSwirrValue(p.cpore, p.cperm, p.rt);
			return {
				...p,
				modeled_swirr: Number(mod.toFixed(4)),
				residual: Number((p.extracted_swirr - mod).toFixed(4))
			};
		});

		this.swirrResult = {
			...sr,
			config: { ...this.swirrConfig, rules: nextRules },
			rules: nextRules,
			plugs: finalPlugs,
			valid_plug_count: finalPlugs.filter((p) => p.valid_pc).length,
			included_plug_count: finalPlugs.filter((p) => p.included).length,
			total_plug_count: finalPlugs.length
		};
		this.recomputeScalFitsFromPlugs(resetShfFits);
	}

	/** Project id the current `swirrResult` was loaded for (guards against cross-project reuse). */
	swirrResultProjectId = $state<string | null>(null);
	swirrLoading = $state<boolean>(false);
	swirrLoadError = $state<string | null>(null);
	/** Monotonic request counter: only the latest /swirr/fit response may be applied. */
	private swirrRequestSeq = 0;
	private swirrInflight: { key: string; promise: Promise<boolean> } | null = null;

	/** Claim a new /swirr/fit request slot. Earlier in-flight responses become stale. */
	beginSwirrRequest(): number {
		this.swirrRequestSeq += 1;
		return this.swirrRequestSeq;
	}

	isLatestSwirrRequest(token: number): boolean {
		return token === this.swirrRequestSeq;
	}

	/** Store a /swirr/fit response and apply the client-side method/cycle/RT/override pipeline. */
	applySwirrFitResponse(res: SwirrFitResult, pid: string | number, autoFit: boolean) {
		this.swirrResult = res;
		this.swirrResultProjectId = String(pid);
		this.swirrLoadError = null;
		this.recomputeSwirrClientSide(autoFit, !this.shfManualFitOverride);
	}

	/** Request body for /swirr/fit. The method/cycle group filter is applied client-side, so the
	 * server always returns every plug and point and the response doesn't depend on that filter. */
	buildSwirrFitPayload(autoFit: boolean): Record<string, unknown> {
		const cfg = this.swirrConfig;
		const mw = workbench.scope === 'multi-well';
		return {
			well_names: this.selectedWellNames.length > 0 ? this.selectedWellNames : null,
			zones: mw && workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
			min_depth: mw ? (workbench.depthFilter?.min ?? null) : null,
			max_depth: mw ? (workbench.depthFilter?.max ?? null) : null,
			extraction_mode: cfg.extractionMode,
			pc_domain: cfg.pcDomain ?? 'lab',
			reference_pc_psi: cfg.referencePcPsi,
			equation_type: cfg.equationType,
			fit_scope: cfg.fitScope,
			swirr_min: cfg.swirrMin,
			swirr_max: cfg.swirrMax,
			excluded_plug_ids: cfg.excludedPlugIds,
			plug_rt_overrides: cfg.plugRtOverrides,
			plug_fluid_overrides: cfg.plugFluidOverrides,
			rules: cfg.rules,
			auto_fit: autoFit,
			drt_method: this.drtMethod,
			cutoffs: this.activeDrtCutoffs,
			ift: this.shfParams.ift,
			theta: this.shfParams.theta,
			fluid_lab_overrides:
				Object.keys(this.scalFluidLabOverrides).length > 0
					? Object.fromEntries(
							Object.entries(this.scalFluidLabOverrides).map(([k, v]) => [
								k,
								{ ift_lab: v!.iftLab, theta_lab: v!.thetaLab }
							])
						)
					: null
		};
	}

	/**
	 * Ensure the multi-well SCAL plug dataset is loaded for the current project and fitted.
	 * - Without `force`, reuses data already loaded for this project (just recomputes).
	 * - Identical concurrent requests share one network call.
	 * - Only the latest request's response is applied; stale responses are discarded.
	 */
	async ensureSwirrDataLoaded(force: boolean = false): Promise<boolean> {
		const pid = workbench.projectId;
		if (!pid) return false;
		const sameProject = this.swirrResultProjectId === String(pid);
		if (!force && sameProject && this.swirrResult?.plugs?.length) {
			this.recomputeSwirrClientSide(!this.swirrManualRuleOverride, !this.shfManualFitOverride);
			return true;
		}
		const autoFit = !this.swirrManualRuleOverride;
		const payload = this.buildSwirrFitPayload(autoFit);
		const key = `${pid}|${JSON.stringify(payload)}`;
		if (this.swirrInflight?.key === key) return this.swirrInflight.promise;

		const token = this.beginSwirrRequest();
		const run = async (): Promise<boolean> => {
			this.swirrLoading = true;
			try {
				const res = await postJson<SwirrFitResult>(
					`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/swirr/fit`,
					payload
				);
				if (!this.isLatestSwirrRequest(token) || String(workbench.projectId) !== String(pid)) {
					return false; // superseded by a newer request or a project switch
				}
				if (res && Array.isArray(res.plugs)) {
					this.applySwirrFitResponse(res, pid, autoFit);
					return res.plugs.length > 0;
				}
				return false;
			} catch (e: any) {
				if (this.isLatestSwirrRequest(token)) {
					this.swirrLoadError = e?.message || 'Failed to load SCAL plug data';
				}
				return false;
			} finally {
				if (this.isLatestSwirrRequest(token)) this.swirrLoading = false;
				if (this.swirrInflight?.key === key) this.swirrInflight = null;
			}
		};
		const promise = run();
		this.swirrInflight = { key, promise };
		return promise;
	}

	recomputeScalFitsFromPlugs(resetFits: boolean = true) {
		const sr = this.swirrResult;
		if (!sr || !Array.isArray(sr.plugs) || sr.plugs.length === 0) return;

		const sp = this.shfParams;
		const activeModel = sp.model ?? 'leverett_j';
		const fitScope = sp.fitScope ?? 'per_rt';
		const isGlobalScope = fitScope === 'global';
		const jSatMode = sp.jSatMode ?? 'swn';
		const swirrSource = sp.swirrSource ?? 'lab_min';
		const resIft = sp.ift || 30.0;
		const resTheta = sp.theta ?? 30.0;
		const conv = (sp.unit ?? 'metric') === 'metric' ? 0.433 * 3.28084 : 0.433;
		const gradPsi = Math.max(1e-4, ((sp.gw ?? 1.05) - (sp.ghc ?? 0.8)) * conv);

		const pcArr: number[] = [];
		const pcLabArr: number[] = [];
		const swArr: number[] = [];
		const swnArr: number[] = [];
		const swirrCalcArr: number[] = [];
		const jArr: number[] = [];
		const hArr: number[] = [];
		const bvwArr: number[] = [];
		const phitArr: number[] = [];
		const permArr: number[] = [];
		const rfArr: number[] = [];
		const wellArr: string[] = [];
		const sampleArr: string[] = [];
		const depthArr: number[] = [];
		const zoneArr: string[] = [];
		const pointIdArr: string[] = [];
		const plugIdArr: string[] = [];
		const fluidSysArr: string[] = [];
		const excludedArr: boolean[] = [];

		const excludedPtsSet = new Set(
			(this.swirrConfig.excludedScalPointIds || []).map((id) => String(id).trim())
		);
		const excludedPlugsSet = new Set(
			(this.swirrConfig.excludedPlugIds || []).map((id) => this.normalizeScalPlugId(id))
		);
		const plugRtOverrides = this.swirrConfig.plugRtOverrides || {};
		const pointRtOverrides = this.swirrConfig.pointRtOverrides || {};
		const plugFluidOverrides = this.swirrConfig.plugFluidOverrides || {};

		const groupMethods = this.swirrConfig.methods ?? [];
		const groupCycles = this.swirrConfig.cycles ?? [];

		for (const p of sr.plugs) {
			const pZone = this.resolveScalSampleZone(p.well, p.depth, p.zone);
			if (!this.isScalItemInActiveFilter(p.well, p.depth, pZone)) continue;
			const grp = scalPlugGroupMask(p, groupMethods, groupCycles);
			if (!grp.inGroup) continue;
			const sCurve = p.sw_curve || [];
			const phi = Math.max(1e-4, p.cpore || 0.15);
			const k = Math.max(1e-4, p.cperm || 10.0);
			const plugId = this.normalizeScalPlugId(p.plug_id, p.well, p.sample);
			const legacyPlugId = `${p.well}:${p.sample}`;
			const autoRf =
				p.cpore && p.cperm
					? (this.classifyRockType(p.cpore, p.cperm) ?? p.auto_rt ?? p.rt ?? 1)
					: (p.auto_rt ?? p.rt ?? 1);
			const plugRtOv =
				plugRtOverrides[plugId] ?? plugRtOverrides[p.plug_id] ?? plugRtOverrides[legacyPlugId];
			const baseRf =
				typeof plugRtOv === 'number' && Number.isFinite(plugRtOv) && plugRtOv >= 1
					? plugRtOv
					: autoRf;

			const flOv =
				plugFluidOverrides[plugId] ??
				plugFluidOverrides[p.plug_id] ??
				plugFluidOverrides[legacyPlugId];
			const { fluid, pcLabCurve, pcResCurve } = resolvePlugLabAndResPc(
				p,
				resIft,
				resTheta,
				flOv,
				this.scalFluidLabOverrides
			);

			const isPlugExcluded =
				Boolean(p.excluded) ||
				excludedPlugsSet.has(plugId) ||
				excludedPlugsSet.has(legacyPlugId);
			const sCurveInGroup = sCurve.filter((_, i) => grp.ptMask[i] !== false);
			const swMinPlug =
				sCurveInGroup.length > 0 ? Math.min(...sCurveInGroup) : (p.sw_at_max_pc ?? 0.12);

			const swirrNorm =
				swirrSource === 'poro_perm'
					? Math.min(0.85, Math.max(0.01, this.evalSwirrValue(phi, k, baseRf)))
					: Math.min(0.85, Math.max(0.01, swMinPlug * 0.96));

			const nSteps = Math.min(pcLabCurve.length, pcResCurve.length, sCurve.length);
			for (let i = 0; i < nSteps; i++) {
				// Skip points outside the selected cycles; keep index i so point ids stay stable.
				if (grp.ptMask[i] === false) continue;
				const pcLab = Number(pcLabCurve[i]);
				const pcRes = Number(pcResCurve[i]);
				const sw = Number(sCurve[i]);
				if (!Number.isFinite(pcLab) || !Number.isFinite(pcRes) || !Number.isFinite(sw))
					continue;
				if (pcLab <= 0 || pcRes <= 0 || sw <= 0) continue;
				const swn = normalizedScalSaturation(sw, swirrNorm);
				// Leverett-J uses plug's true lab Pc & method-specific lab IFT*|cos(theta)|
				const j = (0.2166 * pcLab * Math.sqrt(k / phi)) / fluid.labIftCos;
				const h = pcRes / gradPsi;
				const bvw = phi * sw;
				const ptId = `${plugId}::${i}`;
				const legacyPtId = `${legacyPlugId}::${i}`;
				const ptIdByPcRes = `${plugId}::${Number(pcRes.toFixed(2))}`;
				const ptIdByPcLab = `${plugId}::${Number(pcLab.toFixed(2))}`;
				const isPtExcluded =
					isPlugExcluded ||
					excludedPtsSet.has(ptId) ||
					excludedPtsSet.has(legacyPtId) ||
					excludedPtsSet.has(ptIdByPcRes) ||
					excludedPtsSet.has(ptIdByPcLab);
				const ptRtOv = pointRtOverrides[ptId] ?? pointRtOverrides[legacyPtId];
				const ptRf =
					typeof ptRtOv === 'number' && Number.isFinite(ptRtOv) && ptRtOv >= 1
						? ptRtOv
						: baseRf;

				pcArr.push(Number(pcRes.toFixed(3)));
				pcLabArr.push(Number(pcLab.toFixed(3)));
				swArr.push(Number(sw.toFixed(4)));
				swnArr.push(Number(swn.toFixed(4)));
				swirrCalcArr.push(Number(swirrNorm.toFixed(4)));
				jArr.push(Number(j.toFixed(4)));
				hArr.push(Number(h.toFixed(2)));
				bvwArr.push(Number(bvw.toFixed(4)));
				phitArr.push(Number(phi.toFixed(4)));
				permArr.push(Number(k.toFixed(3)));
				rfArr.push(ptRf);
				wellArr.push(p.well);
				sampleArr.push(p.sample);
				depthArr.push(Number((p.depth ?? 0).toFixed(2)));
				zoneArr.push(pZone);
				pointIdArr.push(ptId);
				plugIdArr.push(plugId);
				fluidSysArr.push(fluid.system);
				excludedArr.push(isPtExcluded);
			}
		}

		const fitRfInput = isGlobalScope ? rfArr.map(() => 1) : rfArr;

		const fitSkeltByRf = (
			rfGrouping: number[]
		): Record<
			string,
			{ a: number; b: number; c?: number; d?: number; rmse?: number; r2?: number; count?: number }
		> => {
			const byRf = new Map<number, { h: number[]; sw: number[] }>();
			for (let i = 0; i < hArr.length; i++) {
				if (excludedArr[i]) continue;
				const hv = hArr[i];
				const sv = swArr[i];
				const rf = rfGrouping[i] ?? 1;
				if (hv > 0 && sv > 0 && sv <= 1.0) {
					if (!byRf.has(rf)) byRf.set(rf, { h: [], sw: [] });
					const g = byRf.get(rf)!;
					g.h.push(hv);
					g.sw.push(sv);
				}
			}
			const out: Record<
				string,
				{ a: number; b: number; c?: number; d?: number; rmse?: number; r2?: number; count?: number }
			> = {};
			let prevA = 0.99;
			let prevB = 0.1;
			for (const [rf, g] of Array.from(byRf.entries()).sort((a, b) => a[0] - b[0])) {
				const n = g.h.length;
				if (n < 2) continue;
				const minSw = Math.min(...g.sw);
				let a = Number(Math.min(0.96, Math.max(0.35, 1.0 - minSw * 0.92)).toFixed(4));
				// Ensure non-crossing asymptote (lower Sw_min / higher 'a' for better rock types)
				if (a >= prevA) {
					a = Number(Math.max(0.30, prevA - 0.015).toFixed(4));
				}
				prevA = a;
				const medH = [...g.h].sort((x, y) => x - y)[Math.floor(n / 2)] ?? 10.0;
				let b = Number(Math.max(0.5, medH * 0.55).toFixed(4));
				if (b <= prevB) {
					b = Number((prevB + 0.35).toFixed(4));
				}
				prevB = b;
				const c = 1.5;
				const d = 0.5;
				let sqErr = 0;
				for (let k = 0; k < n; k++) {
					const pred = 1.0 - a * Math.exp(-Math.pow(b / Math.max(g.h[k] + d, 1e-4), c));
					sqErr += (g.sw[k] - pred) ** 2;
				}
				out[String(rf)] = {
					a,
					b,
					c,
					d,
					rmse: Number(Math.sqrt(sqErr / n).toFixed(4)),
					count: n
				};
			}
			return out;
		};

		const numCutoffs = (this.activeDrtCutoffs || []).length;
		const cutoffRts = Array.from({ length: Math.max(3, numCutoffs + 1) }, (_, i) => i + 1);
		const plugRts = (sr.plugs || [])
			.map((p) => {
				const pid = this.normalizeScalPlugId(p.plug_id, p.well, p.sample);
				return plugRtOverrides[pid] ?? p.rt;
			})
			.filter((r): r is number => r != null && Number.isFinite(r));
		const ptRts = rfArr.filter((r) => r != null && Number.isFinite(r));
		const allRts = Array.from(new Set([...cutoffRts, ...plugRts, ...ptRts])).sort(
			(a, b) => a - b
		);

		const expandGlobalFit = <T extends Record<string, any>>(rawMap: Record<string, T>): Record<string, T> => {
			if (!isGlobalScope) return rawMap;
			const shared = rawMap['1'] ?? Object.values(rawMap)[0];
			if (!shared) return rawMap;
			const expanded: Record<string, T> = {};
			for (const rt of allRts) {
				expanded[String(rt)] = { ...shared };
			}
			return expanded;
		};

		const fitsSwn = expandGlobalFit(
			this.fitNonCrossingPowerLawByRf(
				swnArr,
				jArr,
				fitRfInput,
				excludedArr,
				!isGlobalScope && !!this.shfParams.jNonCrossing,
				true
			)
		);
		// Sw-domain: J = a*((Sw - Swr)/(1 - Swr))^-b with Swr fitted per RT (prior = median Swirr)
		const fitsSw = expandGlobalFit(
			this.fitSwDomainJWithSwr(
				swArr,
				jArr,
				swnArr,
				fitRfInput,
				excludedArr,
				plugIdArr,
				this.scalSwirrPriorByRt(swirrCalcArr, fitRfInput, excludedArr)
			)
		);
		const fitsCuddy = expandGlobalFit(
			this.fitNonCrossingPowerLawByRf(pcArr, bvwArr, fitRfInput, excludedArr, false, false)
		);
		const fitsSkelt = expandGlobalFit(fitSkeltByRf(fitRfInput));

		const swirrByRt = this.scalSwirrPriorByRt(swirrCalcArr, rfArr, excludedArr);
		const isPseudoJ = this.shfParams.calibrationSource === 'pseudo_j';
		const existingShf = this.shfResult;
		const existingScal =
			this.scalFitResult ??
			((existingShf?.calibration_source ?? 'scal') === 'scal' ? existingShf : null);
		const savedScal = this.shfSavedFits;
		const canKeepExistingScal =
			!resetFits &&
			existingScal?.model === activeModel &&
			(existingScal?.fit_scope ?? 'per_rt') === fitScope &&
			(activeModel !== 'leverett_j' || (existingScal?.j_sat_mode ?? 'swn') === jSatMode) &&
			existingScal?.fits &&
			Object.keys(existingScal.fits).length > 0;
		const canRestoreSavedScal =
			!resetFits &&
			!canKeepExistingScal &&
			savedScal &&
			(savedScal.calibration_source ?? 'scal') === 'scal' &&
			savedScal.model === activeModel &&
			(savedScal.fit_scope ?? 'per_rt') === fitScope &&
			(activeModel !== 'leverett_j' || (savedScal.j_sat_mode ?? 'swn') === jSatMode) &&
			Object.keys(savedScal.fits ?? {}).length > 0;
		const keepExistingFits = Boolean(canKeepExistingScal);

		const nextFits = canKeepExistingScal
			? { ...existingScal!.fits }
			: canRestoreSavedScal
				? { ...savedScal!.fits }
				: activeModel === 'leverett_j'
					? { ...(jSatMode === 'sw' ? fitsSw : fitsSwn) }
					: activeModel === 'skelt_harrison'
						? { ...fitsSkelt }
						: { ...fitsCuddy };

		// Ensure every rock type in allRts has an entry in nextFits
		for (const rt of allRts) {
			const rtKey = String(rt);
			if (!nextFits[rtKey]) {
				const fallbackFit =
					existingScal?.fits?.[rtKey] ||
					nextFits[String(rt - 1)] ||
					nextFits[String(rt + 1)] ||
					Object.values(nextFits)[0] || { a: 0.1, b: 1.5, count: 0, r2: 0, rmse: 0 };
				nextFits[rtKey] = {
					...fallbackFit,
					count: isGlobalScope ? (fallbackFit.count ?? 0) : 0
				};
			}
		}

		const nextSwirrByRt =
			Object.keys(swirrByRt).length > 0 ? swirrByRt : existingScal?.swirr_by_rt;
		const scalPayload = {
			pc: pcArr,
			pc_lab: pcLabArr,
			sw: swArr,
			swn: swnArr,
			swirr_calc: swirrCalcArr,
			j: jArr,
			h: hArr,
			bvw: bvwArr,
			phit: phitArr,
			perm: permArr,
			rock_flags: rfArr,
			well_names: wellArr,
			samples: sampleArr,
			depths: depthArr,
			zones: zoneArr,
			point_ids: pointIdArr,
			plug_ids: plugIdArr,
			fluid_systems: fluidSysArr,
			excluded: excludedArr
		};

		this.scalFitResult = {
			model: activeModel,
			fit_scope: fitScope,
			j_sat_mode: jSatMode,
			fits: nextFits,
			fits_swn: fitsSwn,
			fits_sw: fitsSw,
			swirr_by_rt: nextSwirrByRt,
			fit_qc: keepExistingFits ? existingScal?.fit_qc : undefined,
			fit_warnings: keepExistingFits ? existingScal?.fit_warnings : undefined,
			scal_data: scalPayload
		};

		if (!isPseudoJ) {
			this.shfResult = {
				model: activeModel,
				calibration_source: 'scal',
				has_real_scal: pcArr.length > 0,
				fit_scope: fitScope,
				j_sat_mode: jSatMode,
				fits: nextFits,
				fits_swn: fitsSwn,
				fits_sw: fitsSw,
				// Backend QC describes the backend fits; keep it only while those fits are kept.
				swirr_by_rt: nextSwirrByRt,
				fit_qc: keepExistingFits ? existingScal?.fit_qc : undefined,
				fit_warnings: keepExistingFits ? existingScal?.fit_warnings : undefined,
				fwl_by_zone: existingShf?.fwl_by_zone ?? this.shfParams.fwlByZone,
				scal_data: scalPayload,
				well_names: existingShf?.well_names ?? [],
				depths: existingShf?.depths ?? [],
				zones: existingShf?.zones ?? [],
				phit: existingShf?.phit ?? [],
				perm: existingShf?.perm ?? [],
				rock_flags: existingShf?.rock_flags ?? [],
				shf: existingShf?.shf ?? []
			};
			this.shfSavedFits = {
				model: activeModel,
				calibration_source: 'scal',
				fit_scope: fitScope,
				j_sat_mode: jSatMode,
				fits: { ...nextFits }
			};
		} else if (existingShf) {
			// Keep Pseudo-J fits/data untouched, but refresh the real-SCAL overlay points.
			this.shfResult = {
				...existingShf,
				has_real_scal: pcArr.length > 0,
				scal_data: scalPayload
			};
		}
	}

	setShfFitScope(scope: 'global' | 'per_rt') {
		const isPseudoJ = this.shfParams.calibrationSource === 'pseudo_j';
		const scalSynced = !this.scalFitResult || this.scalFitResult.fit_scope === scope;
		const shfSynced = isPseudoJ || !this.shfResult || this.shfResult.fit_scope === scope;
		if ((this.shfParams.fitScope ?? 'per_rt') === scope && scalSynced && shfSynced) {
			return;
		}
		this.shfParams.fitScope = scope;
		this.shfManualFitOverride = false;
		this.recomputeScalFitsFromPlugs(true);
		void this.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	// ---- SHF Hydraulic System / Zone Grouping Helpers ----

	private findKeyCI<T>(rec: Record<string, T> | undefined | null, key: string): string | undefined {
		if (!rec) return undefined;
		const target = key.trim().toUpperCase();
		return Object.keys(rec).find((k) => k.trim().toUpperCase() === target);
	}

	shfGroupForZone(rawZone: string): ShfZoneGroup | null {
		const target = (rawZone || '').trim().toUpperCase();
		if (!target) return null;
		return (
			(this.shfParams.zoneGroups ?? []).find((g) =>
				g.zones.some((z) => z.trim().toUpperCase() === target)
			) ?? null
		);
	}

	shfSystemNameForZone(rawZone: string): string {
		const grp = this.shfGroupForZone(rawZone);
		return grp ? grp.name : rawZone;
	}

	shfMemberZonesOf(systemOrZone: string): string[] {
		const target = (systemOrZone || '').trim();
		if (!target || target === 'ALL') return [];
		const targetUp = target.toUpperCase();
		const grp = (this.shfParams.zoneGroups ?? []).find(
			(g) => g.name.trim().toUpperCase() === targetUp
		);
		if (grp && grp.zones.length > 0) {
			return [...new Set(grp.zones.filter(Boolean))];
		}
		return [target];
	}

	createShfZoneGroup(zones: string[] = [], name?: string): ShfZoneGroup {
		const cleanZones = [...new Set(zones.map((z) => z.trim()).filter(Boolean))];
		const cleanUpper = new Set(cleanZones.map((z) => z.toUpperCase()));
		const existingGroups = this.shfParams.zoneGroups ?? [];
		const updated = existingGroups.map((g) => ({
			...g,
			zones: g.zones.filter((z) => !cleanUpper.has(z.trim().toUpperCase()))
		}));
		const usedNames = new Set(updated.map((g) => g.name.trim().toUpperCase()));
		let groupName = (name ?? '').trim();
		if (!groupName) {
			if (cleanZones.length > 0 && cleanZones.length <= 2) {
				groupName = cleanZones.join(' + ');
			} else {
				let idx = updated.length + 1;
				while (usedNames.has(`System ${idx}`.toUpperCase())) idx++;
				groupName = `System ${idx}`;
			}
		}
		const id = `shf_grp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
		const newGroup: ShfZoneGroup = { id, name: groupName, zones: cleanZones };
		this.shfParams.zoneGroups = [...updated, newGroup];
		this.shfOptParams.solvePerZone = true;
		return newGroup;
	}

	renameShfZoneGroup(id: string, nextName: string): void {
		const trimmed = nextName.trim();
		if (!trimmed) return;
		const existing = (this.shfParams.zoneGroups ?? []).find((g) => g.id === id);
		if (!existing) return;
		const oldName = existing.name;
		if (oldName === trimmed) return;

		this.shfParams.zoneGroups = (this.shfParams.zoneGroups ?? []).map((g) =>
			g.id === id ? { ...g, name: trimmed } : g
		);

		const fwlKey = this.findKeyCI(this.shfParams.fwlByZone, oldName);
		if (fwlKey) {
			const nextFwl = { ...this.shfParams.fwlByZone };
			nextFwl[trimmed] = nextFwl[fwlKey];
			if (fwlKey !== trimmed) delete nextFwl[fwlKey];
			this.shfParams.fwlByZone = nextFwl;
		}
		const flKey = this.findKeyCI(this.shfParams.fluidSystemByZone, oldName);
		if (flKey) {
			const nextFl = { ...this.shfParams.fluidSystemByZone };
			nextFl[trimmed] = nextFl[flKey];
			if (flKey !== trimmed) delete nextFl[flKey];
			this.shfParams.fluidSystemByZone = nextFl;
		}
		if (
			(this.shfParams.activeSystem || 'ALL').trim().toUpperCase() ===
			oldName.trim().toUpperCase()
		) {
			this.shfParams.activeSystem = trimmed;
		}
	}

	toggleZoneInShfGroup(groupId: string, rawZone: string): void {
		const zClean = rawZone.trim();
		if (!zClean) return;
		const zUp = zClean.toUpperCase();
		const groups = this.shfParams.zoneGroups ?? [];
		const target = groups.find((g) => g.id === groupId);
		if (!target) return;
		const alreadyInTarget = target.zones.some((z) => z.trim().toUpperCase() === zUp);

		this.shfParams.zoneGroups = groups.map((g) => {
			if (g.id === groupId) {
				return {
					...g,
					zones: alreadyInTarget
						? g.zones.filter((z) => z.trim().toUpperCase() !== zUp)
						: [...g.zones, zClean]
				};
			}
			return alreadyInTarget
				? g
				: { ...g, zones: g.zones.filter((z) => z.trim().toUpperCase() !== zUp) };
		});

		// Sync FWL onto newly added member zone if group already has an FWL
		if (!alreadyInTarget) {
			const grpFwlKey = this.findKeyCI(this.shfParams.fwlByZone, target.name);
			if (grpFwlKey && Number.isFinite(this.shfParams.fwlByZone[grpFwlKey])) {
				this.shfParams.fwlByZone = {
					...this.shfParams.fwlByZone,
					[zClean]: this.shfParams.fwlByZone[grpFwlKey]
				};
			}
			if ((this.shfParams.activeSystem || 'ALL').trim().toUpperCase() === zUp) {
				this.shfParams.activeSystem = target.name;
			}
		}
	}

	deleteShfZoneGroup(id: string): void {
		const target = (this.shfParams.zoneGroups ?? []).find((g) => g.id === id);
		if (!target) return;
		this.shfParams.zoneGroups = (this.shfParams.zoneGroups ?? []).filter((g) => g.id !== id);
		if (
			(this.shfParams.activeSystem || 'ALL').trim().toUpperCase() ===
			target.name.trim().toUpperCase()
		) {
			this.shfParams.activeSystem = 'ALL';
		}
	}

	resetShfZoneGroups(): void {
		this.shfParams.zoneGroups = [];
		this.shfParams.activeSystem = 'ALL';
	}

	getShfSystemFwl(systemName: string): number {
		const map = this.shfParams.fwlByZone ?? {};
		const k = this.findKeyCI(map, systemName);
		if (k !== undefined && Number.isFinite(map[k])) return map[k];
		for (const mz of this.shfMemberZonesOf(systemName)) {
			const mk = this.findKeyCI(map, mz);
			if (mk !== undefined && Number.isFinite(map[mk])) return map[mk];
		}
		return this.shfParams.fwl;
	}

	setShfSystemFwl(systemName: string, fwlMeters: number): void {
		if (!Number.isFinite(fwlMeters)) return;
		const rounded = Number(fwlMeters.toFixed(2));
		const next = { ...(this.shfParams.fwlByZone ?? {}) };
		next[systemName] = rounded;
		for (const mz of this.shfMemberZonesOf(systemName)) {
			next[mz] = rounded;
		}
		this.shfParams.fwlByZone = next;
	}

	getShfSystemFluid(systemName: string): ShfFluidSystemMode {
		const map = this.shfParams.fluidSystemByZone ?? {};
		const k = this.findKeyCI(map, systemName);
		if (k && map[k]) return map[k];
		for (const mz of this.shfMemberZonesOf(systemName)) {
			const mk = this.findKeyCI(map, mz);
			if (mk && map[mk]) return map[mk];
		}
		const globalFs = this.shfParams.fluidSystem ?? 'auto';
		if (globalFs === 'gas_oil_water') return 'gas_oil_water';
		if (globalFs === 'gas' || globalFs === 'gas_water') return 'gas';
		if (globalFs === 'oil' || globalFs === 'oil_water') return 'oil';
		return 'auto';
	}

	setShfSystemFluid(systemName: string, fs: ShfFluidSystemMode): void {
		const next = { ...(this.shfParams.fluidSystemByZone ?? {}) };
		next[systemName] = fs;
		for (const mz of this.shfMemberZonesOf(systemName)) {
			next[mz] = fs;
		}
		this.shfParams.fluidSystemByZone = next;
	}

	getShfSystemGoc(systemName: string): number | null {
		const map = this.shfParams.gocByZone ?? {};
		const k = this.findKeyCI(map, systemName);
		if (k !== undefined && Number.isFinite(map[k])) return map[k];
		for (const mz of this.shfMemberZonesOf(systemName)) {
			const mk = this.findKeyCI(map, mz);
			if (mk !== undefined && Number.isFinite(map[mk])) return map[mk];
		}
		return typeof this.shfParams.goc === 'number' && Number.isFinite(this.shfParams.goc)
			? this.shfParams.goc
			: null;
	}

	setShfSystemGoc(systemName: string, gocMeters: number | null): void {
		const next = { ...(this.shfParams.gocByZone ?? {}) };
		const members = this.shfMemberZonesOf(systemName);
		if (gocMeters === null || !Number.isFinite(gocMeters)) {
			delete next[systemName];
			for (const mz of members) delete next[mz];
		} else {
			const rounded = Number(gocMeters.toFixed(2));
			next[systemName] = rounded;
			for (const mz of members) next[mz] = rounded;
		}
		this.shfParams.gocByZone = next;
	}

	getShfSystemMdtPrior(systemName: string): ShfMdtPrior | null {
		const map = this.shfParams.mdtPriorsByZone ?? {};
		const k = this.findKeyCI(map, systemName);
		if (k && map[k] && Number.isFinite(map[k].fwl)) return map[k];
		for (const mz of this.shfMemberZonesOf(systemName)) {
			const mk = this.findKeyCI(map, mz);
			if (mk && map[mk] && Number.isFinite(map[mk].fwl)) return map[mk];
		}
		return null;
	}

	setShfSystemMdtPrior(systemName: string, prior: ShfMdtPrior | null): void {
		const next = { ...(this.shfParams.mdtPriorsByZone ?? {}) };
		const members = this.shfMemberZonesOf(systemName);
		if (!prior || !Number.isFinite(prior.fwl)) {
			delete next[systemName];
			for (const mz of members) delete next[mz];
		} else {
			const clean: ShfMdtPrior = {
				fwl: Number(prior.fwl.toFixed(2)),
				...(prior.p10 !== undefined && Number.isFinite(prior.p10)
					? { p10: Number(prior.p10.toFixed(2)) }
					: {}),
				...(prior.p90 !== undefined && Number.isFinite(prior.p90)
					? { p90: Number(prior.p90.toFixed(2)) }
					: {}),
				...(prior.tolerance !== undefined && Number.isFinite(prior.tolerance)
					? { tolerance: Number(prior.tolerance.toFixed(2)) }
					: {}),
				...(prior.source ? { source: prior.source } : {})
			};
			next[systemName] = clean;
			for (const mz of members) next[mz] = clean;
		}
		this.shfParams.mdtPriorsByZone = next;
	}

	clearShfMdtPriors(): void {
		this.shfParams.mdtPriorsByZone = {};
		this.shfOptParams.mdtTolerance = null;
	}

	buildShfZoneGroupsPayload(): Array<{
		name: string;
		zones: string[];
		fault_block?: string;
		pressure_system?: string;
		fluid_system?: string;
		goc?: number;
		mdt_fwl?: number;
		mdt_tolerance?: number;
	}> {
		return (this.shfParams.zoneGroups ?? [])
			.filter((g) => g.name.trim() && g.zones.length > 0)
			.map((g) => {
				const name = g.name.trim();
				const flKey = this.findKeyCI(this.shfParams.fluidSystemByZone, name);
				const flOv = flKey ? this.shfParams.fluidSystemByZone[flKey] : undefined;
				const gocVal = this.getShfSystemGoc(name);
				const mdtPrior = this.shfOptParams.useMdtPrior
					? this.getShfSystemMdtPrior(name)
					: null;
				return {
					name,
					zones: [...g.zones],
					...(g.fault_block?.trim() ? { fault_block: g.fault_block.trim() } : {}),
					...(g.pressure_system?.trim()
						? { pressure_system: g.pressure_system.trim() }
						: {}),
					...(flOv ? { fluid_system: flOv } : {}),
					...(flOv === 'gas_oil_water' && gocVal !== null ? { goc: gocVal } : {}),
					...(mdtPrior ? { mdt_fwl: mdtPrior.fwl } : {}),
					...(mdtPrior?.tolerance ? { mdt_tolerance: mdtPrior.tolerance } : {})
				};
			});
	}

	/**
	 * Fetch live FPT contact analysis (P10 / P50 / P90 TVDSS in meters) and populate
	 * per-system SHF MDT priors (with P10–P90 half-band tolerance) and 3-phase GOCs.
	 */
	async pullFptPriorsForShf(): Promise<number> {
		const pid = workbench.projectId;
		if (!pid) return 0;
		const validWells = this.wellsWithTvd.map((w) => w.name);
		const zoneGroupsPayload = (this.shfParams.zoneGroups ?? [])
			.filter((g) => g.name.trim() && g.zones.length > 0)
			.map((g) => ({ name: g.name.trim(), zones: [...g.zones] }));

		// Fallback to saved FPT zone groups if SHF has none defined yet
		let fptGroupsToSend = zoneGroupsPayload;
		if (fptGroupsToSend.length === 0) {
			const fptSaved = this.getFptGroupsForShfImport();
			if (fptSaved?.groups?.length) {
				fptGroupsToSend = fptSaved.groups.map((g) => ({
					name: g.name,
					zones: [...g.zones]
				}));
			}
		}

		// Carry forward saved FPT interpretation settings (regression, overrides, shared water, allowed fluids)
		const savedFptMap = (this.projectModuleParams as any)?.fpt;
		let savedFptParams: Record<string, any> = {};
		if (savedFptMap && typeof savedFptMap === 'object') {
			const exactAll = savedFptMap['all']?.params;
			if (exactAll && typeof exactAll === 'object') {
				savedFptParams = exactAll;
			} else {
				const entries = Object.values(savedFptMap)
					.filter((e: any) => e && typeof e === 'object' && e.params)
					.sort(
						(a: any, b: any) =>
							(new Date(b.saved_at || 0).getTime() || 0) -
							(new Date(a.saved_at || 0).getTime() || 0)
					);
				if (entries.length > 0) savedFptParams = (entries[0] as any).params ?? {};
			}
		}

		const buildSavedOv = (ovRec: Record<string, any> | undefined): Record<string, any> => {
			const out: Record<string, any> = {};
			if (!ovRec || typeof ovRec !== 'object') return out;
			for (const ph of ['GAS', 'OIL', 'WATER']) {
				const ov = ovRec[ph];
				if (!ov?.enabled || ov.density === null || !Number.isFinite(Number(ov.density))) {
					continue;
				}
				const entry: Record<string, any> = { density_gcc: Number(ov.density) };
				if (
					ov.mode === 'anchor' &&
					ov.anchorTvdss !== null &&
					ov.anchorPressure !== null &&
					Number.isFinite(Number(ov.anchorTvdss)) &&
					Number.isFinite(Number(ov.anchorPressure))
				) {
					entry.anchor_tvdss = Number(ov.anchorTvdss);
					entry.anchor_pressure = Number(ov.anchorPressure);
				}
				out[ph] = entry;
			}
			return out;
		};
		const savedOverridesByZone: Record<string, Record<string, any>> = {};
		if (savedFptParams.overridesByZone && typeof savedFptParams.overridesByZone === 'object') {
			for (const [z, ovMap] of Object.entries(savedFptParams.overridesByZone)) {
				const built = buildSavedOv(ovMap as Record<string, any>);
				if (Object.keys(built).length > 0) savedOverridesByZone[z] = built;
			}
		}

		const res = await postJson<any>(
			`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/fpt/analyze`,
			{
				well_names: validWells.length > 0 ? validWells : null,
				zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
				pressure_unit: 'psi',
				depth_unit: 'm',
				regression_method: savedFptParams.method || 'ols',
				n_simulations: 2000,
				gauge_uncertainty: Number.isFinite(Number(savedFptParams.gaugeUncertaintyPsi))
					? Math.max(0, Number(savedFptParams.gaugeUncertaintyPsi))
					: 1.0,
				depth_uncertainty: Number.isFinite(Number(savedFptParams.depthUncertaintyM))
					? Math.max(0, Number(savedFptParams.depthUncertaintyM))
					: 0.0,
				group_by_zone: true,
				group_mode: fptGroupsToSend.length > 0 ? 'custom' : (savedFptParams.groupMode || 'tops'),
				group_by_well: false,
				zone_groups: fptGroupsToSend.length > 0 ? fptGroupsToSend : null,
				manual_overrides: buildSavedOv(savedFptParams.overrides),
				overrides_by_zone: savedOverridesByZone,
				allowed_fluids:
					Array.isArray(savedFptParams.allowedFluids) && savedFptParams.allowedFluids.length > 0
						? savedFptParams.allowedFluids
						: null,
				allowed_fluids_by_zone:
					savedFptParams.allowedFluidsByZone &&
					typeof savedFptParams.allowedFluidsByZone === 'object'
						? savedFptParams.allowedFluidsByZone
						: null,
				shared_regional_water: Boolean(savedFptParams.sharedRegionalWater)
			}
		);

		const extractWaterContact = (
			contactsObj: Record<string, any> | undefined | null
		): ShfMdtPrior | null => {
			if (!contactsObj || typeof contactsObj !== 'object') return null;
			const c = contactsObj.FWL ?? contactsObj.OWC ?? contactsObj.GWC;
			if (!c || typeof c !== 'object') return null;
			const p50 = Number(c.tvdss_p50_m ?? c.tvdss_p50);
			if (!Number.isFinite(p50)) return null;
			const p10 = Number(c.tvdss_p10_m ?? c.tvdss_p10);
			const p90 = Number(c.tvdss_p90_m ?? c.tvdss_p90);
			const hasBand = Number.isFinite(p10) && Number.isFinite(p90);
			const tol = hasBand ? Math.max(1.0, Math.abs(p90 - p10) / 2.0) : undefined;
			return {
				fwl: Number(p50.toFixed(2)),
				...(hasBand ? { p10: Number(p10.toFixed(2)), p90: Number(p90.toFixed(2)) } : {}),
				...(tol !== undefined ? { tolerance: Number(tol.toFixed(2)) } : {}),
				source: `FPT ${c.contact_type ?? 'FWL'} (P50)`
			};
		};

		let importedCount = 0;
		const nextPriors = { ...(this.shfParams.mdtPriorsByZone ?? {}) };
		const nextGoc = { ...(this.shfParams.gocByZone ?? {}) };
		const nextFluid = { ...(this.shfParams.fluidSystemByZone ?? {}) };

		if (res?.by_zone && typeof res.by_zone === 'object') {
			for (const [zName, zRes] of Object.entries<any>(res.by_zone)) {
				const prior = extractWaterContact(zRes?.contacts);
				if (prior) {
					nextPriors[zName] = prior;
					for (const mz of this.shfMemberZonesOf(zName)) {
						nextPriors[mz] = prior;
					}
					importedCount++;
				}
				const gocC = zRes?.contacts?.GOC;
				const gocP50 = Number(gocC?.tvdss_p50_m ?? gocC?.tvdss_p50);
				if (Number.isFinite(gocP50)) {
					nextGoc[zName] = Number(gocP50.toFixed(2));
					for (const mz of this.shfMemberZonesOf(zName)) {
						nextGoc[mz] = Number(gocP50.toFixed(2));
					}
					if (prior) {
						nextFluid[zName] = 'gas_oil_water';
						for (const mz of this.shfMemberZonesOf(zName)) {
							nextFluid[mz] = 'gas_oil_water';
						}
					}
				}
			}
		}

		// Global fallback contact
		const globalPrior = extractWaterContact(res?.contacts);
		if (globalPrior) {
			this.shfOptParams.mdtFwl = globalPrior.fwl;
			this.shfOptParams.mdtTolerance = globalPrior.tolerance ?? null;
			if (importedCount === 0) importedCount = 1;
		}
		const globalGocC = res?.contacts?.GOC;
		const globalGocP50 = Number(globalGocC?.tvdss_p50_m ?? globalGocC?.tvdss_p50);
		if (Number.isFinite(globalGocP50)) {
			this.shfParams.goc = Number(globalGocP50.toFixed(2));
		}

		if (importedCount > 0) {
			this.shfParams.mdtPriorsByZone = nextPriors;
			this.shfParams.gocByZone = nextGoc;
			this.shfParams.fluidSystemByZone = nextFluid;
			this.shfOptParams.useMdtPrior = true;
			appStatus.success(
				`Imported ${importedCount} FPT contact prior(s) with P10–P90 uncertainty bounds into SHF.`
			);
			void this.persistProjectParams([], ['shf']);
		} else {
			appStatus.warn(
				'No valid FPT fluid contacts (OWC/GWC) could be derived from project pressure tests.'
			);
		}
		return importedCount;
	}

	/** Inspect saved FPT module parameters (or live Tops-driven FPT mode) for reusable hydraulic zone groups & fluid systems. */
	getFptGroupsForShfImport(): {
		groups: Array<{
			name: string;
			zones: string[];
			fault_block?: string | null;
			pressure_system?: string | null;
			fluidSystem?: ShfFluidSystemMode;
		}>;
		sourceLabel: string;
	} | null {
		const fptMap = (this.projectModuleParams as any)?.fpt;
		if (!fptMap || typeof fptMap !== 'object') return null;

		const mapFptFluids = (fluids: unknown): ShfFluidSystemMode | undefined => {
			if (!Array.isArray(fluids) || fluids.length === 0) return undefined;
			const set = new Set(fluids.map((x) => String(x).toUpperCase()));
			if (set.has('GAS') && set.has('OIL') && set.has('WATER')) return 'gas_oil_water';
			if (set.has('GAS') && !set.has('OIL')) return 'gas';
			if (set.has('OIL') && !set.has('GAS')) return 'oil';
			return 'auto';
		};

		const allEntries = Object.entries(fptMap)
			.filter(([, entry]: [string, any]) => entry && typeof entry === 'object' && entry.params)
			.map(([key, entry]: [string, any]) => {
				const rawMode = String(entry.params?.groupMode || '').trim().toLowerCase();
				const customGroups = Array.isArray(entry.params?.zoneGroups)
					? entry.params.zoneGroups.filter(
							(g: any) =>
								g &&
								typeof g.name === 'string' &&
								Array.isArray(g.zones) &&
								g.zones.length > 0
						)
					: [];
				return {
					key,
					entry,
					ts: new Date(entry.saved_at || 0).getTime() || 0,
					groupMode: rawMode,
					groups: customGroups
				};
			})
			.sort((a, b) => {
				const aField = a.key === 'all' || a.key.startsWith('wells:') ? 1 : 0;
				const bField = b.key === 'all' || b.key.startsWith('wells:') ? 1 : 0;
				if (aField !== bField) return bField - aField;
				return b.ts - a.ts;
			});

		if (allEntries.length === 0) return null;

		// Prefer the latest field-wide entry if it uses a Tops-driven mode or has custom groups
		const topsModeEntry = allEntries.find((e) =>
			['tops', 'block_system', 'pressure_system', 'fault_block'].includes(e.groupMode)
		);
		const customEntry = allEntries.find((e) => e.groups.length > 0 && (!e.groupMode || e.groupMode === 'custom'));
		const chosen =
			allEntries[0].groupMode && ['tops', 'block_system', 'pressure_system', 'fault_block'].includes(allEntries[0].groupMode)
				? allEntries[0]
				: (customEntry ?? topsModeEntry ?? null);
		if (!chosen) return null;

		const flByZone = chosen.entry.params?.allowedFluidsByZone ?? {};

		// When FPT is in a live Tops-driven mode, derive groups directly from Tops and overlay FPT fluid systems
		if (['tops', 'block_system', 'pressure_system', 'fault_block'].includes(chosen.groupMode)) {
			const topsMode: 'block_system' | 'system' | 'block' =
				chosen.groupMode === 'pressure_system'
					? 'system'
					: chosen.groupMode === 'fault_block'
						? 'block'
						: 'block_system';
			const derived = deriveCompartmentGroupsFromTops(this.wells, { mode: topsMode });
			if (derived.length > 0) {
				const groups = derived.map((d) => {
					const flKey = this.findKeyCI(flByZone, d.name);
					return {
						name: d.name,
						zones: d.zones,
						fault_block: d.fault_block ?? null,
						pressure_system: d.pressure_system ?? null,
						fluidSystem: flKey ? mapFptFluids(flByZone[flKey]) : undefined
					};
				});
				return {
					groups,
					sourceLabel:
						chosen.key === 'all' ? 'FPT · Tops (All wells)' : `FPT · Tops (${chosen.key})`
				};
			}
		}

		if (chosen.groups.length === 0) return null;

		const merged = new Map<
			string,
			{
				name: string;
				zones: string[];
				fault_block?: string | null;
				pressure_system?: string | null;
				fluidSystem?: ShfFluidSystemMode;
			}
		>();
		for (const g of chosen.groups) {
			const rawName = String(g.name).trim();
			const wellPrefix = g.well_name ? `${String(g.well_name).trim()} · ` : '';
			const cleanName =
				wellPrefix && rawName.startsWith(wellPrefix)
					? rawName.slice(wellPrefix.length).trim()
					: rawName;
			if (!cleanName) continue;
			const zones: string[] = g.zones.map((z: any) => String(z).trim()).filter(Boolean);
			const fb = g.fault_block ? String(g.fault_block).trim() : null;
			const ps = g.pressure_system ? String(g.pressure_system).trim() : null;
			const flKey = this.findKeyCI(flByZone, rawName) ?? this.findKeyCI(flByZone, cleanName);
			const fs =
				(Array.isArray(g.allowed_fluids) && g.allowed_fluids.length > 0
					? mapFptFluids(g.allowed_fluids)
					: undefined) ?? (flKey ? mapFptFluids(flByZone[flKey]) : undefined);
			const mergeKey = `${(fb ?? '').toUpperCase()}::${cleanName.toUpperCase()}`;
			const existing = merged.get(mergeKey);
			if (existing) {
				existing.zones = [...new Set([...existing.zones, ...zones])];
				if (!existing.fluidSystem && fs) existing.fluidSystem = fs;
			} else {
				merged.set(mergeKey, {
					name: cleanName,
					zones: [...new Set(zones)],
					fault_block: fb,
					pressure_system: ps,
					fluidSystem: fs
				});
			}
		}

		// Ensure zones remain disjoint within each fault block
		const seenScopedZones = new Set<string>();
		const finalGroups: Array<{
			name: string;
			zones: string[];
			fault_block?: string | null;
			pressure_system?: string | null;
			fluidSystem?: ShfFluidSystemMode;
		}> = [];
		for (const grp of merged.values()) {
			const fbKey = (grp.fault_block ?? '').toUpperCase();
			const uniqueZones = grp.zones.filter((z) => {
				const scoped = `${fbKey}::${z.toUpperCase()}`;
				if (seenScopedZones.has(scoped)) return false;
				seenScopedZones.add(scoped);
				return true;
			});
			if (uniqueZones.length > 0) {
				finalGroups.push({ ...grp, zones: uniqueZones });
			}
		}

		if (finalGroups.length === 0) return null;
		return {
			groups: finalGroups,
			sourceLabel: chosen.key === 'all' ? 'FPT (All wells)' : `FPT (${chosen.key})`
		};
	}

	importShfGroupsFromFpt(): number {
		const imported = this.getFptGroupsForShfImport();
		if (!imported || imported.groups.length === 0) {
			appStatus.warn('No saved FPT zone groups found in this project.');
			return 0;
		}
		const now = Date.now().toString(36);
		this.shfParams.zoneGroups = imported.groups.map((g, idx) => ({
			id: `shf_fpt_${now}_${idx}`,
			name: g.name,
			zones: g.zones,
			fault_block: g.fault_block ?? null,
			pressure_system: g.pressure_system ?? null
		}));
		const nextFl = { ...(this.shfParams.fluidSystemByZone ?? {}) };
		for (const g of imported.groups) {
			if (g.fluidSystem) {
				nextFl[g.name] = g.fluidSystem;
				for (const z of g.zones) {
					if (g.fault_block) {
						nextFl[`${g.fault_block}::${z}`] = g.fluidSystem;
					} else {
						nextFl[z] = g.fluidSystem;
					}
				}
			}
		}
		this.shfParams.fluidSystemByZone = nextFl;
		this.shfOptParams.solvePerZone = true;
		this.shfParams.activeSystem = 'ALL';
		appStatus.success(
			`Imported ${imported.groups.length} hydraulic system(s) from ${imported.sourceLabel}.`
		);
		void this.persistProjectParams([], ['shf']);
		return imported.groups.length;
	}

	importShfGroupsFromTops(mode: 'block_system' | 'system' | 'block' = 'block_system'): number {
		const derived = deriveCompartmentGroupsFromTops(this.wells, {
			mode,
			selectedBlocks: workbench.selectedBlocks,
			selectedPressureSystems: workbench.selectedPressureSystems
		});
		if (derived.length === 0) {
			appStatus.warn('No formation tops with Fault Block or Pressure System tags found.');
			return 0;
		}
		const now = Date.now().toString(36);
		this.shfParams.zoneGroups = derived.map((g, idx) => ({
			id: `shf_tops_${now}_${idx}`,
			name: g.name,
			zones: g.zones,
			fault_block: g.fault_block,
			pressure_system: g.pressure_system
		}));
		this.shfOptParams.solvePerZone = true;
		this.shfParams.activeSystem = 'ALL';
		appStatus.success(
			`Populated ${derived.length} hydraulic system(s) from Formation Tops.`
		);
		void this.persistProjectParams([], ['shf']);
		return derived.length;
	}

	/** Keep cached project summary in sync immediately after editing a well's formation tops. */
	syncWellTopsInSummary(
		wellName: string,
		tops: ReadonlyArray<{
			name: string;
			depth: number;
			fault_block?: string | null;
			pressure_system?: string | null;
		}>
	) {
		if (!this.summary?.wells || !wellName) return;
		const nextWells = this.summary.wells.map((w) => {
			if (w.name !== wellName) return w;
			const nextTops = tops.map((t) => ({
				name: t.name,
				depth: t.depth,
				fault_block: t.fault_block ?? null,
				pressure_system: t.pressure_system ?? null
			}));
			const nextZones = Array.from(new Set(nextTops.map((t) => t.name).filter(Boolean)));
			return {
				...w,
				formation_tops: nextTops,
				formation_tops_count: nextTops.length,
				formation_top_count: nextTops.length,
				zones: nextZones.length > 0 ? nextZones : w.zones
			};
		});
		const allZ = new Set<string>(this.summary.all_zones ?? []);
		for (const t of tops) {
			if (t.name) allZ.add(t.name);
		}
		this.summary = {
			...this.summary,
			wells: nextWells,
			all_zones: Array.from(allZ)
		};
	}

	/** Filter wells to those having at least one top matching active Block/Pressure System filters. */
	wellsMatchingBlockSystemFilter(
		wellNames?: ReadonlyArray<string> | null
	): string[] {
		const hasBlock = workbench.selectedBlocks.length > 0;
		const hasSys = workbench.selectedPressureSystems.length > 0;
		const baseWells =
			wellNames && wellNames.length > 0
				? this.wells.filter((w) => wellNames.includes(w.name))
				: this.wells;
		if (!hasBlock && !hasSys) return baseWells.map((w) => w.name);
		return baseWells
			.filter((w) =>
				(w.formation_tops ?? []).some((t) =>
					topMatchesBlockSystemFilter(
						t,
						workbench.selectedBlocks,
						workbench.selectedPressureSystems
					)
				)
			)
			.map((w) => w.name);
	}

	setPlugRtOverride(plugId: string, rt: number | 'auto') {
		const id = this.normalizeScalPlugId(plugId);
		if (!id) return;
		const next = { ...(this.swirrConfig.plugRtOverrides || {}) };
		if (rt === 'auto' || !Number.isFinite(rt) || rt < 1) {
			delete next[id];
		} else {
			next[id] = Math.round(rt);
		}
		this.swirrConfig.plugRtOverrides = next;
		this.swirrManualRuleOverride = false;
		this.shfManualFitOverride = false;
		this.recomputeSwirrClientSide(true);
		void this.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	/**
	 * Toggle a test method in the SCAL group filter. An empty list means "all". Clicking a
	 * chip while the filter is empty isolates that method; removing the last one resets to all.
	 */
	toggleScalMethod(key: ScalMethod) {
		const cur = this.swirrConfig.methods ?? [];
		const next = cur.length === 0 ? [key] : cur.includes(key) ? cur.filter((k) => k !== key) : [...cur, key];
		this.setScalGroupFilter({ methods: next });
	}

	toggleScalCycle(key: ScalCycle) {
		const cur = this.swirrConfig.cycles ?? [];
		const next = cur.length === 0 ? [key] : cur.includes(key) ? cur.filter((k) => k !== key) : [...cur, key];
		this.setScalGroupFilter({ cycles: next });
	}

	/**
	 * Apply a method/cycle group filter. All plugs are already loaded, so this only re-runs the
	 * client-side extraction and fits: instant, and the full dataset is kept.
	 */
	setScalGroupFilter(f: { methods?: ScalMethod[]; cycles?: ScalCycle[] }) {
		if (f.methods) this.swirrConfig.methods = [...new Set(f.methods)];
		if (f.cycles) this.swirrConfig.cycles = [...new Set(f.cycles)];
		this.focusedScalPlugId = null;
		this.selectedScalPointIds = [];
		this.swirrManualRuleOverride = false;
		this.shfManualFitOverride = false;
		if (this.swirrResult?.plugs?.length) {
			this.recomputeSwirrClientSide(true);
		} else {
			void this.ensureSwirrDataLoaded(true);
		}
		void this.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	setPlugFluidOverride(plugId: string, system: ScalFluidSystem | 'auto') {
		const id = this.normalizeScalPlugId(plugId);
		if (!id) return;
		const next = { ...(this.swirrConfig.plugFluidOverrides || {}) };
		if (system === 'auto') {
			delete next[id];
		} else {
			next[id] = system;
		}
		this.swirrConfig.plugFluidOverrides = next;
		this.swirrManualRuleOverride = false;
		this.shfManualFitOverride = false;
		this.recomputeSwirrClientSide(true);
		void this.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	assignSelectedScalToRt(targetRt: number, mode: 'plug' | 'point' = 'plug') {
		const rtInt = Math.max(1, Math.round(targetRt));
		if (!Number.isFinite(rtInt) || this.selectedScalPointIds.length === 0) return;
		if (mode === 'point') {
			const nextPts = { ...(this.swirrConfig.pointRtOverrides || {}) };
			for (const ptId of this.selectedScalPointIds) {
				const cleanId = String(ptId || '').trim();
				if (cleanId) nextPts[cleanId] = rtInt;
			}
			this.swirrConfig.pointRtOverrides = nextPts;
			this.shfManualFitOverride = false;
			this.selectedScalPointIds = [];
			this.recomputeScalFitsFromPlugs(true);
			void this.persistProjectParams([], ['swirr-corr', 'shf']);
			return;
		}
		const nextPlugs = { ...(this.swirrConfig.plugRtOverrides || {}) };
		for (const ptId of this.selectedScalPointIds) {
			const parts = String(ptId || '').split('::');
			if (parts.length >= 2) {
				const pid = `${parts[0]}::${parts[1]}`;
				nextPlugs[pid] = rtInt;
			}
		}
		this.swirrConfig.plugRtOverrides = nextPlugs;
		this.swirrManualRuleOverride = false;
		this.shfManualFitOverride = false;
		this.selectedScalPointIds = [];
		this.recomputeSwirrClientSide(true);
		void this.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	clearPointRtOverride(pointId?: string) {
		if (!pointId) {
			this.swirrConfig.pointRtOverrides = {};
		} else {
			const next = { ...(this.swirrConfig.pointRtOverrides || {}) };
			delete next[pointId];
			this.swirrConfig.pointRtOverrides = next;
		}
		this.shfManualFitOverride = false;
		this.recomputeScalFitsFromPlugs(true);
		void this.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	clearAllRtOverrides() {
		this.swirrConfig.plugRtOverrides = {};
		this.swirrConfig.pointRtOverrides = {};
		this.swirrManualRuleOverride = false;
		this.shfManualFitOverride = false;
		this.recomputeSwirrClientSide(true);
		void this.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	toggleSwirrPlugExclusion(plugId: string) {
		const id = this.normalizeScalPlugId(plugId);
		if (!id) return;
		const cur = new Set(
			(this.swirrConfig.excludedPlugIds || []).map((x) => this.normalizeScalPlugId(x))
		);
		if (cur.has(id)) {
			cur.delete(id);
		} else {
			cur.add(id);
		}
		this.swirrConfig.excludedPlugIds = Array.from(cur);
		this.recomputeSwirrClientSide(true);
	}

	toggleScalPointExclusion(pointId: string) {
		const id = String(pointId || '').trim();
		if (!id) return;
		const cur = new Set(this.swirrConfig.excludedScalPointIds || []);
		if (cur.has(id)) {
			cur.delete(id);
		} else {
			cur.add(id);
		}
		this.swirrConfig.excludedScalPointIds = Array.from(cur);
		this.recomputeScalFitsFromPlugs(true);
	}

	setSelectedScalPoints(pointIds: string[]) {
		const unique = Array.from(
			new Set((pointIds || []).map((id) => String(id).trim()).filter(Boolean))
		);
		this.selectedScalPointIds = unique;
	}

	excludeSelectedScalPoints() {
		if (this.selectedScalPointIds.length === 0) return;
		const cur = new Set(this.swirrConfig.excludedScalPointIds || []);
		for (const id of this.selectedScalPointIds) {
			cur.add(id);
		}
		this.swirrConfig.excludedScalPointIds = Array.from(cur);
		this.selectedScalPointIds = [];
		this.recomputeScalFitsFromPlugs(true);
	}

	includeSelectedScalPoints() {
		if (this.selectedScalPointIds.length === 0) return;
		const cur = new Set(this.swirrConfig.excludedScalPointIds || []);
		for (const id of this.selectedScalPointIds) {
			cur.delete(id);
		}
		this.swirrConfig.excludedScalPointIds = Array.from(cur);
		this.selectedScalPointIds = [];
		this.recomputeScalFitsFromPlugs(true);
	}

	excludeSelectedScalPlugs() {
		if (this.selectedScalPointIds.length === 0) return;
		const curPlugs = new Set(
			(this.swirrConfig.excludedPlugIds || []).map((x) => this.normalizeScalPlugId(x))
		);
		for (const ptId of this.selectedScalPointIds) {
			const parts = ptId.split('::');
			if (parts.length >= 3) {
				curPlugs.add(`${parts[0]}::${parts[1]}`);
			} else if (parts.length === 2) {
				curPlugs.add(this.normalizeScalPlugId(parts[0]));
			}
		}
		this.swirrConfig.excludedPlugIds = Array.from(curPlugs);
		this.selectedScalPointIds = [];
		this.recomputeSwirrClientSide(true);
	}

	includeSelectedScalPlugs() {
		if (this.selectedScalPointIds.length === 0) return;
		const curPlugs = new Set(
			(this.swirrConfig.excludedPlugIds || []).map((x) => this.normalizeScalPlugId(x))
		);
		for (const ptId of this.selectedScalPointIds) {
			const parts = ptId.split('::');
			if (parts.length >= 3) {
				curPlugs.delete(`${parts[0]}::${parts[1]}`);
			} else if (parts.length === 2) {
				curPlugs.delete(this.normalizeScalPlugId(parts[0]));
			}
		}
		this.swirrConfig.excludedPlugIds = Array.from(curPlugs);
		this.selectedScalPointIds = [];
		this.recomputeSwirrClientSide(true);
	}

	clearExcludedScalPoints() {
		if ((this.swirrConfig.excludedScalPointIds || []).length === 0) return;
		this.swirrConfig.excludedScalPointIds = [];
		this.selectedScalPointIds = [];
		this.recomputeScalFitsFromPlugs(true);
	}

	/**
	 * Automatically detects and excludes corrupted or outlier SCAL data points:
	 * - 'asymptotes': Boundary saturation pile-ups (Swn <= 0.03 or Swn >= 0.95)
	 * - 'outliers': Non-monotonic capillary drainage reversals (Pc increases while Sw increases)
	 *               and high log-J residual outliers (> 2.2 MAD or > 0.65 log units from RT curve)
	 * - 'all': Both asymptotes and corrupted/outlier points
	 */
	autoFilterCorruptedScalPoints(mode: 'all' | 'outliers' | 'asymptotes' = 'all'): number {
		const scalRes =
			this.scalFitResult ??
			((this.shfResult?.calibration_source ?? 'scal') === 'scal' ? this.shfResult : null);
		const scal = scalRes?.scal_data;
		if (!scal || !Array.isArray(scal.j) || scal.j.length === 0) return 0;

		const ptIds = scal.point_ids || [];
		const plugIds = scal.plug_ids || [];
		const pcArr = scal.pc || [];
		const swArr = scal.sw || [];
		const swnArr = scal.swn || [];
		const jArr = scal.j || [];
		const rfArr = scal.rock_flags || [];
		const fits = scalRes?.fits || {};
		const jSatMode = this.shfParams.jSatMode ?? 'swn';

		const flagged = new Set<string>(this.swirrConfig.excludedScalPointIds || []);
		const beforeCount = flagged.size;

		// 1. Check non-monotonic capillary pressure steps within each plug (Pc increases -> Sw should decrease)
		if (mode === 'all' || mode === 'outliers') {
			const byPlug = new Map<string, number[]>();
			for (let i = 0; i < jArr.length; i++) {
				const pid = plugIds[i] || `${scal.well_names?.[i] ?? 'W'}::${scal.samples?.[i] ?? 'S'}`;
				if (!byPlug.has(pid)) byPlug.set(pid, []);
				byPlug.get(pid)!.push(i);
			}
			for (const [, indices] of byPlug.entries()) {
				const sorted = [...indices].sort((a, b) => (pcArr[a] ?? 0) - (pcArr[b] ?? 0));
				let minSwSoFar = Infinity;
				for (const idx of sorted) {
					const sw = swArr[idx];
					const ptId = ptIds[idx];
					if (!ptId || !Number.isFinite(sw)) continue;
					if (sw > minSwSoFar + 0.015) {
						// Corrupted drainage reversal: higher Pc has higher Sw than a lower Pc step
						flagged.add(ptId);
					} else if (sw < minSwSoFar) {
						minSwSoFar = sw;
					}
				}
			}
		}

		// 2. Compute per-RT log-J residuals and MAD scale
		const residByRf = new Map<number, Array<{ idx: number; absRes: number }>>();
		for (let i = 0; i < jArr.length; i++) {
			const ptId = ptIds[i];
			if (!ptId) continue;
			const swn = swnArr[i];
			const sw = swArr[i];
			const j = jArr[i];
			const rf = rfArr[i] ?? 1;

			// Boundary asymptote check
			if (mode === 'all' || mode === 'asymptotes') {
				if (swn <= 0.035 || swn >= 0.94 || sw >= 0.985) {
					flagged.add(ptId);
				}
			}

			if (mode === 'all' || mode === 'outliers') {
				const fit = fits[String(rf)];
				// Sw-domain fits are evaluated on Swn implied by their fitted Swr
				const swrFit = jSatMode === 'sw' ? Number(fit?.swr ?? 0) : 0;
				const satVal =
					jSatMode === 'sw'
						? (sw - swrFit) / Math.max(1 - swrFit, 1e-6)
						: swn;
				if (fit && fit.a > 0 && satVal > 0.005 && j > 0) {
					const predLogJ = Math.log(fit.a) - fit.b * Math.log(satVal);
					const actualLogJ = Math.log(j);
					const absRes = Math.abs(actualLogJ - predLogJ);
					if (!residByRf.has(rf)) residByRf.set(rf, []);
					residByRf.get(rf)!.push({ idx: i, absRes });
				}
			}
		}

		if (mode === 'all' || mode === 'outliers') {
			for (const [, list] of residByRf.entries()) {
				if (list.length < 3) continue;
				const sortedRes = list.map((it) => it.absRes).sort((a, b) => a - b);
				const med = sortedRes[Math.floor(sortedRes.length / 2)] || 0.1;
				const sigmaMad = Math.max(0.16, 1.4826 * med);
				const threshold = Math.min(0.62, Math.max(0.32, 2.2 * sigmaMad));
				for (const item of list) {
					if (item.absRes > threshold) {
						const ptId = ptIds[item.idx];
						if (ptId) flagged.add(ptId);
					}
				}
			}
		}

		this.swirrConfig.excludedScalPointIds = Array.from(flagged);
		this.recomputeScalFitsFromPlugs(true);
		return flagged.size - beforeCount;
	}

	setShfSwirrSource(source: 'lab_min' | 'poro_perm') {
		this.shfParams.swirrSource = source;
		if (this.swirrResult?.plugs?.length) {
			this.recomputeScalFitsFromPlugs(true);
			return;
		}
		const sr = this.shfResult;
		if (!sr || !sr.scal_data || !Array.isArray(sr.scal_data.sw)) return;
		const swArr = sr.scal_data.sw;
		const phitArr = sr.scal_data.phit || [];
		const permArr = sr.scal_data.perm || [];
		const rfArr = sr.scal_data.rock_flags || [];
		const samplesArr = sr.scal_data.samples || [];
		const wellsArr = sr.scal_data.well_names || [];

		// Group by plug to compute lab_min per plug or poro_perm per point
		const plugMinSw = new Map<string, number>();
		for (let i = 0; i < swArr.length; i++) {
			const pk = `${wellsArr[i] ?? 'W'}::${samplesArr[i] ?? i}`;
			const sv = swArr[i];
			if (typeof sv === 'number' && Number.isFinite(sv)) {
				const prev = plugMinSw.get(pk);
				if (prev === undefined || sv < prev) plugMinSw.set(pk, sv);
			}
		}

		const nextSwn: number[] = [];
		const nextSwirrCalc: number[] = [];
		for (let i = 0; i < swArr.length; i++) {
			const sw = swArr[i];
			const phi = phitArr[i] ?? 0.18;
			const k = permArr[i] ?? 50.0;
			const rf = rfArr[i] ?? 1;
			if (source === 'poro_perm') {
				const swirrCalc = Math.min(0.85, Math.max(0.01, this.evalSwirrValue(phi, k, rf)));
				const swn = Math.min(0.99, Math.max(0.005, (sw - swirrCalc) / Math.max(0.05, 1.0 - swirrCalc)));
				nextSwn.push(Number(swn.toFixed(4)));
				nextSwirrCalc.push(Number(swirrCalc.toFixed(4)));
			} else {
				const pk = `${wellsArr[i] ?? 'W'}::${samplesArr[i] ?? i}`;
				const swMinPlug = plugMinSw.get(pk) ?? 0.1;
				const effSwirr = Math.min(0.85, Math.max(0.01, swMinPlug * 0.96));
				const swn = Math.min(0.99, Math.max(0.005, (sw - effSwirr) / Math.max(1.0 - effSwirr, 0.05)));
				nextSwn.push(Number(swn.toFixed(4)));
				nextSwirrCalc.push(Number(effSwirr.toFixed(4)));
			}
		}

		this.shfResult = {
			...sr,
			fits_swn: undefined,
			scal_data: {
				...sr.scal_data,
				swn: nextSwn,
				swirr_calc: nextSwirrCalc
			}
		};
		// Force refit of Swn J-curves
		const curMode = this.shfParams.jSatMode;
		this.shfResult.j_sat_mode = undefined;
		this.setShfJSatMode(curMode);
	}

	private async saveSingleMultiWellModule(
		pid: string,
		moduleKey: MultiWellSaveModule
	): Promise<{ curveLabel: string; savedWells: number } | null> {

		let wellNames: string[] = [];
		let depths: (number | null)[] = [];
		let curves: Record<string, (number | null)[]> = {};
		let curveLabel = '';

		if (moduleKey === 'rock-typing' && this.rockTypingResult) {
			const rt = this.rockTypingResult;
			const m = rt.method ?? this.drtMethod;
			if (rt.log_well_names?.length && rt.log_depths?.length) {
				wellNames = [...rt.log_well_names];
				depths = [...rt.log_depths];
				const rfOut = (rt.log_rock_flags ?? []).map((v) =>
					v !== null && v !== undefined && Number.isFinite(v) ? v : null
				);
				const rfCutOut = (rt.log_rock_flags_cutoff ?? []).map((v) =>
					v !== null && v !== undefined && Number.isFinite(v) ? v : null
				);
				const rfMlOut = (rt.log_rock_flags_ml ?? []).map((v) =>
					v !== null && v !== undefined && Number.isFinite(v) ? v : null
				);
				const vdlOut = (rt.log_vdl ?? []).map((v) =>
					v !== null && v !== undefined && Number.isFinite(v) ? v : null
				);

				// Map core-depth indicator curves (FZI, R35, RFN, CORE_FACIES_CODE) onto the full-log depth array
				const keyOf = (wn: string, d: number | null) =>
					`${wn}__${d !== null ? Math.round(d * 10000) : 'nan'}`;
				const coreMap = new Map<
					string,
					{
						fzi: number | null;
						r35: number | null;
						rfn: number | null;
						faciesCode: number | null;
					}
				>();
				for (let i = 0; i < rt.well_names.length; i++) {
					const wn = rt.well_names[i];
					const d = rt.depths[i];
					const fziV = rt.fzi?.[i];
					const r35V = rt.r35?.[i];
					const rfnV = rt.rfn?.[i];
					const fcV = rt.facies_codes?.[i];
					coreMap.set(keyOf(wn, d), {
						fzi: fziV !== null && fziV !== undefined && Number.isFinite(fziV) ? fziV : null,
						r35: r35V !== null && r35V !== undefined && Number.isFinite(r35V) ? r35V : null,
						rfn: rfnV !== null && rfnV !== undefined && Number.isFinite(rfnV) ? rfnV : null,
						faciesCode:
							fcV !== null && fcV !== undefined && Number.isFinite(fcV) ? fcV : null
					});
				}
				const fziOut = wellNames.map((wn, idx) => coreMap.get(keyOf(wn, depths[idx]))?.fzi ?? null);
				const r35Out = wellNames.map((wn, idx) => coreMap.get(keyOf(wn, depths[idx]))?.r35 ?? null);
				const rfnOut = wellNames.map((wn, idx) => coreMap.get(keyOf(wn, depths[idx]))?.rfn ?? null);
				const fcOut = wellNames.map(
					(wn, idx) => coreMap.get(keyOf(wn, depths[idx]))?.faciesCode ?? null
				);

				curves = {
					ROCK_FLAG: rfOut
				};
				if (rfCutOut.some((v) => v !== null)) curves['ROCK_FLAG_CUTOFF'] = rfCutOut;
				if (rfMlOut.some((v) => v !== null)) curves['ROCK_FLAG_ML'] = rfMlOut;
				if (vdlOut.some((v) => v !== null)) curves['VDL'] = vdlOut;
				if (fziOut.some((v) => v !== null)) curves['FZI'] = fziOut;
				if (r35Out.some((v) => v !== null)) curves['R35'] = r35Out;
				if (rfnOut.some((v) => v !== null)) curves['RFN'] = rfnOut;
				if (this.saveCoreFaciesCode && fcOut.some((v) => v !== null)) {
					curves['CORE_FACIES_CODE'] = fcOut;
				}
			} else {
				wellNames = rt.well_names;
				depths = rt.depths;
				curves = {
					ROCK_FLAG: rt.rock_flags.map((v) =>
						v !== null && v !== undefined && Number.isFinite(v) ? v : null
					)
				};
				if (rt.rock_flags_binned?.length === depths.length) {
					curves['ROCK_FLAG_CUTOFF'] = rt.rock_flags_binned.map((v) =>
						v !== null && v !== undefined && Number.isFinite(v) ? v : null
					);
				}
				if (rt.fzi?.length === depths.length) {
					curves['FZI'] = rt.fzi.map((v) =>
						v !== null && v !== undefined && Number.isFinite(v) ? v : null
					);
				}
				if (rt.r35?.length === depths.length) {
					curves['R35'] = rt.r35.map((v) =>
						v !== null && v !== undefined && Number.isFinite(v) ? v : null
					);
				}
				if (rt.rfn?.length === depths.length) {
					curves['RFN'] = rt.rfn.map((v) =>
						v !== null && v !== undefined && Number.isFinite(v) ? v : null
					);
				}
				if (rt.rock_flags_ml?.length === depths.length) {
					curves['ROCK_FLAG_ML'] = rt.rock_flags_ml.map((v) =>
						v !== null && v !== undefined && Number.isFinite(v) ? v : null
					);
				}
				if (
					this.saveCoreFaciesCode &&
					rt.facies_codes?.length === depths.length &&
					rt.facies_codes.some((v) => v !== null && v !== undefined && Number.isFinite(v))
				) {
					curves['CORE_FACIES_CODE'] = rt.facies_codes.map((v) =>
						v !== null && v !== undefined && Number.isFinite(v) ? v : null
					);
				}
				if (rt.vdl?.length === depths.length) {
					curves['VDL'] = rt.vdl.map((v) =>
						v !== null && v !== undefined && Number.isFinite(v) ? v : null
					);
				}
			}
			const indName =
				m === 'winland'
					? 'R35'
					: m === 'lucia'
						? 'RFN'
						: m === 'vshale'
							? (rt.vsh_label ?? 'VSHALE')
							: 'FZI';
			curveLabel = m === 'vshale' ? 'ROCK_FLAG' : `ROCK_FLAG & ${indName}`;
		} else if (moduleKey === 'perm-transform' && this.permTransformResult) {
			wellNames = this.permTransformResult.well_names;
			depths = this.permTransformResult.depths;
			const sanitizeArr = (arr?: (number | null)[] | null) =>
				(arr || []).map((v) =>
					v !== null && v !== undefined && Number.isFinite(v) ? v : null
				);
			curves = {
				PERM_TRANS: sanitizeArr(this.permTransformResult.perm_pred)
			};
			if (
				this.permTransformResult.equation_type === 'cloud_transform' &&
				Array.isArray(this.permTransformResult.perm_p50) &&
				this.permTransformResult.perm_p50.length === depths.length
			) {
				curves.PERM_CLOUD_P10 = sanitizeArr(this.permTransformResult.perm_p10);
				curves.PERM_CLOUD_P50 = sanitizeArr(this.permTransformResult.perm_p50);
				curves.PERM_CLOUD_P90 = sanitizeArr(this.permTransformResult.perm_p90);
				curveLabel = 'PERM_TRANS & PERM_CLOUD_P10/P50/P90';
			} else {
				curveLabel = 'PERM_TRANS';
			}
		} else if (moduleKey === 'swirr-corr' && this.swirrApplyResult) {
			wellNames = this.swirrApplyResult.data.well_names;
			depths = this.swirrApplyResult.data.depths;
			curves = {
				SWIRR: (this.swirrApplyResult.data.swirr || []).map((v) =>
					v !== null && v !== undefined && Number.isFinite(v) ? v : null
				)
			};
			curveLabel = 'SWIRR';
		} else if (moduleKey === 'shf' && this.shfResult) {
			wellNames = this.shfResult.well_names;
			depths = this.shfResult.depths;
			const shfVals = (this.shfResult.shf || []).map((v) =>
				v !== null && v !== undefined && Number.isFinite(v) ? v : null
			);
			if (this.shfResult.calibration_source === 'choo') {
				curves = this.shfParams.chooSaveAsShf
					? { SW_CHOO: shfVals, SHF: shfVals }
					: { SW_CHOO: shfVals };
				curveLabel = this.shfParams.chooSaveAsShf ? 'SW_CHOO & SHF' : 'SW_CHOO';
			} else {
				curves = { SHF: shfVals };
				curveLabel = 'SHF';
			}
		} else {
			return null;
		}

		if (wellNames.length === 0 || depths.length === 0) return null;

		this.isSavingMultiWell = true;
		this.error = null;
		try {
			const res = await postJson<{ saved_wells: number }>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/save_multi_well_computed`,
				{
					module: moduleKey,
					well_names: wellNames,
					depths,
					curves
				}
			);
			this.pendingMultiWellModules = {
				...this.pendingMultiWellModules,
				[moduleKey]: false
			};
			this.invalidateWellSectionCache();
			return { curveLabel, savedWells: res.saved_wells };
		} catch (e: any) {
			this.error = e?.message || `Failed to save ${curveLabel} across wells`;
			return null;
		} finally {
			this.isSavingMultiWell = false;
		}
	}

	invalidateWellSectionCache() {
		this.#sectionWellCache.clear();
		this.#sectionMetaCache.clear();
		this.sectionHighResSlices = new Map();
		this.sectionLoadedPreset = null;
	}

	/**
	 * Broadcast a conditioning mutation across Single-Well and Multi-Well scopes:
	 * clears cached Well Section payloads, bumps reactive revision counters, and
	 * optionally refreshes project curve metadata and the active Single-Well bundle.
	 */
	notifyConditioningChanged(opts?: {
		refreshSummary?: boolean;
		reloadActiveWell?: boolean;
	}) {
		this.invalidateWellSectionCache();
		workbench.conditioningRevision += 1;
		workbench.missingMatrixRevision += 1;
		const pid = workbench.projectId;
		if (opts?.refreshSummary !== false && pid) {
			void this.refreshSummary(pid);
		}
		if (opts?.reloadActiveWell && pid && workbench.wellId) {
			void wellData.loadWellBundle(pid, workbench.wellId);
		}
	}

	sectionBucketKey(
		preset: WellSectionPreset,
		qaqcCurve: string,
		includeMdOnly: boolean = true,
		qaqcLens: WellSectionQaqcLens = workbench.sectionQaqcLens
	): string {
		const pid = workbench.projectId ?? '';
		const basis = this.poroSatBasis;
		const stackSig =
			preset === 'qaqc' && qaqcLens === 'net_stack'
				? `:${workbench.lithoParams.useImputedLogs ? '1' : '0'}${workbench.envCorrParams.useEnvCorrected ? '1' : '0'}${workbench.lithoParams.badholeRhobUseQaqc ? '1' : '0'}${workbench.lithoParams.useNormalizedLogs ? '1' : '0'}`
				: '';
		return `${pid}|${preset}|${basis}|${preset === 'qaqc' ? `${qaqcCurve.toUpperCase()}@${qaqcLens}${stackSig}` : ''}|${includeMdOnly ? 'md' : 'tvd'}`;
	}

	async loadWellSectionHighResSlice(opts: {
		preset: WellSectionPreset;
		wellNames: string[];
		perWellWindows: Record<string, [number, number]>;
		axis: 'tvd' | 'md';
		qaqcCurve?: string;
		qaqcLens?: WellSectionQaqcLens;
		includeMdOnly?: boolean;
		maxPointsPerWell?: number;
	}): Promise<void> {
		const pid = workbench.projectId;
		if (!pid || opts.wellNames.length === 0) return;

		const basis = this.poroSatBasis;
		const qaqcCurve = (opts.qaqcCurve ?? workbench.sectionQaqcCurve ?? 'GR').toUpperCase();
		const qaqcLens = opts.qaqcLens ?? workbench.sectionQaqcLens ?? 'norm';
		const includeMdOnly = opts.includeMdOnly ?? true;
		const bucketKey = this.sectionBucketKey(opts.preset, qaqcCurve, includeMdOnly, qaqcLens);
		const seq = ++this.#sectionLodReqSeq;

		this.isRefiningSectionLod = true;
		try {
			const data = await postJson<WellSectionResult>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/well_section`,
				{
					well_names: opts.wellNames,
					preset: opts.preset,
					qaqc_curve: opts.preset === 'qaqc' ? qaqcCurve : undefined,
					qaqc_lens: opts.preset === 'qaqc' ? qaqcLens : undefined,
					use_imputed_logs:
						opts.preset === 'qaqc' && qaqcLens === 'net_stack'
							? Boolean(workbench.lithoParams.useImputedLogs)
							: false,
					use_env_corrected:
						opts.preset === 'qaqc' && qaqcLens === 'net_stack'
							? Boolean(workbench.envCorrParams.useEnvCorrected)
							: false,
					use_bh_recon:
						opts.preset === 'qaqc' && qaqcLens === 'net_stack'
							? Boolean(workbench.lithoParams.badholeRhobUseQaqc)
							: false,
					use_normalized_logs:
						opts.preset === 'qaqc' && qaqcLens === 'net_stack'
							? Boolean(workbench.lithoParams.useNormalizedLogs)
							: false,
					basis,
					include_md_only: includeMdOnly,
					include_markers: false,
					per_well_windows: opts.perWellWindows,
					window_axis: opts.axis,
					max_points_per_well: opts.maxPointsPerWell ?? 2000
				}
			);
			if (seq !== this.#sectionLodReqSeq) return;
			const nextSlices = new Map(this.sectionHighResSlices);
			let changed = false;
			for (const w of data?.wells ?? []) {
				const win = opts.perWellWindows[w.well_name];
				if (!win) continue;
				nextSlices.set(w.well_name, {
					bucketKey,
					axis: opts.axis,
					window: win,
					well: w
				});
				changed = true;
			}
			if (changed) {
				this.sectionHighResSlices = nextSlices;
			}
		} catch (e: any) {
			console.warn('High-res section slice warning:', e);
		} finally {
			if (seq === this.#sectionLodReqSeq) {
				this.isRefiningSectionLod = false;
			}
		}
	}

	setSectionDisplayWells(wellNames: string[], persist: boolean = true) {
		const validSet = new Set(this.wells.map((w) => w.name));
		const next = Array.from(new Set(wellNames.filter((n) => validSet.has(n))));
		this.sectionDisplayWells = next;
		if (persist && workbench.projectId) {
			this.sectionHasUserSelection = true;
			saveSectionWells(workbench.projectId, next);
		}
	}

	toggleSectionDisplayWell(wellName: string) {
		const exists = this.sectionDisplayWells.includes(wellName);
		const next = exists
			? this.sectionDisplayWells.filter((n) => n !== wellName)
			: [...this.sectionDisplayWells, wellName];
		this.setSectionDisplayWells(next, true);
	}

	resetSectionDisplayWellsToDefault() {
		const defaults = resolveInitialSectionWells(this.wells, null, DEFAULT_SECTION_WELL_CAP);
		this.sectionDisplayWells = defaults;
		this.sectionHasUserSelection = false;
		if (workbench.projectId) {
			saveSectionWells(workbench.projectId, defaults);
		}
	}

	showAllSectionWells() {
		this.setSectionDisplayWells(
			this.wells.map((w) => w.name),
			true
		);
	}

	async loadWellSection(opts?: {
		preset?: WellSectionPreset;
		wellNames?: string[];
		qaqcCurve?: string;
		qaqcLens?: WellSectionQaqcLens;
		force?: boolean;
		includeMdOnly?: boolean;
		maxPointsPerWell?: number;
	}): Promise<WellSectionResult | null> {
		const pid = workbench.projectId;
		if (!pid) return null;

		const preset: WellSectionPreset = opts?.preset ?? workbench.effectiveSectionPreset;
		const basis = this.poroSatBasis;
		const qaqcCurve = (opts?.qaqcCurve ?? workbench.sectionQaqcCurve ?? 'GR').toUpperCase();
		const qaqcLens: WellSectionQaqcLens = opts?.qaqcLens ?? workbench.sectionQaqcLens ?? 'norm';
		const includeMdOnly = opts?.includeMdOnly ?? true;
		const maxPts = opts?.maxPointsPerWell ?? 1200;

		const targetWells =
			opts?.wellNames && opts.wellNames.length > 0
				? opts.wellNames
				: this.sectionDisplayWells.length > 0
					? this.sectionDisplayWells
					: resolveInitialSectionWells(this.wells, null, DEFAULT_SECTION_WELL_CAP);

		if (targetWells.length === 0) {
			return null;
		}

		const cacheBucketKey = this.sectionBucketKey(preset, qaqcCurve, includeMdOnly, qaqcLens);
		if (opts?.force) {
			this.#sectionWellCache.delete(cacheBucketKey);
			this.#sectionMetaCache.delete(cacheBucketKey);
		}

		let wellMap = this.#sectionWellCache.get(cacheBucketKey);
		if (!wellMap) {
			wellMap = new Map<string, WellSectionWellData>();
			this.#sectionWellCache.set(cacheBucketKey, wellMap);
		}

		const missingWells = opts?.force
			? [...targetWells]
			: targetWells.filter((wn) => !wellMap!.has(wn));

		const reqSeq = ++this.#sectionReqSeq;

		if (missingWells.length > 0) {
			this.isLoadingStickPlot = true;
			try {
				const data = await postJson<WellSectionResult>(
					`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/well_section`,
					{
						well_names: missingWells,
						preset,
						qaqc_curve: preset === 'qaqc' ? qaqcCurve : undefined,
						qaqc_lens: preset === 'qaqc' ? qaqcLens : undefined,
						use_imputed_logs:
							preset === 'qaqc' && qaqcLens === 'net_stack'
								? Boolean(workbench.lithoParams.useImputedLogs)
								: false,
						use_env_corrected:
							preset === 'qaqc' && qaqcLens === 'net_stack'
								? Boolean(workbench.envCorrParams.useEnvCorrected)
								: false,
						use_bh_recon:
							preset === 'qaqc' && qaqcLens === 'net_stack'
								? Boolean(workbench.lithoParams.badholeRhobUseQaqc)
								: false,
						use_normalized_logs:
							preset === 'qaqc' && qaqcLens === 'net_stack'
								? Boolean(workbench.lithoParams.useNormalizedLogs)
								: false,
						basis,
						include_md_only: includeMdOnly,
						include_markers: true,
						max_points_per_well: maxPts
					}
				);
				if (reqSeq !== this.#sectionReqSeq) {
					return this.stickPlotResult;
				}
				for (const w of data?.wells ?? []) {
					wellMap.set(w.well_name, w);
				}
				const prevMeta = this.#sectionMetaCache.get(cacheBucketKey);
				const mergedZones = Array.from(
					new Set([...(prevMeta?.available_zones ?? []), ...(data?.available_zones ?? [])])
				).sort();
				const mergedSkipped = Array.from(
					new Set([
						...(prevMeta?.skipped_no_tvd_wells ?? []),
						...(data?.skipped_no_tvd_wells ?? [])
					])
				);
				this.#sectionMetaCache.set(cacheBucketKey, {
					project_id: Number(data?.project_id ?? pid),
					preset: data?.preset ?? preset,
					basis: data?.basis ?? basis,
					phi_curve: data?.phi_curve,
					sw_curve: data?.sw_curve,
					min_md: data?.min_md,
					max_md: data?.max_md,
					min_tvd: data?.min_tvd ?? 0,
					max_tvd: data?.max_tvd ?? 1000,
					available_zones: mergedZones,
					skipped_no_tvd_wells: mergedSkipped
				});
			} catch (e: any) {
				console.warn('Well section load warning:', e);
				return this.stickPlotResult;
			} finally {
				if (reqSeq === this.#sectionReqSeq) {
					this.isLoadingStickPlot = false;
				}
			}
		}

		const assembledWells = targetWells
			.map((wn) => wellMap!.get(wn))
			.filter((w): w is WellSectionWellData => Boolean(w));

		let minTvd = Infinity;
		let maxTvd = -Infinity;
		let minMd = Infinity;
		let maxMd = -Infinity;
		const zoneSet = new Set<string>(this.#sectionMetaCache.get(cacheBucketKey)?.available_zones ?? []);
		const skippedNoTvd: string[] = [];

		for (const w of assembledWells) {
			if (w.min_tvd !== null && Number.isFinite(w.min_tvd)) minTvd = Math.min(minTvd, w.min_tvd);
			if (w.max_tvd !== null && Number.isFinite(w.max_tvd)) maxTvd = Math.max(maxTvd, w.max_tvd);
			if (typeof w.min_md === 'number' && Number.isFinite(w.min_md)) minMd = Math.min(minMd, w.min_md);
			if (typeof w.max_md === 'number' && Number.isFinite(w.max_md)) maxMd = Math.max(maxMd, w.max_md);
			if (w.has_tvd === false) skippedNoTvd.push(w.well_name);
			for (const t of w.tops ?? []) {
				if (t.name) zoneSet.add(t.name);
			}
		}

		const meta = this.#sectionMetaCache.get(cacheBucketKey);
		const result: WellSectionResult = {
			project_id: Number(meta?.project_id ?? pid),
			preset,
			basis,
			phi_curve: meta?.phi_curve ?? satBasisCurves(basis).phi,
			sw_curve: meta?.sw_curve ?? satBasisCurves(basis).sw,
			min_md: Number.isFinite(minMd) ? minMd : (meta?.min_md ?? 0),
			max_md: Number.isFinite(maxMd) ? maxMd : (meta?.max_md ?? 1000),
			min_tvd: Number.isFinite(minTvd) ? minTvd : (meta?.min_tvd ?? 0),
			max_tvd: Number.isFinite(maxTvd) ? maxTvd : (meta?.max_tvd ?? 1000),
			available_zones: Array.from(zoneSet).sort(),
			skipped_no_tvd_wells: skippedNoTvd,
			wells: assembledWells
		};

		this.stickPlotResult = result;
		this.sectionLoadedPreset = preset;
		if (workbench.stickPlotCustomOrder.length === 0 && assembledWells.length > 0) {
			workbench.stickPlotCustomOrder = assembledWells.map((w) => w.well_name);
		}
		return result;
	}

	async loadStickPlot(force: boolean = false) {
		return this.loadWellSection({ force });
	}

	upsertProject(item: ProjectListItem): ProjectListItem[] {
		const pid = Number(item.project_id);
		if (!Number.isFinite(pid) || pid <= 0) return this.projects;
		const normalizedName = (item.name || '').trim() || `Project ${pid}`;
		const existingIdx = this.projects.findIndex((p) => Number(p.project_id) === pid);
		const nextList = [...this.projects];
		if (existingIdx >= 0) {
			nextList[existingIdx] = {
				...nextList[existingIdx],
				...item,
				project_id: pid,
				name: normalizedName
			};
		} else {
			nextList.push({
				...item,
				project_id: pid,
				name: normalizedName
			});
		}
		this.projects = nextList.sort((a, b) =>
			(a.name || '').localeCompare(b.name || '', undefined, { numeric: true, sensitivity: 'base' })
		);
		return this.projects;
	}

	async loadProjects(): Promise<ProjectListItem[]> {
		try {
			const { data, error } = await api.GET('/quick_pp/database/projects', {
				cache: 'no-store'
			});
			if (error || !Array.isArray(data)) {
				if (error) {
					this.error = String((error as any)?.detail ?? 'Failed to load projects');
				}
				if (
					this.summary?.project_id != null &&
					workbench.projectId != null &&
					String(this.summary.project_id) === String(workbench.projectId)
				) {
					this.upsertProject({
						project_id: Number(this.summary.project_id),
						name: this.summary.name,
						description: this.summary.description ?? undefined
					});
				}
				return this.projects;
			}
			const list = data.map((p) => ({
				...p,
				project_id: Number(p.project_id)
			}));
			this.projects = [...list].sort((a, b) =>
				(a.name || '').localeCompare(b.name || '', undefined, { numeric: true, sensitivity: 'base' })
			);
			if (
				this.summary?.project_id != null &&
				workbench.projectId != null &&
				String(this.summary.project_id) === String(workbench.projectId)
			) {
				this.upsertProject({
					project_id: Number(this.summary.project_id),
					name: this.summary.name,
					description: this.summary.description ?? undefined
				});
			}
			return this.projects;
		} catch (e: any) {
			this.error = e?.message || 'Failed to load projects';
			if (
				this.summary?.project_id != null &&
				workbench.projectId != null &&
				String(this.summary.project_id) === String(workbench.projectId)
			) {
				this.upsertProject({
					project_id: Number(this.summary.project_id),
					name: this.summary.name,
					description: this.summary.description ?? undefined
				});
			}
			return this.projects;
		}
	}

	clearProject() {
		workbench.projectId = null;
		workbench.wellId = null;
		workbench.clearFilters();
		workbench.singleWellReport = null;
		workbench.multiWellReport = null;
		workbench.stickPlotCustomOrder = [];
		this.summary = null;
		this.error = null;
		this.fluidSystems = [];
		this.fluidSystemsProjectId = null;
		this.electricalZones = [];
		this.electricalZonesProjectId = null;
		this.inventorySelectedZone = '';
		this.selectedWellNames = [];
		this.pendingMultiWellModules = {};
		this.resetProjectParamState();
		this.multiWellQaqcResult = null;
		this.multiWellCoreParityResult = null;
		this.multiWellKhParityResult = null;
		this.khParityError = null;
		workbench.mwCoreParitySelectedCell = null;
		workbench.mwKhParitySelectedTestKey = null;
		workbench.resetAllDepthFilters();
		this.stratNormReport = [];
		this.mwBadholeSummaries = [];
		this.mwConditioningChanges = [];
		this.rockTypingResult = null;
		this.permTransformResult = null;
		this.swirrResult = null;
		this.swirrResultProjectId = null;
		this.swirrLoadError = null;
		this.beginSwirrRequest(); // invalidate any in-flight /swirr/fit for the old project
		this.swirrApplyResult = null;
		this.scalFitResult = null;
		this.shfResult = null;
		this.shfOptResult = null;
		this.volumetricResult = null;
		this.stickPlotResult = null;
		this.sectionDisplayWells = [];
		this.sectionHasUserSelection = false;
		this.invalidateWellSectionCache();
		workbench.expandedSectionWell = null;
		wellData.clearWell();
	}

	async refreshSummary(projectId?: string | number | null) {
		const pid = projectId ?? workbench.projectId;
		if (!pid) return;
		try {
			const { data, error } = await api.GET('/quick_pp/workspace/projects/{project_id}/summary', {
				params: { path: { project_id: String(pid) } }
			});
			if (!error && data) {
				const sortedWells = [...(data.wells || [])].sort((a, b) =>
					(a.name || '').localeCompare(b.name || '', undefined, { numeric: true, sensitivity: 'base' })
				);
				this.summary = { ...data, wells: sortedWells };
				this.upsertProject({
					project_id: Number(data.project_id),
					name: data.name,
					description: data.description ?? undefined
				});
			}
			void this.loadFluidSystems(pid, true);
		} catch {
			// Ignore background summary refresh error
		}
	}

	async selectProject(projectId: string | number, preferredWell?: string | null) {
		if (!projectId) return;
		const pidStr = String(projectId);
		const projectChanged = workbench.projectId !== pidStr;
		workbench.projectId = pidStr;
		if (projectChanged) {
			this.fluidSystems = [];
			this.fluidSystemsProjectId = null;
			this.electricalZones = [];
			this.electricalZonesProjectId = null;
			this.latestProvenanceByModule = {};
			this.projectCalcRunHistory = [];
			this.inventorySelectedZone = '';
			this.pendingMultiWellModules = {};
			this.resetProjectParamState();
			this.multiWellQaqcResult = null;
		this.multiWellCoreParityResult = null;
		this.multiWellKhParityResult = null;
		this.khParityError = null;
		workbench.mwCoreParitySelectedCell = null;
		workbench.mwKhParitySelectedTestKey = null;
		workbench.resetAllDepthFilters();
			this.stratNormReport = [];
			this.mwBadholeSummaries = [];
			this.mwConditioningChanges = [];
			this.rockTypingResult = null;
			this.permTransformResult = null;
			this.swirrResult = null;
			this.swirrResultProjectId = null;
			this.swirrLoadError = null;
			this.beginSwirrRequest();
			this.swirrApplyResult = null;
			this.scalFitResult = null;
			this.shfResult = null;
			this.shfOptResult = null;
			this.volumetricResult = null;
			this.stickPlotResult = null;
			this.sectionDisplayWells = [];
			this.sectionHasUserSelection = false;
			this.invalidateWellSectionCache();
			workbench.expandedSectionWell = null;
		}
		this.isLoading = true;
		this.error = null;
		try {
			const { data, error } = await api.GET('/quick_pp/workspace/projects/{project_id}/summary', {
				params: { path: { project_id: pidStr } }
			});
			if (error || !data) {
				throw new Error(String((error as any)?.detail ?? 'Failed to load project summary'));
			}
			void this.loadFluidSystems(pidStr, true);
			void this.refreshCalcRunHistory(pidStr);
			const sortedAvailableWells = [...(data.wells || [])].sort((a, b) =>
				(a.name || '').localeCompare(b.name || '', undefined, { numeric: true, sensitivity: 'base' })
			);
			this.summary = { ...data, wells: sortedAvailableWells };
			const loadedBasis = normalizeSatBasis((data as any).poro_sat_basis);
			this.syncAllModulesToBasis(loadedBasis);
			this.upsertProject({
				project_id: Number(data.project_id),
				name: data.name,
				description: data.description ?? undefined,
				poro_sat_basis: loadedBasis
			});
			this.selectedWellNames = sortedAvailableWells.map((w) => w.name);
			const savedSecWells = loadSavedSectionWells(pidStr);
			const initialSecWells = resolveInitialSectionWells(
				sortedAvailableWells,
				savedSecWells,
				DEFAULT_SECTION_WELL_CAP
			);
			this.sectionDisplayWells = initialSecWells;
			this.sectionHasUserSelection = Boolean(
				savedSecWells &&
					savedSecWells.some((name) => sortedAvailableWells.some((w) => w.name === name))
			);

			const availableWells = sortedAvailableWells;
			const hasCore = availableWells.some((w) => this.wellHasCorePhiK(w));
			const hasLog = availableWells.some((w) => this.wellHasLogPhiK(w));
			const defaultSrc: PhiKDataSource = hasCore || !hasLog ? 'core' : 'log';
			this.drtDataSource = defaultSrc;
			this.permTransformDataSource = defaultSrc;
			this.permTransformFitScope = 'per_rt';
			this.permTransformEquationType = 'power_law';
			this.permTransformExtraPredictors = [];
			this.permTransformVshCurve = 'auto';
			this.permTransformConstrainPhysical = true;
			this.permTransformManualEdits = false;
			// Saved multi-well parameters (applied on exact zone match) override these defaults,
			// then strict SSOT basis is re-enforced so legacy per-module snapshots cannot drift.
			await this.loadProjectModuleParams(pidStr);
			this.syncAllModulesToBasis(loadedBasis);
			let targetWell =
				preferredWell && availableWells.some((w) => w.name === preferredWell)
					? preferredWell
					: workbench.wellId && availableWells.some((w) => w.name === workbench.wellId)
						? workbench.wellId
						: availableWells[0]?.name ?? null;

			workbench.wellId = targetWell;
			if (targetWell) {
				await wellData.loadWellBundle(pidStr, targetWell);
			} else {
				wellData.curves = {};
				wellData.tops = [];
				wellData.contacts = [];
				wellData.coreSamples = [];
				appStatus.info(`Loaded project ${data.name} (0 wells)`);
			}
		} catch (e: any) {
			const errMsg = e?.message || 'Failed to load project summary';
			if (!this.summary || String(this.summary.project_id) !== pidStr) {
				this.clearProject();
			}
			this.error = errMsg;
			appStatus.error(errMsg);
		} finally {
			this.isLoading = false;
		}
	}

	async selectWell(wellName: string) {
		if (!workbench.projectId || !wellName) return;
		workbench.wellId = wellName;
		if (workbench.expandedSectionWell) {
			workbench.expandedSectionWell = wellName;
		}
		await wellData.loadWellBundle(workbench.projectId, wellName);
	}

	async stepWell(direction: -1 | 1) {
		const list = this.wells;
		if (list.length === 0) return;
		const curIdx = list.findIndex((w) => w.name === workbench.wellId);
		const nextIdx =
			curIdx === -1 ? 0 : (curIdx + direction + list.length) % list.length;
		await this.selectWell(list[nextIdx].name);
	}

	async createProject(
		name: string,
		description: string = '',
		poroSatBasis: SatBasis = 'total'
	) {
		const normBasis = normalizeSatBasis(poroSatBasis);
		const { data, error } = await api.POST('/quick_pp/database/projects', {
			body: { name: name.trim(), description, poro_sat_basis: normBasis } as any
		});
		if (error || !data) {
			throw new Error(String((error as any)?.detail ?? 'Failed to create project'));
		}
		const savedBasis = normalizeSatBasis((data as any).poro_sat_basis ?? normBasis);
		this.upsertProject({
			project_id: Number(data.project_id),
			name: data.name || name.trim(),
			description,
			poro_sat_basis: savedBasis
		});
		await this.loadProjects();
		this.upsertProject({
			project_id: Number(data.project_id),
			name: data.name || name.trim(),
			description,
			poro_sat_basis: savedBasis
		});
		await this.selectProject(data.project_id);
		return data;
	}

	async renameProject(
		projectId: string | number,
		name: string,
		description?: string,
		poroSatBasis?: SatBasis
	) {
		const trimmed = name.trim();
		if (!trimmed) throw new Error('Project name is required');
		const payload: Record<string, any> = { name: trimmed };
		if (description !== undefined) payload.description = description;
		if (poroSatBasis !== undefined) payload.poro_sat_basis = normalizeSatBasis(poroSatBasis);
		const res = await patchJson<{
			project_id: number;
			name: string;
			description?: string;
			poro_sat_basis?: SatBasis;
		}>(`/quick_pp/database/projects/${encodeURIComponent(String(projectId))}`, payload);
		const resolvedBasis = normalizeSatBasis(res.poro_sat_basis ?? poroSatBasis ?? this.poroSatBasis);
		this.upsertProject({
			project_id: Number(res.project_id ?? projectId),
			name: res.name || trimmed,
			description: res.description ?? description,
			poro_sat_basis: resolvedBasis
		});
		await this.loadProjects();
		this.upsertProject({
			project_id: Number(res.project_id ?? projectId),
			name: res.name || trimmed,
			description: res.description ?? description,
			poro_sat_basis: resolvedBasis
		});
		if (String(workbench.projectId) === String(projectId)) {
			this.syncAllModulesToBasis(resolvedBasis);
			if (this.summary) {
				this.summary = {
					...this.summary,
					name: res.name,
					description: res.description ?? this.summary.description,
					poro_sat_basis: resolvedBasis
				} as any;
			} else {
				await this.selectProject(projectId, workbench.wellId);
			}
		}
		appStatus.success(`Renamed project to "${res.name}"`);
		return res;
	}

	async deleteProject(projectId: string | number) {
		const pidStr = String(projectId);
		const res = await deleteJson<{ project_id: number; name: string; deleted: boolean }>(
			`/quick_pp/database/projects/${encodeURIComponent(pidStr)}`
		);
		this.projects = this.projects.filter((p) => String(p.project_id) !== pidStr);
		if (
			String(workbench.projectId) === pidStr ||
			String(this.summary?.project_id) === pidStr
		) {
			this.clearProject();
		}
		await this.loadProjects();
		appStatus.success(`Deleted project "${res.name || pidStr}"`);
		return res;
	}

	async renameWell(wellName: string, newWellName: string) {
		if (!workbench.projectId) throw new Error('No active project selected');
		const trimmed = newWellName.trim();
		if (!trimmed) throw new Error('New well name is required');
		if (trimmed === wellName) return;

		const pid = workbench.projectId;
		const res = await patchJson<{ well_name: string; old_name: string }>(
			`/quick_pp/database/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wellName)}`,
			{ name: trimmed }
		);
		const targetName = res.well_name || trimmed;
		const wasActive = workbench.wellId === wellName;
		await this.selectProject(pid, wasActive ? targetName : workbench.wellId);
		appStatus.success(`Renamed well "${wellName}" â†’ "${targetName}"`, targetName);
		return res;
	}

	async deleteWell(wellName: string) {
		if (!workbench.projectId) throw new Error('No active project selected');
		const pid = workbench.projectId;
		const currentWells = this.wells.map((w) => w.name);
		const idx = currentWells.indexOf(wellName);
		let nextPreferred: string | null = workbench.wellId;
		if (workbench.wellId === wellName) {
			const remaining = currentWells.filter((n) => n !== wellName);
			nextPreferred =
				remaining.length > 0
					? remaining[Math.min(Math.max(0, idx), remaining.length - 1)]
					: null;
		}
		await deleteJson(
			`/quick_pp/database/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wellName)}`
		);
		await this.selectProject(pid, nextPreferred);
		appStatus.success(`Deleted well "${wellName}"`);
	}

	async uploadProjectFiles(
		files: FileList | File[],
		onProgress?: (index: number, total: number, filename: string) => void
	) {
		if (!workbench.projectId || !files || files.length === 0) return;
		const fileList = Array.from(files);
		const taskId = appStatus.startTask(
			`Uploading & parsing ${fileList.length} log file(s)...`,
			fileList.map((f) => f.name).join(', ')
		);
		let uploadedCount = 0;
		try {
			for (let idx = 0; idx < fileList.length; idx++) {
				const f = fileList[idx];
				onProgress?.(idx + 1, fileList.length, f.name);
				const fd = new FormData();
				fd.append('files', f);
				const res = await fetch(
					`${API_BASE}/quick_pp/database/projects/${workbench.projectId}/read_las`,
					{
						method: 'POST',
						credentials: 'include',
						headers: authHeaders(),
						body: fd
					}
				);
				if (!res.ok) {
					const rawMsg = (await res.text()) || '';
					const trimmed = rawMsg.trim();
					if (
						trimmed.startsWith('<!DOCTYPE') ||
						trimmed.startsWith('<html') ||
						trimmed.includes('<title>')
					) {
						if (res.status === 524 || trimmed.includes('524')) {
							throw new Error(
								`Gateway timeout (HTTP 524) while uploading ${f.name} (exceeded Cloudflare 100s limit).`
							);
						}
						throw new Error(`Server Error (HTTP ${res.status}) while uploading ${f.name}`);
					}
					let message = trimmed;
					try {
						const parsed = JSON.parse(trimmed);
						if (typeof parsed?.detail === 'string') message = parsed.detail;
					} catch {
						// Keep the raw response when the server does not return JSON.
					}
					throw new Error(message || `Upload failed for ${f.name} (HTTP ${res.status})`);
				}
				uploadedCount++;
			}
			appStatus.endTask(taskId, {
				level: 'success',
				message: `Imported ${fileList.length} well log file(s)`,
				detail: fileList.map((f) => f.name).join(', ')
			});
			await this.selectProject(workbench.projectId, workbench.wellId);
		} catch (e: any) {
			if (uploadedCount > 0 && workbench.projectId) {
				await this.selectProject(workbench.projectId, workbench.wellId);
			}
			appStatus.endTask(taskId, {
				level: 'error',
				message: e?.message || 'Well log upload failed'
			});
			throw e;
		}
	}
}

export const projectData = new ProjectDataState();

if (typeof window !== 'undefined') {
	window.addEventListener('quickpp:conditioning-changed', () => {
		projectData.invalidateWellSectionCache();
		if (workbench.projectId) {
			void projectData.refreshSummary(workbench.projectId);
		}
	});
}
