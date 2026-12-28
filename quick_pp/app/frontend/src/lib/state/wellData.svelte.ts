import {
	api,
	fetchWellCalcRunsSilent,
	fetchWellStaleCurves,
	getJson,
	postJson,
	recordWellCalcRun,
	saveAncillaryItems
} from '$lib/api/client';
import {
	normalizeProvenanceModuleKey,
	type CalculationProvenanceEnvelope
} from '$lib/utils/provenanceHelpers';
import {
	isConditionedRawMnemonic,
	isCoreCorrectedMnemonic,
	isRawBackupMnemonic,
	resolveCurveEditInfo,
	type CurveEditBadgeInfo,
	type CurveProvenanceEntry
} from '$lib/utils/curveProvenance';
import type { CoreComparisonMetrics, CurveSummaryStats } from '$lib/api/schema';
import { appStatus } from './status.svelte';
import {
	workbench,
	type FluidSwtOverride,
	type LithoOverride,
	type VshBaselineInterval,
	type VshGrTransform
} from './workbench.svelte';
import { normalizeAndSortOverrides } from '$lib/utils/manualOverrides';
import { satCurvesForMethod } from '$lib/utils/satBasis';
import type { MudGasPeakItem } from '$lib/utils/mudGas';
import {
	applyVshGrTransform,
	calibrateGamma,
	evaluateGammaBaselines,
	gammaBottomEndpoints,
	gammaEndpoints,
	gammaKey,
	gammaLabel,
	selectedGamma,
	setGammaBottomEndpoints,
	setGammaEndpoints,
	syncHeaderToLithoParams,
	VSH_GR_TRANSFORM_OPTIONS
} from '$lib/utils/lithology';
import { sanitizeLoadedLithologyCurves } from '$lib/utils/lithologyPlot';
import {
	gapSafeDepthShiftClient,
	type DepthIntervalCondition,
	type DepthIntervalMode
} from '$lib/utils/depthIntervalUtils';
import { syncHeaderToEnvParams } from '$lib/utils/envCorrQc';
import {
	selectSpliceInterval,
	validateSpliceInterval,
	type SpliceInterval
} from '$lib/utils/spliceIntervals';
import { resolveTopKeysForWell } from '$lib/utils/zoneFilter';
import {
	classifySampleFlag,
	resolveSampleFlags,
	type SampleFlagKind
} from '$lib/utils/crossplotFlags';
import {
	computeAgreementStats,
	computePermParityStats,
	computePoroParityStats,
	PERM_LOG_FLOOR_MD,
	sampleLogCurveAtDepth,
	VSH_NARROW_STD_THRESHOLD
} from '$lib/utils/coreParityMetrics';
import {
	extractLasCoreBaseline,
	findNearestLogIndex,
	overlayCoreSamplesOntoCurves,
	type LasCoreBaseline
} from '$lib/utils/corePlugMerge';
import {
	computeLagCorrelogram,
	detectCoreRuns,
	evaluateCoreDepthShift,
	invertCoreDepthShift,
	normalizeTiePoints,
	upsertCoreTiePoint,
	type CoreShiftMode,
	type CoreShiftScope,
	type CoreTiePoint,
	type LagCorrelogramPoint
} from '$lib/utils/coreDepthShift';
import { depthDisplay } from './depthDisplay.svelte';
import { depthFromMeters } from '$lib/utils/depthUnits';
import { fmtDepth } from '$lib/utils/formatters';
import {
	clone,
	extractWellManualOverrides,
	isParamModuleKey,
	moduleParams,
	snapshotModuleParams,
	type ModuleParamsMap,
	type ModuleParamsSnapshot,
	type ParamModuleKey
} from './moduleParams.svelte';

/** QC flags and measured end points for one rel-perm test (one plug, fluid system, process). */
export interface KrTestQc {
	well_name?: string;
	sample_name: string;
	depth: number;
	fluid_system?: 'water_oil' | 'gas_oil' | 'gas_water' | string;
	process: string;
	n_points: number;
	endpoints: {
		fluid_system?: string;
		swc?: number | null;
		swcr?: number | null;
		sw_max?: number | null;
		sor?: number | null;
		krw_at_sor?: number | null;
		kro_at_swc?: number | null;
		n_krw?: number;
		n_kro?: number;
		sgc?: number | null;
		sg_max?: number | null;
		sorg?: number | null;
		krg_at_sorg?: number | null;
		krog_at_sg0?: number | null;
		n_krg?: number;
		n_krog?: number;
		sgr?: number | null;
		krw_at_sgr?: number | null;
		krg_at_swc?: number | null;
	};
	flags: Array<{ code: string; severity: 'error' | 'warning' | 'info'; message: string }>;
}

/** Stable key for one rel-perm test: `well|sample|depth|process` (plus `|fluidSystem` for non-water-oil). */
export function krTestKey(
	well: string | null | undefined,
	sample: string | null | undefined,
	depth: number | string | null | undefined,
	process: string | null | undefined,
	fluidSystem?: string | null
): string {
	const d = Number(depth);
	const base = `${well ?? ''}|${String(sample ?? '').trim()}|${Number.isFinite(d) ? d.toFixed(2) : ''}|${String(process || 'drainage').toLowerCase()}`;
	const fs = String(fluidSystem || 'water_oil').toLowerCase();
	return fs === 'water_oil' ? base : `${base}|${fs}`;
}

export interface FormationTop {
	id: string;
	name: string;
	depth: number;
	fault_block?: string | null;
	pressure_system?: string | null;
}

export interface FluidContact {
	id: string;
	type: 'GOC' | 'OWC' | 'FWL' | 'GWC' | string;
	name?: string;
	depth: number;      // TVDss (m) – used for all depth comparisons
	depth_md?: number;  // MDDF (m) – for log-track display only
	tvdss?: number | null;
}

/** Optional DST / well-test numeric fields on a perforation row (fixed units: stb/d, Mscf/d, psi, cP, rb/stb, m, mD, mD.m). */
export const PERF_TEST_NUM_KEYS = [
	'q_oil',
	'q_gas',
	'q_water',
	'pwf',
	'p_avg',
	'viscosity',
	'fvf',
	'rw',
	're',
	'skin',
	'kh_reported',
	'k_reported',
	'h_reported'
] as const;
export const PERF_TEST_TEXT_KEYS = ['test_type', 'test_date', 'test_quality', 'fluid_type'] as const;

/** Read-only QC provenance note for a pressure test row (auto-applied from remark / pressure rule). */
export function pressureQcNote(r: Record<string, any>): string {
	const src = String(r?.qc_source ?? '').toLowerCase();
	const reason = String(r?.qc_reason ?? '').trim();
	if (src === 'remark' || src === 'rule') return `⚠ Auto: ${reason || 'from remark'}`;
	if (src === 'manual') return reason || 'Manual';
	return '';
}

export interface PerforationItem {
	id: string;
	name: string;
	top: number;
	bottom: number;
	description?: string;
	test_type?: string | null;
	test_date?: string | null;
	test_quality?: string | null;
	fluid_type?: string | null;
	q_oil?: number | null;
	q_gas?: number | null;
	q_water?: number | null;
	pwf?: number | null;
	p_avg?: number | null;
	viscosity?: number | null;
	fvf?: number | null;
	rw?: number | null;
	re?: number | null;
	skin?: number | null;
	kh_reported?: number | null;
	k_reported?: number | null;
	h_reported?: number | null;
}

/** Normalise the optional DST fields of a raw perforation record (blank/NaN -> null). */
export function normalizePerfTestFields(p: any): Record<string, string | number | null> {
	const out: Record<string, string | number | null> = {};
	for (const k of PERF_TEST_TEXT_KEYS) {
		const v = p?.[k];
		const s = v === null || v === undefined ? '' : String(v).trim();
		out[k] = s === '' || s.toLowerCase() === 'nan' || s.toLowerCase() === 'none' ? null : s;
	}
	for (const k of PERF_TEST_NUM_KEYS) {
		const v = p?.[k];
		out[k] =
			v === null || v === undefined || v === '' || !Number.isFinite(Number(v)) ? null : Number(v);
	}
	return out;
}

export interface HoleSectionItem {
	id: string;
	name: string;
	top: number;
	bottom: number;
	bit_size?: number | null;
	mud_type?: string | null;
	mud_weight?: number | null;
	mud_salinity?: number | null;
	rmf?: number | null;
	rmf_temp?: number | null;
	bht?: number | null;
	bht_depth?: number | null;
	rm?: number | null;
	rm_temp?: number | null;
	rmc?: number | null;
	rmc_temp?: number | null;
	filtrate_density?: number | null;
	kcl_pct?: number | null;
	barite?: boolean | null;
}

export type CurveEditOperation =
	| 'add'
	| 'subtract'
	| 'multiply'
	| 'divide'
	| 'linear'
	| 'clip'
	| 'null_outside'
	| 'nullify'
	| 'depth_shift'
	| 'smooth';

export interface DepthIntervalAffectedCurve {
	curve: string;
	samples_removed: number;
	remaining_samples: number;
	old_top_m: number | null;
	old_bottom_m: number | null;
	new_top_m: number | null;
	new_bottom_m: number | null;
}

export interface DepthTrimSnapshotEntry {
	curve_version: number;
	created_at?: string | null;
	mode?: string;
	condition?: string;
	top_m?: number | null;
	bottom_m?: number | null;
	removed_samples?: number;
	affected_curves?: string[];
	affected_curve_count?: number;
	previous_range_m?: { min: number | null; max: number | null };
	new_range_m?: { min: number | null; max: number | null };
	summary?: string;
}

export interface DepthIntervalPreviewResponse {
	project_id: number;
	well_id: number;
	well_name: string;
	mode: DepthIntervalMode;
	condition: DepthIntervalCondition;
	inclusive: boolean;
	resolved_bounds_m: { top_m: number | null; bottom_m: number | null };
	include_ori_backups: boolean;
	target_curves_count: number;
	affected_curves: DepthIntervalAffectedCurve[];
	total_samples_removed: number;
	rows_removed: number;
	remaining_rows: number;
	would_empty_well: boolean;
	previous_range_m: {
		min: number | null;
		max: number | null;
		all_curves_min: number | null;
		all_curves_max: number | null;
	};
	new_range_m: {
		min: number | null;
		max: number | null;
		all_curves_min: number | null;
		all_curves_max: number | null;
	};
	ancillary_in_interval: {
		counts: Record<string, number>;
		total: number;
		prunable_total: number;
		examples: Record<string, string[]>;
	};
	existing_snapshots: DepthTrimSnapshotEntry[];
}

export interface DepthIntervalApplyResponse extends DepthIntervalPreviewResponse {
	applied: boolean;
	snapshot_version: number | null;
	ancillary_pruned: Record<string, number>;
	stale_curves: string[];
	message: string;
}

export interface DepthSnapshotRestoreResponse {
	project_id: number;
	well_id: number;
	well_name: string;
	restored_version: number;
	row_count: number;
	restored_curves: string[];
	message: string;
}

export type CurveSpliceOverlapMode = 'blend' | 'splice_depth' | 'keep_first' | 'keep_last' | 'mean';

export const THOMAS_STIEBER_CURVE_MNEMONICS = [
	'VSH_LAM',
	'VSH_DIS',
	'VSH_STR',
	'VSAND_DIS',
	'PHIT_SAND',
	'PHISAND_TS',
	'PHIT_TS',
	'PHIE_TS',
	'RSAND_TS',
	'RT_MOD',
	'VSH_TS',
	'TS_OOB_FLAG',
	'TS_SINGULARITY_FLAG'
] as const;

export type CalculatedCurveGroupKey = 'qaqc' | 'litho_poro' | 'perm' | 'saturation' | 'source_rock' | 'ressum';

export const CALCULATED_CURVE_GROUPS: Record<
	CalculatedCurveGroupKey,
	{ label: string; shortLabel: string; curves: readonly string[] }
> = {
	qaqc: {
		label: 'QAQC & Conditioning',
		shortLabel: 'QAQC',
		curves: [
			'BADHOLE',
			'BADHOLE_BASE',
			'BADHOLE_SEV',
			'BADHOLE_REASON',
			'BADHOLE_DEWEIGHTED',
			'BAD_HOLE',
			'BAD_HOLE_FLAG',
			'SHIFT_M',
			'CORE_SHIFT',
			'BS',
			'DCALI',
			'CALI_OVALITY',
			'RHOB_DTC_PRED',
			'RHOB_DTC_RESID',
			'GR_ENV_CORR',
			'NPHI_ENV_CORR',
			'RHOB_ENV_CORR',
			'PEF_ENV_CORR',
			'RT_ENV_CORR',
			'CALI_ENV_CORR',
			'DT_ENV_CORR',
			'INVASION_FLAG',
			'INVASION_PROFILE',
			'RXO_EST',
			'DI_EST',
			'ENV_QC_REASON',
			'HOLE_SEVERITY',
			'ENV_TEMP_C',
			'ENV_BS',
			'ENV_RM',
			'ENV_RMF',
			'ENV_RW',
			...['GR', 'NPHI', 'RHOB', 'PEF', 'RT', 'DT'].flatMap((l) => [
				`${l}_QC_CONF`,
				`${l}_QC_STATUS`,
				`${l}_SIGMA`,
				`${l}_CORR_DELTA`
			]),
			'GR_NORM',
			'NPHI_NORM',
			'RHOB_NORM',
			'DTC_NORM',
			'DT_NORM',
			'RT_NORM',
			'RD_NORM',
			'CGR_NORM',
			'NPHI_HC',
			'RHOB_HC',
			'HC_FLAG',
			'SHC_INV',
			'RHOB_DEN_CORR',
			'DEN_CORR_FLAG',
			'NPHI_NEU_CORR',
			'NEU_CORR_FLAG',
			'DTC_CORR',
			'DTC_SYN',
			'DTC_CORR_FLAG',
			'DTS_CORR',
			'DTS_SYN',
			'DTS_CORR_FLAG',
			'CALI_FLAG',
			'DRHO_FLAG',
			'BOUNDS_FLAG',
			'RUGOSITY_FLAG',
			'RHOB_DTC_FLAG',
			'OVALITY_FLAG',
			'GR_ENH',
			'NPHI_ENH',
			'RHOB_ENH',
			'GR_RECON',
			'NPHI_RECON',
			'RHOB_RECON',
			'DECONV_WEIGHT',
			'GR_SYN',
			'DT_SYN',
			'RHOB_SYN',
			'NPHI_SYN',
			'RT_SYN',
			'CGR_SYN'
		]
	},
	litho_poro: {
		label: 'Lithology & Porosity',
		shortLabel: 'Litho & Poro',
		curves: [
			'VSAND',
			'VSILT',
			'VCLAY',
			'VSHALE',
			'VCALC',
			'VDOLO',
			'VKAOL',
			'VFELD',
			'VANHY',
			'VGYPS',
			'VHALI',
			'VPYRI',
			'VCOAL',
			'VILLI',
			'VSMEC',
			'VCHLO',
			'VGLAUC',
			'VMUSC',
			'VBIOT',
			'VKFELD',
			'VALBI',
			'VSIDE',
			'VANKE',
			'VKERO',
			'VQUARTZ',
			'VCALCITE',
			'VDOLOMITE',
			'VSIDERITE',
			'VANHYDRITE',
			'VPYRITE',
			'VHALITE',
			'VGYPSUM',
			'VKFELDSPAR',
			'VPLAGIOCLASE',
			'VCHLORITE',
			'VILLITE',
			'VSMECTITE',
			'VKAOLINITE',
			'VGLAUCONITE',
			'COAL_FLAG',
			'COAL_FLAG_BASE',
			'TIGHT_FLAG_BASE',
			'VSH_GR',
			'VSH_DN',
			'VSH_SP',
			'VSH_RT',
			'VCL_GR',
			'VCL_DN',
			'IGR',
			'GR_CLEAN_LINE',
			'GR_SHALE_LINE',
			'AVG_ERROR',
			'CHI2_ERROR',
			'MISFIT_RMS',
			'MM_LOW_CONF',
			'BVW_MM',
			'N_LOGS_USED',
			'OPTIMIZER_SUCCESS',
			'RHOM',
			'PHIT',
			'PHIE',
			'PHID',
			'PHIN',
			'PHIS',
			'PHIT_SH',
			'VSH_LAM',
			'VSH_DIS',
			'VSH_STR',
			'VSAND_DIS',
			'PHIT_SAND',
			'PHISAND_TS',
			'PHIT_TS',
			'PHIE_TS',
			'RSAND_TS',
			'RT_MOD',
			'VSH_TS',
			'TS_OOB_FLAG',
			'TS_SINGULARITY_FLAG',
			'PHID_RAW_100',
			'RHO_FL',
			'RHO_FL_TIER',
			'RHO_MF',
			'SXO_EST',
			'PROJ_NPHI',
			'PROJ_RHOB',
			'PHIT_CONSTRUCTED',
			'PHIT_P10',
			'PHIT_P50',
			'PHIT_P90',
			'PHIE_P10',
			'PHIE_P50',
			'PHIE_P90',
			'VCLAY_P10',
			'VCLAY_P50',
			'VCLAY_P90'
		]
	},
	perm: {
		label: 'Permeability & Rock Type',
		shortLabel: 'Perm & RT',
		curves: [
			'PERM',
			'SWIRR_BUCKLES',
			'PERM_TRANS',
			'PERM_CLOUD_P10',
			'PERM_CLOUD_P50',
			'PERM_CLOUD_P90',
			'ROCK_FLAG',
			'ROCK_FLAG_ML',
			'FZI',
			'R35',
			'RFN',
			'PHI_SEC',
			'VDL',
			'KTIM',
			'KSDR',
			'PERM_P10',
			'PERM_P50',
			'PERM_P90'
		]
	},
	saturation: {
		label: 'Water Saturation & SHF',
		shortLabel: 'Saturation',
		curves: [
			'SWT',
			'SWE',
			'SWA',
			'SWB',
			'SWT_ARCHIE',
			'SWT_WAXMAN',
			'SWT_SIMANDOUX',
			'SWT_INDONESIAN',
			'SWT_DUAL_WATER',
			'SWE_ARCHIE',
			'SWE_WAXMAN',
			'SWE_SIMANDOUX',
			'SWE_INDONESIAN',
			'SWE_DUAL_WATER',
			'SW_ARCHIE',
			'SW_WAXMAN',
			'SW_SIMANDOUX',
			'SW_INDONESIAN',
			'SW_DUAL_WATER',
			'SXOT',
			'SXOE',
			'SXO_TIER',
			'CBW',
			'BVWE',
			'BVW',
			'BVH',
			'BVHC',
			'BVH_RES',
			'BVH_MOV',
			'TEMP_GRAD',
			'RW',
			'B',
			'QV',
			'QV_CORE',
			'QVN',
			'M_CALC',
			'N_CALC',
			'A_CALC',
			'M_STAR',
			'VCL_OVER_PHI',
			'CWA',
			'RWA',
			'RWB',
			'RSH_TREND',
			'RW_SAL',
			'SHF',
			'SW_SHF',
			'SW_CHOO',
			'SWIRR',
			'SW_P10',
			'SW_P50',
			'SW_P90',
			'GAS_WH',
			'GAS_BH',
			'GAS_CH',
			'GAS_GQR',
			'GQ_FLAG',
			'HC_TYPE_FLAG',
			'GAS_C1_C2',
			'GAS_C1_C3'
		]
	},
	source_rock: {
		label: 'Source Rock & TOC',
		shortLabel: 'TOC',
		curves: ['TOC', 'DELTA_LOG_R', 'TOC_PASSEY']
	},
	ressum: {
		label: 'Res. Summary & Blocking',
		shortLabel: 'Res. Summary',
		curves: [
			'RES_FLAG',
			'PAY_FLAG',
			'PAY_FLAGS',
			'CELL_ID',
			'DZ_CELL',
			'SATNUM',
			'ZONE_ID',
			'TOP_FAULT_BLOCK',
			'TOP_PRESSURE_SYSTEM',
			'PHIT_BLK',
			'PHIE_BLK',
			'VCLAY_BLK',
			'PERM_BLK',
			'SWT_BLK',
			'SWE_BLK',
			'BVHC_P10',
			'BVHC_P50',
			'BVHC_P90'
		]
	}
};

export const ALL_CALCULATED_CURVE_MNEMONICS: string[] = Array.from(
	new Set(Object.values(CALCULATED_CURVE_GROUPS).flatMap((g) => g.curves))
);

export const ALL_CALCULATED_CURVE_SET: Set<string> = new Set(ALL_CALCULATED_CURVE_MNEMONICS);

/**
 * Checks whether a curve mnemonic represents a derived/computed petrophysical curve
 * based on canonical lists, mineral volumetric patterns, flags, normalizations, and synthetic conventions.
 */
export function isCalculatedCurveMnemonic(c: string): boolean {
	if (!c) return false;
	const up = c.trim().toUpperCase();
	if (isRawBackupMnemonic(up) || isCoreCorrectedMnemonic(up)) return false;
	if (ALL_CALCULATED_CURVE_SET.has(up)) return true;
	// Mineral and lithology volumetrics (e.g. VALBI, VANKE, VSAND, VCLAY, VSHALE, etc.)
	if (
		/^V(SAND|SILT|CLAY|SHALE|CALC|DOLO|KAOL|FELD|ANHY|GYPS|HALI|PYRI|COAL|ILLI|SMEC|CHLO|GLAUC|MUSC|BIOT|KFELD|ALBI|SIDE|ANKE|KERO|WATER|OIL|GAS|UNC|SH_|CL_|POR_|VOL_|QUARTZ|CALCITE|DOLOMITE|SIDERITE|ANHYDRITE|PYRITE|HALITE|GYPSUM|FELDSPAR|PLAGIOCLASE|CHLORITE|ILLITE|SMECTITE|KAOLINITE|GLAUCONITE)/i.test(
			up
		)
	) {
		return true;
	}
	if (up.endsWith('_VOL') || up.endsWith('_VOLUME')) return true;
	// Flags & anomalies (including pre-override *_FLAG_BASE / *_FLAG_RAW)
	if (/(?:_FLAG|_FLAGS|_FLAG_BASE|_FLAG_RAW)$/i.test(up) || /^FLAG_/i.test(up)) return true;
	// Fluid hydrogen index & density / temperature / environment / saturation / residual prefixes
	if (
		/^(?:HI_|RHO_|TEMP_|PRESSURE_|ENV_|SWT_|SWE_|SW_|SXO_|VSH_|VCL_|PERM_|PROJ_|RESID_)/i.test(
			up
		)
	) {
		return true;
	}
	// Normalizations, corrections, enhancements, predictions, reconstructions, synthetic models, upscaling
	if (
		/(?:_NORM|_ENV_CORR|_DEN_CORR|_NEU_CORR|_HC|_BLK|_UPSCALED|_SYN|_RECON|_RECONSTRUCTED|_ENH|_IMP|_PRED|_ML|_CONSTRUCTED|_P10|_P50|_P90|_QC_CONF|_QC_STATUS|_SIGMA|_CORR_DELTA|_EST)$/i.test(
			up
		)
	) {
		return true;
	}
	return false;
}

function computeSummaryStats(arr: number[], deptArr?: number[]): CurveSummaryStats {
	const valid: number[] = [];
	let topVal = Infinity;
	let botVal = -Infinity;

	for (let i = 0; i < arr.length; i++) {
		const v = arr[i];
		if (typeof v === 'number' && Number.isFinite(v)) {
			valid.push(v);
			if (deptArr && i < deptArr.length) {
				const d = deptArr[i];
				if (typeof d === 'number' && Number.isFinite(d)) {
					if (d < topVal) topVal = d;
					if (d > botVal) botVal = d;
				}
			}
		}
	}

	if (valid.length === 0) {
		return {
			count: 0,
			top: null,
			bottom: null,
			min: null,
			max: null,
			mean: null,
			std: null,
			p10: null,
			p50: null,
			p90: null
		};
	}
	const sorted = [...valid].sort((a, b) => a - b);
	const n = sorted.length;
	const sum = sorted.reduce((acc, v) => acc + v, 0);
	const mean = sum / n;
	const variance =
		n > 1 ? valid.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / (n - 1) : 0;
	const std = Math.sqrt(variance);
	const pct = (p: number) => {
		const idx = (p / 100) * (n - 1);
		const lo = Math.floor(idx);
		const hi = Math.ceil(idx);
		if (lo === hi) return sorted[lo];
		return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
	};
	return {
		count: n,
		top: Number.isFinite(topVal) ? Number(topVal.toFixed(2)) : null,
		bottom: Number.isFinite(botVal) ? Number(botVal.toFixed(2)) : null,
		min: Number(sorted[0].toFixed(4)),
		max: Number(sorted[n - 1].toFixed(4)),
		mean: Number(mean.toFixed(4)),
		std: Number(std.toFixed(4)),
		p10: Number(pct(10).toFixed(4)),
		p50: Number(pct(50).toFixed(4)),
		p90: Number(pct(90).toFixed(4))
	};
}

class WellDataState {
	porosityComparison = $state.raw<import('$lib/utils/methodComparison').MethodComparison | null>(null);
	permeabilityComparison = $state.raw<import('$lib/utils/methodComparison').MethodComparison | null>(null);
	porosityComparisonKey = $state('');
	permeabilityComparisonKey = $state('');
	porosityComparisonError = $state<string | null>(null);
	permeabilityComparisonError = $state<string | null>(null);
	isLoading = $state<boolean>(false);
	isCalculating = $state<boolean>(false);
	isSaving = $state<boolean>(false);
	isRenderingPlot = $state<boolean>(false);
	logCanvasMounted = $state<boolean>(false);
	wellLoadGeneration = $state<number>(0);
	lastError = $state<string | null>(null);
	lastSavedMessage = $state<string | null>(null);
	staleCurveNames = $state<string[]>([]);
	staleCurvesMeta = $state.raw<Record<string, any>>({});
	latestProvenanceByModule = $state.raw<Record<string, CalculationProvenanceEnvelope>>({});
	calcRunHistory = $state.raw<CalculationProvenanceEnvelope[]>([]);

	private _activeWellLoadTask: {
		taskId: string;
		wellName: string;
		detail: string;
		generation: number;
		fallbackTimer: ReturnType<typeof setTimeout> | null;
	} | null = null;

	// Columnar log data keyed by mnemonic: { DEPT: [...], DEPTH: [...], GR: [...], PHIE: [...] }
	curves = $state.raw<Record<string, number[]>>({});
	originalCurves = $state.raw<Record<string, number[]>>({});
	committedBaseCurves = $state.raw<Record<string, number[]>>({});
	zonesColumn = $state.raw<(string | null)[]>([]);
	stats = $state.raw<Record<string, CurveSummaryStats>>({});

	tops = $state<FormationTop[]>([]);
	contacts = $state<FluidContact[]>([]);
	perforations = $state<PerforationItem[]>([]);
	holeSections = $state<HoleSectionItem[]>([]);
	flushedZoneQc = $state<{
		rxo_curve: string | null;
		flush_exponent: number;
		median_rmf: number | null;
		median_rw: number | null;
		rmf_over_rw: number | null;
		tier_counts: { rxo: number; poupon: number; obm: number; badhole_degraded: number };
		clamped_floor_pct: number;
		clamped_ceil_pct: number;
	} | null>(null);
	mudGasPeaks = $state<MudGasPeakItem[]>([]);
	coreSamples = $state<Record<string, any>[]>([]);
	originalCoreSamples = $state.raw<Record<string, any>[]>([]);
	private lasCoreBaseline: LasCoreBaseline = { cpore: null, cperm: null, qv: null };
	originalScalPc = $state.raw<Record<string, any>[]>([]);
	coreShiftMode = $state<CoreShiftMode>('affine');
	coreShiftScope = $state<CoreShiftScope>('all');
	coreShiftDelta = $state<number>(0);
	coreStretchFactor = $state<number>(1.0);
	corePivotDepth = $state<number | null>(null);
	coreTiePoints = $state<CoreTiePoint[]>([]);
	coreShiftDirty = $state<boolean>(false);
	coreShiftApplied = $state<boolean>(false);
	private coreShiftUndoStack = $state<
		Array<{
			mode: CoreShiftMode;
			scope: CoreShiftScope;
			delta: number;
			stretch: number;
			pivot: number | null;
			tiePoints: CoreTiePoint[];
		}>
	>([]);
	private coreShiftRedoStack = $state<
		Array<{
			mode: CoreShiftMode;
			scope: CoreShiftScope;
			delta: number;
			stretch: number;
			pivot: number | null;
			tiePoints: CoreTiePoint[];
		}>
	>([]);
	scalPc = $state<Record<string, any>[]>([]);
	/** Measured water-oil relative permeability points (one row per Sw; krw/kro may be null). */
	scalKr = $state<Record<string, any>[]>([]);
	/** Per-test QC flags and measured end points for the active well (`sample_name`, `depth`, `process`). */
	scalKrQc = $state.raw<KrTestQc[]>([]);
	/** Per-plug rel-perm test conditions and wettability for the active well. */
	scalKrConditions = $state<Record<string, any>[]>([]);
	/** Project-wide measured Kr rows (all wells, each tagged with well_name) for multi-well SCAL overlays. */
	projectScalKr = $state.raw<Record<string, any>[]>([]);
	/** Project-wide per-test QC flags (each tagged with well_name). */
	projectScalKrQc = $state.raw<KrTestQc[]>([]);
	/** Project-wide per-plug test conditions and wettability (each tagged with well_name). */
	projectScalKrConditions = $state.raw<Record<string, any>[]>([]);

	/** Store a `/scal_kr` response (GET or POST) for the active well. */
	applyScalKrResponse(res: {
		scal_kr?: Record<string, any>[];
		qc?: KrTestQc[];
		conditions?: Record<string, any>[];
	}) {
		if (Array.isArray(res?.scal_kr)) {
			this.scalKr = res.scal_kr.map((r) => ({ ...r, rock_type: null }));
		}
		if (Array.isArray(res?.qc)) this.scalKrQc = res.qc;
		if (Array.isArray(res?.conditions)) this.scalKrConditions = res.conditions;
	}
	pressureTests = $state<Record<string, any>[]>([]);
	survey = $state<Record<string, any>[]>([]);
	header = $state<Record<string, any>>({});
	config = $state<Record<string, any>>({});
	renamedCurves = $state<Record<string, string>>({});
	curveProvenance = $state<Record<string, CurveProvenanceEntry>>({});
	/** Authoritative backend SSOT curve categories ('raw' | 'edited' | 'computed') from DB CalcRun + provenance */
	curveCategories = $state<Record<string, 'raw' | 'edited' | 'computed'>>({});
	pendingCurveProvenance = $state<Record<string, CurveProvenanceEntry>>({});
	lastUnitWarning = $state<string | null>(null);

	private syncProvenanceFromServer(
		res:
			| {
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
					unit_warning?: string | null;
					unit_warnings?: string[];
			  }
			| null
			| undefined,
		clearedPendingCols: string[] = []
	) {
		if (res?.curve_provenance && typeof res.curve_provenance === 'object') {
			this.curveProvenance = { ...res.curve_provenance };
			this.header = { ...this.header, curve_provenance: { ...res.curve_provenance } };
			const nextRenames: Record<string, string> = {};
			for (const [k, entry] of Object.entries(res.curve_provenance)) {
				const primary = entry?.sources?.[0] || entry?.root_source;
				if (primary && primary !== k) nextRenames[k] = primary;
			}
			this.renamedCurves = nextRenames;
		}
		if (clearedPendingCols.length > 0) {
			const nextPending = { ...this.pendingCurveProvenance };
			for (const col of clearedPendingCols) {
				delete nextPending[col.trim().toUpperCase()];
			}
			this.pendingCurveProvenance = nextPending;
		}
		const warning =
			res?.unit_warning ??
			(Array.isArray(res?.unit_warnings) && res.unit_warnings.length > 0
				? res.unit_warnings[0]
				: null);
		this.lastUnitWarning = warning || null;
		if (warning) {
			appStatus.warn(warning, workbench.wellId ?? undefined);
		}
		if (
			Array.isArray(res?.stale_curves) &&
			res.stale_curves.length > 0 &&
			workbench.projectId &&
			workbench.wellId
		) {
			void this.refreshStaleCurves(workbench.projectId, workbench.wellId);
		}
	}

	get datumElevationInfo() {
		const h = (this.header || {}) as Record<string, any>;
		const cfg = (this.config || {}) as Record<string, any>;
		const raw =
			h.df_elev ??
			h.kb_elev ??
			cfg.df_elev ??
			cfg.kb_elev ??
			h.dfe_elevation ??
			h.kb_elevation ??
			h.raw_well_header?.EDF ??
			h.raw_well_header?.DF ??
			h.raw_well_header?.DFE ??
			h.raw_well_header?.EKB ??
			h.raw_well_header?.KB ??
			h.raw_well_header?.RKB ??
			h.raw_well_header?.APD;
		const num = raw !== null && raw !== undefined && raw !== '' ? Number(raw) : null;
		const datumUnit = (h.datum_unit || cfg.datum_unit || 'm') as 'm' | 'ft';
		if (num !== null && Number.isFinite(num) && num > 0) {
			const isDf =
				h.df_elev != null ||
				cfg.df_elev != null ||
				h.raw_well_header?.DF != null ||
				h.raw_well_header?.EDF != null;
			const type = isDf ? 'DF' : 'KB';
			const elevMeters = datumUnit === 'ft' ? num * 0.3048 : num;
			return {
				hasElevation: true,
				elevation: num,
				elevationMeters: elevMeters,
				unit: datumUnit,
				type,
				label: `${num} ${datumUnit} (${type})`
			};
		}
		return {
			hasElevation: false,
			elevation: 0,
			elevationMeters: 0,
			unit: datumUnit,
			type: 'DF' as const,
			label: 'No DF/KB Datum'
		};
	}

	// Reservoir summary table & metrics from latest run
	zonalSummary = $state.raw<Record<string, any>[]>([]);
	zonalSummarySource = $state<{ projectId: string; wellId: string } | null>(null);
	ressumCutoffsSensitivity = $state<any>(null);
	poroCoreMetrics = $state<CoreComparisonMetrics | null>(null);
	/** Provenance of the applied grain-density correlation in the last porosity run. */
	poroGrainDensityProvenance = $state<Record<string, any> | null>(null);
	permCoreMetrics = $state<CoreComparisonMetrics | null>(null);

	// Unsaved computed curve mnemonics per single-well module (cleared on well load or after saving that module)
	pendingModuleCurves = $state<Record<string, string[]>>({});
	/** Row indices modified by each pending module (null = full well; Set = scoped depth-filtered/brushed rows). */
	pendingModuleRowIndices: Record<string, Set<number> | null> = {};
	/** Parameter + selection snapshots captured when each module was last computed (persisted on Save). */
	pendingParamSnapshots: Partial<Record<ParamModuleKey, ModuleParamsSnapshot>> = {};
	private _overrideSaveInFlight: Record<string, boolean> = {};
	private _overrideSaveQueued: Record<
		string,
		{
			pid: string | number;
			wid: string;
			kind: 'litho' | 'saturation';
			overrides: (LithoOverride | FluidSwtOverride)[];
			bypass: boolean;
		}
	> = {};

	// Fine-grained curve selectors: Svelte 5 checks === reference equality on $derived values,
	// so updating CPORE/CPERM or VSH_GR/VSH_DN in this.curves will NOT invalidate downstream
	// derivations that only depend on unaltered curves (like DEPT, GR, NPHI, RHOB, PHIT, PERM).
	private static readonly EMPTY_ARR: number[] = [];
	deptCurve = $derived(this.curves['DEPT'] ?? this.curves['DEPTH'] ?? WellDataState.EMPTY_ARR);
	grCurve = $derived(this.curves['GR'] ?? WellDataState.EMPTY_ARR);
	nphiCurve = $derived(this.curves['NPHI'] ?? WellDataState.EMPTY_ARR);
	rhobCurve = $derived(this.curves['RHOB'] ?? WellDataState.EMPTY_ARR);
	nphiHcCurve = $derived(this.curves['NPHI_HC'] ?? WellDataState.EMPTY_ARR);
	rhobHcCurve = $derived(this.curves['RHOB_HC'] ?? WellDataState.EMPTY_ARR);
	badholeCurve = $derived(
		this.curves['BADHOLE'] ??
			this.curves['BAD_HOLE'] ??
			this.curves['BAD_HOLE_FLAG'] ??
			WellDataState.EMPTY_ARR
	);
	vcoalCurve = $derived(
		this.curves['VCOAL'] ?? this.curves['COAL_FLAG'] ?? WellDataState.EMPTY_ARR
	);
	hcFlagCurve = $derived(this.curves['HC_FLAG'] ?? WellDataState.EMPTY_ARR);
	/** Total water saturation (SWT, on PHIT). Never substituted with SWE; use `satCurves` for basis-aware access. */
	swCurve = $derived(this.curves['SWT'] ?? WellDataState.EMPTY_ARR);
	/** Water saturation / porosity pair for the active saturation model (exact curves, no cross-basis fallback). */
	satCurves = $derived.by(() => {
		const bc = satCurvesForMethod(workbench.saturationParams.method);
		return {
			basis: bc,
			sw: this.curves[bc.sw] ?? WellDataState.EMPTY_ARR,
			phi: this.curves[bc.phi] ?? WellDataState.EMPTY_ARR,
			otherSw: this.curves[bc.otherSw] ?? WellDataState.EMPTY_ARR,
			otherPhi: this.curves[bc.otherPhi] ?? WellDataState.EMPTY_ARR
		};
	});
	phieCurve = $derived(this.curves['PHIE'] ?? WellDataState.EMPTY_ARR);
	phitCurve = $derived(this.curves['PHIT'] ?? WellDataState.EMPTY_ARR);
	permCurve = $derived(
		this.curves['PERM'] ?? this.curves['PERM_TRANS'] ?? WellDataState.EMPTY_ARR
	);
	cporeCurve = $derived(
		this.curves['CPORE'] ?? this.curves['CORE_PORO'] ?? WellDataState.EMPTY_ARR
	);
	cpermCurve = $derived(
		this.curves['CPERM'] ?? this.curves['CORE_PERM'] ?? WellDataState.EMPTY_ARR
	);
	cgdCurve = $derived(
		this.curves['CGD'] ??
			this.curves['GDEN'] ??
			this.curves['GRDEN'] ??
			this.curves['GRAIN_DEN'] ??
			this.curves['CGRAIN_DENSITY'] ??
			this.curves['RHOG'] ??
			WellDataState.EMPTY_ARR
	);
	tocCurve = $derived(
		this.curves['TOC'] ?? this.curves['TOC_PASSEY'] ?? WellDataState.EMPTY_ARR
	);
	deltaLogRCurve = $derived(
		this.curves['DELTA_LOG_R'] ?? WellDataState.EMPTY_ARR
	);

	// Derived filtered indices based on workbench.depthFilter, selectedZones (and per-occurrence
	// selectedZoneKeys for fault-repeated picks), selectedBlocks, and selectedPressureSystems
	visibleIndices = $derived.by(() => {
		const dept = this.deptCurve;
		const hasDepthFilter = !!workbench.depthFilter;
		const useOccurrenceKeys =
			workbench.scope === 'single-well' &&
			workbench.selectedZoneKeys.length > 0 &&
			workbench.selectedZoneKeysWellId === workbench.wellId;
		const hasZoneFilter = workbench.selectedZones.length > 0 || useOccurrenceKeys;
		const hasBlockFilter = workbench.selectedBlocks.length > 0;
		const hasSystemFilter = workbench.selectedPressureSystems.length > 0;
		if (!hasDepthFilter && !hasZoneFilter && !hasBlockFilter && !hasSystemFilter) {
			return dept.map((_, i) => i);
		}
		const minD = workbench.depthFilter?.min ?? -Infinity;
		const maxD = workbench.depthFilter?.max ?? Infinity;
		const allowedZones = new Set(workbench.selectedZones);
		const allowedZoneKeys = useOccurrenceKeys ? new Set(workbench.selectedZoneKeys) : null;
		const allowedBlocks = new Set(workbench.selectedBlocks.map((b) => b.trim().toUpperCase()));
		const allowedSystems = new Set(
			workbench.selectedPressureSystems.map((s) => s.trim().toUpperCase())
		);

		// Determine active formation top (and its canonical occurrence key) for each depth
		const { sortedTops, topKeys } = resolveTopKeysForWell(this.tops);

		return dept.reduce<number[]>((acc, d, i) => {
			if (d === null || d === undefined || Number.isNaN(d)) return acc;
			if (d < minD || d > maxD) return acc;

			let activeTopIdx = -1;
			if ((hasZoneFilter || hasBlockFilter || hasSystemFilter) && sortedTops.length > 0) {
				for (let t = sortedTops.length - 1; t >= 0; t--) {
					if (d >= sortedTops[t].depth) {
						activeTopIdx = t;
						// If multiple tops share the exact same depth, prefer the one matching ZONES column
						const zHint = this.zonesColumn[i]?.trim();
						if (zHint && sortedTops[t].name.trim() !== zHint) {
							const targetD = sortedTops[t].depth;
							for (let k = t - 1; k >= 0 && Math.abs(sortedTops[k].depth - targetD) <= 1e-4; k--) {
								if (sortedTops[k].name.trim() === zHint) {
									activeTopIdx = k;
									break;
								}
							}
						}
						break;
					}
				}
			}
			const activeTop = activeTopIdx !== -1 ? sortedTops[activeTopIdx] : null;

			if (hasZoneFilter) {
				if (allowedZoneKeys && activeTopIdx !== -1) {
					if (!allowedZoneKeys.has(topKeys[activeTopIdx])) return acc;
				} else {
					const zName = this.zonesColumn[i] ?? activeTop?.name ?? null;
					if (!zName || !allowedZones.has(zName)) return acc;
				}
			}
			if (hasBlockFilter) {
				const fb = (activeTop?.fault_block ?? '').trim().toUpperCase();
				if (fb ? !allowedBlocks.has(fb) : !allowedBlocks.has('UNASSIGNED')) return acc;
			}
			if (hasSystemFilter) {
				const ps = (activeTop?.pressure_system ?? '').trim().toUpperCase();
				if (ps ? !allowedSystems.has(ps) : !allowedSystems.has('UNASSIGNED')) return acc;
			}
			acc.push(i);
			return acc;
		}, []);
	});

	hasActiveFilter = $derived.by(() => {
		return Boolean(
			workbench.depthFilter ||
				workbench.selectedZones.length > 0 ||
				(workbench.scope === 'single-well' &&
					workbench.selectedZoneKeys.length > 0 &&
					workbench.selectedZoneKeysWellId === workbench.wellId) ||
				workbench.selectedBlocks.length > 0 ||
				workbench.selectedPressureSystems.length > 0
		);
	});

	resolveZoneAtDepth(d: number): string {
		if (!Number.isFinite(d)) return 'ALL';
		const dept = this.deptCurve;
		if (dept.length > 0 && this.zonesColumn.length > 0) {
			let lo = 0;
			let hi = dept.length - 1;
			while (lo < hi) {
				const mid = (lo + hi) >> 1;
				if (dept[mid] < d) lo = mid + 1;
				else hi = mid;
			}
			if (lo > 0 && Math.abs(dept[lo - 1] - d) < Math.abs(dept[lo] - d)) {
				lo = lo - 1;
			}
			if (Math.abs(dept[lo] - d) <= 0.5 && this.zonesColumn[lo]?.trim()) {
				return this.zonesColumn[lo]!.trim();
			}
		}
		const sortedTops = [...this.tops].sort((a, b) => a.depth - b.depth);
		for (let t = sortedTops.length - 1; t >= 0; t--) {
			if (d >= sortedTops[t].depth && sortedTops[t].name?.trim()) {
				return sortedTops[t].name.trim();
			}
		}
		return 'ALL';
	}

	isDepthInActiveFilter(d: number): boolean {
		if (!Number.isFinite(d)) return false;
		const useOccurrenceKeys =
			workbench.scope === 'single-well' &&
			workbench.selectedZoneKeys.length > 0 &&
			workbench.selectedZoneKeysWellId === workbench.wellId;
		if (
			!workbench.depthFilter &&
			workbench.selectedZones.length === 0 &&
			!useOccurrenceKeys &&
			workbench.selectedBlocks.length === 0 &&
			workbench.selectedPressureSystems.length === 0
		) {
			return true;
		}
		if (workbench.depthFilter) {
			const minD = workbench.depthFilter.min ?? -Infinity;
			const maxD = workbench.depthFilter.max ?? Infinity;
			if (d < minD || d > maxD) return false;
		}
		const needsTops =
			useOccurrenceKeys ||
			workbench.selectedBlocks.length > 0 ||
			workbench.selectedPressureSystems.length > 0;
		let activeTop: FormationTop | null = null;
		let activeTopKey: string | null = null;
		if (needsTops) {
			const { sortedTops, topKeys } = resolveTopKeysForWell(this.tops);
			for (let t = sortedTops.length - 1; t >= 0; t--) {
				if (d >= sortedTops[t].depth) {
					activeTop = sortedTops[t];
					activeTopKey = topKeys[t];
					break;
				}
			}
		}
		if (useOccurrenceKeys && activeTopKey !== null) {
			const allowedKeys = new Set(workbench.selectedZoneKeys);
			if (!allowedKeys.has(activeTopKey)) return false;
		} else if (workbench.selectedZones.length > 0) {
			const zName = this.resolveZoneAtDepth(d);
			const allowed = new Set(workbench.selectedZones.map((z) => z.trim()));
			if (!zName || !allowed.has(zName)) return false;
		}
		if (workbench.selectedBlocks.length > 0 || workbench.selectedPressureSystems.length > 0) {
			if (workbench.selectedBlocks.length > 0) {
				const allowedBlocks = new Set(
					workbench.selectedBlocks.map((b) => b.trim().toUpperCase())
				);
				const fb = (activeTop?.fault_block ?? '').trim().toUpperCase();
				if (fb ? !allowedBlocks.has(fb) : !allowedBlocks.has('UNASSIGNED')) return false;
			}
			if (workbench.selectedPressureSystems.length > 0) {
				const allowedSystems = new Set(
					workbench.selectedPressureSystems.map((s) => s.trim().toUpperCase())
				);
				const ps = (activeTop?.pressure_system ?? '').trim().toUpperCase();
				if (ps ? !allowedSystems.has(ps) : !allowedSystems.has('UNASSIGNED')) return false;
			}
		}
		return true;
	}

	isCorePlugInActiveFilter(rawDepth: number, currentDepth?: number | null): boolean {
		if (!this.hasActiveFilter) return true;
		if (this.isDepthInActiveFilter(rawDepth)) return true;
		if (
			typeof currentDepth === 'number' &&
			Number.isFinite(currentDepth) &&
			this.isDepthInActiveFilter(currentDepth)
		) {
			return true;
		}
		return false;
	}

	depthRange = $derived.by(() => {
		const dept = this.deptCurve;
		if (dept.length === 0) return { min: 0, max: 1000 };

		// Prefer active (non-*_ORI, non-survey-trajectory) log bounds so backup curves or
		// 0.0 m surface survey tie-in stations never stretch the displayed log depth range
		let activeMin = Infinity;
		let activeMax = -Infinity;
		const ignoredRangeCols = new Set([
			'DEPT',
			'DEPTH',
			'MD',
			'WELL_NAME',
			'ZONES',
			'TOP_NAME',
			'TVD',
			'TVDSS',
			'TVD_M',
			'TVDSS_M',
			'INC',
			'INCL',
			'AZI',
			'AZIM',
			'DLS',
			'NORTH',
			'EAST',
			'NS',
			'EW',
			'X',
			'Y'
		]);
		const activeCols = Object.keys(this.curves).filter(
			(k) => !ignoredRangeCols.has(k.toUpperCase()) && !k.endsWith('_ORI')
		);
		if (activeCols.length > 0) {
			for (let i = 0; i < dept.length; i++) {
				const d = dept[i];
				if (typeof d !== 'number' || !Number.isFinite(d)) continue;
				let hasActive = false;
				for (let c = 0; c < activeCols.length; c++) {
					const arr = this.curves[activeCols[c]];
					const v = arr ? arr[i] : Number.NaN;
					if (typeof v === 'number' && Number.isFinite(v)) {
						hasActive = true;
						break;
					}
				}
				if (hasActive) {
					if (d < activeMin) activeMin = d;
					if (d > activeMax) activeMax = d;
				}
			}
		}
		if (Number.isFinite(activeMin) && Number.isFinite(activeMax) && activeMax >= activeMin) {
			return { min: activeMin, max: activeMax };
		}

		let min = Infinity;
		let max = -Infinity;
		for (let i = 0; i < dept.length; i++) {
			const d = dept[i];
			if (typeof d === 'number' && Number.isFinite(d)) {
				if (d < min) min = d;
				if (d > max) max = d;
			}
		}
		if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: 0, max: 1000 };
		return { min, max };
	});

	availableCurves = $derived.by(() => {
		return Object.keys(this.curves).filter(
			(k) => k !== 'DEPT' && k !== 'DEPTH' && k !== 'WELL_NAME' && k !== 'ZONES'
		);
	});

	calculatedCurvesPresent = $derived.by(() => {
		const calcSet = ALL_CALCULATED_CURVE_SET;
		const pendingComputedSet = new Set(
			Object.entries(this.pendingModuleCurves)
				.filter(([mod]) => mod !== 'qaqc-edit')
				.flatMap(([, cols]) => cols)
		);
		return Object.keys(this.curves).filter(
			(k) =>
				k !== 'DEPT' &&
				k !== 'DEPTH' &&
				k !== 'WELL_NAME' &&
				k !== 'ZONES' &&
				!isRawBackupMnemonic(k) &&
				!isCoreCorrectedMnemonic(k) &&
				(this.curveCategories[k] === 'computed' ||
					calcSet.has(k) ||
					isCalculatedCurveMnemonic(k) ||
					pendingComputedSet.has(k)) &&
				Array.isArray(this.curves[k]) &&
				this.curves[k].some((v) => typeof v === 'number' && Number.isFinite(v))
		);
	});

	/**
	 * Classify a curve into 'raw' | 'edited' | 'computed' using backend SSOT
	 * `curveCategories` overlaid with live unsaved in-session edits/computations.
	 */
	classifyCurveCategory(c: string): 'raw' | 'edited' | 'computed' {
		const up = c.trim().toUpperCase();
		if (!up || isRawBackupMnemonic(up)) return 'raw';

		// Live unsaved user edits/renames/splices/core-shifts and conditioned raw log variants
		if (
			this.pendingCurveProvenance[up] ||
			this.pendingModuleCurves['qaqc-edit']?.includes(up) ||
			isCoreCorrectedMnemonic(up) ||
			isConditionedRawMnemonic(up)
		) {
			return 'edited';
		}

		// Live unsaved computed curves from calculation previews
		for (const [mod, cols] of Object.entries(this.pendingModuleCurves)) {
			if (mod !== 'qaqc-edit' && cols.includes(c)) return 'computed';
		}

		// Authoritative backend provenance-first classification (CalcRun + curve_provenance + SSOT)
		const backendCat = this.curveCategories[c] ?? this.curveCategories[up];
		if (backendCat === 'computed') return 'computed';
		if (backendCat === 'edited') return 'edited';

		// Live reactivity for core shift or in-place edits applied during the session
		if (this.isCurveEdited(c).edited) return 'edited';
		if (backendCat === 'raw') return 'raw';

		if (isCalculatedCurveMnemonic(c)) return 'computed';
		return 'raw';
	}

	/**
	 * Determines whether a curve has been edited or mapped (LAS alias, duplicate,
	 * rename, math edit, splice, core depth shift, etc.) from canonical
	 * `curveProvenance` + `pendingCurveProvenance` (with read-only legacy fallback
	 * to `header.curve_lineage`, never heuristic guessing).
	 */
	isCurveEdited(c: string): CurveEditBadgeInfo {
		return resolveCurveEditInfo(c, {
			curveProvenance: this.curveProvenance,
			pendingCurveProvenance: this.pendingCurveProvenance,
			curveLineage: Array.isArray(this.header?.curve_lineage)
				? this.header.curve_lineage
				: null,
			curves: this.curves,
			pendingQaqcEditCurves: this.pendingModuleCurves['qaqc-edit'] ?? null,
			coreShiftApplied: this.coreShiftApplied,
			coreSamples: this.coreSamples
		});
	}

	availableZones = $derived.by(() => {
		const set = new Set<string>();
		const sortedTops = [...this.tops].sort((a, b) => a.depth - b.depth);
		for (const t of sortedTops) {
			if (t.name?.trim()) set.add(t.name.trim());
		}
		for (const z of this.zonesColumn) {
			if (z?.trim()) set.add(z.trim());
		}
		return Array.from(set);
	});

	totalDepthRows = $derived.by(() => {
		return this.deptCurve.length;
	});

	activeStats = $derived.by(() => {
		const hasFilter = !!workbench.depthFilter || workbench.selectedZones.length > 0;
		if (!hasFilter) return this.stats;
		const indices = this.visibleIndices;
		const dept = this.deptCurve;
		const subsetDept = indices.map((i) => dept[i]);
		const out: Record<string, CurveSummaryStats> = {};
		for (const [col, arr] of Object.entries(this.curves)) {
			if (col === 'WELL_NAME' || col === 'ZONES') continue;
			const subset = indices.map((i) => arr[i]);
			out[col] = computeSummaryStats(subset, subsetDept);
		}
		return out;
	});

	coreComparison = $derived.by(() => {
		const dept = this.deptCurve;
		const phieArr = this.phieCurve;
		const phitArr = this.phitCurve;
		const permArr = this.permCurve;
		const cporeArr = this.cporeCurve;
		const cpermArr = this.cpermCurve;
		const cgdArr = this.cgdCurve;
		const vcoalArr = this.vcoalCurve;
		const sampleFlags = resolveSampleFlags(this.curves, workbench.lithoParams);
		const sortedTops = [...this.tops].sort((a, b) => a.depth - b.depth);
		const indices = this.visibleIndices;
		const visibleSet = new Set(indices);

		const flagAtIdx = (idx: number): SampleFlagKind => {
			if (Number.isFinite(vcoalArr[idx]) && vcoalArr[idx] >= 0.5) return 'coal';
			return classifySampleFlag(sampleFlags, idx);
		};
		const isFlaggedAt = (idx: number): boolean => flagAtIdx(idx) !== 'normal';

		const resolveZone = (idx: number, d: number): string => {
			const zCol = this.zonesColumn[idx];
			if (zCol) return zCol;
			for (let t = sortedTops.length - 1; t >= 0; t--) {
				if (d >= sortedTops[t].depth) return sortedTops[t].name;
			}
			return 'ALL';
		};

		const normPoro = (val: number | null | undefined): number | null => {
			if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) return null;
			return val > 1.0 ? val / 100.0 : val;
		};

		const normPerm = (val: number | null | undefined): number | null => {
			if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) return null;
			return val;
		};

		const normGrainDensity = (val: unknown): number | null => {
			if (val === null || val === undefined || val === '') return null;
			const n = typeof val === 'number' ? val : Number(val);
			if (!Number.isFinite(n) || n < 1.5 || n > 3.5) return null;
			return n;
		};

		const readSampleGrainDensity = (s: Record<string, any>): number | null => {
			for (const key of [
				'grain_density',
				'CGD',
				'grainDensity',
				'GRDEN',
				'GDEN',
				'GRAIN_DEN',
				'CGRAIN_DENSITY',
				'RHOG',
				'rho_g',
				'rhog'
			]) {
				const v = normGrainDensity(s[key]);
				if (v !== null) return v;
			}
			return null;
		};

		const rows: Array<{
			DEPTH: number;
			PLUG_DEPTH: number;
			RAW_DEPTH: number;
			SHIFT_M: number;
			OVERBURDEN_CORRECTED: boolean;
			SAMPLE: string;
			ZONE: string;
			FLAG: SampleFlagKind;
			BELOW_PERM_FLOOR: boolean;
			CPORE: number | null;
			PHIE: number | null;
			ERR_PHIE: number | null;
			ABS_ERR_PHIE: number | null;
			REL_ERR_PHIE: number | null;
			PHIT: number | null;
			ERR_PHIT: number | null;
			ABS_ERR_PHIT: number | null;
			REL_ERR_PHIT: number | null;
			CPERM: number | null;
			CGD: number | null;
			PERM: number | null;
			ERR_PERM: number | null;
			LOG10_ERR_PERM: number | null;
			ABS_LOG10_ERR_PERM: number | null;
			FACTOR_PERM: number | null;
			logIndex: number;
		}> = [];

		const buildRow = (
			idx: number,
			plugDepth: number,
			rawD: number,
			sampleName: string,
			cp: number | null,
			ck: number | null,
			overburdenCorrected: boolean,
			sampled?: { phie: number | null; phit: number | null; perm: number | null },
			cgd: number | null = null
		) => {
			const phieVal =
				sampled !== undefined
					? sampled.phie
					: typeof phieArr[idx] === 'number' &&
						  Number.isFinite(phieArr[idx]) &&
						  phieArr[idx] >= 0
						? phieArr[idx]
						: null;
			const phitVal =
				sampled !== undefined
					? sampled.phit
					: typeof phitArr[idx] === 'number' &&
						  Number.isFinite(phitArr[idx]) &&
						  phitArr[idx] >= 0
						? phitArr[idx]
						: null;
			const permVal = sampled !== undefined ? sampled.perm : normPerm(permArr[idx]);
			const flag = flagAtIdx(idx);
			const belowPermFloor =
				ck !== null &&
				permVal !== null &&
				(ck < PERM_LOG_FLOOR_MD || permVal < PERM_LOG_FLOOR_MD);

			const errPhie = cp !== null && phieVal !== null ? phieVal - cp : null;
			const absErrPhie = errPhie !== null ? Math.abs(errPhie) : null;
			const relErrPhie =
				errPhie !== null && cp !== null && cp > 1e-4 ? (errPhie / cp) * 100 : null;

			const errPhit = cp !== null && phitVal !== null ? phitVal - cp : null;
			const absErrPhit = errPhit !== null ? Math.abs(errPhit) : null;
			const relErrPhit =
				errPhit !== null && cp !== null && cp > 1e-4 ? (errPhit / cp) * 100 : null;

			const errPerm = ck !== null && permVal !== null ? permVal - ck : null;
			const log10ErrPerm =
				ck !== null && permVal !== null ? Math.log10(permVal) - Math.log10(ck) : null;
			const absLog10ErrPerm = log10ErrPerm !== null ? Math.abs(log10ErrPerm) : null;
			const factorPerm = ck !== null && permVal !== null ? permVal / ck : null;
			const shiftM = Number((plugDepth - rawD).toFixed(3));

			rows.push({
				DEPTH: Number(plugDepth.toFixed(2)),
				PLUG_DEPTH: plugDepth,
				RAW_DEPTH: Number(rawD.toFixed(2)),
				SHIFT_M: shiftM,
				OVERBURDEN_CORRECTED: overburdenCorrected,
				SAMPLE: sampleName,
				ZONE: resolveZone(idx, plugDepth),
				FLAG: flag,
				BELOW_PERM_FLOOR: belowPermFloor,
				CPORE: cp,
				PHIE: phieVal,
				ERR_PHIE: errPhie,
				ABS_ERR_PHIE: absErrPhie,
				REL_ERR_PHIE: relErrPhie,
				PHIT: phitVal,
				ERR_PHIT: errPhit,
				ABS_ERR_PHIT: absErrPhit,
				REL_ERR_PHIT: relErrPhit,
				CPERM: ck,
				CGD: cgd,
				PERM: permVal,
				ERR_PERM: errPerm,
				LOG10_ERR_PERM: log10ErrPerm,
				ABS_LOG10_ERR_PERM: absLog10ErrPerm,
				FACTOR_PERM: factorPerm,
				logIndex: idx
			});
		};

		const cfgOverburden = Boolean(this.config?.core_corrected);

		// Union discrete coreSamples (exact plug depths + sample IDs + live depth shifts)
		// with any uncovered LAS-imported CPORE/CPERM curve plugs so adding a partial
		// SCAL or RCA subset never drops LAS core points from calibration QC.
		const coveredCalibPoro = new Set<number>();
		const coveredCalibPerm = new Set<number>();
		const coveredCalibCgd = new Set<number>();
		if (this.coreSamples.length > 0 && dept.length > 0) {
			const sortedPlugs = this.coreSamples
				.map((s, sIdx) => ({ s, sIdx, sd: Number(s.depth ?? s.DEPTH) }))
				.filter((item) => Number.isFinite(item.sd))
				.sort((a, b) => a.sd - b.sd);

			for (const { s, sIdx, sd } of sortedPlugs) {
				const sp = normPoro(Number(s.porosity ?? s.CPORE ?? s.poro));
				const sk = normPerm(Number(s.permeability ?? s.CPERM ?? s.perm));
				const scgd = readSampleGrainDensity(s);
				if (sp === null && sk === null && scgd === null) continue;

				const phieSample = sampleLogCurveAtDepth(dept, phieArr, sd, {
					toleranceM: 0.5,
					mode: 'linear',
					isExcludedAt: isFlaggedAt,
					minValue: 0
				});
				const bestIdx = phieSample.nearestIdx;
				if (bestIdx < 0 || !visibleSet.has(bestIdx)) continue;
				if (sp !== null) coveredCalibPoro.add(bestIdx);
				if (sk !== null) coveredCalibPerm.add(bestIdx);
				if (scgd !== null) coveredCalibCgd.add(bestIdx);
				if (flagAtIdx(bestIdx) === 'coal') continue;

				const phitSample = sampleLogCurveAtDepth(dept, phitArr, sd, {
					toleranceM: 0.5,
					mode: 'linear',
					isExcludedAt: isFlaggedAt,
					minValue: 0
				});
				const permSample = sampleLogCurveAtDepth(dept, permArr, sd, {
					toleranceM: 0.5,
					mode: 'log10',
					isExcludedAt: isFlaggedAt
				});

				const rawD = Number.isFinite(Number(s.raw_depth)) ? Number(s.raw_depth) : sd;
				const obCorr = Boolean(
					s.porosity_res != null ||
						s.porosity_amb != null ||
						s.CPORE_AMB != null ||
						cfgOverburden
				);
				buildRow(
					bestIdx,
					sd,
					rawD,
					String(s.sample_name ?? s.Sample ?? `Plug-${sIdx + 1}`),
					sp,
					sk,
					obCorr,
					{
						phie: phieSample.value,
						phit: phitSample.value,
						perm: permSample.value
					},
					scgd
				);
			}
		}
		if (dept.length > 0 && (cporeArr.length > 0 || cpermArr.length > 0 || cgdArr.length > 0)) {
			let autoSampleCounter = 1;
			for (const idx of indices) {
				const d = dept[idx];
				if (!Number.isFinite(d)) continue;
				if (flagAtIdx(idx) === 'coal') continue;

				const cp = coveredCalibPoro.has(idx) ? null : normPoro(cporeArr[idx]);
				const ck = coveredCalibPerm.has(idx) ? null : normPerm(cpermArr[idx]);
				const cgd = coveredCalibCgd.has(idx) ? null : normGrainDensity(cgdArr[idx]);
				if (cp === null && ck === null && cgd === null) continue;

				buildRow(
					idx,
					d,
					d,
					`C-${autoSampleCounter++}`,
					cp,
					ck,
					Boolean(this.curves['CPORE_AMB'] || cfgOverburden),
					undefined,
					cgd
				);
			}
			if (coveredCalibPoro.size > 0 || coveredCalibPerm.size > 0 || coveredCalibCgd.size > 0) {
				rows.sort((a, b) => a.DEPTH - b.DEPTH);
			}
		}

		// Compute Porosity (PHIE vs CPORE and PHIT vs CPORE) parity stats (excluding badhole/coal)
		const poroPhie = computePoroParityStats(
			rows
				.filter((r) => r.CPORE !== null && r.PHIE !== null)
				.map((r) => ({ core: r.CPORE!, pred: r.PHIE!, flagged: r.FLAG !== 'normal' })),
			'PHIE'
		);
		const poroPhit = computePoroParityStats(
			rows
				.filter((r) => r.CPORE !== null && r.PHIT !== null)
				.map((r) => ({ core: r.CPORE!, pred: r.PHIT!, flagged: r.FLAG !== 'normal' })),
			'PHIT'
		);
		let activePoroCurve: 'PHIE' | 'PHIT' = workbench.corePoroCurve;
		let poroFallbackUsed = false;
		if (activePoroCurve === 'PHIE' && poroPhie.totalCount === 0 && poroPhit.totalCount > 0) {
			activePoroCurve = 'PHIT';
			poroFallbackUsed = true;
		} else if (activePoroCurve === 'PHIT' && poroPhit.totalCount === 0 && poroPhie.totalCount > 0) {
			activePoroCurve = 'PHIE';
			poroFallbackUsed = true;
		}
		const poroStats = activePoroCurve === 'PHIE' ? poroPhie : poroPhit;

		// Compute Permeability (PERM vs CPERM) parity stats (excluding badhole/coal and <0.001 mD floor)
		const permStats = computePermParityStats(
			rows
				.filter((r) => r.CPERM !== null && r.PERM !== null)
				.map((r) => ({ core: r.CPERM!, pred: r.PERM!, flagged: r.FLAG !== 'normal' }))
		);

		return {
			rows,
			poro: poroStats,
			poroPhie,
			poroPhit,
			activePoroCurve,
			poroFallbackUsed,
			hasPhie: poroPhie.totalCount > 0,
			hasPhit: poroPhit.totalCount > 0,
			perm: permStats
		};
	});

	/**
	 * Baseline unshifted core-to-log parity metrics (evaluated at raw driller's depths)
	 * so CoreDepthShiftPanel can display live before -> after RMSE / CCC deltas.
	 */
	coreBaselineComparison = $derived.by(() => {
		const dept = this.deptCurve;
		const plugs = this.baseCorePlugs;
		if (dept.length === 0 || plugs.length === 0) {
			return {
				poroPhie: computePoroParityStats([], 'PHIE'),
				poroPhit: computePoroParityStats([], 'PHIT'),
				perm: computePermParityStats([])
			};
		}
		const phieArr = this.phieCurve;
		const phitArr = this.phitCurve;
		const permArr = this.permCurve;
		const vcoalArr = this.vcoalCurve;
		const sampleFlags = resolveSampleFlags(this.curves, workbench.lithoParams);
		const visibleSet = new Set(this.visibleIndices);

		const flagAtIdx = (idx: number): SampleFlagKind => {
			if (Number.isFinite(vcoalArr[idx]) && vcoalArr[idx] >= 0.5) return 'coal';
			return classifySampleFlag(sampleFlags, idx);
		};
		const isFlaggedAt = (idx: number): boolean => flagAtIdx(idx) !== 'normal';

		const phiePairs: Array<{ core: number; pred: number; flagged: boolean }> = [];
		const phitPairs: Array<{ core: number; pred: number; flagged: boolean }> = [];
		const permPairs: Array<{ core: number; pred: number; flagged: boolean }> = [];

		for (const p of plugs) {
			const rd = p.raw_depth;
			if (!Number.isFinite(rd)) continue;
			const phieS = sampleLogCurveAtDepth(dept, phieArr, rd, {
				toleranceM: 0.5,
				mode: 'linear',
				isExcludedAt: isFlaggedAt,
				minValue: 0
			});
			const bestIdx = phieS.nearestIdx;
			if (bestIdx < 0 || !visibleSet.has(bestIdx)) continue;
			const flag = flagAtIdx(bestIdx);
			if (flag === 'coal') continue;
			const flagged = flag !== 'normal';

			if (p.porosity !== null) {
				if (phieS.value !== null) {
					phiePairs.push({ core: p.porosity, pred: phieS.value, flagged });
				}
				const phitS = sampleLogCurveAtDepth(dept, phitArr, rd, {
					toleranceM: 0.5,
					mode: 'linear',
					isExcludedAt: isFlaggedAt,
					minValue: 0
				});
				if (phitS.value !== null) {
					phitPairs.push({ core: p.porosity, pred: phitS.value, flagged });
				}
			}
			if (p.permeability !== null && p.permeability > 0) {
				const permS = sampleLogCurveAtDepth(dept, permArr, rd, {
					toleranceM: 0.5,
					mode: 'log10',
					isExcludedAt: isFlaggedAt
				});
				if (permS.value !== null && permS.value > 0) {
					permPairs.push({ core: p.permeability, pred: permS.value, flagged });
				}
			}
		}

		return {
			poroPhie: computePoroParityStats(phiePairs, 'PHIE'),
			poroPhit: computePoroParityStats(phitPairs, 'PHIT'),
			perm: computePermParityStats(permPairs)
		};
	});

	// Pre-computed geometric VSH_DN rows across visible depths (cached across GR Clean / GR Clay slider scrubs
	// and across CPORE/CPERM core depth shifts because it only reads fine-grained curve selectors).
	private vshDnBaseRows = $derived.by(() => {
		const dept = this.deptCurve;
		const lp = workbench.lithoParams;
		const grArr = selectedGamma(lp, this.curves);
		const useHc = lp.logCorrectionMode === 'hc' && (lp.enableHcCorrection || lp.useHcCorrected);
		const nphiHc = this.nphiHcCurve;
		const rhobHc = this.rhobHcCurve;
		const hasHcCorrectedCurves = Boolean(
			useHc &&
			nphiHc.length > 0 &&
			nphiHc.some((v) => Number.isFinite(v)) &&
			rhobHc.length > 0 &&
			rhobHc.some((v) => Number.isFinite(v))
		);
		const nphiArr = hasHcCorrectedCurves ? nphiHc : this.nphiCurve;
		const rhobArr = hasHcCorrectedCurves ? rhobHc : this.rhobCurve;
		const badholeArr = this.badholeCurve;
		const coalArr = this.vcoalCurve;
		const hasExplicitCoal = coalArr.length > 0 && coalArr.some((v) => Number.isFinite(v));
		const rtArr =
			this.curves['RT'] ??
			this.curves['ILD'] ??
			this.curves['LLD'] ??
			this.curves['RESD'] ??
			this.curves['RDEP'] ??
			[];
		const drhoArr = this.curves['DRHO'] ?? this.curves['HDRA'] ?? this.curves['DCOR'] ?? [];
		const dcaliArr = this.curves['DCALI'] ?? [];
		const hcFlagArr = this.hcFlagCurve;
		const swArr = this.swCurve;
		const sortedTops = [...this.tops].sort((a, b) => a.depth - b.depth);
		const indices = this.visibleIndices;

		const resolveZone = (idx: number, d: number): string => {
			const zCol = this.zonesColumn[idx];
			if (zCol) return zCol;
			for (let t = sortedTops.length - 1; t >= 0; t--) {
				if (d >= sortedTops[t].depth) return sortedTops[t].name;
			}
			return 'ALL';
		};

		const A: [number, number] = [lp.drySandNphi, lp.drySandRhob];
		const B: [number, number] = [lp.drySiltNphi, lp.drySiltRhob];
		const C: [number, number] = [lp.dryClayNphi, lp.dryClayRhob];
		const D: [number, number] = [lp.fluidNphi, lp.fluidRhob];

		const rockLen = Math.max(1e-6, Math.hypot(A[0] - C[0], A[1] - C[1]));
		const xdiff0 = A[0] - C[0];
		const ydiff0 = A[1] - C[1];
		const d0 = A[0] * C[1] - A[1] * C[0];
		const isSandShale = lp.model === 'sand_shale' || lp.model === 'vsh_nd';
		let resLen = rockLen;
		let resRatio = 0.5;
		let nonResLen = rockLen * 0.5;
		const siltClayRatio = 0.25;

		if (!isSandShale) {
			const xdiff1 = D[0] - B[0];
			const ydiff1 = D[1] - B[1];
			const d1 = D[0] * B[1] - D[1] * B[0];
			const resDiv = xdiff0 * ydiff1 - xdiff1 * ydiff0;
			if (Math.abs(resDiv) < 1e-12) {
				throw new Error(
					'Cannot calculate live VSH preview: fluid-silt line does not intersect the sand-clay line'
				);
			}
			const resIntersectionX = (d0 * xdiff1 - d1 * xdiff0) / resDiv;
			const resIntersectionY = (d0 * ydiff1 - d1 * ydiff0) / resDiv;
			resLen = Math.hypot(A[0] - resIntersectionX, A[1] - resIntersectionY);
			resRatio = Math.max(0.05, Math.min(0.95, resLen / rockLen));
			nonResLen = Math.max(1e-6, rockLen * (1 - resRatio));
		}

		const shaleCut = workbench.vshShaleCutoff;
		const sandCut = workbench.vshSandCutoff;
		const enableCoalFlagging = lp.enableCoalFlagging;
		const coalRhobMax = lp.coalRhobMax;
		const coalNphiMin = lp.coalNphiMin;

		const baseRows: Array<{
			DEPTH: number;
			ZONE: string;
			GR: number;
			NPHI: number;
			RHOB: number;
			VSH_DN: number;
			REGIME: 'clean_shale' | 'clean_sand' | 'transition' | 'excluded';
			REGIME_LABEL: string;
			logIndex: number;
		}> = [];

		for (const idx of indices) {
			const d = dept[idx];
			const gr = grArr[idx];
			const nphi = nphiArr[idx];
			const rhob = rhobArr[idx];
			if (
				!Number.isFinite(d) ||
				!Number.isFinite(gr) ||
				!Number.isFinite(nphi) ||
				!Number.isFinite(rhob)
			) {
				continue;
			}

			// Compute VSH_DN anchored at C (dry clay point) along rock line C -> B -> A
			const xdiff1 = D[0] - nphi;
			const ydiff1 = D[1] - rhob;
			const div = xdiff0 * ydiff1 - xdiff1 * ydiff0;
			if (Math.abs(div) < 1e-12) continue;

			const d1 = D[0] * rhob - D[1] * nphi;
			const varX = (d0 * xdiff1 - d1 * xdiff0) / div;
			const varY = (d0 * ydiff1 - d1 * ydiff0) / div;
			const dxCa = A[0] - C[0];
			const dyCa = A[1] - C[1];
			const rayDot = (nphi - D[0]) * (varX - D[0]) + (rhob - D[1]) * (varY - D[1]);
			const projRay = ((varX - C[0]) * dxCa + (varY - C[1]) * dyCa) / rockLen;
			const projOrtho = ((nphi - C[0]) * dxCa + (rhob - C[1]) * dyCa) / rockLen;
			const projLen = Number.isFinite(projRay) && rayDot >= 0 ? projRay : projOrtho;
			const projClamped = Math.max(0.0, Math.min(rockLen, projLen));
			const ptRatio = projClamped / rockLen;

			const vshDnRaw = isSandShale
				? 1.0 - ptRatio
				: (ptRatio >= 1.0 - resRatio
					? (rockLen - projClamped) / resLen
					: 1.0);
			const vshDn = Math.round(Math.max(0.0, Math.min(1.0, vshDnRaw)) * 10000) / 10000;

			const isBadhole = Number.isFinite(badholeArr[idx]) && badholeArr[idx] >= 0.5;
			let isCoal = Number.isFinite(coalArr[idx]) && coalArr[idx] >= 0.5;
			if (!hasExplicitCoal && enableCoalFlagging && rhob <= coalRhobMax && nphi >= coalNphiMin) {
				const rtVal = rtArr[idx];
				const drhoVal = drhoArr[idx];
				const dcaliVal = dcaliArr[idx];
				const isWash =
					(lp.coalExcludeWashout ?? true) &&
					((Number.isFinite(dcaliVal) && dcaliVal >= (lp.coalWashoutDcali ?? 1.5)) ||
						(Number.isFinite(drhoVal) && Math.abs(drhoVal) >= (lp.coalDrhoMax ?? 0.15)) ||
						isBadhole);
				const grFail = (lp.coalUseGrGuard ?? true) && gr > (lp.coalGrMax ?? 85);
				const rtFail =
					(lp.coalUseRtGuard ?? true) &&
					Number.isFinite(rtVal) &&
					rtVal > 0 &&
					rtVal < (lp.coalRtMin ?? 5.0);
				if (!isWash && !grFail && !rtFail) {
					isCoal = true;
				}
			}
			const isHcUncompensated =
				!hasHcCorrectedCurves &&
				((Number.isFinite(hcFlagArr[idx]) && hcFlagArr[idx] >= 0.5) ||
					(Number.isFinite(swArr[idx]) && swArr[idx] < 0.65) ||
					(nphi < 0.02 && rhob < 2.3));

			let regime: 'clean_shale' | 'clean_sand' | 'transition' | 'excluded';
			let regimeLabel: string;
			if (isBadhole || isCoal) {
				regime = 'excluded';
				regimeLabel = isCoal ? 'Coal (Excluded)' : 'Badhole (Excluded)';
			} else if (vshDn >= shaleCut) {
				regime = 'clean_shale';
				regimeLabel = 'Clean Shale';
			} else if (vshDn <= sandCut) {
				if (isHcUncompensated) {
					regime = 'excluded';
					regimeLabel = 'HC Sand (Excluded)';
				} else {
					regime = 'clean_sand';
					regimeLabel = 'Clean Water Sand';
				}
			} else {
				regime = 'transition';
				regimeLabel = 'Silty / Transition';
			}

			baseRows.push({
				DEPTH: Math.round(d * 100) / 100,
				ZONE: resolveZone(idx, d),
				GR: Math.round(gr * 100) / 100,
				NPHI: Math.round(nphi * 10000) / 10000,
				RHOB: Math.round(rhob * 10000) / 10000,
				VSH_DN: vshDn,
				REGIME: regime,
				REGIME_LABEL: regimeLabel,
				logIndex: idx
			});
		}

		return baseRows;
	});

	vshComparison = $derived.by(() => {
		const baseRows = this.vshDnBaseRows;
		const lp = workbench.lithoParams;
		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const tvdArr =
			this.curves['TVD'] ?? this.curves['TVDSS'] ?? this.curves['TVD_SS'] ?? undefined;
		const { cleanLine, shaleLine, transforms: ivTransforms } = evaluateGammaBaselines(
			lp,
			dept,
			tvdArr
		);
		const activeTransform: VshGrTransform = lp.vshGrTransform ?? 'linear';
		const rhoShale = Number.isFinite(lp.vshGrRhoShale) ? lp.vshGrRhoShale : 2.65;
		const compositeMode = lp.vshGrCompositeMode ?? 'none';
		const scope = workbench.vshCalibScope;
		const brushed = scope === 'brushed' ? workbench.brushedDepthIndices : null;

		const coreClayCurveName = [
			'VCLAY_CORE',
			'VSH_CORE',
			'XRD_CLAY',
			'CLAY_VOL',
			'CLAY_CORE'
		].find((c) => Array.isArray(this.curves[c]) && this.curves[c].some(Number.isFinite));
		const coreClayArr = coreClayCurveName ? this.curves[coreClayCurveName] : null;
		const badholeArr = this.curves['BADHOLE'] ?? [];
		const coalArr = this.curves['COAL_FLAG'] ?? [];
		const hcFlagArr = this.curves['HC_FLAG'] ?? [];

		const rows = baseRows.map((b) => {
			const idx = b.logIndex;
			const cVal = Number.isFinite(cleanLine[idx]) ? cleanLine[idx] : gammaEndpoints(lp).clean;
			const sVal = Number.isFinite(shaleLine[idx]) ? shaleLine[idx] : gammaEndpoints(lp).shale;
			const span = Math.abs(sVal - cVal) > 1e-4 ? sVal - cVal : 100.0;
			const igr = Math.max(0.0, Math.min(1.0, (b.GR - cVal) / span));
			const rowTr: VshGrTransform = ivTransforms[idx] ?? activeTransform;
			let vshGrRaw =
				lp.gammaSource === 'sp'
					? igr
					: applyVshGrTransform(igr, rowTr, b.RHOB, rhoShale);
			if (compositeMode === 'min_gr_dn' && Number.isFinite(b.VSH_DN)) {
				const isBh = Number.isFinite(badholeArr[idx]) && badholeArr[idx] > 0.5;
				const isCoal = Number.isFinite(coalArr[idx]) && coalArr[idx] > 0.5;
				const isHc = Number.isFinite(hcFlagArr[idx]) && hcFlagArr[idx] > 0.5;
				const phidEst = (2.65 - b.RHOB) / 1.65;
				const gasXover = phidEst - b.NPHI > 0.06;
				if (!isBh && !isCoal && !isHc && !gasXover) {
					vshGrRaw = Math.min(vshGrRaw, b.VSH_DN);
				}
			}
			const vshGr = Math.round(Math.max(0.0, Math.min(1.0, vshGrRaw)) * 10000) / 10000;
			const errVsh = Math.round((vshGr - b.VSH_DN) * 10000) / 10000;
			const rawCore = coreClayArr ? coreClayArr[idx] : Number.NaN;
			const coreClay =
				Number.isFinite(rawCore) && rawCore >= 0
					? rawCore > 1.0 && rawCore <= 100.0
						? rawCore / 100.0
						: Math.min(1.0, rawCore)
					: null;
			return {
				...b,
				IGR: Math.round(igr * 10000) / 10000,
				GR_CLEAN: Math.round(cVal * 100) / 100,
				GR_SHALE: Math.round(sVal * 100) / 100,
				VSH_GR: vshGr,
				ERR_VSH: errVsh,
				ABS_ERR_VSH: Math.abs(errVsh),
				CORE_VCLAY: coreClay
			};
		});

		const computeRegimeStats = (subset: typeof rows) => {
			const n = subset.length;
			const st = {
				count: n,
				mean_gr: null as number | null,
				mean_vsh_dn: null as number | null,
				mean_vsh_gr: null as number | null,
				rmse: null as number | null,
				unbiased_rmse: null as number | null,
				mae: null as number | null,
				bias: null as number | null,
				bias_mse_pct: null as number | null,
				r2: null as number | null,
				ccc: null as number | null,
				pearson_r: null as number | null,
				pearson_r2: null as number | null,
				std_ref: null as number | null,
				narrow_range: false,
				within_10pu_pct: null as number | null,
				slope: 1.0,
				intercept: 0.0
			};
			if (n === 0) return st;

			let sumGr = 0;
			let sumDn = 0;
			let sumGrVsh = 0;
			let sqSum = 0;
			let absSum = 0;
			let biasSum = 0;
			let within10 = 0;

			for (const r of subset) {
				sumGr += r.GR;
				sumDn += r.VSH_DN;
				sumGrVsh += r.VSH_GR;
				sqSum += r.ERR_VSH * r.ERR_VSH;
				absSum += r.ABS_ERR_VSH;
				biasSum += r.ERR_VSH;
				if (r.ABS_ERR_VSH <= 0.1) within10++;
			}

			const meanDn = sumDn / n;
			const meanGrVsh = sumGrVsh / n;
			const mse = sqSum / n;
			const biasRaw = biasSum / n;
			st.mean_gr = Number((sumGr / n).toFixed(1));
			st.mean_vsh_dn = Number(meanDn.toFixed(3));
			st.mean_vsh_gr = Number(meanGrVsh.toFixed(3));
			st.rmse = Number(Math.sqrt(mse).toFixed(4));
			st.unbiased_rmse = Number(Math.sqrt(Math.max(0, mse - biasRaw * biasRaw)).toFixed(4));
			st.mae = Number((absSum / n).toFixed(4));
			st.bias = Number(biasRaw.toFixed(4));
			st.bias_mse_pct = mse > 1e-12 ? Math.round((biasRaw * biasRaw * 100) / mse) : 0;
			st.within_10pu_pct = Number(((within10 / n) * 100).toFixed(1));

			if (n > 1) {
				const ag = computeAgreementStats(
					subset.map((r) => r.VSH_DN),
					subset.map((r) => r.VSH_GR)
				);
				st.r2 = ag.r2;
				st.ccc = ag.ccc;
				st.pearson_r = ag.pearson_r;
				st.pearson_r2 = ag.pearson_r2;
				st.std_ref = Number(ag.stdX.toFixed(3));
				st.narrow_range = ag.stdX < VSH_NARROW_STD_THRESHOLD;
				st.slope = Number(ag.slope.toFixed(3));
				st.intercept = Number(ag.intercept.toFixed(3));
			}
			return st;
		};

		const shaleRows = rows.filter((r) => r.REGIME === 'clean_shale');
		const sandRows = rows.filter((r) => r.REGIME === 'clean_sand');
		const goodHoleRows = rows.filter((r) => r.REGIME !== 'excluded');
		const brushedRows =
			brushed && brushed.size > 0 ? rows.filter((r) => brushed.has(r.logIndex)) : [];

		let activeRows: typeof rows;
		if (scope === 'brushed' && brushedRows.length > 0) {
			activeRows = brushedRows;
		} else if (scope === 'shale_only') {
			activeRows = shaleRows.length > 0 ? shaleRows : goodHoleRows;
		} else if (scope === 'shale_sand') {
			const combined = rows.filter(
				(r) => r.REGIME === 'clean_shale' || r.REGIME === 'clean_sand'
			);
			activeRows = combined.length > 0 ? combined : goodHoleRows;
		} else {
			activeRows = goodHoleRows;
		}

		// Compare all candidate nonlinear transforms on active rows using current IGR baselines
		const transformMatrix = VSH_GR_TRANSFORM_OPTIONS.map((opt) => {
			if (activeRows.length === 0) {
				return {
					value: opt.value,
					label: opt.shortLabel,
					rmse: null as number | null,
					bias: null as number | null,
					ccc: null as number | null
				};
			}
			let sq = 0;
			let bs = 0;
			const preds: number[] = [];
			const refs: number[] = [];
			for (const r of activeRows) {
				const pred = applyVshGrTransform(r.IGR, opt.value, r.RHOB, rhoShale);
				const diff = pred - r.VSH_DN;
				sq += diff * diff;
				bs += diff;
				preds.push(pred);
				refs.push(r.VSH_DN);
			}
			const ag = activeRows.length > 1 ? computeAgreementStats(refs, preds) : null;
			return {
				value: opt.value,
				label: opt.shortLabel,
				rmse: Number(Math.sqrt(sq / activeRows.length).toFixed(4)),
				bias: Number((bs / activeRows.length).toFixed(3)),
				ccc: ag?.ccc ?? null
			};
		});

		const coreRows = rows.filter((r) => r.CORE_VCLAY !== null);
		let coreParity: {
			curveName: string | null;
			count: number;
			rmse: number | null;
			bias: number | null;
		} = { curveName: coreClayCurveName ?? null, count: coreRows.length, rmse: null, bias: null };
		if (coreRows.length > 0) {
			let sq = 0;
			let bs = 0;
			for (const r of coreRows) {
				const diff = r.VSH_GR - (r.CORE_VCLAY as number);
				sq += diff * diff;
				bs += diff;
			}
			coreParity = {
				curveName: coreClayCurveName ?? null,
				count: coreRows.length,
				rmse: Number(Math.sqrt(sq / coreRows.length).toFixed(4)),
				bias: Number((bs / coreRows.length).toFixed(3))
			};
		}

		return {
			rows,
			activeRows,
			active: computeRegimeStats(activeRows),
			shale: computeRegimeStats(shaleRows),
			sand: computeRegimeStats(sandRows),
			allGood: computeRegimeStats(goodHoleRows),
			transformMatrix,
			coreParity
		};
	});

	private getLocalStorageFocusKey(projectId: string | number, wellName: string): string {
		return `qpp_well_focus_${projectId}_${wellName}`;
	}

	cancelPendingWellLoadTask() {
		const pending = this._activeWellLoadTask;
		if (!pending) return;
		if (pending.fallbackTimer) {
			clearTimeout(pending.fallbackTimer);
		}
		this._activeWellLoadTask = null;
		this.isRenderingPlot = false;
		appStatus.endTask(pending.taskId, { silent: true });
	}

	completeWellRenderStatus(generation?: number) {
		const pending = this._activeWellLoadTask;
		if (!pending) {
			this.isRenderingPlot = false;
			return;
		}
		if (generation !== undefined && pending.generation !== generation) {
			return;
		}
		if (pending.fallbackTimer) {
			clearTimeout(pending.fallbackTimer);
		}
		this._activeWellLoadTask = null;
		this.isRenderingPlot = false;
		appStatus.endTask(pending.taskId, {
			level: 'success',
			message: `Loaded well ${pending.wellName}`,
			detail: pending.detail
		});
	}

	/** Load measured SCAL relative permeability rows for the active well. */
	async loadScalKr(projectId: string | number, wellName: string) {
		if (!projectId || !wellName) return;
		const gen = this.wellLoadGeneration;
		try {
			const res = await getJson<{
				scal_kr?: Record<string, any>[];
				qc?: KrTestQc[];
				conditions?: Record<string, any>[];
			}>(
				`/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/wells/${encodeURIComponent(wellName)}/scal_kr`
			);
			if (gen !== this.wellLoadGeneration) return;
			this.applyScalKrResponse({
				scal_kr: res.scal_kr || [],
				qc: res.qc || [],
				conditions: res.conditions || []
			});
		} catch {
			if (gen === this.wellLoadGeneration) {
				this.scalKr = [];
				this.scalKrQc = [];
				this.scalKrConditions = [];
			}
		}
	}

	/** Load measured SCAL relative permeability rows and conditions for every well in the project. */
	async loadProjectScalKr(projectId: string | number) {
		if (!projectId) return;
		try {
			const res = await getJson<{
				scal_kr?: Record<string, any>[];
				qc?: KrTestQc[];
				conditions?: Record<string, any>[];
			}>(`/quick_pp/database/projects/${encodeURIComponent(String(projectId))}/scal_kr`);
			this.projectScalKr = res.scal_kr || [];
			this.projectScalKrQc = res.qc || [];
			this.projectScalKrConditions = res.conditions || [];
		} catch {
			this.projectScalKr = [];
			this.projectScalKrQc = [];
			this.projectScalKrConditions = [];
		}
	}

	async loadWellBundle(projectId: string | number, wellName: string) {
		if (!projectId || !wellName) return;
		const gen = ++this.wellLoadGeneration;
		workbench.qaqcTrimPreviewBands = [];
		this.porosityComparison = null;
		this.permeabilityComparison = null;
		this.porosityComparisonError = null;
		this.permeabilityComparisonError = null;
		this.ressumCutoffsSensitivity = null;
		this.cancelPendingWellLoadTask();
		this.isLoading = true;
		this.lastError = null;
		const taskId = appStatus.startTask(
			`Loading well ${wellName}...`,
			'Fetching log curves & ancillary data'
		);
		try {
			const { data, error } = await api.GET(
				'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/bundle',
				{
					params: {
						path: { project_id: projectId, well_name: wellName }
					}
				}
			);
			if (gen !== this.wellLoadGeneration) {
				appStatus.endTask(taskId, { silent: true });
				return;
			}
			if (error || !data) {
				throw new Error(String((error as any)?.detail ?? 'Failed to load well bundle'));
			}

			appStatus.updateTask(taskId, {
				label: `Preparing well data (${wellName})...`,
				detail: 'Parsing log curves & ancillary tables'
			});

			const numericCurves: Record<string, number[]> = {};
			const origCopy: Record<string, number[]> = {};
			const committedCopy: Record<string, number[]> = {};
			let zCol: (string | null)[] = [];

			for (const [col, arr] of Object.entries(data.curves || {})) {
				if (col === 'ZONES') {
					zCol = (arr || []).map((v) =>
						v !== null && v !== undefined ? String(v) : null
					);
					continue;
				}
				if (col === 'WELL_NAME') continue;
				if (col === 'FLUID_TYPE') {
					const strMapped = (arr || []).map((v) =>
						v !== null && v !== undefined && String(v).trim() !== '' && String(v) !== 'NaN'
							? String(v)
							: null
					);
					numericCurves[col] = strMapped as any;
					origCopy[col] = [...strMapped] as any;
					committedCopy[col] = [...strMapped] as any;
					continue;
				}
				const mapped = (arr || []).map((v) =>
					typeof v === 'number' && Number.isFinite(v) ? v : Number.NaN
				);
				numericCurves[col] = mapped;
				origCopy[col] = [...mapped];
				committedCopy[col] = [...mapped];
			}
			for (const col of Object.keys(numericCurves)) {
				if (!col.endsWith('_ORI') && numericCurves[`${col}_ORI`]) {
					origCopy[col] = [...numericCurves[`${col}_ORI`]];
				}
			}
			if (numericCurves['DEPTH'] && !numericCurves['DEPT']) {
				numericCurves['DEPT'] = numericCurves['DEPTH'];
				origCopy['DEPT'] = [...numericCurves['DEPTH']];
				committedCopy['DEPT'] = [...numericCurves['DEPTH']];
			}

			// If a curve ends with '.' (common in LAS files with blank units, e.g. POTA.), also map the clean name
			for (const col of Object.keys(numericCurves)) {
				if (col.endsWith('.')) {
					const clean = col.replace(/\.+$/, '').trim();
					if (clean && !numericCurves[clean]) {
						numericCurves[clean] = numericCurves[col];
						origCopy[clean] = origCopy[col];
						committedCopy[clean] = committedCopy[col];
					}
				}
			}

			// Detect carbonate / multi-mineral curves on well load and clean up legacy duplicate VSAND==VCALC / VSILT==VDOLO
			// without misclassifying clastic tight-cement streaks (TIGHT_FLAG) or matching zeros across depth filters.
			const lithoSanitize = sanitizeLoadedLithologyCurves(
				numericCurves,
				data.config?.litho_model_key,
				workbench.lithoParams.model
			);
			for (const [col, cleanedArr] of Object.entries(lithoSanitize.zeroedCurves)) {
				numericCurves[col] = cleanedArr;
				origCopy[col] = [...cleanedArr];
				committedCopy[col] = [...cleanedArr];
			}
			if (lithoSanitize.inferredModel === 'carbonate') {
				workbench.lithoParams.model = 'carbonate';
				if (lithoSanitize.carbonateModel) {
					workbench.lithoParams.carbonateModel = lithoSanitize.carbonateModel;
				}
				if (lithoSanitize.carbonateType) {
					workbench.lithoParams.carbonateType = lithoSanitize.carbonateType;
				}
			} else if (lithoSanitize.inferredModel === 'multi_mineral') {
				workbench.lithoParams.model = 'multi_mineral';
				if (lithoSanitize.detectedMinerals && lithoSanitize.detectedMinerals.length > 0) {
					workbench.lithoParams.minerals = lithoSanitize.detectedMinerals;
				}
			} else if (lithoSanitize.inferredModel === 'ssc') {
				workbench.lithoParams.model = 'ssc';
			}

			const rawCoreList = (data.core_samples || []).map((s: any) => ({
				...s,
				raw_depth: Number(s.raw_depth ?? s.depth ?? s.DEPTH)
			}));

			// Clean up any legacy merge_asof duplicate core values across consecutive log rows
			// jointly as an intact (CPORE, CPERM) plug pair before overlaying discrete core_samples
			const baseDeptGrid = numericCurves['DEPT'] ?? numericCurves['DEPTH'] ?? [];
			if (baseDeptGrid.length > 1) {
				const cpArr = numericCurves['CPORE'];
				const ckArr = numericCurves['CPERM'];
				const hasCp = Boolean(cpArr && cpArr.length === baseDeptGrid.length);
				const hasCk = Boolean(ckArr && ckArr.length === baseDeptGrid.length);
				if (hasCp || hasCk) {
					const cpClean = hasCp
						? [...cpArr]
						: new Array(baseDeptGrid.length).fill(Number.NaN);
					const ckClean = hasCk
						? [...ckArr]
						: new Array(baseDeptGrid.length).fill(Number.NaN);
					let modified = false;
					const sameValOrBothNan = (a: number, b: number): boolean => {
						const aFin = Number.isFinite(a);
						const bFin = Number.isFinite(b);
						if (!aFin && !bFin) return true;
						if (aFin !== bFin) return false;
						return Math.abs(a - b) <= 1e-6;
					};
					let i = 0;
					while (i < baseDeptGrid.length) {
						if (!Number.isFinite(cpClean[i]) && !Number.isFinite(ckClean[i])) {
							i++;
							continue;
						}
						let j = i + 1;
						while (
							j < baseDeptGrid.length &&
							(Number.isFinite(cpClean[j]) || Number.isFinite(ckClean[j])) &&
							sameValOrBothNan(cpClean[j], cpClean[i]) &&
							sameValOrBothNan(ckClean[j], ckClean[i]) &&
							Math.abs(baseDeptGrid[j] - baseDeptGrid[j - 1]) <= 0.35
						) {
							j++;
						}
						const runLen = j - i;
						if (runLen >= 2 && runLen <= 4) {
							const keepIdx = i + Math.floor(runLen / 2);
							for (let k = i; k < j; k++) {
								if (k !== keepIdx) {
									cpClean[k] = Number.NaN;
									ckClean[k] = Number.NaN;
									modified = true;
								}
							}
						}
						i = j;
					}
					if (modified) {
						if (hasCp) {
							numericCurves['CPORE'] = cpClean;
							origCopy['CPORE'] = [...cpClean];
							committedCopy['CPORE'] = [...cpClean];
						}
						if (hasCk) {
							numericCurves['CPERM'] = ckClean;
							origCopy['CPERM'] = [...ckClean];
							committedCopy['CPERM'] = [...ckClean];
						}
					}
				}
			}

			// Capture the non-coreSamples LAS core baseline so subsequent SCAL/RCA edits
			// preserve all LAS-imported CPORE/CPERM points while allowing pure-RCA deletions.
			this.lasCoreBaseline = extractLasCoreBaseline(
				baseDeptGrid,
				numericCurves['CPORE'],
				numericCurves['CPERM'],
				numericCurves['QV_CORE'],
				rawCoreList
			);

			// Overlay discrete core_samples onto existing CPORE/CPERM/QV_CORE curves without
			// wiping LAS-imported plugs when core_samples only contains a subset (e.g. SCAL).
			const overlaidCols = new Set<string>();
			if (rawCoreList.length > 0 && baseDeptGrid.length > 0) {
				const overlaid = overlayCoreSamplesOntoCurves(
					baseDeptGrid,
					{
						cpore: numericCurves['CPORE'],
						cperm: numericCurves['CPERM'],
						qv: numericCurves['QV_CORE']
					},
					rawCoreList
				);
				if (overlaid.hasCpore) {
					numericCurves['CPORE'] = overlaid.cpore;
					origCopy['CPORE'] = [...overlaid.cpore];
					committedCopy['CPORE'] = [...overlaid.cpore];
					overlaidCols.add('CPORE');
				}
				if (overlaid.hasCperm) {
					numericCurves['CPERM'] = overlaid.cperm;
					origCopy['CPERM'] = [...overlaid.cperm];
					committedCopy['CPERM'] = [...overlaid.cperm];
					overlaidCols.add('CPERM');
				}
				if (overlaid.hasQv) {
					numericCurves['QV_CORE'] = overlaid.qv;
					origCopy['QV_CORE'] = [...overlaid.qv];
					committedCopy['QV_CORE'] = [...overlaid.qv];
					overlaidCols.add('QV_CORE');
				}
			}

			const enrichedStats: Record<string, CurveSummaryStats> = { ...(data.stats || {}) };
			for (const [col, arr] of Object.entries(numericCurves)) {
				if (col === 'WELL_NAME' || col === 'ZONES') continue;
				const existingSt = data.stats?.[col];
				const hasCompleteBackendStats =
					existingSt !== undefined &&
					!overlaidCols.has(col) &&
					typeof existingSt.count === 'number' &&
					(existingSt.count === 0 ||
						(typeof existingSt.min === 'number' &&
							typeof existingSt.max === 'number' &&
							typeof existingSt.mean === 'number' &&
							typeof existingSt.std === 'number' &&
							typeof existingSt.p10 === 'number' &&
							typeof existingSt.p50 === 'number' &&
							typeof existingSt.p90 === 'number' &&
							existingSt.top !== undefined &&
							existingSt.bottom !== undefined));
				if (hasCompleteBackendStats) {
					enrichedStats[col] = existingSt;
					continue;
				}
				const computedSt = computeSummaryStats(arr, baseDeptGrid);
				enrichedStats[col] = {
					...computedSt,
					...(existingSt || {}),
					top: existingSt?.top ?? computedSt.top,
					bottom: existingSt?.bottom ?? computedSt.bottom,
					std: existingSt?.std ?? computedSt.std
				};
			}

			this.curves = numericCurves;
			this.originalCurves = origCopy;
			this.committedBaseCurves = committedCopy;
			this.zonesColumn = zCol;
			this.stats = enrichedStats;
			this.tops = (data.tops || []).sort((a, b) => a.depth - b.depth);
			this.contacts = (data.contacts || []).map((c) => {
				const cx = c as any;
				return {
					id: cx.id,
					type: cx.type || cx.name || 'OWC',
					name: cx.name || cx.type || 'OWC',
					depth: cx.depth,
					depth_md: cx.depth_md ?? cx.depth,
					tvdss: cx.tvdss ?? null
				};
			});
			this.perforations = (((data as any).perforations || []) as any[])
				.map((p: any, i: number) => ({
					id: String(p.id ?? `perf-${i}`),
					name: String(p.name ?? `PERF_${i + 1}`),
					top: Number(p.top),
					bottom: Number(p.bottom),
					description: p.description ?? '',
					...normalizePerfTestFields(p)
				}))
				.filter((p) => Number.isFinite(p.top) && Number.isFinite(p.bottom))
				.sort((a, b) => a.top - b.top);
			this.flushedZoneQc = null;
			const optGasNum = (v: any): number | null =>
				v != null && v !== '' && Number.isFinite(Number(v)) ? Number(v) : null;
			this.mudGasPeaks = (((data as any).mud_gas_peaks || []) as any[])
				.map((p: any, i: number) => ({
					id: String(p.id ?? `mgp-${i}`),
					peak_id: p.peak_id != null ? Number(p.peak_id) : null,
					name: String(p.name ?? `Show-${i + 1}`),
					depth: Number(p.depth),
					depth_bottom: optGasNum(p.depth_bottom),
					tgas: optGasNum(p.tgas),
					c1: optGasNum(p.c1),
					c2: optGasNum(p.c2),
					c3: optGasNum(p.c3),
					ic4: optGasNum(p.ic4),
					nc4: optGasNum(p.nc4),
					c4: optGasNum(p.c4),
					ic5: optGasNum(p.ic5),
					nc5: optGasNum(p.nc5),
					c5: optGasNum(p.c5),
					remarks: String(p.remarks ?? '')
				}))
				.filter((p) => Number.isFinite(p.depth))
				.sort((a, b) => a.depth - b.depth);
			this.holeSections = (((data as any).hole_sections || []) as any[])
				.map((s: any, i: number) => ({
					id: String(s.id ?? `hs-${i}`),
					name: String(s.name ?? `Section-${i + 1}`),
					top: Number(s.top),
					bottom: Number(s.bottom),
					bit_size:
						s.bit_size != null && Number.isFinite(Number(s.bit_size))
							? Number(s.bit_size)
							: null,
					mud_type: s.mud_type ? String(s.mud_type).trim().toUpperCase() : '',
					mud_weight:
						s.mud_weight != null && Number.isFinite(Number(s.mud_weight))
							? Number(s.mud_weight)
							: null,
					mud_salinity:
						s.mud_salinity != null && Number.isFinite(Number(s.mud_salinity))
							? Number(s.mud_salinity)
							: null,
					rmf: s.rmf != null && Number.isFinite(Number(s.rmf)) ? Number(s.rmf) : null,
					rmf_temp:
						s.rmf_temp != null && Number.isFinite(Number(s.rmf_temp))
							? Number(s.rmf_temp)
							: null,
					bht: s.bht != null && Number.isFinite(Number(s.bht)) ? Number(s.bht) : null,
					bht_depth:
						s.bht_depth != null && Number.isFinite(Number(s.bht_depth))
							? Number(s.bht_depth)
							: null,
					rm: s.rm != null && Number.isFinite(Number(s.rm)) ? Number(s.rm) : null,
					rm_temp:
						s.rm_temp != null && Number.isFinite(Number(s.rm_temp))
							? Number(s.rm_temp)
							: null,
					rmc: s.rmc != null && Number.isFinite(Number(s.rmc)) ? Number(s.rmc) : null,
					rmc_temp:
						s.rmc_temp != null && Number.isFinite(Number(s.rmc_temp))
							? Number(s.rmc_temp)
							: null,
					filtrate_density:
						s.filtrate_density != null && Number.isFinite(Number(s.filtrate_density))
							? Number(s.filtrate_density)
							: null,
					kcl_pct:
						s.kcl_pct != null && Number.isFinite(Number(s.kcl_pct))
							? Number(s.kcl_pct)
							: null,
					barite: typeof s.barite === 'boolean' ? s.barite : s.barite != null ? Boolean(s.barite) : null
				}))
				.filter((s) => Number.isFinite(s.top) && Number.isFinite(s.bottom))
				.sort((a, b) => a.top - b.top);
			this.coreSamples = rawCoreList.map((s: any) => ({
				...s,
				raw_depth: Number(s.raw_depth ?? s.depth ?? s.DEPTH)
			}));
			this.originalCoreSamples = this.coreSamples.map((s: any) => ({ ...s }));

			const corePoroBySample = new Map<string, number>();
			const corePermBySample = new Map<string, number>();
			const corePoroByDepth = new Map<number, number>();
			const corePermByDepth = new Map<number, number>();
			for (const cs of this.coreSamples) {
				const sn = String(cs.sample_name || '').trim();
				const cd = Number(cs.depth ?? cs.raw_depth);
				const cp = Number(cs.porosity ?? cs.CPORE ?? cs.porosity_amb);
				const ck = Number(cs.permeability ?? cs.CPERM ?? cs.perm_air);
				if (sn && Number.isFinite(cp) && cp > 0) corePoroBySample.set(sn, cp > 1.0 ? cp / 100 : cp);
				if (sn && Number.isFinite(ck) && ck > 0) corePermBySample.set(sn, ck);
				if (Number.isFinite(cd) && Number.isFinite(cp) && cp > 0) corePoroByDepth.set(Math.round(cd * 100) / 100, cp > 1.0 ? cp / 100 : cp);
				if (Number.isFinite(cd) && Number.isFinite(ck) && ck > 0) corePermByDepth.set(Math.round(cd * 100) / 100, ck);
			}

			this.scalPc = ((data as any).scal_pc || []).map((s: any) => {
				const sn = String(s.sample_name || '').trim();
				const sd = Number(s.depth ?? s.raw_depth);
				const sdKey = Math.round(sd * 100) / 100;
				const rawP = s.porosity ?? s.cpore ?? s.CPORE ?? corePoroBySample.get(sn) ?? corePoroByDepth.get(sdKey);
				const rawK = s.permeability ?? s.cperm ?? s.CPERM ?? corePermBySample.get(sn) ?? corePermByDepth.get(sdKey);
				const pNum = Number(rawP);
				const kNum = Number(rawK);
				return {
					...s,
					raw_depth: Number(s.raw_depth ?? s.depth ?? s.DEPTH),
					porosity: Number.isFinite(pNum) && pNum > 0 ? (pNum > 1.0 ? pNum / 100 : pNum) : null,
					permeability: Number.isFinite(kNum) && kNum > 0 ? kNum : null
				};
			});
			this.originalScalPc = this.scalPc.map((s: any) => ({ ...s }));
			const initCfg = (data.config || {}) as Record<string, any>;
			this.coreShiftMode = initCfg.core_shift_mode === 'tie-points' ? 'tie-points' : 'affine';
			this.coreShiftScope =
				initCfg.core_shift_scope === 'active-zone' ? 'active-zone' : 'all';
			this.coreShiftDelta =
				typeof initCfg.core_shift_delta === 'number' &&
				Number.isFinite(initCfg.core_shift_delta)
					? initCfg.core_shift_delta
					: 0;
			this.coreStretchFactor =
				typeof initCfg.core_stretch_factor === 'number' &&
				Number.isFinite(initCfg.core_stretch_factor)
					? initCfg.core_stretch_factor
					: 1.0;
			this.corePivotDepth =
				typeof initCfg.core_pivot_depth === 'number' &&
				Number.isFinite(initCfg.core_pivot_depth)
					? initCfg.core_pivot_depth
					: null;
			this.coreTiePoints = Array.isArray(initCfg.core_tie_points)
				? normalizeTiePoints(initCfg.core_tie_points)
				: [];
			this.coreShiftUndoStack = [];
			this.coreShiftRedoStack = [];
			workbench.cancelCoreTiePick();
			this.coreShiftDirty = false;
			this.coreShiftApplied = Boolean(
				initCfg.core_shift_applied ||
				Math.abs(this.coreShiftDelta) > 1e-4 ||
				Math.abs(this.coreStretchFactor - 1.0) > 1e-4 ||
				this.coreTiePoints.length > 0 ||
				this.coreSamples.some((s: any) => Math.abs(Number(s.shift_m ?? 0)) > 1e-3)
			);
			void this.loadScalKr(projectId, wellName);
			this.pressureTests = (data.pressure_tests || []).map((r: Record<string, any>) => ({
				...r,
				qc_note: pressureQcNote(r)
			}));
			this.survey = data.survey || [];
			this.config = data.config || {};
			this.header = (data as any).header || {
				well_name: wellName,
				uwi: (data.config as any)?.uwi ?? wellName,
				...(data.config || {})
			};

			// Initialize canonical curve provenance from backend SSOT (never overwritten by legacy lineage)
			const loadedProv =
				((this.header as any)?.curve_provenance as Record<string, CurveProvenanceEntry>) ||
				((data as any).header?.curve_provenance as Record<string, CurveProvenanceEntry>) ||
				{};
			this.curveProvenance = { ...loadedProv };
			this.curveCategories =
				(data as any).curve_categories && typeof (data as any).curve_categories === 'object'
					? { ...((data as any).curve_categories as Record<string, 'raw' | 'edited' | 'computed'>) }
					: {};
			this.pendingCurveProvenance = {};
			this.lastUnitWarning = null;

			const initRenames: Record<string, string> = {};
			for (const [k, entry] of Object.entries(loadedProv)) {
				const primary = entry?.sources?.[0] || entry?.root_source;
				if (primary && primary !== k) initRenames[k] = primary;
			}
			this.renamedCurves = initRenames;
			this.pendingModuleCurves = {};
			this.pendingModuleRowIndices = {};
			this.pendingParamSnapshots = {};
			moduleParams.reset();
			workbench.brushedDepthIndices = new Set();
			workbench.useBrushedCalculationFilter = false;
			workbench.saturationParams.bqvPinnedIndices = null;
			workbench.saturationParams.bqvTopDepth = null;
			workbench.saturationParams.bqvBottomDepth = null;
			workbench.saturationParams.bqvSelectedZone = null;
			const tsCfg = (this.config as Record<string, any> | undefined) ?? {};
			const savedTsEnabled = tsCfg.thomas_stieber_enabled;
			const hasLoadedTsCurves = Boolean(
				this.curves['PHIT_SAND']?.some((v) => typeof v === 'number' && Number.isFinite(v)) ||
					this.curves['VSH_LAM']?.some((v) => typeof v === 'number' && Number.isFinite(v))
			);
			workbench.tsParams.enabled =
				typeof savedTsEnabled === 'boolean'
					? savedTsEnabled && hasLoadedTsCurves
					: hasLoadedTsCurves;
			workbench.tsParams.showOverlay = true;
			const savedTsVshSource = tsCfg.thomas_stieber_vsh_source;
			workbench.tsParams.vshSource =
				savedTsVshSource === 'auto' ||
				savedTsVshSource === 'vsh_gr' ||
				savedTsVshSource === 'vshale' ||
				savedTsVshSource === 'vclay' ||
				savedTsVshSource === 'vclay_norm'
					? savedTsVshSource
					: 'auto';
			const savedTsVclEp = Number(tsCfg.thomas_stieber_vclay_shale_endpoint);
			workbench.tsParams.vclayShaleEndpoint =
				tsCfg.thomas_stieber_vclay_shale_endpoint !== null &&
				tsCfg.thomas_stieber_vclay_shale_endpoint !== undefined &&
				Number.isFinite(savedTsVclEp) &&
				savedTsVclEp > 0.05 &&
				savedTsVclEp <= 1.0
					? savedTsVclEp
					: null;
			const rawZoneParams = tsCfg.thomas_stieber_zone_params;
			if (rawZoneParams && typeof rawZoneParams === 'object' && !Array.isArray(rawZoneParams)) {
				const restored: Record<string, any> = {};
				for (const [zName, zVal] of Object.entries(rawZoneParams as Record<string, any>)) {
					if (!zVal || typeof zVal !== 'object') continue;
					restored[zName] = {
						enabled: zVal.enabled !== false,
						drySandPoro: Number(zVal.dry_sand_poro ?? zVal.drySandPoro ?? 0.32),
						dryShalePoro: Number(zVal.dry_shale_poro ?? zVal.dryShalePoro ?? 0.1),
						rsand: Number(zVal.rsand ?? 20.0),
						rvShale: Number(zVal.rv_shale ?? zVal.rvShale ?? 4.0),
						rhShale: Number(zVal.rh_shale ?? zVal.rhShale ?? 1.5),
						theta: Number(zVal.theta ?? 0.0)
					};
				}
				workbench.tsParams.zoneParams = restored;
				workbench.tsParams.mode =
					tsCfg.thomas_stieber_zone_mode && Object.keys(restored).length > 0
						? 'by_zone'
						: 'single';
				workbench.tsParams.activeZone = Object.keys(restored)[0] ?? null;
			} else {
				workbench.tsParams.zoneParams = {};
				workbench.tsParams.mode = 'single';
				workbench.tsParams.activeZone = null;
			}
			const restoredSatOv = extractWellManualOverrides(this.config, 'saturation');
			if (restoredSatOv.found) {
				workbench.saturationParams.manualOverrides = restoredSatOv.overrides;
				workbench.setWellManualOverrides(wellName, restoredSatOv.overrides);
				if (restoredSatOv.bypass !== undefined) {
					workbench.saturationParams.bypassManualOverrides = restoredSatOv.bypass;
				}
			} else {
				workbench.saturationParams.manualOverrides = workbench.getWellManualOverrides(wellName);
			}
			const restoredLithoOv = extractWellManualOverrides(this.config, 'litho');
			if (restoredLithoOv.found) {
				workbench.lithoParams.manualOverrides = restoredLithoOv.overrides;
				workbench.setWellLithoManualOverrides(wellName, restoredLithoOv.overrides);
				if (restoredLithoOv.bypass !== undefined) {
					workbench.lithoParams.bypassManualOverrides = restoredLithoOv.bypass;
				}
			} else {
				workbench.lithoParams.manualOverrides = workbench.getWellLithoManualOverrides(wellName);
			}

			// Restore persisted SCAL, Core Overburden/Klinkenberg & Pc scaling parameters from well config
			const cfgAny = (this.config || {}) as Record<string, any>;
			const savedScal = (cfgAny.scal_params || {}) as Record<string, any>;
			const pickNum = (key: string, fallback: number): number => {
				const v = savedScal[key] ?? cfgAny[key];
				return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
			};
			const pickNullableNum = (key: string, fallback: number | null): number | null => {
				const v = savedScal[key] ?? cfgAny[key];
				return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
			};
						const pickVal = (key: string, fallback: any): any => {
							const v = savedScal[key] ?? cfgAny[key];
							return v === undefined || v === null ? fallback : v;
						};
						const pickStr = (key: string, fallback: string): string => {
							const v = savedScal[key] ?? cfgAny[key];
							return typeof v === 'string' && v.length > 0 ? v : fallback;
						};
						const pickNullableStr = (key: string, fallback: string | null): string | null => {
							const v = savedScal[key] ?? cfgAny[key];
							return typeof v === 'string' && v.length > 0 ? v : fallback;
						};
						const pickBooleanVal = (key: string, fallback: boolean): boolean => {
							const v = savedScal[key] ?? cfgAny[key];
							return typeof v === 'boolean' ? v : Boolean(v ?? fallback);
						};
			workbench.scalParams.model = (savedScal.model ??
				cfgAny.scal_model ??
				workbench.scalParams.model) as any;
			workbench.scalParams.swirr = pickNum('swirr', workbench.scalParams.swirr);
			workbench.scalParams.sor = pickNum('sor', workbench.scalParams.sor);
			workbench.scalParams.krw_max = pickNum('krw_max', workbench.scalParams.krw_max);
			workbench.scalParams.kro_max = pickNum('kro_max', workbench.scalParams.kro_max);
			workbench.scalParams.nw = pickNum('nw', workbench.scalParams.nw);
			workbench.scalParams.no = pickNum('no', workbench.scalParams.no);
			workbench.scalParams.lam = pickNum('lam', workbench.scalParams.lam);
			workbench.scalParams.lw = pickNum('lw', workbench.scalParams.lw);
			workbench.scalParams.ew = pickNum('ew', workbench.scalParams.ew);
			workbench.scalParams.tw = pickNum('tw', workbench.scalParams.tw);
			workbench.scalParams.lo = pickNum('lo', workbench.scalParams.lo);
			workbench.scalParams.eo = pickNum('eo', workbench.scalParams.eo);
			workbench.scalParams.to = pickNum('to', workbench.scalParams.to);
			workbench.scalParams.mu_w = pickNum('mu_w', workbench.scalParams.mu_w);
			workbench.scalParams.mu_o = pickNum('mu_o', workbench.scalParams.mu_o);
			workbench.scalParams.pc_entry = pickNum('pc_entry', workbench.scalParams.pc_entry);
			workbench.scalParams.pc_exponent = pickNum(
				'pc_exponent',
				workbench.scalParams.pc_exponent
			);
			workbench.scalParams.pc_max = pickNum('pc_max', workbench.scalParams.pc_max);
			const rawCoreLith = savedScal.core_lithology ?? cfgAny.core_lithology;
			workbench.scalParams.core_lithology =
				rawCoreLith === 'carbonate'
					? 'carbonate'
					: rawCoreLith === 'friable_sandstone'
						? 'friable_sandstone'
						: 'sandstone';
			workbench.scalParams.net_confining_stress = pickNum(
				'net_confining_stress',
				workbench.scalParams.net_confining_stress
			);
			workbench.scalParams.use_log_stress_profile = Boolean(
				savedScal.use_log_stress_profile ?? false
			);
			workbench.scalParams.stress_tvd_curve =
				typeof savedScal.stress_tvd_curve === 'string'
					? savedScal.stress_tvd_curve
					: workbench.scalParams.stress_tvd_curve;
			workbench.scalParams.stress_rhob_curve =
				typeof savedScal.stress_rhob_curve === 'string'
					? savedScal.stress_rhob_curve
					: workbench.scalParams.stress_rhob_curve;
			workbench.scalParams.stress_dtc_curve =
				typeof savedScal.stress_dtc_curve === 'string'
					? savedScal.stress_dtc_curve
					: workbench.scalParams.stress_dtc_curve;
			workbench.scalParams.stress_dts_curve =
				typeof savedScal.stress_dts_curve === 'string'
					? savedScal.stress_dts_curve
					: workbench.scalParams.stress_dts_curve;
			workbench.scalParams.stress_depth_unit =
				savedScal.stress_depth_unit === 'ft' ? 'ft' : 'm';
			workbench.scalParams.stress_pore_pressure_gradient = pickNum(
				'stress_pore_pressure_gradient',
				workbench.scalParams.stress_pore_pressure_gradient
			);
			workbench.scalParams.stress_biot_coefficient = pickNum(
				'stress_biot_coefficient',
				workbench.scalParams.stress_biot_coefficient
			);
			workbench.scalParams.stress_poisson_ratio = pickNum(
				'stress_poisson_ratio',
				workbench.scalParams.stress_poisson_ratio
			);
			workbench.scalParams.mean_pore_pressure = pickNum(
				'mean_pore_pressure',
				workbench.scalParams.mean_pore_pressure
			);
			workbench.scalParams.compaction_coeff = pickNum(
				'compaction_coeff',
				workbench.scalParams.core_lithology === 'carbonate'
					? 2.5e-6
					: workbench.scalParams.core_lithology === 'friable_sandstone'
						? 8.0e-6
						: 4.5e-6
			);
			workbench.scalParams.perm_compaction_coeff = pickNum(
				'perm_compaction_coeff',
				workbench.scalParams.core_lithology === 'carbonate'
					? 1.5e-5
					: workbench.scalParams.core_lithology === 'friable_sandstone'
						? 4.0e-5
						: 3.0e-5
			);
			workbench.scalParams.klinkenberg_method =
				(savedScal.klinkenberg_method ?? cfgAny.klinkenberg_method) === 'heithaus'
					? 'heithaus'
					: 'jones';
			workbench.scalParams.core_corrected = Boolean(
				savedScal.core_corrected ?? cfgAny.core_corrected ?? false
			);
			workbench.scalParams.core_poro_amb_mean = pickNullableNum('core_poro_amb_mean', null);
			workbench.scalParams.core_poro_res_mean = pickNullableNum('core_poro_res_mean', null);
			workbench.scalParams.core_perm_air_mean = pickNullableNum('core_perm_air_mean', null);
			workbench.scalParams.core_perm_liq_mean = pickNullableNum('core_perm_liq_mean', null);
			workbench.scalParams.pc_lab_input = pickNum(
				'pc_lab_input',
				workbench.scalParams.pc_lab_input
			);
			workbench.scalParams.ift_lab = pickNum('ift_lab', workbench.scalParams.ift_lab);
			workbench.scalParams.theta_lab = pickNum('theta_lab', workbench.scalParams.theta_lab);
			workbench.scalParams.ift_res = pickNum(
				'ift_res',
				pickNum('ift', workbench.scalParams.ift_res)
			);
			workbench.scalParams.theta_res = pickNum(
				'theta_res',
				pickNum('theta', workbench.scalParams.theta_res)
			);
			workbench.scalParams.pc_res_output = pickNullableNum(
				'pc_res_output',
				pickNullableNum('pc_res_ref', null)
			);
			workbench.scalParams.pc_scale_factor = pickNullableNum('pc_scale_factor', null);
			workbench.scalParams.pc_scaling_applied = Boolean(
				savedScal.pc_scaling_applied ?? cfgAny.pc_scaling_applied ?? false
			);

						// Restore the project-scoped grain / matrix density correlation (single or multi-log).
						workbench.scalParams.gd_enabled = Boolean(
							pickBooleanVal('gd_enabled', workbench.scalParams.gd_enabled)
						);
						workbench.scalParams.gd_mode =
							pickStr('gd_mode', workbench.scalParams.gd_mode) === 'single'
								? 'single'
								: 'multivariate';
						workbench.scalParams.gd_driver_col = pickStr(
							'gd_driver_col',
							workbench.scalParams.gd_driver_col
						);
						const savedCols = pickVal('gd_driver_cols', workbench.scalParams.gd_driver_cols);
						if (Array.isArray(savedCols) && savedCols.length > 0) {
							workbench.scalParams.gd_driver_cols = savedCols.map((c: unknown) => String(c));
						}
						const savedCoef = pickVal('gd_coef', workbench.scalParams.gd_coef);
						if (Array.isArray(savedCoef)) workbench.scalParams.gd_coef = savedCoef.map(Number);
						const savedNative = pickVal('gd_native_slopes', workbench.scalParams.gd_native_slopes);
						if (Array.isArray(savedNative)) {
							workbench.scalParams.gd_native_slopes = savedNative.map(Number);
						}
						workbench.scalParams.gd_plot_driver_col = pickNullableStr(
							'gd_plot_driver_col',
							workbench.scalParams.gd_plot_driver_col
						);
						const savedCenter = pickVal('gd_center', workbench.scalParams.gd_center);
						if (Array.isArray(savedCenter)) workbench.scalParams.gd_center = savedCenter.map(Number);
						const savedScale = pickVal('gd_scale', workbench.scalParams.gd_scale);
						if (Array.isArray(savedScale)) workbench.scalParams.gd_scale = savedScale.map(Number);
						workbench.scalParams.gd_intercept = pickNullableNum(
							'gd_intercept',
							workbench.scalParams.gd_intercept
						);
						workbench.scalParams.gd_alpha = pickNum('gd_alpha', workbench.scalParams.gd_alpha);
						workbench.scalParams.gd_robust = Boolean(
							pickBooleanVal('gd_robust', workbench.scalParams.gd_robust)
						);
						const savedVif = pickVal('gd_vif', workbench.scalParams.gd_vif);
						if (savedVif && typeof savedVif === 'object' && !Array.isArray(savedVif)) {
							const vifMap: Record<string, number> = {};
							for (const [k, v] of Object.entries(savedVif as Record<string, unknown>)) {
								const num = Number(v);
								if (Number.isFinite(num)) vifMap[k] = num;
							}
							workbench.scalParams.gd_vif = vifMap;
						}
						workbench.scalParams.gd_breusch_pagan_p = pickNullableNum(
							'gd_breusch_pagan_p',
							workbench.scalParams.gd_breusch_pagan_p
						);
						workbench.scalParams.gd_resid_mad = pickNullableNum(
							'gd_resid_mad',
							workbench.scalParams.gd_resid_mad
						);
						workbench.scalParams.gd_rho_ma_clean = pickNum(
							'gd_rho_ma_clean',
							workbench.scalParams.gd_rho_ma_clean
						);
						workbench.scalParams.gd_k = pickNum('gd_k', workbench.scalParams.gd_k);
						workbench.scalParams.gd_driver_clean = pickNum(
							'gd_driver_clean',
							workbench.scalParams.gd_driver_clean
						);
						workbench.scalParams.gd_rho_ma_min = pickNum(
							'gd_rho_ma_min',
							workbench.scalParams.gd_rho_ma_min
						);
						workbench.scalParams.gd_rho_ma_max = pickNum(
							'gd_rho_ma_max',
							workbench.scalParams.gd_rho_ma_max
						);
						workbench.scalParams.gd_r2 = pickNullableNum('gd_r2', workbench.scalParams.gd_r2);
						workbench.scalParams.gd_rmse = pickNullableNum('gd_rmse', workbench.scalParams.gd_rmse);
						workbench.scalParams.gd_count = pickNullableNum('gd_count', workbench.scalParams.gd_count);
						workbench.scalParams.gd_calibrated = Boolean(
							pickBooleanVal('gd_calibrated', workbench.scalParams.gd_calibrated)
						);

			// Restore persistent working Top/Bottom depth interval for this specific well (if configured)
			let focusMin: number | null =
				typeof this.config.focus_min_depth === 'number' &&
				Number.isFinite(this.config.focus_min_depth)
					? this.config.focus_min_depth
					: null;
			let focusMax: number | null =
				typeof this.config.focus_max_depth === 'number' &&
				Number.isFinite(this.config.focus_max_depth)
					? this.config.focus_max_depth
					: null;

			if (focusMin === null && focusMax === null && typeof window !== 'undefined') {
				try {
					const raw = localStorage.getItem(
						this.getLocalStorageFocusKey(projectId, wellName)
					);
					if (raw) {
						const parsed = JSON.parse(raw);
						if (typeof parsed?.min === 'number' && Number.isFinite(parsed.min)) {
							focusMin = parsed.min;
						}
						if (typeof parsed?.max === 'number' && Number.isFinite(parsed.max)) {
							focusMax = parsed.max;
						}
					}
				} catch {
					// Ignore storage parse error
				}
			}

			if (focusMin !== null || focusMax !== null) {
				const dr = this.depthRange;
				const minD = focusMin !== null ? focusMin : dr.min;
				const maxD = focusMax !== null ? focusMax : dr.max;
				const nextFilter = {
					min: Math.min(minD, maxD),
					max: Math.max(minD, maxD)
				};
				workbench.setSingleWellDepthFilter(nextFilter);
				this.config = {
					...this.config,
					focus_min_depth: nextFilter.min,
					focus_max_depth: nextFilter.max
				};
			} else {
				workbench.setSingleWellDepthFilter(null);
			}

			const nRows = (numericCurves['DEPT'] ?? numericCurves['DEPTH'] ?? []).length;
			const nCurves = Object.keys(numericCurves).filter(
				(k) => k !== 'DEPT' && k !== 'DEPTH'
			).length;
			const detail = `${nRows.toLocaleString()} depth rows • ${nCurves} curves • ${this.tops.length} tops`;

			if (this.logCanvasMounted) {
				this.isRenderingPlot = true;
				appStatus.updateTask(taskId, {
					label: `Rendering well plot for ${wellName}...`,
					detail
				});
				const fallbackTimer = setTimeout(() => {
					this.completeWellRenderStatus(gen);
				}, 5000);
				this._activeWellLoadTask = {
					taskId,
					wellName,
					detail,
					generation: gen,
					fallbackTimer
				};
			} else {
				appStatus.endTask(taskId, {
					level: 'success',
					message: `Loaded well ${wellName}`,
					detail
				});
			}
			void this.refreshStaleCurves(projectId, wellName);
			void this.refreshCalcRunHistory(projectId, wellName);
		} catch (e: any) {
			const errMsg = e?.message || 'Error loading well data';
			this.lastError = errMsg;
			this.isRenderingPlot = false;
			appStatus.endTask(taskId, {
				level: 'error',
				message: errMsg,
				detail: wellName
			});
		} finally {
			if (gen === this.wellLoadGeneration) {
				this.isLoading = false;
			}
		}
	}

	/**
	 * Merge newly computed depth-aligned curves into the in-memory columnar store
	 * so LogTrackCanvas and CrossplotCanvas update immediately in <16ms.
	 */
	mergeComputedCurves(
		computedData: Record<string, (number | string | null)[]>,
		newStats?: Record<string, CurveSummaryStats>,
		targetIndices?: ReadonlySet<number> | null
	): Set<number> | null {
		const baseDept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const incomingDept = (computedData['DEPTH'] ?? computedData['DEPT'] ?? []) as (
			| number
			| null
		)[];
		const selectedIndices = targetIndices ?? null;
		if (selectedIndices && selectedIndices.size === 0) {
			throw new Error('Select at least one visible row before calculating on the selection.');
		}

		const updated = { ...this.curves };
		let modifiedIndices: Set<number> | null = null;

		if (
			!selectedIndices &&
			(incomingDept.length === baseDept.length || baseDept.length === 0)
		) {
			for (const [col, vals] of Object.entries(computedData)) {
				if (col === 'WELL_NAME' || col === 'ZONES') continue;
				if (col === 'FLUID_TYPE') {
					updated[col] = vals.map((v) =>
						v !== null && v !== undefined && String(v).trim() !== '' && String(v) !== 'NaN'
							? String(v)
							: null
					) as any;
					continue;
				}
				updated[col] = vals.map((v) =>
					typeof v === 'number' && Number.isFinite(v) ? v : Number.NaN
				);
			}
			if (updated['DEPTH']) updated['DEPT'] = updated['DEPTH'];
		} else {
			// Depth-indexed merge for filtered interval and selected-row calculations
			const depthToIdx = new Map<number, number>();
			baseDept.forEach((d, idx) => {
				if (Number.isFinite(d)) depthToIdx.set(Number(d.toFixed(4)), idx);
			});
			modifiedIndices = new Set<number>();

			for (const [col, vals] of Object.entries(computedData)) {
				if (col === 'DEPTH' || col === 'DEPT' || col === 'WELL_NAME' || col === 'ZONES')
					continue;
				const targetArr = updated[col]
					? [...updated[col]]
					: new Array(baseDept.length).fill(col === 'FLUID_TYPE' ? null : Number.NaN);
				const positionalRows = vals.length === baseDept.length;
				const rowCount = incomingDept.length || (positionalRows ? vals.length : 0);
				for (let i = 0; i < rowCount; i++) {
					const d = incomingDept[i];
					if ((d === null || d === undefined) && !positionalRows) continue;
					const targetIdx =
						d !== null && d !== undefined
							? depthToIdx.get(Number(Number(d).toFixed(4)))
							: positionalRows && i < baseDept.length
								? i
								: undefined;
					if (
						targetIdx !== undefined &&
						(!selectedIndices || selectedIndices.has(targetIdx))
					) {
						modifiedIndices.add(targetIdx);
						const v =
							positionalRows && incomingDept.length > 0 && incomingDept.length < baseDept.length
								? vals[targetIdx]
								: vals[i];
						if (col === 'FLUID_TYPE') {
							targetArr[targetIdx] =
								v !== null && v !== undefined && String(v).trim() !== '' && String(v) !== 'NaN'
									? (String(v) as any)
									: null;
						} else {
							targetArr[targetIdx] =
								typeof v === 'number' && Number.isFinite(v) ? v : Number.NaN;
						}
					}
				}
				updated[col] = targetArr;
			}
		}

		this.curves = updated;
		const finalDept = updated['DEPT'] ?? updated['DEPTH'] ?? baseDept;
		const mergedStats: Record<string, CurveSummaryStats> = {
			...this.stats,
			...(newStats || {})
		};
		for (const col of Object.keys(computedData)) {
			if (col === 'DEPTH' || col === 'DEPT' || col === 'WELL_NAME' || col === 'ZONES')
				continue;
			if (updated[col]) {
				const calcSt = computeSummaryStats(updated[col], finalDept);
				mergedStats[col] = {
					...calcSt,
					...(selectedIndices ? {} : newStats?.[col] || {}),
					top: selectedIndices ? calcSt.top : (newStats?.[col]?.top ?? calcSt.top),
					bottom: selectedIndices
						? calcSt.bottom
						: (newStats?.[col]?.bottom ?? calcSt.bottom),
					std: selectedIndices ? calcSt.std : (newStats?.[col]?.std ?? calcSt.std)
				};
			}
		}
		this.stats = mergedStats;
		return modifiedIndices;
	}

	getBrushedCalculationIndices(): Set<number> | null {
		if (workbench.scope !== 'single-well' || !workbench.useBrushedCalculationFilter) {
			return null;
		}
		return new Set(this.visibleIndices.filter((idx) => workbench.brushedDepthIndices.has(idx)));
	}

	/**
	 * Ordered single-well calculation modules for cascading upstream saves.
	 */
	private static readonly WORKFLOW_MODULE_ORDER = [
		'qaqc-edit',
		'qaqc-align',
		'qaqc-badhole',
		'qaqc-imputation',
		'qaqc-env',
		'source_rock',
		'litho-poro',
		'perm',
		'saturation',
		'scal',
		'ressum'
	] as const;

	private static readonly WORKFLOW_MODULE_LABELS: Record<string, string> = {
		'qaqc-edit': 'QAQC Edits',
		'qaqc-align': 'Depth Alignment',
		'qaqc-badhole': 'Badhole Flags',
		'qaqc-imputation': 'Missing Data Imputation',
		'qaqc-env': 'Env Corrections',
		source_rock: 'Source Rock & TOC',
		'litho-poro': 'Litho & Poro',
		perm: 'Permeability',
		saturation: 'Saturation',
		scal: 'SCAL & Core',
		ressum: 'Res. Summary'
	};

	getCascadingModuleKeys(moduleKey: string): string[] {
		const order = WellDataState.WORKFLOW_MODULE_ORDER as readonly string[];
		const idx = order.indexOf(moduleKey);
		if (idx < 0) return [moduleKey];
		return order.slice(0, idx + 1);
	}

	getPendingCascadingModules(moduleKey: string): string[] {
		return this.getCascadingModuleKeys(moduleKey).filter(
			(k) => (this.pendingModuleCurves[k]?.length ?? 0) > 0
		);
	}

	getPendingCascadingCurves(moduleKey: string): string[] {
		const seen = new Set<string>();
		for (const k of this.getPendingCascadingModules(moduleKey)) {
			for (const c of this.pendingModuleCurves[k] ?? []) {
				seen.add(c);
			}
		}
		return Array.from(seen);
	}

	/**
	 * Record curve mnemonics produced by a module's `Run` action so the module's `Save` button
	 * becomes enabled and can persist them directly without re-running the calculation.
	 */
	markModuleComputed(
		moduleKey: string,
		computedDataOrCols: Record<string, unknown> | string[],
		modifiedIndices?: ReadonlySet<number> | null
	) {
		const rawCols = Array.isArray(computedDataOrCols)
			? computedDataOrCols
			: Object.keys(computedDataOrCols || {});
		const validCols = rawCols
			.map((c) => String(c).trim().toUpperCase())
			.filter(
				(c) =>
					Boolean(c) &&
					c !== 'DEPTH' &&
					c !== 'DEPT' &&
					c !== 'WELL_NAME' &&
					c !== 'ZONES' &&
					Boolean(this.curves[c])
			);
		if (validCols.length === 0) return;
		if (isParamModuleKey(moduleKey)) {
			this.pendingParamSnapshots[moduleKey] = snapshotModuleParams(moduleKey);
		}
		const existing = new Set(this.pendingModuleCurves[moduleKey] ?? []);
		for (const c of validCols) existing.add(c);
		this.pendingModuleCurves = {
			...this.pendingModuleCurves,
			[moduleKey]: Array.from(existing)
		};

		// Track modified row indices so depth-filtered / brushed runs only persist their
		// evaluated interval instead of overwriting out-of-filter depths across the whole well.
		let resolvedIndices: Set<number> | null = null;
		if (modifiedIndices !== undefined) {
			resolvedIndices = modifiedIndices ? new Set(modifiedIndices) : null;
		} else if (!Array.isArray(computedDataOrCols) && computedDataOrCols) {
			const baseDept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
			const incDept = (computedDataOrCols['DEPTH'] ?? computedDataOrCols['DEPT']) as
				| (number | null)[]
				| undefined;
			if (
				Array.isArray(incDept) &&
				incDept.length > 0 &&
				baseDept.length > 0 &&
				incDept.length < baseDept.length
			) {
				const depthToIdx = new Map<number, number>();
				for (let i = 0; i < baseDept.length; i++) {
					if (Number.isFinite(baseDept[i])) {
						depthToIdx.set(Number(baseDept[i].toFixed(4)), i);
					}
				}
				const mapped = new Set<number>();
				for (const d of incDept) {
					if (typeof d === 'number' && Number.isFinite(d)) {
						const idx = depthToIdx.get(Number(d.toFixed(4)));
						if (idx !== undefined) mapped.add(idx);
					}
				}
				if (mapped.size > 0) resolvedIndices = mapped;
			}
		}

		const hasPrior = Object.prototype.hasOwnProperty.call(
			this.pendingModuleRowIndices,
			moduleKey
		);
		const prior = this.pendingModuleRowIndices[moduleKey];
		if (!hasPrior) {
			this.pendingModuleRowIndices[moduleKey] = resolvedIndices;
		} else if (prior === null || resolvedIndices === null) {
			this.pendingModuleRowIndices[moduleKey] = null;
		} else {
			for (const idx of resolvedIndices) prior.add(idx);
		}
	}

	hasPendingComputed(moduleKey: string): boolean {
		if (moduleKey.startsWith('qaqc-')) {
			return (this.pendingModuleCurves[moduleKey]?.length ?? 0) > 0;
		}
		return this.getPendingCascadingCurves(moduleKey).length > 0 || this.coreShiftDirty;
	}

	getPendingSaveTooltip(moduleKey: string, defaultTooltip: string): string {
		const pendingMods = this.getPendingCascadingModules(moduleKey);
		const upstreamMods = pendingMods
			.filter((k) => k !== moduleKey)
			.map((k) => WellDataState.WORKFLOW_MODULE_LABELS[k] ?? k);
		if (!moduleKey.startsWith('qaqc-') && this.coreShiftDirty) {
			upstreamMods.push('Core Depth Shift');
		}
		if (upstreamMods.length === 0) return defaultTooltip;
		return `${defaultTooltip} (also saves pending ${upstreamMods.join(', ')})`;
	}

	/**
	 * Directly persist the already-computed in-memory curves for `moduleKey` and all pending
	 * upstream workflow steps to the backend without re-executing the petrophysical calculations.
	 */
	async saveModuleComputed(moduleKey: string, successLabel: string): Promise<boolean> {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		const pendingModules = this.getPendingCascadingModules(moduleKey);
		const cols = this.getPendingCascadingCurves(moduleKey);
		const includeCoreShift = !moduleKey.startsWith('qaqc-') && this.coreShiftDirty;
		if (!pid || !wid || (cols.length === 0 && !includeCoreShift)) return false;

		const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		if (deptArr.length === 0) return false;

		// Determine whether all pending modules are scoped to specific evaluated row indices
		// (e.g. depth filter or brushed selection); if so, persist only those rows so
		// out-of-filter depths cannot be overwritten by stale/client-side values.
		let scopedRowIndices: number[] | null = null;
		if (!includeCoreShift && pendingModules.length > 0) {
			const union = new Set<number>();
			let allScoped = true;
			for (const mk of pendingModules) {
				const rowSet = this.pendingModuleRowIndices[mk];
				if (!(rowSet instanceof Set) || rowSet.size === 0) {
					allScoped = false;
					break;
				}
				for (const idx of rowSet) {
					if (idx >= 0 && idx < deptArr.length) union.add(idx);
				}
			}
			if (allScoped && union.size > 0 && union.size < deptArr.length) {
				scopedRowIndices = Array.from(union).sort((a, b) => a - b);
			}
		}

		const mapCurveForSave = (col: string, arr: any[]): (number | string | null)[] => {
			const fmt: (v: any) => number | string | null =
				col === 'FLUID_TYPE'
					? (v: any) =>
							v !== null && v !== undefined && String(v).trim() !== '' && String(v) !== 'NaN'
								? String(v)
								: null
					: (v: any) => (Number.isFinite(v) ? (v as number) : null);
			if (scopedRowIndices) {
				return scopedRowIndices.map((idx) => fmt(arr[idx]));
			}
			return arr.map((v) => fmt(v));
		};

		const curvesPayload: Record<string, (number | string | null)[]> = {};
		for (const col of cols) {
			const arr = this.curves[col];
			if (arr && arr.length === deptArr.length) {
				curvesPayload[col] = mapCurveForSave(col, arr);
			}
		}
		if (includeCoreShift) {
			for (const cCol of [
				'CPORE',
				'CPERM',
				'CPORE_UNSHIFTED',
				'CPERM_UNSHIFTED',
				'CPORE_AMB',
				'CPERM_AIR',
				'CPORE_ORI',
				'CPERM_ORI'
			]) {
				if (this.curves[cCol] && this.curves[cCol].length === deptArr.length) {
					curvesPayload[cCol] = this.curves[cCol].map((v) =>
						Number.isFinite(v) ? v : null
					);
				}
			}
		}
		if (Object.keys(curvesPayload).length === 0 && !includeCoreShift) return false;

		this.isSaving = true;
		this.lastError = null;
		try {
			if (includeCoreShift) {
				if (this.coreSamples.length > 0) {
					await saveAncillaryItems(pid, wid, 'core_samples', 'samples', this.coreSamples);
				}
				if (this.scalPc.length > 0) {
					await saveAncillaryItems(pid, wid, 'scal_pc', 'pc_data', this.scalPc);
				}
				const shiftExtra = this.buildCoreShiftConfigExtra();
				const cfgRes = await postJson<any>(
					`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/config`,
					{ extra: shiftExtra }
				);
				this.config = cfgRes?.config
					? { ...this.config, ...cfgRes.config }
					: { ...this.config, ...shiftExtra };
			}

			if (Object.keys(curvesPayload).length > 0) {
				const depthsToSend = scopedRowIndices
					? scopedRowIndices.map((idx) => (Number.isFinite(deptArr[idx]) ? deptArr[idx] : null))
					: deptArr.map((d) => (Number.isFinite(d) ? d : null));
				const pendingProvPayload: Record<string, CurveProvenanceEntry> = {};
				for (const col of Object.keys(curvesPayload)) {
					const pEntry = this.pendingCurveProvenance[col];
					if (pEntry) pendingProvPayload[col] = pEntry;
				}
				const saveRes = await postJson<{
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
					unit_warnings?: string[];
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/save_computed`,
					{
						module: moduleKey,
						depths: depthsToSend,
						curves: curvesPayload,
						curve_provenance:
							Object.keys(pendingProvPayload).length > 0 ? pendingProvPayload : undefined
					}
				);
				this.syncProvenanceFromServer(saveRes, Object.keys(curvesPayload));

				const nextCommitted = { ...this.committedBaseCurves };
				for (const col of Object.keys(curvesPayload)) {
					const curArr = this.curves[col];
					if (!curArr) continue;
					if (scopedRowIndices && nextCommitted[col]?.length === curArr.length) {
						const merged = [...nextCommitted[col]];
						for (const idx of scopedRowIndices) merged[idx] = curArr[idx];
						nextCommitted[col] = merged;
					} else {
						nextCommitted[col] = [...curArr];
					}
				}
				this.committedBaseCurves = nextCommitted;
				if (moduleKey.startsWith('qaqc-')) {
					workbench.conditioningRevision += 1;
					workbench.missingMatrixRevision += 1;
					if (typeof window !== 'undefined') {
						window.dispatchEvent(
							new CustomEvent('quickpp:conditioning-changed', {
								detail: { scope: 'single-well', module: moduleKey, wellId: wid }
							})
						);
					}
				}
			}

			if (includeCoreShift) {
				// Preserve original unshifted driller's raw_depth for full data lineage & future resets
				this.originalCoreSamples = this.coreSamples.map((s, idx) => ({
					...s,
					raw_depth: Number(
						s.raw_depth ?? this.originalCoreSamples[idx]?.raw_depth ?? s.depth
					)
				}));
				this.coreSamples = this.originalCoreSamples.map((s) => ({ ...s }));
				if (this.scalPc.length > 0) {
					this.originalScalPc = this.scalPc.map((s, idx) => ({
						...s,
						raw_depth: Number(
							s.raw_depth ?? this.originalScalPc[idx]?.raw_depth ?? s.depth
						)
					}));
				}
				if (this.curves['CPORE']) {
					this.originalCurves = {
						...this.originalCurves,
						CPORE: [...this.curves['CPORE']]
					};
				}
				if (this.curves['CPERM']) {
					this.originalCurves = {
						...this.originalCurves,
						CPERM: [...this.curves['CPERM']]
					};
				}
				this.coreShiftDirty = false;
				this.coreShiftApplied = Boolean(
					Math.abs(this.coreShiftDelta) > 1e-4 ||
					Math.abs(this.coreStretchFactor - 1.0) > 1e-4 ||
					this.coreTiePoints.length > 0
				);
			}

			const nextPending = { ...this.pendingModuleCurves };
			for (const k of pendingModules) {
				delete nextPending[k];
				delete this.pendingModuleRowIndices[k];
			}
			this.pendingModuleCurves = nextPending;

			// Persist the parameters used for each saved module, keyed by the selection active at compute time
			const paramModules = Array.from(new Set([...pendingModules, moduleKey]));
			const hasParamEntries = paramModules.some(
				(k) => isParamModuleKey(k) && Boolean(this.pendingParamSnapshots[k])
			);
			const paramsSaved = hasParamEntries ? await this.persistModuleParams(paramModules) : true;

			const upstreamLabels = pendingModules
				.filter((k) => k !== moduleKey)
				.map((k) => WellDataState.WORKFLOW_MODULE_LABELS[k] ?? k);
			if (includeCoreShift) {
				upstreamLabels.push('Core Shift');
			}
			const selfWasPending = pendingModules.includes(moduleKey);
			let finalLabel = successLabel;
			if (!selfWasPending && upstreamLabels.length > 0) {
				finalLabel = `${upstreamLabels.join(' + ')} Saved ✓`;
			} else if (upstreamLabels.length > 0) {
				const cleanBase = successLabel.replace(/\s*✓$/, '');
				finalLabel = `${cleanBase} (+ ${upstreamLabels.join(', ')}) ✓`;
			}

			if (paramsSaved) {
				this.lastSavedMessage = finalLabel;
				appStatus.success(finalLabel, wid);
			} else {
				this.lastSavedMessage = `${finalLabel.replace(/\s*✓$/, '')} (curves saved; parameters failed)`;
			}
			// Persist any previewed CalculationProvenanceEnvelope for saved modules into CalcRun.
			// Step 3 ('litho-poro') computes 'hc_correction', 'lithology', and 'porosity' envelopes;
			// persist each separately so none is shadowed by porosity (e.g. den).
			const provenanceModulesToPersist: string[] = [];
			for (const mk of paramModules) {
				const norm = normalizeProvenanceModuleKey(mk);
				if (norm === 'litho-poro') {
					if (this.latestProvenanceByModule['hc_correction']?.saved === false) {
						provenanceModulesToPersist.push('hc_correction');
					}
					if (this.latestProvenanceByModule['lithology']?.saved === false) {
						provenanceModulesToPersist.push('lithology');
					}
					if (this.latestProvenanceByModule['porosity']?.saved === false) {
						provenanceModulesToPersist.push('porosity');
					} else if (this.latestProvenanceByModule['litho-poro']?.saved === false) {
						provenanceModulesToPersist.push('litho-poro');
					}
				} else {
					provenanceModulesToPersist.push(norm);
				}
			}
			for (const norm of Array.from(new Set(provenanceModulesToPersist))) {
				const prevEnv = this.latestProvenanceByModule[norm];
				if (prevEnv && prevEnv.saved === false) {
					try {
						const persisted = await recordWellCalcRun(pid, wid, {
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
							triggered_by: 'ui'
						});
						this.setModuleProvenance(norm, persisted as CalculationProvenanceEnvelope);
					} catch {
						// Non-fatal provenance commit failure; curves are already persisted
					}
				}
			}

			void this.refreshStaleCurves(pid, wid);
			void this.refreshCalcRunHistory(pid, wid);
			return true;
		} catch (e: any) {
			this.lastError = e?.message || 'Failed to save computed curves';
			return false;
		} finally {
			this.isSaving = false;
		}
	}

	/**
	 * Finalize a direct backend-persisted calculation (e.g. `Re-run & Save` with `save: true`):
	 * clears pending dirty state for the module, persists the UI parameter snapshot so settings
	 * (such as HC correction parameters) survive well reload, and refreshes DAG staleness & run history.
	 */
	async finalizeDirectPersist(
		moduleKey: string,
		successLabel: string
	): Promise<boolean> {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		const nextPending = { ...this.pendingModuleCurves };
		delete nextPending[moduleKey];
		delete this.pendingModuleRowIndices[moduleKey];
		this.pendingModuleCurves = nextPending;

		const forceCurrent: ParamModuleKey[] = isParamModuleKey(moduleKey) ? [moduleKey] : [];
		const paramsSaved =
			forceCurrent.length > 0 ? await this.persistModuleParams([moduleKey], forceCurrent) : true;

		if (paramsSaved) {
			this.lastSavedMessage = successLabel;
			if (wid) appStatus.success(successLabel, wid);
		} else {
			this.lastSavedMessage = `${successLabel.replace(/\s*✓$/, '')} (curves saved; parameters failed)`;
		}
		if (pid && wid) {
			void this.refreshStaleCurves(pid, wid);
			void this.refreshCalcRunHistory(pid, wid);
		}
		return paramsSaved;
	}

	/**
	 * Refresh the list of downstream curves currently flagged STALE in the backend
	 * CalcRun dependency DAG for the active well.
	 */
	async refreshStaleCurves(
		projectId?: string | number | null,
		wellName?: string | null
	): Promise<string[]> {
		const pid = projectId ?? workbench.projectId;
		const wid = wellName ?? workbench.wellId;
		if (!pid || !wid) {
			this.staleCurveNames = [];
			this.staleCurvesMeta = {};
			return [];
		}
		try {
			const res = await fetchWellStaleCurves(pid, wid);
			const names = Array.isArray(res?.stale_curve_names) ? res.stale_curve_names : [];
			this.staleCurveNames = names;
			this.staleCurvesMeta = res?.stale_curves ?? {};
			return names;
		} catch {
			return this.staleCurveNames;
		}
	}

	/**
	 * Store the latest backend provenance envelope (preview or persisted CalcRun) for a module.
	 */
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

	/**
	 * Clear the cached provenance envelope for a module (e.g. after Reset).
	 */
	clearModuleProvenance(moduleKey: string): void {
		const norm = normalizeProvenanceModuleKey(moduleKey);
		if (!(norm in this.latestProvenanceByModule)) return;
		const next = { ...this.latestProvenanceByModule };
		delete next[norm];
		this.latestProvenanceByModule = next;
	}

	/**
	 * Return the latest backend provenance envelope for a module (accepting alias keys).
	 */
	getModuleProvenance(moduleKey: string): CalculationProvenanceEnvelope | null {
		const norm = normalizeProvenanceModuleKey(moduleKey);
		return this.latestProvenanceByModule[norm] ?? null;
	}

	/**
	 * Return immutable CalcRun history filtered to one or more module keys.
	 */
	getModuleRunHistory(moduleKeys: string | string[]): CalculationProvenanceEnvelope[] {
		const keys = new Set(
			(Array.isArray(moduleKeys) ? moduleKeys : [moduleKeys]).map(normalizeProvenanceModuleKey)
		);
		return this.calcRunHistory.filter((r) =>
			keys.has(normalizeProvenanceModuleKey(String(r.module ?? '')))
		);
	}

	/**
	 * Hydrate immutable CalcRun history and per-module provenance envelopes for the active well.
	 */
	async refreshCalcRunHistory(
		projectId?: string | number | null,
		wellName?: string | null
	): Promise<CalculationProvenanceEnvelope[]> {
		const pid = projectId ?? workbench.projectId;
		const wid = wellName ?? workbench.wellId;
		if (!pid || !wid) {
			this.calcRunHistory = [];
			this.latestProvenanceByModule = {};
			return [];
		}
		try {
			const res = await fetchWellCalcRunsSilent(pid, wid);
			const runs = Array.isArray(res?.runs) ? (res.runs as CalculationProvenanceEnvelope[]) : [];
			this.calcRunHistory = runs;
			const nextMap = { ...this.latestProvenanceByModule };
			for (const run of runs) {
				const norm = normalizeProvenanceModuleKey(String(run.module ?? ''));
				if (!norm) continue;
				const existing = nextMap[norm];
				// Keep an unsaved in-memory preview unless a newer persisted run supersedes it
				if (existing && existing.saved === false) continue;
				if (!existing) {
					nextMap[norm] = { ...run, module: norm, saved: true };
				}
			}
			this.latestProvenanceByModule = nextMap;
			return runs;
		} catch {
			return this.calcRunHistory;
		}
	}

	/**
	 * Directly persist well-scoped manual overrides (`litho_manual_overrides` or
	 * `saturation_manual_overrides`) to `well.config_data` so intervals survive hard refreshes
	 * regardless of active zone/depth filters or pending curve saves.
	 */
	async saveWellManualOverrides(
		kind: 'litho' | 'saturation',
		overrides: (LithoOverride | FluidSwtOverride)[],
		bypass?: boolean
	): Promise<boolean> {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid || !wid) return false;

		const normalized = normalizeAndSortOverrides(clone(overrides ?? []));
		const effectiveBypass =
			typeof bypass === 'boolean'
				? bypass
				: kind === 'litho'
					? Boolean(workbench.lithoParams.bypassManualOverrides)
					: Boolean(workbench.saturationParams.bypassManualOverrides);

		if (kind === 'litho') {
			workbench.setWellLithoManualOverrides(wid, normalized as LithoOverride[]);
		} else {
			workbench.setWellManualOverrides(wid, normalized as FluidSwtOverride[]);
		}

		const topKey = kind === 'litho' ? 'litho_manual_overrides' : 'saturation_manual_overrides';
		const bypassKey =
			kind === 'litho'
				? 'litho_bypass_manual_overrides'
				: 'saturation_bypass_manual_overrides';

		this.config = {
			...this.config,
			[topKey]: normalized,
			[bypassKey]: effectiveBypass
		};

		// Keep any pending compute-time parameter snapshot in sync so bottom Save never writes stale overrides
		const modKey: ParamModuleKey = kind === 'litho' ? 'litho-poro' : 'saturation';
		const pendingSnap = this.pendingParamSnapshots[modKey];
		if (pendingSnap?.params) {
			if (
				kind === 'litho' &&
				pendingSnap.params.litho &&
				typeof pendingSnap.params.litho === 'object'
			) {
				pendingSnap.params.litho.manualOverrides = clone(normalized);
				pendingSnap.params.litho.bypassManualOverrides = effectiveBypass;
			} else if (kind === 'saturation') {
				pendingSnap.params.manualOverrides = clone(normalized);
				pendingSnap.params.bypassManualOverrides = effectiveBypass;
			}
		}

		const queueKey = `${pid}::${wid}::${kind}`;
		this._overrideSaveQueued[queueKey] = {
			pid,
			wid,
			kind,
			overrides: normalized,
			bypass: effectiveBypass
		};
		if (this._overrideSaveInFlight[queueKey]) {
			return true;
		}

		this._overrideSaveInFlight[queueKey] = true;
		let allOk = true;
		try {
			while (this._overrideSaveQueued[queueKey]) {
				const job = this._overrideSaveQueued[queueKey];
				delete this._overrideSaveQueued[queueKey];
				const jTopKey =
					job.kind === 'litho' ? 'litho_manual_overrides' : 'saturation_manual_overrides';
				const jBypassKey =
					job.kind === 'litho'
						? 'litho_bypass_manual_overrides'
						: 'saturation_bypass_manual_overrides';
				try {
					const res = await postJson<any>(
						`/quick_pp/workspace/projects/${encodeURIComponent(String(job.pid))}/wells/${encodeURIComponent(job.wid)}/config`,
						{
							extra: {
								[jTopKey]: job.overrides,
								[jBypassKey]: job.bypass
							}
						}
					);
					if (res?.persisted === false && !res?.demo_mode) {
						allOk = false;
						appStatus.warn(
							'Manual overrides were only stored in session memory (well record not found in DB).',
							job.wid
						);
					}
				} catch (e: any) {
					allOk = false;
					appStatus.warn(
						`Manual overrides could not be saved: ${e?.message ?? e}`,
						job.wid
					);
				}
			}
			return allOk;
		} finally {
			this._overrideSaveInFlight[queueKey] = false;
		}
	}

	/**
	 * Persist parameter snapshots for the given workflow modules into the well config, keyed by the
	 * zone / depth selection that was active when each module was computed. Modules without a
	 * compute-time snapshot are skipped unless listed in `forceCurrent` (snapshotted from current state).
	 */
	async persistModuleParams(
		moduleKeys: string[],
		forceCurrent: ParamModuleKey[] = []
	): Promise<boolean> {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid || !wid) return false;
		const entries: Array<{ module: ParamModuleKey } & ModuleParamsSnapshot> = [];
		const configOverrideSync: Record<string, any> = {};
		for (const k of new Set([...moduleKeys, ...forceCurrent])) {
			if (!isParamModuleKey(k)) continue;
			const rawSnap =
				this.pendingParamSnapshots[k] ??
				(forceCurrent.includes(k) ? snapshotModuleParams(k) : undefined);
			if (!rawSnap) continue;
			const snap = clone(rawSnap);
			// Always sync live well-level manual overrides & bypass flags so non-recomputing edits (e.g. comments) are never lost
			if (k === 'litho-poro') {
				const liveOvs = normalizeAndSortOverrides(
					clone(workbench.lithoParams.manualOverrides ?? [])
				);
				const liveBypass = Boolean(workbench.lithoParams.bypassManualOverrides);
				if (snap.params?.litho && typeof snap.params.litho === 'object') {
					snap.params.litho.manualOverrides = liveOvs;
					snap.params.litho.bypassManualOverrides = liveBypass;
				}
				configOverrideSync.litho_manual_overrides = liveOvs;
				configOverrideSync.litho_bypass_manual_overrides = liveBypass;
			} else if (k === 'saturation') {
				const liveOvs = normalizeAndSortOverrides(
					clone(workbench.saturationParams.manualOverrides ?? [])
				);
				const liveBypass = Boolean(workbench.saturationParams.bypassManualOverrides);
				if (snap.params && typeof snap.params === 'object') {
					snap.params.manualOverrides = liveOvs;
					snap.params.bypassManualOverrides = liveBypass;
				}
				configOverrideSync.saturation_manual_overrides = liveOvs;
				configOverrideSync.saturation_bypass_manual_overrides = liveBypass;
			}
			entries.push({ module: k, ...snap });
		}
		if (entries.length === 0) return false;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/module_params`,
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
			// Ignore late responses if the user switched wells meanwhile
			if (workbench.wellId !== wid) return false;
			if (res?.saved === false) {
				appStatus.warn('Parameters were not saved by the server.', wid);
				return false;
			}
			if (res?.persisted === false && !res?.demo_mode) {
				appStatus.warn(
					'Parameters were only stored in session memory (well record not found in DB).',
					wid
				);
				return false;
			}
			const mp = (res?.module_params ?? {}) as ModuleParamsMap;
			this.config = { ...this.config, ...configOverrideSync, module_params: mp };
			for (const e of entries) {
				delete this.pendingParamSnapshots[e.module];
			}
			moduleParams.markSaved(entries, mp);
			return true;
		} catch (e: any) {
			appStatus.warn(`Parameters could not be saved: ${e?.message ?? e}`, wid);
			return false;
		}
	}

	/**
	 * Apply bulk shift (+/-), scale (* or /), linear transform, clipping, despike, or depth shift
	 * to a curve across the full well, filtered interval, or brushed points, and optionally persist.
	 */
	async transformCurve(opts: {
		sourceCurve: string;
		targetCurve?: string;
		operation: CurveEditOperation;
		value?: number;
		scale?: number;
		offset?: number;
		minVal?: number | null;
		maxVal?: number | null;
		window?: number;
		scope?: 'full' | 'filtered' | 'brushed' | 'interval';
		minDepthM?: number | null;
		maxDepthM?: number | null;
		persist?: boolean;
	}) {
		const src = opts.sourceCurve.trim().toUpperCase();
		const dst = (opts.targetCurve?.trim() || src).toUpperCase();
		const currentArr = this.curves[src];
		const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		if (!currentArr || deptArr.length === 0) {
			throw new Error(`Curve ${src} not found in active well.`);
		}

		const oriName = src.endsWith('_ORI') ? null : `${src}_ORI`;
		const origArr = (oriName ? this.curves[oriName] : undefined) ??
			this.originalCurves[src] ?? [...currentArr];

		if (!this.originalCurves[src]) {
			this.originalCurves = { ...this.originalCurves, [src]: [...origArr] };
		}
		if (!this.committedBaseCurves[src]) {
			this.committedBaseCurves = { ...this.committedBaseCurves, [src]: [...currentArr] };
		}

		// Use committedBaseCurves when editing in-place so Apply Edit followed by Apply & Save does not double-edit
		const srcArr = dst === src ? (this.committedBaseCurves[src] ?? origArr) : currentArr;

		const scope = opts.scope ?? 'full';
		let targetIdxSet: Set<number>;
		if (scope === 'brushed' && workbench.brushedDepthIndices.size > 0) {
			targetIdxSet = new Set(workbench.brushedDepthIndices);
		} else if (scope === 'filtered') {
			targetIdxSet = new Set(this.visibleIndices);
		} else if (scope === 'interval') {
			const lo =
				opts.minDepthM !== null && opts.minDepthM !== undefined && Number.isFinite(opts.minDepthM)
					? opts.minDepthM
					: -Infinity;
			const hi =
				opts.maxDepthM !== null && opts.maxDepthM !== undefined && Number.isFinite(opts.maxDepthM)
					? opts.maxDepthM
					: Infinity;
			targetIdxSet = new Set<number>();
			for (let i = 0; i < deptArr.length; i++) {
				const d = deptArr[i];
				if (typeof d === 'number' && Number.isFinite(d) && d >= lo && d <= hi) {
					targetIdxSet.add(i);
				}
			}
		} else {
			targetIdxSet = new Set(deptArr.map((_, i) => i));
		}

		// Start from committed base curve so repeated previews/saves on the same interval are idempotent
		const baseTarget =
			scope !== 'full' && dst !== src && this.curves[dst]
				? [...this.curves[dst]]
				: [...srcArr];
		let result = [...baseTarget];

		const op = opts.operation;
		const val = Number(opts.value ?? 0);
		const scale = Number(opts.scale ?? 1);
		const offset = Number(opts.offset ?? 0);
		const minVal =
			opts.minVal !== undefined && opts.minVal !== null ? Number(opts.minVal) : null;
		const maxVal =
			opts.maxVal !== undefined && opts.maxVal !== null ? Number(opts.maxVal) : null;
		const win = Math.max(3, Math.round(Number(opts.window ?? 5)));

		if (op === 'depth_shift') {
			// Gap-safe linear shift (never interpolates straight lines across unlogged gaps)
			const shifted = gapSafeDepthShiftClient(deptArr, srcArr, val, targetIdxSet);
			for (const idx of targetIdxSet) {
				result[idx] = shifted[idx];
			}
		} else if (op === 'nullify') {
			for (const idx of targetIdxSet) {
				result[idx] = Number.NaN;
			}
		} else if (op === 'smooth') {
			const half = Math.floor(win / 2);
			for (const idx of targetIdxSet) {
				let s = 0;
				let c = 0;
				for (
					let k = Math.max(0, idx - half);
					k <= Math.min(srcArr.length - 1, idx + half);
					k++
				) {
					if (Number.isFinite(srcArr[k])) {
						s += srcArr[k];
						c++;
					}
				}
				result[idx] = c > 0 ? s / c : Number.NaN;
			}
		} else {
			for (const idx of targetIdxSet) {
				const x = srcArr[idx];
				if (!Number.isFinite(x)) {
					result[idx] = Number.NaN;
					continue;
				}
				if (op === 'add') {
					result[idx] = x + val;
				} else if (op === 'subtract') {
					result[idx] = x - val;
				} else if (op === 'multiply') {
					result[idx] = x * val;
				} else if (op === 'divide') {
					if (Math.abs(val) < 1e-12) throw new Error('Cannot divide by zero.');
					result[idx] = x / val;
				} else if (op === 'linear') {
					result[idx] = x * scale + offset;
				} else if (op === 'clip') {
					let y = x;
					if (minVal !== null && Number.isFinite(minVal) && y < minVal) y = minVal;
					if (maxVal !== null && Number.isFinite(maxVal) && y > maxVal) y = maxVal;
					result[idx] = y;
				} else if (op === 'null_outside') {
					let keep = true;
					if (minVal !== null && Number.isFinite(minVal) && x < minVal) keep = false;
					if (maxVal !== null && Number.isFinite(maxVal) && x > maxVal) keep = false;
					result[idx] = keep ? x : Number.NaN;
				}
			}
		}

		const newStats = computeSummaryStats(result, deptArr);
		const nextCurves: Record<string, number[]> = { ...this.curves, [dst]: result };
		const nextStats: Record<string, CurveSummaryStats> = { ...this.stats, [dst]: newStats };

		// Preserve original curve as <CURVE>_ORI when editing in-place
		if (dst === src && oriName && !nextCurves[oriName]) {
			const oriCopy = [...origArr];
			nextCurves[oriName] = oriCopy;
			nextStats[oriName] = computeSummaryStats(oriCopy, deptArr);
		}

		this.curves = nextCurves;
		this.stats = nextStats;
		workbench.selectedQaqcCurve = dst;

		const opSummary =
			op === 'add'
				? `shift ${val >= 0 ? '+' : ''}${val}`
				: op === 'subtract'
					? `shift -${val}`
					: op === 'multiply'
						? `×${val}`
						: op === 'divide'
							? `÷${val}`
							: op === 'linear'
								? `${scale}·X${offset >= 0 ? '+' : ''}${offset}`
								: op === 'depth_shift'
									? `depth shift ${val >= 0 ? '+' : ''}${val}m`
									: op === 'smooth'
										? `smooth (${win}pts)`
										: op;
		const priorDstProv = this.pendingCurveProvenance[dst] ?? this.curveProvenance[dst];
		const priorSrcProv = this.pendingCurveProvenance[src] ?? this.curveProvenance[src];
		const resolvedRoot =
			dst === src
				? (priorDstProv?.root_source ?? priorDstProv?.sources?.[0] ?? src)
				: (priorSrcProv?.root_source ?? src);
		const localProvEntry: CurveProvenanceEntry = {
			origin: 'transform',
			sources: [src],
			root_source: resolvedRoot,
			operation: opSummary,
			backup_curve: dst === src && oriName && nextCurves[oriName] ? oriName : priorDstProv?.backup_curve ?? null,
			backup_source:
				dst === src && oriName && nextCurves[oriName]
					? (priorDstProv?.backup_source ?? resolvedRoot)
					: priorDstProv?.backup_source ?? null
		};

		if (opts.persist && workbench.projectId && workbench.wellId) {
			this.isCalculating = true;
			try {
				const oriToSave = dst === src && oriName ? nextCurves[oriName] : null;
				const res = await postJson<{
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
					unit_warning?: string | null;
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/curve_edit`,
					{
						action: 'save_values',
						curve: src,
						target_curve: dst,
						depths: deptArr,
						values: result.map((v) => (Number.isFinite(v) ? v : null)),
						ori_curve: dst === src && oriName ? oriName : null,
						ori_values: oriToSave
							? oriToSave.map((v) => (Number.isFinite(v) ? v : null))
							: null,
						provenance_origin: 'transform',
						operation_summary: opSummary,
						save: true
					}
				);
				this.syncProvenanceFromServer(res, [dst]);
				const nextPending = { ...this.pendingModuleCurves };
				delete nextPending['qaqc-edit'];
				this.pendingModuleCurves = nextPending;
				this.lastSavedMessage =
					dst === src && oriName ? `Saved ${dst} (kept ${oriName}) ✓` : `Saved ${dst} ✓`;
				appStatus.success(
					dst === src && oriName
						? `Saved ${dst} & preserved ${oriName} (${targetIdxSet.size.toLocaleString()} pts)`
						: `Saved curve ${dst} (${targetIdxSet.size.toLocaleString()} pts edited)`,
					workbench.wellId
				);
			} finally {
				this.isCalculating = false;
			}
		} else {
			this.pendingCurveProvenance = {
				...this.pendingCurveProvenance,
				[dst]: localProvEntry
			};
			const editedCols = [dst];
			if (dst === src && oriName && nextCurves[oriName]) {
				editedCols.push(oriName);
			}
			this.markModuleComputed('qaqc-edit', editedCols);
			appStatus.success(
				dst === src && oriName
					? `Previewed ${dst} (${op}, ${oriName} preserved)`
					: `Updated ${dst} in memory (${op}, ${targetIdxSet.size.toLocaleString()} pts)`,
				workbench.wellId ?? undefined
			);
		}
	}

	async duplicateCurve(
		sourceCurve: string,
		targetCurve: string,
		persist: boolean = true,
		preserveOri: boolean = false
	) {
		const src = sourceCurve.trim().toUpperCase();
		const dst = targetCurve.trim().toUpperCase().replace(/\s+/g, '_');
		if (!dst) throw new Error('Please enter a new curve mnemonic.');
		if (['DEPTH', 'DEPT', 'WELL_NAME', 'ZONES'].includes(dst)) {
			throw new Error(`Cannot overwrite reserved column ${dst}`);
		}
		const srcArr = this.curves[src];
		if (!srcArr) throw new Error(`Source curve ${src} not found.`);

		const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const copyArr = [...srcArr];
		const existingDst = this.curves[dst];
		const oriName =
			preserveOri && existingDst && dst !== src && !dst.endsWith('_ORI')
				? `${dst}_ORI`
				: null;

		const nextCurves: Record<string, number[]> = { ...this.curves, [dst]: copyArr };
		const nextStats: Record<string, CurveSummaryStats> = {
			...this.stats,
			[dst]: computeSummaryStats(copyArr, deptArr)
		};
		if (oriName && existingDst && !nextCurves[oriName]) {
			const oriCopy = [...existingDst];
			nextCurves[oriName] = oriCopy;
			nextStats[oriName] = computeSummaryStats(oriCopy, deptArr);
		}
		this.curves = nextCurves;
		this.originalCurves = { ...this.originalCurves, [dst]: [...copyArr] };
		this.stats = nextStats;

		// Optimistically update canonical curve provenance (never mutates immutable curve_lineage)
		const srcProv = this.pendingCurveProvenance[src] ?? this.curveProvenance[src];
		const priorDstProv = this.curveProvenance[dst];
		const rootSrc = srcProv?.root_source ?? src;
		const optimisticEntry: CurveProvenanceEntry = {
			origin: 'duplicate',
			sources: [src],
			root_source: rootSrc,
			operation: `Duplicated from ${src}`,
			backup_curve: oriName && nextCurves[oriName] ? oriName : priorDstProv?.backup_curve ?? null,
			backup_source:
				oriName && nextCurves[oriName]
					? (priorDstProv?.backup_source ?? priorDstProv?.root_source ?? priorDstProv?.sources?.[0] ?? dst)
					: priorDstProv?.backup_source ?? null
		};
		this.curveProvenance = { ...this.curveProvenance, [dst]: optimisticEntry };
		this.renamedCurves = { ...this.renamedCurves, [dst]: src };
		workbench.selectedQaqcCurve = dst;

		if (persist && workbench.projectId && workbench.wellId) {
			this.isCalculating = true;
			try {
				const res = await postJson<{
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
					unit_warning?: string | null;
					ori_curve?: string | null;
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/curve_edit`,
					{
						action: 'duplicate',
						curve: src,
						target_curve: dst,
						preserve_ori: preserveOri,
						save: true
					}
				);
				this.syncProvenanceFromServer(res, [dst]);
				this.lastSavedMessage = res?.ori_curve
					? `Duplicated ${src} → ${dst} (kept ${res.ori_curve}) ✓`
					: `Duplicated ${src} → ${dst} ✓`;
				appStatus.success(`Duplicated curve ${src} → ${dst}`, workbench.wellId);
			} finally {
				this.isCalculating = false;
			}
		}
	}

	async renameCurve(
		sourceCurve: string,
		targetCurve: string,
		persist: boolean = true,
		preserveOri: boolean = false
	) {
		const src = sourceCurve.trim().toUpperCase();
		const dst = targetCurve.trim().toUpperCase().replace(/\s+/g, '_');
		if (!dst || dst === src) throw new Error('Please enter a different target curve mnemonic.');
		if (
			['DEPTH', 'DEPT', 'WELL_NAME', 'ZONES'].includes(src) ||
			['DEPTH', 'DEPT', 'WELL_NAME', 'ZONES'].includes(dst)
		) {
			throw new Error('Cannot rename protected depth/zone columns.');
		}
		const srcArr = this.curves[src];
		if (!srcArr) throw new Error(`Curve ${src} not found.`);

		const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const existingDst = this.curves[dst];
		const oriName =
			preserveOri && existingDst && !dst.endsWith('_ORI') ? `${dst}_ORI` : null;

		const nextCurves: Record<string, number[]> = { ...this.curves, [dst]: [...srcArr] };
		delete nextCurves[src];
		const nextStats: Record<string, CurveSummaryStats> = {
			...this.stats,
			[dst]: this.stats[src] ?? computeSummaryStats(srcArr, deptArr)
		};
		delete nextStats[src];
		if (oriName && existingDst && !nextCurves[oriName]) {
			const oriCopy = [...existingDst];
			nextCurves[oriName] = oriCopy;
			nextStats[oriName] = computeSummaryStats(oriCopy, deptArr);
		}
		this.curves = nextCurves;
		this.stats = nextStats;

		if (this.originalCurves[src]) {
			const nextOrig = { ...this.originalCurves, [dst]: this.originalCurves[src] };
			delete nextOrig[src];
			this.originalCurves = nextOrig;
		}

		// Update canonical curve provenance without mutating immutable header.curve_lineage
		const srcProv = this.pendingCurveProvenance[src] ?? this.curveProvenance[src];
		const priorDstProv = this.curveProvenance[dst];
		const rootSrc = srcProv?.root_source ?? src;
		const nextProv = { ...this.curveProvenance };
		delete nextProv[src];
		nextProv[dst] = {
			origin: 'rename',
			sources: [src],
			root_source: rootSrc,
			operation: `Renamed from ${src}`,
			backup_curve: oriName && nextCurves[oriName] ? oriName : priorDstProv?.backup_curve ?? null,
			backup_source:
				oriName && nextCurves[oriName]
					? (priorDstProv?.backup_source ?? priorDstProv?.root_source ?? priorDstProv?.sources?.[0] ?? dst)
					: priorDstProv?.backup_source ?? null
		};
		this.curveProvenance = nextProv;
		const nextPendingProv = { ...this.pendingCurveProvenance };
		delete nextPendingProv[src];
		this.pendingCurveProvenance = nextPendingProv;

		const nextRenames = { ...this.renamedCurves };
		delete nextRenames[src];
		nextRenames[dst] = src;
		this.renamedCurves = nextRenames;

		workbench.selectedQaqcCurve = dst;

		if (persist && workbench.projectId && workbench.wellId) {
			this.isCalculating = true;
			try {
				const res = await postJson<{
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
					unit_warning?: string | null;
					ori_curve?: string | null;
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/curve_edit`,
					{
						action: 'rename',
						curve: src,
						target_curve: dst,
						preserve_ori: preserveOri,
						save: true
					}
				);
				this.syncProvenanceFromServer(res, [src, dst]);
				this.lastSavedMessage = res?.ori_curve
					? `Renamed ${src} → ${dst} (kept ${res.ori_curve}) ✓`
					: `Renamed ${src} → ${dst} ✓`;
				appStatus.success(`Renamed curve ${src} → ${dst}`, workbench.wellId);
			} finally {
				this.isCalculating = false;
			}
		}
	}

	async deleteCurve(curveName: string, persist: boolean = true) {
		const src = curveName.trim().toUpperCase();
		if (['DEPTH', 'DEPT', 'WELL_NAME', 'ZONES'].includes(src)) {
			throw new Error(`Cannot delete protected column ${src}`);
		}
		if (!this.curves[src]) return;

		const nextCurves = { ...this.curves };
		delete nextCurves[src];
		this.curves = nextCurves;

		const nextStats = { ...this.stats };
		delete nextStats[src];
		this.stats = nextStats;

		const nextProv = { ...this.curveProvenance };
		delete nextProv[src];
		this.curveProvenance = nextProv;

		const nextPendingProv = { ...this.pendingCurveProvenance };
		delete nextPendingProv[src];
		this.pendingCurveProvenance = nextPendingProv;

		const nextRenames = { ...this.renamedCurves };
		delete nextRenames[src];
		this.renamedCurves = nextRenames;

		if (workbench.selectedQaqcCurve === src) {
			const remaining = Object.keys(nextCurves).filter(
				(k) => k !== 'DEPT' && k !== 'DEPTH' && k !== 'WELL_NAME' && k !== 'ZONES'
			);
			workbench.selectedQaqcCurve = remaining[0] ?? 'GR';
		}

		if (persist && workbench.projectId && workbench.wellId) {
			this.isCalculating = true;
			try {
				const res = await postJson<{
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/curve_edit`,
					{
						action: 'delete',
						curve: src,
						save: true
					}
				);
				this.syncProvenanceFromServer(res, [src]);
				this.lastSavedMessage = `Deleted ${src} ✓`;
				appStatus.success(`Deleted curve ${src}`, workbench.wellId);
			} finally {
				this.isCalculating = false;
			}
		}
	}

	async previewDepthInterval(opts: {
		mode: DepthIntervalMode;
		condition: DepthIntervalCondition;
		topDepth?: number | null;
		bottomDepth?: number | null;
		depthUnit: string;
		inclusive?: boolean;
		curves?: string[];
		includeOriBackups?: boolean;
	}): Promise<DepthIntervalPreviewResponse> {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid || !wid) throw new Error('No active project or well selected.');
		return postJson<DepthIntervalPreviewResponse>(
			`/api/v1/wells/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/depth-interval/preview`,
			{
				mode: opts.mode,
				condition: opts.condition,
				top_depth: opts.topDepth ?? null,
				bottom_depth: opts.bottomDepth ?? null,
				depth_unit: opts.depthUnit,
				inclusive: Boolean(opts.inclusive),
				curves: opts.curves ?? null,
				include_ori_backups:
					opts.includeOriBackups !== undefined ? opts.includeOriBackups : null
			}
		);
	}

	async applyDepthInterval(opts: {
		mode: DepthIntervalMode;
		condition: DepthIntervalCondition;
		topDepth?: number | null;
		bottomDepth?: number | null;
		depthUnit: string;
		inclusive?: boolean;
		curves?: string[];
		includeOriBackups?: boolean;
		snapshotBeforeDelete?: boolean;
		pruneAncillary?: boolean;
		confirm: boolean;
	}): Promise<DepthIntervalApplyResponse> {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid || !wid) throw new Error('No active project or well selected.');
		this.isCalculating = true;
		try {
			const res = await postJson<DepthIntervalApplyResponse>(
				`/api/v1/wells/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/depth-interval/apply`,
				{
					mode: opts.mode,
					condition: opts.condition,
					top_depth: opts.topDepth ?? null,
					bottom_depth: opts.bottomDepth ?? null,
					depth_unit: opts.depthUnit,
					inclusive: Boolean(opts.inclusive),
					curves: opts.curves ?? null,
					include_ori_backups:
						opts.includeOriBackups !== undefined ? opts.includeOriBackups : null,
					snapshot_before_delete: opts.snapshotBeforeDelete !== false,
					prune_ancillary: Boolean(opts.pruneAncillary),
					confirm: opts.confirm
				}
			);
			if (res.applied) {
				await this.loadWellBundle(pid, wid);
				this.lastSavedMessage = res.snapshot_version
					? `${res.message} (backup v${res.snapshot_version}) ✓`
					: `${res.message} ✓`;
				appStatus.success(res.message, wid);
			}
			return res;
		} finally {
			this.isCalculating = false;
		}
	}

	async listDepthSnapshots(): Promise<DepthTrimSnapshotEntry[]> {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid || !wid) return [];
		const res = await getJson<{ snapshots?: DepthTrimSnapshotEntry[] }>(
			`/api/v1/wells/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/depth-interval/snapshots`
		);
		return Array.isArray(res.snapshots) ? res.snapshots : [];
	}

	async restoreDepthSnapshot(curveVersion?: number | null): Promise<DepthSnapshotRestoreResponse> {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid || !wid) throw new Error('No active project or well selected.');
		this.isCalculating = true;
		try {
			const res = await postJson<DepthSnapshotRestoreResponse>(
				`/api/v1/wells/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/depth-interval/restore`,
				{
					curve_version: curveVersion ?? null
				}
			);
			await this.loadWellBundle(pid, wid);
			this.lastSavedMessage = `Restored Parquet snapshot v${res.restored_version} ✓`;
			appStatus.success(res.message, wid);
			return res;
		} finally {
			this.isCalculating = false;
		}
	}

	/**
	 * Return log depth indices belonging to one or more formation/zone names.
	 */
	resolveIndicesForZones(zoneNames: string[]): number[] {
		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		if (dept.length === 0 || !zoneNames.length) return [];
		const allowed = new Set(zoneNames.map((z) => z.trim()).filter(Boolean));
		if (allowed.size === 0) return [];
		const sortedTops = [...this.tops].sort((a, b) => a.depth - b.depth);

		const out: number[] = [];
		for (let i = 0; i < dept.length; i++) {
			const d = dept[i];
			if (typeof d !== 'number' || !Number.isFinite(d)) continue;
			let zName = this.zonesColumn[i] ?? null;
			if (!zName && sortedTops.length > 0) {
				for (let t = sortedTops.length - 1; t >= 0; t--) {
					if (d >= sortedTops[t].depth) {
						zName = sortedTops[t].name;
						break;
					}
				}
			}
			if (zName && allowed.has(zName.trim())) {
				out.push(i);
			}
		}
		return out;
	}

	/**
	 * Clear calculated/evaluated curves either top-to-bottom (full well),
	 * for specific formations/zones, or within the active depth/zone filter.
	 */
	async clearCalculatedCurves(opts?: {
		scope?: 'full' | 'formation' | 'filtered' | 'selection';
		zones?: string[];
		targetIndices?: number[];
		groups?: CalculatedCurveGroupKey[];
		curves?: string[];
		persist?: boolean;
	}): Promise<{ clearedCurves: string[]; clearedRows: number }> {
		const scope = opts?.scope ?? 'full';
		const persist = opts?.persist ?? true;
		const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];

		let candidateMnemonics: string[];
		if (opts?.curves && opts.curves.length > 0) {
			candidateMnemonics = opts.curves
				.map((c) => c.trim().toUpperCase())
				.filter((c) => Boolean(c) && !['DEPTH', 'DEPT', 'WELL_NAME', 'ZONES'].includes(c));
		} else if (opts?.groups && opts.groups.length > 0) {
			candidateMnemonics = Array.from(
				new Set(opts.groups.flatMap((g) => CALCULATED_CURVE_GROUPS[g]?.curves ?? []))
			);
		} else {
			candidateMnemonics = [...ALL_CALCULATED_CURVE_MNEMONICS];
		}

		const targetCurves = candidateMnemonics.filter((c) => Boolean(this.curves[c]));
		if (targetCurves.length === 0) {
			appStatus.info('No matching calculated curves to clear', workbench.wellId ?? undefined);
			return { clearedCurves: [], clearedRows: 0 };
		}

		const groupSet = new Set<CalculatedCurveGroupKey>(
			opts?.groups && opts.groups.length > 0
				? opts.groups
				: (Object.keys(CALCULATED_CURVE_GROUPS) as CalculatedCurveGroupKey[])
		);

		if (scope === 'full') {
			const nextCurves = { ...this.curves };
			const nextOrig = { ...this.originalCurves };
			const nextCommitted = { ...this.committedBaseCurves };
			const nextStats = { ...this.stats };

			for (const c of targetCurves) {
				delete nextCurves[c];
				delete nextOrig[c];
				delete nextCommitted[c];
				delete nextStats[c];
			}

			this.curves = nextCurves;
			this.originalCurves = nextOrig;
			this.committedBaseCurves = nextCommitted;
			this.stats = nextStats;

			// Clear pending module curves for cleared curves
			const clearedSet = new Set(targetCurves);
			const nextPending: Record<string, string[]> = {};
			for (const [mKey, cols] of Object.entries(this.pendingModuleCurves)) {
				const rem = cols.filter((col) => !clearedSet.has(col));
				if (rem.length > 0) nextPending[mKey] = rem;
			}
			this.pendingModuleCurves = nextPending;

			if (
				groupSet.has('ressum') ||
				clearedSet.has('PHIT') ||
				clearedSet.has('SWT') ||
				clearedSet.has('PHIE') ||
				clearedSet.has('SWE')
			) {
				this.zonalSummary = [];
				this.zonalSummarySource = null;
				this.ressumCutoffsSensitivity = null;
			}
			if (groupSet.has('litho_poro') || clearedSet.has('PHIT')) {
				this.poroCoreMetrics = null;
				this.poroGrainDensityProvenance = null;
				this.porosityComparison = null;
				this.porosityComparisonError = null;
			}
			if (
				clearedSet.has('PHIT_SAND') ||
				clearedSet.has('VSH_LAM') ||
				clearedSet.has('RT_MOD')
			) {
				workbench.tsParams.enabled = false;
			}
			if (groupSet.has('perm') || clearedSet.has('PERM')) {
				this.permCoreMetrics = null;
				this.permeabilityComparison = null;
				this.permeabilityComparisonError = null;
			}

			if (clearedSet.has(workbench.selectedQaqcCurve)) {
				const remaining = Object.keys(nextCurves).filter(
					(k) => k !== 'DEPT' && k !== 'DEPTH' && k !== 'WELL_NAME' && k !== 'ZONES'
				);
				workbench.selectedQaqcCurve = remaining.includes('GR')
					? 'GR'
					: (remaining[0] ?? 'GR');
			}

			if (workbench.projectId && workbench.wellId) {
				this.isCalculating = true;
				try {
					const res = await postJson<{
						curve_provenance?: Record<string, CurveProvenanceEntry>;
						stale_curves?: string[];
					}>(
						`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/clear_calculated`,
						{
							scope: 'full',
							groups: opts?.groups ?? null,
							curves: targetCurves,
							save: persist
						}
					);
					if (res) this.syncProvenanceFromServer(res, targetCurves);
				} finally {
					this.isCalculating = false;
				}
			}

			workbench.conditioningRevision += 1;
			workbench.missingMatrixRevision += 1;
			if (typeof window !== 'undefined') {
				window.dispatchEvent(
					new CustomEvent('quickpp:conditioning-changed', {
						detail: { scope: 'single-well', action: 'clear', curves: targetCurves }
					})
				);
			}

			const msg = `Cleared ${targetCurves.length} calculated curve${targetCurves.length === 1 ? '' : 's'} (Top–Bottom) ✓`;
			this.lastSavedMessage = msg;
			appStatus.success(
				`Cleared ${targetCurves.length} calculated curves across full well (${targetCurves.slice(0, 6).join(', ')}${targetCurves.length > 6 ? '…' : ''})`,
				workbench.wellId ?? undefined
			);
			return { clearedCurves: targetCurves, clearedRows: deptArr.length };
		}

		// Partial clear: 'formation', 'filtered', or 'selection'
		const zonesToUse =
			scope === 'formation' ? (opts?.zones ?? []).filter(Boolean) : workbench.selectedZones;
		const targetIndices =
			scope === 'selection'
				? (opts?.targetIndices ?? Array.from(this.getBrushedCalculationIndices() ?? []))
				: scope === 'formation'
					? this.resolveIndicesForZones(zonesToUse)
					: this.visibleIndices;

		if (targetIndices.length === 0) {
			appStatus.info(
				'No depth rows matched the selected formation/interval to clear',
				workbench.wellId ?? undefined
			);
			return { clearedCurves: [], clearedRows: 0 };
		}

		const nextCurves = { ...this.curves };
		const nextCommitted = { ...this.committedBaseCurves };
		const nextStats = { ...this.stats };
		const droppedSet = new Set<string>();

		for (const c of targetCurves) {
			const arr = nextCurves[c];
			if (!arr) continue;
			const copy = [...arr];
			for (const idx of targetIndices) {
				if (idx >= 0 && idx < copy.length) {
					copy[idx] = Number.NaN;
				}
			}
			const hasFinite = copy.some((v) => typeof v === 'number' && Number.isFinite(v));
			if (hasFinite) {
				nextCurves[c] = copy;
				nextCommitted[c] = [...copy];
				nextStats[c] = computeSummaryStats(copy, deptArr);
			} else {
				delete nextCurves[c];
				delete nextCommitted[c];
				delete nextStats[c];
				droppedSet.add(c);
			}
		}

		this.curves = nextCurves;
		this.committedBaseCurves = nextCommitted;
		this.stats = nextStats;

		if (droppedSet.has(workbench.selectedQaqcCurve)) {
			const remaining = Object.keys(nextCurves).filter(
				(k) => k !== 'DEPT' && k !== 'DEPTH' && k !== 'WELL_NAME' && k !== 'ZONES'
			);
			workbench.selectedQaqcCurve = remaining.includes('GR') ? 'GR' : (remaining[0] ?? 'GR');
		}
		if (
			(droppedSet.has('PHIT_SAND') || droppedSet.has('VSH_LAM')) &&
			!nextCurves['PHIT_SAND'] &&
			!nextCurves['VSH_LAM']
		) {
			workbench.tsParams.enabled = false;
		}

		const clearedDepths = targetIndices
			.map((i) => deptArr[i])
			.filter((d): d is number => typeof d === 'number' && Number.isFinite(d));

		if (workbench.projectId && workbench.wellId) {
			this.isCalculating = true;
			try {
				const res = await postJson<{
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/clear_calculated`,
					{
						scope: scope === 'selection' ? 'filtered' : scope,
						zones: scope === 'selection' ? null : zonesToUse.length > 0 ? zonesToUse : null,
						min_depth:
							scope === 'filtered' ? (workbench.depthFilter?.min ?? null) : null,
						max_depth:
							scope === 'filtered' ? (workbench.depthFilter?.max ?? null) : null,
						depths: clearedDepths,
						groups: opts?.groups ?? null,
						curves: targetCurves,
						save: persist
					}
				);
				if (res) this.syncProvenanceFromServer(res, targetCurves);
			} finally {
				this.isCalculating = false;
			}
		}

		workbench.conditioningRevision += 1;
		workbench.missingMatrixRevision += 1;
		if (typeof window !== 'undefined') {
			window.dispatchEvent(
				new CustomEvent('quickpp:conditioning-changed', {
					detail: { scope: 'single-well', action: 'clear', curves: targetCurves }
				})
			);
		}

		const scopeDesc =
			scope === 'selection'
				? `in brushed selection (${targetIndices.length.toLocaleString()} pts)`
				: scope === 'formation' && zonesToUse.length > 0
					? `in ${zonesToUse.join(', ')}`
					: `in filtered interval (${targetIndices.length.toLocaleString()} pts)`;
		const msg = `Cleared ${targetCurves.length} calc curve${targetCurves.length === 1 ? '' : 's'} ${scopeDesc} ✓`;
		this.lastSavedMessage = msg;
		appStatus.success(msg, workbench.wellId ?? undefined);
		return { clearedCurves: targetCurves, clearedRows: targetIndices.length };
	}

	commitCurveEditBase(curveName: string) {
		const src = curveName.trim().toUpperCase();
		if (!src || !this.curves[src]) return;
		this.committedBaseCurves = { ...this.committedBaseCurves, [src]: [...this.curves[src]] };
	}

	get oriBackedUpCurves(): string[] {
		const out: string[] = [];
		for (const key of Object.keys(this.curves)) {
			const up = key.trim().toUpperCase();
			if (
				up.endsWith('_ORI') &&
				up !== 'CPORE_ORI' &&
				up !== 'CPERM_ORI' &&
				up.length > 4
			) {
				const base = up.slice(0, -4);
				if (!['DEPTH', 'DEPT', 'WELL_NAME', 'ZONES'].includes(base)) {
					out.push(base);
				}
			}
		}
		return out.sort();
	}

	async restoreCurveSnapshot(
		curveName: string,
		persist: boolean = false,
		dropOri: boolean = true
	) {
		const src = curveName.trim().toUpperCase();
		const oriName = src.endsWith('_ORI') ? null : `${src}_ORI`;
		const orig = (oriName ? this.curves[oriName] : undefined) ?? this.originalCurves[src];
		if (!orig) return;
		const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const nextCurves = { ...this.curves, [src]: [...orig] };
		const nextCommitted = { ...this.committedBaseCurves, [src]: [...orig] };
		const nextStats = { ...this.stats, [src]: computeSummaryStats(orig, deptArr) };
		if (dropOri && oriName && nextCurves[oriName]) {
			delete nextCurves[oriName];
			delete nextCommitted[oriName];
			delete nextStats[oriName];
		}
		this.curves = nextCurves;
		this.committedBaseCurves = nextCommitted;
		this.stats = nextStats;

		const clearSet = new Set([src, ...(oriName ? [oriName] : [])]);
		const nextPending: Record<string, string[]> = {};
		for (const [mKey, cols] of Object.entries(this.pendingModuleCurves)) {
			const rem = cols.filter((col) => !clearSet.has(col));
			if (rem.length > 0) nextPending[mKey] = rem;
		}
		this.pendingModuleCurves = nextPending;
		const nextPendingProv = { ...this.pendingCurveProvenance };
		delete nextPendingProv[src];
		this.pendingCurveProvenance = nextPendingProv;

		if (workbench.projectId && workbench.wellId) {
			if (oriName) {
				const res = await postJson<{
					well_summaries?: Array<{
						well_name: string;
						curve_provenance?: Record<string, CurveProvenanceEntry>;
						stale_curves?: string[];
					}>;
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/qaqc/reset`,
					{
						action: 'restore_ori',
						well_names: [workbench.wellId],
						curves: [src],
						drop_ori: dropOri,
						save: persist
					}
				);
				const summary = res?.well_summaries?.[0];
				if (summary) this.syncProvenanceFromServer(summary, [src]);
			} else if (persist) {
				const res = await postJson<{
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/curve_edit`,
					{
						action: 'save_values',
						curve: src,
						target_curve: src,
						depths: deptArr,
						values: orig.map((v) => (Number.isFinite(v) ? v : null)),
						operation_summary: 'Restored original values',
						save: true
					}
				);
				this.syncProvenanceFromServer(res, [src]);
			}
			if (persist) this.lastSavedMessage = `Restored ${src} ✓`;
		}
		appStatus.info(`Restored original values for ${src}`, workbench.wellId ?? undefined);
	}

	async restoreMultipleCurvesFromOri(
		curves?: string[],
		persist: boolean = true,
		dropOri: boolean = true
	): Promise<string[]> {
		const candidates =
			curves && curves.length > 0
				? curves.map((c) => c.trim().toUpperCase().replace(/_ORI$/, ''))
				: this.oriBackedUpCurves;
		const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const nextCurves = { ...this.curves };
		const nextCommitted = { ...this.committedBaseCurves };
		const nextStats = { ...this.stats };
		const restored: string[] = [];

		for (const base of candidates) {
			const oriName = `${base}_ORI`;
			const orig = nextCurves[oriName] ?? this.originalCurves[base];
			if (!orig) continue;
			nextCurves[base] = [...orig];
			nextCommitted[base] = [...orig];
			nextStats[base] = computeSummaryStats(orig, deptArr);
			if (dropOri && nextCurves[oriName]) {
				delete nextCurves[oriName];
				delete nextCommitted[oriName];
				delete nextStats[oriName];
			}
			restored.push(base);
		}
		if (restored.length === 0) return [];

		this.curves = nextCurves;
		this.committedBaseCurves = nextCommitted;
		this.stats = nextStats;

		const clearSet = new Set(restored.flatMap((b) => [b, `${b}_ORI`]));
		const nextPending: Record<string, string[]> = {};
		for (const [mKey, cols] of Object.entries(this.pendingModuleCurves)) {
			const rem = cols.filter((col) => !clearSet.has(col));
			if (rem.length > 0) nextPending[mKey] = rem;
		}
		this.pendingModuleCurves = nextPending;
		const nextPendingProv = { ...this.pendingCurveProvenance };
		for (const b of restored) delete nextPendingProv[b];
		this.pendingCurveProvenance = nextPendingProv;

		if (workbench.projectId && workbench.wellId) {
			this.isCalculating = true;
			try {
				const res = await postJson<{
					well_summaries?: Array<{
						well_name: string;
						curve_provenance?: Record<string, CurveProvenanceEntry>;
						stale_curves?: string[];
					}>;
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/qaqc/reset`,
					{
						action: 'restore_ori',
						well_names: [workbench.wellId],
						curves: restored,
						drop_ori: dropOri,
						save: persist
					}
				);
				const summary = res?.well_summaries?.[0];
				if (summary) this.syncProvenanceFromServer(summary, restored);
			} finally {
				this.isCalculating = false;
			}
		}

		workbench.conditioningRevision += 1;
		workbench.missingMatrixRevision += 1;
		if (typeof window !== 'undefined') {
			window.dispatchEvent(
				new CustomEvent('quickpp:conditioning-changed', {
					detail: { scope: 'single-well', action: 'restore_ori', curves: restored }
				})
			);
		}
		const msg = `Restored ${restored.join(', ')} to raw baseline ✓`;
		this.lastSavedMessage = msg;
		appStatus.success(msg, workbench.wellId ?? undefined);
		return restored;
	}

	/**
	 * Splice two or more curves (different log runs across different depth intervals)
	 * into a single continuous target curve, with overlap handling, optional bias matching,
	 * and optional gap interpolation.
	 */
	async spliceCurves(opts: {
		sourceCurves: string[];
		sourceIntervals?: Record<string, SpliceInterval>;
		targetCurve: string;
		overlapMode?: CurveSpliceOverlapMode;
		spliceDepth?: number | null;
		autoLevelOverlap?: boolean;
		interpolateGaps?: boolean;
		maxGapMeters?: number;
		persist?: boolean;
	}) {
		const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		if (deptArr.length === 0) {
			throw new Error('No depth grid loaded for active well.');
		}

		const validSources = opts.sourceCurves
			.map((c) => c.trim().toUpperCase())
			.filter(
				(c, idx, self) => Boolean(c) && Boolean(this.curves[c]) && self.indexOf(c) === idx
			);
		if (validSources.length < 2) {
			throw new Error('Select at least two distinct curves to splice.');
		}

		const dst = (opts.targetCurve.trim() || validSources[0]).toUpperCase().replace(/\s+/g, '_');
		if (['DEPTH', 'DEPT', 'WELL_NAME', 'ZONES'].includes(dst)) {
			throw new Error(`Cannot overwrite reserved column ${dst}`);
		}

		const existingDst = this.curves[dst];
		const oriName = existingDst && !dst.endsWith('_ORI') ? `${dst}_ORI` : null;
		const origDstArr = existingDst
			? ((oriName ? this.curves[oriName] : undefined) ??
				this.originalCurves[dst] ?? [...existingDst])
			: null;

		for (const source of validSources) {
			const values = source === dst && origDstArr ? origDstArr : this.curves[source];
			validateSpliceInterval(source, deptArr, values, opts.sourceIntervals?.[source]);
		}

		if (existingDst && origDstArr && !this.originalCurves[dst]) {
			this.originalCurves = { ...this.originalCurves, [dst]: [...origDstArr] };
		}

		// Use un-spliced base snapshot when dst is one of the source curves so repeated previews are idempotent
		const getRunArray = (col: string): number[] => {
			const values = col === dst && origDstArr ? origDstArr : (this.curves[col] ?? []);
			return selectSpliceInterval(deptArr, values, opts.sourceIntervals?.[col]);
		};

		const ovMode: CurveSpliceOverlapMode = opts.overlapMode ?? 'blend';
		const autoLevel = Boolean(opts.autoLevelOverlap);
		const interpGaps = Boolean(opts.interpolateGaps);
		const maxGapM = Math.max(0.2, Number(opts.maxGapMeters ?? 2.0));

		let acc = getRunArray(validSources[0]);

		for (let k = 1; k < validSources.length; k++) {
			const nxt = getRunArray(validSources[k]);
			const n = deptArr.length;

			let overlapCount = 0;
			let diffSum = 0;
			let ovTop = Infinity;
			let ovBot = -Infinity;
			let topA = Infinity;
			let topB = Infinity;

			for (let i = 0; i < n; i++) {
				const d = deptArr[i];
				if (!Number.isFinite(d)) continue;
				const va = acc[i];
				const vb = nxt[i];
				const fa = Number.isFinite(va);
				const fb = Number.isFinite(vb);
				if (fa && d < topA) topA = d;
				if (fb && d < topB) topB = d;
				if (fa && fb) {
					overlapCount++;
					diffSum += va - vb;
					if (d < ovTop) ovTop = d;
					if (d > ovBot) ovBot = d;
				}
			}

			if (autoLevel && overlapCount > 0) {
				const biasDelta = diffSum / overlapCount;
				for (let i = 0; i < n; i++) {
					if (Number.isFinite(nxt[i])) {
						nxt[i] += biasDelta;
					}
				}
			}

			const cutoffDepth =
				opts.spliceDepth !== undefined &&
				opts.spliceDepth !== null &&
				Number.isFinite(Number(opts.spliceDepth))
					? Number(opts.spliceDepth)
					: overlapCount > 0
						? 0.5 * (ovTop + ovBot)
						: 0.5 *
							((Number.isFinite(topA) ? topA : 0) +
								(Number.isFinite(topB) ? topB : 0));

			const aIsUpper =
				(Number.isFinite(topA) ? topA : 0) <= (Number.isFinite(topB) ? topB : 0);
			const ovSpan = ovBot - ovTop;

			const combined = new Array<number>(n).fill(Number.NaN);
			for (let i = 0; i < n; i++) {
				const d = deptArr[i];
				const va = acc[i];
				const vb = nxt[i];
				const fa = Number.isFinite(va);
				const fb = Number.isFinite(vb);

				if (!fa && !fb) {
					combined[i] = Number.NaN;
				} else if (fa && !fb) {
					combined[i] = va;
				} else if (!fa && fb) {
					combined[i] = vb;
				} else {
					// Both runs have finite data at depth d
					if (ovMode === 'keep_first') {
						combined[i] = va;
					} else if (ovMode === 'keep_last') {
						combined[i] = vb;
					} else if (ovMode === 'mean') {
						combined[i] = 0.5 * (va + vb);
					} else if (ovMode === 'splice_depth') {
						const upperVal = aIsUpper ? va : vb;
						const lowerVal = aIsUpper ? vb : va;
						combined[i] = d <= cutoffDepth ? upperVal : lowerVal;
					} else {
						// 'blend': smooth linear feather across [ovTop, ovBot]
						if (ovSpan > 1e-6 && Number.isFinite(d)) {
							const w = Math.max(0, Math.min(1, (d - ovTop) / ovSpan));
							combined[i] = aIsUpper ? (1 - w) * va + w * vb : w * va + (1 - w) * vb;
						} else {
							combined[i] = 0.5 * (va + vb);
						}
					}
				}
			}
			acc = combined;
		}

		// Optional linear interpolation across small internal gaps between runs
		if (interpGaps) {
			let i = 0;
			const n = acc.length;
			while (i < n) {
				if (!Number.isFinite(acc[i])) {
					const startGap = i;
					while (i < n && !Number.isFinite(acc[i])) i++;
					const endGap = i; // first valid index after gap
					if (startGap > 0 && endGap < n) {
						const d0 = deptArr[startGap - 1];
						const d1 = deptArr[endGap];
						const v0 = acc[startGap - 1];
						const v1 = acc[endGap];
						const gapSpan = Math.abs(d1 - d0);
						if (
							Number.isFinite(d0) &&
							Number.isFinite(d1) &&
							Number.isFinite(v0) &&
							Number.isFinite(v1) &&
							gapSpan > 1e-6 &&
							gapSpan <= maxGapM
						) {
							for (let g = startGap; g < endGap; g++) {
								const dg = deptArr[g];
								if (Number.isFinite(dg)) {
									const t = (dg - d0) / (d1 - d0);
									acc[g] = v0 + t * (v1 - v0);
								}
							}
						}
					}
				} else {
					i++;
				}
			}
		}

		const newStats = computeSummaryStats(acc, deptArr);
		const nextCurves: Record<string, number[]> = { ...this.curves, [dst]: acc };
		const nextStats: Record<string, CurveSummaryStats> = { ...this.stats, [dst]: newStats };

		if (existingDst && origDstArr && oriName && !nextCurves[oriName]) {
			const oriCopy = [...origDstArr];
			nextCurves[oriName] = oriCopy;
			nextStats[oriName] = computeSummaryStats(oriCopy, deptArr);
		}

		this.curves = nextCurves;
		this.committedBaseCurves = { ...this.committedBaseCurves, [dst]: [...acc] };
		this.stats = nextStats;
		workbench.selectedQaqcCurve = dst;

		const spliceOpLabel = `Splice (${ovMode})`;
		const priorDstProv = this.curveProvenance[dst];
		const localSpliceProv: CurveProvenanceEntry = {
			origin: 'splice',
			sources: [...validSources],
			root_source: null,
			operation: spliceOpLabel,
			backup_curve: existingDst && oriName && nextCurves[oriName] ? oriName : priorDstProv?.backup_curve ?? null,
			backup_source:
				existingDst && oriName && nextCurves[oriName]
					? (priorDstProv?.backup_source ?? priorDstProv?.root_source ?? priorDstProv?.sources?.[0] ?? dst)
					: priorDstProv?.backup_source ?? null
		};

		if (opts.persist && workbench.projectId && workbench.wellId) {
			this.isCalculating = true;
			try {
				const oriToSave = existingDst && oriName ? nextCurves[oriName] : null;
				const res = await postJson<{
					curve_provenance?: Record<string, CurveProvenanceEntry>;
					stale_curves?: string[];
					unit_warning?: string | null;
				}>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/curve_edit`,
					{
						action: 'save_values',
						curve: validSources[0],
						source_curves: validSources,
						overlap_mode: ovMode,
						target_curve: dst,
						depths: deptArr,
						values: acc.map((v) => (Number.isFinite(v) ? v : null)),
						ori_curve: existingDst && oriName ? oriName : null,
						ori_values: oriToSave
							? oriToSave.map((v) => (Number.isFinite(v) ? v : null))
							: null,
						provenance_origin: 'splice',
						operation_summary: spliceOpLabel,
						save: true
					}
				);
				this.syncProvenanceFromServer(res, [dst]);
				const nextPending = { ...this.pendingModuleCurves };
				delete nextPending['qaqc-edit'];
				this.pendingModuleCurves = nextPending;
				const dispUnit = depthDisplay.unit;
				const topLabel =
					newStats.top != null
						? fmtDepth(depthFromMeters(newStats.top, dispUnit), dispUnit)
						: '—';
				const botLabel =
					newStats.bottom != null
						? fmtDepth(depthFromMeters(newStats.bottom, dispUnit), dispUnit)
						: '—';
				this.lastSavedMessage = `Spliced ${validSources.join(' + ')} → ${dst} ✓`;
				appStatus.success(
					`Spliced ${validSources.join(' + ')} → ${dst} (${newStats.count.toLocaleString()} valid pts, ${topLabel}–${botLabel})`,
					workbench.wellId
				);
			} finally {
				this.isCalculating = false;
			}
		} else {
			this.pendingCurveProvenance = {
				...this.pendingCurveProvenance,
				[dst]: localSpliceProv
			};
			const editedCols = [dst];
			if (existingDst && oriName && nextCurves[oriName]) {
				editedCols.push(oriName);
			}
			this.markModuleComputed('qaqc-edit', editedCols);
			const dispUnit = depthDisplay.unit;
			const topLabel =
				newStats.top != null
					? fmtDepth(depthFromMeters(newStats.top, dispUnit), dispUnit)
					: '—';
			const botLabel =
				newStats.bottom != null
					? fmtDepth(depthFromMeters(newStats.bottom, dispUnit), dispUnit)
					: '—';
			appStatus.success(
				`Spliced ${validSources.join(' + ')} → ${dst} (${topLabel}–${botLabel})`,
				workbench.wellId ?? undefined
			);
		}
	}

	/**
	 * Set or clear the working Top & Bottom focus depth interval for the active well,
	 * synchronizing with `workbench.depthFilter` and persisting per-well in DB & localStorage.
	 */
	async saveWellFocusDepth(
		minDepth: number | null,
		maxDepth: number | null,
		persist: boolean = true
	) {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		const hasMin = typeof minDepth === 'number' && Number.isFinite(minDepth);
		const hasMax = typeof maxDepth === 'number' && Number.isFinite(maxDepth);

		if (!hasMin && !hasMax) {
			workbench.setSingleWellDepthFilter(null);
			this.config = {
				...this.config,
				focus_min_depth: null,
				focus_max_depth: null
			};
			if (pid && wid && typeof window !== 'undefined') {
				localStorage.removeItem(this.getLocalStorageFocusKey(pid, wid));
			}
			if (persist && pid && wid) {
				await postJson(
					`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/config`,
					{ clear_focus_depth: true }
				);
				this.lastSavedMessage = 'Reset Working Depth ✓';
				appStatus.info(`Reset working depth interval to full well`, wid);
			}
			return;
		}

		const dr = this.depthRange;
		const rawMin = hasMin ? Number(minDepth) : dr.min;
		const rawMax = hasMax ? Number(maxDepth) : dr.max;
		const finalMin = Number(Math.min(rawMin, rawMax).toFixed(2));
		const finalMax = Number(Math.max(rawMin, rawMax).toFixed(2));

		workbench.setSingleWellDepthFilter({ min: finalMin, max: finalMax });
		this.config = {
			...this.config,
			focus_min_depth: finalMin,
			focus_max_depth: finalMax
		};

		if (pid && wid && typeof window !== 'undefined') {
			localStorage.setItem(
				this.getLocalStorageFocusKey(pid, wid),
				JSON.stringify({ min: finalMin, max: finalMax })
			);
		}

		if (persist && pid && wid) {
			await postJson(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/config`,
				{
					focus_min_depth: finalMin,
					focus_max_depth: finalMax
				}
			);
			const dispUnit = depthDisplay.unit;
			const dispMin = fmtDepth(depthFromMeters(finalMin, dispUnit), dispUnit);
			const dispMax = fmtDepth(depthFromMeters(finalMax, dispUnit), dispUnit);
			this.lastSavedMessage = `Working Depth [${dispMin}–${dispMax}] ✓`;
			appStatus.success(
				`Saved working depth interval: ${dispMin} – ${dispMax}`,
				wid
			);
		}
	}

	async saveWellHeader(updates: Record<string, any>, persist: boolean = true) {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		this.header = {
			...this.header,
			...updates
		};
		this.config = {
			...this.config,
			...updates
		};
		syncHeaderToLithoParams(updates, workbench.lithoParams);
		if (
			'water_depth' in updates ||
			'gl_elev' in updates ||
			'kb_elev' in updates ||
			'df_elev' in updates ||
			'datum_unit' in updates ||
			'water_depth_unit' in updates
		) {
			syncHeaderToEnvParams(this.header, workbench.envCorrParams);
		}
		if (persist && pid && wid) {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/config`,
				{ header: updates }
			);
			if (res?.header && Object.keys(res.header).length > 0) {
				this.header = { ...this.header, ...res.header };
			}
			if (res?.config) {
				this.config = { ...this.config, ...res.config };
			}
			this.lastSavedMessage = 'Well Header Saved ✓';
			appStatus.success('Saved well header metadata', wid);
		}
	}

	async updateTopDepth(topId: string, newDepth: number, persist: boolean = true) {
		const rounded = Number(newDepth.toFixed(1));
		const movedTop = this.tops.find((t) => t.id === topId);
		this.tops = this.tops
			.map((t) => (t.id === topId ? { ...t, depth: rounded } : t))
			.sort((a, b) => a.depth - b.depth);

		if (persist && workbench.projectId && workbench.wellId) {
			try {
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'formation_tops',
					'tops',
					this.tops.map((t) => ({
						name: t.name,
						depth: t.depth,
						fault_block: t.fault_block ?? null,
						pressure_system: t.pressure_system ?? null
					}))
				);
				if (movedTop) {
					appStatus.success(
						`Updated formation top ${movedTop.name} → ${rounded.toFixed(1)} m`,
						workbench.wellId
					);
				}
			} catch (e: any) {
				this.lastError = e?.message || 'Failed to persist formation top';
			}
		}
	}

	async updateContactDepth(contactId: string, newDepth: number, persist: boolean = true) {
		const rounded = Number(newDepth.toFixed(1));
		const movedContact = this.contacts.find((c) => c.id === contactId);
		this.contacts = this.contacts.map((c) =>
			c.id === contactId ? { ...c, depth: rounded } : c
		);

		if (persist && workbench.projectId && workbench.wellId) {
			try {
				await saveAncillaryItems(
					workbench.projectId,
					workbench.wellId,
					'fluid_contacts',
					'contacts',
					this.contacts.map((c) => ({ name: c.type, depth: c.depth }))
				);
				if (movedContact) {
					appStatus.success(
						`Updated fluid contact ${movedContact.type} → ${rounded.toFixed(1)} m`,
						workbench.wellId
					);
				}
			} catch (e: any) {
				this.lastError = e?.message || 'Failed to persist fluid contact';
			}
		}
	}

	/**
	 * Read curve values at the current cursorDepth for the status bar readout.
	 */
	/**
	 * Extract baseline discrete core plugs from `originalCoreSamples` (or synthesize from
	 * `originalCurves['CPORE']` / `originalCurves['CPERM']` if `originalCoreSamples` is empty).
	 */
	private baseCorePlugs = $derived.by(() => {
		const dept = this.originalCurves['DEPT'] ?? this.originalCurves['DEPTH'] ?? this.deptCurve;
		const cpArr = this.originalCurves['CPORE'] ?? this.originalCurves['CORE_PORO'] ?? [];
		const ckArr = this.originalCurves['CPERM'] ?? this.originalCurves['CORE_PERM'] ?? [];
		const out: Array<{
			sample_name: string;
			raw_depth: number;
			saved_depth: number;
			porosity: number | null;
			permeability: number | null;
			extra: Record<string, any>;
			fromCurve?: boolean;
		}> = [];

		const coveredPoro = new Set<number>();
		const coveredPerm = new Set<number>();

		if (this.originalCoreSamples.length > 0) {
			const liveByName = new Map<string, Record<string, any>>();
			for (const ls of this.coreSamples) {
				const ln = String(ls.sample_name ?? ls.Sample ?? '').trim();
				if (ln) liveByName.set(ln, ls);
			}
			this.originalCoreSamples.forEach((s, i) => {
				const rd = Number(s.raw_depth ?? s.depth ?? s.DEPTH);
				if (!Number.isFinite(rd)) return;
				const savedD = Number(s.depth ?? s.DEPTH ?? rd);
				const sName = String(s.sample_name ?? s.Sample ?? `Plug-${i + 1}`);
				const liveAtIdx = this.coreSamples[i];
				const liveMatch =
					liveAtIdx &&
					String(liveAtIdx.sample_name ?? liveAtIdx.Sample ?? `Plug-${i + 1}`) === sName
						? liveAtIdx
						: liveByName.get(sName.trim());
				const mergedExtra: Record<string, any> = liveMatch
					? {
							...s,
							porosity: liveMatch.porosity ?? s.porosity,
							permeability: liveMatch.permeability ?? s.permeability,
							perm: liveMatch.perm ?? s.perm,
							...(liveMatch.porosity_amb !== undefined
								? { porosity_amb: liveMatch.porosity_amb }
								: {}),
							...(liveMatch.porosity_res !== undefined
								? { porosity_res: liveMatch.porosity_res }
								: {}),
							...(liveMatch.perm_air !== undefined
								? { perm_air: liveMatch.perm_air }
								: {}),
							...(liveMatch.perm_liquid !== undefined
								? { perm_liquid: liveMatch.perm_liquid }
								: {}),
							...(liveMatch.remark !== undefined ? { remark: liveMatch.remark } : {})
						}
					: s;
				const pRaw = Number(mergedExtra.porosity ?? mergedExtra.CPORE ?? mergedExtra.poro);
				const kRaw = Number(
					mergedExtra.permeability ?? mergedExtra.CPERM ?? mergedExtra.perm
				);
				const porosity =
					Number.isFinite(pRaw) && pRaw > 0 ? (pRaw > 1 ? pRaw / 100 : pRaw) : null;
				const permeability = Number.isFinite(kRaw) && kRaw > 0 ? kRaw : null;
				const effSaved = Number.isFinite(savedD) ? savedD : rd;
				if (dept.length > 0 && (porosity !== null || permeability !== null)) {
					const { idx } = findNearestLogIndex(dept, effSaved, 0.5);
					if (idx >= 0) {
						if (porosity !== null) coveredPoro.add(idx);
						if (permeability !== null) coveredPerm.add(idx);
					}
				}
				out.push({
					sample_name: sName,
					raw_depth: rd,
					saved_depth: effSaved,
					porosity,
					permeability,
					extra: mergedExtra,
					fromCurve: false
				});
			});
		}

		// Also include any uncovered LAS-imported CPORE/CPERM curve plugs so Core Depth Shift
		// and Core Overburden act on the entire core dataset even when partial SCAL/RCA rows exist.
		let n = 1;
		for (let i = 0; i < dept.length; i++) {
			const d = dept[i];
			if (!Number.isFinite(d)) continue;
			const pRaw = coveredPoro.has(i) ? Number.NaN : cpArr[i];
			const kRaw = coveredPerm.has(i) ? Number.NaN : ckArr[i];
			const p = Number.isFinite(pRaw) && pRaw > 0 ? (pRaw > 1 ? pRaw / 100 : pRaw) : null;
			const k = Number.isFinite(kRaw) && kRaw > 0 ? kRaw : null;
			if (p !== null || k !== null) {
				out.push({
					sample_name: `C-${n++}`,
					raw_depth: d,
					saved_depth: d,
					porosity: p,
					permeability: k,
					extra: {},
					fromCurve: true
				});
			}
		}
		if (this.originalCoreSamples.length > 0 && n > 1) {
			out.sort((a, b) => a.raw_depth - b.raw_depth);
		}
		return out;
	});

	getBaseCorePlugs(): Array<{
		sample_name: string;
		raw_depth: number;
		saved_depth: number;
		porosity: number | null;
		permeability: number | null;
		extra: Record<string, any>;
		fromCurve?: boolean;
	}> {
		return this.baseCorePlugs;
	}

	getActiveBaseCorePlugs(): Array<{
		sample_name: string;
		raw_depth: number;
		saved_depth: number;
		porosity: number | null;
		permeability: number | null;
		extra: Record<string, any>;
		fromCurve?: boolean;
	}> {
		const plugs = this.baseCorePlugs;
		if (!this.hasActiveFilter) return plugs;
		return plugs.filter((p) => this.isCorePlugInActiveFilter(p.raw_depth, p.saved_depth));
	}

	effectiveCorePivotDepth = $derived.by(() => {
		if (this.corePivotDepth !== null && Number.isFinite(this.corePivotDepth)) {
			return this.corePivotDepth;
		}
		const plugs = this.getBaseCorePlugs();
		if (plugs.length === 0) return this.depthRange.min;
		const inWindow = this.getActiveBaseCorePlugs();
		const pool = inWindow.length > 0 ? inWindow : plugs;
		return Number(Math.min(...pool.map((p) => p.raw_depth)).toFixed(2));
	});

	get canUndoCoreShift(): boolean {
		return this.coreShiftUndoStack.length > 0;
	}

	get canRedoCoreShift(): boolean {
		return this.coreShiftRedoStack.length > 0;
	}

	private captureCoreShiftSnapshot() {
		return {
			mode: this.coreShiftMode,
			scope: this.coreShiftScope,
			delta: this.coreShiftDelta,
			stretch: this.coreStretchFactor,
			pivot: this.corePivotDepth,
			tiePoints: this.coreTiePoints.map((tp) => ({ ...tp }))
		};
	}

	pushCoreShiftUndoSnapshot() {
		const snap = this.captureCoreShiftSnapshot();
		const next = [...this.coreShiftUndoStack, snap];
		this.coreShiftUndoStack = next.length > 40 ? next.slice(next.length - 40) : next;
		this.coreShiftRedoStack = [];
	}

	undoCoreDepthShift() {
		if (this.coreShiftUndoStack.length === 0) return;
		const prev = this.coreShiftUndoStack[this.coreShiftUndoStack.length - 1];
		this.coreShiftRedoStack = [...this.coreShiftRedoStack, this.captureCoreShiftSnapshot()];
		this.coreShiftUndoStack = this.coreShiftUndoStack.slice(0, -1);
		this.coreShiftMode = prev.mode;
		this.coreShiftScope = prev.scope;
		this.coreShiftDelta = prev.delta;
		this.coreStretchFactor = prev.stretch;
		this.corePivotDepth = prev.pivot;
		this.coreTiePoints = prev.tiePoints.map((tp) => ({ ...tp }));
		this.applyCoreDepthTransform();
	}

	redoCoreDepthShift() {
		if (this.coreShiftRedoStack.length === 0) return;
		const nextSnap = this.coreShiftRedoStack[this.coreShiftRedoStack.length - 1];
		this.coreShiftUndoStack = [...this.coreShiftUndoStack, this.captureCoreShiftSnapshot()];
		this.coreShiftRedoStack = this.coreShiftRedoStack.slice(0, -1);
		this.coreShiftMode = nextSnap.mode;
		this.coreShiftScope = nextSnap.scope;
		this.coreShiftDelta = nextSnap.delta;
		this.coreStretchFactor = nextSnap.stretch;
		this.corePivotDepth = nextSnap.pivot;
		this.coreTiePoints = nextSnap.tiePoints.map((tp) => ({ ...tp }));
		this.applyCoreDepthTransform();
	}

	computeShiftedCoreDepth(
		rawDepth: number,
		overrideDelta?: number,
		overrideStretch?: number
	): number {
		const useAffineOverride = overrideDelta !== undefined || overrideStretch !== undefined;
		return evaluateCoreDepthShift(rawDepth, {
			mode: useAffineOverride ? 'affine' : this.coreShiftMode,
			delta: overrideDelta ?? this.coreShiftDelta,
			stretch: overrideStretch ?? this.coreStretchFactor,
			pivot: this.effectiveCorePivotDepth,
			tiePoints: this.coreTiePoints
		});
	}

	invertShiftedCoreDepth(displayedDepth: number): number {
		return invertCoreDepthShift(displayedDepth, {
			mode: this.coreShiftMode,
			delta: this.coreShiftDelta,
			stretch: this.coreStretchFactor,
			pivot: this.effectiveCorePivotDepth,
			tiePoints: this.coreTiePoints
		});
	}

	addCoreTiePoint(coreDepthM: number, logDepthM: number, recordHistory: boolean = true): number {
		if (!Number.isFinite(coreDepthM) || !Number.isFinite(logDepthM)) return -1;
		if (recordHistory) this.pushCoreShiftUndoSnapshot();
		const { tiePoints: sorted, index } = upsertCoreTiePoint(
			this.coreTiePoints,
			coreDepthM,
			logDepthM
		);
		this.coreTiePoints = sorted;
		this.coreShiftMode = 'tie-points';
		this.applyCoreDepthTransform();
		return index;
	}

	updateCoreTiePoint(
		idx: number,
		patch: Partial<CoreTiePoint>,
		opts?: { sort?: boolean; recordHistory?: boolean }
	) {
		if (idx < 0 || idx >= this.coreTiePoints.length) return;
		if (opts?.recordHistory) this.pushCoreShiftUndoSnapshot();
		const next = [...this.coreTiePoints];
		const cur = next[idx];
		next[idx] = {
			coreDepth:
				patch.coreDepth !== undefined && Number.isFinite(patch.coreDepth)
					? Number(patch.coreDepth.toFixed(4))
					: cur.coreDepth,
			logDepth:
				patch.logDepth !== undefined && Number.isFinite(patch.logDepth)
					? Number(patch.logDepth.toFixed(4))
					: cur.logDepth
		};
		this.coreTiePoints = opts?.sort ? normalizeTiePoints(next) : next;
		this.coreShiftMode = 'tie-points';
		this.applyCoreDepthTransform();
	}

	removeCoreTiePoint(idx: number) {
		if (idx < 0 || idx >= this.coreTiePoints.length) return;
		this.pushCoreShiftUndoSnapshot();
		this.coreTiePoints = this.coreTiePoints.filter((_, i) => i !== idx);
		if (workbench.coreTiePick.editingIdx === idx) {
			workbench.cancelCoreTiePick();
		}
		this.applyCoreDepthTransform();
	}

	seedCoreTiePointsFromEnds() {
		const activePlugs = this.getActiveBaseCorePlugs();
		const plugs = activePlugs.length > 0 ? activePlugs : this.getBaseCorePlugs();
		if (plugs.length === 0) return;
		this.pushCoreShiftUndoSnapshot();
		const depths = plugs.map((p) => p.raw_depth).sort((a, b) => a - b);
		const topD = Number(depths[0].toFixed(3));
		const botD = Number(depths[depths.length - 1].toFixed(3));
		const topShifted = Number(this.computeShiftedCoreDepth(topD).toFixed(3));
		const botShifted = Number(this.computeShiftedCoreDepth(botD).toFixed(3));
		this.coreTiePoints =
			topD === botD
				? [{ coreDepth: topD, logDepth: topShifted }]
				: [
						{ coreDepth: topD, logDepth: topShifted },
						{ coreDepth: botD, logDepth: botShifted }
					];
		this.coreShiftMode = 'tie-points';
		this.applyCoreDepthTransform();
	}

	seedCoreTiePointsPerRun(gapThresholdM: number = 3.0) {
		const activePlugs = this.getActiveBaseCorePlugs();
		const plugs = activePlugs.length > 0 ? activePlugs : this.getBaseCorePlugs();
		if (plugs.length === 0) return;
		const runs = detectCoreRuns(plugs, gapThresholdM);
		if (runs.length === 0) return;
		this.pushCoreShiftUndoSnapshot();
		const nextTies: CoreTiePoint[] = [];
		for (const run of runs) {
			const topS = Number(this.computeShiftedCoreDepth(run.topRawDepth).toFixed(3));
			nextTies.push({ coreDepth: run.topRawDepth, logDepth: topS });
			if (Math.abs(run.bottomRawDepth - run.topRawDepth) > 0.05) {
				const botS = Number(this.computeShiftedCoreDepth(run.bottomRawDepth).toFixed(3));
				nextTies.push({ coreDepth: run.bottomRawDepth, logDepth: botS });
			}
		}
		this.coreTiePoints = normalizeTiePoints(nextTies);
		this.coreShiftMode = 'tie-points';
		this.applyCoreDepthTransform();
		appStatus.info(
			`Seeded ${this.coreTiePoints.length} tie-points across ${runs.length} detected core ${runs.length === 1 ? 'run' : 'runs'}`,
			workbench.wellId ?? undefined
		);
	}

	/**
	 * Local coordinate refinement of existing tie-point log depths around their current anchors
	 * while strictly enforcing monotonic depth ordering and realistic local stretch (<= 10%).
	 */
	refineCoreTiePoints(opts?: {
		target?: 'poro' | 'perm' | 'combined';
		poroCurve?: 'PHIE' | 'PHIT';
		maxDeltaM?: number;
	}) {
		const pts = normalizeTiePoints(this.coreTiePoints);
		if (pts.length === 0) return;
		const target = opts?.target ?? 'combined';
		const maxDelta = opts?.maxDeltaM ?? 2.0;

		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const phieArr = this.curves['PHIE'] ?? [];
		const phitArr = this.curves['PHIT'] ?? [];
		const permArr = this.curves['PERM'] ?? this.curves['PERM_TRANS'] ?? [];
		const hasFinite = (arr: number[]) =>
			arr.length === dept.length && arr.some((v) => typeof v === 'number' && Number.isFinite(v));
		let activePoroCurve: 'PHIE' | 'PHIT' = opts?.poroCurve ?? workbench.corePoroCurve;
		if (activePoroCurve === 'PHIE' && !hasFinite(phieArr) && hasFinite(phitArr)) {
			activePoroCurve = 'PHIT';
		} else if (activePoroCurve === 'PHIT' && !hasFinite(phitArr) && hasFinite(phieArr)) {
			activePoroCurve = 'PHIE';
		}
		const poroArr = activePoroCurve === 'PHIE' ? phieArr : phitArr;
		const activePlugs = this.getActiveBaseCorePlugs();
		const plugs = activePlugs.length >= 2 ? activePlugs : this.getBaseCorePlugs();
		if (plugs.length === 0 || dept.length < 2) return;

		const sampleLogAt = (arr: number[], d: number, isLog10: boolean): number | null => {
			if (arr.length !== dept.length || d < dept[0] || d > dept[dept.length - 1]) return null;
			let lo = 0;
			let hi = dept.length - 1;
			while (lo < hi - 1) {
				const mid = (lo + hi) >> 1;
				if (dept[mid] <= d) lo = mid;
				else hi = mid;
			}
			const v0 = arr[lo];
			const v1 = arr[hi];
			if (!Number.isFinite(v0) || !Number.isFinite(v1)) return null;
			if (isLog10 && (v0 <= 0 || v1 <= 0)) return null;
			const span = dept[hi] - dept[lo];
			const t = Math.abs(span) < 1e-9 ? 0 : (d - dept[lo]) / span;
			if (isLog10) return Math.log10(v0) + t * (Math.log10(v1) - Math.log10(v0));
			return v0 + t * (v1 - v0);
		};

		const evalTies = (cand: CoreTiePoint[]): number => {
			let poroSq = 0;
			let poroN = 0;
			let permSq = 0;
			let permN = 0;
			for (const p of plugs) {
				const sd = evaluateCoreDepthShift(p.raw_depth, {
					mode: 'tie-points',
					delta: 0,
					stretch: 1,
					pivot: 0,
					tiePoints: cand
				});
				if (p.porosity !== null && poroArr.length === dept.length) {
					const lv = sampleLogAt(poroArr, sd, false);
					if (lv !== null) {
						const diff = lv - p.porosity;
						poroSq += diff * diff;
						poroN++;
					}
				}
				if (p.permeability !== null && p.permeability > 0 && permArr.length === dept.length) {
					const lk = sampleLogAt(permArr, sd, true);
					if (lk !== null) {
						const diff = lk - Math.log10(p.permeability);
						permSq += diff * diff;
						permN++;
					}
				}
			}
			// Mild stretch regularization between adjacent ties
			let reg = 0;
			for (let i = 0; i < cand.length - 1; i++) {
				const cs = cand[i + 1].coreDepth - cand[i].coreDepth;
				const ls = cand[i + 1].logDepth - cand[i].logDepth;
				if (cs > 0.05) {
					const s = ls / cs;
					if (s <= 0.88 || s >= 1.12) return Number.POSITIVE_INFINITY;
					reg += Math.pow((s - 1.0) / 0.05, 2) * 0.015;
				}
			}
			if (target === 'poro') {
				if (poroN < Math.max(1, Math.floor(plugs.length * 0.35))) return Number.POSITIVE_INFINITY;
				return Math.sqrt(poroSq / poroN) / 0.05 + reg;
			}
			if (target === 'perm') {
				if (permN < Math.max(1, Math.floor(plugs.length * 0.35))) return Number.POSITIVE_INFINITY;
				return Math.sqrt(permSq / permN) / 0.5 + reg;
			}
			let score = reg;
			let terms = 0;
			if (poroN > 0) {
				score += Math.sqrt(poroSq / poroN) / 0.05;
				terms++;
			}
			if (permN > 0) {
				score += Math.sqrt(permSq / permN) / 0.5;
				terms++;
			}
			return terms > 0 ? score / terms : Number.POSITIVE_INFINITY;
		};

		this.pushCoreShiftUndoSnapshot();
		const working = pts.map((p) => ({ ...p }));
		let bestScore = evalTies(working);

		// Two-pass coordinate descent: coarse (±maxDelta by 0.15m) then fine (±0.25m by 0.03m)
		const passes = [
			{ span: maxDelta, step: 0.15 },
			{ span: 0.25, step: 0.03 }
		];
		for (const pass of passes) {
			for (let i = 0; i < working.length; i++) {
				const baseLog = working[i].logDepth;
				let bestLog = baseLog;
				for (let d = -pass.span; d <= pass.span + 1e-6; d += pass.step) {
					working[i].logDepth = Number((baseLog + d).toFixed(3));
					const sc = evalTies(working);
					if (sc < bestScore) {
						bestScore = sc;
						bestLog = working[i].logDepth;
					}
				}
				working[i].logDepth = bestLog;
			}
		}

		this.coreTiePoints = normalizeTiePoints(working);
		this.coreShiftMode = 'tie-points';
		this.applyCoreDepthTransform();
		appStatus.success(
			`Refined ${this.coreTiePoints.length} tie-points locally against ${target === 'combined' ? `${activePoroCurve} & PERM` : target === 'perm' ? 'PERM' : activePoroCurve}`,
			workbench.wellId ?? undefined
		);
	}

	computeCoreLagProfile(opts?: {
		target?: 'poro' | 'perm' | 'combined';
		maxShiftM?: number;
		poroCurve?: 'PHIE' | 'PHIT';
	}): LagCorrelogramPoint[] {
		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const phieArr = this.curves['PHIE'] ?? [];
		const phitArr = this.curves['PHIT'] ?? [];
		const permArr = this.curves['PERM'] ?? this.curves['PERM_TRANS'] ?? [];
		const hasFinite = (arr: number[]) =>
			arr.length === dept.length && arr.some((v) => typeof v === 'number' && Number.isFinite(v));
		let activePoroCurve: 'PHIE' | 'PHIT' = opts?.poroCurve ?? workbench.corePoroCurve;
		if (activePoroCurve === 'PHIE' && !hasFinite(phieArr) && hasFinite(phitArr)) {
			activePoroCurve = 'PHIT';
		} else if (activePoroCurve === 'PHIT' && !hasFinite(phitArr) && hasFinite(phieArr)) {
			activePoroCurve = 'PHIE';
		}
		const poroArr = activePoroCurve === 'PHIE' ? phieArr : phitArr;
		const activePlugs = this.getActiveBaseCorePlugs();
		const plugs = activePlugs.length >= 2 ? activePlugs : this.getBaseCorePlugs();
		return computeLagCorrelogram({
			plugs,
			dept,
			poroArr,
			permArr,
			target: opts?.target ?? 'poro',
			maxShiftM: opts?.maxShiftM ?? 10.0,
			stretch: this.coreStretchFactor,
			pivot: this.effectiveCorePivotDepth
		});
	}

	buildCoreShiftConfigExtra(): Record<string, any> {
		const shifts = this.coreSamples
			.map((s) => Number(s.shift_m ?? Number(s.depth) - Number(s.raw_depth ?? s.depth)))
			.filter((v) => Number.isFinite(v));
		const meanShift =
			shifts.length > 0
				? Number((shifts.reduce((a, b) => a + b, 0) / shifts.length).toFixed(3))
				: this.coreShiftDelta;
		const minShift =
			shifts.length > 0 ? Number(Math.min(...shifts).toFixed(3)) : this.coreShiftDelta;
		const maxShift =
			shifts.length > 0 ? Number(Math.max(...shifts).toFixed(3)) : this.coreShiftDelta;
		const isApplied = Boolean(
			Math.abs(this.coreShiftDelta) > 1e-4 ||
			Math.abs(this.coreStretchFactor - 1.0) > 1e-4 ||
			this.coreTiePoints.length > 0 ||
			shifts.some((v) => Math.abs(v) > 1e-3)
		);
		return {
			core_shift_applied: isApplied,
			core_shift_mode: this.coreShiftMode,
			core_shift_scope: this.coreShiftScope,
			core_shift_delta: Number(this.coreShiftDelta.toFixed(3)),
			core_stretch_factor: Number(this.coreStretchFactor.toFixed(4)),
			core_pivot_depth: this.effectiveCorePivotDepth,
			core_tie_points: this.coreTiePoints.map((tp) => ({
				coreDepth: Number(tp.coreDepth.toFixed(3)),
				logDepth: Number(tp.logDepth.toFixed(3))
			})),
			core_shift_mean_m: meanShift,
			core_shift_min_m: minShift,
			core_shift_max_m: maxShift,
			core_shift_zones:
				workbench.selectedZones.length > 0 ? [...workbench.selectedZones] : ['ALL']
		};
	}

	applyCoreDepthTransform() {
		const plugs = this.getBaseCorePlugs();
		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		if (plugs.length === 0 || dept.length === 0) return;

		const restrictToActiveFilter = this.coreShiftScope === 'active-zone' && this.hasActiveFilter;

		const updatedPlugs = plugs.map((p) => {
			const shouldShift =
				!restrictToActiveFilter ||
				this.isCorePlugInActiveFilter(p.raw_depth, p.saved_depth);
			const shifted = shouldShift
				? Number(this.computeShiftedCoreDepth(p.raw_depth).toFixed(3))
				: Number(p.saved_depth.toFixed(3));
			const dShift = Number((shifted - p.raw_depth).toFixed(3));
			return {
				...p.extra,
				sample_name: p.sample_name,
				raw_depth: p.raw_depth,
				depth: shifted,
				shift_m: dShift,
				porosity: p.porosity,
				permeability: p.permeability,
				_fromCurve: Boolean(p.fromCurve)
			};
		});
		const updatedSamples =
			this.originalCoreSamples.length > 0
				? updatedPlugs
						.filter((p) => !p._fromCurve)
						.map(({ _fromCurve: _fc, ...rest }) => rest)
				: updatedPlugs.map(({ _fromCurve: _fc, ...rest }) => rest);

		const newCpore = new Array(dept.length).fill(Number.NaN);
		const newCperm = new Array(dept.length).fill(Number.NaN);
		const unshiftedCpore = new Array(dept.length).fill(Number.NaN);
		const unshiftedCperm = new Array(dept.length).fill(Number.NaN);
		const newCporeAmb = new Array(dept.length).fill(Number.NaN);
		const newCpermAir = new Array(dept.length).fill(Number.NaN);
		const bestRawDist = new Array(dept.length).fill(Number.POSITIVE_INFINITY);
		const bestShiftDist = new Array(dept.length).fill(Number.POSITIVE_INFINITY);
		let hasAmb = false;
		let hasAir = false;

		const findClosestLogIdx = (targetD: number): { idx: number; dist: number } => {
			let lo = 0;
			let hi = dept.length - 1;
			while (lo < hi) {
				const mid = (lo + hi) >> 1;
				if (dept[mid] < targetD) lo = mid + 1;
				else hi = mid;
			}
			if (lo > 0 && Math.abs(dept[lo - 1] - targetD) < Math.abs(dept[lo] - targetD)) {
				lo = lo - 1;
			}
			const dist = Math.abs(dept[lo] - targetD);
			return { idx: dist <= 0.5 ? lo : -1, dist };
		};

		for (const s of updatedPlugs) {
			const { idx: rawIdx, dist: rawDist } = findClosestLogIdx(s.raw_depth);
			if (rawIdx >= 0 && rawDist <= bestRawDist[rawIdx]) {
				bestRawDist[rawIdx] = rawDist;
				if (s.porosity !== null && Number.isFinite(s.porosity)) {
					unshiftedCpore[rawIdx] = s.porosity;
				}
				if (s.permeability !== null && Number.isFinite(s.permeability)) {
					unshiftedCperm[rawIdx] = s.permeability;
				}
			}
			const { idx: shiftIdx, dist: shiftDist } = findClosestLogIdx(s.depth);
			if (shiftIdx >= 0 && shiftDist <= bestShiftDist[shiftIdx]) {
				bestShiftDist[shiftIdx] = shiftDist;
				if (s.porosity !== null && Number.isFinite(s.porosity)) {
					newCpore[shiftIdx] = s.porosity;
				}
				if (s.permeability !== null && Number.isFinite(s.permeability)) {
					newCperm[shiftIdx] = s.permeability;
				}
				const pAmb = Number((s as any).porosity_amb ?? (s as any).CPORE_AMB);
				const kAir = Number((s as any).perm_air ?? (s as any).CPERM_AIR);
				if (Number.isFinite(pAmb) && pAmb > 0) {
					newCporeAmb[shiftIdx] = pAmb > 1 ? pAmb / 100 : pAmb;
					hasAmb = true;
				}
				if (Number.isFinite(kAir) && kAir > 0) {
					newCpermAir[shiftIdx] = kAir;
					hasAir = true;
				}
			}
		}

		this.coreSamples = updatedSamples;
		if (this.originalScalPc.length > 0) {
			this.scalPc = this.originalScalPc.map((r) => {
				const rd = Number(r.raw_depth ?? r.depth ?? 0);
				const savedD = Number(r.depth ?? rd);
				const shouldShift =
					!restrictToActiveFilter || this.isCorePlugInActiveFilter(rd, savedD);
				return {
					...r,
					raw_depth: rd,
					depth: shouldShift
						? Number(this.computeShiftedCoreDepth(rd).toFixed(3))
						: Number(savedD.toFixed(3))
				};
			});
		}

		const nextCurves: Record<string, number[]> = {
			...this.curves,
			CPORE: newCpore,
			CPERM: newCperm,
			CPORE_UNSHIFTED: unshiftedCpore,
			CPERM_UNSHIFTED: unshiftedCperm
		};
		if (!nextCurves['CPORE_ORI']) nextCurves['CPORE_ORI'] = [...unshiftedCpore];
		if (!nextCurves['CPERM_ORI']) nextCurves['CPERM_ORI'] = [...unshiftedCperm];
		if (hasAmb) nextCurves['CPORE_AMB'] = newCporeAmb;
		if (hasAir) nextCurves['CPERM_AIR'] = newCpermAir;
		if (this.curves['CORE_PORO']) nextCurves['CORE_PORO'] = [...newCpore];
		if (this.curves['CORE_PERM']) nextCurves['CORE_PERM'] = [...newCperm];
		this.curves = nextCurves;
		this.coreShiftDirty = true;
	}

	/**
	 * Grid-search + local refinement to find the optimal Shift Δd (and optional Stretch factor s)
	 * that minimizes error / maximizes correlation against log PHIE (or PHIT) and/or PERM.
	 */
	autoOptimizeCoreDepthShift(opts?: {
		allowStretch?: boolean;
		target?: 'poro' | 'perm' | 'combined';
		maxShiftM?: number;
		poroCurve?: 'PHIE' | 'PHIT';
	}) {
		const allowStretch = opts?.allowStretch ?? false;
		const target = opts?.target ?? 'poro';
		const maxShift = opts?.maxShiftM ?? 10.0;

		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const phieArr = this.curves['PHIE'] ?? [];
		const phitArr = this.curves['PHIT'] ?? [];
		const permArr = this.curves['PERM'] ?? this.curves['PERM_TRANS'] ?? [];

		const hasFinite = (arr: number[]) =>
			arr.length === dept.length && arr.some((v) => typeof v === 'number' && Number.isFinite(v));
		let activePoroCurve: 'PHIE' | 'PHIT' = opts?.poroCurve ?? workbench.corePoroCurve;
		if (activePoroCurve === 'PHIE' && !hasFinite(phieArr) && hasFinite(phitArr)) {
			activePoroCurve = 'PHIT';
		} else if (activePoroCurve === 'PHIT' && !hasFinite(phitArr) && hasFinite(phieArr)) {
			activePoroCurve = 'PHIE';
		}
		const poroArr = activePoroCurve === 'PHIE' ? phieArr : phitArr;

		const allPlugs = this.getBaseCorePlugs();
		const activePlugs = this.getActiveBaseCorePlugs();
		const plugs = activePlugs.length >= 2 ? activePlugs : allPlugs;
		if (plugs.length === 0 || dept.length < 2) return;

		// Fast linear interpolation helper on log depth grid
		const sampleLogAt = (arr: number[], d: number, isLog10: boolean): number | null => {
			if (d < dept[0] || d > dept[dept.length - 1]) return null;
			let lo = 0;
			let hi = dept.length - 1;
			while (lo < hi - 1) {
				const mid = (lo + hi) >> 1;
				if (dept[mid] <= d) lo = mid;
				else hi = mid;
			}
			const v0 = arr[lo];
			const v1 = arr[hi];
			if (!Number.isFinite(v0) || !Number.isFinite(v1)) return null;
			if (isLog10 && (v0 <= 0 || v1 <= 0)) return null;
			const span = dept[hi] - dept[lo];
			const t = Math.abs(span) < 1e-9 ? 0 : (d - dept[lo]) / span;
			if (isLog10) {
				return Math.log10(v0) + t * (Math.log10(v1) - Math.log10(v0));
			}
			return v0 + t * (v1 - v0);
		};

		const pivot = this.effectiveCorePivotDepth;

		const evaluateCandidate = (delta: number, stretch: number): number => {
			let poroSqErr = 0;
			let poroN = 0;
			let permSqErr = 0;
			let permN = 0;

			for (const p of plugs) {
				const sd = pivot + (p.raw_depth - pivot) * stretch + delta;
				if (p.porosity !== null && poroArr.length === dept.length) {
					const logPhi = sampleLogAt(poroArr, sd, false);
					if (logPhi !== null) {
						const diff = logPhi - p.porosity;
						poroSqErr += diff * diff;
						poroN++;
					}
				}
				if (p.permeability !== null && permArr.length === dept.length) {
					const logK = sampleLogAt(permArr, sd, true);
					if (logK !== null) {
						const diff = logK - Math.log10(p.permeability);
						permSqErr += diff * diff;
						permN++;
					}
				}
			}

			// Regularize stretch slightly around 1.0 to avoid spurious extreme compression/stretching
			const stretchPenalty = Math.pow((stretch - 1.0) / 0.05, 2) * 0.02;

			if (target === 'poro') {
				if (poroN < Math.max(1, Math.floor(plugs.length * 0.4))) return Infinity;
				return Math.sqrt(poroSqErr / poroN) / 0.05 + stretchPenalty;
			}
			if (target === 'perm') {
				if (permN < Math.max(1, Math.floor(plugs.length * 0.4))) return Infinity;
				return Math.sqrt(permSqErr / permN) / 0.5 + stretchPenalty;
			}
			// combined
			let score = stretchPenalty;
			let terms = 0;
			if (poroN > 0) {
				score += Math.sqrt(poroSqErr / poroN) / 0.05;
				terms++;
			}
			if (permN > 0) {
				score += Math.sqrt(permSqErr / permN) / 0.5;
				terms++;
			}
			return terms > 0 ? score / terms : Infinity;
		};

		let bestDelta = 0;
		let bestStretch = 1.0;
		let bestScore = evaluateCandidate(0, 1.0);

		const stretchCandidates = allowStretch
			? Array.from({ length: 25 }, (_, i) => Number((0.94 + i * 0.005).toFixed(4)))
			: [1.0];

		// Coarse search
		for (const s of stretchCandidates) {
			for (let d = -maxShift; d <= maxShift + 1e-6; d += 0.1) {
				const score = evaluateCandidate(d, s);
				if (score < bestScore) {
					bestScore = score;
					bestDelta = d;
					bestStretch = s;
				}
			}
		}

		// Fine local refinement around best coarse candidate
		const fineStretches = allowStretch
			? Array.from({ length: 13 }, (_, i) =>
					Number(
						Math.max(0.85, Math.min(1.15, bestStretch - 0.006 + i * 0.001)).toFixed(4)
					)
				)
			: [1.0];
		const baseD = bestDelta;
		for (const s of fineStretches) {
			for (let d = baseD - 0.15; d <= baseD + 0.15 + 1e-6; d += 0.02) {
				const score = evaluateCandidate(d, s);
				if (score < bestScore) {
					bestScore = score;
					bestDelta = d;
					bestStretch = s;
				}
			}
		}

		this.pushCoreShiftUndoSnapshot();
		this.coreShiftMode = 'affine';
		this.coreShiftDelta = Number(bestDelta.toFixed(2));
		this.coreStretchFactor = Number(bestStretch.toFixed(4));
		this.applyCoreDepthTransform();

		const matchBasis =
			target === 'perm'
				? 'PERM × CPERM'
				: target === 'combined'
					? `${activePoroCurve} & PERM`
					: `${activePoroCurve} × CPORE`;
		const dispUnit = depthDisplay.unit;
		const dispDelta = depthFromMeters(this.coreShiftDelta, dispUnit);
		appStatus.success(
			`Auto-matched core depth (${matchBasis}): Δd = ${dispDelta >= 0 ? '+' : ''}${dispDelta.toFixed(2)} ${dispUnit}` +
				(allowStretch ? `, stretch = ${this.coreStretchFactor.toFixed(3)}×` : ''),
			workbench.wellId ?? undefined
		);
	}

	resetCoreDepthShift() {
		this.pushCoreShiftUndoSnapshot();
		this.coreShiftMode = 'affine';
		this.coreShiftDelta = 0;
		this.coreStretchFactor = 1.0;
		this.corePivotDepth = null;
		this.coreTiePoints = [];
		workbench.cancelCoreTiePick();
		this.applyCoreDepthTransform();
		this.coreShiftDirty = this.coreShiftApplied;
		appStatus.info(
			this.coreShiftApplied
				? 'Reset core depths to unshifted driller depths (click Save Core Shift to persist)'
				: 'Reset core depths to original unshifted values',
			workbench.wellId ?? undefined
		);
	}

	async saveCoreDepthShift() {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid || !wid) return;

		this.isSaving = true;
		this.lastError = null;
		try {
			if (this.coreSamples.length > 0) {
				await saveAncillaryItems(pid, wid, 'core_samples', 'samples', this.coreSamples);
			}
			if (this.scalPc.length > 0) {
				await saveAncillaryItems(pid, wid, 'scal_pc', 'pc_data', this.scalPc);
			}

			const shiftExtra = this.buildCoreShiftConfigExtra();
			const cfgRes = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/config`,
				{ extra: shiftExtra }
			);
			this.config = cfgRes?.config
				? { ...this.config, ...cfgRes.config }
				: { ...this.config, ...shiftExtra };

			const pendingQaqcModules = this.getPendingCascadingModules('qaqc-env');
			const pendingQaqcCols = this.getPendingCascadingCurves('qaqc-env');

			const deptArr = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
			if (deptArr.length > 0) {
				const curvesPayload: Record<string, (number | null)[]> = {};
				for (const col of pendingQaqcCols) {
					const arr = this.curves[col];
					if (arr && arr.length === deptArr.length) {
						curvesPayload[col] = arr.map((v) => (Number.isFinite(v) ? v : null));
					}
				}
				for (const cCol of [
					'CPORE',
					'CPERM',
					'CPORE_UNSHIFTED',
					'CPERM_UNSHIFTED',
					'CPORE_AMB',
					'CPERM_AIR',
					'CPORE_ORI',
					'CPERM_ORI'
				]) {
					if (this.curves[cCol] && this.curves[cCol].length === deptArr.length) {
						curvesPayload[cCol] = this.curves[cCol].map((v) =>
							Number.isFinite(v) ? v : null
						);
					}
				}
				if (Object.keys(curvesPayload).length > 0) {
					await postJson(
						`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/save_computed`,
						{
							module: 'core-shift',
							depths: deptArr.map((d) => (Number.isFinite(d) ? d : null)),
							curves: curvesPayload
						}
					);
				}
			}

			if (pendingQaqcModules.length > 0) {
				const nextPending = { ...this.pendingModuleCurves };
				for (const k of pendingQaqcModules) {
					delete nextPending[k];
				}
				this.pendingModuleCurves = nextPending;
			}

			// Preserve original unshifted driller's raw_depth for full data lineage & future resets
			this.originalCoreSamples = this.coreSamples.map((s, idx) => ({
				...s,
				raw_depth: Number(
					s.raw_depth ?? this.originalCoreSamples[idx]?.raw_depth ?? s.depth
				)
			}));
			this.coreSamples = this.originalCoreSamples.map((s) => ({ ...s }));
			if (this.scalPc.length > 0) {
				this.originalScalPc = this.scalPc.map((s, idx) => ({
					...s,
					raw_depth: Number(s.raw_depth ?? this.originalScalPc[idx]?.raw_depth ?? s.depth)
				}));
			}
			if (this.curves['CPORE']) {
				this.originalCurves = { ...this.originalCurves, CPORE: [...this.curves['CPORE']] };
			}
			if (this.curves['CPERM']) {
				this.originalCurves = { ...this.originalCurves, CPERM: [...this.curves['CPERM']] };
			}
			this.lasCoreBaseline = extractLasCoreBaseline(
				deptArr,
				this.curves['CPORE'],
				this.curves['CPERM'],
				this.curves['QV_CORE'],
				this.coreSamples
			);
			this.coreShiftDirty = false;
			this.coreShiftApplied = Boolean(shiftExtra.core_shift_applied);
			this.lastSavedMessage =
				pendingQaqcModules.length > 0
					? 'Core Depth Shift (+ QAQC) Saved ✓'
					: 'Core Depth Shift Saved ✓';
			appStatus.success(
				pendingQaqcModules.length > 0
					? 'Saved shifted core depths, CPORE/CPERM, lineage & pending QAQC curves'
					: 'Saved shifted core depths, CPORE/CPERM curves & shift lineage',
				wid
			);
		} catch (e: any) {
			this.lastError = e?.message || 'Failed to save core depth shift';
		} finally {
			this.isSaving = false;
		}
	}

	/**
	 * Rebuild in-memory CPORE/CPERM log curves and baseline snapshots from current `coreSamples`
	 * (e.g., after adding, editing, or deleting core rows in the Ancillary tab).
	 */
	syncCoreCurvesFromSamples() {
		this.originalCoreSamples = this.coreSamples.map((s) => ({
			...s,
			raw_depth: Number(s.raw_depth ?? s.depth ?? 0)
		}));
		this.originalScalPc = this.scalPc.map((s) => ({
			...s,
			raw_depth: Number(s.raw_depth ?? s.depth ?? 0)
		}));

		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		if (dept.length === 0) return;

		// Preserve uncovered LAS-imported CPORE/CPERM points while overlaying current
		// discrete coreSamples and scalPc (pure-RCA deletions still clear cleanly because
		// lasCoreBaseline excludes indices covered by originalCoreSamples on load).
		const overlaid = overlayCoreSamplesOntoCurves(
			dept,
			{
				cpore: this.lasCoreBaseline.cpore,
				cperm: this.lasCoreBaseline.cperm,
				qv: this.lasCoreBaseline.qv
			},
			this.coreSamples,
			this.scalPc
		);
		const newCpore = overlaid.cpore;
		const newCperm = overlaid.cperm;
		const newQvCore = overlaid.qv;
		const newCporeAmb = overlaid.cporeAmb;
		const newCpermAir = overlaid.cpermAir;
		const hasAmb = overlaid.hasAmb;
		const hasAir = overlaid.hasAir;
		const hasQv = overlaid.hasQv;

		const nextCurves: Record<string, number[]> = {
			...this.curves,
			CPORE: newCpore,
			CPERM: newCperm
		};
		const nextOrig: Record<string, number[]> = {
			...this.originalCurves,
			CPORE: [...newCpore],
			CPERM: [...newCperm]
		};
		if (hasAmb) {
			nextCurves['CPORE_AMB'] = newCporeAmb;
			nextCurves['CPORE_ORI'] = [...newCporeAmb];
		}
		if (hasAir) {
			nextCurves['CPERM_AIR'] = newCpermAir;
			nextCurves['CPERM_ORI'] = [...newCpermAir];
		}
		if (hasQv) {
			nextCurves['QV_CORE'] = newQvCore;
			nextCurves['QV_CORE_ORI'] = [...newQvCore];
		}
		if (this.curves['CORE_PORO']) {
			nextCurves['CORE_PORO'] = [...newCpore];
			nextOrig['CORE_PORO'] = [...newCpore];
		}
		if (this.curves['CORE_PERM']) {
			nextCurves['CORE_PERM'] = [...newCperm];
			nextOrig['CORE_PERM'] = [...newCperm];
		}
		this.curves = nextCurves;
		this.originalCurves = nextOrig;
		this.stats = {
			...this.stats,
			CPORE: computeSummaryStats(newCpore, dept),
			CPERM: computeSummaryStats(newCperm, dept),
			...(hasAmb ? { CPORE_AMB: computeSummaryStats(newCporeAmb, dept) } : {}),
			...(hasAir ? { CPERM_AIR: computeSummaryStats(newCpermAir, dept) } : {})
		};
	}

	/**
	 * Rebuild in-memory `BS` (bit size) curve from `this.holeSections` so Track 1 (`CALI / BS`)
	 * updates immediately when hole sections are added, edited, or deleted.
	 */
	syncBitSizeCurveFromHoleSections() {
		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		if (dept.length === 0) return;

		const validSections = [...this.holeSections]
			.filter(
				(s) =>
					Number.isFinite(Number(s.top)) &&
					Number(s.bottom) > Number(s.top) &&
					s.bit_size != null &&
					Number.isFinite(Number(s.bit_size)) &&
					Number(s.bit_size) > 0
			)
			.sort((a, b) => Number(a.top) - Number(b.top));

		if (validSections.length === 0) return;

		const newBs = dept.map((d) => {
			if (!Number.isFinite(d)) return Number.NaN;
			let val = Number.NaN;
			for (const s of validSections) {
				if (d >= Number(s.top) && d <= Number(s.bottom)) {
					val = Number(s.bit_size);
				}
			}
			return val;
		});
		if (!newBs.some((v) => Number.isFinite(v))) return;

		this.curves = {
			...this.curves,
			BS: newBs
		};
		this.stats = {
			...this.stats,
			BS: computeSummaryStats(newBs, dept)
		};
	}

	/**
	 * Immediately update VSH_GR, IGR, GR_CLEAN_LINE, GR_SHALE_LINE and VSH_DN in
	 * `this.curves` in-memory as the user adjusts Vsh endpoints, baselines, or transforms
	 * so LogTrackCanvas and CrossplotCanvas update at 60fps.
	 */
	applyLiveVshGr() {
		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const lp = workbench.lithoParams;
		const grArr = selectedGamma(lp, this.curves);
		if (dept.length === 0) return;

		const tvdArr =
			this.curves['TVD'] ?? this.curves['TVDSS'] ?? this.curves['TVD_SS'] ?? undefined;
		const rhobArr = this.curves['RHOB_HC'] ?? this.curves['RHOB'] ?? [];
		const nphiArr = this.curves['NPHI_HC'] ?? this.curves['NPHI'] ?? [];
		const badholeArr = this.curves['BADHOLE'] ?? [];
		const coalArr = this.curves['COAL_FLAG'] ?? [];
		const hcFlagArr = this.curves['HC_FLAG'] ?? [];

		const { cleanLine, shaleLine, transforms: ivTransforms } = evaluateGammaBaselines(
			lp,
			dept,
			tvdArr
		);
		const activeTransform: VshGrTransform = lp.vshGrTransform ?? 'linear';
		const rhoShale = Number.isFinite(lp.vshGrRhoShale) ? lp.vshGrRhoShale : 2.65;
		const compositeMode = lp.vshGrCompositeMode ?? 'none';

		const vshDnArr = this.curves['VSH_DN']
			? [...this.curves['VSH_DN']]
			: new Array(dept.length).fill(Number.NaN);
		for (const r of this.vshDnBaseRows) {
			vshDnArr[r.logIndex] = r.VSH_DN;
		}

		const igrArr = new Array<number>(dept.length).fill(Number.NaN);
		const vshGrArr = dept.map((_, i) => {
			const g = grArr[i];
			const cVal = cleanLine[i];
			const sVal = shaleLine[i];
			if (!Number.isFinite(g) || !Number.isFinite(cVal) || !Number.isFinite(sVal)) {
				return Number.NaN;
			}
			const span = Math.abs(sVal - cVal) > 1e-4 ? sVal - cVal : 100.0;
			const igr = Math.max(0.0, Math.min(1.0, (g - cVal) / span));
			igrArr[i] = igr;
			const rowTr: VshGrTransform = ivTransforms[i] ?? activeTransform;
			let vsh =
				lp.gammaSource === 'sp'
					? igr
					: applyVshGrTransform(igr, rowTr, rhobArr[i], rhoShale);
			if (compositeMode === 'min_gr_dn' && Number.isFinite(vshDnArr[i])) {
				const isBh = Number.isFinite(badholeArr[i]) && badholeArr[i] > 0.5;
				const isCoal = Number.isFinite(coalArr[i]) && coalArr[i] > 0.5;
				const isHc = Number.isFinite(hcFlagArr[i]) && hcFlagArr[i] > 0.5;
				const phidEst = Number.isFinite(rhobArr[i]) ? (2.65 - rhobArr[i]) / 1.65 : Number.NaN;
				const gasXover =
					Number.isFinite(phidEst) &&
					Number.isFinite(nphiArr[i]) &&
					phidEst - nphiArr[i] > 0.06;
				if (!isBh && !isCoal && !isHc && !gasXover) {
					vsh = Math.min(vsh, vshDnArr[i]);
				}
			}
			return Math.max(0.0, Math.min(1.0, vsh));
		});

		this.curves = {
			...this.curves,
			VSH_GR: vshGrArr,
			VSH_DN: vshDnArr,
			IGR: igrArr,
			GR_CLEAN_LINE: cleanLine,
			GR_SHALE_LINE: shaleLine
		};
		this.markModuleComputed('litho-poro', ['VSH_GR', 'VSH_DN']);
	}

	/**
	 * Build good-hole, non-coal baseline intervals seeded from the well's loaded zones
	 * (or split into upper/lower halves if no zones are defined).
	 */
	seedVshIntervalsFromZones(pLow = 0.05, pHigh = 0.95): VshBaselineInterval[] {
		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		const lp = workbench.lithoParams;
		const gamma = selectedGamma(lp, this.curves);
		const badholeArr = this.curves['BADHOLE'] ?? [];
		const coalArr = this.curves['COAL_FLAG'] ?? [];
		const fallbackEp = gammaEndpoints(lp);

		const calcRangePercentiles = (topD: number, botD: number) => {
			const vals: number[] = [];
			for (const i of this.visibleIndices) {
				const d = dept[i];
				const g = gamma[i];
				if (!Number.isFinite(d) || !Number.isFinite(g) || d < topD || d > botD) continue;
				if (Number.isFinite(badholeArr[i]) && badholeArr[i] > 0.5) continue;
				if (Number.isFinite(coalArr[i]) && coalArr[i] > 0.5) continue;
				vals.push(g);
			}
			if (vals.length < 3) {
				return { clean: fallbackEp.clean, shale: fallbackEp.shale };
			}
			vals.sort((a, b) => a - b);
			const pct = (f: number) => {
				const pos = (vals.length - 1) * f;
				const lo = Math.floor(pos);
				return vals[lo] + (vals[Math.ceil(pos)] - vals[lo]) * (pos - lo);
			};
			const clean = Number(Math.max(0, pct(pLow)).toFixed(1));
			const shale = Number(Math.max(clean + 1.0, pct(pHigh)).toFixed(1));
			return { clean, shale };
		};

		const visDepths = this.visibleIndices
			.map((i) => dept[i])
			.filter(Number.isFinite)
			.sort((a, b) => a - b);
		if (visDepths.length < 2) return [];
		const minD = visDepths[0];
		const maxD = visDepths[visDepths.length - 1];

		const zoneRanges: { zone_name: string; top_depth: number; bottom_depth: number }[] = [];
		const sortedTops = [...(this.tops ?? [])]
			.filter((t) => Number.isFinite(t.depth) && Boolean(t.name?.trim()))
			.sort((a, b) => a.depth - b.depth);
		if (sortedTops.length > 0) {
			for (let i = 0; i < sortedTops.length; i++) {
				const topD = sortedTops[i].depth;
				const botD = i < sortedTops.length - 1 ? sortedTops[i + 1].depth : maxD;
				if (botD > minD && topD < maxD && botD > topD) {
					zoneRanges.push({
						zone_name: sortedTops[i].name.trim(),
						top_depth: Math.max(minD, topD),
						bottom_depth: Math.min(maxD, botD)
					});
				}
			}
		} else if (this.zonesColumn.length > 0) {
			const byZone = new Map<string, { min: number; max: number }>();
			for (const i of this.visibleIndices) {
				const d = dept[i];
				const z = (this.zonesColumn[i] ?? '').trim();
				if (!Number.isFinite(d) || !z) continue;
				const cur = byZone.get(z);
				if (!cur) byZone.set(z, { min: d, max: d });
				else {
					if (d < cur.min) cur.min = d;
					if (d > cur.max) cur.max = d;
				}
			}
			for (const [zName, span] of byZone.entries()) {
				if (span.max > span.min) {
					zoneRanges.push({
						zone_name: zName,
						top_depth: span.min,
						bottom_depth: span.max
					});
				}
			}
			zoneRanges.sort((a, b) => a.top_depth - b.top_depth);
		}

		const intervals: VshBaselineInterval[] = [];
		if (zoneRanges.length > 0) {
			for (const z of zoneRanges) {
				const topD = Number(z.top_depth.toFixed(2));
				const botD = Number(z.bottom_depth.toFixed(2));
				if (botD <= topD) continue;
				const { clean, shale } = calcRangePercentiles(topD, botD);
				intervals.push({
					top_depth: topD,
					bottom_depth: botD,
					gr_clean_top: clean,
					gr_clean_bottom: clean,
					gr_shale_top: shale,
					gr_shale_bottom: shale,
					zone: z.zone_name,
					transform: null
				});
			}
		}

		if (intervals.length === 0) {
			const midD = Number(((minD + maxD) / 2).toFixed(2));
			const upper = calcRangePercentiles(minD, midD);
			const lower = calcRangePercentiles(midD, maxD);
			intervals.push(
				{
					top_depth: Number(minD.toFixed(2)),
					bottom_depth: midD,
					gr_clean_top: upper.clean,
					gr_clean_bottom: upper.clean,
					gr_shale_top: upper.shale,
					gr_shale_bottom: upper.shale,
					zone: 'Upper Interval',
					transform: null
				},
				{
					top_depth: midD,
					bottom_depth: Number(maxD.toFixed(2)),
					gr_clean_top: lower.clean,
					gr_clean_bottom: lower.clean,
					gr_shale_top: lower.shale,
					gr_shale_bottom: lower.shale,
					zone: 'Lower Interval',
					transform: null
				}
			);
		}
		return intervals;
	}

	/**
	 * Auto-calibrate GR/CGR endpoints (constant, top-bottom trend, or per-interval) through
	 * the active nonlinear transform so `VSH_GR` matches `VSH_DN` in the selected anchor regime.
	 */
	autoCalibrateVshGr(overrideScope?: 'shale_sand' | 'shale_only' | 'all' | 'brushed') {
		const scope = overrideScope ?? workbench.vshCalibScope;
		const lp = workbench.lithoParams;
		const vc = this.vshComparison;
		const sandRows = vc.rows.filter((r) => r.REGIME === 'clean_sand');
		const goodRows = vc.rows.filter((r) => r.REGIME !== 'excluded');
		const brushed = workbench.brushedDepthIndices;
		const isSp = lp.gammaSource === 'sp';
		const activeTransform: VshGrTransform = isSp ? 'linear' : (lp.vshGrTransform ?? 'linear');
		const rhoShale = Number.isFinite(lp.vshGrRhoShale) ? lp.vshGrRhoShale : 2.65;
		const unitLabel = isSp ? 'mV' : 'gAPI';
		const allGoodGamma = goodRows.map((r) => r.GR);
		const heldCleanNote =
			scope === 'shale_sand' && sandRows.length < 3
				? ' — no clean water sand, clean endpoint held'
				: '';

		if (goodRows.length < 3) {
			appStatus.info(
				`Not enough valid ${gammaLabel(lp)} & NPHI-RHOB points to calibrate`,
				workbench.wellId ?? undefined
			);
			return;
		}

		const fitSubset = (
			subsetRows: typeof vc.rows,
			seed: { clean: number; shale: number },
			tr: VshGrTransform
		) => {
			const subShale = subsetRows.filter((r) => r.REGIME === 'clean_shale');
			const subSand = subsetRows.filter((r) => r.REGIME === 'clean_sand');
			const subGood = subsetRows.filter((r) => r.REGIME !== 'excluded');
			const subBrushed =
				brushed.size > 0 ? subsetRows.filter((r) => brushed.has(r.logIndex)) : [];
			const holdClean = scope === 'shale_only' || (scope === 'shale_sand' && subSand.length < 3);
			const groups = holdClean
				? [{ points: subShale.length >= 3 ? subShale : subGood, weight: 1 }]
				: scope === 'shale_sand' && subShale.length >= 3 && subSand.length >= 3
					? [
							{ points: subShale, weight: 0.5 },
							{ points: subSand, weight: 0.5 }
						]
					: [
							{
								points:
									scope === 'brushed' && subBrushed.length >= 3 ? subBrushed : subGood,
								weight: 1
							}
						];
			if (groups.every((g) => g.points.length < 2)) return seed;
			const effectiveTr: VshGrTransform = isSp ? 'linear' : tr;
			const refGamma = subGood.length >= 2 ? subGood.map((r) => r.GR) : allGoodGamma;
			return calibrateGamma(groups, seed, holdClean, effectiveTr, rhoShale, {
				allGoodGamma: refGamma,
				allowNegative: isSp
			});
		};

		if (lp.vshGrBaselineMode === 'intervals' && lp.vshGrIntervals.length > 0) {
			lp.vshGrIntervals = lp.vshGrIntervals.map((iv) => {
				const ivRows = vc.rows.filter(
					(r) => r.DEPTH >= iv.top_depth && r.DEPTH <= iv.bottom_depth
				);
				if (ivRows.length < 3) return iv;
				const ivTr: VshGrTransform = iv.transform ?? activeTransform;
				const midDepth = (iv.top_depth + iv.bottom_depth) / 2;
				const topRows = ivRows.filter((r) => r.DEPTH <= midDepth);
				const botRows = ivRows.filter((r) => r.DEPTH > midDepth);
				if (topRows.length >= 4 && botRows.length >= 4) {
					const topFit = fitSubset(
						topRows,
						{ clean: iv.gr_clean_top, shale: iv.gr_shale_top },
						ivTr
					);
					const botFit = fitSubset(
						botRows,
						{ clean: iv.gr_clean_bottom, shale: iv.gr_shale_bottom },
						ivTr
					);
					return {
						...iv,
						gr_clean_top: topFit.clean,
						gr_shale_top: topFit.shale,
						gr_clean_bottom: botFit.clean,
						gr_shale_bottom: botFit.shale
					};
				}
				const fitted = fitSubset(
					ivRows,
					{ clean: iv.gr_clean_top, shale: iv.gr_shale_top },
					ivTr
				);
				return {
					...iv,
					gr_clean_top: fitted.clean,
					gr_clean_bottom: fitted.clean,
					gr_shale_top: fitted.shale,
					gr_shale_bottom: fitted.shale
				};
			});
			this.applyLiveVshGr();
			appStatus.success(
				`Calibrated ${lp.vshGrIntervals.length} ${gammaLabel(lp)} intervals (${activeTransform}${heldCleanNote}) → RMSE = ${this.vshComparison.active.rmse ?? '—'}`,
				workbench.wellId ?? undefined
			);
			return;
		}

		if (lp.vshGrBaselineMode === 'top_bottom') {
			const depths = goodRows.map((r) => r.DEPTH).sort((a, b) => a - b);
			const midDepth = depths[Math.floor(depths.length / 2)];
			const topRows = vc.rows.filter((r) => r.DEPTH <= midDepth);
			const botRows = vc.rows.filter((r) => r.DEPTH > midDepth);
			const topFit = fitSubset(topRows, gammaEndpoints(lp), activeTransform);
			const botFit = fitSubset(botRows, gammaBottomEndpoints(lp), activeTransform);
			setGammaEndpoints(lp, topFit.clean, topFit.shale);
			setGammaBottomEndpoints(lp, botFit.clean, botFit.shale);
			this.applyLiveVshGr();
			appStatus.success(
				`Calibrated ${gammaLabel(lp)} top→bottom (${activeTransform}${heldCleanNote}): clean ${topFit.clean}→${botFit.clean}, shale ${topFit.shale}→${botFit.shale} ${unitLabel} (RMSE = ${this.vshComparison.active.rmse ?? '—'})`,
				workbench.wellId ?? undefined
			);
			return;
		}

		const fitted = fitSubset(vc.rows, gammaEndpoints(lp), activeTransform);
		setGammaEndpoints(lp, fitted.clean, fitted.shale);
		this.applyLiveVshGr();
		appStatus.success(
			`Calibrated ${gammaLabel(lp)} (${activeTransform}${heldCleanNote}) → VSH_DN: clean = ${fitted.clean.toFixed(1)} ${unitLabel}, shale = ${fitted.shale.toFixed(1)} ${unitLabel} (RMSE = ${this.vshComparison.active.rmse ?? '—'})`,
			workbench.wellId ?? undefined
		);
	}

	getReadoutAtDepth(depth: number | null): Record<string, number | null> {
		if (depth === null || !Number.isFinite(depth)) return {};
		const dept = this.curves['DEPT'] ?? this.curves['DEPTH'] ?? [];
		if (dept.length === 0) return {};

		// Binary search nearest index
		let lo = 0;
		let hi = dept.length - 1;
		while (lo < hi) {
			const mid = (lo + hi) >> 1;
			if (dept[mid] < depth) lo = mid + 1;
			else hi = mid;
		}
		if (lo > 0 && Math.abs(dept[lo - 1] - depth) < Math.abs(dept[lo] - depth)) {
			lo = lo - 1;
		}

		const out: Record<string, number | null> = { DEPT: dept[lo] };
		for (const k of [
			'TVD',
			'TVDSS',
			'GR',
			'CGR',
			'POTA',
			'THOR',
			'URAN',
			'CALI',
			'BS',
			'RT',
			'RT_ENV_CORR',
			'RD',
			'RDEP',
			'RDEEP',
			'LLD',
			'RM',
			'RMED',
			'ILM',
			'RLA3',
			'RS',
			'RSHAL',
			'RSHA',
			'LLS',
			'SFL',
			'RLA1',
			'RXO',
			'RXOZ',
			'MSFL',
			'RMLL',
			'MLL',
			'RXO_EST',
			'RT_MOD',
			'NPHI',
			'RHOB',
			'NPHI_HC',
			'RHOB_HC',
			'DTC',
			'DT',
			'DTCO',
			'AC',
			'DT4P',
			'PEF',
			'DRHO',
			'VCLAY',
			'VSH',
			'VSH_GR',
			'VSH_LAM',
			'VSH_DIS',
			'VSH_STR',
			'VCALC',
			'VDOLO',
			'VSAND',
			'VSILT',
			'VCOAL',
			'VANHY',
			'VPYRI',
			'VPYR',
			'VSIDE',
			'VSID',
			'PHIT_BLK',
			'PERM_BLK',
			'PHIT',
			'PHIE',
			'PHIT_SAND',
			'PERM',
			'PERM_TRANS',
			'PERM_CLOUD_P10',
			'PERM_CLOUD_P50',
			'PERM_CLOUD_P90',
			'CPERM',
			'CORE_PERM',
			'CPERM_AIR',
			'CPORE',
			'CORE_PORO',
			'CPORE_AMB',
			'ROCK_FLAG',
			'ROCK_FLAG_ML',
			'DRT',
			'FZI',
			'R35',
			'RFN',
			'SW',
			'SWT',
			'SWT_BLK',
			'SWE_BLK',
			'SWE',
			'SWIRR',
			'SHF',
			'SW_SHF',
			'SW_CHOO',
			'PAY',
			'PAY_FLAG',
			'PAY_FLAGS',
			'RES_FLAG',
			'GAS_FLAG',
			'OIL_FLAG',
			'UNC_FLAG',
			'BADHOLE',
			'TOC',
			'TOC_PASSEY',
			'DELTA_LOG_R'
		]) {
			const arr = this.curves[k] ?? this.curves[k + '.'];
			if (arr) {
				const v = arr[lo];
				out[k] = Number.isFinite(v) ? v : null;
			}
		}

		for (const [curve, aliases] of Object.entries({
			POTA: ['POTA.', 'HFKO', 'HFKO.', 'POT', 'POT.', 'K', 'K.', 'POTA_NORM'],
			THOR: ['THOR.', 'HTHO', 'HTHO.', 'TH', 'TH.', 'THO'],
			URAN: ['URAN.', 'HURA', 'HURA.', 'U', 'U.', 'URA']
		})) {
			if (out[curve] !== null && out[curve] !== undefined) continue;
			for (const alias of aliases) {
				const value = this.curves[alias]?.[lo];
				if (typeof value === 'number' && Number.isFinite(value)) {
					out[curve] = value;
					break;
				}
			}
		}

		// Fallback to discrete core plug samples when nearest continuous log curve cell is empty
		if (this.coreSamples.length > 0 && depth !== null) {
			let bestSample: any = null;
			let minDiff = 0.5; // within 0.5m of cursor depth
			for (const s of this.coreSamples) {
				const sd = Number(s.depth ?? s.DEPTH);
				if (Number.isFinite(sd)) {
					const diff = Math.abs(sd - depth);
					if (diff <= minDiff) {
						minDiff = diff;
						bestSample = s;
					}
				}
			}
			if (bestSample) {
				const p = Number(bestSample.porosity ?? bestSample.CPORE ?? bestSample.poro);
				if (
					Number.isFinite(p) &&
					p > 0 &&
					(out['CPORE'] === null || out['CPORE'] === undefined)
				) {
					out['CPORE'] = p > 1.0 ? p / 100.0 : p;
				}
				const k = Number(bestSample.permeability ?? bestSample.CPERM ?? bestSample.perm);
				if (
					Number.isFinite(k) &&
					k > 0 &&
					(out['CPERM'] === null || out['CPERM'] === undefined)
				) {
					out['CPERM'] = k;
				}
			}
		}

		return out;
	}

	clearWell() {
		this.curves = {};
		this.originalCurves = {};
		this.committedBaseCurves = {};
		this.zonesColumn = [];
		this.stats = {};
		this.tops = [];
		this.contacts = [];
		this.perforations = [];
		this.holeSections = [];
		this.flushedZoneQc = null;
		this.mudGasPeaks = [];
		this.coreSamples = [];
		this.originalCoreSamples = [];
		this.lasCoreBaseline = { cpore: null, cperm: null, qv: null };
		this.originalScalPc = [];
		this.scalPc = [];
		this.scalKr = [];
		this.scalKrQc = [];
		this.scalKrConditions = [];
		this.projectScalKr = [];
		this.projectScalKrQc = [];
		this.projectScalKrConditions = [];
		this.pressureTests = [];
		this.survey = [];
		this.header = {};
		this.config = {};
		this.renamedCurves = {};
		this.curveProvenance = {};
		this.curveCategories = {};
		this.pendingCurveProvenance = {};
		this.lastUnitWarning = null;
		this.porosityComparison = null;
		this.permeabilityComparison = null;
		this.porosityComparisonKey = '';
		this.permeabilityComparisonKey = '';
		this.porosityComparisonError = null;
		this.permeabilityComparisonError = null;
		this.staleCurveNames = [];
		this.staleCurvesMeta = {};
		this.latestProvenanceByModule = {};
		this.calcRunHistory = [];
		this.lastError = null;
		this.lastSavedMessage = null;
		this.pendingModuleCurves = {};
		this.pendingModuleRowIndices = {};
		this.pendingParamSnapshots = {};
		this.coreShiftDelta = 0;
		this.coreStretchFactor = 1.0;
		this.corePivotDepth = null;
		this.coreTiePoints = [];
		this.coreShiftDirty = false;
		this.coreShiftApplied = false;
		moduleParams.reset();
	}
}

export const wellData = new WellDataState();
