/**
 * Per-interval persistence of single-well module parameters.
 *
 * Parameters are stored in the well config under `module_params[module][selectionKey]`, where the
 * selection key is derived from the active zone selection (takes precedence) or the active depth
 * window, falling back to `well` when no filter is active. Saved parameters are restored
 * automatically on exact selection-key match when the well is loaded or the selection changes.
 */
import { deleteWellModuleParams } from '$lib/api/client';
import { normalizeAndSortOverrides } from '$lib/utils/manualOverrides';
import { workbench, type FluidSwtOverride, type LithoOverride } from './workbench.svelte';

export const SINGLE_WELL_REGIONAL_DEFAULTS: Record<ParamModuleKey, Record<string, any>> = {
	'qaqc-badhole': {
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
	},
	'qaqc-rhob-recon': {
		method: 'auto',
		includeNphi: false,
		ridgeAlpha: 1.0,
		syncEndpoints: true,
		excludeCoal: true,
		nphiScope: 'severe_only',
		nphiDcaliThreshold: 3.5,
		nphiMaxThreshold: 0.45,
		useEnvCorrInMild: true,
		dtcScope: 'off',
		dtcMethod: 'auto',
		dtcDcaliThreshold: 4.5,
		dtsScope: 'off',
		dtsMethod: 'auto',
		dtsDcaliThreshold: 2.5,
		spliceMode: 'anchored_taper',
		taperDepthFt: 3.0,
		infillMissingNd: true,
		nphiCoupling: 'physics_prior',
		excludeHcFromCalibration: false,
		excludeRtInHc: 'auto',
		fitByZone: false
	},
	'qaqc-imputation': {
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
	},
	'qaqc-env': {
		useEnvCorrected: true,
		confidenceWeighting: true,
		useHoleSections: true,
		bitsizeDefault: 8.5,
		mudWeight: 9.5,
		surfaceTemp: 77.0,
		tempGradient: 1.64592,
		salinityPpm: 30000.0
	},
	'qaqc-enhance': {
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
	},
	'litho-poro': {
		litho: {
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
			useEditedLogs: true,
			useImputedLogs: false,
			useNormalizedLogs: false,
			bypassManualOverrides: false,
			grClean: 20.0,
			grClay: 120.0,
			drySandNphi: -0.02,
			drySandRhob: 2.65,
			dryClayNphi: 0.44,
			dryClayRhob: 2.78,
			fluidNphi: 1.0,
			fluidRhob: 1.0,
			inputLogs: [],
			badholeTreatment: 'interpolate'
		},
		ts: {
			cleanSandPoint: [-0.02, 2.65],
			pureShalePoint: [0.44, 2.78],
			fluidPoint: [1.0, 1.0],
			useInSaturation: false,
			useInPerm: false
		}
	},
	perm: {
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
		permMax: 100000,
		useTsInPerm: false
	},
	saturation: {
		method: 'archie',
		rwMode: 'salinity_temp',
		measSystem: 'metric',
		a: 1.0,
		m: 2.0,
		n: 2.0,
		rwVal: 0.05,
		waterSalinity: 30000,
		useFluidSystems: true,
		fluidFallbackMode: 'default',
		useFptTemp: true,
		rsh: 2.0,
		swbMode: 'phie_phit',
		swb: 0.2,
		rwbMode: 'shale',
		rwb: 0.1,
		fwl: 0,
		bypassManualOverrides: false,
		useTsInSaturation: false
	},
	scal: {
		model: 'let',
		swirr: 0.15,
		sor: 0.2,
		l_w: 2.0,
		e_w: 1.0,
		t_w: 1.0,
		l_o: 2.0,
		e_o: 1.0,
		t_o: 1.0
	},
	source_rock: {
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
	},
	ressum: {
		vclCutoff: 0.4,
		phieCutoff: 0.08,
		swCutoff: 0.6,
		permSource: 'auto',
		applyPermCutoff: false,
		permMin: 1.0
	}
};

export type ParamModuleKey =
	| 'qaqc-badhole'
	| 'qaqc-rhob-recon'
	| 'qaqc-imputation'
	| 'qaqc-env'
	| 'qaqc-enhance'
	| 'source_rock'
	| 'litho-poro'
	| 'perm'
	| 'saturation'
	| 'scal'
	| 'ressum';

export const PARAM_MODULE_KEYS: ParamModuleKey[] = [
	'qaqc-badhole',
	'qaqc-rhob-recon',
	'qaqc-imputation',
	'qaqc-env',
	'qaqc-enhance',
	'source_rock',
	'litho-poro',
	'perm',
	'saturation',
	'scal',
	'ressum'
];

export const PARAM_MODULE_LABELS: Record<ParamModuleKey, string> = {
	'qaqc-badhole': 'Badhole Flagging',
	'qaqc-rhob-recon': 'Badhole Log Recon',
	'qaqc-imputation': 'Imputation',
	'qaqc-env': 'Env. Corrections',
	'qaqc-enhance': 'Resolution Enhancement',
	source_rock: 'Source Rock (TOC)',
	'litho-poro': 'Litho & Poro',
	perm: 'Permeability',
	saturation: 'Saturation',
	scal: 'SCAL',
	ressum: 'Res. Summary'
};

export interface ParamSelection {
	zones: string[] | null;
	min_depth: number | null;
	max_depth: number | null;
}

export interface SavedModuleParamsEntry {
	params: Record<string, any>;
	selection: ParamSelection;
	label: string;
	saved_at: string;
}

export interface ModuleParamsSnapshot {
	key: string;
	label: string;
	selection: ParamSelection;
	params: Record<string, any>;
}

export type ModuleParamsMap = Partial<Record<string, Record<string, SavedModuleParamsEntry>>>;

const DEPTH_KEY_DECIMALS = 2;

export function isParamModuleKey(k: string): k is ParamModuleKey {
	return (PARAM_MODULE_KEYS as string[]).includes(k);
}

/**
 * Maps the pre-`qaqc-enhance` field names (saved under `litho-poro.ts`) onto the
 * dedicated resolution-enhancement module so existing configs keep their tuning.
 */
export const ENHANCE_LEGACY_KEY_MAP: Record<string, string> = {
	useEnhancedLogs: 'useEnhancedLogs',
	enhanceMode: 'mode',
	enhanceMethod: 'method',
	enhanceTargetFwhm: 'targetFwhm',
	enhanceNyquistFactor: 'nyquistFactor',
	enhanceLambdaVol: 'lambdaVol',
	enhanceMorozovTau: 'morozovTau',
	enhanceHuberDeltaMult: 'huberDeltaMult',
	enhanceVolumeWindow: 'volumeWindow',
	enhanceNoiseCapMult: 'noiseCapMult'
};

export function currentSelection(): ParamSelection {
	const zones = workbench.selectedZones.length > 0 ? [...workbench.selectedZones] : null;
	const df = workbench.depthFilter;
	return {
		zones,
		min_depth: df && Number.isFinite(df.min) ? df.min : null,
		max_depth: df && Number.isFinite(df.max) ? df.max : null
	};
}

/** Exact-match key: zones (sorted, combined) take precedence, then depth window, else whole well. */
export function selectionKey(sel: ParamSelection): string {
	if (sel.zones && sel.zones.length > 0) {
		const z = [...new Set(sel.zones.map((s) => String(s).trim()).filter(Boolean))].sort();
		if (z.length > 0) return `zone:${z.join('+')}`;
	}
	if (sel.min_depth !== null && sel.max_depth !== null) {
		const lo = Math.min(sel.min_depth, sel.max_depth).toFixed(DEPTH_KEY_DECIMALS);
		const hi = Math.max(sel.min_depth, sel.max_depth).toFixed(DEPTH_KEY_DECIMALS);
		return `depth:${lo}-${hi}`;
	}
	return 'well';
}

export function selectionLabel(sel: ParamSelection): string {
	if (sel.zones && sel.zones.length > 0) {
		const z = [...new Set(sel.zones)].sort();
		return z.length === 1 ? `Zone ${z[0]}` : `Zones ${z.join(' + ')}`;
	}
	if (sel.min_depth !== null && sel.max_depth !== null) {
		const lo = Math.min(sel.min_depth, sel.max_depth);
		const hi = Math.max(sel.min_depth, sel.max_depth);
		return `Depth ${lo.toFixed(1)}–${hi.toFixed(1)}`;
	}
	return 'Whole well';
}

export function clone<T>(v: T): T {
	return JSON.parse(JSON.stringify(v ?? null));
}

/** Copy only known keys from `src` onto reactive `target`, preserving type compatibility. */
export function assignKnown(target: Record<string, any>, src: Record<string, any> | null | undefined) {
	if (!src || typeof src !== 'object') return;
	for (const k of Object.keys(target)) {
		if (!(k in src)) continue;
		const nv = src[k];
		const cur = target[k];
		if (nv === undefined) continue;
		if (cur === null || nv === null) {
			target[k] = clone(nv);
		} else if (Array.isArray(cur)) {
			if (Array.isArray(nv)) target[k] = clone(nv);
		} else if (typeof cur === typeof nv) {
			if (typeof nv === 'number' && !Number.isFinite(nv)) continue;
			target[k] = typeof nv === 'object' ? clone(nv) : nv;
		}
	}
}

export interface ExtractedWellOverrides<T> {
	found: boolean;
	overrides: T[];
	bypass?: boolean;
}

/**
 * Resolve well-scoped manual overrides from well config.
 *
 * Precedence:
 *  1. Canonical top-level well config fields (`litho_manual_overrides` / `saturation_manual_overrides`).
 *  2. Legacy fallback: merge overrides saved inside any `module_params[module][*]` entry (sorted by
 *     `saved_at` ascending so newer edits win on matching `id`), recovering overrides previously
 *     stored only under zone- or depth-specific selection keys.
 */
export function extractWellManualOverrides(
	config: Record<string, any> | null | undefined,
	kind: 'litho'
): ExtractedWellOverrides<LithoOverride>;
export function extractWellManualOverrides(
	config: Record<string, any> | null | undefined,
	kind: 'saturation'
): ExtractedWellOverrides<FluidSwtOverride>;
export function extractWellManualOverrides(
	config: Record<string, any> | null | undefined,
	kind: 'litho' | 'saturation'
): ExtractedWellOverrides<any> {
	const cfg = (config || {}) as Record<string, any>;
	const topKey = kind === 'litho' ? 'litho_manual_overrides' : 'saturation_manual_overrides';
	const bypassKey =
		kind === 'litho' ? 'litho_bypass_manual_overrides' : 'saturation_bypass_manual_overrides';

	if (Array.isArray(cfg[topKey])) {
		return {
			found: true,
			overrides: normalizeAndSortOverrides(clone(cfg[topKey])),
			bypass: typeof cfg[bypassKey] === 'boolean' ? cfg[bypassKey] : undefined
		};
	}

	const modKey = kind === 'litho' ? 'litho-poro' : 'saturation';
	const modMap = (cfg.module_params?.[modKey] || {}) as Record<string, SavedModuleParamsEntry>;
	const entries = Object.entries(modMap)
		.map(([k, entry]) => ({ key: k, entry }))
		.filter(({ entry }) => entry && typeof entry.params === 'object');

	if (entries.length === 0) {
		return { found: false, overrides: [] };
	}

	// Oldest -> newest ('well' first on tie) so newest saved edits win on matching override IDs.
	entries.sort((a, b) => {
		const ta = a.entry.saved_at || '';
		const tb = b.entry.saved_at || '';
		if (ta !== tb) return ta.localeCompare(tb);
		if (a.key === 'well') return -1;
		if (b.key === 'well') return 1;
		return a.key.localeCompare(b.key);
	});

	let found = false;
	let bypass: boolean | undefined = undefined;
	const byKey = new Map<string, any>();
	for (const { entry } of entries) {
		const p = entry.params as Record<string, any>;
		const rawList =
			kind === 'litho'
				? Array.isArray(p?.litho?.manualOverrides)
					? p.litho.manualOverrides
					: Array.isArray(p?.manualOverrides)
						? p.manualOverrides
						: null
				: Array.isArray(p?.manualOverrides)
					? p.manualOverrides
					: null;
		const rawBypass =
			kind === 'litho'
				? typeof p?.litho?.bypassManualOverrides === 'boolean'
					? p.litho.bypassManualOverrides
					: undefined
				: typeof p?.bypassManualOverrides === 'boolean'
					? p.bypassManualOverrides
					: undefined;
		if (rawBypass !== undefined) bypass = rawBypass;
		if (Array.isArray(rawList)) {
			found = true;
			for (const item of rawList) {
				if (!item || typeof item !== 'object') continue;
				const cloned = clone(item);
				const dedupKey =
					typeof cloned.id === 'string' && cloned.id
						? `id:${cloned.id}`
						: `sig:${cloned.top}|${cloned.bottom}|${cloned.coalMode ?? ''}|${cloned.badholeMode ?? ''}|${cloned.fluidType ?? ''}|${cloned.swtMode ?? ''}|${cloned.swtValue ?? ''}`;
				byKey.set(dedupKey, cloned);
			}
		}
	}

	return {
		found,
		overrides: found ? normalizeAndSortOverrides(Array.from(byKey.values())) : [],
		bypass
	};
}

interface ParamAccessor {
	get: () => Record<string, any>;
	set: (p: Record<string, any>) => void;
}

const REGISTRY: Record<ParamModuleKey, ParamAccessor> = {
	'qaqc-badhole': {
		get: () => clone(workbench.badholeParams),
		set: (p) => assignKnown(workbench.badholeParams, p)
	},
	'qaqc-rhob-recon': {
		get: () => clone(workbench.badholeRhobParams),
		set: (p) => assignKnown(workbench.badholeRhobParams, p)
	},
	'qaqc-imputation': {
		get: () => clone(workbench.imputationParams),
		set: (p) => assignKnown(workbench.imputationParams, p)
	},
	'qaqc-env': {
		get: () => clone(workbench.envCorrParams),
		set: (p) => assignKnown(workbench.envCorrParams, p)
	},
	'qaqc-enhance': {
		get: () => clone(workbench.enhanceParams),
		set: (p) => assignKnown(workbench.enhanceParams, p)
	},
	'litho-poro': {
		get: () => ({ litho: clone(workbench.lithoParams), ts: clone(workbench.tsParams) }),
		set: (p) => {
			// Manual overrides are well-scoped; preserve existing well overrides unless explicitly restored at well level
			const prevOvs = workbench.wellId
				? workbench.getWellLithoManualOverrides(workbench.wellId)
				: (workbench.lithoParams.manualOverrides ?? []);
			const prevBypass = workbench.lithoParams.bypassManualOverrides;
			assignKnown(workbench.lithoParams, p?.litho);
			workbench.lithoParams.manualOverrides = normalizeAndSortOverrides<LithoOverride>(prevOvs);
			if (typeof prevBypass === 'boolean') {
				workbench.lithoParams.bypassManualOverrides = prevBypass;
			}
			if (p?.litho && !p.litho.gammaEndpoints) workbench.lithoParams.gammaEndpoints = {};
			if (p?.litho && !Array.isArray(p.litho.vshGrIntervals)) workbench.lithoParams.vshGrIntervals = [];
			if (workbench.lithoParams.model === 'vsh_bulk') {
				workbench.lithoParams.model = 'vsh_gr';
				if (workbench.lithoParams.gammaSource === 'gr') {
					workbench.lithoParams.grClean = workbench.lithoParams.bulkGrClean;
					workbench.lithoParams.grClay = workbench.lithoParams.bulkGrShale;
				}
			}
			assignKnown(workbench.tsParams, p?.ts);
			// Enhance settings moved out of Thomas-Stieber params into their own
			// QAQC-scoped module; forward any legacy values so saved configs survive.
			if (p?.ts && typeof p.ts === 'object') {
				const legacy: Record<string, any> = {};
				for (const [key, value] of Object.entries(ENHANCE_LEGACY_KEY_MAP)) {
					if (key in p.ts) legacy[value] = p.ts[key];
				}
				if (Object.keys(legacy).length > 0) assignKnown(workbench.enhanceParams, legacy);
			}
		}
	},
	perm: {
		get: () => ({ ...clone(workbench.permParams), useTsInPerm: workbench.tsParams.useInPerm }),
		set: (p) => {
			assignKnown(workbench.permParams, p);
			if (typeof p?.useTsInPerm === 'boolean') workbench.tsParams.useInPerm = p.useTsInPerm;
		}
	},
	saturation: {
		get: () => ({
			...clone(workbench.saturationParams),
			useTsInSaturation: workbench.tsParams.useInSaturation
		}),
		set: (p) => {
			const prevOvs = workbench.wellId
				? workbench.getWellManualOverrides(workbench.wellId)
				: (workbench.saturationParams.manualOverrides ?? []);
			const prevBypass = workbench.saturationParams.bypassManualOverrides;
			assignKnown(workbench.saturationParams, p);
			workbench.saturationParams.manualOverrides = normalizeAndSortOverrides<FluidSwtOverride>(prevOvs);
			if (typeof prevBypass === 'boolean') {
				workbench.saturationParams.bypassManualOverrides = prevBypass;
			}
			if (typeof p?.useTsInSaturation === 'boolean') {
				workbench.tsParams.useInSaturation = p.useTsInSaturation;
			}
		}
	},
	scal: {
		get: () => clone(workbench.scalParams),
		set: (p) => assignKnown(workbench.scalParams, p)
	},
	source_rock: {
		get: () => clone(workbench.tocParams),
		set: (p) => assignKnown(workbench.tocParams, p)
	},
	ressum: {
		get: () => clone(workbench.resSumParams),
		set: (p) => assignKnown(workbench.resSumParams, p)
	}
};

export function snapshotModuleParams(module: ParamModuleKey): ModuleParamsSnapshot {
	const selection = currentSelection();
	return {
		key: selectionKey(selection),
		label: selectionLabel(selection),
		selection,
		params: REGISTRY[module].get()
	};
}

/**
 * Map pre-existing flat well-config keys (written by older versions) into a virtual
 * whole-well entry so previously saved litho/saturation choices are not lost.
 */
function legacyWellEntry(
	module: ParamModuleKey,
	cfg: Record<string, any>
): SavedModuleParamsEntry | null {
	const num = (v: any) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
	const pt = (v: any): [number | undefined, number | undefined] =>
		Array.isArray(v) ? [num(v[0]), num(v[1])] : [undefined, undefined];
	const strip = (o: Record<string, any>) =>
		Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined));
	const wellSel: ParamSelection = { zones: null, min_depth: null, max_depth: null };

	if (module === 'litho-poro' && cfg.litho_model_key) {
		const [sN, sR] = pt(cfg.dry_sand_point);
		const [cN, cR] = pt(cfg.dry_clay_point);
		const [fN, fR] = pt(cfg.fluid_point);
		const [calcN, calcR] = pt(cfg.carbonate?.dry_calc_point);
		const [doloN, doloR] = pt(cfg.carbonate?.dry_dolo_point);
		const litho = strip({
			model: ['ssc', 'sand_shale', 'vsh_nd', 'carbonate', 'multi_mineral', 'vsh_gr', 'vsh_bulk'].includes(cfg.litho_model_key)
				? (cfg.litho_model_key === 'vsh_bulk' ? 'vsh_gr' : cfg.litho_model_key)
				: undefined,
			carbonateModel: cfg.carbonate?.carbonate_model,
			carbonateType: cfg.carbonate?.carbonate_type,
			carbonateMethod: cfg.carbonate?.carbonate_method,
			carbonateVclaySource: cfg.carbonate?.carbonate_vclay_source,
			carbonateLinearizePef: cfg.carbonate?.carbonate_linearize_pef,
			dryCalcNphi: calcN,
			dryCalcRhob: calcR,
			dryDoloNphi: doloN,
			dryDoloRhob: doloR,
			pefCalc: num(cfg.carbonate?.pef_calc),
			pefDolo: num(cfg.carbonate?.pef_dolo),
			pefClay: num(cfg.carbonate?.pef_clay),
			pefFluid: num(cfg.carbonate?.pef_fluid),
			porosityMethod:
				cfg.porosity_method_key === 'den' || cfg.porosity_method_key === 'density'
					? 'den'
					: ['sonic_wyllie', 'sonic_hunt_raymer', 'avg_weighted', 'avg_arithmetic', 'avg_gaymard'].includes(cfg.porosity_method_key)
						? cfg.porosity_method_key
						: cfg.porosity_method_key
						? 'neu_den'
						: undefined,
			phitSource:
				cfg.phit_source === 'multi_mineral'
					? 'multi_mineral'
					: cfg.phit_source
						? 'method'
						: undefined,
			sonicFluidDt: num(cfg.sonic_fluid_dt),
			grClean: num(cfg.gr_clean ?? (cfg.litho_model_key === 'vsh_bulk' && cfg.bulk_shale?.gamma_source === 'gr' ? cfg.bulk_shale?.gamma_clean : undefined)),
			grClay: num(cfg.gr_clay ?? (cfg.litho_model_key === 'vsh_bulk' && cfg.bulk_shale?.gamma_source === 'gr' ? cfg.bulk_shale?.gamma_shale : undefined)),
			gammaSource: (cfg.gamma ?? cfg.bulk_shale)?.gamma_source,
			gammaCurve: (cfg.gamma ?? cfg.bulk_shale)?.gamma_curve,
			thoriumCurve: (cfg.gamma ?? cfg.bulk_shale)?.thorium_curve,
			potassiumCurve: (cfg.gamma ?? cfg.bulk_shale)?.potassium_curve,
			gammaClean: num((cfg.gamma ?? cfg.bulk_shale)?.gamma_clean),
			gammaShale: num((cfg.gamma ?? cfg.bulk_shale)?.gamma_shale),
			gammaCleanBottom: num(cfg.gamma?.gamma_clean_bottom),
			gammaShaleBottom: num(cfg.gamma?.gamma_shale_bottom),
			vshGrTransform: cfg.gamma?.vsh_gr_transform,
			vshGrBaselineMode: cfg.gamma?.vsh_gr_baseline_mode,
			grCleanBottom: num(cfg.gamma?.gr_clean_bottom),
			grClayBottom: num(cfg.gamma?.gr_shale_bottom),
			vshGrIntervals: Array.isArray(cfg.gamma?.vsh_gr_intervals)
				? cfg.gamma.vsh_gr_intervals
				: undefined,
			vshGrDepthBasis: cfg.gamma?.vsh_gr_depth_basis,
			vshGrCompositeMode: cfg.gamma?.vsh_gr_composite_mode,
			vshGrRhoShale: num(cfg.gamma?.vsh_gr_rho_shale),
			cgrThCoefficient: num((cfg.gamma ?? cfg.bulk_shale)?.cgr_th_coefficient),
			cgrKCoefficient: num((cfg.gamma ?? cfg.bulk_shale)?.cgr_k_coefficient),
			drySandNphi: sN,
			drySandRhob: sR,
			dryClayNphi: cN,
			dryClayRhob: cR,
			fluidNphi: fN,
			fluidRhob: fR,
			minerals: Array.isArray(cfg.litho_minerals) ? cfg.litho_minerals : undefined,
			inputLogs: Array.isArray(cfg.litho_input_logs) ? cfg.litho_input_logs : undefined,
			badholeTreatment:
				cfg.badhole_treatment === 'vsh_gr' || cfg.badhole_treatment === 'gr'
					? 'reconstruct'
					: cfg.badhole_treatment
		});
		return { params: { litho }, selection: wellSel, label: 'Whole well (legacy)', saved_at: '' };
	}
	if (module === 'saturation' && cfg.sw_model_key) {
		const params = strip({
			method: ['waxman_smits', 'archie', 'simandoux', 'indonesian', 'dual_water'].includes(
				cfg.sw_model_key
			)
				? cfg.sw_model_key
				: undefined,
			a: num(cfg.sw_a),
			m: num(cfg.sw_m),
			n: num(cfg.sw_n),
			waterSalinity: num(cfg.water_salinity),
			useFluidSystems:
				typeof cfg.use_fluid_systems === 'boolean' ? cfg.use_fluid_systems : undefined,
			fluidFallbackMode: ['default', 'nearest_salinity'].includes(cfg.fluid_fallback_mode)
				? cfg.fluid_fallback_mode
				: undefined,
			rwPickett: num(cfg.rw_val),
			qvMethod: ['cec', 'qvn', 'crossplot', 'dual_water'].includes(cfg.qv_method)
				? cfg.qv_method
				: undefined,
			rsh: num(cfg.sw_rsh),
			swbMode: ['phie_phit', 'vsh_phish', 'constant'].includes(cfg.sw_swb_mode)
				? cfg.sw_swb_mode
				: undefined,
			swb: num(cfg.sw_swb),
			rwbMode: ['shale', 'shale_trend', 'clavier_temp', 'constant'].includes(cfg.sw_rwb_mode)
				? cfg.sw_rwb_mode
				: undefined,
			rwb: num(cfg.sw_rwb)
		});
		return { params, selection: wellSel, label: 'Whole well (legacy)', saved_at: '' };
	}
	return null;
}

export interface ModuleParamsStatus {
	key: string;
	label: string;
	matched: boolean;
	savedLabel: string | null;
	savedAt: string | null;
}

class ModuleParamsState {
	/** Per-module restore status for the currently active selection. */
	status = $state<Partial<Record<ParamModuleKey, ModuleParamsStatus>>>({});
	/** Number of saved selections per module for the loaded well. */
	savedCounts = $state<Partial<Record<ParamModuleKey, number>>>({});

	/** Apply saved params (exact, bundle subset, or whole well fallback) for the current selection. */
	applyForCurrentSelection(config: Record<string, any> | null | undefined) {
		const cfg = (config || {}) as Record<string, any>;
		const mp = (cfg.module_params || {}) as ModuleParamsMap;
		const sel = currentSelection();
		const key = selectionKey(sel);
		const label = selectionLabel(sel);
		const nextStatus: Partial<Record<ParamModuleKey, ModuleParamsStatus>> = {};
		const nextCounts: Partial<Record<ParamModuleKey, number>> = {};
		const wellLithoOv = extractWellManualOverrides(cfg, 'litho');
		const wellSatOv = extractWellManualOverrides(cfg, 'saturation');
		for (const module of PARAM_MODULE_KEYS) {
			const modMap = mp[module] || {};
			nextCounts[module] = Object.keys(modMap).length;
			let entry: SavedModuleParamsEntry | null = modMap[key] ?? null;
			let matchType: 'exact' | 'bundle' | 'fallback_all' = 'exact';
			if (!entry && sel.zones && sel.zones.length > 0) {
				const normSel = [...new Set(sel.zones.map((s) => String(s).trim()).filter(Boolean))].sort();
				const bundles = Object.entries(modMap)
					.filter(([, e]) => {
						const ez = (e.selection?.zones ?? []).map((s) => String(s).trim()).filter(Boolean);
						const s = new Set(ez);
						return normSel.every((z) => s.has(z));
					})
					.sort((a, b) => (a[1].selection?.zones?.length ?? 99) - (b[1].selection?.zones?.length ?? 99));
				if (bundles.length > 0) {
					entry = bundles[0][1];
					matchType = 'bundle';
				}
			}
			if (!entry && key !== 'well' && modMap['well']) {
				entry = modMap['well'];
				matchType = 'fallback_all';
			}
			if (!entry && key === 'well') {
				entry = legacyWellEntry(module, cfg);
				if (entry && Object.keys(modMap).length > 0) {
					matchType = 'fallback_all';
				}
			}
			if (entry && entry.params) {
				try {
					REGISTRY[module].set(entry.params);
				} catch {
					// Ignore malformed saved entry; keep current values
				}
			}
			if (module === 'saturation') {
				if (wellSatOv.found) {
					workbench.saturationParams.manualOverrides = wellSatOv.overrides;
					if (workbench.wellId) {
						workbench.setWellManualOverrides(workbench.wellId, wellSatOv.overrides);
					}
					if (wellSatOv.bypass !== undefined) {
						workbench.saturationParams.bypassManualOverrides = wellSatOv.bypass;
					}
				} else {
					workbench.saturationParams.manualOverrides = workbench.wellId
						? workbench.getWellManualOverrides(workbench.wellId)
						: [];
				}
			} else if (module === 'litho-poro') {
				if (wellLithoOv.found) {
					workbench.lithoParams.manualOverrides = wellLithoOv.overrides;
					if (workbench.wellId) {
						workbench.setWellLithoManualOverrides(workbench.wellId, wellLithoOv.overrides);
					}
					if (wellLithoOv.bypass !== undefined) {
						workbench.lithoParams.bypassManualOverrides = wellLithoOv.bypass;
					}
				} else {
					workbench.lithoParams.manualOverrides = workbench.wellId
						? workbench.getWellLithoManualOverrides(workbench.wellId)
						: [];
				}
			}
			let displayLabel = entry?.label ?? null;
			if (entry && matchType === 'bundle') {
				displayLabel = `${entry.label || 'Saved bundle'} (bundle)`;
			} else if (entry && matchType === 'fallback_all') {
				displayLabel = `${entry.label || 'Whole well'} (default)`;
			}
			nextStatus[module] = {
				key,
				label,
				matched: Boolean(entry),
				savedLabel: displayLabel,
				savedAt: entry?.saved_at || null
			};
		}
		this.status = nextStatus;
		this.savedCounts = nextCounts;
	}

	/** Mark modules as matched after a successful save for the given snapshots. */
	markSaved(snapshots: Array<{ module: ParamModuleKey } & ModuleParamsSnapshot>, mp: ModuleParamsMap) {
		const curKey = selectionKey(currentSelection());
		const nextStatus = { ...this.status };
		const nextCounts = { ...this.savedCounts };
		for (const s of snapshots) {
			nextCounts[s.module] = Object.keys(mp[s.module] || {}).length;
			if (s.key !== curKey) continue;
			const saved = mp[s.module]?.[s.key];
			nextStatus[s.module] = {
				key: s.key,
				label: s.label,
				matched: true,
				savedLabel: saved?.label ?? s.label,
				savedAt: saved?.saved_at ?? new Date().toISOString()
			};
		}
		this.status = nextStatus;
		this.savedCounts = nextCounts;
	}

	reset() {
		this.status = {};
		this.savedCounts = {};
	}

	getRegionalDefaults(module: ParamModuleKey): Record<string, any> {
		return clone(SINGLE_WELL_REGIONAL_DEFAULTS[module]);
	}

	/** Reset the current active reactive parameters in the workbench to regional default presets. */
	resetToRegionalDefaults(module: ParamModuleKey) {
		const defs = this.getRegionalDefaults(module);
		REGISTRY[module].set(defs);
	}

	/** Delete a specific saved preset for a module & selection key in the well config & backend. */
	async deleteSavedEntry(
		projectId: string | number,
		wellName: string,
		module: ParamModuleKey,
		key: string,
		wellConfig?: Record<string, any>
	): Promise<boolean> {
		try {
			await deleteWellModuleParams(projectId, wellName, module, key);
			if (wellConfig?.module_params?.[module]?.[key]) {
				delete wellConfig.module_params[module][key];
			}
			this.applyForCurrentSelection(wellConfig);
			return true;
		} catch {
			return false;
		}
	}

	/** Delete all saved presets for a module across all intervals in the well. */
	async deleteAllForModule(
		projectId: string | number,
		wellName: string,
		module: ParamModuleKey,
		wellConfig?: Record<string, any>
	): Promise<boolean> {
		try {
			await deleteWellModuleParams(projectId, wellName, module);
			if (wellConfig?.module_params?.[module]) {
				delete wellConfig.module_params[module];
			}
			this.applyForCurrentSelection(wellConfig);
			return true;
		} catch {
			return false;
		}
	}

	/** Extract a flat list of all saved entries for convenient tabular presentation. */
	getAllSavedEntries(wellConfig?: Record<string, any>): Array<{
		module: ParamModuleKey;
		moduleLabel: string;
		key: string;
		label: string;
		saved_at: string;
		params: Record<string, any>;
	}> {
		const mp = ((wellConfig?.module_params || {}) as ModuleParamsMap);
		const rows: Array<{
			module: ParamModuleKey;
			moduleLabel: string;
			key: string;
			label: string;
			saved_at: string;
			params: Record<string, any>;
		}> = [];
		for (const m of PARAM_MODULE_KEYS) {
			const modMap = mp[m] || {};
			for (const [k, e] of Object.entries(modMap)) {
				rows.push({
					module: m,
					moduleLabel: PARAM_MODULE_LABELS[m],
					key: k,
					label: e.label || k,
					saved_at: e.saved_at || '',
					params: e.params || {}
				});
			}
		}
		return rows;
	}
}

export const moduleParams = new ModuleParamsState();
