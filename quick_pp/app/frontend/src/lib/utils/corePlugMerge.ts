/**
 * Consistent union/overlay helpers for discrete `core_samples` (RCA / SCAL)
 * and LAS-imported log-grid `CPORE` / `CPERM` / `QV_CORE` curves.
 *
 * Prevents adding a partial SCAL or RCA subset (e.g. 9 SCAL plugs) from
 * shadowing or wiping out a full LAS-imported core curve (e.g. 137 plugs),
 * while preserving exact plug deletion semantics for pure-RCA wells.
 */

import { toFiniteOrNull } from './numericGuards.ts';

export interface NearestLogMatch {
	idx: number;
	dist: number;
}

/** Normalize positive core porosity to v/v (converting % > 1.0 to fraction), or null if absent/invalid. */
export function normalizeCorePoro(raw: unknown): number | null {
	const v = toFiniteOrNull(raw);
	if (v === null || v <= 0) return null;
	return v > 1.0 ? v / 100.0 : v;
}

/** Parse positive core permeability (mD), or null if absent/invalid. */
export function normalizeCorePerm(raw: unknown): number | null {
	const v = toFiniteOrNull(raw);
	if (v === null || v <= 0) return null;
	return v;
}

/** Parse non-negative core Qv (meq/mL), or null if absent/invalid. */
export function normalizeCoreQv(raw: unknown): number | null {
	const v = toFiniteOrNull(raw);
	if (v === null || v < 0) return null;
	return v;
}

/** Binary search nearest index in a sorted depth grid within `maxTolM` meters. */
export function findNearestLogIndex(
	depths: ReadonlyArray<number | null | undefined>,
	targetDepth: number,
	maxTolM = 0.5
): NearestLogMatch {
	const n = depths.length;
	if (n === 0 || !Number.isFinite(targetDepth)) {
		return { idx: -1, dist: Number.POSITIVE_INFINITY };
	}
	let lo = 0;
	let hi = n - 1;
	while (lo < hi) {
		const mid = (lo + hi) >> 1;
		const dm = depths[mid];
		if (typeof dm === 'number' && Number.isFinite(dm) && dm < targetDepth) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	const dLo = depths[lo];
	let bestIdx = typeof dLo === 'number' && Number.isFinite(dLo) ? lo : -1;
	let bestDist = bestIdx >= 0 ? Math.abs((dLo as number) - targetDepth) : Number.POSITIVE_INFINITY;
	if (lo > 0) {
		const dPrev = depths[lo - 1];
		if (typeof dPrev === 'number' && Number.isFinite(dPrev)) {
			const prevDist = Math.abs(dPrev - targetDepth);
			if (prevDist < bestDist) {
				bestDist = prevDist;
				bestIdx = lo - 1;
			}
		}
	}
	if (bestIdx < 0 || bestDist > maxTolM) {
		return { idx: -1, dist: bestDist };
	}
	return { idx: bestIdx, dist: bestDist };
}

/**
 * Collect nearest log-grid indices already covered by discrete `coreSamples`
 * for porosity, permeability, and optional extra properties so curve-level
 * fallback scans never emit duplicate markers at the same depth.
 */
export function collectCoveredCoreIndices(
	depths: ReadonlyArray<number | null | undefined>,
	coreSamples: ReadonlyArray<Record<string, any>>,
	maxTolM = 0.5
): {
	poroIndices: Set<number>;
	permIndices: Set<number>;
	anyIndices: Set<number>;
} {
	const poroIndices = new Set<number>();
	const permIndices = new Set<number>();
	const anyIndices = new Set<number>();
	if (!depths.length || !coreSamples.length) {
		return { poroIndices, permIndices, anyIndices };
	}
	for (const s of coreSamples) {
		const sd = toFiniteOrNull(s.depth ?? s.DEPTH ?? s.raw_depth);
		if (sd === null) continue;
		const pVal = normalizeCorePoro(s.porosity ?? s.CPORE ?? s.poro);
		const kVal = normalizeCorePerm(s.permeability ?? s.CPERM ?? s.perm);
		if (pVal === null && kVal === null) continue;
		const { idx } = findNearestLogIndex(depths, sd, maxTolM);
		if (idx < 0) continue;
		anyIndices.add(idx);
		if (pVal !== null) poroIndices.add(idx);
		if (kVal !== null) permIndices.add(idx);
	}
	return { poroIndices, permIndices, anyIndices };
}

export interface LasCoreBaseline {
	cpore: number[] | null;
	cperm: number[] | null;
	qv: number[] | null;
}

/**
 * Extract the non-`coreSamples` LAS core baseline from backend curves on load.
 *
 * Points covered by `coreSamples` are cleared from the baseline so editing or
 * deleting pure-RCA rows removes them cleanly without resurrection, while all
 * LAS-imported core points outside `coreSamples` remain preserved across SCAL
 * or RCA edits.
 */
export function extractLasCoreBaseline(
	depths: ReadonlyArray<number>,
	backendCpore: ReadonlyArray<number> | undefined,
	backendCperm: ReadonlyArray<number> | undefined,
	backendQv: ReadonlyArray<number> | undefined,
	coreSamples: ReadonlyArray<Record<string, any>>,
	maxTolM = 0.5
): LasCoreBaseline {
	const n = depths.length;
	if (n === 0) return { cpore: null, cperm: null, qv: null };

	const covered = collectCoveredCoreIndices(depths, coreSamples, maxTolM);
	const coveredQv = new Set<number>();
	for (const s of coreSamples) {
		const sd = toFiniteOrNull(s.depth ?? s.DEPTH ?? s.raw_depth);
		const qvVal = normalizeCoreQv(s.qv ?? s.QV ?? s.qv_core ?? s.QV_CORE);
		if (sd === null || qvVal === null) continue;
		const { idx } = findNearestLogIndex(depths, sd, maxTolM);
		if (idx >= 0) coveredQv.add(idx);
	}

	const buildBase = (
		src: ReadonlyArray<number> | undefined,
		skip: Set<number>,
		allowZero: boolean
	): number[] | null => {
		if (!src || src.length !== n) return null;
		const out = new Array<number>(n).fill(Number.NaN);
		let hasAny = false;
		for (let i = 0; i < n; i++) {
			if (skip.has(i)) continue;
			const v = src[i];
			if (typeof v === 'number' && Number.isFinite(v) && (allowZero ? v >= 0 : v > 0)) {
				out[i] = v;
				hasAny = true;
			}
		}
		return hasAny ? out : null;
	};

	return {
		cpore: buildBase(backendCpore, covered.poroIndices, false),
		cperm: buildBase(backendCperm, covered.permIndices, false),
		qv: buildBase(backendQv, coveredQv, true)
	};
}

export interface OverlayCoreCurvesResult {
	cpore: number[];
	cperm: number[];
	qv: number[];
	cporeAmb: number[];
	cpermAir: number[];
	hasCpore: boolean;
	hasCperm: boolean;
	hasQv: boolean;
	hasAmb: boolean;
	hasAir: boolean;
}

/**
 * Overlay discrete `coreSamples` (and optional `scalPc` fallback) onto baseline
 * log-grid `CPORE` / `CPERM` / `QV_CORE` arrays without wiping uncovered LAS points
 * or cross-column values.
 */
export function overlayCoreSamplesOntoCurves(
	depths: ReadonlyArray<number>,
	baseline: {
		cpore?: ReadonlyArray<number> | null;
		cperm?: ReadonlyArray<number> | null;
		qv?: ReadonlyArray<number> | null;
		cporeAmb?: ReadonlyArray<number> | null;
		cpermAir?: ReadonlyArray<number> | null;
	},
	coreSamples: ReadonlyArray<Record<string, any>>,
	scalPc: ReadonlyArray<Record<string, any>> = [],
	maxTolM = 0.5
): OverlayCoreCurvesResult {
	const n = depths.length;
	const cloneOrNan = (arr?: ReadonlyArray<number> | null): number[] =>
		arr && arr.length === n ? [...arr] : new Array<number>(n).fill(Number.NaN);

	const cpore = cloneOrNan(baseline.cpore);
	const cperm = cloneOrNan(baseline.cperm);
	const qv = cloneOrNan(baseline.qv);
	const cporeAmb = cloneOrNan(baseline.cporeAmb);
	const cpermAir = cloneOrNan(baseline.cpermAir);

	let hasCpore = cpore.some((v) => Number.isFinite(v) && v > 0);
	let hasCperm = cperm.some((v) => Number.isFinite(v) && v > 0);
	let hasQv = qv.some((v) => Number.isFinite(v) && v >= 0);
	let hasAmb = cporeAmb.some((v) => Number.isFinite(v) && v > 0);
	let hasAir = cpermAir.some((v) => Number.isFinite(v) && v > 0);

	const bestPoroDist = new Array<number>(n).fill(Number.POSITIVE_INFINITY);
	const bestPermDist = new Array<number>(n).fill(Number.POSITIVE_INFINITY);
	const bestQvDist = new Array<number>(n).fill(Number.POSITIVE_INFINITY);

	for (const s of coreSamples) {
		const sd = toFiniteOrNull(s.depth ?? s.DEPTH ?? s.raw_depth);
		if (sd === null) continue;
		const pVal = normalizeCorePoro(s.porosity ?? s.CPORE ?? s.poro);
		const kVal = normalizeCorePerm(s.permeability ?? s.CPERM ?? s.perm);
		const qvVal = normalizeCoreQv(s.qv ?? s.QV ?? s.qv_core ?? s.QV_CORE);
		const pAmbVal = normalizeCorePoro(s.porosity_amb ?? s.CPORE_AMB ?? s.CPORE_ORI);
		const kAirVal = normalizeCorePerm(s.perm_air ?? s.CPERM_AIR ?? s.CPERM_ORI);
		if (
			pVal === null &&
			kVal === null &&
			qvVal === null &&
			pAmbVal === null &&
			kAirVal === null
		) {
			continue;
		}
		const { idx, dist } = findNearestLogIndex(depths, sd, maxTolM);
		if (idx < 0) continue;

		if (pVal !== null && dist <= bestPoroDist[idx]) {
			bestPoroDist[idx] = dist;
			cpore[idx] = pVal;
			hasCpore = true;
		}
		if (kVal !== null && dist <= bestPermDist[idx]) {
			bestPermDist[idx] = dist;
			cperm[idx] = kVal;
			hasCperm = true;
		}
		if (qvVal !== null && dist <= bestQvDist[idx]) {
			bestQvDist[idx] = dist;
			qv[idx] = qvVal;
			hasQv = true;
		}
		if (pAmbVal !== null) {
			cporeAmb[idx] = pAmbVal;
			hasAmb = true;
		}
		if (kAirVal !== null) {
			cpermAir[idx] = kAirVal;
			hasAir = true;
		}
	}

	// Fill any SCAL Pc plug porosity/permeability not already covered by baseline or coreSamples
	for (const s of scalPc) {
		const sd = toFiniteOrNull(s.depth ?? s.DEPTH);
		if (sd === null) continue;
		const pVal = normalizeCorePoro(s.porosity ?? s.CPORE ?? s.cpore);
		const kVal = normalizeCorePerm(s.permeability ?? s.CPERM ?? s.cperm);
		if (pVal === null && kVal === null) continue;
		const { idx } = findNearestLogIndex(depths, sd, maxTolM);
		if (idx < 0) continue;
		if (pVal !== null && !Number.isFinite(cpore[idx])) {
			cpore[idx] = pVal;
			hasCpore = true;
		}
		if (kVal !== null && !Number.isFinite(cperm[idx])) {
			cperm[idx] = kVal;
			hasCperm = true;
		}
	}

	return {
		cpore,
		cperm,
		qv,
		cporeAmb,
		cpermAir,
		hasCpore,
		hasCperm,
		hasQv,
		hasAmb,
		hasAir
	};
}

export interface ExtractedLasRcaSample {
	sample_name: string;
	depth: number;
	raw_depth: number;
	shift_m: number;
	porosity: number | null;
	permeability: number | null;
	permeability_vertical?: number | null;
	grain_density: number | null;
	sw?: number | null;
	so?: number | null;
	qv?: number | null;
	facies: string | null;
	remark: string;
}

export interface LasCoreDetectionSummary {
	totalLasPlugs: number;
	uncoveredCount: number;
	enrichableCount: number;
	detectedCurves: Array<{ name: string; count: number }>;
	samples: ExtractedLasRcaSample[];
}

const LAS_PORO_KEYS = ['CPORE', 'CPOR', 'CORE_POR', 'CORE_PORO', 'CORE_POROSITY', 'POR_CORE', 'PHIC'];
const LAS_PERM_KEYS = [
	'CPERM',
	'CKHL',
	'CKHG',
	'CKAH',
	'CORE_PERM',
	'CORE_PERMEABILITY',
	'KLOGH',
	'PERM_CORE'
];
const LAS_PERMV_KEYS = ['CPERMV', 'CKV', 'KV', 'PERM_V'];
const LAS_CGD_KEYS = ['CGD', 'GDEN', 'GRAIN_DEN', 'RHOG', 'CGRAIN_DENSITY'];
const LAS_CSW_KEYS = ['CSW', 'SW_CORE', 'CSAT_WATER'];
const LAS_CSO_KEYS = ['CSO', 'SO_CORE', 'CSAT_OIL'];
const LAS_QV_KEYS = ['QV_CORE', 'CORE_QV', 'CEC_QV'];
const LAS_RAW_DEPTH_KEYS = ['DEPTH_ORIG', 'CORE_DEPTH_RAW', 'CORE_DEPTH_DRILLER'];
const WIRELINE_CONTINUOUS_KEYS = new Set([
	'GR',
	'CALI',
	'RHOB',
	'NPHI',
	'RT',
	'ILD',
	'LLD',
	'LLS',
	'DT',
	'DTC',
	'SP',
	'PEF'
]);

function medianPositiveStep(sortedDepths: number[]): number | null {
	if (sortedDepths.length < 2) return null;
	const diffs: number[] = [];
	for (let i = 1; i < sortedDepths.length; i++) {
		const d = sortedDepths[i] - sortedDepths[i - 1];
		if (Number.isFinite(d) && d > 1e-6) diffs.push(d);
	}
	if (diffs.length === 0) return null;
	diffs.sort((a, b) => a - b);
	const mid = Math.floor(diffs.length / 2);
	return diffs.length % 2 === 0 ? 0.5 * (diffs[mid - 1] + diffs[mid]) : diffs[mid];
}

/**
 * Detect and extract discrete RCA core plugs from LAS-imported curves in `wellData.curves`.
 * Mirrors `quick_pp.las_handler.extract_discrete_rca_samples_from_df` with discreteness guards
 * so continuous interpolated logs are never misclassified as core plugs.
 */
export function extractDiscreteRcaFromCurves(
	curves: Record<string, ReadonlyArray<number | null | undefined>>,
	existingCoreSamples: ReadonlyArray<Record<string, any>> = [],
	maxPlugs = 2000,
	depthTolM = 0.16
): LasCoreDetectionSummary {
	const empty: LasCoreDetectionSummary = {
		totalLasPlugs: 0,
		uncoveredCount: 0,
		enrichableCount: 0,
		detectedCurves: [],
		samples: []
	};
	const deptRaw = curves['DEPT'] ?? curves['DEPTH'];
	if (!deptRaw || deptRaw.length === 0) return empty;
	const n = deptRaw.length;

	const keyByUpper = new Map<string, string>();
	for (const k of Object.keys(curves)) {
		keyByUpper.set(k.trim().toUpperCase(), k);
	}

	const pickCurve = (aliases: string[]): { name: string; arr: ReadonlyArray<number | null | undefined> } | null => {
		for (const a of aliases) {
			const actual = keyByUpper.get(a);
			if (!actual) continue;
			const arr = curves[actual];
			if (arr && arr.length === n && arr.some((v) => typeof v === 'number' && Number.isFinite(v))) {
				return { name: actual, arr };
			}
		}
		return null;
	};

	const finiteDepths: number[] = [];
	for (let i = 0; i < n; i++) {
		const d = deptRaw[i];
		if (typeof d === 'number' && Number.isFinite(d)) finiteDepths.push(d);
	}
	const logStep = medianPositiveStep(finiteDepths);
	const hasWireline = Array.from(keyByUpper.keys()).some((k) => WIRELINE_CONTINUOUS_KEYS.has(k));

	const rawSpecs = [
		{ field: 'porosity', match: pickCurve(LAS_PORO_KEYS), kind: 'poro' as const },
		{ field: 'permeability', match: pickCurve(LAS_PERM_KEYS), kind: 'pos' as const },
		{ field: 'permeability_vertical', match: pickCurve(LAS_PERMV_KEYS), kind: 'pos' as const },
		{ field: 'grain_density', match: pickCurve(LAS_CGD_KEYS), kind: 'cgd' as const },
		{ field: 'sw', match: pickCurve(LAS_CSW_KEYS), kind: 'sat' as const },
		{ field: 'so', match: pickCurve(LAS_CSO_KEYS), kind: 'sat' as const },
		{ field: 'qv', match: pickCurve(LAS_QV_KEYS), kind: 'nonneg' as const }
	].filter((s) => s.match !== null);

	if (rawSpecs.length === 0) return empty;

	const discreteFields: Record<string, number[]> = {};
	const detectedCurves: Array<{ name: string; count: number }> = [];

	for (const spec of rawSpecs) {
		const src = spec.match!.arr;
		const clean = new Array<number>(n).fill(Number.NaN);
		const validDepths: number[] = [];
		for (let i = 0; i < n; i++) {
			const d = deptRaw[i];
			if (typeof d !== 'number' || !Number.isFinite(d)) continue;
			const v = toFiniteOrNull(src[i]);
			if (v === null) continue;
			let norm: number | null = null;
			if (spec.kind === 'poro') {
				const p = normalizeCorePoro(v);
				if (p !== null && p <= 0.65) norm = p;
			} else if (spec.kind === 'pos') {
				if (v > 0) norm = v;
			} else if (spec.kind === 'cgd') {
				if (v >= 1.5 && v <= 4.0) norm = v;
			} else if (spec.kind === 'sat') {
				const s = v > 1.0 ? v / 100.0 : v;
				if (s >= 0 && s <= 1.0) norm = s;
			} else if (spec.kind === 'nonneg') {
				if (v >= 0) norm = v;
			}
			if (norm !== null) {
				clean[i] = norm;
				validDepths.push(d);
			}
		}
		const cnt = validDepths.length;
		if (cnt === 0 || cnt > maxPlugs) continue;
		if (hasWireline && n >= 20) {
			const colStep = medianPositiveStep(validDepths);
			const isSparse = cnt < 0.5 * n;
			const isCoarser = colStep !== null && logStep !== null && logStep > 0 && colStep > 1.25 * logStep;
			if (!isSparse && !isCoarser) continue;
		}
		discreteFields[spec.field] = clean;
		detectedCurves.push({ name: spec.match!.name, count: cnt });
	}

	const fieldNames = Object.keys(discreteFields);
	if (fieldNames.length === 0) return empty;

	const plugIndices: number[] = [];
	for (let i = 0; i < n; i++) {
		const d = deptRaw[i];
		if (typeof d !== 'number' || !Number.isFinite(d)) continue;
		if (fieldNames.some((f) => Number.isFinite(discreteFields[f][i]))) {
			plugIndices.push(i);
		}
	}
	if (plugIndices.length === 0 || plugIndices.length > maxPlugs) return empty;

	// Detect ft-indexed DEPTH_ORIG vs meter DEPTH
	const rawDepthMatch = pickCurve(LAS_RAW_DEPTH_KEYS);
	let rawDepthIsFt = false;
	if (rawDepthMatch) {
		const ratios: number[] = [];
		for (const idx of plugIndices) {
			const dm = deptRaw[idx] as number;
			const rd = toFiniteOrNull(rawDepthMatch.arr[idx]);
			if (rd !== null && rd > 0 && dm > 0) ratios.push(dm / rd);
		}
		if (ratios.length > 0) {
			ratios.sort((a, b) => a - b);
			const med = ratios[Math.floor(ratios.length / 2)];
			rawDepthIsFt = med >= 0.28 && med <= 0.33;
		}
	}

	const samples: ExtractedLasRcaSample[] = [];
	for (let seq = 0; seq < plugIndices.length; seq++) {
		const idx = plugIndices[seq];
		const dM = Number((deptRaw[idx] as number).toFixed(4));
		let rawM = dM;
		if (rawDepthMatch) {
			const rd = toFiniteOrNull(rawDepthMatch.arr[idx]);
			if (rd !== null && rd > 0) {
				rawM = Number((rawDepthIsFt ? rd * 0.3048 : rd).toFixed(4));
			}
		}
		const por = discreteFields['porosity']?.[idx];
		const perm = discreteFields['permeability']?.[idx];
		const permV = discreteFields['permeability_vertical']?.[idx];
		const cgd = discreteFields['grain_density']?.[idx];
		const sw = discreteFields['sw']?.[idx];
		const so = discreteFields['so']?.[idx];
		const qv = discreteFields['qv']?.[idx];

		const row: ExtractedLasRcaSample = {
			sample_name: `LAS-${seq + 1}`,
			depth: dM,
			raw_depth: rawM,
			shift_m: Number((dM - rawM).toFixed(3)),
			porosity: Number.isFinite(por) ? Number(por.toFixed(5)) : null,
			permeability: Number.isFinite(perm) ? Number(perm.toFixed(4)) : null,
			grain_density: Number.isFinite(cgd) ? Number(cgd.toFixed(4)) : null,
			facies: null,
			remark: 'Extracted from LAS core curves'
		};
		if (Number.isFinite(permV)) row.permeability_vertical = Number(permV.toFixed(4));
		if (Number.isFinite(sw)) row.sw = Number(sw.toFixed(5));
		if (Number.isFinite(so)) row.so = Number(so.toFixed(5));
		if (Number.isFinite(qv)) row.qv = Number(qv.toFixed(5));
		samples.push(row);
	}

	let uncoveredCount = 0;
	let enrichableCount = 0;
	for (const s of samples) {
		let matchedExisting: Record<string, any> | null = null;
		let bestDist = Number.POSITIVE_INFINITY;
		for (const ex of existingCoreSamples) {
			const ed = toFiniteOrNull(ex.depth ?? ex.DEPTH);
			if (ed === null) continue;
			const dist = Math.abs(ed - s.depth);
			if (dist <= depthTolM && dist < bestDist) {
				bestDist = dist;
				matchedExisting = ex;
			}
		}
		if (!matchedExisting) {
			uncoveredCount++;
		} else {
			const needsPoro =
				s.porosity !== null && normalizeCorePoro(matchedExisting.porosity ?? matchedExisting.CPORE) === null;
			const needsPerm =
				s.permeability !== null &&
				normalizeCorePerm(matchedExisting.permeability ?? matchedExisting.CPERM) === null;
			const needsCgd =
				s.grain_density !== null && toFiniteOrNull(matchedExisting.grain_density) === null;
			if (needsPoro || needsPerm || needsCgd) enrichableCount++;
		}
	}

	return {
		totalLasPlugs: samples.length,
		uncoveredCount,
		enrichableCount,
		detectedCurves,
		samples
	};
}

/**
 * Idempotently merge LAS-extracted RCA plugs into an existing `coreSamples` array,
 * preserving existing sample names/edits and only filling missing fields on depth matches.
 */
export function mergeExtractedLasRcaSamples(
	existingCoreSamples: ReadonlyArray<Record<string, any>>,
	extracted: ReadonlyArray<ExtractedLasRcaSample>,
	depthTolM = 0.16
): { merged: Record<string, any>[]; added: number; enriched: number } {
	const merged = existingCoreSamples.map((s) => ({ ...s }));
	const usedNames = new Set(
		merged.map((s) => String(s.sample_name ?? s.Sample ?? '').trim()).filter(Boolean)
	);
	let added = 0;
	let enriched = 0;
	let nextSeq = 1;

	for (const s of extracted) {
		let bestIdx = -1;
		let bestDist = Number.POSITIVE_INFINITY;
		for (let i = 0; i < merged.length; i++) {
			const ed = toFiniteOrNull(merged[i].depth ?? merged[i].DEPTH);
			if (ed === null) continue;
			const dist = Math.abs(ed - s.depth);
			if (dist <= depthTolM && dist < bestDist) {
				bestDist = dist;
				bestIdx = i;
			}
		}

		if (bestIdx >= 0) {
			const target = merged[bestIdx];
			let changed = false;
			if (s.porosity !== null && normalizeCorePoro(target.porosity ?? target.CPORE) === null) {
				target.porosity = s.porosity;
				changed = true;
			}
			if (s.permeability !== null && normalizeCorePerm(target.permeability ?? target.CPERM) === null) {
				target.permeability = s.permeability;
				changed = true;
			}
			if (s.grain_density !== null && toFiniteOrNull(target.grain_density) === null) {
				target.grain_density = s.grain_density;
				changed = true;
			}
			if (s.permeability_vertical != null && toFiniteOrNull(target.permeability_vertical) === null) {
				target.permeability_vertical = s.permeability_vertical;
				changed = true;
			}
			if (s.sw != null && toFiniteOrNull(target.sw) === null) {
				target.sw = s.sw;
				changed = true;
			}
			if (s.so != null && toFiniteOrNull(target.so) === null) {
				target.so = s.so;
				changed = true;
			}
			if (s.qv != null && toFiniteOrNull(target.qv) === null) {
				target.qv = s.qv;
				changed = true;
			}
			if (changed) enriched++;
			continue;
		}

		let sname = s.sample_name;
		if (!sname || usedNames.has(sname)) {
			while (usedNames.has(`LAS-${nextSeq}`)) nextSeq++;
			sname = `LAS-${nextSeq++}`;
		}
		usedNames.add(sname);
		merged.push({ ...s, sample_name: sname });
		added++;
	}

	merged.sort((a, b) => Number(a.depth ?? 0) - Number(b.depth ?? 0));
	return { merged, added, enriched };
}
