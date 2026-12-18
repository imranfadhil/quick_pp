/**
 * NPHI–RHOB Hydrocarbon / Log Correction QC multi-track plot builder and summary helpers.
 *
 * Supports four diagnostic views:
 * - `crossover`: Side-by-side compatible-scale NPHI/RHOB Before vs. After tracks (showing gas
 *   crossover closure) flanked by VSH_GR + Guards, RT / SHC_INV (or dynamic ρ_hc · HI_hc), and
 *   downstream Impact (PHIT + Core CPORE, or VSH_DN vs. VSH_GR).
 * - `tracks`: Separate NPHI and RHOB raw-vs-corrected overlays with Δ-shift ribbons.
 * - `delta`: Zero-centered ΔNPHI, ΔRHOB, and ΔPHIT (or VSH_DN_hc − VSH_GR residual) tracks
 *   against water-zone null and shale non-distortion tolerances.
 * - `vectors`: 2D NPHI vs. RHOB crossplot with displacement vectors (Raw → Corrected) over the
 *   SSC / Sand–Shale triangle and fluid correction angle guide lines.
 */

import { nphiRhobAxisRanges } from './crossplots.ts';
import {
	formatTrackLogTick,
	TRACK_HEADER_MARGIN_L,
	TRACK_HEADER_MARGIN_R,
	type TrackHeaderItem,
	type TrackHeaderSpec
} from './trackHeader.ts';

export type HcQcViewMode = 'crossover' | 'tracks' | 'delta' | 'vectors';
export type HcQcImpactTrack = 'phit' | 'vsh';
export type HcQcSummaryTab = 'curves' | 'regimes';

export interface HcQcParamsInput {
	logCorrectionMode: 'none' | 'hc' | 'den';
	hcCorrectionMethod: 'crossplot' | 'invaded_zone_standard' | 'sxo_flushed_zone';
	hcFluidMode: 'constant' | 'dynamic';
	model: string;
	drySandNphi: number;
	drySandRhob: number;
	drySiltNphi: number;
	drySiltRhob: number;
	dryClayNphi: number;
	dryClayRhob: number;
	fluidNphi: number;
	fluidRhob: number;
	rhoWater: number;
	rhoHc: number;
	hiHc: number;
	hcShaleCutoff: number;
	hcMaxShc?: number;
	enableCoalFlagging: boolean;
	coalRhobMax: number;
	coalNphiMin: number;
	useEnvCorrected?: boolean;
	confidenceWeighting?: boolean;
	useImputedLogs?: boolean;
	useNormalizedLogs?: boolean;
	useRawOriLogs?: boolean;
	useApparentElecDensity?: boolean;
	hcFluidType?: 'auto' | 'gas' | 'oil';
	useFiltrateInCrossplot?: boolean;
	porosityMethod?: string;
	fluidDensityMode?: string;
	mudType?: 'WBM' | 'OBM' | 'SBM';
	mudFiltrateDensity?: number | null;
	mudFiltrateSalinity?: number | null;
}

export interface HcQcCoreSampleInput {
	depth?: number | null;
	porosity?: number | null;
	CPORE?: number | null;
	poro?: number | null;
	sample?: string | null;
	sample_id?: string | null;
}

export interface HcQcAssertion {
	id: string;
	label: string;
	status: 'pass' | 'warn' | 'fail';
	detail: string;
}

export interface HcQcCurveRow {
	CURVE: string;
	SAMPLES: number;
	FLAGGED_PCT: number;
	MEAN_DELTA_HC: number | null;
	P95_ABS_DELTA: number | null;
	MAX_ABS_DELTA: number | null;
	WATER_MAX_ABS: number | null;
	OOB_PCT: number;
	UNIT: string;
}

export interface HcQcRegimeRow {
	REGIME: string;
	SAMPLES: number;
	SHARE_PCT: number;
	MEAN_DNPHI: number | null;
	MEAN_DRHOB: number | null;
	MEAN_DPHIT: number | null;
	MEAN_SHI: number | null;
	STATUS: string;
	DETAIL: string;
}

export interface HcQcSummary {
	hasCorrected: boolean;
	activeMode: 'hc' | 'den';
	methodLabel: string;
	rawNphiSource: string;
	rawRhobSource: string;
	totalSamples: number;
	flaggedCount: number;
	shiftedCount: number;
	shcCappedCount: number;
	maxShc: number;
	flaggedPct: number;
	coalSkippedCount: number;
	badholeSkippedCount: number;
	meanEffAngleDeg: number | null;
	theoreticalAngleDeg: number | null;
	angleToSandLineDeg: number | null;
	effRhoMf: number | null;
	effHiMf: number | null;
	effRhoHc: number | null;
	effHiHc: number | null;
	meanDnphiHc: number | null;
	meanDrhobHc: number | null;
	meanDphitHc: number | null;
	meanShcInv: number | null;
	hasShcInv: boolean;
	hasDynamicFluid: boolean;
	porosityReroutedToPreHc: boolean;
	coreCount: number;
	coreRmseRaw: number | null;
	coreRmseHc: number | null;
	coreRmseActivePhit: number | null;
	coreRmseActivePhie: number | null;
	coreHcCount: number;
	coreHcRmseRaw: number | null;
	coreHcRmseHc: number | null;
	passCount: number;
	warnCount: number;
	failCount: number;
	assertions: HcQcAssertion[];
	curveRows: HcQcCurveRow[];
	regimeRows: HcQcRegimeRow[];
}

export interface BuildHcCorrQcPlotOptions {
	curves: Record<string, Array<number | null> | undefined>;
	depthsMeters: Array<number | null>;
	indices: number[];
	depthUnit: 'm' | 'ft';
	viewMode: HcQcViewMode;
	impactTrack: HcQcImpactTrack;
	showFluidProps: boolean;
	params: HcQcParamsInput;
	coreSamples?: HcQcCoreSampleInput[];
}

const M_TO_FT = 3.280839895013123;

// Limestone-compatible NPHI–RHOB crossover scale:
// NPHI [0.45 -> -0.15] (span 0.60) maps 1:1 onto RHOB [1.95 -> 2.95] (span 1.00),
// putting RHOB = 2.71 g/cc right at NPHI = -0.006 ≈ 0.00 v/v.
const XOVER_NPHI_LEFT = 0.45;
const XOVER_NPHI_RIGHT = -0.15;
const XOVER_RHOB_LEFT = 1.95;
const XOVER_RHOB_RIGHT = 2.95;
const XOVER_RHOB_TO_NPHI_SCALE =
	(XOVER_NPHI_LEFT - XOVER_NPHI_RIGHT) / (XOVER_RHOB_RIGHT - XOVER_RHOB_LEFT); // 0.60

function isFiniteNum(v: unknown): v is number {
	return typeof v === 'number' && Number.isFinite(v);
}

function firstCurve(
	curves: Record<string, Array<number | null> | undefined>,
	names: readonly string[]
): { name: string; values: Array<number | null> } | null {
	for (const name of names) {
		const arr = curves[name];
		if (arr && arr.some(isFiniteNum)) {
			return { name, values: arr };
		}
	}
	return null;
}

function firstCurveInIndices(
	curves: Record<string, Array<number | null> | undefined>,
	names: readonly string[],
	indices: number[]
): { name: string; values: Array<number | null> } | null {
	for (const name of names) {
		const arr = curves[name];
		if (!arr) continue;
		for (const idx of indices) {
			if (isFiniteNum(arr[idx])) {
				return { name, values: arr };
			}
		}
	}
	return null;
}

/** Map RHOB (g/cc) onto the compatible NPHI display axis [0.45 -> -0.15]. */
export function rhobToXoverNphi(rhob: number): number {
	return XOVER_NPHI_LEFT - (rhob - XOVER_RHOB_LEFT) * XOVER_RHOB_TO_NPHI_SCALE;
}

/**
 * Barycentric (porosity, bulk clay) coordinates on the (Sand A, Clay C, Fluid D) triangle.
 * Mirrors `quick_pp.utils.nd_triangle_coords` so client-side PHIT and VSH_DN match the backend.
 */
export function ndTriangleCoords(
	nphi: number,
	rhob: number,
	sand: [number, number],
	clay: [number, number],
	fluid: [number, number]
): { phi: number; vcl: number } | null {
	const [ax, ay] = sand;
	const [cx, cy] = clay;
	const [dx, dy] = fluid;
	const dax = dx - ax;
	const day = dy - ay;
	const cax = cx - ax;
	const cay = cy - ay;
	const det = dax * cay - day * cax;
	if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
	const px = nphi - ax;
	const py = rhob - ay;
	const phi = (px * cay - py * cax) / det;
	const vcl = (dax * py - day * px) / det;
	if (!Number.isFinite(phi) || !Number.isFinite(vcl)) return null;
	return { phi, vcl };
}

/**
 * Resolve the effective 100% shale endpoint on the Sand–Clay rock line for SSC models
 * (intersection of Sand–Clay with Fluid–Silt), mirroring `quick_pp.qaqc.neu_den_xplot_hc_correction`.
 */
export function resolveEffectiveShaleVertex(
	sand: [number, number],
	silt: [number, number] | null | undefined,
	clay: [number, number],
	fluid: [number, number],
	model: string
): [number, number] {
	if (
		String(model || '').trim().toLowerCase() !== 'ssc' ||
		!silt ||
		!isFiniteNum(silt[0]) ||
		!isFiniteNum(silt[1])
	) {
		return clay;
	}
	const x1 = sand[0], y1 = sand[1];
	const x2 = clay[0], y2 = clay[1];
	const x3 = fluid[0], y3 = fluid[1];
	const x4 = silt[0], y4 = silt[1];
	const denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
	if (!Number.isFinite(denom) || Math.abs(denom) < 1e-12) return clay;
	const det1 = x1 * y2 - y1 * x2;
	const det2 = x3 * y4 - y3 * x4;
	const ix = (det1 * (x3 - x4) - (x1 - x2) * det2) / denom;
	const iy = (det1 * (y3 - y4) - (y1 - y2) * det2) / denom;
	if (!Number.isFinite(ix) || !Number.isFinite(iy)) return clay;
	if (Math.hypot(ix - x1, iy - y1) < 1e-9) return clay;
	return [ix, iy];
}

/** Theoretical NPHI–RHOB correction angle (degrees from horizontal +NPHI toward +RHOB). */
export function computeTheoreticalHcAngleDeg(
	rhoWater: number,
	rhoHc: number,
	hiHc: number,
	hiWater: number = 1.0
): number | null {
	if (!isFiniteNum(rhoWater) || !isFiniteNum(rhoHc) || !isFiniteNum(hiHc) || !isFiniteNum(hiWater))
		return null;
	const dRho = rhoWater - rhoHc;
	const dHi = hiWater - hiHc;
	if (Math.abs(dRho) < 1e-9 && Math.abs(dHi) < 1e-9) return null;
	return (Math.atan2(dRho, dHi) * 180) / Math.PI;
}

/**
 * Build a coal + coal-shoulder exclusion mask over `indices` matching
 * `quick_pp.borehole_corrections.build_qc_weighting_exclude_mask`.
 */
function buildQcWeightingExcludeMask(
	curves: Record<string, Array<number | null> | undefined>,
	indices: number[],
	params: Pick<HcQcParamsInput, 'coalRhobMax' | 'coalNphiMin'>
): boolean[] {
	const m = indices.length;
	const excl = new Array<boolean>(m).fill(false);
	if (m === 0) return excl;

	const flagCols = ['COAL_FLAG', 'COAL_FLAG_BASE', 'VCOAL']
		.map((c) => curves[c])
		.filter((a): a is Array<number | null> => Boolean(a));
	let hasExplicitFlag = false;
	for (let k = 0; k < m; k++) {
		const idx = indices[k];
		for (const arr of flagCols) {
			const v = arr[idx];
			if (isFiniteNum(v)) {
				hasExplicitFlag = true;
				if (v >= 0.5) {
					excl[k] = true;
					break;
				}
			}
		}
	}

	const rhobArr = curves['RHOB'];
	const nphiArr = curves['NPHI'];
	if (!hasExplicitFlag && rhobArr && nphiArr) {
		const coalRhobMax = isFiniteNum(params.coalRhobMax) ? params.coalRhobMax : 2.0;
		const coalNphiMin = isFiniteNum(params.coalNphiMin) ? params.coalNphiMin : 0.3;
		const grArr = curves['CGR'] ?? curves['GR'] ?? curves['SGR'];
		const rtArr = curves['RT'] ?? curves['ILD'] ?? curves['LLD'] ?? curves['RESD'] ?? curves['RDEP'];
		const drhoArr = curves['DRHO'] ?? curves['HDRA'] ?? curves['DCOR'];
		const dcaliArr = curves['DCALI'];
		const caliArr = curves['CALI'];
		const bsArr = curves['BS'];
		const dtcArr = curves['DTC'] ?? curves['DT'];
		const rawCoal = new Array<boolean>(m).fill(false);
		let anyRawCoal = false;
		for (let k = 0; k < m; k++) {
			const idx = indices[k];
			const r = rhobArr[idx];
			const n = nphiArr[idx];
			if (!isFiniteNum(r) || !isFiniteNum(n) || r >= coalRhobMax || n <= coalNphiMin) continue;

			const gr = grArr ? grArr[idx] : null;
			const rt = rtArr ? rtArr[idx] : null;
			const drho = drhoArr ? drhoArr[idx] : null;
			const dtc = dtcArr ? dtcArr[idx] : null;
			let dcali: number | null = dcaliArr ? (dcaliArr[idx] ?? null) : null;
			if (!isFiniteNum(dcali) && caliArr && bsArr) {
				const c = caliArr[idx];
				const b = bsArr[idx];
				if (isFiniteNum(c) && isFiniteNum(b)) {
					dcali = b > 30 ? (c - b) / 25.4 : c - b;
				}
			}
			const isWashout =
				(isFiniteNum(dcali) && dcali >= 1.5) || (isFiniteNum(drho) && Math.abs(drho) >= 0.15);
			const ultraCoal = r < 1.65 && n > Math.max(coalNphiMin + 0.08, 0.4);
			const grFail = isFiniteNum(gr) && gr > 85.0;
			const rtHas = isFiniteNum(rt) && rt > 0;
			const rtPass = rtHas && rt >= 5.0;
			const rtStrong = rtHas && rt >= 15.0;
			const dtcConfirm = isFiniteNum(dtc) && dtc >= 105.0;

			if (isWashout) {
				// Reject washout unless jointly proved by low GR + high RT + coal-slow DTC + ultra-low RHOB
				if (!(ultraCoal && !grFail && isFiniteNum(gr) && rtPass && dtcConfirm)) continue;
			} else {
				if (grFail && !(ultraCoal && (rtStrong || !rtHas))) continue;
				if (rtHas && !rtPass && !(!grFail && (dtcConfirm || (ultraCoal && rt >= 2.0)))) continue;
			}

			rawCoal[k] = true;
			excl[k] = true;
			anyRawCoal = true;
		}
		if (anyRawCoal) {
			const shoulderPts = 2;
			const rhobShoulder = coalRhobMax + 0.25;
			const nphiShoulder = coalNphiMin - 0.03;
			for (let k = 0; k < m; k++) {
				if (!rawCoal[k]) continue;
				const lo = Math.max(0, k - shoulderPts);
				const hi = Math.min(m - 1, k + shoulderPts);
				for (let j = lo; j <= hi; j++) {
					if (excl[j]) continue;
					const idx = indices[j];
					const r = rhobArr[idx];
					const n = nphiArr[idx];
					if (isFiniteNum(r) && isFiniteNum(n) && r < rhobShoulder && n > nphiShoulder) {
						excl[j] = true;
					}
				}
			}
		}
	}

	return excl;
}

/**
 * Resolve lithology guide curve (GR_NORM > GR_ENV_CORR > GR_IMP > GR/CGR/SGR)
 * matching `_apply_qc_weighted_inputs`.
 */
function resolveGrGuideCurve(
	curves: Record<string, Array<number | null> | undefined>,
	useEnv: boolean,
	useNorm = false,
	useImp = false
): Array<number | null> | null {
	const grRaw = curves['GR'];
	const grImp = useImp ? curves['GR_IMP'] : undefined;
	const grEnv = useEnv ? curves['GR_ENV_CORR'] : undefined;
	const grNorm = useNorm ? curves['GR_NORM'] : undefined;
	if (
		(grImp && grImp.some(isFiniteNum)) ||
		(grEnv && grEnv.some(isFiniteNum)) ||
		(grNorm && grNorm.some(isFiniteNum))
	) {
		const len = Math.max(
			grRaw?.length ?? 0,
			grImp?.length ?? 0,
			grEnv?.length ?? 0,
			grNorm?.length ?? 0
		);
		const merged = new Array<number | null>(len).fill(null);
		for (let i = 0; i < len; i++) {
			let v: number | null = grRaw && isFiniteNum(grRaw[i]) ? grRaw[i]! : null;
			if (v === null && grImp && isFiniteNum(grImp[i])) v = grImp[i]!;
			if (grEnv && isFiniteNum(grEnv[i])) v = grEnv[i]!;
			if (grNorm && isFiniteNum(grNorm[i])) v = grNorm[i]!;
			merged[i] = v;
		}
		return merged;
	}
	for (const col of ['GR', 'CGR', 'SGR']) {
		const arr = curves[col];
		if (arr && arr.some(isFiniteNum)) return arr;
	}
	return null;
}

/**
 * Mirror `quick_pp.borehole_corrections.confidence_weighted_curve` over the visible indices
 * so client-side deltas, Litho crossplots, and water-zone null checks match `_apply_qc_weighted_inputs`.
 */
function confidenceWeightedOverIndices(
	baseValues: Array<number | null>,
	confCurve: Array<number | null>,
	indices: number[],
	goodConf: number = 0.8,
	minConf: number = 0.2,
	window: number = 41,
	excludeMask: boolean[] | null = null,
	guideCurve: Array<number | null> | null = null
): Array<number | null> {
	const out = [...baseValues];
	const m = indices.length;
	if (m === 0) return out;

	const vals: Array<number | null> = new Array(m);
	const confs: number[] = new Array(m);
	const excl: boolean[] = excludeMask && excludeMask.length === m ? excludeMask : new Array(m).fill(false);
	const isDonor: boolean[] = new Array(m);

	for (let k = 0; k < m; k++) {
		const idx = indices[k];
		const v = baseValues[idx];
		const cRaw = confCurve[idx];
		const c = isFiniteNum(cRaw) ? Math.max(0, Math.min(1, cRaw)) : 1.0;
		vals[k] = isFiniteNum(v) ? v : null;
		confs[k] = c;
		isDonor[k] = vals[k] !== null && c >= goodConf && !excl[k];
	}

	const half = Math.max(Math.floor(window / 2), 1);
	const trend: Array<number | null> = new Array(m).fill(null);

	if (guideCurve) {
		const gs: Array<number | null> = new Array(m);
		const finiteGuide: number[] = [];
		for (let k = 0; k < m; k++) {
			const g = guideCurve[indices[k]];
			if (isFiniteNum(g)) {
				gs[k] = g;
				if (!excl[k]) finiteGuide.push(g);
			} else {
				gs[k] = null;
			}
		}
		let tol = 20.0;
		if (finiteGuide.length >= 3) {
			const p10 = percentile(finiteGuide, 0.1);
			const p90 = percentile(finiteGuide, 0.9);
			if (p10 !== null && p90 !== null) {
				tol = Math.min(25.0, Math.max(12.0, 0.25 * (p90 - p10)));
			}
		}

		for (let k = 0; k < m; k++) {
			if (vals[k] === null || confs[k] >= goodConf || excl[k]) continue;
			const lo = Math.max(0, k - half);
			const hi = Math.min(m - 1, k + half);
			const gk = gs[k];
			const buf: number[] = [];
			for (let j = lo; j <= hi; j++) {
				if (!isDonor[j]) continue;
				if (gk !== null) {
					const gj = gs[j];
					if (gj === null || Math.abs(gj - gk) > tol) continue;
				}
				buf.push(vals[j]!);
			}
			if (buf.length >= 3) {
				buf.sort((a, b) => a - b);
				const mid = Math.floor(buf.length / 2);
				trend[k] = buf.length % 2 === 1 ? buf[mid] : 0.5 * (buf[mid - 1] + buf[mid]);
			}
		}
	} else {
		// Centered rolling median over non-excluded good-confidence donors
		for (let k = 0; k < m; k++) {
			const lo = Math.max(0, k - half);
			const hi = Math.min(m - 1, k + half);
			const buf: number[] = [];
			for (let j = lo; j <= hi; j++) {
				if (isDonor[j]) buf.push(vals[j]!);
			}
			if (buf.length >= 3) {
				buf.sort((a, b) => a - b);
				const mid = Math.floor(buf.length / 2);
				trend[k] = buf.length % 2 === 1 ? buf[mid] : 0.5 * (buf[mid - 1] + buf[mid]);
			}
		}

		// Bounded interior-only interpolation (never extrapolate past edges or bridge wide beds)
		const gapLimit = Math.min(Math.max(Math.floor(window / 4), 2), 6);
		const finitePos: number[] = [];
		for (let k = 0; k < m; k++) {
			if (trend[k] !== null) finitePos.push(k);
		}
		for (let p = 0; p < finitePos.length - 1; p++) {
			const a = finitePos[p];
			const b = finitePos[p + 1];
			const gap = b - a - 1;
			if (gap <= 0 || gap > gapLimit) continue;
			const va = trend[a]!;
			const vb = trend[b]!;
			for (let k = a + 1; k < b; k++) {
				const frac = (k - a) / (b - a);
				trend[k] = va + frac * (vb - va);
			}
		}
	}

	const span = Math.max(goodConf - minConf, 1e-6);
	for (let k = 0; k < m; k++) {
		const idx = indices[k];
		const v = vals[k];
		const tr = trend[k];
		if (v === null) {
			out[idx] = null;
			continue;
		}
		if (tr === null || excl[k]) {
			out[idx] = v;
			continue;
		}
		const w = Math.max(0, Math.min(1, (confs[k] - minConf) / span));
		out[idx] = w * v + (1 - w) * tr;
	}
	return out;
}

export function resolveBaselineCurve(
	curves: Record<string, Array<number | null> | undefined>,
	base: 'NPHI' | 'RHOB',
	indices: number[],
	params: Pick<
		HcQcParamsInput,
		| 'useRawOriLogs'
		| 'useImputedLogs'
		| 'useNormalizedLogs'
		| 'useEnvCorrected'
		| 'confidenceWeighting'
		| 'coalRhobMax'
		| 'coalNphiMin'
	>
): { name: string; values: Array<number | null> } | null {
	const rawArr = curves[base];
	const oriArr = curves[`${base}_ORI`];
	const impArr = curves[`${base}_IMP`];
	const impFlagArr = curves[`${base}_IMP_FLAG`];
	const normArr = curves[`${base}_NORM`];
	const envArr = curves[`${base}_ENV_CORR`];
	const confArr = curves[`${base}_QC_CONF`];

	const useOri = Boolean(params.useRawOriLogs && oriArr && oriArr.some(isFiniteNum));
	const useImp = Boolean(params.useImputedLogs && impArr && impArr.some(isFiniteNum));

	if (useOri && !useImp) {
		return { name: `${base}_ORI`, values: oriArr! };
	}

	const baseArr = useOri ? oriArr! : rawArr && rawArr.some(isFiniteNum) ? rawArr : null;
	if (
		!baseArr &&
		!useImp &&
		!(envArr && envArr.some(isFiniteNum)) &&
		!(normArr && normArr.some(isFiniteNum))
	)
		return null;

	const len = Math.max(
		baseArr?.length ?? 0,
		impArr?.length ?? 0,
		normArr?.length ?? 0,
		envArr?.length ?? 0,
		confArr?.length ?? 0
	);
	const merged: Array<number | null> = new Array(len).fill(null);
	let sourceName: string = useOri ? `${base}_ORI` : base;

	const useNorm = Boolean(!useOri && params.useNormalizedLogs && normArr && normArr.some(isFiniteNum));
	const useEnv = Boolean(!useOri && params.useEnvCorrected && envArr && envArr.some(isFiniteNum));
	const useConf = Boolean(!useOri && params.confidenceWeighting && confArr && confArr.some(isFiniteNum));

	if (useImp) sourceName = `${base}_IMP`;
	if (useEnv) sourceName = `${base}_ENV_CORR`;
	if (useNorm) sourceName = `${base}_NORM`;

	for (let i = 0; i < len; i++) {
		let v: number | null = baseArr && isFiniteNum(baseArr[i]) ? baseArr[i]! : null;
		if (useImp && impArr && isFiniteNum(impArr[i])) {
			const isFlagged = Boolean(impFlagArr && isFiniteNum(impFlagArr[i]) && impFlagArr[i]! >= 0.5);
			if (v === null || (!useOri && isFlagged)) {
				v = impArr[i]!;
			}
		}
		if (useEnv && envArr && isFiniteNum(envArr[i])) v = envArr[i]!;
		if (useNorm && normArr && isFiniteNum(normArr[i])) v = normArr[i]!;
		merged[i] = v;
	}

	if (useConf && confArr) {
		const excludeMask = buildQcWeightingExcludeMask(curves, indices, params);
		const guideCurve = resolveGrGuideCurve(curves, useEnv, useNorm, useImp);
		return {
			name: `${sourceName} (conf-wt)`,
			values: confidenceWeightedOverIndices(
				merged,
				confArr,
				indices,
				0.8,
				0.2,
				41,
				excludeMask,
				guideCurve
			)
		};
	}

	return { name: sourceName, values: merged };
}

function medianInIndices(
	arr: Array<number | null> | undefined,
	indices: number[]
): number | null {
	if (!arr) return null;
	const vals: number[] = [];
	for (const idx of indices) {
		const v = arr[idx];
		if (isFiniteNum(v)) vals.push(v);
	}
	return percentile(vals, 0.5);
}

/**
 * Resolve active effective fluid endpoints `(rhoMf, hiMf, rhoHcEff, hiHc)` and theoretical
 * correction angle matching the backend HC correction method and Constant vs. Dynamic (P-T) mode.
 *
 * Uses consistent Ellis & Singer (2007) / Schlumberger (1989) apparent electron densities for
 * BOTH filtrate/water and hydrocarbon whenever apparent density is active (no 0.0 gas floor).
 */
function resolveEffectiveFluidEndpoints(
	curves: Record<string, Array<number | null> | undefined>,
	indices: number[],
	params: HcQcParamsInput
): {
	rhoMf: number | null;
	hiMf: number | null;
	rhoHcEff: number | null;
	hiHc: number | null;
	angleDeg: number | null;
} {
	const isDynamic = params.hcFluidMode === 'dynamic';
	const isInvadedOrSxo =
		params.hcCorrectionMethod === 'sxo_flushed_zone' ||
		params.hcCorrectionMethod === 'invaded_zone_standard';
	const useApp = isInvadedOrSxo || Boolean(params.useApparentElecDensity && isDynamic);
	const mudType = (params.mudType ?? 'WBM').toUpperCase();
	const isObm = mudType === 'OBM' || mudType === 'SBM';
	const salFrac = isObm
		? 0
		: Math.max(
				0,
				Math.min(0.35, (isFiniteNum(params.mudFiltrateSalinity) ? params.mudFiltrateSalinity : 0) / 1_000_000)
			);

	const toBrineApp = (rhoW: number, sal: number) => (1.188 - 0.163 * sal) * rhoW - 0.1883;
	const toHcApp = (rhoH: number, ft?: 'auto' | 'gas' | 'oil') => {
		const isGas = ft === 'gas' ? true : ft === 'oil' ? false : rhoH <= 0.25;
		const wh = isGas ? 0.25 : 0.14;
		return 1.0704 * (1.0 + wh) * rhoH - 0.1883;
	};

	// 1. Water / mud filtrate density & HI (prefer backend-emitted dynamic curves when present)
	let rhoMf = params.rhoWater;
	let hiMf = 1.0;
	let mfAlreadyApparent = false;

	if (isDynamic) {
		const dynRhoMfApp = medianInIndices(curves['RHO_MF_APP'], indices);
		const dynRhoMf = medianInIndices(curves['RHO_MF'], indices);
		const dynHiMf = medianInIndices(curves['HI_MF'], indices);
		const dynRhoWApp = medianInIndices(curves['RHO_W_APP'], indices);
		const dynRhoW = medianInIndices(curves['RHO_W'], indices);
		const dynHiW = medianInIndices(curves['HI_W'], indices);
		const preferFiltrate = isInvadedOrSxo || params.useFiltrateInCrossplot !== false;

		if (preferFiltrate && (dynRhoMfApp !== null || dynRhoMf !== null)) {
			if (useApp && dynRhoMfApp !== null) {
				rhoMf = dynRhoMfApp;
				mfAlreadyApparent = true;
			} else if (dynRhoMf !== null) {
				rhoMf = dynRhoMf;
			}
			if (dynHiMf !== null) hiMf = dynHiMf;
		} else if (!isInvadedOrSxo) {
			if (useApp && dynRhoWApp !== null) {
				rhoMf = dynRhoWApp;
				mfAlreadyApparent = true;
			} else if (dynRhoW !== null) {
				rhoMf = dynRhoW;
			}
			if (dynHiW !== null) hiMf = dynHiW;
		}
	}

	if (isInvadedOrSxo && !mfAlreadyApparent && (!isDynamic || medianInIndices(curves['RHO_MF'], indices) === null)) {
		if (isObm) {
			rhoMf = isFiniteNum(params.mudFiltrateDensity) ? params.mudFiltrateDensity : 0.82;
			hiMf = 1.0;
		} else {
			const rawRhoMf = isFiniteNum(params.mudFiltrateDensity)
				? params.mudFiltrateDensity
				: params.rhoWater;
			rhoMf =
				salFrac > 0.01 && rawRhoMf <= 1.005
					? Math.max(rawRhoMf, 1.0 + 0.73 * salFrac)
					: rawRhoMf;
			hiMf = rhoMf * (1.0 - salFrac);
		}
	}

	const rhoMfEff =
		useApp && !mfAlreadyApparent
			? isObm
				? toHcApp(rhoMf, 'oil')
				: toBrineApp(rhoMf, salFrac)
			: rhoMf;

	// 2. Hydrocarbon density (apparent if applicable) & HI
	let rhoHc = params.rhoHc;
	let hiHc = params.hiHc;
	let hcAlreadyApparent = false;

	if (isDynamic) {
		const dynRhoApp = medianInIndices(curves['RHO_H_APP'], indices);
		const dynRho = medianInIndices(curves['RHO_H'], indices);
		const dynHi = medianInIndices(curves['HI_H'], indices);
		if (useApp && dynRhoApp !== null) {
			rhoHc = dynRhoApp;
			hcAlreadyApparent = true;
		} else if (dynRho !== null) {
			rhoHc = dynRho;
		}
		if (dynHi !== null) hiHc = dynHi;
	}

	const rhoHcEff =
		useApp && !hcAlreadyApparent ? toHcApp(rhoHc, params.hcFluidType) : rhoHc;

	const angleDeg = computeTheoreticalHcAngleDeg(rhoMfEff, rhoHcEff, hiHc, hiMf);
	return { rhoMf: rhoMfEff, hiMf, rhoHcEff, hiHc, angleDeg };
}

interface CapDensityArrays {
	rhoFlArr: Array<number | null> | null;
	rhoHcArr: Array<number | null> | null;
	fallbackRhoFl: number;
	fallbackRhoHc: number;
}

function resolveCrossplotCapDensityArrays(
	curves: Record<string, Array<number | null> | undefined>,
	params: HcQcParamsInput,
	effFluid: { rhoMf: number | null; rhoHcEff: number | null }
): CapDensityArrays {
	if (params.hcFluidMode !== 'dynamic') {
		return {
			rhoFlArr: null,
			rhoHcArr: null,
			fallbackRhoFl: params.rhoWater,
			fallbackRhoHc: params.rhoHc
		};
	}
	const useApp = Boolean(params.useApparentElecDensity);
	const preferFiltrate = params.useFiltrateInCrossplot !== false;
	const mfArr = preferFiltrate
		? (useApp ? curves['RHO_MF_APP'] ?? curves['RHO_MF'] : curves['RHO_MF']) ?? null
		: null;
	const wArr = (useApp ? curves['RHO_W_APP'] ?? curves['RHO_W'] : curves['RHO_W']) ?? null;
	const hArr = (useApp ? curves['RHO_H_APP'] ?? curves['RHO_H'] : curves['RHO_H']) ?? null;
	return {
		rhoFlArr: mfArr ?? wArr,
		rhoHcArr: hArr,
		fallbackRhoFl: effFluid.rhoMf ?? params.rhoWater,
		fallbackRhoHc: effFluid.rhoHcEff ?? params.rhoHc
	};
}

/**
 * Detect whether an HC-flagged sample hit the physical flushed-zone saturation cap (`S_hi <= maxShc`),
 * mirroring `quick_pp.qaqc.neu_den_xplot_hc_correction` and `workspace_hc_correction`.
 */
function checkHcSampleSaturationCap(opts: {
	activeMode: 'hc' | 'den';
	method: HcQcParamsInput['hcCorrectionMethod'];
	maxShc: number;
	rawNphi: number;
	rawRhob: number;
	corrNphi: number;
	corrRhob: number;
	vshGr: number | null | undefined;
	shcInv: number | null | undefined;
	drySandRhob: number;
	dryClayRhob: number;
	capDens: CapDensityArrays;
	idx: number;
}): { capped: boolean; maxDrhob: number | null } {
	if (opts.activeMode !== 'hc') return { capped: false, maxDrhob: null };
	const dn = opts.corrNphi - opts.rawNphi;
	const dr = opts.corrRhob - opts.rawRhob;
	const shifted = Math.abs(dn) > 1e-4 || Math.abs(dr) > 1e-4;
	if (!shifted) return { capped: false, maxDrhob: null };

	if (opts.method === 'invaded_zone_standard') {
		const capped = isFiniteNum(opts.shcInv) && opts.shcInv >= opts.maxShc - 1e-3;
		return { capped, maxDrhob: null };
	}
	if (opts.method !== 'crossplot') return { capped: false, maxDrhob: null };

	const rFlSample = opts.capDens.rhoFlArr?.[opts.idx];
	const rHcSample = opts.capDens.rhoHcArr?.[opts.idx];
	const rFl = isFiniteNum(rFlSample) ? rFlSample : opts.capDens.fallbackRhoFl;
	const rHc = isFiniteNum(rHcSample) ? rHcSample : opts.capDens.fallbackRhoHc;
	if (!isFiniteNum(rFl) || !isFiniteNum(rHc)) return { capped: false, maxDrhob: null };

	const vsh = isFiniteNum(opts.vshGr) ? Math.min(1, Math.max(0, opts.vshGr)) : 0;
	const rhoMa = (1 - vsh) * opts.drySandRhob + vsh * opts.dryClayRhob;
	const rhoFlMin = (1 - opts.maxShc) * rFl + opts.maxShc * rHc;
	const phiEst = Math.min(0.6, Math.max(0, (rhoMa - opts.rawRhob) / Math.max(rhoMa - rhoFlMin, 0.1)));
	const maxDrhob = phiEst * opts.maxShc * Math.max(rFl - rHc, 0);
	const capped = maxDrhob > 1e-4 && dr >= maxDrhob - 2.5e-4;
	return { capped, maxDrhob };
}

function resolveVshGrCurve(
	curves: Record<string, Array<number | null> | undefined>
): Array<number | null> | null {
	return firstCurve(curves, ['VSH_GR', 'VSHALE_GR'])?.values ?? null;
}

function resolveFlagCurve(
	curves: Record<string, Array<number | null> | undefined>,
	mode: 'hc' | 'den'
): Array<number | null> | null {
	if (mode === 'den') {
		return firstCurve(curves, ['DEN_CORR_FLAG', 'HC_FLAG'])?.values ?? null;
	}
	return firstCurve(curves, ['HC_FLAG', 'DEN_CORR_FLAG'])?.values ?? null;
}

function percentile(values: number[], q: number): number | null {
	if (values.length === 0) return null;
	const sorted = [...values].sort((a, b) => a - b);
	const pos = Math.min(sorted.length - 1, Math.max(0, (sorted.length - 1) * q));
	const lo = Math.floor(pos);
	const hi = Math.ceil(pos);
	const frac = pos - lo;
	return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function meanOf(values: number[]): number | null {
	if (values.length === 0) return null;
	let s = 0;
	for (const v of values) s += v;
	return s / values.length;
}

function roundTo(v: number | null, digits: number): number | null {
	if (v === null || !Number.isFinite(v)) return null;
	return Number(v.toFixed(digits));
}

function methodDisplayLabel(params: HcQcParamsInput, activeMode: 'hc' | 'den'): string {
	if (activeMode === 'den') return 'Density Corr';
	switch (params.hcCorrectionMethod) {
		case 'invaded_zone_standard':
			return 'Invaded Zone (S_hi)';
		case 'sxo_flushed_zone':
			return 'Flushed Zone (S_xo)';
		default:
			return params.hcFluidMode === 'dynamic' ? 'Crossplot (Dynamic P-T)' : 'Crossplot';
	}
}

function resolveDiscreteCorePorosity(
	depthsMeters: Array<number | null>,
	indices: number[],
	curves: Record<string, Array<number | null> | undefined>,
	coreSamples?: HcQcCoreSampleInput[]
): Array<{ idx: number; depthM: number; cpore: number; label: string }> {
	const results: Array<{ idx: number; depthM: number; cpore: number; label: string }> = [];
	if (indices.length === 0) return results;

	const minD = indices.reduce((acc, i) => {
		const d = depthsMeters[i];
		return isFiniteNum(d) && d < acc ? d : acc;
	}, Number.POSITIVE_INFINITY);
	const maxD = indices.reduce((acc, i) => {
		const d = depthsMeters[i];
		return isFiniteNum(d) && d > acc ? d : acc;
	}, Number.NEGATIVE_INFINITY);
	if (!Number.isFinite(minD) || !Number.isFinite(maxD)) return results;

	// Build depth lookup for nearest visible index matching
	const validEntries: Array<{ idx: number; d: number }> = [];
	for (const idx of indices) {
		const d = depthsMeters[idx];
		if (isFiniteNum(d)) validEntries.push({ idx, d });
	}
	if (validEntries.length === 0) return results;

	const coveredIdx = new Set<number>();
	if (coreSamples && coreSamples.length > 0) {
		for (const s of coreSamples) {
			const d = Number(s.depth);
			const pRaw = Number(s.porosity ?? s.CPORE ?? s.poro);
			if (!Number.isFinite(d) || !Number.isFinite(pRaw) || pRaw < 0) continue;
			if (d < minD - 0.5 || d > maxD + 0.5) continue;
			const cpore = pRaw > 1.0 ? pRaw / 100.0 : pRaw;
			if (cpore > 0.65) continue;
			// Nearest sample index within 0.5 m
			let bestIdx = validEntries[0].idx;
			let bestDist = Math.abs(validEntries[0].d - d);
			for (let k = 1; k < validEntries.length; k++) {
				const dist = Math.abs(validEntries[k].d - d);
				if (dist < bestDist) {
					bestDist = dist;
					bestIdx = validEntries[k].idx;
				}
			}
			if (bestDist <= 0.6) {
				coveredIdx.add(bestIdx);
				results.push({
					idx: bestIdx,
					depthM: d,
					cpore,
					label: String(s.sample ?? s.sample_id ?? '')
				});
			}
		}
	}

	const cpCurve = firstCurve(curves, ['CPORE', 'CORE_PORO'])?.values;
	if (cpCurve) {
		for (const idx of indices) {
			if (coveredIdx.has(idx)) continue;
			const v = cpCurve[idx];
			const d = depthsMeters[idx];
			if (isFiniteNum(v) && isFiniteNum(d) && v >= 0) {
				const cpore = v > 1.0 ? v / 100.0 : v;
				if (cpore <= 0.65) {
					results.push({ idx, depthM: d, cpore, label: '' });
				}
			}
		}
	}
	return results;
}

export interface HcQcHoleSectionLike {
	bottom?: number | null;
	mud_type?: string | null;
	filtrate_density?: number | null;
	mud_salinity?: number | null;
}

/**
 * Resolve mud type, filtrate density, and filtrate salinity using the same precedence as
 * `InspectorLithoPoro.svelte` (`holeSections -> well header -> envCorrParams`).
 */
export function resolveHcQcFiltrate(
	holeSections: readonly HcQcHoleSectionLike[] | null | undefined,
	header: Record<string, any> | null | undefined,
	envParams: { mudType?: string; salinityPpm?: number } | null | undefined,
	rhoWater: number
): {
	mudType: 'WBM' | 'OBM' | 'SBM';
	mudFiltrateDensity: number | null;
	mudFiltrateSalinity: number | null;
} {
	const deepestHs =
		holeSections && holeSections.length > 0
			? [...holeSections].sort((a, b) => Number(b.bottom ?? 0) - Number(a.bottom ?? 0))[0]
			: null;
	const rawMud = String(
		deepestHs?.mud_type ?? header?.mud_type ?? envParams?.mudType ?? 'WBM'
	).toUpperCase();
	const mudType: 'WBM' | 'OBM' | 'SBM' =
		rawMud === 'OBM' || rawMud === 'SBM' ? rawMud : 'WBM';
	const rawSal =
		deepestHs?.mud_salinity ??
		header?.mud_filtrate_salinity ??
		(mudType === 'WBM' ? envParams?.salinityPpm : 0);
	const salNum =
		rawSal != null && Number.isFinite(Number(rawSal)) ? Math.max(0, Number(rawSal)) : 0;
	const explicitDen = deepestHs?.filtrate_density ?? header?.mud_filtrate_density;
	const den =
		explicitDen != null && Number.isFinite(Number(explicitDen))
			? Number(explicitDen)
			: mudType !== 'WBM'
				? 0.82
				: Math.max(rhoWater, 1.0 + 0.73 * (salNum / 1_000_000));
	return {
		mudType,
		mudFiltrateDensity: Number.isFinite(den) ? Number(den.toFixed(4)) : null,
		mudFiltrateSalinity: rawSal != null && Number.isFinite(Number(rawSal)) ? Number(rawSal) : null
	};
}

/**
 * Compute live HC / Log Correction QC metrics, physical assertions, curve summary rows,
 * and petrophysical regime summary rows over the visible depth/zone indices.
 */
export function computeHcCorrQcSummary(
	curves: Record<string, Array<number | null> | undefined>,
	depthsMeters: Array<number | null>,
	indices: number[],
	params: HcQcParamsInput,
	coreSamples?: HcQcCoreSampleInput[]
): HcQcSummary {
	const rawNphiHit = resolveBaselineCurve(curves, 'NPHI', indices, params);
	const rawRhobHit = resolveBaselineCurve(curves, 'RHOB', indices, params);
	const nphiHcArr = curves['NPHI_HC'];
	const rhobHcArr = curves['RHOB_HC'];
	const denFlagArr = curves['DEN_CORR_FLAG'];
	const hcFlagArr = curves['HC_FLAG'];
	const shcInvArr = curves['SHC_INV'];
	const vshGrArr = resolveVshGrCurve(curves);
	const coalArr = firstCurve(curves, ['COAL_FLAG', 'VCOAL'])?.values ?? null;
	const badholeArr = firstCurve(curves, ['BADHOLE', 'BAD_HOLE', 'BAD_HOLE_FLAG'])?.values ?? null;

	const hasDenFlags = Boolean(denFlagArr && denFlagArr.some((v) => isFiniteNum(v) && v >= 0.5));
	const hasHcFlags = Boolean(hcFlagArr && hcFlagArr.some((v) => isFiniteNum(v) && v >= 0.5));
	const activeMode: 'hc' | 'den' =
		params.logCorrectionMode === 'den'
			? 'den'
			: params.logCorrectionMode === 'hc'
				? 'hc'
				: hasDenFlags && !hasHcFlags
					? 'den'
					: 'hc';

	const flagArr = resolveFlagCurve(curves, activeMode);
	const hasCorrected = Boolean(
		(nphiHcArr && nphiHcArr.some(isFiniteNum)) || (rhobHcArr && rhobHcArr.some(isFiniteNum))
	);
	const showShcInv =
		activeMode === 'hc' &&
		(params.hcCorrectionMethod === 'invaded_zone_standard' ||
			params.hcCorrectionMethod === 'sxo_flushed_zone');
	const hasShcInv = Boolean(showShcInv && firstCurveInIndices(curves, ['SHC_INV'], indices));
	const hasDynamicFluid = Boolean(
		firstCurveInIndices(curves, ['RHO_H_APP', 'RHO_H', 'RHO_HC'], indices) ||
			firstCurveInIndices(curves, ['HI_H', 'HI_HC'], indices)
	);

	const sand: [number, number] = [params.drySandNphi, params.drySandRhob];
	const silt: [number, number] = [params.drySiltNphi, params.drySiltRhob];
	const clay: [number, number] = [params.dryClayNphi, params.dryClayRhob];
	const fluid: [number, number] = [params.fluidNphi, params.fluidRhob];
	const effClay = resolveEffectiveShaleVertex(sand, silt, clay, fluid, params.model);
	const effFluid = resolveEffectiveFluidEndpoints(curves, indices, params);
	const maxShc =
		isFiniteNum(params.hcMaxShc) && params.hcMaxShc > 0 && params.hcMaxShc <= 1
			? params.hcMaxShc
			: 0.85;
	const capDens = resolveCrossplotCapDensityArrays(curves, params, effFluid);

	let totalSamples = 0;
	let flaggedCount = 0;
	let shiftedCount = 0;
	let shcCappedCount = 0;
	let coalCount = 0;
	let badholeCount = 0;
	let nonCoalCount = 0;
	let rhobOobCount = 0;
	let nphiOobCount = 0;
	let phiOobCount = 0;
	let vshOobCount = 0;
	let shcOobCount = 0;

	const hcDnphi: number[] = [];
	const hcDrhob: number[] = [];
	const hcDphit: number[] = [];
	const hcDvsh: number[] = [];
	const hcAngles: number[] = [];
	const hcShi: number[] = [];

	const allAbsDnphi: number[] = [];
	const allAbsDrhob: number[] = [];
	const allAbsDphit: number[] = [];
	const allAbsDvsh: number[] = [];
	const allShi: number[] = [];

	const waterDnphi: number[] = [];
	const waterDrhob: number[] = [];
	const waterDphit: number[] = [];
	const waterAbsDnphi: number[] = [];
	const waterAbsDrhob: number[] = [];
	const waterAbsDphit: number[] = [];
	const waterAbsDvsh: number[] = [];

	const shaleDnphi: number[] = [];
	const shaleDrhob: number[] = [];
	const shaleDphit: number[] = [];
	let shaleCount = 0;
	let shaleShiftedCount = 0;

	const coalDnphi: number[] = [];
	const coalDrhob: number[] = [];
	const coalDphit: number[] = [];

	const bhDnphi: number[] = [];
	const bhDrhob: number[] = [];
	const bhDphit: number[] = [];

	const phiRawByIdx = new Map<number, number>();
	const phiHcByIdx = new Map<number, number>();
	const flagByIdx = new Map<number, boolean>();

	for (const idx of indices) {
		const nr = rawNphiHit?.values[idx];
		const rr = rawRhobHit?.values[idx];
		if (!isFiniteNum(nr) || !isFiniteNum(rr)) continue;
		totalSamples++;

		const nh = hasCorrected && isFiniteNum(nphiHcArr?.[idx]) ? nphiHcArr![idx]! : nr;
		const rh = hasCorrected && isFiniteNum(rhobHcArr?.[idx]) ? rhobHcArr![idx]! : rr;
		const isFlagged = Boolean(flagArr && isFiniteNum(flagArr[idx]) && flagArr[idx]! >= 0.5);
		const isCoal = Boolean(
			params.enableCoalFlagging && coalArr && isFiniteNum(coalArr[idx]) && coalArr[idx]! >= 0.5
		);
		const isBadhole = Boolean(
			!isCoal && badholeArr && isFiniteNum(badholeArr[idx]) && badholeArr[idx]! >= 0.5
		);
		const vg = vshGrArr?.[idx];
		const isShale = isFiniteNum(vg) && vg >= 0.5;
		const shi = shcInvArr?.[idx];

		const dn = nh - nr;
		const dr = rh - rr;
		const cRaw = ndTriangleCoords(nr, rr, sand, effClay, fluid);
		const cHc = ndTriangleCoords(nh, rh, sand, effClay, fluid);
		const dPhi = cRaw && cHc ? cHc.phi - cRaw.phi : null;
		const dVsh = cRaw && cHc ? cHc.vcl - cRaw.vcl : null;

		if (cRaw) phiRawByIdx.set(idx, cRaw.phi);
		if (cHc) phiHcByIdx.set(idx, cHc.phi);
		flagByIdx.set(idx, isFlagged);

		allAbsDnphi.push(Math.abs(dn));
		allAbsDrhob.push(Math.abs(dr));
		if (dPhi !== null) allAbsDphit.push(Math.abs(dPhi));
		if (dVsh !== null) allAbsDvsh.push(Math.abs(dVsh));
		if (showShcInv && isFiniteNum(shi)) {
			allShi.push(shi);
			if (shi < -1e-6 || shi > 1.0 + 1e-6) shcOobCount++;
		}

		// Physical bounds check on non-coal samples (matches backend _evaluate_hc_qc_assertions)
		if (rr >= 1.8 && rr <= 3.05 && !isCoal) {
			nonCoalCount++;
			if (rh < 1.8 || rh > 3.05) rhobOobCount++;
			if (nh < -0.05 || nh > 0.6) nphiOobCount++;
			if (cHc && (cHc.phi < -0.05 || cHc.phi > 0.55)) phiOobCount++;
			if (cHc && (cHc.vcl < -0.1 || cHc.vcl > 1.15)) vshOobCount++;
		}

		if (isCoal) {
			coalCount++;
			coalDnphi.push(dn);
			coalDrhob.push(dr);
			if (dPhi !== null) coalDphit.push(dPhi);
		} else if (isBadhole) {
			badholeCount++;
			bhDnphi.push(dn);
			bhDrhob.push(dr);
			if (dPhi !== null) bhDphit.push(dPhi);
		}

		if (isShale) {
			shaleCount++;
			shaleDnphi.push(dn);
			shaleDrhob.push(dr);
			if (dPhi !== null) shaleDphit.push(dPhi);
			if (Math.abs(dr) > 0.01 || Math.abs(dn) > 0.01) {
				shaleShiftedCount++;
			}
		}

		if (isFlagged) {
			flaggedCount++;
			if (Math.abs(dn) > 1e-4 || Math.abs(dr) > 1e-4) shiftedCount++;
			if (
				hasCorrected &&
				!isCoal &&
				!isBadhole &&
				checkHcSampleSaturationCap({
					activeMode,
					method: params.hcCorrectionMethod,
					maxShc,
					rawNphi: nr,
					rawRhob: rr,
					corrNphi: nh,
					corrRhob: rh,
					vshGr: vg,
					shcInv: shi,
					drySandRhob: sand[1],
					dryClayRhob: clay[1],
					capDens,
					idx
				}).capped
			) {
				shcCappedCount++;
			}
			hcDnphi.push(dn);
			hcDrhob.push(dr);
			if (dPhi !== null) hcDphit.push(dPhi);
			if (dVsh !== null) hcDvsh.push(dVsh);
			if (Math.abs(dn) > 1e-6 || Math.abs(dr) > 1e-6) {
				hcAngles.push((Math.atan2(dr, dn) * 180) / Math.PI);
			}
			if (showShcInv && isFiniteNum(shi)) hcShi.push(shi);
		} else if (!isCoal && !isBadhole && (!showShcInv || !isFiniteNum(shi) || shi <= 1e-6)) {
			waterDnphi.push(dn);
			waterDrhob.push(dr);
			waterAbsDnphi.push(Math.abs(dn));
			waterAbsDrhob.push(Math.abs(dr));
			if (dPhi !== null) {
				waterDphit.push(dPhi);
				waterAbsDphit.push(Math.abs(dPhi));
			}
			if (dVsh !== null) waterAbsDvsh.push(Math.abs(dVsh));
		}
	}

	// Core porosity RMSE (crossplot before vs after, plus actual active PHIT/PHIE curves)
	const corePts = resolveDiscreteCorePorosity(depthsMeters, indices, curves, coreSamples);
	const phitCurve = curves['PHIT'];
	const phieCurve = curves['PHIE'];
	let coreSqRaw = 0;
	let coreSqHc = 0;
	let coreCount = 0;
	let coreHcSqRaw = 0;
	let coreHcSqHc = 0;
	let coreHcCount = 0;
	let coreSqActivePhit = 0;
	let coreActivePhitCount = 0;
	let coreSqActivePhie = 0;
	let coreActivePhieCount = 0;
	for (const pt of corePts) {
		const pr = phiRawByIdx.get(pt.idx);
		const ph = phiHcByIdx.get(pt.idx);
		const pAct = phitCurve?.[pt.idx];
		const peAct = phieCurve?.[pt.idx];
		if (isFiniteNum(pAct)) {
			coreActivePhitCount++;
			coreSqActivePhit += (pAct - pt.cpore) ** 2;
		}
		if (isFiniteNum(peAct)) {
			coreActivePhieCount++;
			coreSqActivePhie += (peAct - pt.cpore) ** 2;
		}
		if (pr === undefined || ph === undefined) continue;
		coreCount++;
		coreSqRaw += (pr - pt.cpore) ** 2;
		coreSqHc += (ph - pt.cpore) ** 2;
		if (flagByIdx.get(pt.idx)) {
			coreHcCount++;
			coreHcSqRaw += (pr - pt.cpore) ** 2;
			coreHcSqHc += (ph - pt.cpore) ** 2;
		}
	}
	const coreRmseRaw = coreCount > 0 ? roundTo(Math.sqrt(coreSqRaw / coreCount), 4) : null;
	const coreRmseHc = coreCount > 0 ? roundTo(Math.sqrt(coreSqHc / coreCount), 4) : null;
	const coreRmseActivePhit =
		coreActivePhitCount > 0 ? roundTo(Math.sqrt(coreSqActivePhit / coreActivePhitCount), 4) : null;
	const coreRmseActivePhie =
		coreActivePhieCount > 0 ? roundTo(Math.sqrt(coreSqActivePhie / coreActivePhieCount), 4) : null;
	const coreHcRmseRaw =
		coreHcCount > 0 ? roundTo(Math.sqrt(coreHcSqRaw / coreHcCount), 4) : null;
	const coreHcRmseHc =
		coreHcCount > 0 ? roundTo(Math.sqrt(coreHcSqHc / coreHcCount), 4) : null;
	const porosityReroutedToPreHc = Boolean(
		activeMode === 'hc' &&
			(params.porosityMethod ?? 'den').toLowerCase() === 'den' &&
			params.fluidDensityMode != null &&
			params.fluidDensityMode !== 'static'
	);

	// Build physical QC assertions mirroring backend _evaluate_hc_qc_assertions
	const assertions: HcQcAssertion[] = [];
	if (nonCoalCount > 0) {
		const totalOob = Math.max(rhobOobCount, nphiOobCount);
		const pct = (totalOob / nonCoalCount) * 100;
		const status: 'pass' | 'warn' | 'fail' = totalOob === 0 ? 'pass' : pct <= 2.0 ? 'warn' : 'fail';
		assertions.push({
			id: 'hc_physical_bounds',
			label: 'Physical bounds (NPHI_HC & RHOB_HC)',
			status,
			detail:
				totalOob === 0
					? `All ${nonCoalCount} non-coal samples within RHOB [1.80, 3.05] & NPHI [-0.05, 0.60].`
					: `${rhobOobCount} RHOB_HC & ${nphiOobCount} NPHI_HC out-of-bounds across ${nonCoalCount} non-coal samples.`
		});
	}

	const maxWaterDr = waterAbsDrhob.length > 0 ? Math.max(...waterAbsDrhob) : 0;
	const maxWaterDn = waterAbsDnphi.length > 0 ? Math.max(...waterAbsDnphi) : 0;
	if (waterAbsDrhob.length > 0) {
		const status: 'pass' | 'warn' | 'fail' =
			maxWaterDr <= 0.002 && maxWaterDn <= 0.002
				? 'pass'
				: maxWaterDr <= 0.01 && maxWaterDn <= 0.01
					? 'warn'
					: 'fail';
		assertions.push({
			id: 'water_zone_null',
			label: 'Water-zone null check (unflagged unchanged)',
			status,
			detail: `Max |ΔRHOB|=${maxWaterDr.toFixed(4)} g/cc, max |ΔNPHI|=${maxWaterDn.toFixed(4)} v/v across ${waterAbsDrhob.length} water/unflagged samples.`
		});
	}

	const meanDrHc = meanOf(hcDrhob);
	const meanDnHc = meanOf(hcDnphi);
	if (flaggedCount > 0 && meanDrHc !== null && meanDnHc !== null) {
		const noEffectiveShift = activeMode !== 'den' && shiftedCount === 0;
		const status: 'pass' | 'warn' = noEffectiveShift
			? 'warn'
			: activeMode === 'den' || (meanDrHc >= -0.001 && meanDnHc >= -0.001)
				? 'pass'
				: 'warn';
		assertions.push({
			id: 'hc_shift_direction',
			label:
				activeMode === 'den'
					? 'Density reconstruction shift summary'
					: 'HC-zone shift direction (NPHI & RHOB restoration)',
			status,
			detail: noEffectiveShift
				? `0/${flaggedCount} flagged samples shifted (Mean ΔRHOB=${meanDrHc >= 0 ? '+' : ''}${meanDrHc.toFixed(4)} g/cc, ΔNPHI=${meanDnHc >= 0 ? '+' : ''}${meanDnHc.toFixed(4)} v/v) — check TVD coverage, correction angle, or fluid phase.`
				: `Mean ΔRHOB=${meanDrHc >= 0 ? '+' : ''}${meanDrHc.toFixed(4)} g/cc, ΔNPHI=${meanDnHc >= 0 ? '+' : ''}${meanDnHc.toFixed(4)} v/v over ${flaggedCount} flagged samples (${shiftedCount} shifted).`
		});
	} else {
		assertions.push({
			id: 'hc_shift_direction',
			label: 'HC-zone shift direction (density restoration)',
			status: 'pass',
			detail: 'No flagged samples in the current interval.'
		});
	}

	if (shaleCount > 0) {
		const shalePct = (shaleShiftedCount / shaleCount) * 100;
		const status: 'pass' | 'warn' | 'fail' =
			shalePct <= 2.0 ? 'pass' : shalePct <= 10.0 ? 'warn' : 'fail';
		assertions.push({
			id: 'shale_protection',
			label: 'Shale non-distortion (VSH_GR ≥ 0.5)',
			status,
			detail: `${shaleShiftedCount}/${shaleCount} (${shalePct.toFixed(1)}%) shale samples shifted > 0.01.`
		});
	}

	if (allShi.length > 0) {
		const status: 'pass' | 'fail' = shcOobCount === 0 ? 'pass' : 'fail';
		const meanAllShi = meanOf(allShi) ?? 0;
		assertions.push({
			id: 'sxo_bounds',
			label: 'Flushed-zone saturation bounds (0 ≤ SHC_INV ≤ 1)',
			status,
			detail:
				shcOobCount === 0
					? `All ${allShi.length} SHC_INV samples within [0, 1] (mean ${meanAllShi.toFixed(3)}).`
					: `${shcOobCount}/${allShi.length} SHC_INV samples outside [0, 1].`
		});
	}

	const flaggedPct = totalSamples > 0 ? Number(((flaggedCount * 100) / totalSamples).toFixed(1)) : 0;
	const nonCoalDenom = Math.max(nonCoalCount, 1);

	const curveRows: HcQcCurveRow[] = [];
	if (totalSamples > 0) {
		curveRows.push(
			{
				CURVE: 'NPHI',
				SAMPLES: totalSamples,
				FLAGGED_PCT: flaggedPct,
				MEAN_DELTA_HC: roundTo(meanDnHc, 4),
				P95_ABS_DELTA: roundTo(percentile(allAbsDnphi, 0.95), 4),
				MAX_ABS_DELTA: roundTo(allAbsDnphi.length ? Math.max(...allAbsDnphi) : 0, 4),
				WATER_MAX_ABS: roundTo(waterAbsDnphi.length ? Math.max(...waterAbsDnphi) : 0, 4),
				OOB_PCT: Number(((nphiOobCount * 100) / nonCoalDenom).toFixed(1)),
				UNIT: 'v/v'
			},
			{
				CURVE: 'RHOB',
				SAMPLES: totalSamples,
				FLAGGED_PCT: flaggedPct,
				MEAN_DELTA_HC: roundTo(meanDrHc, 4),
				P95_ABS_DELTA: roundTo(percentile(allAbsDrhob, 0.95), 4),
				MAX_ABS_DELTA: roundTo(allAbsDrhob.length ? Math.max(...allAbsDrhob) : 0, 4),
				WATER_MAX_ABS: roundTo(waterAbsDrhob.length ? Math.max(...waterAbsDrhob) : 0, 4),
				OOB_PCT: Number(((rhobOobCount * 100) / nonCoalDenom).toFixed(1)),
				UNIT: 'g/cc'
			},
			{
				CURVE: 'PHIT (est)',
				SAMPLES: allAbsDphit.length,
				FLAGGED_PCT: flaggedPct,
				MEAN_DELTA_HC: roundTo(meanOf(hcDphit), 4),
				P95_ABS_DELTA: roundTo(percentile(allAbsDphit, 0.95), 4),
				MAX_ABS_DELTA: roundTo(allAbsDphit.length ? Math.max(...allAbsDphit) : 0, 4),
				WATER_MAX_ABS: roundTo(waterAbsDphit.length ? Math.max(...waterAbsDphit) : 0, 4),
				OOB_PCT: Number(((phiOobCount * 100) / nonCoalDenom).toFixed(1)),
				UNIT: 'v/v'
			},
			{
				CURVE: 'VSH_DN (est)',
				SAMPLES: allAbsDvsh.length,
				FLAGGED_PCT: flaggedPct,
				MEAN_DELTA_HC: roundTo(meanOf(hcDvsh), 4),
				P95_ABS_DELTA: roundTo(percentile(allAbsDvsh, 0.95), 4),
				MAX_ABS_DELTA: roundTo(allAbsDvsh.length ? Math.max(...allAbsDvsh) : 0, 4),
				WATER_MAX_ABS: roundTo(waterAbsDvsh.length ? Math.max(...waterAbsDvsh) : 0, 4),
				OOB_PCT: Number(((vshOobCount * 100) / nonCoalDenom).toFixed(1)),
				UNIT: 'v/v'
			}
		);
		if (allShi.length > 0) {
			curveRows.push({
				CURVE: 'SHC_INV (1−Sxo)',
				SAMPLES: allShi.length,
				FLAGGED_PCT: flaggedPct,
				MEAN_DELTA_HC: roundTo(meanOf(hcShi), 3),
				P95_ABS_DELTA: roundTo(percentile(allShi, 0.95), 3),
				MAX_ABS_DELTA: roundTo(Math.max(...allShi), 3),
				WATER_MAX_ABS: null,
				OOB_PCT: Number(((shcOobCount * 100) / allShi.length).toFixed(1)),
				UNIT: 'v/v'
			});
		}
	}

	const denom = Math.max(totalSamples, 1);
	const statusTag = (s: 'pass' | 'warn' | 'fail') =>
		s === 'pass' ? 'PASS' : s === 'warn' ? 'WARN' : 'FAIL';
	const assertionById = new Map(assertions.map((a) => [a.id, a]));

	const regimeRows: HcQcRegimeRow[] = [];
	if (totalSamples > 0) {
		const hcAssert = assertionById.get('hc_shift_direction');
		regimeRows.push({
			REGIME: activeMode === 'den' ? 'Density Reconstructed' : 'HC-Flagged (Corrected)',
			SAMPLES: flaggedCount,
			SHARE_PCT: Number(((flaggedCount * 100) / denom).toFixed(1)),
			MEAN_DNPHI: roundTo(meanDnHc, 4),
			MEAN_DRHOB: roundTo(meanDrHc, 4),
			MEAN_DPHIT: roundTo(meanOf(hcDphit), 4),
			MEAN_SHI: roundTo(meanOf(hcShi), 3),
			STATUS: hcAssert ? statusTag(hcAssert.status) : 'PASS',
			DETAIL:
				flaggedCount > 0
					? activeMode !== 'den' && shiftedCount === 0
						? `0/${flaggedCount} flagged samples shifted — check TVD coverage, correction angle, or fluid phase`
						: `Mean shift restores density (${meanDrHc !== null && meanDrHc >= 0 ? '+' : ''}${(meanDrHc ?? 0).toFixed(3)} g/cc) across ${shiftedCount}/${flaggedCount} shifted samples${shcCappedCount > 0 ? ` · ${shcCappedCount} capped at S_hi ≤ ${maxShc.toFixed(2)}` : ''}`
					: 'No samples flagged for correction in interval'
		});

		const waterAssert = assertionById.get('water_zone_null');
		regimeRows.push({
			REGIME: 'Water / Unflagged',
			SAMPLES: waterDnphi.length,
			SHARE_PCT: Number(((waterDnphi.length * 100) / denom).toFixed(1)),
			MEAN_DNPHI: roundTo(meanOf(waterDnphi), 4),
			MEAN_DRHOB: roundTo(meanOf(waterDrhob), 4),
			MEAN_DPHIT: roundTo(meanOf(waterDphit), 4),
			MEAN_SHI: null,
			STATUS: waterAssert ? statusTag(waterAssert.status) : 'PASS',
			DETAIL:
				waterDnphi.length > 0
					? `Max |ΔRHOB|=${maxWaterDr.toFixed(4)}, max |ΔNPHI|=${maxWaterDn.toFixed(4)} (null target ≤ 0.002)`
					: 'No unflagged water samples in interval'
		});

		const shaleAssert = assertionById.get('shale_protection');
		regimeRows.push({
			REGIME: 'Shale (VSH_GR ≥ 0.5)',
			SAMPLES: shaleCount,
			SHARE_PCT: Number(((shaleCount * 100) / denom).toFixed(1)),
			MEAN_DNPHI: roundTo(meanOf(shaleDnphi), 4),
			MEAN_DRHOB: roundTo(meanOf(shaleDrhob), 4),
			MEAN_DPHIT: roundTo(meanOf(shaleDphit), 4),
			MEAN_SHI: null,
			STATUS: shaleAssert ? statusTag(shaleAssert.status) : 'PASS',
			DETAIL:
				shaleCount > 0
					? `${shaleShiftedCount}/${shaleCount} shifted > 0.01 (guard limit ≤ 2%)`
					: 'No VSH_GR ≥ 0.5 samples in interval'
		});

		if (coalCount > 0 || params.enableCoalFlagging) {
			const coalMaxShift =
				coalCount > 0
					? Math.max(
							...coalDnphi.map(Math.abs),
							...coalDrhob.map(Math.abs)
						)
					: 0;
			regimeRows.push({
				REGIME: 'Coal (Protected / Skipped)',
				SAMPLES: coalCount,
				SHARE_PCT: Number(((coalCount * 100) / denom).toFixed(1)),
				MEAN_DNPHI: roundTo(meanOf(coalDnphi), 4),
				MEAN_DRHOB: roundTo(meanOf(coalDrhob), 4),
				MEAN_DPHIT: roundTo(meanOf(coalDphit), 4),
				MEAN_SHI: null,
				STATUS: coalMaxShift <= 0.002 ? 'PASS' : 'WARN',
				DETAIL:
					coalCount > 0
						? `Excluded from HC shift (max |Δ|=${coalMaxShift.toFixed(4)})`
						: 'Coal guard active — 0 coal samples in interval'
			});
		}

		if (badholeCount > 0) {
			const bhMaxShift = Math.max(
				...bhDnphi.map(Math.abs),
				...bhDrhob.map(Math.abs)
			);
			regimeRows.push({
				REGIME: activeMode === 'den' ? 'Badhole / Washout' : 'Badhole / Washout (Protected / Skipped)',
				SAMPLES: badholeCount,
				SHARE_PCT: Number(((badholeCount * 100) / denom).toFixed(1)),
				MEAN_DNPHI: roundTo(meanOf(bhDnphi), 4),
				MEAN_DRHOB: roundTo(meanOf(bhDrhob), 4),
				MEAN_DPHIT: roundTo(meanOf(bhDphit), 4),
				MEAN_SHI: null,
				STATUS: activeMode === 'den' ? 'INFO' : bhMaxShift <= 0.002 ? 'PASS' : 'WARN',
				DETAIL:
					activeMode === 'den'
						? 'Flagged by borehole washout/DRHO guard (density reconstructed)'
						: `Excluded from HC shift (max |Δ|=${bhMaxShift.toFixed(4)})`
			});
		}
	}

	const meanEffAngleVal = meanOf(hcAngles);
	const refAngleForCond = meanEffAngleVal ?? effFluid.angleDeg;
	let angleToSandLineDeg: number | null = null;
	if (refAngleForCond !== null && Number.isFinite(refAngleForCond)) {
		const sandLineAng = (Math.atan2(sand[1] - fluid[1], sand[0] - fluid[0]) * 180) / Math.PI;
		const diffMod = Math.abs(refAngleForCond - sandLineAng) % 180;
		angleToSandLineDeg = roundTo(Math.min(diffMod, 180 - diffMod), 1);
	}
	if (activeMode === 'hc' && params.hcCorrectionMethod === 'crossplot' && angleToSandLineDeg !== null) {
		const cappedPct = flaggedCount > 0 ? (shcCappedCount / flaggedCount) * 100 : 0;
		const condStatus: 'pass' | 'warn' | 'fail' =
			angleToSandLineDeg < 15
				? 'fail'
				: angleToSandLineDeg < 25 || (flaggedCount > 0 && cappedPct > 5.0)
					? 'warn'
					: 'pass';
		const detailParts: string[] = [];
		if (angleToSandLineDeg < 15) {
			detailParts.push(
				`Correction ray is within ${angleToSandLineDeg.toFixed(1)}° of the clean-sand line — ill-conditioned in oil zones; switch to Flushed (Sxo).`
			);
		} else if (angleToSandLineDeg < 25) {
			detailParts.push(
				`Ray-to-sand-line separation is ${angleToSandLineDeg.toFixed(1)}° (marginal; Flushed (Sxo) is more stable for oil/radioactive sands).`
			);
		} else {
			detailParts.push(
				`Ray-to-sand-line separation is ${angleToSandLineDeg.toFixed(1)}° (well-conditioned).`
			);
		}
		if (shcCappedCount > 0) {
			detailParts.push(
				`${shcCappedCount}/${flaggedCount} (${cappedPct.toFixed(1)}%) samples hit the S_hi ≤ ${maxShc.toFixed(2)} physical saturation cap (leaving points short of the triangle) — check fluid phase/endpoints or use Flushed (Sxo).`
			);
		}
		assertions.push({
			id: 'hc_ray_conditioning',
			label: 'Crossplot ray conditioning & saturation cap',
			status: condStatus,
			detail: detailParts.join(' ')
		});
	}

	const passCount = assertions.filter((a) => a.status === 'pass').length;
	const warnCount = assertions.filter((a) => a.status === 'warn').length;
	const failCount = assertions.filter((a) => a.status === 'fail').length;

	return {
		hasCorrected,
		activeMode,
		methodLabel: methodDisplayLabel(params, activeMode),
		rawNphiSource: rawNphiHit?.name ?? 'NPHI',
		rawRhobSource: rawRhobHit?.name ?? 'RHOB',
		totalSamples,
		flaggedCount,
		shiftedCount,
		shcCappedCount,
		maxShc,
		flaggedPct,
		coalSkippedCount: coalCount,
		badholeSkippedCount: badholeCount,
		meanEffAngleDeg: roundTo(meanEffAngleVal, 1),
		theoreticalAngleDeg: roundTo(effFluid.angleDeg, 1),
		angleToSandLineDeg,
		effRhoMf: roundTo(effFluid.rhoMf, 2),
		effHiMf: roundTo(effFluid.hiMf, 2),
		effRhoHc: roundTo(effFluid.rhoHcEff, 2),
		effHiHc: roundTo(effFluid.hiHc, 2),
		meanDnphiHc: roundTo(meanDnHc, 4),
		meanDrhobHc: roundTo(meanDrHc, 4),
		meanDphitHc: roundTo(meanOf(hcDphit), 4),
		meanShcInv: roundTo(meanOf(hcShi), 3),
		hasShcInv,
		hasDynamicFluid,
		porosityReroutedToPreHc,
		coreCount,
		coreRmseRaw,
		coreRmseHc,
		coreRmseActivePhit,
		coreRmseActivePhie,
		coreHcCount,
		coreHcRmseRaw,
		coreHcRmseHc,
		passCount,
		warnCount,
		failCount,
		assertions,
		curveRows,
		regimeRows
	};
}

/**
 * Build the Plotly traces and layout for the NPHI–RHOB HC / Log Correction QC plot.
 */
export function buildHcCorrQcPlot(opts: BuildHcCorrQcPlotOptions): {
	traces: Record<string, any>[];
	layout: Record<string, any>;
	trackCount: number;
	hasCorrected: boolean;
	headerTracks: TrackHeaderSpec[];
} {
	const {
		curves,
		depthsMeters,
		indices,
		depthUnit,
		viewMode,
		impactTrack,
		showFluidProps,
		params,
		coreSamples
	} = opts;

	const toDisplayDepth = (dM: number) => (depthUnit === 'ft' ? dM * M_TO_FT : dM);
	const rawNphiHit = resolveBaselineCurve(curves, 'NPHI', indices, params);
	const rawRhobHit = resolveBaselineCurve(curves, 'RHOB', indices, params);
	const nphiHcArr = curves['NPHI_HC'];
	const rhobHcArr = curves['RHOB_HC'];
	const denFlagArr = curves['DEN_CORR_FLAG'];
	const hcFlagArr = curves['HC_FLAG'];
	const shcInvArr = curves['SHC_INV'];
	const vshGrArr = resolveVshGrCurve(curves);
	const grHit = firstCurve(curves, ['GR', 'CGR', 'SGR']);
	const rtHit = firstCurve(curves, [
		'RT_ENV_CORR',
		'RT',
		'RD',
		'RDEP',
		'RDEEP',
		'LLD',
		'RILD',
		'ILD',
		'AT90',
		'AHT90',
		'RLA5'
	]);
	const rxoHit = firstCurve(curves, [
		'RXO',
		'RXOZ',
		'MSFL',
		'RXO_EST',
		'RMLL',
		'MLL',
		'MCFL',
		'RS',
		'RSHAL',
		'RSHA',
		'LLS',
		'SFL',
		'RLA1'
	]);
	const coalArr = firstCurve(curves, ['COAL_FLAG', 'VCOAL'])?.values ?? null;
	const badholeArr = firstCurve(curves, ['BADHOLE', 'BAD_HOLE', 'BAD_HOLE_FLAG'])?.values ?? null;
	const rhoHHit = firstCurveInIndices(curves, ['RHO_H_APP', 'RHO_H', 'RHO_HC'], indices);
	const hiHHit = firstCurveInIndices(curves, ['HI_H', 'HI_HC'], indices);
	const rhoWHit = firstCurveInIndices(curves, ['RHO_W'], indices);

	const hasDenFlags = Boolean(denFlagArr && denFlagArr.some((v) => isFiniteNum(v) && v >= 0.5));
	const hasHcFlags = Boolean(hcFlagArr && hcFlagArr.some((v) => isFiniteNum(v) && v >= 0.5));
	const activeMode: 'hc' | 'den' =
		params.logCorrectionMode === 'den'
			? 'den'
			: params.logCorrectionMode === 'hc'
				? 'hc'
				: hasDenFlags && !hasHcFlags
					? 'den'
					: 'hc';
	const flagArr = resolveFlagCurve(curves, activeMode);
	const hasCorrected = Boolean(
		(nphiHcArr && nphiHcArr.some(isFiniteNum)) || (rhobHcArr && rhobHcArr.some(isFiniteNum))
	);
	const showShcInv =
		activeMode === 'hc' &&
		(params.hcCorrectionMethod === 'invaded_zone_standard' ||
			params.hcCorrectionMethod === 'sxo_flushed_zone');
	const hasShcInv = Boolean(showShcInv && firstCurveInIndices(curves, ['SHC_INV'], indices));
	const hasDynamicFluid = Boolean(rhoHHit || hiHHit);

	const sand: [number, number] = [params.drySandNphi, params.drySandRhob];
	const silt: [number, number] = [params.drySiltNphi, params.drySiltRhob];
	const clay: [number, number] = [params.dryClayNphi, params.dryClayRhob];
	const fluid: [number, number] = [params.fluidNphi, params.fluidRhob];
	const effClay = resolveEffectiveShaleVertex(sand, silt, clay, fluid, params.model);

	const traces: Record<string, any>[] = [];

	if (!rawNphiHit || !rawRhobHit || indices.length === 0) {
		return {
			traces,
			layout: {
				autosize: true,
				paper_bgcolor: '#FFFFFF',
				plot_bgcolor: '#FFFFFF',
				margin: { l: 54, r: 14, t: 40, b: 40 }
			},
			trackCount: 0,
			hasCorrected,
			headerTracks: []
		};
	}

	// =========================================================================
	// MODE 4: 2D SHIFT VECTORS CROSSPLOT (NPHI vs. RHOB)
	// =========================================================================
	if (viewMode === 'vectors') {
		const bgX: number[] = [];
		const bgY: number[] = [];
		const bgIdx: number[] = [];
		const unshiftedX: number[] = [];
		const unshiftedY: number[] = [];
		const unshiftedIdx: number[] = [];
		const coalX: number[] = [];
		const coalY: number[] = [];
		const coalIdx: number[] = [];
		const bhX: number[] = [];
		const bhY: number[] = [];
		const bhIdx: number[] = [];

		const segX: Array<number | null> = [];
		const segY: Array<number | null> = [];
		const startX: number[] = [];
		const startY: number[] = [];
		const startIdx: number[] = [];
		const startText: string[] = [];
		const endX: number[] = [];
		const endY: number[] = [];
		const endIdx: number[] = [];
		const endColor: number[] = [];
		const endText: string[] = [];
		const cappedX: number[] = [];
		const cappedY: number[] = [];

		const effFluidGuide = resolveEffectiveFluidEndpoints(curves, indices, params);
		const maxShc =
			isFiniteNum(params.hcMaxShc) && params.hcMaxShc > 0 && params.hcMaxShc <= 1
				? params.hcMaxShc
				: 0.85;
		const capDens = resolveCrossplotCapDensityArrays(curves, params, effFluidGuide);

		let minRhob = 1.85;
		const useShiColor =
			hasShcInv &&
			activeMode === 'hc' &&
			(params.hcCorrectionMethod === 'invaded_zone_standard' ||
				params.hcCorrectionMethod === 'sxo_flushed_zone');
		const colorTitle = useShiColor
			? 'S_hi (1−Sxo)'
			: vshGrArr
				? 'VSH_GR (v/v)'
				: 'ΔPHIT (v/v)';

		for (const idx of indices) {
			const nr = rawNphiHit.values[idx];
			const rr = rawRhobHit.values[idx];
			if (!isFiniteNum(nr) || !isFiniteNum(rr)) continue;
			if (rr < minRhob && rr > 0.8) minRhob = rr;

			const nh = hasCorrected && isFiniteNum(nphiHcArr?.[idx]) ? nphiHcArr![idx]! : nr;
			const rh = hasCorrected && isFiniteNum(rhobHcArr?.[idx]) ? rhobHcArr![idx]! : rr;
			if (rh < minRhob && rh > 0.8) minRhob = rh;

			const isCoal = Boolean(
				params.enableCoalFlagging && coalArr && isFiniteNum(coalArr[idx]) && coalArr[idx]! >= 0.5
			);
			const isBadhole = Boolean(
				!isCoal && badholeArr && isFiniteNum(badholeArr[idx]) && badholeArr[idx]! >= 0.5
			);
			const isFlagged = Boolean(flagArr && isFiniteNum(flagArr[idx]) && flagArr[idx]! >= 0.5);
			const shifted = Math.abs(nh - nr) > 1e-4 || Math.abs(rh - rr) > 1e-4;

			if (isCoal) {
				coalX.push(nr);
				coalY.push(rr);
				coalIdx.push(idx);
			} else if (isBadhole && !isFlagged) {
				bhX.push(nr);
				bhY.push(rr);
				bhIdx.push(idx);
			} else if (hasCorrected && isFlagged && shifted) {
				const dn = nh - nr;
				const dr = rh - rr;
				const cRaw = ndTriangleCoords(nr, rr, sand, effClay, fluid);
				const cHc = ndTriangleCoords(nh, rh, sand, effClay, fluid);
				const dPhi = cRaw && cHc ? cHc.phi - cRaw.phi : null;
				const ang =
					Math.abs(dn) > 1e-6 || Math.abs(dr) > 1e-6
						? (Math.atan2(dr, dn) * 180) / Math.PI
						: null;
				const dM = depthsMeters[idx];
				const depthStr = isFiniteNum(dM)
					? `${toDisplayDepth(dM).toFixed(2)} ${depthUnit}`
					: '—';
				const vg = vshGrArr?.[idx];
				const shi = shcInvArr?.[idx];

				segX.push(nr, nh, null);
				segY.push(rr, rh, null);

				startX.push(nr);
				startY.push(rr);
				startIdx.push(idx);
				startText.push(
					`Depth: ${depthStr}<br>Raw: NPHI ${nr.toFixed(3)}, RHOB ${rr.toFixed(3)}`
				);

				endX.push(nh);
				endY.push(rh);
				endIdx.push(idx);
				const cVal = useShiColor
					? isFiniteNum(shi)
						? shi
						: 0
					: isFiniteNum(vg)
						? vg
						: dPhi ?? 0;
				endColor.push(cVal);
				const parts = [
					`Depth: ${depthStr}`,
					`NPHI: ${nr.toFixed(3)} → ${nh.toFixed(3)} (${dn >= 0 ? '+' : ''}${dn.toFixed(3)})`,
					`RHOB: ${rr.toFixed(3)} → ${rh.toFixed(3)} (${dr >= 0 ? '+' : ''}${dr.toFixed(3)})`
				];
				const capCheck = checkHcSampleSaturationCap({
					activeMode,
					method: params.hcCorrectionMethod,
					maxShc,
					rawNphi: nr,
					rawRhob: rr,
					corrNphi: nh,
					corrRhob: rh,
					vshGr: vg,
					shcInv: shi,
					drySandRhob: sand[1],
					dryClayRhob: clay[1],
					capDens,
					idx
				});
				if (capCheck.capped) {
					cappedX.push(nh);
					cappedY.push(rh);
				}
				if (dPhi !== null) parts.push(`ΔPHIT: ${dPhi >= 0 ? '+' : ''}${dPhi.toFixed(3)} v/v`);
				if (ang !== null) parts.push(`Eff. Angle: ${ang.toFixed(1)}°`);
				if (isFiniteNum(vg)) parts.push(`VSH_GR: ${vg.toFixed(2)}`);
				if (isFiniteNum(shi)) parts.push(`S_hi: ${shi.toFixed(2)}`);
				if (capCheck.capped) {
					parts.push(
						`Capped: S_hi ≤ ${maxShc.toFixed(2)}${capCheck.maxDrhob !== null ? ` (ΔRHOB_max +${capCheck.maxDrhob.toFixed(3)} g/cc)` : ''}`
					);
				}
				endText.push(parts.join('<br>'));
			} else if (isFlagged) {
				unshiftedX.push(nr);
				unshiftedY.push(rr);
				unshiftedIdx.push(idx);
			} else {
				bgX.push(nr);
				bgY.push(rr);
				bgIdx.push(idx);
			}
		}

		// Background unflagged points
		if (bgX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Unflagged (${bgX.length})`,
				x: bgX,
				y: bgY,
				customdata: bgIdx,
				marker: { size: 4.5, color: 'rgba(148, 163, 184, 0.42)' },
				hovertemplate: 'Unflagged<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
			});
		}

		if (unshiftedX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Flagged · No Shift (${unshiftedX.length})`,
				x: unshiftedX,
				y: unshiftedY,
				customdata: unshiftedIdx,
				marker: {
					size: 5.5,
					color: 'rgba(217, 119, 6, 0.16)',
					symbol: 'circle',
					line: { color: '#D97706', width: 1.1 }
				},
				hovertemplate:
					'Flagged (No Shift)<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
			});
		}

		if (coalX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Coal Skipped (${coalX.length})`,
				x: coalX,
				y: coalY,
				customdata: coalIdx,
				marker: {
					size: 5.5,
					color: '#1E293B',
					symbol: 'square',
					opacity: 0.78
				},
				hovertemplate: 'COAL (Skipped)<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
			});
		}

		if (bhX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Badhole (${bhX.length})`,
				x: bhX,
				y: bhY,
				customdata: bhIdx,
				marker: {
					size: 5.5,
					color: 'rgba(220, 38, 38, 0.18)',
					symbol: 'circle',
					line: { color: '#DC2626', width: 1.2 }
				},
				hovertemplate: 'BADHOLE<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
			});
		}

		// Theoretical HC correction angle guide rays (synced with active Constant/Dynamic P-T + filtrate)
		const theoAng = activeMode === 'hc' ? effFluidGuide.angleDeg : null;
		if (theoAng !== null && Number.isFinite(theoAng)) {
			const rad = (theoAng * Math.PI) / 180;
			const ux = Math.cos(rad);
			const uy = Math.sin(rad);
			const guideX: Array<number | null> = [];
			const guideY: Array<number | null> = [];
			// Draw 3 parallel fluid-angle reference rays anchored along the sand-water line (phi = 15%, 25%, 35%)
			for (const phiRef of [0.15, 0.25, 0.35]) {
				const bx = sand[0] + phiRef * (fluid[0] - sand[0]);
				const by = sand[1] + phiRef * (fluid[1] - sand[1]);
				// Trace backwards into the gas-effect quadrant
				const len = 0.28;
				guideX.push(bx - len * ux, bx, null);
				guideY.push(by - len * uy, by, null);
			}
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `Fluid Angle (${theoAng.toFixed(1)}°)`,
				x: guideX,
				y: guideY,
				line: { color: 'rgba(5, 150, 105, 0.48)', width: 1.2, dash: 'dash' },
				hoverinfo: 'skip'
			});
		}

		// Displacement vector segments (Raw -> Corrected)
		if (segX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `Shift Vectors (${endX.length})`,
				x: segX,
				y: segY,
				line: {
					color: activeMode === 'den' ? 'rgba(217, 119, 6, 0.45)' : 'rgba(5, 150, 105, 0.42)',
					width: 1.15
				},
				hoverinfo: 'skip'
			});
		}

		// Raw pre-shift origins
		if (startX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Raw Pre-Shift',
				x: startX,
				y: startY,
				customdata: startIdx,
				text: startText,
				marker: {
					size: 5.5,
					color: 'rgba(15, 23, 42, 0.08)',
					symbol: 'triangle-up-open',
					line: { color: '#64748B', width: 1.1 }
				},
				hovertemplate: '%{text}<extra></extra>'
			});
		}

		// Corrected destinations colored by VSH_GR / S_hi / ΔPHIT
		if (endX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: activeMode === 'den' ? 'Density-Corrected' : 'HC-Corrected',
				x: endX,
				y: endY,
				customdata: endIdx,
				text: endText,
				marker: {
					size: 6.5,
					color: endColor,
					colorscale: useShiColor ? 'YlGnBu' : 'Viridis',
					cmin: useShiColor || vshGrArr ? 0 : undefined,
					cmax: useShiColor || vshGrArr ? 1 : undefined,
					opacity: 0.92,
					line: { color: '#FFFFFF', width: 0.7 },
					colorbar: {
						title: { text: colorTitle, font: { size: 9 } },
						thickness: 10,
						len: 0.72,
						tickfont: { family: 'JetBrains Mono', size: 8 }
					}
				},
				hovertemplate: '%{text}<extra></extra>'
			});
		}

		// Amber ring overlay highlighting HC-corrected points capped at S_hi <= maxShc
		if (cappedX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Capped · S_hi ≤ ${maxShc.toFixed(2)} (${cappedX.length})`,
				x: cappedX,
				y: cappedY,
				marker: {
					size: 10,
					color: 'rgba(217, 119, 6, 0)',
					symbol: 'circle-open',
					line: { color: '#D97706', width: 1.7 }
				},
				hoverinfo: 'skip'
			});
		}

		// Endpoint triangle (SSC or Sand–Shale)
		if (params.model === 'ssc') {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Silt Line',
				x: [fluid[0], params.drySiltNphi],
				y: [fluid[1], params.drySiltRhob],
				line: { color: '#EA580C', width: 1.4, dash: 'dash' },
				hoverinfo: 'skip'
			});
			traces.push({
				type: 'scatter',
				mode: 'lines+markers+text',
				name: 'SSC Triangle',
				x: [sand[0], params.drySiltNphi, clay[0], fluid[0], sand[0]],
				y: [sand[1], params.drySiltRhob, clay[1], fluid[1], sand[1]],
				text: ['Sand', 'Silt', 'Clay', 'Fluid', ''],
				textposition: 'top center',
				textfont: { family: 'Inter', size: 9.5, color: '#0F172A' },
				line: { color: '#2563EB', width: 1.5, dash: 'dot' },
				marker: {
					size: 8,
					color: ['#CA8A04', '#EA580C', '#475569', '#2563EB', '#CA8A04'],
					symbol: 'diamond',
					line: { color: '#FFFFFF', width: 1.2 }
				},
				hoverinfo: 'skip'
			});
		} else {
			traces.push({
				type: 'scatter',
				mode: 'lines+markers+text',
				name: 'Matrix–Clay–Fluid',
				x: [sand[0], clay[0], fluid[0], sand[0]],
				y: [sand[1], clay[1], fluid[1], sand[1]],
				text: ['Sand', 'Clay', 'Fluid', ''],
				textposition: 'top center',
				textfont: { family: 'Inter', size: 9.5, color: '#0F172A' },
				line: { color: '#2563EB', width: 1.5, dash: 'dot' },
				marker: {
					size: 8,
					color: ['#CA8A04', '#475569', '#2563EB', '#CA8A04'],
					symbol: 'diamond',
					line: { color: '#FFFFFF', width: 1.2 }
				},
				hoverinfo: 'skip'
			});
		}

		const { xRange, yRange } = nphiRhobAxisRanges({
			fluidNphi: fluid[0],
			fluidRhob: fluid[1],
			minRhob,
			maxRhob: 2.95
		});
		const shapes: Record<string, any>[] = [];
		if (params.enableCoalFlagging) {
			shapes.push({
				type: 'rect',
				xref: 'x',
				yref: 'y',
				x0: params.coalNphiMin,
				x1: xRange[1],
				y0: yRange[1],
				y1: params.coalRhobMax,
				fillcolor: 'rgba(30, 41, 59, 0.06)',
				line: { color: '#334155', width: 1, dash: 'dash' }
			});
		}

		return {
			traces,
			layout: {
				autosize: true,
				paper_bgcolor: '#FFFFFF',
				plot_bgcolor: '#FFFFFF',
				dragmode: 'zoom',
				hovermode: 'closest',
				margin: { l: 54, r: 18, t: 20, b: 52 },
				legend: {
					orientation: 'h',
					x: 0,
					y: -0.14,
					xanchor: 'left',
					yanchor: 'top',
					font: { family: 'Inter', size: 9.5, color: '#334155' }
				},
				xaxis: {
					title: { text: 'NPHI (v/v)', font: { family: 'Inter', size: 11, color: '#334155' } },
					range: xRange,
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					tickfont: { family: 'JetBrains Mono', size: 9.5, color: '#64748B' }
				},
				yaxis: {
					title: {
						text: 'RHOB (g/cc)',
						font: { family: 'Inter', size: 11, color: '#334155' }
					},
					range: yRange,
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					tickfont: { family: 'JetBrains Mono', size: 9.5, color: '#64748B' }
				},
				shapes
			},
			trackCount: 1,
			hasCorrected,
			headerTracks: []
		};
	}

	// =========================================================================
	// DEPTH-TRACK MODES: `crossover`, `tracks`, `delta`
	// =========================================================================
	const yDisplay: Array<number | null> = [];
	const customIdx: Array<number | null> = [];
	const slotIndices: Array<number | null> = [];
	let prevIdx = -2;
	for (const idx of indices) {
		const dM = depthsMeters[idx];
		if (!isFiniteNum(dM)) continue;
		if (prevIdx !== -2 && idx !== prevIdx + 1) {
			yDisplay.push(null);
			customIdx.push(null);
			slotIndices.push(null);
		}
		yDisplay.push(toDisplayDepth(dM));
		customIdx.push(idx);
		slotIndices.push(idx);
		prevIdx = idx;
	}

	const mapSlots = (fn: (idx: number) => number | null): Array<number | null> =>
		slotIndices.map((idx) => (idx === null ? null : fn(idx)));

	const minDepth = yDisplay.reduce<number>(
		(acc, v) => (v !== null && v < acc ? v : acc),
		Number.POSITIVE_INFINITY
	);
	const maxDepth = yDisplay.reduce<number>(
		(acc, v) => (v !== null && v > acc ? v : acc),
		Number.NEGATIVE_INFINITY
	);
	const hasDepthSpan = Number.isFinite(minDepth) && Number.isFinite(maxDepth);
	if (!hasDepthSpan) {
		return {
			traces,
			layout: { autosize: true, paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF' },
			trackCount: 0,
			hasCorrected,
			headerTracks: []
		};
	}

	// Precompute slot-aligned derived series once
	const nphiRawSlot = mapSlots((idx) => {
		const v = rawNphiHit.values[idx];
		return isFiniteNum(v) ? v : null;
	});
	const rhobRawSlot = mapSlots((idx) => {
		const v = rawRhobHit.values[idx];
		return isFiniteNum(v) ? v : null;
	});
	const nphiHcSlot = mapSlots((idx) => {
		const c = nphiHcArr?.[idx];
		if (hasCorrected && isFiniteNum(c)) return c;
		const r = rawNphiHit.values[idx];
		return isFiniteNum(r) ? r : null;
	});
	const rhobHcSlot = mapSlots((idx) => {
		const c = rhobHcArr?.[idx];
		if (hasCorrected && isFiniteNum(c)) return c;
		const r = rawRhobHit.values[idx];
		return isFiniteNum(r) ? r : null;
	});

	const phiRawSlot = mapSlots((idx) => {
		const nr = rawNphiHit.values[idx];
		const rr = rawRhobHit.values[idx];
		if (!isFiniteNum(nr) || !isFiniteNum(rr)) return null;
		return ndTriangleCoords(nr, rr, sand, effClay, fluid)?.phi ?? null;
	});
	const phiHcSlot = mapSlots((idx) => {
		const nr = rawNphiHit.values[idx];
		const rr = rawRhobHit.values[idx];
		if (!isFiniteNum(nr) || !isFiniteNum(rr)) return null;
		const nh = hasCorrected && isFiniteNum(nphiHcArr?.[idx]) ? nphiHcArr![idx]! : nr;
		const rh = hasCorrected && isFiniteNum(rhobHcArr?.[idx]) ? rhobHcArr![idx]! : rr;
		return ndTriangleCoords(nh, rh, sand, effClay, fluid)?.phi ?? null;
	});
	const vshDnRawSlot = mapSlots((idx) => {
		const nr = rawNphiHit.values[idx];
		const rr = rawRhobHit.values[idx];
		if (!isFiniteNum(nr) || !isFiniteNum(rr)) return null;
		const c = ndTriangleCoords(nr, rr, sand, effClay, fluid);
		return c ? Math.max(-0.2, Math.min(1.2, c.vcl)) : null;
	});
	const vshDnHcSlot = mapSlots((idx) => {
		const nr = rawNphiHit.values[idx];
		const rr = rawRhobHit.values[idx];
		if (!isFiniteNum(nr) || !isFiniteNum(rr)) return null;
		const nh = hasCorrected && isFiniteNum(nphiHcArr?.[idx]) ? nphiHcArr![idx]! : nr;
		const rh = hasCorrected && isFiniteNum(rhobHcArr?.[idx]) ? rhobHcArr![idx]! : rr;
		const c = ndTriangleCoords(nh, rh, sand, effClay, fluid);
		return c ? Math.max(-0.2, Math.min(1.2, c.vcl)) : null;
	});

	// Track layout
	type TrackKey =
		| 'context'
		| 'driver'
		| 'xover_raw'
		| 'xover_hc'
		| 'nphi'
		| 'rhob'
		| 'impact'
		| 'dnphi'
		| 'drhob'
		| 'dimpact';

	const activeTracks: Array<{ key: TrackKey; weight: number }> =
		viewMode === 'crossover'
			? [
					{ key: 'context', weight: 0.9 },
					{ key: 'driver', weight: 1.0 },
					{ key: 'xover_raw', weight: 1.15 },
					{ key: 'xover_hc', weight: 1.15 },
					{ key: 'impact', weight: 1.0 }
				]
			: viewMode === 'tracks'
				? [
						{ key: 'context', weight: 0.9 },
						{ key: 'driver', weight: 1.0 },
						{ key: 'nphi', weight: 1.05 },
						{ key: 'rhob', weight: 1.05 },
						{ key: 'impact', weight: 1.0 }
					]
				: [
						{ key: 'context', weight: 0.9 },
						{ key: 'dnphi', weight: 1.05 },
						{ key: 'drhob', weight: 1.05 },
						{ key: 'dimpact', weight: 1.05 }
					];

	const trackCount = activeTracks.length;
	const gap = trackCount <= 4 ? 0.028 : 0.022;
	const usableWidth = Math.max(0.2, 1 - gap * (trackCount - 1));
	const totalWeight = activeTracks.reduce((acc, t) => acc + t.weight, 0);

	let cursor = 0;
	const domains: Array<[number, number]> = activeTracks.map((t, i) => {
		const w = (usableWidth * t.weight) / totalWeight;
		const start = Number(cursor.toFixed(4));
		const end = i === trackCount - 1 ? 1.0 : Number(Math.min(1, cursor + w).toFixed(4));
		cursor += w + gap;
		return [start, end];
	});

	const xRefFor = (ti: number) => (ti === 0 ? 'x' : `x${ti + 1}`);
	const xLayoutFor = (ti: number) => (ti === 0 ? 'xaxis' : `xaxis${ti + 1}`);
	// Secondary overlay axes start after primary track axes
	let nextExtraAxisIdx = trackCount + 1;
	const allocOverlayAxis = () => {
		const idx = nextExtraAxisIdx++;
		return { xref: `x${idx}`, layoutKey: `xaxis${idx}` };
	};

	const layout: Record<string, any> = {
		autosize: true,
		paper_bgcolor: '#FFFFFF',
		plot_bgcolor: '#FFFFFF',
		dragmode: 'pan',
		showlegend: false,
		margin: { l: TRACK_HEADER_MARGIN_L, r: TRACK_HEADER_MARGIN_R, t: 6, b: 24 },
		yaxis: {
			title: {
				text: `Depth (${depthUnit})`,
				standoff: 6,
				font: { family: 'Inter', size: 10, color: '#334155' }
			},
			autorange: 'reversed',
			automargin: false,
			fixedrange: false,
			showgrid: true,
			gridcolor: '#E2E8F0',
			zeroline: false,
			tickfont: { family: 'JetBrains Mono', size: 9.5, color: '#64748B' }
		},
		shapes: [] as Record<string, any>[]
	};
	const headerTracks: TrackHeaderSpec[] = [];

	// Self-contained closed polygon ribbon helpers (zero cross-gap chord artifacts)
	type RibbonSample = { low: number; high: number; y: number };

	const emitPolygonSubpaths = (
		xref: string,
		segments: RibbonSample[][],
		fillcolor: string,
		name?: string
	) => {
		const polyX: Array<number | null> = [];
		const polyY: Array<number | null> = [];
		for (const seg of segments) {
			if (seg.length < 2) continue;
			if (!seg.some((pt) => Math.abs(pt.high - pt.low) > 1e-9)) continue;
			let i = 0;
			while (i < seg.length) {
				if (Math.abs(seg[i].high - seg[i].low) <= 1e-12) {
					i++;
					continue;
				}
				const start = Math.max(0, i - 1);
				let j = i;
				while (j + 1 < seg.length && Math.abs(seg[j + 1].high - seg[j + 1].low) > 1e-12) {
					j++;
				}
				const end = Math.min(seg.length - 1, j + 1);
				if (end > start) {
					if (polyX.length > 0) {
						polyX.push(null);
						polyY.push(null);
					}
					for (let k = start; k <= end; k++) {
						polyX.push(seg[k].low);
						polyY.push(seg[k].y);
					}
					for (let k = end; k >= start; k--) {
						polyX.push(seg[k].high);
						polyY.push(seg[k].y);
					}
					polyX.push(seg[start].low);
					polyY.push(seg[start].y);
				}
				i = j + 1;
			}
		}
		if (polyX.length === 0) return;
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: name ?? 'Band',
			x: polyX,
			y: polyY,
			xaxis: xref,
			yaxis: 'y',
			fill: 'toself',
			fillcolor,
			line: { width: 0, color: 'rgba(0,0,0,0)', simplify: false },
			connectgaps: false,
			hoverinfo: 'skip',
			showlegend: Boolean(name)
		});
	};

	const addSignedRibbon = (
		xref: string,
		a: Array<number | null>,
		b: Array<number | null>,
		direction: 'a_gt_b' | 'b_gt_a',
		fillcolor: string,
		name?: string
	) => {
		const segments: RibbonSample[][] = [];
		let current: RibbonSample[] = [];
		const diff = (av: number, bv: number) => (direction === 'a_gt_b' ? av - bv : bv - av);
		const sample = (av: number, bv: number, yv: number): RibbonSample => {
			if (direction === 'a_gt_b') {
				return { low: bv, high: Math.max(av, bv), y: yv };
			}
			return { low: av, high: Math.max(av, bv), y: yv };
		};
		for (let i = 0; i < yDisplay.length; i++) {
			const av = a[i];
			const bv = b[i];
			const yv = yDisplay[i];
			if (av !== null && bv !== null && yv !== null) {
				if (current.length > 0) {
					const prevA = a[i - 1]!;
					const prevB = b[i - 1]!;
					const prevY = yDisplay[i - 1]!;
					const d0 = diff(prevA, prevB);
					const d1 = diff(av, bv);
					if ((d0 > 0 && d1 < 0) || (d0 < 0 && d1 > 0)) {
						const frac = d0 / (d0 - d1);
						const crossX = prevA + frac * (av - prevA);
						const crossY = prevY + frac * (yv - prevY);
						current.push({ low: crossX, high: crossX, y: crossY });
					}
				}
				current.push(sample(av, bv, yv));
			} else if (current.length > 0) {
				segments.push(current);
				current = [];
			}
		}
		if (current.length > 0) segments.push(current);
		emitPolygonSubpaths(xref, segments, fillcolor, name);
	};

	const addRefLine = (
		xref: string,
		xVal: number,
		color: string,
		dash: string = 'dot',
		width: number = 1
	) => {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			x: [xVal, xVal],
			y: [minDepth, maxDepth],
			xaxis: xref,
			yaxis: 'y',
			line: { color, width, dash },
			hoverinfo: 'skip',
			showlegend: false
		});
	};

	// Helper to emit vertical flag-band polygons (e.g. HC_FLAG, COAL, BADHOLE) on Track 1
	const addFlagBand = (
		xref: string,
		predicate: (idx: number) => boolean,
		x0: number,
		x1: number,
		fillcolor: string,
		name: string
	) => {
		const polyX: Array<number | null> = [];
		const polyY: Array<number | null> = [];
		let runStart: number | null = null;
		let runEnd: number | null = null;

		const flush = () => {
			if (runStart === null || runEnd === null) return;
			const yLo = runStart;
			const yHi = runEnd === runStart ? runEnd + 0.15 : runEnd;
			if (polyX.length > 0) {
				polyX.push(null);
				polyY.push(null);
			}
			polyX.push(x0, x1, x1, x0, x0);
			polyY.push(yLo, yLo, yHi, yHi, yLo);
			runStart = null;
			runEnd = null;
		};

		for (let i = 0; i < slotIndices.length; i++) {
			const idx = slotIndices[i];
			const yv = yDisplay[i];
			if (idx !== null && yv !== null && predicate(idx)) {
				if (runStart === null) runStart = yv;
				runEnd = yv;
			} else {
				flush();
			}
		}
		flush();
		if (polyX.length === 0) return;

		traces.push({
			type: 'scatter',
			mode: 'lines',
			name,
			x: polyX,
			y: polyY,
			xaxis: xref,
			yaxis: 'y',
			fill: 'toself',
			fillcolor,
			line: { width: 0, color: 'rgba(0,0,0,0)' },
			hoverinfo: 'skip',
			showlegend: true
		});
	};

	// Helper for compatible-scale NPHI + RHOB crossover track (Before or After)
	const buildCrossoverTrack = (
		ti: number,
		nphiSeries: Array<number | null>,
		rhobSeries: Array<number | null>,
		titleTop: string,
		titleBottom: string,
		showLegend: boolean
	) => {
		const xref = xRefFor(ti);
		const xLayoutKey = xLayoutFor(ti);
		const domain = domains[ti];

		const rhobMapped = rhobSeries.map((r) => (r !== null ? rhobToXoverNphi(r) : null));
		// On reversed axis [0.45 -> -0.15], larger x sits to the LEFT.
		// Gas crossover: RHOB reads low -> rhobMapped > nphi -> shaded gold/yellow.
		// Shale separation: NPHI reads high -> nphi > rhobMapped -> shaded light slate.
		addSignedRibbon(
			xref,
			rhobMapped,
			nphiSeries,
			'a_gt_b',
			'rgba(250, 204, 21, 0.45)',
			showLegend ? 'Gas Crossover' : undefined
		);
		addSignedRibbon(
			xref,
			nphiSeries,
			rhobMapped,
			'a_gt_b',
			'rgba(148, 163, 184, 0.22)',
			showLegend ? 'Shale Sep.' : undefined
		);

		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: showLegend ? 'NPHI' : 'NPHI_HC',
			x: nphiSeries,
			y: yDisplay,
			customdata: customIdx,
			xaxis: xref,
			yaxis: 'y',
			connectgaps: false,
			line: { color: '#2563EB', width: 1.5, dash: showLegend ? 'dot' : 'solid' },
			showlegend: showLegend,
			hovertemplate: `${showLegend ? 'NPHI (raw)' : 'NPHI_HC'}: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
		});

		const rhobText = rhobSeries.map((r) => (r !== null ? r.toFixed(3) : '—'));
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: showLegend ? 'RHOB' : 'RHOB_HC',
			x: rhobMapped,
			y: yDisplay,
			customdata: customIdx,
			text: rhobText,
			xaxis: xref,
			yaxis: 'y',
			connectgaps: false,
			line: { color: '#DC2626', width: 1.6, dash: showLegend ? 'dot' : 'solid' },
			showlegend: showLegend,
			hovertemplate: `${showLegend ? 'RHOB (raw)' : 'RHOB_HC'}: %{text} g/cc<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
		});

		layout[xLayoutKey] = {
			domain,
			anchor: 'y',
			side: 'bottom',
			range: [XOVER_NPHI_LEFT, XOVER_NPHI_RIGHT],
			showgrid: true,
			gridcolor: '#E2E8F0',
			zeroline: false,
			automargin: false,
			fixedrange: true,
			title: undefined,
			tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
		};

		// Secondary invisible overlay axis keeping true RHOB scale [1.95 -> 2.95] locked
		const bottomAx = allocOverlayAxis();
		traces.push({
			type: 'scatter',
			mode: 'lines',
			x: [XOVER_RHOB_LEFT, XOVER_RHOB_RIGHT],
			y: [minDepth, minDepth],
			xaxis: bottomAx.xref,
			yaxis: 'y',
			opacity: 0,
			hoverinfo: 'skip',
			showlegend: false
		});
		layout[bottomAx.layoutKey] = {
			overlaying: xref,
			anchor: 'y',
			side: 'bottom',
			range: [XOVER_RHOB_LEFT, XOVER_RHOB_RIGHT],
			showgrid: false,
			showticklabels: false,
			zeroline: false,
			automargin: false,
			fixedrange: true,
			title: undefined
		};

		headerTracks.push({
			key: showLegend ? 'xover_raw' : 'xover_hc',
			title: showLegend ? 'Before (Raw N–D)' : 'After (HC N–D)',
			leftLabel: String(XOVER_NPHI_LEFT),
			rightLabel: String(XOVER_NPHI_RIGHT),
			reversed: true,
			secondaryLeftLabel: String(XOVER_RHOB_LEFT),
			secondaryRightLabel: String(XOVER_RHOB_RIGHT),
			secondaryReversed: false,
			secondaryColor: '#DC2626',
			domain,
			items: [
				{
					traceName: showLegend ? 'NPHI' : 'NPHI_HC',
					label: showLegend ? 'NPHI' : 'NPHI_HC',
					title: titleTop,
					color: '#2563EB',
					kind: showLegend ? 'dotted' : 'solid',
					emphasized: !showLegend
				},
				{
					traceName: showLegend ? 'RHOB' : 'RHOB_HC',
					label: showLegend ? 'RHOB' : 'RHOB_HC',
					title: titleBottom,
					color: '#DC2626',
					kind: showLegend ? 'dotted' : 'solid',
					emphasized: !showLegend
				}
			]
		});
	};

	// Build each track
	activeTracks.forEach((track, ti) => {
		const xref = xRefFor(ti);
		const xLayoutKey = xLayoutFor(ti);
		const domain = domains[ti];

		if (track.key === 'context') {
			const useVsh = Boolean(vshGrArr);
			const xMax = useVsh ? 1.0 : 150.0;
			const flagSpan = xMax * 0.14;

			// Flag ribbons on right margin of Track 1 so curves stay readable
			addFlagBand(
				xref,
				(idx) => Boolean(flagArr && isFiniteNum(flagArr[idx]) && flagArr[idx]! >= 0.5),
				0,
				xMax,
				activeMode === 'den' ? 'rgba(245, 158, 11, 0.18)' : 'rgba(16, 185, 129, 0.18)',
				activeMode === 'den' ? 'DEN_CORR_FLAG' : 'HC_FLAG'
			);
			if (params.enableCoalFlagging && coalArr) {
				addFlagBand(
					xref,
					(idx) => Boolean(isFiniteNum(coalArr[idx]) && coalArr[idx]! >= 0.5),
					xMax - flagSpan,
					xMax,
					'rgba(30, 41, 59, 0.65)',
					'Coal (Skipped)'
				);
			}
			if (badholeArr) {
				addFlagBand(
					xref,
					(idx) =>
						Boolean(
							isFiniteNum(badholeArr[idx]) &&
								badholeArr[idx]! >= 0.5 &&
								!(params.enableCoalFlagging && coalArr && isFiniteNum(coalArr[idx]) && coalArr[idx]! >= 0.5)
						),
					xMax - flagSpan * 1.9,
					xMax - flagSpan * 1.05,
					'rgba(220, 38, 38, 0.48)',
					'Badhole'
				);
			}

			if (useVsh && vshGrArr) {
				const vshSlot = mapSlots((idx) => {
					const v = vshGrArr[idx];
					return isFiniteNum(v) ? Math.max(0, Math.min(1, v)) : null;
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'VSH_GR',
					x: vshSlot,
					y: yDisplay,
					customdata: customIdx,
					xaxis: xref,
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#15803D', width: 1.5 },
					hovertemplate: `VSH_GR: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
				});
				const cutoff =
					activeMode === 'hc' && params.hcCorrectionMethod === 'sxo_flushed_zone'
						? params.hcShaleCutoff
						: 0.5;
				addRefLine(xref, cutoff, '#64748B', 'dash', 1);
			} else if (grHit) {
				const grSlot = mapSlots((idx) => {
					const v = grHit.values[idx];
					return isFiniteNum(v) ? v : null;
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: grHit.name,
					x: grSlot,
					y: yDisplay,
					customdata: customIdx,
					xaxis: xref,
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#15803D', width: 1.5 },
					hovertemplate: `${grHit.name}: %{x:.1f} gAPI<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
				});
			}

			layout[xLayoutKey] = {
				domain,
				anchor: 'y',
				side: 'bottom',
				range: [0, xMax],
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: false,
				automargin: false,
				fixedrange: true,
				title: undefined,
				tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
			};
			headerTracks.push({
				key: 'context',
				title: useVsh ? 'VSH_GR · Flags' : `${grHit?.name ?? 'GR'} · Flags`,
				leftLabel: '0',
				rightLabel: String(xMax),
				domain,
				items: [
					...(useVsh
						? [{ traceName: 'VSH_GR', label: 'VSH_GR', title: 'Gamma-ray shale volume (v/v)', color: '#15803D', kind: 'solid' as const }]
						: grHit
							? [{ traceName: grHit.name, label: grHit.name, title: `${grHit.name} (gAPI)`, color: '#15803D', kind: 'solid' as const }]
							: [])
				]
			});
		} else if (track.key === 'driver') {
			if (showFluidProps) {
				if (hasDynamicFluid) {
					if (rhoHHit) {
						const rhoSlot = mapSlots((idx) => {
							const v = rhoHHit.values[idx];
							return isFiniteNum(v) ? v : null;
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${rhoHHit.name} (g/cc)`,
							x: rhoSlot,
							y: yDisplay,
							customdata: customIdx,
							xaxis: xref,
							yaxis: 'y',
							connectgaps: false,
							line: { color: '#7C3AED', width: 1.7 },
							hovertemplate: `${rhoHHit.name}: %{x:.3f} g/cc<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
						});
					}
					if (hiHHit) {
						const hiSlot = mapSlots((idx) => {
							const v = hiHHit.values[idx];
							return isFiniteNum(v) ? v : null;
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${hiHHit.name} (v/v)`,
							x: hiSlot,
							y: yDisplay,
							customdata: customIdx,
							xaxis: xref,
							yaxis: 'y',
							connectgaps: false,
							line: { color: '#0891B2', width: 1.55, dash: 'dash' },
							hovertemplate: `${hiHHit.name}: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
						});
					}
					if (rhoWHit) {
						const rwSlot = mapSlots((idx) => {
							const v = rhoWHit.values[idx];
							return isFiniteNum(v) ? v : null;
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'RHO_W (g/cc)',
							x: rwSlot,
							y: yDisplay,
							customdata: customIdx,
							xaxis: xref,
							yaxis: 'y',
							connectgaps: false,
							line: { color: '#2563EB', width: 1.15, dash: 'dot' },
							hovertemplate: `RHO_W: %{x:.3f} g/cc<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
						});
					}
				} else {
					// Constant-mode fluid property profiles so toggling ρ_hc · HI_hc always renders active inputs
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `ρ_hc = ${params.rhoHc.toFixed(2)} g/cc`,
						x: [params.rhoHc, params.rhoHc],
						y: [minDepth, maxDepth],
						xaxis: xref,
						yaxis: 'y',
						line: { color: '#7C3AED', width: 1.8 },
						hovertemplate: `ρ_hc (const): %{x:.3f} g/cc<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `HI_hc = ${params.hiHc.toFixed(2)} v/v`,
						x: [params.hiHc, params.hiHc],
						y: [minDepth, maxDepth],
						xaxis: xref,
						yaxis: 'y',
						line: { color: '#0891B2', width: 1.6, dash: 'dash' },
						hovertemplate: `HI_hc (const): %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `ρ_w = ${params.rhoWater.toFixed(2)} g/cc`,
						x: [params.rhoWater, params.rhoWater],
						y: [minDepth, maxDepth],
						xaxis: xref,
						yaxis: 'y',
						line: { color: '#2563EB', width: 1.15, dash: 'dot' },
						hovertemplate: `ρ_w (const): %{x:.3f} g/cc<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
					});
				}
				layout[xLayoutKey] = {
					domain,
					anchor: 'y',
					side: 'bottom',
					range: [0, 1.25],
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					automargin: false,
					fixedrange: true,
					title: undefined,
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
				};
				const fluidItems: TrackHeaderItem[] = hasDynamicFluid
					? [
							...(rhoHHit
								? [{ traceName: `${rhoHHit.name} (g/cc)`, label: 'ρ_hc', title: `${rhoHHit.name} (g/cc)`, color: '#7C3AED', kind: 'solid' as const }]
								: []),
							...(hiHHit
								? [{ traceName: `${hiHHit.name} (v/v)`, label: 'HI_hc', title: `${hiHHit.name} (v/v)`, color: '#0891B2', kind: 'dashed' as const }]
								: []),
							...(rhoWHit
								? [{ traceName: 'RHO_W (g/cc)', label: 'ρ_w', title: 'RHO_W (g/cc)', color: '#2563EB', kind: 'dotted' as const }]
								: [])
						]
					: [
							{ traceName: `ρ_hc = ${params.rhoHc.toFixed(2)} g/cc`, label: `ρ_hc ${params.rhoHc.toFixed(2)}`, color: '#7C3AED', kind: 'solid' },
							{ traceName: `HI_hc = ${params.hiHc.toFixed(2)} v/v`, label: `HI ${params.hiHc.toFixed(2)}`, color: '#0891B2', kind: 'dashed' },
							{ traceName: `ρ_w = ${params.rhoWater.toFixed(2)} g/cc`, label: `ρ_w ${params.rhoWater.toFixed(2)}`, color: '#2563EB', kind: 'dotted' }
						];
				headerTracks.push({
					key: 'driver',
					title: hasDynamicFluid ? 'Fluid (P–T)' : 'Fluid (Const)',
					leftLabel: '0',
					rightLabel: '1.25',
					domain,
					items: fluidItems
				});
			} else {
				let minPos = 0.2;
				let maxPos = 200;
				if (rxoHit) {
					const rxoSlot = mapSlots((idx) => {
						const v = rxoHit.values[idx];
						return isFiniteNum(v) && v > 0 ? v : null;
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: rxoHit.name,
						x: rxoSlot,
						y: yDisplay,
						customdata: customIdx,
						xaxis: xref,
						yaxis: 'y',
						connectgaps: false,
						line: { color: '#0D9488', width: 1.15, dash: 'dot' },
						hovertemplate: `${rxoHit.name}: %{x:.3g} Ω·m<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
					});
					for (const v of rxoSlot) {
						if (v !== null) {
							if (v < minPos) minPos = v;
							if (v > maxPos) maxPos = v;
						}
					}
				}
				if (rtHit) {
					const rtSlot = mapSlots((idx) => {
						const v = rtHit.values[idx];
						return isFiniteNum(v) && v > 0 ? v : null;
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: rtHit.name,
						x: rtSlot,
						y: yDisplay,
						customdata: customIdx,
						xaxis: xref,
						yaxis: 'y',
						connectgaps: false,
						line: { color: '#B91C1C', width: 1.6 },
						hovertemplate: `${rtHit.name}: %{x:.3g} Ω·m<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
					});
					for (const v of rtSlot) {
						if (v !== null) {
							if (v < minPos) minPos = v;
							if (v > maxPos) maxPos = v;
						}
					}
				}

				const logMin = Math.floor(Math.log10(Math.max(1e-2, minPos * 0.8)));
				const logMax = Math.ceil(Math.log10(Math.max(20, maxPos * 1.2)));
				layout[xLayoutKey] = {
					domain,
					anchor: 'y',
					side: 'bottom',
					type: 'log',
					range: [logMin, logMax],
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					automargin: false,
					fixedrange: true,
					title: undefined,
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
				};

				// Overlay SHC_INV (1 - Sxo) on secondary axis when available
				if (hasShcInv && shcInvArr) {
					const shiAx = allocOverlayAxis();
					const shiSlot = mapSlots((idx) => {
						const v = shcInvArr[idx];
						return isFiniteNum(v) ? Math.max(0, Math.min(1, v)) : null;
					});
					const zeroSlot = shiSlot.map((v) => (v !== null ? 0 : null));
					addSignedRibbon(
						shiAx.xref,
						shiSlot,
						zeroSlot,
						'a_gt_b',
						'rgba(16, 185, 129, 0.24)'
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'S_hi (1−Sxo)',
						x: shiSlot,
						y: yDisplay,
						customdata: customIdx,
						xaxis: shiAx.xref,
						yaxis: 'y',
						connectgaps: false,
						line: { color: '#059669', width: 1.45 },
						hovertemplate: `S_hi (1−Sxo): %{x:.2f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
					});
					layout[shiAx.layoutKey] = {
						overlaying: xref,
						anchor: 'y',
						side: 'bottom',
						range: [0, 1],
						showgrid: false,
						showticklabels: false,
						zeroline: false,
						automargin: false,
						fixedrange: true,
						title: undefined
					};
				}

				const resItems: TrackHeaderItem[] = [
					...(rtHit
						? [{ traceName: rtHit.name, label: rtHit.name, title: `${rtHit.name} (Ω·m)`, color: '#B91C1C', kind: 'solid' as const }]
						: []),
					...(rxoHit
						? [{ traceName: rxoHit.name, label: rxoHit.name, title: `${rxoHit.name} (Ω·m)`, color: '#0D9488', kind: 'dotted' as const }]
						: []),
					...(hasShcInv && shcInvArr
						? [{ traceName: 'S_hi (1−Sxo)', label: 'S_hi', title: 'Flushed-zone hydrocarbon saturation (1 − Sxo)', color: '#059669', kind: 'solid' as const }]
						: [])
				];
				headerTracks.push({
					key: 'driver',
					title: hasShcInv ? 'Rt · S_hi' : 'Resistivity (Ω·m)',
					leftLabel: formatTrackLogTick(logMin),
					rightLabel: formatTrackLogTick(logMax),
					secondaryLeftLabel: hasShcInv && shcInvArr ? '0' : undefined,
					secondaryRightLabel: hasShcInv && shcInvArr ? '1' : undefined,
					secondaryColor: hasShcInv && shcInvArr ? '#059669' : undefined,
					domain,
					items: resItems
				});
			}
		} else if (track.key === 'xover_raw') {
			buildCrossoverTrack(
				ti,
				nphiRawSlot,
				rhobRawSlot,
				`Before: ${rawNphiHit.name} (v/v)`,
				`${rawRhobHit.name} (g/cc)`,
				true
			);
		} else if (track.key === 'xover_hc') {
			buildCrossoverTrack(
				ti,
				nphiHcSlot,
				rhobHcSlot,
				'After: NPHI_HC (v/v)',
				'RHOB_HC (g/cc)',
				false
			);
		} else if (track.key === 'nphi') {
			addSignedRibbon(
				xref,
				nphiHcSlot,
				nphiRawSlot,
				'a_gt_b',
				'rgba(16, 185, 129, 0.30)',
				'+Δ (Restore)'
			);
			addSignedRibbon(
				xref,
				nphiRawSlot,
				nphiHcSlot,
				'a_gt_b',
				'rgba(239, 68, 68, 0.28)',
				'−Δ Shift'
			);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `${rawNphiHit.name} (raw)`,
				x: nphiRawSlot,
				y: yDisplay,
				customdata: customIdx,
				xaxis: xref,
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#64748B', width: 1.15, dash: 'dot' },
				hovertemplate: `${rawNphiHit.name}: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI_HC',
				x: nphiHcSlot,
				y: yDisplay,
				customdata: customIdx,
				xaxis: xref,
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#2563EB', width: 1.7 },
				hovertemplate: `NPHI_HC: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
			layout[xLayoutKey] = {
				domain,
				anchor: 'y',
				side: 'bottom',
				range: [0.45, -0.05],
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: false,
				automargin: false,
				fixedrange: true,
				title: undefined,
				tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
			};
			headerTracks.push({
				key: 'nphi',
				title: 'NPHI (v/v)',
				leftLabel: '0.45',
				rightLabel: '-0.05',
				reversed: true,
				domain,
				items: [
					{ traceName: `${rawNphiHit.name} (raw)`, label: 'Raw', color: '#64748B', kind: 'dotted' },
					{ traceName: 'NPHI_HC', label: 'NPHI_HC', color: '#2563EB', kind: 'solid', emphasized: true }
				]
			});
		} else if (track.key === 'rhob') {
			addSignedRibbon(xref, rhobHcSlot, rhobRawSlot, 'a_gt_b', 'rgba(16, 185, 129, 0.30)');
			addSignedRibbon(xref, rhobRawSlot, rhobHcSlot, 'a_gt_b', 'rgba(239, 68, 68, 0.28)');
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `${rawRhobHit.name} (raw)`,
				x: rhobRawSlot,
				y: yDisplay,
				customdata: customIdx,
				xaxis: xref,
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#64748B', width: 1.15, dash: 'dot' },
				showlegend: false,
				hovertemplate: `${rawRhobHit.name}: %{x:.3f} g/cc<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB_HC',
				x: rhobHcSlot,
				y: yDisplay,
				customdata: customIdx,
				xaxis: xref,
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#DC2626', width: 1.7 },
				hovertemplate: `RHOB_HC: %{x:.3f} g/cc<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
			layout[xLayoutKey] = {
				domain,
				anchor: 'y',
				side: 'bottom',
				range: [1.95, 2.95],
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: false,
				automargin: false,
				fixedrange: true,
				title: undefined,
				tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
			};
			headerTracks.push({
				key: 'rhob',
				title: 'RHOB (g/cc)',
				leftLabel: '1.95',
				rightLabel: '2.95',
				domain,
				items: [
					{ traceName: `${rawRhobHit.name} (raw)`, label: 'Raw', color: '#64748B', kind: 'dotted' },
					{ traceName: 'RHOB_HC', label: 'RHOB_HC', color: '#DC2626', kind: 'solid', emphasized: true }
				]
			});
		} else if (track.key === 'impact') {
			if (impactTrack === 'vsh') {
				if (vshGrArr) {
					const vshGrSlot = mapSlots((idx) => {
						const v = vshGrArr[idx];
						return isFiniteNum(v) ? Math.max(0, Math.min(1, v)) : null;
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'VSH_GR (target)',
						x: vshGrSlot,
						y: yDisplay,
						customdata: customIdx,
						xaxis: xref,
						yaxis: 'y',
						connectgaps: false,
						line: { color: '#15803D', width: 1.4, dash: 'dash' },
						showlegend: false,
						hovertemplate: `VSH_GR: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
					});
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'VSH_DN (raw)',
					x: vshDnRawSlot,
					y: yDisplay,
					customdata: customIdx,
					xaxis: xref,
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#94A3B8', width: 1.15, dash: 'dot' },
					hovertemplate: `VSH_DN raw: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'VSH_DN (HC)',
					x: vshDnHcSlot,
					y: yDisplay,
					customdata: customIdx,
					xaxis: xref,
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#EA580C', width: 1.7 },
					hovertemplate: `VSH_DN HC: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
				});
				layout[xLayoutKey] = {
					domain,
					anchor: 'y',
					side: 'bottom',
					range: [0, 1],
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					automargin: false,
					fixedrange: true,
					title: undefined,
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
				};
				headerTracks.push({
					key: 'impact',
					title: 'VSH_DN vs VSH_GR',
					leftLabel: '0',
					rightLabel: '1',
					domain,
					items: [
						...(vshGrArr
							? [{ traceName: 'VSH_GR (target)', label: 'VSH_GR', color: '#15803D', kind: 'dashed' as const }]
							: []),
						{ traceName: 'VSH_DN (raw)', label: 'Raw', color: '#94A3B8', kind: 'dotted' },
						{ traceName: 'VSH_DN (HC)', label: 'HC', color: '#EA580C', kind: 'solid', emphasized: true }
					]
				});
			} else {
				// PHIT Raw vs. PHIT HC + Core CPORE dots
				addSignedRibbon(
					xref,
					phiRawSlot,
					phiHcSlot,
					'a_gt_b',
					'rgba(59, 130, 246, 0.25)',
					'Φ Reduction'
				);
				addSignedRibbon(xref, phiHcSlot, phiRawSlot, 'a_gt_b', 'rgba(245, 158, 11, 0.25)');
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PHIT (raw)',
					x: phiRawSlot,
					y: yDisplay,
					customdata: customIdx,
					xaxis: xref,
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#64748B', width: 1.15, dash: 'dot' },
					hovertemplate: `PHIT raw: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PHIT (HC)',
					x: phiHcSlot,
					y: yDisplay,
					customdata: customIdx,
					xaxis: xref,
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#0F766E', width: 1.7 },
					hovertemplate: `PHIT HC: %{x:.3f} v/v<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
				});
				const corePts = resolveDiscreteCorePorosity(depthsMeters, indices, curves, coreSamples);
				if (corePts.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `CPORE (${corePts.length})`,
						x: corePts.map((p) => p.cpore),
						y: corePts.map((p) => toDisplayDepth(p.depthM)),
						customdata: corePts.map((p) => p.idx),
						text: corePts.map((p) => (p.label ? ` · ${p.label}` : '')),
						xaxis: xref,
						yaxis: 'y',
						marker: {
							size: 6,
							color: '#1E293B',
							symbol: 'circle',
							line: { color: '#FFFFFF', width: 1 }
						},
						hovertemplate: `CPORE: %{x:.3f} v/v%{text}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
					});
				}
				layout[xLayoutKey] = {
					domain,
					anchor: 'y',
					side: 'bottom',
					range: [0.45, 0],
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					automargin: false,
					fixedrange: true,
					title: undefined,
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
				};
				headerTracks.push({
					key: 'impact',
					title: corePts.length > 0 ? 'PHIT · CPORE (v/v)' : 'PHIT Impact (v/v)',
					leftLabel: '0.45',
					rightLabel: '0',
					reversed: true,
					domain,
					items: [
						{ traceName: 'PHIT (raw)', label: 'Raw', color: '#64748B', kind: 'dotted' },
						{ traceName: 'PHIT (HC)', label: 'HC', color: '#0F766E', kind: 'solid', emphasized: true },
						...(corePts.length > 0
							? [{ traceName: `CPORE (${corePts.length})`, label: 'CPORE', color: '#1E293B', kind: 'marker' as const }]
							: [])
					]
				});
			}
		} else if (track.key === 'dnphi' || track.key === 'drhob' || track.key === 'dimpact') {
			const zeroSlot = yDisplay.map((y) => (y !== null ? 0 : null));
			let deltaSlot: Array<number | null>;
			let label: string;
			let unit: string;
			let color: string;
			let tol: number;

			if (track.key === 'dnphi') {
				deltaSlot = slotIndices.map((idx, i) => {
					if (idx === null) return null;
					const r = nphiRawSlot[i];
					const c = nphiHcSlot[i];
					return r !== null && c !== null ? c - r : null;
				});
				label = 'ΔNPHI (v/v)';
				unit = 'v/v';
				color = '#2563EB';
				tol = 0.01;
			} else if (track.key === 'drhob') {
				deltaSlot = slotIndices.map((idx, i) => {
					if (idx === null) return null;
					const r = rhobRawSlot[i];
					const c = rhobHcSlot[i];
					return r !== null && c !== null ? c - r : null;
				});
				label = 'ΔRHOB (g/cc)';
				unit = 'g/cc';
				color = '#DC2626';
				tol = 0.01;
			} else if (impactTrack === 'vsh' && vshGrArr) {
				deltaSlot = slotIndices.map((idx, i) => {
					if (idx === null) return null;
					const vd = vshDnHcSlot[i];
					const vg = vshGrArr[idx];
					return vd !== null && isFiniteNum(vg) ? vd - vg : null;
				});
				label = 'VSH_DN(HC) − VSH_GR';
				unit = 'v/v';
				color = '#EA580C';
				tol = 0.05;
			} else {
				deltaSlot = slotIndices.map((idx, i) => {
					if (idx === null) return null;
					const pr = phiRawSlot[i];
					const ph = phiHcSlot[i];
					return pr !== null && ph !== null ? ph - pr : null;
				});
				label = 'ΔPHIT (v/v)';
				unit = 'v/v';
				color = '#0F766E';
				tol = 0.01;
			}

			addSignedRibbon(
				xref,
				deltaSlot,
				zeroSlot,
				'a_gt_b',
				'rgba(16, 185, 129, 0.28)',
				track.key === 'dnphi' ? '+Δ' : undefined
			);
			addSignedRibbon(
				xref,
				zeroSlot,
				deltaSlot,
				'a_gt_b',
				'rgba(239, 68, 68, 0.26)',
				track.key === 'dnphi' ? '−Δ' : undefined
			);
			addRefLine(xref, 0, '#475569', 'solid', 1);
			addRefLine(xref, tol, '#94A3B8', 'dot', 0.9);
			addRefLine(xref, -tol, '#94A3B8', 'dot', 0.9);

			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: label,
				x: deltaSlot,
				y: yDisplay,
				customdata: customIdx,
				xaxis: xref,
				yaxis: 'y',
				connectgaps: false,
				line: { color, width: 1.55 },
				hovertemplate: `${label}: %{x:+.4f} ${unit}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});

			let maxAbs = tol * 3;
			for (const v of deltaSlot) {
				if (v !== null && Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
			}
			const span = Number((maxAbs * 1.15).toFixed(3));
			layout[xLayoutKey] = {
				domain,
				anchor: 'y',
				side: 'bottom',
				range: [-span, span],
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: false,
				automargin: false,
				fixedrange: true,
				title: undefined,
				tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
			};
			headerTracks.push({
				key: track.key,
				title: label,
				leftLabel: `-${span}`,
				rightLabel: `+${span}`,
				domain,
				items: [
					{ traceName: label, label: label.split(' ')[0], title: label, color, kind: 'solid', emphasized: true }
				]
			});
		}
	});

	return { traces, layout, trackCount, hasCorrected, headerTracks };
}
