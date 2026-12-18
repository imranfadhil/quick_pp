/**
 * Badhole Bulk Density (RHOB) & Neutron Porosity (NPHI) Reconstruction QC multi-view plot builder
 * and summary helpers.
 *
 * Provides four focused diagnostic views:
 * - `depth`: 4- or 5-track depth strip (Borehole/Guards · Predictors · RHOB Raw/Syn/Reconstructed ·
 *   [optional NPHI Raw/Syn/Reconstructed] · Impact PHID or ΔRHOB).
 * - `parity`: 2D Good-Hole Blind Parity crossplot (Measured vs. Synthetic for RHOB or NPHI colored
 *   by GR, with badhole points overlaid to illustrate washout recovery).
 * - `residuals`: Dual-panel residual diagnostics (Zero-centered residual & badhole recovery vs.
 *   Depth, plus Δ recovery vs. DCALI washout scaling or good-hole residual distribution).
 * - `xplot`: 2D NPHI–RHOB Badhole Recovery Crossplot showing washed-out points migrating back onto
 *   the good-hole cloud and active matrix–clay–water triangle via shift vectors.
 */

import { depthFromMeters, type DepthUnit } from './depthUnits.ts';
import { computeAgreementStats } from './coreParityMetrics.ts';
import { findNearestLogIndex } from './corePlugMerge.ts';
import {
	TRACK_HEADER_MARGIN_L,
	TRACK_HEADER_MARGIN_R,
	type TrackHeaderItem,
	type TrackHeaderSpec
} from './trackHeader.ts';

export type RhobReconQcViewMode = 'depth' | 'parity' | 'residuals' | 'xplot';
export type RhobReconQcImpactTrack = 'phit' | 'delta';
export type RhobReconQcDepthTrackGroup = 'nuclear' | 'sonic';
export type RhobReconQcCurveMode = 'rhob' | 'nphi' | 'dtc' | 'dts';

export interface RhobReconQcParamsInput {
	method: string;
	methodUsed?: string;
	predictorsUsed?: string[];
	nphiMethodUsed?: string;
	nphiPredictorsUsed?: string[];
	nphiScope?: string;
	dtcMethodUsed?: string;
	dtcPredictorsUsed?: string[];
	dtcScope?: string;
	dtsMethodUsed?: string;
	dtsPredictorsUsed?: string[];
	dtsScope?: string;
	rhoMa: number;
	rhoFl: number;
	drySandPoint?: [number, number];
	dryClayPoint?: [number, number];
	fluidPoint?: [number, number];
	useEnvCorrected?: boolean;
	useEnhancedLogs?: boolean;
	useImputedLogs?: boolean;
	bitsizeDefault?: number;
}

export interface RhobReconQcCoreSample {
	depth?: number | null;
	porosity?: number | null;
	CPORE?: number | null;
	poro?: number | null;
	sample?: string | null;
	sample_id?: string | null;
}

export interface RhobReconQcAssertion {
	id: string;
	label: string;
	status: 'pass' | 'warn' | 'fail';
	detail: string;
}

export interface RhobReconQcSummary {
	totalSamples: number;
	hasReconstructed: boolean;
	hasSynthetic: boolean;
	methodUsed: string | null;
	predictorsUsed: string[];
	goodHoleHcExcluded: number;
	badholeCount: number;
	coalCount: number;
	reconstructedCount: number;
	reconstructedPct: number;
	goodHoleCount: number;
	goodHoleRmse: number | null;
	goodHoleMae: number | null;
	goodHoleR2: number | null;
	goodHoleCcc: number | null;
	goodHolePearsonR: number | null;
	goodHoleStd: number | null;
	goodHoleBias: number | null;
	meanDrhob: number | null;
	meanAbsDrhob: number | null;
	p95AbsDrhob: number | null;
	meanDphit: number | null;
	coreCount: number;
	coreRmseRaw: number | null;
	coreRmseRecon: number | null;
	hasNphiReconstructed: boolean;
	hasNphiSynthetic: boolean;
	nphiMethodUsed: string | null;
	nphiReconstructedCount: number;
	nphiGoodHoleRmse: number | null;
	nphiGoodHoleR2: number | null;
	nphiGoodHoleCcc: number | null;
	nphiGoodHolePearsonR: number | null;
	nphiGoodHoleStd: number | null;
	nphiGoodHoleBias: number | null;
	meanDnphi: number | null;
	vshDnVsGrMedianAbs: number | null;
	hasRawDtc: boolean;
	hasRawDts: boolean;
	dtcScope: string | null;
	dtsScope: string | null;
	hasDtcReconstructed: boolean;
	hasDtcSynthetic: boolean;
	dtcMethodUsed: string | null;
	dtcReconstructedCount: number;
	dtcGoodHoleRmse: number | null;
	dtcGoodHoleR2: number | null;
	dtcGoodHoleCcc: number | null;
	meanDdtc: number | null;
	dtcUnit: string;
	hasDtsReconstructed: boolean;
	hasDtsSynthetic: boolean;
	dtsMethodUsed: string | null;
	dtsReconstructedCount: number;
	dtsGoodHoleRmse: number | null;
	dtsGoodHoleR2: number | null;
	dtsGoodHoleCcc: number | null;
	meanDdts: number | null;
	dtsUnit: string;
	vpVsInvalidAfterCount: number;
	assertions: RhobReconQcAssertion[];
	passCount: number;
	warnCount: number;
	failCount: number;
}

type CurveMap = Record<string, Array<number | null> | undefined>;

function isNum(v: unknown): v is number {
	return typeof v === 'number' && Number.isFinite(v);
}

function firstCurve(
	curves: CurveMap,
	names: readonly string[]
): { name: string; values: Array<number | null> } | null {
	for (const name of names) {
		const arr = curves[name];
		if (arr && arr.some((v) => isNum(v))) {
			return { name, values: arr };
		}
	}
	return null;
}

function resolveRawRhob(
	curves: CurveMap,
	params: RhobReconQcParamsInput
): { name: string; values: Array<number | null> } | null {
	const order: string[] = [];
	if (params.useEnhancedLogs) order.push('RHOB_ENH');
	if (params.useEnvCorrected) order.push('RHOB_ENV_CORR');
	if (params.useImputedLogs) order.push('RHOB_IMP');
	order.push('RHOB', 'RHOZ', 'DEN', 'ZDEN');
	return firstCurve(curves, order);
}

function resolveRawNphi(
	curves: CurveMap,
	params: RhobReconQcParamsInput
): { name: string; values: Array<number | null> } | null {
	const order: string[] = [];
	if (params.useEnhancedLogs) order.push('NPHI_ENH');
	if (params.useEnvCorrected) order.push('NPHI_ENV_CORR');
	if (params.useImputedLogs) order.push('NPHI_IMP');
	order.push('NPHI', 'TNPH', 'NPOR', 'CNCF', 'NEU');
	return firstCurve(curves, order);
}

function percentile(values: number[], p: number): number | null {
	if (values.length === 0) return null;
	const sorted = [...values].sort((a, b) => a - b);
	const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * (sorted.length - 1))));
	return sorted[idx];
}

function buildFlagIntervals(
	depths: Array<number | null>,
	flags: boolean[]
): Array<[number, number]> {
	const spans: Array<[number, number]> = [];
	let start: number | null = null;
	let prev: number | null = null;
	for (let i = 0; i < flags.length; i++) {
		const d = depths[i];
		if (!isNum(d)) continue;
		if (flags[i]) {
			if (start === null) start = d;
			prev = d;
		} else if (start !== null && prev !== null) {
			const pad = spans.length === 0 && start === prev ? 0.15 : 0;
			spans.push([start - pad, prev + pad]);
			start = null;
			prev = null;
		}
	}
	if (start !== null && prev !== null) {
		const pad = start === prev ? 0.15 : 0;
		spans.push([start - pad, prev + pad]);
	}
	return spans;
}

function extractCorePoints(
	coreSamples: RhobReconQcCoreSample[] | undefined,
	curves: CurveMap,
	depthsMeters: Array<number | null>,
	indices: number[]
): Array<{ depthM: number; poro: number; label: string }> {
	const out: Array<{ depthM: number; poro: number; label: string }> = [];
	const coveredIdx = new Set<number>();
	if (coreSamples && coreSamples.length > 0) {
		for (const s of coreSamples) {
			const d = s.depth;
			const rawP = s.porosity ?? s.CPORE ?? s.poro;
			if (!isNum(d) || !isNum(rawP)) continue;
			const poro = rawP > 1.0 ? rawP / 100.0 : rawP;
			if (poro < 0 || poro > 0.65) continue;
			const { idx } = findNearestLogIndex(depthsMeters, d, 0.5);
			if (idx >= 0) coveredIdx.add(idx);
			out.push({
				depthM: d,
				poro,
				label: String(s.sample ?? s.sample_id ?? 'Core')
			});
		}
	}
	const cpore = firstCurve(curves, ['CPORE', 'KPORE']);
	if (cpore) {
		for (const idx of indices) {
			if (coveredIdx.has(idx)) continue;
			const d = depthsMeters[idx];
			const rawP = cpore.values[idx];
			if (!isNum(d) || !isNum(rawP)) continue;
			const poro = rawP > 1.0 ? rawP / 100.0 : rawP;
			if (poro < 0 || poro > 0.65) continue;
			out.push({ depthM: d, poro, label: cpore.name });
		}
	}
	return out;
}

function calcApparentPhid(rhob: number, rhoMa: number, rhoFl: number): number {
	const denom = rhoMa - rhoFl;
	if (Math.abs(denom) < 1e-6) return 0;
	return Math.max(0, Math.min(0.65, (rhoMa - rhob) / denom));
}

export function computeRhobReconQcSummary(
	curves: CurveMap,
	depthsMeters: Array<number | null>,
	indices: number[],
	params: RhobReconQcParamsInput,
	coreSamples?: RhobReconQcCoreSample[]
): RhobReconQcSummary {
	const rhobRawInfo = resolveRawRhob(curves, params);
	const rhobRaw = rhobRawInfo?.values ?? [];
	const rhobCorr = curves['RHOB_DEN_CORR'];
	const rhobSyn = curves['RHOB_SYN'];
	const denFlag = curves['DEN_CORR_FLAG'];
	const nphiRawInfo = resolveRawNphi(curves, params);
	const nphiRaw = nphiRawInfo?.values ?? [];
	const nphiCorr = curves['NPHI_NEU_CORR'];
	const nphiSyn = curves['NPHI_SYN'];
	const neuFlag = curves['NEU_CORR_FLAG'];
	const dtcRawInfo = firstCurve(curves, ['DTC', 'DT', 'DTCO', 'AC']);
	const dtcRaw = dtcRawInfo?.values ?? [];
	const dtcCorr = curves['DTC_CORR'];
	const dtcSyn = curves['DTC_SYN'];
	const dtcFlag = curves['DTC_CORR_FLAG'];
	const dtsRawInfo = firstCurve(curves, ['DTS', 'DTSM', 'DT4S', 'DTSH']);
	const dtsRaw = dtsRawInfo?.values ?? [];
	const dtsCorr = curves['DTS_CORR'];
	const dtsSyn = curves['DTS_SYN'];
	const dtsFlag = curves['DTS_CORR_FLAG'];
	const vshGrCurve = curves['VSH_GR'];
	const badhole =
		curves['BADHOLE'] ?? curves['BAD_HOLE'] ?? curves['BAD_HOLE_FLAG'] ?? [];
	const coal = curves['COAL_FLAG'] ?? curves['VCOAL'] ?? [];
	const dcali = curves['DCALI'];
	const cali = curves['CALI'];
	const bs = curves['BS'];
	const rt = firstCurve(curves, ['RT', 'RD', 'RDEP', 'LLD', 'ILD', 'RESD', 'AT90'])?.values;
	const rhomCurve = curves['RHOM'];
	const rhoFlCurve = curves['RHO_FL'];
	const hcFlag = curves['HC_FLAG'];
	const effectiveMethod = params.methodUsed || params.method;

	const hasReconstructed = Boolean(
		rhobCorr && rhobCorr.some((v) => isNum(v)) && denFlag && denFlag.some((v) => isNum(v))
	);
	const hasSynthetic = Boolean(rhobSyn && rhobSyn.some((v) => isNum(v)));
	const hasNphiReconstructed = Boolean(
		nphiCorr && nphiCorr.some((v) => isNum(v)) && neuFlag && neuFlag.some((v) => isNum(v) && v >= 0.5)
	);
	const hasNphiSynthetic = Boolean(nphiSyn && nphiSyn.some((v) => isNum(v)));
	const hasDtcReconstructed = Boolean(
		dtcCorr && dtcCorr.some((v) => isNum(v)) && dtcFlag && dtcFlag.some((v) => isNum(v) && v >= 0.5)
	);
	const hasDtcSynthetic = Boolean(dtcSyn && dtcSyn.some((v) => isNum(v)));
	const hasDtsReconstructed = Boolean(
		dtsCorr && dtsCorr.some((v) => isNum(v)) && dtsFlag && dtsFlag.some((v) => isNum(v) && v >= 0.5)
	);
	const hasDtsSynthetic = Boolean(dtsSyn && dtsSyn.some((v) => isNum(v)));

	let totalSamples = 0;
	let badholeCount = 0;
	let coalCount = 0;
	let reconstructedCount = 0;
	let goodHoleCount = 0;
	let coalOverwrittenCount = 0;
	let gaugeModifiedCount = 0;
	let oobCount = 0;
	let washoutDeltaSum = 0;
	let washoutDeltaCount = 0;
	let hcWashoutRiskCount = 0;

	const ghAllErrs: number[] = [];
	const ghAllTrues: number[] = [];
	const ghNonHcErrs: number[] = [];
	const ghNonHcTrues: number[] = [];
	const drhobVals: number[] = [];
	const absDrhobVals: number[] = [];
	const dphitVals: number[] = [];
	const rtGoodVals: number[] = [];

	// Precompute median good-hole RT for HC-in-badhole check
	if (rt) {
		for (const idx of indices) {
			const isBh = isNum(badhole[idx]) && badhole[idx]! >= 0.5;
			const isCoal = isNum(coal[idx]) && coal[idx]! >= 0.5;
			const rv = rt[idx];
			if (!isBh && !isCoal && isNum(rv) && rv > 0) rtGoodVals.push(rv);
		}
	}
	const medRtGood = percentile(rtGoodVals, 50);

	for (const idx of indices) {
		const rRaw = rhobRaw[idx];
		const rCorr = rhobCorr?.[idx];
		const rSyn = rhobSyn?.[idx];
		const dFlag = isNum(denFlag?.[idx]) && denFlag![idx]! >= 0.5;
		const isBh = isNum(badhole[idx]) && badhole[idx]! >= 0.5;
		const isCoal = isNum(coal[idx]) && coal[idx]! >= 0.5;

		if (isNum(rRaw) || isNum(rCorr)) totalSamples++;
		if (isBh) badholeCount++;
		if (isCoal) coalCount++;
		if (dFlag && isNum(rCorr)) reconstructedCount++;
		if (dFlag && isCoal) coalOverwrittenCount++;

		const rhoMa = isNum(rhomCurve?.[idx]) ? rhomCurve![idx]! : params.rhoMa;
		const rhoFl = isNum(rhoFlCurve?.[idx]) ? rhoFlCurve![idx]! : params.rhoFl;

		// Gauge-hole preservation check
		if (!isBh && isNum(rRaw) && isNum(rCorr)) {
			if (Math.abs(rCorr - rRaw) > 0.002) {
				gaugeModifiedCount++;
			}
		}

		// Good-hole blind validation (RHOB_SYN vs measured RHOB)
		if (!isBh && !isCoal && isNum(rRaw) && rRaw >= 1.7 && rRaw <= 3.05) {
			goodHoleCount++;
			if (isNum(rSyn)) {
				const err = rSyn - rRaw;
				ghAllErrs.push(err);
				ghAllTrues.push(rRaw);
				const isHc = isNum(hcFlag?.[idx]) && hcFlag![idx]! >= 0.5;
				if (!isHc) {
					ghNonHcErrs.push(err);
					ghNonHcTrues.push(rRaw);
				}
			}
		}

		// Reconstructed badhole stats
		if (dFlag && isNum(rCorr)) {
			if (rCorr < 1.65 || rCorr > 2.98) oobCount++;
			if (isNum(rRaw)) {
				const dr = rCorr - rRaw;
				drhobVals.push(dr);
				absDrhobVals.push(Math.abs(dr));
				const phiRaw = calcApparentPhid(rRaw, rhoMa, rhoFl);
				const phiRec = calcApparentPhid(rCorr, rhoMa, rhoFl);
				dphitVals.push(phiRec - phiRaw);

				const dc = isNum(dcali?.[idx])
					? dcali![idx]!
					: isNum(cali?.[idx]) && isNum(bs?.[idx])
						? cali![idx]! - bs![idx]!
						: null;
				if (dc !== null && dc >= 2.0) {
					washoutDeltaSum += dr;
					washoutDeltaCount++;
				}
				if (
					effectiveMethod === 'den_correction' &&
					((dc !== null && dc > 4.0) ||
						(medRtGood !== null && isNum(rt?.[idx]) && rt![idx]! >= Math.max(10, 3 * medRtGood)))
				) {
					hcWashoutRiskCount++;
				}
			}
		}
	}

	const useNonHcBlind =
		effectiveMethod === 'den_correction' &&
		ghNonHcErrs.length >= 5 &&
		ghNonHcErrs.length < ghAllErrs.length;
	const ghErrs = useNonHcBlind ? ghNonHcErrs : ghAllErrs;
	const ghTrues = useNonHcBlind ? ghNonHcTrues : ghAllTrues;
	const goodHoleHcExcluded = useNonHcBlind ? ghAllErrs.length - ghNonHcErrs.length : 0;

	let goodHoleRmse: number | null = null;
	let goodHoleMae: number | null = null;
	let goodHoleR2: number | null = null;
	let goodHoleCcc: number | null = null;
	let goodHolePearsonR: number | null = null;
	let goodHoleStd: number | null = null;
	let goodHoleBias: number | null = null;
	if (ghErrs.length > 0) {
		const n = ghErrs.length;
		const sumSq = ghErrs.reduce((acc, e) => acc + e * e, 0);
		goodHoleRmse = Math.sqrt(sumSq / n);
		goodHoleMae = ghErrs.reduce((acc, e) => acc + Math.abs(e), 0) / n;
		goodHoleBias = ghErrs.reduce((acc, e) => acc + e, 0) / n;
		if (n > 1) {
			const ghPreds = ghTrues.map((y, i) => y + ghErrs[i]);
			const ag = computeAgreementStats(ghTrues, ghPreds);
			goodHoleR2 = ag.r2;
			goodHoleCcc = ag.ccc;
			goodHolePearsonR = ag.pearson_r;
			goodHoleStd = ag.stdX;
		}
	}

	const meanDrhob =
		drhobVals.length > 0 ? drhobVals.reduce((a, b) => a + b, 0) / drhobVals.length : null;
	const meanAbsDrhob =
		absDrhobVals.length > 0
			? absDrhobVals.reduce((a, b) => a + b, 0) / absDrhobVals.length
			: null;
	const p95AbsDrhob = percentile(absDrhobVals, 95);
	const meanDphit =
		dphitVals.length > 0 ? dphitVals.reduce((a, b) => a + b, 0) / dphitVals.length : null;

	// Optional core porosity RMSE comparison (nearest depth within 0.25 m)
	const corePts = extractCorePoints(coreSamples, curves, depthsMeters, indices);
	let coreCount = 0;
	let coreSqRaw = 0;
	let coreSqRecon = 0;
	if (corePts.length > 0 && indices.length > 0 && hasReconstructed) {
		const depthLookup = indices
			.map((idx) => ({ idx, d: depthsMeters[idx] }))
			.filter((item): item is { idx: number; d: number } => isNum(item.d));
		for (const cp of corePts) {
			let bestIdx = -1;
			let bestDist = 0.25;
			for (const item of depthLookup) {
				const dist = Math.abs(item.d - cp.depthM);
				if (dist <= bestDist) {
					bestDist = dist;
					bestIdx = item.idx;
				}
			}
			if (bestIdx >= 0) {
				const rRaw = rhobRaw[bestIdx];
				const rCorr = rhobCorr?.[bestIdx];
				if (isNum(rRaw) && isNum(rCorr)) {
					const rhoMa = isNum(rhomCurve?.[bestIdx]) ? rhomCurve![bestIdx]! : params.rhoMa;
					const rhoFl = isNum(rhoFlCurve?.[bestIdx]) ? rhoFlCurve![bestIdx]! : params.rhoFl;
					const pRaw = calcApparentPhid(rRaw, rhoMa, rhoFl);
					const pRec = calcApparentPhid(rCorr, rhoMa, rhoFl);
					coreSqRaw += (pRaw - cp.poro) ** 2;
					coreSqRecon += (pRec - cp.poro) ** 2;
					coreCount++;
				}
			}
		}
	}
	const coreRmseRaw = coreCount > 0 ? Math.sqrt(coreSqRaw / coreCount) : null;
	const coreRmseRecon = coreCount > 0 ? Math.sqrt(coreSqRecon / coreCount) : null;

	// NPHI good-hole blind validation, badhole delta, and joint VSH_DN vs VSH_GR consistency
	let nphiReconstructedCount = 0;
	const nGhErrs: number[] = [];
	const nGhTrues: number[] = [];
	const dnphiVals: number[] = [];
	const vshDiffAbsVals: number[] = [];
	const phinSh = params.dryClayPoint?.[0] ?? 0.33;
	const rhoClay = params.dryClayPoint?.[1] ?? 2.7;
	const phidSh =
		Math.abs(params.rhoMa - params.rhoFl) > 1e-6
			? (params.rhoMa - rhoClay) / (params.rhoMa - params.rhoFl)
			: 0.05;
	const vshDenom = phinSh - phidSh;

	for (const idx of indices) {
		const isBh = isNum(badhole[idx]) && badhole[idx]! >= 0.5;
		const isCoal = isNum(coal[idx]) && coal[idx]! >= 0.5;
		const nRaw = nphiRaw[idx];
		const nCorr = nphiCorr?.[idx];
		const nSyn = nphiSyn?.[idx];
		const nFlag = isNum(neuFlag?.[idx]) && neuFlag![idx]! >= 0.5;
		const dFlag = isNum(denFlag?.[idx]) && denFlag![idx]! >= 0.5;

		if (nFlag && isNum(nCorr)) {
			nphiReconstructedCount++;
			if (isNum(nRaw)) dnphiVals.push(nCorr - nRaw);
		}
		if (!isBh && !isCoal && isNum(nRaw) && nRaw >= -0.05 && nRaw <= 0.6 && isNum(nSyn)) {
			nGhErrs.push(nSyn - nRaw);
			nGhTrues.push(nRaw);
		}
		if ((dFlag || nFlag) && !isCoal && Math.abs(vshDenom) > 0.02) {
			const rEff = dFlag && isNum(rhobCorr?.[idx]) ? rhobCorr![idx]! : rhobRaw[idx];
			const nEff = nFlag && isNum(nCorr) ? nCorr! : nRaw;
			const vGr = vshGrCurve?.[idx];
			if (isNum(rEff) && isNum(nEff) && isNum(vGr)) {
				const phid = calcApparentPhid(rEff, params.rhoMa, params.rhoFl);
				const vshDn = Math.max(0, Math.min(1, (nEff - phid) / vshDenom));
				const vshGrClamped = Math.max(0, Math.min(1, vGr));
				vshDiffAbsVals.push(Math.abs(vshDn - vshGrClamped));
			}
		}
	}

	let nphiGoodHoleRmse: number | null = null;
	let nphiGoodHoleR2: number | null = null;
	let nphiGoodHoleCcc: number | null = null;
	let nphiGoodHolePearsonR: number | null = null;
	let nphiGoodHoleStd: number | null = null;
	let nphiGoodHoleBias: number | null = null;
	if (nGhErrs.length > 0) {
		const nn = nGhErrs.length;
		const sumSqN = nGhErrs.reduce((acc, e) => acc + e * e, 0);
		nphiGoodHoleRmse = Math.sqrt(sumSqN / nn);
		nphiGoodHoleBias = nGhErrs.reduce((acc, e) => acc + e, 0) / nn;
		if (nn > 1) {
			const nGhPreds = nGhTrues.map((y, i) => y + nGhErrs[i]);
			const agN = computeAgreementStats(nGhTrues, nGhPreds);
			nphiGoodHoleR2 = agN.r2;
			nphiGoodHoleCcc = agN.ccc;
			nphiGoodHolePearsonR = agN.pearson_r;
			nphiGoodHoleStd = agN.stdX;
		}
	}
	const meanDnphi =
		dnphiVals.length > 0 ? dnphiVals.reduce((a, b) => a + b, 0) / dnphiVals.length : null;
	const vshDnVsGrMedianAbs = percentile(vshDiffAbsVals, 50);

	// DTC & DTS good-hole blind validation and physical Vp/Vs check
	const dtcPosVals = indices.map((i) => dtcRaw[i]).filter((v): v is number => isNum(v) && v > 0);
	const dtcIsMetric = (percentile(dtcPosVals, 50) ?? 0) > 220;
	const dtcUnit = dtcIsMetric ? 'us/m' : 'us/ft';
	const dtcScale = dtcIsMetric ? 3.28084 : 1.0;
	const dtsPosVals = indices.map((i) => dtsRaw[i]).filter((v): v is number => isNum(v) && v > 0);
	const dtsIsMetric = (percentile(dtsPosVals, 50) ?? 0) > 450;
	const dtsUnit = dtsIsMetric ? 'us/m' : 'us/ft';
	const dtsScale = dtsIsMetric ? 3.28084 : 1.0;

	let dtcReconstructedCount = 0;
	const dtcGhErrs: number[] = [];
	const dtcGhTrues: number[] = [];
	const ddtcVals: number[] = [];
	let dtsReconstructedCount = 0;
	const dtsGhErrs: number[] = [];
	const dtsGhTrues: number[] = [];
	const ddtsVals: number[] = [];
	let vpVsInvalidAfterCount = 0;

	for (const idx of indices) {
		const isBh = isNum(badhole[idx]) && badhole[idx]! >= 0.5;
		const isCoal = isNum(coal[idx]) && coal[idx]! >= 0.5;
		const cRaw = dtcRaw[idx];
		const cCorr = dtcCorr?.[idx];
		const cSyn = dtcSyn?.[idx];
		const cFlg = isNum(dtcFlag?.[idx]) && dtcFlag![idx]! >= 0.5;
		if (cFlg && isNum(cCorr)) {
			dtcReconstructedCount++;
			if (isNum(cRaw)) ddtcVals.push(cCorr - cRaw);
		}
		if (
			!isBh &&
			!isCoal &&
			!cFlg &&
			isNum(cRaw) &&
			cRaw >= 35 * dtcScale &&
			cRaw <= 220 * dtcScale &&
			isNum(cSyn)
		) {
			dtcGhErrs.push(cSyn - cRaw);
			dtcGhTrues.push(cRaw);
		}

		const sRaw = dtsRaw[idx];
		const sCorr = dtsCorr?.[idx];
		const sSyn = dtsSyn?.[idx];
		const sFlg = isNum(dtsFlag?.[idx]) && dtsFlag![idx]! >= 0.5;
		if (sFlg && isNum(sCorr)) {
			dtsReconstructedCount++;
			if (isNum(sRaw)) ddtsVals.push(sCorr - sRaw);
			const cEff = isNum(cCorr) ? cCorr : cRaw;
			if (isNum(cEff) && cEff > 0) {
				const vpVs = (sCorr / dtsScale) / (cEff / dtcScale);
				if (vpVs < 1.41 || vpVs > 3.05) vpVsInvalidAfterCount++;
			}
		}
		if (
			!isBh &&
			!isCoal &&
			!sFlg &&
			isNum(sRaw) &&
			sRaw >= 65 * dtsScale &&
			sRaw <= 600 * dtsScale &&
			isNum(sSyn)
		) {
			dtsGhErrs.push(sSyn - sRaw);
			dtsGhTrues.push(sRaw);
		}
	}

	let dtcGoodHoleRmse: number | null = null;
	let dtcGoodHoleR2: number | null = null;
	let dtcGoodHoleCcc: number | null = null;
	if (dtcGhErrs.length > 0) {
		dtcGoodHoleRmse = Math.sqrt(
			dtcGhErrs.reduce((acc, e) => acc + e * e, 0) / dtcGhErrs.length
		);
		if (dtcGhErrs.length > 1) {
			const agC = computeAgreementStats(
				dtcGhTrues,
				dtcGhTrues.map((y, i) => y + dtcGhErrs[i])
			);
			dtcGoodHoleR2 = agC.r2;
			dtcGoodHoleCcc = agC.ccc;
		}
	}
	const meanDdtc =
		ddtcVals.length > 0 ? ddtcVals.reduce((a, b) => a + b, 0) / ddtcVals.length : null;

	let dtsGoodHoleRmse: number | null = null;
	let dtsGoodHoleR2: number | null = null;
	let dtsGoodHoleCcc: number | null = null;
	if (dtsGhErrs.length > 0) {
		dtsGoodHoleRmse = Math.sqrt(
			dtsGhErrs.reduce((acc, e) => acc + e * e, 0) / dtsGhErrs.length
		);
		if (dtsGhErrs.length > 1) {
			const agS = computeAgreementStats(
				dtsGhTrues,
				dtsGhTrues.map((y, i) => y + dtsGhErrs[i])
			);
			dtsGoodHoleR2 = agS.r2;
			dtsGoodHoleCcc = agS.ccc;
		}
	}
	const meanDdts =
		ddtsVals.length > 0 ? ddtsVals.reduce((a, b) => a + b, 0) / ddtsVals.length : null;

	// Physical QC assertions
	const assertions: RhobReconQcAssertion[] = [];
	if (hasSynthetic && goodHoleRmse !== null) {
		assertions.push({
			id: 'gh_fidelity',
			label: 'Good-Hole Fidelity',
			status: goodHoleRmse <= 0.06 ? 'pass' : goodHoleRmse <= 0.12 ? 'warn' : 'fail',
			detail: `RHOB_SYN vs measured RHOB RMSE = ${goodHoleRmse.toFixed(3)} g/cc${goodHoleR2 !== null ? ` (R²₁:₁ = ${goodHoleR2.toFixed(2)}${goodHoleCcc !== null ? `, CCC = ${goodHoleCcc.toFixed(2)}` : ''})` : ''} across ${ghErrs.length} gauge-hole pts${goodHoleHcExcluded > 0 ? ` (${goodHoleHcExcluded} HC pay pts excluded)` : ''}.`
		});
	}
	if (hasSynthetic && goodHoleBias !== null) {
		const absBias = Math.abs(goodHoleBias);
		assertions.push({
			id: 'gh_bias',
			label: 'Good-Hole Zero Bias',
			status: absBias <= 0.02 ? 'pass' : absBias <= 0.05 ? 'warn' : 'fail',
			detail: `Mean good-hole residual = ${goodHoleBias >= 0 ? '+' : ''}${goodHoleBias.toFixed(3)} g/cc (target |bias| ≤ 0.02 g/cc).`
		});
	}
	if (hasReconstructed) {
		// Compute unexplained boundary-step continuity & unresolved badhole/missing coverage
		const edgeStepsRhob: number[] = [];
		let unresolvedBhCount = 0;
		for (let k = 0; k < indices.length; k++) {
			const idx = indices[k];
			const isBh = isNum(badhole[idx]) && badhole[idx]! >= 0.5;
			const isCoal = isNum(coal[idx]) && coal[idx]! >= 0.5;
			const isRep = isNum(denFlag?.[idx]) && denFlag![idx]! >= 0.5 && isNum(rhobCorr?.[idx]);
			if (isBh && !isCoal && !isRep) unresolvedBhCount++;
			if (!isRep) continue;
			const prevRep = k > 0 && isNum(denFlag?.[indices[k - 1]]) && denFlag![indices[k - 1]]! >= 0.5;
			const nextRep =
				k + 1 < indices.length &&
				isNum(denFlag?.[indices[k + 1]]) &&
				denFlag![indices[k + 1]]! >= 0.5;
			if (!prevRep && k > 0) {
				const pi = indices[k - 1];
				if (isNum(rhobRaw[pi]) && isNum(rhobCorr?.[idx])) {
					const rawStep = rhobCorr![idx]! - rhobRaw[pi]!;
					const synStep =
						isNum(rhobSyn?.[pi]) && isNum(rhobSyn?.[idx])
							? rhobSyn![idx]! - rhobSyn![pi]!
							: 0;
					edgeStepsRhob.push(Math.abs(rawStep - synStep));
				}
			}
			if (!nextRep && k + 1 < indices.length) {
				const ni = indices[k + 1];
				if (isNum(rhobRaw[ni]) && isNum(rhobCorr?.[idx])) {
					const rawStep = rhobRaw[ni]! - rhobCorr![idx]!;
					const synStep =
						isNum(rhobSyn?.[ni]) && isNum(rhobSyn?.[idx])
							? rhobSyn![ni]! - rhobSyn![idx]!
							: 0;
					edgeStepsRhob.push(Math.abs(rawStep - synStep));
				}
			}
		}
		if (edgeStepsRhob.length > 0) {
			const maxEdge = Math.max(...edgeStepsRhob);
			assertions.push({
				id: 'boundary_continuity',
				label: 'Boundary Continuity',
				status: maxEdge <= 0.04 ? 'pass' : maxEdge <= 0.08 ? 'warn' : 'fail',
				detail: `Max splice-edge step = ${maxEdge.toFixed(3)} g/cc across ${edgeStepsRhob.length} boundary transition(s) (target ≤ 0.04 g/cc).`
			});
		}
		assertions.push({
			id: 'gap_coverage',
			label: 'Badhole Coverage',
			status: unresolvedBhCount === 0 ? 'pass' : 'warn',
			detail:
				unresolvedBhCount === 0
					? `All flagged non-coal badhole samples covered (${reconstructedCount} pts repaired).`
					: `${unresolvedBhCount} non-coal badhole sample(s) could not be reconstructed (missing predictors).`
		});
		assertions.push({
			id: 'gauge_preserved',
			label: 'Gauge-Hole Preservation',
			status: gaugeModifiedCount === 0 ? 'pass' : 'fail',
			detail:
				gaugeModifiedCount === 0
					? 'RHOB_DEN_CORR matches raw RHOB on 100% of good-hole samples.'
					: `${gaugeModifiedCount} good-hole sample(s) differ from raw RHOB.`
		});
		assertions.push({
			id: 'coal_preserved',
			label: 'Coal Seam Preservation',
			status: coalOverwrittenCount === 0 ? 'pass' : 'fail',
			detail:
				coalOverwrittenCount === 0
					? `0 of ${coalCount} flagged coal samples overwritten.`
					: `${coalOverwrittenCount} coal sample(s) were overwritten by badhole reconstruction.`
		});
		const meanWashDelta = washoutDeltaCount > 0 ? washoutDeltaSum / washoutDeltaCount : null;
		assertions.push({
			id: 'washout_recovery',
			label: 'Washout Recovery & Bounds',
			status:
				oobCount > 0
					? 'fail'
					: meanWashDelta !== null && meanWashDelta < -0.02
						? 'warn'
						: 'pass',
			detail:
				oobCount > 0
					? `${oobCount} reconstructed sample(s) fall outside [1.65, 2.98] g/cc.`
					: meanWashDelta !== null
						? `Mean ΔRHOB in caliper washouts = ${meanWashDelta >= 0 ? '+' : ''}${meanWashDelta.toFixed(3)} g/cc (n=${washoutDeltaCount}).`
						: `All ${reconstructedCount} reconstructed samples are within physical density bounds.`
		});
		if (effectiveMethod === 'den_correction') {
			assertions.push({
				id: 'nphi_hc_guard',
				label: 'HC / Severe Washout Guard',
				status: hcWashoutRiskCount === 0 ? 'pass' : 'warn',
				detail:
					hcWashoutRiskCount === 0
						? 'No high-RT or severe-DCALI (>4 in) badhole samples detected for NPHI+VSH_GR.'
						: `${hcWashoutRiskCount} badhole sample(s) show high RT or DCALI > 4 in — consider Ridge or Gardner.`
			});
		}
	}
	if (hasNphiSynthetic && nphiGoodHoleRmse !== null) {
		assertions.push({
			id: 'nphi_gh_fidelity',
			label: 'NPHI Good-Hole Fidelity',
			status: nphiGoodHoleRmse <= 0.03 ? 'pass' : nphiGoodHoleRmse <= 0.06 ? 'warn' : 'fail',
			detail: `NPHI_SYN vs measured NPHI RMSE = ${nphiGoodHoleRmse.toFixed(3)} v/v${nphiGoodHoleR2 !== null ? ` (R²₁:₁ = ${nphiGoodHoleR2.toFixed(2)}${nphiGoodHoleCcc !== null ? `, CCC = ${nphiGoodHoleCcc.toFixed(2)}` : ''})` : ''} across ${nGhErrs.length} gauge-hole pts.`
		});
	}
	if (hasReconstructed && vshDnVsGrMedianAbs !== null) {
		assertions.push({
			id: 'nd_vsh_consistency',
			label: 'N–D vs GR Crossplot Consistency',
			status:
				vshDnVsGrMedianAbs <= 0.12 ? 'pass' : vshDnVsGrMedianAbs <= 0.2 ? 'warn' : 'fail',
			detail: `Median |VSH_DN − VSH_GR| = ${vshDnVsGrMedianAbs.toFixed(2)} across ${vshDiffAbsVals.length} repaired badhole pts (target ≤ 0.12).`
		});
	}
	if (hasDtcSynthetic && dtcGoodHoleRmse !== null) {
		const rmseUsft = dtcGoodHoleRmse / dtcScale;
		assertions.push({
			id: 'dtc_gh_fidelity',
			label: 'DTC Good-Hole Fidelity',
			status: rmseUsft <= 6 ? 'pass' : rmseUsft <= 12 ? 'warn' : 'fail',
			detail: `DTC_SYN vs measured DTC RMSE = ${dtcGoodHoleRmse.toFixed(1)} ${dtcUnit}${dtcGoodHoleR2 !== null ? ` (R²₁:₁ = ${dtcGoodHoleR2.toFixed(2)}${dtcGoodHoleCcc !== null ? `, CCC = ${dtcGoodHoleCcc.toFixed(2)}` : ''})` : ''} across ${dtcGhErrs.length} gauge-hole pts.`
		});
	}
	if (hasDtsSynthetic && dtsGoodHoleRmse !== null) {
		const rmseUsft = dtsGoodHoleRmse / dtsScale;
		assertions.push({
			id: 'dts_gh_fidelity',
			label: 'DTS Good-Hole Fidelity',
			status: rmseUsft <= 12 ? 'pass' : rmseUsft <= 22 ? 'warn' : 'fail',
			detail: `DTS_SYN vs measured DTS RMSE = ${dtsGoodHoleRmse.toFixed(1)} ${dtsUnit}${dtsGoodHoleR2 !== null ? ` (R²₁:₁ = ${dtsGoodHoleR2.toFixed(2)}${dtsGoodHoleCcc !== null ? `, CCC = ${dtsGoodHoleCcc.toFixed(2)}` : ''})` : ''} across ${dtsGhErrs.length} gauge-hole pts.`
		});
	}
	if (hasDtsReconstructed) {
		assertions.push({
			id: 'dts_vpvs_bounds',
			label: 'DTS Physical Vp/Vs Bounds',
			status: vpVsInvalidAfterCount === 0 ? 'pass' : 'fail',
			detail:
				vpVsInvalidAfterCount === 0
					? `All ${dtsReconstructedCount} repaired DTS sample(s) satisfy 1.42 ≤ Vp/Vs ≤ 3.0 (positive Poisson's ratio).`
					: `${vpVsInvalidAfterCount} repaired DTS sample(s) violate physical Vp/Vs bounds.`
		});
	}

	const passCount = assertions.filter((a) => a.status === 'pass').length;
	const warnCount = assertions.filter((a) => a.status === 'warn').length;
	const failCount = assertions.filter((a) => a.status === 'fail').length;

	return {
		totalSamples,
		hasReconstructed,
		hasSynthetic,
		methodUsed: params.methodUsed ?? null,
		predictorsUsed: params.predictorsUsed ?? [],
		goodHoleHcExcluded,
		badholeCount,
		coalCount,
		reconstructedCount,
		reconstructedPct:
			totalSamples > 0 ? Number(((reconstructedCount / totalSamples) * 100).toFixed(1)) : 0,
		goodHoleCount,
		goodHoleRmse,
		goodHoleMae,
		goodHoleR2,
		goodHoleCcc,
		goodHolePearsonR,
		goodHoleStd,
		goodHoleBias,
		meanDrhob,
		meanAbsDrhob,
		p95AbsDrhob,
		meanDphit,
		coreCount,
		coreRmseRaw,
		coreRmseRecon,
		hasNphiReconstructed,
		hasNphiSynthetic,
		nphiMethodUsed: params.nphiMethodUsed ?? null,
		nphiReconstructedCount,
		nphiGoodHoleRmse,
		nphiGoodHoleR2,
		nphiGoodHoleCcc,
		nphiGoodHolePearsonR,
		nphiGoodHoleStd,
		nphiGoodHoleBias,
		meanDnphi,
		vshDnVsGrMedianAbs,
		hasRawDtc: Boolean(dtcRawInfo),
		hasRawDts: Boolean(dtsRawInfo),
		dtcScope: params.dtcScope ?? null,
		dtsScope: params.dtsScope ?? null,
		hasDtcReconstructed,
		hasDtcSynthetic,
		dtcMethodUsed: params.dtcMethodUsed ?? null,
		dtcReconstructedCount,
		dtcGoodHoleRmse,
		dtcGoodHoleR2,
		dtcGoodHoleCcc,
		meanDdtc,
		dtcUnit,
		hasDtsReconstructed,
		hasDtsSynthetic,
		dtsMethodUsed: params.dtsMethodUsed ?? null,
		dtsReconstructedCount,
		dtsGoodHoleRmse,
		dtsGoodHoleR2,
		dtsGoodHoleCcc,
		meanDdts,
		dtsUnit,
		vpVsInvalidAfterCount,
		assertions,
		passCount,
		warnCount,
		failCount
	};
}

export interface BuildRhobReconQcPlotArgs {
	curves: CurveMap;
	depthsMeters: Array<number | null>;
	indices: number[];
	depthUnit: DepthUnit;
	viewMode: RhobReconQcViewMode;
	impactTrack: RhobReconQcImpactTrack;
	depthTrackGroup?: RhobReconQcDepthTrackGroup;
	curveMode?: RhobReconQcCurveMode;
	params: RhobReconQcParamsInput;
	coreSamples?: RhobReconQcCoreSample[];
}

export function buildRhobReconQcPlot(args: BuildRhobReconQcPlotArgs): {
	traces: any[];
	layout: any;
	headerTracks: TrackHeaderSpec[];
} {
	const {
		curves,
		depthsMeters,
		indices,
		depthUnit,
		viewMode,
		impactTrack,
		depthTrackGroup = 'nuclear',
		curveMode = 'rhob',
		params,
		coreSamples
	} = args;
	const unitLbl = depthUnit === 'ft' ? 'ft' : 'm';
	const rhobRawInfo = resolveRawRhob(curves, params);
	if (!rhobRawInfo || indices.length === 0) {
		return { traces: [], layout: {}, headerTracks: [] };
	}

	const rhobRaw = rhobRawInfo.values;
	const rhobCorr = curves['RHOB_DEN_CORR'];
	const rhobSyn = curves['RHOB_SYN'];
	const denFlag = curves['DEN_CORR_FLAG'];
	const nphiRawInfo = resolveRawNphi(curves, params);
	const nphiRaw = nphiRawInfo?.values ?? [];
	const nphiCorr = curves['NPHI_NEU_CORR'];
	const nphiSyn = curves['NPHI_SYN'];
	const neuFlag = curves['NEU_CORR_FLAG'];
	const badhole =
		curves['BADHOLE'] ?? curves['BAD_HOLE'] ?? curves['BAD_HOLE_FLAG'] ?? [];
	const coal = curves['COAL_FLAG'] ?? curves['VCOAL'] ?? [];
	const cali = curves['CALI'];
	const bs = curves['BS'];
	const dcali = curves['DCALI'];
	const drhoInfo = firstCurve(curves, ['DRHO', 'HDRA', 'DCOR', 'RHOC']);
	const grInfo = firstCurve(curves, ['CGR', 'GR_ENV_CORR', 'GR', 'SGR', 'GAMMA']);
	const dtcInfo = firstCurve(curves, ['DTC', 'DT', 'DTCO', 'AC']);
	const dtcRaw = dtcInfo?.values ?? [];
	const dtcCorr = curves['DTC_CORR'];
	const dtcSyn = curves['DTC_SYN'];
	const dtcFlag = curves['DTC_CORR_FLAG'];
	const dtsInfo = firstCurve(curves, ['DTS', 'DTSM', 'DT4S', 'DTSH']);
	const dtsRaw = dtsInfo?.values ?? [];
	const dtsCorr = curves['DTS_CORR'];
	const dtsSyn = curves['DTS_SYN'];
	const dtsFlag = curves['DTS_CORR_FLAG'];
	const nphiInfo = nphiRawInfo ?? firstCurve(curves, ['NPHI_ENV_CORR', 'NPHI']);
	const rhomCurve = curves['RHOM'];
	const rhoFlCurve = curves['RHO_FL'];

	const depthsDisp = indices.map((i) => {
		const dm = depthsMeters[i];
		return isNum(dm) ? depthFromMeters(dm, depthUnit) : null;
	});
	const finiteDepths = depthsDisp.filter((d): d is number => isNum(d));
	const minD = finiteDepths.length ? Math.min(...finiteDepths) : 0;
	const maxD = finiteDepths.length ? Math.max(...finiteDepths) : 100;

	const isBhArr = indices.map((i) => isNum(badhole[i]) && badhole[i]! >= 0.5);
	const isCoalArr = indices.map((i) => isNum(coal[i]) && coal[i]! >= 0.5);
	const isReconArr = indices.map((i) => isNum(denFlag?.[i]) && denFlag![i]! >= 0.5);
	const isNphiReconArr = indices.map((i) => isNum(neuFlag?.[i]) && neuFlag![i]! >= 0.5);
	const isDtcReconArr = indices.map((i) => isNum(dtcFlag?.[i]) && dtcFlag![i]! >= 0.5);
	const isDtsReconArr = indices.map((i) => isNum(dtsFlag?.[i]) && dtsFlag![i]! >= 0.5);
	const hasNphiTrack = Boolean(
		nphiRawInfo &&
			((nphiCorr && nphiCorr.some((v) => isNum(v)) && isNphiReconArr.some(Boolean)) ||
				(nphiSyn && nphiSyn.some((v) => isNum(v))))
	);
	const hasDtcTrack = Boolean(
		dtcInfo &&
			((dtcCorr && dtcCorr.some((v) => isNum(v)) && isDtcReconArr.some(Boolean)) ||
				(dtcSyn && dtcSyn.some((v) => isNum(v))))
	);
	const hasDtsTrack = Boolean(
		dtsInfo &&
			((dtsCorr && dtsCorr.some((v) => isNum(v)) && isDtsReconArr.some(Boolean)) ||
				(dtsSyn && dtsSyn.some((v) => isNum(v))))
	);

	// Resolve active curve descriptors for parity and residuals views
	const activeCurveMode: RhobReconQcCurveMode =
		curveMode === 'nphi' && hasNphiTrack
			? 'nphi'
			: curveMode === 'dtc' && hasDtcTrack
				? 'dtc'
				: curveMode === 'dts' && hasDtsTrack
					? 'dts'
					: 'rhob';
	const dtcPosPlot = indices.map((i) => dtcRaw[i]).filter((v): v is number => isNum(v) && v > 0);
	const dtcPlotScale = (percentile(dtcPosPlot, 50) ?? 0) > 220 ? 3.28084 : 1.0;
	const dtsPosPlot = indices.map((i) => dtsRaw[i]).filter((v): v is number => isNum(v) && v > 0);
	const dtsPlotScale = (percentile(dtsPosPlot, 50) ?? 0) > 450 ? 3.28084 : 1.0;

	// -------------------------------------------------------------------------
	// VIEW 4: 2D NPHI–RHOB BADHOLE RECOVERY CROSSPLOT (Before → After Vectors)
	// -------------------------------------------------------------------------
	if (viewMode === 'xplot') {
		const traces: any[] = [];
		const ghN: number[] = [];
		const ghR: number[] = [];
		const ghGr: number[] = [];
		const ghD: number[] = [];

		const rawBhN: number[] = [];
		const rawBhR: number[] = [];
		const rawBhD: number[] = [];
		const recBhN: number[] = [];
		const recBhR: number[] = [];
		const recBhD: number[] = [];
		const vecX: Array<number | null> = [];
		const vecY: Array<number | null> = [];

		for (let k = 0; k < indices.length; k++) {
			const idx = indices[k];
			if (isCoalArr[k]) continue;
			const rRaw = rhobRaw[idx];
			const nRaw = nphiRaw[idx];
			const d = depthsDisp[k];
			if (!isNum(rRaw) || !isNum(nRaw)) continue;

			if (isReconArr[k] || isNphiReconArr[k] || isBhArr[k]) {
				const rRec = isReconArr[k] && isNum(rhobCorr?.[idx]) ? rhobCorr![idx]! : rRaw;
				const nRec = isNphiReconArr[k] && isNum(nphiCorr?.[idx]) ? nphiCorr![idx]! : nRaw;
				rawBhN.push(nRaw);
				rawBhR.push(rRaw);
				rawBhD.push(isNum(d) ? d : 0);
				if (isReconArr[k] || isNphiReconArr[k]) {
					recBhN.push(nRec);
					recBhR.push(rRec);
					recBhD.push(isNum(d) ? d : 0);
					vecX.push(nRaw, nRec, null);
					vecY.push(rRaw, rRec, null);
				}
			} else if (rRaw >= 1.65 && rRaw <= 3.05 && nRaw >= -0.05 && nRaw <= 0.65) {
				ghN.push(nRaw);
				ghR.push(rRaw);
				const g = grInfo?.values[idx];
				ghGr.push(isNum(g) ? g : 50);
				ghD.push(isNum(d) ? d : 0);
			}
		}

		// Matrix–Clay–Water reference triangle
		const sandPt: [number, number] = params.drySandPoint ?? [-0.02, params.rhoMa];
		const clayPt: [number, number] = params.dryClayPoint ?? [0.33, 2.7];
		const flPt: [number, number] = params.fluidPoint ?? [1.0, params.rhoFl];
		traces.push({
			type: 'scatter',
			mode: 'lines+markers+text',
			name: 'Matrix–Clay–Water Triangle',
			x: [sandPt[0], clayPt[0], flPt[0], sandPt[0]],
			y: [sandPt[1], clayPt[1], flPt[1], sandPt[1]],
			text: ['Matrix', 'Dry Clay', 'Water', ''],
			textposition: 'top center',
			textfont: { size: 9, color: '#334155' },
			line: { color: '#475569', width: 1.25, dash: 'dash' },
			marker: { size: 5, color: '#334155' },
			hoverinfo: 'skip'
		});

		if (ghN.length > 0) {
			traces.push({
				type: 'scattergl',
				mode: 'markers',
				name: `Good-Hole Cloud (${ghN.length})`,
				x: ghN,
				y: ghR,
				customdata: ghD,
				marker: {
					size: 4.5,
					opacity: 0.45,
					color: ghGr,
					colorscale: 'Viridis',
					cmin: 10,
					cmax: 140,
					colorbar: {
						title: { text: grInfo?.name ?? 'GR', font: { size: 9 } },
						thickness: 10,
						len: 0.65,
						tickfont: { size: 8.5 }
					}
				},
				hovertemplate:
					`Good Hole · Depth: %{customdata:.1f} ${unitLbl}<br>` +
					`NPHI: %{x:.3f} v/v · RHOB: %{y:.3f} g/cc<extra></extra>`
			});
		}

		if (vecX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Badhole Recovery Vectors',
				x: vecX,
				y: vecY,
				line: { color: 'rgba(217, 119, 6, 0.55)', width: 1.1 },
				hoverinfo: 'skip'
			});
		}

		if (rawBhN.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Raw Badhole (${rawBhN.length})`,
				x: rawBhN,
				y: rawBhR,
				customdata: rawBhD,
				marker: {
					size: 6.5,
					symbol: 'circle-open',
					color: '#DC2626',
					line: { color: '#DC2626', width: 1.6 }
				},
				hovertemplate:
					`Raw Badhole · Depth: %{customdata:.1f} ${unitLbl}<br>` +
					`NPHI: %{x:.3f} v/v · RHOB: %{y:.3f} g/cc<extra></extra>`
			});
		}

		if (recBhN.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Reconstructed (${recBhN.length})`,
				x: recBhN,
				y: recBhR,
				customdata: recBhD,
				marker: {
					size: 6.5,
					symbol: 'diamond',
					color: '#0284C7',
					line: { color: '#0C4A6E', width: 0.9 }
				},
				hovertemplate:
					`Reconstructed · Depth: %{customdata:.1f} ${unitLbl}<br>` +
					`NPHI: %{x:.3f} v/v · RHOB: %{y:.3f} g/cc<extra></extra>`
			});
		}

		return {
			traces,
			layout: {
				margin: { l: 54, r: 62, t: 32, b: 46 },
				paper_bgcolor: 'white',
				plot_bgcolor: '#FAFAFA',
				font: { family: 'Inter, system-ui, sans-serif', size: 10, color: '#1E293B' },
				title: {
					text: '2D NPHI–RHOB Badhole Recovery (Raw Washout → Reconstructed)',
					font: { size: 11, color: '#0F172A' },
					x: 0.02,
					xanchor: 'left'
				},
				xaxis: {
					title: { text: 'Neutron Porosity NPHI (v/v)', font: { size: 10 } },
					range: [-0.08, 0.65],
					gridcolor: '#E2E8F0',
					zeroline: false
				},
				yaxis: {
					title: { text: 'Bulk Density RHOB (g/cc)', font: { size: 10 } },
					range: [2.98, 1.55],
					gridcolor: '#E2E8F0',
					zeroline: false
				},
				legend: {
					orientation: 'h',
					y: -0.17,
					x: 0,
					font: { size: 8.5 }
				},
				hovermode: 'closest'
			},
			headerTracks: []
		};
	}

	// -------------------------------------------------------------------------
	// VIEW 2: GOOD-HOLE BLIND PARITY (RHOB, NPHI, DTC, or DTS)
	// -------------------------------------------------------------------------
	if (viewMode === 'parity') {
		const isNphiView = activeCurveMode === 'nphi';
		const isDtcView = activeCurveMode === 'dtc';
		const isDtsView = activeCurveMode === 'dts';
		const traces: any[] = [];
		const ghX: number[] = [];
		const ghY: number[] = [];
		const ghColor: number[] = [];
		const ghDepth: number[] = [];

		const bhX: number[] = [];
		const bhY: number[] = [];
		const bhDepth: number[] = [];

		const rawArr = isNphiView
			? nphiRaw
			: isDtcView
				? dtcRaw
				: isDtsView
					? dtsRaw
					: rhobRaw;
		const synArr = isNphiView
			? nphiSyn
			: isDtcView
				? dtcSyn
				: isDtsView
					? dtsSyn
					: rhobSyn;
		const corrArr = isNphiView
			? nphiCorr
			: isDtcView
				? dtcCorr
				: isDtsView
					? dtsCorr
					: rhobCorr;
		const reconMask = isNphiView
			? isNphiReconArr
			: isDtcView
				? isDtcReconArr
				: isDtsView
					? isDtsReconArr
					: isReconArr;
		const rawName = isNphiView
			? (nphiRawInfo?.name ?? 'NPHI')
			: isDtcView
				? (dtcInfo?.name ?? 'DTC')
				: isDtsView
					? (dtsInfo?.name ?? 'DTS')
					: rhobRawInfo.name;
		const unitStr = isNphiView
			? 'v/v'
			: isDtcView
				? dtcPlotScale > 1.5
					? 'us/m'
					: 'us/ft'
				: isDtsView
					? dtsPlotScale > 1.5
						? 'us/m'
						: 'us/ft'
					: 'g/cc';
		const fmtDec = isDtcView || isDtsView ? '.1f' : '.3f';
		const hasSyn = Boolean(synArr && synArr.some((v) => isNum(v)));
		const ySource = hasSyn ? synArr : corrArr;
		const yLabel = isNphiView
			? hasSyn
				? 'NPHI_SYN (Synthetic)'
				: 'NPHI_NEU_CORR'
			: isDtcView
				? hasSyn
					? 'DTC_SYN (Synthetic)'
					: 'DTC_CORR'
				: isDtsView
					? hasSyn
						? 'DTS_SYN (Synthetic)'
						: 'DTS_CORR'
					: hasSyn
						? 'RHOB_SYN (Synthetic)'
						: 'RHOB_DEN_CORR';

		for (let k = 0; k < indices.length; k++) {
			const idx = indices[k];
			const vRaw = rawArr[idx];
			const vPred = reconMask[k] && isNum(corrArr?.[idx]) ? corrArr![idx]! : ySource?.[idx];
			const d = depthsDisp[k];
			if (!isNum(vRaw) || !isNum(vPred)) continue;
			if (isCoalArr[k]) continue;

			const isValidGh = isNphiView
				? vRaw >= -0.05 && vRaw <= 0.6
				: isDtcView
					? vRaw >= 35 * dtcPlotScale && vRaw <= 220 * dtcPlotScale
					: isDtsView
						? vRaw >= 65 * dtsPlotScale && vRaw <= 600 * dtsPlotScale
						: vRaw >= 1.7 && vRaw <= 3.05;

			if (isBhArr[k] || reconMask[k]) {
				bhX.push(vRaw);
				bhY.push(vPred);
				bhDepth.push(isNum(d) ? d : 0);
			} else if (isValidGh) {
				ghX.push(vRaw);
				ghY.push(vPred);
				const g = grInfo?.values[idx];
				ghColor.push(isNum(g) ? g : 50);
				ghDepth.push(isNum(d) ? d : 0);
			}
		}

		const lo = isNphiView
			? -0.05
			: isDtcView
				? 40 * dtcPlotScale
				: isDtsView
					? 70 * dtsPlotScale
					: 1.65;
		const hi = isNphiView
			? 0.6
			: isDtcView
				? 180 * dtcPlotScale
				: isDtsView
					? 360 * dtsPlotScale
					: 2.98;
		const tol1 = isNphiView
			? 0.03
			: isDtcView
				? 6 * dtcPlotScale
				: isDtsView
					? 12 * dtsPlotScale
					: 0.05;
		const tol2 = isNphiView
			? 0.06
			: isDtcView
				? 12 * dtcPlotScale
				: isDtsView
					? 24 * dtsPlotScale
					: 0.1;
		const tolFmt = isDtcView || isDtsView ? tol1.toFixed(0) : tol1.toFixed(2);
		const tol2Fmt = isDtcView || isDtsView ? tol2.toFixed(0) : tol2.toFixed(2);
		// 1:1 parity and tight / warn tolerance guides
		traces.push(
			{
				type: 'scatter',
				mode: 'lines',
				name: '1:1 Parity',
				x: [lo, hi],
				y: [lo, hi],
				line: { color: '#0F172A', width: 1.4, dash: 'dash' },
				hoverinfo: 'skip'
			},
			{
				type: 'scatter',
				mode: 'lines',
				name: `±${tolFmt} ${unitStr}`,
				x: [lo, hi, null, lo, hi],
				y: [lo + tol1, hi + tol1, null, lo - tol1, hi - tol1],
				line: { color: '#059669', width: 1.0, dash: 'dot' },
				hoverinfo: 'skip'
			},
			{
				type: 'scatter',
				mode: 'lines',
				name: `±${tol2Fmt} ${unitStr}`,
				x: [lo, hi, null, lo, hi],
				y: [lo + tol2, hi + tol2, null, lo - tol2, hi - tol2],
				line: { color: '#D97706', width: 0.9, dash: 'dot' },
				hoverinfo: 'skip'
			}
		);

		if (ghX.length > 0) {
			traces.push({
				type: 'scattergl',
				mode: 'markers',
				name: `Good-Hole Blind (${ghX.length})`,
				x: ghX,
				y: ghY,
				customdata: ghDepth,
				marker: {
					size: 5,
					opacity: 0.72,
					color: ghColor,
					colorscale: 'Viridis',
					cmin: 10,
					cmax: 140,
					colorbar: {
						title: { text: grInfo?.name ?? 'GR', font: { size: 9 } },
						thickness: 10,
						len: 0.65,
						tickfont: { size: 8.5 }
					}
				},
				hovertemplate:
					`Good Hole · Depth: %{customdata:.1f} ${unitLbl}<br>` +
					`Measured ${rawName}: %{x:${fmtDec}} ${unitStr}<br>${yLabel}: %{y:${fmtDec}} ${unitStr}<extra></extra>`
			});
		}

		if (bhX.length > 0) {
			const bhFillColor = isNphiView
				? 'rgba(2, 132, 199, 0.85)'
				: isDtcView
					? 'rgba(147, 51, 234, 0.85)'
					: isDtsView
						? 'rgba(13, 148, 136, 0.85)'
						: 'rgba(220, 38, 38, 0.82)';
			const bhLineColor = isNphiView
				? '#0C4A6E'
				: isDtcView
					? '#581C87'
					: isDtsView
						? '#134E4A'
						: '#7F1D1D';
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Badhole Reconstructed (${bhX.length})`,
				x: bhX,
				y: bhY,
				customdata: bhDepth,
				marker: {
					size: 6.5,
					symbol: 'diamond',
					color: bhFillColor,
					line: { color: bhLineColor, width: 0.8 }
				},
				hovertemplate:
					`Badhole · Depth: %{customdata:.1f} ${unitLbl}<br>` +
					`Raw ${rawName}: %{x:${fmtDec}} ${unitStr}<br>Reconstructed ${rawName}: %{y:${fmtDec}} ${unitStr}<extra></extra>`
			});
		}

		return {
			traces,
			layout: {
				margin: { l: 54, r: 62, t: 32, b: 46 },
				paper_bgcolor: 'white',
				plot_bgcolor: '#FAFAFA',
				font: { family: 'Inter, system-ui, sans-serif', size: 10, color: '#1E293B' },
				title: {
					text: `Good-Hole Blind Parity (${yLabel} vs. Measured ${rawName})`,
					font: { size: 11, color: '#0F172A' },
					x: 0.02,
					xanchor: 'left'
				},
				xaxis: {
					title: { text: `Measured ${rawName} (${unitStr})`, font: { size: 10 } },
					range: [lo, hi],
					gridcolor: '#E2E8F0',
					zeroline: false
				},
				yaxis: {
					title: { text: `${yLabel} (${unitStr})`, font: { size: 10 } },
					range: [lo, hi],
					scaleanchor: 'x',
					scaleratio: 1,
					gridcolor: '#E2E8F0',
					zeroline: false
				},
				legend: {
					orientation: 'h',
					y: -0.17,
					x: 0,
					font: { size: 9 }
				},
				hovermode: 'closest'
			},
			headerTracks: []
		};
	}

	// -------------------------------------------------------------------------
	// VIEW 3: RESIDUALS & WASHOUT SCALING (RHOB, NPHI, DTC, or DTS)
	// -------------------------------------------------------------------------
	if (viewMode === 'residuals') {
		const isNphiView = activeCurveMode === 'nphi';
		const isDtcView = activeCurveMode === 'dtc';
		const isDtsView = activeCurveMode === 'dts';
		const rawArr = isNphiView
			? nphiRaw
			: isDtcView
				? dtcRaw
				: isDtsView
					? dtsRaw
					: rhobRaw;
		const synArr = isNphiView
			? nphiSyn
			: isDtcView
				? dtcSyn
				: isDtsView
					? dtsSyn
					: rhobSyn;
		const corrArr = isNphiView
			? nphiCorr
			: isDtcView
				? dtcCorr
				: isDtsView
					? dtsCorr
					: rhobCorr;
		const reconMask = isNphiView
			? isNphiReconArr
			: isDtcView
				? isDtcReconArr
				: isDtsView
					? isDtsReconArr
					: isReconArr;
		const unitStr = isNphiView
			? 'v/v'
			: isDtcView
				? dtcPlotScale > 1.5
					? 'us/m'
					: 'us/ft'
				: isDtsView
					? dtsPlotScale > 1.5
						? 'us/m'
						: 'us/ft'
					: 'g/cc';
		const curveTag = isNphiView
			? 'NPHI'
			: isDtcView
				? 'DTC'
				: isDtsView
					? 'DTS'
					: 'RHOB';
		const synTag = isNphiView
			? 'NPHI_SYN'
			: isDtcView
				? 'DTC_SYN'
				: isDtsView
					? 'DTS_SYN'
					: 'RHOB_SYN';
		const corrTag = isNphiView
			? 'NPHI_NEU_CORR'
			: isDtcView
				? 'DTC_CORR'
				: isDtsView
					? 'DTS_CORR'
					: 'RHOB_DEN_CORR';
		const tolGuide = isNphiView
			? 0.03
			: isDtcView
				? 6 * dtcPlotScale
				: isDtsView
					? 12 * dtsPlotScale
					: 0.05;

		const traces: any[] = [];
		const ghResDepth: Array<number | null> = [];
		const ghResVal: Array<number | null> = [];
		const bhDeltaDepth: Array<number | null> = [];
		const bhDeltaVal: Array<number | null> = [];
		const ghResFinite: number[] = [];

		const dcaliX: number[] = [];
		const dcaliY: number[] = [];
		const dcaliDepth: number[] = [];
		const dcaliIsBh: number[] = [];

		for (let k = 0; k < indices.length; k++) {
			const idx = indices[k];
			const d = depthsDisp[k];
			const vRaw = rawArr[idx];
			const vSyn = synArr?.[idx];
			const vCorr = corrArr?.[idx];
			if (!isNum(d) || !isNum(vRaw)) continue;

			if (!isBhArr[k] && !isCoalArr[k] && isNum(vSyn)) {
				const res = vSyn - vRaw;
				ghResDepth.push(d);
				ghResVal.push(res);
				ghResFinite.push(res);
			}
			if (reconMask[k] && isNum(vCorr)) {
				const dr = vCorr - vRaw;
				bhDeltaDepth.push(d);
				bhDeltaVal.push(dr);
			}

			const dc = isNum(dcali?.[idx])
				? dcali![idx]!
				: isNum(cali?.[idx]) && isNum(bs?.[idx])
					? cali![idx]! - bs![idx]!
					: null;
			if (dc !== null && !isCoalArr[k]) {
				const dy = reconMask[k] && isNum(vCorr) ? vCorr - vRaw : isNum(vSyn) ? vSyn - vRaw : null;
				if (dy !== null) {
					dcaliX.push(dc);
					dcaliY.push(dy);
					dcaliDepth.push(d);
					dcaliIsBh.push(reconMask[k] ? 1 : 0);
				}
			}
		}

		// Left subplot: Residual & Δ Recovery vs Depth
		if (ghResVal.length > 0) {
			traces.push({
				type: 'scattergl',
				mode: 'markers',
				name: `Good-Hole Residual (${synTag} − ${curveTag})`,
				x: ghResVal,
				y: ghResDepth,
				xaxis: 'x1',
				yaxis: 'y1',
				marker: { size: 3.5, color: 'rgba(15, 118, 110, 0.55)' },
				hovertemplate: `Depth: %{y:.1f} ${unitLbl}<br>Good-Hole Residual: %{x:+.3f} ${unitStr}<extra></extra>`
			});
		}
		if (bhDeltaVal.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Badhole Recovery (${corrTag} − ${curveTag})`,
				x: bhDeltaVal,
				y: bhDeltaDepth,
				xaxis: 'x1',
				yaxis: 'y1',
				marker: {
					size: 6,
					symbol: 'diamond',
					color: isNphiView ? '#0284C7' : '#D97706',
					line: { color: isNphiView ? '#0C4A6E' : '#78350F', width: 0.7 }
				},
				hovertemplate: `Depth: %{y:.1f} ${unitLbl}<br>Badhole Δ${curveTag}: %{x:+.3f} ${unitStr}<extra></extra>`
			});
		}

		const hasDcaliScatter = dcaliX.length >= 5;
		if (hasDcaliScatter) {
			const gx: number[] = [];
			const gy: number[] = [];
			const gd: number[] = [];
			const bx: number[] = [];
			const by: number[] = [];
			const bd: number[] = [];
			for (let i = 0; i < dcaliX.length; i++) {
				if (dcaliIsBh[i] === 1) {
					bx.push(dcaliX[i]);
					by.push(dcaliY[i]);
					bd.push(dcaliDepth[i]);
				} else {
					gx.push(dcaliX[i]);
					gy.push(dcaliY[i]);
					gd.push(dcaliDepth[i]);
				}
			}
			if (gx.length > 0) {
				traces.push({
					type: 'scattergl',
					mode: 'markers',
					name: 'Gauge Hole (vs DCALI)',
					x: gx,
					y: gy,
					customdata: gd,
					xaxis: 'x2',
					yaxis: 'y2',
					marker: { size: 4, color: 'rgba(100, 116, 139, 0.45)' },
					hovertemplate: `DCALI: %{x:+.2f} in<br>Residual: %{y:+.3f} ${unitStr}<br>Depth: %{customdata:.1f} ${unitLbl}<extra></extra>`
				});
			}
			if (bx.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'Badhole (vs DCALI)',
					x: bx,
					y: by,
					customdata: bd,
					xaxis: 'x2',
					yaxis: 'y2',
					marker: {
						size: 6,
						symbol: 'diamond',
						color: isNphiView ? '#0284C7' : '#DC2626',
						line: { color: isNphiView ? '#0C4A6E' : '#7F1D1D', width: 0.7 }
					},
					hovertemplate: `DCALI: %{x:+.2f} in<br>Δ${curveTag} Recovery: %{y:+.3f} ${unitStr}<br>Depth: %{customdata:.1f} ${unitLbl}<extra></extra>`
				});
			}
		} else if (ghResFinite.length > 0) {
			traces.push({
				type: 'histogram',
				name: 'Good-Hole Residual Dist.',
				x: ghResFinite,
				xaxis: 'x2',
				yaxis: 'y2',
				nbinsx: 24,
				marker: { color: 'rgba(15, 118, 110, 0.65)', line: { color: '#0F766E', width: 0.6 } },
				hovertemplate: `Residual: %{x:+.3f} ${unitStr}<br>Count: %{y}<extra></extra>`
			});
		}

		const shapes: any[] = [
			{
				type: 'line',
				xref: 'x1',
				yref: 'y1',
				x0: 0,
				x1: 0,
				y0: minD,
				y1: maxD,
				line: { color: '#334155', width: 1.1 }
			},
			{
				type: 'line',
				xref: 'x1',
				yref: 'y1',
				x0: -tolGuide,
				x1: -tolGuide,
				y0: minD,
				y1: maxD,
				line: { color: '#059669', width: 0.9, dash: 'dot' }
			},
			{
				type: 'line',
				xref: 'x1',
				yref: 'y1',
				x0: tolGuide,
				x1: tolGuide,
				y0: minD,
				y1: maxD,
				line: { color: '#059669', width: 0.9, dash: 'dot' }
			}
		];

		return {
			traces,
			layout: {
				dragmode: 'pan',
				margin: { l: 54, r: 18, t: 34, b: 46 },
				paper_bgcolor: 'white',
				plot_bgcolor: '#FAFAFA',
				font: { family: 'Inter, system-ui, sans-serif', size: 10, color: '#1E293B' },
				shapes,
				xaxis: {
					domain: [0, 0.52],
					title: { text: `Residual / Δ${curveTag} Recovery (${unitStr})`, font: { size: 9.5 } },
					gridcolor: '#E2E8F0',
					fixedrange: true,
					zeroline: false
				},
				yaxis: {
					title: { text: `Depth (${unitLbl})`, font: { size: 10 } },
					range: [maxD, minD],
					fixedrange: false,
					gridcolor: '#E2E8F0'
				},
				xaxis2: {
					domain: [0.60, 1.0],
					anchor: 'y2',
					title: {
						text: hasDcaliScatter
							? 'Caliper Excess DCALI (in)'
							: `Good-Hole Residual (${unitStr})`,
						font: { size: 9.5 }
					},
					gridcolor: '#E2E8F0'
				},
				yaxis2: {
					anchor: 'x2',
					title: {
						text: hasDcaliScatter ? `Δ${curveTag} / Residual (${unitStr})` : 'Sample Count',
						font: { size: 9.5 }
					},
					gridcolor: '#E2E8F0'
				},
				annotations: [
					{
						text: `${curveTag} Depth Residual & Badhole Recovery`,
						xref: 'paper',
						yref: 'paper',
						x: 0.26,
						y: 1.05,
						showarrow: false,
						font: { size: 10.5, color: '#0F172A' }
					},
					{
						text: hasDcaliScatter
							? `Δ${curveTag} Recovery vs. Hole Enlargement (DCALI)`
							: `${curveTag} Good-Hole Residual Histogram`,
						xref: 'paper',
						yref: 'paper',
						x: 0.8,
						y: 1.05,
						showarrow: false,
						font: { size: 10.5, color: '#0F172A' }
					}
				],
				legend: {
					orientation: 'h',
					y: -0.17,
					x: 0,
					font: { size: 8.5 }
				},
				hovermode: 'closest'
			},
			headerTracks: []
		};
	}

	// -------------------------------------------------------------------------
	// VIEW 1: 4-TRACK DEPTH QC (Borehole · Predictors · RHOB · Impact)
	// -------------------------------------------------------------------------
	const traces: any[] = [];
	const shapes: any[] = [];

	// Shaded badhole (red) and coal (slate) horizontal bands spanning all 4 tracks
	const bhSpans = buildFlagIntervals(depthsDisp, isBhArr);
	for (const [y0, y1] of bhSpans) {
		shapes.push({
			type: 'rect',
			xref: 'paper',
			yref: 'y',
			x0: 0,
			x1: 1,
			y0,
			y1,
			fillcolor: 'rgba(239, 68, 68, 0.11)',
			line: { width: 0 },
			layer: 'below'
		});
	}
	const coalSpans = buildFlagIntervals(depthsDisp, isCoalArr);
	for (const [y0, y1] of coalSpans) {
		shapes.push({
			type: 'rect',
			xref: 'paper',
			yref: 'y',
			x0: 0,
			x1: 1,
			y0,
			y1,
			fillcolor: 'rgba(15, 23, 42, 0.16)',
			line: { width: 0 },
			layer: 'below'
		});
	}

	// Track 1 (x1): Borehole (CALI vs BS, or DCALI) + optional DRHO overlay
	const caliVals = indices.map((i) => (isNum(cali?.[i]) ? cali![i]! : null));
	const bsVals = indices.map((i) =>
		isNum(bs?.[i]) ? bs![i]! : params.bitsizeDefault ?? null
	);
	const hasCali = caliVals.some((v) => v !== null);
	const caliMaxEarly = hasCali
		? Math.max(16, Math.ceil(Math.max(...caliVals.filter((v): v is number => v !== null)) + 1))
		: 16;
	const hasDcaliOnlyEarly = !hasCali && Boolean(dcali && indices.some((i) => isNum(dcali[i])));
	const dcaliMaxEarly = hasDcaliOnlyEarly
		? Math.max(4, Math.ceil(Math.max(...indices.map((i) => (isNum(dcali?.[i]) ? dcali![i]! : 0)))))
		: 6;
	const t1Lo = hasCali ? 6 : hasDcaliOnlyEarly ? -1 : 0;
	const t1Hi = hasCali ? caliMaxEarly : hasDcaliOnlyEarly ? dcaliMaxEarly : 1;

	if (hasCali) {
		if (bsVals.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Bit Size (BS)',
				x: bsVals,
				y: depthsDisp,
				xaxis: 'x1',
				yaxis: 'y',
				line: { color: '#64748B', width: 1.0, dash: 'dash' },
				hovertemplate: `BS: %{x:.2f} in<extra></extra>`
			});
		}
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'CALI',
			x: caliVals,
			y: depthsDisp,
			xaxis: 'x1',
			yaxis: 'y',
			fill: bsVals.some((v) => v !== null) ? 'tonextx' : 'none',
			fillcolor: 'rgba(245, 158, 11, 0.22)',
			line: { color: '#B45309', width: 1.25 },
			hovertemplate: `CALI: %{x:.2f} in<extra></extra>`
		});
	} else if (hasDcaliOnlyEarly && dcali) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'DCALI',
			x: indices.map((i) => (isNum(dcali[i]) ? dcali[i]! : null)),
			y: depthsDisp,
			xaxis: 'x1',
			yaxis: 'y',
			line: { color: '#B45309', width: 1.25 },
			hovertemplate: `DCALI: %{x:+.2f} in<extra></extra>`
		});
	} else {
		// Show BADHOLE flag ribbon if no CALI/DCALI curve is present
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'BADHOLE Flag',
			x: isBhArr.map((b) => (b ? 1 : 0)),
			y: depthsDisp,
			xaxis: 'x1',
			yaxis: 'y',
			fill: 'tozerox',
			fillcolor: 'rgba(239, 68, 68, 0.25)',
			line: { color: '#DC2626', width: 1.1 },
			hovertemplate: `BADHOLE: %{x}<extra></extra>`
		});
	}
	const hasDrhoTrack1 = Boolean(drhoInfo && indices.some((i) => isNum(drhoInfo.values[i])));
	if (hasDrhoTrack1 && drhoInfo) {
		const drhoRaw = indices.map((i) => (isNum(drhoInfo.values[i]) ? drhoInfo.values[i]! : null));
		// Map DRHO [-0.25..+0.25 g/cc] onto Track 1 [t1Lo..t1Hi]
		const drhoMapped = drhoRaw.map((v) =>
			v !== null ? t1Lo + ((Math.max(-0.25, Math.min(0.25, v)) + 0.25) / 0.5) * (t1Hi - t1Lo) : null
		);
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: `${drhoInfo.name} (-0.25..+0.25)`,
			x: drhoMapped,
			customdata: drhoRaw,
			y: depthsDisp,
			xaxis: 'x1',
			yaxis: 'y',
			line: { color: '#E11D48', width: 1.0, dash: 'dot' },
			hovertemplate: `${drhoInfo.name}: %{customdata:+.3f} g/cc<extra></extra>`
		});
	}

	// -------------------------------------------------------------------------
	// VIEW 1B: SONIC DEPTH QC (Borehole · GR · DTC · [DTS] · Vp/Vs or ΔDTC)
	// -------------------------------------------------------------------------
	if (depthTrackGroup === 'sonic' && (dtcInfo || dtsInfo)) {
		const dtcUnitLbl = dtcPlotScale > 1.5 ? 'µs/m' : 'µs/ft';
		const dtsUnitLbl = dtsPlotScale > 1.5 ? 'µs/m' : 'µs/ft';
		const dtcLoAxis = Math.round(40 * dtcPlotScale);
		const dtcHiAxis = Math.round(160 * dtcPlotScale);
		const dtsLoAxis = Math.round(70 * dtsPlotScale);
		const dtsHiAxis = Math.round(360 * dtsPlotScale);
		const hasDtsCurve = Boolean(dtsInfo);
		const hasDtcCurve = Boolean(dtcInfo);
		const hasBothSonic = hasDtcCurve && hasDtsCurve;
		const hasDtcSyn = Boolean(dtcSyn && dtcSyn.some((v) => isNum(v)));
		const hasDtcCorrPts = Boolean(dtcCorr && dtcCorr.some((v) => isNum(v)) && isDtcReconArr.some(Boolean));
		const hasDtsSyn = Boolean(dtsSyn && dtsSyn.some((v) => isNum(v)));
		const hasDtsCorrPts = Boolean(dtsCorr && dtsCorr.some((v) => isNum(v)) && isDtsReconArr.some(Boolean));

		// Track 2 (x2): Gamma Ray
		if (grInfo) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: grInfo.name,
				x: indices.map((i) => (isNum(grInfo.values[i]) ? grInfo.values[i]! : null)),
				y: depthsDisp,
				xaxis: 'x2',
				yaxis: 'y',
				line: { color: '#15803D', width: 1.2 },
				hovertemplate: `${grInfo.name}: %{x:.1f} gAPI<extra></extra>`
			});
		}

		// Track 3 (x3): DTC (Raw · SYN · Recon) when present, else DTS
		const dtcAxis = 'x3';
		const dtsAxis = hasDtcCurve ? 'x4' : 'x3';
		const sonicImpactAxis = hasBothSonic ? 'x5' : 'x4';

		if (hasDtcCurve && dtcInfo) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `Raw ${dtcInfo.name}`,
				x: indices.map((i) => (isNum(dtcRaw[i]) ? dtcRaw[i]! : null)),
				y: depthsDisp,
				xaxis: dtcAxis,
				yaxis: 'y',
				line: { color: '#6D28D9', width: 1.25 },
				hovertemplate: `Raw ${dtcInfo.name}: %{x:.1f} ${dtcUnitLbl}<extra></extra>`
			});
			if (hasDtcSyn && dtcSyn) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'DTC_SYN (QC)',
					x: indices.map((i) => (isNum(dtcSyn[i]) ? dtcSyn[i]! : null)),
					y: depthsDisp,
					xaxis: dtcAxis,
					yaxis: 'y',
					line: { color: '#0D9488', width: 1.1, dash: 'dot' },
					hovertemplate: `DTC_SYN: %{x:.1f} ${dtcUnitLbl}<extra></extra>`
				});
			}
			if (hasDtcCorrPts && dtcCorr) {
				traces.push({
					type: 'scatter',
					mode: 'lines+markers',
					name: 'DTC_CORR (Badhole)',
					x: indices.map((i, k) => (isDtcReconArr[k] && isNum(dtcCorr[i]) ? dtcCorr[i]! : null)),
					y: depthsDisp,
					xaxis: dtcAxis,
					yaxis: 'y',
					line: { color: '#C026D3', width: 2.0 },
					marker: { size: 4.5, color: '#C026D3' },
					connectgaps: false,
					hovertemplate: `DTC_CORR: %{x:.1f} ${dtcUnitLbl}<extra></extra>`
				});
			}
		}

		if (hasDtsCurve && dtsInfo) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `Raw ${dtsInfo.name}`,
				x: indices.map((i) => (isNum(dtsRaw[i]) ? dtsRaw[i]! : null)),
				y: depthsDisp,
				xaxis: dtsAxis,
				yaxis: 'y',
				line: { color: '#0F766E', width: 1.25 },
				hovertemplate: `Raw ${dtsInfo.name}: %{x:.1f} ${dtsUnitLbl}<extra></extra>`
			});
			if (hasDtsSyn && dtsSyn) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'DTS_SYN (QC)',
					x: indices.map((i) => (isNum(dtsSyn[i]) ? dtsSyn[i]! : null)),
					y: depthsDisp,
					xaxis: dtsAxis,
					yaxis: 'y',
					line: { color: '#0284C7', width: 1.1, dash: 'dot' },
					hovertemplate: `DTS_SYN: %{x:.1f} ${dtsUnitLbl}<extra></extra>`
				});
			}
			if (hasDtsCorrPts && dtsCorr) {
				traces.push({
					type: 'scatter',
					mode: 'lines+markers',
					name: 'DTS_CORR (Badhole)',
					x: indices.map((i, k) => (isDtsReconArr[k] && isNum(dtsCorr[i]) ? dtsCorr[i]! : null)),
					y: depthsDisp,
					xaxis: dtsAxis,
					yaxis: 'y',
					line: { color: '#D97706', width: 2.0 },
					marker: { size: 4.5, color: '#D97706' },
					connectgaps: false,
					hovertemplate: `DTS_CORR: %{x:.1f} ${dtsUnitLbl}<extra></extra>`
				});
			}
		}

		// Rightmost Sonic Impact Track: Vp/Vs (when both DTC & DTS exist) OR ΔDTC Recovery
		if (hasBothSonic) {
			const vpVsRaw = indices.map((i) => {
				const c = dtcRaw[i];
				const s = dtsRaw[i];
				if (!isNum(c) || !isNum(s) || c <= 0 || s <= 0) return null;
				return (s / dtsPlotScale) / (c / dtcPlotScale);
			});
			const vpVsRecon = indices.map((i, k) => {
				const c = isDtcReconArr[k] && isNum(dtcCorr?.[i]) ? dtcCorr![i]! : dtcRaw[i];
				const s = isDtsReconArr[k] && isNum(dtsCorr?.[i]) ? dtsCorr![i]! : dtsRaw[i];
				if (!isNum(c) || !isNum(s) || c <= 0 || s <= 0) return null;
				return (s / dtsPlotScale) / (c / dtcPlotScale);
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Vp/Vs (Raw)',
				x: vpVsRaw,
				y: depthsDisp,
				xaxis: sonicImpactAxis,
				yaxis: 'y',
				line: { color: '#94A3B8', width: 1.1, dash: 'dot' },
				hovertemplate: `Vp/Vs Raw: %{x:.2f}<extra></extra>`
			});
			if (hasDtcCorrPts || hasDtsCorrPts) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Vp/Vs (Reconstructed)',
					x: vpVsRecon,
					y: depthsDisp,
					xaxis: sonicImpactAxis,
					yaxis: 'y',
					line: { color: '#0F766E', width: 1.5 },
					hovertemplate: `Vp/Vs Reconstructed: %{x:.2f}<extra></extra>`
				});
			}
			// Physical Vp/Vs bounds (1.42 = Poisson's ratio 0; 3.0 = unconsolidated upper bound)
			for (const bVal of [1.42, 3.0]) {
				shapes.push({
					type: 'line',
					xref: sonicImpactAxis,
					yref: 'y',
					x0: bVal,
					x1: bVal,
					y0: minD,
					y1: maxD,
					line: { color: '#DC2626', width: 0.9, dash: 'dash' }
				});
			}
		} else if (hasDtcCurve) {
			const ghDtcRes = indices.map((i, k) => {
				if (isBhArr[k] || isCoalArr[k] || isDtcReconArr[k]) return null;
				const r = dtcRaw[i];
				const s = dtcSyn?.[i];
				return isNum(r) && isNum(s) ? s - r : null;
			});
			const bhDtcDelta = indices.map((i, k) => {
				if (!isDtcReconArr[k]) return null;
				const r = dtcRaw[i];
				const c = dtcCorr?.[i];
				return isNum(r) && isNum(c) ? c - r : null;
			});
			if (ghDtcRes.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'DTC Good-Hole Res',
					x: ghDtcRes,
					y: depthsDisp,
					xaxis: sonicImpactAxis,
					yaxis: 'y',
					line: { color: 'rgba(15, 118, 110, 0.7)', width: 1.0 },
					hovertemplate: `DTC Residual: %{x:+.1f} ${dtcUnitLbl}<extra></extra>`
				});
			}
			if (bhDtcDelta.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines+markers',
					name: 'Badhole ΔDTC',
					x: bhDtcDelta,
					y: depthsDisp,
					xaxis: sonicImpactAxis,
					yaxis: 'y',
					line: { color: '#C026D3', width: 1.6 },
					marker: { size: 4, color: '#C026D3' },
					connectgaps: false,
					hovertemplate: `Badhole ΔDTC: %{x:+.1f} ${dtcUnitLbl}<extra></extra>`
				});
			}
			shapes.push({
				type: 'line',
				xref: sonicImpactAxis,
				yref: 'y',
				x0: 0,
				x1: 0,
				y0: minD,
				y1: maxD,
				line: { color: '#475569', width: 1.0, dash: 'dash' }
			});
		}

		const hasBsSonic = hasCali && bsVals.some((v) => v !== null);
		const sDom1: [number, number] = hasBothSonic ? [0.0, 0.16] : [0.0, 0.21];
		const sDom2: [number, number] = hasBothSonic ? [0.185, 0.34] : [0.24, 0.43];
		const sDom3: [number, number] = hasBothSonic ? [0.365, 0.565] : [0.46, 0.73];
		const sDom4: [number, number] = [0.59, 0.79];
		const sDom5: [number, number] = hasBothSonic ? [0.815, 1.0] : [0.76, 1.0];

		const sonicTrack1Items: TrackHeaderItem[] = [
			...(hasCali
				? [
						{ traceName: 'CALI', label: 'CALI', title: 'Caliper (in)', color: '#B45309', kind: 'solid' as const },
						...(hasBsSonic
							? [{ traceName: 'Bit Size (BS)', label: 'BS', title: 'Bit Size (in)', color: '#64748B', kind: 'dashed' as const }]
							: [])
					]
				: hasDcaliOnlyEarly
					? [{ traceName: 'DCALI', label: 'DCALI', title: 'Caliper Excess (in)', color: '#B45309', kind: 'solid' as const }]
					: [{ traceName: 'BADHOLE Flag', label: 'BADHOLE', title: 'Badhole Flag', color: '#DC2626', kind: 'fill' as const }]),
			...(hasDrhoTrack1 && drhoInfo
				? [{ traceName: `${drhoInfo.name} (-0.25..+0.25)`, label: drhoInfo.name, title: `${drhoInfo.name} (-0.25..+0.25 g/cc)`, color: '#E11D48', kind: 'dotted' as const }]
				: [])
		];

		const sonicHeaderTracks: TrackHeaderSpec[] = [
			{
				key: 'borehole',
				title: hasCali ? 'Borehole (in)' : hasDcaliOnlyEarly ? 'DCALI (in)' : 'Badhole',
				leftLabel: String(t1Lo),
				rightLabel: String(t1Hi),
				secondaryLeftLabel: hasDrhoTrack1 ? '-0.25' : undefined,
				secondaryRightLabel: hasDrhoTrack1 ? '+0.25' : undefined,
				secondaryColor: hasDrhoTrack1 ? '#E11D48' : undefined,
				domain: sDom1,
				items: sonicTrack1Items
			},
			{
				key: 'gr',
				title: grInfo ? `${grInfo.name} (gAPI)` : 'Gamma Ray',
				leftLabel: '0',
				rightLabel: '150',
				domain: sDom2,
				items: grInfo
					? [{ traceName: grInfo.name, label: grInfo.name, title: `${grInfo.name} (gAPI)`, color: '#15803D', kind: 'solid' }]
					: []
			},
			...(hasDtcCurve && dtcInfo
				? [
						{
							key: 'dtc',
							title: `DTC (${dtcUnitLbl})`,
							leftLabel: String(dtcHiAxis),
							rightLabel: String(dtcLoAxis),
							reversed: true,
							domain: sDom3,
							items: [
								{ traceName: `Raw ${dtcInfo.name}`, label: 'Raw', title: `Raw ${dtcInfo.name} (${dtcUnitLbl})`, color: '#6D28D9', kind: 'solid' as const },
								...(hasDtcSyn ? [{ traceName: 'DTC_SYN (QC)', label: 'SYN', title: 'Out-of-fold synthetic DTC_SYN for good-hole QC', color: '#0D9488', kind: 'dotted' as const }] : []),
								...(hasDtcCorrPts ? [{ traceName: 'DTC_CORR (Badhole)', label: 'Recon', title: 'Badhole / cycle-skip repaired DTC_CORR', color: '#C026D3', kind: 'solid' as const, emphasized: true }] : [])
							]
						}
					]
				: []),
			...(hasDtsCurve && dtsInfo
				? [
						{
							key: 'dts',
							title: `DTS (${dtsUnitLbl})`,
							leftLabel: String(dtsHiAxis),
							rightLabel: String(dtsLoAxis),
							reversed: true,
							domain: hasDtcCurve ? sDom4 : sDom3,
							items: [
								{ traceName: `Raw ${dtsInfo.name}`, label: 'Raw', title: `Raw ${dtsInfo.name} (${dtsUnitLbl})`, color: '#0F766E', kind: 'solid' as const },
								...(hasDtsSyn ? [{ traceName: 'DTS_SYN (QC)', label: 'SYN', title: 'Out-of-fold synthetic DTS_SYN for good-hole QC', color: '#0284C7', kind: 'dotted' as const }] : []),
								...(hasDtsCorrPts ? [{ traceName: 'DTS_CORR (Badhole)', label: 'Recon', title: 'Badhole-repaired DTS_CORR', color: '#D97706', kind: 'solid' as const, emphasized: true }] : [])
							]
						}
					]
				: []),
			{
				key: 'sonic_impact',
				title: hasBothSonic ? 'Vp/Vs (1.42–3.0)' : `ΔDTC (${dtcUnitLbl})`,
				leftLabel: hasBothSonic ? '1.3' : String(-Math.round(50 * dtcPlotScale)),
				rightLabel: hasBothSonic ? '3.2' : String(Math.round(50 * dtcPlotScale)),
				domain: sDom5,
				items: hasBothSonic
					? [
							{ traceName: 'Vp/Vs (Raw)', label: 'Raw', title: 'Raw DTS/DTC ratio', color: '#94A3B8', kind: 'dotted' as const },
							...(hasDtcCorrPts || hasDtsCorrPts
								? [{ traceName: 'Vp/Vs (Reconstructed)', label: 'Recon', title: 'Reconstructed DTS/DTC ratio', color: '#0F766E', kind: 'solid' as const, emphasized: true }]
								: [])
						]
					: [
							...(hasDtcSyn ? [{ traceName: 'DTC Good-Hole Res', label: 'Res', title: 'Good-hole residual (DTC_SYN − DTC)', color: '#0F766E', kind: 'solid' as const }] : []),
							...(hasDtcCorrPts ? [{ traceName: 'Badhole ΔDTC', label: 'ΔDTC', title: 'Badhole recovery (DTC_CORR − DTC)', color: '#C026D3', kind: 'solid' as const, emphasized: true }] : [])
						]
			}
		];

		const baseSonicAxis = {
			anchor: 'y',
			side: 'bottom',
			title: undefined,
			automargin: false,
			showgrid: true,
			gridcolor: '#E2E8F0',
			zeroline: false,
			fixedrange: true,
			tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
		};
		const sonicExtraAxes: Record<string, any> = hasBothSonic
			? {
					xaxis3: { ...baseSonicAxis, domain: sDom3, range: [dtcHiAxis, dtcLoAxis] },
					xaxis4: { ...baseSonicAxis, domain: sDom4, range: [dtsHiAxis, dtsLoAxis] },
					xaxis5: { ...baseSonicAxis, domain: sDom5, range: [1.3, 3.2] }
				}
			: hasDtcCurve
				? {
						xaxis3: { ...baseSonicAxis, domain: sDom3, range: [dtcHiAxis, dtcLoAxis] },
						xaxis4: {
							...baseSonicAxis,
							domain: sDom5,
							range: [-Math.round(50 * dtcPlotScale), Math.round(50 * dtcPlotScale)]
						}
					}
				: {
						xaxis3: { ...baseSonicAxis, domain: sDom3, range: [dtsHiAxis, dtsLoAxis] },
						xaxis4: { ...baseSonicAxis, domain: sDom5, range: [1.3, 3.2] }
					};

		return {
			traces,
			headerTracks: sonicHeaderTracks,
			layout: {
				dragmode: 'pan',
				showlegend: false,
				margin: { l: TRACK_HEADER_MARGIN_L, r: TRACK_HEADER_MARGIN_R, t: 6, b: 24 },
				paper_bgcolor: '#FFFFFF',
				plot_bgcolor: '#FFFFFF',
				font: { family: 'Inter, system-ui, sans-serif', size: 9.5, color: '#1E293B' },
				shapes,
				yaxis: {
					title: { text: `Depth (${unitLbl})`, standoff: 6, font: { size: 10, color: '#334155' } },
					range: [maxD, minD],
					automargin: false,
					fixedrange: false,
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					tickfont: { family: 'JetBrains Mono', size: 9.5, color: '#64748B' }
				},
				xaxis: { ...baseSonicAxis, domain: sDom1, range: [t1Lo, t1Hi] },
				xaxis2: { ...baseSonicAxis, domain: sDom2, range: [0, 150] },
				...sonicExtraAxes,
				hovermode: 'y unified'
			}
		};
	}

	// Track 2 (x2): Predictors (GR 0–150 API + DTC 140→40 us/ft mapped onto 0–150, or NPHI)
	if (grInfo) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: grInfo.name,
			x: indices.map((i) => (isNum(grInfo.values[i]) ? grInfo.values[i]! : null)),
			y: depthsDisp,
			xaxis: 'x2',
			yaxis: 'y',
			line: { color: '#15803D', width: 1.2 },
			hovertemplate: `${grInfo.name}: %{x:.1f} gAPI<extra></extra>`
		});
	}
	const hasDtcOverlay = Boolean(dtcInfo && dtcCorr && dtcCorr.some((v) => isNum(v)) && isDtcReconArr.some(Boolean));
	if (dtcInfo) {
		const dtcUnitT2 = dtcPlotScale > 1.5 ? 'µs/m' : 'µs/ft';
		const dtRaw = indices.map((i) => (isNum(dtcInfo.values[i]) ? dtcInfo.values[i]! : null));
		// Map DTC [140..40 us/ft] (auto-scaled for metric us/m) -> [0..150] on x2
		const dtMapped = dtRaw.map((v) => (v !== null ? ((140 - v / dtcPlotScale) / 100) * 150 : null));
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: `${dtcInfo.name} (140→40)`,
			x: dtMapped,
			customdata: dtRaw,
			y: depthsDisp,
			xaxis: 'x2',
			yaxis: 'y',
			line: { color: '#7C3AED', width: 1.15, dash: '4px,2px' },
			hovertemplate: `${dtcInfo.name}: %{customdata:.1f} ${dtcUnitT2}<extra></extra>`
		});
		if (hasDtcOverlay && dtcCorr) {
			const dtCorrOnlyBh = indices.map((i, k) =>
				isDtcReconArr[k] && isNum(dtcCorr[i]) ? dtcCorr[i]! : null
			);
			const dtCorrMapped = dtCorrOnlyBh.map((v) =>
				v !== null ? ((140 - v / dtcPlotScale) / 100) * 150 : null
			);
			traces.push({
				type: 'scatter',
				mode: 'lines+markers',
				name: 'DTC_CORR (Badhole)',
				x: dtCorrMapped,
				customdata: dtCorrOnlyBh,
				y: depthsDisp,
				xaxis: 'x2',
				yaxis: 'y',
				line: { color: '#C026D3', width: 1.8 },
				marker: { size: 4, color: '#C026D3' },
				connectgaps: false,
				hovertemplate: `DTC_CORR: %{customdata:.1f} ${dtcUnitT2}<extra></extra>`
			});
		}
	} else if (nphiInfo) {
		const npRaw = indices.map((i) => (isNum(nphiInfo.values[i]) ? nphiInfo.values[i]! : null));
		const npMapped = npRaw.map((v) => (v !== null ? ((0.45 - v) / 0.6) * 150 : null));
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: `${nphiInfo.name} (0.45→-0.15)`,
			x: npMapped,
			customdata: npRaw,
			y: depthsDisp,
			xaxis: 'x2',
			yaxis: 'y',
			line: { color: '#2563EB', width: 1.15, dash: '4px,2px' },
			hovertemplate: `${nphiInfo.name}: %{customdata:.3f} v/v<extra></extra>`
		});
	}

	// Track 3 (x3): RHOB Raw vs RHOB_SYN (good-hole QC) vs RHOB_DEN_CORR (spliced)
	const rawRhobTrack = indices.map((i) => (isNum(rhobRaw[i]) ? rhobRaw[i]! : null));
	traces.push({
		type: 'scatter',
		mode: 'lines',
		name: `Raw ${rhobRawInfo.name}`,
		x: rawRhobTrack,
		y: depthsDisp,
		xaxis: 'x3',
		yaxis: 'y',
		line: { color: '#991B1B', width: 1.3 },
		hovertemplate: `Raw ${rhobRawInfo.name}: %{x:.3f} g/cc<extra></extra>`
	});
	if (rhobSyn && rhobSyn.some((v) => isNum(v))) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'RHOB_SYN (QC)',
			x: indices.map((i) => (isNum(rhobSyn[i]) ? rhobSyn[i]! : null)),
			y: depthsDisp,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: '#0D9488', width: 1.1, dash: 'dot' },
			hovertemplate: `RHOB_SYN: %{x:.3f} g/cc<extra></extra>`
		});
	}
	if (rhobCorr && rhobCorr.some((v) => isNum(v))) {
		// Include k-1 / k+1 good-hole anchor vertices so the reconstructed trace visibly connects
		// to the raw curve at both shoulders, while drawing markers only on repaired interior points.
		const corrOnlyBh: (number | null)[] = [];
		const corrMarkerSizes: number[] = [];
		const corrMarkerSymbols: string[] = [];
		for (let k = 0; k < indices.length; k++) {
			const i = indices[k];
			if (isReconArr[k] && isNum(rhobCorr[i])) {
				corrOnlyBh.push(rhobCorr[i]!);
				corrMarkerSizes.push(4);
				const fVal = denFlag?.[i];
				corrMarkerSymbols.push(isNum(fVal) && fVal >= 1.5 && fVal < 2.5 ? 'diamond' : 'circle');
			} else {
				const adjRep =
					(k > 0 && isReconArr[k - 1]) || (k + 1 < indices.length && isReconArr[k + 1]);
				if (adjRep && isNum(rhobRaw[i])) {
					corrOnlyBh.push(rhobRaw[i]!);
					corrMarkerSizes.push(0);
					corrMarkerSymbols.push('circle');
				} else {
					corrOnlyBh.push(null);
					corrMarkerSizes.push(0);
					corrMarkerSymbols.push('circle');
				}
			}
		}
		traces.push({
			type: 'scatter',
			mode: 'lines+markers',
			name: 'RHOB_DEN_CORR (Badhole)',
			x: corrOnlyBh,
			y: depthsDisp,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: '#D97706', width: 2.0 },
			marker: { size: corrMarkerSizes, symbol: corrMarkerSymbols, color: '#D97706' },
			connectgaps: false,
			hovertemplate: `RHOB_DEN_CORR: %{x:.3f} g/cc<extra></extra>`
		});
	}

	// Track 4 (optional x4 when NPHI recon/synthetic exists): Neutron Porosity
	const impactAxis = hasNphiTrack ? 'x5' : 'x4';
	if (hasNphiTrack && nphiRawInfo) {
		const rawNphiTrack = indices.map((i) => (isNum(nphiRaw[i]) ? nphiRaw[i]! : null));
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: `Raw ${nphiRawInfo.name}`,
			x: rawNphiTrack,
			y: depthsDisp,
			xaxis: 'x4',
			yaxis: 'y',
			line: { color: '#1D4ED8', width: 1.25 },
			hovertemplate: `Raw ${nphiRawInfo.name}: %{x:.3f} v/v<extra></extra>`
		});
		if (nphiSyn && nphiSyn.some((v) => isNum(v))) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI_SYN (QC)',
				x: indices.map((i) => (isNum(nphiSyn[i]) ? nphiSyn[i]! : null)),
				y: depthsDisp,
				xaxis: 'x4',
				yaxis: 'y',
				line: { color: '#0D9488', width: 1.1, dash: 'dot' },
				hovertemplate: `NPHI_SYN: %{x:.3f} v/v<extra></extra>`
			});
		}
		if (nphiCorr && nphiCorr.some((v) => isNum(v))) {
			const nphiOnlyBh: (number | null)[] = [];
			const nphiMarkerSizes: number[] = [];
			const nphiMarkerSymbols: string[] = [];
			for (let k = 0; k < indices.length; k++) {
				const i = indices[k];
				if (isNphiReconArr[k] && isNum(nphiCorr[i])) {
					nphiOnlyBh.push(nphiCorr[i]!);
					nphiMarkerSizes.push(4);
					const fVal = neuFlag?.[i];
					nphiMarkerSymbols.push(isNum(fVal) && fVal >= 1.5 && fVal < 2.5 ? 'diamond' : 'circle');
				} else {
					const adjRep =
						(k > 0 && isNphiReconArr[k - 1]) ||
						(k + 1 < indices.length && isNphiReconArr[k + 1]);
					if (adjRep && isNum(nphiRaw[i])) {
						nphiOnlyBh.push(nphiRaw[i]!);
						nphiMarkerSizes.push(0);
						nphiMarkerSymbols.push('circle');
					} else {
						nphiOnlyBh.push(null);
						nphiMarkerSizes.push(0);
						nphiMarkerSymbols.push('circle');
					}
				}
			}
			traces.push({
				type: 'scatter',
				mode: 'lines+markers',
				name: 'NPHI_NEU_CORR (Badhole)',
				x: nphiOnlyBh,
				y: depthsDisp,
				xaxis: 'x4',
				yaxis: 'y',
				line: { color: '#0284C7', width: 2.0 },
				marker: { size: nphiMarkerSizes, symbol: nphiMarkerSymbols, color: '#0284C7' },
				connectgaps: false,
				hovertemplate: `NPHI_NEU_CORR: %{x:.3f} v/v<extra></extra>`
			});
		}
	}

	// Impact Track (x4 when RHOB-only, x5 when NPHI track is shown): PHID + Core OR ΔRHOB
	if (impactTrack === 'phit') {
		const phidRawArr = indices.map((i) => {
			const r = rhobRaw[i];
			if (!isNum(r)) return null;
			const rma = isNum(rhomCurve?.[i]) ? rhomCurve![i]! : params.rhoMa;
			const rfl = isNum(rhoFlCurve?.[i]) ? rhoFlCurve![i]! : params.rhoFl;
			return calcApparentPhid(r, rma, rfl);
		});
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'PHID (Raw RHOB)',
			x: phidRawArr,
			y: depthsDisp,
			xaxis: impactAxis,
			yaxis: 'y',
			line: { color: '#94A3B8', width: 1.1, dash: 'dot' },
			hovertemplate: `PHID Raw: %{x:.3f} v/v<extra></extra>`
		});
		if (rhobCorr && rhobCorr.some((v) => isNum(v))) {
			const phidRecArr = indices.map((i) => {
				const r = rhobCorr[i];
				if (!isNum(r)) return null;
				const rma = isNum(rhomCurve?.[i]) ? rhomCurve![i]! : params.rhoMa;
				const rfl = isNum(rhoFlCurve?.[i]) ? rhoFlCurve![i]! : params.rhoFl;
				return calcApparentPhid(r, rma, rfl);
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHID (Reconstructed)',
				x: phidRecArr,
				y: depthsDisp,
				xaxis: impactAxis,
				yaxis: 'y',
				line: { color: '#0F766E', width: 1.45 },
				hovertemplate: `PHID Reconstructed: %{x:.3f} v/v<extra></extra>`
			});
		}
		const corePts = extractCorePoints(coreSamples, curves, depthsMeters, indices);
		if (corePts.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Core CPORE (${corePts.length})`,
				x: corePts.map((c) => c.poro),
				y: corePts.map((c) => depthFromMeters(c.depthM, depthUnit)),
				xaxis: impactAxis,
				yaxis: 'y',
				marker: {
					size: 6,
					color: '#1E293B',
					symbol: 'circle',
					line: { color: '#FFFFFF', width: 0.8 }
				},
				hovertemplate: `Core CPORE: %{x:.3f} v/v<br>Depth: %{y:.1f} ${unitLbl}<extra></extra>`
			});
		}
	} else {
		const ghResTrack = indices.map((i, k) => {
			if (isBhArr[k] || isCoalArr[k]) return null;
			const r = rhobRaw[i];
			const s = rhobSyn?.[i];
			return isNum(r) && isNum(s) ? s - r : null;
		});
		const bhDeltaTrack = indices.map((i, k) => {
			if (!isReconArr[k]) return null;
			const r = rhobRaw[i];
			const c = rhobCorr?.[i];
			return isNum(r) && isNum(c) ? c - r : null;
		});
		if (ghResTrack.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Good-Hole Residual',
				x: ghResTrack,
				y: depthsDisp,
				xaxis: impactAxis,
				yaxis: 'y',
				line: { color: 'rgba(15, 118, 110, 0.7)', width: 1.0 },
				hovertemplate: `Residual (Syn − Raw): %{x:+.3f} g/cc<extra></extra>`
			});
		}
		if (bhDeltaTrack.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines+markers',
				name: 'Badhole ΔRHOB',
				x: bhDeltaTrack,
				y: depthsDisp,
				xaxis: impactAxis,
				yaxis: 'y',
				line: { color: '#D97706', width: 1.6 },
				marker: { size: 4, color: '#D97706' },
				connectgaps: false,
				hovertemplate: `Badhole ΔRHOB: %{x:+.3f} g/cc<extra></extra>`
			});
		}
		shapes.push({
			type: 'line',
			xref: impactAxis,
			yref: 'y',
			x0: 0,
			x1: 0,
			y0: minD,
			y1: maxD,
			line: { color: '#475569', width: 1.0, dash: 'dash' }
		});
	}

	const caliMax = hasCali
		? Math.max(16, Math.ceil(Math.max(...caliVals.filter((v): v is number => v !== null)) + 1))
		: 16;
	const hasDcaliOnly = !hasCali && Boolean(dcali && indices.some((i) => isNum(dcali[i])));
	const hasBs = hasCali && bsVals.some((v) => v !== null);
	const hasRhobSyn = Boolean(rhobSyn && rhobSyn.some((v) => isNum(v)));
	const hasRhobCorr = Boolean(rhobCorr && rhobCorr.some((v) => isNum(v)));
	const hasNphiSyn = Boolean(nphiSyn && nphiSyn.some((v) => isNum(v)));
	const hasNphiCorr = Boolean(nphiCorr && nphiCorr.some((v) => isNum(v)) && isNphiReconArr.some(Boolean));
	const corePtsCount =
		impactTrack === 'phit'
			? extractCorePoints(coreSamples, curves, depthsMeters, indices).length
			: 0;

	const track1Items: TrackHeaderItem[] = [
		...(hasCali
			? [
					{ traceName: 'CALI', label: 'CALI', title: 'Caliper (in)', color: '#B45309', kind: 'solid' as const },
					...(hasBs
						? [
								{
									traceName: 'Bit Size (BS)',
									label: 'BS',
									title: 'Bit Size (in)',
									color: '#64748B',
									kind: 'dashed' as const
								}
							]
						: [])
				]
			: hasDcaliOnly
				? [{ traceName: 'DCALI', label: 'DCALI', title: 'Caliper Excess (in)', color: '#B45309', kind: 'solid' as const }]
				: [{ traceName: 'BADHOLE Flag', label: 'BADHOLE', title: 'Badhole Flag', color: '#DC2626', kind: 'fill' as const }]),
		...(hasDrhoTrack1 && drhoInfo
			? [
					{
						traceName: `${drhoInfo.name} (-0.25..+0.25)`,
						label: drhoInfo.name,
						title: `${drhoInfo.name} (-0.25..+0.25 g/cc)`,
						color: '#E11D48',
						kind: 'dotted' as const
					}
				]
			: [])
	];

	const track2Items: TrackHeaderItem[] = [
		...(grInfo
			? [{ traceName: grInfo.name, label: grInfo.name, title: `${grInfo.name} (gAPI)`, color: '#15803D', kind: 'solid' as const }]
			: []),
		...(dtcInfo
			? [
					{
						traceName: `${dtcInfo.name} (140→40)`,
						label: dtcInfo.name,
						title: `${dtcInfo.name} (${Math.round(140 * dtcPlotScale)}→${Math.round(40 * dtcPlotScale)} ${dtcPlotScale > 1.5 ? 'µs/m' : 'µs/ft'})`,
						color: '#7C3AED',
						kind: 'dashed' as const
					},
					...(hasDtcOverlay
						? [
								{
									traceName: 'DTC_CORR (Badhole)',
									label: 'DTC Recon',
									title: 'Badhole / cycle-skip repaired DTC_CORR',
									color: '#C026D3',
									kind: 'solid' as const,
									emphasized: true
								}
							]
						: [])
				]
			: nphiInfo
				? [
						{
							traceName: `${nphiInfo.name} (0.45→-0.15)`,
							label: nphiInfo.name,
							title: `${nphiInfo.name} (0.45→-0.15 v/v)`,
							color: '#2563EB',
							kind: 'dashed' as const
						}
					]
				: [])
	];

	const track3Items: TrackHeaderItem[] = [
		{
			traceName: `Raw ${rhobRawInfo.name}`,
			label: 'Raw',
			title: `Raw ${rhobRawInfo.name} (g/cc)`,
			color: '#991B1B',
			kind: 'solid'
		},
		...(hasRhobSyn
			? [
					{
						traceName: 'RHOB_SYN (QC)',
						label: 'SYN',
						title: 'Continuous synthetic RHOB_SYN for good-hole blind QC',
						color: '#0D9488',
						kind: 'dotted' as const
					}
				]
			: []),
		...(hasRhobCorr
			? [
					{
						traceName: 'RHOB_DEN_CORR (Badhole)',
						label: 'Recon',
						title: 'Badhole-reconstructed RHOB_DEN_CORR',
						color: '#D97706',
						kind: 'solid' as const,
						emphasized: true
					}
				]
			: [])
	];

	const trackNphiItems: TrackHeaderItem[] = nphiRawInfo
		? [
				{
					traceName: `Raw ${nphiRawInfo.name}`,
					label: 'Raw',
					title: `Raw ${nphiRawInfo.name} (v/v)`,
					color: '#1D4ED8',
					kind: 'solid'
				},
				...(hasNphiSyn
					? [
							{
								traceName: 'NPHI_SYN (QC)',
								label: 'SYN',
								title: 'Continuous synthetic NPHI_SYN for good-hole blind QC',
								color: '#0D9488',
								kind: 'dotted' as const
							}
						]
					: []),
				...(hasNphiCorr
					? [
							{
								traceName: 'NPHI_NEU_CORR (Badhole)',
								label: 'Recon',
								title: 'Badhole-reconstructed NPHI_NEU_CORR',
								color: '#0284C7',
								kind: 'solid' as const,
								emphasized: true
							}
						]
					: [])
			]
		: [];

	const track4Items: TrackHeaderItem[] =
		impactTrack === 'phit'
			? [
					{
						traceName: 'PHID (Raw RHOB)',
						label: 'Raw',
						title: 'Apparent density porosity from raw RHOB',
						color: '#94A3B8',
						kind: 'dotted'
					},
					...(hasRhobCorr
						? [
								{
									traceName: 'PHID (Reconstructed)',
									label: 'Recon',
									title: 'Apparent density porosity from reconstructed RHOB',
									color: '#0F766E',
									kind: 'solid' as const,
									emphasized: true
								}
							]
						: []),
					...(corePtsCount > 0
						? [
								{
									traceName: `Core CPORE (${corePtsCount})`,
									label: 'CPORE',
									title: `Core porosity plugs (n=${corePtsCount})`,
									color: '#1E293B',
									kind: 'marker' as const
								}
							]
						: [])
				]
			: [
					...(hasRhobSyn
						? [
								{
									traceName: 'Good-Hole Residual',
									label: 'Res',
									title: 'Good-hole residual (RHOB_SYN − RHOB)',
									color: '#0F766E',
									kind: 'solid' as const
								}
							]
						: []),
					...(hasRhobCorr
						? [
								{
									traceName: 'Badhole ΔRHOB',
									label: 'ΔRHOB',
									title: 'Badhole recovery (RHOB_DEN_CORR − RHOB)',
									color: '#D97706',
									kind: 'solid' as const,
									emphasized: true
								}
							]
						: [])
				];

	const dcaliMax = hasDcaliOnly
		? Math.max(
				4,
				Math.ceil(
					Math.max(
						...indices.map((i) => (isNum(dcali?.[i]) ? dcali![i]! : 0))
					)
				)
			)
		: 6;

	const dom1: [number, number] = hasNphiTrack ? [0.0, 0.16] : [0.0, 0.21];
	const dom2: [number, number] = hasNphiTrack ? [0.185, 0.365] : [0.24, 0.46];
	const dom3: [number, number] = hasNphiTrack ? [0.39, 0.59] : [0.49, 0.74];
	const dom4Nphi: [number, number] = [0.615, 0.805];
	const domImpact: [number, number] = hasNphiTrack ? [0.83, 1.0] : [0.77, 1.0];

	const headerTracks: TrackHeaderSpec[] = [
		{
			key: 'borehole',
			title: hasCali ? 'Borehole (in)' : hasDcaliOnly ? 'DCALI (in)' : 'Badhole',
			leftLabel: hasCali ? '6' : hasDcaliOnly ? '-1' : '0',
			rightLabel: hasCali ? String(caliMax) : hasDcaliOnly ? String(dcaliMax) : '1',
			secondaryLeftLabel: hasDrhoTrack1 ? '-0.25' : undefined,
			secondaryRightLabel: hasDrhoTrack1 ? '+0.25' : undefined,
			secondaryColor: hasDrhoTrack1 ? '#E11D48' : undefined,
			domain: dom1,
			items: track1Items
		},
		{
			key: 'predictors',
			title: dtcInfo ? 'GR · DTC' : nphiInfo ? 'GR · NPHI' : 'Gamma Ray',
			leftLabel: '0',
			rightLabel: '150',
			secondaryLeftLabel: dtcInfo
				? String(Math.round(140 * dtcPlotScale))
				: nphiInfo
					? '0.45'
					: undefined,
			secondaryRightLabel: dtcInfo
				? String(Math.round(40 * dtcPlotScale))
				: nphiInfo
					? '-0.15'
					: undefined,
			secondaryReversed: Boolean(dtcInfo || nphiInfo),
			secondaryColor: dtcInfo ? '#7C3AED' : nphiInfo ? '#2563EB' : undefined,
			domain: dom2,
			items: track2Items
		},
		{
			key: 'rhob',
			title: 'Bulk Density (g/cc)',
			leftLabel: '1.85',
			rightLabel: '2.95',
			domain: dom3,
			items: track3Items
		},
		...(hasNphiTrack
			? [
					{
						key: 'nphi',
						title: 'Neutron (v/v)',
						leftLabel: '0.45',
						rightLabel: '-0.15',
						reversed: true,
						domain: dom4Nphi,
						items: trackNphiItems
					}
				]
			: []),
		{
			key: 'impact',
			title: impactTrack === 'phit' ? 'PHID (v/v) + Core' : 'Residual / ΔRHOB',
			leftLabel: impactTrack === 'phit' ? '0.45' : '-0.25',
			rightLabel: impactTrack === 'phit' ? '0' : '+0.85',
			reversed: impactTrack === 'phit',
			domain: domImpact,
			items: track4Items
		}
	];

	const baseTrackXAxis = {
		anchor: 'y',
		side: 'bottom',
		title: undefined,
		automargin: false,
		showgrid: true,
		gridcolor: '#E2E8F0',
		zeroline: false,
		fixedrange: true,
		tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
	};

	const extraAxes: Record<string, any> = hasNphiTrack
		? {
				xaxis4: {
					...baseTrackXAxis,
					domain: dom4Nphi,
					range: [0.45, -0.15]
				},
				xaxis5: {
					...baseTrackXAxis,
					domain: domImpact,
					range: impactTrack === 'phit' ? [0.45, 0.0] : [-0.25, 0.85]
				}
			}
		: {
				xaxis4: {
					...baseTrackXAxis,
					domain: domImpact,
					range: impactTrack === 'phit' ? [0.45, 0.0] : [-0.25, 0.85]
				}
			};

	return {
		traces,
		headerTracks,
		layout: {
			dragmode: 'pan',
			showlegend: false,
			margin: { l: TRACK_HEADER_MARGIN_L, r: TRACK_HEADER_MARGIN_R, t: 6, b: 24 },
			paper_bgcolor: '#FFFFFF',
			plot_bgcolor: '#FFFFFF',
			font: { family: 'Inter, system-ui, sans-serif', size: 9.5, color: '#1E293B' },
			shapes,
			yaxis: {
				title: { text: `Depth (${unitLbl})`, standoff: 6, font: { size: 10, color: '#334155' } },
				range: [maxD, minD],
				automargin: false,
				fixedrange: false,
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: false,
				tickfont: { family: 'JetBrains Mono', size: 9.5, color: '#64748B' }
			},
			xaxis: {
				...baseTrackXAxis,
				domain: dom1,
				range: hasCali ? [6, caliMax] : hasDcaliOnly ? [-1, dcaliMax] : [0, 1]
			},
			xaxis2: {
				...baseTrackXAxis,
				domain: dom2,
				range: [0, 150]
			},
			xaxis3: {
				...baseTrackXAxis,
				domain: dom3,
				range: [1.85, 2.95]
			},
			...extraAxes,
			hovermode: 'y unified'
		}
	};
}
