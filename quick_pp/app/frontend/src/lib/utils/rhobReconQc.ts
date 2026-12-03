/**
 * Badhole Bulk Density (RHOB) Reconstruction QC multi-view plot builder and summary helpers.
 *
 * Because badhole RHOB reconstruction is strictly a 1D density repair (not a 2D NPHI-RHOB shift),
 * this module provides three focused diagnostic views:
 * - `depth`: 4-track depth strip (Borehole/Guards · Predictors · RHOB Raw/Syn/Reconstructed · Impact PHIT or ΔRHOB).
 * - `parity`: 2D Good-Hole Blind Parity crossplot (Measured RHOB vs. Synthetic RHOB_SYN colored by GR,
 *   with badhole points overlaid to illustrate washout recovery).
 * - `residuals`: Dual-panel residual diagnostics (Zero-centered residual & ΔRHOB vs. Depth, plus
 *   ΔRHOB vs. DCALI washout scaling or good-hole residual distribution).
 */

import { depthFromMeters, type DepthUnit } from './depthUnits';
import {
	TRACK_HEADER_MARGIN_L,
	TRACK_HEADER_MARGIN_R,
	type TrackHeaderItem,
	type TrackHeaderSpec
} from './trackHeader';

export type RhobReconQcViewMode = 'depth' | 'parity' | 'residuals';
export type RhobReconQcImpactTrack = 'phit' | 'delta';

export interface RhobReconQcParamsInput {
	method: string;
	methodUsed?: string;
	predictorsUsed?: string[];
	rhoMa: number;
	rhoFl: number;
	useEnvCorrected?: boolean;
	useEnhancedLogs?: boolean;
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
	goodHoleBias: number | null;
	meanDrhob: number | null;
	meanAbsDrhob: number | null;
	p95AbsDrhob: number | null;
	meanDphit: number | null;
	coreCount: number;
	coreRmseRaw: number | null;
	coreRmseRecon: number | null;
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
	order.push('RHOB', 'RHOZ', 'DEN', 'ZDEN');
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
	if (coreSamples && coreSamples.length > 0) {
		for (const s of coreSamples) {
			const d = s.depth;
			const rawP = s.porosity ?? s.CPORE ?? s.poro;
			if (!isNum(d) || !isNum(rawP)) continue;
			const poro = rawP > 1.0 ? rawP / 100.0 : rawP;
			if (poro < 0 || poro > 0.65) continue;
			out.push({
				depthM: d,
				poro,
				label: String(s.sample ?? s.sample_id ?? 'Core')
			});
		}
	}
	if (out.length === 0) {
		const cpore = firstCurve(curves, ['CPORE', 'KPORE']);
		if (cpore) {
			for (const idx of indices) {
				const d = depthsMeters[idx];
				const rawP = cpore.values[idx];
				if (!isNum(d) || !isNum(rawP)) continue;
				const poro = rawP > 1.0 ? rawP / 100.0 : rawP;
				if (poro < 0 || poro > 0.65) continue;
				out.push({ depthM: d, poro, label: cpore.name });
			}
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
	let goodHoleBias: number | null = null;
	if (ghErrs.length > 0) {
		const n = ghErrs.length;
		const sumSq = ghErrs.reduce((acc, e) => acc + e * e, 0);
		goodHoleRmse = Math.sqrt(sumSq / n);
		goodHoleMae = ghErrs.reduce((acc, e) => acc + Math.abs(e), 0) / n;
		goodHoleBias = ghErrs.reduce((acc, e) => acc + e, 0) / n;
		const meanY = ghTrues.reduce((acc, y) => acc + y, 0) / n;
		const ssTot = ghTrues.reduce((acc, y) => acc + (y - meanY) ** 2, 0);
		if (ssTot > 1e-12) {
			goodHoleR2 = 1.0 - sumSq / ssTot;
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

	// Physical QC assertions
	const assertions: RhobReconQcAssertion[] = [];
	if (hasSynthetic && goodHoleRmse !== null) {
		assertions.push({
			id: 'gh_fidelity',
			label: 'Good-Hole Fidelity',
			status: goodHoleRmse <= 0.06 ? 'pass' : goodHoleRmse <= 0.12 ? 'warn' : 'fail',
			detail: `RHOB_SYN vs measured RHOB RMSE = ${goodHoleRmse.toFixed(3)} g/cc${goodHoleR2 !== null ? ` (R² = ${goodHoleR2.toFixed(2)})` : ''} across ${ghErrs.length} gauge-hole pts${goodHoleHcExcluded > 0 ? ` (${goodHoleHcExcluded} HC pay pts excluded)` : ''}.`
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
		goodHoleBias,
		meanDrhob,
		meanAbsDrhob,
		p95AbsDrhob,
		meanDphit,
		coreCount,
		coreRmseRaw,
		coreRmseRecon,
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
	params: RhobReconQcParamsInput;
	coreSamples?: RhobReconQcCoreSample[];
}

export function buildRhobReconQcPlot(args: BuildRhobReconQcPlotArgs): {
	traces: any[];
	layout: any;
	headerTracks: TrackHeaderSpec[];
} {
	const { curves, depthsMeters, indices, depthUnit, viewMode, impactTrack, params, coreSamples } =
		args;
	const unitLbl = depthUnit === 'ft' ? 'ft' : 'm';
	const rhobRawInfo = resolveRawRhob(curves, params);
	if (!rhobRawInfo || indices.length === 0) {
		return { traces: [], layout: {}, headerTracks: [] };
	}

	const rhobRaw = rhobRawInfo.values;
	const rhobCorr = curves['RHOB_DEN_CORR'];
	const rhobSyn = curves['RHOB_SYN'];
	const denFlag = curves['DEN_CORR_FLAG'];
	const badhole =
		curves['BADHOLE'] ?? curves['BAD_HOLE'] ?? curves['BAD_HOLE_FLAG'] ?? [];
	const coal = curves['COAL_FLAG'] ?? curves['VCOAL'] ?? [];
	const cali = curves['CALI'];
	const bs = curves['BS'];
	const dcali = curves['DCALI'];
	const grInfo = firstCurve(curves, ['CGR', 'GR_ENV_CORR', 'GR', 'SGR', 'GAMMA']);
	const dtcInfo = firstCurve(curves, ['DTC', 'DT', 'DTCO', 'AC']);
	const nphiInfo = firstCurve(curves, ['NPHI_ENV_CORR', 'NPHI']);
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

	// -------------------------------------------------------------------------
	// VIEW 2: GOOD-HOLE BLIND PARITY (RHOB_SYN vs Measured RHOB)
	// -------------------------------------------------------------------------
	if (viewMode === 'parity') {
		const traces: any[] = [];
		const ghX: number[] = [];
		const ghY: number[] = [];
		const ghColor: number[] = [];
		const ghDepth: number[] = [];

		const bhX: number[] = [];
		const bhY: number[] = [];
		const bhDepth: number[] = [];

		const ySource = rhobSyn && rhobSyn.some((v) => isNum(v)) ? rhobSyn : rhobCorr;
		const yLabel =
			rhobSyn && rhobSyn.some((v) => isNum(v)) ? 'RHOB_SYN (Synthetic)' : 'RHOB_DEN_CORR';

		for (let k = 0; k < indices.length; k++) {
			const idx = indices[k];
			const rRaw = rhobRaw[idx];
			const rPred = isReconArr[k] && isNum(rhobCorr?.[idx]) ? rhobCorr![idx]! : ySource?.[idx];
			const d = depthsDisp[k];
			if (!isNum(rRaw) || !isNum(rPred)) continue;
			if (isCoalArr[k]) continue;

			if (isBhArr[k] || isReconArr[k]) {
				bhX.push(rRaw);
				bhY.push(rPred);
				bhDepth.push(isNum(d) ? d : 0);
			} else if (rRaw >= 1.7 && rRaw <= 3.05) {
				ghX.push(rRaw);
				ghY.push(rPred);
				const g = grInfo?.values[idx];
				ghColor.push(isNum(g) ? g : 50);
				ghDepth.push(isNum(d) ? d : 0);
			}
		}

		const lo = 1.65;
		const hi = 2.98;
		// 1:1 parity and ±0.05 / ±0.10 g/cc tolerance guides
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
				name: '±0.05 g/cc',
				x: [lo, hi, null, lo, hi],
				y: [lo + 0.05, hi + 0.05, null, lo - 0.05, hi - 0.05],
				line: { color: '#059669', width: 1.0, dash: 'dot' },
				hoverinfo: 'skip'
			},
			{
				type: 'scatter',
				mode: 'lines',
				name: '±0.10 g/cc',
				x: [lo, hi, null, lo, hi],
				y: [lo + 0.1, hi + 0.1, null, lo - 0.1, hi - 0.1],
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
					`Measured RHOB: %{x:.3f} g/cc<br>${yLabel}: %{y:.3f} g/cc<extra></extra>`
			});
		}

		if (bhX.length > 0) {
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
					color: 'rgba(220, 38, 38, 0.82)',
					line: { color: '#7F1D1D', width: 0.8 }
				},
				hovertemplate:
					`Badhole · Depth: %{customdata:.1f} ${unitLbl}<br>` +
					`Raw Washout RHOB: %{x:.3f} g/cc<br>Reconstructed RHOB: %{y:.3f} g/cc<extra></extra>`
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
					text: `Good-Hole Blind Parity (${yLabel} vs. Measured ${rhobRawInfo.name})`,
					font: { size: 11, color: '#0F172A' },
					x: 0.02,
					xanchor: 'left'
				},
				xaxis: {
					title: { text: `Measured ${rhobRawInfo.name} (g/cc)`, font: { size: 10 } },
					range: [1.65, 2.98],
					gridcolor: '#E2E8F0',
					zeroline: false
				},
				yaxis: {
					title: { text: `${yLabel} (g/cc)`, font: { size: 10 } },
					range: [1.65, 2.98],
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
	// VIEW 3: RESIDUALS & WASHOUT SCALING
	// -------------------------------------------------------------------------
	if (viewMode === 'residuals') {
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
			const rRaw = rhobRaw[idx];
			const rSyn = rhobSyn?.[idx];
			const rCorr = rhobCorr?.[idx];
			if (!isNum(d) || !isNum(rRaw)) continue;

			if (!isBhArr[k] && !isCoalArr[k] && isNum(rSyn)) {
				const res = rSyn - rRaw;
				ghResDepth.push(d);
				ghResVal.push(res);
				ghResFinite.push(res);
			}
			if (isReconArr[k] && isNum(rCorr)) {
				const dr = rCorr - rRaw;
				bhDeltaDepth.push(d);
				bhDeltaVal.push(dr);
			}

			const dc = isNum(dcali?.[idx])
				? dcali![idx]!
				: isNum(cali?.[idx]) && isNum(bs?.[idx])
					? cali![idx]! - bs![idx]!
					: null;
			if (dc !== null && !isCoalArr[k]) {
				const dy = isReconArr[k] && isNum(rCorr) ? rCorr - rRaw : isNum(rSyn) ? rSyn - rRaw : null;
				if (dy !== null) {
					dcaliX.push(dc);
					dcaliY.push(dy);
					dcaliDepth.push(d);
					dcaliIsBh.push(isReconArr[k] ? 1 : 0);
				}
			}
		}

		// Left subplot: Residual & ΔRHOB vs Depth
		if (ghResVal.length > 0) {
			traces.push({
				type: 'scattergl',
				mode: 'markers',
				name: 'Good-Hole Residual (RHOB_SYN − RHOB)',
				x: ghResVal,
				y: ghResDepth,
				xaxis: 'x1',
				yaxis: 'y1',
				marker: { size: 3.5, color: 'rgba(15, 118, 110, 0.55)' },
				hovertemplate: `Depth: %{y:.1f} ${unitLbl}<br>Good-Hole Residual: %{x:+.3f} g/cc<extra></extra>`
			});
		}
		if (bhDeltaVal.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Badhole Recovery (RHOB_DEN_CORR − RHOB)',
				x: bhDeltaVal,
				y: bhDeltaDepth,
				xaxis: 'x1',
				yaxis: 'y1',
				marker: {
					size: 6,
					symbol: 'diamond',
					color: '#D97706',
					line: { color: '#78350F', width: 0.7 }
				},
				hovertemplate: `Depth: %{y:.1f} ${unitLbl}<br>Badhole ΔRHOB: %{x:+.3f} g/cc<extra></extra>`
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
					hovertemplate: `DCALI: %{x:+.2f} in<br>Residual: %{y:+.3f} g/cc<br>Depth: %{customdata:.1f} ${unitLbl}<extra></extra>`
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
						color: '#DC2626',
						line: { color: '#7F1D1D', width: 0.7 }
					},
					hovertemplate: `DCALI: %{x:+.2f} in<br>ΔRHOB Recovery: %{y:+.3f} g/cc<br>Depth: %{customdata:.1f} ${unitLbl}<extra></extra>`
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
				hovertemplate: 'Residual: %{x:+.3f} g/cc<br>Count: %{y}<extra></extra>'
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
				x0: -0.05,
				x1: -0.05,
				y0: minD,
				y1: maxD,
				line: { color: '#059669', width: 0.9, dash: 'dot' }
			},
			{
				type: 'line',
				xref: 'x1',
				yref: 'y1',
				x0: 0.05,
				x1: 0.05,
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
					title: { text: 'Residual / ΔRHOB Recovery (g/cc)', font: { size: 9.5 } },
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
						text: hasDcaliScatter ? 'Caliper Excess DCALI (in)' : 'Good-Hole Residual (g/cc)',
						font: { size: 9.5 }
					},
					gridcolor: '#E2E8F0'
				},
				yaxis2: {
					anchor: 'x2',
					title: {
						text: hasDcaliScatter ? 'ΔRHOB / Residual (g/cc)' : 'Sample Count',
						font: { size: 9.5 }
					},
					gridcolor: '#E2E8F0'
				},
				annotations: [
					{
						text: 'Depth Residual & Badhole Recovery',
						xref: 'paper',
						yref: 'paper',
						x: 0.26,
						y: 1.05,
						showarrow: false,
						font: { size: 10.5, color: '#0F172A' }
					},
					{
						text: hasDcaliScatter ? 'Recovery vs. Hole Enlargement (DCALI)' : 'Good-Hole Residual Histogram',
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

	// Track 1 (x1): Borehole (CALI vs BS, or DCALI)
	const caliVals = indices.map((i) => (isNum(cali?.[i]) ? cali![i]! : null));
	const bsVals = indices.map((i) =>
		isNum(bs?.[i]) ? bs![i]! : params.bitsizeDefault ?? null
	);
	const hasCali = caliVals.some((v) => v !== null);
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
	} else if (dcali && indices.some((i) => isNum(dcali[i]))) {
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
	if (dtcInfo) {
		const dtRaw = indices.map((i) => (isNum(dtcInfo.values[i]) ? dtcInfo.values[i]! : null));
		// Map DTC [140..40 us/ft] -> [0..150] on x2 so fast rock plots right, slow plots left
		const dtMapped = dtRaw.map((v) => (v !== null ? ((140 - v) / 100) * 150 : null));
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
			hovertemplate: `${dtcInfo.name}: %{customdata:.1f} µs/ft<extra></extra>`
		});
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
		const corrOnlyBh = indices.map((i, k) =>
			isReconArr[k] && isNum(rhobCorr[i]) ? rhobCorr[i]! : null
		);
		traces.push({
			type: 'scatter',
			mode: 'lines+markers',
			name: 'RHOB_DEN_CORR (Badhole)',
			x: corrOnlyBh,
			y: depthsDisp,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: '#D97706', width: 2.0 },
			marker: { size: 4, color: '#D97706' },
			connectgaps: false,
			hovertemplate: `RHOB_DEN_CORR: %{x:.3f} g/cc<extra></extra>`
		});
	}

	// Track 4 (x4): Downstream Impact (PHIT Raw vs Reconstructed + Core CPORE, OR ΔRHOB)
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
			xaxis: 'x4',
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
				xaxis: 'x4',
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
				xaxis: 'x4',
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
				xaxis: 'x4',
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
				xaxis: 'x4',
				yaxis: 'y',
				line: { color: '#D97706', width: 1.6 },
				marker: { size: 4, color: '#D97706' },
				connectgaps: false,
				hovertemplate: `Badhole ΔRHOB: %{x:+.3f} g/cc<extra></extra>`
			});
		}
		shapes.push({
			type: 'line',
			xref: 'x4',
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
	const corePtsCount =
		impactTrack === 'phit'
			? extractCorePoints(coreSamples, curves, depthsMeters, indices).length
			: 0;

	const track1Items: TrackHeaderItem[] = hasCali
		? [
				{ traceName: 'CALI', label: 'CALI', title: 'Caliper (in)', color: '#B45309', kind: 'solid' },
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
			? [{ traceName: 'DCALI', label: 'DCALI', title: 'Caliper Excess (in)', color: '#B45309', kind: 'solid' }]
			: [{ traceName: 'BADHOLE Flag', label: 'BADHOLE', title: 'Badhole Flag', color: '#DC2626', kind: 'fill' }];

	const track2Items: TrackHeaderItem[] = [
		...(grInfo
			? [{ traceName: grInfo.name, label: grInfo.name, title: `${grInfo.name} (gAPI)`, color: '#15803D', kind: 'solid' as const }]
			: []),
		...(dtcInfo
			? [
					{
						traceName: `${dtcInfo.name} (140→40)`,
						label: dtcInfo.name,
						title: `${dtcInfo.name} (140→40 µs/ft)`,
						color: '#7C3AED',
						kind: 'dashed' as const
					}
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

	const headerTracks: TrackHeaderSpec[] = [
		{
			key: 'borehole',
			title: hasCali ? 'Borehole (in)' : hasDcaliOnly ? 'DCALI (in)' : 'Badhole',
			leftLabel: hasCali ? '6' : hasDcaliOnly ? '-1' : '0',
			rightLabel: hasCali ? String(caliMax) : hasDcaliOnly ? String(dcaliMax) : '1',
			domain: [0.0, 0.21],
			items: track1Items
		},
		{
			key: 'predictors',
			title: dtcInfo ? 'GR · DTC' : nphiInfo ? 'GR · NPHI' : 'Gamma Ray',
			leftLabel: '0',
			rightLabel: '150',
			secondaryLeftLabel: dtcInfo ? '140' : nphiInfo ? '0.45' : undefined,
			secondaryRightLabel: dtcInfo ? '40' : nphiInfo ? '-0.15' : undefined,
			secondaryReversed: Boolean(dtcInfo || nphiInfo),
			secondaryColor: dtcInfo ? '#7C3AED' : nphiInfo ? '#2563EB' : undefined,
			domain: [0.24, 0.46],
			items: track2Items
		},
		{
			key: 'rhob',
			title: 'Bulk Density (g/cc)',
			leftLabel: '1.85',
			rightLabel: '2.95',
			domain: [0.49, 0.74],
			items: track3Items
		},
		{
			key: 'impact',
			title: impactTrack === 'phit' ? 'PHID (v/v) + Core' : 'Residual / ΔRHOB',
			leftLabel: impactTrack === 'phit' ? '0.45' : '-0.25',
			rightLabel: impactTrack === 'phit' ? '0' : '+0.85',
			reversed: impactTrack === 'phit',
			domain: [0.77, 1.0],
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
				domain: [0.0, 0.21],
				range: hasCali ? [6, caliMax] : hasDcaliOnly ? [-1, dcaliMax] : [0, 1]
			},
			xaxis2: {
				...baseTrackXAxis,
				domain: [0.24, 0.46],
				range: [0, 150]
			},
			xaxis3: {
				...baseTrackXAxis,
				domain: [0.49, 0.74],
				range: [1.85, 2.95]
			},
			xaxis4: {
				...baseTrackXAxis,
				domain: [0.77, 1.0],
				range: impactTrack === 'phit' ? [0.45, 0.0] : [-0.25, 0.85]
			},
			hovermode: 'y unified'
		}
	};
}
