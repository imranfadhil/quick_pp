export const PERM_LOG_FLOOR_MD = 1e-3;
export const PORO_NARROW_STD_THRESHOLD = 0.02;
export const PERM_NARROW_STD_THRESHOLD = 0.5;
export const VSH_NARROW_STD_THRESHOLD = 0.08;

export type MetricGrade = 'ok' | 'warn' | 'bad' | 'neutral';

export interface ParityPair {
	core: number;
	pred: number;
	flagged?: boolean;
}

export interface PoroParityStats {
	curve: 'PHIE' | 'PHIT';
	count: number;
	totalCount: number;
	excludedCount: number;
	rmse: number | null;
	unbiased_rmse: number | null;
	mae: number | null;
	bias: number | null;
	bias_mse_pct: number | null;
	mape: number | null;
	r2: number | null;
	ccc: number | null;
	pearson_r: number | null;
	pearson_r2: number | null;
	std_core: number | null;
	narrow_range: boolean;
	within_2pu_pct: number | null;
	slope: number;
	intercept: number;
}

export interface PermParityStats {
	count: number;
	totalCount: number;
	excludedCount: number;
	belowFloorCount: number;
	log10_rmse: number | null;
	unbiased_log10_rmse: number | null;
	log10_mae: number | null;
	log10_bias: number | null;
	bias_mse_pct: number | null;
	factor_error: number | null;
	bias_factor: number | null;
	linear_rmse: number | null;
	linear_mae: number | null;
	r2: number | null;
	ccc: number | null;
	pearson_r: number | null;
	pearson_r2: number | null;
	std_log10_core: number | null;
	narrow_range: boolean;
	within_half_dec_pct: number | null;
	within_one_dec_pct: number | null;
	slope: number;
	intercept: number;
}

export interface DepthSampleMatch {
	value: number | null;
	nearestIdx: number;
	interpolated: boolean;
}

/**
 * Sample a monotonically increasing depth-indexed log curve at `targetDepth` (m),
 * linearly interpolating (or log10-interpolating for permeability) between bracketing
 * samples when both are finite and unexcluded, falling back to nearest neighbor within `toleranceM`.
 */
export function sampleLogCurveAtDepth(
	depths: readonly number[],
	values: readonly (number | null | undefined)[],
	targetDepth: number,
	options?: {
		toleranceM?: number;
		mode?: 'linear' | 'log10';
		isExcludedAt?: (idx: number) => boolean;
		minValue?: number;
	}
): DepthSampleMatch {
	const toleranceM = options?.toleranceM ?? 0.5;
	const mode = options?.mode ?? 'linear';
	const isExcludedAt = options?.isExcludedAt;
	const minValue = options?.minValue;

	if (depths.length === 0 || !Number.isFinite(targetDepth)) {
		return { value: null, nearestIdx: -1, interpolated: false };
	}

	let lo = 0;
	let hi = depths.length - 1;
	while (lo < hi) {
		const mid = (lo + hi) >> 1;
		if (depths[mid] < targetDepth) lo = mid + 1;
		else hi = mid;
	}

	const hiIdx = lo;
	const loIdx = lo > 0 ? lo - 1 : lo;
	const dLo = depths[loIdx];
	const dHi = depths[hiIdx];
	const distLo = Math.abs(targetDepth - dLo);
	const distHi = Math.abs(dHi - targetDepth);
	const nearestIdx = distLo <= distHi ? loIdx : hiIdx;
	const nearestDist = Math.min(distLo, distHi);

	if (!Number.isFinite(nearestDist) || nearestDist > toleranceM) {
		return { value: null, nearestIdx: -1, interpolated: false };
	}

	const validVal = (v: number | null | undefined): number | null => {
		if (typeof v !== 'number' || !Number.isFinite(v)) return null;
		if (mode === 'log10' && v <= 0) return null;
		if (minValue !== undefined && v < minValue) return null;
		return v;
	};

	const vNear = validVal(values[nearestIdx]);
	if (loIdx === hiIdx || nearestDist < 1e-6) {
		return { value: vNear, nearestIdx, interpolated: false };
	}

	const vLo = validVal(values[loIdx]);
	const vHi = validVal(values[hiIdx]);
	const span = dHi - dLo;
	const bracketClean = !isExcludedAt || (!isExcludedAt(loIdx) && !isExcludedAt(hiIdx));
	if (
		span > 1e-9 &&
		targetDepth >= dLo &&
		targetDepth <= dHi &&
		bracketClean &&
		vLo !== null &&
		vHi !== null
	) {
		const t = (targetDepth - dLo) / span;
		if (mode === 'log10') {
			const logInterp = Math.log10(vLo) + t * (Math.log10(vHi) - Math.log10(vLo));
			return { value: Math.pow(10, logInterp), nearestIdx, interpolated: true };
		}
		return { value: vLo + t * (vHi - vLo), nearestIdx, interpolated: true };
	}

	return { value: vNear, nearestIdx, interpolated: false };
}

function roundTo(v: number, dp: number): number {
	return Number(v.toFixed(dp));
}

export function computeAgreementStats(xs: readonly number[], ys: readonly number[]) {
	const n = xs.length;
	let sumX = 0;
	let sumY = 0;
	let sqErr = 0;
	for (let i = 0; i < n; i++) {
		sumX += xs[i];
		sumY += ys[i];
		const d = ys[i] - xs[i];
		sqErr += d * d;
	}
	const meanX = sumX / n;
	const meanY = sumY / n;

	let varXSum = 0;
	let varYSum = 0;
	let covSum = 0;
	for (let i = 0; i < n; i++) {
		const dx = xs[i] - meanX;
		const dy = ys[i] - meanY;
		varXSum += dx * dx;
		varYSum += dy * dy;
		covSum += dx * dy;
	}

	const varX = varXSum / n;
	const varY = varYSum / n;
	const cov = covSum / n;
	const stdX = Math.sqrt(varX);

	let r2: number | null = null;
	if (varXSum > 1e-12) {
		r2 = roundTo(1 - sqErr / varXSum, 3);
	}

	let slope = 1.0;
	let intercept = 0.0;
	if (varXSum > 1e-12) {
		slope = covSum / varXSum;
		intercept = meanY - slope * meanX;
	}

	let pearson_r: number | null = null;
	let pearson_r2: number | null = null;
	if (varXSum > 1e-12 && varYSum > 1e-12) {
		const r = Math.max(-1, Math.min(1, covSum / Math.sqrt(varXSum * varYSum)));
		pearson_r = roundTo(r, 3);
		pearson_r2 = roundTo(r * r, 3);
	}

	// Lin's Concordance Correlation Coefficient: 2*cov / (varX + varY + (meanX - meanY)^2)
	let ccc: number | null = null;
	const cccDenom = varX + varY + (meanX - meanY) * (meanX - meanY);
	if (cccDenom > 1e-12) {
		ccc = roundTo(Math.max(-1, Math.min(1, (2 * cov) / cccDenom)), 3);
	}

	return {
		r2,
		ccc,
		pearson_r,
		pearson_r2,
		stdX,
		slope,
		intercept
	};
}

export function computePoroParityStats(
	pairs: readonly ParityPair[],
	curve: 'PHIE' | 'PHIT' = 'PHIT'
): PoroParityStats {
	const validAll = pairs.filter(
		(p) => Number.isFinite(p.core) && Number.isFinite(p.pred) && p.core > 0 && p.pred >= 0
	);
	const clean = validAll.filter((p) => !p.flagged);
	const excludedCount = validAll.length - clean.length;

	const stats: PoroParityStats = {
		curve,
		count: clean.length,
		totalCount: validAll.length,
		excludedCount,
		rmse: null,
		unbiased_rmse: null,
		mae: null,
		bias: null,
		bias_mse_pct: null,
		mape: null,
		r2: null,
		ccc: null,
		pearson_r: null,
		pearson_r2: null,
		std_core: null,
		narrow_range: false,
		within_2pu_pct: null,
		slope: 1.0,
		intercept: 0.0
	};

	if (clean.length === 0) return stats;

	const n = clean.length;
	const xs = clean.map((p) => p.core);
	const ys = clean.map((p) => p.pred);
	let sqSum = 0;
	let absSum = 0;
	let biasSum = 0;
	let within2pu = 0;
	let mapeSum = 0;
	let mapeCount = 0;

	for (let i = 0; i < n; i++) {
		const diff = ys[i] - xs[i];
		const ad = Math.abs(diff);
		sqSum += diff * diff;
		absSum += ad;
		biasSum += diff;
		if (ad <= 0.02) within2pu++;
		if (xs[i] > 1e-4) {
			mapeSum += (ad / xs[i]) * 100;
			mapeCount++;
		}
	}

	const mse = sqSum / n;
	const biasRaw = biasSum / n;
	const unbiasedMse = Math.max(0, mse - biasRaw * biasRaw);

	stats.rmse = roundTo(Math.sqrt(mse), 4);
	stats.unbiased_rmse = roundTo(Math.sqrt(unbiasedMse), 4);
	stats.mae = roundTo(absSum / n, 4);
	stats.bias = roundTo(biasRaw, 4);
	stats.bias_mse_pct = mse > 1e-12 ? Math.round((biasRaw * biasRaw * 100) / mse) : 0;
	stats.mape = mapeCount > 0 ? roundTo(mapeSum / mapeCount, 1) : null;
	stats.within_2pu_pct = roundTo((within2pu / n) * 100, 1);

	if (n > 1) {
		const ag = computeAgreementStats(xs, ys);
		stats.r2 = ag.r2;
		stats.ccc = ag.ccc;
		stats.pearson_r = ag.pearson_r;
		stats.pearson_r2 = ag.pearson_r2;
		stats.std_core = roundTo(ag.stdX, 4);
		stats.narrow_range = ag.stdX < PORO_NARROW_STD_THRESHOLD;
		stats.slope = ag.slope;
		stats.intercept = ag.intercept;
	}

	return stats;
}

export function computePermParityStats(
	pairs: readonly ParityPair[],
	options?: { minPermMd?: number }
): PermParityStats {
	const minPermMd = options?.minPermMd ?? PERM_LOG_FLOOR_MD;
	const positiveAll = pairs.filter(
		(p) => Number.isFinite(p.core) && Number.isFinite(p.pred) && p.core > 0 && p.pred > 0
	);
	const unflagged = positiveAll.filter((p) => !p.flagged);
	const excludedCount = positiveAll.length - unflagged.length;
	const clean = unflagged.filter((p) => p.core >= minPermMd && p.pred >= minPermMd);
	const belowFloorCount = unflagged.length - clean.length;

	const stats: PermParityStats = {
		count: clean.length,
		totalCount: positiveAll.length,
		excludedCount,
		belowFloorCount,
		log10_rmse: null,
		unbiased_log10_rmse: null,
		log10_mae: null,
		log10_bias: null,
		bias_mse_pct: null,
		factor_error: null,
		bias_factor: null,
		linear_rmse: null,
		linear_mae: null,
		r2: null,
		ccc: null,
		pearson_r: null,
		pearson_r2: null,
		std_log10_core: null,
		narrow_range: false,
		within_half_dec_pct: null,
		within_one_dec_pct: null,
		slope: 1.0,
		intercept: 0.0
	};

	if (clean.length === 0) return stats;

	const n = clean.length;
	const logX = clean.map((p) => Math.log10(p.core));
	const logY = clean.map((p) => Math.log10(p.pred));

	let logSqSum = 0;
	let logAbsSum = 0;
	let logBiasSum = 0;
	let linSqSum = 0;
	let linAbsSum = 0;
	let withinHalf = 0;
	let withinOne = 0;

	for (let i = 0; i < n; i++) {
		const ld = logY[i] - logX[i];
		const ald = Math.abs(ld);
		logSqSum += ld * ld;
		logAbsSum += ald;
		logBiasSum += ld;
		if (ald <= 0.5) withinHalf++;
		if (ald <= 1.0) withinOne++;

		const linD = clean[i].pred - clean[i].core;
		linSqSum += linD * linD;
		linAbsSum += Math.abs(linD);
	}

	const logMse = logSqSum / n;
	const logMae = logAbsSum / n;
	const logBias = logBiasSum / n;
	const unbiasedLogMse = Math.max(0, logMse - logBias * logBias);

	stats.log10_rmse = roundTo(Math.sqrt(logMse), 3);
	stats.unbiased_log10_rmse = roundTo(Math.sqrt(unbiasedLogMse), 3);
	stats.log10_mae = roundTo(logMae, 3);
	stats.log10_bias = roundTo(logBias, 3);
	stats.bias_mse_pct = logMse > 1e-12 ? Math.round((logBias * logBias * 100) / logMse) : 0;
	stats.factor_error = roundTo(Math.pow(10, logMae), 2);
	stats.bias_factor = roundTo(Math.pow(10, logBias), 2);
	stats.linear_rmse = roundTo(Math.sqrt(linSqSum / n), 2);
	stats.linear_mae = roundTo(linAbsSum / n, 2);
	stats.within_half_dec_pct = roundTo((withinHalf / n) * 100, 1);
	stats.within_one_dec_pct = roundTo((withinOne / n) * 100, 1);

	if (n > 1) {
		const ag = computeAgreementStats(logX, logY);
		stats.r2 = ag.r2;
		stats.ccc = ag.ccc;
		stats.pearson_r = ag.pearson_r;
		stats.pearson_r2 = ag.pearson_r2;
		stats.std_log10_core = roundTo(ag.stdX, 3);
		stats.narrow_range = ag.stdX < PERM_NARROW_STD_THRESHOLD;
		stats.slope = ag.slope;
		stats.intercept = ag.intercept;
	}

	return stats;
}

export function gradePoroRmse(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	if (v <= 0.02) return 'ok';
	if (v <= 0.035) return 'warn';
	return 'bad';
}

export function gradePoroBias(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	const a = Math.abs(v);
	if (a <= 0.01) return 'ok';
	if (a <= 0.02) return 'warn';
	return 'bad';
}

export function gradeWithin2Pu(pct: number | null | undefined): MetricGrade {
	if (pct == null || !Number.isFinite(pct)) return 'neutral';
	if (pct >= 75) return 'ok';
	if (pct >= 50) return 'warn';
	return 'bad';
}

export function gradePermLogRmse(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	if (v <= 0.5) return 'ok';
	if (v <= 1.0) return 'warn';
	return 'bad';
}

export function gradePermLogBias(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	const a = Math.abs(v);
	if (a <= 0.25) return 'ok';
	if (a <= 0.5) return 'warn';
	return 'bad';
}

export function gradePermFactor(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	if (v <= 3.16) return 'ok';
	if (v <= 10.0) return 'warn';
	return 'bad';
}

export function gradeWithinHalfDec(pct: number | null | undefined): MetricGrade {
	if (pct == null || !Number.isFinite(pct)) return 'neutral';
	if (pct >= 60) return 'ok';
	if (pct >= 35) return 'warn';
	return 'bad';
}

export function gradeWithinOneDec(pct: number | null | undefined): MetricGrade {
	if (pct == null || !Number.isFinite(pct)) return 'neutral';
	if (pct >= 85) return 'ok';
	if (pct >= 65) return 'warn';
	return 'bad';
}

export function gradeCcc(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	if (v >= 0.7) return 'ok';
	if (v >= 0.4) return 'warn';
	return 'bad';
}

export function gradePearsonR(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	if (v >= 0.75) return 'ok';
	if (v >= 0.5) return 'warn';
	return 'bad';
}

export function gradeR2Parity(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	if (v >= 0.65) return 'ok';
	if (v >= 0.3) return 'warn';
	return 'bad';
}

export function gradeVshRmse(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	if (v <= 0.1) return 'ok';
	if (v <= 0.18) return 'warn';
	return 'bad';
}

export function gradeVshBias(v: number | null | undefined): MetricGrade {
	if (v == null || !Number.isFinite(v)) return 'neutral';
	const a = Math.abs(v);
	if (a <= 0.03) return 'ok';
	if (a <= 0.06) return 'warn';
	return 'bad';
}

export function gradeWithin10Pu(pct: number | null | undefined): MetricGrade {
	if (pct == null || !Number.isFinite(pct)) return 'neutral';
	if (pct >= 75) return 'ok';
	if (pct >= 50) return 'warn';
	return 'bad';
}

export function buildVshStatsTooltip(s: {
	count: number;
	rmse: number | null;
	unbiased_rmse?: number | null;
	bias: number | null;
	bias_mse_pct?: number | null;
	r2: number | null;
	ccc?: number | null;
	pearson_r: number | null;
	pearson_r2?: number | null;
	std_ref?: number | null;
	narrow_range?: boolean;
}): string {
	if (s.count === 0) return 'No paired VSH_GR × VSH_DN samples.';
	const lines: string[] = [
		`VSH_GR × VSH_DN (n=${s.count})`,
		`CCC (Lin's concordance): ${s.ccc != null ? s.ccc.toFixed(3) : '—'} | Pearson r: ${s.pearson_r != null ? s.pearson_r.toFixed(3) : '—'} (r²=${s.pearson_r2 != null ? s.pearson_r2.toFixed(3) : '—'})`,
		`1:1 R² (Nash-Sutcliffe): ${s.r2 != null ? s.r2.toFixed(3) : '—'}${s.std_ref != null ? ` | VSH_DN σ=${s.std_ref.toFixed(3)} v/v` : ''}`
	];
	if (s.unbiased_rmse != null && s.bias_mse_pct != null) {
		lines.push(
			`Unbiased RMSE: ${s.unbiased_rmse.toFixed(3)} v/v (Bias accounts for ${s.bias_mse_pct}% of MSE)`
		);
	}
	if (s.narrow_range) {
		lines.push(
			'Narrow VSH_DN spread (σ < 0.08 v/v, e.g. single-regime window): 1:1 R² is hyper-sensitive; prioritize RMSE, Bias, ±0.10, and CCC.'
		);
	}
	return lines.join('\n');
}

export function metricToneClass(grade: MetricGrade): string {
	switch (grade) {
		case 'ok':
			return 'text-emerald-700';
		case 'warn':
			return 'text-amber-700';
		case 'bad':
			return 'text-red-700';
		default:
			return 'text-slate-900';
	}
}

export function metricCardToneClass(grade: MetricGrade): string {
	switch (grade) {
		case 'ok':
			return 'text-[var(--status-ok)]';
		case 'warn':
			return 'text-amber-700';
		case 'bad':
			return 'text-red-700';
		default:
			return 'text-[var(--text-primary)]';
	}
}

export function computePermAxisExponents(
	coreVals: readonly number[],
	predVals: readonly number[]
): [number, number] {
	let minExp = -2;
	let maxExp = 4.5;
	let minLog = Infinity;
	let maxLog = -Infinity;
	for (const v of coreVals) {
		if (Number.isFinite(v) && v >= PERM_LOG_FLOOR_MD) {
			const lv = Math.log10(v);
			if (lv < minLog) minLog = lv;
			if (lv > maxLog) maxLog = lv;
		}
	}
	for (const v of predVals) {
		if (Number.isFinite(v) && v >= PERM_LOG_FLOOR_MD) {
			const lv = Math.log10(v);
			if (lv < minLog) minLog = lv;
			if (lv > maxLog) maxLog = lv;
		}
	}
	if (Number.isFinite(minLog) && minLog < minExp) {
		minExp = Math.max(-4, Math.floor(minLog) - 0.25);
	}
	if (Number.isFinite(maxLog) && maxLog > maxExp) {
		maxExp = Math.min(6, Math.ceil(maxLog) + 0.25);
	}
	return [minExp, maxExp];
}

export function computePoroAxisRange(
	coreVals: readonly number[],
	predVals: readonly number[],
	zoomToData: boolean
): [number, number] {
	const vals: number[] = [];
	for (const v of coreVals) {
		if (Number.isFinite(v) && v >= 0) vals.push(v);
	}
	for (const v of predVals) {
		if (Number.isFinite(v) && v >= 0) vals.push(v);
	}
	const maxP = vals.length > 0 ? Math.max(0.35, ...vals) : 0.35;
	const fullLim = Number(Math.min(0.5, maxP * 1.1).toFixed(2));
	if (!zoomToData || vals.length === 0) {
		return [0, fullLim];
	}
	const dataMin = Math.min(...vals);
	const dataMax = Math.max(...vals);
	const span = Math.max(0.04, dataMax - dataMin);
	const pad = Math.max(0.015, span * 0.18);
	const lo = Number(Math.max(0, dataMin - pad).toFixed(3));
	const hi = Number(Math.min(0.5, dataMax + pad).toFixed(3));
	return hi - lo < 0.02 ? [0, fullLim] : [lo, hi];
}

export function buildPoroStatsTooltip(s: PoroParityStats): string {
	if (s.count === 0) return 'No unflagged core porosity overlaps.';
	const lines: string[] = [
		`${s.curve} × CPORE (n=${s.count}${s.excludedCount > 0 ? `, ${s.excludedCount} badhole/coal excl.` : ''})`,
		`CCC (Lin's concordance): ${s.ccc !== null ? s.ccc.toFixed(3) : '—'} | Pearson r: ${s.pearson_r !== null ? s.pearson_r.toFixed(3) : '—'} (r²=${s.pearson_r2 !== null ? s.pearson_r2.toFixed(3) : '—'})`,
		`1:1 R² (Nash-Sutcliffe): ${s.r2 !== null ? s.r2.toFixed(3) : '—'}${s.std_core !== null ? ` | Core σ=${s.std_core.toFixed(4)} v/v` : ''}`
	];
	if (s.unbiased_rmse !== null && s.bias_mse_pct !== null) {
		lines.push(
			`Unbiased RMSE: ${s.unbiased_rmse.toFixed(4)} v/v (Bias accounts for ${s.bias_mse_pct}% of MSE)`
		);
	}
	if (s.narrow_range) {
		lines.push(
			'Narrow core porosity range (σ < 0.02 v/v): 1:1 R² is hyper-sensitive; prioritize RMSE, Bias, ±2 p.u., and CCC.'
		);
	}
	return lines.join('\n');
}

export function buildPermStatsTooltip(s: PermParityStats): string {
	if (s.count === 0) return 'No unflagged core permeability overlaps (≥ 0.001 mD).';
	const exclParts: string[] = [];
	if (s.excludedCount > 0) exclParts.push(`${s.excludedCount} badhole/coal`);
	if (s.belowFloorCount > 0) exclParts.push(`${s.belowFloorCount} <0.001 mD`);
	const exclSuffix = exclParts.length > 0 ? `, ${exclParts.join(', ')} excl.` : '';
	const lines: string[] = [
		`PERM × CPERM in log₁₀(mD) (n=${s.count}${exclSuffix})`,
		`CCC: ${s.ccc !== null ? s.ccc.toFixed(3) : '—'} | Pearson r: ${s.pearson_r !== null ? s.pearson_r.toFixed(3) : '—'} (r²=${s.pearson_r2 !== null ? s.pearson_r2.toFixed(3) : '—'})`,
		`1:1 log₁₀ R²: ${s.r2 !== null ? s.r2.toFixed(3) : '—'}${s.std_log10_core !== null ? ` | Core log₁₀ σ=${s.std_log10_core.toFixed(3)} dec` : ''}`,
		`Factor = 10^(log₁₀ MAE) = ${s.factor_error !== null ? `${s.factor_error.toFixed(2)}×` : '—'} | Bias ratio = 10^(log₁₀ Bias) = ${s.bias_factor !== null ? `${s.bias_factor.toFixed(2)}×` : '—'}`
	];
	if (s.unbiased_log10_rmse !== null && s.bias_mse_pct !== null) {
		lines.push(
			`Unbiased log₁₀ RMSE: ${s.unbiased_log10_rmse.toFixed(3)} dec (Bias accounts for ${s.bias_mse_pct}% of MSE)`
		);
	}
	if (s.narrow_range) {
		lines.push(
			'Narrow core permeability range (σ < 0.5 dec): 1:1 R² is sensitive; prioritize log₁₀ RMSE, Bias, ±0.5/±1.0 dec, and CCC.'
		);
	}
	return lines.join('\n');
}
