export interface MatchedCore {
	/** Exact (depth-shifted) core plug depth in meters. */
	depth: number;
	porosity: number;
	/** Optional nearest log-grid depth (m) for exclusion checks. */
	logDepth?: number;
}

export function sampleCurveAtDepth(
	depths: number[],
	values: Array<number | null>,
	targetDepth: number,
	excludedDepths: Set<number>,
	toleranceM = 0.5
): number | null {
	if (depths.length === 0) return null;
	// Binary search for insertion index (assumes monotonic increasing depths)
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
	if (nearestDist > toleranceM) return null;
	if (excludedDepths.has(depths[nearestIdx])) return null;

	// Exact hit or boundary: return direct sample
	if (loIdx === hiIdx || nearestDist < 1e-6) {
		const v = values[nearestIdx];
		return typeof v === 'number' && Number.isFinite(v) ? v : null;
	}

	// Linearly interpolate between bracketing log samples if both are valid & unexcluded
	const vLo = values[loIdx];
	const vHi = values[hiIdx];
	const span = dHi - dLo;
	if (
		span > 1e-9 &&
		targetDepth >= dLo &&
		targetDepth <= dHi &&
		!excludedDepths.has(dLo) &&
		!excludedDepths.has(dHi) &&
		typeof vLo === 'number' &&
		Number.isFinite(vLo) &&
		typeof vHi === 'number' &&
		Number.isFinite(vHi)
	) {
		const t = (targetDepth - dLo) / span;
		return vLo + t * (vHi - vLo);
	}

	const vNear = values[nearestIdx];
	return typeof vNear === 'number' && Number.isFinite(vNear) ? vNear : null;
}

export function comparisonMetrics(
	depths: number[],
	values: Array<number | null>,
	core: MatchedCore[],
	excludedDepths: Set<number> = new Set(),
	toleranceM = 0.5
) {
	const byDepth = new Map(depths.map((depth, i) => [depth, values[i]]));
	const differences: number[] = [];
	for (const sample of core) {
		if (excludedDepths.has(sample.depth)) continue;
		if (sample.logDepth !== undefined && excludedDepths.has(sample.logDepth)) continue;
		let value: number | null | undefined;
		if (byDepth.has(sample.depth)) {
			value = byDepth.get(sample.depth);
		} else {
			value = sampleCurveAtDepth(depths, values, sample.depth, excludedDepths, toleranceM);
		}
		if (typeof value === 'number' && Number.isFinite(value)) {
			differences.push(value - sample.porosity);
		}
	}
	if (!differences.length) return { count: 0, rmse: null, bias: null };
	return {
		count: differences.length,
		rmse: Math.sqrt(differences.reduce((sum, value) => sum + value * value, 0) / differences.length),
		bias: differences.reduce((sum, value) => sum + value, 0) / differences.length
	};
}
