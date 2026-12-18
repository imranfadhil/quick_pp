/**
 * Strict finite-number guards for TypeScript well-log array consumers.
 *
 * Prevents JavaScript's `Number(null) === 0` and `Number("") === 0` coercions
 * from corrupting crossplot regressions, histograms, trajectories, and volumetrics.
 */

/** Type guard returning true only for finite JavaScript numbers (excludes null, NaN, ±Infinity, booleans, strings). */
export function isFiniteLogValue(v: unknown): v is number {
	return typeof v === 'number' && Number.isFinite(v);
}

/**
 * Parse an optional numeric value without coercing `null`, `undefined`, `""`, or
 * booleans to `0`. Returns `null` when missing or non-finite.
 */
export function toFiniteOrNull(v: unknown): number | null {
	if (v === null || v === undefined || typeof v === 'boolean') return null;
	if (typeof v === 'string' && v.trim() === '') return null;
	const n = typeof v === 'number' ? v : Number(v);
	return Number.isFinite(n) ? n : null;
}

/** Filter an array of optional/nullable log values down to strictly finite numbers. */
export function filterValidLogValues(values: ReadonlyArray<number | null | undefined>): number[] {
	const out: number[] = [];
	for (let i = 0; i < values.length; i++) {
		const v = values[i];
		if (typeof v === 'number' && Number.isFinite(v)) {
			out.push(v);
		}
	}
	return out;
}

/**
 * Extract index-aligned finite `(x, y)` pairs from two log arrays (plus optional
 * original sample indices), strictly excluding `null`, `undefined`, `NaN`, and `±Infinity`.
 */
export function filterValidLogPairs(
	xs: ReadonlyArray<number | null | undefined>,
	ys: ReadonlyArray<number | null | undefined>
): { x: number[]; y: number[]; indices: number[] } {
	const n = Math.min(xs.length, ys.length);
	const x: number[] = [];
	const y: number[] = [];
	const indices: number[] = [];
	for (let i = 0; i < n; i++) {
		const xv = xs[i];
		const yv = ys[i];
		if (
			typeof xv === 'number' &&
			Number.isFinite(xv) &&
			typeof yv === 'number' &&
			Number.isFinite(yv)
		) {
			x.push(xv);
			y.push(yv);
			indices.push(i);
		}
	}
	return { x, y, indices };
}
