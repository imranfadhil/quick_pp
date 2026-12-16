/**
 * High-Density Well-Log Curve Decimation & Gap-Preserving Segmentation.
 *
 * Implements:
 *  - Strict finite + depth-gap segment splitting (`connectgaps: false` semantics)
 *    so unlogged intervals or null sentinels never draw straight interpolated lines.
 *  - Pixel-resolution Min-Max bucket decimation that preserves 100% of thin-bed
 *    spikes, tight-streak troughs, and caliper washouts across 100k+ depth rows.
 *  - Largest-Triangle-Three-Buckets (LTTB) decimation per contiguous segment.
 */

export type NullableNumber = number | null | undefined;

export interface FiniteCurveSegment {
	depths: number[];
	values: number[];
}

export interface DecimatedCurveSeries {
	depths: (number | null)[];
	values: (number | null)[];
	originalCount: number;
	decimatedCount: number;
	segmentCount: number;
}

function isFiniteNumber(v: NullableNumber): v is number {
	return typeof v === 'number' && Number.isFinite(v);
}

function medianPositiveStep(depths: readonly NullableNumber[]): number | null {
	const diffs: number[] = [];
	let prev: number | null = null;
	for (let i = 0; i < depths.length; i++) {
		const d = depths[i];
		if (!isFiniteNumber(d)) {
			prev = null;
			continue;
		}
		if (prev !== null) {
			const delta = Math.abs(d - prev);
			if (delta > 0) diffs.push(delta);
		}
		prev = d;
	}
	if (diffs.length === 0) return null;
	diffs.sort((a, b) => a - b);
	const mid = Math.floor(diffs.length / 2);
	return diffs.length % 2 === 0 ? 0.5 * (diffs[mid - 1] + diffs[mid]) : diffs[mid];
}

/**
 * Split aligned depth/value arrays into contiguous finite segments.
 *
 * Breaks segments on any null/NaN/infinite sample OR whenever the spacing
 * between consecutive valid depths exceeds `maxGapFactor * medianStep`.
 */
export function splitFiniteSegments(
	depths: readonly NullableNumber[],
	values: readonly NullableNumber[],
	maxGapFactor = 3.0
): FiniteCurveSegment[] {
	const n = Math.min(depths.length, values.length);
	if (n === 0) return [];

	const medStep = maxGapFactor > 0 ? medianPositiveStep(depths) : null;
	const maxGap = medStep !== null ? medStep * maxGapFactor : Number.POSITIVE_INFINITY;

	const segments: FiniteCurveSegment[] = [];
	let curDepths: number[] = [];
	let curValues: number[] = [];
	let prevDepth: number | null = null;

	const flush = () => {
		if (curDepths.length > 0) {
			segments.push({ depths: curDepths, values: curValues });
			curDepths = [];
			curValues = [];
		}
		prevDepth = null;
	};

	for (let i = 0; i < n; i++) {
		const d = depths[i];
		const v = values[i];
		if (!isFiniteNumber(d) || !isFiniteNumber(v)) {
			flush();
			continue;
		}
		if (prevDepth !== null && Math.abs(d - prevDepth) > maxGap) {
			flush();
		}
		curDepths.push(d);
		curValues.push(v);
		prevDepth = d;
	}
	flush();
	return segments;
}

function decimateSegmentMinMax(
	segment: FiniteCurveSegment,
	buckets: number
): FiniteCurveSegment {
	const n = segment.depths.length;
	const safeBuckets = Math.max(1, Math.floor(buckets));
	if (n <= safeBuckets * 2 + 2) {
		return segment;
	}

	const outDepths: number[] = [];
	const outValues: number[] = [];
	const bucketSize = n / safeBuckets;

	for (let b = 0; b < safeBuckets; b++) {
		const start = Math.floor(b * bucketSize);
		const end = Math.min(n, Math.floor((b + 1) * bucketSize));
		if (start >= end) continue;

		let minIdx = start;
		let maxIdx = start;
		let minVal = segment.values[start];
		let maxVal = segment.values[start];

		for (let i = start + 1; i < end; i++) {
			const v = segment.values[i];
			if (v < minVal) {
				minVal = v;
				minIdx = i;
			}
			if (v > maxVal) {
				maxVal = v;
				maxIdx = i;
			}
		}

		// Preserve bucket entry, extrema (in depth order), and exit without duplicates
		const indices = [start, minIdx, maxIdx, end - 1].sort((a, c) => a - c);
		let lastIdx = -1;
		for (const idx of indices) {
			if (idx !== lastIdx) {
				outDepths.push(segment.depths[idx]);
				outValues.push(segment.values[idx]);
				lastIdx = idx;
			}
		}
	}

	return { depths: outDepths, values: outValues };
}

function decimateSegmentLttb(
	segment: FiniteCurveSegment,
	threshold: number
): FiniteCurveSegment {
	const n = segment.depths.length;
	const target = Math.max(2, Math.floor(threshold));
	if (n <= target) {
		return segment;
	}

	const outDepths: number[] = new Array(target);
	const outValues: number[] = new Array(target);

	const every = (n - 2) / (target - 2);
	let a = 0;
	outDepths[0] = segment.depths[0];
	outValues[0] = segment.values[0];

	for (let i = 0; i < target - 2; i++) {
		const avgRangeStart = Math.floor((i + 1) * every) + 1;
		const avgRangeEnd = Math.min(n, Math.floor((i + 2) * every) + 1);
		const avgCount = Math.max(1, avgRangeEnd - avgRangeStart);

		let avgX = 0;
		let avgY = 0;
		for (let j = avgRangeStart; j < avgRangeEnd; j++) {
			avgX += segment.depths[j];
			avgY += segment.values[j];
		}
		avgX /= avgCount;
		avgY /= avgCount;

		const rangeOffs = Math.floor(i * every) + 1;
		const rangeTo = Math.min(n - 1, Math.floor((i + 1) * every) + 1);

		const pointAx = segment.depths[a];
		const pointAy = segment.values[a];

		let maxArea = -1;
		let nextA = rangeOffs;

		for (let j = rangeOffs; j < rangeTo; j++) {
			const area =
				Math.abs(
					(pointAx - avgX) * (segment.values[j] - pointAy) -
						(pointAx - segment.depths[j]) * (avgY - pointAy)
				) * 0.5;
			if (area > maxArea) {
				maxArea = area;
				nextA = j;
			}
		}

		outDepths[i + 1] = segment.depths[nextA];
		outValues[i + 1] = segment.values[nextA];
		a = nextA;
	}

	outDepths[target - 1] = segment.depths[n - 1];
	outValues[target - 1] = segment.values[n - 1];

	return { depths: outDepths, values: outValues };
}

function stitchSegmentsWithNullBreaks(
	segments: readonly FiniteCurveSegment[],
	originalCount: number
): DecimatedCurveSeries {
	const depths: (number | null)[] = [];
	const values: (number | null)[] = [];

	for (let s = 0; s < segments.length; s++) {
		if (s > 0) {
			depths.push(null);
			values.push(null);
		}
		const seg = segments[s];
		for (let i = 0; i < seg.depths.length; i++) {
			depths.push(seg.depths[i]);
			values.push(seg.values[i]);
		}
	}

	return {
		depths,
		values,
		originalCount,
		decimatedCount: depths.filter((v) => v !== null).length,
		segmentCount: segments.length
	};
}

/**
 * Min-Max bucket decimation across finite contiguous segments.
 *
 * Preserves every local minimum and maximum per vertical pixel bucket so thin
 * beds, tight streaks, and caliper washouts are never aliased away, while
 * inserting `null` breaks between segments for `connectgaps: false` plotting.
 */
export function decimateMinMaxBuckets(
	depths: readonly NullableNumber[],
	values: readonly NullableNumber[],
	maxBuckets = 1000,
	maxGapFactor = 3.0
): DecimatedCurveSeries {
	const n = Math.min(depths.length, values.length);
	const segments = splitFiniteSegments(depths, values, maxGapFactor);
	if (segments.length === 0) {
		return { depths: [], values: [], originalCount: n, decimatedCount: 0, segmentCount: 0 };
	}

	const totalFinite = segments.reduce((acc, s) => acc + s.depths.length, 0);
	const budget = Math.max(segments.length, Math.floor(maxBuckets));
	const reduced = segments.map((seg) => {
		const share = Math.max(1, Math.round((seg.depths.length / totalFinite) * budget));
		return decimateSegmentMinMax(seg, share);
	});
	return stitchSegmentsWithNullBreaks(reduced, n);
}

/**
 * Largest-Triangle-Three-Buckets (LTTB) decimation across finite contiguous segments.
 */
export function decimateLttb(
	depths: readonly NullableNumber[],
	values: readonly NullableNumber[],
	threshold = 1000,
	maxGapFactor = 3.0
): DecimatedCurveSeries {
	const n = Math.min(depths.length, values.length);
	const segments = splitFiniteSegments(depths, values, maxGapFactor);
	if (segments.length === 0) {
		return { depths: [], values: [], originalCount: n, decimatedCount: 0, segmentCount: 0 };
	}

	const totalFinite = segments.reduce((acc, s) => acc + s.depths.length, 0);
	const budget = Math.max(segments.length * 2, Math.floor(threshold));
	const reduced = segments.map((seg) => {
		const share = Math.max(2, Math.round((seg.depths.length / totalFinite) * budget));
		return decimateSegmentLttb(seg, share);
	});
	return stitchSegmentsWithNullBreaks(reduced, n);
}
