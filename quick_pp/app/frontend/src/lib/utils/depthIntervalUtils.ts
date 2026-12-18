/**
 * Pure frontend utilities for depth-interval trimming preview, gap-safe depth shifting,
 * per-curve coverage sparkbars, and stray depth-island detection.
 *
 * All depths are handled in canonical metres (m) internally; UI components convert
 * to/from display units via `$lib/utils/depthUnits`.
 */

import { toFiniteOrNull } from './numericGuards.ts';

export type DepthIntervalMode = 'nullify_curves' | 'trim_well';
export type DepthIntervalCondition = 'below' | 'above' | 'between' | 'outside';

export interface DepthBandM {
	top: number;
	bottom: number;
	label?: string;
}

export interface StrayDepthIsland {
	topM: number;
	bottomM: number;
	gapM: number;
	position: 'below_main' | 'above_main';
	sampleCount: number;
	curveCount: number;
	curves: string[];
	mainTopM: number;
	mainBottomM: number;
	suggestedCondition: 'below' | 'above';
	suggestedCutoffM: number;
}

export interface CurveCoverageSegment {
	topM: number;
	bottomM: number;
	leftPct: number;
	widthPct: number;
}

const NON_LOG_TRAJECTORY_OR_INDEX_COLUMNS = new Set([
	'DEPTH',
	'DEPT',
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
	'Y',
	// Synthesized hole-section / zero-filled QC flag columns should not mask unlogged log gaps
	'BS',
	'ENV_BS',
	'BADHOLE',
	'BADHOLE_BASE',
	'BADHOLE_SEV',
	'COAL_FLAG',
	'TIGHT_FLAG'
]);

/**
 * Estimate median positive sampling step from a 1D depth array.
 */
export function estimateMedianDepthStep(depths: number[]): number {
	const finite: number[] = [];
	for (let i = 0; i < depths.length; i++) {
		const d = depths[i];
		if (typeof d === 'number' && Number.isFinite(d)) finite.push(d);
	}
	if (finite.length < 2) return 0.1524;
	finite.sort((a, b) => a - b);
	const diffs: number[] = [];
	for (let i = 1; i < finite.length; i++) {
		const diff = finite[i] - finite[i - 1];
		if (diff > 1e-7) diffs.push(diff);
	}
	if (diffs.length === 0) return 0.1524;
	diffs.sort((a, b) => a - b);
	const mid = Math.floor(diffs.length / 2);
	return diffs.length % 2 === 1 ? diffs[mid] : 0.5 * (diffs[mid - 1] + diffs[mid]);
}

/**
 * Gap-safe linear depth shift matching Python `quick_pp.core.depth_interval.gap_safe_depth_shift`.
 * Never interpolates straight lines across unlogged gaps (> maxGapFactor * medianStep).
 */
export function gapSafeDepthShiftClient(
	depths: number[],
	values: number[],
	shift: number,
	targetIndices?: Set<number>,
	maxGapFactor: number = 1.5
): number[] {
	const n = depths.length;
	const result = values.slice();
	if (n === 0 || values.length !== n) return result;

	const validPairs: Array<{ d: number; v: number }> = [];
	for (let i = 0; i < n; i++) {
		const d = depths[i];
		const v = values[i];
		if (
			typeof d === 'number' &&
			Number.isFinite(d) &&
			typeof v === 'number' &&
			Number.isFinite(v)
		) {
			validPairs.push({ d: d + shift, v });
		}
	}
	validPairs.sort((a, b) => a.d - b.d);

	const indices: number[] = targetIndices
		? Array.from(targetIndices)
		: Array.from({ length: n }, (_, i) => i);

	if (validPairs.length < 2) {
		for (const idx of indices) {
			if (idx >= 0 && idx < n) result[idx] = Number.NaN;
		}
		return result;
	}

	const medianStep = estimateMedianDepthStep(depths);
	const maxAllowedSpan = Math.max(maxGapFactor * medianStep, 1e-6);

	for (const idx of indices) {
		if (idx < 0 || idx >= n) continue;
		const targetD = depths[idx];
		if (typeof targetD !== 'number' || !Number.isFinite(targetD)) {
			result[idx] = Number.NaN;
			continue;
		}
		if (targetD < validPairs[0].d - 1e-9 || targetD > validPairs[validPairs.length - 1].d + 1e-9) {
			result[idx] = Number.NaN;
			continue;
		}
		let lo = 0;
		let hi = validPairs.length - 1;
		while (lo < hi - 1) {
			const mid = (lo + hi) >> 1;
			if (validPairs[mid].d <= targetD) lo = mid;
			else hi = mid;
		}
		const p0 = validPairs[lo];
		const p1 = validPairs[hi];
		if (Math.abs(targetD - p0.d) <= 1e-9) {
			result[idx] = p0.v;
			continue;
		}
		if (Math.abs(targetD - p1.d) <= 1e-9) {
			result[idx] = p1.v;
			continue;
		}
		const span = p1.d - p0.d;
		if (span <= 1e-9) {
			result[idx] = p0.v;
		} else if (span <= maxAllowedSpan) {
			result[idx] = p0.v + ((targetD - p0.d) / span) * (p1.v - p0.v);
		} else {
			// Unlogged gap: never interpolate across missing data
			result[idx] = Number.NaN;
		}
	}
	return result;
}

/**
 * Compute red-hatched preview bands (in canonical metres) for the log plot overlay.
 */
export function computeTrimPreviewBandsM(
	condition: DepthIntervalCondition,
	topM: number | null,
	bottomM: number | null,
	wellMinM: number,
	wellMaxM: number
): DepthBandM[] {
	const t = toFiniteOrNull(topM);
	const b = toFiniteOrNull(bottomM);
	if (!Number.isFinite(wellMinM) || !Number.isFinite(wellMaxM) || wellMaxM <= wellMinM) {
		return [];
	}

	if (condition === 'below') {
		if (t === null || t >= wellMaxM) return [];
		const clampedTop = Math.max(wellMinM, t);
		return [{ top: clampedTop, bottom: wellMaxM, label: 'DELETE BELOW' }];
	}
	if (condition === 'above') {
		const cutoff = b !== null ? b : t;
		if (cutoff === null || cutoff <= wellMinM) return [];
		const clampedBot = Math.min(wellMaxM, cutoff);
		return [{ top: wellMinM, bottom: clampedBot, label: 'DELETE ABOVE' }];
	}
	if (condition === 'between') {
		if (t === null || b === null || t > b) return [];
		const lo = Math.max(wellMinM, t);
		const hi = Math.min(wellMaxM, b);
		if (hi <= lo) return [];
		return [{ top: lo, bottom: hi, label: 'DELETE INTERVAL' }];
	}
	if (condition === 'outside') {
		if (t === null || b === null || t >= b) return [];
		const bands: DepthBandM[] = [];
		if (t > wellMinM) {
			bands.push({ top: wellMinM, bottom: Math.min(wellMaxM, t), label: 'TRIM ABOVE' });
		}
		if (b < wellMaxM) {
			bands.push({ top: Math.max(wellMinM, b), bottom: wellMaxM, label: 'TRIM BELOW' });
		}
		return bands;
	}
	return [];
}

/**
 * Compute horizontal coverage segments (0-100%) for a curve's depth sparkbar.
 */
export function computeCurveCoverageSegments(
	depthsM: number[],
	values: number[] | undefined,
	wellMinM: number,
	wellMaxM: number,
	gapMultiplier: number = 12
): CurveCoverageSegment[] {
	if (!values || depthsM.length === 0 || values.length !== depthsM.length) return [];
	const totalSpan = wellMaxM - wellMinM;
	if (!Number.isFinite(totalSpan) || totalSpan <= 1e-6) return [];

	const validDepths: number[] = [];
	for (let i = 0; i < depthsM.length; i++) {
		const d = depthsM[i];
		const v = values[i];
		if (
			typeof d === 'number' &&
			Number.isFinite(d) &&
			typeof v === 'number' &&
			Number.isFinite(v)
		) {
			validDepths.push(d);
		}
	}
	if (validDepths.length === 0) return [];
	validDepths.sort((a, b) => a - b);

	const step = estimateMedianDepthStep(depthsM);
	const gapThreshold = Math.max(gapMultiplier * step, totalSpan * 0.015, 2.0);

	const rawSegs: Array<{ topM: number; bottomM: number }> = [];
	let segStart = validDepths[0];
	let segPrev = validDepths[0];
	for (let i = 1; i < validDepths.length; i++) {
		const cur = validDepths[i];
		if (cur - segPrev > gapThreshold) {
			rawSegs.push({ topM: segStart, bottomM: segPrev });
			segStart = cur;
		}
		segPrev = cur;
	}
	rawSegs.push({ topM: segStart, bottomM: segPrev });

	return rawSegs.map((seg) => {
		const leftPct = Math.max(0, Math.min(100, ((seg.topM - wellMinM) / totalSpan) * 100));
		const rightPct = Math.max(0, Math.min(100, ((seg.bottomM - wellMinM) / totalSpan) * 100));
		const widthPct = Math.max(1.5, rightPct - leftPct);
		return {
			topM: seg.topM,
			bottomM: seg.bottomM,
			leftPct,
			widthPct: Math.min(100 - leftPct, widthPct)
		};
	});
}

/**
 * Detect disconnected stray depth islands separated from the main logged interval
 * by a large unlogged gap (mirrors Python `detect_stray_depth_islands`).
 */
export function detectStrayDepthIslandsClient(
	depthsM: number[],
	curves: Record<string, number[]>,
	minGapM: number = 50.0,
	minGapSteps: number = 100.0
): StrayDepthIsland[] {
	const n = depthsM.length;
	if (n < 4) return [];

	const activeCols: Array<{ name: string; arr: number[] }> = [];
	const anyValid = new Uint8Array(n);
	for (const [col, arr] of Object.entries(curves)) {
		const up = col.trim().toUpperCase();
		if (!up || NON_LOG_TRAJECTORY_OR_INDEX_COLUMNS.has(up) || up.endsWith('_ORI')) continue;
		if (!Array.isArray(arr) || arr.length !== n) continue;
		let hasAny = false;
		for (let i = 0; i < n; i++) {
			if (typeof arr[i] === 'number' && Number.isFinite(arr[i])) {
				anyValid[i] = 1;
				hasAny = true;
			}
		}
		if (hasAny) activeCols.push({ name: up, arr });
	}

	const validIdx: number[] = [];
	for (let i = 0; i < n; i++) {
		const d = depthsM[i];
		if (anyValid[i] === 1 && typeof d === 'number' && Number.isFinite(d)) {
			validIdx.push(i);
		}
	}
	if (validIdx.length < 4) return [];

	validIdx.sort((a, b) => depthsM[a] - depthsM[b]);
	const sortedD = validIdx.map((i) => depthsM[i]);
	const medianStep = estimateMedianDepthStep(sortedD);
	const gapThreshold = Math.max(minGapM, minGapSteps * medianStep);

	const splitPos: number[] = [];
	for (let i = 1; i < sortedD.length; i++) {
		if (sortedD[i] - sortedD[i - 1] >= gapThreshold) {
			splitPos.push(i);
		}
	}
	if (splitPos.length === 0) return [];

	const starts = [0, ...splitPos];
	const ends = [...splitPos, sortedD.length];

	interface SegmentInfo {
		topM: number;
		bottomM: number;
		sampleCount: number;
		curves: string[];
		score: number;
	}
	const segments: SegmentInfo[] = [];
	for (let s = 0; s < starts.length; s++) {
		const lo = starts[s];
		const hi = ends[s];
		const segCurves: string[] = [];
		let score = 0;
		for (const { name, arr } of activeCols) {
			let cCount = 0;
			for (let k = lo; k < hi; k++) {
				const v = arr[validIdx[k]];
				if (typeof v === 'number' && Number.isFinite(v)) cCount++;
			}
			if (cCount > 0) {
				segCurves.push(name);
				score += cCount;
			}
		}
		segCurves.sort();
		segments.push({
			topM: sortedD[lo],
			bottomM: sortedD[hi - 1],
			sampleCount: hi - lo,
			curves: segCurves,
			score
		});
	}

	if (segments.length < 2) return [];

	let mainIdx = 0;
	for (let i = 1; i < segments.length; i++) {
		if (
			segments[i].score > segments[mainIdx].score ||
			(segments[i].score === segments[mainIdx].score &&
				segments[i].sampleCount > segments[mainIdx].sampleCount)
		) {
			mainIdx = i;
		}
	}
	const mainSeg = segments[mainIdx];
	const islands: StrayDepthIsland[] = [];

	for (let i = 0; i < segments.length; i++) {
		if (i === mainIdx) continue;
		const seg = segments[i];
		if (seg.topM > mainSeg.bottomM) {
			const gapM = seg.topM - mainSeg.bottomM;
			const margin = Math.min(10.0, 0.05 * gapM);
			islands.push({
				topM: seg.topM,
				bottomM: seg.bottomM,
				gapM,
				position: 'below_main',
				sampleCount: seg.sampleCount,
				curveCount: seg.curves.length,
				curves: seg.curves,
				mainTopM: mainSeg.topM,
				mainBottomM: mainSeg.bottomM,
				suggestedCondition: 'below',
				suggestedCutoffM: mainSeg.bottomM + margin
			});
		} else if (seg.bottomM < mainSeg.topM) {
			const gapM = mainSeg.topM - seg.bottomM;
			const margin = Math.min(10.0, 0.05 * gapM);
			islands.push({
				topM: seg.topM,
				bottomM: seg.bottomM,
				gapM,
				position: 'above_main',
				sampleCount: seg.sampleCount,
				curveCount: seg.curves.length,
				curves: seg.curves,
				mainTopM: mainSeg.topM,
				mainBottomM: mainSeg.bottomM,
				suggestedCondition: 'above',
				suggestedCutoffM: mainSeg.topM - margin
			});
		}
	}

	islands.sort((a, b) => b.gapM - a.gapM);
	return islands;
}

export interface BrushedOverlayBand {
	top: number;
	bottom: number;
	count: number;
}

/**
 * Group brushed row indices into contiguous depth bands for well-plot highlight overlays.
 *
 * Uses the median consecutive depth step (preferring visible indices when supplied, falling back
 * to the full depth curve) so coarse survey tie-in stations or sparse top-of-well gaps never
 * inflate band padding (`±0.5 * step`) or merge unrelated selections.
 */
export function computeBrushedDepthBands(
	brushedIndices: Iterable<number>,
	plotDepths: readonly (number | null | undefined)[],
	visibleIndices?: readonly number[] | null
): BrushedOverlayBand[] {
	if (plotDepths.length === 0) return [];

	const unique = new Set<number>();
	for (const idx of brushedIndices) {
		if (
			Number.isInteger(idx) &&
			idx >= 0 &&
			idx < plotDepths.length &&
			typeof plotDepths[idx] === 'number' &&
			Number.isFinite(plotDepths[idx] as number)
		) {
			unique.add(idx);
		}
	}
	if (unique.size === 0) return [];
	const sorted = Array.from(unique).sort((a, b) => a - b);

	const collectConsecutiveDiffs = (indices?: readonly number[] | null): number[] => {
		const diffs: number[] = [];
		if (indices && indices.length >= 2) {
			for (let k = 1; k < indices.length; k++) {
				const prevIdx = indices[k - 1];
				const idx = indices[k];
				if (idx !== prevIdx + 1) continue;
				const dPrev = plotDepths[prevIdx];
				const dCur = plotDepths[idx];
				if (typeof dPrev !== 'number' || typeof dCur !== 'number') continue;
				const diff = Math.abs(dCur - dPrev);
				if (Number.isFinite(diff) && diff > 1e-4 && diff < 10) {
					diffs.push(diff);
				}
			}
			return diffs;
		}
		for (let i = 1; i < plotDepths.length; i++) {
			const dPrev = plotDepths[i - 1];
			const dCur = plotDepths[i];
			if (typeof dPrev !== 'number' || typeof dCur !== 'number') continue;
			const diff = Math.abs(dCur - dPrev);
			if (Number.isFinite(diff) && diff > 1e-4 && diff < 10) {
				diffs.push(diff);
			}
		}
		return diffs;
	};

	let stepDiffs = collectConsecutiveDiffs(visibleIndices);
	if (stepDiffs.length === 0 && visibleIndices && visibleIndices.length > 0) {
		stepDiffs = collectConsecutiveDiffs(null);
	}
	let step = 0.1524;
	if (stepDiffs.length > 0) {
		stepDiffs.sort((a, b) => a - b);
		const mid = Math.floor(stepDiffs.length / 2);
		step =
			stepDiffs.length % 2 === 1
				? stepDiffs[mid]
				: 0.5 * (stepDiffs[mid - 1] + stepDiffs[mid]);
	}

	const bands: BrushedOverlayBand[] = [];
	const firstD = plotDepths[sorted[0]] as number;
	let curTop = firstD - step * 0.5;
	let curBot = firstD + step * 0.5;
	let curCount = 1;

	for (let k = 1; k < sorted.length; k++) {
		const idx = sorted[k];
		const prevIdx = sorted[k - 1];
		const d = plotDepths[idx] as number;
		const prevD = plotDepths[prevIdx] as number;
		if (idx <= prevIdx + 2 && Math.abs(d - prevD) <= step * 3.5) {
			curTop = Math.min(curTop, d - step * 0.5);
			curBot = Math.max(curBot, d + step * 0.5);
			curCount++;
		} else {
			bands.push({ top: curTop, bottom: curBot, count: curCount });
			curTop = d - step * 0.5;
			curBot = d + step * 0.5;
			curCount = 1;
		}
	}
	bands.push({ top: curTop, bottom: curBot, count: curCount });
	return bands;
}
