/**
 * Single source of truth for the multi-track well-plot geometry.
 *
 * `left`/`width` are percentages of the plot area (used by the HTML scale
 * headers and the inspection hover boxes). `domain` is the matching Plotly
 * axis domain in 0..1 fractions. Keep the two in sync when changing a track.
 *
 * With 8 tracks the widths plus the 1% inter-track gaps must total 100%:
 *   13 + 13 + 13 + 12.5 + 11.5 + 13 + 5.5 + 11.5 = 93, gaps = 7 x 1 = 7.
 */
export interface TrackLayoutEntry {
	left: number;
	width: number;
	domain: [number, number];
}

export const TRACK_LAYOUT = {
	gr: { left: 0, width: 13, domain: [0, 0.13] },
	res: { left: 14, width: 13, domain: [0.14, 0.27] },
	porLogs: { left: 28, width: 13, domain: [0.28, 0.41] },
	litho: { left: 42, width: 12.5, domain: [0.42, 0.545] },
	porosity: { left: 55.5, width: 11.5, domain: [0.555, 0.67] },
	perm: { left: 68, width: 13, domain: [0.68, 0.81] },
	drt: { left: 82, width: 5.5, domain: [0.82, 0.875] },
	sat: { left: 88.5, width: 11.5, domain: [0.885, 1] }
} as const satisfies Record<string, TrackLayoutEntry>;

/**
 * 9-track layout inserting the Formation Pressure Test (FPT) track directly next to Track 6 (PERM/Mobility).
 * Widths: 11.5 + 11.5 + 11.5 + 11.2 + 10.2 + 11.2 + 11.8 + 4.7 + 10.0 = 93.6%, plus 8 x 0.8% gaps = 6.4% -> 100.0%.
 */
export const TRACK_LAYOUT_WITH_FPT = {
	gr: { left: 0, width: 11.5, domain: [0, 0.115] },
	res: { left: 12.3, width: 11.5, domain: [0.123, 0.238] },
	porLogs: { left: 24.6, width: 11.5, domain: [0.246, 0.361] },
	litho: { left: 36.9, width: 11.2, domain: [0.369, 0.481] },
	porosity: { left: 48.9, width: 10.2, domain: [0.489, 0.591] },
	perm: { left: 59.9, width: 11.2, domain: [0.599, 0.711] },
	fpt: { left: 71.9, width: 11.8, domain: [0.719, 0.837] },
	drt: { left: 84.5, width: 4.7, domain: [0.845, 0.892] },
	sat: { left: 90.0, width: 10.0, domain: [0.9, 1] }
} as const satisfies Record<string, TrackLayoutEntry>;

export type TrackKey = keyof typeof TRACK_LAYOUT;
export type TrackKeyWithFpt = keyof typeof TRACK_LAYOUT_WITH_FPT;

/**
 * 9-track layout appending the Mud Gas (Haworth) fluid-type track directly beside Track 8 (SAT).
 * Widths: 12.1 + 12.1 + 12.1 + 11.7 + 10.7 + 12.1 + 5.0 + 11.2 + 6.6 = 93.6%, plus 8 x 0.8% gaps = 6.4% -> 100.0%.
 */
export const TRACK_LAYOUT_WITH_MUD_GAS = {
	gr: { left: 0, width: 12.1, domain: [0, 0.121] },
	res: { left: 12.9, width: 12.1, domain: [0.129, 0.25] },
	porLogs: { left: 25.8, width: 12.1, domain: [0.258, 0.379] },
	litho: { left: 38.7, width: 11.7, domain: [0.387, 0.504] },
	porosity: { left: 51.2, width: 10.7, domain: [0.512, 0.619] },
	perm: { left: 62.7, width: 12.1, domain: [0.627, 0.748] },
	drt: { left: 75.6, width: 5.0, domain: [0.756, 0.806] },
	sat: { left: 81.4, width: 11.2, domain: [0.814, 0.926] },
	mudGas: { left: 93.4, width: 6.6, domain: [0.934, 1] }
} as const satisfies Record<string, TrackLayoutEntry>;

/**
 * 10-track layout with both FPT (next to PERM) and Mud Gas (next to SAT).
 * Widths: 10.8 + 10.8 + 10.8 + 10.4 + 9.6 + 10.4 + 11.2 + 4.5 + 9.4 + 5.8 = 93.7%, plus 9 x 0.7% gaps = 6.3% -> 100.0%.
 */
export const TRACK_LAYOUT_WITH_FPT_AND_MUD_GAS = {
	gr: { left: 0, width: 10.8, domain: [0, 0.108] },
	res: { left: 11.5, width: 10.8, domain: [0.115, 0.223] },
	porLogs: { left: 23.0, width: 10.8, domain: [0.23, 0.338] },
	litho: { left: 34.5, width: 10.4, domain: [0.345, 0.449] },
	porosity: { left: 45.6, width: 9.6, domain: [0.456, 0.552] },
	perm: { left: 55.9, width: 10.4, domain: [0.559, 0.663] },
	fpt: { left: 67.0, width: 11.2, domain: [0.67, 0.782] },
	drt: { left: 78.9, width: 4.5, domain: [0.789, 0.834] },
	sat: { left: 84.1, width: 9.4, domain: [0.841, 0.935] },
	mudGas: { left: 94.2, width: 5.8, domain: [0.942, 1] }
} as const satisfies Record<string, TrackLayoutEntry>;

export interface ActiveTrackLayout {
	gr: TrackLayoutEntry;
	res: TrackLayoutEntry;
	porLogs: TrackLayoutEntry;
	litho: TrackLayoutEntry;
	porosity: TrackLayoutEntry;
	perm: TrackLayoutEntry;
	fpt: TrackLayoutEntry | null;
	drt: TrackLayoutEntry | null;
	sat: TrackLayoutEntry;
	mudGas: TrackLayoutEntry | null;
	bulkVol: TrackLayoutEntry | null;
}

const DYNAMIC_TRACK_WEIGHTS = {
	gr: 12.6,
	res: 12.6,
	porLogs: 12.6,
	litho: 12.2,
	porosity: 11.2,
	perm: 12.4,
	fpt: 12.2,
	drt: 5.2,
	sat: 11.4,
	mudGas: 6.8,
	bulkVol: 12.2
} as const;

const TRACK_MIN_WIDTH_PX = {
	gr: 108,
	res: 108,
	porLogs: 114,
	litho: 110,
	porosity: 102,
	perm: 108,
	fpt: 114,
	drt: 56,
	sat: 110,
	mudGas: 76,
	bulkVol: 114
} as const;

type AllTrackKey = keyof typeof DYNAMIC_TRACK_WEIGHTS;

function buildDynamicTrackLayout(activeKeys: readonly AllTrackKey[]): ActiveTrackLayout {
	const count = activeKeys.length;
	const gap = count >= 11 ? 0.6 : count >= 10 ? 0.7 : count >= 9 ? 0.8 : 1.0;
	const usable = 100 - gap * (count - 1);
	const totalWeight = activeKeys.reduce((sum, key) => sum + DYNAMIC_TRACK_WEIGHTS[key], 0);

	const entries: Partial<Record<AllTrackKey, TrackLayoutEntry>> = {};
	let cursor = 0;
	for (let i = 0; i < count; i++) {
		const key = activeKeys[i];
		const isLast = i === count - 1;
		const left = Number(cursor.toFixed(4));
		const width = isLast
			? Number((100 - left).toFixed(4))
			: Number(((DYNAMIC_TRACK_WEIGHTS[key] / totalWeight) * usable).toFixed(4));
		const domStart = Number((left / 100).toFixed(6));
		const domEnd = isLast ? 1 : Number(((left + width) / 100).toFixed(6));
		entries[key] = { left, width, domain: [domStart, domEnd] };
		cursor = left + width + gap;
	}

	return {
		gr: entries.gr!,
		res: entries.res!,
		porLogs: entries.porLogs!,
		litho: entries.litho!,
		porosity: entries.porosity!,
		perm: entries.perm!,
		fpt: entries.fpt ?? null,
		drt: entries.drt ?? null,
		sat: entries.sat!,
		mudGas: entries.mudGas ?? null,
		bulkVol: entries.bulkVol ?? null
	};
}

export function getTrackLayout(
	showFpt: boolean,
	showMudGas = false,
	showBulkVol = false,
	showDrt = true
): ActiveTrackLayout {
	if (showDrt && !showBulkVol) {
		if (showFpt && showMudGas) {
			return { ...TRACK_LAYOUT_WITH_FPT_AND_MUD_GAS, bulkVol: null };
		}
		if (showMudGas) {
			return { ...TRACK_LAYOUT_WITH_MUD_GAS, fpt: null, bulkVol: null };
		}
		if (showFpt) {
			return { ...TRACK_LAYOUT_WITH_FPT, mudGas: null, bulkVol: null };
		}
		return { ...TRACK_LAYOUT, fpt: null, mudGas: null, bulkVol: null };
	}

	const active: AllTrackKey[] = ['gr', 'res', 'porLogs', 'litho', 'porosity', 'perm'];
	if (showFpt) active.push('fpt');
	if (showDrt) active.push('drt');
	active.push('sat');
	if (showMudGas) active.push('mudGas');
	if (showBulkVol) active.push('bulkVol');
	return buildDynamicTrackLayout(active);
}

/**
 * Comfortable minimum pixel width for the active track area so headers and curves
 * remain legible without clipping when 9-11 tracks are enabled on narrow panes.
 */
export function computeMinTracksWidthPx(layout: ActiveTrackLayout): number {
	let sum =
		TRACK_MIN_WIDTH_PX.gr +
		TRACK_MIN_WIDTH_PX.res +
		TRACK_MIN_WIDTH_PX.porLogs +
		TRACK_MIN_WIDTH_PX.litho +
		TRACK_MIN_WIDTH_PX.porosity +
		TRACK_MIN_WIDTH_PX.perm +
		TRACK_MIN_WIDTH_PX.sat;
	if (layout.fpt) sum += TRACK_MIN_WIDTH_PX.fpt;
	if (layout.drt) sum += TRACK_MIN_WIDTH_PX.drt;
	if (layout.mudGas) sum += TRACK_MIN_WIDTH_PX.mudGas;
	if (layout.bulkVol) sum += TRACK_MIN_WIDTH_PX.bulkVol;
	return sum;
}

/** Recommended static PNG export width (CSS px) scaling gently when optional tracks are active. */
export function computeRecommendedExportWidth(layout: ActiveTrackLayout, baseWidth = 1280): number {
	let extraTracks = 0;
	if (layout.fpt) extraTracks += 1;
	if (layout.mudGas) extraTracks += 0.6;
	if (layout.bulkVol) extraTracks += 1;
	return Math.round(baseWidth + extraTracks * 140);
}

/**
 * Porosity track x-axis range. Porosity is plotted in true v/v (0 -> 0.5);
 * the old combined lithology track stretched it x2 to share a 0 -> 1 axis.
 */
export const POROSITY_TRACK_RANGE = [0, 0.5] as const;

/** Caliper & bit-size scale (in) mapped onto the right half (x = 100..200) of Track 1 (GR 0..200). */
export const CALI_SCALE_MIN_IN = 6;
export const CALI_SCALE_MAX_IN = 16;
export const CALI_TRACK_X_MIN = 100;
export const CALI_TRACK_X_MAX = 200;

/** Map a caliper or bit-size value (inches) onto Track 1's right half [100, 200]. */
export function caliInToTrack1X(valIn: number | null | undefined, clamp = false): number | null {
	if (valIn === null || valIn === undefined || !Number.isFinite(valIn)) return null;
	const x =
		CALI_TRACK_X_MIN +
		((valIn - CALI_SCALE_MIN_IN) / (CALI_SCALE_MAX_IN - CALI_SCALE_MIN_IN)) *
			(CALI_TRACK_X_MAX - CALI_TRACK_X_MIN);
	if (clamp) return Math.max(CALI_TRACK_X_MIN, Math.min(CALI_TRACK_X_MAX, x));
	return Math.max(CALI_TRACK_X_MIN, x);
}

export interface CaliBsFillSeries {
	y: number[];
	bsX: number[];
	washoutX: number[];
	mudcakeX: number[];
	hasWashout: boolean;
	hasMudcake: boolean;
}

/**
 * Build gap-pinched, crossing-interpolated Plotly 'tonextx' fill arrays for CALI vs BS
 * on the right half of Track 1 [100, 200]:
 * - washoutX = max(bsX, caliX) -> fills CALI > BS (washout / hole enlargement)
 * - mudcakeX = min(bsX, caliX) -> fills CALI < BS (mudcake / tight hole)
 *
 * Inserts exact linear crossing points where (CALI - BS) changes sign so the two fills
 * meet cleanly without jagged triangles or bleed-through, and pinches to bsX across gaps.
 */
export function buildCaliBsFillSeries(
	caliIn: readonly (number | null)[],
	bsIn: readonly (number | null)[],
	depths: readonly number[]
): CaliBsFillSeries {
	const y: number[] = [];
	const bsX: number[] = [];
	const washoutX: number[] = [];
	const mudcakeX: number[] = [];
	let hasWashout = false;
	let hasMudcake = false;

	const n = Math.min(caliIn.length, bsIn.length, depths.length);
	const mapC = new Array<number | null>(n);
	const mapB = new Array<number | null>(n);
	let lastPinch = CALI_TRACK_X_MIN;
	let foundPinch = false;

	for (let i = 0; i < n; i++) {
		const c = caliInToTrack1X(caliIn[i], true);
		const b = caliInToTrack1X(bsIn[i], true);
		mapC[i] = c;
		mapB[i] = b;
		if (!foundPinch && b !== null) {
			lastPinch = b;
			foundPinch = true;
		}
	}

	const isValid = (idx: number) =>
		idx >= 0 &&
		idx < n &&
		mapC[idx] !== null &&
		mapB[idx] !== null &&
		Number.isFinite(depths[idx]);

	const pushPoint = (depth: number, b: number, w: number, m: number) => {
		y.push(depth);
		bsX.push(b);
		washoutX.push(w);
		mudcakeX.push(m);
	};

	for (let i = 0; i < n; i++) {
		const d = depths[i];
		if (!Number.isFinite(d)) continue;

		if (isValid(i)) {
			const c = mapC[i]!;
			const b = mapB[i]!;
			lastPinch = b;

			if (!isValid(i - 1)) {
				// Pinch start of valid segment so tonextx has zero area entering from a gap
				pushPoint(d, b, b, b);
			} else {
				// Insert exact linear crossing point when CALI crosses BS between i-1 and i
				const cPrev = mapC[i - 1]!;
				const bPrev = mapB[i - 1]!;
				const diff0 = cPrev - bPrev;
				const diff1 = c - b;
				if ((diff0 > 0 && diff1 < 0) || (diff0 < 0 && diff1 > 0)) {
					const t = diff0 / (diff0 - diff1);
					const dCross = depths[i - 1] + t * (d - depths[i - 1]);
					const xCross = bPrev + t * (b - bPrev);
					pushPoint(dCross, xCross, xCross, xCross);
				}
			}

			if (c > b + 1e-6) hasWashout = true;
			if (c < b - 1e-6) hasMudcake = true;
			pushPoint(d, b, Math.max(b, c), Math.min(b, c));

			if (!isValid(i + 1)) {
				// Pinch end of valid segment
				pushPoint(d, b, b, b);
			}
		} else {
			pushPoint(d, lastPinch, lastPinch, lastPinch);
		}
	}

	return { y, bsX, washoutX, mudcakeX, hasWashout, hasMudcake };
}

export type RhobScalePreset = 'standard' | 'unconsolidated';

export const RHOB_SCALES: Record<RhobScalePreset, { min: number; max: number; label: string }> = {
	standard: { min: 1.95, max: 2.95, label: 'Standard (1.95–2.95 g/cc)' },
	unconsolidated: { min: 1.85, max: 2.85, label: 'Unconsolidated Sandstone (1.85–2.85 g/cc)' }
};

/**
 * Map a bulk density value (g/cc) onto Track 3's NPHI axis [0.45 -> -0.15 v/v]
 * using the selected RHOB scale preset.
 */
export function rhobToTrack3X(
	valGcc: number | null | undefined,
	scale: RhobScalePreset = 'standard'
): number | null {
	if (valGcc === null || valGcc === undefined || !Number.isFinite(valGcc)) return null;
	const { min, max } = RHOB_SCALES[scale];
	return 0.45 - ((valGcc - min) / (max - min)) * 0.6;
}

/**
 * Build contiguous [minDepth, maxDepth] spans from `visibleIndices` over `depths`.
 * Handles non-contiguous multi-zone selections as separate spans.
 */
export function buildActiveDepthSpans(
	depths: readonly (number | null | undefined)[],
	visibleIndices: readonly number[]
): Array<[number, number]> {
	if (!depths.length || !visibleIndices.length) return [];
	const spans: Array<[number, number]> = [];
	let prevIdx = -2;
	let curLo = Infinity;
	let curHi = -Infinity;

	for (let k = 0; k < visibleIndices.length; k++) {
		const idx = visibleIndices[k];
		const d = depths[idx];
		if (typeof d !== 'number' || !Number.isFinite(d)) continue;
		if (idx === prevIdx + 1 && Number.isFinite(curLo)) {
			if (d < curLo) curLo = d;
			if (d > curHi) curHi = d;
		} else {
			if (Number.isFinite(curLo) && Number.isFinite(curHi)) {
				spans.push([curLo, curHi]);
			}
			curLo = d;
			curHi = d;
		}
		prevIdx = idx;
	}
	if (Number.isFinite(curLo) && Number.isFinite(curHi)) {
		spans.push([curLo, curHi]);
	}
	return spans;
}

/**
 * Return true if the depth interval [topDepth, bottomDepth] overlaps the active
 * zone / depth filter. Supports point intervals (top === bottom) and intervals
 * spanning across one or more active zones.
 */
export function isIntervalInActiveFilter(
	topDepth: number,
	bottomDepth: number,
	opts: {
		hasActiveFilter: boolean;
		isDepthInActiveFilter: (depth: number) => boolean;
		activeMdSpans: readonly [number, number][];
	}
): boolean {
	if (!Number.isFinite(topDepth) || !Number.isFinite(bottomDepth)) return false;
	if (!opts.hasActiveFilter) return true;
	const lo = Math.min(topDepth, bottomDepth);
	const hi = Math.max(topDepth, bottomDepth);
	if (
		opts.isDepthInActiveFilter(lo) ||
		opts.isDepthInActiveFilter(hi) ||
		opts.isDepthInActiveFilter(0.5 * (lo + hi))
	) {
		return true;
	}
	for (const [sLo, sHi] of opts.activeMdSpans) {
		if (lo <= sHi && hi >= sLo) return true;
	}
	return false;
}

/**
 * Return true if any curve matching `aliases` has at least one finite value
 * (optionally matching `predicate`) within `visibleIndices` (the active zone/depth filter).
 */
export function hasCurveDataInIndices(
	curves: Record<string, readonly (number | null | undefined)[] | undefined>,
	aliases: readonly string[],
	visibleIndices: readonly number[],
	hasActiveFilter: boolean,
	predicate?: (v: number) => boolean
): boolean {
	const useVisible = hasActiveFilter || visibleIndices.length > 0;
	for (const mnem of aliases) {
		const arr = curves[mnem];
		if (!arr || arr.length === 0) continue;
		if (useVisible) {
			for (let k = 0; k < visibleIndices.length; k++) {
				const v = arr[visibleIndices[k]];
				if (typeof v === 'number' && Number.isFinite(v) && (!predicate || predicate(v))) {
					return true;
				}
			}
		} else {
			for (let i = 0; i < arr.length; i++) {
				const v = arr[i];
				if (typeof v === 'number' && Number.isFinite(v) && (!predicate || predicate(v))) {
					return true;
				}
			}
		}
	}
	return false;
}
