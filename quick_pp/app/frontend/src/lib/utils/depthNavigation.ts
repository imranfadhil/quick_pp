import { depthToMeters } from './depthUnits.ts';

export type DepthIndexKind = 'MD' | 'TVDSS';

export type RowDepthTarget =
	| {
			kind: 'point';
			/** Canonical depth in meters. */
			depth: number;
			index?: DepthIndexKind;
			label?: string;
	  }
	| {
			kind: 'interval';
			/** Canonical top depth in meters. */
			top: number;
			/** Canonical bottom depth in meters. */
			bottom: number;
			index?: DepthIndexKind;
			label?: string;
	  };

export type DepthNavMode = 'pan' | 'locate' | 'zoom';

export interface DepthNavRequest {
	seq: number;
	kind: 'point' | 'interval';
	mode: DepthNavMode;
	/** Point depth or interval midpoint (canonical meters). */
	depth: number;
	top?: number;
	bottom?: number;
	index?: DepthIndexKind;
	label?: string;
	pulse?: boolean;
}

export interface ZoomHistoryState {
	back: [number, number][];
	forward: [number, number][];
}

export const DEFAULT_ZOOM_HISTORY_LIMIT = 20;

/**
 * Clamp a `[minVal, maxVal]` depth window inside `[fullMin, fullMax]` by shifting
 * rather than clipping, so edge depths never unintentionally shrink the visible span.
 */
export function clampWindowToBounds(
	minVal: number,
	maxVal: number,
	fullMin: number,
	fullMax: number
): [number, number] {
	const loBound = Math.min(fullMin, fullMax);
	const hiBound = Math.max(fullMin, fullMax);
	const fullSpan = hiBound - loBound;
	const rawMin = Math.min(minVal, maxVal);
	const rawMax = Math.max(minVal, maxVal);
	const span = rawMax - rawMin;

	if (!Number.isFinite(fullSpan) || fullSpan <= 0) {
		return [rawMin, rawMax];
	}
	if (!Number.isFinite(span) || span <= 0 || span >= fullSpan) {
		return [loBound, hiBound];
	}
	if (rawMin < loBound) {
		return [loBound, loBound + span];
	}
	if (rawMax > hiBound) {
		return [hiBound - span, hiBound];
	}
	return [rawMin, rawMax];
}

/**
 * Pure pan: re-center the well plot around `targetDepth` while strictly preserving
 * the current visible depth span. Returns Plotly reversed `[maxD, minD]`.
 */
export function computePanRange(
	targetDepth: number,
	currentRange: [number, number],
	fullRange: [number, number]
): [number, number] {
	const fullMin = Math.min(fullRange[0], fullRange[1]);
	const fullMax = Math.max(fullRange[0], fullRange[1]);
	const fullSpan = Math.max(0, fullMax - fullMin);
	const currentSpan = Math.abs(currentRange[0] - currentRange[1]);
	const span =
		Number.isFinite(currentSpan) && currentSpan > 0
			? Math.min(currentSpan, fullSpan || currentSpan)
			: fullSpan;

	const [newMin, newMax] = clampWindowToBounds(
		targetDepth - span / 2,
		targetDepth + span / 2,
		fullMin,
		fullMax
	);
	return [newMax, newMin];
}

export interface LocatePointOptions {
	minSpanM?: number;
	maxTargetSpanM?: number;
	fullSpanFraction?: number;
	/** When true, always use `targetSpan` (e.g. Shift+Click tight zoom) instead of keeping a narrower span. */
	forceTargetSpan?: boolean;
}

/**
 * Non-compounding locate: if the user is zoomed wider than `targetSpan` (e.g. full-well view),
 * zooms once to a comfortable deterministic `targetSpan`. If already zoomed to `<= targetSpan`,
 * behaves as a pure pan and NEVER compounds/shrinks further.
 */
export function computeLocatePointRange(
	targetDepth: number,
	currentRange: [number, number],
	fullRange: [number, number],
	opts: LocatePointOptions = {}
): [number, number] {
	const {
		minSpanM = 40,
		maxTargetSpanM = 200,
		fullSpanFraction = 0.2,
		forceTargetSpan = false
	} = opts;

	const fullMin = Math.min(fullRange[0], fullRange[1]);
	const fullMax = Math.max(fullRange[0], fullRange[1]);
	const fullSpan = Math.max(0, fullMax - fullMin);
	const currentSpan = Math.abs(currentRange[0] - currentRange[1]);

	const targetSpan =
		fullSpan > 0
			? Math.min(fullSpan, Math.max(minSpanM, Math.min(maxTargetSpanM, fullSpan * fullSpanFraction)))
			: minSpanM;

	const effectiveSpan =
		forceTargetSpan || !Number.isFinite(currentSpan) || currentSpan <= 0
			? targetSpan
			: currentSpan > targetSpan
				? targetSpan
				: currentSpan;

	const [newMin, newMax] = clampWindowToBounds(
		targetDepth - effectiveSpan / 2,
		targetDepth + effectiveSpan / 2,
		fullMin,
		fullMax
	);
	return [newMax, newMin];
}

export interface ZoomIntervalOptions {
	minPadM?: number;
	padFraction?: number;
	minSpanM?: number;
}

/**
 * Deterministic, idempotent interval framing: fits `[top, bottom]` with padding and
 * shifts back into `[fullMin, fullMax]` without shrinking the padded span.
 */
export function computeZoomIntervalRange(
	top: number,
	bottom: number,
	fullRange: [number, number],
	opts: ZoomIntervalOptions = {}
): [number, number] {
	const { minPadM = 10, padFraction = 0.35, minSpanM = 20 } = opts;

	const lo = Math.min(top, bottom);
	const hi = Math.max(top, bottom);
	const mid = (lo + hi) / 2;
	const pad = Math.max(minPadM, (hi - lo) * padFraction);
	let desiredMin = lo - pad;
	let desiredMax = hi + pad;
	if (desiredMax - desiredMin < minSpanM) {
		desiredMin = mid - minSpanM / 2;
		desiredMax = mid + minSpanM / 2;
	}

	const fullMin = Math.min(fullRange[0], fullRange[1]);
	const fullMax = Math.max(fullRange[0], fullRange[1]);
	const [newMin, newMax] = clampWindowToBounds(desiredMin, desiredMax, fullMin, fullMax);
	return [newMax, newMin];
}

export function rangesNearlyEqual(
	a: [number, number] | null | undefined,
	b: [number, number] | null | undefined,
	eps = 1e-3
): boolean {
	if (!a || !b) return false;
	return Math.abs(a[0] - b[0]) <= eps && Math.abs(a[1] - b[1]) <= eps;
}

export function pushZoomHistory(
	history: ZoomHistoryState,
	prevRange: [number, number],
	nextRange: [number, number],
	limit = DEFAULT_ZOOM_HISTORY_LIMIT
): ZoomHistoryState {
	if (
		!Number.isFinite(prevRange[0]) ||
		!Number.isFinite(prevRange[1]) ||
		!Number.isFinite(nextRange[0]) ||
		!Number.isFinite(nextRange[1]) ||
		rangesNearlyEqual(prevRange, nextRange)
	) {
		return history;
	}
	const last = history.back[history.back.length - 1];
	if (rangesNearlyEqual(last, prevRange)) {
		return history.forward.length > 0 ? { back: history.back, forward: [] } : history;
	}
	const nextBack = [...history.back, [prevRange[0], prevRange[1]] as [number, number]];
	if (nextBack.length > limit) {
		nextBack.splice(0, nextBack.length - limit);
	}
	return { back: nextBack, forward: [] };
}

export function popZoomBack(
	history: ZoomHistoryState,
	currentRange: [number, number],
	limit = DEFAULT_ZOOM_HISTORY_LIMIT
): { range: [number, number] | null; history: ZoomHistoryState } {
	if (history.back.length === 0) {
		return { range: null, history };
	}
	const target = history.back[history.back.length - 1];
	const nextBack = history.back.slice(0, -1);
	const nextForward = [...history.forward, [currentRange[0], currentRange[1]] as [number, number]];
	if (nextForward.length > limit) {
		nextForward.splice(0, nextForward.length - limit);
	}
	return {
		range: [target[0], target[1]],
		history: { back: nextBack, forward: nextForward }
	};
}

export function popZoomForward(
	history: ZoomHistoryState,
	currentRange: [number, number],
	limit = DEFAULT_ZOOM_HISTORY_LIMIT
): { range: [number, number] | null; history: ZoomHistoryState } {
	if (history.forward.length === 0) {
		return { range: null, history };
	}
	const target = history.forward[history.forward.length - 1];
	const nextForward = history.forward.slice(0, -1);
	const nextBack = [...history.back, [currentRange[0], currentRange[1]] as [number, number]];
	if (nextBack.length > limit) {
		nextBack.splice(0, nextBack.length - limit);
	}
	return {
		range: [target[0], target[1]],
		history: { back: nextBack, forward: nextForward }
	};
}

export interface DepthColumnDescriptor {
	key: string;
	unit?: string;
}

const INTERVAL_KEY_PAIRS: ReadonlyArray<readonly [string, string]> = [
	['top', 'bottom'],
	['top_depth', 'bottom_depth'],
	['Top', 'Bottom'],
	['TOP', 'BOTTOM'],
	['depth', 'depth_bottom']
];

// `depth_md` precedes `depth` so contact rows (where `depth` is TVDSS and `depth_md` is MD)
// resolve to canonical MD automatically when no custom getter is provided.
const POINT_DEPTH_KEYS = [
	'depth_md',
	'depth',
	'DEPTH',
	'Top',
	'top_depth',
	'top',
	'md',
	'MD'
] as const;

function parseFiniteDepth(
	row: Record<string, any>,
	key: string,
	columns: readonly DepthColumnDescriptor[]
): number | null {
	const raw = row[key];
	if (raw === null || raw === undefined || raw === '') return null;
	const n = Number(raw);
	if (!Number.isFinite(n)) return null;
	const col = columns.find((c) => c.key === key);
	return col?.unit === 'ft' ? depthToMeters(n, 'ft') : n;
}

/**
 * Fallback depth-target inference from a generic grid row & its column specs.
 * Prefers explicit `(top, bottom)` intervals when valid, then MD point columns.
 */
export function inferRowDepthTarget(
	row: Record<string, any> | null | undefined,
	columns: readonly DepthColumnDescriptor[]
): RowDepthTarget | null {
	if (!row || typeof row !== 'object') return null;

	const label =
		typeof row.name === 'string' && row.name.trim()
			? row.name.trim()
			: typeof row.Zone === 'string' && row.Zone.trim()
				? row.Zone.trim()
				: typeof row.sample_name === 'string' && row.sample_name.trim()
					? row.sample_name.trim()
					: typeof row.type === 'string' && row.type.trim()
						? row.type.trim()
						: undefined;

	for (const [topKey, botKey] of INTERVAL_KEY_PAIRS) {
		const top = parseFiniteDepth(row, topKey, columns);
		const bottom = parseFiniteDepth(row, botKey, columns);
		if (top !== null && bottom !== null && bottom > top) {
			return { kind: 'interval', top, bottom, index: 'MD', label };
		}
	}

	for (const key of POINT_DEPTH_KEYS) {
		const depth = parseFiniteDepth(row, key, columns);
		if (depth !== null) {
			return { kind: 'point', depth, index: 'MD', label };
		}
	}

	return null;
}

export function columnsHaveDepthKey(columns: readonly DepthColumnDescriptor[]): boolean {
	const known = new Set<string>([
		...POINT_DEPTH_KEYS,
		...INTERVAL_KEY_PAIRS.flatMap(([a, b]) => [a, b])
	]);
	return columns.some((c) => known.has(c.key));
}
