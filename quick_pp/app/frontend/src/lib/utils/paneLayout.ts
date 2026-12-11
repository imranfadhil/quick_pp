export type LayoutPresetKey = '1:4:2' | '1:3:3' | 'center';
export type PaneLayoutBucket = 'single-well' | 'multi-well' | 'report';

export interface SavedPaneLayout {
	layout: number[];
	expandedLeft?: number;
	expandedRight?: number;
}

export const LEFT_MIN_PX = 260;
export const LEFT_TARGET_MIN_PX = 280;
export const LEFT_TARGET_MAX_PX = 340;
export const LEFT_TARGET_FRACTION = 1 / 7;

export const LEFT_MIN_PCT_FLOOR = 8;
export const LEFT_MIN_PCT_CEIL = 26;
export const LEFT_MAX_PCT = 42;
export const CENTER_MIN_PCT = 25;
export const RIGHT_MIN_PCT = 15;
export const REPORT_CENTER_MIN_PCT = 45;

export const COLLAPSED_EPSILON = 0.5;

const STORAGE_PREFIX = 'quick-pp-pane-layout-v2:';

function clamp(value: number, min: number, max: number): number {
	return Math.min(max, Math.max(min, value));
}

function round1(value: number): number {
	return Math.round(value * 10) / 10;
}

export function getLayoutBucket(
	scope: 'single-well' | 'multi-well',
	isReportMode: boolean
): PaneLayoutBucket {
	return isReportMode ? 'report' : scope;
}

export function getDefaultPresetForBucket(
	bucket: 'single-well' | 'multi-well'
): Exclude<LayoutPresetKey, 'center'> {
	return bucket === 'multi-well' ? '1:3:3' : '1:4:2';
}

/**
 * Dynamic minimum percentage for the left Inspector pane so it stays readable
 * (~260px) on laptop screens while allowing compact percentages on large monitors.
 */
export function computeLeftMinSize(containerWidth: number): number {
	if (!Number.isFinite(containerWidth) || containerWidth <= 0) {
		return 14;
	}
	return clamp(
		LEFT_MIN_PCT_FLOOR,
		round1((LEFT_MIN_PX / containerWidth) * 100),
		LEFT_MIN_PCT_CEIL
	);
}

/**
 * Target percentage for the left Inspector pane: ~1/7 of viewport clamped to
 * [280px, 340px], never falling below `computeLeftMinSize(containerWidth)`.
 */
export function computeLeftTargetPct(containerWidth: number): number {
	const minPct = computeLeftMinSize(containerWidth);
	if (!Number.isFinite(containerWidth) || containerWidth <= 0) {
		return Math.max(minPct, 14.5);
	}
	const targetPx = clamp(
		LEFT_TARGET_MIN_PX,
		containerWidth * LEFT_TARGET_FRACTION,
		LEFT_TARGET_MAX_PX
	);
	return clamp(minPct, round1((targetPx / containerWidth) * 100), 35);
}

/**
 * Compute a 3-pane layout [left%, center%, right%] for a named preset using
 * a pixel-clamped Inspector width and proportional center/right split:
 * - '1:4:2': Inspector clamped to 280–340px, remaining width split 2:1
 * - '1:3:3': Inspector clamped to 280–340px, remaining width split 1:1
 * - 'center': Full center [0, 100, 0]
 */
export function computePresetLayout(
	preset: LayoutPresetKey,
	containerWidth: number
): [number, number, number] {
	if (preset === 'center') {
		return [0, 100, 0];
	}
	const left = computeLeftTargetPct(containerWidth);
	const remaining = 100 - left;
	const centerShare = preset === '1:4:2' ? 4 / 6 : 0.5;
	const center = round1(remaining * centerShare);
	const right = round1(100 - left - center);
	return [left, center, right];
}

export function computeReportDefaultLayout(containerWidth: number): [number, number] {
	const left = computeLeftTargetPct(containerWidth);
	return [left, round1(100 - left)];
}

/**
 * Identify whether a live 3-pane layout matches one of the named presets within
 * `tolerance` percentage points. Returns null for custom user-dragged layouts.
 */
export function detectMatchingPreset(
	layout: number[],
	containerWidth: number,
	tolerance = 1.5
): LayoutPresetKey | null {
	if (layout.length !== 3) return null;
	if (layout[0] <= COLLAPSED_EPSILON && layout[2] <= COLLAPSED_EPSILON) {
		return 'center';
	}
	for (const key of ['1:4:2', '1:3:3'] as const) {
		const target = computePresetLayout(key, containerWidth);
		if (
			Math.abs(layout[0] - target[0]) <= tolerance &&
			Math.abs(layout[1] - target[1]) <= tolerance &&
			Math.abs(layout[2] - target[2]) <= tolerance
		) {
			return key;
		}
	}
	return null;
}

/**
 * Validate and normalize a saved 3-pane layout for the current viewport width.
 * Preserves collapsed (0%) panes while gently bumping uncollapsed panes up to
 * current minimum constraints (e.g., when moving from a 2560px to a 1440px display).
 */
export function normalizeThreePaneLayout(
	layout: number[],
	containerWidth: number
): [number, number, number] | null {
	if (!Array.isArray(layout) || layout.length !== 3) return null;
	if (layout.some((n) => typeof n !== 'number' || !Number.isFinite(n) || n < 0)) {
		return null;
	}
	const rawSum = layout[0] + layout[1] + layout[2];
	if (rawSum < 95 || rawSum > 105) return null;

	const leftMin = computeLeftMinSize(containerWidth);
	let left = layout[0] <= COLLAPSED_EPSILON ? 0 : (layout[0] / rawSum) * 100;
	let center = (layout[1] / rawSum) * 100;
	let right = layout[2] <= COLLAPSED_EPSILON ? 0 : (layout[2] / rawSum) * 100;

	if (left > 0) left = clamp(left, leftMin, LEFT_MAX_PCT);
	if (right > 0) right = clamp(right, RIGHT_MIN_PCT, 100 - left - CENTER_MIN_PCT);
	center = 100 - left - right;

	if (center < CENTER_MIN_PCT) {
		const deficit = CENTER_MIN_PCT - center;
		if (right > RIGHT_MIN_PCT) {
			const takeRight = Math.min(deficit, right - RIGHT_MIN_PCT);
			right -= takeRight;
		}
		const remainingDeficit = CENTER_MIN_PCT - (100 - left - right);
		if (remainingDeficit > 0 && left > leftMin) {
			const takeLeft = Math.min(remainingDeficit, left - leftMin);
			left -= takeLeft;
		}
		center = 100 - left - right;
	}

	const rLeft = left === 0 ? 0 : round1(left);
	const rRight = right === 0 ? 0 : round1(right);
	const rCenter = round1(100 - rLeft - rRight);
	return [rLeft, rCenter, rRight];
}

export function normalizeReportLayout(
	layout: number[],
	containerWidth: number
): [number, number] | null {
	if (!Array.isArray(layout) || layout.length !== 2) return null;
	if (layout.some((n) => typeof n !== 'number' || !Number.isFinite(n) || n < 0)) {
		return null;
	}
	const rawSum = layout[0] + layout[1];
	if (rawSum < 95 || rawSum > 105) return null;

	const leftMin = computeLeftMinSize(containerWidth);
	const left =
		layout[0] <= COLLAPSED_EPSILON
			? 0
			: clamp((layout[0] / rawSum) * 100, leftMin, Math.min(LEFT_MAX_PCT, 100 - REPORT_CENTER_MIN_PCT));
	const rLeft = left === 0 ? 0 : round1(left);
	return [rLeft, round1(100 - rLeft)];
}

/**
 * Build an uncollapsed 3-pane seed layout to apply before calling `collapse()` on
 * collapsed side panes, so PaneForge's `expand()` restores the user's prior widths.
 */
export function buildExpandedSeedLayout(
	saved: SavedPaneLayout | null,
	fallbackPreset: Exclude<LayoutPresetKey, 'center'>,
	containerWidth: number
): [number, number, number] {
	const fallback = computePresetLayout(fallbackPreset, containerWidth);
	const leftMin = computeLeftMinSize(containerWidth);
	const left =
		typeof saved?.expandedLeft === 'number' && Number.isFinite(saved.expandedLeft) && saved.expandedLeft > COLLAPSED_EPSILON
			? clamp(round1(saved.expandedLeft), leftMin, LEFT_MAX_PCT)
			: saved?.layout?.[0] && saved.layout[0] > COLLAPSED_EPSILON
				? clamp(round1(saved.layout[0]), leftMin, LEFT_MAX_PCT)
				: fallback[0];
	const right =
		typeof saved?.expandedRight === 'number' && Number.isFinite(saved.expandedRight) && saved.expandedRight > COLLAPSED_EPSILON
			? clamp(round1(saved.expandedRight), RIGHT_MIN_PCT, 100 - left - CENTER_MIN_PCT)
			: saved?.layout?.[2] && saved.layout[2] > COLLAPSED_EPSILON
				? clamp(round1(saved.layout[2]), RIGHT_MIN_PCT, 100 - left - CENTER_MIN_PCT)
				: fallback[2];
	const center = round1(100 - left - right);
	if (center < CENTER_MIN_PCT) return fallback;
	return [left, center, right];
}

export function getStorageKey(bucket: PaneLayoutBucket): string {
	return `${STORAGE_PREFIX}${bucket}`;
}

export function loadSavedPaneLayout(
	bucket: PaneLayoutBucket,
	storage?: Pick<Storage, 'getItem'> | null
): SavedPaneLayout | null {
	const store = storage ?? (typeof localStorage !== 'undefined' ? localStorage : null);
	if (!store) return null;
	try {
		const raw = store.getItem(getStorageKey(bucket));
		if (!raw) return null;
		const parsed = JSON.parse(raw) as Partial<SavedPaneLayout> | null;
		if (!parsed || !Array.isArray(parsed.layout)) return null;
		return {
			layout: parsed.layout,
			expandedLeft:
				typeof parsed.expandedLeft === 'number' && Number.isFinite(parsed.expandedLeft)
					? parsed.expandedLeft
					: undefined,
			expandedRight:
				typeof parsed.expandedRight === 'number' && Number.isFinite(parsed.expandedRight)
					? parsed.expandedRight
					: undefined
		};
	} catch {
		return null;
	}
}

export function savePaneLayout(
	bucket: PaneLayoutBucket,
	entry: SavedPaneLayout,
	storage?: Pick<Storage, 'setItem'> | null
): void {
	const store = storage ?? (typeof localStorage !== 'undefined' ? localStorage : null);
	if (!store) return;
	try {
		store.setItem(getStorageKey(bucket), JSON.stringify(entry));
	} catch {
		// Ignore quota / privacy-mode storage errors
	}
}
