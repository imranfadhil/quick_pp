import { depthFromMeters, type DepthUnit } from '$lib/utils/depthUnits';

export interface DepthIntervalOverride {
	id: string;
	top: number;
	bottom: number;
	enabled?: boolean;
	comment?: string;
}

export interface OverrideDiagnostics {
	overlappingIds: Set<string>;
	outOfRangeIds: Set<string>;
	overlapCount: number;
	outOfRangeCount: number;
}

export function normalizeOverrideInterval(
	top: number,
	bottom: number
): { top: number; bottom: number } {
	if (Number.isFinite(top) && Number.isFinite(bottom) && top > bottom) {
		return { top: bottom, bottom: top };
	}
	return { top, bottom };
}

/**
 * Canonical depth ordering (Option A):
 *  1. Top depth (`min(top, bottom)`) ascending (shallow -> deep)
 *  2. Bottom depth (`max(top, bottom)`) descending (broader interval first, narrower sub-interval second)
 *
 * Because the backend applies overrides sequentially (later entries win on overlaps),
 * putting broader intervals before nested narrower exceptions makes evaluation order deterministic.
 */
export function sortOverridesByDepth<T extends { top: number; bottom: number }>(
	overrides: readonly T[]
): T[] {
	return [...overrides].sort((a, b) => {
		const aFinite = Number.isFinite(a.top) && Number.isFinite(a.bottom);
		const bFinite = Number.isFinite(b.top) && Number.isFinite(b.bottom);
		if (!aFinite && !bFinite) return 0;
		if (!aFinite) return 1;
		if (!bFinite) return -1;

		const aTop = Math.min(a.top, a.bottom);
		const bTop = Math.min(b.top, b.bottom);
		if (aTop !== bTop) return aTop - bTop;

		const aBot = Math.max(a.top, a.bottom);
		const bBot = Math.max(b.top, b.bottom);
		return bBot - aBot;
	});
}

export function normalizeAndSortOverrides<T extends { top: number; bottom: number }>(
	overrides: readonly T[] | null | undefined
): T[] {
	if (!Array.isArray(overrides) || overrides.length === 0) return [];
	const normalized = overrides.map((ov) => {
		if (Number.isFinite(ov.top) && Number.isFinite(ov.bottom) && ov.top > ov.bottom) {
			return { ...ov, top: ov.bottom, bottom: ov.top };
		}
		return ov;
	});
	return sortOverridesByDepth(normalized);
}

/**
 * Returns the winning active override at `depth` using backend last-wins semantics.
 * Returns `null` when overrides are bypassed or no enabled interval covers `depth`.
 */
export function findActiveOverrideAtDepth<
	T extends { top: number; bottom: number; enabled?: boolean }
>(
	overrides: readonly T[] | null | undefined,
	depth: number | null | undefined,
	bypassed = false
): T | null {
	if (bypassed || depth == null || !Number.isFinite(depth) || !overrides?.length) {
		return null;
	}
	for (let i = overrides.length - 1; i >= 0; i--) {
		const ov = overrides[i];
		if (ov.enabled === false) continue;
		if (!Number.isFinite(ov.top) || !Number.isFinite(ov.bottom)) continue;
		const t = Math.min(ov.top, ov.bottom);
		const b = Math.max(ov.top, ov.bottom);
		if (depth >= t && depth <= b) {
			return ov;
		}
	}
	return null;
}

/**
 * Computes overlap and out-of-range warnings for enabled overrides.
 * Adjacent intervals that only touch at a shared boundary (e.g. 2000-2500 and 2500-3000)
 * are NOT flagged as overlaps so contiguous zone overrides stay clean.
 */
export function analyzeOverrides<T extends DepthIntervalOverride>(
	overrides: readonly T[] | null | undefined,
	depthRange?: { min: number; max: number } | null
): OverrideDiagnostics {
	const overlappingIds = new Set<string>();
	const outOfRangeIds = new Set<string>();
	if (!overrides || overrides.length === 0) {
		return { overlappingIds, outOfRangeIds, overlapCount: 0, outOfRangeCount: 0 };
	}

	const hasWellRange =
		depthRange != null &&
		Number.isFinite(depthRange.min) &&
		Number.isFinite(depthRange.max) &&
		depthRange.max > depthRange.min;

	const active: Array<{ id: string; t: number; b: number }> = [];
	for (const ov of overrides) {
		if (ov.enabled === false) continue;
		if (!Number.isFinite(ov.top) || !Number.isFinite(ov.bottom)) continue;
		const t = Math.min(ov.top, ov.bottom);
		const b = Math.max(ov.top, ov.bottom);
		active.push({ id: ov.id, t, b });
		if (hasWellRange && (b < depthRange!.min || t > depthRange!.max)) {
			outOfRangeIds.add(ov.id);
		}
	}

	for (let i = 0; i < active.length; i++) {
		const a = active[i];
		for (let j = i + 1; j < active.length; j++) {
			const b = active[j];
			const strictOverlap = Math.max(a.t, b.t) < Math.min(a.b, b.b);
			const identicalPoint = a.t === a.b && b.t === b.b && a.t === b.t;
			if (strictOverlap || identicalPoint) {
				overlappingIds.add(a.id);
				overlappingIds.add(b.id);
			}
		}
	}

	return {
		overlappingIds,
		outOfRangeIds,
		overlapCount: overlappingIds.size,
		outOfRangeCount: outOfRangeIds.size
	};
}

/**
 * Finds the formation/zone name containing the midpoint of `[top, bottom]`.
 */
export function findZoneForInterval(
	top: number,
	bottom: number,
	tops: readonly { name?: string | null; depth: number }[] | null | undefined
): string | null {
	if (!tops || tops.length === 0 || !Number.isFinite(top) || !Number.isFinite(bottom)) {
		return null;
	}
	const mid = (top + bottom) / 2;
	let matchedName: string | null = null;
	let matchedDepth = -Infinity;
	for (const t of tops) {
		if (!t?.name || !Number.isFinite(t.depth)) continue;
		if (t.depth <= mid && t.depth >= matchedDepth) {
			matchedDepth = t.depth;
			matchedName = t.name.trim();
		}
	}
	return matchedName || null;
}

export function formatIntervalThickness(
	topMeters: number,
	bottomMeters: number,
	unit: DepthUnit
): string {
	if (!Number.isFinite(topMeters) || !Number.isFinite(bottomMeters)) return '—';
	const deltaDisp = depthFromMeters(Math.abs(bottomMeters - topMeters), unit);
	const formatted = deltaDisp >= 100 ? deltaDisp.toFixed(0) : deltaDisp.toFixed(1);
	return `Δ ${formatted} ${unit}`;
}
