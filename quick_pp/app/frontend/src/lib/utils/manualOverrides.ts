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

export type ManualOverrideOperation =
	| 'constant'
	| 'multiplier'
	| 'offset'
	| 'splice'
	| 'flag_override';

export interface ManualOverrideAuditPayload {
	curve_name: string;
	md_top: number;
	md_bottom: number;
	operation: ManualOverrideOperation;
	value: number | null;
	reason_comment: string;
	prior_curve_hash: string;
	post_curve_hash?: string | null;
	user_id?: number | null;
}

/**
 * Deterministic SHA-256 hex digest over a nullable numeric curve array matching
 * backend `provenance.hash_curve_array` canonical encoding (`toFixed(8)` or `"null"`).
 */
export async function computeCurveHashHex(
	values: ReadonlyArray<number | null | undefined>
): Promise<string> {
	const parts: string[] = new Array(values.length);
	for (let i = 0; i < values.length; i++) {
		const v = values[i];
		if (typeof v === 'number' && Number.isFinite(v)) {
			parts[i] = `${v.toFixed(8)},`;
		} else {
			parts[i] = 'null,';
		}
	}
	const encoded = new TextEncoder().encode(parts.join(''));
	if (typeof globalThis.crypto !== 'undefined' && globalThis.crypto.subtle) {
		const digest = await globalThis.crypto.subtle.digest('SHA-256', encoded);
		return Array.from(new Uint8Array(digest))
			.map((b) => b.toString(16).padStart(2, '0'))
			.join('');
	}
	// Deterministic fallback FNV-1a 64-bit hex for restricted non-WebCrypto environments
	let h1 = 0x811c9dc5;
	let h2 = 0x811c9dc5;
	for (let i = 0; i < encoded.length; i++) {
		h1 = Math.imul(h1 ^ encoded[i], 0x01000193) >>> 0;
		h2 = Math.imul(h2 ^ encoded[encoded.length - 1 - i], 0x01000193) >>> 0;
	}
	return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

/**
 * Construct and validate an auditable manual depth-interval override record
 * before persisting via `POST /quick_pp/provenance/.../manual_override`.
 */
export async function buildManualOverrideAuditPayload(opts: {
	curveName: string;
	mdTop: number;
	mdBottom: number;
	operation: ManualOverrideOperation;
	value?: number | null;
	reasonComment: string;
	priorCurve: ReadonlyArray<number | null | undefined>;
	postCurve?: ReadonlyArray<number | null | undefined> | null;
	userId?: number | null;
}): Promise<ManualOverrideAuditPayload> {
	const curveName = String(opts.curveName || '').trim().toUpperCase();
	if (!curveName) {
		throw new Error('Manual override audit requires a valid curveName.');
	}
	if (!Number.isFinite(opts.mdTop) || !Number.isFinite(opts.mdBottom)) {
		throw new Error('Manual override audit requires finite mdTop and mdBottom depths.');
	}
	const reason = String(opts.reasonComment || '').trim();
	if (reason.length < 3) {
		throw new Error(
			'Manual interval overrides require an analyst rationale comment (at least 3 characters).'
		);
	}
	const { top, bottom } = normalizeOverrideInterval(opts.mdTop, opts.mdBottom);
	const priorHash = await computeCurveHashHex(opts.priorCurve);
	const postHash = opts.postCurve ? await computeCurveHashHex(opts.postCurve) : null;
	return {
		curve_name: curveName,
		md_top: top,
		md_bottom: bottom,
		operation: opts.operation,
		value:
			opts.value !== undefined && opts.value !== null && Number.isFinite(opts.value)
				? opts.value
				: null,
		reason_comment: reason,
		prior_curve_hash: priorHash,
		post_curve_hash: postHash,
		user_id: opts.userId ?? null
	};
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

export interface BrushedDepthInterval {
	top: number;
	bottom: number;
	count: number;
}

/**
 * Splits a (potentially discontinuous) set of brushed sample indices into separate
 * contiguous depth intervals so crossplot lassos spanning multiple thin beds (e.g.,
 * several calcite doggers) create surgical per-bed overrides instead of one giant
 * `[min, max]` interval that would overwrite good reservoir in between.
 *
 * Samples separated by at most `maxGapSamples` unbrushed indices are bridged into
 * the same interval.
 */
export function splitBrushedIndicesToIntervals(
	brushedIndices: readonly number[],
	depths: readonly (number | null | undefined)[],
	maxGapSamples = 2
): BrushedDepthInterval[] {
	if (!brushedIndices.length || !depths.length) return [];

	const validUnique = Array.from(
		new Set(
			brushedIndices.filter(
				(idx) =>
					Number.isInteger(idx) &&
					idx >= 0 &&
					idx < depths.length &&
					typeof depths[idx] === 'number' &&
					Number.isFinite(depths[idx] as number)
			)
		)
	).sort((a, b) => a - b);

	if (validUnique.length === 0) return [];

	const gapLimit = Math.max(0, Math.floor(maxGapSamples));
	const runs: number[][] = [];
	let currentRun: number[] = [validUnique[0]];

	for (let i = 1; i < validUnique.length; i++) {
		const idx = validUnique[i];
		const prev = validUnique[i - 1];
		if (idx - prev <= gapLimit + 1) {
			currentRun.push(idx);
		} else {
			runs.push(currentRun);
			currentRun = [idx];
		}
	}
	runs.push(currentRun);

	const intervals: BrushedDepthInterval[] = [];
	for (const run of runs) {
		let minD = Infinity;
		let maxD = -Infinity;
		for (const idx of run) {
			const d = depths[idx] as number;
			if (d < minD) minD = d;
			if (d > maxD) maxD = d;
		}
		if (Number.isFinite(minD) && Number.isFinite(maxD)) {
			intervals.push({
				top: Number(minD.toFixed(3)),
				bottom: Number(maxD.toFixed(3)),
				count: run.length
			});
		}
	}
	return intervals.sort((a, b) => a.top - b.top || b.bottom - a.bottom);
}
