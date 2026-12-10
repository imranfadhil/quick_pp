/**
 * Helpers for grouping selective perforation rows that share the same DST/test name
 * into a single commingled test in Ancillary > Perfs and Permeability > DST kh Comparison.
 */

export const PERF_DST_TEXT_KEYS = [
	'test_type',
	'test_date',
	'test_quality',
	'fluid_type'
] as const;

export const PERF_DST_NUM_KEYS = [
	'q_oil',
	'q_gas',
	'q_water',
	'pwf',
	'p_avg',
	'viscosity',
	'fvf',
	'rw',
	're',
	'skin',
	'kh_reported',
	'k_reported',
	'h_reported'
] as const;

export const PERF_DST_ALL_KEYS: readonly string[] = [
	...PERF_DST_TEXT_KEYS,
	...PERF_DST_NUM_KEYS
];

const PERF_DST_KEY_SET = new Set<string>(PERF_DST_ALL_KEYS);
const PERF_DST_NUM_KEY_SET = new Set<string>(PERF_DST_NUM_KEYS);

export interface PerfGroupInfo {
	name: string;
	rowIndices: number[];
	firstIndex: number;
	intervalCount: number;
	perforatedThicknessM: number;
	envelopeTopM: number;
	envelopeBottomM: number;
	resolvedFields: Record<string, string | number | null>;
	conflictFields: Set<string>;
}

export interface PerfGroupsAnalysis {
	/** Map from trimmed group name -> group info (includes singletons and multi-row groups). */
	byName: Map<string, PerfGroupInfo>;
	/** Map from row index -> group info (only for rows with a non-empty name). */
	byRowIndex: Map<number, PerfGroupInfo>;
	/** Groups with 2+ selective perforation intervals sharing the same name. */
	commingledGroups: PerfGroupInfo[];
	/** Commingled groups that have at least one conflicting DST field across rows. */
	conflictingGroups: PerfGroupInfo[];
}

export function isPerfDstField(key: string): boolean {
	return PERF_DST_KEY_SET.has(key);
}

function cleanText(val: unknown): string | null {
	if (val === null || val === undefined) return null;
	const s = String(val).trim();
	return s ? s : null;
}

function cleanNum(val: unknown): number | null {
	if (val === null || val === undefined || val === '') return null;
	const n = Number(val);
	return Number.isFinite(n) ? n : null;
}

function mergedThicknessMeters(intervals: Array<[number, number]>): number {
	if (!intervals.length) return 0;
	const sorted = intervals
		.map(([t, b]) => (b < t ? ([b, t] as [number, number]) : ([t, b] as [number, number])))
		.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
	const merged: Array<[number, number]> = [sorted[0]];
	for (let i = 1; i < sorted.length; i++) {
		const [t, b] = sorted[i];
		const last = merged[merged.length - 1];
		if (t <= last[1]) {
			last[1] = Math.max(last[1], b);
		} else {
			merged.push([t, b]);
		}
	}
	return merged.reduce((sum, [t, b]) => sum + Math.max(0, b - t), 0);
}

function numsClose(a: number, b: number): boolean {
	return Math.abs(a - b) <= 1e-6 + 1e-4 * Math.max(Math.abs(a), Math.abs(b));
}

/**
 * Analyze perforation rows to identify commingled DST groups (shared non-empty Name),
 * their merged perforated thickness, inherited test-level fields, and any conflicting inputs.
 */
export function analyzePerfGroups(rows: Record<string, any>[]): PerfGroupsAnalysis {
	const buckets = new Map<string, number[]>();
	for (let i = 0; i < rows.length; i++) {
		const name = cleanText(rows[i]?.name);
		if (!name) continue;
		const list = buckets.get(name);
		if (list) list.push(i);
		else buckets.set(name, [i]);
	}

	const byName = new Map<string, PerfGroupInfo>();
	const byRowIndex = new Map<number, PerfGroupInfo>();
	const commingledGroups: PerfGroupInfo[] = [];
	const conflictingGroups: PerfGroupInfo[] = [];

	for (const [name, rowIndices] of buckets.entries()) {
		const intervals: Array<[number, number]> = [];
		for (const idx of rowIndices) {
			const t = cleanNum(rows[idx]?.top);
			const b = cleanNum(rows[idx]?.bottom);
			if (t !== null && b !== null) {
				intervals.push([Math.min(t, b), Math.max(t, b)]);
			}
		}
		const envTop = intervals.length ? Math.min(...intervals.map(([t]) => t)) : 0;
		const envBot = intervals.length ? Math.max(...intervals.map(([, b]) => b)) : 0;
		const perfThick = mergedThicknessMeters(intervals);

		const resolvedFields: Record<string, string | number | null> = {};
		const conflictFields = new Set<string>();

		for (const k of PERF_DST_TEXT_KEYS) {
			const vals: string[] = [];
			for (const idx of rowIndices) {
				const v = cleanText(rows[idx]?.[k]);
				if (v !== null) vals.push(v);
			}
			if (!vals.length) {
				resolvedFields[k] = null;
			} else {
				const firstUpper = vals[0].toUpperCase();
				if (vals.some((v) => v.toUpperCase() !== firstUpper)) {
					conflictFields.add(k);
				}
				resolvedFields[k] = vals[0];
			}
		}

		for (const k of PERF_DST_NUM_KEYS) {
			const vals: number[] = [];
			for (const idx of rowIndices) {
				const v = cleanNum(rows[idx]?.[k]);
				if (v !== null) vals.push(v);
			}
			if (!vals.length) {
				resolvedFields[k] = null;
			} else {
				const first = vals[0];
				if (vals.some((v) => !numsClose(v, first))) {
					conflictFields.add(k);
				}
				resolvedFields[k] = first;
			}
		}

		const info: PerfGroupInfo = {
			name,
			rowIndices,
			firstIndex: rowIndices[0],
			intervalCount: rowIndices.length,
			perforatedThicknessM: perfThick,
			envelopeTopM: envTop,
			envelopeBottomM: envBot,
			resolvedFields,
			conflictFields
		};
		byName.set(name, info);
		for (const idx of rowIndices) byRowIndex.set(idx, info);
		if (rowIndices.length > 1) {
			commingledGroups.push(info);
			if (conflictFields.size > 0) conflictingGroups.push(info);
		}
	}

	return { byName, byRowIndex, commingledGroups, conflictingGroups };
}

/**
 * When a DST test-level column is edited on any row of a commingled group,
 * store the canonical value on the first row of the group and clear duplicates
 * on sibling rows so the group stays conflict-free.
 */
export function syncPerfGroupCellEdit<T extends Record<string, any>>(
	rows: T[],
	rowIndex: number,
	key: string,
	newValue: unknown
): T[] {
	if (!PERF_DST_KEY_SET.has(key) || rowIndex < 0 || rowIndex >= rows.length) {
		return rows;
	}
	const name = cleanText(rows[rowIndex]?.name);
	if (!name) return rows;

	const groupIndices: number[] = [];
	for (let i = 0; i < rows.length; i++) {
		if (cleanText(rows[i]?.name) === name) groupIndices.push(i);
	}
	if (groupIndices.length <= 1) return rows;

	const normalized = PERF_DST_NUM_KEY_SET.has(key) ? cleanNum(newValue) : cleanText(newValue);
	const primaryIdx = groupIndices[0];
	const siblingSet = new Set(groupIndices.slice(1));

	return rows.map((row, idx) => {
		if (idx === primaryIdx) {
			return { ...row, [key]: normalized };
		}
		if (siblingSet.has(idx)) {
			return { ...row, [key]: null };
		}
		return row;
	});
}

/**
 * Normalize all commingled groups so each test-level DST field is stored once
 * on the first row of its group (clearing redundant or conflicting copies on sibling rows).
 */
export function normalizePerfGroupDstFields<T extends Record<string, any>>(rows: T[]): T[] {
	const analysis = analyzePerfGroups(rows);
	if (analysis.commingledGroups.length === 0) return rows;

	const out = rows.map((r) => ({ ...r }));
	for (const grp of analysis.commingledGroups) {
		const primary = out[grp.firstIndex];
		for (const k of PERF_DST_ALL_KEYS) {
			(primary as Record<string, any>)[k] = grp.resolvedFields[k] ?? null;
		}
		for (let i = 1; i < grp.rowIndices.length; i++) {
			const sibling = out[grp.rowIndices[i]];
			for (const k of PERF_DST_ALL_KEYS) {
				(sibling as Record<string, any>)[k] = null;
			}
		}
	}
	return out;
}

/**
 * Delete selected perforation rows while carrying over any commingled group's
 * test-level DST fields to the first surviving row of that group.
 */
export function deletePerfRowsPreservingGroupDst<T extends Record<string, any>>(
	rows: T[],
	removeIndices: number[]
): T[] {
	if (!removeIndices.length) return rows;
	const removeSet = new Set(removeIndices);
	const analysis = analyzePerfGroups(rows);

	const survivingCarryover = new Map<number, Record<string, string | number | null>>();
	for (const grp of analysis.commingledGroups) {
		const removedAny = grp.rowIndices.some((i) => removeSet.has(i));
		if (!removedAny) continue;
		const surviving = grp.rowIndices.filter((i) => !removeSet.has(i));
		if (!surviving.length) continue;

		const targetIdx = surviving[0];
		const patch: Record<string, string | number | null> = {};
		let hasPatch = false;
		for (const k of PERF_DST_ALL_KEYS) {
			const resolved = grp.resolvedFields[k];
			if (resolved === null || resolved === undefined) continue;
			const anySurvivingHasVal = surviving.some((idx) => {
				const v = PERF_DST_NUM_KEY_SET.has(k)
					? cleanNum(rows[idx]?.[k])
					: cleanText(rows[idx]?.[k]);
				return v !== null;
			});
			if (!anySurvivingHasVal) {
				patch[k] = resolved;
				hasPatch = true;
			}
		}
		if (hasPatch) survivingCarryover.set(targetIdx, patch);
	}

	const next: T[] = [];
	for (let i = 0; i < rows.length; i++) {
		if (removeSet.has(i)) continue;
		const patch = survivingCarryover.get(i);
		next.push(patch ? { ...rows[i], ...patch } : rows[i]);
	}
	return next;
}
