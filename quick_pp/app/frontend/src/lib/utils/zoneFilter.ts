/**
 * Stratigraphic zone ordering, range selection, and compact summary formatting
 * for global and multi-well zone filters.
 */

export interface ZoneTopInput {
	name: string;
	depth: number | null | undefined;
	fault_block?: string | null;
	pressure_system?: string | null;
}

export interface ZoneWellInput {
	name?: string;
	formation_tops?: ReadonlyArray<ZoneTopInput> | null;
	zones?: ReadonlyArray<string> | null;
}

export interface OrderedZoneItem {
	/** Stable unique identifier for selection/keying (zone name normally, or `${name}@${depth.toFixed(2)}` for fault-repeated picks in single-well mode). */
	key?: string;
	name: string;
	/** Representative top depth in meters (active well top in single-well or cross-well median in multi-well). */
	depth: number | null;
	/** Where `depth` came from: active well top or cross-well median. */
	depthSource: 'well' | 'median' | null;
	/** Whether this zone exists in the active well's tops list. */
	inActiveWell: boolean;
	/** Number of project wells containing this zone. */
	wellCount: number;
	/** Distinct fault blocks / compartments tagged on tops for this zone (or this occurrence). */
	faultBlocks?: string[];
	/** Distinct pressure systems tagged on tops for this zone (or this occurrence). */
	pressureSystems?: string[];
	/** 1-based depth occurrence index when a zone repeats in the same well (fault-repeated picks). */
	occurrence?: number;
	/** Total depth occurrences for this zone name in the active well (>1 for fault-repeated picks). */
	occurrenceCount?: number;
	/** True in multi-well mode when at least one well contains multiple depth picks for this zone. */
	hasRepeats?: boolean;
}

export interface BuildOrderedZonesOptions {
	scope: 'single-well' | 'multi-well';
	wellTops?: ReadonlyArray<ZoneTopInput> | null;
	projectWells?: ReadonlyArray<ZoneWellInput> | null;
	allZones?: ReadonlyArray<string> | null;
	/** When false in single-well mode, only zones present in `wellTops` are included. Defaults to true. */
	includeProjectZones?: boolean;
	/**
	 * When true in single-well mode, preserve each distinct `(name, depth)` top occurrence
	 * in borehole depth order instead of collapsing fault-repeated picks to their shallowest depth.
	 * Defaults to `scope === 'single-well' && !includeProjectZones`.
	 */
	preserveRepeatedTops?: boolean;
}

/** Build a stable occurrence key for a top pick at a specific depth (in meters). */
export function zoneOccurrenceKey(name: string, depth: number | null | undefined): string {
	const clean = (name ?? '').trim();
	if (typeof depth === 'number' && Number.isFinite(depth)) {
		return `${clean}@${depth.toFixed(2)}`;
	}
	return clean;
}

/** Return the selection key for an `OrderedZoneItem`. */
export function getZoneItemKey(item: Pick<OrderedZoneItem, 'key' | 'name'>): string {
	return item.key ?? item.name;
}

/** Return a human-readable label for an `OrderedZoneItem` (adds `(#n)` when fault-repeated). */
export function getZoneItemDisplayLabel(
	item: Pick<OrderedZoneItem, 'name' | 'occurrence' | 'occurrenceCount'>
): string {
	if ((item.occurrenceCount ?? 1) > 1 && item.occurrence != null) {
		return `${item.name} (#${item.occurrence})`;
	}
	return item.name;
}

/**
 * Resolve every top in a well into depth-sorted occurrences and assign each top its canonical
 * picker key (plain `name` for unique tops, `${name}@${depth.toFixed(2)}` for fault-repeated tops).
 * Shared between `buildOrderedZones` and `wellData` depth filtering so keys always match exactly.
 */
export function resolveTopKeysForWell<T extends ZoneTopInput>(
	tops: ReadonlyArray<T> | null | undefined
): {
	sortedTops: T[];
	topKeys: string[];
	repeatedNames: Set<string>;
} {
	const valid = (tops ?? []).filter(
		(t): t is T => Boolean(t?.name && t.name.trim()) && typeof t.depth === 'number' && Number.isFinite(t.depth)
	);
	const sortedTops = [...valid].sort((a, b) => (a.depth as number) - (b.depth as number));

	// Count distinct depth buckets (0.1 m tolerance matching LogTrackCanvas deduplication) per zone name
	const bucketsByName = new Map<string, Set<string>>();
	for (const t of sortedTops) {
		const name = t.name.trim();
		const bucket = (t.depth as number).toFixed(1);
		let s = bucketsByName.get(name);
		if (!s) {
			s = new Set<string>();
			bucketsByName.set(name, s);
		}
		s.add(bucket);
	}

	const repeatedNames = new Set<string>();
	for (const [name, buckets] of bucketsByName.entries()) {
		if (buckets.size > 1) repeatedNames.add(name);
	}

	// Track canonical representative depth per (name, 0.1m bucket) so near-identical duplicates share one key
	const canonicalDepthByBucket = new Map<string, number>();
	const topKeys = sortedTops.map((t) => {
		const name = t.name.trim();
		if (!repeatedNames.has(name)) return name;
		const bKey = `${name.toLowerCase()}@${(t.depth as number).toFixed(1)}`;
		let canonDepth = canonicalDepthByBucket.get(bKey);
		if (canonDepth === undefined) {
			canonDepth = t.depth as number;
			canonicalDepthByBucket.set(bKey, canonDepth);
		}
		return zoneOccurrenceKey(name, canonDepth);
	});

	return { sortedTops, topKeys, repeatedNames };
}

/**
 * Map active zone selection state (`selectedKeys` if present, otherwise `selectedNames`)
 * onto the valid keys of `orderedZones`.
 */
export function resolveSelectedZoneKeys(
	orderedZones: ReadonlyArray<OrderedZoneItem>,
	selectedNames: ReadonlyArray<string>,
	selectedKeys?: ReadonlyArray<string> | null
): string[] {
	if (orderedZones.length === 0) return [];
	if (selectedKeys && selectedKeys.length > 0) {
		const validKeySet = new Set(orderedZones.map(getZoneItemKey));
		const kept = selectedKeys.filter((k) => validKeySet.has(k));
		if (kept.length > 0) return kept;
	}
	if (selectedNames.length === 0) return [];
	const nameSet = new Set(selectedNames);
	return orderedZones.filter((z) => nameSet.has(z.name)).map(getZoneItemKey);
}

/**
 * Extract deduplicated plain zone names (in stratigraphic order) from selected occurrence keys.
 */
export function extractZoneNamesFromKeys(
	orderedZones: ReadonlyArray<OrderedZoneItem>,
	selectedKeys: ReadonlyArray<string>
): string[] {
	if (selectedKeys.length === 0) return [];
	const keyToName = new Map<string, string>();
	for (const z of orderedZones) {
		keyToName.set(getZoneItemKey(z), z.name);
	}
	const seen = new Set<string>();
	const names: string[] = [];
	for (const k of selectedKeys) {
		const name = keyToName.get(k) ?? k;
		if (!seen.has(name)) {
			seen.add(name);
			names.push(name);
		}
	}
	return names;
}

export interface ContiguousZoneSpan {
	start: string;
	end: string;
	startIdx: number;
	endIdx: number;
	count: number;
}

export interface ZoneGapInfo {
	missingCount: number;
	firstZone: string | null;
	lastZone: string | null;
	missingZones: string[];
}

function compareNatural(a: string, b: string): number {
	return a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' });
}

function median(values: number[]): number | null {
	if (values.length === 0) return null;
	const sorted = [...values].sort((a, b) => a - b);
	const mid = Math.floor(sorted.length / 2);
	return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function normalizeOrderedSelection(
	orderedNames: ReadonlyArray<string>,
	selectedSet: ReadonlySet<string>,
	previousSelected: ReadonlyArray<string>
): string[] {
	const orderedSet = new Set(orderedNames);
	const result: string[] = [];
	for (const name of orderedNames) {
		if (selectedSet.has(name)) result.push(name);
	}
	// Preserve any previously selected zones not currently in `orderedNames`
	for (const name of previousSelected) {
		if (!orderedSet.has(name) && selectedSet.has(name)) {
			result.push(name);
		}
	}
	return result;
}

/**
 * Order depth-bearing zones by cross-well stratigraphic consensus (pairwise majority precedence
 * within wells), breaking ties (and any cycles from conflicting fault blocks) by representative
 * depth ascending then natural name order.
 *
 * A well only votes `u -> v` when every occurrence of `u` in that well is strictly shallower than
 * every occurrence of `v` in that well; fault-repeated wells where `u` and `v` interleave abstain
 * on that pair so they never corrupt clean stratigraphic order from other wells.
 */
function sortItemsByStratigraphicConsensus(
	depthItems: OrderedZoneItem[],
	wellDepthBounds: ReadonlyArray<Map<string, { min: number; max: number }>>
): OrderedZoneItem[] {
	const n = depthItems.length;
	if (n <= 1 || wellDepthBounds.length === 0) {
		return [...depthItems].sort((a, b) => {
			if (a.depth! !== b.depth!) return a.depth! - b.depth!;
			return compareNatural(a.name, b.name);
		});
	}

	const idxByName = new Map<string, number>();
	for (let i = 0; i < n; i++) {
		idxByName.set(depthItems[i].name, i);
	}

	// Pairwise vote counts: votes[u * n + v] = number of wells where u is strictly shallower than v
	const votes = new Int32Array(n * n);
	for (const bounds of wellDepthBounds) {
		const entries: Array<{ idx: number; min: number; max: number }> = [];
		for (const [name, b] of bounds.entries()) {
			const idx = idxByName.get(name);
			if (idx !== undefined) entries.push({ idx, min: b.min, max: b.max });
		}
		if (entries.length < 2) continue;
		entries.sort((a, b) => a.min - b.min);
		for (let i = 0; i < entries.length; i++) {
			const ei = entries[i];
			for (let j = i + 1; j < entries.length; j++) {
				const ej = entries[j];
				if (ei.max < ej.min) {
					votes[ei.idx * n + ej.idx] += 1;
				} else if (ej.max < ei.min) {
					votes[ej.idx * n + ei.idx] += 1;
				}
			}
		}
	}

	// Build consensus DAG/graph edges u -> v where votes(u -> v) > votes(v -> u)
	const outEdges: Array<Array<{ to: number; weight: number }>> = Array.from({ length: n }, () => []);
	const inDegree = new Int32Array(n);
	const inWeight = new Int32Array(n);

	for (let u = 0; u < n; u++) {
		for (let v = u + 1; v < n; v++) {
			const wuv = votes[u * n + v];
			const wvu = votes[v * n + u];
			if (wuv > wvu) {
				const margin = wuv - wvu;
				outEdges[u].push({ to: v, weight: margin });
				inDegree[v] += 1;
				inWeight[v] += margin;
			} else if (wvu > wuv) {
				const margin = wvu - wuv;
				outEdges[v].push({ to: u, weight: margin });
				inDegree[u] += 1;
				inWeight[u] += margin;
			}
		}
	}

	const compareByDepthThenName = (aIdx: number, bIdx: number): number => {
		const a = depthItems[aIdx];
		const b = depthItems[bIdx];
		if (a.depth! !== b.depth!) return a.depth! - b.depth!;
		return compareNatural(a.name, b.name);
	};

	const emitted = new Uint8Array(n);
	const result: OrderedZoneItem[] = [];

	for (let step = 0; step < n; step++) {
		// Prefer available nodes with inDegree === 0, choosing shallowest representative depth first
		let best = -1;
		for (let i = 0; i < n; i++) {
			if (emitted[i] || inDegree[i] !== 0) continue;
			if (best === -1 || compareByDepthThenName(i, best) < 0) {
				best = i;
			}
		}

		// Cycle fallback (e.g. conflicting fault blocks across wells): pick node with weakest incoming precedence
		if (best === -1) {
			for (let i = 0; i < n; i++) {
				if (emitted[i]) continue;
				if (best === -1) {
					best = i;
					continue;
				}
				if (inWeight[i] !== inWeight[best]) {
					if (inWeight[i] < inWeight[best]) best = i;
				} else if (inDegree[i] !== inDegree[best]) {
					if (inDegree[i] < inDegree[best]) best = i;
				} else if (compareByDepthThenName(i, best) < 0) {
					best = i;
				}
			}
		}

		emitted[best] = 1;
		result.push(depthItems[best]);
		for (const edge of outEdges[best]) {
			if (!emitted[edge.to]) {
				inDegree[edge.to] -= 1;
				inWeight[edge.to] -= edge.weight;
			}
		}
	}

	return result;
}

/**
 * Build a stratigraphically ordered list of zones (shallow -> deep).
 * - In `single-well` scope with `preserveRepeatedTops` (default when `includeProjectZones` is false),
 *   every distinct `(name, depth)` pick is preserved in exact borehole depth order so fault-repeated
 *   sections are never collapsed to their shallowest pick or skipped during range selection.
 * - In `multi-well` scope, cross-well stratigraphic consensus ordering (pairwise majority precedence
 *   within wells) takes precedence over raw median depth, preventing structural depth offsets and
 *   partial well coverage from inverting stratigraphic order.
 * - Zones without depth metadata are placed after depth-ordered zones in natural-numeric order.
 */
export function buildOrderedZones(options: BuildOrderedZonesOptions): OrderedZoneItem[] {
	const {
		scope,
		wellTops = [],
		projectWells = [],
		allZones = [],
		includeProjectZones = true,
		preserveRepeatedTops = scope === 'single-well' && !includeProjectZones
	} = options;

	// Single-well per-occurrence mode: preserve every distinct (name, depth) pick in true borehole order
	if (scope === 'single-well' && preserveRepeatedTops) {
		const { sortedTops, topKeys, repeatedNames } = resolveTopKeysForWell(wellTops);
		const wellPresence = new Map<string, number>();
		for (const well of projectWells ?? []) {
			const seen = new Set<string>();
			for (const t of well?.formation_tops ?? []) {
				const n = t?.name?.trim();
				if (n) seen.add(n);
			}
			for (const z of well?.zones ?? []) {
				const n = z?.trim();
				if (n) seen.add(n);
			}
			for (const n of seen) wellPresence.set(n, (wellPresence.get(n) ?? 0) + 1);
		}

		// Merge co-depth duplicates that map to the same canonical key while preserving depth order
		const byKey = new Map<
			string,
			{
				key: string;
				name: string;
				depth: number;
				blocks: Set<string>;
				systems: Set<string>;
			}
		>();
		const orderedEntries: Array<{
			key: string;
			name: string;
			depth: number;
			blocks: Set<string>;
			systems: Set<string>;
		}> = [];

		for (let i = 0; i < sortedTops.length; i++) {
			const top = sortedTops[i];
			const name = top.name.trim();
			const key = topKeys[i];
			const fb = typeof top.fault_block === 'string' ? top.fault_block.trim() : '';
			const ps = typeof top.pressure_system === 'string' ? top.pressure_system.trim() : '';

			let entry = byKey.get(key);
			if (!entry) {
				entry = {
					key,
					name,
					depth: top.depth as number,
					blocks: new Set<string>(),
					systems: new Set<string>()
				};
				byKey.set(key, entry);
				orderedEntries.push(entry);
			}
			if (fb) entry.blocks.add(fb);
			if (ps) entry.systems.add(ps);
		}

		const totalOccByName = new Map<string, number>();
		for (const entry of orderedEntries) {
			totalOccByName.set(entry.name, (totalOccByName.get(entry.name) ?? 0) + 1);
		}
		const seenOccByName = new Map<string, number>();
		const emittedNames = new Set<string>();

		const items: OrderedZoneItem[] = orderedEntries.map((entry) => {
			const occIdx = (seenOccByName.get(entry.name) ?? 0) + 1;
			seenOccByName.set(entry.name, occIdx);
			const occCount = totalOccByName.get(entry.name) ?? 1;
			emittedNames.add(entry.name);
			return {
				key: entry.key,
				name: entry.name,
				depth: entry.depth,
				depthSource: 'well',
				inActiveWell: true,
				wellCount: wellPresence.get(entry.name) ?? 1,
				faultBlocks: Array.from(entry.blocks).sort(compareNatural),
				pressureSystems: Array.from(entry.systems).sort(compareNatural),
				occurrence: occIdx,
				occurrenceCount: occCount,
				hasRepeats: repeatedNames.has(entry.name)
			};
		});

		// Append any depth-less tops from wellTops (e.g. zones-curve-only wells)
		const noDepthBlocks = new Map<string, Set<string>>();
		const noDepthSystems = new Map<string, Set<string>>();
		const noDepthNames = new Set<string>();
		for (const top of wellTops ?? []) {
			const name = top?.name?.trim();
			if (!name || emittedNames.has(name)) continue;
			if (typeof top.depth === 'number' && Number.isFinite(top.depth)) continue;
			noDepthNames.add(name);
			const fb = typeof top.fault_block === 'string' ? top.fault_block.trim() : '';
			const ps = typeof top.pressure_system === 'string' ? top.pressure_system.trim() : '';
			if (fb) {
				let s = noDepthBlocks.get(name);
				if (!s) {
					s = new Set<string>();
					noDepthBlocks.set(name, s);
				}
				s.add(fb);
			}
			if (ps) {
				let s = noDepthSystems.get(name);
				if (!s) {
					s = new Set<string>();
					noDepthSystems.set(name, s);
				}
				s.add(ps);
			}
		}
		for (const name of Array.from(noDepthNames).sort(compareNatural)) {
			items.push({
				key: name,
				name,
				depth: null,
				depthSource: null,
				inActiveWell: true,
				wellCount: wellPresence.get(name) ?? 1,
				faultBlocks: Array.from(noDepthBlocks.get(name) ?? []).sort(compareNatural),
				pressureSystems: Array.from(noDepthSystems.get(name) ?? []).sort(compareNatural),
				occurrence: 1,
				occurrenceCount: 1,
				hasRepeats: false
			});
		}

		return items;
	}

	const activeWellDepths = new Map<string, number>();
	const activeWellSet = new Set<string>();
	const zoneNames = new Set<string>();
	const blocksByZone = new Map<string, Set<string>>();
	const systemsByZone = new Map<string, Set<string>>();
	const repeatedInAnyWell = new Set<string>();

	const recordTopTags = (top: ZoneTopInput | null | undefined) => {
		if (!top) return;
		const name = top.name?.trim();
		if (!name) return;
		const fb = typeof top.fault_block === 'string' ? top.fault_block.trim() : '';
		const ps = typeof top.pressure_system === 'string' ? top.pressure_system.trim() : '';
		if (fb) {
			let s = blocksByZone.get(name);
			if (!s) {
				s = new Set<string>();
				blocksByZone.set(name, s);
			}
			s.add(fb);
		}
		if (ps) {
			let s = systemsByZone.get(name);
			if (!s) {
				s = new Set<string>();
				systemsByZone.set(name, s);
			}
			s.add(ps);
		}
	};

	const activeWellDepthList = new Map<string, number[]>();
	for (const top of wellTops ?? []) {
		const name = top?.name?.trim();
		if (!name) continue;
		zoneNames.add(name);
		activeWellSet.add(name);
		recordTopTags(top);
		if (typeof top.depth === 'number' && Number.isFinite(top.depth)) {
			const prev = activeWellDepths.get(name);
			if (prev === undefined || top.depth < prev) {
				activeWellDepths.set(name, top.depth);
			}
			const arr = activeWellDepthList.get(name);
			if (arr) arr.push(top.depth);
			else activeWellDepthList.set(name, [top.depth]);
		}
	}

	const projectDepthSamples = new Map<string, number[]>();
	const wellPresence = new Map<string, number>();
	const wellDepthBounds: Array<Map<string, { min: number; max: number }>> = [];

	for (const well of projectWells ?? []) {
		const seenInWell = new Set<string>();
		const wellDepthsByZone = new Map<string, number[]>();
		const wellBucketsByZone = new Map<string, Set<string>>();

		for (const top of well?.formation_tops ?? []) {
			const name = top?.name?.trim();
			if (!name) continue;
			seenInWell.add(name);
			if (includeProjectZones || scope === 'multi-well') {
				zoneNames.add(name);
				recordTopTags(top);
			}
			if (typeof top.depth === 'number' && Number.isFinite(top.depth)) {
				const arr = wellDepthsByZone.get(name);
				if (arr) arr.push(top.depth);
				else wellDepthsByZone.set(name, [top.depth]);

				let bSet = wellBucketsByZone.get(name);
				if (!bSet) {
					bSet = new Set<string>();
					wellBucketsByZone.set(name, bSet);
				}
				bSet.add(top.depth.toFixed(1));
			}
		}

		for (const z of well?.zones ?? []) {
			const clean = z?.trim();
			if (!clean) continue;
			seenInWell.add(clean);
			if (includeProjectZones || scope === 'multi-well') {
				zoneNames.add(clean);
			}
		}

		for (const name of seenInWell) {
			wellPresence.set(name, (wellPresence.get(name) ?? 0) + 1);
		}
		const bounds = new Map<string, { min: number; max: number }>();
		for (const [name, depths] of wellDepthsByZone.entries()) {
			const minD = Math.min(...depths);
			const maxD = Math.max(...depths);
			bounds.set(name, { min: minD, max: maxD });
			if ((wellBucketsByZone.get(name)?.size ?? 0) > 1) {
				repeatedInAnyWell.add(name);
			}
			const repDepth = median(depths);
			if (repDepth !== null) {
				const arr = projectDepthSamples.get(name);
				if (arr) arr.push(repDepth);
				else projectDepthSamples.set(name, [repDepth]);
			}
		}
		if (bounds.size > 0) wellDepthBounds.push(bounds);
	}

	if (wellDepthBounds.length === 0 && activeWellDepthList.size > 0) {
		const bounds = new Map<string, { min: number; max: number }>();
		for (const [name, depths] of activeWellDepthList.entries()) {
			bounds.set(name, { min: Math.min(...depths), max: Math.max(...depths) });
		}
		wellDepthBounds.push(bounds);
	}

	if (includeProjectZones || scope === 'multi-well') {
		for (const z of allZones ?? []) {
			const clean = z?.trim();
			if (!clean) continue;
			zoneNames.add(clean);
		}
	}

	const items: OrderedZoneItem[] = [];
	for (const name of zoneNames) {
		const wellDepth = activeWellDepths.get(name) ?? null;
		const medDepth = median(projectDepthSamples.get(name) ?? []);
		let depth: number | null = null;
		let depthSource: 'well' | 'median' | null = null;

		if (scope === 'single-well') {
			if (wellDepth !== null) {
				depth = wellDepth;
				depthSource = 'well';
			} else if (medDepth !== null) {
				depth = medDepth;
				depthSource = 'median';
			}
		} else {
			if (medDepth !== null) {
				depth = medDepth;
				depthSource = 'median';
			} else if (wellDepth !== null) {
				depth = wellDepth;
				depthSource = 'well';
			}
		}

		items.push({
			key: name,
			name,
			depth,
			depthSource,
			inActiveWell: activeWellSet.has(name),
			wellCount: wellPresence.get(name) ?? (activeWellSet.has(name) ? 1 : 0),
			faultBlocks: Array.from(blocksByZone.get(name) ?? []).sort(compareNatural),
			pressureSystems: Array.from(systemsByZone.get(name) ?? []).sort(compareNatural),
			hasRepeats: repeatedInAnyWell.has(name)
		});
	}

	if (scope === 'multi-well') {
		const withDepth = items.filter((z) => z.depth !== null && Number.isFinite(z.depth));
		const withoutDepth = items
			.filter((z) => z.depth === null || !Number.isFinite(z.depth))
			.sort((a, b) => compareNatural(a.name, b.name));
		return [...sortItemsByStratigraphicConsensus(withDepth, wellDepthBounds), ...withoutDepth];
	}

	items.sort((a, b) => {
		const aHas = a.depth !== null && Number.isFinite(a.depth);
		const bHas = b.depth !== null && Number.isFinite(b.depth);
		if (aHas && bHas) {
			if (a.depth! !== b.depth!) return a.depth! - b.depth!;
			return compareNatural(a.name, b.name);
		}
		if (aHas) return -1;
		if (bHas) return 1;
		return compareNatural(a.name, b.name);
	});

	return items;
}

/**
 * Apply a single click or Shift+click on a zone in an ordered zone list.
 * - Normal click toggles `clicked` and sets it as the new anchor.
 * - Shift+click selects or deselects every zone between `anchor` and `clicked` (inclusive),
 *   matching whether `anchor` is currently selected.
 */
export function applyZoneClick(options: {
	orderedNames: ReadonlyArray<string>;
	selected: ReadonlyArray<string>;
	clicked: string;
	anchor: string | null;
	shiftKey: boolean;
}): { selected: string[]; anchor: string } {
	const { orderedNames, selected, clicked, anchor, shiftKey } = options;
	const nextSet = new Set(selected);

	if (shiftKey && anchor && anchor !== clicked) {
		const anchorIdx = orderedNames.indexOf(anchor);
		const targetIdx = orderedNames.indexOf(clicked);
		if (anchorIdx !== -1 && targetIdx !== -1) {
			const shouldSelect = nextSet.has(anchor);
			const lo = Math.min(anchorIdx, targetIdx);
			const hi = Math.max(anchorIdx, targetIdx);
			for (let i = lo; i <= hi; i++) {
				if (shouldSelect) nextSet.add(orderedNames[i]);
				else nextSet.delete(orderedNames[i]);
			}
			return {
				selected: normalizeOrderedSelection(orderedNames, nextSet, selected),
				anchor
			};
		}
	}

	if (nextSet.has(clicked)) {
		nextSet.delete(clicked);
	} else {
		nextSet.add(clicked);
	}

	return {
		selected: normalizeOrderedSelection(orderedNames, nextSet, selected),
		anchor: clicked
	};
}

/**
 * Select, add, or remove an inclusive contiguous range between `fromZone` and `toZone`.
 * Order of endpoints does not matter (swapped automatically if `fromZone` is deeper than `toZone`).
 */
export function selectZoneRange(options: {
	orderedNames: ReadonlyArray<string>;
	selected: ReadonlyArray<string>;
	fromZone: string;
	toZone: string;
	mode?: 'replace' | 'add' | 'remove';
}): string[] {
	const { orderedNames, selected, fromZone, toZone, mode = 'replace' } = options;
	const fromIdx = orderedNames.indexOf(fromZone);
	const toIdx = orderedNames.indexOf(toZone);
	if (fromIdx === -1 || toIdx === -1) return [...selected];

	const lo = Math.min(fromIdx, toIdx);
	const hi = Math.max(fromIdx, toIdx);
	const nextSet = mode === 'replace' ? new Set<string>() : new Set(selected);

	for (let i = lo; i <= hi; i++) {
		if (mode === 'remove') nextSet.delete(orderedNames[i]);
		else nextSet.add(orderedNames[i]);
	}

	return normalizeOrderedSelection(
		orderedNames,
		nextSet,
		mode === 'replace' ? [] : selected
	);
}

/**
 * Compute unselected zones strictly between the shallowest and deepest currently selected zones.
 */
export function getZoneGapInfo(
	orderedNames: ReadonlyArray<string>,
	selected: ReadonlyArray<string>
): ZoneGapInfo {
	if (selected.length < 2 || orderedNames.length < 3) {
		return { missingCount: 0, firstZone: null, lastZone: null, missingZones: [] };
	}
	const selSet = new Set(selected);
	let firstIdx = -1;
	let lastIdx = -1;
	for (let i = 0; i < orderedNames.length; i++) {
		if (selSet.has(orderedNames[i])) {
			if (firstIdx === -1) firstIdx = i;
			lastIdx = i;
		}
	}
	if (firstIdx === -1 || lastIdx - firstIdx <= 1) {
		return { missingCount: 0, firstZone: null, lastZone: null, missingZones: [] };
	}
	const missingZones: string[] = [];
	for (let i = firstIdx + 1; i < lastIdx; i++) {
		if (!selSet.has(orderedNames[i])) {
			missingZones.push(orderedNames[i]);
		}
	}
	return {
		missingCount: missingZones.length,
		firstZone: orderedNames[firstIdx],
		lastZone: orderedNames[lastIdx],
		missingZones
	};
}

/**
 * Fill all unselected zones between the shallowest and deepest currently selected zones.
 */
export function fillGapsBetweenSelected(
	orderedNames: ReadonlyArray<string>,
	selected: ReadonlyArray<string>
): string[] {
	const info = getZoneGapInfo(orderedNames, selected);
	if (info.missingCount === 0 || !info.firstZone || !info.lastZone) {
		return [...selected];
	}
	return selectZoneRange({
		orderedNames,
		selected,
		fromZone: info.firstZone,
		toZone: info.lastZone,
		mode: 'add'
	});
}

/**
 * Invert selection across all zones in `orderedNames`.
 */
export function invertZoneSelection(
	orderedNames: ReadonlyArray<string>,
	selected: ReadonlyArray<string>
): string[] {
	const selSet = new Set(selected);
	const nextSet = new Set<string>();
	for (const name of orderedNames) {
		if (!selSet.has(name)) nextSet.add(name);
	}
	return normalizeOrderedSelection(orderedNames, nextSet, []);
}

/**
 * Return the set of zones that would be affected by Shift+clicking `hovered` from `anchor`.
 */
export function getShiftPreviewSet(
	orderedNames: ReadonlyArray<string>,
	anchor: string | null,
	hovered: string | null
): Set<string> {
	const preview = new Set<string>();
	if (!anchor || !hovered) return preview;
	const aIdx = orderedNames.indexOf(anchor);
	const hIdx = orderedNames.indexOf(hovered);
	if (aIdx === -1 || hIdx === -1) return preview;
	const lo = Math.min(aIdx, hIdx);
	const hi = Math.max(aIdx, hIdx);
	for (let i = lo; i <= hi; i++) {
		preview.add(orderedNames[i]);
	}
	return preview;
}

/**
 * Partition selected zones into contiguous stratigraphic spans within `orderedNames`.
 */
export function getContiguousZoneSpans(
	orderedNames: ReadonlyArray<string>,
	selected: ReadonlyArray<string>
): ContiguousZoneSpan[] {
	if (selected.length === 0) return [];
	const selSet = new Set(selected);
	const spans: ContiguousZoneSpan[] = [];
	let startIdx = -1;

	for (let i = 0; i < orderedNames.length; i++) {
		if (selSet.has(orderedNames[i])) {
			if (startIdx === -1) startIdx = i;
		} else if (startIdx !== -1) {
			spans.push({
				start: orderedNames[startIdx],
				end: orderedNames[i - 1],
				startIdx,
				endIdx: i - 1,
				count: i - startIdx
			});
			startIdx = -1;
		}
	}
	if (startIdx !== -1) {
		const endIdx = orderedNames.length - 1;
		spans.push({
			start: orderedNames[startIdx],
			end: orderedNames[endIdx],
			startIdx,
			endIdx,
			count: endIdx - startIdx + 1
		});
	}
	return spans;
}

/**
 * Compact label for the top bar filter pill.
 * - Single contiguous range of 3+ zones collapses to `Zones: Top → Bottom (N)`.
 * - 1–2 zones show their names directly.
 * - Non-contiguous selections of 3+ zones show `Zones: N/Total`.
 */
export function formatZoneFilterSummary(
	orderedNames: ReadonlyArray<string>,
	selected: ReadonlyArray<string>,
	labelMap?: ReadonlyMap<string, string>
): string {
	const lbl = (k: string) => labelMap?.get(k) ?? k;
	const uniqueSelected = [...new Set(selected)];
	if (uniqueSelected.length === 0) return '';
	if (uniqueSelected.length === 1) return `Zones: ${lbl(uniqueSelected[0])}`;

	const spans = getContiguousZoneSpans(orderedNames, uniqueSelected);
	const coveredBySpans = spans.reduce((sum, s) => sum + s.count, 0);

	if (spans.length === 1 && coveredBySpans === uniqueSelected.length) {
		const s = spans[0];
		if (s.count === 2) return `Zones: ${lbl(s.start)}, ${lbl(s.end)}`;
		return `Zones: ${lbl(s.start)} → ${lbl(s.end)} (${s.count})`;
	}

	if (uniqueSelected.length === 2) {
		const orderedTwo = normalizeOrderedSelection(
			orderedNames,
			new Set(uniqueSelected),
			uniqueSelected
		);
		return `Zones: ${orderedTwo.map(lbl).join(', ')}`;
	}

	if (orderedNames.length > 0) {
		return `Zones: ${uniqueSelected.length}/${orderedNames.length}`;
	}
	return `Zones: ${uniqueSelected.length}`;
}

/**
 * Full tooltip describing selected zones in stratigraphic order.
 */
export function formatZoneFilterTooltip(
	orderedNames: ReadonlyArray<string>,
	selected: ReadonlyArray<string>,
	labelMap?: ReadonlyMap<string, string>
): string {
	const lbl = (k: string) => labelMap?.get(k) ?? k;
	const uniqueSelected = [...new Set(selected)];
	if (uniqueSelected.length === 0) return 'All zones included';
	const ordered = normalizeOrderedSelection(
		orderedNames,
		new Set(uniqueSelected),
		uniqueSelected
	);
	return `Selected zones (${ordered.length}): ${ordered.map(lbl).join(', ')}`;
}

export interface TopMetadataSummary {
	blocks: string[];
	pressureSystems: string[];
	hasUnassignedBlock: boolean;
	hasUnassignedSystem: boolean;
}

/**
 * Collect distinct fault blocks and pressure systems across formation tops.
 * Preserves case of first occurrence while deduplicating case-insensitively.
 */
export function collectTopMetadataValues(options: {
	wellTops?: ReadonlyArray<ZoneTopInput> | null;
	projectWells?: ReadonlyArray<ZoneWellInput> | null;
	includeProjectWells?: boolean;
}): TopMetadataSummary {
	const { wellTops = [], projectWells = [], includeProjectWells = true } = options;
	const blockMap = new Map<string, string>();
	const sysMap = new Map<string, string>();
	let totalTops = 0;
	let unassignedBlockCount = 0;
	let unassignedSysCount = 0;

	const ingest = (tops: ReadonlyArray<ZoneTopInput> | null | undefined) => {
		for (const top of tops ?? []) {
			if (!top?.name || !top.name.trim()) continue;
			totalTops++;
			const fb = typeof top.fault_block === 'string' ? top.fault_block.trim() : '';
			const ps = typeof top.pressure_system === 'string' ? top.pressure_system.trim() : '';
			if (fb) {
				const k = fb.toUpperCase();
				if (!blockMap.has(k)) blockMap.set(k, fb);
			} else {
				unassignedBlockCount++;
			}
			if (ps) {
				const k = ps.toUpperCase();
				if (!sysMap.has(k)) sysMap.set(k, ps);
			} else {
				unassignedSysCount++;
			}
		}
	};

	ingest(wellTops);
	if (includeProjectWells) {
		for (const w of projectWells ?? []) {
			ingest(w?.formation_tops);
		}
	}

	const blocks = Array.from(blockMap.values()).sort(compareNatural);
	const pressureSystems = Array.from(sysMap.values()).sort(compareNatural);
	return {
		blocks,
		pressureSystems,
		hasUnassignedBlock: totalTops > 0 && blocks.length > 0 && unassignedBlockCount > 0,
		hasUnassignedSystem: totalTops > 0 && pressureSystems.length > 0 && unassignedSysCount > 0
	};
}

/**
 * Check whether a formation top matches active fault-block and pressure-system filters.
 * Empty filter arrays match everything. 'Unassigned' matches null/blank tags.
 */
export function topMatchesBlockSystemFilter(
	top: Pick<ZoneTopInput, 'fault_block' | 'pressure_system'> | null | undefined,
	selectedBlocks: ReadonlyArray<string>,
	selectedPressureSystems: ReadonlyArray<string>
): boolean {
	if (selectedBlocks.length > 0) {
		const allowed = new Set(selectedBlocks.map((b) => b.trim().toUpperCase()));
		const fb = typeof top?.fault_block === 'string' ? top.fault_block.trim().toUpperCase() : '';
		if (fb ? !allowed.has(fb) : !allowed.has('UNASSIGNED')) return false;
	}
	if (selectedPressureSystems.length > 0) {
		const allowed = new Set(selectedPressureSystems.map((s) => s.trim().toUpperCase()));
		const ps =
			typeof top?.pressure_system === 'string' ? top.pressure_system.trim().toUpperCase() : '';
		if (ps ? !allowed.has(ps) : !allowed.has('UNASSIGNED')) return false;
	}
	return true;
}

export interface TopsDerivedCompartmentGroup {
	name: string;
	zones: string[];
	fault_block: string | null;
	pressure_system: string | null;
	wells: string[];
}

/**
 * Derive suggested hydraulic/pressure compartment groups from formation tops'
 * (fault_block, pressure_system) tags.
 *
 * Grouping rules:
 * - Both fault_block and pressure_system set -> "<fault_block> · <pressure_system>"
 * - Only pressure_system set -> "<pressure_system>"
 * - Only fault_block set -> "<fault_block>"
 * - Neither set -> excluded (remains independent per-zone)
 */
export function deriveCompartmentGroupsFromTops(
	wells: ReadonlyArray<ZoneWellInput> | null | undefined,
	options?: {
		mode?: 'block_system' | 'system' | 'block';
		selectedBlocks?: ReadonlyArray<string>;
		selectedPressureSystems?: ReadonlyArray<string>;
	}
): TopsDerivedCompartmentGroup[] {
	const mode = options?.mode ?? 'block_system';
	const selBlocks = options?.selectedBlocks ?? [];
	const selSystems = options?.selectedPressureSystems ?? [];

	const groups = new Map<
		string,
		{
			name: string;
			zones: Set<string>;
			fault_block: string | null;
			pressure_system: string | null;
			wells: Set<string>;
			minDepth: number;
		}
	>();

	for (const w of wells ?? []) {
		const wn = (w?.name ?? '').trim();
		for (const top of w?.formation_tops ?? []) {
			const zName = (top?.name ?? '').trim();
			if (!zName) continue;
			if (!topMatchesBlockSystemFilter(top, selBlocks, selSystems)) continue;

			const fb = typeof top.fault_block === 'string' && top.fault_block.trim() ? top.fault_block.trim() : null;
			const ps =
				typeof top.pressure_system === 'string' && top.pressure_system.trim()
					? top.pressure_system.trim()
					: null;

			let groupLabel: string | null = null;
			let groupFb: string | null = null;
			let groupPs: string | null = null;
			if (mode === 'system') {
				if (!ps) continue;
				groupLabel = ps;
				groupPs = ps;
			} else if (mode === 'block') {
				if (!fb) continue;
				groupLabel = fb;
				groupFb = fb;
			} else {
				if (fb && ps) {
					groupLabel = `${fb} · ${ps}`;
					groupFb = fb;
					groupPs = ps;
				} else if (ps) {
					groupLabel = ps;
					groupPs = ps;
				} else if (fb) {
					groupLabel = fb;
					groupFb = fb;
				} else {
					continue;
				}
			}

			const key = groupLabel.toUpperCase();
			let entry = groups.get(key);
			if (!entry) {
				entry = {
					name: groupLabel,
					zones: new Set<string>(),
					fault_block: groupFb,
					pressure_system: groupPs,
					wells: new Set<string>(),
					minDepth: Infinity
				};
				groups.set(key, entry);
			}
			entry.zones.add(zName);
			if (wn) entry.wells.add(wn);
			if (typeof top.depth === 'number' && Number.isFinite(top.depth) && top.depth < entry.minDepth) {
				entry.minDepth = top.depth;
			}
		}
	}

	return Array.from(groups.values())
		.sort((a, b) => {
			if (a.minDepth !== b.minDepth && Number.isFinite(a.minDepth) && Number.isFinite(b.minDepth)) {
				return a.minDepth - b.minDepth;
			}
			return compareNatural(a.name, b.name);
		})
		.map((g) => ({
			name: g.name,
			zones: Array.from(g.zones),
			fault_block: g.fault_block,
			pressure_system: g.pressure_system,
			wells: Array.from(g.wells).sort(compareNatural)
		}));
}

export interface BlockSystemPairPreset {
	label: string;
	fault_block: string | null;
	pressure_system: string | null;
	count: number;
}

/**
 * Collect distinct (fault_block, pressure_system) combinations already used across project tops
 * for 1-click reuse chips in the Tops bulk-assign bar.
 * Full pairs (both Block & Pressure System) are listed first, followed by single-tag presets.
 */
export function collectExistingBlockSystemPairs(options: {
	wellTops?: ReadonlyArray<ZoneTopInput> | null;
	projectWells?: ReadonlyArray<ZoneWellInput> | null;
}): BlockSystemPairPreset[] {
	const { wellTops = [], projectWells = [] } = options;
	const map = new Map<string, BlockSystemPairPreset>();

	const ingest = (tops: ReadonlyArray<ZoneTopInput> | null | undefined) => {
		for (const top of tops ?? []) {
			const fb =
				typeof top?.fault_block === 'string' && top.fault_block.trim()
					? top.fault_block.trim()
					: null;
			const ps =
				typeof top?.pressure_system === 'string' && top.pressure_system.trim()
					? top.pressure_system.trim()
					: null;
			if (!fb && !ps) continue;
			const key = `${(fb ?? '').toUpperCase()}||${(ps ?? '').toUpperCase()}`;
			const existing = map.get(key);
			if (existing) {
				existing.count++;
			} else {
				const label = fb && ps ? `${fb} · ${ps}` : (fb ?? ps ?? '');
				map.set(key, { label, fault_block: fb, pressure_system: ps, count: 1 });
			}
		}
	};

	ingest(wellTops);
	for (const w of projectWells ?? []) {
		ingest(w?.formation_tops);
	}

	return Array.from(map.values()).sort((a, b) => {
		const aFull = a.fault_block && a.pressure_system ? 0 : 1;
		const bFull = b.fault_block && b.pressure_system ? 0 : 1;
		if (aFull !== bFull) return aFull - bFull;
		return compareNatural(a.label, b.label);
	});
}

/**
 * Apply bulk fault_block / pressure_system updates (or clears) onto target row indices.
 * Only columns flagged via `updateBlock` / `updateSystem` are modified (partial-update semantics).
 */
export function applyBulkTopAssignment<T extends ZoneTopInput>(
	tops: ReadonlyArray<T>,
	targetIndices: ReadonlySet<number> | ReadonlyArray<number> | null,
	opts: {
		faultBlock?: string | null;
		pressureSystem?: string | null;
		updateBlock: boolean;
		updateSystem: boolean;
	}
): { tops: T[]; updatedCount: number; touchedZones: string[] } {
	const { updateBlock, updateSystem } = opts;
	if (!updateBlock && !updateSystem) {
		return { tops: [...tops], updatedCount: 0, touchedZones: [] };
	}

	const normTag = (v: string | null | undefined): string | null => {
		if (v === null || v === undefined) return null;
		const s = String(v).trim();
		return s && !['nan', 'none', 'null'].includes(s.toLowerCase()) ? s : null;
	};
	const nextFb = normTag(opts.faultBlock);
	const nextPs = normTag(opts.pressureSystem);

	const idxSet =
		targetIndices === null
			? null
			: targetIndices instanceof Set
				? targetIndices
				: new Set(targetIndices);
	const applyAll = idxSet === null || idxSet.size === 0;

	let updatedCount = 0;
	const touched = new Set<string>();
	const nextTops = tops.map((t, i) => {
		if (!applyAll && !idxSet!.has(i)) return t;
		const curFb = normTag(t.fault_block);
		const curPs = normTag(t.pressure_system);
		const finalFb = updateBlock ? nextFb : curFb;
		const finalPs = updateSystem ? nextPs : curPs;
		if (t.name?.trim()) touched.add(t.name.trim());
		if (finalFb !== curFb || finalPs !== curPs) {
			updatedCount++;
			return {
				...t,
				fault_block: finalFb,
				pressure_system: finalPs
			};
		}
		return t;
	});

	return {
		tops: nextTops,
		updatedCount,
		touchedZones: Array.from(touched)
	};
}
