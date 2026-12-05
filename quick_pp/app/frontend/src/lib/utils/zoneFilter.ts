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
	name: string;
	/** Representative top depth in meters (shallowest top in active well or median across project wells). */
	depth: number | null;
	/** Where `depth` came from: active well top or cross-well median. */
	depthSource: 'well' | 'median' | null;
	/** Whether this zone exists in the active well's tops list. */
	inActiveWell: boolean;
	/** Number of project wells containing this zone. */
	wellCount: number;
	/** Distinct fault blocks / compartments tagged on tops for this zone. */
	faultBlocks?: string[];
	/** Distinct pressure systems tagged on tops for this zone. */
	pressureSystems?: string[];
}

export interface BuildOrderedZonesOptions {
	scope: 'single-well' | 'multi-well';
	wellTops?: ReadonlyArray<ZoneTopInput> | null;
	projectWells?: ReadonlyArray<ZoneWellInput> | null;
	allZones?: ReadonlyArray<string> | null;
	/** When false in single-well mode, only zones present in `wellTops` are included. Defaults to true. */
	includeProjectZones?: boolean;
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
 * Build a stratigraphically ordered list of zones (shallow -> deep).
 * - In `single-well` scope, active-well top depth takes precedence, falling back to median project top depth.
 * - In `multi-well` scope, median top depth across project wells takes precedence, falling back to active-well top depth.
 * - Zones without depth metadata are placed after depth-ordered zones in natural-numeric order.
 */
export function buildOrderedZones(options: BuildOrderedZonesOptions): OrderedZoneItem[] {
	const {
		scope,
		wellTops = [],
		projectWells = [],
		allZones = [],
		includeProjectZones = true
	} = options;

	const activeWellDepths = new Map<string, number>();
	const activeWellSet = new Set<string>();
	const zoneNames = new Set<string>();
	const blocksByZone = new Map<string, Set<string>>();
	const systemsByZone = new Map<string, Set<string>>();

	const recordTopTags = (top: ZoneTopInput | null | undefined) => {
		const name = top?.name;
		if (!name || !name.trim()) return;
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

	for (const top of wellTops ?? []) {
		const name = top?.name;
		if (!name || !name.trim()) continue;
		zoneNames.add(name);
		activeWellSet.add(name);
		recordTopTags(top);
		if (typeof top.depth === 'number' && Number.isFinite(top.depth)) {
			const prev = activeWellDepths.get(name);
			if (prev === undefined || top.depth < prev) {
				activeWellDepths.set(name, top.depth);
			}
		}
	}

	const projectDepthSamples = new Map<string, number[]>();
	const wellPresence = new Map<string, number>();

	for (const well of projectWells ?? []) {
		const seenInWell = new Set<string>();
		const wellMinDepthByZone = new Map<string, number>();

		for (const top of well?.formation_tops ?? []) {
			const name = top?.name;
			if (!name || !name.trim()) continue;
			seenInWell.add(name);
			if (includeProjectZones || scope === 'multi-well') {
				zoneNames.add(name);
				recordTopTags(top);
			}
			if (typeof top.depth === 'number' && Number.isFinite(top.depth)) {
				const prev = wellMinDepthByZone.get(name);
				if (prev === undefined || top.depth < prev) {
					wellMinDepthByZone.set(name, top.depth);
				}
			}
		}

		for (const z of well?.zones ?? []) {
			if (!z || !z.trim()) continue;
			seenInWell.add(z);
			if (includeProjectZones || scope === 'multi-well') {
				zoneNames.add(z);
			}
		}

		for (const name of seenInWell) {
			wellPresence.set(name, (wellPresence.get(name) ?? 0) + 1);
		}
		for (const [name, depth] of wellMinDepthByZone.entries()) {
			const arr = projectDepthSamples.get(name);
			if (arr) arr.push(depth);
			else projectDepthSamples.set(name, [depth]);
		}
	}

	if (includeProjectZones || scope === 'multi-well') {
		for (const z of allZones ?? []) {
			if (!z || !z.trim()) continue;
			zoneNames.add(z);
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
			name,
			depth,
			depthSource,
			inActiveWell: activeWellSet.has(name),
			wellCount: wellPresence.get(name) ?? (activeWellSet.has(name) ? 1 : 0),
			faultBlocks: Array.from(blocksByZone.get(name) ?? []).sort(compareNatural),
			pressureSystems: Array.from(systemsByZone.get(name) ?? []).sort(compareNatural)
		});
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
	selected: ReadonlyArray<string>
): string {
	const uniqueSelected = [...new Set(selected)];
	if (uniqueSelected.length === 0) return '';
	if (uniqueSelected.length === 1) return `Zones: ${uniqueSelected[0]}`;

	const spans = getContiguousZoneSpans(orderedNames, uniqueSelected);
	const coveredBySpans = spans.reduce((sum, s) => sum + s.count, 0);

	if (spans.length === 1 && coveredBySpans === uniqueSelected.length) {
		const s = spans[0];
		if (s.count === 2) return `Zones: ${s.start}, ${s.end}`;
		return `Zones: ${s.start} → ${s.end} (${s.count})`;
	}

	if (uniqueSelected.length === 2) {
		const orderedTwo = normalizeOrderedSelection(
			orderedNames,
			new Set(uniqueSelected),
			uniqueSelected
		);
		return `Zones: ${orderedTwo.join(', ')}`;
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
	selected: ReadonlyArray<string>
): string {
	const uniqueSelected = [...new Set(selected)];
	if (uniqueSelected.length === 0) return 'All zones included';
	const ordered = normalizeOrderedSelection(
		orderedNames,
		new Set(uniqueSelected),
		uniqueSelected
	);
	return `Selected zones (${ordered.length}): ${ordered.join(', ')}`;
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
