import assert from 'node:assert/strict';
import test from 'node:test';
import {
	applyBulkTopAssignment,
	applyZoneClick,
	buildOrderedZones,
	collectExistingBlockSystemPairs,
	collectTopMetadataValues,
	deriveCompartmentGroupsFromTops,
	extractZoneNamesFromKeys,
	fillGapsBetweenSelected,
	formatZoneFilterSummary,
	formatZoneFilterTooltip,
	getContiguousZoneSpans,
	getShiftPreviewSet,
	getZoneGapInfo,
	getZoneItemDisplayLabel,
	getZoneItemKey,
	invertZoneSelection,
	resolveSelectedZoneKeys,
	resolveTopKeysForWell,
	selectZoneRange,
	topMatchesBlockSystemFilter
} from '../src/lib/utils/zoneFilter.ts';

test('buildOrderedZones sorts stratigraphically by active well depth in single-well mode', () => {
	const ordered = buildOrderedZones({
		scope: 'single-well',
		wellTops: [
			{ name: 'Statfjord', depth: 3100 },
			{ name: 'Tarbert', depth: 2400 },
			{ name: 'Ness', depth: 2550 }
		],
		projectWells: [
			{
				name: 'W1',
				formation_tops: [
					{ name: 'Tarbert', depth: 2400 },
					{ name: 'Etive', depth: 2700 },
					{ name: 'Rannoch', depth: 2850 }
				]
			}
		],
		allZones: ['AlphaNoDepth', 'Ness', 'Statfjord', 'Tarbert', 'Etive', 'Rannoch', 'Zone2', 'Zone10']
	});

	assert.deepEqual(
		ordered.map((z) => z.name),
		['Tarbert', 'Ness', 'Etive', 'Rannoch', 'Statfjord', 'AlphaNoDepth', 'Zone2', 'Zone10']
	);
	assert.equal(ordered[0].depthSource, 'well');
	assert.equal(ordered[0].inActiveWell, true);
	assert.equal(ordered[2].depthSource, 'median');
	assert.equal(ordered[2].inActiveWell, false);
	assert.equal(ordered[5].depth, null);
});

test('buildOrderedZones uses cross-well median top depth in multi-well mode', () => {
	const ordered = buildOrderedZones({
		scope: 'multi-well',
		projectWells: [
			{
				name: 'W1',
				formation_tops: [
					{ name: 'Z_Deep', depth: 3000 },
					{ name: 'Z_Mid', depth: 2500 },
					{ name: 'Z_Top', depth: 2000 }
				]
			},
			{
				name: 'W2',
				formation_tops: [
					{ name: 'Z_Deep', depth: 3200 },
					{ name: 'Z_Mid', depth: 2600 },
					{ name: 'Z_Top', depth: 2100 }
				]
			},
			{
				name: 'W3',
				formation_tops: [
					{ name: 'Z_Deep', depth: 3100 },
					{ name: 'Z_Mid', depth: 2550 },
					{ name: 'Z_Top', depth: 2050 }
				]
			}
		],
		allZones: ['Z_Deep', 'Z_Mid', 'Z_Top']
	});

	assert.deepEqual(
		ordered.map((z) => ({ name: z.name, depth: z.depth, depthSource: z.depthSource, wellCount: z.wellCount })),
		[
			{ name: 'Z_Top', depth: 2050, depthSource: 'median', wellCount: 3 },
			{ name: 'Z_Mid', depth: 2550, depthSource: 'median', wellCount: 3 },
			{ name: 'Z_Deep', depth: 3100, depthSource: 'median', wellCount: 3 }
		]
	);
});

test('applyZoneClick supports single toggle and Shift+Click range selection & deselection', () => {
	const ordered = ['Z1', 'Z2', 'Z3', 'Z4', 'Z5', 'Z6'];

	// Click Z2 -> selects Z2, sets anchor = Z2
	let res = applyZoneClick({
		orderedNames: ordered,
		selected: [],
		clicked: 'Z2',
		anchor: null,
		shiftKey: false
	});
	assert.deepEqual(res.selected, ['Z2']);
	assert.equal(res.anchor, 'Z2');

	// Shift+Click Z5 -> selects Z2..Z5 inclusive, keeps anchor = Z2
	res = applyZoneClick({
		orderedNames: ordered,
		selected: res.selected,
		clicked: 'Z5',
		anchor: res.anchor,
		shiftKey: true
	});
	assert.deepEqual(res.selected, ['Z2', 'Z3', 'Z4', 'Z5']);
	assert.equal(res.anchor, 'Z2');

	// Shift+Click Z1 (reverse direction) -> adds Z1..Z2
	res = applyZoneClick({
		orderedNames: ordered,
		selected: res.selected,
		clicked: 'Z1',
		anchor: res.anchor,
		shiftKey: true
	});
	assert.deepEqual(res.selected, ['Z1', 'Z2', 'Z3', 'Z4', 'Z5']);

	// Click Z4 to deselect it (anchor becomes Z4, which is now unselected)
	res = applyZoneClick({
		orderedNames: ordered,
		selected: res.selected,
		clicked: 'Z4',
		anchor: res.anchor,
		shiftKey: false
	});
	assert.deepEqual(res.selected, ['Z1', 'Z2', 'Z3', 'Z5']);
	assert.equal(res.anchor, 'Z4');

	// Shift+Click Z2 while anchor Z4 is unselected -> deselects Z2..Z4
	res = applyZoneClick({
		orderedNames: ordered,
		selected: res.selected,
		clicked: 'Z2',
		anchor: res.anchor,
		shiftKey: true
	});
	assert.deepEqual(res.selected, ['Z1', 'Z5']);
});

test('selectZoneRange handles forward, reversed, replace, add, and remove modes', () => {
	const ordered = ['A', 'B', 'C', 'D', 'E', 'F'];

	const r1 = selectZoneRange({
		orderedNames: ordered,
		selected: [],
		fromZone: 'D',
		toZone: 'B',
		mode: 'replace'
	});
	assert.deepEqual(r1, ['B', 'C', 'D']);

	const r2 = selectZoneRange({
		orderedNames: ordered,
		selected: r1,
		fromZone: 'E',
		toZone: 'F',
		mode: 'add'
	});
	assert.deepEqual(r2, ['B', 'C', 'D', 'E', 'F']);

	const r3 = selectZoneRange({
		orderedNames: ordered,
		selected: r2,
		fromZone: 'C',
		toZone: 'D',
		mode: 'remove'
	});
	assert.deepEqual(r3, ['B', 'E', 'F']);
});

test('gap detection, gap filling, inversion, and shift hover preview', () => {
	const ordered = ['Z1', 'Z2', 'Z3', 'Z4', 'Z5', 'Z6'];

	const gap = getZoneGapInfo(ordered, ['Z2', 'Z5']);
	assert.equal(gap.missingCount, 2);
	assert.equal(gap.firstZone, 'Z2');
	assert.equal(gap.lastZone, 'Z5');
	assert.deepEqual(gap.missingZones, ['Z3', 'Z4']);

	const filled = fillGapsBetweenSelected(ordered, ['Z2', 'Z5']);
	assert.deepEqual(filled, ['Z2', 'Z3', 'Z4', 'Z5']);
	assert.equal(getZoneGapInfo(ordered, filled).missingCount, 0);

	assert.deepEqual(invertZoneSelection(ordered, filled), ['Z1', 'Z6']);

	const preview = getShiftPreviewSet(ordered, 'Z5', 'Z3');
	assert.deepEqual([...preview], ['Z3', 'Z4', 'Z5']);
});

test('formatZoneFilterSummary collapses contiguous spans and formats tooltip in order', () => {
	const ordered = ['Tarbert', 'Ness', 'Etive', 'Rannoch', 'Broom', 'Drake'];

	assert.equal(formatZoneFilterSummary(ordered, []), '');
	assert.equal(formatZoneFilterSummary(ordered, ['Ness']), 'Zones: Ness');
	assert.equal(formatZoneFilterSummary(ordered, ['Ness', 'Etive']), 'Zones: Ness, Etive');
	assert.equal(
		formatZoneFilterSummary(ordered, ['Etive', 'Tarbert', 'Ness', 'Rannoch']),
		'Zones: Tarbert → Rannoch (4)'
	);
	assert.equal(
		formatZoneFilterSummary(ordered, ['Tarbert', 'Etive', 'Drake']),
		'Zones: 3/6'
	);

	assert.deepEqual(
		getContiguousZoneSpans(ordered, ['Tarbert', 'Ness', 'Broom', 'Drake']),
		[
			{ start: 'Tarbert', end: 'Ness', startIdx: 0, endIdx: 1, count: 2 },
			{ start: 'Broom', end: 'Drake', startIdx: 4, endIdx: 5, count: 2 }
		]
	);

	assert.equal(
		formatZoneFilterTooltip(ordered, ['Drake', 'Tarbert', 'Etive']),
		'Selected zones (3): Tarbert, Etive, Drake'
	);
});

test('collectTopMetadataValues deduplicates fault blocks & pressure systems and detects unassigned tops', () => {
	const empty = collectTopMetadataValues({
		projectWells: [{ name: 'W1', formation_tops: [{ name: 'A', depth: 1000 }] }]
	});
	assert.deepEqual(empty.blocks, []);
	assert.deepEqual(empty.pressureSystems, []);
	assert.equal(empty.hasUnassignedBlock, false);
	assert.equal(empty.hasUnassignedSystem, false);

	const mixed = collectTopMetadataValues({
		projectWells: [
			{
				name: 'W1',
				formation_tops: [
					{ name: 'Sand-A', depth: 1000, fault_block: 'Block-North', pressure_system: 'Upper' },
					{ name: 'Seal', depth: 1050, fault_block: 'block-north', pressure_system: null }
				]
			},
			{
				name: 'W2',
				formation_tops: [
					{ name: 'Overburden', depth: 900, fault_block: null, pressure_system: null },
					{ name: 'Sand-A', depth: 1020, fault_block: 'Block-South', pressure_system: 'Lower' }
				]
			}
		]
	});
	assert.deepEqual(mixed.blocks, ['Block-North', 'Block-South']);
	assert.deepEqual(mixed.pressureSystems, ['Lower', 'Upper']);
	assert.equal(mixed.hasUnassignedBlock, true);
	assert.equal(mixed.hasUnassignedSystem, true);
});

test('topMatchesBlockSystemFilter matches case-insensitively and supports Unassigned', () => {
	const tagged = { fault_block: 'Block-North', pressure_system: 'Upper' };
	const untagged = { fault_block: null, pressure_system: null };

	assert.equal(topMatchesBlockSystemFilter(tagged, [], []), true);
	assert.equal(topMatchesBlockSystemFilter(untagged, [], []), true);
	assert.equal(topMatchesBlockSystemFilter(tagged, ['block-north'], ['UPPER']), true);
	assert.equal(topMatchesBlockSystemFilter(tagged, ['Block-South'], []), false);
	assert.equal(topMatchesBlockSystemFilter(untagged, ['Block-North'], []), false);
	assert.equal(topMatchesBlockSystemFilter(untagged, ['Unassigned'], []), true);
	assert.equal(topMatchesBlockSystemFilter(untagged, [], ['Unassigned']), true);
});

test('deriveCompartmentGroupsFromTops groups by (fault_block, pressure_system) and ignores untagged tops', () => {
	const wells = [
		{
			name: 'W1',
			formation_tops: [
				{ name: 'Overburden', depth: 900 },
				{ name: 'Sand-A1', depth: 1000, fault_block: 'North', pressure_system: 'Upper' },
				{ name: 'Sand-A2', depth: 1030, fault_block: 'North', pressure_system: 'Upper' },
				{ name: 'Sand-B1', depth: 1200, fault_block: 'North', pressure_system: 'Lower' }
			]
		},
		{
			name: 'W2',
			formation_tops: [
				{ name: 'Sand-A1', depth: 1050, fault_block: 'South', pressure_system: 'Upper' },
				{ name: 'Sand-C1', depth: 1300, fault_block: null, pressure_system: 'Deep-Sys' }
			]
		}
	];

	const groups = deriveCompartmentGroupsFromTops(wells);
	assert.deepEqual(
		groups.map((g) => ({
			name: g.name,
			zones: g.zones,
			fault_block: g.fault_block,
			pressure_system: g.pressure_system,
			wells: g.wells
		})),
		[
			{
				name: 'North · Upper',
				zones: ['Sand-A1', 'Sand-A2'],
				fault_block: 'North',
				pressure_system: 'Upper',
				wells: ['W1']
			},
			{
				name: 'South · Upper',
				zones: ['Sand-A1'],
				fault_block: 'South',
				pressure_system: 'Upper',
				wells: ['W2']
			},
			{
				name: 'North · Lower',
				zones: ['Sand-B1'],
				fault_block: 'North',
				pressure_system: 'Lower',
				wells: ['W1']
			},
			{
				name: 'Deep-Sys',
				zones: ['Sand-C1'],
				fault_block: null,
				pressure_system: 'Deep-Sys',
				wells: ['W2']
			}
		]
	);

	// Filtering to North excludes South and untagged Deep-Sys
	const northOnly = deriveCompartmentGroupsFromTops(wells, { selectedBlocks: ['North'] });
	assert.deepEqual(
		northOnly.map((g) => g.name),
		['North · Upper', 'North · Lower']
	);
});

test('single-well buildOrderedZones preserves fault-repeated picks in true depth order without skipping on range select', () => {
	// Mirrors BAYAN-107 fault-repeated S7.* picks interleaved with C1_* picks (in meters)
	const wellTops = [
		{ name: 'S7.4B', depth: 1467.76 }, // ~4815.5 ft (#1)
		{ name: 'S7.5T', depth: 1474.62 }, // ~4838.0 ft (#1)
		{ name: 'S7.2B', depth: 1576.73 }, // ~5173.0 ft
		{ name: 'C1_1', depth: 1585.72 }, // ~5202.5 ft
		{ name: 'C1_1a', depth: 1603.71 }, // ~5261.5 ft
		{ name: 'S7.4B', depth: 1613.92 }, // ~5295.0 ft (#2)
		{ name: 'S7.5T', depth: 1616.96 }, // ~5305.0 ft (#2)
		{ name: 'C1_1b', depth: 1627.48 }, // ~5339.5 ft
		{ name: 'C1_3', depth: 1691.64 } // ~5550.0 ft
	];

	const ordered = buildOrderedZones({
		scope: 'single-well',
		wellTops,
		includeProjectZones: false
	});

	// All 9 occurrences preserved in exact borehole depth order
	assert.equal(ordered.length, 9);
	assert.deepEqual(
		ordered.map(getZoneItemDisplayLabel),
		[
			'S7.4B (#1)',
			'S7.5T (#1)',
			'S7.2B',
			'C1_1',
			'C1_1a',
			'S7.4B (#2)',
			'S7.5T (#2)',
			'C1_1b',
			'C1_3'
		]
	);

	// Keys match resolveTopKeysForWell identically so wellData depth filtering stays in sync
	const { topKeys, repeatedNames } = resolveTopKeysForWell(wellTops);
	assert.deepEqual(ordered.map(getZoneItemKey), topKeys);
	assert.deepEqual([...repeatedNames].sort(), ['S7.4B', 'S7.5T']);

	const orderedKeys = ordered.map(getZoneItemKey);
	const labelMap = new Map(ordered.map((z) => [getZoneItemKey(z), getZoneItemDisplayLabel(z)]));

	// Range S7.2B -> C1_3 includes S7.4B (#2) & S7.5T (#2) with NO skipped zones and excludes #1 repeats
	const lowerRange = selectZoneRange({
		orderedNames: orderedKeys,
		selected: [],
		fromZone: 'S7.2B',
		toZone: 'C1_3',
		mode: 'replace'
	});
	assert.deepEqual(
		lowerRange.map((k) => labelMap.get(k)),
		['S7.2B', 'C1_1', 'C1_1a', 'S7.4B (#2)', 'S7.5T (#2)', 'C1_1b', 'C1_3']
	);
	assert.equal(
		formatZoneFilterSummary(orderedKeys, lowerRange, labelMap),
		'Zones: S7.2B → C1_3 (7)'
	);

	// Range S7.4B (#1) -> C1_1 excludes deeper S7.4B (#2) and S7.5T (#2)
	const upperRange = selectZoneRange({
		orderedNames: orderedKeys,
		selected: [],
		fromZone: orderedKeys[0], // S7.4B (#1)
		toZone: 'C1_1',
		mode: 'replace'
	});
	assert.deepEqual(
		upperRange.map((k) => labelMap.get(k)),
		['S7.4B (#1)', 'S7.5T (#1)', 'S7.2B', 'C1_1']
	);
	assert.equal(
		formatZoneFilterSummary(orderedKeys, upperRange, labelMap),
		'Zones: S7.4B (#1) → C1_1 (4)'
	);
	assert.equal(
		formatZoneFilterTooltip(orderedKeys, upperRange, labelMap),
		'Selected zones (4): S7.4B (#1), S7.5T (#1), S7.2B, C1_1'
	);

	// Helper round-trips between occurrence keys and plain zone names
	assert.deepEqual(
		extractZoneNamesFromKeys(ordered, lowerRange),
		['S7.2B', 'C1_1', 'C1_1a', 'S7.4B', 'S7.5T', 'C1_1b', 'C1_3']
	);
	assert.deepEqual(resolveSelectedZoneKeys(ordered, ['S7.4B'], []), [
		orderedKeys[0],
		orderedKeys[5]
	]);
	assert.deepEqual(resolveSelectedZoneKeys(ordered, ['S7.4B'], [orderedKeys[5]]), [
		orderedKeys[5]
	]);
});

test('multi-well buildOrderedZones uses stratigraphic consensus to prevent structural-offset inversion', () => {
	// W1 (crest, shallow): A (1000) -> B (1050) -> C (1100)
	// W2 (flank, deep):    A (1500) -> C (1600)  (B absent)
	// Raw medians would be B=1050, A=1250, C=1350 (inverted: B -> A -> C).
	// Stratigraphic consensus must keep A -> B -> C so range A -> C never skips B.
	const ordered = buildOrderedZones({
		scope: 'multi-well',
		projectWells: [
			{
				name: 'W1_Crest',
				formation_tops: [
					{ name: 'A', depth: 1000 },
					{ name: 'B', depth: 1050 },
					{ name: 'C', depth: 1100 }
				]
			},
			{
				name: 'W2_Flank',
				formation_tops: [
					{ name: 'A', depth: 1500 },
					{ name: 'C', depth: 1600 }
				]
			}
		],
		allZones: ['A', 'B', 'C']
	});

	assert.deepEqual(
		ordered.map((z) => z.name),
		['A', 'B', 'C']
	);
});

test('multi-well stratigraphic consensus abstains on fault-repeated pairs so faulted wells do not scramble order', () => {
	const ordered = buildOrderedZones({
		scope: 'multi-well',
		projectWells: [
			{
				name: 'W1_Normal',
				formation_tops: [
					{ name: 'C1_1', depth: 1500 },
					{ name: 'S7.4B', depth: 1550 },
					{ name: 'C1_2', depth: 1600 }
				]
			},
			{
				name: 'W2_Normal',
				formation_tops: [
					{ name: 'C1_1', depth: 1520 },
					{ name: 'S7.4B', depth: 1570 },
					{ name: 'C1_2', depth: 1620 }
				]
			},
			{
				name: 'W3_FaultRepeated',
				formation_tops: [
					{ name: 'S7.4B', depth: 1467 }, // repeat #1 above C1_1
					{ name: 'C1_1', depth: 1586 },
					{ name: 'S7.4B', depth: 1614 }, // repeat #2 below C1_1
					{ name: 'C1_2', depth: 1658 }
				]
			}
		],
		allZones: ['C1_1', 'S7.4B', 'C1_2']
	});

	assert.deepEqual(
		ordered.map((z) => z.name),
		['C1_1', 'S7.4B', 'C1_2']
	);
	assert.equal(ordered.find((z) => z.name === 'S7.4B')?.hasRepeats, true);
	assert.equal(ordered.find((z) => z.name === 'C1_1')?.hasRepeats, false);
});

test('collectExistingBlockSystemPairs lists full pairs first, deduplicates CI, and ignores untagged tops', () => {
	const pairs = collectExistingBlockSystemPairs({
		wellTops: [
			{ name: 'Overburden', depth: 900, fault_block: null, pressure_system: null },
			{ name: 'Sand-A', depth: 1000, fault_block: 'Block-North', pressure_system: 'Upper' },
			{ name: 'Sand-A2', depth: 1030, fault_block: 'block-north', pressure_system: 'upper' },
			{ name: 'Seal', depth: 1060, fault_block: 'Block-North', pressure_system: null }
		],
		projectWells: [
			{
				name: 'W2',
				formation_tops: [
					{ name: 'Sand-A', depth: 1020, fault_block: 'Block-South', pressure_system: 'Upper' },
					{ name: 'Deep', depth: 1300, fault_block: null, pressure_system: 'Deep-Sys' }
				]
			}
		]
	});

	assert.deepEqual(
		pairs.map((p) => ({
			label: p.label,
			fault_block: p.fault_block,
			pressure_system: p.pressure_system,
			count: p.count
		})),
		[
			{ label: 'Block-North · Upper', fault_block: 'Block-North', pressure_system: 'Upper', count: 2 },
			{ label: 'Block-South · Upper', fault_block: 'Block-South', pressure_system: 'Upper', count: 1 },
			{ label: 'Block-North', fault_block: 'Block-North', pressure_system: null, count: 1 },
			{ label: 'Deep-Sys', fault_block: null, pressure_system: 'Deep-Sys', count: 1 }
		]
	);
});

test('applyBulkTopAssignment supports partial updates, selected subsets, assign-all, and clearing', () => {
	const initial = [
		{ name: 'Overburden', depth: 900, fault_block: null, pressure_system: null },
		{ name: 'Sand-A1', depth: 1000, fault_block: null, pressure_system: null },
		{ name: 'Sand-A2', depth: 1040, fault_block: null, pressure_system: null },
		{ name: 'Sand-B1', depth: 1120, fault_block: null, pressure_system: null }
	];

	// 1. Empty selection -> Assign Block to ALL rows without touching pressure_system
	const step1 = applyBulkTopAssignment(initial, new Set(), {
		faultBlock: 'Block-North',
		updateBlock: true,
		updateSystem: false
	});
	assert.equal(step1.updatedCount, 4);
	assert.equal(
		step1.tops.every((t) => t.fault_block === 'Block-North' && t.pressure_system === null),
		true
	);

	// 2. Selected indices [1, 2] -> Assign Pressure System only, preserving fault_block
	const step2 = applyBulkTopAssignment(step1.tops, new Set([1, 2]), {
		pressureSystem: 'Upper-Sys',
		updateBlock: false,
		updateSystem: true
	});
	assert.equal(step2.updatedCount, 2);
	assert.deepEqual(step2.touchedZones, ['Sand-A1', 'Sand-A2']);
	assert.equal(step2.tops[0].pressure_system, null);
	assert.equal(step2.tops[1].fault_block, 'Block-North');
	assert.equal(step2.tops[1].pressure_system, 'Upper-Sys');
	assert.equal(step2.tops[2].pressure_system, 'Upper-Sys');
	assert.equal(step2.tops[3].pressure_system, null);

	// 3. Clear both tags on Overburden (index 0)
	const step3 = applyBulkTopAssignment(step2.tops, new Set([0]), {
		faultBlock: null,
		pressureSystem: null,
		updateBlock: true,
		updateSystem: true
	});
	assert.equal(step3.updatedCount, 1);
	assert.equal(step3.tops[0].fault_block, null);
	assert.equal(step3.tops[0].pressure_system, null);
	assert.equal(step3.tops[1].fault_block, 'Block-North');
});
