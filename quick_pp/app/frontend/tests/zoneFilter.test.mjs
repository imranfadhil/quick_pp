import assert from 'node:assert/strict';
import test from 'node:test';
import {
	applyZoneClick,
	buildOrderedZones,
	collectTopMetadataValues,
	deriveCompartmentGroupsFromTops,
	fillGapsBetweenSelected,
	formatZoneFilterSummary,
	formatZoneFilterTooltip,
	getContiguousZoneSpans,
	getShiftPreviewSet,
	getZoneGapInfo,
	invertZoneSelection,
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
