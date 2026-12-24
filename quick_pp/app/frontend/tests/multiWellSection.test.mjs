import assert from 'node:assert/strict';
import test from 'node:test';
import {
	applyHighResSliceToWell,
	buildCorrelationGeometry,
	buildFluidContactSpans,
	buildSectionIndexMapGeometry,
	computeCardinalOrientation,
	computeFaultBlockSpans,
	computeInterWellGaps,
	computeWellDeviationBadge,
	DEFAULT_SECTION_WELL_CAP,
	isDepthInIntervals,
	isWindowCovered,
	layoutDeconflictedTopLabels,
	loadSavedSectionWells,
	mapLinearX,
	mapLogX,
	planHighResViewportSlice,
	presetForMultiWellStep,
	resolveExportPlotHeight,
	resolveInitialSectionWells,
	resolveWellDatumOffset,
	resolveWellZoneIntervals,
	rhobScaleBounds,
	saveSectionWells
} from '../src/lib/utils/multiWellSection.ts';

function makeMemoryStorage() {
	const store = new Map();
	return {
		getItem: (k) => (store.has(k) ? store.get(k) : null),
		setItem: (k, v) => {
			store.set(k, String(v));
		}
	};
}

test('resolveInitialSectionWells caps default wells and honors recently saved user selection', () => {
	const wells = Array.from({ length: 10 }, (_, i) => ({
		name: `W-${i + 1}`,
		survey_count: i >= 2 ? 15 : 0,
		curves: i >= 4 ? ['GR', 'PHIT', 'SWT', 'PERM_TRANS', 'SHF'] : ['GR'],
		core_sample_count: i === 7 || i === 8 ? 20 : 0,
		formation_top_count: 4
	}));

	// No saved selection -> default cap of 5 prioritizing TVD + evaluated + core wells
	const initial = resolveInitialSectionWells(wells, null, DEFAULT_SECTION_WELL_CAP);
	assert.equal(initial.length, 5);
	assert.ok(initial.includes('W-8'));
	assert.ok(initial.includes('W-9'));
	assert.ok(!initial.includes('W-1')); // no TVD, no eval

	// Persisted recent selection -> strictly honored (including order and > cap count)
	const storage = makeMemoryStorage();
	saveSectionWells(42, ['W-2', 'W-10', 'W-1', 'W-5', 'W-6', 'W-7'], storage);
	const saved = loadSavedSectionWells(42, storage);
	const honored = resolveInitialSectionWells(wells, saved, DEFAULT_SECTION_WELL_CAP);
	assert.deepEqual(honored, ['W-2', 'W-10', 'W-1', 'W-5', 'W-6', 'W-7']);

	// Deleted wells in saved selection are filtered out safely
	const filteredHonored = resolveInitialSectionWells(
		wells.slice(0, 5),
		['W-99', 'W-3', 'W-1'],
		DEFAULT_SECTION_WELL_CAP
	);
	assert.deepEqual(filteredHonored, ['W-3', 'W-1']);
});

test('presetForMultiWellStep maps workflow steps to industry-standard track templates', () => {
	assert.equal(presetForMultiWellStep('inventory'), 'geological');
	assert.equal(presetForMultiWellStep('qaqc'), 'qaqc');
	assert.equal(presetForMultiWellStep('rock-typing'), 'reservoir');
	assert.equal(presetForMultiWellStep('perm-transform'), 'reservoir');
	assert.equal(presetForMultiWellStep('rt-classifier'), 'reservoir');
	assert.equal(presetForMultiWellStep('ml-training'), 'reservoir');
	assert.equal(presetForMultiWellStep('shf'), 'fluid');
	assert.equal(presetForMultiWellStep('swirr-corr'), 'fluid');
});

test('resolveWellZoneIntervals isolates non-contiguous zones without bounding-box leakage', () => {
	const well = {
		well_name: 'W-1',
		has_tvd: true,
		min_tvd: 2000,
		max_tvd: 2500,
		top_reservoir_tvd: 2050,
		cum_hcpv: 2.1,
		contacts: [],
		tops: [
			{ name: 'ZoneA', depth: 2050, tvd: 2050 },
			{ name: 'ZoneB', depth: 2150, tvd: 2150 },
			{ name: 'ZoneC', depth: 2250, tvd: 2250 },
			{ name: 'ZoneD', depth: 2350, tvd: 2350 }
		],
		depths: [],
		tvd: [],
		zones: []
	};

	const intervals = resolveWellZoneIntervals(well, ['ZoneA', 'ZoneD'], true);
	assert.equal(intervals.length, 2);
	assert.deepEqual(
		intervals.map((iv) => [iv.zone, iv.top, iv.base]),
		[
			['ZoneA', 2050, 2150],
			['ZoneD', 2350, 2500]
		]
	);

	// Inside ZoneA and ZoneD -> true; inside skipped ZoneB/ZoneC -> false
	assert.equal(isDepthInIntervals(2100, intervals), true);
	assert.equal(isDepthInIntervals(2200, intervals), false);
	assert.equal(isDepthInIntervals(2300, intervals), false);
	assert.equal(isDepthInIntervals(2400, intervals), true);
});

test('resolveWellDatumOffset honestly flags missing TVDSS, Top, or FWL without silent fallback', () => {
	const wellNoTvd = {
		well_name: 'MD-Only',
		has_tvd: false,
		min_tvd: null,
		max_tvd: null,
		top_reservoir_tvd: null,
		cum_hcpv: 0,
		contacts: [],
		tops: [{ name: 'Tarbert', depth: 2100, tvd: null }],
		depths: [2000, 2200],
		tvd: [null, null],
		zones: ['Tarbert', 'Tarbert']
	};
	const structRes = resolveWellDatumOffset(wellNoTvd, 'structural', '', null, true);
	assert.equal(structRes.missingDatum, true);
	assert.equal(structRes.offset, null);

	const mdRes = resolveWellDatumOffset(wellNoTvd, 'md', '', null, false);
	assert.equal(mdRes.missingDatum, false);
	assert.equal(mdRes.offset, 0);

	// Missing flattening top must report missingDatum rather than substituting top_reservoir_tvd
	const wellTvd = {
		...wellNoTvd,
		well_name: 'TVD-Well',
		has_tvd: true,
		min_tvd: 2000,
		max_tvd: 2200,
		top_reservoir_tvd: 2050,
		tops: [{ name: 'Tarbert', depth: 2100, tvd: 2080 }],
		contacts: [{ type: 'FWL', name: 'FWL', depth: 2180, tvd: 2160 }],
		tvd: [2000, 2200]
	};
	const missingTop = resolveWellDatumOffset(wellTvd, 'flattened-top', 'Statfjord', 2160, true);
	assert.equal(missingTop.missingDatum, true);
	assert.equal(missingTop.reason, 'No Statfjord');

	const hitTop = resolveWellDatumOffset(wellTvd, 'flattened-top', 'Tarbert', 2160, true);
	assert.equal(hitTop.missingDatum, false);
	assert.equal(hitTop.offset, 2080);

	const hitFwl = resolveWellDatumOffset(wellTvd, 'flattened-fwl', '', 2155, true);
	assert.equal(hitFwl.missingDatum, false);
	assert.equal(hitFwl.offset, 2160);
});

test('buildCorrelationGeometry links matching tops and breaks cleanly across sealing fault blocks', () => {
	const makeWell = (name, block, t1, t2) => ({
		well_name: name,
		has_tvd: true,
		min_tvd: 2000,
		max_tvd: 2400,
		top_reservoir_tvd: t1,
		cum_hcpv: 1,
		contacts: [],
		tops: [
			{ name: 'Tarbert', depth: t1, tvd: t1, fault_block: block },
			{ name: 'Ness', depth: t2, tvd: t2, fault_block: block }
		],
		depths: [],
		tvd: [],
		zones: []
	});

	const wells = [
		makeWell('W1', 'Block A', 2050, 2150),
		makeWell('W2', 'Block A', 2080, 2190),
		makeWell('W3', 'Block B', 2220, 2320)
	];
	const offsets = new Map([
		['W1', { offset: 0, missingDatum: false, reason: null }],
		['W2', { offset: 0, missingDatum: false, reason: null }],
		['W3', { offset: 0, missingDatum: false, reason: null }]
	]);

	const spans = computeFaultBlockSpans(wells);
	assert.equal(spans.length, 2);
	assert.equal(spans[0].label, 'Block A');
	assert.equal(spans[0].wellCount, 2);
	assert.equal(spans[1].label, 'Block B');

	const geom = buildCorrelationGeometry(wells, offsets, true, true);
	// W1-W2 connected (2 tops, 1 stratigraphic polygon), W2-W3 separated by fault break!
	assert.equal(geom.links.length, 2);
	assert.equal(geom.polygons.length, 1);
	assert.deepEqual(geom.faultBreakAfterIndices, [1]);
});

test('mapLinearX and mapLogX map petrophysical track values accurately', () => {
	assert.equal(mapLinearX(75, 0, 150, 100, 100), 150);
	// Reversed scale (e.g. NPHI 0.45 -> -0.15)
	assert.ok(Math.abs(mapLinearX(0.15, 0.45, -0.15, 0, 100) - 50) < 1e-6);
	// Log scale (RT 0.2..2000, geometric midpoint = 20)
	assert.ok(Math.abs(mapLogX(20, 0.2, 2000, 0, 100) - 50) < 1e-6);
});

test('planHighResViewportSlice plans overscanned per-well windows and avoids redundant refetches', () => {
	const makeDownsampledWell = (name, minTvd, maxTvd) => ({
		well_name: name,
		has_tvd: true,
		is_downsampled: true,
		raw_row_count: 15000,
		returned_row_count: 100,
		min_tvd: minTvd,
		max_tvd: maxTvd,
		top_reservoir_tvd: minTvd + 100,
		cum_hcpv: 2.5,
		contacts: [],
		tops: [],
		depths: Array.from({ length: 100 }, (_, i) => minTvd + i * ((maxTvd - minTvd) / 99)),
		tvd: Array.from({ length: 100 }, (_, i) => minTvd + i * ((maxTvd - minTvd) / 99)),
		zones: Array.from({ length: 100 }, () => 'Brent')
	});

	const wDown = makeDownsampledWell('2-5-3', 1000, 4000);
	const wNative = { ...makeDownsampledWell('2-5-1', 1000, 4000), is_downsampled: false };

	// Flattened-top offsets: W1 shifted by 2000, W2 shifted by 2200
	const offsets = new Map([
		['2-5-3', { offset: 2000, missingDatum: false, reason: null }],
		['2-5-1', { offset: 2200, missingDatum: false, reason: null }]
	]);

	const bucketKey = '5|geological|total||md';
	const plan = planHighResViewportSlice({
		orderedWells: [wDown, wNative],
		datumOffsets: offsets,
		yDomain: [-50, 150], // 200m visible window -> 2-5-3 native TVD [1950, 2150], ±50m overscan -> [1900, 2200]
		useTvd: true,
		bucketKey,
		existingSlices: new Map(),
		minTargetPoints: 750,
		overscanFrac: 0.25
	});

	assert.deepEqual(plan.wellNames, ['2-5-3']);
	assert.deepEqual(plan.perWellWindows['2-5-3'], [1900, 2200]);
	assert.equal(plan.axis, 'tvd');

	// Once cached with a native Tier-2 slice covering [1900, 2200], small pan inside [1920, 2180] needs 0 refetches!
	const slices = new Map([
		[
			'2-5-3',
			{
				bucketKey,
				axis: 'tvd',
				window: [1900, 2200],
				well: { ...wDown, is_downsampled: false, returned_row_count: 899 }
			}
		]
	]);
	assert.equal(isWindowCovered(1920, 2180, [1900, 2200]), true);
	assert.equal(isWindowCovered(1850, 2100, [1900, 2200]), false);

	const planAfter = planHighResViewportSlice({
		orderedWells: [wDown, wNative],
		datumOffsets: offsets,
		yDomain: [-30, 170], // TVD [1970, 2170] inside [1900, 2200]
		useTvd: true,
		bucketKey,
		existingSlices: slices
	});
	assert.deepEqual(planAfter.wellNames, []);

	// Overlay preserves full-well structural bounds from Tier-1 while swapping in native Tier-2 arrays
	const merged = applyHighResSliceToWell(
		wDown,
		slices.get('2-5-3'),
		bucketKey,
		'tvd',
		1970,
		2170
	);
	assert.equal(merged.activeTier, 'native');
	assert.equal(merged.well.min_tvd, 1000);
	assert.equal(merged.well.max_tvd, 4000);
	assert.equal(merged.well.returned_row_count, 899);
});

test('planHighResViewportSlice does not loop when a cached Tier-2 slice remains downsampled with sparse visible samples', () => {
	const wDown = {
		well_name: '2-5-13',
		has_tvd: true,
		is_downsampled: true,
		raw_row_count: 15000,
		returned_row_count: 120,
		min_tvd: 3575,
		max_tvd: 4800,
		top_reservoir_tvd: 3600,
		cum_hcpv: 1.9,
		contacts: [],
		tops: [],
		depths: Array.from({ length: 120 }, (_, i) => 3575 + i * 10),
		tvd: Array.from({ length: 120 }, (_, i) => 3575 + i * 10),
		zones: Array.from({ length: 120 }, () => 'Brent')
	};
	const offsets = new Map([['2-5-13', { offset: 0, missingDatum: false, reason: null }]]);
	const bucketKey = '10|fluid|total||md';

	// Initial viewport [3017.5, 3688.0] (span 670.5m, overscan ±167.625m -> [2849.88, 3855.63])
	const firstPlan = planHighResViewportSlice({
		orderedWells: [wDown],
		datumOffsets: offsets,
		yDomain: [3017.5, 3688.0],
		useTvd: true,
		bucketKey,
		existingSlices: new Map(),
		minTargetPoints: 750,
		overscanFrac: 0.25
	});
	assert.deepEqual(firstPlan.wellNames, ['2-5-13']);
	const fetchedWin = firstPlan.perWellWindows['2-5-13'];

	// Backend returns a still-downsampled slice whose visible portion [3575..3688] has < 750 points
	const downsampledSlice = new Map([
		[
			'2-5-13',
			{
				bucketKey,
				axis: 'tvd',
				window: fetchedWin,
				well: {
					...wDown,
					is_downsampled: true,
					returned_row_count: 400,
					depths: Array.from({ length: 400 }, (_, i) => 3575 + i * 0.7),
					tvd: Array.from({ length: 400 }, (_, i) => 3575 + i * 0.7)
				}
			}
		]
	]);

	// Re-planning on the exact same viewport must NOT refetch (prevents infinite loop)
	const sameViewportPlan = planHighResViewportSlice({
		orderedWells: [wDown],
		datumOffsets: offsets,
		yDomain: [3017.5, 3688.0],
		useTvd: true,
		bucketKey,
		existingSlices: downsampledSlice,
		minTargetPoints: 750,
		overscanFrac: 0.25
	});
	assert.deepEqual(sameViewportPlan.wellNames, []);

	// Zooming IN significantly (>25% narrower) inside the cached downsampled slice DOES refine
	const zoomedInPlan = planHighResViewportSlice({
		orderedWells: [wDown],
		datumOffsets: offsets,
		yDomain: [3575, 3688],
		useTvd: true,
		bucketKey,
		existingSlices: downsampledSlice,
		minTargetPoints: 750,
		overscanFrac: 0.25
	});
	assert.deepEqual(zoomedInPlan.wellNames, ['2-5-13']);
});

test('rhobScaleBounds switches cleanly between Limestone (1.95-2.95) and Sandstone (1.85-2.85) scales', () => {
	const ls = rhobScaleBounds('1.95-2.95');
	assert.equal(ls.min, 1.95);
	assert.equal(ls.max, 2.95);
	assert.equal(ls.leftText, '1.95');
	assert.equal(ls.rightText, '2.95');

	const ss = rhobScaleBounds('1.85-2.85');
	assert.equal(ss.min, 1.85);
	assert.equal(ss.max, 2.85);
	assert.equal(ss.leftText, '1.85');
	assert.equal(ss.rightText, '2.85');
});

test('computeWellDeviationBadge flags high-angle and horizontal wells while staying quiet on vertical wells', () => {
	const vertical = {
		well_name: '2-5-1',
		has_tvd: true,
		depths: [2000, 2500, 3000],
		tvd: [1998, 2497, 2995]
	};
	assert.equal(computeWellDeviationBadge(vertical), null);

	const deviated = {
		well_name: '2-5-H2',
		has_tvd: true,
		depths: [2000, 2750, 3500],
		tvd: [2000, 2500, 3000] // ratio = 1.5 -> acos(1/1.5) = ~48 deg
	};
	const devBadge = computeWellDeviationBadge(deviated);
	assert.ok(devBadge);
	assert.equal(devBadge.approxIncDeg, 48);
	assert.match(devBadge.label, /^DEV 48°$/);

	const horizontal = {
		well_name: '2-5-H20',
		has_tvd: true,
		depths: [2000, 3500],
		tvd: [2000, 2500] // ratio = 3.0 -> ~71 deg
	};
	const hzBadge = computeWellDeviationBadge(horizontal);
	assert.ok(hzBadge);
	assert.match(hzBadge.label, /^HZ ~71°$/);
});

test('computeInterWellGaps scales proportional gutters by XY distance and formats metric/imperial units', () => {
	const wells = [
		{ surface_x: 0, surface_y: 0 },
		{ surface_x: 500, surface_y: 0 }, // 500 m
		{ surface_x: 2500, surface_y: 0 } // 2000 m
	];
	const eq = computeInterWellGaps(wells, 'equal', 32, 'm');
	assert.equal(eq.gaps.length, 2);
	assert.equal(eq.gaps[0].gutterPx, 32);
	assert.equal(eq.gaps[1].gutterPx, 32);
	assert.equal(eq.gaps[0].distanceLabel, '500 m');
	assert.equal(eq.gaps[1].distanceLabel, '2.00 km');
	assert.equal(eq.totalDistanceMeters, 2500);

	const prop = computeInterWellGaps(wells, 'proportional', 32, 'ft', 24, 148);
	assert.ok(prop.gaps[1].gutterPx > prop.gaps[0].gutterPx);
	assert.equal(prop.gaps[1].gutterPx, 148);
	assert.match(prop.gaps[0].distanceLabel ?? '', /ft$/);
	assert.match(prop.gaps[1].distanceLabel ?? '', /mi$/);
});

test('layoutDeconflictedTopLabels separates crowded tops while preserving stratigraphic order and bounds', () => {
	const crowded = [
		{ id: 't1', yPx: 100, label: 'Tarbert', color: '#16A34A' },
		{ id: 't2', yPx: 102, label: 'Ness', color: '#9333EA' },
		{ id: 't3', yPx: 104, label: 'Etive', color: '#059669' },
		{ id: 't4', yPx: 107, label: 'Rannoch', color: '#DB2777' }
	];
	const laid = layoutDeconflictedTopLabels(crowded, 10.5, 14, 300);
	assert.equal(laid.length, 4);
	for (let i = 1; i < laid.length; i++) {
		assert.ok(laid[i].labelYPx - laid[i - 1].labelYPx >= 10.49);
	}
	assert.equal(laid[0].needsLeader, false);
	assert.equal(laid[3].needsLeader, true);
});

test('buildFluidContactSpans links contiguous same-FWL wells across gutters and breaks cleanly at faults', () => {
	const makeW = (name) => ({ well_name: name, has_tvd: true });
	const wells = [makeW('W1'), makeW('W2'), makeW('W3'), makeW('W4')];
	const offsets = new Map(wells.map((w) => [w.well_name, { offset: 0, missingDatum: false, reason: null }]));
	const fwlMap = new Map([
		['W1', 3100],
		['W2', 3100.2],
		['W3', 3100],
		['W4', 3250]
	]);
	const gocMap = new Map([
		['W1', 2950],
		['W2', 2950],
		['W3', null],
		['W4', null]
	]);
	// Sealing fault between index 1 (W2) and index 2 (W3)
	const spans = buildFluidContactSpans(wells, offsets, fwlMap, gocMap, [1], true);
	const fwlSpans = spans.filter((s) => s.type === 'FWL');
	const gocSpans = spans.filter((s) => s.type === 'GOC');
	assert.equal(fwlSpans.length, 3); // [W1..W2], [W3], [W4]
	assert.deepEqual(
		fwlSpans.map((s) => [s.startWellIdx, s.endWellIdx]),
		[
			[0, 1],
			[2, 2],
			[3, 3]
		]
	);
	assert.equal(gocSpans.length, 1);
	assert.deepEqual([gocSpans[0].startWellIdx, gocSpans[0].endWellIdx], [0, 1]);
});

test('buildSectionIndexMapGeometry projects field wells, A-A traverse, cardinal orientation, and scale bar', () => {
	assert.equal(computeCardinalOrientation(0, 0, 1000, 1000), 'SW → NE');
	assert.equal(computeCardinalOrientation(0, 0, 1000, 0), 'W → E');

	const geom = buildSectionIndexMapGeometry(
		[
			{ name: 'W1', surface_x: 0, surface_y: 0 },
			{ name: 'W2', surface_x: 1000, surface_y: 500 },
			{ name: 'W3', surface_x: 2000, surface_y: 2000 },
			{ name: 'W-OFF', surface_x: 500, surface_y: 1800 }
		],
		['W1', 'W2', 'W3'],
		160,
		72,
		'm'
	);
	assert.ok(geom);
	assert.equal(geom.points.length, 4);
	assert.equal(geom.traversePath.length, 3);
	assert.equal(geom.orientationLabel, 'SW → NE');
	assert.ok(geom.scaleBarPx >= 14);
	assert.ok(geom.scaleBarLabel.length > 0);
});

test('resolveExportPlotHeight expands tall structural sections cleanly for detailed and paper scales', () => {
	// 820 m (~2,700 ft) structural span on a 480 px viewport
	const screen = resolveExportPlotHeight([2850, 3670], 480, 'screen');
	const detailed = resolveExportPlotHeight([2850, 3670], 480, 'detailed');
	const s2500 = resolveExportPlotHeight([2850, 3670], 480, '1:2500');
	const s5000 = resolveExportPlotHeight([2850, 3670], 480, '1:5000');

	assert.equal(screen.plotHeightPx, 480);
	assert.ok(detailed.plotHeightPx > screen.plotHeightPx);
	assert.ok(s2500.plotHeightPx > s5000.plotHeightPx);
	assert.equal(s2500.scaleLabel, '1:2,500');
	assert.equal(s5000.scaleLabel, '1:5,000');
});
