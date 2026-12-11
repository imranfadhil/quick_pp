import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildCorrelationGeometry,
	computeFaultBlockSpans,
	DEFAULT_SECTION_WELL_CAP,
	isDepthInIntervals,
	loadSavedSectionWells,
	mapLinearX,
	mapLogX,
	presetForMultiWellStep,
	resolveInitialSectionWells,
	resolveWellDatumOffset,
	resolveWellZoneIntervals,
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
