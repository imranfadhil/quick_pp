import assert from 'node:assert/strict';
import test, { after, before, beforeEach } from 'node:test';
import { createViteTestServer, resetSsrModules } from './_viteHelper.mjs';

const STATE_URLS = [
	'/src/lib/state/viewportState.svelte.ts',
	'/src/lib/state/depthDisplay.svelte.ts',
	'/src/lib/state/projectParams.svelte.ts',
	'/src/lib/state/demoSession.svelte.ts',
	'/src/lib/state/wellData.svelte.ts',
	'/src/lib/state/workbench.svelte.ts',
	'/src/lib/state/crossplotInputs.ts',
	'/src/lib/state/layoutActions.ts'
];

let server;
before(async () => {
	server = await createViteTestServer();
});
after(async () => {
	await server?.close();
});
beforeEach(() => {
	resetSsrModules(server, STATE_URLS);
});

test('viewportState enforces well bounds, anchored zoom, clamped pan, and history undo', async () => {
	const { viewportState } = await server.ssrLoadModule('/src/lib/state/viewportState.svelte.ts');

	viewportState.setWellBounds(1000, 2000);
	assert.equal(viewportState.visibleSpan, 1000);
	assert.equal(viewportState.isZoomed, false);

	// Zoom in 0.5x around 1500m -> [1250, 1750]
	viewportState.zoomByFactor(0.5, 1500);
	assert.equal(viewportState.depthMin, 1250);
	assert.equal(viewportState.depthMax, 1750);
	assert.equal(viewportState.visibleSpan, 500);
	assert.equal(viewportState.isZoomed, true);

	// Pan down beyond bottom bound clamps cleanly to [1500, 2000]
	viewportState.panByDelta(600);
	assert.equal(viewportState.depthMin, 1500);
	assert.equal(viewportState.depthMax, 2000);

	// Undo restores previous window before zoom
	assert.equal(viewportState.stepBackZoom(), true);
	assert.equal(viewportState.depthMin, 1000);
	assert.equal(viewportState.depthMax, 2000);
	assert.equal(viewportState.stepBackZoom(), false);

	// Non-finite inputs are ignored cleanly
	viewportState.setCursor(Number.NaN, 1400);
	assert.equal(viewportState.cursorMd, null);
	assert.equal(viewportState.cursorTvdss, 1400);

	viewportState.setDepthDomain('TVDSS');
	viewportState.setTrackPixelHeight(1200.4);
	assert.equal(viewportState.depthDomain, 'TVDSS');
	assert.equal(viewportState.trackPixelHeight, 1200);
});

test('projectParams resolves zone keys with exact > bundle > superset > fallback_all priority', async () => {
	const {
		normZones,
		zoneSelectionKey,
		zoneSelectionLabel,
		resolveMatchingProjectParamsEntry,
		isProjectParamModuleKey
	} = await server.ssrLoadModule('/src/lib/state/projectParams.svelte.ts');

	assert.equal(isProjectParamModuleKey('shf'), true);
	assert.equal(isProjectParamModuleKey('not-a-module'), false);
	assert.deepEqual(normZones([' Ness ', 'Tarbert', 'Ness', '']), ['Ness', 'Tarbert']);
	assert.equal(zoneSelectionKey(['Ness', 'Tarbert']), 'zone:Ness+Tarbert');
	assert.equal(zoneSelectionKey([]), 'all');
	assert.equal(zoneSelectionLabel([]), 'All zones');
	assert.equal(zoneSelectionLabel(['Tarbert']), 'Zone Tarbert');
	assert.equal(zoneSelectionLabel(['Tarbert', 'Ness']), 'Zones Ness + Tarbert');

	const modMap = {
		all: {
			params: { modelType: 'leverett_j' },
			selection: { zones: null, well_names: null },
			label: 'All zones',
			saved_at: '2026-01-01T00:00:00Z'
		},
		'zone:Ness+Tarbert': {
			params: { modelType: 'choo' },
			selection: { zones: ['Ness', 'Tarbert'], well_names: ['W1'] },
			label: 'Zones Ness + Tarbert',
			saved_at: '2026-01-02T00:00:00Z'
		},
		'zone:Etive': {
			params: { modelType: 'brooks_corey' },
			selection: { zones: ['Etive'], well_names: ['W1'] },
			label: 'Zone Etive',
			saved_at: '2026-01-03T00:00:00Z'
		}
	};

	// Exact match
	const exact = resolveMatchingProjectParamsEntry(modMap, ['Etive']);
	assert.equal(exact?.matchType, 'exact');
	assert.equal(exact?.key, 'zone:Etive');

	// Bundle match: selecting 'Tarbert' matches the saved 'Ness+Tarbert' bundle
	const bundle = resolveMatchingProjectParamsEntry(modMap, ['Tarbert']);
	assert.equal(bundle?.matchType, 'bundle');
	assert.equal(bundle?.key, 'zone:Ness+Tarbert');

	// Superset match: selecting ['Etive', 'Rannoch'] overlaps saved 'Etive'
	const superset = resolveMatchingProjectParamsEntry(modMap, ['Etive', 'Rannoch']);
	assert.equal(superset?.matchType, 'superset');
	assert.equal(superset?.key, 'zone:Etive');

	// Fallback to 'all' when no zone matches
	const fallback = resolveMatchingProjectParamsEntry(modMap, ['Statfjord']);
	assert.equal(fallback?.matchType, 'fallback_all');
	assert.equal(fallback?.key, 'all');
});

test('depthDisplay, crossplotInputs, layoutActions, and demoSession state helpers behave cleanly', async () => {
	const { depthDisplay } = await server.ssrLoadModule('/src/lib/state/depthDisplay.svelte.ts');
	const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
	const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
	const { buildAvailabilityInputs } = await server.ssrLoadModule('/src/lib/state/crossplotInputs.ts');
	const { setLayoutPresetHandler, requestLayoutPreset } = await server.ssrLoadModule(
		'/src/lib/state/layoutActions.ts'
	);
	const { demoSession } = await server.ssrLoadModule('/src/lib/state/demoSession.svelte.ts');

	// depthDisplay unit toggle
	assert.equal(depthDisplay.unit, 'm');
	depthDisplay.setUnit('ft');
	assert.equal(depthDisplay.unit, 'ft');

	// buildAvailabilityInputs normalizes non-empty curve names to uppercase and reads flags
	wellData.curves = { gr: [45, 55], rhob: [2.3, 2.4], emptyCurve: [] };
	wellData.coreSamples = [{ depth: 2000, porosity: 0.2 }];
	wellData.mudGasPeaks = [];
	workbench.tsParams.enabled = true;
	const avail = buildAvailabilityInputs();
	assert.equal(avail.curves.has('GR'), true);
	assert.equal(avail.curves.has('RHOB'), true);
	assert.equal(avail.curves.has('EMPTYCURVE'), false);
	assert.deepEqual(avail.flags, { core: true, mudgas: false, tsEnabled: true });

	// layoutActions bridge dispatches registered preset handler
	const requested = [];
	setLayoutPresetHandler((key) => requested.push(key));
	requestLayoutPreset('1:4:2');
	requestLayoutPreset('__toggle-left');
	assert.deepEqual(requested, ['1:4:2', '__toggle-left']);

	// demoSession default idle label & activity tracking
	assert.equal(demoSession.idleMinutesLabel, 10);
	demoSession.recordActivity();
});
