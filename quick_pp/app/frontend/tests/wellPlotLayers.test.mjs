import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';
import {
	MAX_PINNED_LAYERS,
	WELL_PLOT_LAYERS,
	WELL_PLOT_PRESETS,
	countLayerStates,
	getContextLayerIds,
	matchActivePreset,
	parsePinnedLayers,
	resolveToolbarQuickToggles,
	togglePinnedLayer
} from '../src/lib/utils/wellPlotLayers.ts';

test('wellPlotLayers registers all expected layers including hcCorr and logBlocking', () => {
	const ids = WELL_PLOT_LAYERS.map((l) => l.id);
	assert.equal(new Set(ids).size, ids.length);
	assert.ok(ids.includes('hcCorr'));
	assert.ok(ids.includes('logBlocking'));
	assert.ok(ids.includes('envCorr'));
	assert.ok(ids.includes('dualDepth'));
	assert.ok(ids.includes('fptTrack'));
	assert.ok(ids.includes('rockFlagTrack'));
	assert.ok(ids.includes('mudGasTrack'));
	assert.ok(ids.includes('coreTies'));
	assert.ok(ids.includes('coreGhost'));

	for (const preset of WELL_PLOT_PRESETS) {
		for (const id of ids) {
			assert.equal(typeof preset.values[id], 'boolean', `preset ${preset.id} missing ${id}`);
		}
		assert.equal(preset.values.coreTies, false, `preset ${preset.id} should default coreTies off`);
		assert.equal(preset.values.coreGhost, false, `preset ${preset.id} should default coreGhost off`);
	}
});

test('parsePinnedLayers sanitizes, deduplicates, and caps pinned layer IDs', () => {
	assert.deepEqual(parsePinnedLayers(null), []);
	assert.deepEqual(parsePinnedLayers('not-json'), []);
	assert.deepEqual(parsePinnedLayers('{"a":1}'), []);
	assert.deepEqual(
		parsePinnedLayers(
			JSON.stringify(['hcCorr', 'invalid_id', 'hcCorr', 'logBlocking', 'envCorr', 'sp', 'dtc'])
		),
		['hcCorr', 'logBlocking', 'envCorr', 'sp']
	);
});

test('togglePinnedLayer pins, unpins, and enforces MAX_PINNED_LAYERS cap', () => {
	let state = togglePinnedLayer([], 'hcCorr');
	assert.equal(state.limitReached, false);
	assert.deepEqual(state.pinned, ['hcCorr']);

	state = togglePinnedLayer(state.pinned, 'logBlocking');
	state = togglePinnedLayer(state.pinned, 'envCorr');
	state = togglePinnedLayer(state.pinned, 'dtc');
	assert.equal(state.pinned.length, MAX_PINNED_LAYERS);

	// 5th pin should be rejected without mutating existing pins
	const blocked = togglePinnedLayer(state.pinned, 'sp');
	assert.equal(blocked.limitReached, true);
	assert.deepEqual(blocked.pinned, state.pinned);

	// Unpinning succeeds and frees a slot
	const unpinned = togglePinnedLayer(state.pinned, 'logBlocking');
	assert.equal(unpinned.limitReached, false);
	assert.deepEqual(unpinned.pinned, ['hcCorr', 'envCorr', 'dtc']);
});

test('resolveToolbarQuickToggles prioritizes pinned layers and tops up with context-aware layers', () => {
	const available = {
		dualDepth: true,
		envCorr: true,
		hcCorr: true,
		enhancedLogs: true,
		logBlocking: true,
		fluidInPore: true,
		contacts: true,
		fptTrack: true,
		fptContacts: true,
		sp: true
	};

	// 0 pinned in litho-poro -> top 2 context-aware layers (hcCorr, fluidInPore)
	const lithoAuto = resolveToolbarQuickToggles({
		pinned: [],
		available,
		scope: 'single-well',
		singleWellStep: 'litho-poro',
		multiWellStep: 'inventory'
	});
	assert.deepEqual(
		lithoAuto.map((t) => [t.layer.id, t.source]),
		[
			['hcCorr', 'context'],
			['fluidInPore', 'context']
		]
	);

	// 0 pinned in ressum -> logBlocking + contacts
	const ressumAuto = resolveToolbarQuickToggles({
		pinned: [],
		available,
		scope: 'single-well',
		singleWellStep: 'ressum',
		multiWellStep: 'inventory'
	});
	assert.deepEqual(
		ressumAuto.map((t) => [t.layer.id, t.source]),
		[
			['logBlocking', 'context'],
			['contacts', 'context']
		]
	);

	// 1 pinned (envCorr) in litho-poro -> 1 pinned + 1 context (hcCorr)
	const mixed = resolveToolbarQuickToggles({
		pinned: ['envCorr'],
		available,
		scope: 'single-well',
		singleWellStep: 'litho-poro',
		multiWellStep: 'inventory'
	});
	assert.deepEqual(
		mixed.map((t) => [t.layer.id, t.source]),
		[
			['envCorr', 'pinned'],
			['hcCorr', 'context']
		]
	);

	// 1 pinned that matches first context item (hcCorr) -> deduplicated, tops up with fluidInPore
	const deduped = resolveToolbarQuickToggles({
		pinned: ['hcCorr'],
		available,
		scope: 'single-well',
		singleWellStep: 'litho-poro',
		multiWellStep: 'inventory'
	});
	assert.deepEqual(
		deduped.map((t) => [t.layer.id, t.source]),
		[
			['hcCorr', 'pinned'],
			['fluidInPore', 'context']
		]
	);

	// 3 available pinned items -> shows all 3 pinned, no extra context clutter
	const threePinned = resolveToolbarQuickToggles({
		pinned: ['hcCorr', 'logBlocking', 'envCorr'],
		available,
		scope: 'single-well',
		singleWellStep: 'ressum',
		multiWellStep: 'inventory'
	});
	assert.deepEqual(
		threePinned.map((t) => [t.layer.id, t.source]),
		[
			['hcCorr', 'pinned'],
			['logBlocking', 'pinned'],
			['envCorr', 'pinned']
		]
	);

	// Multi-well FPT step prioritizes fptTrack + fptContacts
	assert.deepEqual(getContextLayerIds('multi-well', 'ancillary', 'fpt').slice(0, 2), [
		'fptTrack',
		'fptContacts'
	]);

	// Single-well Core & Pc Prep (scal) prioritizes coreTies + coreGhost when available
	assert.deepEqual(getContextLayerIds('single-well', 'scal', 'inventory').slice(0, 2), [
		'coreTies',
		'coreGhost'
	]);
});

test('countLayerStates and matchActivePreset evaluate only available layers', () => {
	const available = {
		dualDepth: true,
		fluidInPore: true,
		logBlocking: true,
		contacts: true,
		envCorr: false
	};
	const values = {
		dualDepth: true,
		fluidInPore: true,
		logBlocking: true,
		contacts: true,
		envCorr: true // unavailable -> ignored
	};
	assert.deepEqual(countLayerStates(available, values), { activeCount: 4, availableCount: 4 });
	assert.equal(matchActivePreset(available, values), 'upscaling');

	// Turning logBlocking off matches 'standard'
	assert.equal(matchActivePreset(available, { ...values, logBlocking: false }), 'standard');
});

test('LogTrackCanvas SSR renders Layers control, context-aware HC/Blocked toggles, and gates blocked/HC readouts', async () => {
	const previousCancelAnimationFrame = globalThis.cancelAnimationFrame;
	globalThis.cancelAnimationFrame = () => {};
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom',
		plugins: [
			{
				name: 'enable-inspection-for-layers-test',
				enforce: 'pre',
				transform(code, id) {
					if (!id.endsWith('LogTrackCanvas.svelte')) return;
					return code.replace(
						'let showInspectionLine = $state(false);',
						'let showInspectionLine = $state(true);'
					);
				}
			}
		]
	});

	try {
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
		const { default: LogTrackCanvas } = await server.ssrLoadModule(
			'/src/lib/components/workbench/LogTrackCanvas.svelte'
		);
		const { render } = await server.ssrLoadModule('svelte/server');

		wellData.curves = {
			DEPT: [1000, 1050, 1100],
			TVDSS: [800, 840, 880],
			GR: [45, 60, 55],
			RHOB: [2.2, 2.25, 2.3],
			NPHI: [0.22, 0.2, 0.18],
			RHOB_HC: [2.35, 2.38, 2.3],
			NPHI_HC: [0.26, 0.25, 0.18],
			PHIT: [0.22, 0.2, 0.18],
			PHIT_BLK: [0.21, 0.21, 0.19],
			PERM: [100, 80, 60],
			PERM_BLK: [90, 90, 65],
			SWT: [0.35, 0.4, 0.6],
			SWT_BLK: [0.38, 0.38, 0.58]
		};
		workbench.cursorDepth = 1050;
		workbench.lithoParams.enableHcCorrection = true;

		// In litho-poro step, HC Corr and Fluid surface as context-aware quick toggles
		workbench.scope = 'single-well';
		workbench.singleWellStep = 'litho-poro';
		const lithoHtml = render(LogTrackCanvas).body;
		assert.match(lithoHtml, />Layers</);
		assert.match(lithoHtml, />HC Corr</);
		assert.match(lithoHtml, />Fluid</);

		// Blocked step-log readouts render in Track 5, Track 6, and Track 8 when showLogBlocking is on
		assert.match(lithoHtml, /PHIT_BLK[\s\S]*?0\.210/);
		assert.match(lithoHtml, /PERM_BLK[\s\S]*?90/);
		assert.match(lithoHtml, /SWT_BLK[\s\S]*?0\.380/);

		// Switching to ressum step surfaces Blocked as a context-aware quick toggle
		workbench.singleWellStep = 'ressum';
		const ressumHtml = render(LogTrackCanvas).body;
		assert.match(ressumHtml, />Blocked</);

		// Core ties default to OFF even when saved tie-points exist, and surface as a quick toggle in scal
		wellData.coreTiePoints = [{ coreDepth: 1020, logDepth: 1025 }];
		wellData.coreShiftMode = 'tie-points';
		workbench.singleWellStep = 'scal';
		const scalDefaultHtml = render(LogTrackCanvas).body;
		assert.match(scalDefaultHtml, />Core Ties</);
		assert.doesNotMatch(scalDefaultHtml, />T#1</);

		// Turning Core Ties ON renders the tie overlay across any step
		workbench.coreTiePick = { ...workbench.coreTiePick, showTieOverlay: true };
		workbench.singleWellStep = 'ancillary';
		const tiesOnHtml = render(LogTrackCanvas).body;
		assert.match(tiesOnHtml, />T#1</);
		assert.match(tiesOnHtml, />C#1</);
	} finally {
		await server.close();
		globalThis.cancelAnimationFrame = previousCancelAnimationFrame;
	}
});
