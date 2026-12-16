import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('mergeComputedCurves and saveModuleComputed preserve COAL_FLAG and BADHOLE computed curves', async () => {
	const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: 'custom' });
	const originalFetch = globalThis.fetch;
	try {
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');

		const depths = [2000, 2001, 2002, 2003];
		wellData.curves = {
			DEPT: depths,
			DEPTH: depths,
			NPHI: [0.35, 0.20, 0.20, 0.20],
			RHOB: [1.80, 2.45, 2.45, 2.45],
			GR: [45, 60, 60, 60]
		};
		workbench.projectId = 'test-proj';
		workbench.wellId = 'test-well';

		// 1. Initial manualOverrides array exists on workbench.lithoParams
		assert.ok(Array.isArray(workbench.lithoParams.manualOverrides));

		// 2. mergeComputedCurves preserves COAL_FLAG, VCOAL, and BADHOLE
		const computed = {
			DEPTH: depths,
			VSAND: [0.0, 0.7, 0.7, 0.7],
			VCLAY: [0.0, 0.3, 0.3, 0.3],
			VCOAL: [1.0, 0.0, 0.0, 0.0],
			COAL_FLAG: [1.0, 0.0, 0.0, 0.0],
			BADHOLE: [0.0, 1.0, 0.0, 0.0],
			PHIT: [0.0, 0.15, 0.22, 0.22]
		};

		wellData.mergeComputedCurves(computed);
		assert.deepEqual(wellData.curves['COAL_FLAG'], [1.0, 0.0, 0.0, 0.0]);
		assert.deepEqual(wellData.curves['VCOAL'], [1.0, 0.0, 0.0, 0.0]);
		assert.deepEqual(wellData.curves['BADHOLE'], [0.0, 1.0, 0.0, 0.0]);
		assert.deepEqual(wellData.curves['PHIT'], [0.0, 0.15, 0.22, 0.22]);

		// 3. Mark computed and check save payload
		wellData.markModuleComputed('litho-poro', computed);
		assert.ok(wellData.hasPendingComputed('litho-poro'));

		let capturedPayload = null;
		globalThis.fetch = async (url, init) => {
			if (typeof url === 'string' && url.includes('/save_computed')) {
				const body = JSON.parse(init?.body ?? '{}');
				capturedPayload = body.curves;
				return new Response(JSON.stringify({ updated_curves: Object.keys(capturedPayload) }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			}
			return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
		};

		const saved = await wellData.saveModuleComputed('litho-poro', 'Litho & Poro Saved');
		assert.ok(saved);
		assert.ok(capturedPayload);
		assert.deepEqual(capturedPayload['COAL_FLAG'], [1.0, 0.0, 0.0, 0.0]);
		assert.deepEqual(capturedPayload['VCOAL'], [1.0, 0.0, 0.0, 0.0]);
		assert.deepEqual(capturedPayload['BADHOLE'], [0.0, 1.0, 0.0, 0.0]);
	} finally {
		globalThis.fetch = originalFetch;
		await server.close();
	}
});

test('manual overrides in lithology & porosity are isolated per well and do not leak across wells', async () => {
	const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: 'custom' });
	try {
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
		const { moduleParams } = await server.ssrLoadModule('/src/lib/state/moduleParams.svelte.ts');

		workbench.projectId = 'test-proj';
		workbench.wellId = '44-22-3';

		const overrideA = [
			{
				id: 'ov-litho-1',
				top: 2100.0,
				bottom: 2105.0,
				coalMode: 'flag',
				badholeMode: 'keep',
				enabled: true
			}
		];

		// 1. Set overrides on Well 44-22-3
		workbench.lithoParams.manualOverrides = overrideA;
		workbench.setWellLithoManualOverrides('44-22-3', overrideA);
		assert.equal(workbench.lithoParams.manualOverrides.length, 1);
		assert.equal(workbench.lithoParams.manualOverrides[0].top, 2100.0);
		assert.equal(workbench.lithoParams.manualOverrides[0].coalMode, 'flag');

		// 2. Simulate switching to Well 44-22-1 (which has no manual overrides)
		workbench.wellId = '44-22-1';
		workbench.lithoParams.manualOverrides = workbench.getWellLithoManualOverrides('44-22-1');
		assert.deepEqual(workbench.lithoParams.manualOverrides, []);

		// 3. Applying selection config on 44-22-1 with no saved overrides leaves it empty
		moduleParams.applyForCurrentSelection({});
		assert.deepEqual(workbench.lithoParams.manualOverrides, []);

		// 4. Set different overrides on Well 44-22-1
		const overrideB = [
			{
				id: 'ov-litho-2',
				top: 3200.0,
				bottom: 3220.0,
				coalMode: 'keep',
				badholeMode: 'flag',
				enabled: true
			}
		];
		workbench.lithoParams.manualOverrides = overrideB;
		workbench.setWellLithoManualOverrides('44-22-1', overrideB);

		// 5. Switch back to Well 44-22-3
		workbench.wellId = '44-22-3';
		workbench.lithoParams.manualOverrides = workbench.getWellLithoManualOverrides('44-22-3');
		assert.equal(workbench.lithoParams.manualOverrides.length, 1);
		assert.equal(workbench.lithoParams.manualOverrides[0].top, 2100.0);
		assert.equal(workbench.lithoParams.manualOverrides[0].coalMode, 'flag');

		// 6. Switch back to Well 44-22-1
		workbench.wellId = '44-22-1';
		workbench.lithoParams.manualOverrides = workbench.getWellLithoManualOverrides('44-22-1');
		assert.equal(workbench.lithoParams.manualOverrides.length, 1);
		assert.equal(workbench.lithoParams.manualOverrides[0].top, 3200.0);
		assert.equal(workbench.lithoParams.manualOverrides[0].badholeMode, 'flag');
	} finally {
		await server.close();
	}
});

test('litho manual overrides persist directly at well level and survive zone changes and hard refresh', async () => {
	const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: 'custom' });
	const originalFetch = globalThis.fetch;
	try {
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
		const { moduleParams } = await server.ssrLoadModule('/src/lib/state/moduleParams.svelte.ts');

		const persistedConfig = { module_params: {} };
		globalThis.fetch = async (url, init) => {
			const sUrl = String(url);
			const body = JSON.parse(init?.body ?? '{}');
			if (sUrl.includes('/config')) {
				Object.assign(persistedConfig, body.extra ?? {});
				return new Response(
					JSON.stringify({ saved: true, persisted: true, config: persistedConfig }),
					{ status: 200, headers: { 'Content-Type': 'application/json' } }
				);
			}
			if (sUrl.includes('/save_computed')) {
				return new Response(JSON.stringify({ saved: true }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			}
			if (sUrl.includes('/module_params')) {
				for (const e of body.entries ?? []) {
					persistedConfig.module_params[e.module] = persistedConfig.module_params[e.module] || {};
					persistedConfig.module_params[e.module][e.key] = {
						params: e.params,
						selection: e.selection,
						label: e.label,
						saved_at: new Date().toISOString()
					};
					if (e.module === 'litho-poro' && Array.isArray(e.params?.litho?.manualOverrides)) {
						persistedConfig.litho_manual_overrides = e.params.litho.manualOverrides;
					}
				}
				return new Response(
					JSON.stringify({ saved: true, persisted: true, module_params: persistedConfig.module_params }),
					{ status: 200, headers: { 'Content-Type': 'application/json' } }
				);
			}
			return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
		};

		const depths = [2000, 2100, 2200, 2300];
		wellData.curves = { DEPT: depths, DEPTH: depths, COAL_FLAG: [0, 0, 0, 0] };
		workbench.projectId = 'proj-1';
		workbench.wellId = 'Well_A';
		workbench.selectedZones = [];
		workbench.depthFilter = null;

		const ovOld = {
			id: 'ov-old',
			top: 2010,
			bottom: 2020,
			coalMode: 'flag',
			badholeMode: 'keep',
			enabled: true,
			comment: ''
		};
		workbench.lithoParams.manualOverrides = [ovOld];
		await wellData.saveWellManualOverrides('litho', [ovOld], false);
		wellData.markModuleComputed('litho-poro', { COAL_FLAG: [1, 0, 0, 0] });
		await wellData.saveModuleComputed('litho-poro', 'Saved');

		// Switch to ZoneA, add a new override + edit comment without recomputing, and save
		workbench.selectedZones = ['ZoneA'];
		const ovNew = {
			id: 'ov-new',
			top: 2150,
			bottom: 2160,
			coalMode: 'keep',
			badholeMode: 'flag',
			enabled: true,
			comment: ''
		};
		workbench.lithoParams.manualOverrides = [ovOld, ovNew];
		wellData.markModuleComputed('litho-poro', { COAL_FLAG: [1, 1, 0, 0] });
		// Edit comment with no subsequent markModuleComputed
		workbench.lithoParams.manualOverrides = [ovOld, { ...ovNew, comment: 'washout verified' }];
		await wellData.saveWellManualOverrides('litho', workbench.lithoParams.manualOverrides, false);
		await wellData.saveModuleComputed('litho-poro', 'Saved');

		// Simulate hard refresh: reset in-memory caches and zone filter, restore from persistedConfig
		workbench.selectedZones = [];
		workbench.depthFilter = null;
		workbench.wellLithoManualOverrides = {};
		workbench.lithoParams.manualOverrides = [];
		moduleParams.applyForCurrentSelection(persistedConfig);

		assert.deepEqual(
			workbench.lithoParams.manualOverrides.map((o) => o.id),
			['ov-old', 'ov-new']
		);
		assert.equal(workbench.lithoParams.manualOverrides[1].comment, 'washout verified');

		// Legacy recovery: overrides trapped only inside zone-specific module_params still restore on whole well
		const legacyConfig = {
			module_params: {
				'litho-poro': {
					well: {
						params: { litho: { manualOverrides: [ovOld] } },
						selection: { zones: null, min_depth: null, max_depth: null },
						label: 'Whole well',
						saved_at: '2026-12-01T10:00:00Z'
					},
					'zone:ZoneA': {
						params: { litho: { manualOverrides: [ovOld, ovNew] } },
						selection: { zones: ['ZoneA'], min_depth: null, max_depth: null },
						label: 'Zone ZoneA',
						saved_at: '2026-12-02T10:00:00Z'
					}
				}
			}
		};
		workbench.wellLithoManualOverrides = {};
		workbench.lithoParams.manualOverrides = [];
		moduleParams.applyForCurrentSelection(legacyConfig);
		assert.deepEqual(
			workbench.lithoParams.manualOverrides.map((o) => o.id),
			['ov-old', 'ov-new']
		);
	} finally {
		globalThis.fetch = originalFetch;
		await server.close();
	}
});

test('depth-filtered saveModuleComputed only posts evaluated depths and preserves out-of-filter rows', async () => {
	const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: 'custom' });
	const originalFetch = globalThis.fetch;
	try {
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');

		const depths = [2000, 2001, 2002, 2003];
		wellData.curves = {
			DEPT: depths,
			DEPTH: depths,
			VSAND: [Number.NaN, 0.2, 0.2, Number.NaN],
			VCLAY: [Number.NaN, 0.8, 0.8, Number.NaN]
		};
		wellData.committedBaseCurves = {
			DEPT: [...depths],
			DEPTH: [...depths],
			VSAND: [Number.NaN, 0.2, 0.2, Number.NaN],
			VCLAY: [Number.NaN, 0.8, 0.8, Number.NaN]
		};
		wellData.pendingModuleCurves = {};
		wellData.pendingModuleRowIndices = {};
		workbench.projectId = 'test-proj';
		workbench.wellId = 'test-well';

		const filteredComputed = {
			DEPTH: [2001, 2002],
			VSAND: [0.72, 0.78],
			VCLAY: [0.28, 0.22]
		};
		const modIdx = wellData.mergeComputedCurves(filteredComputed);
		wellData.markModuleComputed('litho-poro', filteredComputed, modIdx);

		let capturedBody = null;
		globalThis.fetch = async (url, init) => {
			if (typeof url === 'string' && url.includes('/save_computed')) {
				capturedBody = JSON.parse(init?.body ?? '{}');
				return new Response(JSON.stringify({ saved: true }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			}
			return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
		};

		const saved = await wellData.saveModuleComputed('litho-poro', 'Saved');
		assert.ok(saved);
		assert.deepEqual(capturedBody?.depths, [2001, 2002]);
		assert.deepEqual(capturedBody?.curves?.VSAND, [0.72, 0.78]);
		assert.deepEqual(capturedBody?.curves?.VCLAY, [0.28, 0.22]);
		// Out-of-filter rows remain untouched NaN in both curves and committedBaseCurves
		assert.ok(Number.isNaN(wellData.curves['VSAND'][0]));
		assert.ok(Number.isNaN(wellData.committedBaseCurves['VSAND'][0]));
		assert.equal(wellData.committedBaseCurves['VSAND'][1], 0.72);
	} finally {
		globalThis.fetch = originalFetch;
		await server.close();
	}
});
