import assert from 'node:assert/strict';
import test, { after, before, beforeEach } from 'node:test';
import { createViteTestServer, resetSsrModules } from './_viteHelper.mjs';

const STATE_URLS = [
	'/src/lib/state/workbench.svelte.ts',
	'/src/lib/state/projectData.svelte.ts',
	'/src/lib/state/wellData.svelte.ts',
	'/src/lib/state/fpt.svelte.ts'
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

test('densityToGradient and gradientToDensity match standard hydrostatic physics across all units', async () => {
	const { densityToGradient, gradientToDensity } = await server.ssrLoadModule(
		'/src/lib/state/fpt.svelte.ts'
	);

	// Fresh water (1.0 g/cc): 0.4335275 psi/ft, 0.0980665 bar/m, 9.80665 kPa/m
	assert.ok(Math.abs(densityToGradient(1.0, 'psi', 'ft') - 0.4335275) < 1e-5);
	assert.ok(Math.abs(densityToGradient(1.0, 'bar', 'm') - 0.0980665) < 1e-6);
	assert.ok(Math.abs(densityToGradient(1.0, 'kPa', 'm') - 9.80665) < 1e-5);

	// Exact round-trip across every (pressureUnit, depthUnit) pair
	for (const pu of ['psi', 'bar', 'kPa']) {
		for (const du of ['m', 'ft']) {
			for (const rho of [0.22, 0.78, 1.03]) {
				const grad = densityToGradient(rho, pu, du);
				const rt = gradientToDensity(grad, pu, du);
				assert.ok(
					Math.abs(rt - rho) < 1e-9,
					`Round-trip mismatch for rho=${rho} (${pu}/${du}): got ${rt}`
				);
			}
		}
	}
});

test('fptState manages fluid-system presets, per-zone overrides, and manual gradient anchors', async () => {
	const { fpt } = await server.ssrLoadModule('/src/lib/state/fpt.svelte.ts');

	// Global fluid system presets
	fpt.setFluidSystem('OIL_WATER');
	assert.deepEqual(fpt.getAllowedFluids(), ['OIL', 'WATER']);
	assert.equal(fpt.getFluidSystem(), 'OIL_WATER');
	assert.equal(fpt.isFluidAllowed('GAS'), false);
	assert.equal(fpt.isFluidAllowed('OIL'), true);

	// Toggling never empties allowedFluids (must retain at least 1 fluid)
	fpt.toggleAllowedFluid('OIL');
	assert.deepEqual(fpt.getAllowedFluids(), ['WATER']);
	fpt.toggleAllowedFluid('WATER');
	assert.deepEqual(fpt.getAllowedFluids(), ['WATER']);

	// Case-insensitive per-zone fluid system overrides fall back cleanly after reset
	fpt.setFluidSystem('GAS_WATER', 'Tarbert');
	assert.equal(fpt.hasCustomFluidSystem('tarbert'), true);
	assert.deepEqual(fpt.getAllowedFluids('TARBERT'), ['GAS', 'WATER']);
	assert.equal(fpt.getFluidSystem('tarbert'), 'GAS_WATER');
	fpt.resetFluidSystem('TARBERT');
	assert.equal(fpt.hasCustomFluidSystem('Tarbert'), false);
	assert.deepEqual(fpt.getAllowedFluids('Tarbert'), ['WATER']);

	// Manual gradient overrides: only enabled finite entries appear in payload
	fpt.setOverride('OIL', { enabled: true, density: 0.78, mode: 'regression' });
	fpt.setOverride('WATER', {
		enabled: true,
		density: 1.02,
		mode: 'anchor',
		anchorTvdss: 2500,
		anchorPressure: 3650
	});
	fpt.setOverride('GAS', { enabled: false, density: 0.22 });

	const built = fpt.buildOverrides();
	assert.deepEqual(built, {
		OIL: { density_gcc: 0.78 },
		WATER: { density_gcc: 1.02, anchor_tvdss: 2500, anchor_pressure: 3650 }
	});

	// Per-zone overrides serialize independently via buildOverridesByZone
	fpt.setOverride('GAS', { enabled: true, density: 0.21, mode: 'regression' }, 'Ness');
	assert.deepEqual(fpt.buildOverridesByZone(), {
		Ness: { GAS: { density_gcc: 0.21 } }
	});
	fpt.resetOverrides('ness');
	assert.deepEqual(fpt.buildOverridesByZone(), {});

	// setGroupMode resets activeZone and clears 'group' colorBy when switching to 'none'
	fpt.activeZone = 'Ness';
	fpt.colorBy = 'group';
	fpt.setGroupMode('none');
	assert.equal(fpt.activeZone, 'ALL');
	assert.equal(fpt.colorBy, 'fluid');
});

test('fptState.analyze posts configured payload and hydrates contacts with depth unit conversion', async () => {
	const originalFetch = globalThis.fetch;
	try {
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
		const { fpt } = await server.ssrLoadModule('/src/lib/state/fpt.svelte.ts');

		workbench.projectId = '12';
		workbench.scope = 'multi-well';
		fpt.pressureUnit = 'psi';
		fpt.depthUnit = 'ft';
		fpt.method = 'huber';
		fpt.setFluidSystem('OIL_WATER');

		let capturedUrl = '';
		let capturedBody = null;
		globalThis.fetch = async (url, init) => {
			capturedUrl = String(url);
			capturedBody = JSON.parse(init?.body ?? '{}');
			return new Response(
				JSON.stringify({
					points: [],
					gradients: {},
					contacts: {
						FWL: {
							contact_type: 'FWL',
							label: 'FWL',
							tvdss_p50_m: 2500.0,
							tvdss_display: 8202.1,
							pressure_psi: 3650.0,
							pressure_display: 3650.0,
							warnings: []
						}
					},
					zones: ['ALL', 'Tarbert'],
					by_zone: {
						Tarbert: {
							contacts: {
								OWC: {
									contact_type: 'OWC',
									label: 'OWC',
									tvdss_p50_m: 2420.5,
									tvdss_display: 7941.3,
									pressure_psi: 3540.0,
									pressure_display: 3540.0,
									warnings: []
								}
							}
						}
					},
					warnings: []
				}),
				{ status: 200, headers: { 'Content-Type': 'application/json' } }
			);
		};

		await fpt.analyze();
		assert.ok(capturedUrl.endsWith('/quick_pp/workspace/projects/12/fpt/analyze'));
		assert.equal(capturedBody.pressure_unit, 'psi');
		assert.equal(capturedBody.depth_unit, 'ft');
		assert.equal(capturedBody.regression_method, 'huber');
		assert.deepEqual(capturedBody.allowed_fluids, ['OIL', 'WATER']);
		assert.equal(fpt.error, null);
		assert.equal(fpt.contactTvdssM('FWL'), 2500.0);
		// Zone-level FWL lookup falls back to OWC when FWL is absent (case-insensitive)
		assert.equal(fpt.contactTvdssM('FWL', 'tarbert'), 2420.5);
	} finally {
		globalThis.fetch = originalFetch;
	}
});
