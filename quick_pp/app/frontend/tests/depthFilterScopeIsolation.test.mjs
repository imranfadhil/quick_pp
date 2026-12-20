import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('single-well focus depth is isolated from multi-well depthFilter across well and scope switches', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');

		workbench.resetAllDepthFilters();
		workbench.projectId = '11';
		workbench.wellId = '2-5-1';
		wellData.curves = {
			DEPTH: [2900, 3000, 3100, 3200, 3300]
		};

		// 1. In Multi-Well Field scope, restoring or saving a well's single-well focus depth
		//    must NOT populate workbench.depthFilter (so Core Parity QC & field views see all wells).
		workbench.scope = 'multi-well';
		assert.equal(workbench.depthFilter, null);

		workbench.setSingleWellDepthFilter({ min: 3000, max: 3200 });
		assert.equal(
			workbench.depthFilter,
			null,
			'multi-well depthFilter must remain null when single-well focus depth is restored'
		);

		await wellData.saveWellFocusDepth(3050, 3150, false);
		assert.equal(
			workbench.depthFilter,
			null,
			'multi-well depthFilter must remain null after saveWellFocusDepth'
		);

		// 2. Switching to Single-Well scope surfaces the active well's focus depth.
		workbench.scope = 'single-well';
		assert.deepEqual(workbench.depthFilter, { min: 3050, max: 3150 });

		// 3. Switching back to Multi-Well scope does not leak the single-well focus depth.
		workbench.scope = 'multi-well';
		assert.equal(workbench.depthFilter, null);

		// 4. An explicit Multi-Well depth filter does not overwrite the Single-Well focus depth.
		workbench.depthFilter = { min: 2500, max: 4500 };
		assert.deepEqual(workbench.depthFilter, { min: 2500, max: 4500 });

		workbench.scope = 'single-well';
		assert.deepEqual(workbench.depthFilter, { min: 3050, max: 3150 });

		// 5. clearFilters() in multi-well clears only multi-well depthFilter.
		workbench.scope = 'multi-well';
		workbench.clearFilters();
		assert.equal(workbench.depthFilter, null);
		workbench.scope = 'single-well';
		assert.deepEqual(workbench.depthFilter, { min: 3050, max: 3150 });

		// 6. resetAllDepthFilters() clears both scopes (used on project switch).
		workbench.resetAllDepthFilters();
		assert.equal(workbench.depthFilter, null);
		workbench.scope = 'multi-well';
		assert.equal(workbench.depthFilter, null);
	} finally {
		await server.close();
	}
});
