import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('deleteProject clears selection to no project and never reloads the deleted project', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	const originalFetch = globalThis.fetch;
	const requests = [];
	globalThis.fetch = async (input, init) => {
		const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
		const method = (
			init?.method ?? (typeof input === 'object' && 'method' in input ? input.method : 'GET')
		).toUpperCase();
		requests.push({ method, url });

		if (method === 'DELETE' && url.includes('/quick_pp/database/projects/10')) {
			return new Response(
				JSON.stringify({ project_id: 10, name: 'Alpha Project', deleted: true }),
				{ status: 200, headers: { 'Content-Type': 'application/json' } }
			);
		}
		if (method === 'GET' && url.includes('/quick_pp/database/projects')) {
			return new Response(JSON.stringify([{ project_id: 20, name: 'Beta Project' }]), {
				status: 200,
				headers: { 'Content-Type': 'application/json' }
			});
		}
		return new Response(JSON.stringify({ detail: `Unexpected request: ${method} ${url}` }), {
			status: 404,
			headers: { 'Content-Type': 'application/json' }
		});
	};
	try {
		const { projectData } = await server.ssrLoadModule('/src/lib/state/projectData.svelte.ts');
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');

		// Seed active project state (alphabetically first so the old code would re-select it)
		workbench.projectId = '10';
		workbench.wellId = 'WELL-A';
		workbench.selectedZones = ['Z1'];
		projectData.projects = [
			{ project_id: 10, name: 'Alpha Project' },
			{ project_id: 20, name: 'Beta Project' }
		];
		projectData.summary = {
			project_id: 10,
			name: 'Alpha Project',
			description: 'Active project',
			wells: [{ name: 'WELL-A' }]
		};
		wellData.curves = { DEPTH: [1000, 1001], GR: [50, 60] };
		wellData.header = { well_name: 'WELL-A' };

		await projectData.deleteProject(10);

		assert.equal(workbench.projectId, null);
		assert.equal(workbench.wellId, null);
		assert.deepEqual(workbench.selectedZones, []);
		assert.equal(projectData.summary, null);
		assert.equal(projectData.error, null);
		assert.deepEqual(
			projectData.projects.map((p) => p.project_id),
			[20]
		);
		assert.deepEqual(wellData.curves, {});
		assert.deepEqual(wellData.header, {});
		assert.equal(
			requests.some((r) => r.url.includes('/summary')),
			false,
			`Expected no /summary reload after deletion, got: ${JSON.stringify(requests)}`
		);
	} finally {
		globalThis.fetch = originalFetch;
		await server.close();
	}
});
