import assert from 'node:assert/strict';
import test, { after, before, beforeEach } from 'node:test';
import { createViteTestServer, resetSsrModules } from './_viteHelper.mjs';

const STATE_URLS = ['/src/lib/api/client.ts', '/src/lib/api/adminClient.ts'];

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

function installStorage() {
	const prevWindow = globalThis.window;
	const prevLocal = globalThis.localStorage;
	const prevSession = globalThis.sessionStorage;
	const mk = () => {
		const m = new Map();
		return {
			getItem: (k) => (m.has(k) ? m.get(k) : null),
			setItem: (k, v) => m.set(k, String(v)),
			removeItem: (k) => m.delete(k)
		};
	};
	globalThis.localStorage = mk();
	globalThis.sessionStorage = mk();
	globalThis.window = {
		location: { protocol: 'http:', hostname: 'localhost', port: '8080', origin: 'http://localhost:8080' }
	};
	return () => {
		if (prevWindow === undefined) delete globalThis.window;
		else globalThis.window = prevWindow;
		if (prevLocal === undefined) delete globalThis.localStorage;
		else globalThis.localStorage = prevLocal;
		if (prevSession === undefined) delete globalThis.sessionStorage;
		else globalThis.sessionStorage = prevSession;
	};
}

test('adminClient dispatches project governance, membership, and user security requests with auth', async () => {
	const restore = installStorage();
	const originalFetch = globalThis.fetch;
	try {
		const client = await server.ssrLoadModule('/src/lib/api/client.ts');
		const admin = await server.ssrLoadModule('/src/lib/api/adminClient.ts');

		client.setStoredToken('admin-jwt-123');
		const calls = [];
		globalThis.fetch = async (url, init) => {
			calls.push({ url: String(url), method: init?.method, headers: init?.headers, body: init?.body });
			const sUrl = String(url);
			if (sUrl.endsWith('/api/v1/admin/projects')) {
				return new Response(JSON.stringify({ projects: [{ project_id: 5, name: 'Lab-1' }] }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			}
			if (sUrl.endsWith('/api/v1/admin/projects/5/governance')) {
				return new Response(JSON.stringify({ project_id: 5, is_locked: true }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			}
			if (sUrl.endsWith('/api/v1/admin/users/9/revoke-invite')) {
				return new Response(JSON.stringify({ message: 'Invite revoked' }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			}
			return new Response(JSON.stringify({ ok: true }), {
				status: 200,
				headers: { 'Content-Type': 'application/json' }
			});
		};

		const projects = await admin.fetchAdminProjects();
		assert.equal(projects.length, 1);
		assert.equal(projects[0].name, 'Lab-1');
		assert.equal(calls[0].headers['Authorization'], 'Bearer admin-jwt-123');

		const gov = await admin.updateProjectGovernance(5, { is_locked: true });
		assert.equal(gov.is_locked, true);
		assert.equal(calls[1].method, 'PATCH');
		assert.deepEqual(JSON.parse(calls[1].body), { is_locked: true });

		const rev = await admin.adminRevokeUserInvite(9);
		assert.equal(rev.message, 'Invite revoked');
		assert.equal(calls[2].method, 'POST');
	} finally {
		globalThis.fetch = originalFetch;
		restore();
	}
});

test('adminClient surfaces RFC 7807 detail/title errors cleanly', async () => {
	const restore = installStorage();
	const originalFetch = globalThis.fetch;
	try {
		const admin = await server.ssrLoadModule('/src/lib/api/adminClient.ts');

		globalThis.fetch = async () =>
			new Response(
				JSON.stringify({ title: 'Forbidden', detail: 'Global Admin privileges required' }),
				{ status: 403, headers: { 'Content-Type': 'application/problem+json' } }
			);
		await assert.rejects(() => admin.fetchWorkspaceSettings(), /Global Admin privileges required/);

		globalThis.fetch = async () =>
			new Response(JSON.stringify({ title: 'Service Unavailable' }), {
				status: 503,
				headers: { 'Content-Type': 'application/problem+json' }
			});
		await assert.rejects(() => admin.adminUnlockUser(3), /Service Unavailable/);
	} finally {
		globalThis.fetch = originalFetch;
		restore();
	}
});
