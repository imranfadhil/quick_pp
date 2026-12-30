import assert from 'node:assert/strict';
import test, { after, before, beforeEach } from 'node:test';
import { createViteTestServer, resetSsrModules } from './_viteHelper.mjs';

const STATE_URLS = ['/src/lib/api/client.ts', '/src/lib/state/status.svelte.ts'];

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

function createMemoryStorage() {
	const map = new Map();
	return {
		getItem(key) {
			return map.has(key) ? map.get(key) : null;
		},
		setItem(key, value) {
			map.set(key, String(value));
		},
		removeItem(key) {
			map.delete(key);
		},
		clear() {
			map.clear();
		}
	};
}

function installBrowserGlobals() {
	const prevWindow = globalThis.window;
	const prevLocalStorage = globalThis.localStorage;
	const prevSessionStorage = globalThis.sessionStorage;

	const local = createMemoryStorage();
	const session = createMemoryStorage();
	globalThis.localStorage = local;
	globalThis.sessionStorage = session;
	globalThis.window = {
		location: { protocol: 'http:', hostname: 'localhost', port: '8080', origin: 'http://localhost:8080' }
	};

	return () => {
		if (prevWindow === undefined) delete globalThis.window;
		else globalThis.window = prevWindow;
		if (prevLocalStorage === undefined) delete globalThis.localStorage;
		else globalThis.localStorage = prevLocalStorage;
		if (prevSessionStorage === undefined) delete globalThis.sessionStorage;
		else globalThis.sessionStorage = prevSessionStorage;
	};
}

test('authHeaders attaches Bearer token and persistent X-Demo-Session-Id', async () => {
	const restoreBrowser = installBrowserGlobals();
	try {
		const client = await server.ssrLoadModule('/src/lib/api/client.ts');

		assert.equal(client.getStoredToken(), null);
		client.setStoredToken('jwt-token-abc');
		assert.equal(client.getStoredToken(), 'jwt-token-abc');

		const headers = client.authHeaders({ 'Content-Type': 'application/json' });
		assert.equal(headers['Authorization'], 'Bearer jwt-token-abc');
		assert.equal(headers['Content-Type'], 'application/json');
		assert.match(headers['X-Demo-Session-Id'], /^demo_[0-9a-f]{24}$/);

		// Subsequent call reuses the exact same session ID from sessionStorage
		const headers2 = client.authHeaders();
		assert.equal(headers2['X-Demo-Session-Id'], headers['X-Demo-Session-Id']);

		// Clearing token removes Authorization header
		client.setStoredToken(null);
		assert.equal(client.getStoredToken(), null);
		assert.equal(client.authHeaders()['Authorization'], undefined);
	} finally {
		restoreBrowser();
	}
});

test('describeApiEndpoint classifies well compute, silent polling, and destructive routes', async () => {
	const { describeApiEndpoint } = await server.ssrLoadModule('/src/lib/api/client.ts');

	const sat = describeApiEndpoint('POST', '/quick_pp/workspace/projects/4/wells/15-9-19-A/saturation');
	assert.match(sat.active, /water saturation/i);
	assert.equal(sat.detail, '15-9-19-A');
	assert.notEqual(sat.silent, true);

	const bundle = describeApiEndpoint('GET', '/quick_pp/workspace/projects/4/wells/15-9-19-A/bundle');
	assert.equal(bundle.silent, true);
	assert.equal(bundle.detail, '15-9-19-A');

	const reportPoll = describeApiEndpoint('GET', '/api/v1/reports/jobs/job-123');
	assert.equal(reportPoll.silent, true);

	const delProj = describeApiEndpoint('DELETE', '/quick_pp/database/projects/42');
	assert.match(delProj.active, /Deleting project/i);
});

test('HTTP helpers send auth headers, parse RFC 7807 / FastAPI / HTML errors, and fire demo capacity hook', async () => {
	const restoreBrowser = installBrowserGlobals();
	const originalFetch = globalThis.fetch;
	try {
		const client = await server.ssrLoadModule('/src/lib/api/client.ts');
		const { appStatus } = await server.ssrLoadModule('/src/lib/state/status.svelte.ts');

		client.setStoredToken('secret-jwt');

		let capturedInit = null;
		let capturedUrl = '';
		globalThis.fetch = async (url, init) => {
			capturedUrl = String(url);
			capturedInit = init;
			return new Response(JSON.stringify({ ok: true, count: 2 }), {
				status: 200,
				headers: { 'Content-Type': 'application/json' }
			});
		};

		const data = await client.postJson('/api/v1/test-endpoint', { alpha: 1 });
		assert.deepEqual(data, { ok: true, count: 2 });
		assert.ok(capturedUrl.endsWith('/api/v1/test-endpoint'));
		assert.equal(capturedInit.method, 'POST');
		assert.equal(capturedInit.credentials, 'include');
		assert.equal(capturedInit.headers['Authorization'], 'Bearer secret-jwt');
		assert.equal(capturedInit.body, JSON.stringify({ alpha: 1 }));
		assert.equal(appStatus.activeTasks.length, 0);

		// 1. Structured RFC 7807 problem+json error with `detail`
		globalThis.fetch = async () =>
			new Response(
				JSON.stringify({
					type: 'urn:quick-pp:error:TENANT_ACCESS_DENIED',
					title: 'Tenant Access Denied',
					status: 403,
					detail: 'Editor role required on project 7'
				}),
				{ status: 403, headers: { 'Content-Type': 'application/problem+json' } }
			);
		await assert.rejects(
			() => client.patchJson('/api/v1/projects/7/settings', { a: 1 }),
			/Editor role required on project 7/
		);
		assert.equal(appStatus.activeTasks.length, 0);

		// 2. Demo capacity 429 triggers onCapacityReached hook
		let capacityHit = null;
		client.registerDemoClientHooks({
			onCapacityReached: (online, max) => {
				capacityHit = { online, max };
			}
		});
		globalThis.fetch = async () =>
			new Response(
				JSON.stringify({
					code: 'DEMO_AT_CAPACITY',
					detail: 'Demo is at capacity',
					online_users: 6,
					max_users: 6
				}),
				{ status: 429, headers: { 'Content-Type': 'application/json' } }
			);
		await assert.rejects(() => client.getJson('/quick_pp/database/projects'), /Demo is at capacity/);
		assert.deepEqual(capacityHit, { online: 6, max: 6 });

		// 3. Reverse-proxy 504 HTML response produces clean human-readable message (no raw HTML)
		globalThis.fetch = async () =>
			new Response('<!DOCTYPE html><html><body>504 Gateway Time-out</body></html>', {
				status: 504,
				headers: { 'Content-Type': 'text/html' }
			});
		await assert.rejects(
			() => client.deleteJson('/quick_pp/database/projects/99'),
			/Request timed out at the reverse proxy \/ Cloudflare \(HTTP 504\)/
		);

		// 4. Generic HTML error page on 500 hints about backend server rather than dumping HTML
		globalThis.fetch = async () =>
			new Response('<html><body>Internal Proxy Error</body></html>', {
				status: 500,
				headers: { 'Content-Type': 'text/html' }
			});
		await assert.rejects(
			() => client.getJson('/quick_pp/meta/constants'),
			/Backend API endpoint returned HTTP 500/
		);

		// 5. Intentional AbortError cleans up active status tasks quietly
		const ac = new AbortController();
		globalThis.fetch = async () => {
			ac.abort();
			const err = new Error('The operation was aborted.');
			err.name = 'AbortError';
			throw err;
		};
		await assert.rejects(
			() => client.postJson('/quick_pp/workspace/projects/1/wells/W1/saturation', {}, { signal: ac.signal }),
			(err) => err?.name === 'AbortError'
		);
		assert.equal(appStatus.activeTasks.length, 0);
	} finally {
		globalThis.fetch = originalFetch;
		restoreBrowser();
	}
});
