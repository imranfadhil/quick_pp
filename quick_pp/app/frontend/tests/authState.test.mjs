import assert from 'node:assert/strict';
import test, { after, before, beforeEach } from 'node:test';
import { createViteTestServer, resetSsrModules } from './_viteHelper.mjs';

const STATE_URLS = [
	'/src/lib/api/client.ts',
	'/src/lib/state/status.svelte.ts',
	'/src/lib/state/auth.svelte.ts'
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

function makeUser(overrides = {}) {
	return {
		user_id: 7,
		username: 'imran',
		email: 'imran@quickpp.local',
		full_name: 'Imran Fadhil',
		role: 'user',
		status: 'CONFIRMED',
		is_active: true,
		mfa_enabled: false,
		project_memberships: [
			{ project_id: 10, project_name: 'Volve', role: 'editor' },
			{ project_id: 20, project_name: 'Costa', role: 'admin' },
			{ project_id: 30, project_name: 'ReadOnly', role: 'viewer' }
		],
		...overrides
	};
}

test('authState.initialize hydrates user, cookie fallback, initials, and project RBAC helpers', async () => {
	const restoreStorage = installStorage();
	const originalFetch = globalThis.fetch;
	try {
		const { authState } = await server.ssrLoadModule('/src/lib/state/auth.svelte.ts');

		globalThis.fetch = async (url) => {
			assert.ok(String(url).includes('/quick_pp/auth/me'));
			return new Response(JSON.stringify({ user: makeUser(), version: '0.3.14' }), {
				status: 200,
				headers: { 'Content-Type': 'application/json' }
			});
		};

		const ok = await authState.initialize();
		assert.equal(ok, true);
		assert.equal(authState.isInitializing, false);
		assert.equal(authState.isAuthenticated, true);
		assert.equal(authState.token, 'cookie-session');
		assert.equal(authState.appVersion, '0.3.14');
		assert.equal(authState.userInitials, 'IF');
		assert.equal(authState.isAdmin, false);
		assert.equal(authState.isDemoMode, false);
		assert.equal(authState.canCreateProject, true);
		assert.equal(authState.canManageAdminConsole, false);

		// Per-project RBAC resolution
		assert.equal(authState.getProjectRole(10), 'editor');
		assert.equal(authState.canEditProject(10), true);
		assert.equal(authState.isProjectAdmin(10), false);

		assert.equal(authState.getProjectRole(20), 'admin');
		assert.equal(authState.canEditProject(20), true);
		assert.equal(authState.isProjectAdmin(20), true);

		assert.equal(authState.getProjectRole(30), 'viewer');
		assert.equal(authState.canEditProject(30), false);

		// Unlisted project defaults strictly to viewer
		assert.equal(authState.getProjectRole(999), 'viewer');
		assert.equal(authState.canEditProject(999), false);

		// Updating profile trims whitespace and refreshes authState.user
		let patchBody = null;
		globalThis.fetch = async (_url, init) => {
			patchBody = JSON.parse(init?.body ?? '{}');
			return new Response(
				JSON.stringify({ user: makeUser({ full_name: 'Ada Lovelace' }) }),
				{ status: 200, headers: { 'Content-Type': 'application/json' } }
			);
		};
		await authState.updateOwnProfile('  Ada Lovelace  ');
		assert.deepEqual(patchBody, { full_name: 'Ada Lovelace' });
		assert.equal(authState.user?.full_name, 'Ada Lovelace');
	} finally {
		globalThis.fetch = originalFetch;
		restoreStorage();
	}
});

test('authState enforces demo mode restrictions and clears stale JWT', async () => {
	const restoreStorage = installStorage();
	const originalFetch = globalThis.fetch;
	try {
		const client = await server.ssrLoadModule('/src/lib/api/client.ts');
		const { authState } = await server.ssrLoadModule('/src/lib/state/auth.svelte.ts');

		client.setStoredToken('stale-jwt');
		globalThis.fetch = async () =>
			new Response(
				JSON.stringify({
					user: makeUser({ role: 'admin', demo_mode: true, username: 'demo', full_name: '' })
				}),
				{ status: 200, headers: { 'Content-Type': 'application/json' } }
			);
		assert.equal(await authState.initialize(), true);
		assert.equal(authState.isDemoMode, true);
		assert.equal(authState.token, 'demo-session');
		assert.equal(client.getStoredToken(), null);
		assert.equal(authState.canManageAdminConsole, false);
		assert.equal(authState.canCreateProject, false);
		assert.equal(authState.userInitials, 'DE');
	} finally {
		globalThis.fetch = originalFetch;
		restoreStorage();
	}
});

test('authState grants global admin privileges and clears session on failed init', async () => {
	const restoreStorage = installStorage();
	const originalFetch = globalThis.fetch;
	try {
		const client = await server.ssrLoadModule('/src/lib/api/client.ts');
		const { authState } = await server.ssrLoadModule('/src/lib/state/auth.svelte.ts');

		authState.setAuthenticated('real-jwt', makeUser({ role: 'admin', demo_mode: false }));
		assert.equal(client.getStoredToken(), 'real-jwt');
		assert.equal(authState.isAdmin, true);
		assert.equal(authState.canManageAdminConsole, true);
		assert.equal(authState.getProjectRole(9999), 'admin');
		assert.equal(authState.isProjectAdmin(9999), true);

		// Failed /auth/me clears session cleanly and resets modals
		authState.uamModalOpen = true;
		authState.accountModalOpen = true;
		authState.projectMembersModalProjectId = 10;
		globalThis.fetch = async () =>
			new Response(JSON.stringify({ detail: 'Unauthorized' }), {
				status: 401,
				headers: { 'Content-Type': 'application/json' }
			});
		assert.equal(await authState.initialize(), false);
		assert.equal(authState.user, null);
		assert.equal(authState.token, null);
		assert.equal(client.getStoredToken(), null);
		assert.equal(authState.uamModalOpen, false);
		assert.equal(authState.accountModalOpen, false);
		assert.equal(authState.projectMembersModalProjectId, null);
	} finally {
		globalThis.fetch = originalFetch;
		restoreStorage();
	}
});
