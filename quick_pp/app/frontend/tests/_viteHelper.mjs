import { createServer } from 'vite';

/**
 * Create a lightweight Vite SSR server for Node `node:test` suites.
 *
 * Disables HMR, file watchers, and client dependency discovery/pre-bundling so
 * SSR module loading stays fast and never triggers client dep re-optimization.
 */
export async function createViteTestServer(extraConfig = {}) {
	return createServer({
		...extraConfig,
		server: {
			middlewareMode: true,
			hmr: false,
			ws: false,
			...(extraConfig.server ?? {})
		},
		optimizeDeps: {
			noDiscovery: true,
			...(extraConfig.optimizeDeps ?? {})
		},
		appType: 'custom'
	});
}

/**
 * Clear cached SSR module instances for the given URLs (or all loaded modules if omitted)
 * so subsequent `server.ssrLoadModule(...)` calls receive fresh Svelte 5 `$state` singletons
 * without paying the cost of booting a brand-new Vite dev server.
 */
export function resetSsrModules(server, urls = null) {
	if (!server?.moduleGraph) return;
	if (!urls || urls.length === 0) {
		server.moduleGraph.invalidateAll();
		return;
	}
	for (const url of urls) {
		const mod = server.moduleGraph.getModuleById(url) ?? server.moduleGraph.urlToModuleMap.get(url);
		if (mod) {
			server.moduleGraph.invalidateModule(mod);
		}
	}
}
