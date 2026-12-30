import { defineConfig, devices } from '@playwright/test';

const BACKEND_PORT = process.env.QPP_E2E_BACKEND_PORT || '6312';
const FRONTEND_PORT = process.env.QPP_E2E_FRONTEND_PORT || '5173';
const BASE_URL = process.env.QPP_E2E_BASE_URL || `http://127.0.0.1:${FRONTEND_PORT}`;

export default defineConfig({
	testDir: './tests/e2e',
	fullyParallel: false,
	forbidOnly: Boolean(process.env.CI),
	retries: process.env.CI ? 1 : 0,
	workers: 1,
	reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
	use: {
		baseURL: BASE_URL,
		trace: 'on-first-retry',
		screenshot: 'only-on-failure'
	},
	projects: [
		{
			name: 'chromium',
			use: { ...devices['Desktop Chrome'] }
		}
	],
	webServer: process.env.QPP_E2E_SKIP_SERVERS
		? undefined
		: [
				{
					command: `npm run preview -- --host 127.0.0.1 --port ${FRONTEND_PORT}`,
					url: BASE_URL,
					reuseExistingServer: !process.env.CI,
					timeout: 60_000,
					env: {
						...process.env,
						VITE_BACKEND_URL: `http://127.0.0.1:${BACKEND_PORT}`
					}
				}
			]
});
