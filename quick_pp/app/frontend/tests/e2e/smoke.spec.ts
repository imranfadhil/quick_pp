import { expect, test } from '@playwright/test';

test.describe('quick_pp Workbench E2E Smoke', () => {
	test('boots cleanly in demo mode with zero console or page errors and loads pre-seeded project', async ({
		page
	}) => {
		const pageErrors: string[] = [];
		const consoleErrors: string[] = [];

		page.on('pageerror', (err) => pageErrors.push(err.message));
		page.on('console', (msg) => {
			if (msg.type() === 'error') {
				consoleErrors.push(msg.text());
			}
		});

		await page.goto('/');
		await page.waitForLoadState('networkidle');

		// App shell renders top context bar and workflow controls without redirecting to /login in demo mode
		await expect(page).not.toHaveURL(/\/login/);
		await expect(page.locator('header, [role="banner"]').first()).toBeVisible();

		// Pre-seeded project selector & workbench scope controls become available
		const projectSelect = page.getByRole('combobox', { name: /^Project$/i });
		await expect(projectSelect).toBeVisible({ timeout: 20_000 });
		await expect(projectSelect).toContainText(/VOLVE_COSTA_DEMO/i, { timeout: 20_000 });
		await expect(page.getByRole('group', { name: /Workbench scope/i })).toBeVisible({
			timeout: 20_000
		});

		expect(pageErrors, `Unexpected uncaught page errors: ${pageErrors.join('; ')}`).toEqual([]);
		expect(
			consoleErrors.filter((e) => !e.includes('favicon')),
			`Unexpected console errors: ${consoleErrors.join('; ')}`
		).toEqual([]);
	});

	test('switches between Single-Well and Multi-Well scopes cleanly', async ({ page }) => {
		await page.goto('/');
		await page.waitForLoadState('networkidle');

		const scopeGroup = page.getByRole('group', { name: /Workbench scope/i });
		await expect(scopeGroup).toBeVisible({ timeout: 20_000 });

		const multiWellBtn = scopeGroup.getByRole('button', { name: /^Multi(?:-Well\s*Field)?$/i });
		await expect(multiWellBtn).toBeVisible({ timeout: 10_000 });
		await multiWellBtn.click();
		await expect(page.locator('[data-scope="multi-well"]').first()).toBeVisible({
			timeout: 10_000
		});

		const singleWellBtn = scopeGroup.getByRole('button', { name: /^Single(?:\s*Well)?$/i });
		await expect(singleWellBtn).toBeVisible({ timeout: 10_000 });
		await singleWellBtn.click();
		await expect(page.locator('[data-scope="single-well"]').first()).toBeVisible({
			timeout: 10_000
		});
	});

	test('backend health and OpenAPI constants endpoints respond cleanly from browser context', async ({
		request
	}) => {
		const env =
			(globalThis as { process?: { env?: Record<string, string | undefined> } }).process
				?.env ?? {};
		const backendUrl =
			env.VITE_BACKEND_URL || `http://127.0.0.1:${env.QPP_E2E_BACKEND_PORT || '6312'}`;

		const health = await request.get(`${backendUrl}/quick_pp/database/health`);
		expect(health.ok()).toBeTruthy();

		const constantsRes = await request.get(`${backendUrl}/api/v1/meta/constants`);
		expect(constantsRes.ok()).toBeTruthy();
		const body = await constantsRes.json();
		expect(body.constants ?? body).toBeTruthy();
	});
});
