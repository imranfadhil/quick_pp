import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('inspection boxes show available HC-corrected values only when the overlay is enabled', async () => {
	const previousCancelAnimationFrame = globalThis.cancelAnimationFrame;
	globalThis.cancelAnimationFrame = () => {};
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom',
		plugins: [
			{
				name: 'enable-inspection-for-test',
				enforce: 'pre',
				transform(code, id) {
					if (!id.endsWith('LogTrackCanvas.svelte')) return;
					const initialState = 'let showInspectionLine = $state(false);';
					assert.ok(code.includes(initialState));
					return code.replace(initialState, 'let showInspectionLine = $state(true);');
				}
			}
		]
	});

	try {
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
		const { default: LogTrackCanvas } = await server.ssrLoadModule(
			'/src/lib/components/workbench/LogTrackCanvas.svelte'
		);
		const { render } = await server.ssrLoadModule('svelte/server');

		wellData.curves = {
			DEPT: [1000, 1050, 1100],
			RHOB: [2, 2.2, 2.3],
			NPHI: [0.1, 0.2, 0.3],
			RHOB_HC: [2.4, 2.45, NaN],
			NPHI_HC: [0.1, 0, 0.2]
		};
		workbench.cursorDepth = 1050;
		workbench.lithoParams.enableHcCorrection = true;

		const html = render(LogTrackCanvas).body;
		const track = html.slice(
			html.indexOf('T3 · POR LOGS'),
			html.indexOf('T4 · LITH')
		);
		assert.match(track, /RHOB_HC[\s\S]*?2\.450[\s\S]*?g\/cc/);
		assert.match(track, /NPHI_HC[\s\S]*?0\.000[\s\S]*?v\/v/);
		assert.equal((html.match(/inspection-box/g) ?? []).length, 8);
		assert.equal((html.match(/bg-white\/95/g) ?? []).length >= 8, true);

		// Porosity readouts moved from the lithology box into their own track 5 box,
		// while the lithology box keeps the matrix/kerogen values.
		const lithoBox = html.slice(html.indexOf('T4 · LITH'), html.indexOf('T5 · PORO'));
		assert.match(lithoBox, /VCLAY/);
		assert.doesNotMatch(lithoBox, />PHIT<\/span>|>CPORE<\/span>/);
		const poroBox = html.slice(html.indexOf('T5 · PORO'), html.indexOf('T6 · PERM'));
		assert.match(poroBox, />PHIT<\/span>/);
		assert.equal((html.match(/T4 · LITH &amp; PORO/g) ?? []).length, 0);

		workbench.cursorDepth = 1100;
		const missingTrack = render(LogTrackCanvas).body;
		assert.doesNotMatch(missingTrack, />RHOB_HC<\/span>/);
		assert.match(missingTrack, />NPHI_HC<\/span>/);

		workbench.lithoParams.enableHcCorrection = false;
		const disabled = render(LogTrackCanvas).body;
		assert.doesNotMatch(disabled, />RHOB_HC<\/span>/);
		assert.doesNotMatch(disabled, />NPHI_HC<\/span>/);

		wellData.curves = {
			DEPT: [1000, 1050, 1100],
			POTA: [NaN, NaN, NaN],
			HFKO: [0.01, 0.02, 0.03],
			HTHO: [4, 5, 6],
			HURA: [7, 8, 9]
		};
		workbench.cursorDepth = 1050;
		const spectral = render(LogTrackCanvas).body;
		const track1 = spectral.slice(spectral.indexOf('T1 · LITH'), spectral.indexOf('T2 · RES'));
		assert.match(track1, /POTA[\s\S]*?0\.02[\s\S]*?%/);
		assert.match(track1, /THOR[\s\S]*?5\.0[\s\S]*?ppm/);
		assert.match(track1, /URAN[\s\S]*?8\.0[\s\S]*?ppm/);

		wellData.curves.POTA = [0.01, 0.02, 0.03];
		assert.equal(wellData.getReadoutAtDepth(1050).POTA, 0.02);
		assert.match(render(LogTrackCanvas).body, /POTA[\s\S]*?0\.02[\s\S]*?%/);

		// Track 2 should display RXO (and RXO_EST) alongside RT, RM, and RS in both header and readout
		wellData.curves = {
			DEPT: [1000, 1050, 1100],
			RT: [35.0, 42.5, 38.0],
			RM: [18.0, 21.0, 19.5],
			RS: [9.5, 11.2, 10.1],
			RXO: [3.8, 4.25, 4.0],
			RXO_EST: [3.6, 4.1, 3.9]
		};
		workbench.cursorDepth = 1050;
		const resHtml = render(LogTrackCanvas).body;
		assert.match(resHtml, /RXO \/ EST/);
		const track2 = resHtml.slice(resHtml.indexOf('T2 · RES'), resHtml.indexOf('T3 · POR LOGS'));
		assert.match(track2, />RT<[\s\S]*?42\.50/);
		assert.match(track2, />RM<[\s\S]*?21\.00/);
		assert.match(track2, />RS<[\s\S]*?11\.20/);
		assert.match(track2, />RXO<[\s\S]*?4\.25/);
		assert.match(track2, />RXO_EST<[\s\S]*?4\.10/);

		// Track 5 shows PHIT/PHIE without (QC); Track 8 shows only the active model's curve (SWT or SWE)
		wellData.curves = {
			DEPT: [1000, 1050, 1100],
			PHIT: [0.22, 0.25, 0.18],
			PHIE: [0.18, 0.21, 0.14],
			SWT: [0.45, 0.35, 0.6],
			SWE: [0.32, 0.24, 0.5]
		};
		workbench.cursorDepth = 1050;
		workbench.saturationParams.method = 'waxman_smits';
		const swtHtml = render(LogTrackCanvas).body;
		assert.match(swtHtml, /◄ SWT</);
		assert.doesNotMatch(swtHtml, /\(QC\)/);
		const poroTrackBox = swtHtml.slice(swtHtml.indexOf('T5 · PORO'), swtHtml.indexOf('T6 · PERM'));
		assert.match(poroTrackBox, />PHIT<[\s\S]*?0\.250/);
		assert.match(poroTrackBox, />PHIE<[\s\S]*?0\.210/);
		const swtTrackBox = swtHtml.slice(swtHtml.indexOf('T8 · SAT'));
		assert.match(swtTrackBox, />SWT<[\s\S]*?0\.350/);
		assert.doesNotMatch(swtTrackBox, />SWE</);

		workbench.saturationParams.method = 'indonesian';
		const sweHtml = render(LogTrackCanvas).body;
		assert.match(sweHtml, /◄ SWE</);
		assert.doesNotMatch(sweHtml, /\(QC\)/);
		const sweTrackBox = sweHtml.slice(sweHtml.indexOf('T8 · SAT'));
		assert.match(sweTrackBox, />SWE<[\s\S]*?0\.240/);
		assert.doesNotMatch(sweTrackBox, />SWT</);
	} finally {
		await server.close();
		globalThis.cancelAnimationFrame = previousCancelAnimationFrame;
	}
});
