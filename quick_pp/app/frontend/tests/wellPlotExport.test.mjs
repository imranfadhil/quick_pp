import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('computeZoneColumnLayout separates clustered tops and preserves exact spaced tops', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { computeZoneColumnLayout } = await server.ssrLoadModule(
			'/src/lib/utils/wellPlotExport.ts'
		);

		const zones = [
			{ name: 'S1.2B', topM: 1020, botM: 1040, color: 'rgba(37,99,235,0.08)', tooltip: 'S1.2B' },
			{ name: 'S1.5T', topM: 1040, botM: 1120, color: 'rgba(22,163,74,0.08)', tooltip: 'S1.5T' },
			// Tight cluster of 4 tops within 9 meters (~6.3 px total in a 700px plot over 1000m)
			{ name: 'S3.4T', topM: 1500, botM: 1503, color: 'rgba(217,119,6,0.08)', tooltip: 'S3.4T' },
			{ name: 'S3.4B', topM: 1503, botM: 1506, color: 'rgba(147,51,234,0.08)', tooltip: 'S3.4B' },
			{ name: 'S3.6T', topM: 1506, botM: 1509, color: 'rgba(8,145,178,0.08)', tooltip: 'S3.6T' },
			{ name: 'S3.6B', topM: 1509, botM: 2000, color: 'rgba(234,88,12,0.08)', tooltip: 'S3.6B' }
		];

		const heightPx = 700;
		const minGapPx = 12;
		const layout = computeZoneColumnLayout(zones, [2000, 1000], heightPx, { minGapPx });

		assert.equal(layout.bands.length, 6);
		assert.equal(layout.lines.length, 6);
		assert.equal(layout.labels.length, 6);

		// Verify strict vertical separation >= minGapPx across all placed labels
		for (let i = 1; i < layout.labels.length; i++) {
			const prevPx = (layout.labels[i - 1].labelPct / 100) * heightPx;
			const currPx = (layout.labels[i].labelPct / 100) * heightPx;
			assert.ok(
				currPx - prevPx >= minGapPx - 0.01,
				`Expected >= ${minGapPx}px gap between ${layout.labels[i - 1].name} and ${layout.labels[i].name}, got ${currPx - prevPx}`
			);
		}

		// Well-spaced top S1.5T stays near its exact depth; tight cluster gets shifted with leaders
		const s15t = layout.labels.find((l) => l.name === 'S1.5T');
		assert.ok(s15t && !s15t.shifted);
		const shiftedCluster = layout.labels.filter((l) => l.name.startsWith('S3.') && l.shifted);
		assert.ok(shiftedCluster.length >= 2);
	} finally {
		await server.close();
	}
});

test('computeZoneColumnLayout pins enclosing zone when zoomed inside a single interval', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { computeZoneColumnLayout } = await server.ssrLoadModule(
			'/src/lib/utils/wellPlotExport.ts'
		);

		const zones = [
			{ name: 'S2.6T', topM: 1200, botM: 1400, color: 'rgba(37,99,235,0.08)', tooltip: 'S2.6T' },
			{ name: 'RM3.1', topM: 1400, botM: 1500, color: 'rgba(22,163,74,0.08)', tooltip: 'RM3.1' }
		];

		// Zoomed strictly inside S2.6T (1250..1350)
		const layout = computeZoneColumnLayout(zones, [1350, 1250], 500);
		assert.equal(layout.bands.length, 1);
		assert.equal(layout.lines.length, 0);
		assert.equal(layout.labels.length, 1);
		assert.equal(layout.labels[0].name, 'S2.6T');
		assert.equal(layout.labels[0].pinned, true);
	} finally {
		await server.close();
	}
});

test('simplifyDepthPairs collapses vertical wells and preserves deviated wells within tolerance', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { simplifyDepthPairs } = await server.ssrLoadModule('/src/lib/utils/wellPlotExport.ts');

		// Vertical well: TVDSS = MD - 25
		const vertical = Array.from({ length: 500 }, (_, i) => ({
			md: 1000 + i * 0.5,
			tvdss: 975 + i * 0.5
		}));
		const simpVert = simplifyDepthPairs(vertical, 0.01);
		assert.equal(simpVert.length, 2);
		assert.deepEqual(simpVert[0], [1000, 975]);
		assert.deepEqual(simpVert[1], [1249.5, 1224.5]);

		// Deviated build-up well: smooth cosine curve
		const deviated = [];
		let tvdss = 975;
		for (let i = 0; i < 600; i++) {
			const md = 1000 + i;
			const incRad = Math.min(Math.PI / 3, (i / 600) * (Math.PI / 3));
			if (i > 0) tvdss += Math.cos(incRad);
			deviated.push({ md, tvdss });
		}
		const simpDev = simplifyDepthPairs(deviated, 0.01);
		assert.ok(simpDev.length < 120, `Expected strong compression, got ${simpDev.length} points`);
		assert.ok(simpDev.length >= 5);

		// Verify every original sample is within 0.015m of piecewise-linear interpolation
		let seg = 0;
		for (const p of deviated) {
			while (seg < simpDev.length - 2 && simpDev[seg + 1][0] < p.md) seg++;
			const [m0, z0] = simpDev[seg];
			const [m1, z1] = simpDev[seg + 1];
			const interp = z0 + ((p.md - m0) / (m1 - m0)) * (z1 - z0);
			assert.ok(Math.abs(interp - p.tvdss) <= 0.015);
		}
	} finally {
		await server.close();
	}
});

test('buildGutterDecor keeps dual depth and zone labels strictly in left gutter (x <= 0)', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { buildGutterDecor, computeZoneColumnLayout, DUAL_DEPTH_WIDTH, ZONE_COLUMN_WIDTH } =
			await server.ssrLoadModule('/src/lib/utils/wellPlotExport.ts');

		const ticks = {
			primary: [
				{ text: '4000', pct: 10 },
				{ text: '4200', pct: 60 }
			],
			primaryMinor: [20, 30, 40, 50],
			secondary: [
				{ text: '3900', pct: 12 },
				{ text: '4100', pct: 62 }
			]
		};
		const zoneLayout = computeZoneColumnLayout(
			[
				{ name: 'S1.5T', topM: 1200, botM: 1205, color: 'rgba(37,99,235,0.08)', tooltip: 'S1.5T' },
				{ name: 'S1.5B', topM: 1205, botM: 1500, color: 'rgba(22,163,74,0.08)', tooltip: 'S1.5B' }
			],
			[1500, 1150],
			600
		);

		const decor = buildGutterDecor(ticks, true, DUAL_DEPTH_WIDTH, zoneLayout, ZONE_COLUMN_WIDTH);
		const totalW = DUAL_DEPTH_WIDTH + ZONE_COLUMN_WIDTH;

		// All pixel-anchored shapes must remain inside [-totalW, 0] (never overlapping Track 1 GR)
		for (const s of decor.shapes) {
			if (s.xsizemode === 'pixel') {
				assert.ok(s.x0 >= -totalW - 0.1 && s.x0 <= 0.1, `shape x0 out of gutter: ${s.x0}`);
				assert.ok(s.x1 >= -totalW - 0.1 && s.x1 <= 0.1, `shape x1 out of gutter: ${s.x1}`);
			}
		}

		// Both primary, secondary, and zone labels should be present and shifted left (xshift < 0)
		const texts = decor.annotations.map((a) => a.text);
		assert.ok(texts.includes('4000'));
		assert.ok(texts.includes('3900'));
		assert.ok(texts.includes('S1.5T'));
		assert.ok(texts.includes('S1.5B'));
		for (const a of decor.annotations) {
			assert.ok(a.xshift < 0, `annotation ${a.text} should sit in left gutter`);
		}
	} finally {
		await server.close();
	}
});

test('buildInteractiveHtml embeds dual depth and zone gutter with valid inline JS', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { buildInteractiveHtml, DUAL_DEPTH_WIDTH, ZONE_COLUMN_WIDTH } =
			await server.ssrLoadModule('/src/lib/utils/wellPlotExport.ts');

		const html = buildInteractiveHtml({
			title: 'BAYAN-005 well log',
			css: 'body { color: #000; }',
			headerBlock: { outerHTML: '<div id="hdr">Reference TVDSS ZONES</div>' },
			width: 1280,
			height: 700,
			plotlySource: 'window.Plotly = {};',
			data: [{ x: [40, 80], y: [1000, 1100], type: 'scatter' }],
			layout: { yaxis: { range: [1100, 1000] } },
			imageFilename: 'BAYAN-005',
			gutter: {
				unit: 'ft',
				effectiveDepthIndex: 'MD',
				showDualDepth: true,
				depthTrackWidth: DUAL_DEPTH_WIDTH,
				zoneTrackWidth: ZONE_COLUMN_WIDTH,
				mdTvdssPairs: [
					[1000, 950],
					[1100, 1045]
				],
				zones: [
					{
						name: 'S1.5T',
						topM: 1020,
						botM: 1060,
						color: 'rgba(37,99,235,0.08)',
						tooltip: 'S1.5T — 3346.5ft MD'
					}
				]
			}
		});

		assert.match(html, /id="qpp-stage"/);
		assert.match(html, /id="qpp-gutter"/);
		assert.match(html, new RegExp(`width:\\s*${DUAL_DEPTH_WIDTH + ZONE_COLUMN_WIDTH}px`));
		assert.match(html, /"showDualDepth":true/);
		assert.match(html, /"mdTvdssPairs":\[\[1000,950\],\[1100,1045\]\]/);
		assert.match(html, /"name":"S1.5T"/);
		assert.match(html, /plotly_relayouting/);

		// Extract the second <script> block (our interactive gutter script) and verify syntax
		const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
		assert.equal(scripts.length, 2);
		assert.doesNotThrow(() => new Function(scripts[1]));
	} finally {
		await server.close();
	}
});

test('LogTrackCanvas SSR renders dedicated ZONES column when tops exist and omits it when empty', async () => {
	const previousCancelAnimationFrame = globalThis.cancelAnimationFrame;
	globalThis.cancelAnimationFrame = () => {};
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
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
			TVDSS: [800, 840, 880],
			GR: [45, 60, 55]
		};
		wellData.tops = [
			{ name: 'S1.5T', depth: 1020 },
			{ name: 'S1.5B', depth: 1060 }
		];
		workbench.cursorDepth = 1050;

		const withTopsHtml = render(LogTrackCanvas).body;
		assert.match(withTopsHtml, /Reference/);
		assert.match(withTopsHtml, /TVDSS/);
		assert.match(withTopsHtml, /ZONES/);
		assert.match(withTopsHtml, /S1\.5T/);
		assert.match(withTopsHtml, /S1\.5B/);

		wellData.tops = [];
		const withoutTopsHtml = render(LogTrackCanvas).body;
		assert.doesNotMatch(withoutTopsHtml, />ZONES</);
	} finally {
		await server.close();
		globalThis.cancelAnimationFrame = previousCancelAnimationFrame;
	}
});

test('caliInToTrack1X and buildCaliBsFillSeries map 6-16 in to right half with crossing interpolation', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { caliInToTrack1X, buildCaliBsFillSeries } = await server.ssrLoadModule(
			'/src/lib/utils/trackLayout.ts'
		);

		assert.equal(caliInToTrack1X(6), 100);
		assert.equal(caliInToTrack1X(8.5), 125);
		assert.equal(caliInToTrack1X(16), 200);
		assert.equal(caliInToTrack1X(4), 100); // clamped above left half
		assert.equal(caliInToTrack1X(null), null);

		// Crosses BS=8.5 from 7.5 (mudcake) -> 10.5 (washout) between depths 1000 and 1003
		// Exact crossing at t = 1/3 -> depth 1001, x = 125; then a null gap at 1004; then washout at 1005
		const cali = [7.5, 10.5, null, 9.5];
		const bs = [8.5, 8.5, 8.5, 8.5];
		const depths = [1000, 1003, 1004, 1005];
		const res = buildCaliBsFillSeries(cali, bs, depths);

		assert.equal(res.hasWashout, true);
		assert.equal(res.hasMudcake, true);

		// Crossing point at depth 1001 should exist with bsX === washoutX === mudcakeX === 125
		const crossIdx = res.y.findIndex((d) => Math.abs(d - 1001) < 1e-6);
		assert.ok(crossIdx >= 0, 'Expected interpolated crossing point at depth 1001');
		assert.equal(res.bsX[crossIdx], 125);
		assert.equal(res.washoutX[crossIdx], 125);
		assert.equal(res.mudcakeX[crossIdx], 125);

		// Across the null gap at 1004, washout and mudcake must pinch to bsX (zero area)
		const gapIdx = res.y.indexOf(1004);
		assert.ok(gapIdx >= 0);
		assert.equal(res.washoutX[gapIdx], res.bsX[gapIdx]);
		assert.equal(res.mudcakeX[gapIdx], res.bsX[gapIdx]);

		// Every fill coordinate stays inside Track 1 right half [100, 200]
		for (let i = 0; i < res.y.length; i++) {
			assert.ok(res.washoutX[i] >= res.bsX[i] && res.washoutX[i] <= 200);
			assert.ok(res.mudcakeX[i] <= res.bsX[i] && res.mudcakeX[i] >= 100);
		}
	} finally {
		await server.close();
	}
});

test('computePerfColumnLayout de-collides close DST/perf intervals and renders strictly in left gutter', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const {
			computePerfColumnLayout,
			computeZoneColumnLayout,
			buildGutterDecor,
			buildInteractiveHtml,
			DUAL_DEPTH_WIDTH,
			ZONE_COLUMN_WIDTH,
			PERF_COLUMN_WIDTH
		} = await server.ssrLoadModule('/src/lib/utils/wellPlotExport.ts');

		const perfs = [
			{ name: 'DST2', topM: 3180, botM: 3560, tooltip: 'DST2' },
			{ name: 'DST1A', topM: 3710, botM: 3718, tooltip: 'DST1A' },
			{ name: 'DST1B', topM: 3719, botM: 3726, tooltip: 'DST1B' }
		];
		const heightPx = 600;
		const perfLayout = computePerfColumnLayout(perfs, [4000, 3000], heightPx, { minGapPx: 14 });
		assert.equal(perfLayout.length, 3);

		// Tightly spaced DST1A and DST1B must be separated by >= 14px
		const d1aPx = (perfLayout[1].labelPct / 100) * heightPx;
		const d1bPx = (perfLayout[2].labelPct / 100) * heightPx;
		assert.ok(d1bPx - d1aPx >= 13.99, `Expected >= 14px gap, got ${d1bPx - d1aPx}`);
		assert.ok(perfLayout[1].shifted || perfLayout[2].shifted);

		// PNG gutter decor places depth, zones, and perf rail strictly inside [-totalW, 0]
		const zoneLayout = computeZoneColumnLayout(
			[{ name: 'Fulmar', topM: 3720, botM: 3900, color: 'rgba(37,99,235,0.08)', tooltip: 'Fulmar' }],
			[4000, 3000],
			heightPx
		);
		const decor = buildGutterDecor(
			{ primary: [{ text: '3500', pct: 50 }], primaryMinor: [], secondary: [] },
			true,
			DUAL_DEPTH_WIDTH,
			zoneLayout,
			ZONE_COLUMN_WIDTH,
			perfLayout,
			PERF_COLUMN_WIDTH
		);
		const totalW = DUAL_DEPTH_WIDTH + ZONE_COLUMN_WIDTH + PERF_COLUMN_WIDTH;
		for (const s of decor.shapes) {
			if (s.xsizemode === 'pixel') {
				assert.ok(s.x0 >= -totalW - 0.1 && s.x0 <= 0.1);
				assert.ok(s.x1 >= -totalW - 0.1 && s.x1 <= 0.1);
			}
		}
		const annTexts = decor.annotations.map((a) => a.text);
		assert.ok(annTexts.includes('DST2'));
		assert.ok(annTexts.includes('Fulmar'));

		// Interactive HTML includes perfTrackWidth, perfs data, and syntactically valid JS
		const html = buildInteractiveHtml({
			title: '30-7a-6 well log',
			css: '',
			headerBlock: { outerHTML: '<div>PERF DST</div>' },
			width: 1280,
			height: 600,
			plotlySource: 'window.Plotly = {};',
			data: [],
			layout: { yaxis: { range: [4000, 3000] } },
			imageFilename: '30-7a-6',
			gutter: {
				unit: 'ft',
				effectiveDepthIndex: 'MD',
				showDualDepth: true,
				depthTrackWidth: DUAL_DEPTH_WIDTH,
				zoneTrackWidth: ZONE_COLUMN_WIDTH,
				perfTrackWidth: PERF_COLUMN_WIDTH,
				mdTvdssPairs: [
					[3000, 2950],
					[4000, 3920]
				],
				zones: [],
				perfs
			}
		});
		assert.match(html, new RegExp(`width:\\s*${totalW}px`));
		assert.match(html, /"name":"DST2"/);
		const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
		assert.doesNotThrow(() => new Function(scripts[1]));
	} finally {
		await server.close();
	}
});

test('LogTrackCanvas SSR renders PERF/DST rail when perforations exist and collapses when empty', async () => {
	const previousCancelAnimationFrame = globalThis.cancelAnimationFrame;
	globalThis.cancelAnimationFrame = () => {};
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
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
			GR: [45, 60, 55]
		};
		wellData.tops = [{ name: 'Fulmar', depth: 1020 }];
		wellData.perforations = [{ name: 'DST1', top: 1030, bottom: 1070 }];
		workbench.cursorDepth = 1050;

		const withPerfHtml = render(LogTrackCanvas).body;
		assert.match(withPerfHtml, /PERF/);
		assert.match(withPerfHtml, /DST1/);

		wellData.perforations = [];
		const withoutPerfHtml = render(LogTrackCanvas).body;
		assert.doesNotMatch(withoutPerfHtml, />PERF</);
	} finally {
		await server.close();
		globalThis.cancelAnimationFrame = previousCancelAnimationFrame;
	}
});

test('rhobToTrack3X maps Standard (1.95-2.95) and Unconsolidated Sandstone (1.85-2.85) scales onto Track 3', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { rhobToTrack3X } = await server.ssrLoadModule('/src/lib/utils/trackLayout.ts');
		const near = (a, b) => Math.abs(a - b) < 1e-9;

		// Standard 1.95..2.95 -> NPHI 0.45..-0.15
		assert.ok(near(rhobToTrack3X(1.95, 'standard'), 0.45));
		assert.ok(near(rhobToTrack3X(2.95, 'standard'), -0.15));
		assert.ok(near(rhobToTrack3X(2.70, 'standard'), 0.0));

		// Unconsolidated sandstone 1.85..2.85 -> NPHI 0.45..-0.15
		assert.ok(near(rhobToTrack3X(1.85, 'unconsolidated'), 0.45));
		assert.ok(near(rhobToTrack3X(2.85, 'unconsolidated'), -0.15));
		// Quartz matrix (2.65 g/cc) aligns with limestone-calibrated NPHI = -0.03 v/v
		assert.ok(near(rhobToTrack3X(2.65, 'unconsolidated'), -0.03));
		assert.equal(rhobToTrack3X(null, 'unconsolidated'), null);
	} finally {
		await server.close();
	}
});

test('LogTrackCanvas hides absent curves from track headers and annotates active RHOB_DEN_CORR', async () => {
	const previousCancelAnimationFrame = globalThis.cancelAnimationFrame;
	globalThis.cancelAnimationFrame = () => {};
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
		const { default: LogTrackCanvas } = await server.ssrLoadModule(
			'/src/lib/components/workbench/LogTrackCanvas.svelte'
		);
		const { render } = await server.ssrLoadModule('svelte/server');

		// Well with RT, RM, RXO, RHOB, RHOB_DEN_CORR, NPHI, DTC — but NO RS, PEF, DRHO, or CORE
		wellData.coreSamples = [];
		wellData.curves = {
			DEPT: [1000, 1050, 1100],
			GR: [45, 60, 55],
			RT: [20, 30, 25],
			RM: [18, 28, 24],
			RXO: [12, 15, 14],
			RHOB: [2.2, 2.3, 2.25],
			RHOB_DEN_CORR: [2.35, 2.3, 2.25],
			DEN_CORR_FLAG: [1, 0, 0],
			NPHI: [0.25, 0.22, 0.24],
			DTC: [85, 80, 82],
			PHIT: [0.22, 0.2, 0.21],
			PERM: [50, 40, 45]
		};
		workbench.cursorDepth = 1050;

		const sparseHtml = render(LogTrackCanvas).body;
		assert.match(sparseHtml, /RT \(Ω·m\)/);
		assert.match(sparseHtml, /RM \(Ω·m\)/);
		assert.match(sparseHtml, /RXO \(Ω·m\)/);
		assert.match(sparseHtml, /RHOB_DEN_CORR ►/);
		assert.doesNotMatch(sparseHtml, /RS \(Ω·m\)/);
		assert.doesNotMatch(sparseHtml, /PEF \(b\/e\)/);
		assert.doesNotMatch(sparseHtml, /DRHO \(g\/cc\)/);
		assert.doesNotMatch(sparseHtml, /CALI\/BS/);
		assert.doesNotMatch(sparseHtml, /\/CORE/);

		// Now populate alias curves (LLS -> RS, PEFZ -> PEF, DRHO, RHOB_SYN, CPORE)
		wellData.curves = {
			...wellData.curves,
			LLS: [15, 20, 18],
			PEFZ: [2.1, 2.3, 2.2],
			DRHO: [0.02, 0.01, 0.03],
			RHOB_SYN: [2.34, 2.29, 2.26],
			CPORE: [0.21, 0.19, 0.2]
		};
		const richHtml = render(LogTrackCanvas).body;
		assert.match(richHtml, /RS \(Ω·m\)/);
		assert.match(richHtml, /PEF \(b\/e\)/);
		assert.match(richHtml, /DRHO \(g\/cc\)/);
		assert.match(richHtml, /RHOB_DEN_CORR \/ SYN ►/);
		assert.match(richHtml, /PHIT\/CORE/);
	} finally {
		await server.close();
		globalThis.cancelAnimationFrame = previousCancelAnimationFrame;
	}
});

test('LogTrackCanvas hides FPT, Mud Gas, PERF, and curve headers when data exists only in inactive zones', async () => {
	const previousCancelAnimationFrame = globalThis.cancelAnimationFrame;
	globalThis.cancelAnimationFrame = () => {};
	const renderForSelectedZone = async (selectedZones) => {
		const server = await createServer({
			server: { middlewareMode: true, hmr: false },
			appType: 'custom'
		});
		try {
			const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
			const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
			const { default: LogTrackCanvas } = await server.ssrLoadModule(
				'/src/lib/components/workbench/LogTrackCanvas.svelte'
			);
			const { render } = await server.ssrLoadModule('svelte/server');

			// Zone-A (1000..1050): has FPT stations, Mud Gas peak, PERF interval, DTC, PEF, CORE
			// Zone-B (1100..1150): has only GR, RT, RHOB, NPHI, PHIT, PERM
			wellData.tops = [
				{ id: 't1', name: 'Zone-A', depth: 1000 },
				{ id: 't2', name: 'Zone-B', depth: 1100 }
			];
			wellData.zonesColumn = ['Zone-A', 'Zone-A', 'Zone-B', 'Zone-B'];
			wellData.pressureTests = [{ depth: 1020, pressure: 2050, mobility: 25 }];
			wellData.perforations = [{ id: 'p1', name: 'DST-1', top: 1010, bottom: 1040 }];
			wellData.mudGasPeaks = [{ id: 'mg1', depth: 1025, c1: 5000, c2: 500, c3: 100 }];
			wellData.coreSamples = [{ depth: 1030, porosity: 0.22, permeability: 120 }];
			wellData.curves = {
				DEPT: [1000, 1050, 1100, 1150],
				GR: [45, 55, 60, 65],
				RT: [20, 25, 10, 12],
				RHOB: [2.25, 2.3, 2.35, 2.4],
				NPHI: [0.24, 0.22, 0.2, 0.18],
				DTC: [85, 82, null, null],
				PEF: [2.4, 2.5, null, null],
				PHIT: [0.22, 0.2, 0.18, 0.17],
				PERM: [80, 60, 20, 15]
			};

			workbench.selectedZones = selectedZones;
			workbench.depthFilter = null;
			return render(LogTrackCanvas).body;
		} finally {
			await server.close();
		}
	};

	try {
		// Filter to Zone-B (inactive Zone-A holds FPT, Mud Gas, PERF, DTC, PEF, CORE)
		const zoneBHtml = await renderForSelectedZone(['Zone-B']);
		assert.doesNotMatch(zoneBHtml, /FPT EXC/);
		assert.doesNotMatch(zoneBHtml, /MUD GAS/);
		assert.doesNotMatch(zoneBHtml, />PERF</);
		assert.doesNotMatch(zoneBHtml, /DTC \(µs\/ft\)/);
		assert.doesNotMatch(zoneBHtml, /PEF \(b\/e\)/);
		assert.doesNotMatch(zoneBHtml, /PHIT\/CORE/);

		// Switch to Zone-A -> all tracks and curve headers present in Zone-A appear
		const zoneAHtml = await renderForSelectedZone(['Zone-A']);
		assert.match(zoneAHtml, /FPT EXC/);
		assert.match(zoneAHtml, /MUD GAS/);
		assert.match(zoneAHtml, />PERF</);
		assert.match(zoneAHtml, /DTC \(µs\/ft\)/);
		assert.match(zoneAHtml, /PEF \(b\/e\)/);
		assert.match(zoneAHtml, /PHIT\/CORE/);
	} finally {
		globalThis.cancelAnimationFrame = previousCancelAnimationFrame;
	}
});

test('publication print typography scale, auto zone width, and standalone vector SVG composition', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const {
			computePrintTypographyScale,
			computeZoneColumnWidthForLabels,
			buildGutterDecor,
			computeZoneColumnLayout,
			composeStaticSvg,
			ZONE_COLUMN_WIDTH
		} = await server.ssrLoadModule('/src/lib/utils/wellPlotExport.ts');

		// Screen mode -> 1.0x
		assert.equal(computePrintTypographyScale(1280, null), 1);

		// 170 mm double-column at 1280 CSS px -> scales up so 8px base hits >= 7.5 pt (capped at 2.25)
		const scale170 = computePrintTypographyScale(1280, 170, 7.5, 8);
		assert.ok(scale170 > 1.8 && scale170 <= 2.25, `Expected ~2.25 scale, got ${scale170}`);

		// Long zone names (e.g. Layer_12_Broom) expand the zone column beyond 80px and avoid truncation
		const zones = [
			{
				name: 'Layer_12_Broom',
				topM: 3100,
				botM: 3180,
				color: 'rgba(37,99,235,0.08)',
				tooltip: 'Layer_12_Broom'
			},
			{
				name: 'Etive_Wet_Sand',
				topM: 3180,
				botM: 3250,
				color: 'rgba(22,163,74,0.08)',
				tooltip: 'Etive_Wet_Sand'
			}
		];
		const autoZoneW = computeZoneColumnWidthForLabels(zones, { fontScale: 1.5 });
		assert.ok(autoZoneW > ZONE_COLUMN_WIDTH, `Expected auto width > ${ZONE_COLUMN_WIDTH}, got ${autoZoneW}`);

		const zoneLayout = computeZoneColumnLayout(zones, [3250, 3100], 600);
		const decor = buildGutterDecor(
			{ primary: [{ text: '3150', pct: 33 }], primaryMinor: [], secondary: [] },
			false,
			56,
			zoneLayout,
			autoZoneW,
			null,
			0,
			{ fontScale: 1.5 }
		);
		const zoneTexts = decor.annotations.map((a) => a.text);
		assert.ok(zoneTexts.includes('Layer_12_Broom'), `Expected untruncated Layer_12_Broom, got ${zoneTexts}`);
		const depthAnn = decor.annotations.find((a) => a.text === '3150');
		assert.ok(depthAnn && depthAnn.font.size >= 13, `Expected scaled depth font, got ${depthAnn?.font?.size}`);

		// Standalone SVG carries physical 170mm dimensions, pure native SVG header (zero foreignObject),
		// and preserves Plotly vector group so GNOME Image Viewer (librsvg), Inkscape & Illustrator render it
		const mockPlotSvg =
			'data:image/svg+xml;charset=utf-8,' +
			encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg"><g class="cartesianlayer"><path d="M0 0 L10 10"/></g></svg>');
		const svg = composeStaticSvg({
			headerSvgGroup: '<g class="qpp-header"><text x="14" y="26">2/05-H1</text></g>',
			headerHeight: 120,
			plotSvgDataUrl: mockPlotSvg,
			cssWidth: 1280,
			plotCssHeight: 680,
			printWidthMm: 170
		});
		assert.match(svg, /width="170mm"/);
		assert.match(svg, /viewBox="0 0 1280 800"/);
		assert.doesNotMatch(svg, /<foreignObject/);
		assert.match(svg, /<g class="qpp-header">/);
		assert.match(svg, /2\/05-H1/);
		assert.match(svg, /<g transform="translate\(0, 120\)"><g class="cartesianlayer">/);
	} finally {
		await server.close();
	}
});

test('colorblind-safe fluid encoding separates oil, gas, and bad-hole via Okabe-Ito hues and patterns', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { getFluidVisualEncoding } = await server.ssrLoadModule(
			'/src/lib/utils/petrophysicsColors.ts'
		);
		const { buildBulkVolumeTraces, computeBulkVolumeSeries } = await server.ssrLoadModule(
			'/src/lib/utils/bulkVolumes.ts'
		);

		const cb = getFluidVisualEncoding('colorblind');
		// Bad-hole is charcoal hatched, never red; gas is vermilion stippled; oil is solid teal
		assert.equal(cb.badhole.fillpattern?.shape, '/');
		assert.equal(cb.gas.fillpattern?.shape, '.');
		assert.equal(cb.oil.fillpattern, undefined);
		assert.notEqual(cb.oil.hex, cb.gas.hex);
		assert.notEqual(cb.badhole.swatchBg, cb.gas.hex);

		const series = computeBulkVolumeSeries({
			depths: [3000, 3001, 3002],
			phit: [0.22, 0.22, 0.22],
			phie: [0.2, 0.2, 0.2],
			swt: [0.25, 0.25, 0.25],
			gasFlag: [1, 1, 1]
		});
		const traces = buildBulkVolumeTraces(series, [3000, 3001, 3002], {
			paletteMode: 'colorblind',
			splitMovableResidual: false
		});
		const gasTrace = traces.find((t) => t.name === 'BV_OBM_GAS_FILL');
		assert.ok(gasTrace, 'Expected BV_OBM_GAS_FILL trace');
		assert.equal(gasTrace.fillpattern?.shape, '.');
	} finally {
		await server.close();
	}
});

test('LogTrackCanvas expands Track 3 header height beyond 76px when all 7 density-neutron-sonic rows are present', async () => {
	const previousCancelAnimationFrame = globalThis.cancelAnimationFrame;
	globalThis.cancelAnimationFrame = () => {};
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		appType: 'custom'
	});
	try {
		const { wellData } = await server.ssrLoadModule('/src/lib/state/wellData.svelte.ts');
		const { workbench } = await server.ssrLoadModule('/src/lib/state/workbench.svelte.ts');
		const { default: LogTrackCanvas } = await server.ssrLoadModule(
			'/src/lib/components/workbench/LogTrackCanvas.svelte'
		);
		const { render } = await server.ssrLoadModule('svelte/server');

		workbench.selectedZones = [];
		workbench.depthFilter = null;
		wellData.curves = {
			DEPT: [3000, 3005],
			GR: [40, 50],
			RT: [20, 25],
			RHOB: [2.25, 2.3],
			RHOB_DEN_CORR: [2.35, 2.38],
			DEN_CORR_FLAG: [1, 1],
			NPHI: [0.24, 0.22],
			NPHI_NEU_CORR: [0.21, 0.2],
			NEU_CORR_FLAG: [1, 1],
			DTC: [85, 82],
			PEF: [2.4, 2.5],
			DRHO: [0.05, 0.08]
		};

		const html = render(LogTrackCanvas).body;
		// 7 rows * 12 + 8 = 92px (previously capped at 76px and omitted NPHI_NEU_CORR)
		assert.match(html, /height:\s*92px/);
		assert.match(html, /RHOB_DEN_CORR/);
		assert.match(html, /NPHI_NEU_CORR/);
		assert.match(html, /DRHO \(g\/cc\)/);
	} finally {
		await server.close();
		globalThis.cancelAnimationFrame = previousCancelAnimationFrame;
	}
});
