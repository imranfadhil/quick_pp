import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';
import {
	computeMinTracksWidthPx,
	computeRecommendedExportWidth,
	getTrackLayout,
	TRACK_LAYOUT
} from '../src/lib/utils/trackLayout.ts';
import {
	DEFAULT_BULK_VOL_SCALE,
	buildBulkVolumeTraces,
	computeBulkVolumeSeries,
	lookupBulkVolumeAtIndex
} from '../src/lib/utils/bulkVolumes.ts';
import { buildBulkVolumesQcPlot } from '../src/lib/utils/bulkVolumesQc.ts';

test('getTrackLayout maintains exact 0..100% bounds across all optional-track combinations', () => {
	for (const showFpt of [false, true]) {
		for (const showMudGas of [false, true]) {
			for (const showBulkVol of [false, true]) {
				for (const showDrt of [false, true]) {
					const layout = getTrackLayout(showFpt, showMudGas, showBulkVol, showDrt);
					assert.equal(layout.fpt !== null, showFpt);
					assert.equal(layout.drt !== null, showDrt);
					assert.equal(layout.mudGas !== null, showMudGas);
					assert.equal(layout.bulkVol !== null, showBulkVol);

					const ordered = [
						layout.gr,
						layout.res,
						layout.porLogs,
						layout.litho,
						layout.porosity,
						layout.perm,
						...(layout.fpt ? [layout.fpt] : []),
						...(layout.drt ? [layout.drt] : []),
						layout.sat,
						...(layout.mudGas ? [layout.mudGas] : []),
						...(layout.bulkVol ? [layout.bulkVol] : [])
					];

					assert.equal(ordered[0].left, 0);
					assert.equal(ordered[0].domain[0], 0);
					const last = ordered[ordered.length - 1];
					assert.ok(Math.abs(last.left + last.width - 100) < 1e-3);
					assert.equal(last.domain[1], 1);

					for (let i = 1; i < ordered.length; i++) {
						assert.ok(
							ordered[i].left > ordered[i - 1].left + ordered[i - 1].width,
							`tracks must have positive gap (fpt=${showFpt}, drt=${showDrt}, mg=${showMudGas}, bv=${showBulkVol})`
						);
					}

					if (showBulkVol) {
						assert.equal(last, layout.bulkVol, 'Bulk Volumes must always be the last rightmost track');
					}
				}
			}
		}
	}

	// Backward compatibility when showBulkVol is false and showDrt is true
	assert.deepEqual(getTrackLayout(false, false, false).sat, TRACK_LAYOUT.sat);
	assert.ok(
		computeMinTracksWidthPx(getTrackLayout(false, false, false, true)) >
			computeMinTracksWidthPx(getTrackLayout(false, false, false, false))
	);
	assert.ok(
		computeMinTracksWidthPx(getTrackLayout(false, false, true)) >
			computeMinTracksWidthPx(getTrackLayout(false, false, false))
	);
	assert.ok(
		computeRecommendedExportWidth(getTrackLayout(true, true, true)) >
			computeRecommendedExportWidth(getTrackLayout(false, false, false))
	);
});

test('computeBulkVolumeSeries enforces mass balance in WBM and emits phase-colored residual & movable traces', () => {
	const depths = [1000, 1001, 1002, 1003];
	const series = computeBulkVolumeSeries({
		depths,
		phit: [0.25, 0.22, 0.18, 0.20],
		phie: [0.21, 0.18, 0.14, 0.16],
		swt: [0.20, 0.30, 0.40, 1.0],
		sxot: [0.75, 0.78, 0.80, 1.0],
		sxoTier: [1, 1, 1, 1],
		gasFlag: [1, 0, 0, 0],
		oilFlag: [0, 1, 0, 0],
		uncFlag: [0, 0, 1, 0],
		swirr: [0.15, 0.20, 0.25, 0.20],
		swirrBasis: 'total'
	});

	assert.equal(series.hasValidData, true);
	assert.equal(series.provenance, 'rxo');
	assert.equal(series.provenanceLabel, 'Rxo');
	assert.equal(series.hasSwirr, true);

	for (let i = 0; i < depths.length; i++) {
		const sum =
			(series.cbw[i] ?? 0) +
			(series.bvwe[i] ?? 0) +
			(series.bvhRes[i] ?? 0) +
			(series.bvhMov[i] ?? 0);
		assert.ok(Math.abs(sum - (series.phit[i] ?? 0)) < 1e-9, `closure failed at sample ${i}`);
	}

	const traces = buildBulkVolumeTraces(series, depths);
	const names = new Set(traces.map((t) => t.name));
	assert.equal(DEFAULT_BULK_VOL_SCALE, 0.3);
	assert.ok(names.has('BV_CBW_FILL'));
	assert.ok(names.has('BV_BVWE_FILL'));
	assert.ok(names.has('BV_RES_GAS_FILL'));
	assert.ok(names.has('BV_MOV_GAS_FILL'));
	assert.ok(names.has('BV_RES_OIL_FILL'));
	assert.ok(names.has('BV_MOV_OIL_FILL'));
	assert.ok(names.has('BV_RES_UNCONFIRMED_FILL'));
	assert.ok(names.has('BV_MOV_UNCONFIRMED_FILL'));
	assert.ok(names.has('BVW_IRR'));
	assert.ok(names.has('PHIT_BV'));
	assert.ok(!names.has('BV_OBM_OIL_FILL'));

	// Residual HC traces carry diagonal '/' hatching for clear contrast against solid Movable HC
	const resOilTrace = traces.find((t) => t.name === 'BV_RES_OIL_FILL');
	assert.equal(resOilTrace?.fillpattern?.shape, '/');

	// Toggling Sxo OFF collapses WBM Bulk Volumes cleanly to unified Total HC
	const collapsed = buildBulkVolumeTraces(series, depths, { splitMovableResidual: false });
	const collapsedNames = new Set(collapsed.map((t) => t.name));
	assert.ok(collapsedNames.has('BV_OBM_OIL_FILL'));
	assert.ok(!collapsedNames.has('BV_RES_OIL_FILL'));
	assert.ok(!collapsedNames.has('BV_MOV_OIL_FILL'));
	assert.ok(!collapsedNames.has('BVH_SPLIT'));

	const gasInfo = lookupBulkVolumeAtIndex(series, 0);
	assert.ok(gasInfo !== null);
	assert.equal(gasInfo.phase, 'gas');
	assert.equal(gasInfo.isObm, false);
	assert.ok(gasInfo.mhi !== null && Math.abs(gasInfo.mhi - 0.2 / 0.75) < 1e-6);
	assert.ok(gasInfo.movablePct !== null && gasInfo.movablePct > 65);
});

test('computeBulkVolumeSeries renders NON_RESERVOIR and source-rock intervals as muted non_reservoir, never amber unconfirmed HC', () => {
	const depths = [11800, 11801, 11802, 11803];
	const series = computeBulkVolumeSeries({
		depths,
		phit: [0.16, 0.15, 0.24, 0.20],
		phie: [0.04, 0.03, 0.21, 0.16],
		swt: [0.55, 0.60, 0.22, 0.38],
		sxot: [0.80, 0.82, 0.78, 0.80],
		sxoTier: [2, 2, 2, 2],
		gasFlag: [0, 0, 0, 0],
		oilFlag: [0, 0, 1, 0],
		uncFlag: [0, 0, 0, 1],
		hcFlag: [0, 0, 1, 1],
		fluidType: ['NON_RESERVOIR', 'NON_RESERVOIR', 'OIL', 'UNCONFIRMED'],
		sourceRockFlag: [1, 0, 0, 0]
	});

	assert.equal(series.phase[0], 'non_reservoir');
	assert.equal(series.phase[1], 'non_reservoir');
	assert.equal(series.phase[2], 'oil');
	assert.equal(series.phase[3], 'unconfirmed');

	const traces = buildBulkVolumeTraces(series, depths);
	const names = new Set(traces.map((t) => t.name));
	assert.ok(names.has('BV_NON_RES_FILL'));
	assert.ok(names.has('BV_MOV_OIL_FILL'));
	assert.ok(names.has('BV_MOV_UNCONFIRMED_FILL'));

	// Residual/movable split divider line must be suppressed in non-reservoir samples
	const splitTrace = traces.find((t) => t.name === 'BVH_SPLIT');
	assert.ok(splitTrace);
	assert.equal(splitTrace.x[0], null);
	assert.equal(splitTrace.x[1], null);
	assert.ok(typeof splitTrace.x[2] === 'number');
});

test('computeBulkVolumeSeries collapses Residual and Movable HC to Total HC in OBM/SBM wells', () => {
	const depths = [2000, 2001, 2002];
	const series = computeBulkVolumeSeries({
		depths,
		phit: [0.24, 0.22, 0.20],
		phie: [0.20, 0.18, 0.16],
		swt: [0.25, 0.35, 1.0],
		sxoEst: [0.25, 0.35, 1.0], // Even if porosity SXO_EST is present, OBM must collapse!
		oilFlag: [1, 0, 0],
		gasFlag: [0, 1, 0],
		holeSections: [{ top: 1900, bottom: 2200, mud_type: 'OBM' }]
	});

	assert.equal(series.provenance, 'obm');
	assert.equal(series.provenanceLabel, 'OBM');
	assert.deepEqual(series.isObm, [true, true, true]);
	assert.deepEqual(series.bvhRes, [null, null, null]);
	assert.deepEqual(series.bvhMov, [null, null, null]);

	for (let i = 0; i < depths.length; i++) {
		const sum = (series.cbw[i] ?? 0) + (series.bvwe[i] ?? 0) + (series.bvhc[i] ?? 0);
		assert.ok(Math.abs(sum - (series.phit[i] ?? 0)) < 1e-9);
	}

	const traces = buildBulkVolumeTraces(series, depths);
	const names = new Set(traces.map((t) => t.name));
	assert.ok(names.has('BV_OBM_OIL_FILL'));
	assert.ok(names.has('BV_OBM_GAS_FILL'));
	assert.ok(!names.has('BV_RES_OIL_FILL'));
	assert.ok(!names.has('BV_MOV_OIL_FILL'));

	const info = lookupBulkVolumeAtIndex(series, 0);
	assert.ok(info !== null);
	assert.equal(info.isObm, true);
	assert.equal(info.bvhRes, null);
	assert.equal(info.bvhMov, null);
	assert.ok(Math.abs(info.bvhc - 0.24 * 0.75) < 1e-9);
});

test('LogTrackCanvas SSR renders Bulk Volumes track header & inspection readout in WBM and OBM modes', async () => {
	const previousCancelAnimationFrame = globalThis.cancelAnimationFrame;
	globalThis.cancelAnimationFrame = () => {};
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		optimizeDeps: { noDiscovery: true },
		appType: 'custom',
		plugins: [
			{
				name: 'enable-inspection-for-bulkvol-test',
				enforce: 'pre',
				transform(code, id) {
					if (!id.endsWith('LogTrackCanvas.svelte')) return;
					return code.replace(
						'let showInspectionLine = $state(false);',
						'let showInspectionLine = $state(true);'
					);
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
			DEPT: [1000, 1001, 1002],
			PHIT: [0.24, 0.24, 0.24],
			PHIE: [0.20, 0.20, 0.20],
			SWT: [0.25, 0.25, 0.25],
			SWE: [0.10, 0.10, 0.10],
			SXOT: [0.75, 0.75, 0.75],
			SXO_TIER: [1, 1, 1],
			OIL_FLAG: [1, 1, 1]
		};
		wellData.holeSections = [{ top: 900, bottom: 1200, mud_type: 'WBM' }];
		workbench.cursorDepth = 1001;

		const wbmHtml = render(LogTrackCanvas).body;
		assert.match(wbmHtml, /BULK VOL ►/);
		assert.match(wbmHtml, />Rxo</);
		assert.match(wbmHtml, /Res HC/);
		assert.match(wbmHtml, /Mov HC/);
		assert.match(wbmHtml, /Sw\/Sxo/);

		// Switch hole section to OBM -> collapses to Total HC with OBM provenance badge
		wellData.curves = {
			...wellData.curves,
			SXO_TIER: [0, 0, 0],
			SXOT: [NaN, NaN, NaN]
		};
		wellData.holeSections = [{ top: 900, bottom: 1200, mud_type: 'OBM' }];
		const obmHtml = render(LogTrackCanvas).body;
		assert.match(obmHtml, />OBM</);
		assert.match(obmHtml, /Tot HC/);
	} finally {
		await server.close();
		globalThis.cancelAnimationFrame = previousCancelAnimationFrame;
	}
});

test('buildBulkVolumesQcPlot builds Buckles + Sxo Mobility QC with clamping alert and brushed summary', () => {
	const curves = {
		DEPT: [1000, 1001, 1002, 1003, 1004, 1005],
		PHIT: [0.24, 0.23, 0.22, 0.25, 0.21, 0.20],
		PHIE: [0.20, 0.19, 0.18, 0.21, 0.17, 0.16],
		SWT: [0.25, 0.28, 0.30, 0.35, 0.40, 0.95],
		SWE: [0.10, 0.13, 0.14, 0.22, 0.26, 0.94],
		// 3 out of 5 HC Tier-1 points hit the Sxo == Sw floor -> triggers floor-clamping warning (60%)
		SXOT: [0.25, 0.28, 0.30, 0.78, 0.82, 1.0],
		SXOE: [0.10, 0.13, 0.14, 0.74, 0.78, 1.0],
		SXO_TIER: [1, 1, 1, 1, 1, 1],
		OIL_FLAG: [1, 1, 1, 1, 1, 0]
	};
	const vis = [0, 1, 2, 3, 4, 5];

	const dual = buildBulkVolumesQcPlot({
		curves,
		visibleIndices: vis,
		basis: 'total',
		viewMode: 'dual',
		colorBy: 'tier',
		phitCutoff: 0.08,
		swPayCutoff: 0.65,
		backendQc: {
			rxo_curve: 'MSFL',
			flush_exponent: 0.2,
			median_rmf: 0.24,
			median_rw: 0.06,
			rmf_over_rw: 4.0,
			tier_counts: { rxo: 6, poupon: 0, obm: 0, badhole_degraded: 0 },
			clamped_floor_pct: 60.0,
			clamped_ceil_pct: 0.0
		}
	});

	assert.equal(dual.summary.validSamples, 6);
	assert.equal(dual.summary.isPureObm, false);
	assert.equal(dual.summary.medianPayBvwIrr, null, 'absent SWIRR must yield null, never NaN');
	assert.equal(dual.summary.rxoCurve, 'MSFL');
	assert.equal(dual.summary.rmfOverRw, 4.0);
	assert.ok(dual.summary.maxClosureError < 1e-9);
	assert.equal(dual.summary.clampedFloorPct, 60);
	assert.ok(dual.summary.alerts.some((a) => a.severity === 'warn' && a.title.includes('floor-clamped')));

	// Both Buckles iso-lines and Mobility benchmarks present, plus lasso-ready customdata
	const names = new Set(dual.traces.map((t) => t.name));
	assert.ok(names.has('BVW=0.04'));
	assert.ok(names.has('Sxo = Sw (1:1)'));
	assert.ok(names.has('MHI = 0.7'));
	assert.ok(names.has('Poupon Sw^0.20'));
	const scatterWithCustomdata = dual.traces.filter((t) => t.mode === 'markers' && Array.isArray(t.customdata));
	assert.ok(scatterWithCustomdata.length >= 2);

	// Brushed scope focuses audit summary on the brushed indices
	const brushed = buildBulkVolumesQcPlot({
		curves,
		visibleIndices: vis,
		brushedIndices: new Set([3, 4]),
		basis: 'total'
	});
	assert.equal(brushed.summary.validSamples, 2);
	assert.match(brushed.summary.scopeLabel, /Selection \(2\)/);
	assert.equal(brushed.summary.clampedFloorPct, 0);
});

test('buildBulkVolumesQcPlot swaps lower mobility panel to zonal stacked bars in pure OBM wells', () => {
	const curves = {
		DEPT: [2000, 2001, 2050, 2051],
		PHIT: [0.24, 0.22, 0.18, 0.16],
		PHIE: [0.20, 0.18, 0.13, 0.11],
		SWT: [0.25, 0.30, 0.60, 0.90],
		OIL_FLAG: [1, 1, 0, 0],
		GAS_FLAG: [0, 0, 1, 0]
	};
	const res = buildBulkVolumesQcPlot({
		curves,
		visibleIndices: [0, 1, 2, 3],
		holeSections: [{ top: 1900, bottom: 2200, mud_type: 'OBM' }],
		tops: [
			{ name: 'Upper Sand', depth: 1990 },
			{ name: 'Lower Sand', depth: 2040 }
		],
		basis: 'total',
		viewMode: 'dual'
	});

	assert.equal(res.summary.isPureObm, true);
	assert.equal(res.summary.meanBvhRes, null);
	assert.equal(res.summary.meanBvhMov, null);
	assert.ok(res.summary.alerts.some((a) => a.title.includes('OBM')));
	assert.equal(res.layout.barmode, 'stack');

	const barTraces = res.traces.filter((t) => t.type === 'bar');
	assert.equal(barTraces.length, 3);
	assert.deepEqual(
		barTraces.map((t) => t.name),
		['Bound Water (CBW)', 'Effective Water (BVWE)', 'Total HC (OBM)']
	);
	assert.ok(!res.traces.some((t) => t.name === 'Sxo = Sw (1:1)'));
});

test('buildBulkVolumesQcPlot renders SWIRR irreducible trend, Depth colorscale, and clickable alert indices', () => {
	const curves = {
		DEPT: [3000, 3005, 3010, 3015, 3020, 3025, 3030, 3035],
		PHIT: [0.24, 0.23, 0.20, 0.19, 0.16, 0.15, 0.12, 0.11],
		PHIE: [0.21, 0.20, 0.17, 0.16, 0.13, 0.12, 0.09, 0.08],
		SWT: [0.22, 0.24, 0.36, 0.40, 0.48, 0.52, 0.85, 0.92],
		// SWIRR significantly below SWT in pay -> free water alert + SWIRR binned trend
		SWIRR: [0.18, 0.19, 0.22, 0.23, 0.26, 0.28, 0.32, 0.35],
		// 3 of 6 pay samples clamped at Sxo == Sw
		SXOT: [0.22, 0.24, 0.36, 0.78, 0.80, 0.82, 0.92, 0.96],
		SXO_TIER: [1, 1, 1, 1, 1, 1, 1, 1],
		OIL_FLAG: [1, 1, 1, 1, 1, 1, 0, 0]
	};
	const res = buildBulkVolumesQcPlot({
		curves,
		visibleIndices: [0, 1, 2, 3, 4, 5, 6, 7],
		basis: 'total',
		viewMode: 'dual',
		colorBy: 'depth',
		phitCutoff: 0.05,
		swPayCutoff: 0.65,
		depthUnit: 'ft',
		depthToDisplay: (m) => m * 3.28084
	});

	// SWIRR binned trend plotted on Buckles without numeric customdata
	const swirrTrace = res.traces.find((t) => t.name?.startsWith('SWIRR'));
	assert.ok(swirrTrace, 'expected SWIRR irreducible trend trace');
	assert.equal(swirrTrace.customdata, undefined);
	assert.ok(res.summary.medianPayBvw !== null);
	assert.ok(res.summary.medianPayBvwIrr !== null);
	assert.ok(res.summary.freeWaterPayPct !== null && res.summary.freeWaterPayPct >= 50);

	// Clickable alerts carry exact sample indices
	const floorAlert = res.summary.alerts.find((a) => a.title.includes('floor-clamped'));
	assert.deepEqual(floorAlert?.sampleIndices, [0, 1, 2]);
	const freeWaterAlert = res.summary.alerts.find((a) => a.title.includes('Free water in pay'));
	assert.deepEqual(freeWaterAlert?.sampleIndices, [2, 3, 4, 5]);

	// Continuous depth colorscale: single shared colorbar on Buckles, none on Mobility
	const bucklesDepth = res.traces.find((t) => t.name === 'Samples (by Depth)');
	const mobDepth = res.traces.find((t) => t.name === 'Mobility (by Depth)');
	assert.ok(bucklesDepth?.marker?.showscale === true);
	assert.equal(mobDepth?.marker?.showscale, false);
	assert.equal(bucklesDepth.marker.cmin, mobDepth.marker.cmin);
	assert.equal(bucklesDepth.marker.cmax, mobDepth.marker.cmax);
	assert.ok(res.layout.margin.r >= 70);
});
