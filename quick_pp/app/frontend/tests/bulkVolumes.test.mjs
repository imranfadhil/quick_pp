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
	buildBulkVolumeTraces,
	computeBulkVolumeSeries,
	lookupBulkVolumeAtIndex
} from '../src/lib/utils/bulkVolumes.ts';

test('getTrackLayout maintains exact 0..100% bounds across all 8 optional-track combinations', () => {
	for (const showFpt of [false, true]) {
		for (const showMudGas of [false, true]) {
			for (const showBulkVol of [false, true]) {
				const layout = getTrackLayout(showFpt, showMudGas, showBulkVol);
				assert.equal(layout.fpt !== null, showFpt);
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
					layout.drt,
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
						`tracks must have positive gap (fpt=${showFpt}, mg=${showMudGas}, bv=${showBulkVol})`
					);
				}

				if (showBulkVol) {
					assert.equal(last, layout.bulkVol, 'Bulk Volumes must always be the last rightmost track');
				}
			}
		}
	}

	// Backward compatibility when showBulkVol is false
	assert.deepEqual(getTrackLayout(false, false, false).sat, TRACK_LAYOUT.sat);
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

	const gasInfo = lookupBulkVolumeAtIndex(series, 0);
	assert.ok(gasInfo !== null);
	assert.equal(gasInfo.phase, 'gas');
	assert.equal(gasInfo.isObm, false);
	assert.ok(gasInfo.mhi !== null && Math.abs(gasInfo.mhi - 0.2 / 0.75) < 1e-6);
	assert.ok(gasInfo.movablePct !== null && gasInfo.movablePct > 65);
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
		server: { middlewareMode: true },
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
