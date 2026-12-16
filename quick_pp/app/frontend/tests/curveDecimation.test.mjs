import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'vite';

test('curveDecimation preserves thin-bed spikes, enforces null/gap breaks, and reduces dense logs', async () => {
	const server = await createServer({
		server: { middlewareMode: true, hmr: false },
		optimizeDeps: { noDiscovery: true },
		appType: 'custom'
	});
	try {
		const { splitFiniteSegments, decimateMinMaxBuckets, decimateLttb } =
			await server.ssrLoadModule('/src/lib/utils/curveDecimation.ts');

		// 1. Strict finite + unlogged depth-gap splitting (connectgaps: false semantics)
		const gapDepths = [1000, 1000.5, 1001, 1001.5, 1002, 1020, 1020.5, 1021];
		const gapValues = [45, 50, null, 55, 60, 70, 75, Number.NaN];
		const segments = splitFiniteSegments(gapDepths, gapValues, 3.0);

		assert.equal(segments.length, 3);
		assert.deepEqual(segments[0].depths, [1000, 1000.5]);
		assert.deepEqual(segments[1].depths, [1001.5, 1002]);
		assert.deepEqual(segments[2].depths, [1020, 1020.5]);

		// 2. Min-Max bucket decimation preserves 100% of thin-bed spikes & tight-streak troughs
		const n = 20000;
		const depths = new Array(n);
		const values = new Array(n);
		for (let i = 0; i < n; i++) {
			depths[i] = 5000 + i * 0.5;
			values[i] = 60 + Math.sin(i * 0.02) * 5;
		}
		// Inject a single-sample thin-bed high spike and a single-sample tight-streak low trough
		const spikeIdx = 7321;
		const troughIdx = 14888;
		values[spikeIdx] = 245.5;
		values[troughIdx] = 2.25;
		// Inject an unlogged null washout gap in the middle
		for (let i = 10000; i < 10020; i++) {
			values[i] = null;
		}

		const mm = decimateMinMaxBuckets(depths, values, 400);
		assert.equal(mm.segmentCount, 2);
		assert.ok(mm.decimatedCount < 2000, `Expected strong reduction, got ${mm.decimatedCount}`);
		assert.ok(mm.depths.includes(null), 'Must insert null break between disconnected segments');

		const finiteVals = mm.values.filter((v) => typeof v === 'number');
		assert.equal(Math.max(...finiteVals), 245.5, 'Thin-bed spike must be preserved exactly');
		assert.equal(Math.min(...finiteVals), 2.25, 'Tight-streak trough must be preserved exactly');

		// 3. LTTB decimation respects segment breaks and hits target budget
		const lttb = decimateLttb(depths, values, 300);
		assert.equal(lttb.segmentCount, 2);
		assert.ok(lttb.depths.includes(null), 'LTTB must insert null break across unlogged gaps');
		assert.ok(
			lttb.decimatedCount <= 310 && lttb.decimatedCount >= 280,
			`Expected ~300 LTTB points, got ${lttb.decimatedCount}`
		);
	} finally {
		await server.close();
	}
});
