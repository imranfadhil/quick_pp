import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'vite';

test('splitBrushedIndicesToIntervals splits discontinuous crossplot lasso into per-bed runs', async () => {
	const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: 'custom' });
	try {
		const { splitBrushedIndicesToIntervals } = await server.ssrLoadModule(
			'/src/lib/utils/manualOverrides.ts'
		);

		// 40 depths spaced by 0.5m: 3000.0 .. 3019.5
		const depths = Array.from({ length: 40 }, (_, i) => 3000 + i * 0.5);

		// 3 separate thin doggers (indices 2..4, 15..16 + bridged 18, and 33..35), passed unsorted with duplicates
		const brushed = [35, 34, 33, 4, 2, 3, 18, 15, 16, 15];
		const intervals = splitBrushedIndicesToIntervals(brushed, depths, 2);

		assert.equal(intervals.length, 3);
		assert.deepEqual(intervals[0], { top: 3001.0, bottom: 3002.0, count: 3 });
		assert.deepEqual(intervals[1], { top: 3007.5, bottom: 3009.0, count: 3 });
		assert.deepEqual(intervals[2], { top: 3016.5, bottom: 3017.5, count: 3 });

		// With maxGapSamples=0, index 18 is NOT bridged with 15..16
		const strictIntervals = splitBrushedIndicesToIntervals(brushed, depths, 0);
		assert.equal(strictIntervals.length, 4);
		assert.deepEqual(strictIntervals[1], { top: 3007.5, bottom: 3008.0, count: 2 });
		assert.deepEqual(strictIntervals[2], { top: 3009.0, bottom: 3009.0, count: 1 });
	} finally {
		await server.close();
	}
});

test('crossplotFlags classifies tight streaks with coal > tight > badhole precedence', async () => {
	const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: 'custom' });
	try {
		const {
			resolveSampleFlags,
			classifySampleFlag,
			filterUnflaggedIndices,
			buildTightFlagTrace,
			isFlaggedTraceName
		} = await server.ssrLoadModule('/src/lib/utils/crossplotFlags.ts');

		const curves = {
			COAL_FLAG: [1, 0, 0, 0],
			TIGHT_FLAG: [1, 1, 0, 0],
			BADHOLE: [1, 1, 1, 0]
		};

		// Enabled via manual tight override even when auto enableTightFlagging=false
		const flags = resolveSampleFlags(curves, {
			enableCoalFlagging: true,
			enableTightFlagging: false,
			manualOverrides: [{ enabled: true, tightMode: 'flag' }]
		});

		assert.equal(flags.showTight, true);
		assert.equal(classifySampleFlag(flags, 0), 'coal');
		assert.equal(classifySampleFlag(flags, 1), 'tight');
		assert.equal(classifySampleFlag(flags, 2), 'badhole');
		assert.equal(classifySampleFlag(flags, 3), 'normal');
		assert.deepEqual(filterUnflaggedIndices([0, 1, 2, 3], flags), [3]);

		// When bypassed and auto disabled, tight flag is hidden
		const bypassedFlags = resolveSampleFlags(curves, {
			enableCoalFlagging: false,
			enableTightFlagging: false,
			bypassManualOverrides: true,
			manualOverrides: [{ enabled: true, tightMode: 'flag' }]
		});
		assert.equal(bypassedFlags.showTight, false);
		assert.equal(classifySampleFlag(bypassedFlags, 1), 'badhole');

		const trace = buildTightFlagTrace({
			x: [0.01],
			y: [2.71],
			hovertemplate: 'TIGHT'
		});
		assert.equal(trace.name, 'Tight / Cement (1)');
		assert.equal(isFlaggedTraceName(trace.name), true);
	} finally {
		await server.close();
	}
});
