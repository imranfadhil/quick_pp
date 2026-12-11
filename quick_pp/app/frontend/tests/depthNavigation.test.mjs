import assert from 'node:assert/strict';
import test from 'node:test';
import {
	clampWindowToBounds,
	columnsHaveDepthKey,
	computeLocatePointRange,
	computePanRange,
	computeZoomIntervalRange,
	inferRowDepthTarget,
	popZoomBack,
	popZoomForward,
	pushZoomHistory
} from '../src/lib/utils/depthNavigation.ts';

test('clampWindowToBounds shifts at edges without shrinking visible span', () => {
	assert.deepEqual(clampWindowToBounds(1200, 1400, 1000, 3000), [1200, 1400]);
	// Near top edge: shift down to preserve 200m span
	assert.deepEqual(clampWindowToBounds(950, 1150, 1000, 3000), [1000, 1200]);
	// Near bottom edge: shift up to preserve 200m span
	assert.deepEqual(clampWindowToBounds(2900, 3100, 1000, 3000), [2800, 3000]);
	// Window wider than full well clamps to full well
	assert.deepEqual(clampWindowToBounds(500, 4000, 1000, 3000), [1000, 3000]);
});

test('computePanRange strictly preserves current zoom span and never compounds', () => {
	const full = [3000, 1000];
	let current = [2200, 2000]; // 200m span (reversed Plotly axis: [max, min])

	// Repeated pans across different depths always preserve the exact 200m span
	for (const d of [2500, 2500, 1050, 2980, 1800]) {
		current = computePanRange(d, current, full);
		assert.equal(current[0] - current[1], 200);
		assert.ok(current[1] >= 1000 && current[0] <= 3000);
	}

	// Shallow edge preserves 200m span (shifted to [1200, 1000])
	const shallow = computePanRange(1020, [2200, 2000], full);
	assert.deepEqual(shallow, [1200, 1000]);
});

test('computeLocatePointRange zooms once from wide view and never compounds on repeated calls', () => {
	const full = [3000, 1000]; // 2000m well -> default targetSpan = min(200, 2000*0.2) = 200m

	// 1st click from full well zooms to 200m centered on 2000m
	const first = computeLocatePointRange(2000, full, full);
	assert.deepEqual(first, [2100, 1900]);

	// 2nd & 3rd clicks (e.g. double-click or clicking again) produce the exact same range
	const second = computeLocatePointRange(2000, first, full);
	const third = computeLocatePointRange(2000, second, full);
	assert.deepEqual(second, first);
	assert.deepEqual(third, first);

	// Already zoomed tighter (e.g. 60m span) -> preserves 60m span as a pure pan
	const tight = computeLocatePointRange(2400, [2060, 2000], full);
	assert.deepEqual(tight, [2430, 2370]);

	// Explicit forceTargetSpan (Shift+Click tight zoom) zooms to requested targetSpan deterministically
	const forced = computeLocatePointRange(2400, [2500, 2300], full, {
		minSpanM: 40,
		maxTargetSpanM: 80,
		fullSpanFraction: 0.1,
		forceTargetSpan: true
	});
	assert.deepEqual(forced, [2440, 2360]);
});

test('computeZoomIntervalRange is idempotent and shifts cleanly at bounds', () => {
	const full = [3000, 1000];
	const first = computeZoomIntervalRange(1500, 1600, full);
	const second = computeZoomIntervalRange(1500, 1600, full);
	assert.deepEqual(first, second);
	// 100m interval + 35m pad each side = [1635, 1465]
	assert.deepEqual(first, [1635, 1465]);

	// Interval near shallow bound preserves padded span without clipping smaller
	const shallow = computeZoomIntervalRange(1005, 1025, full);
	// 20m interval + 10m minPad each side = 40m span -> shifted to [1040, 1000]
	assert.deepEqual(shallow, [1040, 1000]);
});

test('zoom history stack supports back, forward, dedup, and limit', () => {
	let history = { back: [], forward: [] };
	history = pushZoomHistory(history, [3000, 1000], [2100, 1900]);
	assert.equal(history.back.length, 1);

	// No-op push for identical ranges
	history = pushZoomHistory(history, [2100, 1900], [2100, 1900]);
	assert.equal(history.back.length, 1);

	history = pushZoomHistory(history, [2100, 1900], [1600, 1400]);
	assert.equal(history.back.length, 2);

	const back1 = popZoomBack(history, [1600, 1400]);
	assert.deepEqual(back1.range, [2100, 1900]);
	assert.equal(back1.history.back.length, 1);
	assert.deepEqual(back1.history.forward, [[1600, 1400]]);

	const fwd1 = popZoomForward(back1.history, [2100, 1900]);
	assert.deepEqual(fwd1.range, [1600, 1400]);
	assert.equal(fwd1.history.forward.length, 0);

	// New navigation after going back clears forward stack
	const afterNewNav = pushZoomHistory(back1.history, [2100, 1900], [2600, 2400]);
	assert.equal(afterNewNav.forward.length, 0);
});

test('inferRowDepthTarget handles intervals, contacts (depth_md over depth), ft conversion, and non-depth rows', () => {
	// Interval row (hole section / perforation)
	assert.deepEqual(
		inferRowDepthTarget(
			{ name: 'Perf-1', top: 2100, bottom: 2140 },
			[
				{ key: 'name' },
				{ key: 'top', unit: 'm' },
				{ key: 'bottom', unit: 'm' }
			]
		),
		{ kind: 'interval', top: 2100, bottom: 2140, index: 'MD', label: 'Perf-1' }
	);

	// Contact row prefers depth_md over TVDSS depth
	assert.deepEqual(
		inferRowDepthTarget(
			{ type: 'OWC', depth: 1950, depth_md: 2125 },
			[
				{ key: 'type' },
				{ key: 'depth', unit: 'm' },
				{ key: 'depth_md', unit: 'm' }
			]
		),
		{ kind: 'point', depth: 2125, index: 'MD', label: 'OWC' }
	);

	// Feet column converts back to canonical meters
	const ftTarget = inferRowDepthTarget({ depth: 3280.84 }, [{ key: 'depth', unit: 'ft' }]);
	assert.equal(ftTarget?.kind, 'point');
	assert.ok(Math.abs(ftTarget.depth - 1000) < 0.01);

	// Fluid system row (no depth)
	assert.equal(
		inferRowDepthTarget({ name: 'Sys-A', oil_api: 35 }, [{ key: 'name' }, { key: 'oil_api' }]),
		null
	);
	assert.equal(columnsHaveDepthKey([{ key: 'name' }, { key: 'oil_api' }]), false);
	assert.equal(columnsHaveDepthKey([{ key: 'md', unit: 'm' }]), true);
});
