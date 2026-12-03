import assert from 'node:assert/strict';
import test from 'node:test';
import {
	fitBqvCrossplot,
	fitBqvCrossplotWithFixedIntercept,
	resolveBqvCalibrationIndices
} from '../src/lib/utils/saturation.ts';

const depths = [2000, 2010, 2020, 2400, 2410, 2420, 2430];
const visibleIndices = [0, 1, 2, 3, 4, 5, 6];
const resolveZone = (d) => (d < 2300 ? 'OilSand' : 'WaterSand');

test('selection mode uses live brush when active and stays locked to pinned indices after clearing brush', () => {
	const live = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'selection',
		brushedIndices: new Set([3, 4, 5, 6]),
		pinnedIndices: null,
		depths
	});
	assert.equal(live.source, 'brush');
	assert.deepEqual(live.indices, [3, 4, 5, 6]);

	// After user pins the water-sand selection and clears the global brush:
	const pinnedAfterClear = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'selection',
		brushedIndices: new Set(),
		pinnedIndices: [3, 4, 5, 6],
		depths
	});
	assert.equal(pinnedAfterClear.source, 'pinned');
	assert.deepEqual(pinnedAfterClear.indices, [3, 4, 5, 6]);

	// When unpinned and brush is empty, falls back to all visible samples:
	const unpinned = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'selection',
		brushedIndices: new Set(),
		pinnedIndices: null,
		depths
	});
	assert.equal(unpinned.source, 'all');
	assert.deepEqual(unpinned.indices, visibleIndices);
});

test('selection mode respects visibleIndices intersection for pinned indices', () => {
	const res = resolveBqvCalibrationIndices([2, 3, 4], {
		mode: 'selection',
		brushedIndices: new Set(),
		pinnedIndices: [3, 4, 5, 6],
		depths
	});
	assert.equal(res.source, 'pinned');
	assert.deepEqual(res.indices, [3, 4]);
});

test('zone mode filters strictly to selected zone regardless of active brush', () => {
	const res = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'zone',
		selectedZone: 'WaterSand',
		brushedIndices: new Set([0, 1]),
		pinnedIndices: [0, 1],
		depths,
		resolveZoneAtDepth: resolveZone
	});
	assert.equal(res.source, 'zone');
	assert.equal(res.label, 'Zone: WaterSand');
	assert.deepEqual(res.indices, [3, 4, 5, 6]);

	const allZones = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'zone',
		selectedZone: null,
		brushedIndices: new Set([0, 1]),
		depths,
		resolveZoneAtDepth: resolveZone
	});
	assert.equal(allZones.source, 'all');
	assert.deepEqual(allZones.indices, visibleIndices);
});

test('depth mode filters by top/bottom MD, handles reversed bounds and open-ended bounds', () => {
	const range = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'depth',
		topDepthM: 2405,
		bottomDepthM: 2425,
		brushedIndices: new Set([0, 1]),
		depths
	});
	assert.equal(range.source, 'depth');
	assert.deepEqual(range.indices, [4, 5]);

	const reversed = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'depth',
		topDepthM: 2425,
		bottomDepthM: 2405,
		brushedIndices: new Set(),
		depths
	});
	assert.deepEqual(reversed.indices, [4, 5]);

	const openBottom = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'depth',
		topDepthM: 2400,
		bottomDepthM: null,
		brushedIndices: new Set(),
		depths
	});
	assert.deepEqual(openBottom.indices, [3, 4, 5, 6]);

	const blank = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'depth',
		topDepthM: null,
		bottomDepthM: null,
		brushedIndices: new Set([0, 1]),
		depths
	});
	assert.equal(blank.source, 'all');
	assert.deepEqual(blank.indices, visibleIndices);
});

test('pinned water-bearing calibration preserves water-sand BQv slope after brush clear', () => {
	// Hydrocarbon zone (indices 0..2) has elevated Rt; water sand (indices 3..6) follows y = 10 + 4*x
	const phi = [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2];
	const vclay = [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.4];
	const m = 2;
	const rt = vclay.map((v, i) => {
		const x = v / phi[i];
		const yWater = 10 + 4 * x;
		// Hydrocarbon zone has 5x higher resistivity (lower y)
		const y = i < 3 ? yWater / 5 : yWater;
		return 1 / (y * Math.pow(phi[i], m));
	});

	const pinned = resolveBqvCalibrationIndices(visibleIndices, {
		mode: 'selection',
		brushedIndices: new Set(),
		pinnedIndices: [3, 4, 5, 6],
		depths
	});
	const fitPinned = fitBqvCrossplotWithFixedIntercept(
		fitBqvCrossplot(rt, phi, vclay, depths, pinned.indices, m).points,
		10
	);
	assert.ok(fitPinned.slope !== null);
	assert.ok(Math.abs(fitPinned.slope - 4) < 1e-6);

	const fitWhole = fitBqvCrossplotWithFixedIntercept(
		fitBqvCrossplot(rt, phi, vclay, depths, visibleIndices, m).points,
		10
	);
	assert.ok(fitWhole.slope !== null);
	assert.notEqual(Math.round(fitWhole.slope), 4);
});
