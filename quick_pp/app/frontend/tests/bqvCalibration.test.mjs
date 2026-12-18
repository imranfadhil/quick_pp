import assert from 'node:assert/strict';
import test from 'node:test';
import {
	arpsShiftRw,
	estimateBqvReferenceRw,
	fitBqvCrossplot,
	fitBqvCrossplotWithFixedIntercept,
	resolveBqvCalibrationIndices,
	resolveFluidSystemWaterAtDepth,
	rwFromSalinityGen9,
	salinityFromRwGen9
} from '../src/lib/utils/saturation.ts';
import { resolveSampleFlags } from '../src/lib/utils/crossplotFlags.ts';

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

test('fitBqvCrossplot excludes coal and badhole flagged samples from regression when flags are provided', () => {
	// True water-sand line y = 10 + 4 * x at indices 0..3; coal at 4 and badhole at 5 are strong outliers
	const phi = [0.2, 0.2, 0.2, 0.2, 0.35, 0.4];
	const vclay = [0.1, 0.2, 0.3, 0.4, 0.05, 0.1];
	const m = 2;
	const rt = vclay.map((v, i) => {
		if (i === 4) return 500; // coal high resistivity
		if (i === 5) return 0.15; // badhole washout low resistivity
		const x = v / phi[i];
		const y = 10 + 4 * x;
		return 1 / (y * Math.pow(phi[i], m));
	});
	const d = [2400, 2410, 2420, 2430, 2440, 2450];
	const allIdx = [0, 1, 2, 3, 4, 5];
	const flags = resolveSampleFlags(
		{
			COAL_FLAG: [0, 0, 0, 0, 1, 0],
			BADHOLE: [0, 0, 0, 0, 0, 1]
		},
		{ enableCoalFlagging: true }
	);

	const fitClean = fitBqvCrossplot(rt, phi, vclay, d, allIdx, m, flags);
	assert.equal(fitClean.points.length, 4);
	assert.ok(fitClean.slope !== null && Math.abs(fitClean.slope - 4) < 1e-6);
	assert.ok(fitClean.intercept !== null && Math.abs(fitClean.intercept - 10) < 1e-6);

	const fitUnfiltered = fitBqvCrossplot(rt, phi, vclay, d, allIdx, m);
	assert.equal(fitUnfiltered.points.length, 6);
	assert.ok(fitUnfiltered.slope !== null && Math.abs(fitUnfiltered.slope - 4) > 0.5);
});

test('Bateman-Konen Gen-9 rwFromSalinityGen9 and salinityFromRwGen9 round-trip accurately', () => {
	for (const sal of [1500, 10000, 35000, 150000, 260000]) {
		for (const tempC of [25, 75, 130]) {
			const rw = rwFromSalinityGen9(tempC, sal);
			const back = salinityFromRwGen9(rw, tempC);
			assert.ok(Math.abs(back - sal) / sal < 1e-4, `Mismatch for sal=${sal}, T=${tempC}: ${back}`);
		}
	}
});

test('resolveFluidSystemWaterAtDepth and estimateBqvReferenceRw honor pressure-system salinity and rw_ref', () => {
	const tops = [
		{ name: 'Zone-1', depth: 1000, pressure_system: 'Upper' },
		{ name: 'Zone-2', depth: 2000, pressure_system: 'Lower' }
	];
	const fluidSystems = [
		{ name: 'Upper', formation_water_salinity_ppm: 12000, salinity_source: 'sp' },
		{ name: 'Lower', rw_ref: 0.04, rw_ref_temp_c: 25, salinity_source: 'water_sample' }
	];

	const wUp = resolveFluidSystemWaterAtDepth(1500, tops, fluidSystems, 35000, true);
	assert.equal(wUp.fromFluidSystem, true);
	assert.equal(wUp.systemName, 'Upper');
	assert.equal(wUp.salinityPpm, 12000);
	assert.equal(wUp.rwRef, null);

	const wLo = resolveFluidSystemWaterAtDepth(2200, tops, fluidSystems, 35000, true);
	assert.equal(wLo.fromFluidSystem, true);
	assert.equal(wLo.systemName, 'Lower');
	assert.equal(wLo.rwRef, 0.04);
	assert.ok(wLo.salinityPpm > 100000);

	// Disabled falls back to scalar
	const wOff = resolveFluidSystemWaterAtDepth(1500, tops, fluidSystems, 35000, false);
	assert.equal(wOff.fromFluidSystem, false);
	assert.equal(wOff.salinityPpm, 35000);

	// estimateBqvReferenceRw resolves Lower rw_ref shifted to formation temperature
	const md = [1500, 2200];
	const bqv = estimateBqvReferenceRw(
		{
			rwMode: 'salinity_temp',
			rwPickett: 0.08,
			measSystem: 'metric',
			surfaceTemp: 25,
			tempGradient: 30,
			waterSalinity: 35000
		},
		md,
		md,
		md,
		[0, 1],
		2200,
		{ tops, fluidSystems, useFluidSystems: true }
	);
	assert.equal(bqv.systemName, 'Lower');
	const expectedT = 25 + 30 * 2.2;
	assert.ok(Math.abs(bqv.rw - arpsShiftRw(0.04, 25, expectedT)) < 1e-6);
});
