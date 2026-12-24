import assert from 'node:assert/strict';
import test from 'node:test';
import {
	arpsShiftRw,
	buildBqvDryClayCurve,
	classifyClayMineralogyCec,
	computeCalibrationMedianDepth,
	diagnoseBqvMStarConsistency,
	estimateBWaxmanSmitsJuhasz,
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

test('buildBqvDryClayCurve converts matrix-normalized E2 VCLAY to bulk dry-clay Vcl,dry = VCLAY*(1-PHIT) and recovers exact Waxman-Smits CEC', () => {
	// Analytical Waxman-Smits water-sand benchmark (Sw = 1, a = 1, m* = 1.9, rho_clay = 2.65, CEC = 0.22 meq/g)
	const phit = [0.25, 0.22, 0.18, 0.15, Number.NaN];
	const vclayMat = [0.05, 0.15, 0.3, 0.45, 0.2];
	const dry = buildBqvDryClayCurve({ vclay: vclayMat, phit });

	assert.equal(dry.basis, 'matrix_normalized');
	assert.equal(dry.usedVshaleFallback, false);
	assert.ok(Math.abs(dry.values[0] - 0.05 * 0.75) < 1e-12);
	assert.ok(Number.isNaN(dry.values[4]), 'Missing PHIT must propagate NaN rather than coercing to 0');

	const tempFlank = 110; // degC
	const rwFlank = rwFromSalinityGen9(tempFlank, 35000);
	const bFlank = estimateBWaxmanSmitsJuhasz(tempFlank, rwFlank);
	const rhoClay = 2.65;
	const trueCec = 0.22; // illite/kaolinite Brent-like clay
	const mStar = 1.9;
	const a = 1.0;

	const rt = phit.map((phi, i) => {
		if (!Number.isFinite(phi)) return Number.NaN;
		const vcld = vclayMat[i] * (1 - phi);
		const qv = (vcld * rhoClay * trueCec) / phi;
		const ct = (Math.pow(phi, mStar) / a) * (1 / rwFlank + bFlank * qv);
		return 1 / ct;
	});
	const d = [3000, 3010, 3020, 3030, 3040];

	const fit = fitBqvCrossplotWithFixedIntercept(
		fitBqvCrossplot(rt, phit, dry.values, d, [0, 1, 2, 3, 4], mStar).points,
		1 / (a * rwFlank)
	);
	assert.equal(fit.points.length, 4);
	assert.ok(fit.slope !== null);
	const recoveredCec = (fit.slope * a) / (bFlank * rhoClay);
	assert.ok(Math.abs(recoveredCec - trueCec) < 1e-6, `Expected CEC ${trueCec}, got ${recoveredCec}`);

	// Verify VSHALE fallback is flagged when E2 VCLAY is absent
	const fb = buildBqvDryClayCurve({ vshale: [0.2, 0.4], phit: [0.2, 0.15], phitSh: [0.15, 0.15] });
	assert.equal(fb.usedVshaleFallback, true);
	assert.ok(Math.abs(fb.values[0] - 0.2 * 0.85) < 1e-12);
});

test('flank-to-crest B(T, Rw) temperature transfer, median reference depth, and CEC mineralogy classification', () => {
	// Clamping below ~5.8 C prevents negative B (parity with quick_pp.saturation.estimate_b_waxman_smits)
	assert.equal(estimateBWaxmanSmitsJuhasz(2, 0.2), 0);

	const bFlank = estimateBWaxmanSmitsJuhasz(115, rwFromSalinityGen9(115, 35000));
	const bCrest = estimateBWaxmanSmitsJuhasz(85, rwFromSalinityGen9(85, 35000));
	assert.ok(bFlank > bCrest && bCrest > 0, 'Hotter flank must have higher counterion conductance B than cooler crest');

	// Calibration median depth centers on pinned water leg rather than well TD
	const med = computeCalibrationMedianDepth([3, 4, 5, 6], depths, 2500);
	assert.equal(med, 2415);

	// Brent clay mineralogy bands
	assert.equal(classifyClayMineralogyCec(0.08).label, 'Kaolinite-dominant');
	assert.equal(classifyClayMineralogyCec(0.22).label, 'Illite / mixed illite–kaolinite');
	assert.equal(classifyClayMineralogyCec(1.1).label, 'Smectite-dominant');
	assert.equal(classifyClayMineralogyCec(2.0).inTypicalRange, false);
});

test('FWL guard excludes oil-leg samples above FWL and m* diagnostic recovers true clean-sand / intercept-matched m*', () => {
	const d = [2200, 2210, 2220, 2400, 2410, 2420, 2430, 2440];
	const idxAll = [0, 1, 2, 3, 4, 5, 6, 7];
	const fwlM = 2350;

	const res = resolveBqvCalibrationIndices(idxAll, {
		mode: 'selection',
		brushedIndices: new Set(),
		pinnedIndices: null,
		depths: d,
		fwlM,
		belowFwlOnly: true
	});
	assert.deepEqual(res.indices, [3, 4, 5, 6, 7]);
	assert.equal(res.excludedAboveFwlCount, 3);

	// Synthetic water leg below FWL with true m* = 1.85, Rw = 0.05 (target intercept = 20 S/m), B*rho*CEC = 3.0
	const trueM = 1.85;
	const a = 1.0;
	const rw = 0.05;
	const targetIntercept = 1 / (a * rw);
	const phit = [0.24, 0.22, 0.2, 0.25, 0.22, 0.2, 0.17, 0.14];
	const vcld = [0.05, 0.1, 0.2, 0.02, 0.06, 0.15, 0.25, 0.35];
	const rt = phit.map((phi, i) => {
		const yWater = targetIntercept + 3.0 * (vcld[i] / phi);
		// Above FWL (0..2): oil leg (5x higher Rt)
		const y = i < 3 ? yWater / 5 : yWater;
		return 1 / (y * Math.pow(phi, trueM));
	});

	// With biased m = 2.10 on water-leg points, free intercept overshoots 1/(a*Rw) and diagnostic suggests ~1.85
	const diagBiased = diagnoseBqvMStarConsistency(
		rt,
		phit,
		vcld,
		d,
		res.indices,
		targetIntercept,
		2.1,
		a
	);
	assert.equal(diagBiased.status, 'warn');
	assert.ok(diagBiased.suggestedM !== null && Math.abs(diagBiased.suggestedM - trueM) < 0.01);
	assert.ok(diagBiased.cleanSandM !== null && Math.abs(diagBiased.cleanSandM - trueM) < 0.06);

	// Once m* is anchored at trueM = 1.85, diagnostic passes
	const diagOk = diagnoseBqvMStarConsistency(
		rt,
		phit,
		vcld,
		d,
		res.indices,
		targetIntercept,
		trueM,
		a
	);
	assert.equal(diagOk.status, 'ok');
	assert.ok(diagOk.interceptPctDiff !== null && Math.abs(diagOk.interceptPctDiff) < 1e-4);
});
