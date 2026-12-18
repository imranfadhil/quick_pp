import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildHcCorrQcPlot,
	computeHcCorrQcSummary,
	computeTheoreticalHcAngleDeg,
	ndTriangleCoords,
	resolveBaselineCurve,
	rhobToXoverNphi
} from '../src/lib/utils/hcCorrQc.ts';

const baseParams = {
	logCorrectionMode: 'hc',
	hcCorrectionMethod: 'invaded_zone_standard',
	hcFluidMode: 'constant',
	model: 'ssc',
	drySandNphi: -0.02,
	drySandRhob: 2.65,
	drySiltNphi: 0.09,
	drySiltRhob: 2.68,
	dryClayNphi: 0.33,
	dryClayRhob: 2.7,
	fluidNphi: 1.0,
	fluidRhob: 1.0,
	rhoWater: 1.0,
	rhoHc: 0.25,
	hiHc: 0.5,
	hcShaleCutoff: 0.5,
	enableCoalFlagging: true,
	coalRhobMax: 1.8,
	coalNphiMin: 0.3,
	useEnvCorrected: false,
	useNormalizedLogs: false,
	useRawOriLogs: false
};

// 5 samples:
// 0: Water sand (unflagged, unchanged)
// 1: Clean gas sand (flagged, strong positive ΔNPHI and ΔRHOB restoring toward water line)
// 2: Clean gas sand (flagged, strong restoration)
// 3: Shale (VSH_GR = 0.85, unflagged, unchanged)
// 4: Coal (COAL_FLAG = 1, skipped / unchanged)
function sampleDataset() {
	const depths = [2000.0, 2000.5, 2001.0, 2001.5, 2002.0];
	const curves = {
		DEPT: depths,
		VSH_GR: [0.05, 0.04, 0.06, 0.85, 0.2],
		RT: [1.5, 45.0, 62.0, 2.2, 120.0],
		RXO_EST: [3.2, 8.5, 10.2, 2.4, 85.0],
		NPHI: [0.24, 0.1, 0.09, 0.35, 0.52],
		RHOB: [2.25, 2.1, 2.08, 2.58, 1.45],
		NPHI_HC: [0.24, 0.22, 0.21, 0.35, 0.52],
		RHOB_HC: [2.25, 2.28, 2.27, 2.58, 1.45],
		HC_FLAG: [0, 1, 1, 0, 0],
		SHC_INV: [0.0, 0.42, 0.46, 0.0, null],
		COAL_FLAG: [0, 0, 0, 0, 1],
		BADHOLE: [0, 0, 0, 0, 0],
		RHO_H: [0.24, 0.24, 0.24, 0.24, 0.24],
		HI_H: [0.48, 0.48, 0.48, 0.48, 0.48]
	};
	const coreSamples = [
		{ depth: 2000.0, porosity: 0.245, sample: 'C1' },
		{ depth: 2000.5, porosity: 0.225, sample: 'C2' },
		{ depth: 2001.0, porosity: 0.225, sample: 'C3' }
	];
	return { depths, curves, coreSamples, indices: [0, 1, 2, 3, 4] };
}

test('rhobToXoverNphi maps limestone matrix and flags gas crossover cleanly', () => {
	assert.ok(Math.abs(rhobToXoverNphi(1.95) - 0.45) < 1e-9);
	assert.ok(Math.abs(rhobToXoverNphi(2.95) - -0.15) < 1e-9);
	// Gas sand: NPHI=0.10, RHOB=2.10 -> mapped RHOB > NPHI (crossover)
	assert.ok(rhobToXoverNphi(2.1) > 0.1);
	// Shale: NPHI=0.35, RHOB=2.58 -> mapped RHOB < NPHI (shale separation)
	assert.ok(rhobToXoverNphi(2.58) < 0.35);
});

test('ndTriangleCoords and theoretical HC angle match petrophysical mixing equations', () => {
	const sand = [-0.02, 2.65];
	const clay = [0.33, 2.7];
	const fluid = [1.0, 1.0];
	const phi = 0.25;
	const vcl = 0.15;
	const vsd = 1 - phi - vcl;
	const nphi = vsd * sand[0] + vcl * clay[0] + phi * fluid[0];
	const rhob = vsd * sand[1] + vcl * clay[1] + phi * fluid[1];
	const res = ndTriangleCoords(nphi, rhob, sand, clay, fluid);
	assert.ok(res !== null);
	assert.ok(Math.abs(res.phi - phi) < 1e-9);
	assert.ok(Math.abs(res.vcl - vcl) < 1e-9);

	const ang = computeTheoreticalHcAngleDeg(1.0, 0.3, 0.66);
	assert.ok(ang !== null && Math.abs(ang - 64.09) < 0.05);
});

test('computeHcCorrQcSummary passes all physical assertions and quantifies core RMSE improvement', () => {
	const { depths, curves, coreSamples, indices } = sampleDataset();
	const summary = computeHcCorrQcSummary(curves, depths, indices, baseParams, coreSamples);

	assert.equal(summary.hasCorrected, true);
	assert.equal(summary.activeMode, 'hc');
	assert.equal(summary.totalSamples, 5);
	assert.equal(summary.flaggedCount, 2);
	assert.equal(summary.flaggedPct, 40.0);
	assert.equal(summary.coalSkippedCount, 1);
	assert.ok(summary.meanDnphiHc !== null && summary.meanDnphiHc > 0.1);
	assert.ok(summary.meanDrhobHc !== null && summary.meanDrhobHc > 0.15);
	assert.ok(summary.meanDphitHc !== null && summary.meanDphitHc < 0); // Gas porosity overestimate reduced
	assert.ok(summary.meanEffAngleDeg !== null && summary.meanEffAngleDeg > 45 && summary.meanEffAngleDeg < 70);
	assert.ok(summary.meanShcInv !== null && Math.abs(summary.meanShcInv - 0.44) < 1e-3);

	// All 5 physical assertions pass
	assert.equal(summary.failCount, 0);
	assert.equal(summary.warnCount, 0);
	assert.equal(summary.passCount, 5);

	// Core RMSE should improve after gas-effect correction
	assert.equal(summary.coreCount, 3);
	assert.equal(summary.coreHcCount, 2);
	assert.ok(
		summary.coreRmseRaw !== null &&
			summary.coreRmseHc !== null &&
			summary.coreRmseHc < summary.coreRmseRaw
	);

	// Both curve rows and regime rows populated
	assert.equal(summary.curveRows.length, 5); // NPHI, RHOB, PHIT, VSH_DN, SHC_INV
	assert.ok(summary.regimeRows.some((r) => r.REGIME.includes('HC-Flagged')));
	assert.ok(summary.regimeRows.some((r) => r.REGIME.includes('Water')));
	assert.ok(summary.regimeRows.some((r) => r.REGIME.includes('Shale')));
	assert.ok(summary.regimeRows.some((r) => r.REGIME.includes('Coal')));
});

test('computeHcCorrQcSummary flags water-zone leakage, shale distortion, and honors ENV_CORR baseline', () => {
	const { depths, curves, indices } = sampleDataset();
	// Introduce artificial leakage in water sample (0) and shale sample (3)
	const leaky = {
		...curves,
		NPHI_HC: [0.27, 0.22, 0.21, 0.4, 0.52],
		RHOB_HC: [2.29, 2.28, 2.27, 2.63, 1.45]
	};
	const bad = computeHcCorrQcSummary(leaky, depths, indices, baseParams);
	assert.equal(bad.assertions.find((a) => a.id === 'water_zone_null')?.status, 'fail');
	assert.equal(bad.assertions.find((a) => a.id === 'shale_protection')?.status, 'fail');
	assert.ok(bad.failCount >= 2);

	// When useEnvCorrected=true, compare NPHI_HC against NPHI_ENV_CORR so env shift does not look like water leakage
	const envCurves = {
		...curves,
		NPHI_ENV_CORR: [0.255, 0.1, 0.09, 0.35, 0.52],
		RHOB_ENV_CORR: [2.26, 2.1, 2.08, 2.58, 1.45],
		NPHI_HC: [0.255, 0.22, 0.21, 0.35, 0.52],
		RHOB_HC: [2.26, 2.28, 2.27, 2.58, 1.45]
	};
	const envSum = computeHcCorrQcSummary(envCurves, depths, indices, {
		...baseParams,
		useEnvCorrected: true
	});
	assert.equal(envSum.rawNphiSource, 'NPHI_ENV_CORR');
	assert.equal(envSum.assertions.find((a) => a.id === 'water_zone_null')?.status, 'pass');
});

test('buildHcCorrQcPlot renders all four views (crossover, tracks, delta, vectors) cleanly', () => {
	const { depths, curves, coreSamples, indices } = sampleDataset();

	// 1. Crossover mode (default) with PHIT + Core
	const xover = buildHcCorrQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'crossover',
		impactTrack: 'phit',
		showFluidProps: false,
		params: baseParams,
		coreSamples
	});
	assert.equal(xover.trackCount, 5);
	assert.equal(xover.hasCorrected, true);
	assert.ok(xover.traces.some((t) => t.name === 'Gas Crossover'));
	assert.ok(xover.traces.some((t) => t.name === 'CPORE (3)'));
	assert.ok(xover.traces.some((t) => t.name === 'S_hi (1−Sxo)'));

	// 2. Separate Tracks mode with VSH_DN impact + dynamic fluid properties toggle
	//    (also verifies all-null RHO_H_APP falls back to finite RHO_H)
	const tracks = buildHcCorrQcPlot({
		curves: { ...curves, RHO_H_APP: [null, null, null, null, null] },
		depthsMeters: depths,
		indices,
		depthUnit: 'ft',
		viewMode: 'tracks',
		impactTrack: 'vsh',
		showFluidProps: true,
		params: { ...baseParams, hcFluidMode: 'dynamic' },
		coreSamples
	});
	assert.equal(tracks.trackCount, 5);
	assert.ok(tracks.traces.some((t) => t.name === 'RHO_H (g/cc)'));
	assert.ok(tracks.traces.some((t) => t.name === 'HI_H (v/v)'));
	assert.ok(tracks.traces.some((t) => t.name === 'NPHI_HC'));
	assert.ok(tracks.traces.some((t) => t.name === 'RHOB_HC'));
	assert.ok(tracks.traces.some((t) => t.name === 'VSH_DN (HC)'));

	// 2b. Constant mode with showFluidProps=true renders constant ρ_hc / HI_hc / ρ_w lines
	const constCurves = { ...curves, RHO_H: undefined, HI_H: undefined };
	const constFluidPlot = buildHcCorrQcPlot({
		curves: constCurves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'crossover',
		impactTrack: 'phit',
		showFluidProps: true,
		params: baseParams
	});
	assert.ok(constFluidPlot.traces.some((t) => String(t.name).startsWith('ρ_hc =')));
	assert.ok(constFluidPlot.traces.some((t) => String(t.name).startsWith('HI_hc =')));
	assert.ok(constFluidPlot.traces.some((t) => String(t.name).startsWith('ρ_w =')));

	// 3. Delta Shift mode
	const delta = buildHcCorrQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'delta',
		impactTrack: 'phit',
		showFluidProps: false,
		params: baseParams
	});
	assert.equal(delta.trackCount, 4);
	assert.ok(delta.traces.some((t) => t.name === 'ΔNPHI (v/v)'));
	assert.ok(delta.traces.some((t) => t.name === 'ΔRHOB (g/cc)'));
	assert.ok(delta.traces.some((t) => t.name === 'ΔPHIT (v/v)'));

	// 4. Shift Vectors 2D crossplot mode
	const vec = buildHcCorrQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'vectors',
		impactTrack: 'phit',
		showFluidProps: false,
		params: baseParams
	});
	assert.equal(vec.trackCount, 1);
	assert.ok(vec.traces.some((t) => String(t.name).startsWith('Shift Vectors (2)')));
	assert.ok(vec.traces.some((t) => t.name === 'Raw Pre-Shift'));
	assert.ok(vec.traces.some((t) => t.name === 'HC-Corrected'));
	assert.ok(vec.traces.some((t) => t.name === 'SSC Triangle'));
	assert.ok(vec.traces.some((t) => String(t.name).startsWith('Fluid Angle')));
	assert.ok(vec.layout.xaxis.range[0] < 1.0 && vec.layout.xaxis.range[1] > 1.0);
	assert.ok(vec.layout.yaxis.range[0] > 1.0 && vec.layout.yaxis.range[1] < 1.0);
	assert.equal(vec.layout.shapes[0].x1, vec.layout.xaxis.range[1]);
	assert.equal(vec.layout.shapes[0].y0, vec.layout.yaxis.range[1]);
});

test('dynamic fluid angle guide and confidence-weighted water-zone null check stay synced with backend', () => {
	const depths = [2000, 2000.5, 2001, 2001.5, 2002];
	const indices = [0, 1, 2, 3, 4];
	// Sample 2 has low NPHI_QC_CONF (0.1 -> takes median trend 0.24 instead of raw 0.29)
	const curves = {
		DEPT: depths,
		VSH_GR: [0.05, 0.05, 0.05, 0.05, 0.05],
		NPHI: [0.24, 0.24, 0.29, 0.24, 0.24],
		NPHI_ENV_CORR: [0.24, 0.24, 0.29, 0.24, 0.24],
		NPHI_QC_CONF: [0.95, 0.95, 0.1, 0.95, 0.95],
		RHOB: [2.25, 2.25, 2.25, 2.25, 2.25],
		RHOB_ENV_CORR: [2.25, 2.25, 2.25, 2.25, 2.25],
		RHOB_QC_CONF: [0.95, 0.95, 0.95, 0.95, 0.95],
		// Backend confidence-weighted baseline turns sample 2 into 0.24 -> unflagged NPHI_HC == 0.24
		NPHI_HC: [0.24, 0.24, 0.24, 0.24, 0.24],
		RHOB_HC: [2.25, 2.25, 2.25, 2.25, 2.25],
		HC_FLAG: [0, 0, 0, 0, 0],
		RHO_W: [1.08, 1.08, 1.08, 1.08, 1.08],
		HI_W: [0.92, 0.92, 0.92, 0.92, 0.92],
		RHO_H: [0.67, 0.67, 0.67, 0.67, 0.67],
		HI_H: [0.97, 0.97, 0.97, 0.97, 0.97]
	};
	const dynParams = {
		...baseParams,
		hcCorrectionMethod: 'sxo_flushed_zone',
		hcFluidMode: 'dynamic',
		useEnvCorrected: true,
		confidenceWeighting: true,
		mudType: 'WBM',
		mudFiltrateDensity: 1.08,
		mudFiltrateSalinity: 150000
	};

	const summary = computeHcCorrQcSummary(curves, depths, indices, dynParams);
	assert.equal(summary.assertions.find((a) => a.id === 'water_zone_null')?.status, 'pass');
	assert.ok(summary.effHiMf !== null && summary.effHiHc !== null && summary.effHiHc > summary.effHiMf);
	// Dynamic oil (HI=0.97) in 150k ppm brine (HI=0.92) -> theoretical angle > 90 deg (~96 deg)
	assert.ok(summary.theoreticalAngleDeg !== null && summary.theoreticalAngleDeg > 90);

	const vec = buildHcCorrQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'vectors',
		impactTrack: 'phit',
		showFluidProps: false,
		params: dynParams
	});
	const angleTrace = vec.traces.find((t) => String(t.name).startsWith('Fluid Angle'));
	assert.ok(angleTrace, 'Fluid Angle guide trace should exist');
	const match = String(angleTrace.name).match(/([\d.]+)°/);
	assert.ok(match && Number(match[1]) > 90, `Expected dynamic angle > 90°, got ${angleTrace.name}`);
});

test('computeHcCorrQcSummary verifies badhole intervals are protected/unchanged in HC mode', () => {
	const { depths, curves, indices } = sampleDataset();
	// Mark sample 0 as BADHOLE with original NPHI/RHOB preserved
	const bhProtected = {
		...curves,
		BADHOLE: [1, 0, 0, 0, 0]
	};
	const passSummary = computeHcCorrQcSummary(bhProtected, depths, indices, baseParams);
	const passRow = passSummary.regimeRows.find((r) => r.REGIME.includes('Badhole'));
	assert.ok(passRow);
	assert.equal(passRow.STATUS, 'PASS');
	assert.equal(passRow.MEAN_DNPHI, 0);
	assert.equal(passRow.MEAN_DRHOB, 0);

	// If a badhole sample was improperly shifted, status should degrade to WARN
	const bhShifted = {
		...bhProtected,
		RHOB_HC: [2.45, 2.28, 2.27, 2.58, 1.45]
	};
	const warnSummary = computeHcCorrQcSummary(bhShifted, depths, indices, baseParams);
	const warnRow = warnSummary.regimeRows.find((r) => r.REGIME.includes('Badhole'));
	assert.ok(warnRow);
	assert.equal(warnRow.STATUS, 'WARN');
});

test('resolveBaselineCurve isolates coal and clean sand from adjacent washed-out shale (BAYAN-005 regression)', () => {
	// 0..19 clean sand (GR=40), 20..39 in-gauge coal (RHOB=1.55, NPHI=0.45),
	// 40..59 washed-out shale (GR=130, RHOB=2.38, NPHI=0.35, conf=0.15), 60..79 clean sand (GR=42)
	const n = 80;
	const indices = Array.from({ length: n }, (_, i) => i);
	const gr = indices.map((i) => (i < 20 ? 40 : i < 40 ? 65 : i < 60 ? 130 : 42));
	const rhob = indices.map((i) => (i < 20 ? 2.22 : i < 40 ? 1.55 : i < 60 ? 2.38 : 2.24));
	const nphi = indices.map((i) => (i < 20 ? 0.23 : i < 40 ? 0.45 : i < 60 ? 0.35 : 0.22));
	const conf = indices.map((i) => (i >= 40 && i < 60 ? 0.15 : 0.95));

	const curves = {
		GR: gr,
		GR_ENV_CORR: gr,
		RHOB: rhob,
		RHOB_ENV_CORR: rhob,
		RHOB_QC_CONF: conf,
		NPHI: nphi,
		NPHI_ENV_CORR: nphi,
		NPHI_QC_CONF: conf
	};
	const params = {
		useRawOriLogs: false,
		useNormalizedLogs: false,
		useEnvCorrected: true,
		confidenceWeighting: true,
		coalRhobMax: 2.0,
		coalNphiMin: 0.3
	};

	const rhobOut = resolveBaselineCurve(curves, 'RHOB', indices, params);
	const nphiOut = resolveBaselineCurve(curves, 'NPHI', indices, params);
	assert.ok(rhobOut && nphiOut);

	// Washed-out shale below coal must stay at shale RHOB (2.38), never pulled into NE quadrant (~1.7-2.0)
	for (let i = 40; i < 60; i++) {
		assert.equal(rhobOut.values[i], 2.38);
		assert.equal(nphiOut.values[i], 0.35);
	}
	// Coal seam remains untouched
	for (let i = 20; i < 40; i++) {
		assert.equal(rhobOut.values[i], 1.55);
	}
});

test('computeHcCorrQcSummary flags ill-conditioned oil ray and tracks active PHIT RMSE alongside xplot RMSE', () => {
	const depths = [3000, 3000.5, 3001, 3001.5];
	const indices = [0, 1, 2, 3];
	const curves = {
		DEPT: depths,
		VSH_GR: [0.35, 0.35, 0.35, 0.35],
		NPHI: [0.19, 0.18, 0.2, 0.19],
		RHOB: [2.3, 2.31, 2.29, 2.3],
		// Simulated badly over-shifted crossplot oil curves (~110 deg ray, nearly parallel to sand line ~121.7 deg)
		NPHI_HC: [0.13, 0.12, 0.14, 0.13],
		RHOB_HC: [2.48, 2.49, 2.47, 2.48],
		HC_FLAG: [1, 1, 1, 1],
		// Active PHIT/PHIE from Density + Fluid (RHO_FL) on pre-HC RHOB matches core (~0.21)
		PHIT: [0.21, 0.205, 0.215, 0.21],
		PHIE: [0.17, 0.165, 0.175, 0.17],
		CPORE: [0.21, 0.2, 0.22, 0.21]
	};
	const summary = computeHcCorrQcSummary(curves, depths, indices, {
		...baseParams,
		hcCorrectionMethod: 'crossplot',
		porosityMethod: 'den',
		fluidDensityMode: 'continuous'
	});
	assert.equal(summary.porosityReroutedToPreHc, true);
	assert.ok(summary.coreRmseActivePhit !== null && summary.coreRmseActivePhit < 0.01);
	assert.ok(summary.coreRmseHc !== null && summary.coreRmseHc > 0.08);
	const condChk = summary.assertions.find((a) => a.id === 'hc_ray_conditioning');
	assert.ok(condChk, 'Expected hc_ray_conditioning assertion in crossplot mode');
	assert.equal(condChk.status, 'fail');
});

test('resolveBaselineCurve folds *_IMP gaps when useImputedLogs=true and composes with *_ENV_CORR', () => {
	const indices = [0, 1, 2, 3];
	const curves = {
		RHOB: [2.3, null, null, 2.35],
		RHOB_IMP: [2.3, 2.32, 2.33, 2.35],
		RHOB_IMP_FLAG: [0, 1, 1, 0],
		RHOB_ENV_CORR: [2.31, null, null, 2.36]
	};

	const rawOnly = resolveBaselineCurve(curves, 'RHOB', indices, {
		useRawOriLogs: false,
		useImputedLogs: false,
		useNormalizedLogs: false,
		useEnvCorrected: false,
		confidenceWeighting: false,
		coalRhobMax: 2.0,
		coalNphiMin: 0.3
	});
	assert.deepEqual(rawOnly?.values, [2.3, null, null, 2.35]);

	const impAndEnv = resolveBaselineCurve(curves, 'RHOB', indices, {
		useRawOriLogs: false,
		useImputedLogs: true,
		useNormalizedLogs: false,
		useEnvCorrected: true,
		confidenceWeighting: false,
		coalRhobMax: 2.0,
		coalNphiMin: 0.3
	});
	assert.deepEqual(impAndEnv?.values, [2.31, 2.32, 2.33, 2.36]);
});

test('resolveBaselineCurve follows canonical precedence: *_NORM > *_ENV_CORR > *_IMP > raw', () => {
	const indices = [0, 1, 2, 3];
	const curves = {
		GR: [40, 40, 40, 40],
		RHOB: [2.3, 2.31, null, 2.33],
		RHOB_IMP: [2.3, 2.31, 2.32, 2.33],
		RHOB_IMP_FLAG: [0, 0, 1, 0],
		RHOB_ENV_CORR: [2.4, 2.41, null, 2.43],
		RHOB_NORM: [2.5, null, null, 2.53],
		RHOB_QC_CONF: [0.95, 0.95, 0.95, 0.95]
	};

	const res = resolveBaselineCurve(curves, 'RHOB', indices, {
		useRawOriLogs: false,
		useImputedLogs: true,
		useNormalizedLogs: true,
		useEnvCorrected: true,
		confidenceWeighting: false,
		coalRhobMax: 2.0,
		coalNphiMin: 0.3
	});
	assert.equal(res?.name, 'RHOB_NORM');
	assert.deepEqual(res?.values, [2.5, 2.41, 2.32, 2.53]);

	const resConf = resolveBaselineCurve(curves, 'RHOB', indices, {
		useRawOriLogs: false,
		useImputedLogs: true,
		useNormalizedLogs: true,
		useEnvCorrected: true,
		confidenceWeighting: true,
		coalRhobMax: 2.0,
		coalNphiMin: 0.3
	});
	assert.equal(resConf?.name, 'RHOB_NORM (conf-wt)');
	assert.deepEqual(resConf?.values, [2.5, 2.41, 2.32, 2.53]);
});

test('HC Correction QC detects and highlights crossplot samples capped at max S_hi', () => {
	// Oil zone (WBM apparent filtrate 1.07 g/cc, oil apparent 0.77 g/cc -> Δρ_fl = 0.30 g/cc).
	// For clean sand (VSH_GR = 0, rho_ma = 2.65) at RHOB = 2.25, max_shc = 0.85:
	// rho_fl_min = 0.15*1.07 + 0.85*0.77 = 0.815; phi_est = (2.65 - 2.25) / (2.65 - 0.815) = 0.21798;
	// max_drhob = 0.21798 * 0.85 * 0.30 = 0.05559 g/cc -> capped RHOB_HC = 2.3056 g/cc.
	const depths = [3570.0, 3570.15, 3570.3, 3570.45];
	const indices = [0, 1, 2, 3];
	const curves = {
		NPHI: [0.16, 0.17, 0.19, 0.22],
		RHOB: [2.25, 2.25, 2.30, 2.35],
		NPHI_HC: [0.165, 0.175, 0.192, 0.22],
		RHOB_HC: [2.3056, 2.3056, 2.315, 2.35],
		HC_FLAG: [1, 1, 1, 0],
		VSH_GR: [0.0, 0.0, 0.0, 0.2],
		RHO_MF_APP: [1.07, 1.07, 1.07, 1.07],
		HI_MF: [0.95, 0.95, 0.95, 0.95],
		RHO_H_APP: [0.77, 0.77, 0.77, 0.77],
		HI_H: [0.93, 0.93, 0.93, 0.93]
	};
	const params = {
		logCorrectionMode: 'hc',
		hcCorrectionMethod: 'crossplot',
		hcFluidMode: 'dynamic',
		model: 'ssc',
		drySandNphi: -0.02,
		drySandRhob: 2.65,
		drySiltNphi: 0.07,
		drySiltRhob: 2.68,
		dryClayNphi: 0.33,
		dryClayRhob: 2.7,
		fluidNphi: 1.0,
		fluidRhob: 1.0,
		rhoWater: 1.0,
		rhoHc: 0.72,
		hiHc: 0.93,
		hcShaleCutoff: 0.5,
		hcMaxShc: 0.85,
		enableCoalFlagging: false,
		coalRhobMax: 1.9,
		coalNphiMin: 0.35,
		useApparentElecDensity: true,
		useFiltrateInCrossplot: true
	};

	const summary = computeHcCorrQcSummary(curves, depths, indices, params);
	assert.equal(summary.flaggedCount, 3);
	assert.equal(summary.shcCappedCount, 2);
	assert.equal(summary.maxShc, 0.85);

	const condCheck = summary.assertions.find((a) => a.id === 'hc_ray_conditioning');
	assert.ok(condCheck, 'Expected hc_ray_conditioning assertion');
	assert.equal(condCheck.status, 'warn');
	assert.match(condCheck.detail, /2\/3 .*S_hi ≤ 0\.85/);

	const plot = buildHcCorrQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'ft',
		viewMode: 'vectors',
		impactTrack: 'phit',
		showFluidProps: false,
		params
	});
	const capTrace = plot.traces.find((t) => String(t.name ?? '').startsWith('Capped · S_hi ≤ 0.85'));
	assert.ok(capTrace, 'Expected amber capped overlay trace on vectors crossplot');
	assert.equal(capTrace.x.length, 2);
	assert.equal(capTrace.customdata, undefined);

	const corrTrace = plot.traces.find((t) => t.name === 'HC-Corrected');
	assert.ok(corrTrace);
	assert.match(corrTrace.text[0], /Capped: S_hi ≤ 0\.85/);
	assert.doesNotMatch(corrTrace.text[2], /Capped:/);
});
