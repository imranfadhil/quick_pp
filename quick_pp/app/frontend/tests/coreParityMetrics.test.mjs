import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildPermStatsTooltip,
	buildPoroStatsTooltip,
	buildVshStatsTooltip,
	computeAgreementStats,
	computePermAxisExponents,
	computePermParityStats,
	computePoroAxisRange,
	computePoroParityStats,
	gradeCcc,
	gradePermLogBias,
	gradePermLogRmse,
	gradePoroBias,
	gradePoroRmse,
	gradeR2Parity,
	gradeVshBias,
	gradeVshRmse,
	metricToneClass,
	sampleLogCurveAtDepth
} from '../src/lib/utils/coreParityMetrics.ts';

test('porosity parity computes CCC, Pearson r, 1:1 R2, bias decomposition, and narrow-range flag', () => {
	// Tight reservoir sand cluster (CPORE ~0.20–0.24, sigma ~0.014) with a -0.015 systematic bias
	const pairs = [
		{ core: 0.2, pred: 0.185 },
		{ core: 0.21, pred: 0.195 },
		{ core: 0.22, pred: 0.205 },
		{ core: 0.23, pred: 0.215 },
		{ core: 0.24, pred: 0.225 }
	];
	const stats = computePoroParityStats(pairs, 'PHIT');
	assert.equal(stats.count, 5);
	assert.equal(stats.excludedCount, 0);
	assert.equal(stats.rmse, 0.015);
	assert.equal(stats.bias, -0.015);
	assert.equal(stats.unbiased_rmse, 0);
	assert.equal(stats.bias_mse_pct, 100);
	assert.equal(stats.within_2pu_pct, 100);
	assert.equal(stats.narrow_range, true);
	// Exact correlation r=1, 1:1 R2 is negative because bias (0.015) > std_core (0.01414)
	assert.equal(stats.pearson_r, 1);
	assert.equal(stats.pearson_r2, 1);
	assert.ok(stats.r2 < 0);
	// Lin's CCC remains bounded and interpretable in (0, 1)
	assert.ok(stats.ccc > 0.5 && stats.ccc < 0.75);
	assert.match(buildPoroStatsTooltip(stats), /Narrow core porosity range/);
	assert.match(buildPoroStatsTooltip(stats), /Bias accounts for 100% of MSE/);
});

test('porosity parity excludes flagged badhole/coal pairs from stats while tracking excludedCount', () => {
	const stats = computePoroParityStats(
		[
			{ core: 0.15, pred: 0.15, flagged: false },
			{ core: 0.25, pred: 0.25, flagged: false },
			{ core: 0.2, pred: 0.45, flagged: true } // badhole spike
		],
		'PHIE'
	);
	assert.equal(stats.count, 2);
	assert.equal(stats.totalCount, 3);
	assert.equal(stats.excludedCount, 1);
	assert.equal(stats.rmse, 0);
	assert.equal(stats.ccc, 1);
	assert.equal(stats.r2, 1);
});

test('permeability parity computes 1:1 log10 RMSE, bias, factor error, and guards sub-floor values', () => {
	// Systematic 1-decade underprediction (pred = core / 10) + one sub-floor outlier
	const stats = computePermParityStats([
		{ core: 10, pred: 1 },
		{ core: 100, pred: 10 },
		{ core: 1000, pred: 100 },
		{ core: 50, pred: 1e-6 } // below 1e-3 mD floor -> excluded from log stats
	]);
	assert.equal(stats.count, 3);
	assert.equal(stats.belowFloorCount, 1);
	assert.equal(stats.log10_rmse, 1.0);
	assert.equal(stats.log10_mae, 1.0);
	assert.equal(stats.log10_bias, -1.0);
	assert.equal(stats.unbiased_log10_rmse, 0);
	assert.equal(stats.bias_mse_pct, 100);
	assert.equal(stats.factor_error, 10);
	assert.equal(stats.bias_factor, 0.1);
	assert.equal(stats.within_half_dec_pct, 0);
	assert.equal(stats.within_one_dec_pct, 100);
	assert.equal(stats.pearson_r, 1);
	assert.ok(stats.ccc > 0.5 && stats.ccc < 0.7);
	assert.match(buildPermStatsTooltip(stats), /1 <0\.001 mD excl/);
});

test('sampleLogCurveAtDepth linearly interpolates porosity and log10-interpolates permeability', () => {
	const depths = [1000, 1000.5, 1001.0];
	const poro = [0.2, 0.24, 0.28];
	const perm = [1, 100, 10000];

	const pMid = sampleLogCurveAtDepth(depths, poro, 1000.25, { mode: 'linear' });
	assert.equal(pMid.interpolated, true);
	assert.ok(Math.abs(pMid.value - 0.22) < 1e-12);

	const kMid = sampleLogCurveAtDepth(depths, perm, 1000.25, { mode: 'log10' });
	assert.equal(kMid.interpolated, true);
	assert.ok(Math.abs(kMid.value - 10) < 1e-9);

	// Respects excluded bracketing samples (falls back to nearest)
	const pBlocked = sampleLogCurveAtDepth(depths, poro, 1000.1, {
		mode: 'linear',
		isExcludedAt: (i) => i === 1
	});
	assert.equal(pBlocked.interpolated, false);
	assert.equal(pBlocked.value, 0.2);

	// Returns nearestIdx even when target curve array is empty
	const emptyCurve = sampleLogCurveAtDepth(depths, [], 1000.45);
	assert.equal(emptyCurve.nearestIdx, 1);
	assert.equal(emptyCurve.value, null);
});

test('axis helpers expand perm bounds dynamically and zoom poro range tightly when requested', () => {
	assert.deepEqual(computePermAxisExponents([10, 500], [5, 200]), [-2, 4.5]);
	const [minExp, maxExp] = computePermAxisExponents([0.002, 50000], [1, 100]);
	assert.ok(minExp < -2);
	assert.ok(maxExp > 4.5);

	const full = computePoroAxisRange([0.2, 0.24], [0.18, 0.23], false);
	assert.equal(full[0], 0);
	assert.ok(full[1] >= 0.35);

	const zoomed = computePoroAxisRange([0.2, 0.24], [0.18, 0.23], true);
	assert.ok(zoomed[0] > 0.14 && zoomed[0] < 0.18);
	assert.ok(zoomed[1] > 0.24 && zoomed[1] < 0.28);
});

test('semantic grading never colors negative R2 or poor calibration green', () => {
	assert.equal(gradeR2Parity(-1.826), 'bad');
	assert.equal(metricToneClass(gradeR2Parity(-1.826)), 'text-red-700');
	assert.equal(gradeCcc(0.82), 'ok');
	assert.equal(gradeCcc(0.5), 'warn');
	assert.equal(gradeCcc(0.15), 'bad');
	assert.equal(gradePoroRmse(0.018), 'ok');
	assert.equal(gradePoroRmse(0.0226), 'warn');
	assert.equal(gradePoroBias(-0.0133), 'warn');
	assert.equal(gradePermLogRmse(1.346), 'bad');
	assert.equal(gradePermLogBias(-0.9), 'bad');
	assert.equal(gradeVshRmse(0.08), 'ok');
	assert.equal(gradeVshRmse(0.15), 'warn');
	assert.equal(gradeVshRmse(0.22), 'bad');
	assert.equal(gradeVshBias(-0.04), 'warn');
});

test('Vshale agreement metrics and tooltip flag narrow-regime R2 sensitivity cleanly', () => {
	// Narrow clean-shale window (VSH_DN ~0.82–0.88) with modest bias
	const ref = [0.82, 0.84, 0.86, 0.88];
	const pred = [0.76, 0.78, 0.8, 0.82];
	const ag = computeAgreementStats(ref, pred);
	assert.equal(ag.pearson_r, 1);
	assert.ok(ag.r2 < 0);
	assert.ok(ag.ccc > 0 && ag.ccc < 0.5);
	const tip = buildVshStatsTooltip({
		count: 4,
		rmse: 0.06,
		unbiased_rmse: 0,
		bias: -0.06,
		bias_mse_pct: 100,
		r2: ag.r2,
		ccc: ag.ccc,
		pearson_r: ag.pearson_r,
		pearson_r2: ag.pearson_r2,
		std_ref: Number(ag.stdX.toFixed(3)),
		narrow_range: true
	});
	assert.match(tip, /Narrow VSH_DN spread/);
	assert.match(tip, /1:1 R² \(Nash-Sutcliffe\)/);
});
