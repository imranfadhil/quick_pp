import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	evaluateLithologyClosureQc,
	hasPositiveNonTightCurve,
	isDuplicatePositiveCurve,
	sanitizeLoadedLithologyCurves,
	scaleLithologyForPlot,
	stackFluidPoreVolumes
} from '../src/lib/utils/lithologyPlot.ts';

test('plot scales mineral fractions to available matrix without changing source curves', () => {
	const curves = [[0.2, 0.4, null, 0], [0.8, 0.4, null, 0]];
	const scaled = scaleLithologyForPlot(curves, [0.25, null, 0.2, 1]);
	assert.ok(Math.abs(scaled[0][0] - 0.15) < 1e-12);
	assert.ok(Math.abs(scaled[1][0] - 0.6) < 1e-12);
	assert.deepEqual(scaled.map((curve) => curve.slice(1)), [[0.5, null, 0], [0.5, null, 0]]);
	assert.deepEqual(curves, [[0.2, 0.4, null, 0], [0.8, 0.4, null, 0]]);
});

test('plot normalizes mineral fractions across full 0..1 when includePore is false', () => {
	const curves = [[0.2, 0.3, null, 0], [0.8, 0.3, null, 0]];
	const matrixOnly = scaleLithologyForPlot(curves, [0.25, 0.4, 0.2, 1], false);
	assert.ok(Math.abs(matrixOnly[0][0] - 0.2) < 1e-12);
	assert.ok(Math.abs(matrixOnly[1][0] - 0.8) < 1e-12);
	assert.ok(Math.abs(matrixOnly[0][1] - 0.5) < 1e-12);
	assert.ok(Math.abs(matrixOnly[1][1] - 0.5) < 1e-12);
	assert.equal(matrixOnly[0][2], null);
	assert.equal(matrixOnly[0][3], 0);
});

test('fluid pore stack draws bulk hydrocarbons plus residual water without overflow', () => {
	const near = (a, b) => Math.abs(a - b) < 1e-9;
	const phit = [0.2, 0.3, null];
	const oil = [0.1, 0.15, 0.2];
	const gas = [0.0, 0.05, 0.1];
	const water = [0.1, 0.3, 0.1];
	const stack = stackFluidPoreVolumes([oil, gas], phit, water);

	// Matrix top = 1 - PHIT, so the stack always starts at the mineral boundary.
	assert.equal(stack.base[0], 0.8);
	assert.equal(stack.base[1], 0.7);
	assert.equal(stack.base[2], null);

	// Hydrocarbons are drawn as-is (bulk v/v); water is the residual pore volume.
	assert.ok(near(stack.totals[0][0], 0.1)); // oil in pore 0.2
	assert.ok(near(stack.totals[1][0], 0.0)); // gas
	assert.ok(near(stack.totals[2][0], 0.1)); // water = 0.2 - 0.1
	assert.ok(near(stack.totals[0][1], 0.15));
	assert.ok(near(stack.totals[1][1], 0.05));
	assert.ok(near(stack.totals[2][1], 0.1)); // water = 0.3 - 0.15 - 0.05
	assert.ok(near(stack.tops[2][0], 1.0)); // matrix + fluids = 1 v/v
	assert.ok(near(stack.tops[2][1], 1.0));
});

test('fluid pore stack scales hydrocarbons down when they exceed the pore space', () => {
	const near = (a, b) => Math.abs(a - b) < 1e-9;
	const stack = stackFluidPoreVolumes([[0.5]], [0.2], [0.0]);
	assert.ok(near(stack.totals[0][0], 0.2)); // clamped to the pore volume
	assert.ok(near(stack.totals[1][0], 0.0));
	assert.ok(near(stack.tops[1][0], 1.0));
});

test('fluid pore stack keeps irreducible water when only Sw is available', () => {
	const near = (a, b) => Math.abs(a - b) < 1e-9;
	const stack = stackFluidPoreVolumes([], [0.3], [0.24]);
	assert.ok(near(stack.base[0], 0.7));
	assert.ok(near(stack.totals[0][0], 0.24)); // water = PHIT x Sw
	assert.ok(near(stack.tops[0][0], 0.94));
});

test('isDuplicatePositiveCurve rejects matching zeros on narrow depth-filtered intervals', () => {
	// Reproduces Heather 2-5-1: 22,149 rows where VSAND and VCALC are both 0 outside the
	// 500-row filtered zone, VSAND > 0 in sands, and VCALC > 0 only on 24 tight rows.
	const n = 22149;
	const vsand = new Array(n).fill(0);
	const vcalc = new Array(n).fill(Number.NaN);
	for (let i = 16500; i < 20128; i++) vcalc[i] = 0;
	for (let i = 18850; i < 19170; i++) vsand[i] = 0.72;
	for (let i = 19200; i < 19224; i++) {
		vsand[i] = 0;
		vcalc[i] = 0.8;
	}

	assert.equal(isDuplicatePositiveCurve(vsand, vcalc), false);
	// Matching all-zeros also must not be classified as duplicate
	assert.equal(isDuplicatePositiveCurve([0, 0, 0, Number.NaN], [0, 0, 0, Number.NaN]), false);
	// Genuine legacy duplicate with positive values across all finite pairs returns true
	assert.equal(
		isDuplicatePositiveCurve([Number.NaN, 0.0, 0.75, 0.82], [Number.NaN, 0.0, 0.75, 0.82]),
		true
	);
});

test('hasPositiveNonTightCurve excludes tight-streak cement rows', () => {
	const vcalc = [0, 0, 0.78, 0.81, 0];
	const tightFlag = [0, 0, 1, 1, 0];
	assert.equal(hasPositiveNonTightCurve(vcalc, tightFlag), false);
	assert.equal(hasPositiveNonTightCurve([0, 0.4, 0.78, 0.81, 0], tightFlag), true);
});

test('sanitizeLoadedLithologyCurves preserves VSAND and SSC model on clastic wells with tight streaks', () => {
	const n = 22149;
	const vsand = new Array(n).fill(0);
	const vsilt = new Array(n).fill(Number.NaN);
	const vclay = new Array(n).fill(Number.NaN);
	const vcalc = new Array(n).fill(Number.NaN);
	const tightFlag = new Array(n).fill(Number.NaN);
	for (let i = 16500; i < 20128; i++) {
		vsilt[i] = 0.15;
		vclay[i] = 0.85;
		vcalc[i] = 0;
	}
	for (let i = 18820; i < 19321; i++) {
		tightFlag[i] = 0;
	}
	for (let i = 18850; i < 19170; i++) {
		vsand[i] = 0.74;
		vsilt[i] = 0.08;
		vclay[i] = 0.18;
	}
	for (let i = 19200; i < 19224; i++) {
		vsand[i] = 0;
		vsilt[i] = 0;
		vclay[i] = 0.22;
		vcalc[i] = 0.78;
		tightFlag[i] = 1;
	}

	const withCfg = sanitizeLoadedLithologyCurves(
		{ VSAND: vsand, VSILT: vsilt, VCLAY: vclay, VCALC: vcalc, TIGHT_FLAG: tightFlag },
		'ssc',
		'ssc'
	);
	assert.deepEqual(withCfg.zeroedCurves, {});
	assert.equal(withCfg.inferredModel, null);

	// Even without explicit config key, tight-only VCALC must not wipe VSAND or flip model
	const withoutCfg = sanitizeLoadedLithologyCurves(
		{ VSAND: vsand, VSILT: vsilt, VCLAY: vclay, VCALC: vcalc, TIGHT_FLAG: tightFlag },
		null,
		'ssc'
	);
	assert.deepEqual(withoutCfg.zeroedCurves, {});
	assert.equal(withoutCfg.inferredModel, null);
});

test('sanitizeLoadedLithologyCurves cleans genuine legacy carbonate duplicate while preserving NaN', () => {
	const vcalc = [Number.NaN, 0.75, 0.82, Number.NaN];
	const vsand = [Number.NaN, 0.75, 0.82, Number.NaN];
	const vclay = [Number.NaN, 0.25, 0.18, Number.NaN];

	const res = sanitizeLoadedLithologyCurves(
		{ VSAND: vsand, VCALC: vcalc, VCLAY: vclay },
		'carbonate',
		'ssc'
	);
	assert.equal(res.inferredModel, 'carbonate');
	assert.equal(res.carbonateModel, 'single');
	assert.equal(res.carbonateType, 'limestone');
	assert.ok(Array.isArray(res.zeroedCurves.VSAND));
	assert.ok(Number.isNaN(res.zeroedCurves.VSAND[0]));
	assert.equal(res.zeroedCurves.VSAND[1], 0);
	assert.equal(res.zeroedCurves.VSAND[2], 0);
	assert.ok(Number.isNaN(res.zeroedCurves.VSAND[3]));
});

test('evaluateLithologyClosureQc accepts matrix and bulk closure and flags missing minerals', () => {
	// Matrix basis (sum = 1.0)
	const matrixQc = evaluateLithologyClosureQc(
		[
			[0.2, 0.15, 0.8, 0.3],
			[0.7, 0.75, 0.1, 0.6],
			[0.1, 0.1, 0.1, 0.1]
		],
		[0.2, 0.18, 0.05, 0.15]
	);
	assert.equal(matrixQc.hasIssue, false);

	// Bulk basis (sum = 1 - PHIT)
	const bulkQc = evaluateLithologyClosureQc(
		[
			[0.16, 0.12, 0.76, 0.255],
			[0.56, 0.615, 0.095, 0.51],
			[0.08, 0.085, 0.095, 0.085]
		],
		[0.2, 0.18, 0.05, 0.15]
	);
	assert.equal(bulkQc.hasIssue, false);

	// Missing VSAND (VCLAY + VSILT = 0.25 while 1 - PHIT = 0.80)
	const missingSandQc = evaluateLithologyClosureQc(
		[
			[0.18, 0.15, 0.2, 0.17],
			[0.07, 0.08, 0.06, 0.08]
		],
		[0.2, 0.18, 0.19, 0.2]
	);
	assert.equal(missingSandQc.hasIssue, true);
	assert.equal(missingSandQc.badgeLabel, 'ΣV < 1');
	assert.equal(missingSandQc.underClosedCount, 4);
	assert.ok(missingSandQc.minSum !== null && missingSandQc.minSum < 0.3);

	// Over-closed volumes (> 1.05)
	const overQc = evaluateLithologyClosureQc(
		[
			[0.8, 0.75, 0.82, 0.78],
			[0.5, 0.55, 0.52, 0.48]
		],
		[0.1, 0.1, 0.1, 0.1]
	);
	assert.equal(overQc.hasIssue, true);
	assert.equal(overQc.badgeLabel, 'ΣV > 1');
	assert.equal(overQc.overClosedCount, 4);
});
