import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildHingleRtTicks,
	computeHingleXMax,
	defaultHingleEndpoints,
	hingleIsoSwRay,
	hingleX
} from '../src/lib/utils/hingle.ts';

test('defaultHingleEndpoints respects clastic and carbonate lithology settings', () => {
	const sandRhob = defaultHingleEndpoints('RHOB', {
		model: 'ssc',
		drySandRhob: 2.65,
		fluidRhob: 1.0
	});
	assert.equal(sandRhob.matrixVal, 2.65);
	assert.equal(sandRhob.fluidVal, 1.0);
	assert.equal(sandRhob.invertY, true);

	const doloRhob = defaultHingleEndpoints('RHOB', {
		model: 'carbonate',
		carbonateType: 'dolostone',
		dryDoloRhob: 2.87,
		fluidRhob: 1.05
	});
	assert.equal(doloRhob.matrixVal, 2.87);
	assert.equal(doloRhob.fluidVal, 1.05);

	const calcDtc = defaultHingleEndpoints('DTC', {
		model: 'carbonate',
		carbonateType: 'limestone',
		sonicFluidDt: 190
	});
	assert.equal(calcDtc.matrixVal, 47.6);
	assert.equal(calcDtc.fluidVal, 190);
	assert.equal(calcDtc.invertY, false);

	const phit = defaultHingleEndpoints('PHIT');
	assert.equal(phit.matrixVal, 0);
	assert.equal(phit.fluidVal, 1);
	assert.equal(phit.invertY, false);
});

test('hingleX and hingleIsoSwRay satisfy Archie relation exactly', () => {
	const a = 1.0;
	const m = 2.0;
	const n = 2.0;
	const rw = 0.05;
	const sw = 0.5;
	const phi = 0.25;

	// True Rt from Archie: Rt = (a * Rw) / (phi^m * Sw^n)
	const rt = (a * rw) / (Math.pow(phi, m) * Math.pow(sw, n));
	const xPoint = hingleX(rt, m);

	const ray = hingleIsoSwRay({
		a,
		m,
		n,
		rw,
		sw,
		matrixVal: 2.65,
		fluidVal: 1.0,
		phiMax: phi
	});
	assert.equal(ray.x[0], 0);
	assert.equal(ray.y[0], 2.65);
	assert.ok(Math.abs(ray.x[1] - xPoint) < 1e-12);
	assert.ok(Math.abs(ray.y[1] - (2.65 - phi * 1.65)) < 1e-12);
});

test('buildHingleRtTicks starts at infinity and enforces spacing', () => {
	const { tickvals, ticktext } = buildHingleRtTicks(1.5, 2.0, 0.08);
	assert.equal(tickvals[0], 0);
	assert.equal(ticktext[0], '∞');
	assert.ok(tickvals.length >= 4);
	for (let i = 1; i < tickvals.length; i++) {
		assert.ok(tickvals[i] - tickvals[i - 1] >= 1.5 * 0.08 - 1e-9);
	}
});

test('computeHingleXMax ignores extreme outlier spikes via 98th percentile', () => {
	const normal = Array.from({ length: 100 }, (_, i) => 0.1 + (i / 100) * 0.8);
	normal[99] = 50.0; // extreme single-sample spike
	const xMax = computeHingleXMax(normal, 1.0, 2.0, 0.08);
	assert.ok(xMax < 5.0, `Expected outlier-resistant xMax, got ${xMax}`);
	assert.ok(xMax > 0.9);
});
