import { test } from 'node:test';
import assert from 'node:assert/strict';
import { scaleLithologyForPlot, stackFluidPoreVolumes } from '../src/lib/utils/lithologyPlot.ts';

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
