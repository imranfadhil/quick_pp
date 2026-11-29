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

test('fluid pore stack fills the pore space above the mineral matrix', () => {
	const phit = [0.2, 0.3, null];
	const oil = [0.1, 0.15, 0.2];
	const gas = [0.0, 0.05, 0.1];
	const water = [0.1, 0.1, 0.1];
	const stack = stackFluidPoreVolumes([oil, gas, water], phit);

	// Matrix top = 1 - PHIT, so the stack always starts at the mineral boundary.
	assert.ok(Math.abs(stack.base[0] - 0.8) < 1e-12);
	assert.ok(Math.abs(stack.base[1] - 0.7) < 1e-12);
	assert.equal(stack.base[2], null);

	// Fluids are normalised to the pore volume, so the last top lands on 1.0.
	assert.ok(Math.abs(stack.tops[2][0] - 1.0) < 1e-12);
	assert.ok(Math.abs(stack.tops[2][1] - 1.0) < 1e-12);
	assert.ok(Math.abs(stack.totals[0] - 0.2) < 1e-12);
	assert.ok(Math.abs(stack.totals[1] - 0.3) < 1e-12);
	assert.equal(stack.totals[2], null);
});

test('fluid pore stack leaves the matrix untouched when no fluid volume is present', () => {
	const stack = stackFluidPoreVolumes([[0, null], [0, null]], [0.25, 0.1]);
	assert.ok(Math.abs(stack.base[0] - 0.75) < 1e-12);
	assert.ok(Math.abs(stack.tops[0][0] - 0.75) < 1e-12);
	assert.ok(Math.abs(stack.tops[1][0] - 0.75) < 1e-12);
	assert.equal(stack.totals[0], 0);
	assert.ok(Math.abs(stack.base[1] - 0.9) < 1e-12);
	assert.equal(stack.totals[1], 0);
});
