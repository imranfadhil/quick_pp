import assert from 'node:assert/strict';
import test from 'node:test';
import { comparisonMetrics, sampleCurveAtDepth } from '../src/lib/utils/porosityComparison.ts';

test('matches core at log depths and excludes badhole and missing method values', () => {
	const metrics = comparisonMetrics(
		[1000, 1001, 1002, 1003], [0.2, 0.3, null, 0.4],
		[{ depth: 1000, porosity: 0.1 }, { depth: 1001, porosity: 0.4 },
			{ depth: 1002, porosity: 0.2 }, { depth: 1003, porosity: 0.2 }],
		new Set([1003])
	);
	assert.equal(metrics.count, 2);
	assert.ok(Math.abs(metrics.rmse - 0.1) < 1e-12);
	assert.ok(Math.abs(metrics.bias) < 1e-12);
});

test('returns null metrics when no core samples match', () => {
	assert.deepEqual(comparisonMetrics([1], [0.2], [{ depth: 2, porosity: 0.1 }]),
		{ count: 0, rmse: null, bias: null });
});

test('interpolates log curve at exact depth-shifted core plug depths within 0.5m tolerance', () => {
	const depths = [1000.0, 1000.5, 1001.0, 1001.5];
	const values = [0.20, 0.24, 0.28, 0.30];
	const core = [
		// Exact midpoint between 1000.0 (0.20) and 1000.5 (0.24) -> interpolated 0.22
		{ depth: 1000.25, logDepth: 1000.0, porosity: 0.22 },
		// Near 1001.0 (0.28) and 1001.5 (0.30) at 1001.25 -> interpolated 0.29, diff = +0.01
		{ depth: 1001.25, logDepth: 1001.0, porosity: 0.28 },
		// Outside 0.5m tolerance -> ignored
		{ depth: 1005.0, logDepth: 1001.5, porosity: 0.25 }
	];
	const metrics = comparisonMetrics(depths, values, core);
	assert.equal(metrics.count, 2);
	assert.ok(Math.abs(metrics.bias - 0.005) < 1e-12);
	assert.ok(Math.abs(metrics.rmse - Math.sqrt(0.0001 / 2)) < 1e-12);
});

test('excludes core plug when its matched logDepth is flagged as coal/badhole', () => {
	const depths = [1000.0, 1000.5, 1001.0];
	const values = [0.20, 0.25, 0.30];
	const core = [
		{ depth: 1000.1, logDepth: 1000.0, porosity: 0.20 },
		{ depth: 1000.9, logDepth: 1001.0, porosity: 0.25 }
	];
	const metrics = comparisonMetrics(depths, values, core, new Set([1000.0]));
	assert.equal(metrics.count, 1);
	assert.ok(Math.abs(metrics.bias - (0.29 - 0.25)) < 1e-12);
});

test('sampleCurveAtDepth interpolates RHOM at depth-shifted CGD plug depths and returns null across exclusions/gaps', () => {
	const depths = [2000.0, 2000.5, 2001.0, 2001.5];
	const rhom = [2.65, 2.69, null, 2.71];
	const coalExcluded = new Set([2001.5]);

	// Midpoint between 2000.0 (2.65) and 2000.5 (2.69) -> 2.67 g/cc
	const mid = sampleCurveAtDepth(depths, rhom, 2000.25, coalExcluded, 0.5);
	assert.ok(mid !== null && Math.abs(mid - 2.67) < 1e-12);

	// Excluded coal depth -> null
	assert.equal(sampleCurveAtDepth(depths, rhom, 2001.5, coalExcluded, 0.5), null);

	// Outside 0.5 m tolerance -> null
	assert.equal(sampleCurveAtDepth(depths, rhom, 2005.0, coalExcluded, 0.5), null);
});
