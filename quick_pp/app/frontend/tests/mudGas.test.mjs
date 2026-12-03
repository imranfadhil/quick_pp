import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildMudGasPlotData,
	computeHaworthGasAnalysis,
	evaluateMudGasPeaks,
	extractCurveUnitsFromHeader,
	resolveMudGasCurves
} from '../src/lib/utils/mudGas.ts';

test('resolveMudGasCurves detects split C1-C5, lumped C4/C5, partial C1-C3, and rejects caliper C1/C2', () => {
	// 4-arm caliper C1/C2 in inches must NOT be treated as methane/ethane
	const caliperOnly = resolveMudGasCurves(
		{ DEPTH: [1000, 1001], C1: [8.5, 8.6], C2: [8.4, 8.5], C3: [10, 12] },
		{ C1: 'in', C2: 'in' }
	);
	assert.equal(caliperOnly.available, false);
	assert.equal(caliperOnly.completeness, 'none');

	// Lumped C4/C5 with TGAS
	const lumped = resolveMudGasCurves(
		{
			DEPTH: [1000, 1001],
			TGAS: [15000, 16000],
			C1: [10000, 11000],
			C2: [1000, 1200],
			C3: [400, 500],
			C4: [200, 250],
			C5: [100, 120]
		},
		{ C1: 'ppm', C2: 'ppm', C3: 'ppm', C4: 'ppm', C5: 'ppm', TGAS: 'ppm' }
	);
	assert.equal(lumped.available, true);
	assert.equal(lumped.completeness, 'full_c1_c5');
	assert.equal(lumped.c4Mode, 'lumped');
	assert.equal(lumped.c5Mode, 'lumped');
	assert.equal(lumped.hasTotalGas, true);
	assert.equal(lumped.warnings.length, 0);

	// C1-C3 partial mode emits warning about missing C4/C5 and TGAS
	const partial = resolveMudGasCurves({
		DEPTH: [1000, 1001],
		C1: [9500, 9600],
		C2: [300, 250],
		C3: [100, 100]
	});
	assert.equal(partial.available, true);
	assert.equal(partial.completeness, 'c1_c3');
	assert.ok(partial.warnings.some((w) => w.includes('Character Ratio')));
});

test('computeHaworthGasAnalysis classifies all Haworth (1985) zones and computes true GQR', () => {
	// Construct representative samples for classes 0..6:
	// 0: Below minTotalGas (total=50 < 500)
	// 1: Very Dry Gas (Wh = 0.2% < 0.5%)
	// 2: Lean Productive Gas (Wh = 3.0% in [0.5, 17.5], Bh = 99 <= 100 and >= Wh)
	// 3: High-GOR Oil (Wh = 15%, Bh = 7.5 < Wh, Ch = 0.8 >= 0.5)
	// 4: Condensate (Wh = 15%, Bh = 7.5 < Wh, Ch = 0.2 < 0.5)
	// 5: Productive Oil (Wh = 25% in (17.5, 40], Bh = 4.0 < Wh)
	// 6: Residual / Heavy Oil (Wh = 50% > 40%)
	const curves = {
		DEPTH: [2000, 2001, 2002, 2003, 2004, 2005, 2006],
		C1: [40, 9980, 9700, 8500, 8500, 7500, 5000],
		C2: [5, 15, 200, 324, 324, 500, 1000],
		C3: [3, 5, 60, 653, 980, 800, 1500],
		IC4: [1, 0, 20, 200, 80, 400, 800],
		NC4: [1, 0, 10, 200, 80, 400, 900],
		IC5: [0, 0, 5, 60, 20, 200, 400],
		NC5: [0, 0, 5, 63, 16, 200, 400],
		// Exact methane-equivalent sum for sample 5: 7500 + 2*500 + 3*800 + 4*800 + 5*400 = 16100
		TGAS: [60, 10025, 10445, 13432, 12888, 16100, 22300]
	};

	const res = computeHaworthGasAnalysis(curves, [0, 1, 2, 3, 4, 5, 6], {
		minTotalGas: 500
	});

	assert.deepEqual(res.hcTypeFlag, [0, 1, 2, 3, 4, 5, 6]);
	assert.equal(res.gqFlag[5], 1);
	assert.ok(Math.abs((res.gqr[5] ?? 0) - 1.0) < 1e-6);
	assert.equal(res.gqrPassPct, 100);

	// Build Plotly multi-track figure cleanly
	const fig = buildMudGasPlotData(res, 'm', (d) => d, { yaxis: {} });
	assert.ok(fig.traces.length >= 8);
	assert.equal(fig.layout.xaxis2.type, 'log');
});

test('extractCurveUnitsFromHeader reads stored units from curve_lineage', () => {
	const units = extractCurveUnitsFromHeader({
		curve_lineage: [
			{ stored_curve: 'C1', stored_unit: 'in' },
			{ stored_curve: 'GR', source_unit: 'GAPI' }
		]
	});
	assert.equal(units.C1, 'in');
	assert.equal(units.GR, 'GAPI');
});

test('evaluateMudGasPeaks & buildMudGasPlotData work standalone on legacy PDF peaks without continuous curves', () => {
	const peaks = [
		{
			name: 'PDF Gas Show',
			depth: 2000,
			depth_bottom: 2010,
			tgas: 10445,
			c1: 9700,
			c2: 200,
			c3: 60,
			c4: 30,
			c5: 10
		},
		{
			name: 'PDF Oil Peak',
			depth: 2050,
			tgas: 16100,
			c1: 7500,
			c2: 500,
			c3: 800,
			ic4: 400,
			nc4: 400,
			ic5: 200,
			nc5: 200
		}
	];
	const evaluated = evaluateMudGasPeaks(peaks, 500);
	assert.equal(evaluated.length, 2);
	assert.equal(evaluated[0].hcTypeFlag, 2); // Productive Gas
	assert.equal(evaluated[0].midDepth, 2005);
	assert.equal(evaluated[1].hcTypeFlag, 5); // Productive Oil
	assert.equal(evaluated[1].gqFlag, 1);

	// Build standalone Haworth plot when well has NO continuous C1-C5 curves
	const emptyAnalysis = computeHaworthGasAnalysis({ DEPTH: [2000, 2050] }, [0, 1]);
	assert.equal(emptyAnalysis.detection.available, false);
	const fig = buildMudGasPlotData(emptyAnalysis, 'm', (d) => d, { yaxis: {} }, peaks, 500);
	assert.ok(fig.traces.length >= 6);
	assert.ok(fig.traces.some((t) => String(t.name).includes('Ancillary Peaks')));
});
