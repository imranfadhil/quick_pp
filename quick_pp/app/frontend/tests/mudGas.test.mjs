import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildMudGasPlotData,
	computeHaworthGasAnalysis,
	evaluateMudGasPeaks,
	extractCurveUnitsFromHeader,
	resolveMudGasCurves
} from '../src/lib/utils/mudGas.ts';
import {
	buildMudGasTrackPlotItems,
	lookupMudGasAtCursorDepth,
	normalizeGasAmplitudeX
} from '../src/lib/utils/mudGasLogTrack.ts';
import { getTrackLayout } from '../src/lib/utils/trackLayout.ts';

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

test('getTrackLayout maintains exact 0..100% bounds across 8, 9 (FPT/MudGas), and 10 track modes', () => {
	for (const [showFpt, showMudGas] of [
		[false, false],
		[true, false],
		[false, true],
		[true, true]
	]) {
		const layout = getTrackLayout(showFpt, showMudGas);
		assert.equal(layout.fpt !== null, showFpt);
		assert.equal(layout.mudGas !== null, showMudGas);
		const entries = [
			layout.gr,
			layout.res,
			layout.porLogs,
			layout.litho,
			layout.porosity,
			layout.perm,
			...(layout.fpt ? [layout.fpt] : []),
			layout.drt,
			layout.sat,
			...(layout.mudGas ? [layout.mudGas] : [])
		];
		assert.equal(entries[0].left, 0);
		assert.equal(entries[0].domain[0], 0);
		const last = entries[entries.length - 1];
		assert.ok(Math.abs(last.left + last.width - 100) < 1e-6);
		assert.ok(Math.abs(last.domain[1] - 1) < 1e-6);
		for (let i = 1; i < entries.length; i++) {
			assert.ok(entries[i].left > entries[i - 1].left + entries[i - 1].width);
		}
	}
});

test('buildMudGasTrackPlotItems builds FLAG bands, GQR dimming, TVDSS peaks, Wh/Bh mode, and cursor lookup', () => {
	const curves = {
		DEPTH: [2000, 2001, 2002, 2003],
		C1: [9700, 9700, 7500, 7500],
		C2: [200, 200, 500, 500],
		C3: [60, 60, 800, 800],
		C4: [30, 30, 800, 800],
		C5: [10, 10, 400, 400],
		// First 2 rows pass GQR (~1.0); row 2 passes GQR (16100); row 3 fails GQR (35000 -> 2.17)
		TGAS: [10445, 10445, 16100, 35000]
	};
	const analysis = computeHaworthGasAnalysis(curves, [0, 1, 2, 3]);
	const peaks = [
		{
			name: 'PDF Show 1',
			depth: 2010,
			depth_bottom: 2015,
			tgas: 16100,
			c1: 7500,
			c2: 500,
			c3: 800,
			c4: 800,
			c5: 400,
			remarks: 'Fluorescence'
		}
	];

	// FLAG mode with TVDSS shift (-25m KB)
	const flagBuild = buildMudGasTrackPlotItems({
		analysis,
		ancillaryPeaks: peaks,
		mode: 'flag',
		depthIndex: 'TVDSS',
		mdToTvdss: (md) => md - 25,
		formatDepth: (d) => `${d.toFixed(1)}m`
	});
	assert.equal(flagBuild.hasContinuous, true);
	assert.equal(flagBuild.hasPeaks, true);
	// Run-length shapes: 1 gas run + 1 valid-GQR oil run + 1 bad-GQR oil run + 1 PDF interval rect = 4 shapes
	assert.equal(flagBuild.shapes.length, 4);
	// Verify TVDSS shift applied to PDF interval rect (2010..2015 MD -> 1985..1990 TVDSS)
	const peakRect = flagBuild.shapes[flagBuild.shapes.length - 1];
	assert.equal(peakRect.y0, 1985);
	assert.equal(peakRect.y1, 1990);
	// Amplitude hairline + peak marker traces
	assert.ok(flagBuild.traces.some((t) => t.name === 'MUD_GAS_AMP'));
	assert.ok(flagBuild.traces.some((t) => t.name === 'MUD_GAS_PEAKS'));

	// RATIOS mode (log Wh/Bh)
	const ratioBuild = buildMudGasTrackPlotItems({
		analysis,
		ancillaryPeaks: peaks,
		mode: 'ratios',
		depthIndex: 'MD',
		mdToTvdss: (md) => md,
		formatDepth: (d) => `${d.toFixed(1)}m`
	});
	assert.equal(ratioBuild.axisConfig.type, 'log');
	assert.ok(ratioBuild.traces.some((t) => t.name === 'GAS_WH'));
	assert.ok(ratioBuild.traces.some((t) => t.name === 'GAS_BH'));
	assert.equal(ratioBuild.shapes.length, 4); // 0.5, 17.5, 40, 100 guides

	// Cursor lookup: continuous gas row & PDF interval hit
	const hitLog = lookupMudGasAtCursorDepth(2000.2, analysis, peaks);
	assert.ok(hitLog);
	assert.equal(hitLog.source, 'log');
	assert.equal(hitLog.hcTypeFlag, 2);

	const hitPeak = lookupMudGasAtCursorDepth(2012.0, analysis, peaks);
	assert.ok(hitPeak);
	assert.equal(hitPeak.source, 'peak');
	assert.equal(hitPeak.peakName, 'PDF Show 1');
	assert.equal(hitPeak.hcTypeFlag, 5);

	// Amplitude normalization sanity
	assert.ok(Math.abs((normalizeGasAmplitudeX(10) ?? 0) - 0.05) < 1e-6);
	assert.ok(Math.abs((normalizeGasAmplitudeX(100000) ?? 0) - 0.95) < 1e-6);
});
