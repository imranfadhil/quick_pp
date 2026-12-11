import test from 'node:test';
import assert from 'node:assert/strict';

import {
	bucklesHyperbolaCurve,
	computePermBucklesAnalysis,
	summarizeSelectedBucklesPoints
} from '../src/lib/utils/permBuckles.ts';

test('identifies tight irreducible Buckles hyperbola on effective PHIE*SWE', () => {
	const n = 20;
	const depths = Array.from({ length: n }, (_, i) => 2000 + i);
	const phie = Array.from({ length: n }, (_, i) => 0.10 + (i / (n - 1)) * 0.20);
	// Exact BVW_irr = 0.04 with tiny jitter
	const swe = phie.map((p, i) => Math.min(0.9, (0.04 + ((i % 3) - 1) * 0.001) / p));
	const phit = phie.map((p) => p + 0.05);
	const swt = phit.map((pt, i) => (0.05 + phie[i] * swe[i]) / pt);
	const vshale = Array.from({ length: n }, () => 0.15);

	const res = computePermBucklesAnalysis({ depths, phit, phie, swt, swe, vshale });
	assert.equal(res.basisUsed, 'effective');
	assert.equal(res.phiCurveLabel, 'PHIE');
	assert.equal(res.swCurveLabel, 'SWE');
	assert.equal(res.qcStatus, 'irreducible');
	assert.ok(res.medianBvw !== null && Math.abs(res.medianBvw - 0.04) < 0.003);
	assert.ok(res.p15Bvw !== null && Math.abs(res.p15Bvw - 0.039) < 0.003);
	assert.ok(res.iqrOverMedian !== null && res.iqrOverMedian < 0.1);
});

test('flags capillary transition zone when BVW increases strongly with depth', () => {
	const n = 25;
	const depths = Array.from({ length: n }, (_, i) => 2100 + i * 2);
	const phie = Array.from({ length: n }, () => 0.20);
	// Sw rises from 0.20 (BVW=0.04) at top to 0.85 (BVW=0.17) near OWC
	const swe = Array.from({ length: n }, (_, i) => 0.20 + (i / (n - 1)) * 0.65);
	const vshale = Array.from({ length: n }, () => 0.10);

	const res = computePermBucklesAnalysis({ depths, phie, swe, vshale });
	assert.equal(res.qcStatus, 'transition_or_multifacies');
	assert.ok(res.depthBvwCorr !== null && res.depthBvwCorr > 0.95);
	// Lower envelope P15 stays much closer to true BVW_irr=0.04 than median
	assert.ok(res.p15Bvw !== null && res.medianBvw !== null && res.p15Bvw < res.medianBvw - 0.03);
});

test('gracefully builds SWIRR locus even when Sw curves are absent', () => {
	const n = 12;
	const depths = Array.from({ length: n }, (_, i) => 1500 + i);
	const phit = Array.from({ length: n }, (_, i) => 0.10 + (i % 4) * 0.04);
	// Percent-unit SWIRR curve auto-normalized to v/v
	const swirr = phit.map((p) => (0.045 / p) * 100);

	const res = computePermBucklesAnalysis({ depths, phit, swirr });
	assert.equal(res.hasSwData, false);
	assert.equal(res.hasSwirrCurve, true);
	assert.equal(res.qcStatus, 'insufficient_data');
	assert.ok(res.swirrLocus.length >= 3);
	assert.ok(res.medianSwirrBvw !== null && Math.abs(res.medianSwirrBvw - 0.045) < 0.002);
});

test('summarizes lassoed points and generates valid hyperbola curves', () => {
	const depths = [2000, 2001, 2002, 2003, 2004];
	const phie = [0.20, 0.22, 0.18, 0.20, 0.20];
	const swe = [0.20, 0.18, 0.22, 0.60, 0.70]; // first 3 irreducible ~0.04, last 2 transition ~0.12-0.14
	const res = computePermBucklesAnalysis({ depths, phie, swe });
	const sel = summarizeSelectedBucklesPoints(res.points, [0, 1, 2]);
	assert.ok(sel !== null);
	assert.equal(sel.count, 3);
	assert.ok(Math.abs(sel.medianBvw - 0.0396) < 0.002);

	const curve = bucklesHyperbolaCurve(0.04, 0.40);
	assert.ok(curve.sw.length > 20);
	assert.ok(curve.phi.every((p) => p <= 0.4001));
});

test('flags water-bearing wells instead of extracting bogus BVW_irr from wet zones', () => {
	const n = 15;
	const depths = Array.from({ length: n }, (_, i) => 2200 + i);
	const phie = Array.from({ length: n }, (_, i) => 0.16 + (i % 5) * 0.02);
	// Wet sand: Sw fluctuates between 0.85 and 0.98 (no hydrocarbon pay <= 0.65)
	const swe = Array.from({ length: n }, (_, i) => 0.85 + (i % 4) * 0.04);
	const vshale = Array.from({ length: n }, () => 0.08);

	const res = computePermBucklesAnalysis({ depths, phie, swe, vshale });
	assert.equal(res.qcStatus, 'water_bearing');
	assert.equal(res.cleanPayCount, 0);
	assert.equal(res.cleanReservoirCount, n);
	assert.equal(res.p15Bvw, null);
});

test('uses TVDSS over MD for transition-zone correlation on deviated/horizontal wells', () => {
	const n = 20;
	// Horizontal lateral: MD increases 3000..3019, while TVDSS stays ~2100 with minor undulations
	const depths = Array.from({ length: n }, (_, i) => 3000 + i);
	const tvdss = Array.from({ length: n }, (_, i) => 2100 + (i % 4) * 0.2);
	const phie = Array.from({ length: n }, () => 0.20);
	// BVW varies slightly along MD (lateral facies drift) but NOT vertically with TVDSS
	const swe = Array.from({ length: n }, (_, i) => 0.19 + (i / (n - 1)) * 0.04);
	const vshale = Array.from({ length: n }, () => 0.10);

	const res = computePermBucklesAnalysis({ depths, tvdss, phie, swe, vshale });
	assert.equal(res.depthAxisUsed, 'TVDSS');
	assert.equal(res.qcStatus, 'irreducible');
	assert.ok(res.depthBvwCorr !== null && Math.abs(res.depthBvwCorr) < 0.35);
});
