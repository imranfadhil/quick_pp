import assert from 'node:assert/strict';
import test from 'node:test';

import {
	collectCoveredCoreIndices,
	extractDiscreteRcaFromCurves,
	extractLasCoreBaseline,
	findNearestLogIndex,
	mergeExtractedLasRcaSamples,
	overlayCoreSamplesOntoCurves
} from '../src/lib/utils/corePlugMerge.ts';
import { computeRhobReconQcSummary } from '../src/lib/utils/rhobReconQc.ts';
import { computeHcCorrQcSummary } from '../src/lib/utils/hcCorrQc.ts';

function makeDepths(start = 3230, n = 60, step = 0.1524) {
	return Array.from({ length: n }, (_, i) => Number((start + i * step).toFixed(4)));
}

test('overlayCoreSamplesOntoCurves preserves all LAS CPORE/CPERM plugs when partial SCAL subset exists', () => {
	const depths = makeDepths(3230, 60);
	const lasCpore = new Array(60).fill(Number.NaN);
	const lasCperm = new Array(60).fill(Number.NaN);
	for (let i = 4; i < 56; i += 4) {
		lasCpore[i] = 0.18 + (i % 5) * 0.01;
		lasCperm[i] = 10 + i * 2;
	}
	// 13 LAS plugs; SCAL only has 3 plugs
	const scalCoreSamples = [
		{ sample_name: 'SCAL-1', depth: depths[4], porosity: 0.21, permeability: 55 },
		{ sample_name: 'SCAL-2', depth: depths[12], porosity: 0.19 }, // porosity only: must NOT wipe LAS CPERM!
		{ sample_name: 'SCAL-3', depth: depths[20], porosity: 0.23, permeability: 120 }
	];

	const baseline = extractLasCoreBaseline(
		depths,
		lasCpore,
		lasCperm,
		undefined,
		scalCoreSamples
	);
	const res = overlayCoreSamplesOntoCurves(depths, baseline, scalCoreSamples);

	const finiteCpore = res.cpore.filter((v) => Number.isFinite(v));
	const finiteCperm = res.cperm.filter((v) => Number.isFinite(v));
	assert.equal(finiteCpore.length, 13);
	assert.equal(finiteCperm.length, 13);
	// SCAL-2 had porosity only, so LAS CPERM at index 12 is strictly preserved
	assert.equal(res.cperm[12], lasCperm[12]);
	assert.equal(res.cpore[12], 0.19);
	// Uncovered LAS plug at index 48 keeps exact LAS values
	assert.equal(res.cpore[48], lasCpore[48]);
	assert.equal(res.cperm[48], lasCperm[48]);
});

test('pure-RCA well baseline is empty so deleting RCA plugs removes them without resurrection', () => {
	const depths = makeDepths(2500, 40);
	const rcaSamples = [
		{ sample_name: 'R-1', depth: depths[5], porosity: 0.18, permeability: 20 },
		{ sample_name: 'R-2', depth: depths[15], porosity: 0.21, permeability: 80 },
		{ sample_name: 'R-3', depth: depths[25], porosity: 0.15, permeability: 8 }
	];
	// Backend curves only mirrored those 3 RCA samples
	const initial = overlayCoreSamplesOntoCurves(depths, {}, rcaSamples);
	const baseline = extractLasCoreBaseline(
		depths,
		initial.cpore,
		initial.cperm,
		undefined,
		rcaSamples
	);
	assert.equal(baseline.cpore, null);
	assert.equal(baseline.cperm, null);

	// User deletes R-2
	const afterDelete = overlayCoreSamplesOntoCurves(depths, baseline, [
		rcaSamples[0],
		rcaSamples[2]
	]);
	assert.equal(afterDelete.cpore.filter((v) => Number.isFinite(v)).length, 2);
	assert.ok(Number.isNaN(afterDelete.cpore[15]));
	assert.ok(Number.isNaN(afterDelete.cperm[15]));
});

test('collectCoveredCoreIndices does not suppress closely spaced adjacent LAS plugs', () => {
	const depths = makeDepths(3230, 30, 0.1524);
	// Core plugs 1 ft (2 samples = 0.3048 m) apart
	const samples = [{ sample_name: 'SCAL-1', depth: depths[10], porosity: 0.2, permeability: 50 }];
	const covered = collectCoveredCoreIndices(depths, samples, 0.5);
	assert.ok(covered.poroIndices.has(10));
	assert.ok(!covered.poroIndices.has(8));
	assert.ok(!covered.poroIndices.has(12));
	assert.equal(findNearestLogIndex(depths, depths[10] + 0.02, 0.5).idx, 10);
});

test('rhobReconQc and hcCorrQc union partial coreSamples with uncovered CPORE curve plugs', () => {
	const depths = makeDepths(3000, 30, 0.1524);
	const indices = depths.map((_, i) => i);
	const cpore = new Array(30).fill(Number.NaN);
	for (const i of [4, 8, 12, 16, 20, 24]) {
		cpore[i] = 0.21;
	}
	const rhob = new Array(30).fill(2.30);
	const nphi = new Array(30).fill(0.22);
	const gr = new Array(30).fill(45);
	const badhole = new Array(30).fill(0);
	badhole[12] = 1;
	const rhobSyn = new Array(30).fill(2.31);
	const rhobDenCorr = [...rhob];
	const denCorrFlag = [...badhole];

	// Only 1 SCAL plug in coreSamples while 6 plugs exist in curves.CPORE
	const partialCoreSamples = [{ depth: depths[4], porosity: 0.21, sample: 'SCAL-1' }];

	const rhobSummary = computeRhobReconQcSummary(
		{
			RHOB: rhob,
			RHOB_SYN: rhobSyn,
			RHOB_DEN_CORR: rhobDenCorr,
			DEN_CORR_FLAG: denCorrFlag,
			BADHOLE: badhole,
			NPHI: nphi,
			GR: gr,
			CPORE: cpore
		},
		depths,
		indices,
		{ rho_matrix: 2.65, rho_fluid: 1.0 },
		partialCoreSamples
	);
	// All 6 core plugs (1 from coreSamples + 5 uncovered from curves.CPORE) are evaluated without duplication
	assert.equal(rhobSummary.coreCount, 6);

	const hcSummary = computeHcCorrQcSummary(
		{
			RHOB: new Array(30).fill(2.22),
			NPHI: new Array(30).fill(0.16),
			RHOB_HC: new Array(30).fill(2.30),
			NPHI_HC: new Array(30).fill(0.22),
			PHIT: new Array(30).fill(0.21),
			PHIE: new Array(30).fill(0.21),
			HC_FLAG: new Array(30).fill(1),
			CPORE: cpore
		},
		depths,
		indices,
		{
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
		},
		partialCoreSamples
	);
	// All 6 core points (1 from coreSamples + 5 uncovered from CPORE) are included without duplication
	assert.equal(hcSummary.coreCount, 6);
});

test('extractDiscreteRcaFromCurves and mergeExtractedLasRcaSamples enforce discreteness and preserve SCAL rows', () => {
	const depths = makeDepths(3230, 80, 0.1524);
	const gr = new Array(80).fill(50);
	const cpore = new Array(80).fill(Number.NaN);
	const ckhl = new Array(80).fill(Number.NaN);
	const cgd = new Array(80).fill(Number.NaN);
	const depthOrig = new Array(80).fill(Number.NaN);
	for (const i of [6, 14, 22, 30, 38, 46]) {
		cpore[i] = 0.2;
		ckhl[i] = 50 + i;
		cgd[i] = 2.65;
		depthOrig[i] = Number(((depths[i] - 3.81) / 0.3048).toFixed(2));
	}

	const existingScal = [
		{ sample_name: 'SCAL-1', depth: depths[6], porosity: 0.21, permeability: 75, grain_density: null }
	];
	const summary = extractDiscreteRcaFromCurves(
		{ DEPTH: depths, GR: gr, CPORE: cpore, CKHL: ckhl, CGD: cgd, DEPTH_ORIG: depthOrig },
		existingScal
	);
	assert.equal(summary.totalLasPlugs, 6);
	assert.equal(summary.uncoveredCount, 5);
	assert.equal(summary.enrichableCount, 1);
	assert.ok(Math.abs(summary.samples[0].shift_m - 3.81) < 0.02);

	const { merged, added, enriched } = mergeExtractedLasRcaSamples(existingScal, summary.samples);
	assert.equal(added, 5);
	assert.equal(enriched, 1);
	assert.equal(merged.length, 6);
	// SCAL-1 keeps its original name/porosity/permeability and gains missing grain_density
	const scalRow = merged.find((r) => r.sample_name === 'SCAL-1');
	assert.ok(scalRow);
	assert.equal(scalRow.porosity, 0.21);
	assert.equal(scalRow.permeability, 75);
	assert.equal(scalRow.grain_density, 2.65);

	// Re-running merge is strictly idempotent
	const second = mergeExtractedLasRcaSamples(merged, summary.samples);
	assert.equal(second.added, 0);
	assert.equal(second.enriched, 0);

	// Continuous interpolated CPORE log on all 80 rows must be rejected by discreteness guard
	const contSummary = extractDiscreteRcaFromCurves(
		{ DEPTH: depths, GR: gr, CPORE: depths.map(() => 0.18) },
		[]
	);
	assert.equal(contSummary.totalLasPlugs, 0);
});
