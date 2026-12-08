import assert from 'node:assert/strict';
import test from 'node:test';
import {
	analyzeTiePointSegments,
	computeLagCorrelogram,
	detectCoreRuns,
	evaluateCoreDepthShift,
	invertCoreDepthShift,
	normalizeTiePoints,
	summarizeCoreShift
} from '../src/lib/utils/coreDepthShift.ts';

test('evaluateCoreDepthShift and invertCoreDepthShift are exact inverses for affine and piecewise tie-points', () => {
	const affineParams = {
		mode: 'affine',
		delta: 6.5,
		stretch: 1.03,
		pivot: 3700,
		tiePoints: []
	};
	for (const rawD of [3690, 3700, 3725.4, 3780]) {
		const shifted = evaluateCoreDepthShift(rawD, affineParams);
		const recovered = invertCoreDepthShift(shifted, affineParams);
		assert.ok(Math.abs(recovered - rawD) < 1e-9, `Expected ${recovered} ≈ ${rawD}`);
	}

	const tieParams = {
		mode: 'tie-points',
		delta: 0,
		stretch: 1.0,
		pivot: 3700,
		tiePoints: [
			{ coreDepth: 3719.0, logDepth: 3725.6 },
			{ coreDepth: 3771.0, logDepth: 3779.5 },
			{ coreDepth: 3810.0, logDepth: 3817.0 }
		]
	};
	for (const rawD of [3705, 3719.0, 3745.25, 3771.0, 3790.5, 3810.0, 3830.0]) {
		const shifted = evaluateCoreDepthShift(rawD, tieParams);
		const recovered = invertCoreDepthShift(shifted, tieParams);
		assert.ok(Math.abs(recovered - rawD) < 1e-9, `Expected ${recovered} ≈ ${rawD}`);
	}
});

test('normalizeTiePoints sorts by coreDepth and filters non-finite entries', () => {
	const out = normalizeTiePoints([
		{ coreDepth: 3800, logDepth: 3808 },
		{ coreDepth: Number.NaN, logDepth: 3750 },
		{ coreDepth: 3720, logDepth: 3726 }
	]);
	assert.equal(out.length, 2);
	assert.equal(out[0].coreDepth, 3720);
	assert.equal(out[1].coreDepth, 3800);
});

test('analyzeTiePointSegments flags mild stretch, extreme stretch, and depth inversions', () => {
	const okSegs = analyzeTiePointSegments([
		{ coreDepth: 1000, logDepth: 1005 },
		{ coreDepth: 1100, logDepth: 1107 } // +2% stretch
	]);
	assert.equal(okSegs[0].severity, 'ok');
	assert.ok(Math.abs((okSegs[0].stretchPct ?? 0) - 2.0) < 1e-6);

	const warnSegs = analyzeTiePointSegments([
		{ coreDepth: 1000, logDepth: 1005 },
		{ coreDepth: 1100, logDepth: 1113 } // +8% stretch
	]);
	assert.equal(warnSegs[0].severity, 'warn');
	assert.match(warnSegs[0].warning ?? '', /Elevated stretch/);

	const badStretch = analyzeTiePointSegments([
		{ coreDepth: 1000, logDepth: 1005 },
		{ coreDepth: 1100, logDepth: 1125 } // +20% stretch
	]);
	assert.equal(badStretch[0].severity, 'bad');
	assert.match(badStretch[0].warning ?? '', /Extreme stretch/);

	const inverted = analyzeTiePointSegments([
		{ coreDepth: 1000, logDepth: 1010 },
		{ coreDepth: 1005, logDepth: 1008 }
	]);
	assert.equal(inverted[0].inverted, true);
	assert.equal(inverted[0].severity, 'bad');
	assert.match(inverted[0].warning ?? '', /Depth inversion/);
});

test('detectCoreRuns splits by gap threshold and prefers explicit core_number metadata', () => {
	const gapRuns = detectCoreRuns(
		[
			{ raw_depth: 3000.0 },
			{ raw_depth: 3000.5 },
			{ raw_depth: 3001.2 },
			{ raw_depth: 3010.0 },
			{ raw_depth: 3011.0 }
		],
		3.0
	);
	assert.equal(gapRuns.length, 2);
	assert.equal(gapRuns[0].topRawDepth, 3000.0);
	assert.equal(gapRuns[0].bottomRawDepth, 3001.2);
	assert.equal(gapRuns[0].plugCount, 3);
	assert.equal(gapRuns[1].topRawDepth, 3010.0);
	assert.equal(gapRuns[1].bottomRawDepth, 3011.0);

	const metaRuns = detectCoreRuns([
		{ raw_depth: 3000.0, extra: { core_number: 1 } },
		{ raw_depth: 3001.0, extra: { core_number: 1 } },
		{ raw_depth: 3001.5, extra: { core_number: 2 } },
		{ raw_depth: 3002.5, extra: { core_number: 2 } }
	]);
	assert.equal(metaRuns.length, 2);
	assert.equal(metaRuns[0].label, 'Core 1');
	assert.equal(metaRuns[1].label, 'Core 2');
});

test('summarizeCoreShift respects depth unit and tie-point mode', () => {
	const ftTies = summarizeCoreShift({
		mode: 'tie-points',
		deltaM: 6.61,
		stretchFactor: 1.0,
		tiePoints: [
			{ coreDepth: 3719.02, logDepth: 3725.63 }, // +6.61m ≈ +21.69ft
			{ coreDepth: 3771.14, logDepth: 3779.68 } // +8.54m ≈ +28.02ft
		],
		unit: 'ft'
	});
	assert.match(ftTies.shortBadge, /^2 TIES • \+21\.69ft\.\.\+28\.02ft$/);
	assert.match(ftTies.savedBadge, /2 ties/);
	assert.match(ftTies.savedBadge, /ft\)$/);

	const mAffine = summarizeCoreShift({
		mode: 'affine',
		deltaM: -1.25,
		stretchFactor: 1.025,
		tiePoints: [],
		unit: 'm'
	});
	assert.equal(mAffine.shortBadge, 'SHIFT -1.25m • 1.025×');
});

test('computeLagCorrelogram identifies the true shift minimum accurately', () => {
	// Synthetic log porosity wave peaking around depth = 1010m
	const dept = Array.from({ length: 201 }, (_, i) => 1000 + i * 0.1);
	const poroArr = dept.map((d) => 0.18 + 0.08 * Math.exp(-Math.pow((d - 1010) / 1.5, 2)));
	// Core plugs sampled with true shift = +2.4m (i.e. raw_depth = log_depth - 2.4)
	const trueShift = 2.4;
	const plugs = [1006, 1008, 1009, 1010, 1011, 1012, 1014].map((logD) => ({
		raw_depth: logD - trueShift,
		porosity: 0.18 + 0.08 * Math.exp(-Math.pow((logD - 1010) / 1.5, 2)),
		permeability: null
	}));

	const profile = computeLagCorrelogram({
		plugs,
		dept,
		poroArr,
		permArr: [],
		target: 'poro',
		maxShiftM: 5.0,
		stepM: 0.2
	});
	assert.ok(profile.length > 20);
	const best = profile.reduce((a, b) => (b.score < a.score ? b : a));
	assert.ok(Math.abs(best.lagM - trueShift) <= 0.21, `Expected lag near ${trueShift}, got ${best.lagM}`);
	assert.ok((best.rmsePoro ?? 1) < 0.005);
});
