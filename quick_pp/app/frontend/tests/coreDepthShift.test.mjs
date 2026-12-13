import assert from 'node:assert/strict';
import test from 'node:test';
import {
	analyzeTiePointSegments,
	clampTieLogDepthForMonotonicDrag,
	computeLagCorrelogram,
	detectCoreRuns,
	evaluateCoreDepthShift,
	invertCoreDepthShift,
	normalizeTiePoints,
	previewTiePointInsertion,
	selectCorePlugSnapCandidate,
	summarizeCoreShift,
	upsertCoreTiePoint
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

test('selectCorePlugSnapCandidate defaults strictly to shifted plugs and never lets a closer ghost hijack a pick', () => {
	// Reproduce +3.33m (~+11ft) shift across dense plugs:
	// - Plug A (raw 3386.20m) is currently shifted to 3389.55m (0.6px away from cursor at 3389.53m)
	// - Plug B (raw 3389.53m, shifted to 3392.88m) has its UNSHIFTED ghost sitting right under the cursor (0.0px away)
	const plugs = [
		{
			rawDepth: 3386.2,
			displayedDepth: 3389.55,
			label: 'B20042',
			xPoroPct: 45,
			xPermPct: 62,
			hasVisibleMarker: true
		},
		{
			rawDepth: 3389.53,
			displayedDepth: 3392.88,
			label: 'B20053',
			xPoroPct: 48,
			xPermPct: 65,
			hasVisibleMarker: true
		},
		{
			// Invisible plug (no porosity/perm) sitting directly on cursor must be ignored
			rawDepth: 3386.18,
			displayedDepth: 3389.53,
			label: 'B20086',
			xPoroPct: null,
			xPermPct: null,
			hasVisibleMarker: false
		}
	];

	const plotTop = 100;
	const plotHeight = 600;
	const viewMin = 3350;
	const viewMax = 3430;
	const cursorY = plotTop + ((3389.53 - viewMin) / (viewMax - viewMin)) * plotHeight;

	// Default mode (allowGhostSnap = false): MUST pick shifted Plug A (B20042), never Ghost B20053 or invisible B20086
	const shiftedPick = selectCorePlugSnapCandidate({
		plugs,
		cursorY,
		plotTop,
		plotHeight,
		viewMin,
		viewMax,
		allowGhostSnap: false
	});
	assert.ok(shiftedPick);
	assert.equal(shiftedPick.label, 'B20042');
	assert.equal(shiftedPick.source, 'shifted');
	assert.equal(shiftedPick.rawDepth, 3386.2);
	assert.equal(shiftedPick.displayedDepth, 3389.55);

	// Explicit Alt+Ghost mode (allowGhostSnap = true): picks raw Ghost B20053
	const ghostPick = selectCorePlugSnapCandidate({
		plugs,
		cursorY,
		plotTop,
		plotHeight,
		viewMin,
		viewMax,
		allowGhostSnap: true
	});
	assert.ok(ghostPick);
	assert.equal(ghostPick.label, 'B20053');
	assert.equal(ghostPick.source, 'ghost');
	assert.equal(ghostPick.rawDepth, 3389.53);
	assert.equal(ghostPick.displayedDepth, 3389.53);
});

test('selectCorePlugSnapCandidate uses 2D track-aware proximity to disambiguate nearby plugs', () => {
	const plugs = [
		{
			rawDepth: 3380.0,
			displayedDepth: 3390.0,
			label: 'LeftDot',
			xPoroPct: 40,
			xPermPct: null,
			hasVisibleMarker: true
		},
		{
			rawDepth: 3380.1,
			displayedDepth: 3390.1,
			label: 'RightDot',
			xPoroPct: 52,
			xPermPct: null,
			hasVisibleMarker: true
		},
		{
			rawDepth: 3380.05,
			displayedDepth: 3390.05,
			label: 'PermOnly',
			xPoroPct: null,
			xPermPct: 68,
			hasVisibleMarker: true
		}
	];
	const plotTop = 0;
	const plotHeight = 500;
	const plotLeft = 100;
	const plotWidth = 1000;
	const viewMin = 3350;
	const viewMax = 3450;
	const cursorY = ((3390.05 - viewMin) / (viewMax - viewMin)) * plotHeight;

	// Hovering over Track 5 near x = 52% should pick RightDot over PermOnly (wrong track) and LeftDot (farther in X)
	const picked = selectCorePlugSnapCandidate({
		plugs,
		cursorY,
		cursorX: plotLeft + 0.52 * plotWidth,
		plotTop,
		plotHeight,
		plotLeft,
		plotWidth,
		viewMin,
		viewMax,
		preferTrack: 'porosity'
	});
	assert.ok(picked);
	assert.equal(picked.label, 'RightDot');
	assert.equal(picked.dotXPct, 52);
	assert.equal(picked.track, 'porosity');
});

test('upsertCoreTiePoint updates near-duplicate coreDepth anchors instead of creating DUP rows', () => {
	const initial = [
		{ coreDepth: 3350.5, logDepth: 3353.5 },
		{ coreDepth: 3416.6, logDepth: 3420.3 }
	];
	const inserted = upsertCoreTiePoint(initial, 3386.2, 3388.4);
	assert.equal(inserted.replaced, false);
	assert.equal(inserted.tiePoints.length, 3);
	assert.equal(inserted.index, 1);

	// Re-picking the same plug (within 0.05m) updates it in place rather than duplicating
	const updated = upsertCoreTiePoint(inserted.tiePoints, 3386.22, 3389.0);
	assert.equal(updated.replaced, true);
	assert.equal(updated.tiePoints.length, 3);
	assert.equal(updated.index, 1);
	assert.equal(updated.tiePoints[1].logDepth, 3389.0);
});

test('previewTiePointInsertion flags stretch warnings and depth inversions before commit', () => {
	const ties = [
		{ coreDepth: 3350.51, logDepth: 3353.47 }, // ~10992.5ft -> 11002.21ft (+9.71ft)
		{ coreDepth: 3416.66, logDepth: 3420.3 } // ~11209.5ft -> 11221.47ft (+11.97ft)
	];

	// Clean shifted pick (raw 3386.2m -> log 3388.35m)
	const clean = previewTiePointInsertion(ties, { coreDepth: 3386.2, logDepth: 3388.35 });
	assert.equal(clean.worstSeverity, 'ok');
	assert.match(clean.summary ?? '', /Stretch/);

	// Bad ghost-hijacked pick (raw 3389.53m -> log 3388.35m, shift -3.85ft)
	const badStretch = previewTiePointInsertion(ties, { coreDepth: 3389.53, logDepth: 3388.35 });
	assert.equal(badStretch.worstSeverity, 'bad');
	assert.match(badStretch.summary ?? '', /Stretch/);

	// Inverted log depth
	const inverted = previewTiePointInsertion(ties, { coreDepth: 3386.2, logDepth: 3350.0 });
	assert.equal(inverted.worstSeverity, 'bad');
	assert.equal(inverted.summary, 'Depth Inversion!');
});

test('clampTieLogDepthForMonotonicDrag keeps dragged handle strictly between neighboring log depths', () => {
	const ties = [
		{ coreDepth: 3350, logDepth: 3355 },
		{ coreDepth: 3380, logDepth: 3386 },
		{ coreDepth: 3410, logDepth: 3418 }
	];
	assert.equal(clampTieLogDepthForMonotonicDrag(ties, 1, 3350, 0.05), 3355.05);
	assert.equal(clampTieLogDepthForMonotonicDrag(ties, 1, 3425, 0.05), 3417.95);
	assert.equal(clampTieLogDepthForMonotonicDrag(ties, 1, 3390, 0.05), 3390);
	// Endpoint ties are unbounded on their outer side
	assert.equal(clampTieLogDepthForMonotonicDrag(ties, 0, 3340, 0.05), 3340);
	assert.equal(clampTieLogDepthForMonotonicDrag(ties, 2, 3450, 0.05), 3450);
});
