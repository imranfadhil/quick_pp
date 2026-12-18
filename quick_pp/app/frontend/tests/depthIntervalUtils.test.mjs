import assert from 'node:assert/strict';
import test from 'node:test';
import {
	computeBrushedDepthBands,
	computeCurveCoverageSegments,
	computeTrimPreviewBandsM,
	detectStrayDepthIslandsClient,
	gapSafeDepthShiftClient
} from '../src/lib/utils/depthIntervalUtils.ts';

const M_PER_FT = 0.3048;

test('gapSafeDepthShiftClient shifts logged runs accurately without bridging unlogged gaps', () => {
	const depths = [];
	const values = [];
	for (let d = 1000; d < 1010; d += 0.5) {
		depths.push(d);
		values.push(50);
	}
	for (let d = 1010; d < 1510; d += 0.5) {
		depths.push(d);
		values.push(Number.NaN);
	}
	for (let d = 1510; d < 1520; d += 0.5) {
		depths.push(d);
		values.push(150);
	}

	const shifted = gapSafeDepthShiftClient(depths, values, 1.0);
	// Inside upper run (index 4 -> depth 1002.0) should stay 50
	assert.equal(shifted[4], 50);
	// Midpoint of 500 m blank gap must remain NaN (no cross-gap straight line)
	const midGapIdx = depths.indexOf(1250);
	assert.ok(Number.isNaN(shifted[midGapIdx]));
	// Inside lower run (depth 1515.0) should stay 150
	const lowerIdx = depths.indexOf(1515);
	assert.equal(shifted[lowerIdx], 150);
});

test('computeTrimPreviewBandsM produces exact deletion bands for all 4 conditions', () => {
	const below = computeTrimPreviewBandsM('below', 3657.6, null, 3400, 4642);
	assert.equal(below.length, 1);
	assert.equal(below[0].top, 3657.6);
	assert.equal(below[0].bottom, 4642);

	const above = computeTrimPreviewBandsM('above', null, 3500, 3400, 4642);
	assert.equal(above.length, 1);
	assert.equal(above[0].top, 3400);
	assert.equal(above[0].bottom, 3500);

	const between = computeTrimPreviewBandsM('between', 3500, 3600, 3400, 4642);
	assert.equal(between.length, 1);
	assert.equal(between[0].top, 3500);
	assert.equal(between[0].bottom, 3600);

	const outside = computeTrimPreviewBandsM('outside', 3500, 3650, 3400, 4642);
	assert.equal(outside.length, 2);
	assert.equal(outside[0].top, 3400);
	assert.equal(outside[0].bottom, 3500);
	assert.equal(outside[1].top, 3650);
	assert.equal(outside[1].bottom, 4642);
});

test('computeCurveCoverageSegments separates main run and stray deep tail', () => {
	const depths = [];
	const rt = [];
	for (let d = 11200; d <= 11900; d += 10) {
		depths.push(d * M_PER_FT);
		rt.push(15);
	}
	for (let d = 14500; d <= 15000; d += 10) {
		depths.push(d * M_PER_FT);
		rt.push(25);
	}
	const segs = computeCurveCoverageSegments(depths, rt, depths[0], depths[depths.length - 1]);
	assert.equal(segs.length, 2);
	assert.ok(segs[0].leftPct < 1);
	assert.ok(segs[1].leftPct > 75);
});

test('detectStrayDepthIslandsClient detects deep SP/RT/RS fragment and ignores *_ORI & TVD/TVDSS survey stations', () => {
	const depths = [0];
	const gr = [Number.NaN];
	const rt = [Number.NaN];
	const sp = [Number.NaN];
	const oriOnly = [Number.NaN];
	const tvd = [0];
	const tvdss = [-25];
	for (let d = 11155; d < 11920; d += 1) {
		depths.push(d * M_PER_FT);
		gr.push(65);
		rt.push(12);
		sp.push(Number.NaN);
		oriOnly.push(Number.NaN);
		tvd.push(Number.NaN);
		tvdss.push(Number.NaN);
	}
	for (let d = 14500; d < 15000; d += 1) {
		depths.push(d * M_PER_FT);
		gr.push(Number.NaN);
		rt.push(18);
		sp.push(-14);
		oriOnly.push(99);
		tvd.push(Number.NaN);
		tvdss.push(Number.NaN);
	}

	const islands = detectStrayDepthIslandsClient(depths, {
		GR: gr,
		RT: rt,
		SP: sp,
		GR_ORI: oriOnly,
		TVD: tvd,
		TVDSS: tvdss
	});
	assert.equal(islands.length, 1);
	assert.equal(islands[0].position, 'below_main');
	assert.equal(islands[0].suggestedCondition, 'below');
	assert.deepEqual(islands[0].curves, ['RT', 'SP']);
	assert.ok(islands[0].suggestedCutoffM > 11919 * M_PER_FT);
	assert.ok(islands[0].suggestedCutoffM < 14500 * M_PER_FT);
});

test('computeBrushedDepthBands uses median step so coarse top gaps do not inflate selected intervals', () => {
	// Coarse 7 m survey stations at the top of the well (< 10 m) followed by 0.5 ft (0.1524 m) log grid
	const depths = [0, 7.0, 14.0, 21.0];
	const visibleIndices = [];
	for (let k = 0; k < 200; k++) {
		visibleIndices.push(depths.length);
		depths.push(3565.0 + k * 0.1524);
	}

	// Select 5 contiguous samples (0.6096 m = 2.0 ft span) inside the dense log interval
	const startIdx = 4 + 36;
	const brushed = [startIdx, startIdx + 1, startIdx + 2, startIdx + 3, startIdx + 4];
	const bands = computeBrushedDepthBands(brushed, depths, visibleIndices);

	assert.equal(bands.length, 1);
	assert.equal(bands[0].count, 5);
	const spanM = bands[0].bottom - bands[0].top;
	// 4 steps + 2 * 0.5 step padding = 5 * 0.1524 m = 0.762 m (2.5 ft), NOT ~7.6 m (~25 ft)
	assert.ok(Math.abs(spanM - 5 * 0.1524) < 1e-6, `Expected ~0.762 m band span, got ${spanM}`);
	assert.ok(Math.abs(bands[0].top - (depths[startIdx] - 0.0762)) < 1e-6);
	assert.ok(Math.abs(bands[0].bottom - (depths[startIdx + 4] + 0.0762)) < 1e-6);

	// Even without visibleIndices, median across full depth curve must ignore the top 7 m spacing
	const bandsFull = computeBrushedDepthBands([startIdx, startIdx + 10], depths);
	assert.equal(bandsFull.length, 2);
	assert.ok(Math.abs(bandsFull[0].bottom - bandsFull[0].top - 0.1524) < 1e-6);
});
