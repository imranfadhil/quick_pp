import assert from 'node:assert/strict';
import test from 'node:test';
import {
	BADHOLE_MARKER,
	COAL_MARKER,
	buildBadholeFlagTrace,
	buildCoalFlagTrace,
	classifySampleFlag,
	filterUnflaggedIndices,
	isFlaggedTraceName,
	resolveSampleFlags,
	shouldShowCoalFlags
} from '../src/lib/utils/crossplotFlags.ts';
import { calculateWaterLegCalibration } from '../src/lib/utils/waterLegCalibration.ts';

test('shouldShowCoalFlags respects enableCoalFlagging and manual override settings', () => {
	assert.equal(shouldShowCoalFlags(), true);
	assert.equal(shouldShowCoalFlags({ enableCoalFlagging: true }), true);
	assert.equal(shouldShowCoalFlags({ enableCoalFlagging: false }), false);
	assert.equal(
		shouldShowCoalFlags({
			enableCoalFlagging: false,
			manualOverrides: [{ enabled: true, coalMode: 'flag' }]
		}),
		true
	);
	assert.equal(
		shouldShowCoalFlags({
			enableCoalFlagging: false,
			bypassManualOverrides: true,
			manualOverrides: [{ enabled: true, coalMode: 'flag' }]
		}),
		false
	);
	assert.equal(
		shouldShowCoalFlags({
			enableCoalFlagging: false,
			manualOverrides: [{ enabled: false, coalMode: 'flag' }]
		}),
		false
	);
});

test('resolveSampleFlags and classifySampleFlag resolve fallback aliases and give coal precedence over badhole', () => {
	const flags = resolveSampleFlags(
		{
			VCOAL: [0, 1, 0, 1],
			BAD_HOLE_FLAG: [0, 0, 1, 1]
		},
		{ enableCoalFlagging: true }
	);
	assert.equal(classifySampleFlag(flags, 0), 'normal');
	assert.equal(classifySampleFlag(flags, 1), 'coal');
	assert.equal(classifySampleFlag(flags, 2), 'badhole');
	// Index 3 has both coal and badhole; coal takes precedence
	assert.equal(classifySampleFlag(flags, 3), 'coal');
	assert.deepEqual(filterUnflaggedIndices([0, 1, 2, 3], flags), [0]);
});

test('disabling coal flags surfaces overlapping badhole samples as badhole', () => {
	const flags = resolveSampleFlags(
		{
			COAL_FLAG: [1, 1],
			BADHOLE: [0, 1]
		},
		{ enableCoalFlagging: false }
	);
	assert.equal(classifySampleFlag(flags, 0), 'normal');
	assert.equal(classifySampleFlag(flags, 1), 'badhole');
});

test('trace builders produce unified marker styling, counts, and customdata', () => {
	const coalTrace = buildCoalFlagTrace({
		x: [0.45, 0.5],
		y: [1.35, 1.4],
		customdata: [10, 11],
		hovertemplate: 'COAL<extra></extra>'
	});
	assert.equal(coalTrace.name, 'Coal Flagged (2)');
	assert.equal(coalTrace.marker.symbol, COAL_MARKER.symbol);
	assert.equal(coalTrace.marker.color, COAL_MARKER.color);
	assert.deepEqual(coalTrace.customdata, [10, 11]);
	assert.equal(isFlaggedTraceName(coalTrace.name), true);

	const bhTrace = buildBadholeFlagTrace({
		type: 'scattergl',
		x: [2.1],
		y: [1.9],
		customdata: [25],
		hovertemplate: 'BADHOLE<extra></extra>'
	});
	assert.equal(bhTrace.type, 'scattergl');
	assert.equal(bhTrace.name, 'Badhole Flagged (1)');
	assert.equal(bhTrace.marker.symbol, BADHOLE_MARKER.symbol);
	assert.equal(bhTrace.marker.line.color, BADHOLE_MARKER.line.color);
	assert.deepEqual(bhTrace.customdata, [25]);
	assert.equal(isFlaggedTraceName(bhTrace.name), true);
	assert.equal(isFlaggedTraceName('Log Data (Color: GR)'), false);
});

test('calculateWaterLegCalibration excludes coal and badhole from m regression while preserving flagged overlays', () => {
	// True Archie water leg with a=1, Rw=0.05, m=2.0 -> Rt = 0.05 / phi^2
	const dept = [2500, 2501, 2502, 2503, 2504, 2505];
	const phi = [0.15, 0.2, 0.25, 0.3, 0.35, 0.38];
	const rw = 0.05;
	const rt = [
		rw / Math.pow(0.15, 2.0),
		rw / Math.pow(0.2, 2.0),
		rw / Math.pow(0.25, 2.0),
		rw / Math.pow(0.3, 2.0),
		rw / Math.pow(0.35, 3.2), // coal outlier -> inverted m = 3.2
		rw / Math.pow(0.38, 1.2) // badhole outlier -> inverted m = 1.2
	];
	const vsh = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05];
	const rwCurve = [rw, rw, rw, rw, rw, rw];
	const sp = {
		a: 1.0,
		rsh: 2.0,
		rwMode: 'pickett',
		rwPickett: rw,
		fwl: 2400,
		waterLegIntervalMode: 'all',
		waterLegMethod: 'archie',
		waterLegVshCutoff: 0.3
	};
	const flags = resolveSampleFlags(
		{
			COAL_FLAG: [0, 0, 0, 0, 1, 0],
			BADHOLE: [0, 0, 0, 0, 0, 1]
		},
		{ enableCoalFlagging: true }
	);

	const res = calculateWaterLegCalibration(
		dept,
		phi,
		rt,
		vsh,
		rwCurve,
		[0, 1, 2, 3, 4, 5],
		'm',
		sp,
		undefined,
		flags
	);
	assert.equal(res.validCount, 4);
	assert.equal(res.meanM, 2);
	assert.ok(Math.abs(res.slope) < 1e-6);
	assert.equal(res.coal.xs.length, 1);
	assert.deepEqual(res.coal.customIdx, [4]);
	assert.equal(res.badhole.xs.length, 1);
	assert.deepEqual(res.badhole.customIdx, [5]);
});

test('calculateWaterLegCalibration recovers intrinsic m0 in dual_water mode', () => {
	const dept = [2500, 2501, 2502, 2503];
	const phi = [0.16, 0.2, 0.24, 0.28];
	const swb = [0.35, 0.25, 0.15, 0.05];
	const phie = phi.map((p, i) => p * (1 - swb[i]));
	const rw = 0.08;
	const rwb = 0.045;
	const m0True = 1.95;
	const rt = phi.map((p, i) => {
		const cwEff = (1 - swb[i]) / rw + swb[i] / rwb;
		return 1.0 / (Math.pow(p, m0True) * cwEff);
	});
	const res = calculateWaterLegCalibration(
		dept,
		phi,
		rt,
		[0.4, 0.3, 0.2, 0.05],
		[rw, rw, rw, rw],
		[0, 1, 2, 3],
		'm',
		{
			a: 1.0,
			m: 2.0,
			rsh: 2.0,
			swbMode: 'phie_phit',
			swb: 0.2,
			rwbMode: 'constant',
			rwb,
			rwMode: 'pickett',
			rwPickett: rw,
			fwl: 2400,
			waterLegIntervalMode: 'all',
			waterLegMethod: 'dual_water',
			waterLegVshCutoff: 0.3
		},
		undefined,
		undefined,
		{ phie }
	);
	assert.equal(res.validCount, 4);
	assert.ok(Math.abs(res.meanM - m0True) < 1e-3, `Expected m0≈${m0True}, got ${res.meanM}`);
});
