import test from 'node:test';
import assert from 'node:assert/strict';
import {
	autoPickAllZonesThomasStieber,
	coupleShaleVerticalResistivity,
	detectTriaxialCurves,
	listWellZonesForTs,
	resolveRowZoneNames
} from '../src/lib/utils/thomasStieberZones.ts';

test('resolveRowZoneNames falls back to sorted formation tops when ZONES curve is absent', () => {
	const curves = {
		DEPTH: [1000, 1005, 1010, 1015, 1020, 1025]
	};
	const tops = [
		{ name: 'Ness', depth: 1010 },
		{ name: 'Tarbert', depth: 1000 },
		{ name: 'Etive', depth: 1020 }
	];
	const names = resolveRowZoneNames(curves, tops);
	assert.deepEqual(names, ['Tarbert', 'Tarbert', 'Ness', 'Ness', 'Etive', 'Etive']);
	assert.deepEqual(listWellZonesForTs(curves, tops, [0, 1, 2, 3, 4, 5]), [
		'Tarbert',
		'Ness',
		'Etive'
	]);
});

test('coupleShaleVerticalResistivity enforces Rv,sh >= Rh,sh physical anisotropy', () => {
	// If current Rv,sh (4.0) < auto-picked Rh,sh (7.09), Rv,sh scales up above Rh,sh
	const rv = coupleShaleVerticalResistivity(7.09, 4.0, 2.0);
	assert.ok(rv >= 7.09, `expected Rv,sh >= 7.09, got ${rv}`);
	assert.equal(rv, 14.18);

	// If current Rv,sh already satisfies Rv,sh >= 1.05 * Rh,sh, preserve user value
	const rvPreserved = coupleShaleVerticalResistivity(2.0, 6.5, 2.0);
	assert.equal(rvPreserved, 6.5);
});

test('autoPickAllZonesThomasStieber picks distinct zonal endpoints, excludes coal, and inherits sparse shale', () => {
	// Zone 'Ness' has both clean sand (~0.24) and pure shale (~0.14, Rt~3.0) plus a coal spike
	// Zone 'Etive' is a clean-sand-only zone (~0.30, zero pure shale) -> must inherit shale Φsh & Rh,sh
	const n = 25;
	const dept = Array.from({ length: n }, (_, i) => 2000 + i);
	const zones = [...Array(13).fill('Ness'), ...Array(12).fill('Etive')];
	const vclay = [
		// Ness: 6 clean sand, 6 pure shale, 1 coal
		0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
		0.90, 0.92, 0.94, 0.95, 0.96, 0.98,
		0.02, // coal row
		// Etive: 12 clean sand, 0 pure shale
		0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10
	];
	const phit = [
		// Ness clean sand (~0.23-0.25) & pure shale (~0.13-0.15)
		0.23, 0.235, 0.24, 0.242, 0.245, 0.25,
		0.13, 0.135, 0.14, 0.142, 0.145, 0.15,
		0.45, // coal spike should be excluded!
		// Etive clean sand (~0.29-0.31)
		0.29, 0.295, 0.298, 0.30, 0.302, 0.305, 0.306, 0.308, 0.31, 0.312, 0.314, 0.316
	];
	const rt = [
		20, 18, 19, 21, 22, 20,
		2.8, 2.9, 3.0, 3.1, 3.2, 3.3,
		100,
		25, 24, 26, 25, 27, 28, 24, 25, 26, 27, 28, 29
	];
	const coalFlag = Array(n).fill(0);
	coalFlag[12] = 1;

	const curves = { DEPTH: dept, ZONES: zones, VCLAY: vclay, PHIT: phit, RT: rt, COAL_FLAG: coalFlag };
	const picked = autoPickAllZonesThomasStieber(
		curves,
		[],
		[],
		Array.from({ length: n }, (_, i) => i),
		{},
		{
			drySandPoro: 0.32,
			dryShalePoro: 0.10,
			rsand: 20,
			rvShale: 4.0,
			rhShale: 1.5,
			theta: 0,
			excludeTightBadhole: true
		}
	);

	assert.ok(picked.Ness, 'Ness entry missing');
	assert.ok(picked.Etive, 'Etive entry missing');

	// Ness picked its own clean sand (~0.248, NOT coal 0.45) and pure shale (~0.141)
	assert.ok(picked.Ness.drySandPoro >= 0.24 && picked.Ness.drySandPoro <= 0.26);
	assert.ok(picked.Ness.dryShalePoro >= 0.13 && picked.Ness.dryShalePoro <= 0.15);
	assert.equal(picked.Ness.sandInherited, false);
	assert.equal(picked.Ness.shaleInherited, false);
	assert.ok(picked.Ness.rvShale >= picked.Ness.rhShale);

	// Etive picked its own higher clean sand (~0.314) and inherited shale Φsh & Rh,sh
	assert.ok(picked.Etive.drySandPoro >= 0.305 && picked.Etive.drySandPoro <= 0.32);
	assert.equal(picked.Etive.sandInherited, false);
	assert.equal(picked.Etive.shaleInherited, true);
	assert.equal(picked.Etive.rhInherited, true);
	assert.ok(picked.Etive.rvShale >= picked.Etive.rhShale);
});

test('detectTriaxialCurves identifies RV/RH pairs across standard mnemonics', () => {
	assert.deepEqual(detectTriaxialCurves({ RT: [10, 20] }), {
		rvCurve: null,
		rhCurve: null,
		hasPair: false
	});
	assert.deepEqual(detectTriaxialCurves({ RV_INV: [12, 18], RH_INV: [4, 6] }), {
		rvCurve: 'RV_INV',
		rhCurve: 'RH_INV',
		hasPair: true
	});
});
