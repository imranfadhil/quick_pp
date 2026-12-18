import assert from 'node:assert/strict';
import test from 'node:test';
import {
	computeAverageEmpiricalM,
	evaluateEmpiricalM,
	isUnitAContinuousMModel
} from '../src/lib/utils/continuousM.ts';
import {
	buildElectricalParameterProvenance,
	exponentAxisRange,
	summarizeActiveElectricalZones
} from '../src/lib/utils/electricalZones.ts';

test('dual-porosity continuous m models (nugent, lucia_vug, rasmus) match textbook values', () => {
	assert.equal(isUnitAContinuousMModel('nugent'), true);
	assert.equal(isUnitAContinuousMModel('lucia_vug'), true);
	assert.equal(isUnitAContinuousMModel('rasmus'), true);

	// Nugent: no vugs -> matrix m=2.0; separate vugs (phis=0.14 < phi=0.20) -> > 2.4
	assert.equal(evaluateEmpiricalM('nugent', 0.2, 35000, 1.0, 3.5, { phis: 0.2 }), 2.0);
	const mNug = evaluateEmpiricalM('nugent', 0.2, 35000, 1.0, 3.5, { phis: 0.14 });
	assert.ok(Math.abs(mNug - (2 * Math.log(0.14)) / Math.log(0.2)) < 1e-6);

	// Lucia VPR: m = 2.14 * (0.06 / 0.20) + 1.76
	const mLuc = evaluateEmpiricalM('lucia_vug', 0.2, 35000, 1.0, 3.5, { phiVug: 0.06 });
	assert.ok(Math.abs(mLuc - (2.14 * 0.3 + 1.76)) < 1e-6);

	// Rasmus: phis == phi -> m == 2.0; fractures (phis=0.14 < phi=0.20) -> m < 2.0
	const mRasClean = evaluateEmpiricalM('rasmus', 0.2, 35000, 1.0, 3.5, { phis: 0.2 });
	assert.ok(Math.abs(mRasClean - 2.0) < 1e-6);
	const mRasFrac = evaluateEmpiricalM('rasmus', 0.2, 35000, 1.0, 3.5, { phis: 0.14 });
	assert.ok(mRasFrac > 1.2 && mRasFrac < 1.85);

	const avgNug = computeAverageEmpiricalM('nugent', [0.2, 0.2], [0, 1], 35000, {
		phis: [0.14, 0.14]
	});
	assert.ok(avgNug > 2.4);
});

test('summarizeActiveElectricalZones resolves mixed constant, dual-porosity, and unset zones', () => {
	const depths = [2000, 2001, 2005, 2006, 2010, 2011];
	const phit = [0.22, 0.22, 0.20, 0.20, 0.18, 0.18];
	const phis = [0.22, 0.22, 0.14, 0.14, 0.18, 0.18];
	const resolveZone = (d) => (d < 2004 ? 'Sand_A' : d < 2008 ? 'Carb_B' : 'Unset_C');

	const summary = summarizeActiveElectricalZones({
		indices: [0, 1, 2, 3, 4, 5],
		depths,
		phit,
		phis,
		electricalZones: [
			{ zone_name: 'Sand_A', a: 0.81, m_mode: 'constant', m: 1.85, n: 1.92 },
			{ zone_name: 'Carb_B', a: 1.25, m_mode: 'nugent', m: 2.0, n: 2.6 }
		],
		resolveZoneAtDepth: resolveZone,
		defaultA: 1.0,
		defaultM: 2.0,
		defaultN: 2.0,
		applyContinuousM: false,
		continuousMModel: 'sethi',
		fallbackMode: 'constant'
	});

	assert.equal(summary.matchedRows, 4);
	assert.equal(summary.fallbackRows, 2);
	assert.equal(summary.allCovered, false);
	assert.deepEqual(summary.untaggedZones, ['Unset_C']);

	const sand = summary.zones.find((z) => z.zoneName === 'Sand_A');
	const carb = summary.zones.find((z) => z.zoneName === 'Carb_B');
	assert.ok(sand && carb);
	assert.equal(sand.a, 0.81);
	assert.equal(sand.mP50, 1.85);
	assert.equal(sand.n, 1.92);
	// Nugent enforces a = 1.0
	assert.equal(carb.a, 1.0);
	assert.ok(carb.mP50 > 2.4);
	assert.equal(carb.n, 2.6);
});

test('electrical provenance reports per-zone values and fallback coverage', () => {
	const summary = {
		zones: [
			{ zoneName: 'Sand_A', a: 0.81, mP50: 1.85, n: 1.92 },
			{ zoneName: 'Carb_B', a: 1.25, mP50: 2.4, n: 2.6 }
		],
		matchedRows: 4,
		fallbackRows: 2,
		totalRows: 6,
		untaggedZones: ['Unset_C'],
		allCovered: false
	};

	const provenance = buildElectricalParameterProvenance({
		summary,
		defaultA: 1,
		defaultM: 2,
		defaultN: 2,
		useZoneElectrical: true,
		applyContinuousM: false,
		fallbackMode: 'constant',
		continuousMModel: 'calibrated'
	});

	assert.equal(provenance.a.origin, 'electrical_zone + fallback');
	assert.deepEqual(provenance.a.value, {
		zones: { Sand_A: 0.81, Carb_B: 1.25 },
		fallback: { rows: 2, mode: 'constant', value: 1 }
	});
	assert.deepEqual(provenance.m.value, {
		zones: { Sand_A: 1.85, Carb_B: 2.4 },
		fallback: { rows: 2, mode: 'constant', value: 2 }
	});
	assert.deepEqual(provenance.n.value, {
		zones: { Sand_A: 1.92, Carb_B: 2.6 },
		fallback: { rows: 2, mode: 'constant', value: 2 }
	});

	const unmatched = buildElectricalParameterProvenance({
		summary: { ...summary, zones: [], matchedRows: 0 },
		defaultA: 1,
		defaultM: 2,
		defaultN: 2,
		useZoneElectrical: true,
		applyContinuousM: false,
		fallbackMode: 'constant',
		continuousMModel: 'calibrated'
	});
	assert.deepEqual(unmatched.a, { value: 1, origin: 'user' });
});

test('electrical provenance identifies a continuous-m fallback and exponent axes include core ranges', () => {
	const summary = {
		zones: [{ zoneName: 'Sand_A', a: 1, mP50: 1.9, n: 2 }],
		matchedRows: 3,
		fallbackRows: 1,
		totalRows: 4,
		untaggedZones: ['Unset_C'],
		allCovered: false
	};
	const provenance = buildElectricalParameterProvenance({
		summary,
		defaultA: 1,
		defaultM: 2,
		defaultN: 2,
		useZoneElectrical: true,
		applyContinuousM: true,
		fallbackMode: 'auto',
		continuousMModel: 'lucia_vug'
	});

	assert.equal(provenance.m.origin, 'electrical_zone + fallback');
	assert.deepEqual(provenance.m.value, {
		zones: { Sand_A: 1.9 },
		fallback: { rows: 1, mode: 'lucia_vug' }
	});

	const mRange = exponentAxisRange([0.5, 5.8], [1.5, 2.5]);
	const nRange = exponentAxisRange([0.5, 7.8], [1.5, 2.5]);
	assert.ok(mRange[0] < 0.5 && mRange[1] >= 5.8);
	assert.ok(nRange[0] < 0.5 && nRange[1] >= 7.8);
	assert.deepEqual(exponentAxisRange([], [1.5, 2.5]), [1.5, 2.5]);
});
