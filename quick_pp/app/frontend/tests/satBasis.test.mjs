import test from 'node:test';
import assert from 'node:assert/strict';

import {
	DEFAULT_SAT_BASIS,
	normalizeSatBasis,
	pickBasisCurve,
	satBasisCurves,
	satBasisForMethod,
	satCurvesForMethod
} from '../src/lib/utils/satBasis.ts';

test('global satBasis defaults to Total (PHIT / SWT) and maps both contracts strictly', () => {
	assert.equal(DEFAULT_SAT_BASIS, 'total');
	assert.equal(normalizeSatBasis(undefined), 'total');
	assert.equal(normalizeSatBasis('auto'), 'total');
	assert.equal(normalizeSatBasis('PHIT_SWT'), 'total');
	assert.equal(normalizeSatBasis('effective'), 'effective');
	assert.equal(normalizeSatBasis('phie_swe'), 'effective');

	const tot = satBasisCurves('total');
	assert.equal(tot.phi, 'PHIT');
	assert.equal(tot.sw, 'SWT');
	assert.equal(tot.pseudoJPair, 'phit_swt');
	assert.equal(tot.otherPhi, 'PHIE');
	assert.equal(tot.otherSw, 'SWE');

	const eff = satBasisCurves('effective');
	assert.equal(eff.phi, 'PHIE');
	assert.equal(eff.sw, 'SWE');
	assert.equal(eff.pseudoJPair, 'phie_swe');
	assert.equal(eff.otherPhi, 'PHIT');
	assert.equal(eff.otherSw, 'SWT');
});

test('saturation models preserve native basis and pickBasisCurve never substitutes', () => {
	assert.equal(satBasisForMethod('archie'), 'total');
	assert.equal(satBasisForMethod('waxman_smits'), 'total');
	assert.equal(satBasisForMethod('dual_water'), 'total');
	assert.equal(satBasisForMethod('simandoux'), 'effective');
	assert.equal(satBasisForMethod('indonesian'), 'effective');
	assert.equal(satCurvesForMethod('simandoux').sw, 'SWE');

	const curves = { PHIT: [0.2, 0.25], SWT: [0.3, 0.4] };
	assert.deepEqual(pickBasisCurve(curves, 'PHIT'), [0.2, 0.25]);
	assert.deepEqual(pickBasisCurve(curves, 'PHIE'), []);
});
