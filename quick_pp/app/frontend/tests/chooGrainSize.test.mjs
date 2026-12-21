import assert from 'node:assert/strict';
import test from 'node:test';
import {
	detectGrainSizeCurves,
	isLikelyGrainSizeCurve,
	resolveChooRgCurve
} from '../src/lib/utils/chooGrainSize.ts';

test('detectGrainSizeCurves puts likely grain-size mnemonics first and excludes depths', () => {
	const curves = {
		DEPTH: [1000, 1001],
		TVDSS: [990, 991],
		GR: [45, 50],
		PHIT: [0.2, 0.25],
		D50_UM: [300, 280],
		RG: [150, 140],
		NEG_ONLY: [-1, 0, Number.NaN]
	};
	assert.deepEqual(detectGrainSizeCurves(curves), ['D50_UM', 'RG', 'GR', 'PHIT']);
	assert.equal(isLikelyGrainSizeCurve('RG'), true);
	assert.equal(isLikelyGrainSizeCurve('D50_UM'), true);
	assert.equal(isLikelyGrainSizeCurve('GR'), false);
});

test('resolveChooRgCurve auto-selects likely grain-size curves but never unrelated logs', () => {
	const withGrain = { CALI: [8.5, 8.6], GR: [40, 50], RG: [180, 200] };
	// Switching to rg_curve with empty selection resolves immediately to RG (prevents first-click 400).
	assert.equal(resolveChooRgCurve('', withGrain), 'RG');
	// Explicit non-standard curve name is preserved when present on the well.
	assert.equal(resolveChooRgCurve('MY_SIZE', { MY_SIZE: [200, 210], GR: [50, 60] }), 'MY_SIZE');

	// Standard well without any grain-size mnemonic must NOT silently bind CALI/GR/PHIT.
	const standardOnly = { CALI: [8.5, 8.6], GR: [40, 50], PHIT: [0.22, 0.24] };
	assert.equal(resolveChooRgCurve('', standardOnly), null);
	assert.equal(resolveChooRgCurve('RG_FROM_OTHER_WELL', standardOnly), null);
});
