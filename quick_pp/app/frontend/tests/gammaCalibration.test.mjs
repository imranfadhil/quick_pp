import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	applyVshGrTransform,
	calibrateGamma,
	gammaEndpoints,
	inverseVshGrTransform,
	selectedGamma,
	selectGamma,
	setGammaEndpoints
} from '../src/lib/utils/lithology.ts';

function params() {
	return {
		model: 'vsh_gr', gammaSource: 'gr', gammaCurve: 'CGR', thoriumCurve: 'THOR',
		potassiumCurve: 'POTA', cgrThCoefficient: 4, cgrKCoefficient: 16,
		grClean: 20, grClay: 120, gammaClean: 20, gammaShale: 120, gammaEndpoints: {}
	};
}

test('switching gamma sources retains distinct calibrated endpoints', () => {
	const lp = params();
	selectGamma(lp, { gammaSource: 'cgr' });
	setGammaEndpoints(lp, 10, 70);
	selectGamma(lp, { gammaCurve: 'SGR' });
	setGammaEndpoints(lp, 30, 150);
	selectGamma(lp, { gammaSource: 'derived_cgr' });
	setGammaEndpoints(lp, 12, 60);
	selectGamma(lp, { gammaSource: 'gr' });
	assert.deepEqual(gammaEndpoints(lp), { clean: 20, shale: 120 });
	selectGamma(lp, { gammaSource: 'cgr', gammaCurve: 'CGR' });
	assert.deepEqual(gammaEndpoints(lp), { clean: 10, shale: 70 });
	selectGamma(lp, { gammaCurve: 'SGR' });
	assert.deepEqual(gammaEndpoints(lp), { clean: 30, shale: 150 });
	selectGamma(lp, { gammaSource: 'derived_cgr' });
	assert.deepEqual(gammaEndpoints(lp), { clean: 12, shale: 60 });
});

test('selected and derived gamma use their inputs rather than GR', () => {
	const lp = params();
	const curves = { GR: [20, 70, 120], CGR: [10, 40, 70], THOR: [1, 4, -1], POTA: [0.5, 1.5, 2] };
	selectGamma(lp, { gammaSource: 'cgr' });
	assert.deepEqual(selectedGamma(lp, curves), [10, 40, 70]);
	selectGamma(lp, { gammaSource: 'derived_cgr' });
	assert.deepEqual(selectedGamma(lp, curves), [12, 40, NaN]);
	lp.cgrThCoefficient = 0;
	assert.deepEqual(selectedGamma(lp, curves), []);
	lp.cgrThCoefficient = 4;
	lp.model = 'ssc';
	selectGamma(lp, { gammaSource: 'cgr' });
	assert.deepEqual(selectedGamma(lp, curves), [10, 40, 70]);
	selectGamma(lp, { gammaSource: 'derived_cgr' });
	assert.deepEqual(selectedGamma(lp, curves), [12, 40, NaN]);
	selectGamma(lp, { gammaSource: 'gr' });
	assert.deepEqual(selectedGamma(lp, curves), curves.GR);
	lp.model = 'sand_shale';
	selectGamma(lp, { gammaSource: 'cgr' });
	assert.deepEqual(selectedGamma(lp, curves), [10, 40, 70]);
	lp.model = 'multi_mineral';
	assert.deepEqual(selectedGamma(lp, curves), curves.GR);
});

test('auto-calibration fits selected gamma even for a narrow response range', () => {
	const points = [
		{ GR: 4, VSH_DN: 0 }, { GR: 6, VSH_DN: 0.25 },
		{ GR: 8, VSH_DN: 0.5 }, { GR: 10, VSH_DN: 0.75 },
		{ GR: 12, VSH_DN: 1 }
	];
	const fit = calibrateGamma([{ points, weight: 1 }], { clean: 0, shale: 100 }, false);
	assert.ok(Math.abs(fit.clean - 4) <= 0.3);
	assert.ok(Math.abs(fit.shale - 12) <= 0.3);
	const held = calibrateGamma([{ points, weight: 1 }], { clean: 4, shale: 100 }, true);
	assert.equal(held.clean, 4);
	assert.ok(Math.abs(held.shale - 12) <= 0.3);
});

test('inverseVshGrTransform round-trips all Vshale transforms and propagates NaN', () => {
	const transforms = ['linear', 'larionov_tertiary', 'larionov_older', 'clavier', 'steiber', 'density_ratio'];
	for (const tr of transforms) {
		assert.ok(Number.isNaN(inverseVshGrTransform(Number.NaN, tr)));
		for (const igr of [0, 0.2, 0.5, 0.8, 0.95]) {
			const vsh = applyVshGrTransform(igr, tr, 2.55, 2.65);
			const inv = inverseVshGrTransform(vsh, tr, 2.55, 2.65);
			assert.ok(
				Math.abs(inv - igr) <= 1e-4,
				`${tr} round-trip failed for IGR=${igr}: vsh=${vsh}, inv=${inv}`
			);
		}
	}
});

test('shale-only Steiber calibration does not collapse GR_shale toward GR_clean', () => {
	// Reproduces Heather-like well with Clean Water Sand n=0, Clean Shale n>0 (mean VSH_DN ~0.89),
	// noisy silty-shale to pure-shale GR, plus a couple of hot-shale spikes.
	const shalePoints = [
		{ GR: 48, VSH_DN: 0.65 },
		{ GR: 62, VSH_DN: 0.75 },
		{ GR: 76, VSH_DN: 0.82 },
		{ GR: 84, VSH_DN: 0.88 },
		{ GR: 90, VSH_DN: 0.90 },
		{ GR: 94, VSH_DN: 0.95 },
		{ GR: 98, VSH_DN: 0.98 },
		{ GR: 102, VSH_DN: 1.0 },
		{ GR: 108, VSH_DN: 1.0 },
		{ GR: 112, VSH_DN: 1.0 },
		{ GR: 175, VSH_DN: 1.0 } // uranium hot-shale outlier
	];
	const allGoodGamma = [16, 20, 25, 35, 48, 62, 76, 84, 90, 94, 98, 102, 108, 112, 175];
	const fit = calibrateGamma(
		[{ points: shalePoints, weight: 1 }],
		{ clean: 15, shale: 115 },
		true,
		'steiber',
		2.65,
		{ allGoodGamma }
	);
	assert.equal(fit.clean, 15);
	assert.ok(
		fit.shale >= 85 && fit.shale <= 115,
		`Expected physically realistic shale GR in [85, 115], got ${fit.shale}`
	);
});

test('bimodal shale + water sand calibration recovers physical endpoints without step-function collapse', () => {
	const trueClean = 20;
	const trueShale = 120;
	const makePoint = (gr) => {
		const igr = Math.max(0, Math.min(1, (gr - trueClean) / (trueShale - trueClean)));
		return { GR: gr, VSH_DN: applyVshGrTransform(igr, 'steiber') };
	};
	const sandPoints = [22, 25, 28, 32, 36].map(makePoint);
	const shalePoints = [92, 98, 105, 112, 118].map(makePoint);
	const fit = calibrateGamma(
		[
			{ points: shalePoints, weight: 0.5 },
			{ points: sandPoints, weight: 0.5 }
		],
		{ clean: 10, shale: 150 },
		false,
		'steiber'
	);
	assert.ok(Math.abs(fit.clean - trueClean) <= 1.0, `Expected clean ~${trueClean}, got ${fit.clean}`);
	assert.ok(Math.abs(fit.shale - trueShale) <= 1.0, `Expected shale ~${trueShale}, got ${fit.shale}`);
});

test('SP calibration supports negative endpoints when allowNegative is enabled', () => {
	const spPoints = [
		{ GR: -80, VSH_DN: 0 },
		{ GR: -62.5, VSH_DN: 0.25 },
		{ GR: -45, VSH_DN: 0.5 },
		{ GR: -27.5, VSH_DN: 0.75 },
		{ GR: -10, VSH_DN: 1.0 }
	];
	const fit = calibrateGamma(
		[{ points: spPoints, weight: 1 }],
		{ clean: -90, shale: 0 },
		false,
		'linear',
		2.65,
		{ allowNegative: true }
	);
	assert.ok(Math.abs(fit.clean - -80) <= 0.3, `Expected clean ~-80, got ${fit.clean}`);
	assert.ok(Math.abs(fit.shale - -10) <= 0.3, `Expected shale ~-10, got ${fit.shale}`);
});

test('constant VSH_DN cluster falls back cleanly without NaN or span collapse', () => {
	const saturatedShale = [
		{ GR: 88, VSH_DN: 1.0 },
		{ GR: 94, VSH_DN: 1.0 },
		{ GR: 100, VSH_DN: 1.0 },
		{ GR: 106, VSH_DN: 1.0 }
	];
	const fit = calibrateGamma(
		[{ points: saturatedShale, weight: 1 }],
		{ clean: 18, shale: 120 },
		false,
		'steiber'
	);
	assert.equal(fit.clean, 18);
	assert.ok(Math.abs(fit.shale - 97) <= 3.0, `Expected shale ~97, got ${fit.shale}`);
});
