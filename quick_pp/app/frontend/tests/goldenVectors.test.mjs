/**
 * Cross-language golden test vectors & frontend contract verification (Node/TS side).
 *
 * Reads the exact same deterministic JSON files in `tests/golden/*.json` verified by
 * `tests/test_golden_vectors.py` under `pytest`, locking Python <-> TypeScript R2 parity.
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { computeBulkVolumeSeries } from '../src/lib/utils/bulkVolumes.ts';
import { evaluateEmpiricalM } from '../src/lib/utils/continuousM.ts';
import {
	analyzeTiePointSegments,
	evaluateCoreDepthShift,
	invertCoreDepthShift
} from '../src/lib/utils/coreDepthShift.ts';
import {
	DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM,
	DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT,
	DEFAULT_SEABED_TEMP_C,
	DEFAULT_SURFACE_TEMP_C,
	DEFAULT_SURFACE_TEMP_F,
	formationTemperatureC,
	resolveGeothermalModel
} from '../src/lib/utils/geothermal.ts';
import { computeTheoreticalHcAngleDeg } from '../src/lib/utils/hcCorrQc.ts';
import { estimateHcHydrogenIndex } from '../src/lib/utils/hcFluid.ts';
import {
	filterValidLogPairs,
	filterValidLogValues,
	isFiniteLogValue,
	toFiniteOrNull
} from '../src/lib/utils/numericGuards.ts';
import { evalPermTransformEquation } from '../src/lib/utils/permTransform.ts';
import {
	arpsShiftRw,
	estimateBWaxmanSmitsJuhasz,
	estimateQvFromSwb,
	haliteSaturatedRw,
	rwFromSalinityGen9,
	salinityFromRwGen9
} from '../src/lib/utils/saturation.ts';
import {
	computeMinimumCurvature,
	interpolateTrajectoryOnGrid
} from '../src/lib/utils/trajectory.ts';
import { calculateWaterLegCalibration } from '../src/lib/utils/waterLegCalibration.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN_DIR = path.resolve(__dirname, '../../../../tests/golden');

function loadGolden(name) {
	return JSON.parse(fs.readFileSync(path.join(GOLDEN_DIR, name), 'utf-8'));
}

function assertClose(actual, expected, rtol = 1e-6, atol = 1e-6, label = '') {
	assert.ok(
		typeof actual === 'number' && Number.isFinite(actual),
		`${label}: expected finite number, got ${actual}`
	);
	const tol = atol + rtol * Math.abs(expected);
	assert.ok(
		Math.abs(actual - expected) <= tol,
		`${label}: got ${actual}, expected ${expected} (diff=${Math.abs(actual - expected)}, tol=${tol})`
	);
}

test('Golden [rw_arps.json]: Gen-9 Rw, Arps shift, halite Rw, and Qv match Python SSOT', () => {
	const data = loadGolden('rw_arps.json');
	const { rtol, atol } = data;

	for (const c of data.rw_gen9) {
		const rw = rwFromSalinityGen9(c.temp_c, c.salinity_ppm);
		assertClose(rw, c.expected_rw, rtol, atol, `rw(${c.temp_c}, ${c.salinity_ppm})`);
		const salRt = salinityFromRwGen9(rw, c.temp_c);
		assertClose(salRt, c.expected_salinity_roundtrip, 1e-4, 1e-2, `salinity_rt(${c.salinity_ppm})`);
	}

	for (const c of data.arps_shift) {
		const rw = arpsShiftRw(c.rw_ref, c.ref_temp_c, c.target_temp_c);
		assertClose(
			rw,
			c.expected_rw_fahrenheit_form,
			rtol,
			atol,
			`arps(${c.rw_ref}, ${c.ref_temp_c}->${c.target_temp_c})`
		);
	}

	for (const c of data.halite_rw) {
		assertClose(haliteSaturatedRw(c.temp_c), c.expected_rw, rtol, atol, `halite(${c.temp_c})`);
	}

	for (const c of data.qv_from_swb) {
		assertClose(
			estimateQvFromSwb(c.swb, c.salinity_ppm),
			c.expected_qv,
			rtol,
			atol,
			`qv(${c.swb}, ${c.salinity_ppm})`
		);
	}

	for (const c of data.b_waxman_smits) {
		assertClose(
			estimateBWaxmanSmitsJuhasz(c.temp_c, c.rw),
			c.expected_b,
			rtol,
			atol,
			`b_ws(${c.temp_c}, ${c.rw})`
		);
	}
	assert.ok(Number.isNaN(estimateBWaxmanSmitsJuhasz(Number.NaN, 0.1)));
	assert.ok(Number.isNaN(estimateBWaxmanSmitsJuhasz(75, Number.NaN)));
});

test('Golden [continuous_m.json]: all 9 continuous m(phi) models match Python SSOT', () => {
	const data = loadGolden('continuous_m.json');
	const { rtol, atol } = data;

	for (const c of data.cases) {
		const m = evaluateEmpiricalM(c.model, c.phi, c.salinity_ppm, 1.0, 3.5, {
			phis: c.phis ?? null,
			phiVug: c.phi_vug ?? null
		});
		assertClose(m, c.expected_m, rtol, atol, `${c.model}(phi=${c.phi})`);
	}
});

test('Golden [trajectory.json]: Minimum Curvature, duplicate MD keep-last, and extrapolation match Python SSOT', () => {
	const data = loadGolden('trajectory.json');
	const { rtol, atol } = data;

	const std = data.standard;
	const computed = computeMinimumCurvature(std.surveys, std.kb_elevation_m);
	for (let i = 0; i < std.expected_stations.length; i++) {
		const exp = std.expected_stations[i];
		assertClose(computed[i].tvd, exp.tvd, rtol, atol, `station[${i}].tvd`);
		assertClose(computed[i].tvdss, exp.tvdss, rtol, atol, `station[${i}].tvdss`);
	}

	const grid = interpolateTrajectoryOnGrid(std.md_grid, std.surveys, std.kb_elevation_m);
	assert.ok(grid !== null);
	for (let i = 0; i < std.md_grid.length; i++) {
		assertClose(grid.tvd[i], std.expected_grid_tvd[i], rtol, atol, `grid[${i}].tvd`);
		assertClose(grid.tvdss[i], std.expected_grid_tvdss[i], rtol, atol, `grid[${i}].tvdss`);
	}

	// Null / NaN MD must never coerce to MD=0
	const guarded = interpolateTrajectoryOnGrid([null, Number.NaN, 250.0], std.surveys, std.kb_elevation_m);
	assert.ok(Number.isNaN(guarded.tvd[0]));
	assert.ok(Number.isNaN(guarded.tvd[1]));
	assertClose(guarded.tvd[2], std.expected_grid_tvd[2], rtol, atol, 'guarded[2].tvd');

	// Duplicate MD keep-last must match Python drop_duplicates(subset=["md"], keep="last")
	const dup = data.duplicate_md;
	const dupComputed = computeMinimumCurvature(dup.surveys, dup.kb_elevation_m);
	for (const row of dupComputed) {
		const exp = dup.expected_by_md[String(Number(row.md).toFixed(1))];
		assert.ok(exp, `missing expected entry for md=${row.md}`);
		assertClose(row.tvd, exp.tvd, rtol, atol, `dup(md=${row.md}).tvd`);
		assertClose(row.tvdss, exp.tvdss, rtol, atol, `dup(md=${row.md}).tvdss`);
	}
});

test('Golden [hc_corr.json]: Gaymard-Poupon HI_hc and theoretical correction angle match Python SSOT', () => {
	const data = loadGolden('hc_corr.json');
	const { rtol, atol } = data;

	for (const c of data.cases) {
		const hi = estimateHcHydrogenIndex(c.rho_hc, c.fluid_type);
		assertClose(hi, c.expected_hi_hc, rtol, atol, `hi(${c.rho_hc}, ${c.fluid_type})`);
		const angle = computeTheoreticalHcAngleDeg(c.rho_water, c.rho_hc, hi, c.hi_water);
		assertClose(angle, c.expected_angle_deg, rtol, atol, `angle(${c.rho_hc}, ${c.fluid_type})`);
	}
});

test('Golden [geothermal.json]: Unified geothermal defaults and metric/imperial equivalence match Python SSOT', () => {
	const data = loadGolden('geothermal.json');
	const { rtol, atol } = data;

	assertClose(DEFAULT_SURFACE_TEMP_C, data.defaults.surface_temp_c, rtol, atol, 'default surf C');
	assertClose(DEFAULT_SURFACE_TEMP_F, data.defaults.surface_temp_f, rtol, atol, 'default surf F');
	assertClose(DEFAULT_SEABED_TEMP_C, data.defaults.seabed_temp_c, rtol, atol, 'default seabed C');
	assertClose(
		DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM,
		data.defaults.gradient_c_per_km,
		rtol,
		atol,
		'default grad C/km'
	);
	assertClose(
		DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT,
		data.defaults.gradient_f_per_100ft,
		rtol,
		atol,
		'default grad F/100ft'
	);

	for (const c of data.cases) {
		const tm = formationTemperatureC(c.tvd_m, c.surface_temp_c, c.gradient_c_per_km, 'metric');
		const ti = formationTemperatureC(
			c.tvd_m,
			c.surface_temp_f,
			c.gradient_f_per_1000ft,
			'imperial'
		);
		assertClose(tm, c.expected_temp_c, rtol, atol, `metric(${c.tvd_m})`);
		assertClose(ti, c.expected_temp_c_from_imperial, rtol, atol, `imperial(${c.tvd_m})`);
	}

	for (const oc of data.offshore_cases) {
		const model = resolveGeothermalModel({
			offshore: true,
			waterDepthM: oc.water_depth_m,
			kbElevationM: oc.kb_elevation_m,
			seabedTempC: oc.seabed_temp_c,
			gradientCPerKm: oc.gradient_c_per_km
		});
		assertClose(model.tempCAtTvdM(oc.tvd_m), oc.expected_temp_c, rtol, atol, 'offshore temp');
	}
});

test('Golden [core_depth_shift.json]: Affine, piecewise tie-points, inverse, and inversion detection match Python SSOT', () => {
	const data = loadGolden('core_depth_shift.json');
	const { rtol, atol } = data;

	const aff = data.affine;
	for (let i = 0; i < aff.core_depths.length; i++) {
		const shifted = evaluateCoreDepthShift(aff.core_depths[i], {
			mode: 'affine',
			delta: aff.shift,
			stretch: aff.stretch,
			pivot: aff.anchor
		});
		assertClose(shifted, aff.expected_log_depths[i], rtol, atol, `affine[${i}]`);
		const roundtrip = invertCoreDepthShift(shifted, {
			mode: 'affine',
			delta: aff.shift,
			stretch: aff.stretch,
			pivot: aff.anchor
		});
		assertClose(roundtrip, aff.core_depths[i], rtol, atol, `affine_inv[${i}]`);
	}

	const pw = data.piecewise;
	for (let i = 0; i < pw.core_depths.length; i++) {
		const shifted = evaluateCoreDepthShift(pw.core_depths[i], {
			mode: 'tie-points',
			tiePoints: pw.tie_points
		});
		assertClose(shifted, pw.expected_log_depths[i], rtol, atol, `piecewise[${i}]`);
		const roundtrip = invertCoreDepthShift(shifted, {
			mode: 'tie-points',
			tiePoints: pw.tie_points
		});
		assertClose(roundtrip, pw.core_depths[i], rtol, atol, `piecewise_inv[${i}]`);
	}

	const invSegs = analyzeTiePointSegments(data.inversion_tie_points);
	assert.equal(invSegs.length, 1);
	assert.equal(invSegs[0].severity, 'bad');
	assert.equal(invSegs[0].inverted, true);
});

test('Golden [perm_transform.json]: Univariate and multivariate permeability transforms match Python SSOT', () => {
	const data = loadGolden('perm_transform.json');
	const { rtol, atol } = data;

	for (const c of data.cases) {
		const k = evalPermTransformEquation(
			c.phi,
			c.a,
			c.b,
			c.eq_type,
			c.extra_predictors,
			c.extra_coeffs,
			c.extra_vals
		);
		if (c.expected_k === null) {
			assert.equal(k, null, c.name);
		} else {
			assertClose(k, c.expected_k, rtol, atol, c.name);
		}
	}
});

test('Golden [water_leg_calibration.json]: 100% water leg recovers exact cementation exponent m', () => {
	const data = loadGolden('water_leg_calibration.json');
	const { rtol, atol } = data;
	const n = data.phit.length;

	const res = calculateWaterLegCalibration(
		data.depths_m,
		data.phit,
		data.rt,
		new Array(n).fill(0.05),
		new Array(n).fill(data.true_rw),
		data.phit.map((_, i) => i),
		'm',
		{
			method: 'archie',
			a: data.a,
			m: 2.0,
			n: 2.0,
			rwMode: 'pickett',
			rwPickett: data.true_rw,
			measSystem: 'metric',
			surfaceTemp: 25,
			tempGradient: 30,
			waterSalinity: 35000,
			waterLegIntervalMode: 'all',
			waterLegVshMax: 0.3,
			waterLegPhiMin: 0.05
		}
	);
	assert.equal(res.validCount, n);
	assertClose(res.meanM, data.true_m, rtol, atol, 'waterLeg.meanM');
	assertClose(res.medianM, data.true_m, rtol, atol, 'waterLeg.medianM');
});

test('Golden [bulk_volumes.json]: WBM & OBM fluid partitioning preserves exact pore-space mass balance', () => {
	const data = loadGolden('bulk_volumes.json');
	const { rtol, atol } = data;

	const wbm = data.wbm_case;
	const wbmSeries = computeBulkVolumeSeries({
		depths: wbm.phit.map((_, i) => 2000 + i),
		phit: wbm.phit,
		phie: wbm.phie,
		swt: wbm.swt,
		swe: wbm.swe,
		sxot: wbm.sxot,
		sxoTier: wbm.phit.map(() => 1),
		oilFlag: [1, 1, 0],
		headerMudType: 'WBM'
	});
	for (let i = 0; i < wbm.phit.length; i++) {
		assertClose(wbmSeries.bvw[i], wbm.expected_bvw[i], rtol, atol, `wbm.bvw[${i}]`);
		assertClose(wbmSeries.cbw[i], wbm.expected_cbw[i], rtol, atol, `wbm.cbw[${i}]`);
		assertClose(wbmSeries.bvwe[i], wbm.expected_bvwe[i], rtol, atol, `wbm.bvwe[${i}]`);
		assertClose(wbmSeries.bvhc[i], wbm.expected_bvhc[i], rtol, atol, `wbm.bvhc[${i}]`);
		assertClose(wbmSeries.bvhRes[i], wbm.expected_bv_res_hc[i], rtol, atol, `wbm.bvhRes[${i}]`);
		assertClose(wbmSeries.bvhMov[i], wbm.expected_bv_mov_hc[i], rtol, atol, `wbm.bvhMov[${i}]`);
		assertClose(
			wbmSeries.cbw[i] + wbmSeries.bvwe[i] + wbmSeries.bvhRes[i] + wbmSeries.bvhMov[i],
			wbm.phit[i],
			rtol,
			atol,
			`wbm.mass_balance[${i}]`
		);
	}

	const obm = data.obm_case;
	const obmSeries = computeBulkVolumeSeries({
		depths: [2000],
		phit: obm.phit,
		phie: obm.phie,
		swt: obm.swt,
		swe: obm.swe,
		sxot: obm.sxot,
		oilFlag: [1],
		headerMudType: 'OBM'
	});
	assertClose(obmSeries.bvw[0], obm.expected_bvw[0], rtol, atol, 'obm.bvw[0]');
	assertClose(obmSeries.bvhc[0], obm.expected_bvhc[0], rtol, atol, 'obm.bvhc[0]');
});

test('numericGuards.ts: strictly rejects null, empty string, boolean, NaN, and Infinity without coercing to 0', () => {
	assert.equal(toFiniteOrNull(null), null);
	assert.equal(toFiniteOrNull(undefined), null);
	assert.equal(toFiniteOrNull(''), null);
	assert.equal(toFiniteOrNull('   '), null);
	assert.equal(toFiniteOrNull(true), null);
	assert.equal(toFiniteOrNull(false), null);
	assert.equal(toFiniteOrNull(Number.NaN), null);
	assert.equal(toFiniteOrNull(Number.POSITIVE_INFINITY), null);
	assert.equal(toFiniteOrNull(0), 0);
	assert.equal(toFiniteOrNull('2.65'), 2.65);
	assert.equal(isFiniteLogValue(null), false);
	assert.equal(isFiniteLogValue(0.25), true);

	const pairs = filterValidLogPairs(
		[0.1, null, 0.25, Number.NaN, 0.3],
		[2.5, 2.4, undefined, 2.3, 2.2]
	);
	assert.deepEqual(pairs.x, [0.1, 0.3]);
	assert.deepEqual(pairs.y, [2.5, 2.2]);
	assert.deepEqual(pairs.indices, [0, 4]);

	const vals = filterValidLogValues([null, 10, undefined, Number.POSITIVE_INFINITY, 20]);
	assert.deepEqual(vals, [10, 20]);
});
