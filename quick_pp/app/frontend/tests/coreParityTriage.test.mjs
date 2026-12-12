import assert from 'node:assert/strict';
import test from 'node:test';

import {
	diagnosisGlyph,
	extractBatchShiftCandidates,
	heatCellTone,
	matchesParityFilter,
	recommendedActionLabel
} from '../src/lib/utils/coreParityTriage.ts';

function makeCell(overrides = {}) {
	return {
		well_name: 'W-1',
		zone: 'ZoneA',
		top_depth: 2000,
		bottom_depth: 2050,
		poro: {
			curve: 'PHIT',
			count: 20,
			total_count: 20,
			excluded_count: 0,
			rmse: 0.015,
			unbiased_rmse: 0.014,
			mae: 0.012,
			bias: 0.005,
			bias_mse_pct: 11,
			r2: 0.85,
			ccc: 0.9,
			pearson_r: 0.92,
			std_core: 0.04,
			narrow_range: false,
			within_2pu_pct: 90,
			slope: 0.98,
			intercept: 0.01,
			rma_slope: 1.0,
			median_err: 0.004,
			p25_err: -0.004,
			p75_err: 0.012,
			iqr_err: 0.016,
			mean_core: 0.18,
			mean_log: 0.185
		},
		alt_poro: { curve: 'PHIE', count: 20, rmse: 0.025, bias: -0.015, ccc: 0.78, within_2pu_pct: 70 },
		perm: {
			curve: 'PERM_TRANS',
			count: 15,
			total_count: 15,
			excluded_count: 0,
			log10_rmse: 0.4,
			unbiased_log10_rmse: 0.38,
			log10_mae: 0.3,
			log10_bias: 0.1,
			factor_error: 2.0,
			bias_factor: 1.26,
			r2: 0.7,
			ccc: 0.8,
			within_half_dec_pct: 80,
			within_one_dec_pct: 95,
			p25_err: -0.2,
			median_err: 0.1,
			p75_err: 0.3
		},
		cgd: {
			count: 12,
			mean_cgd: 2.65,
			mean_rho_ma: 2.65,
			bias_gcc: 0.0,
			rmse_gcc: 0.01,
			implied_phi_bias_pu: 0.0
		},
		diagnosis: {
			status: 'ALIGNED',
			primary_diagnosis: 'ALIGNED',
			diagnosis_label: 'Aligned',
			recommended_action: 'none',
			sub_hints: []
		},
		perm_diagnosis: {
			status: 'ALIGNED',
			primary_diagnosis: 'ALIGNED',
			diagnosis_label: 'Aligned',
			recommended_action: 'none',
			sub_hints: []
		},
		lag: {
			evaluated: true,
			best_lag_m: 0.0,
			zero_lag_rmse: 0.015,
			best_rmse: 0.015,
			zero_lag_unbiased_rmse: 0.014,
			best_unbiased_rmse: 0.014,
			rmse_reduction_pct: 0,
			zero_lag_r: 0.92,
			best_r: 0.92,
			r_gain: 0,
			zero_lag_ccc: 0.9,
			best_ccc: 0.9,
			overlap_count: 20,
			confidence: 'low',
			profile: []
		},
		core_runs: [],
		provenance: {
			shift_applied: false,
			applied_shift_m: 0,
			overburden_applied: true,
			drying_method: 'oven',
			shoulder_plug_pct: 5
		},
		...overrides
	};
}

test('matchesParityFilter routes aligned, shift, bias, and badhole cells accurately', () => {
	const aligned = makeCell();
	const shifted = makeCell({
		well_name: 'W-2',
		diagnosis: {
			status: 'MISALIGNED',
			primary_diagnosis: 'DEPTH_MISMATCH',
			diagnosis_label: 'Depth Mismatch (+1.20 m)',
			recommended_action: 'core_shift',
			sub_hints: []
		}
	});
	const biased = makeCell({
		well_name: 'W-3',
		diagnosis: {
			status: 'REVIEW',
			primary_diagnosis: 'OVERESTIMATE',
			diagnosis_label: 'Overestimate (+3.2 p.u.)',
			recommended_action: 'litho_poro',
			sub_hints: []
		}
	});

	assert.equal(matchesParityFilter(aligned, 'aligned', 'poro'), true);
	assert.equal(matchesParityFilter(aligned, 'attention', 'poro'), false);
	assert.equal(matchesParityFilter(shifted, 'depth_shift', 'poro'), true);
	assert.equal(matchesParityFilter(shifted, 'attention', 'poro'), true);
	assert.equal(matchesParityFilter(biased, 'bias', 'poro'), true);
	assert.equal(matchesParityFilter(biased, 'depth_shift', 'poro'), false);
});

test('extractBatchShiftCandidates surfaces high/medium shifts and flags multi-barrel divergence', () => {
	const highShift = makeCell({
		well_name: 'W-SHIFT',
		lag: {
			evaluated: true,
			best_lag_m: 1.25,
			zero_lag_rmse: 0.052,
			best_rmse: 0.018,
			zero_lag_unbiased_rmse: 0.05,
			best_unbiased_rmse: 0.017,
			rmse_reduction_pct: 66,
			zero_lag_r: 0.3,
			best_r: 0.9,
			r_gain: 0.6,
			zero_lag_ccc: 0.28,
			best_ccc: 0.88,
			overlap_count: 18,
			confidence: 'high',
			profile: []
		},
		core_runs: [
			{ run_index: 1, label: 'Run 1', top_depth: 2000, bottom_depth: 2010, plug_count: 9, evaluated: true, best_lag_m: 1.2, rmse_reduction_pct: 60, r_gain: 0.5, confidence: 'high' },
			{ run_index: 2, label: 'Run 2', top_depth: 2020, bottom_depth: 2030, plug_count: 9, evaluated: true, best_lag_m: -0.6, rmse_reduction_pct: 45, r_gain: 0.4, confidence: 'medium' }
		]
	});
	const clean = makeCell();
	const cands = extractBatchShiftCandidates([clean, highShift]);
	assert.equal(cands.length, 1);
	assert.equal(cands[0].well_name, 'W-SHIFT');
	assert.equal(cands[0].delta_m, 1.25);
	assert.equal(cands[0].multi_run_warning, true);
});

test('glyphs, tones, and action labels return expected UI hints', () => {
	assert.equal(diagnosisGlyph('DEPTH_MISMATCH'), '↕');
	assert.equal(recommendedActionLabel('core_shift'), 'Core Shift →');
	const shifted = makeCell({
		diagnosis: {
			status: 'MISALIGNED',
			primary_diagnosis: 'DEPTH_MISMATCH',
			diagnosis_label: 'Depth Mismatch',
			recommended_action: 'core_shift',
			sub_hints: []
		}
	});
	assert.ok(heatCellTone(shifted, 'status', 'poro').includes('violet'));
});
