import assert from 'node:assert/strict';
import test from 'node:test';

import {
	buildWellMatrixCsvRows,
	buildZonalVolumetricsCsvRows,
	sortWellSummaryRows
} from '../src/lib/utils/volumetricExports.ts';

test('sortWellSummaryRows sorts by well, top depth, zone, and ALL -> ROCK -> RES -> PAY', () => {
	const input = [
		{ well_name: '2-5-1', zone: 'Ness', top: 3107.74, flag: 'PAY' },
		{ well_name: '2-5-1', zone: 'Ness', top: 3107.74, flag: 'ROCK' },
		{ well_name: '2-5-1', zone: 'Tarbert', top: 3103.17, flag: 'RES' },
		{ well_name: '2-5-1', zone: 'Ness', top: 3107.74, flag: 'ALL' },
		{ well_name: '2-5-1', zone: 'Tarbert', top: 3103.17, flag: 'ALL' },
		{ well_name: '2-5-1', zone: 'Ness', top: 3107.74, flag: 'RES' },
		{ well_name: '2-5-1', zone: 'Tarbert', top: 3103.17, flag: 'PAY' },
		{ well_name: '2-5-1', zone: 'Tarbert', top: 3103.17, flag: 'ROCK' }
	];

	const sorted = sortWellSummaryRows(input);
	assert.deepEqual(
		sorted.map((r) => `${r.zone}:${r.flag}`),
		[
			'Tarbert:ALL',
			'Tarbert:ROCK',
			'Tarbert:RES',
			'Tarbert:PAY',
			'Ness:ALL',
			'Ness:ROCK',
			'Ness:RES',
			'Ness:PAY'
		]
	);
});

test('buildWellMatrixCsvRows preserves blanks on zero-net rows and emits cutoffs, basis, and capacity columns', () => {
	const rows = buildWellMatrixCsvRows([
		{
			well_name: '2-5-1',
			zone: 'Broom',
			fault_block: 'FB-A',
			pressure_system: 'PS-1',
			flag: 'PAY',
			cutoffs_applied: 'PHIE >= 0.08, VSH <= 0.4, SWE <= 0.65',
			vsh_cut: 0.4,
			phi_cut: 0.08,
			sw_cut: 0.65,
			sat_basis: 'effective',
			phi_basis_col: 'PHIE',
			sw_basis_col: 'SWE',
			depth_basis: 'MD',
			top: 3157.73,
			bottom: 3163.98,
			gross: 6.25,
			net: 0,
			ntg: 0,
			net_oil_pay: 0,
			net_gas_pay: 0,
			phit: null,
			sw: null,
			sw_shf: null,
			perm_geom: null,
			phi_h: 0,
			kh: 0,
			hcpt: 0,
			curves_used: { vsh: 'VSH', phi: 'PHIE', sw: 'SWE', perm: 'PERM' }
		},
		{
			well_name: '2-5-1',
			zone: 'Broom',
			fault_block: 'FB-A',
			pressure_system: 'PS-1',
			flag: 'ALL',
			sat_basis: 'effective',
			phi_basis_col: 'PHIE',
			sw_basis_col: 'SWE',
			top: 3157.73,
			bottom: 3163.98,
			gross: 6.25,
			net: 6.25,
			ntg: 1,
			net_oil_pay: 0,
			net_gas_pay: 0,
			phit: 0.12,
			sw: 0.55,
			sw_shf: 0.52,
			perm_geom: 10,
			hcpt: 0.34,
			curves_used: { vsh: 'VSH', phi: 'PHIE', sw: 'SWE', perm: 'PERM' }
		}
	]);

	assert.equal(rows.length, 2);
	// ALL comes before PAY
	assert.equal(rows[0].flag, 'ALL');
	assert.equal(rows[0].thickness_basis, 'MD');
	assert.equal(rows[0].md_fallback, true);
	assert.equal(rows[0].cutoffs_applied, 'None');
	assert.equal(rows[0].vsh_cut_vv, '');
	assert.equal(rows[0].phi_cut_vv, '');
	assert.equal(rows[0].sw_cut_vv, '');
	assert.equal(rows[0].phi_h_m, 0.75);
	assert.equal(rows[0].kh_mD_m, 62.5);
	assert.equal(rows[0].sw_shf_vv, 0.52);

	// Zero-net PAY row keeps intensive values blank instead of 0 / 1
	assert.equal(rows[1].flag, 'PAY');
	assert.equal(rows[1].fault_block, 'FB-A');
	assert.equal(rows[1].pressure_system, 'PS-1');
	assert.equal(rows[1].cutoffs_applied, 'PHIE >= 0.08, VSH <= 0.4, SWE <= 0.65');
	assert.equal(rows[1].vsh_cut_vv, 0.4);
	assert.equal(rows[1].phi_cut_vv, 0.08);
	assert.equal(rows[1].sw_cut_vv, 0.65);
	assert.equal(rows[1].phi_vv, '');
	assert.equal(rows[1].sw_vv, '');
	assert.equal(rows[1].sw_shf_vv, '');
	assert.equal(rows[1].perm_geom_mD, '');
	assert.equal(rows[1].phi_h_m, 0);
	assert.equal(rows[1].kh_mD_m, 0);
});

test('buildZonalVolumetricsCsvRows includes flag_used, cutoffs, basis, capacity, and contacts', () => {
	const rows = buildZonalVolumetricsCsvRows(
		[
			{
				zone: 'Tarbert',
				well_count: 2,
				flag_used: 'PAY',
				sat_basis: 'total',
				saturation_method: 'log_average',
				thickness_basis: 'TVT',
				md_fallback_wells: [],
				vsh_cut: 0.4,
				phi_cut: 0.08,
				sw_cut: 0.65,
				mean_gross: 6.86,
				mean_net_pay: 3.66,
				ntg_pay: 0.538,
				mean_phit: 0.145,
				mean_sw: 0.404,
				mean_phi_h: 0.53,
				mean_kh: 410.2,
				mean_hcpt: 0.33,
				mode: 'grv',
				grv_mean: 50,
				stoiip: { p90: 10, p50: 20, p10: 30, mean: 20 },
				rec_oil: { p50: 6 },
				giip: { p90: 0, p50: 0, p10: 0 },
				rec_gas: { p50: 0 },
				assoc_gas: { p50: 2 },
				contacts: { owc: -3120, goc: null, gwc: null }
			}
		],
		{ includeMeanAndAssocGas: true }
	);

	assert.equal(rows[0].Flag_Used, 'PAY');
	assert.equal(rows[0].Sat_Basis, 'total');
	assert.equal(rows[0].Saturation_Method, 'log_average');
	assert.equal(rows[0].Thickness_Basis, 'TVT');
	assert.equal(rows[0].MD_Fallback_Wells, '');
	assert.equal(rows[0].VSH_Cut_vv, 0.4);
	assert.equal(rows[0].Phi_Cut_vv, 0.08);
	assert.equal(rows[0].Sw_Cut_vv, 0.65);
	assert.equal(rows[0].Cutoffs_Applied, 'PHIT >= 0.08, VSH <= 0.4, SWT <= 0.65');
	assert.equal(rows[0].Phi_h_m, 0.53);
	assert.equal(rows[0].Kh_mD_m, 410.2);
	assert.equal(rows[0].OWC, -3120);
	assert.equal(rows[0].GOC, '');
	assert.equal(rows[0].STOIIP_Mean_MMbbl, 20);
	assert.equal(rows[0].Assoc_Gas_2P_Bcf, 2);
});
