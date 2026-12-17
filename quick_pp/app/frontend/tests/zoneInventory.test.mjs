import assert from 'node:assert/strict';
import test from 'node:test';
import {
	UNASSIGNED_ZONE_KEY,
	buildZoneAncillaryTooltip,
	buildZoneMatrixCsv,
	collectAvailableFaultBlocks,
	isAncillaryInspectMode,
	lookupWellZoneAncillary,
	orderInventoryZones,
	summarizeZoneAncillaryAcrossWells,
	wellZoneMatchesFaultBlock
} from '../src/lib/utils/zoneInventory.ts';

function makeCell(overrides = {}) {
	return {
		gross_thickness_m: 30,
		is_td_truncated: false,
		occurrences: 1,
		rca_plugs: 0,
		rca_table_plugs: 0,
		rca_curve_pts: 0,
		rca_phi_k_pairs: 0,
		rca_poro: 0,
		rca_perm: 0,
		rca_perm_v: 0,
		rca_grain_density: 0,
		rca_sw_core: 0,
		rca_electrical: 0,
		rca_shifted: 0,
		rca_stress_corrected: 0,
		cored_thickness_m: 0,
		core_coverage_pct: 0,
		core_median_spacing_m: null,
		core_stress_state: null,
		core_perm_basis: null,
		scal_pc_points: 0,
		scal_pc_plugs: 0,
		scal_pc_methods: [],
		relperm_points: 0,
		relperm_plugs: 0,
		relperm_systems: [],
		pressure_total: 0,
		pressure_valid: 0,
		pressure_zone_conflicts: 0,
		contact_count: 0,
		contact_types: [],
		perforation_count: 0,
		dst_count: 0,
		mud_gas_peaks: 0,
		...overrides
	};
}

const sampleWells = [
	{
		well_id: 1,
		name: '2-5-1',
		formation_tops: [
			{ name: 'Etive', depth: 3100, base_depth: 3150, fault_block: 'FB-North' },
			{ name: 'Broom', depth: 3150, base_depth: 3180, fault_block: 'FB-North' }
		],
		zone_ancillary: {
			Etive: makeCell({ rca_plugs: 5, rca_table_plugs: 5, rca_shifted: 5 }),
			Broom: makeCell({
				rca_plugs: 24,
				rca_table_plugs: 24,
				rca_phi_k_pairs: 20,
				rca_grain_density: 12,
				rca_shifted: 24,
				cored_thickness_m: 12,
				core_coverage_pct: 40,
				core_stress_state: 'overburden',
				core_perm_basis: 'klinkenberg',
				scal_pc_points: 18,
				scal_pc_plugs: 2,
				scal_pc_methods: ['micp'],
				pressure_total: 5,
				pressure_valid: 4,
				contact_count: 1,
				contact_types: ['OWC']
			})
		}
	},
	{
		well_id: 2,
		name: '2-5-2',
		formation_tops: [
			{ name: 'Etive', depth: 3120, base_depth: 3165, fault_block: 'FB-South' },
			{ name: 'Broom', depth: 3165, base_depth: 3195, fault_block: 'FB-South' }
		],
		zone_ancillary: {
			Etive: makeCell({ rca_plugs: 0 }),
			Broom: makeCell({
				rca_plugs: 6,
				rca_table_plugs: 6,
				rca_phi_k_pairs: 6,
				rca_shifted: 0,
				cored_thickness_m: 3,
				core_coverage_pct: 10,
				core_stress_state: 'ambient',
				core_perm_basis: 'air'
			})
		}
	},
	{
		well_id: 3,
		name: '2-5-3',
		formation_tops: [{ name: 'Etive', depth: 3110, base_depth: 3160, fault_block: 'FB-North' }],
		zone_ancillary: {
			Etive: makeCell({ rca_plugs: 0 })
		}
	}
];

test('orderInventoryZones supports stratigraphic (shallow-to-deep) and alphabetical ordering', () => {
	assert.deepEqual(orderInventoryZones(['Broom', 'Etive'], sampleWells, 'stratigraphic'), [
		'Etive',
		'Broom'
	]);
	assert.deepEqual(orderInventoryZones(['Broom', 'Etive'], sampleWells, 'alphabetical'), [
		'Broom',
		'Etive'
	]);
});

test('summarizeZoneAncillaryAcrossWells aggregates counts, fault-block scope, and QC flags', () => {
	const broomAll = summarizeZoneAncillaryAcrossWells('Broom', sampleWells);
	assert.equal(broomAll.penetrated_wells, 2);
	assert.equal(broomAll.cored_wells, 2);
	assert.equal(broomAll.rca_plugs, 30);
	assert.equal(broomAll.rca_phi_k_pairs, 26);
	assert.equal(broomAll.scal_pc_points, 18);
	assert.equal(broomAll.pressure_valid, 4);
	assert.equal(broomAll.pressure_total, 5);
	assert.equal(broomAll.mixed_core_basis, true);
	assert.equal(broomAll.spatial_bias_warning, true);
	assert.equal(broomAll.dominant_core_well, '2-5-1');
	assert.equal(broomAll.dominant_core_share_pct, 80);
	assert.equal(broomAll.unshifted_core_wells, 1);

	const broomNorth = summarizeZoneAncillaryAcrossWells('Broom', sampleWells, 'FB-North');
	assert.equal(broomNorth.penetrated_wells, 1);
	assert.equal(broomNorth.rca_plugs, 24);
	assert.equal(broomNorth.mixed_core_basis, false);
});

test('collectAvailableFaultBlocks & wellZoneMatchesFaultBlock', () => {
	assert.deepEqual(collectAvailableFaultBlocks(sampleWells), ['FB-North', 'FB-South']);
	assert.equal(wellZoneMatchesFaultBlock(sampleWells[0], 'Broom', 'FB-North'), true);
	assert.equal(wellZoneMatchesFaultBlock(sampleWells[0], 'Broom', 'FB-South'), false);
});

test('buildZoneAncillaryTooltip formats units, core properties, and unpenetrated state', () => {
	const absentTip = buildZoneAncillaryTooltip('2-5-3', 'Broom', null, null, null, 'm');
	assert.match(absentTip, /Not penetrated/);

	const broomCell = lookupWellZoneAncillary(sampleWells[0], 'broom');
	const tipM = buildZoneAncillaryTooltip('2-5-1', 'Broom', broomCell, 3150, 3180, 'm');
	assert.match(tipM, /3150\.0–3180\.0 m/);
	assert.match(tipM, /RCA: 24 plugs/);
	assert.match(tipM, /φ-k pairs: 20/);
	assert.match(tipM, /SCAL Pc: 18 pts \(2p\) \[micp\]/);
	assert.match(tipM, /MDT\/RFT: 4\/5 valid/);

	const tipFt = buildZoneAncillaryTooltip('2-5-1', 'Broom', broomCell, 3150, 3180, 'ft');
	assert.match(tipFt, /ft/);

	const unassignedTip = buildZoneAncillaryTooltip(
		'2-5-1',
		UNASSIGNED_ZONE_KEY,
		makeCell({ rca_plugs: 3 }),
		null,
		null,
		'm'
	);
	assert.match(unassignedTip, /Out-of-Zone \/ Unassigned/);
});

test('buildZoneMatrixCsv escapes commas and quotes properly', () => {
	const csv = buildZoneMatrixCsv(
		['Zone', 'Summary', '2-5-1'],
		[['Broom, Upper', '24 (2w)', 24]]
	);
	assert.equal(csv, 'Zone,Summary,2-5-1\n"Broom, Upper",24 (2w),24');
	assert.equal(isAncillaryInspectMode('rca_core'), true);
	assert.equal(isAncillaryInspectMode('PHIT'), false);
});
