import assert from 'node:assert/strict';
import test from 'node:test';
import { groupProvenanceParams } from '../src/lib/utils/provenanceHelpers.ts';

test('groupProvenanceParams hides inactive tight, cgr, sp, and carbonate branches by default', () => {
	const rows = [
		{ key: 'model', value: 'vsh_gr' },
		{ key: 'gamma_source', value: 'gr' },
		{ key: 'gamma_clean', value: 13 },
		{ key: 'gamma_shale', value: 134 },
		{ key: 'cgr_th_coefficient', value: 4 },
		{ key: 'thorium_curve', value: 'THOR' },
		{ key: 'sp_curve', value: 'SP' },
		{ key: 'enable_tight_flagging', value: false },
		{ key: 'tight_rhob_min', value: 2.66 },
		{ key: 'tight_gr_max', value: 75 },
		{ key: 'carbonate_model', value: 'single' },
		{ key: 'carbonate_type', value: 'limestone' },
		{ key: 'badhole_treatment', value: 'none' }
	];

	const grouped = groupProvenanceParams(rows);
	assert.equal(grouped.totalCount, 13);
	// Hidden: cgr_th_coefficient, thorium_curve, sp_curve, tight_rhob_min, tight_gr_max, carbonate_model, carbonate_type
	assert.equal(grouped.hiddenCount, 7);
	assert.equal(grouped.activeCount, 6);

	const vshGroup = grouped.groups.find((g) => g.id === 'vsh_gamma');
	assert.ok(vshGroup);
	assert.equal(vshGroup.defaultOpen, true);
	assert.deepEqual(
		vshGroup.activeRows.map((r) => r.key),
		['gamma_source', 'gamma_clean', 'gamma_shale']
	);

	const flagsGroup = grouped.groups.find((g) => g.id === 'flags');
	assert.ok(flagsGroup);
	assert.deepEqual(
		flagsGroup.activeRows.map((r) => r.key),
		['enable_tight_flagging']
	);
	assert.equal(flagsGroup.hiddenCount, 2);

	const carbGroup = grouped.groups.find((g) => g.id === 'carbonate');
	assert.ok(carbGroup);
	assert.equal(carbGroup.activeRows.length, 0);
	assert.equal(carbGroup.hiddenCount, 2);
});

test('groupProvenanceParams always retains inactive rows that have a draft diff', () => {
	const rows = [
		{ key: 'enable_tight_flagging', value: false },
		{ key: 'tight_rhob_min', value: 2.66, draftValue: '2.72' }
	];
	const grouped = groupProvenanceParams(rows);
	assert.equal(grouped.activeCount, 2);
	assert.equal(grouped.hiddenCount, 0);
});
