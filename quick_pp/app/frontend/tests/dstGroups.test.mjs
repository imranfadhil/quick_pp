import assert from 'node:assert/strict';
import test from 'node:test';
import {
	analyzePerfGroups,
	deletePerfRowsPreservingGroupDst,
	normalizePerfGroupDstFields,
	syncPerfGroupCellEdit
} from '../src/lib/utils/dstGroups.ts';

test('analyzePerfGroups detects commingled groups, merged thickness, inherited fields, and conflicts', () => {
	const rows = [
		{ name: 'DST_2', top: 100, bottom: 104, test_type: 'DST', fluid_type: 'OIL', kh_reported: 500 },
		{ name: 'DST_2', top: 110, bottom: 120, test_type: null, fluid_type: null, kh_reported: null },
		{ name: 'DST_1', top: 130, bottom: 140, kh_reported: 900 },
		{ name: 'DST_1', top: 145, bottom: 155, kh_reported: 1100 },
		{ name: 'SINGLE', top: 160, bottom: 170, kh_reported: 200 }
	];

	const analysis = analyzePerfGroups(rows);
	assert.equal(analysis.commingledGroups.length, 2);
	assert.equal(analysis.conflictingGroups.length, 1);

	const dst2 = analysis.byName.get('DST_2');
	assert.ok(dst2);
	assert.equal(dst2.intervalCount, 2);
	assert.equal(dst2.perforatedThicknessM, 14);
	assert.equal(dst2.resolvedFields.kh_reported, 500);
	assert.equal(dst2.resolvedFields.fluid_type, 'OIL');
	assert.equal(dst2.conflictFields.size, 0);

	const dst1 = analysis.byName.get('DST_1');
	assert.ok(dst1);
	assert.equal(dst1.conflictFields.has('kh_reported'), true);
});

test('syncPerfGroupCellEdit writes DST field once on primary row and clears sibling duplicates', () => {
	const rows = [
		{ name: 'DST_1', top: 100, bottom: 110, kh_reported: 500 },
		{ name: 'DST_1', top: 120, bottom: 130, kh_reported: 500 },
		{ name: 'DST_2', top: 200, bottom: 210, kh_reported: 800 }
	];

	// User edits row 1 (second interval of DST_1) to 650
	const updated = syncPerfGroupCellEdit(rows, 1, 'kh_reported', 650);
	assert.equal(updated[0].kh_reported, 650);
	assert.equal(updated[1].kh_reported, null);
	assert.equal(updated[2].kh_reported, 800);
});

test('normalizePerfGroupDstFields collapses conflicting or duplicated values onto the first row', () => {
	const rows = [
		{ name: 'DST_1', top: 100, bottom: 110, test_type: 'DST', kh_reported: 900 },
		{ name: 'DST_1', top: 120, bottom: 130, test_type: 'DST', kh_reported: 1100 }
	];

	const normalized = normalizePerfGroupDstFields(rows);
	assert.equal(normalized[0].kh_reported, 900);
	assert.equal(normalized[0].test_type, 'DST');
	assert.equal(normalized[1].kh_reported, null);
	assert.equal(normalized[1].test_type, null);
	assert.equal(analyzePerfGroups(normalized).conflictingGroups.length, 0);
});

test('deletePerfRowsPreservingGroupDst carries DST fields to surviving row when primary row is deleted', () => {
	const rows = [
		{ name: 'DST_1', top: 100, bottom: 110, test_type: 'DST', fluid_type: 'OIL', kh_reported: 900 },
		{ name: 'DST_1', top: 120, bottom: 130, test_type: null, fluid_type: null, kh_reported: null },
		{ name: 'DST_1', top: 140, bottom: 150, test_type: null, fluid_type: null, kh_reported: null }
	];

	const remaining = deletePerfRowsPreservingGroupDst(rows, [0]);
	assert.equal(remaining.length, 2);
	assert.equal(remaining[0].top, 120);
	assert.equal(remaining[0].kh_reported, 900);
	assert.equal(remaining[0].fluid_type, 'OIL');
	assert.equal(remaining[0].test_type, 'DST');
	assert.equal(remaining[1].kh_reported, null);
});
