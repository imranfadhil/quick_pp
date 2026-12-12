import test from 'node:test';
import assert from 'node:assert/strict';
import {
	applyAnchoredPaste,
	applyFillOperation,
	applyRangeClear,
	classifyIntervalOverlay,
	computeSelectionStats,
	isColumnEditable,
	serializeRangeToTsv,
	sortRowIndices
} from '../src/lib/utils/dataGrid.ts';

const SAMPLE_COLS = [
	{ key: 'name', label: 'Section', editable: true },
	{ key: 'top', label: 'Top', unit: 'm', numeric: true, editable: true },
	{ key: 'mud_type', label: 'Mud', editable: true },
	{ key: 'salinity', label: 'Salinity', unit: 'ppm', numeric: true, editable: true },
	{ key: 'computed', label: 'Computed', numeric: true, editable: false }
];

test('isColumnEditable honors explicit editable=false even on editable grids', () => {
	assert.equal(isColumnEditable(SAMPLE_COLS[0], true), true);
	assert.equal(isColumnEditable(SAMPLE_COLS[4], true), false);
	assert.equal(isColumnEditable(SAMPLE_COLS[4], false), false);
	assert.equal(isColumnEditable({ key: 'b', label: 'B', boolean: true, editable: true }, true), false);
	assert.equal(isColumnEditable({ key: 'b', label: 'B', boolean: true, editable: true }, true, true), true);
	assert.equal(isColumnEditable({ key: 'b', label: 'B', boolean: true, editable: false }, true, true), false);
});

test('serializeRangeToTsv copies only selected range and converts depth units', () => {
	const rows = [
		{ name: 'S1', top: 100, mud_type: 'WBM', salinity: 30000, computed: 1.5 },
		{ name: 'S2', top: 200, mud_type: 'OBM', salinity: 50000, computed: 2.5 }
	];
	const tsv = serializeRangeToTsv(
		rows,
		SAMPLE_COLS,
		{ minRow: 0, maxRow: 1, minCol: 2, maxCol: 3 },
		'm',
		false
	);
	assert.equal(tsv, 'WBM\t30000\nOBM\t50000');

	const withHeaders = serializeRangeToTsv(
		rows,
		SAMPLE_COLS,
		{ minRow: 0, maxRow: 0, minCol: 1, maxCol: 2 },
		'ft',
		true
	);
	const lines = withHeaders.split('\n');
	assert.equal(lines[0], 'Top\tMud');
	assert.ok(Math.abs(Number(lines[1].split('\t')[0]) - 328.0839895) < 1e-4);
	assert.equal(lines[1].split('\t')[1], 'WBM');
});

test('applyAnchoredPaste supports single-value range fill, 2D anchored block, and read-only column protection', () => {
	const rows = [
		{ name: 'S1', top: 100, mud_type: 'WBM', salinity: 30000, computed: 1.5 },
		{ name: 'S2', top: 200, mud_type: 'WBM', salinity: 30000, computed: 2.5 },
		{ name: 'S3', top: 300, mud_type: 'WBM', salinity: 30000, computed: 3.5 }
	];

	// 1x1 paste into multi-cell selection fills all selected editable cells
	const fillRes = applyAnchoredPaste({
		rows,
		columns: SAMPLE_COLS,
		matrix: [['45,000']],
		anchor: { row: 0, col: 3 },
		selection: { minRow: 0, maxRow: 2, minCol: 3, maxCol: 3 },
		gridEditable: true,
		depthUnit: 'm'
	});
	assert.equal(fillRes.mode, 'in-place');
	assert.deepEqual(
		fillRes.nextRows.map((r) => r.salinity),
		[45000, 45000, 45000]
	);
	assert.equal(fillRes.changes.length, 3);

	// 2D block anchored at row 1, col 2 — attempts to spill into col 4 (editable: false), which must be ignored
	const blockRes = applyAnchoredPaste({
		rows,
		columns: SAMPLE_COLS,
		matrix: [
			['OBM', '60000', '999'],
			['SBM', '70000', '888'],
			['WBM', '80000', '777']
		],
		anchor: { row: 1, col: 2 },
		selection: { minRow: 1, maxRow: 1, minCol: 2, maxCol: 2 },
		gridEditable: true,
		depthUnit: 'm'
	});
	assert.equal(blockRes.mode, 'in-place');
	assert.equal(blockRes.nextRows.length, 4); // Auto-appended 1 overflow row
	assert.equal(blockRes.nextRows[1].mud_type, 'OBM');
	assert.equal(blockRes.nextRows[1].salinity, 60000);
	assert.equal(blockRes.nextRows[1].computed, 2.5); // Read-only column untouched!
	assert.equal(blockRes.nextRows[3].mud_type, 'WBM');
	assert.equal(blockRes.nextRows[3].salinity, 80000);
});

test('applyAnchoredPaste with matching headers uses full-table append mode', () => {
	const rows = [{ name: 'S1', top: 100, mud_type: 'WBM', salinity: 30000, computed: 1.5 }];
	const res = applyAnchoredPaste({
		rows,
		columns: SAMPLE_COLS,
		matrix: [
			['Section', 'Top', 'Mud', 'Salinity'],
			['S2', '250', 'OBM', '55000']
		],
		anchor: { row: 0, col: 0 },
		selection: { minRow: 0, maxRow: 0, minCol: 0, maxCol: 0 },
		gridEditable: true,
		depthUnit: 'm'
	});
	assert.equal(res.mode, 'append-rows');
	assert.equal(res.appendedRows.length, 1);
	assert.equal(res.appendedRows[0].name, 'S2');
	assert.equal(res.appendedRows[0].salinity, 55000);
});

test('applyFillOperation copies constant values and extrapolates arithmetic numeric series', () => {
	const rows = [
		{ name: 'S1', top: 100, mud_type: 'WBM', salinity: 10000, computed: 1 },
		{ name: 'S2', top: 200, mud_type: 'OBM', salinity: 20000, computed: 2 },
		{ name: 'S3', top: null, mud_type: '', salinity: null, computed: 3 },
		{ name: 'S4', top: null, mud_type: '', salinity: null, computed: 4 }
	];

	// Linear numeric extrapolation down from rows 0..1 to rows 0..3 on col 1 & 3
	const seriesRes = applyFillOperation({
		rows,
		columns: SAMPLE_COLS,
		source: { minRow: 0, maxRow: 1, minCol: 1, maxCol: 3 },
		target: { minRow: 0, maxRow: 3, minCol: 1, maxCol: 3 },
		gridEditable: true
	});
	assert.equal(seriesRes.nextRows[2].top, 300);
	assert.equal(seriesRes.nextRows[3].top, 400);
	assert.equal(seriesRes.nextRows[2].salinity, 30000);
	assert.equal(seriesRes.nextRows[3].salinity, 40000);
	// Text column tiles cleanly
	assert.equal(seriesRes.nextRows[2].mud_type, 'WBM');
	assert.equal(seriesRes.nextRows[3].mud_type, 'OBM');

	// Single-cell constant fill down (Ctrl+D style)
	const constRes = applyFillOperation({
		rows,
		columns: SAMPLE_COLS,
		source: { minRow: 0, maxRow: 0, minCol: 2, maxCol: 2 },
		target: { minRow: 0, maxRow: 3, minCol: 2, maxCol: 2 },
		gridEditable: true
	});
	assert.deepEqual(
		constRes.nextRows.map((r) => r.mud_type),
		['WBM', 'WBM', 'WBM', 'WBM']
	);
});

test('applyRangeClear clears editable cells without touching read-only columns', () => {
	const rows = [
		{ name: 'S1', top: 100, mud_type: 'WBM', salinity: 30000, computed: 9.9 }
	];
	const res = applyRangeClear({
		rows,
		columns: SAMPLE_COLS,
		range: { minRow: 0, maxRow: 0, minCol: 2, maxCol: 4 },
		gridEditable: true
	});
	assert.equal(res.nextRows[0].mud_type, '');
	assert.equal(res.nextRows[0].salinity, null);
	assert.equal(res.nextRows[0].computed, 9.9);
	assert.equal(res.changes.length, 2);
});

test('computeSelectionStats aggregates numeric values in display units', () => {
	const rows = [
		{ name: 'S1', top: 100, mud_type: 'WBM', salinity: 10000, computed: 1 },
		{ name: 'S2', top: 200, mud_type: 'OBM', salinity: 30000, computed: 2 },
		{ name: 'S3', top: 300, mud_type: '', salinity: null, computed: 3 }
	];
	const stats = computeSelectionStats(
		rows,
		SAMPLE_COLS,
		{ minRow: 0, maxRow: 2, minCol: 3, maxCol: 3 },
		'm'
	);
	assert.equal(stats.totalCells, 3);
	assert.equal(stats.nonEmptyCount, 2);
	assert.equal(stats.numericCount, 2);
	assert.equal(stats.sum, 40000);
	assert.equal(stats.avg, 20000);
	assert.equal(stats.min, 10000);
	assert.equal(stats.max, 30000);
});

test('sortRowIndices sorts numerically and keeps empty values at the bottom', () => {
	const rows = [
		{ name: 'B', top: 300, mud_type: 'WBM', salinity: null },
		{ name: 'A', top: 100, mud_type: 'OBM', salinity: 50000 },
		{ name: 'C', top: 200, mud_type: 'WBM', salinity: 20000 }
	];
	assert.deepEqual(
		sortRowIndices(rows, SAMPLE_COLS, { key: 'salinity', dir: 'asc' }, 'm'),
		[2, 1, 0]
	);
	assert.deepEqual(
		sortRowIndices(rows, SAMPLE_COLS, { key: 'salinity', dir: 'desc' }, 'm'),
		[1, 2, 0]
	);
});

test('classifyIntervalOverlay switches enclosing/wide intervals to edge-bracket-only mode', () => {
	// Hole section 11022-12298 enclosing visible viewport 11500-11850
	const enclosing = classifyIntervalOverlay(11022, 12298, 11500, 11850);
	assert.ok(enclosing);
	assert.equal(enclosing.status, 'in-view');
	assert.equal(enclosing.topInView, false);
	assert.equal(enclosing.bottomInView, false);
	assert.equal(enclosing.useEdgeBracketOnly, true);

	// Narrow perf interval 11600-11640 inside 11500-11850 keeps full highlight band
	const narrow = classifyIntervalOverlay(11600, 11640, 11500, 11850);
	assert.ok(narrow);
	assert.equal(narrow.status, 'in-view');
	assert.equal(narrow.topInView, true);
	assert.equal(narrow.bottomInView, true);
	assert.equal(narrow.useEdgeBracketOnly, false);

	// Interval entirely above viewport
	const above = classifyIntervalOverlay(9000, 10000, 11500, 11850);
	assert.equal(above?.status, 'above');
});
