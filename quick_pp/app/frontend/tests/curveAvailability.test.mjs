import assert from 'node:assert/strict';
import test from 'node:test';
import {
	ALL_MATRIX_CURVES,
	CURVE_GROUPS,
	CURVE_META,
	buildCurveCoverageCsv,
	coverageTierGlyph,
	formatCurveHeaderTitle,
	getCurveCellStatus
} from '../src/lib/utils/curveAvailability.ts';

test('includes CALI, DRHO, PEF, CGR, POTA, THOR, URAN with metadata and units', () => {
	for (const curve of ['CALI', 'DRHO', 'PEF', 'CGR', 'POTA', 'THOR', 'URAN']) {
		assert.ok(ALL_MATRIX_CURVES.includes(curve), `expected ${curve} in ALL_MATRIX_CURVES`);
		assert.ok(CURVE_META[curve], `expected metadata for ${curve}`);
		assert.ok(CURVE_META[curve].unit.length > 0, `expected unit for ${curve}`);
		assert.match(formatCurveHeaderTitle(curve), new RegExp(curve));
	}
	assert.equal(CURVE_GROUPS.length, 6);
});

test('getCurveCellStatus classifies coverage tiers without coercing nulls to zero', () => {
	const well = {
		well_id: 1,
		name: '2-5-1',
		uwi: 'UWI-1',
		min_depth: 1000,
		max_depth: 2000,
		depth_count: 1000,
		curves: ['GR', 'CALI', 'PEF', 'CGR'],
		curve_count: 4,
		zones: ['ZoneA'],
		formation_tops_count: 1,
		fluid_contacts_count: 0,
		pressure_tests_count: 0,
		core_samples_count: 0,
		core_poro_count: 0,
		core_perm_count: 0,
		formation_tops: [{ name: 'ZoneA', depth: 1200, base_depth: 1400 }],
		curve_coverage: {
			GR: { coverage_pct: 98.5, min_depth: 1000, max_depth: 2000, valid_count: 985, source: 'GR' },
			CALI: { coverage_pct: 72.0, min_depth: 1100, max_depth: 1820, valid_count: 720, source: 'HCAL' },
			PEF: { coverage_pct: 25.0, min_depth: 1350, max_depth: 1600, valid_count: 250, source: 'PEFZ' }
		}
	};

	const gr = getCurveCellStatus(well, 'GR', true);
	assert.equal(gr.tier, 'full');
	assert.equal(gr.coveragePct, 98.5);
	assert.equal(coverageTierGlyph(gr.tier), '●');

	const cali = getCurveCellStatus(well, 'CALI', true);
	assert.equal(cali.tier, 'partial');
	assert.equal(cali.source, 'HCAL');
	assert.equal(coverageTierGlyph(cali.tier), '◐');

	const pef = getCurveCellStatus(well, 'PEF', true);
	assert.equal(pef.tier, 'sparse');
	assert.equal(coverageTierGlyph(pef.tier), '◔');

	// Present without coverage_coverage entry keeps coveragePct null (not 0)
	const cgr = getCurveCellStatus(well, 'CGR', true);
	assert.equal(cgr.present, true);
	assert.equal(cgr.coveragePct, null);
	assert.equal(cgr.tier, 'full');

	// Missing curve
	const uran = getCurveCellStatus(well, 'URAN', false);
	assert.equal(uran.present, false);
	assert.equal(uran.coveragePct, null);
	assert.equal(uran.tier, 'missing');
	assert.equal(coverageTierGlyph(uran.tier), '○');

	// Zone-scoped overlap: PEF (1350..1600) overlaps ZoneA (1200..1400) by 50m / 200m = 25%
	const pefZone = getCurveCellStatus(well, 'PEF', true, 'ZoneA');
	assert.equal(pefZone.coveragePct, 25);
	assert.equal(pefZone.tier, 'sparse');
});

test('buildCurveCoverageCsv formats percentages and missing values cleanly', () => {
	const well = {
		well_id: 1,
		name: 'W-1',
		uwi: 'U1',
		min_depth: 1000,
		max_depth: 2000,
		depth_count: 100,
		curves: ['GR', 'CALI'],
		curve_count: 2,
		zones: [],
		formation_tops_count: 0,
		fluid_contacts_count: 0,
		pressure_tests_count: 0,
		core_samples_count: 0,
		core_poro_count: 0,
		core_perm_count: 0,
		curve_coverage: {
			GR: { coverage_pct: 95.2, min_depth: 1000, max_depth: 2000, valid_count: 95 }
		}
	};
	const rows = buildCurveCoverageCsv([well], ['GR', 'CALI', 'PEF'], (w, c) =>
		w.curves.includes(c)
	);
	assert.equal(rows.length, 1);
	assert.equal(rows[0].GR, '95.2%');
	assert.equal(rows[0].CALI, 'Present');
	assert.equal(rows[0].PEF, '0%');
});
