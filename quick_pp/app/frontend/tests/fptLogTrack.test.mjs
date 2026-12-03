import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'vite';

const vite = await createServer({
	root: process.cwd(),
	logLevel: 'error',
	server: { middlewareMode: true }
});

test.after(async () => {
	await vite.close();
});

test('getTrackLayout places FPT track right next to PERM with non-overlapping domains spanning 0..1', async () => {
	const { getTrackLayout, TRACK_LAYOUT } = await vite.ssrLoadModule('/src/lib/utils/trackLayout.ts');

	const off = getTrackLayout(false);
	assert.equal(off.fpt, null);
	assert.deepEqual(off.perm.domain, TRACK_LAYOUT.perm.domain);

	const on = getTrackLayout(true);
	assert.ok(on.fpt);
	const ordered = [on.gr, on.res, on.porLogs, on.litho, on.porosity, on.perm, on.fpt, on.drt, on.sat];
	assert.equal(ordered[0].domain[0], 0);
	assert.equal(ordered[ordered.length - 1].domain[1], 1);
	for (let i = 0; i < ordered.length; i++) {
		assert.ok(ordered[i].domain[1] > ordered[i].domain[0]);
		if (i > 0) {
			assert.ok(
				ordered[i].domain[0] > ordered[i - 1].domain[1],
				`track ${i} overlaps previous track`
			);
		}
	}
	// FPT sits directly between perm and drt
	assert.ok(on.fpt.left > on.perm.left + on.perm.width);
	assert.ok(on.fpt.left + on.fpt.width < on.drt.left);
});

test('buildFptTrackPlotItems renders trajectory-mapped curves, full-width contacts, and log-vs-FPT mismatch halos', async () => {
	const { buildFptTrackPlotItems, lookupFptAtCursorDepth } = await vite.ssrLoadModule(
		'/src/lib/utils/fptLogTrack.ts'
	);

	// Deviated well: TVDSS = 0.8 * MD + 200
	const mdToTvdss = (md) => 0.8 * md + 200;
	const tvdssToMd = (z) => (z - 200) / 0.8;

	const res = {
		points: [
			{
				id: 1,
				well_name: 'W-1',
				md: 1000,
				tvdss: 1000,
				tvdss_source: 'computed',
				pressure: 2050,
				mobility: 20,
				permeability: null,
				temperature: null,
				fluid_type: 'OIL',
				test_quality: 'VALID',
				fluid_type_stored: 'OIL',
				test_quality_stored: 'VALID',
				zone: 'Sand-A',
				zone_group: 'System 1',
				zone_source: 'stored',
				remarks: '',
				tvdss_display: 1000,
				pressure_display: 2050,
				excess_pressure: 25,
				used_in_fit: true
			},
			{
				id: 2,
				well_name: 'W-1',
				md: 1050,
				tvdss: 1040,
				tvdss_source: 'computed',
				pressure: 2100,
				mobility: 35,
				permeability: null,
				temperature: null,
				fluid_type: 'WATER',
				test_quality: 'VALID',
				fluid_type_stored: 'WATER',
				test_quality_stored: 'VALID',
				zone: 'Sand-A',
				zone_group: 'System 1',
				zone_source: 'stored',
				remarks: '',
				tvdss_display: 1040,
				pressure_display: 2100,
				excess_pressure: 0,
				used_in_fit: true
			}
		],
		gradients: {},
		contacts: {},
		plot_lines: {},
		reference: { gradient: 1.45, density_gcc: 1.02, datum_tvdss: 1040, datum_pressure: 2100 },
		shared_reference: {
			gradient: 1.45,
			density_gcc: 1.02,
			datum_tvdss: 1040,
			datum_pressure: 2100,
			source_group: 'System 1'
		},
		excess_reference_mode: 'shared',
		units: { pressure: 'psi', depth: 'm', gradient: 'psi/m' },
		warnings: [],
		n_points: 2,
		n_missing_tvdss: 0,
		by_zone: {
			'System 1': {
				gradients: {
					OIL: {
						fluid_type: 'OIL',
						gradient: 1.08,
						intercept: 970,
						density_gcc: 0.76,
						r_squared: 0.99,
						std_err_gradient: 0.01,
						std_err_intercept: 1,
						n_points: 3,
						tvdss_range: [990, 1020],
						method: 'ols',
						gradient_unit: 'psi/m',
						warnings: []
					},
					WATER: {
						fluid_type: 'WATER',
						gradient: 1.45,
						intercept: 592,
						density_gcc: 1.02,
						r_squared: 0.99,
						std_err_gradient: 0.01,
						std_err_intercept: 1,
						n_points: 3,
						tvdss_range: [1030, 1060],
						method: 'ols',
						gradient_unit: 'psi/m',
						warnings: []
					}
				},
				contacts: {
					OWC: {
						contact_type: 'OWC',
						label: 'OWC / FWL',
						tvdss_p10: 1018,
						tvdss_p50: 1021.6,
						tvdss_p90: 1025,
						tvdss_p50_m: 1021.6,
						tvdss_p10_m: 1018,
						tvdss_p90_m: 1025,
						tvdss_deterministic: 1021.6,
						std_tvdss: 2.5,
						pressure_at_contact: 2073,
						upper_fluid: 'OIL',
						lower_fluid: 'WATER',
						upper_density_gcc: 0.76,
						lower_density_gcc: 1.02,
						warnings: []
					}
				},
				plot_lines: {
					OIL: [
						[2039, 990],
						[2073, 1022]
					],
					WATER: [
						[2073, 1022],
						[2129, 1060]
					]
				},
				reference: { gradient: 1.45, density_gcc: 1.02, datum_tvdss: 1040, datum_pressure: 2100 },
				warnings: [],
				n_points: 2
			}
		}
	};

	// Log curves say WATER at MD=1000 (mismatch with FPT OIL!) and WATER at MD=1050 (match)
	const logDepths = [1000, 1050];
	const logCurves = {
		GAS_FLAG: [0, 0],
		OIL_FLAG: [0, 0],
		SWT: [0.9, 0.95]
	};

	const built = buildFptTrackPlotItems({
		res,
		mode: 'excess',
		depthIndex: 'MD',
		visibleDepthRangeM: [980, 1080],
		fptDomain: [0.719, 0.837],
		activeWellName: 'W-1',
		scope: 'well',
		showFullWidthContacts: true,
		showHydrostatic: false,
		hydrostaticDensity: 1.03,
		mdToTvdss,
		tvdssToMd,
		formatDepth: (d) => `${d.toFixed(1)} m`,
		logDepths,
		logCurves
	});

	// Mismatch detected at MD=1000 (FPT=OIL vs Log=WATER)
	assert.equal(built.mismatchCount, 1);

	// Full-width contact line + P10-P90 band span x0=0..x1=1 across all tracks
	const fullWidthLine = built.shapes.find(
		(s) => s.type === 'line' && s.xref === 'paper' && s.x0 === 0 && s.x1 === 1
	);
	const fullWidthBand = built.shapes.find(
		(s) => s.type === 'rect' && s.xref === 'paper' && s.x0 === 0 && s.x1 === 1
	);
	assert.ok(fullWidthLine, 'expected full-width contact line');
	assert.ok(fullWidthBand, 'expected full-width P10-P90 band');
	assert.ok(Math.abs(fullWidthLine.y0 - tvdssToMd(1021.6)) < 0.05);

	// MD mode samples multi-point trajectory curve for gradient lines
	const oilLine = built.traces.find((t) => t.mode === 'lines' && String(t.name).includes('OIL'));
	assert.ok(oilLine && oilLine.y.length > 10, 'expected trajectory-sampled MD curve');

	// Inline density callouts + contact annotation present
	assert.ok(built.annotations.some((a) => String(a.text).includes('O 0.76')));
	assert.ok(built.annotations.some((a) => String(a.text).includes('OWC / FWL')));

	// Cursor lookup finds nearest station and flags mismatch
	const hit = lookupFptAtCursorDepth(1001, res, 'MD', 'W-1', mdToTvdss, tvdssToMd, 'WATER');
	assert.ok(hit);
	assert.equal(hit.point.id, 1);
	assert.equal(hit.mismatch, true);
});
