import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'vite';

const vite = await createServer({
	root: process.cwd(),
	logLevel: 'error',
	server: { middlewareMode: true, hmr: false }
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
					FWL: {
						contact_type: 'FWL',
						fluid_pair: 'OIL_WATER',
						label: 'FWL',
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
						is_bracketed: false,
						is_extrapolated: true,
						warnings: []
					}
				},
				log_reconciliation: {
					status: 'WATER_ABOVE_FWL',
					fwl_tvdss: 1021.6,
					fwl_tvdss_m: 1021.6,
					gdt_tvdss: null,
					gdt_tvdss_m: null,
					odt_tvdss: 1000,
					odt_tvdss_m: 1000,
					wut_tvdss: 1010,
					wut_tvdss_m: 1010,
					water_above_fwl: 11.6,
					implied_buoyancy_pressure: 4.3,
					hc_below_fwl: null,
					depth_unit: 'm',
					pressure_unit: 'psi',
					warnings: []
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

	// Extrapolated FWL uses dotted line style and displays FWL + extrap/reconciliation cue (never OWC / FWL)
	assert.equal(fullWidthLine.line.dash, 'dot');

	// Inline density callouts + contact annotation present
	assert.ok(built.annotations.some((a) => String(a.text).includes('O 0.76')));
	assert.ok(built.annotations.some((a) => String(a.text).includes('FWL')));
	assert.ok(!built.annotations.some((a) => String(a.text).includes('OWC / FWL')));
	assert.ok(built.annotations.some((a) => String(a.text).includes('extrap.')));
	assert.ok(built.annotations.some((a) => String(a.text).includes('⚠ WUT 1010.0 m')));
	assert.ok(!built.annotations.some((a) => String(a.text).includes('above FWL')));

	// Cursor lookup finds nearest station and flags mismatch
	const hit = lookupFptAtCursorDepth(1001, res, 'MD', 'W-1', mdToTvdss, tvdssToMd, 'WATER');
	assert.ok(hit);
	assert.equal(hit.point.id, 1);
	assert.equal(hit.mismatch, true);
});

test('active-zone depth spans, interval overlap, and curve visibility respect active filter', async () => {
	const {
		buildActiveDepthSpans,
		isIntervalInActiveFilter,
		hasCurveDataInIndices
	} = await vite.ssrLoadModule('/src/lib/utils/trackLayout.ts');

	const depths = [1000, 1010, 1020, 1030, 1040, 1050, 1060];
	// Two non-contiguous active zones: [1000..1010] and [1050..1060]
	const visibleIndices = [0, 1, 5, 6];
	const spans = buildActiveDepthSpans(depths, visibleIndices);
	assert.deepEqual(spans, [
		[1000, 1010],
		[1050, 1060]
	]);

	const isDepthInActiveFilter = (d) => (d >= 1000 && d <= 1010) || (d >= 1050 && d <= 1060);
	const opts = { hasActiveFilter: true, isDepthInActiveFilter, activeMdSpans: spans };

	// Interval strictly in inactive middle zone [1020..1040] -> false
	assert.equal(isIntervalInActiveFilter(1020, 1040, opts), false);
	// Interval inside first active zone -> true
	assert.equal(isIntervalInActiveFilter(1002, 1008, opts), true);
	// Long interval spanning across an active zone (endpoints outside) -> true
	assert.equal(isIntervalInActiveFilter(1045, 1070, opts), true);

	const curves = {
		DTC: [null, null, 85, 86, 87, null, null], // only in inactive zone
		PEF: [3.1, null, null, null, null, null, null], // present in active zone 1
		CALI: [null, null, null, null, null, 8.5, null] // present in active zone 2
	};
	assert.equal(hasCurveDataInIndices(curves, ['DTC'], visibleIndices, true, (v) => v > 0), false);
	assert.equal(hasCurveDataInIndices(curves, ['DTC'], [0, 1, 2, 3, 4, 5, 6], false, (v) => v > 0), true);
	assert.equal(hasCurveDataInIndices(curves, ['PEF'], visibleIndices, true, (v) => v >= 0), true);
	assert.equal(hasCurveDataInIndices(curves, ['CALI'], visibleIndices, true), true);
	// Active filter with zero matching rows -> false
	assert.equal(hasCurveDataInIndices(curves, ['PEF'], [], true), false);
});

test('FPT active-zone visibility hides track when stations are in inactive zone, handles Field TVDSS & projected contacts', async () => {
	const {
		buildFptContactPlotItems,
		hasWellPressureTestInActiveFilter,
		hasFptOverlayDataInActiveFilter,
		isFptContactInActiveFilter
	} = await vite.ssrLoadModule('/src/lib/utils/fptLogTrack.ts');

	// Deviated well: TVDSS = 0.8 * MD + 200 (so MD 1000..1100 -> TVDSS 1000..1080; MD 1200..1300 -> TVDSS 1160..1240)
	const mdToTvdss = (md) => 0.8 * md + 200;
	const tvdssToMd = (z) => (z - 200) / 0.8;

	const rawTests = [
		{ depth: 1020, pressure: 2050, zone: 'Zone-A' },
		{ depth: 1060, pressure: 2100, zone: 'Zone-A' }
	];

	// Active zone = Zone-B (MD 1200..1300, TVDSS 1160..1240)
	const zoneBFilter = {
		hasActiveFilter: true,
		selectedZones: ['Zone-B'],
		hasDepthFilter: false,
		isDepthInActiveFilter: (md) => md >= 1200 && md <= 1300,
		activeTvdssSpans: [[mdToTvdss(1200), mdToTvdss(1300)]],
		tvdssToMd
	};

	// Raw well FPT stations are only in Zone-A -> hidden in Zone-B
	assert.equal(hasWellPressureTestInActiveFilter(rawTests, zoneBFilter), false);

	// Active zone = Zone-A (MD 1000..1100) -> visible
	const zoneAFilter = {
		hasActiveFilter: true,
		selectedZones: ['Zone-A'],
		hasDepthFilter: false,
		isDepthInActiveFilter: (md) => md >= 1000 && md <= 1100,
		activeTvdssSpans: [[mdToTvdss(1000), mdToTvdss(1100)]],
		tvdssToMd
	};
	assert.equal(hasWellPressureTestInActiveFilter(rawTests, zoneAFilter), true);

	// Overlay result: W-1 has stations in Zone-A (TVDSS 1016, 1048),
	// offset well W-2 has a VALID station at TVDSS 1200 (different MD=1500 in W-2),
	// and a projected OWC contact lands at TVDSS 1190 (inside Zone-B).
	const overlayRes = {
		points: [
			{
				id: 1,
				well_name: 'W-1',
				md: 1020,
				tvdss: 1016,
				fluid_type: 'OIL',
				test_quality: 'VALID',
				zone: 'Zone-A'
			},
			{
				id: 2,
				well_name: 'W-2',
				md: 1500,
				tvdss: 1200,
				fluid_type: 'WATER',
				test_quality: 'VALID',
				zone: 'Zone-B'
			}
		],
		contacts: {
			FWL: {
				contact_type: 'FWL',
				fluid_pair: 'OIL_WATER',
				label: 'FWL',
				tvdss_p10_m: 1185,
				tvdss_p50_m: 1190,
				tvdss_p90_m: 1195,
				upper_fluid: 'OIL',
				lower_fluid: 'WATER'
			}
		},
		by_zone: {}
	};

	// In Well scope on Zone-B: no stations in Zone-B, but projected OWC contact DOES intersect Zone-B
	const wellScopeB = hasFptOverlayDataInActiveFilter(overlayRes, {
		...zoneBFilter,
		scope: 'well',
		activeWellName: 'W-1'
	});
	assert.equal(wellScopeB.hasStations, false);
	assert.equal(wellScopeB.hasContacts, true);

	// In Field scope on Zone-B: offset well W-2 station matches via TVDSS=1200 (not offset MD=1500!)
	const fieldScopeB = hasFptOverlayDataInActiveFilter(overlayRes, {
		...zoneBFilter,
		scope: 'field',
		activeWellName: 'W-1'
	});
	assert.equal(fieldScopeB.hasStations, true);
	assert.equal(fieldScopeB.hasContacts, true);

	// In Zone-A: OWC at TVDSS 1190 does NOT intersect Zone-A (TVDSS 1000..1080)
	const wellScopeA = hasFptOverlayDataInActiveFilter(overlayRes, {
		...zoneAFilter,
		scope: 'well',
		activeWellName: 'W-1'
	});
	assert.equal(wellScopeA.hasStations, true);
	assert.equal(wellScopeA.hasContacts, false);

	// Standalone contact builder renders only contacts intersecting Zone-B anchored at right edge
	const standaloneB = buildFptContactPlotItems({
		res: overlayRes,
		depthIndex: 'MD',
		labelX: 0.998,
		tvdssToMd,
		formatDepth: (d) => `${d.toFixed(1)} m`,
		filterContact: (c) => isFptContactInActiveFilter(c, zoneBFilter)
	});
	assert.equal(standaloneB.shapes.length, 2); // P10-P90 band + P50 line
	assert.equal(standaloneB.annotations.length, 1);
	assert.equal(standaloneB.annotations[0].x, 0.998);

	const standaloneA = buildFptContactPlotItems({
		res: overlayRes,
		depthIndex: 'MD',
		labelX: 0.998,
		tvdssToMd,
		formatDepth: (d) => `${d.toFixed(1)} m`,
		filterContact: (c) => isFptContactInActiveFilter(c, zoneAFilter)
	});
	assert.equal(standaloneA.shapes.length, 0);
	assert.equal(standaloneA.annotations.length, 0);
});

test('buildFptTrackPlotItems pins P <= 0 tight stations to left edge without distorting xRange', async () => {
	const { buildFptTrackPlotItems } = await vite.ssrLoadModule('/src/lib/utils/fptLogTrack.ts');

	const res = {
		points: [
			{
				id: 1,
				well_name: 'W-1',
				md: 1000,
				tvdss: 1000,
				tvdss_source: 'computed',
				pressure: 5350,
				mobility: 20,
				permeability: null,
				temperature: null,
				fluid_type: 'OIL',
				test_quality: 'VALID',
				fluid_type_stored: 'OIL',
				test_quality_stored: 'VALID',
				zone: 'Sand-A',
				zone_group: 'Sand-A',
				zone_source: 'stored',
				remarks: '',
				tvdss_display: 1000,
				pressure_display: 5350,
				excess_pressure: 10,
				used_in_fit: true
			},
			{
				id: 2,
				well_name: 'W-1',
				md: 1020,
				tvdss: 1020,
				tvdss_source: 'computed',
				pressure: 0,
				mobility: null,
				permeability: null,
				temperature: null,
				fluid_type: 'UNASSIGNED',
				test_quality: 'TIGHT',
				fluid_type_stored: 'UNASSIGNED',
				test_quality_stored: 'TIGHT',
				zone: 'Sand-A',
				zone_group: 'Sand-A',
				zone_source: 'stored',
				remarks: 'Dry test',
				tvdss_display: 1020,
				pressure_display: 0,
				excess_pressure: null,
				used_in_fit: false
			}
		],
		gradients: {},
		contacts: {},
		plot_lines: {},
		reference: { gradient: 1.45, density_gcc: 1.02, datum_tvdss: 1000, datum_pressure: 5340 },
		units: { pressure: 'psi', depth: 'm', gradient: 'psi/m' },
		warnings: [],
		n_points: 2,
		n_missing_tvdss: 0
	};

	const out = buildFptTrackPlotItems({
		res,
		mode: 'pressure',
		depthIndex: 'TVDSS',
		visibleDepthRangeM: [980, 1050],
		fptDomain: [0.6, 0.75],
		activeWellName: 'W-1',
		scope: 'well',
		showFullWidthContacts: false,
		showHydrostatic: false,
		hydrostaticDensity: 1.03,
		mdToTvdss: (m) => m,
		tvdssToMd: (z) => z,
		formatDepth: (d) => `${d.toFixed(1)} m`,
		logDepths: [],
		logCurves: {}
	});

	assert.ok(out.xRange[0] >= 5000, `Tight 0 psi point must not stretch xRange, got ${out.xRange}`);
	const tightTrace = out.traces.find((t) => t.name === 'FPT Tight / No Pressure');
	assert.ok(tightTrace, 'Expected FPT Tight / No Pressure trace');
	assert.equal(tightTrace.y.length, 1);
	assert.equal(tightTrace.y[0], 1020);
	assert.ok(tightTrace.x[0] >= out.xRange[0] && tightTrace.x[0] <= out.xRange[1]);
});

