import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildRhobReconQcPlot,
	computeRhobReconQcSummary
} from '../src/lib/utils/rhobReconQc.ts';

function buildDataset() {
	const depths = [2000.0, 2000.5, 2001.0, 2001.5, 2002.0, 2002.5, 2003.0];
	// 0, 1, 2, 5: good hole; 3, 4: severe washout; 6: coal seam
	const curves = {
		DEPT: depths,
		CALI: [8.5, 8.6, 8.5, 14.0, 13.8, 8.5, 8.6],
		BS: [8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5],
		DCALI: [0.0, 0.1, 0.0, 5.5, 5.3, 0.0, 0.1],
		GR: [25, 45, 95, 30, 80, 35, 25],
		VSH_GR: [0.05, 0.25, 0.75, 0.1, 0.6, 0.15, 0.05],
		DTC: [85, 90, 96, 86, 94, 88, 120],
		RHOB: [2.25, 2.38, 2.55, 1.72, 1.8, 2.3, 1.45],
		RHOB_SYN: [2.26, 2.37, 2.54, 2.28, 2.48, 2.31, 2.2],
		RHOB_DEN_CORR: [2.25, 2.38, 2.55, 2.28, 2.48, 2.3, 1.45],
		DEN_CORR_FLAG: [0, 0, 0, 1, 1, 0, 0],
		NPHI: [0.26, 0.24, 0.34, 0.55, 0.56, 0.25, 0.48],
		NPHI_SYN: [0.265, 0.238, 0.335, 0.26, 0.32, 0.252, 0.24],
		NPHI_NEU_CORR: [0.26, 0.24, 0.34, 0.26, 0.32, 0.25, 0.48],
		NEU_CORR_FLAG: [0, 0, 0, 1, 1, 0, 0],
		BADHOLE: [0, 0, 0, 1, 1, 0, 1],
		COAL_FLAG: [0, 0, 0, 0, 0, 0, 1]
	};
	const params = {
		method: 'auto',
		methodUsed: 'multivariate',
		predictorsUsed: ['DTC', 'GR'],
		nphiMethodUsed: 'multivariate',
		nphiScope: 'severe_only',
		rhoMa: 2.65,
		rhoFl: 1.0,
		drySandPoint: [-0.02, 2.65],
		dryClayPoint: [0.33, 2.7],
		fluidPoint: [1.0, 1.0]
	};
	return { depths, curves, params, indices: [0, 1, 2, 3, 4, 5, 6] };
}

test('computeRhobReconQcSummary evaluates both RHOB and NPHI blind QC plus N-D vs GR consistency', () => {
	const { depths, curves, params, indices } = buildDataset();
	const summary = computeRhobReconQcSummary(curves, depths, indices, params);

	assert.equal(summary.hasReconstructed, true);
	assert.equal(summary.hasNphiReconstructed, true);
	assert.equal(summary.hasNphiSynthetic, true);
	assert.equal(summary.reconstructedCount, 2);
	assert.equal(summary.nphiReconstructedCount, 2);
	assert.ok(summary.goodHoleRmse !== null && summary.goodHoleRmse < 0.02);
	assert.ok(summary.goodHoleCcc !== null && summary.goodHoleCcc > 0.95);
	assert.ok(summary.goodHolePearsonR !== null && summary.goodHolePearsonR > 0.95);
	assert.ok(summary.goodHoleStd !== null && summary.goodHoleStd > 0);
	assert.ok(summary.nphiGoodHoleRmse !== null && summary.nphiGoodHoleRmse < 0.01);
	assert.ok(summary.nphiGoodHoleCcc !== null && summary.nphiGoodHoleCcc > 0.95);
	assert.ok(summary.meanDnphi !== null && summary.meanDnphi < -0.2);
	assert.ok(summary.vshDnVsGrMedianAbs !== null && summary.vshDnVsGrMedianAbs <= 0.12);

	const nphiCheck = summary.assertions.find((a) => a.id === 'nphi_gh_fidelity');
	const vshCheck = summary.assertions.find((a) => a.id === 'nd_vsh_consistency');
	assert.equal(nphiCheck?.status, 'pass');
	assert.equal(vshCheck?.status, 'pass');
	assert.equal(summary.failCount, 0);
});

test('buildRhobReconQcPlot builds 5-track depth view, 2D N-D recovery xplot, and NPHI parity/residuals', () => {
	const { depths, curves, params, indices } = buildDataset();

	// 1. Depth view includes Track 4 Neutron Porosity when NPHI recon is present
	const depthPlot = buildRhobReconQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'depth',
		impactTrack: 'phit',
		params
	});
	assert.equal(depthPlot.headerTracks.length, 5);
	assert.equal(depthPlot.headerTracks[3].key, 'nphi');
	assert.ok(depthPlot.traces.some((t) => t.name === 'NPHI_NEU_CORR (Badhole)'));
	assert.ok(depthPlot.layout.xaxis5);

	// 2. Depth view stays 4-track when NPHI recon/synthetic curves are absent
	const rhobOnlyCurves = { ...curves };
	delete rhobOnlyCurves.NPHI_NEU_CORR;
	delete rhobOnlyCurves.NPHI_SYN;
	delete rhobOnlyCurves.NEU_CORR_FLAG;
	const depthRhobOnly = buildRhobReconQcPlot({
		curves: rhobOnlyCurves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'depth',
		impactTrack: 'phit',
		params
	});
	assert.equal(depthRhobOnly.headerTracks.length, 4);
	assert.equal(depthRhobOnly.layout.xaxis5, undefined);

	// 3. 2D NPHI-RHOB Recovery crossplot view has triangle, good-hole cloud, vectors, raw & recon
	const xplot = buildRhobReconQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'xplot',
		impactTrack: 'phit',
		params
	});
	assert.ok(xplot.traces.some((t) => t.name === 'Matrix–Clay–Water Triangle'));
	assert.ok(xplot.traces.some((t) => t.name === 'Badhole Recovery Vectors'));
	assert.ok(xplot.traces.some((t) => String(t.name).startsWith('Raw Badhole')));
	assert.ok(xplot.traces.some((t) => String(t.name).startsWith('Reconstructed')));

	// 4. NPHI parity & residuals views use v/v scale and NPHI labels
	const nphiParity = buildRhobReconQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'parity',
		impactTrack: 'phit',
		curveMode: 'nphi',
		params
	});
	assert.match(String(nphiParity.layout.title.text), /NPHI_SYN/);
	assert.deepEqual(nphiParity.layout.xaxis.range, [-0.05, 0.6]);

	const nphiRes = buildRhobReconQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'residuals',
		impactTrack: 'phit',
		curveMode: 'nphi',
		params
	});
	assert.match(String(nphiRes.layout.xaxis.title.text), /ΔNPHI/);
});

test('buildRhobReconQcPlot connects badhole trace to k-1/k+1 anchors and adds boundary/coverage assertions', () => {
	const { depths, curves, params, indices } = buildDataset();
	// Mark index 4 as missing-data infill (flag == 2) while index 3 is badhole (flag == 1)
	const flaggedCurves = {
		...curves,
		DEN_CORR_FLAG: [0, 0, 0, 1, 2, 0, 0],
		NEU_CORR_FLAG: [0, 0, 0, 1, 2, 0, 0]
	};
	const summary = computeRhobReconQcSummary(flaggedCurves, depths, indices, params);
	assert.ok(summary.assertions.some((a) => a.id === 'boundary_continuity'));
	assert.ok(summary.assertions.some((a) => a.id === 'gap_coverage'));

	const depthPlot = buildRhobReconQcPlot({
		curves: flaggedCurves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'depth',
		impactTrack: 'phit',
		params
	});
	const rhobTrace = depthPlot.traces.find((t) => t.name === 'RHOB_DEN_CORR (Badhole)');
	assert.ok(rhobTrace);
	// Repaired run is indices 3..4 -> anchor vertices 2 and 5 must be connected with marker size 0
	assert.equal(rhobTrace.x[1], null);
	assert.equal(rhobTrace.x[2], curves.RHOB[2]);
	assert.equal(rhobTrace.x[3], curves.RHOB_DEN_CORR[3]);
	assert.equal(rhobTrace.x[4], curves.RHOB_DEN_CORR[4]);
	assert.equal(rhobTrace.x[5], curves.RHOB[5]);
	assert.equal(rhobTrace.x[6], null);
	assert.equal(rhobTrace.marker.size[2], 0);
	assert.equal(rhobTrace.marker.size[3], 4);
	assert.equal(rhobTrace.marker.symbol[3], 'circle');
	assert.equal(rhobTrace.marker.symbol[4], 'diamond');
	assert.equal(rhobTrace.marker.size[5], 0);
});

test('computeRhobReconQcSummary and buildRhobReconQcPlot support DTC and DTS QC + Vp/Vs bounds', () => {
	const { depths, curves, params, indices } = buildDataset();
	const sonicCurves = {
		...curves,
		DTC: [85, 90, 96, 195, 94, 88, 120],
		DTC_SYN: [85.5, 89.5, 95.8, 86.2, 93.8, 88.2, 92.0],
		DTC_CORR: [85, 90, 96, 86.2, 94, 88, 120],
		DTC_CORR_FLAG: [0, 0, 0, 1, 0, 0, 0],
		DTS: [152, 162, 174, 410, 420, 158, 220],
		DTS_SYN: [153, 161, 175, 155, 170, 159, 170],
		DTS_CORR: [152, 162, 174, 155, 170, 158, 220],
		DTS_CORR_FLAG: [0, 0, 0, 1, 1, 0, 0]
	};

	const summary = computeRhobReconQcSummary(sonicCurves, depths, indices, params);
	assert.equal(summary.hasDtcReconstructed, true);
	assert.equal(summary.hasDtsReconstructed, true);
	assert.equal(summary.dtcReconstructedCount, 1);
	assert.equal(summary.dtsReconstructedCount, 2);
	assert.equal(summary.vpVsInvalidAfterCount, 0);
	assert.ok(summary.dtcGoodHoleRmse !== null && summary.dtcGoodHoleRmse < 2.0);
	assert.ok(summary.dtsGoodHoleRmse !== null && summary.dtsGoodHoleRmse < 3.0);
	assert.equal(summary.assertions.find((a) => a.id === 'dtc_gh_fidelity')?.status, 'pass');
	assert.equal(summary.assertions.find((a) => a.id === 'dts_gh_fidelity')?.status, 'pass');
	assert.equal(summary.assertions.find((a) => a.id === 'dts_vpvs_bounds')?.status, 'pass');

	const dtcParity = buildRhobReconQcPlot({
		curves: sonicCurves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'parity',
		impactTrack: 'phit',
		curveMode: 'dtc',
		params
	});
	assert.match(String(dtcParity.layout.title.text), /DTC_SYN/);
	assert.deepEqual(dtcParity.layout.xaxis.range, [40, 180]);

	const dtsRes = buildRhobReconQcPlot({
		curves: sonicCurves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'residuals',
		impactTrack: 'phit',
		curveMode: 'dts',
		params
	});
	assert.match(String(dtsRes.layout.xaxis.title.text), /ΔDTS/);

	// Sonic Depth QC track group shows Borehole (+DRHO), GR, DTC, DTS, and Vp/Vs tracks
	const sonicWithDrho = {
		...sonicCurves,
		DRHO: [0.01, -0.02, 0.03, 0.22, 0.19, 0.01, 0.02]
	};
	const sonicDepth = buildRhobReconQcPlot({
		curves: sonicWithDrho,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'depth',
		depthTrackGroup: 'sonic',
		impactTrack: 'phit',
		params
	});
	assert.equal(sonicDepth.headerTracks.length, 5);
	assert.deepEqual(
		sonicDepth.headerTracks.map((t) => t.key),
		['borehole', 'gr', 'dtc', 'dts', 'sonic_impact']
	);
	assert.ok(sonicDepth.traces.some((t) => t.name === 'DTC_CORR (Badhole)'));
	assert.ok(sonicDepth.traces.some((t) => t.name === 'DTS_CORR (Badhole)'));
	assert.ok(sonicDepth.traces.some((t) => t.name === 'Vp/Vs (Reconstructed)'));
	assert.ok(sonicDepth.traces.some((t) => String(t.name).startsWith('DRHO')));

	// Nuclear Depth QC also overlays DTC_CORR on Track 2 and DRHO on Track 1
	const nucDepth = buildRhobReconQcPlot({
		curves: sonicWithDrho,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'depth',
		depthTrackGroup: 'nuclear',
		impactTrack: 'phit',
		params
	});
	assert.ok(nucDepth.traces.some((t) => t.name === 'DTC_CORR (Badhole)'));
	assert.ok(nucDepth.traces.some((t) => String(t.name).startsWith('DRHO')));
	assert.equal(summary.hasRawDtc, true);
	assert.equal(summary.hasRawDts, true);
});
