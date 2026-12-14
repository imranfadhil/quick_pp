import assert from 'node:assert/strict';
import test from 'node:test';
import { buildImputationQcPlot, summarizeImputationQc } from '../src/lib/utils/imputationQc.ts';

function makeSampleData() {
	const depths = [3000, 3000.5, 3001, 3001.5, 3002, 3002.5, 3003, 3003.5];
	const curves = {
		DEPTH: depths,
		GR: [35, 42, 65, 80, 75, 50, 40, 38],
		RHOB: [2.45, 2.48, Number.NaN, Number.NaN, 2.52, 2.5, 2.46, 2.44],
		RHOB_IMP: [2.45, 2.48, 2.5, 2.51, 2.52, 2.5, 2.46, 2.44],
		RHOB_IMP_FLAG: [0, 0, 1, 1, 0, 0, 0, 0],
		RHOB_IMP_SYN: [2.44, 2.49, 2.5, 2.51, 2.53, 2.49, 2.47, 2.45],
		NPHI: [0.22, 0.21, Number.NaN, Number.NaN, 0.2, 0.19, 0.21, 0.22],
		NPHI_IMP: [0.22, 0.21, 0.205, 0.202, 0.2, 0.19, 0.21, 0.22],
		NPHI_IMP_FLAG: [0, 0, 1, 1, 0, 0, 0, 0],
		NPHI_IMP_SYN: [0.225, 0.208, 0.205, 0.202, 0.198, 0.192, 0.212, 0.218],
		BADHOLE: [0, 0, 0, 0, 0, 0, 1, 1]
	};
	return { depths, curves, indices: depths.map((_, i) => i) };
}

test('imputation depth QC uses sticky track headers, fixed x scales, and drag pan', () => {
	const { depths, curves, indices } = makeSampleData();
	const plot = buildImputationQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'ft',
		viewMode: 'depth',
		selectedTarget: 'RHOB',
		showSyn: true,
		summaries: [
			{
				well_name: 'W1',
				curve: 'RHOB',
				target_curve: 'RHOB_IMP',
				flag_curve: 'RHOB_IMP_FLAG',
				filled: 2,
				remaining: 0,
				max_edge_step: 0.032,
				edge_qc_status: 'ok',
				cv_metrics: { n_eval: 6, rmse: 0.015, mae: 0.012, bias: 0.001, r2: 0.89, ccc: 0.91 }
			}
		],
		activeWellId: 'W1'
	});

	assert.equal(plot.layout.dragmode, 'pan');
	assert.equal(plot.layout.showlegend, false);
	assert.deepEqual(plot.layout.margin, { l: 62, r: 12, t: 6, b: 24 });

	// Depth axis is inverted (depth increasing downward) and interactive
	assert.equal(plot.layout.yaxis.fixedrange, false);
	assert.equal(plot.layout.yaxis.zeroline, false);
	assert.ok(plot.layout.yaxis.range[0] > plot.layout.yaxis.range[1]);

	// All x-axes have fixed petrophysical scales & no zeroline clutter
	assert.equal(plot.layout.xaxis.fixedrange, true);
	assert.deepEqual(plot.layout.xaxis.range, [0, 150]);
	assert.equal(plot.layout.xaxis.zeroline, false);
	assert.equal(plot.layout.xaxis.side, 'bottom');

	assert.equal(plot.layout.xaxis2.fixedrange, true);
	assert.deepEqual(plot.layout.xaxis2.range, [1.85, 2.95]);
	assert.equal(plot.layout.xaxis2.zeroline, false);

	assert.equal(plot.layout.xaxis3.fixedrange, true);
	assert.deepEqual(plot.layout.xaxis3.range, [0.45, -0.15]);
	assert.equal(plot.layout.xaxis3.zeroline, false);

	// Sticky track headers match domains and real trace names
	assert.equal(plot.headerTracks.length, 3);
	assert.deepEqual(plot.headerTracks[0].domain, plot.layout.xaxis.domain);
	assert.deepEqual(plot.headerTracks[1].domain, plot.layout.xaxis2.domain);
	assert.deepEqual(plot.headerTracks[2].domain, plot.layout.xaxis3.domain);
	assert.equal(plot.headerTracks[2].reversed, true);

	const traceNames = new Set(plot.traces.map((t) => t.name));
	for (const track of plot.headerTracks) {
		for (const item of track.items) {
			assert.ok(traceNames.has(item.traceName), `Missing trace for header item ${item.traceName}`);
		}
	}

	// Trailing badhole interval at end of depth array is shaded
	const bhShapes = plot.layout.shapes.filter((s) => s.xref === 'x domain');
	assert.equal(bhShapes.length, 1);

	// Track order remains fixed in canonical petrophysical order even if selectedTarget is NPHI
	const plotNphiSelected = buildImputationQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'ft',
		viewMode: 'depth',
		selectedTarget: 'NPHI',
		showSyn: true,
		activeWellId: 'W1'
	});
	assert.deepEqual(
		plotNphiSelected.headerTracks.map((t) => t.key),
		['gr_ref', 'imp_rhob', 'imp_nphi']
	);
});

test('imputation distributions view places legend below subplots away from modebar', () => {
	const { depths, curves, indices } = makeSampleData();
	const summary = summarizeImputationQc(curves, depths, indices);
	assert.equal(summary.totalFilled, 4);

	const plot = buildImputationQcPlot({
		curves,
		depthsMeters: depths,
		indices,
		depthUnit: 'm',
		viewMode: 'distributions',
		selectedTarget: 'RHOB',
		showSyn: false
	});

	assert.equal(plot.headerTracks.length, 0);
	assert.equal(plot.layout.dragmode, 'zoom');
	assert.ok(plot.layout.legend.y < 0, 'Legend should sit below subplots to avoid modebar overlap');
	assert.equal(plot.layout.xaxis.zeroline, false);
	assert.equal(plot.layout.xaxis2.zeroline, false);
});
