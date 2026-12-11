import assert from 'node:assert/strict';
import test from 'node:test';
import {
	buildExpandedSeedLayout,
	computeLeftMinSize,
	computeLeftTargetPct,
	computePresetLayout,
	computeReportDefaultLayout,
	detectMatchingPreset,
	getDefaultPresetForBucket,
	getLayoutBucket,
	loadSavedPaneLayout,
	normalizeReportLayout,
	normalizeThreePaneLayout,
	savePaneLayout
} from '../src/lib/utils/paneLayout.ts';

function createMemoryStorage() {
	const map = new Map();
	return {
		getItem: (k) => (map.has(k) ? map.get(k) : null),
		setItem: (k, v) => {
			map.set(k, String(v));
		}
	};
}

test('left pane target width is pixel-clamped and always >= minSize across viewports', () => {
	for (const width of [0, 1024, 1280, 1440, 1920, 2560, 3440, 5120]) {
		const minPct = computeLeftMinSize(width);
		const targetPct = computeLeftTargetPct(width);
		assert.ok(
			targetPct >= minPct,
			`Expected targetPct (${targetPct}) >= minPct (${minPct}) at ${width}px`
		);
	}

	// 1440px laptop: clamped up to ~280px (~19.4%) instead of cramped 14.3% (206px)
	assert.equal(computeLeftTargetPct(1440), 19.4);
	// 1920px desktop: ~280px (~14.6%)
	assert.equal(computeLeftTargetPct(1920), 14.6);
	// 2560px QHD: capped at 340px (~13.3%)
	assert.equal(computeLeftTargetPct(2560), 13.3);
});

test('computePresetLayout produces exact 100% sums and expected 2:1 / 1:1 splits', () => {
	const logFocus = computePresetLayout('1:4:2', 1920);
	assert.deepEqual(logFocus, [14.6, 56.9, 28.5]);
	assert.equal(Math.round((logFocus[0] + logFocus[1] + logFocus[2]) * 10) / 10, 100);

	const dualView = computePresetLayout('1:3:3', 1920);
	assert.deepEqual(dualView, [14.6, 42.7, 42.7]);
	assert.equal(Math.round((dualView[0] + dualView[1] + dualView[2]) * 10) / 10, 100);

	const fullCenter = computePresetLayout('center', 1920);
	assert.deepEqual(fullCenter, [0, 100, 0]);

	const reportDefault = computeReportDefaultLayout(1920);
	assert.deepEqual(reportDefault, [14.6, 85.4]);
});

test('detectMatchingPreset highlights matching presets and clears on custom drag', () => {
	assert.equal(detectMatchingPreset([14.6, 56.9, 28.5], 1920), '1:4:2');
	assert.equal(detectMatchingPreset([15.2, 56.3, 28.5], 1920), '1:4:2');
	assert.equal(detectMatchingPreset([14.6, 42.7, 42.7], 1920), '1:3:3');
	assert.equal(detectMatchingPreset([0, 100, 0], 1920), 'center');
	assert.equal(detectMatchingPreset([22, 48, 30], 1920), null);
	assert.equal(detectMatchingPreset([0, 70, 30], 1920), null);
	assert.equal(detectMatchingPreset([18, 82], 1920), null);
});

test('normalizeThreePaneLayout preserves collapsed panes and adapts across screen sizes', () => {
	// Saved on 2560px (left 13.3%), reopened on 1440px (leftMin 18.1%) -> left bumped to 18.1%
	const adapted = normalizeThreePaneLayout([13.3, 57.8, 28.9], 1440);
	assert.deepEqual(adapted, [18.1, 53, 28.9]);

	// Collapsed left pane stays collapsed (0%)
	const leftCollapsed = normalizeThreePaneLayout([0, 68, 32], 1440);
	assert.deepEqual(leftCollapsed, [0, 68, 32]);

	// Collapsed both panes stays [0, 100, 0]
	assert.deepEqual(normalizeThreePaneLayout([0, 100, 0], 1920), [0, 100, 0]);

	// Invalid payloads return null
	assert.equal(normalizeThreePaneLayout([20, 80], 1920), null);
	assert.equal(normalizeThreePaneLayout([10, 10, 10], 1920), null);
});

test('normalizeReportLayout preserves collapsed inspector and validates bounds', () => {
	assert.deepEqual(normalizeReportLayout([0, 100], 1920), [0, 100]);
	assert.deepEqual(normalizeReportLayout([13, 87], 1440), [18.1, 81.9]);
	assert.equal(normalizeReportLayout([15, 55, 30], 1920), null);
});

test('separate sticky layout buckets persist independently for single-well, multi-well, and report', () => {
	assert.equal(getLayoutBucket('single-well', false), 'single-well');
	assert.equal(getLayoutBucket('multi-well', false), 'multi-well');
	assert.equal(getLayoutBucket('single-well', true), 'report');
	assert.equal(getLayoutBucket('multi-well', true), 'report');

	assert.equal(getDefaultPresetForBucket('single-well'), '1:4:2');
	assert.equal(getDefaultPresetForBucket('multi-well'), '1:3:3');

	const storage = createMemoryStorage();
	savePaneLayout('single-well', { layout: [17, 55, 28], expandedLeft: 17, expandedRight: 28 }, storage);
	savePaneLayout('multi-well', { layout: [15, 42, 43], expandedLeft: 15, expandedRight: 43 }, storage);
	savePaneLayout('report', { layout: [20, 80], expandedLeft: 20 }, storage);

	assert.deepEqual(loadSavedPaneLayout('single-well', storage), {
		layout: [17, 55, 28],
		expandedLeft: 17,
		expandedRight: 28
	});
	assert.deepEqual(loadSavedPaneLayout('multi-well', storage), {
		layout: [15, 42, 43],
		expandedLeft: 15,
		expandedRight: 43
	});
	assert.deepEqual(loadSavedPaneLayout('report', storage), {
		layout: [20, 80],
		expandedLeft: 20,
		expandedRight: undefined
	});
});

test('buildExpandedSeedLayout recovers user expanded widths when restoring a collapsed layout', () => {
	const seed = buildExpandedSeedLayout(
		{ layout: [0, 100, 0], expandedLeft: 19, expandedRight: 35 },
		'1:4:2',
		1920
	);
	assert.deepEqual(seed, [19, 46, 35]);
});
