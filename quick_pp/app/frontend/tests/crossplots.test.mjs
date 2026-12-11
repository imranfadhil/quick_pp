import assert from 'node:assert/strict';
import test from 'node:test';
import {
	CROSSPLOTS,
	crossplotGroups,
	crossplotLabel,
	isCrossplotAvailable,
	nphiRhobAxisRanges,
	resolveCrossplot
} from '../src/lib/utils/crossplots.ts';

const singleSteps = [
	'qaqc',
	'ancillary',
	'litho-poro',
	'perm',
	'saturation',
	'ressum',
	'scal',
	'report'
];
const multiSteps = [
	'inventory',
	'qaqc',
	'rock-typing',
	'perm-transform',
	'swirr-corr',
	'shf',
	'rt-classifier',
	'ml-training',
	'fpt',
	'volumetrics',
	'report'
];

test('every context lists each supported plot exactly once and only supported plots', () => {
	for (const [scope, steps] of [
		['single-well', singleSteps],
		['multi-well', multiSteps]
	]) {
		for (const step of steps) {
			const context = { scope, step };
			const ids = crossplotGroups(context).flatMap((group) =>
				group.plots.map((plot) => plot.id)
			);
			assert.equal(new Set(ids).size, ids.length, `${scope} ${step}`);
			assert.deepEqual(
				ids.toSorted(),
				CROSSPLOTS.filter((plot) => isCrossplotAvailable(plot.id, scope))
					.map((plot) => plot.id)
					.toSorted(),
				`${scope} ${step}`
			);
			const auto = resolveCrossplot(context, 'auto');
			if (auto !== null) assert.ok(ids.includes(auto));
		}
	}
});

test('auto is specific to the current step, including steps without a recommended plot', () => {
	for (const [scope, steps] of [
		['single-well', singleSteps],
		['multi-well', multiSteps]
	]) {
		for (const step of steps) {
			const key = scope === 'single-well' ? 'single' : 'multi';
			assert.ok(
				CROSSPLOTS.filter((plot) => plot[key]?.autoFor?.includes(step)).length <= 1,
				`Multiple Auto recommendations for ${scope} ${step}`
			);
		}
	}
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'qaqc' }, 'auto'), 'histogram');
	assert.equal(
		resolveCrossplot({ scope: 'single-well', step: 'litho-poro' }, 'auto'),
		'nphi-rhob'
	);
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'scal' }, 'auto'), 'core-qc');
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'ancillary' }, 'auto'), null);
	assert.equal(resolveCrossplot({ scope: 'multi-well', step: 'inventory' }, 'auto'), null);
	assert.equal(
		resolveCrossplot({ scope: 'multi-well', step: 'qaqc' }, 'auto'),
		'mw-distribution'
	);
	assert.equal(resolveCrossplot({ scope: 'multi-well', step: 'rt-classifier' }, 'auto'), 'phi-k');
	assert.equal(
		resolveCrossplot({ scope: 'multi-well', step: 'perm-transform' }, 'auto'),
		'perm-parity'
	);
	assert.equal(resolveCrossplot({ scope: 'multi-well', step: 'rock-typing' }, 'auto'), 'phi-k');
	assert.equal(
		resolveCrossplot({ scope: 'multi-well', step: 'swirr-corr' }, 'auto'),
		'swirr-fit'
	);
	assert.equal(resolveCrossplot({ scope: 'multi-well', step: 'shf' }, 'auto'), 'shf');
});

test('manual plots survive step changes but incompatible scopes resolve to auto', () => {
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'perm' }, 'porosity-comparison'), 'porosity-comparison');
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'litho-poro' }, 'permeability-comparison'), 'permeability-comparison');
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'qaqc' }, 'env-corr-qc'), 'env-corr-qc');
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'litho-poro' }, 'hc-corr-qc'), 'hc-corr-qc');
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'ancillary' }, 'temp-pressure'), 'temp-pressure');
	assert.equal(isCrossplotAvailable('env-corr-qc', 'single-well'), true);
	assert.equal(isCrossplotAvailable('env-corr-qc', 'multi-well'), false);
	assert.equal(isCrossplotAvailable('hc-corr-qc', 'single-well'), true);
	assert.equal(isCrossplotAvailable('hc-corr-qc', 'multi-well'), false);
	assert.equal(isCrossplotAvailable('temp-pressure', 'single-well'), true);
	assert.equal(isCrossplotAvailable('temp-pressure', 'multi-well'), false);
	assert.ok(crossplotGroups({ scope: 'single-well', step: 'qaqc' })[0].plots.some((plot) => plot.id === 'env-corr-qc'));
	assert.ok(crossplotGroups({ scope: 'single-well', step: 'litho-poro' })[0].plots.some((plot) => plot.id === 'hc-corr-qc'));
	assert.ok(crossplotGroups({ scope: 'single-well', step: 'ancillary' })[0].plots.some((plot) => plot.id === 'temp-pressure'));
	assert.equal(isCrossplotAvailable('porosity-comparison', 'multi-well'), false);
	assert.equal(isCrossplotAvailable('permeability-comparison', 'multi-well'), false);
	assert.equal(isCrossplotAvailable('perm-parity', 'multi-well'), true);
	assert.equal(isCrossplotAvailable('perm-parity', 'single-well'), false);
	assert.equal(
		resolveCrossplot({ scope: 'multi-well', step: 'qaqc' }, 'perm-parity'),
		'perm-parity'
	);
	assert.equal(
		resolveCrossplot({ scope: 'single-well', step: 'perm' }, 'perm-parity'),
		'phi-k'
	);
	assert.ok(crossplotGroups({ scope: 'single-well', step: 'litho-poro' })[0].plots.some((plot) => plot.id === 'porosity-comparison'));
	assert.ok(crossplotGroups({ scope: 'single-well', step: 'perm' })[0].plots.some((plot) => plot.id === 'permeability-comparison'));
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'qaqc' }, 'core-qc'), 'core-qc');
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'perm' }, 'core-qc'), 'core-qc');
	assert.equal(
		resolveCrossplot({ scope: 'multi-well', step: 'qaqc' }, 'core-qc'),
		'mw-distribution'
	);
	assert.equal(
		resolveCrossplot({ scope: 'single-well', step: 'ancillary' }, 'mw-distribution'),
		null
	);
	assert.equal(resolveCrossplot({ scope: 'single-well', step: 'qaqc' }, 'shf'), 'shf');
	assert.equal(resolveCrossplot({ scope: 'multi-well', step: 'qaqc' }, 'shf'), 'shf');
});

test('current-step plots are promoted and other plots retain workflow and standalone groups', () => {
	const groups = crossplotGroups({ scope: 'single-well', step: 'saturation' });
	assert.equal(groups[0].label, 'Current step');
	assert.deepEqual(
		groups[0].plots.map((plot) => plot.id),
		['sw-comparison', 'pickett', 'bqv', 'water-leg-m', 'fluid-typing', 'bulk-vol-qc', 'mud-gas', 'shf']
	);
	assert.ok(
		groups
			.find((group) => group.label === 'Standalone · Core & Pc Prep')
			?.plots.some((plot) => plot.id === 'core-qc')
	);
	const scal = crossplotGroups({ scope: 'multi-well', step: 'swirr-corr' });
	assert.deepEqual(
		scal[0].plots.map((plot) => plot.id),
		['swirr-fit', 'relperm']
	);
	assert.equal(crossplotLabel('phi-k', 'winland'), 'Porosity vs. Perm (Winland R35)');
	assert.equal(crossplotLabel('phi-k', 'vshale'), 'Porosity vs. Perm (Vshale DRT)');
});

test('nphiRhobAxisRanges always includes (1.0, 1.0) with padding and honors custom fluid or low-RHOB points', () => {
	const defaults = nphiRhobAxisRanges();
	assert.deepEqual(defaults.xRange, [-0.08, 1.08]);
	assert.deepEqual(defaults.yRange, [2.95, 0.85]);
	// (1.0, 1.0) strictly inside both axes (with inverted RHOB axis: yRange[0] > 1.0 > yRange[1])
	assert.ok(defaults.xRange[0] < 1.0 && defaults.xRange[1] > 1.0);
	assert.ok(defaults.yRange[0] > 1.0 && defaults.yRange[1] < 1.0);

	// Typical coal data (minRhob = 1.45) does not truncate at 1.40 — still includes (1.0, 1.0)
	const withCoal = nphiRhobAxisRanges({ fluidNphi: 1.0, fluidRhob: 1.0, minRhob: 1.45 });
	assert.deepEqual(withCoal.xRange, [-0.08, 1.08]);
	assert.deepEqual(withCoal.yRange, [2.95, 0.85]);

	// Custom fluid endpoint beyond (1.0, 1.0) and very low RHOB data expand cleanly
	const custom = nphiRhobAxisRanges({
		fluidNphi: 1.05,
		fluidRhob: 0.9,
		minRhob: 0.75,
		maxRhob: 3.0
	});
	assert.ok(Math.abs(custom.xRange[1] - 1.13) < 1e-9);
	assert.equal(custom.yRange[0], 3.0);
	assert.ok(Math.abs(custom.yRange[1] - 0.7) < 1e-9);
});

// ---- Crossplot families -------------------------------------------------------------------

import {
	FAMILIES,
	VIEW_META,
	crossplotAvailability,
	crossplotFamilyGroups,
	familyOf,
	familyViews,
	resolveFamilyView
} from '../src/lib/utils/crossplotFamilies.ts';

test('every available view belongs to exactly one family per scope', () => {
	for (const scope of ['single-well', 'multi-well']) {
		for (const plot of CROSSPLOTS) {
			if (!isCrossplotAvailable(plot.id, scope)) continue;
			const owners = FAMILIES.filter(
				(family) => family.scope === scope && family.views.includes(plot.id)
			);
			assert.equal(owners.length, 1, `${scope} ${plot.id}`);
			assert.equal(familyOf(plot.id, scope), owners[0].id);
		}
	}
	assert.equal(familyOf('env-corr-qc', 'multi-well'), null);
});

test('every family view is available in the family scope', () => {
	for (const family of FAMILIES) {
		for (const view of family.views) {
			assert.ok(isCrossplotAvailable(view, family.scope), `${family.id} ${view}`);
		}
	}
});

test('every view has a short label of at most 12 characters and a description', () => {
	for (const plot of CROSSPLOTS) {
		const meta = VIEW_META[plot.id];
		assert.ok(meta, plot.id);
		assert.ok(meta.shortLabel.length > 0 && meta.shortLabel.length <= 12, plot.id);
		assert.ok(meta.description.length > 0, plot.id);
		assert.ok(['lasso', 'highlight', 'none'].includes(meta.brush), plot.id);
	}
});

test('family groups list each family once and only current families under Current step', () => {
	for (const [scope, steps] of [
		['single-well', singleSteps],
		['multi-well', multiSteps]
	]) {
		for (const step of steps) {
			const context = { scope, step };
			const groups = crossplotFamilyGroups(context);
			const ids = groups.flatMap((group) => group.families.map((family) => family.id));
			assert.equal(new Set(ids).size, ids.length, `${scope} ${step}`);
			assert.deepEqual(
				ids.toSorted(),
				FAMILIES.filter((family) => family.scope === scope)
					.map((family) => family.id)
					.toSorted(),
				`${scope} ${step}`
			);
			const current = groups.find((group) => group.label === 'Current step');
			for (const family of current?.families ?? []) {
				assert.ok(family.currentViews.length > 0, `${scope} ${step} ${family.id}`);
			}
			for (const group of groups.filter((item) => item.label !== 'Current step')) {
				for (const family of group.families) {
					assert.equal(family.currentViews.length, 0, `${scope} ${step} ${family.id}`);
				}
			}
			const auto = resolveCrossplot(context, 'auto');
			if (auto !== null) {
				assert.ok(current?.families[0].views.includes(auto), `${scope} ${step} auto first`);
			}
		}
	}
});

test('Auto resolution is unchanged and lands inside its family', () => {
	const expected = {
		'single-well:qaqc': 'histogram',
		'single-well:litho-poro': 'nphi-rhob',
		'single-well:perm': 'phi-k',
		'single-well:saturation': 'sw-comparison',
		'single-well:scal': 'core-qc',
		'multi-well:perm-transform': 'perm-parity',
		'multi-well:rock-typing': 'phi-k'
	};
	for (const [key, view] of Object.entries(expected)) {
		const [scope, step] = key.split(':');
		const context = { scope, step };
		assert.equal(resolveCrossplot(context, 'auto'), view, key);
		const family = familyOf(view, scope);
		assert.equal(resolveFamilyView(context, family), view, key);
	}
});

test('resolveFamilyView prefers the remembered view and falls back when it is unavailable', () => {
	const context = { scope: 'single-well', step: 'litho-poro' };
	const last = { 'single-well:lithology-id': 'mn-plot' };
	assert.equal(resolveFamilyView(context, 'lithology-id', last), 'mn-plot');
	assert.equal(
		resolveFamilyView(context, 'lithology-id', last, (view) => view !== 'mn-plot'),
		'nphi-rhob'
	);
	assert.equal(
		resolveFamilyView(context, 'lithology-id', {}, (view) => view === 'th-k'),
		'th-k'
	);
	// Nothing available: still returns a member of the family.
	assert.ok(familyViews('lithology-id').includes(resolveFamilyView(context, 'lithology-id', {}, () => false)));
	// Family without an Auto view for the step uses the first view.
	assert.equal(resolveFamilyView({ scope: 'single-well', step: 'qaqc' }, 'saturation-diagnostics'), 'pickett');
	// Remembered view from another family is ignored.
	assert.equal(
		resolveFamilyView(context, 'lithology-id', { 'single-well:lithology-id': 'vsh-qc' }),
		'nphi-rhob'
	);
});

test('crossplotAvailability reports unmet requirements by name', () => {
	const none = { curves: new Set(), flags: {} };
	assert.deepEqual(crossplotAvailability('rhob-pef', { curves: new Set(['RHOB']), flags: {} }), {
		available: false,
		missing: ['PEF']
	});
	assert.deepEqual(
		crossplotAvailability('rhob-pef', { curves: new Set(['RHOB', 'PEF']), flags: {} }),
		{ available: true, missing: [] }
	);
	assert.deepEqual(crossplotAvailability('core-qc', none), {
		available: false,
		missing: ['Core data']
	});
	assert.equal(crossplotAvailability('core-qc', { curves: new Set(), flags: { core: true } }).available, true);
	assert.deepEqual(crossplotAvailability('mud-gas', none).missing, ['Mud gas peaks']);
	assert.deepEqual(crossplotAvailability('mn-plot', none).missing, ['RHOB', 'NPHI', 'DTC']);
	// Views without requirements are always available.
	assert.deepEqual(crossplotAvailability('histogram', none), { available: true, missing: [] });
});

test('Pickett is no longer a current plot for the TOC step', () => {
	const pickett = CROSSPLOTS.find((plot) => plot.id === 'pickett');
	assert.deepEqual(pickett.single.steps, ['saturation']);
	assert.ok(isCrossplotAvailable('pickett', 'single-well'));
});
