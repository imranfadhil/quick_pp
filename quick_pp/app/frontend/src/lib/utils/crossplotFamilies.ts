import type { CrossplotContext, CrossplotId } from './crossplots.ts';
import { CROSSPLOTS, isCrossplotAvailable, resolveCrossplot } from './crossplots.ts';

/**
 * Crossplot families: related plots consolidated into one dropdown entry, with a
 * segmented control switching between the views (existing `CrossplotId`s) inside it.
 *
 * This module is pure TypeScript (no Svelte runes, no `$lib` aliases) so that
 * `tests/crossplots.test.mjs` can import it directly under `node:test`.
 */

export type Scope = CrossplotContext['scope'];

export type FamilyId =
	| 'lithology-id'
	| 'shale-clay'
	| 'correction-qc'
	| 'method-comparison'
	| 'saturation-diagnostics'
	| 'core-qc'
	| 'fluids-pressure'
	| 'data-exploration'
	| 'source-rock'
	| 'rock-typing-perm'
	| 'saturation-height'
	| 'scal'
	| 'mw-qaqc';

/** How a view takes part in brushing (lasso selection linked to the depth tracks). */
export type BrushSupport = 'lasso' | 'highlight' | 'none';

export type ViewRequirement =
	| {
			kind: 'curves';
			/** At least one of these curves must be present. */
			anyOf?: string[];
			/** Every one of these curves must be present. */
			allOf?: string[];
			/** Human-readable name of the missing input, e.g. "PEF". */
			label: string;
	  }
	| {
			kind: 'data';
			flag: AvailabilityFlag;
			label: string;
	  };

export type AvailabilityFlag = 'core' | 'scal' | 'mudgas' | 'tops' | 'tsEnabled';

export interface AvailabilityInputs {
	/** Upper-case curve names present in the active well. */
	curves: ReadonlySet<string>;
	flags: Partial<Record<AvailabilityFlag, boolean>>;
}

export interface ViewMeta {
	/** Segment text, 12 characters or fewer. */
	shortLabel: string;
	/** One-line description shown in the toggle tooltip. */
	description: string;
	requires?: readonly ViewRequirement[];
	brush: BrushSupport;
}

export interface FamilyDefinition {
	id: FamilyId;
	label: string;
	scope: Scope;
	/** Dropdown group used when the family is not part of the current step. */
	group: string;
	/** Ordered; segment order follows this list. */
	views: readonly CrossplotId[];
}

export const FAMILIES: readonly FamilyDefinition[] = [
	{
		id: 'lithology-id',
		label: 'Lithology ID',
		scope: 'single-well',
		group: 'Step 3 · Lithology & Porosity',
		views: ['nphi-rhob', 'rhob-pef', 'mn-plot', 'th-k', 'pef-k', 'pef-th-k', 'grain-density']
	},
	{
		id: 'shale-clay',
		label: 'Shale & Clay',
		scope: 'single-well',
		group: 'Step 3 · Lithology & Porosity',
		views: ['vsh-qc', 'thomas-stieber', 'klein-anisotropy']
	},
	{
		id: 'correction-qc',
		label: 'Correction QC',
		scope: 'single-well',
		group: 'Step 2 · Data & QAQC',
		views: [
			'imputation-qc',
			'env-corr-qc',
			'rhob-recon-qc',
			'hc-corr-qc',
			'enhanced-vs-raw',
			'depth-alignment-qc'
		]
	},
	{
		id: 'method-comparison',
		label: 'Method Comparison',
		scope: 'single-well',
		group: 'Steps 3–5 · Method Comparison',
		views: ['porosity-comparison', 'permeability-comparison', 'perm-buckles', 'sw-comparison']
	},
	{
		id: 'saturation-diagnostics',
		label: 'Saturation Diagnostics',
		scope: 'single-well',
		group: 'Step 4 · Saturation',
		views: ['pickett', 'bqv', 'water-leg-m', 'fluid-typing', 'bulk-vol-qc']
	},
	{
		id: 'core-qc',
		label: 'Core QC',
		scope: 'single-well',
		group: 'Standalone · Core & Pc Prep',
		views: ['core-qc', 'phi-k']
	},
	{
		id: 'fluids-pressure',
		label: 'Fluids & Pressure',
		scope: 'single-well',
		group: 'Fluids & Pressure',
		views: ['temp-pressure', 'mud-gas', 'shf']
	},
	{
		id: 'data-exploration',
		label: 'Data Exploration',
		scope: 'single-well',
		group: 'Step 2 · Data & QAQC',
		views: ['histogram', 'curve-depth']
	},
	{
		id: 'source-rock',
		label: 'Source Rock (TOC)',
		scope: 'single-well',
		group: 'Standalone · Source Rock (TOC)',
		views: ['toc-tracks']
	},
	{
		id: 'mw-qaqc',
		label: 'Multi-Well QAQC',
		scope: 'multi-well',
		group: 'Step 2 · Data & QAQC',
		views: [
			'mw-distribution',
			'mw-conditioning-audit',
			'mw-core-parity',
			'mw-kh-parity',
			'mw-missing-matrix'
		]
	},
	{
		id: 'rock-typing-perm',
		label: 'Rock Typing & Perm Transform',
		scope: 'multi-well',
		group: 'Steps 3–4 · Rock Typing & Perm Transform',
		views: ['phi-k', 'perm-parity']
	},
	{
		id: 'saturation-height',
		label: 'Saturation Height',
		scope: 'multi-well',
		group: 'Step 5 · Saturation Height',
		views: ['shf']
	},
	{
		id: 'scal',
		label: 'SCAL & Rel-Perm',
		scope: 'multi-well',
		group: 'Standalone · SCAL & Rel-Perm',
		views: ['swirr-fit', 'relperm']
	}
];

const needsCurve = (name: string): ViewRequirement => ({
	kind: 'curves',
	allOf: [name],
	label: name
});
const needsData = (flag: AvailabilityFlag, label: string): ViewRequirement => ({
	kind: 'data',
	flag,
	label
});

/**
 * Per-view metadata. `requires` and `brush` values were checked against each view's trace
 * builder (task 1.4 and the task 5.1 audit): a view supports brushing when its traces carry
 * log sample indices in `customdata`.
 */
export const VIEW_META: Readonly<Record<CrossplotId, ViewMeta>> = {
	'nphi-rhob': {
		shortLabel: 'NPHI-RHOB',
		description: 'Neutron-density crossplot with matrix lines for lithology and porosity.',
		requires: [needsCurve('NPHI'), needsCurve('RHOB')],
		brush: 'lasso'
	},
	'rhob-pef': {
		shortLabel: 'RHOB-PEF',
		description: 'Density vs photoelectric factor (or U) to separate carbonate minerals.',
		requires: [needsCurve('RHOB'), needsCurve('PEF')],
		brush: 'lasso'
	},
	'mn-plot': {
		shortLabel: 'M-N',
		description: 'M-N plot using sonic, density and neutron for mineral identification.',
		requires: [needsCurve('RHOB'), needsCurve('NPHI'), needsCurve('DTC')],
		brush: 'lasso'
	},
	'th-k': {
		shortLabel: 'Th-K',
		description: 'Thorium vs potassium for clay type identification.',
		requires: [needsCurve('THOR'), needsCurve('POTA')],
		brush: 'lasso'
	},
	'pef-k': {
		shortLabel: 'PEF-K',
		description: 'Photoelectric factor vs potassium for clay and mica discrimination.',
		requires: [needsCurve('PEF'), needsCurve('POTA')],
		brush: 'lasso'
	},
	'pef-th-k': {
		shortLabel: 'PEF-Th/K',
		description: 'Photoelectric factor vs Th/K ratio for clay mineral typing.',
		requires: [needsCurve('PEF'), needsCurve('THOR'), needsCurve('POTA')],
		brush: 'lasso'
	},
	'grain-density': {
		shortLabel: 'Grain Dens.',
		description: 'Core grain density vs GR or CGR to check matrix assumptions.',
		requires: [needsData('core', 'Core data')],
		brush: 'none'
	},
	'vsh-qc': {
		shortLabel: 'Vsh Calib',
		description: 'Compare gamma ray and density-neutron shale volume and calibrate endpoints.',
		brush: 'lasso'
	},
	'thomas-stieber': {
		shortLabel: 'T-Stieber',
		description: 'Thomas-Stieber porosity vs shale volume for thin-bed analysis.',
		requires: [needsData('tsEnabled', 'Thomas-Stieber enabled')],
		brush: 'lasso'
	},
	'klein-anisotropy': {
		shortLabel: 'Klein Rv–Rh',
		description: 'Klein / Hagiwara vertical vs horizontal resistivity anisotropy crossplot.',
		requires: [needsData('tsEnabled', 'Thomas-Stieber enabled')],
		brush: 'lasso'
	},
	'env-corr-qc': {
		shortLabel: 'Env Corr',
		description: 'Borehole environmental correction before and after, with confidence.',
		brush: 'none'
	},
	'rhob-recon-qc': {
		shortLabel: 'Badhole',
		description: 'Badhole RHOB, NPHI and sonic reconstruction QC.',
		brush: 'none'
	},
	'imputation-qc': {
		shortLabel: 'Imputation',
		description: 'Missing-data imputation depth QC, blind holdout parity, and distributions.',
		brush: 'none'
	},
	'hc-corr-qc': {
		shortLabel: 'HC Corr',
		description: 'Hydrocarbon correction of neutron and density logs.',
		brush: 'highlight'
	},
	'enhanced-vs-raw': {
		shortLabel: 'Enhanced',
		description: 'Resolution-enhanced curves against raw curves.',
		brush: 'none'
	},
	'depth-alignment-qc': {
		shortLabel: 'Depth Align',
		description: 'Inter-log depth alignment and drift QC.',
		brush: 'none'
	},
	'porosity-comparison': {
		shortLabel: 'Porosity',
		description: 'Porosity methods against depth with core overlay.',
		brush: 'none'
	},
	'permeability-comparison': {
		shortLabel: 'Perm',
		description: '4-track permeability composite (Vsh/Clay, Porosity, Swirr/Fluid, Permeability) with core overlay.',
		brush: 'none'
	},
	'perm-buckles': {
		shortLabel: 'Buckles Swi',
		description: 'Buckles (Φ vs Sw) irreducibility check and live Swirr/BVW_irr visualization for permeability.',
		brush: 'lasso'
	},
	'sw-comparison': {
		shortLabel: 'Sw Composite',
		description: 'Saturation composite against depth with Rw, m, porosity and Qv.',
		brush: 'highlight'
	},
	pickett: {
		shortLabel: 'Pickett',
		description: 'Pickett and Hingle plot of resistivity vs porosity.',
		requires: [needsCurve('RT')],
		brush: 'lasso'
	},
	bqv: {
		shortLabel: 'BQv',
		description: 'Waxman-Smits clay conductivity (BQv) calibration.',
		brush: 'lasso'
	},
	'water-leg-m': {
		shortLabel: 'Water-leg m',
		description: 'Cementation exponent m against porosity in the water leg.',
		brush: 'lasso'
	},
	'fluid-typing': {
		shortLabel: 'Fluid Typing',
		description: 'Neutron-density fluid typing with hydrocarbon density.',
		requires: [needsCurve('NPHI'), needsCurve('RHOB')],
		brush: 'lasso'
	},
	'bulk-vol-qc': {
		shortLabel: 'Bulk Vol',
		description: 'Buckles plot (Φ vs Sw) and flushed-zone mobility QC (Sxo vs Sw / OBM breakdown).',
		requires: [
			needsCurve('PHIT'),
			{ kind: 'curves', anyOf: ['SWT', 'SWE'], label: 'SWT or SWE' }
		],
		brush: 'lasso'
	},
	'core-qc': {
		shortLabel: 'Core QC',
		description: 'Core vs log porosity and permeability parity and error.',
		requires: [needsData('core', 'Core data')],
		brush: 'highlight'
	},
	'phi-k': {
		shortLabel: 'Φ vs K',
		description: 'Porosity vs permeability with rock-type or flow-zone overlays.',
		brush: 'lasso'
	},
	'temp-pressure': {
		shortLabel: 'T & P',
		description: 'Temperature and pressure profile with depth.',
		brush: 'highlight'
	},
	'mud-gas': {
		shortLabel: 'Mud Gas',
		description: 'Haworth mud gas ratios for fluid typing.',
		requires: [needsData('mudgas', 'Mud gas peaks')],
		brush: 'none'
	},
	shf: {
		shortLabel: 'SHF',
		description: 'Saturation vs height above free water.',
		brush: 'none'
	},
	histogram: {
		shortLabel: 'Histogram',
		description: 'Single-well distribution of the selected curve.',
		brush: 'none'
	},
	'curve-depth': {
		shortLabel: 'Log vs Depth',
		description: 'Curve editor with log values against depth.',
		brush: 'highlight'
	},
	'toc-tracks': {
		shortLabel: 'TOC Tracks',
		description: 'Source rock strip with Vsh, resistivity, porosity and TOC.',
		brush: 'none'
	},
	'perm-parity': {
		shortLabel: 'Core Parity',
		description: 'Core permeability against the permeability transform.',
		brush: 'none'
	},
	'mw-distribution': {
		shortLabel: 'Distribution',
		description: 'Multi-well distribution of the selected curve for QAQC.',
		brush: 'none'
	},
	'mw-core-parity': {
		shortLabel: 'Core Parity',
		description: 'Field-wide Core-to-Log 1:1 parity, bias forest, and lag scan across wells and zones.',
		brush: 'none'
	},
	'mw-kh-parity': {
		shortLabel: 'kh Parity',
		description: 'Field-wide Static-Dynamic kh parity (Log vs. DST/PTA + Core/MDT scale ladder) with comparison-quality grading.',
		brush: 'none'
	},
	'mw-missing-matrix': {
		shortLabel: 'Missing Mtx',
		description: 'Multi-well depth missingness matrix showing internal gaps, unlogged tails, and imputed runs.',
		brush: 'none'
	},
	'mw-conditioning-audit': {
		shortLabel: 'Audit',
		description: 'Field-wide Conditioning Audit matrix and flagged depth intervals across Env Corr, Badhole, BH Recon, Imputation, Normalization, and Edits.',
		brush: 'none'
	},
	'swirr-fit': {
		shortLabel: 'Swirr & Pc',
		description: 'Irreducible water saturation and capillary pressure fits.',
		brush: 'none'
	},
	relperm: {
		shortLabel: 'Rel-Perm',
		description: 'Relative permeability and fractional flow from SCAL.',
		brush: 'none'
	}
};

/**
 * Brushing selects log sample indices of one well, so it only applies in single-well scope.
 * In multi-well scope every view reports `none`.
 */
export function brushSupportFor(view: CrossplotId, scope: Scope): BrushSupport {
	return scope === 'single-well' ? VIEW_META[view].brush : 'none';
}

function familiesFor(scope: Scope): FamilyDefinition[] {
	return FAMILIES.filter((family) => family.scope === scope);
}

export function familyDefinition(id: FamilyId): FamilyDefinition {
	const family = FAMILIES.find((item) => item.id === id);
	if (!family) throw new Error(`Unknown crossplot family: ${id}`);
	return family;
}

/** The family that contains `view` in `scope`, or null when the view is not available there. */
export function familyOf(view: CrossplotId, scope: Scope): FamilyId | null {
	if (!isCrossplotAvailable(view, scope)) return null;
	return familiesFor(scope).find((family) => family.views.includes(view))?.id ?? null;
}

/** Views of a family that are supported in the family's scope, in segment order. */
export function familyViews(id: FamilyId): CrossplotId[] {
	const family = familyDefinition(id);
	return family.views.filter((view) => isCrossplotAvailable(view, family.scope));
}

function isCurrentStep(view: CrossplotId, context: CrossplotContext): boolean {
	const plot = CROSSPLOTS.find((item) => item.id === view);
	if (!plot) return false;
	return context.scope === 'single-well'
		? Boolean(plot.single?.steps.includes(context.step))
		: Boolean(plot.multi?.steps.includes(context.step));
}

function isAutoFor(view: CrossplotId, context: CrossplotContext): boolean {
	const plot = CROSSPLOTS.find((item) => item.id === view);
	if (!plot) return false;
	return context.scope === 'single-well'
		? Boolean(plot.single?.autoFor?.includes(context.step))
		: Boolean(plot.multi?.autoFor?.includes(context.step));
}

export interface FamilyEntry {
	id: FamilyId;
	label: string;
	views: CrossplotId[];
	/** Views of this family that belong to the current step. */
	currentViews: CrossplotId[];
}

export interface FamilyGroup {
	label: string;
	families: FamilyEntry[];
}

/**
 * Dropdown structure: families relevant to the current step first, ordered by relevance
 * (the family holding the step's Auto view, then the family with the most current-step
 * views, then registry order), then the remaining families by group.
 */
export function crossplotFamilyGroups(context: CrossplotContext): FamilyGroup[] {
	const current: Array<FamilyEntry & { order: number; hasAuto: boolean }> = [];
	const other = new Map<string, FamilyEntry[]>();
	familiesFor(context.scope).forEach((family, order) => {
		const views = familyViews(family.id);
		if (views.length === 0) return;
		const currentViews = views.filter((view) => isCurrentStep(view, context));
		const entry: FamilyEntry = { id: family.id, label: family.label, views, currentViews };
		if (currentViews.length > 0) {
			current.push({
				...entry,
				order,
				hasAuto: views.some((view) => isAutoFor(view, context))
			});
		} else {
			const group = other.get(family.group) ?? [];
			group.push(entry);
			other.set(family.group, group);
		}
	});
	current.sort(
		(a, b) =>
			Number(b.hasAuto) - Number(a.hasAuto) ||
			b.currentViews.length - a.currentViews.length ||
			a.order - b.order
	);
	return [
		...(current.length
			? [
					{
						label: 'Current step',
						families: current.map(({ order: _order, hasAuto: _hasAuto, ...entry }) => entry)
					}
				]
			: []),
		...Array.from(other, ([label, families]) => ({ label, families }))
	];
}

export function lastViewKey(scope: Scope, family: FamilyId): string {
	return `${scope}:${family}`;
}

/**
 * Pick the view to show when a family is selected: the remembered view if still available,
 * else the step's Auto view if it belongs to the family, else the first available view,
 * else the first view.
 */
export function resolveFamilyView(
	context: CrossplotContext,
	family: FamilyId,
	lastView: Readonly<Record<string, CrossplotId>> = {},
	isAvailable: (view: CrossplotId) => boolean = () => true
): CrossplotId {
	const views = familyViews(family);
	const remembered = lastView[lastViewKey(context.scope, family)];
	if (remembered && views.includes(remembered) && isAvailable(remembered)) return remembered;
	const auto = resolveCrossplot(context, 'auto');
	if (auto && views.includes(auto) && isAvailable(auto)) return auto;
	return views.find((view) => isAvailable(view)) ?? views[0];
}

export interface AvailabilityResult {
	available: boolean;
	/** Names of unmet requirements, e.g. ["PEF"]. */
	missing: string[];
}

export function crossplotAvailability(
	view: CrossplotId,
	inputs: AvailabilityInputs
): AvailabilityResult {
	const missing: string[] = [];
	for (const requirement of VIEW_META[view].requires ?? []) {
		if (requirement.kind === 'data') {
			if (!inputs.flags[requirement.flag]) missing.push(requirement.label);
			continue;
		}
		const allOk = (requirement.allOf ?? []).every((name) => inputs.curves.has(name.toUpperCase()));
		const anyOk =
			!requirement.anyOf?.length ||
			requirement.anyOf.some((name) => inputs.curves.has(name.toUpperCase()));
		if (!allOk || !anyOk) missing.push(requirement.label);
	}
	return { available: missing.length === 0, missing };
}
