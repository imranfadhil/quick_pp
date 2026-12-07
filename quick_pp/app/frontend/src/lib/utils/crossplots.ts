import type { MultiWellStep, SingleWellStep } from '../state/workbench.svelte';

export type CrossplotId =
	| 'nphi-rhob'
	| 'rhob-pef'
	| 'mn-plot'
	| 'thomas-stieber'
	| 'phi-k'
	| 'perm-parity'
	| 'pickett'
	| 'sw-comparison'
	| 'porosity-comparison'
	| 'permeability-comparison'
	| 'bqv'
	| 'water-leg-m'
	| 'fluid-typing'
	| 'mud-gas'
	| 'histogram'
	| 'curve-depth'
	| 'depth-alignment-qc'
	| 'env-corr-qc'
	| 'rhob-recon-qc'
	| 'hc-corr-qc'
	| 'temp-pressure'
	| 'enhanced-vs-raw'
	| 'mw-distribution'
	| 'swirr-fit'
	| 'shf'
	| 'relperm'
	| 'core-qc'
	| 'vsh-qc'
	| 'th-k'
	| 'pef-k'
	| 'pef-th-k'
	| 'grain-density'
	| 'toc-tracks';

export type CrossplotContext =
	| { scope: 'single-well'; step: SingleWellStep }
	| { scope: 'multi-well'; step: MultiWellStep };

type PlotPlacement<Step extends string> = {
	group: string;
	steps: readonly Step[];
	autoFor?: readonly Step[];
};

type CrossplotDefinition = {
	id: CrossplotId;
	label: string;
	single?: PlotPlacement<SingleWellStep>;
	multi?: PlotPlacement<MultiWellStep>;
};

export const CROSSPLOTS: readonly CrossplotDefinition[] = [
	{
		id: 'toc-tracks',
		label: 'Source Rock 4-Track Strip (Vsh · Rt · Poro · TOC)',
		single: {
			group: 'Standalone · Source Rock (TOC)',
			steps: ['toc'],
			autoFor: ['toc']
		}
	},
	{
		id: 'histogram',
		label: 'Single-Well Histogram',
		single: { group: 'Step 2 · Data & QAQC', steps: ['qaqc', 'toc'], autoFor: ['qaqc'] }
	},
	{
		id: 'curve-depth',
		label: 'Curve Editor · Log vs Depth',
		single: { group: 'Step 2 · Data & QAQC', steps: ['qaqc', 'toc'] }
	},
	{
		id: 'depth-alignment-qc',
		label: 'Inter-Log Depth Alignment QC',
		single: { group: 'Step 2 · Data & QAQC', steps: ['qaqc'] }
	},
	{
		id: 'env-corr-qc',
		label: 'Borehole Env Correction QC',
		single: { group: 'Step 2 · Data & QAQC', steps: ['qaqc'] }
	},
	{
		id: 'rhob-recon-qc',
		label: 'Badhole RHOB / NPHI Reconstruction QC',
		single: { group: 'Step 2 · Data & QAQC', steps: ['qaqc', 'litho-poro'] }
	},
	{
		id: 'temp-pressure',
		label: 'Temperature & Pressure Profile',
		single: {
			group: 'Step 1 · Well & Ancillary',
			steps: ['ancillary', 'qaqc', 'litho-poro']
		}
	},
	{
		id: 'enhanced-vs-raw',
		label: 'Resolution Enhanced vs. Raw',
		single: { group: 'Step 2 · Data & QAQC', steps: ['qaqc'] }
	},
	{
		id: 'nphi-rhob',
		label: 'NPHI vs. RHOB (Litho)',
		single: {
			group: 'Step 3 · Lithology & Porosity',
			steps: ['litho-poro'],
			autoFor: ['litho-poro']
		}
	},
	{
		id: 'rhob-pef',
		label: 'RHOB vs. PEF / U (Carbonate)',
		single: {
			group: 'Step 3 · Lithology & Porosity',
			steps: ['litho-poro']
		}
	},
	{
		id: 'hc-corr-qc',
		label: 'NPHI–RHOB HC Correction QC',
		single: { group: 'Step 3 · Lithology & Porosity', steps: ['litho-poro'] }
	},
	{
		id: 'mn-plot',
		label: 'M-N Plot (Mineral ID)',
		single: { group: 'Step 3 · Lithology & Porosity', steps: ['litho-poro'] }
	},
	{
		id: 'vsh-qc',
		label: 'Vsh Calibration (VSH_GR × VSH_DN)',
		single: { group: 'Step 3 · Lithology & Porosity', steps: ['litho-poro'] }
	},
	{
		id: 'porosity-comparison',
		label: 'Porosity Methods vs Depth + Core',
		single: { group: 'Step 3 · Lithology & Porosity', steps: ['litho-poro'] }
	},
	{
		id: 'th-k',
		label: 'Thorium vs. Potassium',
		single: { group: 'Step 3 · Lithology & Porosity', steps: ['litho-poro'] }
	},
	{
		id: 'pef-k',
		label: 'PEF vs. Potassium',
		single: { group: 'Step 3 · Lithology & Porosity', steps: ['litho-poro'] }
	},
	{
		id: 'pef-th-k',
		label: 'PEF vs. Th/K',
		single: { group: 'Step 3 · Lithology & Porosity', steps: ['litho-poro'] }
	},
	{
		id: 'thomas-stieber',
		label: 'Thomas-Stieber (Vsh vs. Φ)',
		single: { group: 'Step 3 · Lithology & Porosity', steps: ['litho-poro'] }
	},
	{
		id: 'phi-k',
		label: 'Porosity vs. Perm',
		single: { group: 'Step 4 · Permeability', steps: ['perm'], autoFor: ['perm'] },
		multi: {
			group: 'Steps 3–4 · Rock Typing & Perm Transform',
			steps: ['rock-typing', 'perm-transform', 'rt-classifier'],
			autoFor: ['rock-typing', 'rt-classifier']
		}
	},
	{
		id: 'perm-parity',
		label: 'Core Parity — CPERM vs. PERM_TRANS',
		multi: {
			group: 'Steps 3–4 · Rock Typing & Perm Transform',
			steps: ['perm-transform'],
			autoFor: ['perm-transform']
		}
	},
	{
		id: 'sw-comparison',
		label: 'Saturation Composite vs Depth (+ Rw, m, Φ, Qv)',
		single: { group: 'Step 5 · Saturation', steps: ['saturation'], autoFor: ['saturation'] }
	},
	{
		id: 'permeability-comparison',
		label: 'Permeability Methods vs Depth + Core',
		single: { group: 'Step 4 · Permeability', steps: ['perm'] }
	},
	{
		id: 'pickett',
		label: 'Pickett / Hingle Plot (Rt vs Φ)',
		single: { group: 'Step 5 · Saturation', steps: ['saturation', 'toc'] }
	},
	{
		id: 'bqv',
		label: 'Waxman–Smits BQv',
		single: { group: 'Step 5 · Saturation', steps: ['saturation'] }
	},
	{
		id: 'water-leg-m',
		label: 'Water-Leg m vs Porosity',
		single: { group: 'Step 5 · Saturation', steps: ['saturation'] }
	},
	{
		id: 'fluid-typing',
		label: 'Fluid Typing (NPHI vs RHOB / ρ_hc)',
		single: { group: 'Step 5 · Saturation', steps: ['saturation'] }
	},
	{
		id: 'mud-gas',
		label: 'Mud Gas Analysis (Haworth Wh/Bh/Ch)',
		single: { group: 'Step 5 · Saturation', steps: ['saturation'] }
	},
	{
		id: 'core-qc',
		label: 'Core Parity & Error (Φ & K)',
		single: {
			group: 'Standalone · Core & Pc Prep',
			steps: ['scal', 'litho-poro', 'perm'],
			autoFor: ['scal']
		}
	},
	{
		id: 'grain-density',
		label: 'Grain Density vs. GR/CGR',
		single: {
			group: 'Standalone · Core & Pc Prep',
			steps: ['scal', 'litho-poro']
		}
	},
	{
		id: 'mw-distribution',
		label: 'Multi-Well Distribution (QAQC)',
		multi: { group: 'Step 2 · Data & QAQC', steps: ['qaqc'], autoFor: ['qaqc'] }
	},
	{
		id: 'shf',
		label: 'Sw vs. Height (SHF)',
		single: { group: 'Step 5 · Saturation', steps: ['saturation'] },
		multi: { group: 'Step 5 · Saturation Height', steps: ['shf'], autoFor: ['shf'] }
	},
	{
		id: 'swirr-fit',
		label: 'Swirr & Pc Fit (SCAL)',
		multi: {
			group: 'Standalone · SCAL & Rel-Perm',
			steps: ['swirr-corr'],
			autoFor: ['swirr-corr']
		}
	},
	{
		id: 'relperm',
		label: 'Rel-Perm & Fractional Flow (SCAL)',
		multi: { group: 'Standalone · SCAL & Rel-Perm', steps: ['swirr-corr'] }
	}
];

function placement(plot: CrossplotDefinition, context: CrossplotContext) {
	return context.scope === 'single-well' ? plot.single : plot.multi;
}

export function isCrossplotAvailable(id: CrossplotId, scope: CrossplotContext['scope']): boolean {
	const plot = CROSSPLOTS.find((item) => item.id === id);
	return Boolean(plot && (scope === 'single-well' ? plot.single : plot.multi));
}

export function resolveCrossplot(
	context: CrossplotContext,
	override: CrossplotId | 'auto'
): CrossplotId | null {
	if (override !== 'auto' && isCrossplotAvailable(override, context.scope)) return override;
	const plot = CROSSPLOTS.find((item) => {
		if (context.scope === 'single-well') return item.single?.autoFor?.includes(context.step);
		return item.multi?.autoFor?.includes(context.step);
	});
	return plot?.id ?? null;
}

export function crossplotLabel(id: CrossplotId, drtMethod: string): string {
	if (id === 'phi-k') {
		const method =
			drtMethod === 'winland'
				? 'Winland R35'
				: drtMethod === 'lucia'
					? 'Lucia RFN'
					: drtMethod === 'vshale'
						? 'Vshale DRT'
						: 'FZI';
		return `Porosity vs. Perm (${method})`;
	}
	return CROSSPLOTS.find((plot) => plot.id === id)!.label;
}

export function crossplotGroups(context: CrossplotContext): Array<{
	label: string;
	plots: readonly CrossplotDefinition[];
}> {
	const current: CrossplotDefinition[] = [];
	const other = new Map<string, CrossplotDefinition[]>();
	for (const plot of CROSSPLOTS) {
		const entry = placement(plot, context);
		if (!entry) continue;
		const isCurrent =
			context.scope === 'single-well'
				? plot.single?.steps.includes(context.step)
				: plot.multi?.steps.includes(context.step);
		if (isCurrent) {
			current.push(plot);
		} else {
			const group = other.get(entry.group) ?? [];
			group.push(plot);
			other.set(entry.group, group);
		}
	}
	return [
		...(current.length ? [{ label: 'Current step', plots: current }] : []),
		...Array.from(other, ([label, plots]) => ({ label, plots }))
	];
}

export interface NphiRhobAxisRangeOptions {
	/** Fluid endpoint NPHI (v/v), defaults to 1.0. */
	fluidNphi?: number;
	/** Fluid endpoint RHOB (g/cc), defaults to 1.0. */
	fluidRhob?: number;
	/** Minimum valid RHOB observed in plotted data (g/cc). */
	minRhob?: number;
	/** Maximum RHOB at the bottom of the inverted density axis (g/cc), defaults to 2.95. */
	maxRhob?: number;
	/** Minimum NPHI at the left of the neutron axis (v/v), defaults to -0.08. */
	minNphi?: number;
	/** Optional extra right-side NPHI bound (v/v) to ensure visibility. */
	extraMaxNphi?: number;
}

/**
 * Compute consistent NPHI–RHOB crossplot axis ranges that include the `(1.0, 1.0)`
 * fluid datapoint (and any configured fluid endpoint) with visual padding so the
 * fluid vertex and label are never clipped.
 */
export function nphiRhobAxisRanges(opts: NphiRhobAxisRangeOptions = {}): {
	xRange: [number, number];
	yRange: [number, number];
} {
	const fluidNphi =
		opts.fluidNphi !== undefined && Number.isFinite(opts.fluidNphi) ? opts.fluidNphi : 1.0;
	const fluidRhob =
		opts.fluidRhob !== undefined && Number.isFinite(opts.fluidRhob) ? opts.fluidRhob : 1.0;
	const minNphi =
		opts.minNphi !== undefined && Number.isFinite(opts.minNphi) ? opts.minNphi : -0.08;
	const maxRhob =
		opts.maxRhob !== undefined && Number.isFinite(opts.maxRhob) ? opts.maxRhob : 2.95;
	const extraMaxNphi =
		opts.extraMaxNphi !== undefined && Number.isFinite(opts.extraMaxNphi)
			? opts.extraMaxNphi
			: 0;

	const xMax = Math.max(1.08, fluidNphi + 0.08, extraMaxNphi);
	const dataMinRhob =
		opts.minRhob !== undefined && Number.isFinite(opts.minRhob)
			? Math.max(0.5, opts.minRhob - 0.05)
			: Infinity;
	const yMin = Math.min(0.85, fluidRhob - 0.15, dataMinRhob);

	return {
		xRange: [minNphi, xMax],
		yRange: [maxRhob, yMin]
	};
}
