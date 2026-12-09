import { buildBadholeFlagTrace, buildCoalFlagTrace } from './crossplotFlags';

/**
 * View-only plots for the Fluid Typing crossplot. The viewed method never changes the
 * classification; colours always come from the active classifier output.
 */
export type FluidTypingView = 'neutron_density' | 'rho_hc' | 'sonic_vp_vs';
export type FluidTypingViewSetting = FluidTypingView | 'auto';
export type FluidSampleClass = 'gas' | 'oil' | 'unc' | 'water' | 'other' | 'coal' | 'badhole';

type Curve = readonly (number | null | undefined)[] | undefined;

export const FLUID_TYPING_METHOD_LABELS: Record<string, string> = {
	neutron_density: 'Neutron-density crossover',
	rho_hc: 'Apparent HC density (ρ_hc)',
	sonic_vp_vs: 'Dipole sonic Vp/Vs',
	mud_gas: 'Mud-gas Haworth ratios',
	oil_only: 'All pay = oil',
	gas_only: 'All pay = gas',
	none: 'Fluid typing disabled'
};

/** Resolve the plotted view: 'auto' follows the active method when it has a view here. */
export function resolveFluidTypingView(
	requested: FluidTypingViewSetting,
	activeMethod: string
): FluidTypingView {
	if (requested !== 'auto') return requested;
	return activeMethod === 'rho_hc' || activeMethod === 'sonic_vp_vs'
		? activeMethod
		: 'neutron_density';
}

export interface FluidTypingNote {
	text: string;
	color: string;
}

export function fluidTypingNotes(opts: {
	view: FluidTypingView;
	activeMethod: string;
	hcPointCount: number;
	extraWarning?: string | null;
}): FluidTypingNote[] {
	const activeLabel = FLUID_TYPING_METHOD_LABELS[opts.activeMethod] ?? opts.activeMethod;
	const viewMatches = resolveFluidTypingView('auto', opts.activeMethod) === opts.view;
	let first = `Classified by: ${activeLabel}`;
	if (!viewMatches) {
		first += ` · viewing ${FLUID_TYPING_METHOD_LABELS[opts.view]} (view only)`;
	} else if (opts.activeMethod === 'neutron_density') {
		first += ' (gas only; oil vs water from Sw)';
	} else if (opts.activeMethod !== 'rho_hc' && opts.activeMethod !== 'sonic_vp_vs') {
		first += ' (NPHI–RHOB for reference)';
	}
	const notes: FluidTypingNote[] = [{ text: first, color: '#64748B' }];
	if (opts.extraWarning) notes.push({ text: `⚠ ${opts.extraWarning}`, color: '#B45309' });
	if (opts.hcPointCount === 0) {
		notes.push({
			text: '⚠ No hydrocarbon points. Check depth/zone filters and Sw/porosity curves.',
			color: '#B45309'
		});
	}
	return notes;
}

/** Legend above the plot, notes below the x-axis title so nothing overlaps the data. */
export function applyFluidTypingChrome(baseLayout: any, notes: FluidTypingNote[]): void {
	baseLayout.margin = { ...baseLayout.margin, t: 78, b: 40 + 14 * notes.length + 38 };
	baseLayout.legend = {
		...baseLayout.legend,
		y: 1.01,
		entrywidth: 0,
		font: { family: 'Inter', size: 9.5, color: '#334155' }
	};
	baseLayout.annotations = [
		...(baseLayout.annotations ?? []),
		...notes.map((n, i) => ({
			xref: 'paper',
			yref: 'paper',
			x: 0,
			y: 0,
			xanchor: 'left',
			yanchor: 'top',
			yshift: -50 - 14 * i,
			showarrow: false,
			align: 'left',
			text: n.text,
			font: { family: 'Inter', size: 9.5, color: n.color }
		}))
	];
}

const CLASS_STYLE: Record<
	'gas' | 'oil' | 'unc' | 'water' | 'other',
	{ name: string; hover: string; marker: Record<string, unknown> }
> = {
	gas: {
		name: 'Gas Pay',
		hover: 'Gas Pay',
		marker: { size: 6.5, color: '#ef4444', symbol: 'circle', opacity: 0.9 }
	},
	oil: {
		name: 'Oil Pay',
		hover: 'Oil Pay',
		marker: { size: 6.0, color: '#16a34a', symbol: 'circle', opacity: 0.9 }
	},
	unc: {
		name: 'Unconfirmed HC',
		hover: 'Unconfirmed HC',
		marker: { size: 6.0, color: '#f59e0b', symbol: 'diamond', opacity: 0.9 }
	},
	water: {
		name: 'Water Leg',
		hover: 'Water Leg',
		marker: { size: 5.5, color: '#2563eb', symbol: 'circle', opacity: 0.8 }
	},
	other: {
		name: 'Non-Pay / Shale',
		hover: 'Non-Pay',
		marker: { size: 4.5, color: '#94a3b8', opacity: 0.5, symbol: 'circle' }
	}
};

export interface MethodViewOptions {
	view: 'rho_hc' | 'sonic_vp_vs';
	activeMethod: string;
	indices: readonly number[];
	curves: Record<string, Curve>;
	/** Depth in metres for each sample index. */
	depthM: Curve;
	toDisplayDepth: (m: number) => number;
	depthUnit: string;
	classify: (idx: number) => FluidSampleClass;
	gasCutoff: number;
	/** Oil-side cutoff; null hides the line (e.g. unconfirmed class disabled). */
	oilCutoff: number | null;
	baseLayout: any;
}

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** Build the ρ_hc-vs-depth or Vp/Vs-vs-depth view, coloured by the active classification. */
export function buildFluidTypingMethodView(opts: MethodViewOptions): {
	traces: any[];
	layout: any;
} {
	const { view, curves, baseLayout } = opts;
	const isRho = view === 'rho_hc';
	const rhoHc = curves['RHO_HC'];
	const dtc = curves['DTC'];
	const dts = curves['DTS'];
	const unit = opts.depthUnit;

	const buckets: Record<FluidSampleClass, { x: number[]; y: number[]; idx: number[] }> = {
		gas: { x: [], y: [], idx: [] },
		oil: { x: [], y: [], idx: [] },
		unc: { x: [], y: [], idx: [] },
		water: { x: [], y: [], idx: [] },
		other: { x: [], y: [], idx: [] },
		coal: { x: [], y: [], idx: [] },
		badhole: { x: [], y: [], idx: [] }
	};
	let hcPointCount = 0;
	let dMin = Infinity;
	let dMax = -Infinity;
	let plotted = 0;

	for (const idx of opts.indices) {
		const dm = opts.depthM?.[idx];
		if (!finite(dm)) continue;
		let xv: number;
		if (isRho) {
			const r = rhoHc?.[idx];
			if (!finite(r)) continue;
			xv = r;
		} else {
			const c = dtc?.[idx];
			const s = dts?.[idx];
			if (!finite(c) || !finite(s) || c <= 0 || s <= 0) continue;
			xv = s / c;
			if (xv < 1.0 || xv > 3.5) continue;
		}
		const cls = opts.classify(idx);
		const yv = opts.toDisplayDepth(dm);
		const b = buckets[cls];
		b.x.push(xv);
		b.y.push(yv);
		b.idx.push(idx);
		plotted += 1;
		if (cls === 'gas' || cls === 'oil' || cls === 'unc') hcPointCount += 1;
		if (yv < dMin) dMin = yv;
		if (yv > dMax) dMax = yv;
	}

	const xLabel = isRho ? 'ρ_hc' : 'Vp/Vs';
	const xFmt = isRho ? '%{x:.3f} g/cc' : '%{x:.3f}';
	const traces: any[] = [];
	for (const cls of ['other', 'water', 'unc', 'oil', 'gas'] as const) {
		const b = buckets[cls];
		if (b.x.length === 0) continue;
		const st = CLASS_STYLE[cls];
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: `${st.name} (${b.x.length} pts)`,
			x: b.x,
			y: b.y,
			customdata: b.idx,
			marker: st.marker,
			hovertemplate: `${st.hover}<br>${xLabel}: ${xFmt}<br>Depth: %{y:.1f} ${unit}<extra></extra>`
		});
	}
	if (buckets.coal.x.length > 0) {
		traces.push(
			buildCoalFlagTrace({
				x: buckets.coal.x,
				y: buckets.coal.y,
				customdata: buckets.coal.idx,
				hovertemplate: `COAL<br>${xLabel}: ${xFmt}<br>Depth: %{y:.1f} ${unit}<extra></extra>`
			})
		);
	}
	if (buckets.badhole.x.length > 0) {
		traces.push(
			buildBadholeFlagTrace({
				x: buckets.badhole.x,
				y: buckets.badhole.y,
				customdata: buckets.badhole.idx,
				hovertemplate: `BADHOLE<br>${xLabel}: ${xFmt}<br>Depth: %{y:.1f} ${unit}<extra></extra>`
			})
		);
	}

	// Decision boundaries as vertical lines spanning the plotted depth range.
	if (plotted > 0) {
		const span = [dMin, dMax];
		const gasName = isRho
			? `Gas: ρ_hc ≤ ${opts.gasCutoff.toFixed(2)}`
			: `Gas: Vp/Vs ≤ ${opts.gasCutoff.toFixed(2)}`;
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: gasName,
			x: [opts.gasCutoff, opts.gasCutoff],
			y: span,
			line: { color: '#ef4444', width: 1.2, dash: 'dot' },
			hoverinfo: 'skip'
		});
		if (opts.oilCutoff !== null) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: isRho
					? `Oil: ρ_hc ≥ ${opts.oilCutoff.toFixed(2)}`
					: `Oil: Vp/Vs ≥ ${opts.oilCutoff.toFixed(2)}`,
				x: [opts.oilCutoff, opts.oilCutoff],
				y: span,
				line: { color: '#16a34a', width: 1.2, dash: 'dot' },
				hoverinfo: 'skip'
			});
		}
	}

	baseLayout.xaxis.title = {
		text: isRho ? 'Apparent hydrocarbon density ρ_hc (g/cc)' : 'Vp/Vs (DTS / DTC)'
	};
	baseLayout.yaxis.title = { text: `Depth (${unit})` };
	baseLayout.yaxis.autorange = 'reversed';
	delete baseLayout.yaxis.range;

	const warning =
		plotted === 0
			? isRho
				? 'No valid ρ_hc samples (needs RHO_HC from a fluid-typing run with HCPV ≥ 0.01).'
				: 'No valid Vp/Vs samples (needs paired DTC and DTS logs).'
			: isRho
				? 'ρ_hc exists only where hydrocarbon pore volume is ≥ 0.01; water and shale are not shown.'
				: null;
	applyFluidTypingChrome(
		baseLayout,
		fluidTypingNotes({
			view,
			activeMethod: opts.activeMethod,
			hcPointCount,
			extraWarning: warning
		})
	);
	return { traces, layout: baseLayout };
}
