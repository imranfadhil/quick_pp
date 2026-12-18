<script lang="ts">
	import { browser } from '$app/environment';
	import { onDestroy } from 'svelte';
	import { api } from '$lib/api/client';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtNum } from '$lib/utils/formatters';
	import {
		buildPermRequestPayload,
		calculateMethodComparison,
		detectSwirrCurves
	} from '$lib/utils/methodComparison';
	import {
		bucklesHyperbolaCurve,
		computePermBucklesAnalysis,
		summarizeSelectedBucklesPoints,
		type PermBucklesBasis
	} from '$lib/utils/permBuckles';

	const pp = workbench.permParams;
	const ISO_BVW_VALUES = [0.02, 0.04, 0.06, 0.08, 0.12, 0.16] as const;

	let basisPref = $state<PermBucklesBasis | 'auto'>('auto');
	let colorBy = $state<'vsh' | 'zone' | 'depth'>('vsh');
	let cleanPayOnly = $state(false);
	let selectedIndices = $state<number[]>([]);
	let plotEl = $state<HTMLDivElement | null>(null);
	let plotly: typeof import('plotly.js-dist-min') | null = $state(null);
	let applyStatus = $state<string | null>(null);
	let applyError = $state<string | null>(null);
	let isApplying = $state(false);

	const availSwirrCurves = $derived(detectSwirrCurves(wellData.curves));
	const activeSwirrCurveName = $derived(
		pp.swirrCurve && availSwirrCurves.includes(pp.swirrCurve)
			? pp.swirrCurve
			: (availSwirrCurves[0] ?? '')
	);

	const analysis = $derived.by(() => {
		const curves = wellData.curves;
		const depths = curves['DEPT'] ?? curves['DEPTH'] ?? [];
		const badhole =
			curves['BADHOLE'] ?? curves['BAD_HOLE'] ?? curves['BAD_HOLE_FLAG'];
		const swirrArr = activeSwirrCurveName ? curves[activeSwirrCurveName] : undefined;
		return computePermBucklesAnalysis({
			depths,
			tvdss: curves['TVDSS'] ?? curves['TVD_SS'],
			tvd: curves['TVD'],
			visibleIndices: wellData.visibleIndices,
			phit: curves['PHIT'],
			phie: curves['PHIE'],
			swt: curves['SWT'],
			swe: curves['SWE'],
			sw: curves['SW'],
			swirr: swirrArr,
			vshale: curves['VSHALE'] ?? curves['VCLAY'],
			coalFlag: curves['COAL_FLAG'],
			vcoal: curves['VCOAL'],
			badhole,
			zones: wellData.zonesColumn,
			basis: basisPref,
			swMax: workbench.saturationParams.swPayCutoff ?? 0.65
		});
	});

	const plottedPoints = $derived(
		cleanPayOnly ? analysis.points.filter((p) => p.isCleanPay) : analysis.points
	);

	const selectedSummary = $derived(
		summarizeSelectedBucklesPoints(plottedPoints, selectedIndices)
	);

	// Reset selection on well/filter/basis changes
	$effect(() => {
		void workbench.projectId;
		void workbench.wellId;
		void basisPref;
		void cleanPayOnly;
		void wellData.visibleIndices;
		selectedIndices = [];
		applyStatus = null;
		applyError = null;
	});

	$effect(() => {
		if (!browser) return;
		let cancelled = false;
		import('plotly.js-dist-min')
			.then((mod) => {
				if (!cancelled) plotly = mod.default || mod;
			})
			.catch(() => {
				// Ignore lazy load error
			});
		return () => {
			cancelled = true;
		};
	});

	async function applyBvwToPerm(bvwVal: number, label: string) {
		if (!workbench.projectId || !workbench.wellId || !Number.isFinite(bvwVal) || bvwVal <= 0) return;
		const clamped = Number(Math.max(0.005, Math.min(0.25, bvwVal)).toFixed(4));
		pp.bvwIrr = clamped;
		pp.swirrMode = 'buckles';
		pp.swirrBasis = analysis.basisUsed;
		// Ensure active method uses Swirr if currently on Choo/Kozeny-Carman? Keep user's method,
		// just notify if Choo/KC doesn't use Swirr so we never silently override their chosen equation.
		isApplying = true;
		applyError = null;
		applyStatus = null;
		const wellGeneration = wellData.wellLoadGeneration;
		try {
			const body = buildPermRequestPayload({ save: false });
			const { data, error } = await api.POST(
				'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/permeability',
				{
					params: {
						path: { project_id: workbench.projectId, well_name: workbench.wellId }
					},
					body: body as any
				}
			);
			if (error || !data) {
				throw new Error(String((error as any)?.detail ?? 'Permeability update failed'));
			}
			wellData.mergeComputedCurves(data.data, data.stats);
			wellData.markModuleComputed('perm', data.data);
			wellData.permCoreMetrics = data.core_metrics;
			try {
				const comparison = await calculateMethodComparison('permeability');
				if (wellGeneration === wellData.wellLoadGeneration) {
					wellData.permeabilityComparison = comparison.data;
					wellData.permeabilityComparisonKey = comparison.key;
				}
			} catch {
				// Comparison failure shouldn't block Buckles apply feedback
			}
			const nonSwirrNote =
				pp.method === 'choo' || pp.method === 'kozeny_carman'
					? ` (active model is ${pp.method.toUpperCase()}; switch to Timur/Coates/Tixier/Morris-Biggs/Mod. M-Biggs to use Buckles Swirr)`
					: '';
			applyStatus = `Applied ${label} BVW_irr = ${clamped.toFixed(4)} (${analysis.basisUsed}) → Perm${nonSwirrNote}`;
		} catch (e: unknown) {
			applyError = e instanceof Error ? e.message : String(e);
		} finally {
			isApplying = false;
		}
	}

	const ZONE_PALETTE = [
		'#2563eb',
		'#16a34a',
		'#ea580c',
		'#9333ea',
		'#0891b2',
		'#be185d',
		'#ca8a04',
		'#475569'
	];

	$effect(() => {
		if (!plotEl || !plotly) return;
		const unit = depthDisplay.unit;
		const pts = plottedPoints;
		const maxPhiData = pts.length > 0 ? Math.max(...pts.map((p) => p.phi)) : 0.35;
		const maxPhiLocus =
			analysis.swirrLocus.length > 0
				? Math.max(...analysis.swirrLocus.map((p) => p.phi))
				: 0.35;
		const phiMax = Math.min(0.55, Math.max(0.35, Math.ceil(Math.max(maxPhiData, maxPhiLocus) * 20) / 20 + 0.05));

		const traces: Record<string, unknown>[] = [];
		const annotations: Record<string, unknown>[] = [];
		const shapes: Record<string, unknown>[] = [];

		// 1. Reference iso-BVW hyperbolas
		for (const bvw of ISO_BVW_VALUES) {
			if (bvw >= phiMax) continue;
			const c = bucklesHyperbolaCurve(bvw, phiMax);
			if (c.sw.length < 2) continue;
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `BVW ${bvw.toFixed(2)}`,
				x: c.sw,
				y: c.phi,
				line: { color: '#cbd5e1', width: 1, dash: 'dot' },
				hoverinfo: 'skip',
				showlegend: false
			});
			const lastIdx = c.sw.length - 1;
			annotations.push({
				x: c.sw[lastIdx],
				y: c.phi[lastIdx],
				text: bvw.toFixed(2),
				showarrow: false,
				xanchor: 'left',
				xshift: 2,
				font: { size: 8.5, color: '#94a3b8', family: 'JetBrains Mono' }
			});
		}

		// 2. Log (Sw, Phi) scatter points (single selectable trace so lasso indices map 1:1 to plottedPoints)
		if (pts.length > 0) {
			const xs = pts.map((p) => p.sw);
			const ys = pts.map((p) => p.phi);
			const hoverTexts = pts.map(
				(p) =>
					`Depth: ${fmtNum(depthFromMeters(p.depth, unit), 1)} ${unit}<br>` +
					`${analysis.phiCurveLabel}: ${p.phi.toFixed(3)} v/v<br>` +
					`${analysis.swCurveLabel}: ${p.sw.toFixed(3)} v/v<br>` +
					`BVW: ${p.bvw.toFixed(4)} v/v` +
					(p.vsh !== null ? `<br>VSH: ${p.vsh.toFixed(2)}` : '') +
					(p.zone ? `<br>Zone: ${p.zone}` : '') +
					(p.isCleanPay ? '<br><b>Clean Pay</b>' : '<br>Non-pay / shaly')
			);

			let marker: Record<string, unknown>;
			if (colorBy === 'vsh') {
				marker = {
					size: pts.map((p) => (p.isCleanPay ? 6 : 4.5)),
					opacity: pts.map((p) => (p.isCleanPay ? 0.85 : 0.35)),
					color: pts.map((p) => p.vsh ?? 0),
					colorscale: 'YlGnBu',
					reversescale: true,
					cmin: 0,
					cmax: 0.6,
					colorbar: {
						title: { text: 'Vsh', font: { size: 9 } },
						thickness: 10,
						len: 0.55,
						tickfont: { size: 8.5 }
					},
					line: { color: 'rgba(15,23,42,0.25)', width: 0.5 }
				};
			} else if (colorBy === 'depth') {
				const depthsDisp = pts.map((p) => depthFromMeters(p.depth, unit));
				marker = {
					size: pts.map((p) => (p.isCleanPay ? 6 : 4.5)),
					opacity: pts.map((p) => (p.isCleanPay ? 0.85 : 0.35)),
					color: depthsDisp,
					colorscale: 'Viridis',
					reversescale: true,
					colorbar: {
						title: { text: unit, font: { size: 9 } },
						thickness: 10,
						len: 0.55,
						tickfont: { size: 8.5 }
					},
					line: { color: 'rgba(15,23,42,0.25)', width: 0.5 }
				};
			} else {
				const zoneOrder = [...new Set(pts.map((p) => p.zone))];
				marker = {
					size: pts.map((p) => (p.isCleanPay ? 6 : 4.5)),
					opacity: pts.map((p) => (p.isCleanPay ? 0.88 : 0.35)),
					color: pts.map((p) => ZONE_PALETTE[zoneOrder.indexOf(p.zone) % ZONE_PALETTE.length]),
					line: { color: 'rgba(15,23,42,0.25)', width: 0.5 }
				};
			}

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Log (${analysis.phiCurveLabel} × ${analysis.swCurveLabel})`,
				x: xs,
				y: ys,
				text: hoverTexts,
				hovertemplate: '%{text}<extra></extra>',
				marker,
				selected: { marker: { opacity: 1, size: 7.5 } },
				unselected: { marker: { opacity: 0.2 } }
			});
		}

		// 3. Clean-pay P15 lower-envelope reference hyperbola
		if (analysis.p15Bvw !== null && analysis.p15Bvw > 0.002) {
			const c = bucklesHyperbolaCurve(analysis.p15Bvw, phiMax);
			if (c.sw.length >= 2) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `P15 Clean Pay BVW (${analysis.p15Bvw.toFixed(3)})`,
					x: c.sw,
					y: c.phi,
					line: { color: '#059669', width: 1.6, dash: 'dash' },
					hovertemplate: `P15 Lower-Envelope BVW_irr = ${analysis.p15Bvw.toFixed(4)} v/v<extra></extra>`
				});
			}
		}

		// 4. Active Buckles BVW_irr hyperbola (bold when Buckles mode is active)
		if (pp.swirrMode === 'buckles' || pp.bvwIrr > 0) {
			const c = bucklesHyperbolaCurve(pp.bvwIrr, phiMax);
			if (c.sw.length >= 2) {
				const isActive = pp.swirrMode === 'buckles';
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${isActive ? '★ ' : ''}Perm Buckles BVW (${pp.bvwIrr.toFixed(3)})`,
					x: c.sw,
					y: c.phi,
					line: {
						color: '#2563eb',
						width: isActive ? 2.6 : 1.3,
						dash: isActive ? 'solid' : 'dot'
					},
					hovertemplate: `Perm BVW_irr = ${pp.bvwIrr.toFixed(4)} v/v<extra></extra>`
				});
			}
		}

		// 5. Modelled / log SWIRR curve locus (dotted amber)
		if (analysis.swirrLocus.length >= 2) {
			const isActive = pp.swirrMode === 'curve';
			traces.push({
				type: 'scatter',
				mode: 'lines+markers',
				name: `${isActive ? '★ ' : ''}${activeSwirrCurveName || 'SWIRR'} Curve Locus`,
				x: analysis.swirrLocus.map((pt) => pt.swi),
				y: analysis.swirrLocus.map((pt) => pt.phi),
				line: { color: '#d97706', width: isActive ? 2.6 : 1.8, dash: 'dot' },
				marker: { size: 4.5, color: '#d97706' },
				text: analysis.swirrLocus.map(
					(pt) =>
						`${activeSwirrCurveName || 'SWIRR'}: ${pt.swi.toFixed(3)} @ φ ${pt.phi.toFixed(3)}<br>` +
						`Implied BVW_irr: ${pt.bvwIrr.toFixed(4)} v/v (n=${pt.count})`
				),
				hovertemplate: '%{text}<extra></extra>'
			});
		}

		// 6. Constant Swirr vertical line when Constant mode is active
		if (pp.swirrMode === 'constant') {
			shapes.push({
				type: 'line',
				x0: pp.swirr,
				x1: pp.swirr,
				y0: 0,
				y1: phiMax,
				line: { color: '#7c3aed', width: 2.2, dash: 'dashdot' }
			});
			annotations.push({
				x: pp.swirr,
				y: phiMax * 0.96,
				text: `★ Const Swirr ${pp.swirr.toFixed(2)}`,
				showarrow: false,
				xanchor: pp.swirr > 0.7 ? 'right' : 'left',
				xshift: pp.swirr > 0.7 ? -4 : 4,
				font: { size: 9.5, color: '#6d28d9', family: 'JetBrains Mono' },
				bgcolor: 'rgba(255,255,255,0.85)'
			});
		}

		// 7. Lasso selection hyperbola
		if (selectedSummary) {
			const c = bucklesHyperbolaCurve(selectedSummary.medianBvw, phiMax);
			if (c.sw.length >= 2) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Lasso BVW (${selectedSummary.medianBvw.toFixed(3)}, n=${selectedSummary.count})`,
					x: c.sw,
					y: c.phi,
					line: { color: '#dc2626', width: 2.2, dash: 'longdash' },
					hovertemplate: `Lasso Median BVW_irr = ${selectedSummary.medianBvw.toFixed(4)} v/v (n=${selectedSummary.count})<extra></extra>`
				});
			}
		}

		const layout: Record<string, unknown> = {
			dragmode: pts.length > 0 ? 'lasso' : 'zoom',
			margin: { l: 48, r: 22, t: 10, b: 40 },
			xaxis: {
				title: {
					text: `${analysis.swCurveLabel} / Swirr (v/v)`,
					font: { size: 11, family: 'Inter', color: '#0f172a' }
				},
				range: [0, 1.04],
				gridcolor: '#e2e8f0',
				zeroline: false,
				tickfont: { size: 10, family: 'JetBrains Mono', color: '#64748b' }
			},
			yaxis: {
				title: {
					text: `Porosity ${analysis.phiCurveLabel} (v/v)`,
					font: { size: 11, family: 'Inter', color: '#0f172a' }
				},
				range: [0, phiMax],
				gridcolor: '#e2e8f0',
				zeroline: false,
				tickfont: { size: 10, family: 'JetBrains Mono', color: '#64748b' }
			},
			shapes,
			annotations,
			legend: {
				orientation: 'h',
				x: 0,
				y: 1.02,
				yanchor: 'bottom',
				font: { size: 9, family: 'Inter' },
				bgcolor: 'rgba(255,255,255,0.7)'
			},
			paper_bgcolor: 'rgba(0,0,0,0)',
			plot_bgcolor: 'rgba(0,0,0,0)',
			autosize: true
		};

		const el = plotEl;
		void plotly
			.react(el, traces, layout, {
				displaylogo: false,
				responsive: true,
				modeBarButtonsToRemove: ['autoScale2d']
			})
			.then(() => {
				const gd = el as any;
				if (gd.removeAllListeners) {
					gd.removeAllListeners('plotly_selected');
					gd.removeAllListeners('plotly_deselect');
				}
				gd.on?.('plotly_selected', (ev: any) => {
					const ptsEv = ev?.points ?? [];
					// Only capture points from the Log scatter trace
					const idxs: number[] = [];
					for (const p of ptsEv) {
						if (typeof p.pointIndex === 'number' && p.data?.mode === 'markers') {
							idxs.push(p.pointIndex);
						}
					}
					selectedIndices = idxs;
				});
				gd.on?.('plotly_deselect', () => {
					selectedIndices = [];
				});
			});
	});

	$effect(() => {
		if (!browser || !plotEl) return;
		const el = plotEl;
		const observer = new ResizeObserver(() => {
			if (plotly && (el as HTMLDivElement & { _fullLayout?: unknown })._fullLayout) {
				void plotly.Plots.resize(el);
			}
		});
		observer.observe(el);
		return () => observer.disconnect();
	});

	onDestroy(() => {
		if (plotly && plotEl) plotly.purge(plotEl);
	});
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)] p-2 text-xs">
	<!-- Header & Controls -->
	<div class="flex flex-wrap items-center justify-between gap-1.5 pb-1">
		<div>
			<strong class="text-xs text-[var(--text-primary)]">Buckles &amp; Swirr Analysis (Φ vs Sw / Swirr)</strong>
			<p class="text-[10px] text-[var(--text-secondary)]">
				Visualizes active Swirr input against constant-BVW hyperbolas. Lasso a clean, high-column cluster to pick BVW_irr.
			</p>
		</div>
		<div class="flex flex-wrap items-center gap-1.5 text-[10px]">
			<div class="flex items-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
				<button
					type="button"
					onclick={() => (basisPref = 'effective')}
					class="rounded-2xs px-1.5 py-0.5 font-medium {analysis.basisUsed === 'effective'
						? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
						: 'text-[var(--text-secondary)]'}"
				>
					Effective (PHIE×SWE)
				</button>
				<button
					type="button"
					onclick={() => (basisPref = 'total')}
					class="rounded-2xs px-1.5 py-0.5 font-medium {analysis.basisUsed === 'total'
						? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
						: 'text-[var(--text-secondary)]'}"
				>
					Total (PHIT×SWT)
				</button>
			</div>
			<select
				bind:value={colorBy}
				class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] text-[var(--text-primary)]"
				title="Color scatter points by"
			>
				<option value="vsh">Color: Vshale</option>
				<option value="zone">Color: Zone</option>
				<option value="depth">Color: Depth</option>
			</select>
			<label class="flex items-center gap-1 text-[10px] text-[var(--text-secondary)] cursor-pointer">
				<input type="checkbox" bind:checked={cleanPayOnly} class="h-3 w-3" />
				<span>Clean pay only</span>
			</label>
		</div>
	</div>

	<!-- Irreducibility QC Banner -->
	<div
		class="mb-1.5 flex flex-wrap items-center justify-between gap-2 rounded-xs border px-2 py-1 text-[10px] {analysis.qcStatus === 'irreducible'
			? 'border-emerald-200 bg-emerald-50/80 text-emerald-950'
			: analysis.qcStatus === 'water_bearing'
				? 'border-rose-200 bg-rose-50/90 text-rose-950'
				: analysis.qcStatus === 'transition_or_multifacies'
					? 'border-amber-200 bg-amber-50/90 text-amber-950'
					: 'border-slate-200 bg-slate-50 text-slate-700'}"
	>
		<div class="min-w-0 flex-1">
			<span class="font-bold">
				{analysis.qcStatus === 'irreducible'
					? '✓ '
					: analysis.qcStatus === 'water_bearing'
						? '✕ '
						: analysis.qcStatus === 'transition_or_multifacies'
							? '⚠ '
							: 'ℹ '}{analysis.qcLabel}:
			</span>
			<span class="ml-1">{analysis.qcDetail}</span>
		</div>
		{#if analysis.cleanPayCount >= 3}
			<div class="mono-num flex shrink-0 items-center gap-2 text-[9.5px]">
				<span>P15: <strong>{fmtNum(analysis.p15Bvw, 3)}</strong></span>
				<span>Med: <strong>{fmtNum(analysis.medianBvw, 3)}</strong></span>
				<span>IQR/Med: <strong>{fmtNum(analysis.iqrOverMedian, 2)}</strong></span>
				{#if analysis.depthBvwCorr !== null}
					<span>r({analysis.depthAxisUsed}): <strong>{analysis.depthBvwCorr >= 0 ? '+' : ''}{fmtNum(analysis.depthBvwCorr, 2)}</strong></span>
				{/if}
			</div>
		{/if}
	</div>

	<!-- Plotly Canvas -->
	<div bind:this={plotEl} class="min-h-64 flex-1"></div>

	<!-- Action Footer -->
	<div class="mt-1 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-1.5 text-[10px]">
		<div class="flex flex-wrap items-center gap-1.5">
			{#if analysis.p15Bvw !== null}
				<button
					type="button"
					disabled={isApplying}
					onclick={() => applyBvwToPerm(analysis.p15Bvw!, 'P15 Clean Pay')}
					class="h-6 rounded-xs border border-emerald-300 bg-emerald-50 px-2 font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-50"
					title="Set Perm Buckles BVW_irr to clean-pay P15 lower envelope and run Permeability"
				>
					Apply P15 BVW_irr ({analysis.p15Bvw.toFixed(3)}) → Perm
				</button>
			{/if}
			{#if selectedSummary}
				<button
					type="button"
					disabled={isApplying}
					onclick={() => applyBvwToPerm(selectedSummary.medianBvw, `Lasso (n=${selectedSummary.count})`)}
					class="h-6 rounded-xs border border-red-300 bg-red-50 px-2 font-semibold text-red-800 hover:bg-red-100 disabled:opacity-50"
					title="Set Perm Buckles BVW_irr to median BVW of lassoed points and run Permeability"
				>
					Apply Lasso BVW_irr ({selectedSummary.medianBvw.toFixed(3)}, n={selectedSummary.count}) → Perm
				</button>
				<button
					type="button"
					onclick={() => (selectedIndices = [])}
					class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
				>
					Clear Lasso
				</button>
			{/if}
		</div>
		<div class="mono-num text-[9.5px] text-[var(--text-muted)]">
			Active: <strong class="text-[var(--text-primary)]">{pp.swirrMode}</strong>
			{#if pp.swirrMode === 'buckles'}
				(BVW_irr={pp.bvwIrr.toFixed(3)})
			{:else if pp.swirrMode === 'constant'}
				(Swirr={pp.swirr.toFixed(2)})
			{:else}
				({activeSwirrCurveName || 'SWIRR'})
			{/if}
		</div>
	</div>
	{#if applyStatus}
		<div class="mt-1 text-[10px] font-medium text-[var(--status-ok)]">{applyStatus}</div>
	{/if}
	{#if applyError}
		<div class="mt-1 text-[10px] text-[var(--status-error)]">{applyError}</div>
	{/if}
</div>
