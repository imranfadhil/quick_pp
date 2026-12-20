<script lang="ts">
	import { browser } from '$app/environment';
	import { onDestroy, onMount } from 'svelte';
	import { postJson } from '$lib/api/client';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData, type CoreParityCell } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtDepth, fmtNum } from '$lib/utils/formatters';
	import { satBasisCurves } from '$lib/utils/satBasis';
	import {
		diagnosisColorHex,
		diagnosisGlyph,
		getCellDiagnosis,
		recommendedActionLabel,
		statusBadgeClasses
	} from '$lib/utils/coreParityTriage';

	const PALETTE = [
		'#2563EB',
		'#DC2626',
		'#059669',
		'#D97706',
		'#7C3AED',
		'#0891B2',
		'#DB2777',
		'#4F46E5',
		'#65A30D',
		'#EA580C'
	];

	const MARKER_SYMBOLS = [
		'circle',
		'square',
		'diamond',
		'triangle-up',
		'cross',
		'x',
		'triangle-down',
		'star',
		'hexagon',
		'pentagon'
	];

	let plotEl = $state<HTMLDivElement | null>(null);
	let PlotlyLib: any = $state(null);
	let applyingSingleShift = $state(false);
	let shiftMsg = $state<string | null>(null);

	let result = $derived(projectData.multiWellCoreParityResult);
	let prop = $derived(workbench.mwCoreParityProperty);
	let tab = $derived(workbench.mwCoreParityChartTab);
	let colorBy = $derived(workbench.mwCoreParityColorBy);

	let selectedCell = $derived.by((): CoreParityCell | null => {
		const sel = workbench.mwCoreParitySelectedCell;
		if (!result?.cells?.length) return null;
		if (sel) {
			return (
				result.cells.find(
					(c) => c.well_name === sel.well_name && c.zone === sel.zone
				) ?? null
			);
		}
		return result.cells[0] ?? null;
	});

	onMount(async () => {
		if (!browser) return;
		const mod = await import('plotly.js-dist-min');
		PlotlyLib = mod.default ?? mod;
		if (!projectData.multiWellCoreParityResult && !projectData.isComputingCoreParity) {
			void ensureCoreParityLoaded();
		}
	});

	async function ensureCoreParityLoaded() {
		if (!workbench.projectId || projectData.wells.length === 0) return;
		projectData.isComputingCoreParity = true;
		try {
			const cp = projectData.mwCoreParityParams;
			const poroCurve =
				cp.poroCurve === 'AUTO' ? satBasisCurves(projectData.poroSatBasis).phi : cp.poroCurve;
			const wellNames =
				projectData.selectedWellNames.length > 0 &&
				projectData.selectedWellNames.length < projectData.wells.length
					? projectData.selectedWellNames
					: null;
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/multi_well_qaqc/core_parity`,
				{
					well_names: wellNames,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					fault_blocks:
						workbench.selectedBlocks.length > 0 ? workbench.selectedBlocks : null,
					pressure_systems:
						workbench.selectedPressureSystems.length > 0
							? workbench.selectedPressureSystems
							: null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					poro_curve: poroCurve,
					perm_curve: cp.permCurve,
					exclude_badhole: cp.excludeBadhole,
					exclude_coal: cp.excludeCoal,
					exclude_shoulder_beds: cp.excludeShoulderBeds,
					smooth_core_window_m: cp.smoothCoreWindowM,
					run_lag_scan: cp.runLagScan,
					max_shift_m: cp.maxShiftM,
					lag_step_m: 0.1,
					bias_warn: cp.biasWarn,
					rmse_warn: cp.rmseWarn,
					rmse_bad: cp.rmseBad,
					ccc_warn: cp.cccWarn,
					min_samples: cp.minSamples
				}
			);
			projectData.multiWellCoreParityResult = res;
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to compute field core parity QC';
		} finally {
			projectData.isComputingCoreParity = false;
		}
	}

	function buildParityScatterTraces(
		pts: Array<{
			well_name: string;
			zone: string;
			depth: number;
			core: number;
			log: number;
			diagnosis: string;
			shoulder?: boolean;
		}>,
		hovertemplate: string,
		sel: { well_name: string; zone: string } | null,
		dimOpacity: number
	): any[] {
		const out: any[] = [];
		const isDual = colorBy === 'zone-well' || colorBy === 'well-zone';
		const primaryKey = (p: (typeof pts)[number]) =>
			colorBy === 'well' || colorBy === 'well-zone'
				? p.well_name
				: colorBy === 'zone' || colorBy === 'zone-well'
					? p.zone
					: p.diagnosis;
		const secondaryKey = (p: (typeof pts)[number]) =>
			colorBy === 'zone-well' ? p.well_name : colorBy === 'well-zone' ? p.zone : null;

		const symbolMap = new Map<string, string>();
		if (isDual) {
			let sIdx = 0;
			for (const p of pts) {
				const sk = secondaryKey(p)!;
				if (!symbolMap.has(sk)) {
					symbolMap.set(sk, MARKER_SYMBOLS[sIdx++ % MARKER_SYMBOLS.length]);
				}
			}
		}

		const grouped = new Map<
			string,
			{ x: number[]; y: number[]; text: string[]; symbols: string[]; color: string }
		>();
		let idx = 0;
		for (const p of pts) {
			const k = primaryKey(p);
			if (!grouped.has(k)) {
				grouped.set(k, {
					x: [],
					y: [],
					text: [],
					symbols: [],
					color:
						colorBy === 'diagnosis'
							? diagnosisColorHex(k)
							: PALETTE[idx++ % PALETTE.length]
				});
			}
			const g = grouped.get(k)!;
			g.x.push(p.core);
			g.y.push(p.log);
			g.text.push(
				`${p.well_name} · ${p.zone} @ ${fmtDepth(depthFromMeters(p.depth, depthDisplay.unit), depthDisplay.unit)}${p.shoulder ? ' [shoulder]' : ''}`
			);
			if (isDual) {
				g.symbols.push(symbolMap.get(secondaryKey(p)!) ?? 'circle');
			}
		}

		let firstColorTrace = true;
		for (const [name, g] of grouped.entries()) {
			const trace: any = {
				type: 'scatter',
				mode: 'markers',
				name,
				x: g.x,
				y: g.y,
				text: g.text,
				marker: {
					size: sel ? 5 : isDual ? 6.5 : 6,
					color: g.color,
					opacity: sel ? dimOpacity : 0.8,
					...(isDual ? { symbol: g.symbols } : {})
				},
				hovertemplate
			};
			if (isDual) {
				trace.legendgroup = 'color';
				if (firstColorTrace) {
					trace.legendgrouptitle = {
						text: colorBy === 'zone-well' ? 'Zone (Color)' : 'Well (Color)'
					};
					firstColorTrace = false;
				}
			}
			out.push(trace);
		}

		if (isDual) {
			let firstShapeTrace = true;
			for (const [label, sym] of symbolMap.entries()) {
				const keyTrace: any = {
					type: 'scatter',
					mode: 'markers',
					name: label,
					x: [null],
					y: [null],
					marker: {
						size: 6.5,
						color: '#334155',
						symbol: sym
					},
					hoverinfo: 'skip',
					legendgroup: 'shape'
				};
				if (firstShapeTrace) {
					keyTrace.legendgrouptitle = {
						text: colorBy === 'zone-well' ? 'Well (Shape)' : 'Zone (Shape)'
					};
					firstShapeTrace = false;
				}
				out.push(keyTrace);
			}
		}
		return out;
	}

	onDestroy(() => {
		if (PlotlyLib && plotEl) {
			try {
				PlotlyLib.purge(plotEl);
			} catch {
				// ignore
			}
		}
	});

	function buildFigure() {
		const traces: any[] = [];
		const baseLayout: any = {
			margin: { l: 50, r: 16, t: 28, b: 42 },
			paper_bgcolor: '#FFFFFF',
			plot_bgcolor: '#F8FAFC',
			font: { family: 'Inter, system-ui, sans-serif', size: 10.5, color: '#0F172A' },
			legend: {
				orientation: 'h',
				y: -0.22,
				x: 0,
				font: { size: 9.5 }
			},
			hovermode: 'closest'
		};

		if (!result) return { traces, layout: baseLayout };

		const sel = workbench.mwCoreParitySelectedCell;

		if (tab === 'crossplot') {
			if (prop === 'perm') {
				const pts = (result.perm_scatter_points ?? []).filter((p) => !p.excluded);
				const allVals = pts.flatMap((p) => [p.core, p.log]).filter((v) => v > 0);
				const minE = allVals.length ? Math.floor(Math.log10(Math.min(...allVals))) : -2;
				const maxE = allVals.length ? Math.ceil(Math.log10(Math.max(...allVals))) : 4;
				const lo = Math.pow(10, minE);
				const hi = Math.pow(10, maxE);

				traces.push(
					{
						type: 'scatter',
						mode: 'lines',
						name: '1:1',
						x: [lo, hi],
						y: [lo, hi],
						line: { color: '#0F172A', width: 1.5, dash: 'dash' },
						hoverinfo: 'skip'
					},
					{
						type: 'scatter',
						mode: 'lines',
						name: '±0.5 dec',
						x: [lo, hi, null, lo, hi],
						y: [lo * 3.162, hi * 3.162, null, lo / 3.162, hi / 3.162],
						line: { color: '#94A3B8', width: 1, dash: 'dot' },
						hoverinfo: 'skip'
					}
				);

				traces.push(
					...buildParityScatterTraces(
						pts,
						'%{text}<br>CPERM: %{x:.2f} mD<br>Log K: %{y:.2f} mD<extra></extra>',
						sel,
						0.25
					)
				);
				if (sel) {
					const hiPts = pts.filter(
						(p) => p.well_name === sel.well_name && p.zone === sel.zone
					);
					if (hiPts.length > 0) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `${sel.well_name} · ${sel.zone}`,
							x: hiPts.map((p) => p.core),
							y: hiPts.map((p) => p.log),
							text: hiPts.map(
							(p) =>
								`${p.well_name} · ${p.zone} @ ${fmtDepth(depthFromMeters(p.depth, depthDisplay.unit), depthDisplay.unit)}`
						),
							marker: {
								size: 8,
								color: '#1D4ED8',
								line: { color: '#FFFFFF', width: 1 }
							},
							hovertemplate: '%{text}<br>CPERM: %{x:.2f} mD<br>Log K: %{y:.2f} mD<extra></extra>'
						});
					}
				}
				baseLayout.xaxis = { title: 'Core CPERM (mD)', type: 'log', range: [minE, maxE] };
				baseLayout.yaxis = { title: `Log ${result.perm_curve} (mD)`, type: 'log', range: [minE, maxE] };
				return { traces, layout: baseLayout };
			}

			if (prop === 'cgd') {
				const cellsWithCgd = result.cells.filter((c) => c.cgd.count > 0 && c.cgd.mean_cgd != null && c.cgd.mean_rho_ma != null);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '1:1',
					x: [2.5, 2.95],
					y: [2.5, 2.95],
					line: { color: '#0F172A', width: 1.5, dash: 'dash' },
					hoverinfo: 'skip'
				});
				traces.push({
					type: 'scatter',
					mode: 'markers+text',
					name: 'Well × Zone Mean',
					x: cellsWithCgd.map((c) => c.cgd.mean_cgd),
					y: cellsWithCgd.map((c) => c.cgd.mean_rho_ma),
					text: cellsWithCgd.map((c) => `${c.well_name}·${c.zone}`),
					textposition: 'top center',
					textfont: { size: 9 },
					marker: {
						size: 9,
						color: cellsWithCgd.map((c) =>
							Math.abs(c.cgd.bias_gcc ?? 0) >= 0.03 ? '#DC2626' : '#059669'
						)
					},
					hovertemplate: '%{text}<br>Core CGD: %{x:.3f} g/cc<br>Model ρ_ma: %{y:.3f} g/cc<extra></extra>'
				});
				baseLayout.xaxis = { title: 'Mean Core Grain Density CGD (g/cc)', range: [2.55, 2.9] };
				baseLayout.yaxis = { title: 'Model Matrix Density ρ_ma (g/cc)', range: [2.55, 2.9] };
				return { traces, layout: baseLayout };
			}

			// Porosity 1:1 Parity Crossplot
			const pts = (result.scatter_points ?? []).filter((p) => !p.excluded);
			const maxP = Math.min(
				0.5,
				Math.max(0.35, ...pts.map((p) => Math.max(p.core, p.log))) * 1.08
			);
			traces.push(
				{
					type: 'scatter',
					mode: 'lines',
					name: '1:1',
					x: [0, maxP],
					y: [0, maxP],
					line: { color: '#0F172A', width: 1.5, dash: 'dash' },
					hoverinfo: 'skip'
				},
				{
					type: 'scatter',
					mode: 'lines',
					name: '±2 p.u.',
					x: [0, maxP, null, 0.02, maxP],
					y: [0.02, maxP + 0.02, null, 0, maxP - 0.02],
					line: { color: '#94A3B8', width: 1, dash: 'dot' },
					hoverinfo: 'skip'
				}
			);

			traces.push(
				...buildParityScatterTraces(
					pts,
					`%{text}<br>CPORE: %{x:.3f}<br>${result.poro_curve}: %{y:.3f}<extra></extra>`,
					sel,
					0.2
				)
			);

			if (sel) {
				const hiPts = pts.filter(
					(p) => p.well_name === sel.well_name && p.zone === sel.zone
				);
				if (hiPts.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `${sel.well_name} · ${sel.zone}`,
						x: hiPts.map((p) => p.core),
						y: hiPts.map((p) => p.log),
						text: hiPts.map(
							(p) =>
								`${p.well_name} · ${p.zone} @ ${fmtDepth(depthFromMeters(p.depth, depthDisplay.unit), depthDisplay.unit)}`
						),
						marker: {
							size: 8,
							color: '#1D4ED8',
							line: { color: '#FFFFFF', width: 1 }
						},
						hovertemplate: `%{text}<br>CPORE: %{x:.3f}<br>${result.poro_curve}: %{y:.3f}<extra></extra>`
					});
				}
			}

			baseLayout.xaxis = { title: 'Core Porosity CPORE (v/v)', range: [0, maxP] };
			baseLayout.yaxis = { title: `Log ${result.poro_curve} (v/v)`, range: [0, maxP] };
			return { traces, layout: baseLayout };
		}

		if (tab === 'forest') {
			// Bias + IQR Forest Plot sorted by bias
			const rows = result.cells
				.filter((c) =>
					prop === 'perm'
						? c.perm.count > 0 && c.perm.log10_bias != null
						: prop === 'cgd'
							? c.cgd.count > 0 && c.cgd.bias_gcc != null
							: c.poro.count > 0 && c.poro.bias != null
				)
				.map((c) => {
					const diag = getCellDiagnosis(c, prop);
					const val =
						prop === 'perm'
							? (c.perm.log10_bias ?? 0)
							: prop === 'cgd'
								? (c.cgd.bias_gcc ?? 0)
								: (c.poro.bias ?? 0) * 100;
					const p25 =
						prop === 'perm'
							? (c.perm.p25_err ?? val)
							: prop === 'poro'
								? (c.poro.p25_err ?? 0) * 100
								: val;
					const p75 =
						prop === 'perm'
							? (c.perm.p75_err ?? val)
							: prop === 'poro'
								? (c.poro.p75_err ?? 0) * 100
								: val;
					return {
						label: `${c.well_name} · ${c.zone}`,
						val,
						errPlus: Math.max(0, p75 - val),
						errMinus: Math.max(0, val - p25),
						color: diagnosisColorHex(diag.primary_diagnosis)
					};
				})
				.sort((a, b) => a.val - b.val);

			const tol =
				prop === 'perm'
					? 0.3
					: prop === 'cgd'
						? 0.03
						: projectData.mwCoreParityParams.biasWarn * 100;

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Mean Bias (IQR)',
				y: rows.map((r) => r.label),
				x: rows.map((r) => r.val),
				error_x: {
					type: 'data',
					symmetric: false,
					array: rows.map((r) => r.errPlus),
					arrayminus: rows.map((r) => r.errMinus),
					color: '#64748B',
					thickness: 1.3
				},
				marker: {
					size: 8,
					color: rows.map((r) => r.color)
				},
				hovertemplate:
					prop === 'perm'
						? '%{y}<br>Log₁₀ Bias: %{x:+.2f} dec<extra></extra>'
						: prop === 'cgd'
							? '%{y}<br>Δρ_ma: %{x:+.3f} g/cc<extra></extra>'
							: '%{y}<br>Bias: %{x:+.2f} p.u.<extra></extra>'
			});

			baseLayout.margin = { l: 120, r: 16, t: 22, b: 42 };
			baseLayout.xaxis = {
				title:
					prop === 'perm'
						? 'Log₁₀ Bias (Log − Core, dec)'
						: prop === 'cgd'
							? 'Matrix Density Bias (ρ_ma − CGD, g/cc)'
							: `Bias (${result.poro_curve} − CPORE, p.u.)`,
				zeroline: true,
				zerolinecolor: '#0F172A',
				zerolinewidth: 1.5
			};
			baseLayout.yaxis = { automargin: true };
			baseLayout.shapes = [
				{
					type: 'rect',
					xref: 'x',
					yref: 'paper',
					x0: -tol,
					x1: tol,
					y0: 0,
					y1: 1,
					fillcolor: 'rgba(16, 185, 129, 0.12)',
					line: { width: 0 }
				}
			];
			return { traces, layout: baseLayout };
		}

		// Lag Correlogram Tab
		const lag = selectedCell?.lag;
		if (!lag?.evaluated || !lag.profile?.length) {
			baseLayout.annotations = [
				{
					text: 'Select a cored Well × Zone cell with ≥ 4 plugs to view lag correlogram',
					xref: 'paper',
					yref: 'paper',
					x: 0.5,
					y: 0.5,
					showarrow: false,
					font: { size: 11, color: '#64748B' }
				}
			];
			return { traces, layout: baseLayout };
		}

		traces.push(
			{
				type: 'scatter',
				mode: 'lines',
				name: 'Unbiased RMSE (v/v)',
				x: lag.profile.map((p) => p.lag_m),
				y: lag.profile.map((p) => p.unbiased_rmse),
				line: { color: '#7C3AED', width: 2 },
				hovertemplate: 'Lag: %{x:+.2f} m<br>uRMSE: %{y:.4f} v/v<extra></extra>'
			},
			{
				type: 'scatter',
				mode: 'lines',
				name: 'Pearson r',
				x: lag.profile.map((p) => p.lag_m),
				y: lag.profile.map((p) => p.pearson_r),
				yaxis: 'y2',
				line: { color: '#059669', width: 1.5, dash: 'dot' },
				hovertemplate: 'Lag: %{x:+.2f} m<br>Pearson r: %{y:.3f}<extra></extra>'
			},
			{
				type: 'scatter',
				mode: 'markers',
				name: `Best (${lag.best_lag_m >= 0 ? '+' : ''}${lag.best_lag_m.toFixed(2)}m)`,
				x: [lag.best_lag_m],
				y: [lag.best_unbiased_rmse],
				marker: { size: 10, color: '#DC2626', symbol: 'star' },
				hovertemplate: 'Optimal Lag: %{x:+.2f} m<br>Best uRMSE: %{y:.4f}<extra></extra>'
			}
		);

		baseLayout.margin = { l: 50, r: 44, t: 28, b: 42 };
		baseLayout.title = {
			text: `${selectedCell?.well_name} · ${selectedCell?.zone} Lag Scan`,
			font: { size: 11 }
		};
		baseLayout.xaxis = { title: 'Core Depth Shift Δz (m, +Down / −Up)', zeroline: true };
		baseLayout.yaxis = { title: 'Unbiased RMSE (v/v)' };
		baseLayout.yaxis2 = {
			title: 'Pearson r',
			overlaying: 'y',
			side: 'right',
			range: [-0.2, 1.05],
			showgrid: false
		};
		return { traces, layout: baseLayout };
	}

	$effect(() => {
		void result;
		void prop;
		void tab;
		void colorBy;
		void workbench.mwCoreParitySelectedCell;
		if (!PlotlyLib || !plotEl) return;
		const { traces, layout } = buildFigure();
		void PlotlyLib.react(plotEl, traces, layout, {
			responsive: true,
			displayModeBar: true,
			modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d']
		});
	});

	async function applySelectedLagShift() {
		if (!workbench.projectId || !selectedCell?.lag?.evaluated) return;
		applyingSingleShift = true;
		shiftMsg = null;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/multi_well_qaqc/batch_core_shift`,
				{
					shifts: [
						{
							well_name: selectedCell.well_name,
							zone: selectedCell.zone === 'ALL' ? null : selectedCell.zone,
							delta_m: selectedCell.lag.best_lag_m
						}
					],
					poro_curve: result?.poro_curve ?? 'PHIT',
					incremental: true,
					save: true
				}
			);
			const r0 = res?.results?.[0];
			const r0ShiftDisp = r0 ? depthFromMeters(r0.delta_m, depthDisplay.unit) : 0;
			shiftMsg = r0
				? `Shifted ${r0.well_name} (${r0ShiftDisp >= 0 ? '+' : ''}${fmtNum(r0ShiftDisp, 2)}${depthDisplay.unit}): RMSE ${fmtNum(r0.before_rmse, 3)} → ${fmtNum(r0.after_rmse, 3)} ✓`
				: 'Applied shift ✓';
			// Trigger parity refresh by nudging a custom event caught by MultiWellQaqc
			window.dispatchEvent(new CustomEvent('quickpp:refresh-core-parity'));
		} catch (e: any) {
			shiftMsg = e?.message || 'Failed to apply core shift';
		} finally {
			applyingSingleShift = false;
		}
	}

	async function openCellInSingleWell(cell: CoreParityCell) {
		const diag = getCellDiagnosis(cell, prop);
		if (diag.recommended_action === 'perm_transform') {
			workbench.multiWellStep = 'perm-transform';
			return;
		}
		await projectData.selectWell(cell.well_name);
		workbench.scope = 'single-well';
		if (cell.zone && cell.zone !== 'ALL') {
			workbench.selectedZones = [cell.zone];
		}
		if (diag.recommended_action === 'core_shift' || diag.recommended_action === 'core_overburden') {
			workbench.singleWellStep = 'scal';
		} else if (diag.recommended_action === 'badhole_recon') {
			workbench.singleWellStep = 'qaqc';
		} else {
			workbench.singleWellStep = 'litho-poro';
			workbench.crossplotTemplateOverride = 'core-qc';
			workbench.coreQcView = 'poro';
		}
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<!-- Chart Tab Header -->
	<div
		class="flex h-8 shrink-0 items-center justify-between gap-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 text-[10.5px]"
	>
		<div class="flex items-center gap-1">
			{#each [['crossplot', '1:1 Parity'], ['forest', 'Bias Forest'], ['lag', 'Lag Scan']] as [tKey, tLbl]}
				<button
					type="button"
					onclick={() => (workbench.mwCoreParityChartTab = tKey as any)}
					class="whitespace-nowrap rounded-xs px-2 py-0.5 font-medium transition-colors {tab === tKey
						? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					{tLbl}
				</button>
			{/each}
		</div>

		{#if tab === 'crossplot' && prop !== 'cgd'}
			<select
				aria-label="Color and shape encoding"
				bind:value={workbench.mwCoreParityColorBy}
				class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] font-medium"
			>
				<option value="diagnosis">Color: Diagnosis</option>
				<option value="well">Color: Well</option>
				<option value="zone">Color: Zone</option>
				<option value="zone-well">Zone (Color) · Well (Shape)</option>
				<option value="well-zone">Well (Color) · Zone (Shape)</option>
			</select>
		{/if}
	</div>

	<!-- Plotly Chart Container -->
	<div class="relative min-h-[220px] flex-1 overflow-hidden p-1">
		<div bind:this={plotEl} class="h-full w-full"></div>
	</div>

	<!-- Pinned Selected Cell Root-Cause Diagnostic Card -->
	{#if selectedCell}
		{@const diag = getCellDiagnosis(selectedCell, prop)}
		<div
			class="max-h-[42%] shrink-0 overflow-y-auto border-t border-[var(--border-hairline)] bg-[var(--bg-app)] p-2.5 text-[11px]"
		>
			<div class="flex items-start justify-between gap-2">
				<div class="min-w-0">
					<div class="flex items-center gap-1.5">
						<span class="mono-num font-bold text-[var(--text-primary)] truncate">
							{selectedCell.well_name} · {selectedCell.zone}
						</span>
						<span
							class="inline-flex items-center gap-0.5 rounded-xs border px-1.5 py-0.2 text-[9.5px] font-semibold {statusBadgeClasses(
								diag.status
							)}"
						>
							{diagnosisGlyph(diag.primary_diagnosis)} {diag.diagnosis_label}
						</span>
					</div>
					<div class="mt-0.5 text-[10px] text-[var(--text-muted)]">
						{#if prop === 'poro'}
							{selectedCell.poro.curve}: n={selectedCell.poro.count} · Bias={selectedCell.poro.bias !=
							null
								? `${selectedCell.poro.bias >= 0 ? '+' : ''}${(selectedCell.poro.bias * 100).toFixed(1)} p.u.`
								: '—'} · RMSE={selectedCell.poro.rmse != null
								? `${(selectedCell.poro.rmse * 100).toFixed(1)} p.u.`
								: '—'} · CCC={fmtNum(selectedCell.poro.ccc, 2)} · RMA slope={fmtNum(
								selectedCell.poro.rma_slope,
								2
							)}
						{:else if prop === 'perm'}
							{selectedCell.perm.curve}: n={selectedCell.perm.count} · Log RMSE={fmtNum(
								selectedCell.perm.log10_rmse,
								2
							)} · Factor={fmtNum(selectedCell.perm.factor_error, 2)}×
						{:else}
							CGD: n={selectedCell.cgd.count} · Mean={fmtNum(selectedCell.cgd.mean_cgd, 3)} vs
							ρ_ma={fmtNum(selectedCell.cgd.mean_rho_ma, 3)} g/cc
						{/if}
					</div>
				</div>
				<button
					type="button"
					onclick={() => openCellInSingleWell(selectedCell)}
					class="shrink-0 rounded-xs border border-blue-200 bg-blue-50 px-2 py-0.5 text-[10px] font-semibold text-blue-700 hover:bg-blue-100"
				>
					{recommendedActionLabel(diag.recommended_action)}
				</button>
			</div>

			<!-- Quick Basis & Grain Density Chips -->
			<div class="mt-1.5 flex flex-wrap gap-1 text-[9.5px]">
				{#if selectedCell.alt_poro.count > 0 && prop === 'poro'}
					<span class="mono-num rounded-xs border border-slate-200 bg-white px-1.5 py-0.5 text-slate-700">
						Alt {selectedCell.alt_poro.curve}: RMSE {fmtNum(selectedCell.alt_poro.rmse, 3)} · Bias
						{selectedCell.alt_poro.bias != null
							? `${selectedCell.alt_poro.bias >= 0 ? '+' : ''}${(selectedCell.alt_poro.bias * 100).toFixed(1)}pu`
							: '—'}
					</span>
				{/if}
				{#if selectedCell.cgd.count > 0}
					<span class="mono-num rounded-xs border border-slate-200 bg-white px-1.5 py-0.5 text-slate-700">
						CGD {fmtNum(selectedCell.cgd.mean_cgd, 3)} vs ρ_ma {fmtNum(selectedCell.cgd.mean_rho_ma, 3)}
					</span>
				{/if}
				{#if selectedCell.provenance.shoulder_plug_pct > 0}
					<span class="mono-num rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-amber-800">
						Shoulder plugs: {selectedCell.provenance.shoulder_plug_pct.toFixed(0)}%
					</span>
				{/if}
			</div>

			<!-- Petrophysical Sub-Hints -->
			{#if diag.sub_hints.length > 0}
				<ul class="mt-1.5 space-y-1 text-[10px] text-[var(--text-secondary)]">
					{#each diag.sub_hints as hint}
						<li class="rounded-xs border border-amber-200/80 bg-amber-50/60 px-2 py-1 text-amber-950">
							{hint}
						</li>
					{/each}
				</ul>
			{/if}

			<!-- Multi-Barrel Run Lags & Quick Shift Action -->
			{#if selectedCell.core_runs?.length >= 2}
				<div class="mt-1.5 rounded-xs border border-violet-200 bg-violet-50/50 p-1.5 text-[10px]">
					<div class="font-semibold text-violet-900">Per-Barrel Lag Scan ({selectedCell.core_runs.length} runs):</div>
					<div class="mt-0.5 flex flex-wrap gap-1.5">
						{#each selectedCell.core_runs as rl}
							<span class="mono-num rounded-2xs bg-white px-1.5 py-0.2 border border-violet-200 text-violet-900">
								{rl.label} (n={rl.plug_count}): {rl.best_lag_m >= 0 ? '+' : ''}{rl.best_lag_m.toFixed(2)}m
							</span>
						{/each}
					</div>
				</div>
			{/if}

			{#if selectedCell.lag?.evaluated && Math.abs(selectedCell.lag.best_lag_m) >= 0.25 && selectedCell.lag.confidence !== 'low'}
				<div class="mt-2 flex items-center justify-between gap-2 rounded-xs border border-violet-200 bg-violet-50 px-2 py-1">
					<span class="mono-num text-[10px] text-violet-950">
						Suggested shift: <strong>{selectedCell.lag.best_lag_m >= 0 ? '+' : ''}{selectedCell.lag.best_lag_m.toFixed(2)} m</strong>
						(uRMSE −{selectedCell.lag.rmse_reduction_pct.toFixed(0)}%, {selectedCell.lag.confidence})
					</span>
					<button
						type="button"
						disabled={applyingSingleShift}
						onclick={applySelectedLagShift}
						class="shrink-0 rounded-xs bg-violet-700 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-violet-800 disabled:opacity-50"
					>
						{applyingSingleShift ? 'Shifting…' : 'Apply Shift & Save'}
					</button>
				</div>
			{/if}

			{#if shiftMsg}
				<div class="mono-num mt-1.5 rounded-xs border border-emerald-200 bg-emerald-50 px-2 py-1 text-[10px] text-emerald-800">
					{shiftMsg}
				</div>
			{/if}
		</div>
	{/if}
</div>
