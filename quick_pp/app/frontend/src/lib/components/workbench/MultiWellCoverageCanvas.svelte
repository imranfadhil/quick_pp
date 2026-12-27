<script lang="ts">
	import type { WellSummaryItem } from '$lib/api/schema';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import {
		ALL_MATRIX_CURVES,
		CURVE_GROUPS,
		CURVE_META,
		buildCurveCoverageCsv,
		coverageTierGlyph,
		formatCurveHeaderTitle,
		getCurveCellStatus,
		type CoverageTier,
		type CurveGroupId
	} from '$lib/utils/curveAvailability';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { downloadCsv } from '$lib/utils/formatters';
	import { toFiniteOrNull } from '$lib/utils/numericGuards';

	type CanvasMode = 'heatmap' | 'depth-spans';
	type SpanAxisMode = 'by-well' | 'by-curve';

	let canvasMode = $state<CanvasMode>('heatmap');
	let groupFilter = $state<'all' | CurveGroupId>('all');
	let transposed = $state(false);
	let hideEmpty = $state(false);

	let spanAxisMode = $state<SpanAxisMode>('by-well');
	let selectedSpanWell = $state<string>('');
	let selectedSpanCurve = $state<string>('RHOB');

	let wells = $derived(projectData.wells);
	let activeZone = $derived(projectData.inventorySelectedZone);

	// Keep selectedSpanWell initialized to the first well
	$effect(() => {
		if (wells.length > 0 && !wells.some((w) => w.name === selectedSpanWell)) {
			selectedSpanWell = wells[0].name;
		}
	});

	function wellPenetratesActiveZone(w: WellSummaryItem): boolean {
		if (!activeZone || !activeZone.trim()) return true;
		const zLow = activeZone.trim().toLowerCase();
		return (
			(w.formation_tops ?? []).some((t) => t.name.trim().toLowerCase() === zLow) ||
			(w.zones ?? []).some((z) => z.trim().toLowerCase() === zLow)
		);
	}

	let visibleGroups = $derived.by(() => {
		const groups =
			groupFilter === 'all'
				? CURVE_GROUPS
				: CURVE_GROUPS.filter((g) => g.id === groupFilter);

		return groups
			.map((g) => {
				const curves = hideEmpty
					? g.curves.filter((c) =>
							wells.some(
								(w) =>
									wellPenetratesActiveZone(w) &&
									projectData.wellHasCurveInZone(w, c, activeZone)
							)
						)
					: [...g.curves];
				return { ...g, curves };
			})
			.filter((g) => g.curves.length > 0);
	});

	let visibleCurves = $derived(visibleGroups.flatMap((g) => g.curves));

	let readinessSummary = $derived.by(() => {
		const eligible = wells.filter((w) => wellPenetratesActiveZone(w));
		const total = eligible.length;
		const hasAll = (w: WellSummaryItem, list: string[]) =>
			list.every((c) => projectData.wellHasCurveInZone(w, c, activeZone));
		const hasAny = (w: WellSummaryItem, list: string[]) =>
			list.some((c) => projectData.wellHasCurveInZone(w, c, activeZone));

		return {
			total,
			tripleCombo: eligible.filter((w) => hasAll(w, ['GR', 'RT', 'NPHI', 'RHOB'])).length,
			boreholeQc: eligible.filter((w) => hasAll(w, ['CALI', 'DRHO'])).length,
			pef: eligible.filter((w) => projectData.wellHasCurveInZone(w, 'PEF', activeZone))
				.length,
			sgr: eligible.filter((w) => hasAny(w, ['CGR', 'POTA', 'THOR', 'URAN'])).length,
			computed: eligible.filter((w) => hasAll(w, ['VCLAY', 'PHIT', 'PERM', 'SWT'])).length
		};
	});

	let curveFieldStats = $derived.by(() => {
		const eligible = wells.filter((w) => wellPenetratesActiveZone(w));
		const total = eligible.length;
		const out: Record<string, { present: number; total: number; avgCov: number | null }> = {};
		for (const c of visibleCurves) {
			let present = 0;
			let covSum = 0;
			let covCount = 0;
			for (const w of eligible) {
				const has = projectData.wellHasCurveInZone(w, c, activeZone);
				if (has) {
					present++;
					const st = getCurveCellStatus(w, c, true, activeZone);
					if (st.coveragePct !== null) {
						covSum += st.coveragePct;
						covCount++;
					}
				}
			}
			out[c] = {
				present,
				total,
				avgCov: covCount > 0 ? Math.round(covSum / covCount) : null
			};
		}
		return out;
	});

	function heatCellClasses(tier: CoverageTier): string {
		switch (tier) {
			case 'full':
				return 'bg-emerald-50/90 text-emerald-900 border-emerald-200/70';
			case 'partial':
				return 'bg-amber-50/90 text-amber-900 border-amber-200/70';
			case 'sparse':
				return 'bg-rose-50/90 text-rose-900 border-rose-200/70';
			default:
				return 'bg-slate-50/60 text-slate-300 border-[var(--border-hairline)]';
		}
	}

	function barFillColor(tier: CoverageTier): string {
		switch (tier) {
			case 'full':
				return '#10b981';
			case 'partial':
				return '#f59e0b';
			case 'sparse':
				return '#f43f5e';
			default:
				return '#cbd5e1';
		}
	}

	async function openWellInSingleMode(wellName: string) {
		await projectData.selectWell(wellName);
		workbench.scope = 'single-well';
	}

	function inspectCurveDepthSpans(curve: string) {
		selectedSpanCurve = curve;
		spanAxisMode = 'by-curve';
		canvasMode = 'depth-spans';
	}

	function inspectWellDepthSpans(wellName: string) {
		selectedSpanWell = wellName;
		spanAxisMode = 'by-well';
		canvasMode = 'depth-spans';
	}

	function handleExportCsv() {
		if (wells.length === 0 || visibleCurves.length === 0) return;
		const headers = ['Well', 'Scope', 'Rows', ...visibleCurves];
		const rows = buildCurveCoverageCsv(
			wells,
			visibleCurves,
			(w, c) => projectData.wellHasCurveInZone(w, c, activeZone),
			activeZone
		);
		const slug = activeZone ? activeZone.replace(/\s+/g, '_') : 'whole_well';
		downloadCsv(`curve_availability_${slug}.csv`, headers, rows);
	}

	// Depth-Span Gantt geometry
	interface SpanTrackItem {
		key: string;
		label: string;
		sublabel: string;
		wellMin: number | null;
		wellMax: number | null;
		curveMin: number | null;
		curveMax: number | null;
		tier: CoverageTier;
		coveragePct: number | null;
		source: string | null;
		wellName: string;
	}

	let spanChartData = $derived.by(() => {
		const items: SpanTrackItem[] = [];
		const tops: Array<{ name: string; top: number; base: number | null }> = [];
		let minD: number | null = null;
		let maxD: number | null = null;

		const consider = (v: number | null) => {
			if (v === null || !Number.isFinite(v)) return;
			if (minD === null || v < minD) minD = v;
			if (maxD === null || v > maxD) maxD = v;
		};

		if (spanAxisMode === 'by-well') {
			const w = wells.find((item) => item.name === selectedSpanWell) ?? wells[0];
			if (w) {
				const wMin = toFiniteOrNull(w.min_depth);
				const wMax = toFiniteOrNull(w.max_depth);
				consider(wMin);
				consider(wMax);

				for (const t of w.formation_tops ?? []) {
					const td = toFiniteOrNull(t.depth);
					const bd = toFiniteOrNull(t.base_depth);
					if (td !== null) {
						tops.push({ name: t.name, top: td, base: bd });
						consider(td);
						consider(bd);
					}
				}

				const targetCurves = visibleCurves.length > 0 ? visibleCurves : [...ALL_MATRIX_CURVES];
				for (const c of targetCurves) {
					const has = projectData.wellHasCurveInZone(w, c, activeZone);
					const st = getCurveCellStatus(w, c, has, activeZone);
					if (hideEmpty && !st.present) continue;
					consider(st.minDepth);
					consider(st.maxDepth);
					items.push({
						key: c,
						label: c,
						sublabel: CURVE_META[c]?.unit ?? '',
						wellMin: wMin,
						wellMax: wMax,
						curveMin: st.minDepth,
						curveMax: st.maxDepth,
						tier: st.tier,
						coveragePct: st.coveragePct,
						source: st.source,
						wellName: w.name
					});
				}
			}
		} else {
			const c = selectedSpanCurve;
			for (const w of wells) {
				const wMin = toFiniteOrNull(w.min_depth);
				const wMax = toFiniteOrNull(w.max_depth);
				const has = projectData.wellHasCurveInZone(w, c, activeZone);
				const st = getCurveCellStatus(w, c, has, activeZone);
				consider(wMin);
				consider(wMax);
				consider(st.minDepth);
				consider(st.maxDepth);
				items.push({
					key: w.name,
					label: w.name,
					sublabel:
						wMin !== null && wMax !== null
							? `${depthFromMeters(wMax - wMin, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}`
							: '—',
					wellMin: wMin,
					wellMax: wMax,
					curveMin: st.minDepth,
					curveMax: st.maxDepth,
					tier: st.tier,
					coveragePct: st.coveragePct,
					source: st.source,
					wellName: w.name
				});
			}
		}

		const safeMin = minD ?? 0;
		const safeMax = maxD !== null && maxD > safeMin ? maxD : safeMin + 100;
		const pad = (safeMax - safeMin) * 0.03;
		const yMin = Math.max(0, safeMin - pad);
		const yMax = safeMax + pad;

		const tickCount = 8;
		const ticks: number[] = [];
		for (let i = 0; i <= tickCount; i++) {
			ticks.push(yMin + ((yMax - yMin) * i) / tickCount);
		}

		return { items, tops, yMin, yMax, ticks };
	});

	const SVG_HEIGHT = 440;
	const MARGIN_TOP = 46;
	const MARGIN_BOTTOM = 26;
	const MARGIN_LEFT = 64;
	const MARGIN_RIGHT = 24;
	const PLOT_H = SVG_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM;

	function depthToY(d: number, yMin: number, yMax: number): number {
		if (yMax <= yMin) return MARGIN_TOP;
		return MARGIN_TOP + ((d - yMin) / (yMax - yMin)) * PLOT_H;
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<!-- Top Toolbar -->
	<div
		class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-3 py-1.5"
	>
		<div class="flex flex-wrap items-center gap-2">
			<h2 class="text-xs font-bold tracking-tight text-[var(--text-primary)]">
				Field Curve Availability &amp; Depth Coverage
			</h2>
			<span
				class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[10px] font-semibold text-blue-800"
			>
				{activeZone ? `Zone: ${activeZone}` : 'All Formations (Whole Well)'}
			</span>
			<div
				class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5"
				role="tablist"
				aria-label="Coverage canvas view"
			>
				<button
					type="button"
					role="tab"
					aria-selected={canvasMode === 'heatmap'}
					onclick={() => (canvasMode = 'heatmap')}
					class="h-5.5 rounded-xs px-2 text-[10px] font-semibold transition-colors {canvasMode ===
					'heatmap'
						? 'bg-[var(--accent-primary)] text-white'
						: 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
				>
					⊞ Coverage Heatmap
				</button>
				<button
					type="button"
					role="tab"
					aria-selected={canvasMode === 'depth-spans'}
					onclick={() => (canvasMode = 'depth-spans')}
					class="h-5.5 rounded-xs px-2 text-[10px] font-semibold transition-colors {canvasMode ===
					'depth-spans'
						? 'bg-[var(--accent-primary)] text-white'
						: 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
				>
					▮ Depth Spans
				</button>
			</div>
		</div>

		<div class="flex flex-wrap items-center gap-1.5">
			{#if canvasMode === 'heatmap'}
				<button
					type="button"
					aria-pressed={transposed}
					onclick={() => (transposed = !transposed)}
					title="Transpose between Wells × Curves and Curves × Wells"
					class="h-6 rounded-xs border px-2 text-[10px] font-medium transition-colors {transposed
						? 'border-blue-300 bg-blue-50 text-blue-800'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
				>
					⇄ {transposed ? 'Curves × Wells' : 'Wells × Curves'}
				</button>
			{/if}
			<button
				type="button"
				aria-pressed={hideEmpty}
				onclick={() => (hideEmpty = !hideEmpty)}
				title="Hide curves with 0% availability across all wells"
				class="h-6 rounded-xs border px-2 text-[10px] font-medium transition-colors {hideEmpty
					? 'border-blue-300 bg-blue-50 text-blue-800'
					: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
			>
				{hideEmpty ? 'Empty Hidden' : 'Hide Empty'}
			</button>
			<button
				type="button"
				disabled={wells.length === 0 || visibleCurves.length === 0}
				onclick={handleExportCsv}
				class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
			>
				↓ CSV
			</button>
			<button
				type="button"
				onclick={() => (workbench.mwInventoryCenterView = 'well-section')}
				class="h-6 rounded-xs border border-blue-200 bg-blue-50 px-2 text-[10px] font-semibold text-blue-800 hover:bg-blue-100"
			>
				← Well Section
			</button>
		</div>
	</div>

	<!-- KPI Readiness Strip -->
	<div
		class="grid shrink-0 grid-cols-2 gap-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 px-3 py-1.5 sm:grid-cols-5"
	>
		<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1">
			<div class="text-[9px] font-semibold tracking-wide text-[var(--text-muted)] uppercase">
				Triple-Combo
			</div>
			<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
				{readinessSummary.tripleCombo}/{readinessSummary.total}
				<span class="text-[9.5px] font-normal text-[var(--text-muted)]">wells</span>
			</div>
		</div>
		<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1">
			<div class="text-[9px] font-semibold tracking-wide text-[var(--text-muted)] uppercase">
				QC (CALI + DRHO)
			</div>
			<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
				{readinessSummary.boreholeQc}/{readinessSummary.total}
				<span class="text-[9.5px] font-normal text-[var(--text-muted)]">wells</span>
			</div>
		</div>
		<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1">
			<div class="text-[9px] font-semibold tracking-wide text-[var(--text-muted)] uppercase">
				PEF Lithology
			</div>
			<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
				{readinessSummary.pef}/{readinessSummary.total}
				<span class="text-[9.5px] font-normal text-[var(--text-muted)]">wells</span>
			</div>
		</div>
		<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1">
			<div class="text-[9px] font-semibold tracking-wide text-[var(--text-muted)] uppercase">
				Spectral GR
			</div>
			<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
				{readinessSummary.sgr}/{readinessSummary.total}
				<span class="text-[9.5px] font-normal text-[var(--text-muted)]">wells</span>
			</div>
		</div>
		<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1">
			<div class="text-[9px] font-semibold tracking-wide text-[var(--text-muted)] uppercase">
				Core Petro Eval
			</div>
			<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
				{readinessSummary.computed}/{readinessSummary.total}
				<span class="text-[9.5px] font-normal text-[var(--text-muted)]">wells</span>
			</div>
		</div>
	</div>

	<!-- Secondary Filter Bar -->
	<div
		class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1"
	>
		<div class="flex flex-wrap items-center gap-1">
			<span class="text-[10px] font-semibold text-[var(--text-secondary)]">Family:</span>
			<button
				type="button"
				onclick={() => (groupFilter = 'all')}
				class="h-5 rounded-xs px-1.5 text-[9.5px] font-semibold {groupFilter === 'all'
					? 'bg-slate-800 text-white'
					: 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
			>
				All ({ALL_MATRIX_CURVES.length})
			</button>
			{#each CURVE_GROUPS as g (g.id)}
				<button
					type="button"
					onclick={() => (groupFilter = g.id)}
					class="h-5 rounded-xs px-1.5 text-[9.5px] font-semibold {groupFilter === g.id
						? 'bg-slate-800 text-white'
						: 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					{g.shortLabel} ({g.curves.length})
				</button>
			{/each}
		</div>

		<div class="flex items-center gap-3 text-[9.5px] text-[var(--text-muted)]">
			<span><span class="text-emerald-600">●</span> ≥90% Full</span>
			<span><span class="text-amber-600">◐</span> 50–89% Partial</span>
			<span><span class="text-rose-600">◔</span> &lt;50% Sparse</span>
			<span><span class="text-slate-300">○</span> Missing</span>
		</div>
	</div>

	<!-- Main Scrollable Body -->
	<div class="min-h-0 flex-1 overflow-auto p-3">
		{#if wells.length === 0}
			<div
				class="flex h-full items-center justify-center text-xs text-[var(--text-muted)]"
			>
				No wells loaded in this project.
			</div>
		{:else if canvasMode === 'heatmap'}
			{#if !transposed}
				<!-- WELLS × CURVES HEATMAP -->
				<div class="overflow-x-auto rounded-xs border border-[var(--border-hairline)]">
					<table class="w-full border-collapse text-left text-[11px]">
						<thead>
							<!-- Grouped Super-Header Row -->
							<tr class="h-6 border-b border-[var(--border-hairline)] bg-[var(--bg-app)]">
								<th
									rowspan="2"
									class="sticky left-0 z-20 bg-[var(--bg-app)] px-2 text-[10.5px] font-bold text-[var(--text-primary)] shadow-[1px_0_0_var(--border-hairline)]"
								>
									Well
								</th>
								<th
									rowspan="2"
									class="border-r border-[var(--border-hairline)] px-2 text-right text-[10px] font-semibold text-[var(--text-secondary)]"
								>
									Interval ({depthDisplay.unit})
								</th>
								{#each visibleGroups as grp (grp.id)}
									<th
										colspan={grp.curves.length}
										class="border-r border-[var(--border-hairline)] px-1.5 text-center text-[9.5px] font-bold tracking-wide text-[var(--text-secondary)] uppercase last:border-r-0"
									>
										{grp.label}
									</th>
								{/each}
							</tr>
							<!-- Individual Curve Header Row -->
							<tr class="h-8 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
								{#each visibleGroups as grp (grp.id)}
									{#each grp.curves as c, ci (c)}
										{@const meta = CURVE_META[c]}
										<th
											class="px-1 text-center {ci === grp.curves.length - 1
												? 'border-r border-[var(--border-hairline)] last:border-r-0'
												: ''}"
											title={`${formatCurveHeaderTitle(c)} — click to view depth spans across wells`}
										>
											<button
												type="button"
												onclick={() => inspectCurveDepthSpans(c)}
												class="flex w-full flex-col items-center leading-tight hover:text-[var(--accent-primary)]"
											>
												<span class="text-[9.5px] font-bold">{c}</span>
												<span class="text-[8px] font-normal text-[var(--text-muted)]">
													{meta?.unit ?? ''}
												</span>
											</button>
										</th>
									{/each}
								{/each}
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#each wells as w (w.well_id)}
								{@const penetrated = wellPenetratesActiveZone(w)}
								{@const wMin = toFiniteOrNull(w.min_depth)}
								{@const wMax = toFiniteOrNull(w.max_depth)}
								<tr class="h-7 hover:bg-[var(--bg-subtle)]/40 {!penetrated ? 'opacity-45' : ''}">
									<td
										class="mono-num sticky left-0 z-10 bg-[var(--bg-surface)] px-2 font-semibold shadow-[1px_0_0_var(--border-hairline)]"
									>
										<div class="flex items-center justify-between gap-1.5">
											<button
												type="button"
												onclick={() => openWellInSingleMode(w.name)}
												title={`Open ${w.name} in Single-Well mode`}
												class="truncate text-left text-[var(--accent-primary)] hover:underline"
											>
												{w.name}
											</button>
											<button
												type="button"
												onclick={() => inspectWellDepthSpans(w.name)}
												title={`Inspect depth spans for ${w.name}`}
												aria-label={`Inspect depth spans for ${w.name}`}
												class="rounded-xs px-1 text-[9px] text-[var(--text-muted)] hover:bg-blue-50 hover:text-blue-700"
											>
												▮
											</button>
										</div>
									</td>
									<td
										class="mono-num border-r border-[var(--border-hairline)] px-2 text-right text-[10px] whitespace-nowrap text-[var(--text-secondary)]"
									>
										{#if wMin !== null && wMax !== null}
											{depthFromMeters(wMin, depthDisplay.unit).toFixed(0)}–{depthFromMeters(
												wMax,
												depthDisplay.unit
											).toFixed(0)}
										{:else}
											—
										{/if}
									</td>
									{#each visibleGroups as grp (grp.id)}
										{#each grp.curves as c, ci (c)}
											{@const has =
												penetrated &&
												projectData.wellHasCurveInZone(w, c, activeZone)}
											{@const st = getCurveCellStatus(w, c, has, activeZone)}
											{@const spanText =
												st.minDepth !== null && st.maxDepth !== null
													? `\nSpan: ${depthFromMeters(st.minDepth, depthDisplay.unit).toFixed(1)}–${depthFromMeters(st.maxDepth, depthDisplay.unit).toFixed(1)} ${depthDisplay.unit}`
													: ''}
											{@const srcText =
												st.source && st.source.toUpperCase() !== c.toUpperCase()
													? `\nSource mnemonic: ${st.source}`
													: ''}
											<td
												class="border-l border-[var(--border-hairline)]/40 px-1 text-center {ci ===
												grp.curves.length - 1
													? 'border-r border-[var(--border-hairline)] last:border-r-0'
													: ''} {penetrated ? heatCellClasses(st.tier) : ''}"
												title={!penetrated
													? `${w.name}: Formation '${activeZone}' absent`
													: `${w.name} · ${c}${st.coveragePct !== null ? `: ${st.coveragePct.toFixed(1)}% valid` : st.present ? ': Available' : ': Missing'}${spanText}${srcText}`}
											>
												{#if !penetrated}
													<span class="text-[9.5px] text-[var(--text-muted)]">—</span>
												{:else if st.present}
													<span class="mono-num inline-flex items-center gap-0.5 text-[9.5px] font-semibold">
														<span>{coverageTierGlyph(st.tier)}</span>
														<span>
															{st.coveragePct !== null
																? `${Math.round(st.coveragePct)}%`
																: '✓'}
														</span>
													</span>
												{:else}
													<span class="text-[9.5px] text-slate-300">○</span>
												{/if}
											</td>
										{/each}
									{/each}
								</tr>
							{/each}
						</tbody>
						<tfoot class="border-t-2 border-[var(--border-hairline)] bg-[var(--bg-app)]">
							<tr class="h-8">
								<th
									scope="row"
									class="sticky left-0 z-10 bg-[var(--bg-app)] px-2 text-[10px] font-bold text-[var(--text-primary)] shadow-[1px_0_0_var(--border-hairline)]"
								>
									Field Coverage
								</th>
								<td
									class="mono-num border-r border-[var(--border-hairline)] px-2 text-right text-[9.5px] text-[var(--text-muted)]"
								>
									{readinessSummary.total} wells
								</td>
								{#each visibleGroups as grp (grp.id)}
									{#each grp.curves as c, ci (c)}
										{@const fs = curveFieldStats[c] ?? {
											present: 0,
											total: 0,
											avgCov: null
										}}
										{@const pct =
											fs.total > 0 ? Math.round((fs.present / fs.total) * 100) : 0}
										<td
											class="px-1 text-center {ci === grp.curves.length - 1
												? 'border-r border-[var(--border-hairline)] last:border-r-0'
												: ''}"
											title={`${c}: ${fs.present}/${fs.total} wells (${pct}%)${fs.avgCov !== null ? ` · avg ${fs.avgCov}% valid` : ''}`}
										>
											<div class="flex flex-col items-center gap-0.5">
												<span
													class="mono-num text-[9.5px] font-bold {pct === 100
														? 'text-emerald-700'
														: pct > 0
															? 'text-amber-700'
															: 'text-[var(--text-muted)]'}"
												>
													{fs.present}/{fs.total}
												</span>
												<div class="h-1 w-7 overflow-hidden rounded-full bg-slate-200">
													<div
														class="h-full {pct === 100
															? 'bg-emerald-500'
															: pct > 0
																? 'bg-amber-500'
																: 'bg-slate-300'}"
														style={`width: ${pct}%`}
													></div>
												</div>
											</div>
										</td>
									{/each}
								{/each}
							</tr>
						</tfoot>
					</table>
				</div>
			{:else}
				<!-- TRANSPOSED: CURVES × WELLS HEATMAP -->
				<div class="overflow-x-auto rounded-xs border border-[var(--border-hairline)]">
					<table class="w-full border-collapse text-left text-[11px]">
						<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
							<tr class="h-7 border-b border-[var(--border-hairline)]">
								<th
									class="sticky left-0 z-20 bg-[var(--bg-subtle)] px-2 text-[10px] font-bold shadow-[1px_0_0_var(--border-hairline)]"
								>
									Curve (Unit)
								</th>
								<th class="border-r border-[var(--border-hairline)] px-2 text-center text-[10px] font-semibold">
									Field
								</th>
								{#each wells as w (w.well_id)}
									<th class="px-1.5 text-center text-[10px] font-semibold whitespace-nowrap">
										<button
											type="button"
											onclick={() => openWellInSingleMode(w.name)}
											class="text-[var(--accent-primary)] hover:underline"
										>
											{w.name}
										</button>
									</th>
								{/each}
							</tr>
						</thead>
						<tbody>
							{#each visibleGroups as grp (grp.id)}
								<tr class="h-6 border-y border-[var(--border-hairline)] bg-[var(--bg-app)]">
									<td
										colspan={wells.length + 2}
										class="px-2 text-[9.5px] font-bold tracking-wide text-[var(--text-secondary)] uppercase"
									>
										{grp.label}
									</td>
								</tr>
								{#each grp.curves as c (c)}
									{@const meta = CURVE_META[c]}
									{@const fs = curveFieldStats[c] ?? {
										present: 0,
										total: 0,
										avgCov: null
									}}
									{@const pct =
										fs.total > 0 ? Math.round((fs.present / fs.total) * 100) : 0}
									<tr class="h-6.5 border-b border-[var(--border-hairline)]/60">
										<td
											class="sticky left-0 z-10 bg-[var(--bg-surface)] px-2 shadow-[1px_0_0_var(--border-hairline)]"
											title={formatCurveHeaderTitle(c)}
										>
											<button
												type="button"
												onclick={() => inspectCurveDepthSpans(c)}
												class="flex items-center gap-1.5 text-left hover:text-[var(--accent-primary)]"
											>
												<span class="mono-num font-bold">{c}</span>
												<span class="text-[9px] text-[var(--text-muted)]">
													{meta?.unit ?? ''}
												</span>
											</button>
										</td>
										<td class="mono-num border-r border-[var(--border-hairline)] px-2 text-center text-[9.5px] font-semibold">
											<span
												class={pct === 100
													? 'text-emerald-700'
													: pct > 0
														? 'text-amber-700'
														: 'text-[var(--text-muted)]'}
											>
												{fs.present}/{fs.total}
											</span>
										</td>
										{#each wells as w (w.well_id)}
											{@const penetrated = wellPenetratesActiveZone(w)}
											{@const has =
												penetrated &&
												projectData.wellHasCurveInZone(w, c, activeZone)}
											{@const st = getCurveCellStatus(w, c, has, activeZone)}
											<td
												class="border-l border-[var(--border-hairline)]/40 px-1 text-center {penetrated
													? heatCellClasses(st.tier)
													: ''}"
												title={`${w.name} · ${c}: ${st.coveragePct !== null ? `${st.coveragePct.toFixed(1)}%` : st.present ? 'Present' : 'Missing'}`}
											>
												{#if !penetrated}
													<span class="text-[9.5px] text-[var(--text-muted)]">—</span>
												{:else if st.present}
													<span class="mono-num text-[9.5px] font-semibold">
														{coverageTierGlyph(st.tier)}
														{st.coveragePct !== null
															? `${Math.round(st.coveragePct)}%`
															: '✓'}
													</span>
												{:else}
													<span class="text-[9.5px] text-slate-300">○</span>
												{/if}
											</td>
										{/each}
									</tr>
								{/each}
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
		{:else}
			<!-- DEPTH-INTERVAL COVERAGE GANTT VIEW -->
			<div class="flex flex-col gap-2">
				<div
					class="flex flex-wrap items-center justify-between gap-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 py-1.5 text-[10.5px]"
				>
					<div class="flex flex-wrap items-center gap-2">
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5"
							role="tablist"
							aria-label="Depth span grouping"
						>
							<button
								type="button"
								role="tab"
								aria-selected={spanAxisMode === 'by-well'}
								onclick={() => (spanAxisMode = 'by-well')}
								class="h-5 rounded-xs px-2 text-[9.5px] font-semibold {spanAxisMode ===
								'by-well'
									? 'bg-[var(--accent-primary)] text-white'
									: 'text-[var(--text-secondary)]'}"
							>
								By Well (All Curves)
							</button>
							<button
								type="button"
								role="tab"
								aria-selected={spanAxisMode === 'by-curve'}
								onclick={() => (spanAxisMode = 'by-curve')}
								class="h-5 rounded-xs px-2 text-[9.5px] font-semibold {spanAxisMode ===
								'by-curve'
									? 'bg-[var(--accent-primary)] text-white'
									: 'text-[var(--text-secondary)]'}"
							>
								By Curve (All Wells)
							</button>
						</div>

						{#if spanAxisMode === 'by-well'}
							<label for="span-well-select" class="font-semibold text-[var(--text-secondary)]">
								Well:
							</label>
							<select
								id="span-well-select"
								bind:value={selectedSpanWell}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] font-semibold text-[var(--text-primary)]"
							>
								{#each wells as w (w.well_id)}
									<option value={w.name}>{w.name}</option>
								{/each}
							</select>
						{:else}
							<label for="span-curve-select" class="font-semibold text-[var(--text-secondary)]">
								Curve:
							</label>
							<select
								id="span-curve-select"
								bind:value={selectedSpanCurve}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] font-semibold text-[var(--text-primary)]"
							>
								{#each ALL_MATRIX_CURVES as c (c)}
									<option value={c}>
										{c} ({CURVE_META[c]?.unit ?? ''})
									</option>
								{/each}
							</select>
						{/if}
					</div>

					<span class="text-[9.5px] text-[var(--text-muted)]">
						Grey rail = full well logged interval · Colored bar = valid numeric curve span ({depthDisplay.unit} MD)
					</span>
				</div>

				{#if spanChartData.items.length === 0}
					<div
						class="rounded-xs border border-[var(--border-hairline)] p-6 text-center text-xs text-[var(--text-muted)]"
					>
						No curves match the current filter.
					</div>
				{:else}
					{@const colW = Math.max(46, Math.min(72, Math.floor(760 / spanChartData.items.length)))}
					{@const svgW = MARGIN_LEFT + spanChartData.items.length * colW + MARGIN_RIGHT}
					<div class="overflow-x-auto rounded-xs border border-[var(--border-hairline)] bg-white p-2">
						<svg
							width={svgW}
							height={SVG_HEIGHT}
							viewBox={`0 0 ${svgW} ${SVG_HEIGHT}`}
							role="img"
							aria-label={`Depth coverage chart (${spanAxisMode === 'by-well' ? selectedSpanWell : selectedSpanCurve})`}
							class="block"
						>
							<!-- Horizontal Depth Gridlines & Y-Axis Ticks -->
							{#each spanChartData.ticks as tick (tick)}
								{@const y = depthToY(tick, spanChartData.yMin, spanChartData.yMax)}
								<line
									x1={MARGIN_LEFT}
									y1={y}
									x2={svgW - MARGIN_RIGHT}
									y2={y}
									stroke="#e2e8f0"
									stroke-width="1"
								/>
								<text
									x={MARGIN_LEFT - 6}
									y={y + 3}
									text-anchor="end"
									font-size="9.5"
									fill="#64748b"
									font-family="ui-monospace, monospace"
								>
									{depthFromMeters(tick, depthDisplay.unit).toFixed(0)}
								</text>
							{/each}

							<!-- Y-Axis Label -->
							<text
								x="12"
								y={MARGIN_TOP + PLOT_H / 2}
								text-anchor="middle"
								font-size="10"
								font-weight="600"
								fill="#475569"
								transform={`rotate(-90 12 ${MARGIN_TOP + PLOT_H / 2})`}
							>
								MD ({depthDisplay.unit})
							</text>

							<!-- Formation Top Overlays (in By-Well mode) -->
							{#each spanChartData.tops as ft, idx (ft.name + ft.top)}
								{@const yTop = depthToY(ft.top, spanChartData.yMin, spanChartData.yMax)}
								{@const yBot =
									ft.base !== null
										? depthToY(ft.base, spanChartData.yMin, spanChartData.yMax)
										: null}
								{#if yBot !== null && yBot > yTop}
									<rect
										x={MARGIN_LEFT}
										y={yTop}
										width={svgW - MARGIN_LEFT - MARGIN_RIGHT}
										height={yBot - yTop}
										fill={idx % 2 === 0 ? '#eff6ff' : '#f8fafc'}
										opacity="0.55"
									/>
								{/if}
								<line
									x1={MARGIN_LEFT}
									y1={yTop}
									x2={svgW - MARGIN_RIGHT}
									y2={yTop}
									stroke="#3b82f6"
									stroke-width="1"
									stroke-dasharray="3 2"
									opacity="0.7"
								/>
								<text
									x={MARGIN_LEFT + 4}
									y={yTop + 9}
									font-size="8.5"
									font-weight="600"
									fill="#1d4ed8"
								>
									{ft.name}
								</text>
							{/each}

							<!-- Curve / Well Span Columns -->
							{#each spanChartData.items as item, idx (item.key)}
								{@const cx = MARGIN_LEFT + idx * colW + colW / 2}
								{@const barW = Math.min(22, colW * 0.44)}

								<!-- Column Header -->
								<text
									x={cx}
									y="18"
									text-anchor="middle"
									font-size="9.5"
									font-weight="700"
									fill="#0f172a"
								>
									{item.label}
								</text>
								<text
									x={cx}
									y="31"
									text-anchor="middle"
									font-size="8"
									fill="#64748b"
								>
									{item.sublabel}
								</text>

								<!-- Well Total Logged Rail -->
								{#if item.wellMin !== null && item.wellMax !== null && item.wellMax > item.wellMin}
									{@const wy1 = depthToY(item.wellMin, spanChartData.yMin, spanChartData.yMax)}
									{@const wy2 = depthToY(item.wellMax, spanChartData.yMin, spanChartData.yMax)}
									<rect
										x={cx - barW / 2}
										y={wy1}
										width={barW}
										height={Math.max(2, wy2 - wy1)}
										rx="2"
										fill="#e2e8f0"
									>
										<title>
											{item.wellName} well interval: {depthFromMeters(item.wellMin, depthDisplay.unit).toFixed(1)}–{depthFromMeters(item.wellMax, depthDisplay.unit).toFixed(1)} {depthDisplay.unit}
										</title>
									</rect>
								{/if}

								<!-- Curve Valid Numeric Span Bar -->
								{#if item.curveMin !== null && item.curveMax !== null && item.curveMax >= item.curveMin}
									{@const cy1 = depthToY(item.curveMin, spanChartData.yMin, spanChartData.yMax)}
									{@const cy2 = depthToY(item.curveMax, spanChartData.yMin, spanChartData.yMax)}
									<rect
										x={cx - barW / 2 + 2}
										y={cy1}
										width={Math.max(4, barW - 4)}
										height={Math.max(3, cy2 - cy1)}
										rx="2"
										fill={barFillColor(item.tier)}
									>
										<title>
											{item.label}: {item.coveragePct !== null ? `${item.coveragePct.toFixed(1)}% valid` : 'Present'} · {depthFromMeters(item.curveMin, depthDisplay.unit).toFixed(1)}–{depthFromMeters(item.curveMax, depthDisplay.unit).toFixed(1)} {depthDisplay.unit}{item.source ? ` (src: ${item.source})` : ''}
										</title>
									</rect>
								{/if}

								<!-- Bottom % Label -->
								<text
									x={cx}
									y={SVG_HEIGHT - 8}
									text-anchor="middle"
									font-size="8.5"
									font-weight="600"
									font-family="ui-monospace, monospace"
									fill={item.tier === 'missing' ? '#94a3b8' : '#334155'}
								>
									{item.coveragePct !== null
										? `${Math.round(item.coveragePct)}%`
										: item.tier === 'missing'
											? '—'
											: '✓'}
								</text>
							{/each}
						</svg>
					</div>
				{/if}
			</div>
		{/if}
	</div>
</div>
