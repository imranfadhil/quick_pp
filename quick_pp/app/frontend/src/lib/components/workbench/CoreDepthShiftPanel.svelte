<script lang="ts">
	import { onDestroy } from 'svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters, depthToMeters } from '$lib/utils/depthUnits';
	import { fmtNum } from '$lib/utils/formatters';
	import {
		analyzeTiePointSegments,
		detectCoreRuns,
		summarizeCoreShift
	} from '$lib/utils/coreDepthShift';
	import {
		gradeCcc,
		gradePermLogRmse,
		gradePoroRmse,
		metricToneClass
	} from '$lib/utils/coreParityMetrics';

	interface Props {
		compact?: boolean;
		defaultTarget?: 'poro' | 'perm' | 'combined';
	}

	let { compact = false, defaultTarget = 'poro' }: Props = $props();

	let autoTarget = $state<'poro' | 'perm' | 'combined'>('poro');
	let allowAutoStretch = $state<boolean>(false);
	let autoMaxShiftM = $state<number>(10.0);
	let showLagSparkline = $state<boolean>(true);
	let shiftRafId = 0;

	function scheduleCoreTransform() {
		if (shiftRafId) cancelAnimationFrame(shiftRafId);
		shiftRafId = requestAnimationFrame(() => {
			shiftRafId = 0;
			wellData.applyCoreDepthTransform();
		});
	}

	onDestroy(() => {
		if (shiftRafId) cancelAnimationFrame(shiftRafId);
	});

	$effect(() => {
		autoTarget = defaultTarget;
	});

	let stretchPctLabel = $derived.by(() => {
		const pct = (wellData.coreStretchFactor - 1.0) * 100;
		if (Math.abs(pct) < 0.05) return 'No stretch (0.0%)';
		return pct > 0 ? `+${pct.toFixed(1)}% Stretch` : `${pct.toFixed(1)}% Compress`;
	});

	let shiftSummary = $derived(
		summarizeCoreShift({
			mode: wellData.coreShiftMode,
			deltaM: wellData.coreShiftDelta,
			stretchFactor: wellData.coreStretchFactor,
			tiePoints: wellData.coreTiePoints,
			unit: depthDisplay.unit
		})
	);

	let detectedCoreRuns = $derived.by(() => {
		const active = wellData.getActiveBaseCorePlugs();
		const pool = active.length > 0 ? active : wellData.getBaseCorePlugs();
		return detectCoreRuns(pool, 3.0);
	});

	let tieSegments = $derived(analyzeTiePointSegments(wellData.coreTiePoints));
	let tieWarnings = $derived(tieSegments.filter((s) => s.severity !== 'ok'));
	let hasBadTieWarning = $derived(tieSegments.some((s) => s.severity === 'bad'));

	// Baseline vs current comparison deltas
	let activeBaselinePoro = $derived(
		wellData.coreComparison.activePoroCurve === 'PHIE'
			? wellData.coreBaselineComparison.poroPhie
			: wellData.coreBaselineComparison.poroPhit
	);
	let showMetricDeltas = $derived(
		wellData.coreShiftDirty ||
			wellData.coreShiftApplied ||
			Math.abs(wellData.coreShiftDelta) > 1e-4 ||
			wellData.coreTiePoints.length > 0
	);
	let poroRmseDelta = $derived(
		showMetricDeltas &&
			wellData.coreComparison.poro.rmse !== null &&
			activeBaselinePoro.rmse !== null
			? wellData.coreComparison.poro.rmse - activeBaselinePoro.rmse
			: null
	);
	let poroCccDelta = $derived(
		showMetricDeltas &&
			wellData.coreComparison.poro.ccc !== null &&
			activeBaselinePoro.ccc !== null
			? wellData.coreComparison.poro.ccc - activeBaselinePoro.ccc
			: null
	);
	let permRmseDelta = $derived(
		showMetricDeltas &&
			wellData.coreComparison.perm.log10_rmse !== null &&
			wellData.coreBaselineComparison.perm.log10_rmse !== null
			? wellData.coreComparison.perm.log10_rmse - wellData.coreBaselineComparison.perm.log10_rmse
			: null
	);
	let permCccDelta = $derived(
		showMetricDeltas &&
			wellData.coreComparison.perm.ccc !== null &&
			wellData.coreBaselineComparison.perm.ccc !== null
			? wellData.coreComparison.perm.ccc - wellData.coreBaselineComparison.perm.ccc
			: null
	);

	// 1D Lag correlogram sparkline data (evaluated only in affine mode when expanded)
	let lagProfile = $derived.by(() => {
		if (compact || !showLagSparkline || wellData.coreShiftMode !== 'affine') return [];
		return wellData.computeCoreLagProfile({
			target: autoTarget,
			maxShiftM: autoMaxShiftM,
			poroCurve: wellData.coreComparison.activePoroCurve
		});
	});

	let lagSparkGeometry = $derived.by(() => {
		const valid = lagProfile.filter((p) => Number.isFinite(p.score));
		if (valid.length < 3) return null;
		const minLag = -autoMaxShiftM;
		const maxLag = autoMaxShiftM;
		const lagSpan = Math.max(1e-6, maxLag - minLag);
		const scores = valid.map((p) => p.score);
		const minScore = Math.min(...scores);
		const maxScore = Math.max(...scores);
		const scoreSpan = Math.max(1e-6, maxScore - minScore);

		// Plot goodness (inverted score: peak = best match)
		const toX = (lagM: number) => ((lagM - minLag) / lagSpan) * 240;
		const toY = (score: number) => 30 - ((maxScore - score) / scoreSpan) * 24;

		let bestPt = valid[0];
		for (const p of valid) {
			if (p.score < bestPt.score) bestPt = p;
		}
		const pathD = valid
			.map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.lagM).toFixed(1)},${toY(p.score).toFixed(1)}`)
			.join(' ');
		const areaD = `${pathD} L${toX(valid[valid.length - 1].lagM).toFixed(1)},32 L${toX(valid[0].lagM).toFixed(1)},32 Z`;
		const zeroX = toX(0);
		const curX = Math.min(240, Math.max(0, toX(wellData.coreShiftDelta)));
		const bestX = toX(bestPt.lagM);
		const bestY = toY(bestPt.score);
		return { pathD, areaD, zeroX, curX, bestX, bestY, bestLagM: bestPt.lagM };
	});

	let sliderRangeM = $derived(Math.max(10, autoMaxShiftM));
	let sliderRangeDisplay = $derived(
		depthDisplay.unit === 'ft'
			? Math.round(depthFromMeters(sliderRangeM, 'ft'))
			: Math.round(sliderRangeM)
	);

	function handleDeltaDisplayChange(newDisplayDelta: number, recordHistory: boolean = false) {
		if (!Number.isFinite(newDisplayDelta)) return;
		if (recordHistory) wellData.pushCoreShiftUndoSnapshot();
		wellData.coreShiftMode = 'affine';
		wellData.coreShiftDelta = Number(depthToMeters(newDisplayDelta, depthDisplay.unit).toFixed(4));
		scheduleCoreTransform();
	}

	function nudgeDeltaDisplay(stepDisplay: number) {
		const curDisplay = depthFromMeters(wellData.coreShiftDelta, depthDisplay.unit);
		handleDeltaDisplayChange(curDisplay + stepDisplay, true);
	}

	function handleStretchChange(newStretch: number, recordHistory: boolean = false) {
		if (!Number.isFinite(newStretch) || newStretch <= 0.5 || newStretch >= 2.0) return;
		if (recordHistory) wellData.pushCoreShiftUndoSnapshot();
		wellData.coreShiftMode = 'affine';
		wellData.coreStretchFactor = Number(newStretch.toFixed(4));
		scheduleCoreTransform();
	}

	function handlePivotChange(val: string) {
		wellData.pushCoreShiftUndoSnapshot();
		const num = parseFloat(val);
		wellData.corePivotDepth = Number.isFinite(num)
			? Number(depthToMeters(num, depthDisplay.unit).toFixed(4))
			: null;
		if (wellData.coreShiftDirty || wellData.coreStretchFactor !== 1.0) {
			wellData.applyCoreDepthTransform();
		}
	}

	function toggleShiftScope() {
		wellData.pushCoreShiftUndoSnapshot();
		wellData.coreShiftScope = wellData.coreShiftScope === 'all' ? 'active-zone' : 'all';
		wellData.applyCoreDepthTransform();
	}

	function addInterpolatedTiePoint() {
		const activePlugs = wellData.getActiveBaseCorePlugs();
		const plugs = activePlugs.length > 0 ? activePlugs : wellData.getBaseCorePlugs();
		const defaultCoreD =
			wellData.coreTiePoints.length > 0
				? Number(
						(
							wellData.coreTiePoints[wellData.coreTiePoints.length - 1].coreDepth + 5.0
						).toFixed(3)
					)
				: plugs.length > 0
					? Number(plugs[0].raw_depth.toFixed(3))
					: Number(wellData.depthRange.min.toFixed(3));
		const defaultLogD = Number(wellData.computeShiftedCoreDepth(defaultCoreD).toFixed(3));
		wellData.addCoreTiePoint(defaultCoreD, defaultLogD, true);
	}

	function updateTiePointField(idx: number, key: 'coreDepth' | 'logDepth', rawVal: string) {
		const num = parseFloat(rawVal);
		if (!Number.isFinite(num)) return;
		const meters = Number(depthToMeters(num, depthDisplay.unit).toFixed(4));
		wellData.updateCoreTiePoint(idx, { [key]: meters }, { sort: true, recordHistory: true });
	}

	function togglePickOnPlot() {
		if (workbench.coreTiePick.active) {
			workbench.cancelCoreTiePick();
		} else {
			wellData.coreShiftMode = 'tie-points';
			workbench.startCoreTiePick();
		}
	}

	function handleSparklineClick(e: MouseEvent) {
		const svg = e.currentTarget as SVGSVGElement;
		const rect = svg.getBoundingClientRect();
		if (rect.width <= 0) return;
		const rel = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
		const lagM = -autoMaxShiftM + rel * (2 * autoMaxShiftM);
		wellData.pushCoreShiftUndoSnapshot();
		wellData.coreShiftMode = 'affine';
		wellData.coreShiftDelta = Number(lagM.toFixed(2));
		wellData.applyCoreDepthTransform();
	}

	function canResetShift(): boolean {
		return (
			wellData.coreShiftDirty ||
			wellData.coreShiftApplied ||
			Math.abs(wellData.coreShiftDelta) > 1e-4 ||
			Math.abs(wellData.coreStretchFactor - 1.0) > 1e-4 ||
			wellData.coreTiePoints.length > 0
		);
	}
</script>

<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-xs">
	<!-- Mode Switcher & Live Status -->
	<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
		<div class="flex items-center gap-1">
			<button
				type="button"
				onclick={() => {
					workbench.cancelCoreTiePick();
					wellData.coreShiftMode = 'affine';
					if (wellData.coreShiftDirty) wellData.applyCoreDepthTransform();
				}}
				class="h-5 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {wellData.coreShiftMode ===
				'affine'
					? 'border-blue-600 bg-blue-600 text-white'
					: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-100'}"
			>
				Shift &amp; Stretch
			</button>
			<button
				type="button"
				onclick={() => {
					if (wellData.coreTiePoints.length === 0) {
						wellData.seedCoreTiePointsFromEnds();
					} else {
						wellData.coreShiftMode = 'tie-points';
						wellData.applyCoreDepthTransform();
					}
				}}
				class="h-5 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {wellData.coreShiftMode ===
				'tie-points'
					? 'border-blue-600 bg-blue-600 text-white'
					: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-100'}"
			>
				Tie-Point Table ({wellData.coreTiePoints.length})
			</button>
		</div>

		<div class="flex flex-wrap items-center gap-1">
			{#if wellData.hasActiveFilter}
				<button
					type="button"
					onclick={toggleShiftScope}
					title={wellData.coreShiftScope === 'active-zone'
						? 'Active Zone Only: only core plugs inside the active zone/depth filter are shifted; out-of-zone plugs keep their saved depths. Click to switch to All Plugs.'
						: 'All Plugs: shift/tie-points extrapolate across all core plugs in the well. Click to restrict shifts to the active zone/filter only.'}
					class="rounded-2xs border px-1.5 py-0.5 font-mono text-[9.5px] font-semibold transition-colors {wellData.coreShiftScope ===
					'active-zone'
						? 'border-blue-400 bg-blue-600 text-white hover:bg-blue-700'
						: 'border-blue-200 bg-blue-50 text-blue-800 hover:bg-blue-100'}"
				>
					{wellData.coreShiftScope === 'active-zone' ? 'Scope: Zone' : 'Scope: All'} ({wellData.getActiveBaseCorePlugs()
						.length}/{wellData.getBaseCorePlugs().length})
				</button>
			{/if}
			{#if wellData.coreShiftDirty}
				<span
					class="rounded-2xs border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-mono text-[9.5px] font-bold text-amber-800"
				>
					Preview Active
				</span>
			{:else if wellData.coreShiftApplied}
				<span
					class="rounded-2xs border border-emerald-300 bg-emerald-50 px-1.5 py-0.5 font-mono text-[9.5px] font-bold text-emerald-800"
				>
					{shiftSummary.savedBadge}
				</span>
			{/if}
		</div>
	</div>

	<!-- Compact Plot Visual & History Bar -->
	<div
		class="mb-1.5 flex flex-wrap items-center justify-between gap-1 rounded-xs border border-[var(--border-hairline)] bg-white/80 px-1.5 py-1 text-[9.5px]"
	>
		<div class="flex flex-wrap items-center gap-1.5">
			<label
				class="flex cursor-pointer items-center gap-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
				title="Overlay original unshifted core plug markers (hollow amber circles/diamonds) on Tracks T5 & T6"
			>
				<input
					type="checkbox"
					checked={workbench.coreTiePick.showUnshiftedGhost}
					onchange={(e) => {
						workbench.coreTiePick = {
							...workbench.coreTiePick,
							showUnshiftedGhost: (e.currentTarget as HTMLInputElement).checked
						};
					}}
					class="h-3 w-3 rounded-2xs border-amber-400 accent-amber-600"
				/>
				<span>Unshifted Ghost</span>
			</label>
			{#if wellData.coreTiePoints.length > 0}
				<label
					class="flex cursor-pointer items-center gap-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
					title="Show draggable tie-point vectors and handles on the well plot"
				>
					<input
						type="checkbox"
						checked={workbench.coreTiePick.showTieOverlay}
						onchange={(e) => {
							workbench.coreTiePick = {
								...workbench.coreTiePick,
								showTieOverlay: (e.currentTarget as HTMLInputElement).checked
							};
						}}
						class="h-3 w-3 rounded-2xs border-blue-400 accent-blue-600"
					/>
					<span>Plot Ties</span>
				</label>
			{/if}
		</div>
		<div class="flex items-center gap-1">
			<button
				type="button"
				disabled={!wellData.canUndoCoreShift}
				onclick={() => wellData.undoCoreDepthShift()}
				title="Undo last core depth-shift change (Ctrl+Z)"
				class="h-4.5 rounded-2xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-35"
			>
				↶ Undo
			</button>
			<button
				type="button"
				disabled={!wellData.canRedoCoreShift}
				onclick={() => wellData.redoCoreDepthShift()}
				title="Redo core depth-shift change (Ctrl+Shift+Z)"
				class="h-4.5 rounded-2xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-35"
			>
				↷ Redo
			</button>
		</div>
	</div>

	{#if wellData.coreShiftMode === 'affine'}
		<!-- Bulk Shift Δd Control -->
		<div class="space-y-1.5">
			<div>
				<div class="mb-0.5 flex items-center justify-between text-[10.5px]">
					<span class="font-medium text-[var(--text-primary)]">
						Depth Shift Δd <span class="text-[var(--text-muted)]">(+ deeper / − shallower)</span>
					</span>
					<div class="flex items-center gap-0.5">
						{#each depthDisplay.unit === 'ft' ? [-2, -0.5, 0.5, 2] : [-0.5, -0.1, 0.1, 0.5] as step}
							<button
								type="button"
								onclick={() => nudgeDeltaDisplay(step)}
								class="mono-num h-4 rounded-2xs border border-[var(--border-hairline)] bg-white px-1 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
							>
								{step > 0 ? `+${step}` : step}
							</button>
						{/each}
					</div>
				</div>
				<div class="flex items-center gap-1.5">
					<input
						type="range"
						min={-sliderRangeDisplay}
						max={sliderRangeDisplay}
						step={depthDisplay.unit === 'ft' ? 0.1 : 0.05}
						value={Number(
							depthFromMeters(wellData.coreShiftDelta, depthDisplay.unit).toFixed(2)
						)}
						onpointerdown={() => wellData.pushCoreShiftUndoSnapshot()}
						oninput={(e) =>
							handleDeltaDisplayChange(
								parseFloat((e.currentTarget as HTMLInputElement).value),
								false
							)}
						class="h-1.5 min-w-0 flex-1 cursor-pointer accent-[var(--accent-primary)]"
					/>
					<input
						type="number"
						step={depthDisplay.unit === 'ft' ? 0.1 : 0.05}
						value={Number(
							depthFromMeters(wellData.coreShiftDelta, depthDisplay.unit).toFixed(2)
						)}
						onchange={(e) =>
							handleDeltaDisplayChange(
								parseFloat((e.currentTarget as HTMLInputElement).value),
								true
							)}
						class="mono-num h-6 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-xs font-semibold"
					/>
					<span class="mono-num text-[10px] text-[var(--text-muted)]"
						>{depthDisplay.unit}</span
					>
				</div>
			</div>

			<!-- Stretch / Compress Factor Control -->
			<div>
				<div class="mb-0.5 flex items-center justify-between text-[10.5px]">
					<span class="font-medium text-[var(--text-primary)]">
						Stretch / Compress Factor
					</span>
					<span
						class="mono-num text-[10px] font-semibold {Math.abs(wellData.coreStretchFactor - 1.0) >
						1e-3
							? 'text-blue-700'
							: 'text-[var(--text-muted)]'}"
					>
						{stretchPctLabel}
					</span>
				</div>
				<div class="flex items-center gap-1.5">
					<input
						type="range"
						min="0.85"
						max="1.15"
						step="0.002"
						value={wellData.coreStretchFactor}
						onpointerdown={() => wellData.pushCoreShiftUndoSnapshot()}
						oninput={(e) =>
							handleStretchChange(
								parseFloat((e.currentTarget as HTMLInputElement).value),
								false
							)}
						class="h-1.5 min-w-0 flex-1 cursor-pointer accent-[var(--accent-primary)]"
					/>
					<input
						type="number"
						step="0.005"
						min="0.5"
						max="1.5"
						value={wellData.coreStretchFactor}
						onchange={(e) =>
							handleStretchChange(
								parseFloat((e.currentTarget as HTMLInputElement).value),
								true
							)}
						class="mono-num h-6 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-xs font-semibold"
					/>
					<span class="mono-num text-[10px] text-[var(--text-muted)]">×</span>
				</div>
			</div>

			{#if !compact}
				<div class="flex items-center justify-between gap-2 pt-0.5 text-[10.5px]">
					<span
						class="text-[var(--text-secondary)]"
						title="Anchor depth held fixed before Δd shift when stretching or compressing"
					>
						Anchor Pivot Depth (d<sub>ref</sub>):
					</span>
					<div class="flex items-center gap-1">
						<input
							type="number"
							step="0.5"
							value={wellData.effectiveCorePivotDepth != null
								? Number(
										depthFromMeters(
											wellData.effectiveCorePivotDepth,
											depthDisplay.unit
										).toFixed(2)
									)
								: ''}
							onchange={(e) => handlePivotChange((e.currentTarget as HTMLInputElement).value)}
							class="mono-num h-5 w-20 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
						/>
						<span class="mono-num text-[10px] text-[var(--text-muted)]"
							>{depthDisplay.unit}</span
						>
						{#if wellData.corePivotDepth !== null}
							<button
								type="button"
								onclick={() => handlePivotChange('')}
								title="Reset pivot to top core plug depth"
								class="h-5 rounded-2xs border border-[var(--border-hairline)] bg-white px-1 text-[9.5px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
							>
								Auto Top
							</button>
						{/if}
					</div>
				</div>
			{/if}

			<!-- 1-Click Auto-Optimize Bar -->
			<div
				class="mt-1 flex flex-wrap items-center justify-between gap-1.5 rounded-xs border border-blue-200/80 bg-blue-50/60 px-2 py-1"
			>
				<div class="flex flex-wrap items-center gap-1.5 text-[10px]">
					<span class="font-semibold text-blue-950">Auto-Match:</span>
					<select
						bind:value={autoTarget}
						class="h-5 rounded-2xs border border-blue-200 bg-white px-1 py-0 text-[10px] font-medium text-slate-800"
					>
						<option value="poro">{wellData.coreComparison.activePoroCurve} × CPORE</option>
						<option value="perm">PERM × CPERM</option>
						<option value="combined">Combined Φ &amp; K</option>
					</select>
					<select
						bind:value={autoMaxShiftM}
						title="Maximum ± depth shift search window"
						class="mono-num h-5 rounded-2xs border border-blue-200 bg-white px-1 py-0 text-[10px] font-medium text-slate-800"
					>
						{#if depthDisplay.unit === 'ft'}
							<option value={5.0}>±16 ft</option>
							<option value={10.0}>±33 ft</option>
							<option value={15.0}>±50 ft</option>
							<option value={25.0}>±82 ft</option>
						{:else}
							<option value={5.0}>±5 m</option>
							<option value={10.0}>±10 m</option>
							<option value={15.0}>±15 m</option>
							<option value={25.0}>±25 m</option>
						{/if}
					</select>
					<label class="flex cursor-pointer items-center gap-1 text-blue-900">
						<input
							type="checkbox"
							bind:checked={allowAutoStretch}
							class="h-3 w-3 rounded-2xs border-blue-300 text-blue-600"
						/>
						<span>+Stretch</span>
					</label>
				</div>
				<button
					type="button"
					onclick={() =>
						wellData.autoOptimizeCoreDepthShift({
							allowStretch: allowAutoStretch,
							target: autoTarget,
							maxShiftM: autoMaxShiftM,
							poroCurve: wellData.coreComparison.activePoroCurve
						})}
					class="h-5 rounded-xs bg-blue-600 px-2 text-[10px] font-semibold text-white hover:bg-blue-700"
				>
					Auto-Optimize Shift
				</button>
			</div>

			{#if !compact && lagSparkGeometry}
				<!-- Clickable Lag-Match Sparkline -->
				<div class="rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-1">
					<div
						class="mb-0.5 flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]"
					>
						<span>Match Quality vs. Lag (click curve to jump)</span>
						<span class="mono-num font-semibold text-emerald-700">
							Best: {depthFromMeters(lagSparkGeometry.bestLagM, depthDisplay.unit) >= 0
								? '+'
								: ''}{fmtNum(
								depthFromMeters(lagSparkGeometry.bestLagM, depthDisplay.unit),
								1
							)}
							{depthDisplay.unit}
						</span>
					</div>
					<!-- svelte-ignore a11y_click_events_have_key_events -->
					<!-- svelte-ignore a11y_no_static_element_interactions -->
					<svg
						viewBox="0 0 240 34"
						preserveAspectRatio="none"
						onclick={handleSparklineClick}
						class="h-8 w-full cursor-pointer rounded-2xs bg-slate-50/70"
					>
						<line
							x1={lagSparkGeometry.zeroX}
							y1="0"
							x2={lagSparkGeometry.zeroX}
							y2="34"
							stroke="#CBD5E1"
							stroke-width="1"
							stroke-dasharray="2 2"
						/>
						<path d={lagSparkGeometry.areaD} fill="rgba(37, 99, 235, 0.12)" />
						<path
							d={lagSparkGeometry.pathD}
							fill="none"
							stroke="#2563EB"
							stroke-width="1.35"
						/>
						<line
							x1={lagSparkGeometry.curX}
							y1="0"
							x2={lagSparkGeometry.curX}
							y2="34"
							stroke="#0F172A"
							stroke-width="1.2"
						/>
						<circle
							cx={lagSparkGeometry.bestX}
							cy={lagSparkGeometry.bestY}
							r="2.6"
							fill="#059669"
							stroke="#FFFFFF"
							stroke-width="0.9"
						/>
					</svg>
					<div class="mono-num flex justify-between text-[8.5px] text-[var(--text-muted)]">
						<span>−{fmtNum(depthFromMeters(autoMaxShiftM, depthDisplay.unit), 0)}{depthDisplay.unit}</span>
						<span>0</span>
						<span>+{fmtNum(depthFromMeters(autoMaxShiftM, depthDisplay.unit), 0)}{depthDisplay.unit}</span>
					</div>
				</div>
			{/if}
		</div>
	{:else}
		<!-- Piecewise-Linear Tie-Point Table + Interactive Well Plot Picking -->
		<div class="space-y-1.5">
			<div class="flex flex-wrap items-center justify-between gap-1 text-[10px]">
				<div class="flex flex-wrap items-center gap-1">
					<button
						type="button"
						disabled={wellData.getBaseCorePlugs().length === 0}
						onclick={togglePickOnPlot}
						title="Pick tie-points directly on the Well Plot (click Core → click Log, or press & drag from Core to Log)"
						class="h-5.5 rounded-2xs border px-2 text-[10px] font-semibold transition-colors disabled:opacity-40 {workbench
							.coreTiePick.active
							? 'border-amber-600 bg-amber-500 text-white shadow-2xs hover:bg-amber-600'
							: 'border-blue-600 bg-blue-600 text-white hover:bg-blue-700'}"
					>
						{workbench.coreTiePick.active ? '✕ Stop Picking' : '⌖ Pick on Plot'}
					</button>
					<button
						type="button"
						onclick={() => wellData.seedCoreTiePointsFromEnds()}
						title="Seed 2 tie-points at the top and bottom of the active cored interval"
						class="h-5.5 rounded-2xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-medium hover:bg-slate-100"
					>
						Seed Top/Bot
					</button>
					{#if detectedCoreRuns.length > 1}
						<button
							type="button"
							onclick={() => wellData.seedCoreTiePointsPerRun(3.0)}
							title="Seed top & bottom tie-points for each detected core barrel/run (splits across gaps > 3m)"
							class="h-5.5 rounded-2xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-medium hover:bg-slate-100"
						>
							Seed Runs ({detectedCoreRuns.length})
						</button>
					{/if}
				</div>
				<div class="flex items-center gap-1">
					{#if wellData.coreTiePoints.length > 0}
						<button
							type="button"
							onclick={() =>
								wellData.refineCoreTiePoints({
									target: autoTarget,
									poroCurve: wellData.coreComparison.activePoroCurve
								})}
							title="Locally micro-optimize each tie-point's target log depth (±2m) while preserving monotonicity & ≤10% stretch"
							class="h-5.5 rounded-2xs border border-blue-200 bg-blue-50 px-1.5 text-[9.5px] font-semibold text-blue-800 hover:bg-blue-100"
						>
							Refine Ties
						</button>
					{/if}
					<button
						type="button"
						onclick={addInterpolatedTiePoint}
						title="Add a tie-point row preserving current interpolated shift"
						class="h-5.5 rounded-2xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-semibold text-[var(--text-primary)] hover:bg-slate-100"
					>
						+ Row
					</button>
				</div>
			</div>

			{#if workbench.coreTiePick.active}
				<div
					class="rounded-xs border border-blue-300 bg-blue-50/90 px-2 py-1 text-[10px] text-blue-950"
				>
					{#if workbench.coreTiePick.editingIdx !== null}
						<strong>Re-picking Tie #{workbench.coreTiePick.editingIdx + 1}:</strong> click the
						new {workbench.coreTiePick.editingField === 'coreDepth'
							? 'core plug/depth'
							: 'target log depth'} on the well plot.
					{:else if workbench.coreTiePick.step === 'log' && workbench.coreTiePick.pendingCoreRawDepth !== null}
						<strong>Step 2/2:</strong> click target log depth for Core
						<span class="mono-num font-bold"
							>{fmtNum(
								depthFromMeters(
									workbench.coreTiePick.pendingCoreRawDepth,
									depthDisplay.unit
								),
								2
							)}
							{depthDisplay.unit}</span
						>. (Esc to cancel)
					{:else}
						<strong>Pick Mode Active:</strong> click a shifted core plug on T5/T6 then click its
						matching log feature — or <strong>press &amp; drag</strong> straight from core to log.
						{#if workbench.coreTiePick.showUnshiftedGhost}
							Hold <strong>Alt</strong> to snap to unshifted ghost markers.
						{/if}
						Existing <span class="font-semibold text-blue-700">T#</span> handles on the plot are
						also draggable (hold <strong>Shift</strong> to bypass monotonic clamping).
					{/if}
				</div>
			{/if}

			{#if tieWarnings.length > 0}
				<div
					class="rounded-xs border px-2 py-1 text-[9.5px] font-medium {hasBadTieWarning
						? 'border-red-300 bg-red-50 text-red-900'
						: 'border-amber-300 bg-amber-50 text-amber-900'}"
				>
					{hasBadTieWarning ? '⚠ QC Alert: ' : '⚠ Notice: '}{tieWarnings[0].warning}
					{#if tieWarnings.length > 1}
						<span class="opacity-80"> (+{tieWarnings.length - 1} more)</span>
					{/if}
				</div>
			{/if}

			{#if wellData.coreTiePoints.length === 0}
				<div
					class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-white py-2.5 text-center text-[10.5px] text-[var(--text-muted)]"
				>
					No tie-points yet. Click <strong>⌖ Pick on Plot</strong> or <strong>Seed Top/Bot</strong>.
				</div>
			{:else}
				<div
					class="max-h-40 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-white"
				>
					<table class="w-full border-collapse text-[10px]">
						<thead
							class="sticky top-0 z-10 bg-[var(--bg-subtle)] text-[9px] font-semibold text-[var(--text-secondary)]"
						>
							<tr class="border-b border-[var(--border-hairline)]">
								<th class="px-1 py-0.5 text-left">#</th>
								<th class="px-1 py-0.5 text-right">Core ({depthDisplay.unit})</th>
								<th class="px-1 py-0.5 text-right">Log ({depthDisplay.unit})</th>
								<th class="px-1 py-0.5 text-right">ΔShift</th>
								<th class="px-1 py-0.5 text-right" title="Local stretch vs previous tie">
									Stretch
								</th>
								<th class="px-1 py-0.5 text-center">Plot</th>
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#each wellData.coreTiePoints as tp, idx}
								{@const coreDisp = depthFromMeters(tp.coreDepth, depthDisplay.unit)}
								{@const logDisp = depthFromMeters(tp.logDepth, depthDisplay.unit)}
								{@const shiftDisp = logDisp - coreDisp}
								{@const seg = idx > 0 ? tieSegments[idx - 1] : null}
								{@const isHovered = workbench.coreTiePick.hoveredIdx === idx}
								<tr
									onmouseenter={() => workbench.setCoreTieHovered(idx)}
									onmouseleave={() => {
										if (workbench.coreTiePick.hoveredIdx === idx) {
											workbench.setCoreTieHovered(null);
										}
									}}
									class="transition-colors {isHovered ? 'bg-blue-50/90' : 'hover:bg-slate-50'}"
								>
									<td class="mono-num px-1 py-0.5 font-semibold text-[var(--text-muted)]">
										{idx + 1}
									</td>
									<td class="px-0.5 py-0.5 text-right">
										<input
											type="number"
											step="any"
											value={Number(coreDisp.toFixed(2))}
											onchange={(e) =>
												updateTiePointField(
													idx,
													'coreDepth',
													(e.currentTarget as HTMLInputElement).value
												)}
											class="mono-num h-5 w-20 rounded-2xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[10px]"
										/>
									</td>
									<td class="px-0.5 py-0.5 text-right">
										<input
											type="number"
											step="any"
											value={Number(logDisp.toFixed(2))}
											onchange={(e) =>
												updateTiePointField(
													idx,
													'logDepth',
													(e.currentTarget as HTMLInputElement).value
												)}
											class="mono-num h-5 w-20 rounded-2xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[10px]"
										/>
									</td>
									<td class="mono-num px-1 py-0.5 text-right font-semibold text-blue-700">
										{shiftDisp >= 0 ? '+' : ''}{fmtNum(shiftDisp, 2)}
									</td>
									<td
										class="mono-num px-1 py-0.5 text-right text-[9.5px] font-semibold {seg?.severity ===
										'bad'
											? 'text-red-700'
											: seg?.severity === 'warn'
												? 'text-amber-700'
												: 'text-[var(--text-muted)]'}"
										title={seg?.warning ?? (seg ? 'Segment stretch relative to previous tie' : 'Top anchor')}
									>
										{#if !seg}
											—
										{:else if seg.inverted}
											INV!
										{:else if seg.duplicateCore}
											DUP!
										{:else if seg.stretchPct !== null}
											{seg.stretchPct >= 0 ? '+' : ''}{seg.stretchPct.toFixed(1)}%
										{:else}
											—
										{/if}
									</td>
									<td class="px-1 py-0.5 text-center whitespace-nowrap">
										<button
											type="button"
											onclick={() =>
												workbench.locateDepth(tp.logDepth, {
													label: `Tie #${idx + 1}`
												})}
											title="Locate Tie #{idx + 1} on well plot (preserves zoom)"
											class="rounded-2xs px-0.5 text-[10px] text-[var(--text-muted)] hover:bg-slate-200 hover:text-blue-700"
										>
											◎
										</button>
										<button
											type="button"
											onclick={() => workbench.startCoreTieRepick(idx, 'logDepth')}
											title="Re-pick Tie #{idx + 1} target log depth on well plot"
											class="rounded-2xs px-0.5 text-[10px] hover:bg-slate-200 {workbench
												.coreTiePick.editingIdx === idx
												? 'font-bold text-amber-600'
												: 'text-[var(--text-muted)] hover:text-blue-700'}"
										>
											⌖
										</button>
										<button
											type="button"
											onclick={() => wellData.removeCoreTiePoint(idx)}
											title="Remove Tie #{idx + 1}"
											class="rounded-2xs px-0.5 text-[11px] text-[var(--text-muted)] hover:bg-red-50 hover:text-red-600"
										>
											×
										</button>
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
		</div>
	{/if}

	<!-- Footer: Live Error Readout (with Before -> After Deltas) + Reset & Save -->
	<div
		class="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-1.5 text-[10px]"
	>
		<div class="mono-num flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[var(--text-secondary)]">
			<span>
				{wellData.coreComparison.activePoroCurve} RMSE:
				<strong class={metricToneClass(gradePoroRmse(wellData.coreComparison.poro.rmse))}
					>{fmtNum(wellData.coreComparison.poro.rmse, 4)}</strong
				>
				{#if poroRmseDelta !== null && Math.abs(poroRmseDelta) >= 0.0005}
					<span
						class="text-[9px] font-semibold {poroRmseDelta < 0
							? 'text-emerald-700'
							: 'text-red-600'}"
						title="Change vs unshifted core baseline"
						>({poroRmseDelta < 0 ? '' : '+'}{fmtNum(poroRmseDelta, 3)})</span
					>
				{/if}
				(CCC
				<strong class={metricToneClass(gradeCcc(wellData.coreComparison.poro.ccc))}
					>{fmtNum(wellData.coreComparison.poro.ccc, 3)}</strong
				>{#if poroCccDelta !== null && Math.abs(poroCccDelta) >= 0.005}<span
						class="ml-0.5 text-[9px] font-semibold {poroCccDelta > 0
							? 'text-emerald-700'
							: 'text-red-600'}"
						title="Change vs unshifted core baseline"
						>{poroCccDelta > 0 ? '+' : ''}{fmtNum(poroCccDelta, 2)}</span
					>{/if})
			</span>
			<span>
				K log₁₀RMSE:
				<strong
					class={metricToneClass(gradePermLogRmse(wellData.coreComparison.perm.log10_rmse))}
					>{fmtNum(wellData.coreComparison.perm.log10_rmse, 3)}</strong
				>
				{#if permRmseDelta !== null && Math.abs(permRmseDelta) >= 0.005}
					<span
						class="text-[9px] font-semibold {permRmseDelta < 0
							? 'text-emerald-700'
							: 'text-red-600'}"
						title="Change vs unshifted core baseline"
						>({permRmseDelta < 0 ? '' : '+'}{fmtNum(permRmseDelta, 2)})</span
					>
				{/if}
				(CCC
				<strong class={metricToneClass(gradeCcc(wellData.coreComparison.perm.ccc))}
					>{fmtNum(wellData.coreComparison.perm.ccc, 3)}</strong
				>{#if permCccDelta !== null && Math.abs(permCccDelta) >= 0.005}<span
						class="ml-0.5 text-[9px] font-semibold {permCccDelta > 0
							? 'text-emerald-700'
							: 'text-red-600'}"
						title="Change vs unshifted core baseline"
						>{permCccDelta > 0 ? '+' : ''}{fmtNum(permCccDelta, 2)}</span
					>{/if})
			</span>
		</div>

		<div class="flex items-center gap-1">
			<button
				type="button"
				disabled={!canResetShift()}
				onclick={() => wellData.resetCoreDepthShift()}
				class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-2 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-40"
			>
				Reset
			</button>
			<button
				type="button"
				disabled={!wellData.coreShiftDirty || wellData.isCalculating}
				onclick={() => wellData.saveCoreDepthShift()}
				class="h-5 rounded-xs bg-emerald-600 px-2 text-[10px] font-semibold text-white hover:bg-emerald-700 disabled:opacity-40"
			>
				{wellData.isCalculating ? 'Saving...' : 'Save Core Shift'}
			</button>
		</div>
	</div>
	{#if wellData.coreShiftDirty || wellData.coreShiftApplied}
		<div
			class="mt-1 border-t border-[var(--border-hairline)] pt-1 text-[9px] text-[var(--text-muted)]"
		>
			Lineage: <span class="mono-num">RAW_DEPTH → DEPTH</span> (<span class="mono-num">SHIFT_M</span
			>) • <span class="mono-num">CPORE_UNSHIFTED / CPERM_UNSHIFTED</span> preserved
		</div>
	{/if}
</div>
