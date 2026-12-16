<script lang="ts">
	import { onDestroy } from 'svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import {
		workbench,
		type VshBaselineInterval,
		type VshGrBaselineMode,
		type VshGrTransform
	} from '$lib/state/workbench.svelte';
	import { fmtNum } from '$lib/utils/formatters';
	import {
		gammaBottomEndpoints,
		gammaEndpoints,
		gammaLabel,
		selectedGamma,
		setGammaBottomEndpoints,
		setGammaEndpoints,
		VSH_GR_TRANSFORM_OPTIONS
	} from '$lib/utils/lithology';
	import {
		buildVshStatsTooltip,
		gradeCcc,
		gradeVshBias,
		gradeVshRmse,
		metricToneClass
	} from '$lib/utils/coreParityMetrics';

	interface Props {
		compact?: boolean;
		onapply?: () => void;
	}

	let { compact = false, onapply }: Props = $props();
	let vshRafId = 0;

	let lp = $derived(workbench.lithoParams);
	let endpoints = $derived(gammaEndpoints(lp));
	let bottomEndpoints = $derived(gammaBottomEndpoints(lp));
	let sourceLabel = $derived(gammaLabel(lp));
	let isSpOnly = $derived(lp.gammaSource === 'sp');
	let hasTvd = $derived(
		Boolean(
			(wellData.curves['TVD'] ?? wellData.curves['TVDSS'] ?? wellData.curves['TVD_SS'])?.some(
				Number.isFinite
			)
		)
	);

	/** Active gamma input curve provenance & environmental diagnostic. */
	let inputProvenance = $derived.by(() => {
		const curves = wellData.curves;
		let activeCurve = sourceLabel;
		if (lp.gammaSource === 'gr') {
			if (workbench.enhanceParams.useEnhancedLogs && curves['GR_ENH']?.some(Number.isFinite)) {
				activeCurve = 'GR_ENH';
			} else if (lp.useNormalizedLogs && curves['GR_NORM']?.some(Number.isFinite)) {
				activeCurve = 'GR_NORM';
			} else if (
				workbench.envCorrParams.useEnvCorrected &&
				curves['GR_ENV_CORR']?.some(Number.isFinite)
			) {
				activeCurve = 'GR_ENV_CORR';
			} else if (lp.useImputedLogs && curves['GR_IMP']?.some(Number.isFinite)) {
				activeCurve = 'GR_IMP';
			} else {
				activeCurve = 'GR';
			}
		}

		// Detect uranium excess when both GR and CGR exist
		let uraniumWarning: string | null = null;
		if (lp.gammaSource === 'gr' && curves['GR'] && curves['CGR']) {
			const diffs: number[] = [];
			for (const i of wellData.visibleIndices) {
				const g = curves['GR'][i];
				const c = curves['CGR'][i];
				if (Number.isFinite(g) && Number.isFinite(c)) diffs.push(g - c);
			}
			if (diffs.length >= 10) {
				diffs.sort((a, b) => a - b);
				const medDiff = diffs[Math.floor(diffs.length / 2)];
				if (medDiff >= 15) {
					uraniumWarning = `Uranium excess detected (median GR−CGR = +${medDiff.toFixed(0)} gAPI) — consider CGR`;
				}
			}
		}
		return { activeCurve, uraniumWarning };
	});

	let bestTransformValue = $derived.by(() => {
		const mat = wellData.vshComparison.transformMatrix;
		let best: VshGrTransform | null = null;
		let bestRmse = Infinity;
		for (const row of mat) {
			if (row.rmse !== null && row.rmse < bestRmse) {
				bestRmse = row.rmse;
				best = row.value;
			}
		}
		return best;
	});

	function scheduleLiveVshGr() {
		if (vshRafId) cancelAnimationFrame(vshRafId);
		vshRafId = requestAnimationFrame(() => {
			vshRafId = 0;
			wellData.applyLiveVshGr();
		});
	}

	onDestroy(() => {
		if (vshRafId) cancelAnimationFrame(vshRafId);
	});

	function handleGrCleanChange(val: number) {
		if (!Number.isFinite(val)) return;
		const clamped = Math.max(0, Math.min(endpoints.shale - 0.1, Number(val.toFixed(1))));
		setGammaEndpoints(lp, clamped, endpoints.shale);
		scheduleLiveVshGr();
	}

	function handleGrClayChange(val: number) {
		if (!Number.isFinite(val)) return;
		const clamped = Math.max(endpoints.clean + 0.1, Number(val.toFixed(1)));
		setGammaEndpoints(lp, endpoints.clean, clamped);
		scheduleLiveVshGr();
	}

	function handleGrCleanBottomChange(val: number) {
		if (!Number.isFinite(val)) return;
		const clamped = Math.max(0, Math.min(bottomEndpoints.shale - 0.1, Number(val.toFixed(1))));
		setGammaBottomEndpoints(lp, clamped, bottomEndpoints.shale);
		scheduleLiveVshGr();
	}

	function handleGrClayBottomChange(val: number) {
		if (!Number.isFinite(val)) return;
		const clamped = Math.max(bottomEndpoints.clean + 0.1, Number(val.toFixed(1)));
		setGammaBottomEndpoints(lp, bottomEndpoints.clean, clamped);
		scheduleLiveVshGr();
	}

	function setBaselineMode(mode: VshGrBaselineMode) {
		lp.vshGrBaselineMode = mode;
		if (mode === 'top_bottom') {
			if (lp.grCleanBottom == null && lp.gammaSource === 'gr') {
				setGammaBottomEndpoints(lp, endpoints.clean, endpoints.shale);
			} else if (lp.gammaCleanBottom == null && lp.gammaSource !== 'gr') {
				setGammaBottomEndpoints(lp, endpoints.clean, endpoints.shale);
			}
		} else if (mode === 'intervals' && (!lp.vshGrIntervals || lp.vshGrIntervals.length === 0)) {
			lp.vshGrIntervals = wellData.seedVshIntervalsFromZones(0.05, 0.95);
		}
		wellData.applyLiveVshGr();
	}

	function setTransform(tr: VshGrTransform) {
		lp.vshGrTransform = tr;
		wellData.applyLiveVshGr();
	}

	function seedPercentiles(pLow: number, pHigh: number) {
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const gamma = selectedGamma(lp, wellData.curves);
		const badholeArr = wellData.curves['BADHOLE'] ?? [];
		const coalArr = wellData.curves['COAL_FLAG'] ?? [];

		const calcPct = (indices: number[]) => {
			const values = indices
				.filter((i) => {
					const g = gamma[i];
					if (!Number.isFinite(g)) return false;
					if (Number.isFinite(badholeArr[i]) && badholeArr[i] > 0.5) return false;
					if (Number.isFinite(coalArr[i]) && coalArr[i] > 0.5) return false;
					return true;
				})
				.map((i) => gamma[i])
				.sort((a, b) => a - b);
			if (!values.length) return null;
			const pct = (f: number) => {
				const idx = (values.length - 1) * f;
				const lo = Math.floor(idx);
				return values[lo] + (values[Math.ceil(idx)] - values[lo]) * (idx - lo);
			};
			const clean = Number(Math.max(0, pct(pLow)).toFixed(1));
			const shale = Number(Math.max(clean + 1.0, pct(pHigh)).toFixed(1));
			return { clean, shale };
		};

		if (lp.vshGrBaselineMode === 'intervals') {
			const seeded = wellData.seedVshIntervalsFromZones(pLow, pHigh);
			if (!seeded.length) {
				wellData.lastError = `No valid good-hole ${sourceLabel} samples available for interval seeding.`;
				return;
			}
			lp.vshGrIntervals = seeded;
			wellData.applyLiveVshGr();
			return;
		}

		if (lp.vshGrBaselineMode === 'top_bottom') {
			const vis = wellData.visibleIndices.filter((i) => Number.isFinite(dept[i]));
			if (vis.length < 4) {
				const allRes = calcPct(wellData.visibleIndices);
				if (!allRes) {
					wellData.lastError = `No valid good-hole ${sourceLabel} samples available for calibration.`;
					return;
				}
				setGammaEndpoints(lp, allRes.clean, allRes.shale);
				setGammaBottomEndpoints(lp, allRes.clean, allRes.shale);
				wellData.applyLiveVshGr();
				return;
			}
			const sortedVis = [...vis].sort((a, b) => dept[a] - dept[b]);
			const mid = Math.floor(sortedVis.length / 2);
			const topRes = calcPct(sortedVis.slice(0, mid)) ?? calcPct(sortedVis);
			const botRes = calcPct(sortedVis.slice(mid)) ?? calcPct(sortedVis);
			if (!topRes || !botRes) {
				wellData.lastError = `No valid good-hole ${sourceLabel} samples available for calibration.`;
				return;
			}
			setGammaEndpoints(lp, topRes.clean, topRes.shale);
			setGammaBottomEndpoints(lp, botRes.clean, botRes.shale);
			wellData.applyLiveVshGr();
			return;
		}

		const res = calcPct(wellData.visibleIndices);
		if (!res) {
			wellData.lastError = `No valid good-hole ${sourceLabel} samples available for calibration.`;
			return;
		}
		setGammaEndpoints(lp, res.clean, res.shale);
		wellData.applyLiveVshGr();
	}

	function updateInterval(index: number, patch: Partial<VshBaselineInterval>) {
		lp.vshGrIntervals = lp.vshGrIntervals.map((iv, idx) =>
			idx === index ? { ...iv, ...patch } : iv
		);
		scheduleLiveVshGr();
	}

	function addInterval() {
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const visDepths = wellData.visibleIndices.map((i) => dept[i]).filter(Number.isFinite);
		const minD = visDepths.length ? Math.min(...visDepths) : 0;
		const maxD = visDepths.length ? Math.max(...visDepths) : 100;
		const existing = lp.vshGrIntervals ?? [];
		let topD = Number(minD.toFixed(2));
		let botD = Number(maxD.toFixed(2));
		if (existing.length > 0) {
			const last = existing[existing.length - 1];
			const span = Math.max(10, (last.bottom_depth - last.top_depth) * 0.5);
			const split = Number(((last.top_depth + last.bottom_depth) / 2).toFixed(2));
			if (last.bottom_depth < maxD - 1) {
				topD = last.bottom_depth;
				botD = Number(maxD.toFixed(2));
			} else {
				// Split the last interval in half cleanly
				lp.vshGrIntervals = existing.map((iv, i) =>
					i === existing.length - 1 ? { ...iv, bottom_depth: split } : iv
				);
				topD = split;
				botD = Number(Math.max(split + span * 0.1, last.bottom_depth).toFixed(2));
			}
		}
		lp.vshGrIntervals = [
			...(lp.vshGrIntervals ?? []),
			{
				top_depth: topD,
				bottom_depth: botD,
				gr_clean_top: endpoints.clean,
				gr_clean_bottom: endpoints.clean,
				gr_shale_top: endpoints.shale,
				gr_shale_bottom: endpoints.shale,
				zone: `Interval ${(lp.vshGrIntervals?.length ?? 0) + 1}`,
				transform: null
			}
		];
		wellData.applyLiveVshGr();
	}

	function removeInterval(index: number) {
		lp.vshGrIntervals = lp.vshGrIntervals.filter((_, i) => i !== index);
		wellData.applyLiveVshGr();
	}

	function linkAdjacentIntervals() {
		if (!lp.vshGrIntervals || lp.vshGrIntervals.length < 2) return;
		const sorted = [...lp.vshGrIntervals].sort((a, b) => a.top_depth - b.top_depth);
		for (let i = 1; i < sorted.length; i++) {
			const avgClean = Number(((sorted[i - 1].gr_clean_bottom + sorted[i].gr_clean_top) / 2).toFixed(1));
			const avgShale = Number(((sorted[i - 1].gr_shale_bottom + sorted[i].gr_shale_top) / 2).toFixed(1));
			sorted[i - 1] = {
				...sorted[i - 1],
				bottom_depth: sorted[i].top_depth,
				gr_clean_bottom: avgClean,
				gr_shale_bottom: avgShale
			};
			sorted[i] = {
				...sorted[i],
				gr_clean_top: avgClean,
				gr_shale_top: avgShale
			};
		}
		lp.vshGrIntervals = sorted;
		wellData.applyLiveVshGr();
	}
</script>

<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-xs">
	<!-- Input Curve Provenance + Advisory -->
	<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1 text-[10px]">
		<span class="text-[var(--text-secondary)]">
			Input: <strong class="mono-num text-[var(--text-primary)]">{inputProvenance.activeCurve}</strong>
		</span>
		<div class="flex items-center gap-1">
			{#if !isSpOnly}
				<span
					class="rounded-2xs border border-indigo-200 bg-indigo-50 px-1.5 py-0.25 text-[9.5px] font-semibold text-indigo-800"
				>
					{VSH_GR_TRANSFORM_OPTIONS.find((o) => o.value === (lp.vshGrTransform ?? 'linear'))?.shortLabel ?? 'Linear'}
				</span>
			{/if}
			<span
				class="rounded-2xs border border-slate-200 bg-white px-1.5 py-0.25 text-[9.5px] font-medium text-slate-700"
			>
				{lp.vshGrBaselineMode === 'top_bottom'
					? `Top→Bot (${(lp.vshGrDepthBasis ?? 'md').toUpperCase()})`
					: lp.vshGrBaselineMode === 'intervals'
						? `${lp.vshGrIntervals?.length ?? 0} Intervals (${(lp.vshGrDepthBasis ?? 'md').toUpperCase()})`
						: 'Constant'}
			</span>
		</div>
	</div>

	{#if inputProvenance.uraniumWarning}
		<div
			class="mb-1.5 rounded-xs border border-amber-200 bg-amber-50/80 px-1.5 py-1 text-[9.5px] text-amber-900"
		>
			⚠ {inputProvenance.uraniumWarning}
		</div>
	{/if}

	<!-- Nonlinear Vsh Transform Selector & Comparison Strip -->
	{#if !isSpOnly}
		<div class="mb-2 rounded-xs border border-[var(--border-hairline)] bg-white p-1.5">
			<div class="mb-1 flex items-center justify-between gap-1.5">
				<span class="text-[10px] font-semibold text-[var(--text-primary)]">
					Vsh Transform
				</span>
				<select
					value={lp.vshGrTransform ?? 'linear'}
					onchange={(e) => setTransform((e.currentTarget as HTMLSelectElement).value as VshGrTransform)}
					class="h-5 max-w-[165px] rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[10px] font-medium text-[var(--text-primary)]"
				>
					{#each VSH_GR_TRANSFORM_OPTIONS as opt}
						<option value={opt.value}>{opt.label}</option>
					{/each}
				</select>
			</div>

			{#if lp.vshGrTransform === 'density_ratio'}
				<div class="mb-1 flex items-center justify-between gap-2 text-[10px]">
					<span class="text-[var(--text-secondary)]">Shale density ρ<sub>sh</sub> (g/cc)</span>
					<input
						type="number"
						min="2.0"
						max="3.2"
						step="0.02"
						value={lp.vshGrRhoShale ?? 2.65}
						onchange={(e) => {
							const v = parseFloat((e.currentTarget as HTMLInputElement).value);
							if (Number.isFinite(v) && v > 1.5 && v <= 3.5) {
								lp.vshGrRhoShale = v;
								scheduleLiveVshGr();
							}
						}}
						class="mono-num h-5 w-16 rounded-2xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
					/>
				</div>
			{/if}

			{#if wellData.vshComparison.active.count > 0}
				<div class="grid grid-cols-3 gap-1 pt-0.5">
					{#each wellData.vshComparison.transformMatrix as tm}
						{@const isActive = (lp.vshGrTransform ?? 'linear') === tm.value}
						{@const isBest = bestTransformValue === tm.value}
						<button
							type="button"
							onclick={() => setTransform(tm.value)}
							title={`${tm.label}: RMSE=${fmtNum(tm.rmse, 4)}, Bias=${tm.bias !== null && tm.bias >= 0 ? '+' : ''}${fmtNum(tm.bias, 3)}, CCC=${fmtNum(tm.ccc, 3)}`}
							class="flex flex-col items-start rounded-2xs border px-1 py-0.5 text-left transition-colors {isActive
								? 'border-indigo-600 bg-indigo-50 text-indigo-950'
								: 'border-[var(--border-hairline)] bg-slate-50/70 text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							<div class="flex w-full items-center justify-between text-[9px] font-semibold">
								<span class="truncate">{tm.label}</span>
								{#if isBest}
									<span class="text-[8.5px] font-bold text-emerald-700">★</span>
								{/if}
							</div>
							<div class="mono-num text-[9px] text-[var(--text-muted)]">
								{fmtNum(tm.rmse, 3)}
							</div>
						</button>
					{/each}
				</div>
			{/if}
		</div>
	{/if}

	<!-- Baseline Normalization Mode Switcher -->
	<div class="mb-2 flex flex-wrap items-center justify-between gap-1">
		<div class="flex items-center gap-0.5">
			{#each [
				['constant', 'Constant', 'Single GR Clean & GR Shale across entire interval'],
				['top_bottom', 'Top → Bot', 'Linearly varying GR Clean & GR Shale from top to bottom'],
				['intervals', 'Intervals', 'Piecewise zone/depth intervals with independent top & bottom baselines']
			] as [mKey, mLbl, mTip]}
				<button
					type="button"
					title={mTip}
					onclick={() => setBaselineMode(mKey as VshGrBaselineMode)}
					class="h-5 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {(lp.vshGrBaselineMode ??
						'constant') === mKey
						? 'border-slate-800 bg-slate-800 text-white'
						: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-100'}"
				>
					{mLbl}
				</button>
			{/each}
		</div>

		{#if (lp.vshGrBaselineMode ?? 'constant') !== 'constant' && hasTvd}
			<div
				class="flex items-center overflow-hidden rounded-xs border border-[var(--border-hairline)] bg-white text-[9.5px]"
				title="Compaction trends follow TVD in deviated wells; casing/run shifts follow MD"
			>
				{#each ['md', 'tvd'] as basis}
					<button
						type="button"
						onclick={() => {
							lp.vshGrDepthBasis = basis as 'md' | 'tvd';
							wellData.applyLiveVshGr();
						}}
						class="h-5 px-1.5 font-semibold uppercase {(lp.vshGrDepthBasis ?? 'md') === basis
							? 'bg-blue-600 text-white'
							: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{basis}
					</button>
				{/each}
			</div>
		{/if}
	</div>

	<!-- Scope Switcher -->
	<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1">
		<div class="flex flex-wrap items-center gap-1">
			{#each [
				['shale_sand', 'Shale + Water Sand', 'Calibrate in Clean Shale and Clean Water-Bearing Sand intervals'],
				['shale_only', 'Clean Shale Only', 'Calibrate in Clean Shale interval only (when clean water sand is unavailable)'],
				['all', 'All Good-Hole', 'Calibrate across all valid non-badhole, non-coal depths'],
				...(workbench.brushedDepthIndices.size > 0
					? [['brushed', `Lasso (${workbench.brushedDepthIndices.size})`, 'Calibrate on lasso-selected points']]
					: [])
			] as [sKey, sLbl, sTip]}
				<button
					type="button"
					title={sTip}
					onclick={() => (workbench.vshCalibScope = sKey as any)}
					class="h-5 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {workbench.vshCalibScope ===
					sKey
						? 'border-blue-600 bg-blue-600 text-white'
						: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-100'}"
				>
					{sLbl}
				</button>
			{/each}
		</div>
	</div>

	<!-- Anchor Regime Status Cards (Clean Water Sand vs Clean Shale) -->
	<div class="mb-2 grid grid-cols-2 gap-1.5 text-[10px]">
		<div class="rounded-xs border border-amber-200/90 bg-amber-50/50 px-1.5 py-1">
			<div class="flex items-center justify-between font-semibold text-amber-950">
				<span>Clean Water Sand</span>
				<span class="mono-num text-[9.5px] text-amber-800">n={wellData.vshComparison.sand.count}</span>
			</div>
			{#if wellData.vshComparison.sand.count > 0}
				<div class="mono-num mt-0.5 flex items-center justify-between text-[9.5px] text-slate-700">
					<span>Vsh<sub>DN</sub>: <strong>{fmtNum(wellData.vshComparison.sand.mean_vsh_dn, 2)}</strong></span>
					<span>Vsh<sub>GR</sub>: <strong>{fmtNum(wellData.vshComparison.sand.mean_vsh_gr, 2)}</strong></span>
					<span
						class={Math.abs(wellData.vshComparison.sand.bias ?? 0) <= 0.04
							? 'font-bold text-emerald-700'
							: 'font-bold text-amber-800'}
					>
						Δ{wellData.vshComparison.sand.bias! >= 0 ? '+' : ''}{fmtNum(wellData.vshComparison.sand.bias, 2)}
					</span>
				</div>
			{:else}
				<div class="mt-0.5 text-[9.5px] text-[var(--text-muted)]">
					No clean water sand (Vsh<sub>DN</sub> ≤ {workbench.vshSandCutoff.toFixed(2)})
				</div>
			{/if}
		</div>

		<div class="rounded-xs border border-emerald-200/90 bg-emerald-50/50 px-1.5 py-1">
			<div class="flex items-center justify-between font-semibold text-emerald-950">
				<span>Clean Shale</span>
				<span class="mono-num text-[9.5px] text-emerald-800">n={wellData.vshComparison.shale.count}</span>
			</div>
			{#if wellData.vshComparison.shale.count > 0}
				<div class="mono-num mt-0.5 flex items-center justify-between text-[9.5px] text-slate-700">
					<span>Vsh<sub>DN</sub>: <strong>{fmtNum(wellData.vshComparison.shale.mean_vsh_dn, 2)}</strong></span>
					<span>Vsh<sub>GR</sub>: <strong>{fmtNum(wellData.vshComparison.shale.mean_vsh_gr, 2)}</strong></span>
					<span
						class={Math.abs(wellData.vshComparison.shale.bias ?? 0) <= 0.04
							? 'font-bold text-emerald-700'
							: 'font-bold text-amber-800'}
					>
						Δ{wellData.vshComparison.shale.bias! >= 0 ? '+' : ''}{fmtNum(wellData.vshComparison.shale.bias, 2)}
					</span>
				</div>
			{:else}
				<div class="mt-0.5 text-[9.5px] text-[var(--text-muted)]">
					No clean shale (Vsh<sub>DN</sub> ≥ {workbench.vshShaleCutoff.toFixed(2)})
				</div>
			{/if}
		</div>
	</div>

	{#if wellData.vshComparison.coreParity.count > 0}
		<div
			class="mono-num mb-2 flex items-center justify-between rounded-xs border border-violet-200 bg-violet-50/60 px-1.5 py-1 text-[10px] text-violet-950"
		>
			<span>
				Core XRD ({wellData.vshComparison.coreParity.curveName}, n={wellData.vshComparison.coreParity.count})
			</span>
			<span>
				RMSE: <strong>{fmtNum(wellData.vshComparison.coreParity.rmse, 3)}</strong> · Bias:
				<strong>
					{(wellData.vshComparison.coreParity.bias ?? 0) >= 0 ? '+' : ''}{fmtNum(wellData.vshComparison.coreParity.bias, 3)}
				</strong>
			</span>
		</div>
	{/if}

	<!-- Baseline Endpoint Controls -->
	{#if (lp.vshGrBaselineMode ?? 'constant') === 'intervals'}
		<div class="space-y-1.5">
			<div class="flex flex-wrap items-center justify-between gap-1">
				<span class="text-[10px] font-semibold text-[var(--text-primary)]">
					Interval Baselines (Top → Bottom, gAPI)
				</span>
				<div class="flex items-center gap-1">
					<button
						type="button"
						onclick={() => {
							lp.vshGrIntervals = wellData.seedVshIntervalsFromZones(0.05, 0.95);
							wellData.applyLiveVshGr();
						}}
						title="Seed good-hole, non-coal P5/P95 intervals from well zones"
						class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
					>
						Seed Zones
					</button>
					{#if (lp.vshGrIntervals?.length ?? 0) >= 2}
						<button
							type="button"
							onclick={linkAdjacentIntervals}
							title="Make adjacent interval baselines continuous across boundaries"
							class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
						>
							Link Knots
						</button>
					{/if}
					<button
						type="button"
						onclick={addInterval}
						class="h-5 rounded-xs border border-blue-200 bg-blue-50 px-1.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
					>
						+ Add
					</button>
				</div>
			</div>

			<div class="max-h-56 space-y-1 overflow-y-auto pr-0.5">
				{#each lp.vshGrIntervals ?? [] as iv, idx (idx)}
					<div class="rounded-xs border border-[var(--border-hairline)] bg-white p-1.5 text-[10px]">
						<div class="mb-1 flex items-center justify-between gap-1">
							<input
								type="text"
								value={iv.zone ?? `Interval ${idx + 1}`}
								onchange={(e) =>
									updateInterval(idx, { zone: (e.currentTarget as HTMLInputElement).value })}
								class="h-5 min-w-0 flex-1 rounded-2xs border border-[var(--border-hairline)] px-1 text-[10px] font-semibold"
							/>
							<select
								value={iv.transform ?? ''}
								title="Optional per-interval transform override"
								onchange={(e) => {
									const v = (e.currentTarget as HTMLSelectElement).value;
									updateInterval(idx, { transform: v ? (v as VshGrTransform) : null });
								}}
								class="h-5 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[9.5px]"
							>
								<option value="">Global Tr.</option>
								{#each VSH_GR_TRANSFORM_OPTIONS as opt}
									<option value={opt.value}>{opt.shortLabel}</option>
								{/each}
							</select>
							<button
								type="button"
								onclick={() => removeInterval(idx)}
								title="Remove interval"
								class="h-5 rounded-2xs border border-rose-200 bg-rose-50 px-1 text-[9.5px] font-semibold text-rose-700 hover:bg-rose-100"
							>
								×
							</button>
						</div>

						<div class="grid grid-cols-2 gap-1 text-[9.5px]">
							<label class="flex items-center justify-between gap-1">
								<span class="text-[var(--text-muted)]">Top MD</span>
								<input
									type="number"
									step="1"
									value={iv.top_depth}
									onchange={(e) =>
										updateInterval(idx, {
											top_depth: parseFloat((e.currentTarget as HTMLInputElement).value) || 0
										})}
									class="mono-num h-5 w-16 rounded-2xs border border-[var(--border-hairline)] px-1 text-right"
								/>
							</label>
							<label class="flex items-center justify-between gap-1">
								<span class="text-[var(--text-muted)]">Bot MD</span>
								<input
									type="number"
									step="1"
									value={iv.bottom_depth}
									onchange={(e) =>
										updateInterval(idx, {
											bottom_depth: parseFloat((e.currentTarget as HTMLInputElement).value) || 0
										})}
									class="mono-num h-5 w-16 rounded-2xs border border-[var(--border-hairline)] px-1 text-right"
								/>
							</label>
							<label class="flex items-center justify-between gap-1">
								<span class="text-amber-800">Clean Top</span>
								<input
									type="number"
									step="0.5"
									min="0"
									value={iv.gr_clean_top}
									onchange={(e) =>
										updateInterval(idx, {
											gr_clean_top: Math.max(
												0,
												parseFloat((e.currentTarget as HTMLInputElement).value) || 0
											)
										})}
									class="mono-num h-5 w-16 rounded-2xs border border-amber-200 px-1 text-right"
								/>
							</label>
							<label class="flex items-center justify-between gap-1">
								<span class="text-amber-800">Clean Bot</span>
								<input
									type="number"
									step="0.5"
									min="0"
									value={iv.gr_clean_bottom}
									onchange={(e) =>
										updateInterval(idx, {
											gr_clean_bottom: Math.max(
												0,
												parseFloat((e.currentTarget as HTMLInputElement).value) || 0
											)
										})}
									class="mono-num h-5 w-16 rounded-2xs border border-amber-200 px-1 text-right"
								/>
							</label>
							<label class="flex items-center justify-between gap-1">
								<span class="text-emerald-800">Shale Top</span>
								<input
									type="number"
									step="0.5"
									min="1"
									value={iv.gr_shale_top}
									onchange={(e) =>
										updateInterval(idx, {
											gr_shale_top: Math.max(
												iv.gr_clean_top + 0.5,
												parseFloat((e.currentTarget as HTMLInputElement).value) || 100
											)
										})}
									class="mono-num h-5 w-16 rounded-2xs border border-emerald-200 px-1 text-right"
								/>
							</label>
							<label class="flex items-center justify-between gap-1">
								<span class="text-emerald-800">Shale Bot</span>
								<input
									type="number"
									step="0.5"
									min="1"
									value={iv.gr_shale_bottom}
									onchange={(e) =>
										updateInterval(idx, {
											gr_shale_bottom: Math.max(
												iv.gr_clean_bottom + 0.5,
												parseFloat((e.currentTarget as HTMLInputElement).value) || 100
											)
										})}
									class="mono-num h-5 w-16 rounded-2xs border border-emerald-200 px-1 text-right"
								/>
							</label>
						</div>
					</div>
				{/each}
			</div>
		</div>
	{:else}
		<!-- Constant or Top->Bottom Interactive Sliders -->
		<div class="space-y-1.5">
			<div>
				<div class="mb-0.5 flex items-center justify-between text-[10.5px]">
					<span class="font-medium text-[var(--text-primary)]">
						{sourceLabel} Clean {lp.vshGrBaselineMode === 'top_bottom' ? 'Top' : ''}
						<span class="text-[var(--text-muted)]">(Vsh=0)</span>
					</span>
					<div class="flex items-center gap-0.5">
						{#each [-5, -1, 1, 5] as step}
							<button
								type="button"
								onclick={() => handleGrCleanChange(endpoints.clean + step)}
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
						min="0"
						max={Math.max(90, endpoints.shale)}
						step="0.5"
						value={endpoints.clean}
						oninput={(e) =>
							handleGrCleanChange(parseFloat((e.currentTarget as HTMLInputElement).value))}
						class="h-1.5 min-w-0 flex-1 cursor-pointer accent-amber-600"
					/>
					<input
						type="number"
						step="0.5"
						min="0"
						value={endpoints.clean}
						onchange={(e) =>
							handleGrCleanChange(parseFloat((e.currentTarget as HTMLInputElement).value))}
						class="mono-num h-6 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-xs font-semibold"
					/>
					<span class="mono-num text-[10px] text-[var(--text-muted)]">gAPI</span>
				</div>
			</div>

			{#if lp.vshGrBaselineMode === 'top_bottom'}
				<div>
					<div class="mb-0.5 flex items-center justify-between text-[10.5px]">
						<span class="font-medium text-amber-900">
							{sourceLabel} Clean Bottom <span class="text-[var(--text-muted)]">(Vsh=0)</span>
						</span>
						<div class="flex items-center gap-0.5">
							{#each [-5, -1, 1, 5] as step}
								<button
									type="button"
									onclick={() => handleGrCleanBottomChange(bottomEndpoints.clean + step)}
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
							min="0"
							max={Math.max(90, bottomEndpoints.shale)}
							step="0.5"
							value={bottomEndpoints.clean}
							oninput={(e) =>
								handleGrCleanBottomChange(
									parseFloat((e.currentTarget as HTMLInputElement).value)
								)}
							class="h-1.5 min-w-0 flex-1 cursor-pointer accent-amber-500"
						/>
						<input
							type="number"
							step="0.5"
							min="0"
							value={bottomEndpoints.clean}
							onchange={(e) =>
								handleGrCleanBottomChange(
									parseFloat((e.currentTarget as HTMLInputElement).value)
								)}
							class="mono-num h-6 w-16 rounded-xs border border-amber-200 bg-white px-1 text-right text-xs font-semibold"
						/>
						<span class="mono-num text-[10px] text-[var(--text-muted)]">gAPI</span>
					</div>
				</div>
			{/if}

			<div>
				<div class="mb-0.5 flex items-center justify-between text-[10.5px]">
					<span class="font-medium text-[var(--text-primary)]">
						{sourceLabel} Shale {lp.vshGrBaselineMode === 'top_bottom' ? 'Top' : ''}
						<span class="text-[var(--text-muted)]">(Vsh=1)</span>
					</span>
					<div class="flex items-center gap-0.5">
						{#each [-5, -1, 1, 5] as step}
							<button
								type="button"
								onclick={() => handleGrClayChange(endpoints.shale + step)}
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
						min={0}
						max={Math.max(240, endpoints.shale * 1.1)}
						step="0.5"
						value={endpoints.shale}
						oninput={(e) =>
							handleGrClayChange(parseFloat((e.currentTarget as HTMLInputElement).value))}
						class="h-1.5 min-w-0 flex-1 cursor-pointer accent-emerald-700"
					/>
					<input
						type="number"
						step="0.5"
						min="0"
						value={endpoints.shale}
						onchange={(e) =>
							handleGrClayChange(parseFloat((e.currentTarget as HTMLInputElement).value))}
						class="mono-num h-6 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-xs font-semibold"
					/>
					<span class="mono-num text-[10px] text-[var(--text-muted)]">gAPI</span>
				</div>
			</div>

			{#if lp.vshGrBaselineMode === 'top_bottom'}
				<div>
					<div class="mb-0.5 flex items-center justify-between text-[10.5px]">
						<span class="font-medium text-emerald-900">
							{sourceLabel} Shale Bottom <span class="text-[var(--text-muted)]">(Vsh=1)</span>
						</span>
						<div class="flex items-center gap-0.5">
							{#each [-5, -1, 1, 5] as step}
								<button
									type="button"
									onclick={() => handleGrClayBottomChange(bottomEndpoints.shale + step)}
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
							min={0}
							max={Math.max(240, bottomEndpoints.shale * 1.1)}
							step="0.5"
							value={bottomEndpoints.shale}
							oninput={(e) =>
								handleGrClayBottomChange(
									parseFloat((e.currentTarget as HTMLInputElement).value)
								)}
							class="h-1.5 min-w-0 flex-1 cursor-pointer accent-emerald-600"
						/>
						<input
							type="number"
							step="0.5"
							min="0"
							value={bottomEndpoints.shale}
							onchange={(e) =>
								handleGrClayBottomChange(
									parseFloat((e.currentTarget as HTMLInputElement).value)
								)}
							class="mono-num h-6 w-16 rounded-xs border border-emerald-200 bg-white px-1 text-right text-xs font-semibold"
						/>
						<span class="mono-num text-[10px] text-[var(--text-muted)]">gAPI</span>
					</div>
				</div>
			{/if}
		</div>
	{/if}

	<!-- Anchor Cutoffs & Guarded Composite Option -->
	{#if !compact}
		<div class="mt-1.5 grid grid-cols-2 gap-2 text-[10px]">
			<div class="flex items-center justify-between gap-1 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5">
				<span class="text-[var(--text-secondary)]">Sand Vsh<sub>DN</sub> ≤</span>
				<input
					type="number"
					step="0.05"
					min="0.05"
					max="0.45"
					bind:value={workbench.vshSandCutoff}
					class="mono-num h-5 w-14 rounded-2xs border border-[var(--border-hairline)] px-1 text-right text-[10.5px]"
				/>
			</div>
			<div class="flex items-center justify-between gap-1 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5">
				<span class="text-[var(--text-secondary)]">Shale Vsh<sub>DN</sub> ≥</span>
				<input
					type="number"
					step="0.05"
					min="0.40"
					max="0.90"
					bind:value={workbench.vshShaleCutoff}
					class="mono-num h-5 w-14 rounded-2xs border border-[var(--border-hairline)] px-1 text-right text-[10.5px]"
				/>
			</div>
		</div>
	{/if}

	<label
		class="mt-1.5 flex cursor-pointer items-center gap-1.5 text-[10px] text-[var(--text-secondary)]"
		title="Takes min(VSH_GR, VSH_DN) outside badhole, coal, and gas-crossover zones to avoid condemning arkosic/radioactive sands"
	>
		<input
			type="checkbox"
			checked={(lp.vshGrCompositeMode ?? 'none') === 'min_gr_dn'}
			onchange={(e) => {
				lp.vshGrCompositeMode = (e.currentTarget as HTMLInputElement).checked
					? 'min_gr_dn'
					: 'none';
				wellData.applyLiveVshGr();
			}}
			class="h-3 w-3 rounded-xs border-[var(--border-hairline)]"
		/>
		<span>Guarded composite <strong>min(VSH_GR, VSH_DN)</strong> (badhole &amp; gas masked)</span>
	</label>

	<!-- 1-Click Auto-Calibrate Bar -->
	<div
		class="mt-1.5 flex flex-wrap items-center justify-between gap-1.5 rounded-xs border border-blue-200/80 bg-blue-50/60 px-2 py-1"
	>
		<span class="text-[10px] font-medium text-blue-950">
			Match <strong>VSH_GR → VSH_DN</strong> ({workbench.vshCalibScope === 'shale_only'
				? 'Shale Only'
				: workbench.vshCalibScope === 'shale_sand'
					? 'Shale + Water Sand'
					: workbench.vshCalibScope === 'brushed'
						? 'Lasso'
						: 'All Good-Hole'})
		</span>
		<button
			type="button"
			onclick={() => {
				wellData.autoCalibrateVshGr();
				onapply?.();
			}}
			class="h-5 rounded-xs bg-blue-600 px-2 text-[10px] font-semibold text-white hover:bg-blue-700"
		>
			Auto-Calibrate {sourceLabel}
		</button>
	</div>

	<!-- Footer: Live Error Readout + Good-Hole P5/P95 & P10/P90 Seed & Apply -->
	<div
		class="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-1.5 text-[10px]"
	>
		<div
			class="mono-num flex flex-wrap items-center gap-2 text-[var(--text-secondary)]"
			title={buildVshStatsTooltip(wellData.vshComparison.active)}
		>
			<span>
				RMSE: <strong class={metricToneClass(gradeVshRmse(wellData.vshComparison.active.rmse))}>{fmtNum(wellData.vshComparison.active.rmse, 4)}</strong>
			</span>
			<span>
				Bias: <strong class={metricToneClass(gradeVshBias(wellData.vshComparison.active.bias))}>{wellData.vshComparison.active.bias !== null && wellData.vshComparison.active.bias >= 0 ? '+' : ''}{fmtNum(wellData.vshComparison.active.bias, 3)}</strong>
			</span>
			<span>
				CCC: <strong class={metricToneClass(gradeCcc(wellData.vshComparison.active.ccc))}>{fmtNum(wellData.vshComparison.active.ccc, 3)}</strong>
			</span>
		</div>

		<div class="flex items-center gap-1">
			<button
				type="button"
				onclick={() => seedPercentiles(0.05, 0.95)}
				title={`Seed ${sourceLabel} endpoints from good-hole, non-coal P5 and P95`}
				class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
			>
				P5/P95
			</button>
			<button
				type="button"
				onclick={() => seedPercentiles(0.1, 0.9)}
				title={`Seed ${sourceLabel} endpoints from good-hole, non-coal P10 and P90`}
				class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
			>
				P10/P90
			</button>
			{#if onapply}
				<button
					type="button"
					disabled={wellData.isCalculating}
					onclick={() => onapply?.()}
					class="h-5 rounded-xs bg-emerald-600 px-2 text-[10px] font-semibold text-white hover:bg-emerald-700 disabled:opacity-40"
				>
					{wellData.isCalculating ? 'Running...' : 'Update Litho'}
				</button>
			{/if}
		</div>
	</div>
</div>
