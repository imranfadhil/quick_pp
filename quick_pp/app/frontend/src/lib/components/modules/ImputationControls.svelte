<script lang="ts">
	import { postJson } from '$lib/api/client';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import {
		workbench,
		type ImputationFitScope,
		type ImputationMethod,
		type ImputationRunSummary
	} from '$lib/state/workbench.svelte';
	import { depthFromMeters, depthToMeters } from '$lib/utils/depthUnits';

	interface MissingTargetStat {
		curve: string;
		tier: 'core' | 'conditional';
		total_missing: number;
		internal_missing: number;
		tail_missing: number;
		fillable_missing: number;
		missing_pct: number;
		gap_count: number;
		max_internal_gap_m: number;
		has_imp: boolean;
		existing_imp_count: number;
		wells_with_gaps: Array<{
			well_name: string;
			total_missing: number;
			internal_missing: number;
			tail_missing: number;
			fillable: number;
			all_missing: boolean;
		}>;
	}

	interface PredictorStat {
		curve: string;
		coverage_pct: number;
		has_norm: boolean;
	}

	interface MissingSummaryResponse {
		wells: string[];
		total_rows: number;
		has_zones: boolean;
		zones_present: string[];
		core_targets: string[];
		conditional_targets: string[];
		targets: MissingTargetStat[];
		predictors: PredictorStat[];
	}

	const ip = workbench.imputationParams;

	let selectedTargets = $state<string[]>([]);
	let selectedPredictors = $state<string[]>([]);
	let userEditedTargets = $state(false);
	let userEditedPredictors = $state(false);
	let summaryData = $state<MissingSummaryResponse | null>(null);
	let loadingSummary = $state(false);
	let busy = $state(false);
	let error = $state('');
	let statusNotice = $state('');
	let summaryGen = 0;

	let isMultiWell = $derived(workbench.scope === 'multi-well');
	let is1DMethod = $derived(ip.method === 'linear' || ip.method === 'pchip');

	// Display max gap and taper in active workspace depth unit (m or ft)
	let maxGapDisplay = $derived(
		ip.maxGapM != null ? Number(depthFromMeters(ip.maxGapM, depthDisplay.unit).toFixed(2)) : ''
	);
	let taperDisplayVal = $derived(
		depthDisplay.unit === 'm'
			? Number((ip.taperDepthFt * 0.3048).toFixed(2))
			: Number(ip.taperDepthFt.toFixed(1))
	);

	function updateMaxGapFromDisplay(raw: string) {
		const trimmed = raw.trim();
		if (!trimmed) {
			ip.maxGapM = null;
			return;
		}
		const n = Number(trimmed);
		if (Number.isFinite(n) && n > 0) {
			ip.maxGapM = Number(depthToMeters(n, depthDisplay.unit).toFixed(3));
		}
	}

	function updateTaperFromDisplay(raw: string) {
		const n = Number(raw);
		if (!Number.isFinite(n) || n <= 0) return;
		const ft = depthDisplay.unit === 'm' ? n / 0.3048 : n;
		ip.taperDepthFt = Math.max(0.5, Math.min(15.0, Number(ft.toFixed(2))));
	}

	function handleMethodChange(newMethod: ImputationMethod) {
		ip.method = newMethod;
		// Apply sensible petrophysical max-gap defaults when switching between 1D micro-gap and multivariate
		if (newMethod === 'linear' || newMethod === 'pchip') {
			if (ip.maxGapM === null || ip.maxGapM > 3.0) {
				ip.maxGapM = 1.0;
			}
			if (ip.gapScope === 'full_synthesis') {
				ip.gapScope = 'internal_only';
			}
		} else if (ip.maxGapM !== null && ip.maxGapM <= 1.5) {
			ip.maxGapM = 25.0;
		}
	}

	// Eligible targets filtered by core vs opt-in conditional (RT, PEF)
	let visibleTargets = $derived.by(() => {
		const all = summaryData?.targets ?? [];
		return all
			.filter((t) => t.tier === 'core' || ip.includeConditionalTargets)
			.sort((a, b) => {
				// Curves with missing samples first, then by missing count desc
				if (a.total_missing > 0 && b.total_missing === 0) return -1;
				if (a.total_missing === 0 && b.total_missing > 0) return 1;
				return b.total_missing - a.total_missing;
			});
	});

	let availablePredictors = $derived(summaryData?.predictors ?? []);

	let hasImpCurves = $derived(
		(workbench.scope === 'single-well' ? wellData.availableCurves : projectData.allCurves).some(
			(c) => c.toUpperCase().endsWith('_IMP') && !c.toUpperCase().endsWith('_IMP_FLAG')
		)
	);

	let hasOriBackups = $derived(
		workbench.scope === 'single-well'
			? wellData.oriBackedUpCurves.length > 0
			: (projectData.allCurves ?? []).some(
					(c) =>
						c.toUpperCase().endsWith('_ORI') &&
						c.toUpperCase() !== 'CPORE_ORI' &&
						c.toUpperCase() !== 'CPERM_ORI'
				)
	);

	let hasConditionalSelected = $derived(
		selectedTargets.includes('RT') || selectedTargets.includes('PEF')
	);

	let sectionBadge = $derived.by(() => {
		if (workbench.imputationPreviewActive) return 'Preview (Unsaved)';
		const totalMiss = (summaryData?.targets ?? [])
			.filter((t) => t.tier === 'core')
			.reduce((acc, t) => acc + t.fillable_missing, 0);
		if (hasImpCurves) {
			return workbench.lithoParams.useImputedLogs ? '*_IMP Active' : '*_IMP Saved';
		}
		if (totalMiss > 0) return `${totalMiss} gap pts`;
		return 'QA/QC';
	});

	// Reset user selection flags when well or scope changes
	$effect(() => {
		void workbench.projectId;
		void workbench.wellId;
		void workbench.scope;
		userEditedTargets = false;
		userEditedPredictors = false;
		statusNotice = '';
		error = '';
	});

	// Fetch live missing-data gap inventory for eligible raw petrophysical curves
	$effect(() => {
		const project = workbench.projectId;
		const scope = workbench.scope;
		const wellId = workbench.wellId;
		const mwWells = [...projectData.selectedWellNames];
		const zones = [...workbench.selectedZones];
		const minD = workbench.depthFilter?.min ?? null;
		const maxD = workbench.depthFilter?.max ?? null;
		const gapScope = ip.gapScope;
		const maxGapM = ip.maxGapM;
		void workbench.missingMatrixRevision;
		void wellData.wellLoadGeneration;

		if (!project || (scope === 'single-well' && !wellId)) {
			summaryData = null;
			return;
		}
		const current = ++summaryGen;
		loadingSummary = true;
		postJson<MissingSummaryResponse>(
			`/quick_pp/workspace/projects/${encodeURIComponent(project)}/qaqc/missing_summary`,
			{
				well_names:
					scope === 'single-well' ? [wellId] : mwWells.length ? mwWells : null,
				zones: zones.length ? zones : null,
				min_depth: minD,
				max_depth: maxD,
				gap_scope: gapScope,
				max_gap_m: maxGapM
			}
		)
			.then((res) => {
				if (current !== summaryGen) return;
				summaryData = res;
				// Auto-seed targets with curves that actually have fillable gaps
				const eligibleSet = new Set(
					res.targets
						.filter((t) => t.tier === 'core' || ip.includeConditionalTargets)
						.map((t) => t.curve)
				);
				if (!userEditedTargets) {
					selectedTargets = res.targets
						.filter((t) => t.tier === 'core' && t.fillable_missing > 0)
						.map((t) => t.curve);
				} else {
					selectedTargets = selectedTargets.filter((c) => eligibleSet.has(c));
				}
				const predNames = res.predictors.map((p) => p.curve);
				if (!userEditedPredictors) {
					selectedPredictors = predNames.filter((p) =>
						['GR', 'CGR', 'RHOB', 'NPHI', 'DTC', 'DTS', 'PEF', 'RT'].includes(p)
					);
				} else {
					selectedPredictors = selectedPredictors.filter((p) => predNames.includes(p));
				}
			})
			.catch(() => {
				if (current === summaryGen) summaryData = null;
			})
			.finally(() => {
				if (current === summaryGen) loadingSummary = false;
			});
	});

	function toggleTarget(curve: string) {
		userEditedTargets = true;
		selectedTargets = selectedTargets.includes(curve)
			? selectedTargets.filter((c) => c !== curve)
			: [...selectedTargets, curve];
	}

	function togglePredictor(curve: string) {
		userEditedPredictors = true;
		selectedPredictors = selectedPredictors.includes(curve)
			? selectedPredictors.filter((c) => c !== curve)
			: [...selectedPredictors, curve];
	}

	function openImputationQcView(viewMode: 'depth' | 'parity' | 'distributions' | 'matrix' = 'depth') {
		workbench.imputationQcViewMode = viewMode;
		if (selectedTargets.length > 0 && !selectedTargets.includes(workbench.imputationQcTargetCurve)) {
			workbench.imputationQcTargetCurve = selectedTargets[0];
		}
		workbench.imputationQcActiveGapIdx = 0;
		if (workbench.scope === 'single-well') {
			workbench.crossplotTemplateOverride = 'imputation-qc';
			if (workbench.rightPaneTab === 'grid') {
				workbench.rightPaneTab = 'split';
			}
		} else {
			workbench.crossplotTemplateOverride = 'mw-missing-matrix';
			if (workbench.rightPaneTab === 'grid') {
				workbench.rightPaneTab = 'split';
			}
			if (typeof window !== 'undefined') {
				window.dispatchEvent(new CustomEvent('quickpp:open-right-crossplot'));
			}
		}
	}

	async function inspectWellInSingleWellQc(wellName: string, targetCurve?: string) {
		if (!workbench.projectId) return;
		workbench.scope = 'single-well';
		workbench.singleWellStep = 'qaqc';
		workbench.wellId = wellName;
		if (targetCurve) workbench.imputationQcTargetCurve = targetCurve;
		workbench.imputationQcViewMode = 'depth';
		workbench.crossplotTemplateOverride = 'imputation-qc';
		if (workbench.rightPaneTab === 'grid') {
			workbench.rightPaneTab = 'split';
		}
		await wellData.loadWellBundle(workbench.projectId, wellName);
	}

	async function runImputation(persist: boolean) {
		if (
			!workbench.projectId ||
			!selectedTargets.length ||
			(workbench.scope === 'single-well' && !workbench.wellId)
		) {
			return;
		}
		busy = true;
		error = '';
		statusNotice = '';
		try {
			const effectiveFitScope: ImputationFitScope =
				workbench.scope === 'single-well' && ip.fitScope === 'per_well'
					? 'whole_well'
					: ip.fitScope;
			const response = await postJson<{
				saved: boolean;
				summaries: ImputationRunSummary[];
				preview_well?: string;
				data?: Record<string, (number | string | null)[]>;
				stats?: Record<string, any>;
			}>(`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/qaqc/impute`, {
				well_names:
					workbench.scope === 'single-well'
						? [workbench.wellId]
						: projectData.selectedWellNames.length
							? projectData.selectedWellNames
							: null,
				zones: workbench.selectedZones.length ? workbench.selectedZones : null,
				min_depth: workbench.depthFilter?.min ?? null,
				max_depth: workbench.depthFilter?.max ?? null,
				target_curves: selectedTargets,
				predictor_curves: is1DMethod ? [] : selectedPredictors,
				method: ip.method,
				neighbors: ip.neighbors,
				replace_original: false,
				save: persist,
				overwrite_existing: true,
				return_preview_data: workbench.scope === 'single-well',
				gap_scope: ip.gapScope,
				max_gap_m: ip.maxGapM,
				fit_scope: effectiveFitScope,
				exclude_badhole_coal: ip.excludeBadholeCoal,
				exclude_rt_in_hc: ip.excludeRtInHc,
				log_transform_resistivity: ip.logTransformResistivity,
				include_depth_trend: ip.includeDepthTrend,
				tie_boundaries: ip.tieBoundaries,
				taper_depth_ft: ip.taperDepthFt
			});

			workbench.imputationSummaries = response.summaries ?? [];
			if (selectedTargets.length > 0) {
				workbench.imputationQcTargetCurve = selectedTargets[0];
			}

			if (workbench.scope === 'single-well' && response.data) {
				const modifiedIdx = wellData.mergeComputedCurves(response.data, response.stats);
				const persistableCols = Object.keys(response.data).filter(
					(c) => c !== 'DEPTH' && c !== 'DEPT' && !c.endsWith('_IMP_SYN')
				);
				wellData.markModuleComputed('qaqc-imputation', persistableCols, modifiedIdx);
				if (!persist) {
					workbench.imputationPreviewActive = true;
					statusNotice =
						'Preview ready — inspect Depth QC, Blind Holdout & Distributions before saving.';
				} else {
					workbench.imputationPreviewActive = false;
					// Persist module parameter lineage & clear pending state cleanly
					await wellData.saveModuleComputed('qaqc-imputation', 'Imputed Logs Saved ✓');
					workbench.lithoParams.useImputedLogs = true;
					statusNotice = 'Saved *_IMP + *_IMP_FLAG (raw curves preserved).';
				}
				openImputationQcView('depth');
			} else if (persist) {
				workbench.imputationPreviewActive = false;
				workbench.lithoParams.useImputedLogs = true;
				statusNotice = `Saved *_IMP + *_IMP_FLAG across ${new Set(response.summaries.map((s) => s.well_name)).size} well(s).`;
			} else {
				workbench.imputationPreviewActive = true;
				statusNotice = `Preview computed across ${new Set(response.summaries.map((s) => s.well_name)).size} well(s). Inspect triage table below before saving.`;
			}

			if (workbench.scope === 'multi-well') {
				workbench.sectionQaqcLens = 'imputation';
				workbench.mwQaqcCompareMode = 'imp';
			}
			projectData.notifyConditioningChanged({
				refreshSummary: persist,
				reloadActiveWell: false
			});
			if (persist) {
				await projectData.refreshSummary(workbench.projectId);
				if (workbench.wellId) {
					await wellData.loadWellBundle(workbench.projectId, workbench.wellId);
				}
			}
		} catch (e) {
			error = e instanceof Error ? e.message : 'Imputation failed';
		} finally {
			busy = false;
		}
	}

	async function discardPreview() {
		if (!workbench.projectId) return;
		workbench.imputationPreviewActive = false;
		workbench.imputationSummaries = [];
		statusNotice = '';
		if (workbench.scope === 'single-well' && workbench.wellId) {
			await wellData.loadWellBundle(workbench.projectId, workbench.wellId);
		}
	}

	async function resetImputedCurves() {
		if (!workbench.projectId) return;
		busy = true;
		error = '';
		statusNotice = '';
		try {
			const targetImp =
				selectedTargets.length > 0
					? selectedTargets.flatMap((c) => [`${c}_IMP`, `${c}_IMP_FLAG`, `${c}_IMP_SYN`])
					: undefined;
			if (workbench.scope === 'single-well' && workbench.wellId) {
				const toClear =
					targetImp ??
					wellData.availableCurves.filter(
						(c) =>
							c.toUpperCase().endsWith('_IMP') ||
							c.toUpperCase().endsWith('_IMP_FLAG') ||
							c.toUpperCase().endsWith('_IMP_SYN')
					);
				await wellData.clearCalculatedCurves({
					scope: 'full',
					curves: toClear,
					persist: true
				});
			} else {
				await projectData.resetProjectQaqc({
					action: 'clear_curves',
					wellNames: projectData.selectedWellNames.length
						? projectData.selectedWellNames
						: null,
					curves: targetImp,
					suffixes: targetImp ? undefined : ['_IMP', '_IMP_FLAG', '_IMP_SYN'],
					save: true
				});
			}
			workbench.imputationPreviewActive = false;
			workbench.imputationSummaries = [];
			workbench.lithoParams.useImputedLogs = false;
			projectData.notifyConditioningChanged({ refreshSummary: true, reloadActiveWell: false });
			statusNotice = 'Cleared *_IMP curves.';
		} catch (e) {
			error = e instanceof Error ? e.message : 'Failed to clear imputed curves';
		} finally {
			busy = false;
		}
	}

	async function revertReplacedCurves() {
		if (!workbench.projectId) return;
		busy = true;
		error = '';
		try {
			if (workbench.scope === 'single-well' && workbench.wellId) {
				await wellData.restoreMultipleCurvesFromOri(undefined, true, true);
			} else {
				await projectData.resetProjectQaqc({
					action: 'restore_ori',
					wellNames: projectData.selectedWellNames.length
						? projectData.selectedWellNames
						: null,
					dropOri: true,
					save: true
				});
			}
			workbench.missingMatrixRevision++;
		} catch (e) {
			error = e instanceof Error ? e.message : 'Failed to restore original curves';
		} finally {
			busy = false;
		}
	}

	let canRun = $derived(
		!busy &&
			Boolean(workbench.projectId) &&
			(workbench.scope !== 'single-well' || Boolean(workbench.wellId)) &&
			selectedTargets.length > 0 &&
			(is1DMethod || selectedPredictors.length > 0)
	);
</script>

<ParameterSection title="Missing Data Imputation" badge={sectionBadge}>
	<div
		class="mb-1.5 rounded-xs bg-[var(--bg-subtle)] px-2 py-1 text-[10px] leading-snug text-[var(--text-secondary)]"
	>
		Non-destructive raw-log gap infill into <span class="mono-num font-semibold">*_IMP</span> +
		<span class="mono-num font-semibold">*_IMP_FLAG</span> (raw logs preserved for full data
		lineage). QC logs (<span class="mono-num">CALI</span>, <span class="mono-num">DRHO</span>),
		spectral GR, flags &amp; derived curves are excluded.
	</div>

	<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1">
		{#if workbench.scope === 'single-well'}
			<button
				type="button"
				class="text-[10.5px] font-semibold text-sky-700 hover:underline"
				onclick={() => openImputationQcView('depth')}
			>
				Open Depth QC View →
			</button>
			<button
				type="button"
				class="text-[10.5px] font-medium text-[var(--text-secondary)] underline hover:text-[var(--text-primary)]"
				onclick={() => openImputationQcView('matrix')}
			>
				Missing Matrix
			</button>
		{:else}
			<button
				type="button"
				class="text-[10.5px] font-semibold text-sky-700 underline"
				onclick={() => openImputationQcView('matrix')}
			>
				View Missing Data Matrix
			</button>
			<span class="text-[9.5px] text-[var(--text-muted)]">
				{summaryData?.wells.length ?? 0} well(s) in scope
			</span>
		{/if}
	</div>

	<!-- 1. Target Raw Curves (with live gap counts) -->
	<div class="mt-1 flex items-center justify-between">
		<span class="text-[10px] font-semibold text-[var(--text-primary)]">
			Target Raw Curves (to impute)
		</span>
		<label class="flex cursor-pointer items-center gap-1 text-[9.5px] text-[var(--text-secondary)]">
			<input
				type="checkbox"
				bind:checked={ip.includeConditionalTargets}
				class="h-3 w-3 rounded-xs"
			/>
			<span>+ RT / PEF</span>
		</label>
	</div>

	{#if loadingSummary && !summaryData}
		<p class="py-1 text-[10px] text-[var(--text-muted)]">Scanning raw curves for gaps…</p>
	{:else if visibleTargets.length === 0}
		<p class="py-1 text-[10px] text-[var(--text-muted)]">
			No eligible raw curves (GR, RHOB, NPHI, DTC, DTS) found in active scope.
		</p>
	{:else}
		<div class="my-1 flex flex-wrap gap-1">
			{#each visibleTargets as t}
				{@const isSel = selectedTargets.includes(t.curve)}
				{@const hasGaps = t.total_missing > 0}
				<button
					type="button"
					aria-pressed={isSel}
					disabled={!hasGaps && !isSel}
					title={hasGaps
						? `${t.curve}: ${t.internal_missing} internal gap pts, ${t.tail_missing} unlogged tail pts (${t.fillable_missing} fillable under current scope/max-gap)`
						: `${t.curve}: 0 missing samples in active interval`}
					onclick={() => toggleTarget(t.curve)}
					class="mono-num flex items-center gap-1 rounded-xs border px-1.5 py-0.5 text-[10px] transition-colors disabled:cursor-not-allowed disabled:opacity-45 {isSel
						? 'border-sky-600 bg-sky-600 font-semibold text-white'
						: hasGaps
							? 'border-amber-300 bg-amber-50/70 text-amber-950 hover:bg-amber-100'
							: 'border-slate-200 bg-slate-50 text-slate-400'}"
				>
					<span>{t.curve}</span>
					{#if hasGaps}
						<span class="text-[9px] opacity-90">
							{t.fillable_missing}/{t.total_missing}
						</span>
					{:else}
						<span class="text-[9px]">0</span>
					{/if}
					{#if t.has_imp}
						<span class="text-[8.5px] opacity-85" title="Has saved *_IMP">★</span>
					{/if}
				</button>
			{/each}
		</div>
	{/if}

	{#if hasConditionalSelected}
		<div
			class="my-1 rounded-xs border border-amber-200 bg-amber-50/80 px-2 py-1 text-[9.5px] leading-snug text-amber-900"
		>
			{#if selectedTargets.includes('RT')}
				<div>
					<strong>RT caution:</strong> Porosity/lithology predictors assume uniform fluid saturation
					and cannot predict OWC/GWC contacts — limit to short internal gaps and inspect Depth QC.
				</div>
			{/if}
			{#if selectedTargets.includes('PEF')}
				<div>
					<strong>PEF caution:</strong> Only reliable in non-barite mud with consistent mineralogy.
				</div>
			{/if}
		</div>
	{/if}

	<!-- 2. Method -->
	<label class="mt-1.5 block text-[10px] font-semibold" for="imputation-method">Method</label>
	<select
		id="imputation-method"
		value={ip.method}
		onchange={(e) => handleMethodChange((e.currentTarget as HTMLSelectElement).value as ImputationMethod)}
		class="w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-xs"
	>
		<optgroup label="Multivariate Rock-Physics (Recommended)">
			<option value="extra_trees">ExtraTrees Nonlinear Multivariate</option>
			<option value="iterative">Iterative Linear Multivariate (Ridge)</option>
			<option value="knn">K-Nearest Neighbors (KNN)</option>
		</optgroup>
		<optgroup label="1D Depth Interpolation (Micro-gaps ≤ 1 m)">
			<option value="pchip">PCHIP Cubic Spline (shape-preserving)</option>
			<option value="linear">Linear Depth Interpolation</option>
		</optgroup>
	</select>

	{#if ip.method === 'knn'}
		<div class="mt-1 grid grid-cols-[1fr_80px] items-center gap-2">
			<label class="text-[10px] font-medium" for="imputation-neighbors">Neighbors (K)</label>
			<input
				id="imputation-neighbors"
				type="number"
				min="1"
				max="100"
				step="1"
				bind:value={ip.neighbors}
				class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-xs"
			/>
		</div>
	{/if}

	<!-- 3. Predictors (Multivariate only) -->
	{#if !is1DMethod}
		<div class="mt-1.5 flex items-center justify-between">
			<span class="text-[10px] font-semibold text-[var(--text-primary)]">
				Predictor Curves (Features)
			</span>
			<span class="text-[9px] text-[var(--text-muted)]">Excluded from *_IMP output</span>
		</div>
		<div class="my-1 flex flex-wrap gap-1">
			{#each availablePredictors as p}
				{@const isSel = selectedPredictors.includes(p.curve)}
				<button
					type="button"
					aria-pressed={isSel}
					title={`${p.curve}: ${p.coverage_pct}% coverage in active scope${p.has_norm ? ' (has *_NORM)' : ''}`}
					onclick={() => togglePredictor(p.curve)}
					class="mono-num rounded-xs border px-1.5 py-0.5 text-[10px] transition-colors {isSel
						? 'border-emerald-600 bg-emerald-50 font-semibold text-emerald-900'
						: 'border-slate-200 bg-white text-[var(--text-secondary)] hover:bg-slate-50'}"
				>
					{p.curve} <span class="text-[9px] opacity-75">{p.coverage_pct}%</span>
				</button>
			{/each}
		</div>
	{/if}

	<!-- 4. Gap Scope, Max Gap Length & Fit Stratification -->
	<div
		class="my-1.5 space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-[10px]"
	>
		<div class="font-semibold text-[var(--text-secondary)]">Gap Scope &amp; Stratification</div>

		<div class="grid grid-cols-[92px_1fr] items-center gap-1.5">
			<label for="imp-gap-scope" class="text-[10px] font-medium">Gap Scope</label>
			<select
				id="imp-gap-scope"
				bind:value={ip.gapScope}
				class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5 text-[10.5px]"
			>
				<option value="internal_only">Internal gaps only (safe default)</option>
				<option value="include_tails">Include unlogged top/bottom tails</option>
				{#if isMultiWell && !is1DMethod}
					<option value="full_synthesis">Full-well synthesis (offset transfer)</option>
				{/if}
			</select>
		</div>

		<div class="grid grid-cols-[92px_1fr] items-center gap-1.5">
			<label for="imp-max-gap" class="text-[10px] font-medium">
				Max Gap ({depthDisplay.unit})
			</label>
			<input
				id="imp-max-gap"
				type="number"
				min="0.1"
				step="0.5"
				placeholder="Unlimited"
				value={maxGapDisplay}
				onchange={(e) => updateMaxGapFromDisplay((e.currentTarget as HTMLInputElement).value)}
				class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10.5px]"
			/>
		</div>

		{#if !is1DMethod}
			<div class="grid grid-cols-[92px_1fr] items-center gap-1.5">
				<label for="imp-fit-scope" class="text-[10px] font-medium">Fit Scope</label>
				<select
					id="imp-fit-scope"
					bind:value={ip.fitScope}
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5 text-[10.5px]"
				>
					<option value="by_zone">
						By Formation Zone {isMultiWell ? '(Pooled)' : '(ZONES)'}
					</option>
					<option value={isMultiWell ? 'pooled' : 'whole_well'}>
						Whole Interval Top-to-Bottom {isMultiWell ? '(Pooled)' : ''}
					</option>
					{#if isMultiWell}
						<option value="per_well">Per-Well Independent (Batch)</option>
					{/if}
				</select>
			</div>
		{/if}
	</div>

	<!-- 5. Petrophysical Conditioning (Multivariate) -->
	{#if !is1DMethod}
		<div
			class="my-1.5 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-[10px]"
		>
			<div class="font-semibold text-[var(--text-secondary)]">Petrophysical Conditioning</div>
			<label class="flex cursor-pointer items-center gap-1.5 text-[10px] text-[var(--text-primary)]">
				<input
					type="checkbox"
					bind:checked={ip.excludeBadholeCoal}
					class="h-3 w-3 rounded-xs"
				/>
				<span>Exclude BADHOLE, COAL &amp; prior *_IMP from fit</span>
			</label>
			<div class="flex items-center justify-between gap-1.5">
				<label class="flex cursor-pointer items-center gap-1.5 text-[10px] text-[var(--text-primary)]">
					<input type="checkbox" bind:checked={ip.tieBoundaries} class="h-3 w-3 rounded-xs" />
					<span>Shoulder tie-in taper</span>
				</label>
				{#if ip.tieBoundaries}
					<div class="flex items-center gap-1">
						<input
							type="number"
							min="0.2"
							max={depthDisplay.unit === 'm' ? 4.5 : 15}
							step="0.2"
							value={taperDisplayVal}
							onchange={(e) => updateTaperFromDisplay((e.currentTarget as HTMLInputElement).value)}
							class="mono-num w-12 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0 text-[10px]"
						/>
						<span class="text-[9.5px] text-[var(--text-muted)]">{depthDisplay.unit}</span>
					</div>
				{/if}
			</div>
			<label class="flex cursor-pointer items-center gap-1.5 text-[10px] text-[var(--text-primary)]">
				<input
					type="checkbox"
					bind:checked={ip.logTransformResistivity}
					class="h-3 w-3 rounded-xs"
				/>
				<span>Log10 scale resistivity (RT)</span>
			</label>
			<label class="flex cursor-pointer items-center gap-1.5 text-[10px] text-[var(--text-primary)]">
				<input
					type="checkbox"
					bind:checked={ip.includeDepthTrend}
					class="h-3 w-3 rounded-xs"
				/>
				<span>Include compaction depth trend (TVDSS/MD)</span>
			</label>
			<div class="grid grid-cols-[92px_1fr] items-center gap-1.5 pt-0.5">
				<span class="text-[10px] font-medium">RT in HC Guard</span>
				<select
					bind:value={ip.excludeRtInHc}
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5 text-[10px]"
				>
					<option value="auto">Auto (drop RT if HC &gt;15%)</option>
					<option value="true">Always exclude RT</option>
					<option value="false">Always keep RT</option>
				</select>
			</div>
		</div>
	{/if}

	<!-- 6. Action Buttons: Preview & QC -> Save *_IMP -->
	<div class="mt-2 flex flex-wrap gap-1.5">
		<button
			type="button"
			onclick={() => runImputation(false)}
			disabled={!canRun}
			class="flex-1 rounded-sm border border-sky-600 bg-sky-50 px-2 py-1 text-[11px] font-semibold text-sky-900 hover:bg-sky-100 disabled:opacity-50"
		>
			{busy ? 'Running…' : 'Preview & QC'}
		</button>
		<button
			type="button"
			onclick={() => runImputation(true)}
			disabled={!canRun}
			class="flex-1 rounded-sm bg-blue-600 px-2 py-1 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{busy ? 'Saving…' : 'Save *_IMP'}
		</button>
	</div>

	<div class="mt-1 flex flex-wrap gap-1.5">
		{#if workbench.imputationPreviewActive}
			<button
				type="button"
				disabled={busy}
				onclick={discardPreview}
				class="rounded-xs border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-medium text-amber-900 hover:bg-amber-100 disabled:opacity-50"
			>
				Discard Preview
			</button>
		{/if}
		{#if hasImpCurves}
			<button
				type="button"
				disabled={busy}
				onclick={resetImputedCurves}
				title="Delete saved *_IMP and *_IMP_FLAG curves"
				class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
			>
				↺ Reset *_IMP
			</button>
		{/if}
		{#if hasOriBackups}
			<button
				type="button"
				disabled={busy}
				onclick={revertReplacedCurves}
				title="Restore legacy replaced curves from *_ORI backups"
				class="rounded-xs border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-50"
			>
				↺ Revert Legacy *_ORI
			</button>
		{/if}
	</div>

	{#if error}
		<p role="alert" class="mt-1 text-[10px] font-medium text-red-700">{error}</p>
	{/if}
	{#if statusNotice}
		<p role="status" class="mt-1 text-[10px] text-sky-900">{statusNotice}</p>
	{/if}

	<!-- 7. Per-Well / Per-Curve QC Summary & Multi-Well Triage -->
	{#if workbench.imputationSummaries.length > 0}
		<div
			class="mt-1.5 max-h-48 space-y-1 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5 text-[10px]"
			role="status"
		>
			{#each workbench.imputationSummaries as row}
				{@const edgeSt = row.edge_qc_status ?? 'ok'}
				{@const r2 = row.cv_metrics?.r2}
				{@const rmse = row.cv_metrics?.rmse}
				<div class="rounded-xs border border-slate-100 bg-slate-50/70 px-1.5 py-1">
					<div class="flex items-center justify-between gap-1">
						<span class="mono-num font-semibold text-[var(--text-primary)]">
							{#if isMultiWell}
								<button
									type="button"
									class="text-sky-700 underline hover:text-sky-900"
									title="Open this well in Single-Well Depth QC"
									onclick={() => inspectWellInSingleWellQc(row.well_name, row.curve)}
								>
									{row.well_name}
								</button>
								·
							{/if}
							{row.target_curve}
						</span>
						<span class="mono-num text-[9.5px] text-[var(--text-secondary)]">
							<strong>{row.filled}</strong> filled · {row.remaining} rem
						</span>
					</div>
					<div class="mono-num mt-0.5 flex flex-wrap items-center gap-x-2 text-[9.5px]">
						{#if r2 != null}
							<span
								class={r2 >= 0.75
									? 'text-emerald-700'
									: r2 >= 0.5
										? 'text-amber-700'
										: 'text-red-700'}
							>
								R² {r2.toFixed(2)}
							</span>
						{/if}
						{#if rmse != null}
							<span class="text-slate-600">RMSE {rmse.toFixed(4)}</span>
						{/if}
						{#if row.max_edge_step != null}
							<span
								class={edgeSt === 'fail'
									? 'font-semibold text-red-700'
									: edgeSt === 'warn'
										? 'font-semibold text-amber-700'
										: 'text-emerald-700'}
							>
								edge Δ {row.max_edge_step.toFixed(3)}
							</span>
						{/if}
						{#if (row.skipped_tail ?? 0) > 0}
							<span class="text-slate-500">{row.skipped_tail} tail skipped</span>
						{/if}
						{#if (row.skipped_max_gap ?? 0) > 0}
							<span class="text-amber-700">{row.skipped_max_gap} &gt;max gap</span>
						{/if}
					</div>
					{#if row.warnings?.length}
						{#each row.warnings as w}
							<div class="mt-0.5 text-[9px] text-amber-800">⚠ {w}</div>
						{/each}
					{/if}
				</div>
			{/each}
		</div>
	{/if}

	<!-- 8. Downstream Lineage Handoff Toggle (synced with InputConditioningBar) -->
	{#if hasImpCurves}
		<div
			class="mt-1.5 flex items-center justify-between rounded-xs border border-cyan-200 bg-cyan-50/70 px-2 py-1 text-[9.5px] text-cyan-950"
		>
			<span>*_IMP + *_IMP_FLAG ready (also in Upstream Bar).</span>
			<label class="flex cursor-pointer items-center gap-1 font-semibold">
				<input
					type="checkbox"
					bind:checked={workbench.lithoParams.useImputedLogs}
					class="h-3 w-3 rounded-xs"
				/>
				<span>Use *_IMP</span>
			</label>
		</div>
	{/if}
</ParameterSection>
