<script lang="ts">
	import { postJson } from '$lib/api/client';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import type { CrossplotId } from '$lib/utils/crossplots';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtNum } from '$lib/utils/formatters';
	import type { WellSectionQaqcLens } from '$lib/utils/multiWellSection';

	interface EnvCurveAudit {
		curve: string;
		raw_curve: string;
		corr_curve: string;
		samples: number;
		unchanged_pct: number;
		corrected_pct: number;
		unreliable_pct: number;
		mean_conf: number | null;
		mean_delta: number | null;
		mean_abs_delta: number | null;
		p95_abs_delta: number | null;
		mean_sigma: number | null;
		unit: string;
		dominant_reason: string;
		reason_counts: Record<string, number>;
	}

	interface WellAuditRow {
		well_name: string;
		total_samples: number;
		zones: string[];
		interval_count: number;
		stages: {
			env_corr: {
				present: boolean;
				curves: Record<string, EnvCurveAudit>;
				corrected_pct_max: number;
				unreliable_pct_max: number;
				washout_pct: number;
				drho_high_pct: number;
				invaded_pct: number;
				dominant_reason: string;
				origin_scope?: string | null;
				assumptions?: string[];
				vendor_detected?: Record<string, string[]>;
			};
			badhole: {
				present: boolean;
				flagged_count: number;
				flagged_pct: number;
				reason_counts: Record<string, number>;
				dominant_reason: string;
				origin_scope?: string | null;
			};
			bh_recon: {
				present: boolean;
				curves: Record<
					string,
					{
						curve: string;
						corr_curve: string;
						reconstructed_count: number;
						reconstructed_pct: number;
						mean_delta: number | null;
						p95_abs_delta: number | null;
						unit: string;
					}
				>;
				reconstructed_pct_max: number;
				origin_scope?: string | null;
				method?: string | null;
			};
			imputation: {
				present: boolean;
				curves: Record<
					string,
					{
						curve: string;
						imp_curve: string;
						filled_count: number;
						filled_pct: number;
						gap_count: number;
						unit: string;
					}
				>;
				filled_pct_max: number;
				total_gaps: number;
				origin_scope?: string | null;
				method?: string | null;
			};
			norm: {
				present: boolean;
				curves: Record<
					string,
					{
						curve: string;
						norm_curve: string;
						samples: number;
						mean_delta: number | null;
						median_delta: number | null;
						p95_abs_delta: number | null;
						unit: string;
					}
				>;
				origin_scope?: string | null;
			};
			edits: {
				present: boolean;
				curves: Record<
					string,
					{
						curve: string;
						edited_count: number;
						edited_pct: number;
						operation: string;
						origin?: string | null;
					}
				>;
				edited_curve_count: number;
			};
		};
	}

	interface FlaggedIntervalRow {
		well_name: string;
		zone: string;
		stage: 'env_corr' | 'badhole' | 'bh_recon' | 'imputation' | 'edits';
		curve: string;
		top_md: number | null;
		base_md: number | null;
		top_tvd: number | null;
		base_tvd: number | null;
		sample_count: number;
		severity: string;
		mean_delta: number | null;
		max_abs_delta: number | null;
		unit: string;
		mean_conf: number | null;
		reasons: string[];
		summary: string;
	}

	interface ConditioningAuditResponse {
		project_id: number;
		stage: string;
		curves: string[];
		field_summary: {
			well_count: number;
			wells_with_env_corr: number;
			wells_with_badhole: number;
			wells_with_bh_recon: number;
			wells_with_imputation: number;
			wells_with_norm: number;
			wells_with_edits: number;
			total_intervals: number;
		};
		wells: WellAuditRow[];
		intervals: FlaggedIntervalRow[];
	}

	type MatrixMode = 'stages' | 'env_curves';
	type EnvMetric = 'affected' | 'unreliable' | 'p95_delta' | 'mean_conf';
	type BottomTab = 'intervals' | 'summary';
	type StageFilter = 'all' | 'env_corr' | 'badhole' | 'bh_recon' | 'imputation' | 'edits';

	const ENV_CURVE_COLS: ReadonlyArray<{ key: string; label: string; unit: string }> = [
		{ key: 'GR', label: 'GR', unit: 'gAPI' },
		{ key: 'NPHI', label: 'NPHI', unit: 'v/v' },
		{ key: 'RHOB', label: 'RHOB', unit: 'g/cc' },
		{ key: 'PEF', label: 'PEF', unit: 'b/e' },
		{ key: 'RT', label: 'RT', unit: 'dec' },
		{ key: 'DT', label: 'DT', unit: 'us/ft' }
	];

	const STAGE_LABELS: Record<string, string> = {
		env_corr: 'Env Corr',
		badhole: 'Badhole',
		bh_recon: 'BH Recon',
		imputation: 'Imputation',
		norm: 'Norm',
		edits: 'Edits'
	};

	let matrixMode = $state<MatrixMode>('stages');
	let envMetric = $state<EnvMetric>('affected');
	let bottomTab = $state<BottomTab>('intervals');
	let stageFilter = $state<StageFilter>('all');
	let selectedCell = $state<{ well: string; stage: string; curve?: string } | null>(null);

	let auditData = $state<ConditioningAuditResponse | null>(null);
	let loading = $state(false);
	let error = $state<string | null>(null);
	let abortCtrl: AbortController | null = null;

	function activeWellSubset(): string[] | null {
		if (
			projectData.wells.length > 0 &&
			projectData.selectedWellNames.length > 0 &&
			projectData.selectedWellNames.length < projectData.wells.length
		) {
			return projectData.selectedWellNames;
		}
		return null;
	}

	async function loadAudit() {
		const pid = workbench.projectId;
		if (!pid) {
			auditData = null;
			return;
		}
		abortCtrl?.abort();
		const ctrl = new AbortController();
		abortCtrl = ctrl;
		loading = true;
		error = null;
		try {
			const res = await postJson<ConditioningAuditResponse>(
				`/api/v1/qaqc/projects/${encodeURIComponent(pid)}/conditioning-audit`,
				{
					well_names: activeWellSubset(),
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					stage: 'all',
					max_intervals_per_well: 80
				},
				{ signal: ctrl.signal }
			);
			if (ctrl.signal.aborted) return;
			auditData = res;
		} catch (e: unknown) {
			if ((e as { name?: string })?.name === 'AbortError' || ctrl.signal.aborted) return;
			error = e instanceof Error ? e.message : 'Failed to load conditioning audit';
		} finally {
			if (abortCtrl === ctrl) loading = false;
		}
	}

	$effect(() => {
		const pid = workbench.projectId;
		void projectData.wells.length;
		void projectData.selectedWellNames;
		void workbench.selectedZones;
		void workbench.depthFilter;
		void workbench.conditioningRevision;

		if (!pid) {
			auditData = null;
			return;
		}
		const timer = setTimeout(() => {
			void loadAudit();
		}, 180);
		return () => {
			clearTimeout(timer);
			abortCtrl?.abort();
		};
	});

	let filteredIntervals = $derived.by(() => {
		const all = auditData?.intervals ?? [];
		return all.filter((it) => {
			if (stageFilter !== 'all' && it.stage !== stageFilter) return false;
			if (selectedCell) {
				if (it.well_name !== selectedCell.well) return false;
				if (selectedCell.stage !== 'all' && selectedCell.stage !== 'norm' && it.stage !== selectedCell.stage) {
					return false;
				}
				if (selectedCell.curve) {
					const targetC = selectedCell.curve.toUpperCase();
					const itC = it.curve.toUpperCase();
					if (itC !== targetC && !(targetC === 'DT' && itC === 'DTC') && !(targetC === 'DTC' && itC === 'DT')) {
						return false;
					}
				}
			}
			return true;
		});
	});

	function stageToLens(stage: string): WellSectionQaqcLens {
		switch (stage) {
			case 'env_corr':
				return 'env_corr';
			case 'badhole':
				return 'badhole_causes';
			case 'bh_recon':
				return 'bh_recon';
			case 'imputation':
				return 'imputation';
			case 'norm':
				return 'norm';
			default:
				return 'net_stack';
		}
	}

	function stageToSwTemplate(stage: string): CrossplotId | 'auto' {
		switch (stage) {
			case 'env_corr':
				return 'env-corr-qc';
			case 'bh_recon':
				return 'rhob-recon-qc';
			case 'imputation':
				return 'imputation-qc';
			default:
				return 'auto';
		}
	}

	function ensureWellInSection(wellName: string) {
		if (!projectData.sectionDisplayWells.includes(wellName)) {
			projectData.setSectionDisplayWells([wellName, ...projectData.sectionDisplayWells], false);
		}
	}

	function focusMatrixCell(well: string, stage: string, curve?: string) {
		const isSame =
			selectedCell?.well === well &&
			selectedCell?.stage === stage &&
			selectedCell?.curve === curve;
		if (isSame) {
			selectedCell = null;
			return;
		}
		selectedCell = { well, stage, curve };
		if (stage !== 'norm') {
			stageFilter = stage as StageFilter;
		}
		ensureWellInSection(well);
		workbench.sectionPreset = 'qaqc';
		workbench.sectionQaqcLens = stageToLens(stage);
		if (curve) {
			const c = curve.toUpperCase();
			workbench.sectionQaqcCurve = c === 'DT' ? 'DTC' : c;
		}
	}

	function zoomToInterval(row: FlaggedIntervalRow) {
		ensureWellInSection(row.well_name);
		workbench.sectionPreset = 'qaqc';
		const lens = stageToLens(row.stage);
		workbench.sectionQaqcLens = lens;
		const c = row.curve.toUpperCase();
		if (c && c !== 'BADHOLE') {
			workbench.sectionQaqcCurve = c === 'DT' ? 'DTC' : c;
		}
		if (typeof window !== 'undefined') {
			window.dispatchEvent(
				new CustomEvent('quickpp:section-zoom-interval', {
					detail: {
						wellName: row.well_name,
						topMd: row.top_md,
						baseMd: row.base_md,
						topTvd: row.top_tvd,
						baseTvd: row.base_tvd,
						lens,
						curve: c === 'DT' ? 'DTC' : c
					}
				})
			);
		}
	}

	async function drillDownSingleWell(wellName: string, stage: string = 'env_corr', curve?: string) {
		if (!workbench.projectId) return;
		workbench.scope = 'single-well';
		workbench.singleWellStep = 'qaqc';
		workbench.wellId = wellName;
		if (curve && curve !== 'BADHOLE') {
			workbench.selectedQaqcCurve = curve.toUpperCase() === 'DT' ? 'DTC' : curve.toUpperCase();
		}
		const tpl = stageToSwTemplate(stage);
		workbench.crossplotTemplateOverride = tpl;
		if (tpl === 'imputation-qc') {
			workbench.imputationQcViewMode = 'depth';
			if (curve) workbench.imputationQcTargetCurve = curve.toUpperCase();
		}
		if (workbench.rightPaneTab === 'grid') {
			workbench.rightPaneTab = 'split';
		}
		await wellData.loadWellBundle(workbench.projectId, wellName);
	}

	function formatDepthSpan(row: FlaggedIntervalRow): string {
		const useTvd = workbench.sectionDatumMode !== 'md' && row.top_tvd !== null && row.base_tvd !== null;
		const top = useTvd ? row.top_tvd : row.top_md;
		const base = useTvd ? row.base_tvd : row.base_md;
		if (top === null || base === null) return '—';
		const tDisp = depthFromMeters(top, depthDisplay.unit).toFixed(1);
		const bDisp = depthFromMeters(base, depthDisplay.unit).toFixed(1);
		const suffix = useTvd ? 'TVDSS' : 'MD';
		return `${tDisp}–${bDisp} ${depthDisplay.unit} (${suffix})`;
	}

	function stageBadgeClass(stage: string): string {
		switch (stage) {
			case 'env_corr':
				return 'border-teal-300 bg-teal-50 text-teal-800';
			case 'badhole':
				return 'border-red-300 bg-red-50 text-red-800';
			case 'bh_recon':
				return 'border-amber-300 bg-amber-50 text-amber-800';
			case 'imputation':
				return 'border-sky-300 bg-sky-50 text-sky-800';
			default:
				return 'border-indigo-300 bg-indigo-50 text-indigo-800';
		}
	}

	function originBadge(scope: string | null | undefined): { label: string; cls: string } | null {
		if (!scope) return null;
		const s = scope.toLowerCase();
		if (s === 'single-well') {
			return { label: 'SW Custom', cls: 'border-purple-300 bg-purple-50 text-purple-800' };
		}
		if (s === 'multi-well') {
			return { label: 'MW Batch', cls: 'border-slate-300 bg-slate-100 text-slate-700' };
		}
		return null;
	}

	function envCellTone(cell: EnvCurveAudit | undefined): string {
		if (!cell) return 'bg-slate-50 text-slate-400';
		if (envMetric === 'unreliable') {
			if (cell.unreliable_pct > 10) return 'bg-red-100 text-red-900 font-semibold';
			if (cell.unreliable_pct > 0) return 'bg-amber-100 text-amber-900 font-semibold';
			return 'bg-emerald-50/70 text-emerald-800';
		}
		if (envMetric === 'mean_conf') {
			if (cell.mean_conf === null) return 'bg-slate-50 text-slate-400';
			if (cell.mean_conf < 0.6) return 'bg-red-100 text-red-900 font-semibold';
			if (cell.mean_conf < 0.85) return 'bg-amber-100 text-amber-900 font-semibold';
			return 'bg-emerald-50/70 text-emerald-800';
		}
		const affected = cell.corrected_pct + cell.unreliable_pct;
		if (cell.unreliable_pct > 5) return 'bg-red-100 text-red-900 font-semibold';
		if (affected > 20) return 'bg-amber-100 text-amber-900 font-semibold';
		if (affected > 0.5) return 'bg-sky-100 text-sky-900 font-medium';
		return 'bg-emerald-50/70 text-emerald-800';
	}

	function envCellValue(cell: EnvCurveAudit | undefined): string {
		if (!cell) return '—';
		if (envMetric === 'unreliable') return `${fmtNum(cell.unreliable_pct, 1)}%`;
		if (envMetric === 'mean_conf') return cell.mean_conf !== null ? fmtNum(cell.mean_conf, 2) : '—';
		if (envMetric === 'p95_delta') {
			return cell.p95_abs_delta !== null ? fmtNum(cell.p95_abs_delta, cell.curve === 'GR' || cell.curve === 'DT' ? 1 : 3) : '—';
		}
		return `${fmtNum(cell.corrected_pct + cell.unreliable_pct, 1)}%`;
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)] text-xs">
	<!-- Top Control Strip -->
	<div
		class="flex shrink-0 flex-wrap items-center justify-between gap-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 py-1.5"
	>
		<div class="flex flex-wrap items-center gap-1.5">
			<span class="font-semibold text-[var(--text-primary)]">Conditioning Audit</span>
			<div
				class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
			>
				<button
					type="button"
					aria-pressed={matrixMode === 'stages'}
					onclick={() => (matrixMode = 'stages')}
					class="rounded-2xs px-2 py-0.5 font-medium transition-colors {matrixMode === 'stages'
						? 'bg-blue-600 font-semibold text-white'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					All Stages (Wells × 6)
				</button>
				<button
					type="button"
					aria-pressed={matrixMode === 'env_curves'}
					onclick={() => (matrixMode = 'env_curves')}
					class="rounded-2xs px-2 py-0.5 font-medium transition-colors {matrixMode === 'env_curves'
						? 'bg-teal-600 font-semibold text-white'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Env Corr (Wells × Curves)
				</button>
			</div>

			{#if matrixMode === 'env_curves'}
				<label class="flex items-center gap-1 text-[10px] text-[var(--text-secondary)]">
					<span>Metric:</span>
					<select
						bind:value={envMetric}
						class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0 text-[10px] font-medium text-[var(--text-primary)]"
					>
						<option value="affected">% Corrected + Unrel</option>
						<option value="unreliable">% Unreliable</option>
						<option value="p95_delta">P95 |Δ|</option>
						<option value="mean_conf">Mean Conf</option>
					</select>
				</label>
			{/if}
		</div>

		<div class="flex items-center gap-1.5 text-[10px]">
			{#if auditData}
				{@const fs = auditData.field_summary}
				<span class="mono-num text-[var(--text-muted)]">
					{fs.well_count}w · Env:{fs.wells_with_env_corr} · BH:{fs.wells_with_badhole} · Rec:{fs.wells_with_bh_recon} · Imp:{fs.wells_with_imputation}
				</span>
			{/if}
			<button
				type="button"
				disabled={loading}
				onclick={() => void loadAudit()}
				aria-label="Refresh conditioning audit"
				class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
			>
				{loading ? 'Loading…' : '↻ Refresh'}
			</button>
		</div>
	</div>

	{#if error}
		<div role="alert" class="m-2 rounded-xs border border-red-200 bg-red-50 p-2 text-[11px] text-red-700">
			{error}
		</div>
	{:else if !auditData && loading}
		<div class="flex flex-1 items-center justify-center text-xs text-[var(--text-muted)]">
			Auditing conditioning layers across wells…
		</div>
	{:else if !auditData || auditData.wells.length === 0}
		<div class="flex flex-1 items-center justify-center p-4 text-center text-xs text-[var(--text-muted)]">
			No wells match the active project/zone filter.
		</div>
	{:else}
		<!-- Top Half: Interactive Field Triage Matrix -->
		<div class="min-h-0 flex-[1.05] overflow-auto border-b border-[var(--border-hairline)]">
			{#if matrixMode === 'stages'}
				<table class="w-full border-collapse text-left text-[10px]">
					<thead class="sticky top-0 z-10 bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
						<tr class="h-6 border-b border-[var(--border-hairline)]">
							<th class="px-2 font-semibold">Well</th>
							<th class="px-1.5 text-center font-semibold">Env Corr</th>
							<th class="px-1.5 text-center font-semibold">Badhole</th>
							<th class="px-1.5 text-center font-semibold">BH Recon</th>
							<th class="px-1.5 text-center font-semibold">Imputation</th>
							<th class="px-1.5 text-center font-semibold">Norm</th>
							<th class="px-1.5 text-center font-semibold">Edits</th>
							<th class="px-1.5 text-right font-semibold">SW</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[var(--border-hairline)]">
						{#each auditData.wells as w (w.well_name)}
							{@const st = w.stages}
							{@const envVendorKeys = Object.keys(st.env_corr.vendor_detected ?? {})}
							{@const envAssump = st.env_corr.assumptions ?? []}
							{@const envOrigin = originBadge(st.env_corr.origin_scope)}
							<tr class="h-7 hover:bg-[var(--bg-app)]/60">
								<td class="mono-num px-2 font-semibold text-[var(--text-primary)] whitespace-nowrap">
									<span>{w.well_name}</span>
									{#if envOrigin}
										<span
											class="ml-1 rounded-2xs border px-1 py-0 text-[8.5px] font-medium {envOrigin.cls}"
											title="Most recent environmental correction scope"
										>
											{envOrigin.label}
										</span>
									{/if}
								</td>

								<!-- Env Corr cell -->
								<td class="p-0.5 text-center">
									<button
										type="button"
										onclick={() => focusMatrixCell(w.well_name, 'env_corr')}
										title={st.env_corr.present
											? `Env Corr — Max affected: ${fmtNum(st.env_corr.corrected_pct_max, 1)}%, Unreliable: ${fmtNum(st.env_corr.unreliable_pct_max, 1)}%, Dominant cause: ${st.env_corr.dominant_reason}${envAssump.length ? ` • Assumptions: ${envAssump.join('; ')}` : ''}`
											: 'Environmental correction not yet applied on this well'}
										class="mono-num w-full cursor-pointer rounded-2xs px-1.5 py-0.5 text-[10px] transition-all {selectedCell?.well === w.well_name && selectedCell?.stage === 'env_corr'
											? 'ring-2 ring-blue-600'
											: ''} {!st.env_corr.present
											? 'bg-slate-50 text-slate-400'
											: st.env_corr.unreliable_pct_max > 5
												? 'bg-red-100 font-semibold text-red-900'
												: st.env_corr.corrected_pct_max > 0
													? 'bg-teal-100 font-semibold text-teal-900'
													: 'bg-emerald-50 text-emerald-800'}"
									>
										{#if !st.env_corr.present}
											—
										{:else}
											{fmtNum(st.env_corr.corrected_pct_max, 1)}%
											{#if st.env_corr.unreliable_pct_max > 0}
												<span class="text-[8.5px] text-red-700">({fmtNum(st.env_corr.unreliable_pct_max, 0)}!)</span>
											{/if}
											{#if envVendorKeys.length > 0 || envAssump.length > 0}
												<span class="ml-0.5 text-amber-700" aria-label="Has assumptions or warnings">⚠</span>
											{/if}
										{/if}
									</button>
								</td>

								<!-- Badhole cell -->
								<td class="p-0.5 text-center">
									<button
										type="button"
										onclick={() => focusMatrixCell(w.well_name, 'badhole')}
										title={st.badhole.present
											? `Badhole: ${st.badhole.flagged_count} pts (${fmtNum(st.badhole.flagged_pct, 1)}%) • Dominant: ${st.badhole.dominant_reason}`
											: 'No BADHOLE curve on this well'}
										class="mono-num w-full cursor-pointer rounded-2xs px-1.5 py-0.5 text-[10px] transition-all {selectedCell?.well === w.well_name && selectedCell?.stage === 'badhole'
											? 'ring-2 ring-blue-600'
											: ''} {!st.badhole.present
											? 'bg-slate-50 text-slate-400'
											: st.badhole.flagged_pct > 15
												? 'bg-red-100 font-semibold text-red-900'
												: st.badhole.flagged_pct > 0
													? 'bg-orange-100 font-medium text-orange-900'
													: 'bg-emerald-50 text-emerald-800'}"
									>
										{st.badhole.present ? `${fmtNum(st.badhole.flagged_pct, 1)}%` : '—'}
									</button>
								</td>

								<!-- BH Recon cell -->
								<td class="p-0.5 text-center">
									<button
										type="button"
										onclick={() => focusMatrixCell(w.well_name, 'bh_recon', 'RHOB')}
										title={st.bh_recon.present
											? `BH Recon curves: ${Object.keys(st.bh_recon.curves).join(', ')} (max ${fmtNum(st.bh_recon.reconstructed_pct_max, 1)}%)`
											: 'No badhole reconstruction curves on this well'}
										class="mono-num w-full cursor-pointer rounded-2xs px-1.5 py-0.5 text-[10px] transition-all {selectedCell?.well === w.well_name && selectedCell?.stage === 'bh_recon'
											? 'ring-2 ring-blue-600'
											: ''} {!st.bh_recon.present
											? 'bg-slate-50 text-slate-400'
											: st.bh_recon.reconstructed_pct_max > 0
												? 'bg-amber-100 font-semibold text-amber-900'
												: 'bg-emerald-50 text-emerald-800'}"
									>
										{st.bh_recon.present ? `${fmtNum(st.bh_recon.reconstructed_pct_max, 1)}%` : '—'}
									</button>
								</td>

								<!-- Imputation cell -->
								<td class="p-0.5 text-center">
									<button
										type="button"
										onclick={() =>
											focusMatrixCell(
												w.well_name,
												'imputation',
												Object.keys(st.imputation.curves)[0]
											)}
										title={st.imputation.present
											? `Imputed: ${Object.keys(st.imputation.curves).join(', ')} (${st.imputation.total_gaps} gaps, max ${fmtNum(st.imputation.filled_pct_max, 1)}%)`
											: 'No *_IMP curves on this well'}
										class="mono-num w-full cursor-pointer rounded-2xs px-1.5 py-0.5 text-[10px] transition-all {selectedCell?.well === w.well_name && selectedCell?.stage === 'imputation'
											? 'ring-2 ring-blue-600'
											: ''} {!st.imputation.present
											? 'bg-slate-50 text-slate-400'
											: st.imputation.filled_pct_max > 0
												? 'bg-sky-100 font-semibold text-sky-900'
												: 'bg-emerald-50 text-emerald-800'}"
									>
										{st.imputation.present ? `${fmtNum(st.imputation.filled_pct_max, 1)}%` : '—'}
									</button>
								</td>

								<!-- Normalization cell -->
								<td class="p-0.5 text-center">
									<button
										type="button"
										onclick={() =>
											focusMatrixCell(
												w.well_name,
												'norm',
												Object.keys(st.norm.curves)[0]
											)}
										title={st.norm.present
											? `Normalized curves: ${Object.keys(st.norm.curves).join(', ')}`
											: 'No *_NORM curves on this well'}
										class="mono-num w-full cursor-pointer rounded-2xs px-1.5 py-0.5 text-[10px] transition-all {selectedCell?.well === w.well_name && selectedCell?.stage === 'norm'
											? 'ring-2 ring-blue-600'
											: ''} {st.norm.present
											? 'bg-blue-100 font-medium text-blue-900'
											: 'bg-slate-50 text-slate-400'}"
									>
										{st.norm.present ? `${Object.keys(st.norm.curves).length} log` : '—'}
									</button>
								</td>

								<!-- Edits cell -->
								<td class="p-0.5 text-center">
									<button
										type="button"
										onclick={() =>
											focusMatrixCell(
												w.well_name,
												'edits',
												Object.keys(st.edits.curves)[0]
											)}
										title={st.edits.present
											? `Edited curves (*_ORI preserved): ${Object.keys(st.edits.curves).join(', ')}`
											: 'No raw-curve edits (*_ORI) on this well'}
										class="mono-num w-full cursor-pointer rounded-2xs px-1.5 py-0.5 text-[10px] transition-all {selectedCell?.well === w.well_name && selectedCell?.stage === 'edits'
											? 'ring-2 ring-blue-600'
											: ''} {st.edits.present
											? 'bg-indigo-100 font-medium text-indigo-900'
											: 'bg-slate-50 text-slate-400'}"
									>
										{st.edits.present ? `${st.edits.edited_curve_count} log` : '—'}
									</button>
								</td>

								<td class="px-1.5 text-right">
									<button
										type="button"
										onclick={() =>
											void drillDownSingleWell(
												w.well_name,
												st.env_corr.present
													? 'env_corr'
													: st.bh_recon.present
														? 'bh_recon'
														: st.imputation.present
															? 'imputation'
															: 'badhole'
											)}
										aria-label={`Inspect ${w.well_name} in Single-Well QAQC`}
										class="rounded-2xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
									>
										SW →
									</button>
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{:else}
				<!-- Env Corr Wells × Curves Matrix -->
				<table class="w-full border-collapse text-left text-[10px]">
					<thead class="sticky top-0 z-10 bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
						<tr class="h-6 border-b border-[var(--border-hairline)]">
							<th class="px-2 font-semibold">Well</th>
							{#each ENV_CURVE_COLS as col (col.key)}
								<th class="px-1 text-center font-semibold">
									<div>{col.label}</div>
									{#if envMetric === 'p95_delta'}
										<div class="text-[8.5px] font-normal text-[var(--text-muted)]">({col.unit})</div>
									{/if}
								</th>
							{/each}
							<th class="px-1.5 text-right font-semibold" title="Washout % / High |DRHO| % / Invaded %">
								W / D / I
							</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[var(--border-hairline)]">
						{#each auditData.wells as w (w.well_name)}
							{@const env = w.stages.env_corr}
							<tr class="h-8 hover:bg-[var(--bg-app)]/60">
								<td class="mono-num px-2 font-semibold text-[var(--text-primary)] whitespace-nowrap">
									{w.well_name}
								</td>
								{#each ENV_CURVE_COLS as col (col.key)}
									{@const cell = env.curves[col.key]}
									<td class="p-0.5 text-center">
										<button
											type="button"
											onclick={() => focusMatrixCell(w.well_name, 'env_corr', col.key)}
											title={cell
												? `${w.well_name} ${col.label}: Corrected ${cell.corrected_pct}%, Unreliable ${cell.unreliable_pct}%, P95 |Δ|=${cell.p95_abs_delta ?? '—'} ${cell.unit}, Mean Conf=${cell.mean_conf ?? '—'}, Cause: ${cell.dominant_reason}`
												: `${w.well_name}: No ${col.key}_ENV_CORR`}
											class="mono-num flex w-full cursor-pointer flex-col items-center rounded-2xs px-1 py-0.5 leading-tight transition-all {selectedCell?.well === w.well_name && selectedCell?.curve === col.key
												? 'ring-2 ring-teal-600'
												: ''} {envCellTone(cell)}"
										>
											<span>{envCellValue(cell)}</span>
											{#if cell && cell.dominant_reason !== 'Clean'}
												<span class="max-w-[60px] truncate font-sans text-[8px] opacity-85">
													{cell.dominant_reason}
												</span>
											{/if}
										</button>
									</td>
								{/each}
								<td class="mono-num px-1.5 text-right text-[9.5px] text-[var(--text-secondary)] whitespace-nowrap">
									{fmtNum(env.washout_pct, 0)}/{fmtNum(env.drho_high_pct, 0)}/{fmtNum(env.invaded_pct, 0)}%
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}
		</div>

		<!-- Bottom Half: Flagged Intervals & Per-Well Summary -->
		<div class="flex min-h-0 flex-[1.15] flex-col overflow-hidden">
			<div
				class="flex shrink-0 flex-wrap items-center justify-between gap-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[10px]"
			>
				<div class="flex items-center gap-1">
					<button
						type="button"
						aria-pressed={bottomTab === 'intervals'}
						onclick={() => (bottomTab = 'intervals')}
						class="rounded-2xs px-2 py-0.5 font-semibold {bottomTab === 'intervals'
							? 'bg-[var(--bg-surface)] text-[var(--accent-primary)] shadow-2xs'
							: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Flagged Intervals ({filteredIntervals.length})
					</button>
					<button
						type="button"
						aria-pressed={bottomTab === 'summary'}
						onclick={() => (bottomTab = 'summary')}
						class="rounded-2xs px-2 py-0.5 font-semibold {bottomTab === 'summary'
							? 'bg-[var(--bg-surface)] text-[var(--accent-primary)] shadow-2xs'
							: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Well Summary ({auditData.wells.length})
					</button>
				</div>

				{#if bottomTab === 'intervals'}
					<div class="flex flex-wrap items-center gap-1">
						{#each [
							['all', 'All'],
							['env_corr', 'Env'],
							['badhole', 'Badhole'],
							['bh_recon', 'Recon'],
							['imputation', 'Imp'],
							['edits', 'Edits']
						] as [fKey, fLbl]}
							<button
								type="button"
								onclick={() => (stageFilter = fKey as StageFilter)}
								class="rounded-2xs border px-1.5 py-0 text-[9.5px] font-medium {stageFilter === fKey
									? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-muted)]'}"
							>
								{fLbl}
							</button>
						{/each}
						{#if selectedCell}
							<button
								type="button"
								onclick={() => (selectedCell = null)}
								class="rounded-2xs border border-amber-300 bg-amber-50 px-1.5 py-0 text-[9.5px] font-semibold text-amber-900 hover:bg-amber-100"
								title="Clear matrix cell filter"
							>
								{selectedCell.well}{selectedCell.curve ? ` · ${selectedCell.curve}` : ''} ×
							</button>
						{/if}
					</div>
				{/if}
			</div>

			<div class="min-h-0 flex-1 overflow-auto">
				{#if bottomTab === 'intervals'}
					{#if filteredIntervals.length === 0}
						<div class="p-4 text-center text-[11px] text-[var(--text-muted)]">
							No flagged conditioning intervals for the active filter.
						</div>
					{:else}
						<table class="w-full border-collapse text-left text-[10px]">
							<thead class="sticky top-0 z-10 bg-[var(--bg-app)] text-[var(--text-secondary)]">
								<tr class="h-6 border-b border-[var(--border-hairline)]">
									<th class="px-1.5 font-semibold">Well</th>
									<th class="px-1.5 font-semibold">Zone</th>
									<th class="px-1.5 font-semibold">Interval ({depthDisplay.unit})</th>
									<th class="px-1.5 font-semibold">Stage</th>
									<th class="px-1.5 font-semibold">Curve</th>
									<th class="px-1.5 text-right font-semibold">Mean Δ</th>
									<th class="px-1.5 font-semibold">Why / Causes</th>
									<th class="px-1.5 text-right font-semibold">Drill</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each filteredIntervals as row, idx (`${row.well_name}-${row.stage}-${row.curve}-${row.top_md}-${idx}`)}
									<tr class="h-6 hover:bg-blue-50/50">
										<td class="mono-num px-1.5 font-semibold text-[var(--text-primary)] whitespace-nowrap">
											<button
												type="button"
												onclick={() => zoomToInterval(row)}
												class="cursor-pointer text-left hover:text-blue-700 hover:underline"
												title="Zoom Multi-Well Section to this interval"
											>
												{row.well_name}
											</button>
										</td>
										<td class="px-1.5 text-[var(--text-secondary)] whitespace-nowrap">{row.zone}</td>
										<td class="mono-num px-1.5 whitespace-nowrap">
											<button
												type="button"
												onclick={() => zoomToInterval(row)}
												class="cursor-pointer text-left text-blue-700 hover:underline"
												title="Click to pan & zoom Well Section to this interval"
											>
												{formatDepthSpan(row)}
											</button>
										</td>
										<td class="px-1.5 whitespace-nowrap">
											<span class="rounded-2xs border px-1 py-0 text-[9px] font-semibold {stageBadgeClass(row.stage)}">
												{STAGE_LABELS[row.stage] ?? row.stage}
											</span>
										</td>
										<td class="mono-num px-1.5 font-semibold whitespace-nowrap">{row.curve}</td>
										<td class="mono-num px-1.5 text-right whitespace-nowrap">
											{#if row.mean_delta !== null}
												{row.mean_delta >= 0 ? '+' : ''}{fmtNum(row.mean_delta, row.curve === 'GR' || row.curve === 'DT' ? 1 : 3)}
												{#if row.unit}
													<span class="text-[8.5px] text-[var(--text-muted)]">{row.unit}</span>
												{/if}
											{:else}
												—
											{/if}
										</td>
										<td class="max-w-[180px] truncate px-1.5 text-[var(--text-secondary)]" title={row.reasons.join(', ')}>
											{#if row.severity === 'unreliable'}
												<span class="mr-1 rounded-2xs bg-red-100 px-1 text-[8.5px] font-bold text-red-800">UNREL</span>
											{/if}
											{row.reasons.join(', ')}
										</td>
										<td class="px-1.5 text-right whitespace-nowrap">
											<button
												type="button"
												onclick={() => void drillDownSingleWell(row.well_name, row.stage, row.curve)}
												class="rounded-2xs border border-slate-300 bg-[var(--bg-surface)] px-1.5 py-0 text-[9px] font-semibold text-[var(--text-secondary)] hover:border-blue-400 hover:bg-blue-50 hover:text-blue-700"
												title={`Open ${row.well_name} in Single-Well ${STAGE_LABELS[row.stage] ?? ''} QC`}
											>
												SW →
											</button>
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					{/if}
				{:else}
					<table class="w-full border-collapse text-left text-[10px]">
						<thead class="sticky top-0 z-10 bg-[var(--bg-app)] text-[var(--text-secondary)]">
							<tr class="h-6 border-b border-[var(--border-hairline)]">
								<th class="px-1.5 font-semibold">Well</th>
								<th class="px-1.5 text-right font-semibold">Samples</th>
								<th class="px-1.5 text-right font-semibold">Washout %</th>
								<th class="px-1.5 text-right font-semibold">DRHO %</th>
								<th class="px-1.5 text-right font-semibold">Invaded %</th>
								<th class="px-1.5 text-right font-semibold">BH %</th>
								<th class="px-1.5 font-semibold">Dominant Env Cause</th>
								<th class="px-1.5 font-semibold">Assumptions / Notes</th>
								<th class="px-1.5 text-right font-semibold">SW</th>
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#each auditData.wells as w (w.well_name)}
								{@const env = w.stages.env_corr}
								{@const bh = w.stages.badhole}
								{@const notes = [
									...(env.assumptions ?? []),
									...(Object.keys(env.vendor_detected ?? {}).length > 0
										? [`Vendor-corrected: ${Object.keys(env.vendor_detected ?? {}).join(', ')}`]
										: [])
								]}
								<tr class="h-6 hover:bg-[var(--bg-app)]/60">
									<td class="mono-num px-1.5 font-semibold whitespace-nowrap">{w.well_name}</td>
									<td class="mono-num px-1.5 text-right">{w.total_samples.toLocaleString()}</td>
									<td class="mono-num px-1.5 text-right">{fmtNum(env.washout_pct, 1)}%</td>
									<td class="mono-num px-1.5 text-right">{fmtNum(env.drho_high_pct, 1)}%</td>
									<td class="mono-num px-1.5 text-right">{fmtNum(env.invaded_pct, 1)}%</td>
									<td class="mono-num px-1.5 text-right">{bh.present ? `${fmtNum(bh.flagged_pct, 1)}%` : '—'}</td>
									<td class="px-1.5 text-[var(--text-secondary)] whitespace-nowrap">{env.dominant_reason}</td>
									<td class="max-w-[190px] truncate px-1.5 text-[var(--text-muted)]" title={notes.join(' • ')}>
										{notes.length > 0 ? notes.join(' • ') : '—'}
									</td>
									<td class="px-1.5 text-right">
										<button
											type="button"
											onclick={() => void drillDownSingleWell(w.well_name, 'env_corr')}
											class="rounded-2xs border border-blue-200 bg-blue-50 px-1.5 py-0 text-[9px] font-semibold text-blue-700 hover:bg-blue-100"
										>
											SW →
										</button>
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
				{/if}
			</div>
		</div>
	{/if}
</div>
