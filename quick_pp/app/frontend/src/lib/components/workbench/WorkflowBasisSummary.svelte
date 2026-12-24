<script lang="ts">
	import { getJson } from '$lib/api/client';
	import type { components } from '$lib/api/openapi.generated';
	import CalculationProvenanceDrawer from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { appStatus } from '$lib/state/status.svelte';
	import { workbench, type SingleWellStep } from '$lib/state/workbench.svelte';
	import { toFiniteOrNull } from '$lib/utils/numericGuards';
	import {
		detectDraftParamDiffs,
		formatProvenanceValue,
		type CalculationProvenanceEnvelope
	} from '$lib/utils/provenanceHelpers';
	import {
		diffRuns,
		unwrapParamEntry,
		type RunLike,
		type StageDiffResult
	} from '$lib/utils/workflowBasisDiff';

	type WorkflowBasisResponse = components['schemas']['WorkflowBasisResponse'];
	type WorkflowBasisStage = components['schemas']['WorkflowBasisStage'];

	let {
		compact = false
	}: {
		compact?: boolean;
	} = $props();

	let loading = $state(false);
	let error = $state<string | null>(null);
	let basis = $state<WorkflowBasisResponse | null>(null);
	let expandedStage = $state<string | null>(null);
	let statusFilter = $state<'all' | 'executed' | 'issues' | 'not_run'>('all');
	let showManualOverrides = $state(false);
	let copyNotice = $state<string | null>(null);
	let requestSeq = 0;

	// Run-to-run / well-to-well diff state
	let diffMode = $state<'none' | 'run' | 'well'>('none');
	let compareWellName = $state<string>('');
	let compareBasis = $state<WorkflowBasisResponse | null>(null);
	let compareLoading = $state(false);
	let compareError = $state<string | null>(null);
	let changedOnly = $state(false);
	let compareRequestSeq = 0;

	let compareWellOptions = $derived.by(() => {
		const active = workbench.wellId ?? '';
		return projectData.wells.map((w) => w.name).filter((n) => n && n !== active);
	});

	let compareStagesByKey = $derived.by(() => {
		const map = new Map<string, WorkflowBasisStage>();
		for (const s of compareBasis?.stages ?? []) {
			map.set(s.stage_key, s);
		}
		return map;
	});

	function getStageDiff(stage: WorkflowBasisStage): StageDiffResult | null {
		if (diffMode === 'none') return null;
		if (diffMode === 'run') {
			return diffRuns(
				(stage.latest_run as RunLike | null | undefined) ?? null,
				(stage.previous_run as RunLike | null | undefined) ?? null,
				{
					primaryTiers: stage.input_tiers ?? []
				}
			);
		}
		if (!compareWellName || !compareBasis) return null;
		const other = compareStagesByKey.get(stage.stage_key);
		return diffRuns(
			(stage.latest_run as RunLike | null | undefined) ?? null,
			(other?.latest_run as RunLike | null | undefined) ?? null,
			{
				primaryOrigin: stage.param_origin ?? null,
				secondaryOrigin: other?.param_origin ?? null,
				primaryTiers: stage.input_tiers ?? [],
				secondaryTiers: other?.input_tiers ?? []
			}
		);
	}

	let diffSummaryCounts = $derived.by(() => {
		if (diffMode === 'none' || !basis) return { changed: 0, same: 0 };
		let changed = 0;
		let same = 0;
		for (const s of basis.stages) {
			const d = getStageDiff(s);
			if (!d) continue;
			if (d.hasDiff) changed++;
			else if (d.diffStatus === 'same') same++;
		}
		return { changed, same };
	});

	function diffBadgeLabel(status: StageDiffResult['diffStatus']): string {
		if (status === 'changed') return '≠ Changed';
		if (status === 'same') return '= Same';
		if (status === 'added') return diffMode === 'run' ? '★ First Run' : '+ Only Active';
		if (status === 'removed') return diffMode === 'run' ? '− Cleared' : '− Only Compare';
		return '—';
	}

	const ORIGIN_BADGE_CLASS: Record<string, string> = {
		user: 'border-blue-200 bg-blue-50 text-blue-800',
		zone: 'border-indigo-200 bg-indigo-50 text-indigo-800',
		electrical_zone: 'border-indigo-200 bg-indigo-50 text-indigo-800',
		fluid_system: 'border-cyan-200 bg-cyan-50 text-cyan-800',
		calibrated: 'border-emerald-200 bg-emerald-50 text-emerald-800',
		project: 'border-slate-200 bg-slate-100 text-slate-700',
		default: 'border-slate-200 bg-slate-50 text-slate-600',
		mcp_agent: 'border-purple-200 bg-purple-50 text-purple-800'
	};

	const TIER_BADGE_CLASS: Record<string, string> = {
		raw: 'border-slate-200 bg-slate-50 text-slate-700',
		env_corrected: 'border-sky-200 bg-sky-50 text-sky-800',
		reconstructed: 'border-amber-200 bg-amber-50 text-amber-800',
		hc_corrected: 'border-violet-200 bg-violet-50 text-violet-800',
		enhanced: 'border-fuchsia-200 bg-fuchsia-50 text-fuchsia-800',
		normalized: 'border-teal-200 bg-teal-50 text-teal-800',
		imputed: 'border-orange-200 bg-orange-50 text-orange-800',
		computed: 'border-blue-200 bg-blue-50 text-blue-800',
		core: 'border-emerald-200 bg-emerald-50 text-emerald-800'
	};

	const SKIP_PARAM_KEYS = new Set([
		'method',
		'zone_params',
		'zone_overrides',
		'electrical_zones',
		'by_zone',
		'per_zone',
		'fluid_systems',
		'curve_mapping',
		'well_name',
		'project_id',
		'persist'
	]);

	function getDraftParamsForStage(stageKey: string): Record<string, any> | null {
		if (stageKey === 'litho-poro' || stageKey === 'lithology' || stageKey === 'porosity') {
			return workbench.lithoParams as unknown as Record<string, any>;
		}
		if (stageKey === 'saturation') {
			return workbench.saturationParams as unknown as Record<string, any>;
		}
		if (stageKey === 'permeability') {
			return workbench.permParams as unknown as Record<string, any>;
		}
		if (stageKey === 'ressum') {
			return workbench.resSumParams as unknown as Record<string, any>;
		}
		return null;
	}

	function getDraftDiffCount(stage: WorkflowBasisStage): number {
		const latest = stage.latest_run as Record<string, any> | null | undefined;
		if (!latest) return 0;
		const draft = getDraftParamsForStage(stage.stage_key);
		if (!draft) return 0;
		const executedParams = (latest.params_used ?? latest.params_resolved) as
			| Record<string, any>
			| undefined;
		if (!executedParams || typeof executedParams !== 'object') return 0;
		const diffs = detectDraftParamDiffs(executedParams, draft);
		return Object.keys(diffs).length;
	}

	function getStageModel(stage: WorkflowBasisStage): string {
		const latest = stage.latest_run as Record<string, any> | null | undefined;
		if (!latest) return '—';
		const method = latest.method;
		if (typeof method === 'string' && method.trim()) return method.trim();
		const params = (latest.params_resolved ?? latest.params_used) as
			| Record<string, any>
			| undefined;
		if (params?.method) return String(params.method);
		if (params?.model) return String(params.model);
		return '—';
	}

	const STAGE_PARAM_PRIORITY: Record<string, string[]> = {
		lithology: [
			'vsh_method',
			'vsh_gr_method',
			'gamma_source',
			'gr_clean',
			'gr_clay',
			'silt_line_angle',
			'badhole_treatment',
			'use_hc_corrected'
		],
		porosity: [
			'rho_ma_source',
			'rho_fl_default',
			'fluid_density_mode',
			'phit_source',
			'sonic_fluid_dt',
			'badhole_treatment',
			'use_hc_corrected',
			'kerogen_stripped'
		],
		hc_correction: [
			'correction_method',
			'hc_flag_mode',
			'mean_corr_angle_deg',
			'corr_angle',
			'use_fluid_systems',
			'rho_hc',
			'fluid_type'
		],
		saturation: ['a', 'm_p50', 'm', 'n', 'rw_p50', 'rw', 'water_salinity_ppm', 'fluid_typing_method'],
		permeability: [
			'porosity_curve',
			'choo_prefactor_source',
			'choo_rg_um_p50',
			'choo_b_effective',
			'matrix_porosity_only',
			'use_thomas_stieber'
		]
	};

	function getStageParamSummary(stage: WorkflowBasisStage): string {
		const latest = stage.latest_run as Record<string, any> | null | undefined;
		if (!latest) return '—';
		const params = (latest.params_resolved ?? latest.params_used) as
			| Record<string, any>
			| undefined;
		const units = (latest.units ?? {}) as Record<string, string>;
		if (!params || typeof params !== 'object') return '—';

		const priority = STAGE_PARAM_PRIORITY[stage.stage_key] ?? [];
		const orderedKeys = [
			...priority.filter((k) => k in params),
			...Object.keys(params).filter((k) => !priority.includes(k))
		];

		const parts: string[] = [];
		for (const k of orderedKeys) {
			if (SKIP_PARAM_KEYS.has(k)) continue;
			const { value: rawVal } = unwrapParamEntry(params[k]);
			if (rawVal === null || rawVal === undefined) continue;
			if (
				typeof rawVal === 'object' &&
				!('zones' in rawVal) &&
				!('systems' in rawVal)
			) {
				continue;
			}
			const unit = units[k] ? ` ${units[k]}` : '';
			const formatted = formatProvenanceValue(rawVal);
			if (formatted === '—' || formatted === 'null') continue;
			parts.push(`${k}=${formatted}${unit}`);
			if (parts.length >= 6) break;
		}
		return parts.length > 0 ? parts.join(' · ') : '—';
	}

	function getStageInputs(stage: WorkflowBasisStage): Array<{ curve: string; tier: string }> {
		const latest = stage.latest_run as Record<string, any> | null | undefined;
		if (!latest || !Array.isArray(latest.inputs_used)) return [];
		const out: Array<{ curve: string; tier: string }> = [];
		const seen = new Set<string>();
		for (const item of latest.inputs_used) {
			if (!item || typeof item !== 'object') continue;
			const curve = String(item.mnemonic ?? item.curve ?? '').trim();
			if (!curve || seen.has(curve.toUpperCase())) continue;
			seen.add(curve.toUpperCase());
			out.push({ curve, tier: String(item.tier ?? 'raw') });
		}
		return out;
	}

	function asEnvelope(stage: WorkflowBasisStage): CalculationProvenanceEnvelope | null {
		if (!stage.latest_run) return null;
		return stage.latest_run as unknown as CalculationProvenanceEnvelope;
	}

	function formatOptionalElev(val: unknown, uom: string | null | undefined): string {
		const n = toFiniteOrNull(val);
		if (n === null) return '—';
		return `${n.toFixed(2)}${uom ? ` ${uom}` : ''}`;
	}

	function formatTimestamp(ts: string | null | undefined): string {
		if (!ts) return '—';
		const d = new Date(ts);
		if (Number.isNaN(d.getTime())) return ts;
		return d.toISOString().replace('T', ' ').slice(0, 16) + 'Z';
	}

	function jumpToStep(stepId: string) {
		workbench.singleWellStep = stepId as SingleWellStep;
	}

	let draftDiffStageCount = $derived.by(() => {
		if (!basis) return 0;
		return basis.stages.filter((s) => getDraftDiffCount(s) > 0).length;
	});

	let filteredStages = $derived.by(() => {
		if (!basis) return [];
		let rows = basis.stages;
		if (statusFilter === 'executed') rows = rows.filter((s) => s.status === 'executed');
		else if (statusFilter === 'not_run') rows = rows.filter((s) => s.status === 'not_run');
		else if (statusFilter === 'issues') {
			rows = rows.filter((s) => s.status === 'stale' || getDraftDiffCount(s) > 0);
		}
		if (diffMode !== 'none' && changedOnly) {
			rows = rows.filter((s) => {
				const d = getStageDiff(s);
				return d ? d.hasDiff : false;
			});
		}
		return rows;
	});

	async function loadCompareBasis() {
		const projectId = workbench.projectId;
		if (diffMode !== 'well' || !projectId || !compareWellName) {
			compareBasis = null;
			compareError = null;
			return;
		}
		const seq = ++compareRequestSeq;
		compareLoading = true;
		compareError = null;
		try {
			const url = `/api/v1/projects/${encodeURIComponent(projectId)}/wells/${encodeURIComponent(compareWellName)}/workflow-basis`;
			const data = await getJson<WorkflowBasisResponse>(url);
			if (seq !== compareRequestSeq) return;
			compareBasis = data;
		} catch (e: any) {
			if (seq !== compareRequestSeq) return;
			compareError = e?.detail || e?.message || 'Failed to load comparison well basis.';
			compareBasis = null;
		} finally {
			if (seq === compareRequestSeq) compareLoading = false;
		}
	}

	function setDiffMode(mode: 'none' | 'run' | 'well') {
		diffMode = mode;
		if (mode === 'none') {
			changedOnly = false;
			compareError = null;
			return;
		}
		if (mode === 'well') {
			if (!compareWellName || compareWellName === workbench.wellId) {
				compareWellName = compareWellOptions[0] ?? '';
			}
			void loadCompareBasis();
		}
	}

	async function loadBasis() {
		const projectId = workbench.projectId;
		const wellName = workbench.wellId;
		if (!projectId || !wellName || workbench.scope !== 'single-well') {
			basis = null;
			error = null;
			return;
		}
		const seq = ++requestSeq;
		loading = true;
		error = null;
		try {
			const url = `/api/v1/projects/${encodeURIComponent(projectId)}/wells/${encodeURIComponent(wellName)}/workflow-basis`;
			const data = await getJson<WorkflowBasisResponse>(url);
			if (seq !== requestSeq) return;
			basis = data;
		} catch (e: any) {
			if (seq !== requestSeq) return;
			error = e?.detail || e?.message || 'Failed to load workflow basis summary.';
			basis = null;
		} finally {
			if (seq === requestSeq) loading = false;
		}
	}

	$effect(() => {
		// Re-fetch when active project, well, or scope changes
		const _pid = workbench.projectId;
		const _wid = workbench.wellId;
		const _scope = workbench.scope;
		if (_scope === 'single-well' && _pid && _wid) {
			void loadBasis();
			if (diffMode === 'well') {
				if (compareWellName === _wid) {
					compareWellName = compareWellOptions[0] ?? '';
				}
				void loadCompareBasis();
			}
		} else {
			basis = null;
			error = null;
			compareBasis = null;
		}
	});

	function buildMarkdownSummary(): string {
		if (!basis) return '';
		const uom = basis.datum.depth_uom ?? '';
		const diffHeader =
			diffMode === 'run'
				? ' | Run Diff (Prev → Latest)'
				: diffMode === 'well' && compareWellName
					? ` | Well Diff (${compareWellName} → ${basis.well_name})`
					: '';
		const diffSep = diffHeader ? ' | ---' : '';
		const lines: string[] = [
			`# Basis of Evaluation — ${basis.well_name}`,
			`- **Project ID:** ${basis.project_id} · **UWI:** ${basis.uwi || '—'} · **Generated:** ${formatTimestamp(basis.generated_at_utc)}`,
			`- **Datum:** KB=${formatOptionalElev(basis.datum.kb_elev, uom)}, DF=${formatOptionalElev(basis.datum.df_elev, uom)}, GL=${formatOptionalElev(basis.datum.gl_elev, uom)}, WD=${formatOptionalElev(basis.datum.water_depth, uom)}, Survey=${basis.datum.has_survey ? `${basis.datum.survey_point_count} pts` : 'None'}`,
			`- **Core Basis:** Samples=${basis.core_basis.total_samples}, Perm Bases=${(basis.core_basis.perm_bases_detected ?? []).length ? (basis.core_basis.perm_bases_detected ?? []).join(', ') : '—'}${basis.core_basis.mixed_perm_basis_warning ? ' (WARNING: Mixed Basis)' : ''}`,
			`- **Status:** ${basis.summary_counts.executed_stages} executed, ${basis.summary_counts.stale_stages} stale, ${draftDiffStageCount} draft diff, ${basis.summary_counts.not_run_stages} not run, ${basis.summary_counts.manual_override_count} manual overrides`,
			...(diffMode !== 'none'
				? [
						`- **Comparison:** ${diffMode === 'run' ? 'Latest vs Previous Run' : `${basis.well_name} vs ${compareWellName || '—'}`} (${diffSummaryCounts.changed} changed, ${diffSummaryCounts.same} same)`
					]
				: []),
			'',
			`| Step | Stage | Status | Model / Method | Key Parameters | Input Tiers | Origin${diffHeader} |`,
			`| --- | --- | --- | --- | --- | --- | ---${diffSep} |`
		];
		for (const s of basis.stages) {
			const diffCount = getDraftDiffCount(s);
			const statusLabel =
				s.status === 'stale'
					? 'STALE'
					: diffCount > 0
						? `DRAFT DIFF (${diffCount})`
						: s.status === 'executed'
							? 'Executed'
							: 'Not Run';
			const origin = s.param_origin
				? `${s.param_origin}${s.param_set_version ? ` v${s.param_set_version}` : ''}`
				: '—';
			const tiers = (s.input_tiers ?? []).length ? (s.input_tiers ?? []).join(', ') : '—';
			let diffCol = '';
			if (diffHeader) {
				const d = getStageDiff(s);
				if (!d || d.diffStatus === 'both_not_run') {
					diffCol = ' | —';
				} else if (d.diffStatus === 'same') {
					diffCol = ' | Same';
				} else if (d.diffStatus === 'added' || d.diffStatus === 'removed') {
					diffCol = ` | ${diffBadgeLabel(d.diffStatus)}`;
				} else {
					const parts: string[] = [];
					if (d.modelChanged) parts.push(`model: ${d.secondaryModel}→${d.primaryModel}`);
					for (const pd of d.paramDiffs.slice(0, 4)) {
						parts.push(`${pd.key}: ${pd.before}→${pd.after}${pd.unit ? ` ${pd.unit}` : ''}`);
					}
					if (d.inputTiersChanged) {
						parts.push(`tiers: ${d.secondaryTiers.join('/') || '—'}→${d.primaryTiers.join('/') || '—'}`);
					}
					diffCol = ` | ${parts.join('; ') || 'Changed'}`;
				}
			}
			lines.push(
				`| ${s.step_num} | ${s.label} | ${statusLabel} | \`${getStageModel(s)}\` | ${getStageParamSummary(s)} | ${tiers} | ${origin}${diffCol} |`
			);
		}
		if (basis.manual_overrides.length > 0) {
			lines.push('', '## Manual Depth-Interval Overrides');
			for (const ov of basis.manual_overrides) {
				const range =
					ov.top_depth != null && ov.bottom_depth != null
						? `${ov.top_depth}–${ov.bottom_depth}${uom ? ` ${uom}` : ''}`
						: '—';
				lines.push(
					`- \`${(ov.curve_names ?? []).join(', ') || '—'}\` (${range}) · ${ov.reason || 'No reason recorded'} · ${ov.triggered_by || '—'} · ${formatTimestamp(ov.ts_utc)}`
				);
			}
		}
		return lines.join('\n');
	}

	async function copyMarkdown() {
		const md = buildMarkdownSummary();
		if (!md) return;
		try {
			await navigator.clipboard.writeText(md);
			copyNotice = 'Copied Markdown';
			appStatus.success('Basis of Evaluation copied as Markdown');
			setTimeout(() => (copyNotice = null), 2000);
		} catch {
			appStatus.error('Clipboard permission denied');
		}
	}

	function downloadFile(content: string, filename: string, mime: string) {
		const blob = new Blob([content], { type: mime });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		a.download = filename;
		document.body.appendChild(a);
		a.click();
		a.remove();
		URL.revokeObjectURL(url);
	}

	function exportJson() {
		if (!basis) return;
		downloadFile(
			JSON.stringify(basis, null, 2),
			`${basis.well_name}_workflow_basis.json`,
			'application/json'
		);
	}

	function csvEscape(val: string): string {
		if (val.includes(',') || val.includes('"') || val.includes('\n')) {
			return `"${val.replace(/"/g, '""')}"`;
		}
		return val;
	}

	function exportCsv() {
		if (!basis) return;
		const header = [
			'step_num',
			'stage_key',
			'stage_label',
			'status',
			'draft_diffs',
			'model_method',
			'key_parameters',
			'input_tiers',
			'origin',
			'param_set_version',
			'zone_overrides',
			'stale_curves'
		];
		const rows = basis.stages.map((s) =>
			[
				String(s.step_num),
				s.stage_key,
				s.label,
				s.status,
				String(getDraftDiffCount(s)),
				getStageModel(s),
				getStageParamSummary(s),
				(s.input_tiers ?? []).join(';'),
				s.param_origin ?? '',
				s.param_set_version != null ? String(s.param_set_version) : '',
				(s.zone_override_keys ?? []).join(';'),
				(s.stale_curves ?? []).join(';')
			]
				.map(csvEscape)
				.join(',')
		);
		downloadFile(
			[header.join(','), ...rows].join('\n'),
			`${basis.well_name}_workflow_basis.csv`,
			'text/csv;charset=utf-8'
		);
	}
</script>

<div class="flex h-full flex-col bg-[var(--bg-surface)] text-[11px] text-[var(--text-primary)]">
	<!-- Header Toolbar -->
	<div
		class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5"
	>
		<div class="flex items-center gap-2">
			<span class="font-semibold tracking-tight text-[var(--text-primary)]">
				Basis of Evaluation
			</span>
			{#if basis}
				<span
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)]"
				>
					{basis.well_name}
				</span>
			{/if}
			{#if loading}
				<span class="text-[10px] text-[var(--text-muted)]">Loading…</span>
			{/if}
		</div>

		<div class="flex flex-wrap items-center gap-1">
			{#if !compact}
				<div
					class="mr-1 inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
					role="group"
					aria-label="Toggle comparison diff mode"
				>
					{#each [
						{ id: 'none', label: 'No Diff' },
						{ id: 'run', label: 'Run Diff' },
						{ id: 'well', label: 'Well Diff' }
					] as opt (opt.id)}
						<button
							type="button"
							onclick={() => setDiffMode(opt.id as 'none' | 'run' | 'well')}
							class="rounded-2xs px-1.5 py-0.5 font-medium transition-colors {diffMode ===
							opt.id
								? 'bg-indigo-600 text-white'
								: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
						>
							{opt.label}
						</button>
					{/each}
				</div>

				{#if diffMode === 'well'}
					<label for="workflow-basis-compare-well" class="sr-only">
						Comparison well
					</label>
					<select
						id="workflow-basis-compare-well"
						bind:value={compareWellName}
						onchange={() => void loadCompareBasis()}
						disabled={compareWellOptions.length === 0}
						class="h-6 max-w-[140px] rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] text-[var(--text-primary)] disabled:opacity-45"
					>
						{#if compareWellOptions.length === 0}
							<option value="">No other wells</option>
						{:else}
							{#each compareWellOptions as wName (wName)}
								<option value={wName}>{wName}</option>
							{/each}
						{/if}
					</select>
				{/if}

				{#if diffMode !== 'none'}
					<button
						type="button"
						onclick={() => (changedOnly = !changedOnly)}
						aria-pressed={changedOnly}
						class="h-6 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {changedOnly
							? 'border-indigo-300 bg-indigo-50 text-indigo-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'}"
					>
						Changed ({diffSummaryCounts.changed})
					</button>
				{/if}

				<div
					class="mr-1 inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
					role="group"
					aria-label="Filter workflow stages by status"
				>
					{#each [
						{ id: 'all', label: 'All' },
						{ id: 'executed', label: 'Executed' },
						{ id: 'issues', label: 'Stale / Diff' },
						{ id: 'not_run', label: 'Not Run' }
					] as opt (opt.id)}
						<button
							type="button"
							onclick={() =>
								(statusFilter = opt.id as 'all' | 'executed' | 'issues' | 'not_run')}
							class="rounded-2xs px-1.5 py-0.5 font-medium transition-colors {statusFilter ===
							opt.id
								? 'bg-[var(--accent-primary)] text-white'
								: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
						>
							{opt.label}
						</button>
					{/each}
				</div>
			{/if}

			<button
				type="button"
				onclick={copyMarkdown}
				disabled={!basis}
				class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-40"
				aria-label="Copy Basis of Evaluation as Markdown"
			>
				{copyNotice ?? 'Copy MD'}
			</button>
			<button
				type="button"
				onclick={exportCsv}
				disabled={!basis}
				class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-40"
				aria-label="Download Basis of Evaluation as CSV"
			>
				CSV
			</button>
			<button
				type="button"
				onclick={exportJson}
				disabled={!basis}
				class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-40"
				aria-label="Download Basis of Evaluation as JSON"
			>
				JSON
			</button>
			<button
				type="button"
				onclick={() => {
					void loadBasis();
					if (diffMode === 'well') void loadCompareBasis();
				}}
				disabled={loading || compareLoading}
				class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-40"
				aria-label="Refresh Basis of Evaluation"
			>
				↻ Refresh
			</button>
		</div>
	</div>

	{#if workbench.scope !== 'single-well'}
		<div class="flex flex-1 items-center justify-center p-4 text-[var(--text-muted)]">
			Switch to a single well to inspect its executed workflow basis and provenance.
		</div>
	{:else if error}
		<div class="m-3 rounded-xs border border-red-200 bg-red-50 p-2.5 text-red-800" role="alert">
			<div class="font-semibold">Unable to load workflow basis</div>
			<div class="mt-0.5 text-[10.5px]">{error}</div>
		</div>
	{:else if !basis && loading}
		<div class="flex flex-1 items-center justify-center p-4 text-[var(--text-muted)]">
			Fetching latest executed runs, lineage staleness, and datum metadata…
		</div>
	{:else if !basis}
		<div class="flex flex-1 items-center justify-center p-4 text-[var(--text-muted)]">
			Select a well to view its Basis of Evaluation.
		</div>
	{:else}
		<div class="min-h-0 flex-1 overflow-auto p-2">
			<!-- KPI & Datum/Core Strip -->
			<div class="mb-2 flex flex-wrap items-center gap-1.5 text-[10px]">
				<span
					class="rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 font-medium text-emerald-800"
				>
					✓ {basis.summary_counts.executed_stages} Executed
				</span>
				{#if basis.summary_counts.stale_stages > 0}
					<span
						class="rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-semibold text-amber-900"
					>
						⚠ {basis.summary_counts.stale_stages} Stale ({basis.stale_summary.stale_count} curves)
					</span>
				{/if}
				{#if draftDiffStageCount > 0}
					<span
						class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 font-semibold text-blue-800"
					>
						Δ {draftDiffStageCount} Draft Diff
					</span>
				{/if}
				<span
					class="rounded-xs border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-slate-600"
				>
					— {basis.summary_counts.not_run_stages} Not Run
				</span>
				{#if diffMode !== 'none'}
					<span
						class="rounded-xs border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 font-medium text-indigo-800"
					>
						{#if diffMode === 'run'}
							⇄ vs Prev Run: {diffSummaryCounts.changed} changed, {diffSummaryCounts.same} same
						{:else if compareLoading}
							⇄ Loading {compareWellName}…
						{:else if compareError}
							⇄ {compareError}
						{:else}
							⇄ vs {compareWellName || '—'}: {diffSummaryCounts.changed} changed, {diffSummaryCounts.same} same
						{/if}
					</span>
				{/if}
				{#if basis.summary_counts.manual_override_count > 0}
					<button
						type="button"
						onclick={() => (showManualOverrides = !showManualOverrides)}
						class="rounded-xs border border-orange-200 bg-orange-50 px-1.5 py-0.5 font-medium text-orange-800 hover:bg-orange-100"
						aria-expanded={showManualOverrides}
					>
						✎ {basis.summary_counts.manual_override_count} Manual Override{basis
							.summary_counts.manual_override_count === 1
							? ''
							: 's'}
					</button>
				{/if}
			</div>

			<!-- Datum & Core Basis Banner -->
			<div
				class="mb-2 grid grid-cols-1 gap-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2 text-[10px] sm:grid-cols-2"
			>
				<div>
					<div class="mb-0.5 font-semibold text-[var(--text-secondary)]">
						Elevation Datum &amp; Depth Basis
						{#if basis.datum.missing_datum_warning}
							<span
								class="ml-1 rounded-2xs border border-amber-300 bg-amber-50 px-1 text-[9px] font-semibold text-amber-900"
							>
								⚠ Missing KB/DF/GL
							</span>
						{/if}
					</div>
					<div class="mono-num flex flex-wrap gap-x-3 gap-y-0.5 text-[var(--text-primary)]">
						<span>KB: <strong>{formatOptionalElev(basis.datum.kb_elev, basis.datum.depth_uom)}</strong></span>
						<span>DF: <strong>{formatOptionalElev(basis.datum.df_elev, basis.datum.depth_uom)}</strong></span>
						<span>GL: <strong>{formatOptionalElev(basis.datum.gl_elev, basis.datum.depth_uom)}</strong></span>
						{#if basis.datum.water_depth != null}
							<span>WD: <strong>{formatOptionalElev(basis.datum.water_depth, basis.datum.depth_uom)}</strong></span>
						{/if}
						{#if basis.datum.air_gap != null}
							<span>AG: <strong>{formatOptionalElev(basis.datum.air_gap, basis.datum.depth_uom)}</strong></span>
						{/if}
						<span>
							Survey: <strong>{basis.datum.has_survey ? `${basis.datum.survey_point_count} pts` : 'None'}</strong>
						</span>
					</div>
				</div>

				<div>
					<div class="mb-0.5 font-semibold text-[var(--text-secondary)]">
						Core Analysis Basis (API RP 40)
						{#if basis.core_basis.mixed_perm_basis_warning}
							<span
								class="ml-1 rounded-2xs border border-red-300 bg-red-50 px-1 text-[9px] font-semibold text-red-800"
							>
								⚠ Mixed Perm Basis
							</span>
						{/if}
					</div>
					<div class="flex flex-wrap gap-x-3 gap-y-0.5 text-[var(--text-primary)]">
						<span>Samples: <strong class="mono-num">{basis.core_basis.total_samples}</strong></span>
						<span>
							Perm Basis:
							<strong>
								{(basis.core_basis.perm_bases_detected ?? []).length
									? (basis.core_basis.perm_bases_detected ?? []).join(', ')
									: '—'}
							</strong>
						</span>
						{#if (basis.core_basis.drying_methods ?? []).length}
							<span>Drying: <strong>{(basis.core_basis.drying_methods ?? []).join(', ')}</strong></span>
						{/if}
					</div>
				</div>
			</div>

			<!-- Manual Depth-Interval Overrides -->
			{#if showManualOverrides && basis.manual_overrides.length > 0}
				<div
					class="mb-2 rounded-xs border border-orange-200 bg-orange-50/40 p-2 text-[10px]"
				>
					<div class="mb-1 flex items-center justify-between font-semibold text-orange-900">
						<span>Audited Manual Depth-Interval Overrides</span>
						<button
							type="button"
							onclick={() => (showManualOverrides = false)}
							class="text-[10px] text-orange-800 underline"
						>
							Hide
						</button>
					</div>
					<div class="overflow-x-auto">
						<table class="w-full border-collapse text-left">
							<thead>
								<tr class="border-b border-orange-200 text-[9.5px] text-orange-900">
									<th class="py-0.5 pr-2">Curves</th>
									<th class="py-0.5 pr-2">Depth Interval</th>
									<th class="py-0.5 pr-2">Reason</th>
									<th class="py-0.5 pr-2">Author</th>
									<th class="py-0.5">Timestamp (UTC)</th>
								</tr>
							</thead>
							<tbody>
								{#each basis.manual_overrides as ov (ov.run_id)}
									<tr class="border-b border-orange-100/80 last:border-b-0">
										<td class="mono-num py-0.5 pr-2 font-medium">
											{(ov.curve_names ?? []).join(', ') || '—'}
										</td>
										<td class="mono-num py-0.5 pr-2">
											{#if ov.top_depth != null && ov.bottom_depth != null}
												{ov.top_depth}–{ov.bottom_depth}{basis.datum.depth_uom
													? ` ${basis.datum.depth_uom}`
													: ''}
											{:else}
												—
											{/if}
										</td>
										<td class="py-0.5 pr-2">{ov.reason || '—'}</td>
										<td class="py-0.5 pr-2">{ov.triggered_by || '—'}</td>
										<td class="mono-num py-0.5">{formatTimestamp(ov.ts_utc)}</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				</div>
			{/if}

			<!-- Stage Table -->
			<div class="overflow-x-auto rounded-xs border border-[var(--border-hairline)]">
				<table class="w-full border-collapse text-left text-[10.5px]">
					<thead
						class="sticky top-0 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[9.5px] uppercase tracking-wider text-[var(--text-muted)]"
					>
						<tr>
							<th class="px-2 py-1">Stage</th>
							<th class="px-2 py-1">Status</th>
							<th class="px-2 py-1">Model / Method</th>
							<th class="px-2 py-1">Key Parameters (Executed)</th>
							<th class="px-2 py-1">Input Tiers</th>
							<th class="px-2 py-1">Origin</th>
							<th class="px-2 py-1 text-right">Action</th>
						</tr>
					</thead>
					<tbody>
						{#each filteredStages as stage (stage.stage_key)}
							{@const diffCount = getDraftDiffCount(stage)}
							{@const stageDiff = getStageDiff(stage)}
							{@const isExpanded = expandedStage === stage.stage_key}
							{@const inputs = getStageInputs(stage)}
							{@const originClass =
								ORIGIN_BADGE_CLASS[stage.param_origin ?? ''] ??
								'border-slate-200 bg-slate-50 text-slate-600'}
							<tr
								class="border-b border-[var(--border-hairline)] align-top transition-colors hover:bg-[var(--bg-hover)]/50 {stage.status ===
								'not_run'
									? 'opacity-65'
									: ''}"
							>
								<td class="px-2 py-1.5">
									<div class="flex items-center gap-1.5">
										<span
											class="mono-num inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-[var(--bg-subtle)] text-[9px] font-semibold text-[var(--text-secondary)]"
										>
											{stage.step_num}
										</span>
										<div>
											<div class="font-medium text-[var(--text-primary)]">
												{stage.label}
											</div>
											{#if stage.zone_override_count > 0}
												<div class="mt-0.5 text-[9px] text-indigo-700">
													{stage.zone_override_count} zone override{stage.zone_override_count ===
													1
														? ''
														: 's'}
												</div>
											{/if}
										</div>
									</div>
								</td>

								<td class="px-2 py-1.5 whitespace-nowrap">
									<div class="flex flex-col gap-0.5">
										{#if stage.status === 'stale'}
											<span
												class="inline-flex w-fit items-center gap-0.5 rounded-2xs border border-amber-300 bg-amber-50 px-1 py-0.5 text-[9px] font-semibold text-amber-900"
												title={(stage.stale_reasons ?? []).join('; ') ||
													'Downstream curve flagged stale'}
											>
												⚠ Stale
											</span>
										{:else if stage.status === 'executed'}
											<span
												class="inline-flex w-fit items-center gap-0.5 rounded-2xs border border-emerald-200 bg-emerald-50 px-1 py-0.5 text-[9px] font-semibold text-emerald-800"
											>
												✓ Executed
											</span>
										{:else}
											<span
												class="inline-flex w-fit items-center gap-0.5 rounded-2xs border border-slate-200 bg-slate-50 px-1 py-0.5 text-[9px] text-slate-600"
											>
												— Not Run
											</span>
										{/if}
										{#if diffCount > 0}
											<span
												class="inline-flex w-fit items-center gap-0.5 rounded-2xs border border-blue-200 bg-blue-50 px-1 py-0.5 text-[9px] font-medium text-blue-800"
												title="UI draft parameters differ from last executed run"
											>
												Δ {diffCount} draft diff
											</span>
										{/if}
										{#if stageDiff && stageDiff.diffStatus !== 'both_not_run'}
											<span
												class="inline-flex w-fit items-center gap-0.5 rounded-2xs border px-1 py-0.5 text-[9px] font-medium {stageDiff.hasDiff
													? 'border-indigo-300 bg-indigo-50 text-indigo-900'
													: 'border-slate-200 bg-slate-50 text-slate-600'}"
											>
												{diffBadgeLabel(stageDiff.diffStatus)}
											</span>
										{/if}
									</div>
								</td>

								<td class="px-2 py-1.5">
									{#if stageDiff?.modelChanged}
										<div class="flex flex-col gap-0.5">
											<code
												class="rounded-2xs bg-indigo-50 px-1 py-0.5 text-[10px] font-semibold text-indigo-900"
											>
												{stageDiff.primaryModel}
											</code>
											<span class="text-[9px] text-[var(--text-muted)] line-through">
												{stageDiff.secondaryModel}
											</span>
										</div>
									{:else}
										<code class="rounded-2xs bg-[var(--bg-subtle)] px-1 py-0.5 text-[10px]">
											{getStageModel(stage)}
										</code>
									{/if}
								</td>

								<td class="max-w-[260px] px-2 py-1.5 text-[10px] text-[var(--text-secondary)]">
									<div class="break-words">{getStageParamSummary(stage)}</div>
									{#if stageDiff && stageDiff.paramDiffs.length > 0}
										<div class="mt-0.5 flex flex-wrap gap-1">
											{#each stageDiff.paramDiffs.slice(0, 5) as pd (pd.key)}
												<span
													class="mono-num rounded-2xs border border-indigo-200 bg-indigo-50/70 px-1 py-0.2 text-[9px] text-indigo-900"
												>
													{pd.key}: {pd.before} → <strong>{pd.after}</strong>{pd.unit ? ` ${pd.unit}` : ''}
												</span>
											{/each}
											{#if stageDiff.paramDiffs.length > 5}
												<span class="text-[9px] text-indigo-700">
													+{stageDiff.paramDiffs.length - 5} more
												</span>
											{/if}
										</div>
									{/if}
									{#if stageDiff?.inputTiersChanged}
										<div class="mt-0.5 text-[9px] text-indigo-800">
											Tiers: {stageDiff.secondaryTiers.join(', ') || '—'} → {stageDiff.primaryTiers.join(', ') || '—'}
										</div>
									{/if}
									{#if stageDiff?.originChanged}
										<div class="mt-0.5 text-[9px] text-indigo-800">
											Origin: {stageDiff.secondaryOrigin} → {stageDiff.primaryOrigin}
										</div>
									{/if}
									{#if (stage.stale_curves ?? []).length > 0}
										<div class="mt-0.5 text-[9px] text-amber-800">
											Stale curves: {(stage.stale_curves ?? []).join(', ')}
										</div>
									{/if}
								</td>

								<td class="px-2 py-1.5">
									{#if (stage.input_tiers ?? []).length > 0}
										<div class="flex flex-wrap gap-0.5">
											{#each stage.input_tiers ?? [] as tier (tier)}
												<span
													class="rounded-2xs border px-1 py-0.2 text-[9px] {TIER_BADGE_CLASS[
														tier
													] ?? 'border-slate-200 bg-slate-50 text-slate-600'}"
													title={inputs
														.filter((i) => i.tier === tier)
														.map((i) => i.curve)
														.join(', ')}
												>
													{tier}
												</span>
											{/each}
										</div>
									{:else}
										<span class="text-[var(--text-muted)]">—</span>
									{/if}
								</td>

								<td class="px-2 py-1.5 whitespace-nowrap">
									{#if stage.param_origin}
										<span
											class="rounded-2xs border px-1 py-0.5 text-[9px] font-medium {originClass}"
										>
											{stage.param_origin}{stage.param_set_version != null
												? ` v${stage.param_set_version}`
												: ''}
										</span>
									{:else}
										<span class="text-[var(--text-muted)]">—</span>
									{/if}
								</td>

								<td class="px-2 py-1.5 text-right whitespace-nowrap">
									<div class="inline-flex items-center gap-1">
										{#if stage.latest_run}
											<button
												type="button"
												onclick={() =>
													(expandedStage = isExpanded ? null : stage.stage_key)}
												class="rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
												aria-expanded={isExpanded}
											>
												{isExpanded ? 'Hide' : 'Details'}
											</button>
										{/if}
										<button
											type="button"
											onclick={() => jumpToStep(stage.step_id)}
											class="rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--accent-primary)] hover:bg-[var(--bg-hover)]"
											aria-label="Open {stage.label} step"
										>
											Go →
										</button>
									</div>
								</td>
							</tr>
							{#if isExpanded && stage.latest_run}
								<tr class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/40">
									<td colspan="7" class="p-2">
										<CalculationProvenanceDrawer
											envelope={asEnvelope(stage)}
											title="{stage.label} — Executed Run Details"
											defaultOpen={true}
											draftParams={getDraftParamsForStage(stage.stage_key)}
											scopeLevel="well"
										/>
									</td>
								</tr>
							{/if}
						{/each}
					</tbody>
				</table>
			</div>

			<div class="mt-1.5 text-[9.5px] text-[var(--text-muted)]">
				Showing latest executed <code>CalcRun</code> per stage · {basis.summary_counts.total_runs}
				total recorded runs · Generated {formatTimestamp(basis.generated_at_utc)}
			</div>
		</div>
	{/if}
</div>
