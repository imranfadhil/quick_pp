<script lang="ts" module>
	export type { CalculationProvenanceEnvelope } from '$lib/utils/provenanceHelpers';
</script>

<script lang="ts">
	import { api } from '$lib/api/client';
	import { wellData } from '$lib/state/wellData.svelte';
	import {
		detectDraftParamDiffs,
		detectMixedScopeRuns,
		extractActiveManualOverrides,
		formatProvenanceAuditMarkdown,
		formatProvenanceValue,
		groupProvenanceParams,
		renderSsotMarkdownToHtml,
		type CalculationProvenanceEnvelope
	} from '$lib/utils/provenanceHelpers';

	let {
		envelope = null,
		title = 'Calculation & Equation Provenance',
		defaultOpen = false,
		draftParams = null,
		runHistory = [],
		scopeLevel = 'well',
		onRerun = undefined
	}: {
		envelope: CalculationProvenanceEnvelope | null;
		title?: string;
		defaultOpen?: boolean;
		draftParams?: Record<string, any> | null;
		runHistory?: CalculationProvenanceEnvelope[];
		scopeLevel?: 'well' | 'project';
		onRerun?: (() => void) | undefined;
	} = $props();

	let open = $state(false);
	$effect(() => {
		if (defaultOpen) open = true;
	});

	let showHistory = $state(false);
	let showAllParams = $state(false);
	let copyNotice = $state<string | null>(null);

	let activeAnchor = $state<string | null>(null);
	let ssotLoading = $state(false);
	let ssotMarkdown = $state<string | null>(null);
	let ssotError = $state<string | null>(null);
	let loadedAnchor = $state<string | null>(null);
	let ssotRequestSeq = 0;
	let ssotAbortController: AbortController | null = null;

	const ORIGIN_BADGE_CLASS: Record<string, string> = {
		user: 'border-blue-200 bg-blue-50 text-blue-800',
		zone: 'border-indigo-200 bg-indigo-50 text-indigo-800',
		electrical_zone: 'border-indigo-200 bg-indigo-50 text-indigo-800',
		'electrical_zone + fallback': 'border-indigo-200 bg-indigo-50 text-indigo-800',
		fluid_system: 'border-cyan-200 bg-cyan-50 text-cyan-800',
		depth_override: 'border-amber-200 bg-amber-50 text-amber-800',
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
		computed: 'border-blue-200 bg-blue-50 text-blue-800',
		core: 'border-emerald-200 bg-emerald-50 text-emerald-800'
	};

	let anchors = $derived.by(() => {
		const list: string[] = [];
		if (envelope?.ssot_anchor) list.push(envelope.ssot_anchor);
		for (const a of envelope?.ssot_anchors ?? []) {
			if (a && !list.includes(a)) list.push(a);
		}
		return list;
	});

	$effect(() => {
		const firstAnchor = anchors[0] ?? null;
		if (!firstAnchor) {
			activeAnchor = null;
			ssotMarkdown = null;
			loadedAnchor = null;
			ssotError = null;
			return;
		}
		if (!activeAnchor || !anchors.includes(activeAnchor)) {
			activeAnchor = firstAnchor;
			ssotMarkdown = null;
			loadedAnchor = null;
			ssotError = null;
		}
	});

	$effect(() => {
		if (open && activeAnchor && loadedAnchor !== activeAnchor && !ssotLoading && !ssotError) {
			void loadSsotReference(activeAnchor);
		}
	});

	$effect(() => {
		return () => {
			ssotAbortController?.abort();
		};
	});

	let draftDiffs = $derived.by(() => {
		// Only flag drift when envelope comes from an actual executed run (preview or persisted)
		if (!envelope || envelope.saved === null || envelope.saved === undefined) return {};
		return detectDraftParamDiffs(envelope.params_used, draftParams);
	});

	let draftDiffCount = $derived(Object.keys(draftDiffs).length);

	let paramRows = $derived.by(() => {
		const raw = envelope?.params_used ?? {};
		const units = envelope?.units ?? {};
		return Object.entries(raw).map(([key, entry]) => {
			const isStructured =
				entry !== null && typeof entry === 'object' && ('value' in entry || 'origin' in entry);
			const value = isStructured ? entry.value : entry;
			const origin = isStructured && entry.origin ? String(entry.origin) : 'user';
			const diff = draftDiffs[key];
			return {
				key,
				value,
				formattedValue: formatProvenanceValue(value),
				unit: units[key] ?? '—',
				origin,
				draftValue: diff ? formatProvenanceValue(diff.draft) : null
			};
		});
	});

	let groupedParams = $derived.by(() => groupProvenanceParams(paramRows));
	let hasUpstreamStale = $derived((envelope?.stale_upstream?.length ?? 0) > 0);
	let highClipping = $derived((envelope?.qc?.clipped_pct ?? 0) > 5);
	let activeManualOverrides = $derived.by(() =>
		scopeLevel === 'well'
			? extractActiveManualOverrides(wellData.calcRunHistory, envelope?.output_curves ?? [])
			: []
	);
	let mixedScopeAdvisory = $derived.by(() => detectMixedScopeRuns(runHistory));
	let renderedSsotHtml = $derived.by(() =>
		ssotMarkdown ? renderSsotMarkdownToHtml(ssotMarkdown) : ''
	);

	function fmtTs(iso: string | null | undefined): string {
		if (!iso) return '';
		const d = new Date(iso);
		if (Number.isNaN(d.getTime())) return iso;
		return d.toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
	}

	function formatScopeLabel(scope: CalculationProvenanceEnvelope['scope']): string {
		if (!scope) return '';
		if (scope.mode === 'full_well') {
			return scope.n_rows ? `Full well (${scope.n_rows} rows)` : 'Full well';
		}
		const parts: string[] = [];
		if (scope.zones && scope.zones.length > 0) {
			parts.push(`Zones: ${scope.zones.join(', ')}`);
		}
		if (scope.min_depth != null || scope.max_depth != null) {
			parts.push(`MD: ${scope.min_depth ?? '—'}–${scope.max_depth ?? '—'} m`);
		}
		if (scope.n_rows) parts.push(`${scope.n_rows} rows`);
		return parts.join(' · ') || String(scope.mode ?? '');
	}

	async function loadSsotReference(targetAnchor?: string | null) {
		const anchor = targetAnchor ?? activeAnchor ?? anchors[0];
		if (!anchor || (loadedAnchor === anchor && ssotMarkdown !== null)) return;
		ssotAbortController?.abort();
		const controller = new AbortController();
		ssotAbortController = controller;
		const reqId = ++ssotRequestSeq;
		activeAnchor = anchor;
		ssotLoading = true;
		ssotError = null;
		ssotMarkdown = null;
		loadedAnchor = null;
		try {
			const { data, error, response } = await api.GET('/quick_pp/reference/{anchor}', {
				params: { path: { anchor } },
				signal: controller.signal
			});
			if (reqId !== ssotRequestSeq) return;
			if (!response.ok || error) {
				const errObj = error as { detail?: unknown } | undefined;
				const detail = typeof errObj?.detail === 'string' ? errObj.detail : '';
				throw new Error(detail ? `HTTP ${response.status}: ${detail}` : `HTTP ${response.status}`);
			}
			ssotMarkdown =
				typeof data?.content === 'string'
					? data.content
					: typeof data?.markdown === 'string'
						? data.markdown
						: JSON.stringify(data, null, 2);
			loadedAnchor = anchor;
		} catch (e: any) {
			if (reqId !== ssotRequestSeq || e?.name === 'AbortError') return;
			ssotError = e?.message || 'Unable to fetch SSOT equation reference.';
		} finally {
			if (reqId === ssotRequestSeq) {
				ssotLoading = false;
			}
		}
	}

	function toggleDrawer() {
		open = !open;
		if (open) {
			ssotError = null;
		}
	}

	async function copyAudit(format: 'md' | 'json') {
		if (!envelope || typeof navigator === 'undefined' || !navigator.clipboard) return;
		try {
			const text =
				format === 'md'
					? formatProvenanceAuditMarkdown(title, envelope)
					: JSON.stringify(envelope, null, 2);
			await navigator.clipboard.writeText(text);
			copyNotice = format === 'md' ? 'Copied MD' : 'Copied JSON';
			setTimeout(() => {
				copyNotice = null;
			}, 1800);
		} catch {
			copyNotice = 'Copy failed';
		}
	}
</script>

{#if envelope}
	<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[11px]">
		<button
			type="button"
			onclick={toggleDrawer}
			class="flex w-full items-center justify-between gap-1.5 px-2.5 py-1.5 text-left hover:bg-[var(--bg-subtle)]"
		>
			<div class="flex min-w-0 flex-wrap items-center gap-1">
				<span class="font-mono text-[10px] text-[var(--text-muted)]">{open ? '▾' : '▸'}</span>
				<span class="truncate font-semibold text-[var(--text-primary)]">{title}</span>
				{#if envelope.method}
					<span
						class="mono-num rounded-xs border border-slate-200 bg-slate-50 px-1.5 py-0 text-[9.5px] font-medium text-slate-700"
					>
						{envelope.method}
					</span>
				{/if}
				{#if envelope.basis}
					<span
						class="rounded-xs border border-teal-200 bg-teal-50 px-1 py-0 text-[9px] font-semibold uppercase text-teal-800"
						title="Active porosity–saturation basis contract"
					>
						{envelope.basis}
					</span>
				{/if}
				{#if hasUpstreamStale}
					<span
						class="rounded-xs border border-red-300 bg-red-50 px-1 py-0 text-[9px] font-bold uppercase text-red-700"
						title="Upstream inputs changed after this calculation ran"
					>
						STALE
					</span>
				{/if}
				{#if draftDiffCount > 0}
					<span
						class="rounded-xs border border-amber-300 bg-amber-50 px-1 py-0 text-[9px] font-semibold text-amber-800"
						title="Current UI controls differ from the last executed run"
					>
						{draftDiffCount} unapplied edit{draftDiffCount > 1 ? 's' : ''}
					</span>
				{/if}
			</div>
			<div class="flex shrink-0 items-center gap-1">
				{#if envelope.saved === true && envelope.run_id}
					<span
						class="mono-num rounded-xs border border-emerald-200 bg-emerald-50 px-1 py-0 text-[9px] font-semibold text-emerald-800"
						title="Persisted immutable CalcRun"
					>
						#{String(envelope.run_id).slice(0, 8)}
					</span>
				{:else if envelope.saved === false}
					<span
						class="rounded-xs border border-amber-200 bg-amber-50 px-1 py-0 text-[9px] font-medium text-amber-800"
						title="Computed preview — click Save to persist CalcRun"
					>
						preview
					</span>
				{:else}
					<span
						class="rounded-xs border border-slate-200 bg-slate-50 px-1 py-0 text-[9px] text-slate-500"
						title="No persisted CalcRun recorded yet; showing active settings"
					>
						draft
					</span>
				{/if}
			</div>
		</button>

		{#if open}
			<div class="space-y-2 border-t border-[var(--border-hairline)] px-2.5 py-2">
				<!-- Metadata + actions bar -->
				<div class="flex flex-wrap items-center justify-between gap-1.5 text-[10px] text-[var(--text-secondary)]">
					<div class="flex flex-wrap items-center gap-1">
						{#if envelope.code_version}
							<span class="mono-num rounded-xs bg-[var(--bg-subtle)] px-1.5 py-0.5">
								v{envelope.code_version}{envelope.git_sha ? ` (${envelope.git_sha})` : ''}
							</span>
						{/if}
						{#if envelope.triggered_by}
							<span
								class="rounded-xs border px-1.5 py-0.5 font-medium {ORIGIN_BADGE_CLASS[
									envelope.triggered_by
								] ?? 'border-slate-200 bg-slate-50 text-slate-700'}"
							>
								actor: {envelope.triggered_by}
							</span>
						{/if}
						{#if envelope.parameter_set_version}
							<span class="mono-num rounded-xs bg-[var(--bg-subtle)] px-1.5 py-0.5">
								ParamSet v{envelope.parameter_set_version}
							</span>
						{/if}
						{#if envelope.ts_utc}
							<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
								{fmtTs(envelope.ts_utc)}
							</span>
						{/if}
					</div>
					<div class="flex items-center gap-1">
						{#if runHistory.length > 0}
							<button
								type="button"
								onclick={() => (showHistory = !showHistory)}
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
							>
								{showHistory ? 'Hide History' : `History (${runHistory.length})`}
							</button>
						{/if}
						<button
							type="button"
							onclick={() => void copyAudit('md')}
							title="Copy Markdown audit table"
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[9.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
						>
							{copyNotice ?? 'Copy MD'}
						</button>
						<button
							type="button"
							onclick={() => void copyAudit('json')}
							title="Copy raw provenance JSON envelope"
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[9.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
						>
							JSON
						</button>
					</div>
				</div>

				<!-- Upstream Stale Alert (actionable) -->
				{#if hasUpstreamStale && envelope.stale_upstream}
					<div class="rounded-xs border border-red-200 bg-red-50 px-2 py-1.5 text-[10px] text-red-900">
						<div class="flex items-center justify-between gap-2">
							<span class="font-semibold">
								⚠ Upstream inputs changed — outputs are STALE
							</span>
							{#if onRerun}
								<button
									type="button"
									onclick={onRerun}
									title="Re-run calculation and save to resolve STALE status"
									class="rounded-xs bg-red-600 px-1.5 py-0.5 text-[9.5px] font-semibold text-white hover:bg-red-700"
								>
									Re-run & Save
								</button>
							{/if}
						</div>
						<div class="mt-0.5 space-y-0.5 text-[9.5px]">
							{#each envelope.stale_upstream as item}
								{@const reasonLabels = Array.from(
									new Set(
										item.reasons
											.map((r) => String(r.module || r.stage || '').trim())
											.filter(Boolean)
									)
								)}
								<div class="mono-num">
									<strong>{item.curve}</strong>
									{#if reasonLabels.length > 0}
										— invalidated by {reasonLabels.join(', ')}
									{/if}
								</div>
							{/each}
						</div>
					</div>
				{/if}

				<!-- QC & Clipping + Scope / Datum / Core Parity strip -->
				<div class="flex flex-wrap items-center gap-1.5 text-[10px]">
					{#if envelope.qc}
						<span
							class="mono-num rounded-xs border px-1.5 py-0.5 {highClipping
								? 'border-amber-300 bg-amber-50 text-amber-900'
								: 'border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]'}"
						>
							valid: {envelope.qc.n_valid ?? 0} · NaN: {envelope.qc.n_nan ?? 0} · clipped:
							{envelope.qc.n_clipped ?? 0}{#if envelope.qc.clipped_pct !== undefined} ({envelope.qc.clipped_pct}%){/if}
							{#if (envelope.qc.n_clipped_low ?? 0) > 0 || (envelope.qc.n_clipped_high ?? 0) > 0}
								[lo:{envelope.qc.n_clipped_low ?? 0}/hi:{envelope.qc.n_clipped_high ?? 0}]
							{/if}
						</span>
					{/if}
					{#if envelope.scope}
						<span class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[var(--text-secondary)]">
							Scope: {formatScopeLabel(envelope.scope)}
						</span>
					{/if}
					{#if envelope.datum?.tvd_source}
						<span class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[var(--text-secondary)]">
							Depth ref: {envelope.datum.tvd_source}{#if envelope.datum.temp_range_c} · T: {envelope.datum.temp_range_c[0]}–{envelope.datum.temp_range_c[1]} °C{/if}
						</span>
					{/if}
					{#if envelope.core_parity && envelope.core_parity.n}
						<span class="mono-num rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-emerald-900">
							Core {envelope.core_parity.curve ?? 'Parity'}: n={envelope.core_parity.n}{#if envelope.core_parity.r2 != null}, R²={Number(envelope.core_parity.r2).toFixed(2)}{/if}{#if envelope.core_parity.rmse != null}, RMSE={Number(envelope.core_parity.rmse).toFixed(3)}{/if}{#if envelope.core_parity.basis} ({envelope.core_parity.basis}){/if}
						</span>
					{/if}
				</div>

				<!-- Exact Input Curve Lineage -->
				{#if envelope.inputs_used && envelope.inputs_used.length > 0}
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5">
						<div class="mb-1 text-[9.5px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
							Input Curves Used
						</div>
						<div class="flex flex-wrap gap-1">
							{#each envelope.inputs_used as inp}
								<span
									class="mono-num inline-flex items-center gap-1 rounded-xs border px-1.5 py-0.5 text-[9.5px] {TIER_BADGE_CLASS[
										inp.tier ?? 'raw'
									] ?? 'border-slate-200 bg-slate-50 text-slate-700'}"
									title={inp.sha256 ? `SHA-256: ${inp.sha256}` : inp.curve}
								>
									<span class="text-[9px] opacity-75">{inp.role}:</span>
									<strong>{inp.curve}</strong>
									{#if inp.tier}
										<span class="text-[8.5px] uppercase opacity-75">[{inp.tier}]</span>
									{/if}
								</span>
							{/each}
						</div>
					</div>
				{/if}

				<!-- Volumetric / Physical Closure Checks -->
				{#if envelope.closure_checks && envelope.closure_checks.length > 0}
					<div class="space-y-1">
						{#each envelope.closure_checks as chk}
							<div
								class="flex items-center justify-between gap-2 rounded-xs border px-2 py-1 text-[9.5px] {chk.status === 'pass'
									? 'border-emerald-200 bg-emerald-50/70 text-emerald-900'
									: chk.status === 'fail'
										? 'border-red-200 bg-red-50 text-red-900'
										: 'border-amber-200 bg-amber-50 text-amber-900'}"
							>
								<span>
									{chk.status === 'pass' ? '✓' : chk.status === 'fail' ? '✕' : '⚠'}
									<strong>{chk.label}</strong>
								</span>
								{#if chk.detail}
									<span class="mono-num text-[9px] opacity-85">{chk.detail}</span>
								{/if}
							</div>
						{/each}
					</div>
				{/if}

				<!-- Grouped parameter provenance tables -->
				{#if paramRows.length > 0}
					<div class="space-y-1.5">
						<div class="flex items-center justify-between text-[9.5px]">
							<span class="font-semibold text-[var(--text-secondary)]">
								Parameters ({showAllParams
									? `${groupedParams.totalCount} total`
									: `${groupedParams.activeCount} active`})
							</span>
							{#if groupedParams.hiddenCount > 0}
								<button
									type="button"
									onclick={() => (showAllParams = !showAllParams)}
									aria-pressed={showAllParams}
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[9px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
								>
									{showAllParams
										? `Active only (${groupedParams.activeCount})`
										: `Show all (${groupedParams.totalCount})`}
								</button>
							{/if}
						</div>

						{#each groupedParams.groups as group (group.id)}
							{@const visibleRows = showAllParams ? group.rows : group.activeRows}
							{#if visibleRows.length > 0}
								<details
									open={group.defaultOpen || showAllParams}
									class="overflow-hidden rounded-xs border border-[var(--border-hairline)]"
								>
									<summary
										class="flex cursor-pointer items-center justify-between bg-[var(--bg-subtle)] px-2 py-1 text-[9.5px] font-semibold text-[var(--text-secondary)] select-none"
									>
										<span>{group.label}</span>
										<span class="mono-num text-[9px] font-medium text-[var(--text-muted)]">
											{visibleRows.length}{#if !showAllParams && group.hiddenCount > 0}
												<span class="ml-0.5 opacity-75">(+{group.hiddenCount} inactive)</span>
											{/if}
										</span>
									</summary>
									<div class="overflow-x-auto">
										<table class="w-full border-collapse text-[10px]">
											<thead>
												<tr class="border-y border-[var(--border-hairline)] bg-[var(--bg-app)] text-left">
													<th class="px-2 py-0.5 font-semibold text-[var(--text-muted)]">Parameter</th>
													<th class="px-2 py-0.5 font-semibold text-[var(--text-muted)]">Value</th>
													<th class="px-2 py-0.5 font-semibold text-[var(--text-muted)]">Unit</th>
													<th class="px-2 py-0.5 font-semibold text-[var(--text-muted)]">Origin</th>
												</tr>
											</thead>
											<tbody class="divide-y divide-[var(--border-hairline)]">
												{#each visibleRows as row (row.key)}
													<tr class={row.draftValue ? 'bg-amber-50/50' : ''}>
														<td class="mono-num px-2 py-1 text-[var(--text-primary)]">{row.key}</td>
														<td class="mono-num px-2 py-1 text-[var(--text-primary)]">
															<div>{row.formattedValue}</div>
															{#if row.draftValue}
																<div class="text-[9px] font-semibold text-amber-800">
																	draft → {row.draftValue}
																</div>
															{/if}
														</td>
														<td class="mono-num px-2 py-1 text-[9.5px] text-[var(--text-muted)]">
															{row.unit}
														</td>
														<td class="px-2 py-1">
															<span
																class="rounded-xs border px-1 py-0 text-[9px] font-semibold uppercase {ORIGIN_BADGE_CLASS[
																	row.origin
																] ?? 'border-slate-200 bg-slate-50 text-slate-600'}"
															>
																{row.origin}
															</span>
														</td>
													</tr>
												{/each}
											</tbody>
										</table>
									</div>
								</details>
							{/if}
						{/each}
					</div>
				{/if}

				<!-- Warnings, Mixed-Scope Advisory, Manual Overrides & Downstream Stale Curves -->
				{#if mixedScopeAdvisory}
					<div class="rounded-xs border border-amber-300 bg-amber-50 px-2 py-1.5 text-[10px] text-amber-950">
						<strong>⚠ Mixed-scope coverage:</strong> {mixedScopeAdvisory.message}
					</div>
				{/if}

				{#if activeManualOverrides.length > 0}
					<div class="rounded-xs border border-purple-200 bg-purple-50/70 px-2 py-1.5 text-[10px] text-purple-950">
						<div class="font-semibold">
							✎ Audited Manual Overrides ({activeManualOverrides.length})
						</div>
						<div class="mt-0.5 space-y-0.5 text-[9.5px]">
							{#each activeManualOverrides.slice(0, 6) as ov (ov.run_id ?? `${ov.curve}-${ov.md_top}`)}
								<div>
									<span class="mono-num font-semibold">{ov.curve}</span>
									{#if ov.md_top != null && ov.md_bottom != null}
										<span class="mono-num"> ({ov.md_top}–{ov.md_bottom} m)</span>
									{/if}
									: {ov.operation}{#if ov.value != null}={ov.value}{/if}
									{#if ov.reason} — <em>{ov.reason}</em>{/if}
								</div>
							{/each}
						</div>
					</div>
				{/if}

				{#if envelope.warnings && envelope.warnings.length > 0}
					<div class="space-y-0.5 rounded-xs border border-amber-200 bg-amber-50 px-2 py-1.5 text-[10px] text-amber-900">
						{#each envelope.warnings as warn}
							<div>⚠ {warn}</div>
						{/each}
					</div>
				{/if}

				{#if envelope.stale_downstream && envelope.stale_downstream.length > 0}
					<div class="rounded-xs border border-amber-200 bg-amber-50/70 px-2 py-1 text-[10px] text-amber-900">
						<span class="font-semibold">Downstream curves flagged STALE:</span>
						<span class="mono-num ml-1">{envelope.stale_downstream.join(', ')}</span>
					</div>
				{/if}

				<!-- Immutable Run History Panel -->
				{#if showHistory && runHistory.length > 0}
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1 text-[9.5px] font-semibold uppercase text-[var(--text-muted)]">
							Persisted CalcRun History ({runHistory.length})
						</div>
						<div class="max-h-36 space-y-1 overflow-y-auto text-[9.5px]">
							{#each runHistory.slice(0, 12) as run (run.run_id ?? run.ts_utc)}
								<div class="flex items-center justify-between gap-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1">
									<div class="min-w-0 truncate">
										<span class="mono-num font-semibold text-[var(--text-primary)]">
											{run.method ?? run.module}
										</span>
										{#if run.basis}
											<span class="ml-1 text-[8.5px] uppercase text-teal-700">[{run.basis}]</span>
										{/if}
										<span class="ml-1 text-[9px] text-[var(--text-muted)]">
											({run.triggered_by ?? 'ui'})
										</span>
									</div>
									<div class="mono-num shrink-0 text-[9px] text-[var(--text-muted)]">
										#{String(run.run_id ?? '').slice(0, 8)} · {fmtTs(run.ts_utc)}
									</div>
								</div>
							{/each}
						</div>
					</div>
				{/if}

				<!-- Linked SSOT Equation Reference (Multi-Anchor) -->
				{#if anchors.length > 0}
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1 text-[10px]">
							<span class="font-semibold text-[var(--text-secondary)]">
								SSOT Equation Reference
							</span>
							{#if (!ssotMarkdown || loadedAnchor !== activeAnchor) && !ssotLoading}
								<button
									type="button"
									onclick={() => void loadSsotReference(activeAnchor)}
									class="text-blue-600 underline hover:text-blue-800"
								>
									{ssotError ? 'Retry equation spec' : 'Load equation spec'}
								</button>
							{/if}
						</div>
						{#if anchors.length > 1}
							<div class="mb-1.5 flex flex-wrap gap-1">
								{#each anchors as anch (anch)}
									<button
										type="button"
										onclick={() => void loadSsotReference(anch)}
										class="mono-num rounded-xs border px-1.5 py-0.5 text-[9px] transition-colors {activeAnchor === anch
											? 'border-blue-500 bg-blue-50 font-semibold text-blue-800'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
									>
										{anch}
									</button>
								{/each}
							</div>
						{/if}
						{#if ssotLoading}
							<div class="text-[10px] text-[var(--text-muted)]">Loading SSOT reference...</div>
						{:else if ssotError}
							<div class="text-[10px] text-red-600">{ssotError}</div>
						{:else if renderedSsotHtml}
							<div
								class="ssot-prose max-h-56 overflow-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[var(--text-primary)]"
							>
								{@html renderedSsotHtml}
							</div>
						{/if}
					</div>
				{/if}
			</div>
		{/if}
	</div>
{/if}
