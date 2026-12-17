<script lang="ts">
	import { API_BASE, authHeaders } from '$lib/api/client';

	export interface CalculationProvenanceEnvelope {
		run_id?: string | null;
		method?: string | null;
		ssot_anchor?: string | null;
		code_version?: string | null;
		git_sha?: string | null;
		triggered_by?: 'ui' | 'api' | 'cli' | 'mcp_agent' | string;
		ts_utc?: string | null;
		params_used?: Record<string, { value?: any; origin?: string } | any>;
		units?: Record<string, string>;
		qc?: {
			n_total?: number;
			n_valid?: number;
			n_nan?: number;
			n_clipped?: number;
		};
		warnings?: string[];
		stale_downstream?: string[];
	}

	let {
		envelope = null,
		title = 'Calculation & Equation Provenance',
		defaultOpen = false
	}: {
		envelope: CalculationProvenanceEnvelope | null;
		title?: string;
		defaultOpen?: boolean;
	} = $props();

	let open = $state(false);
	$effect(() => {
		if (defaultOpen) open = true;
	});
	let ssotLoading = $state(false);
	let ssotMarkdown = $state<string | null>(null);
	let ssotError = $state<string | null>(null);
	let loadedAnchor = $state<string | null>(null);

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

	let paramRows = $derived.by(() => {
		const raw = envelope?.params_used ?? {};
		return Object.entries(raw).map(([key, entry]) => {
			const isStructured =
				entry !== null && typeof entry === 'object' && ('value' in entry || 'origin' in entry);
			return {
				key,
				value: isStructured ? entry.value : entry,
				origin: isStructured && entry.origin ? String(entry.origin) : 'user'
			};
		});
	});

	async function loadSsotReference() {
		const anchor = envelope?.ssot_anchor;
		if (!anchor || loadedAnchor === anchor) return;
		ssotLoading = true;
		ssotError = null;
		try {
			const res = await fetch(
				`${API_BASE}/quick_pp/reference/by-anchor/${encodeURIComponent(anchor)}`,
				{
					method: 'GET',
					credentials: 'include',
					headers: authHeaders()
				}
			);
			if (!res.ok) throw new Error(`HTTP ${res.status}`);
			const data = await res.json();
			ssotMarkdown =
				typeof data?.content === 'string'
					? data.content
					: typeof data?.markdown === 'string'
						? data.markdown
						: JSON.stringify(data, null, 2);
			loadedAnchor = anchor;
		} catch (e: any) {
			ssotError = e?.message || 'Unable to fetch SSOT equation reference.';
		} finally {
			ssotLoading = false;
		}
	}

	function toggleDrawer() {
		open = !open;
		if (open && envelope?.ssot_anchor && loadedAnchor !== envelope.ssot_anchor) {
			void loadSsotReference();
		}
	}
</script>

{#if envelope}
	<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[11px]">
		<button
			type="button"
			onclick={toggleDrawer}
			class="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left hover:bg-[var(--bg-subtle)]"
		>
			<div class="flex min-w-0 items-center gap-1.5">
				<span class="font-mono text-[10px] text-[var(--text-muted)]">{open ? '▾' : '▸'}</span>
				<span class="truncate font-semibold text-[var(--text-primary)]">{title}</span>
				{#if envelope.method}
					<span
						class="mono-num rounded-xs border border-slate-200 bg-slate-50 px-1.5 py-0 text-[9.5px] font-medium text-slate-700"
					>
						{envelope.method}
					</span>
				{/if}
			</div>
			{#if envelope.run_id}
				<span class="mono-num shrink-0 text-[9.5px] text-[var(--text-muted)]">
					#{String(envelope.run_id).slice(0, 8)}
				</span>
			{/if}
		</button>

		{#if open}
			<div class="space-y-2 border-t border-[var(--border-hairline)] px-2.5 py-2">
				<!-- Metadata bar -->
				<div class="flex flex-wrap items-center gap-1.5 text-[10px] text-[var(--text-secondary)]">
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
					{#if envelope.qc}
						<span class="mono-num rounded-xs bg-[var(--bg-subtle)] px-1.5 py-0.5">
							valid: {envelope.qc.n_valid ?? 0} · NaN: {envelope.qc.n_nan ?? 0} · clipped:
							{envelope.qc.n_clipped ?? 0}
						</span>
					{/if}
				</div>

				<!-- Parameter provenance table -->
				{#if paramRows.length > 0}
					<div class="overflow-x-auto rounded-xs border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-[10px]">
							<thead>
								<tr class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-left">
									<th class="px-2 py-1 font-semibold text-[var(--text-secondary)]">Parameter</th>
									<th class="px-2 py-1 font-semibold text-[var(--text-secondary)]">Value</th>
									<th class="px-2 py-1 font-semibold text-[var(--text-secondary)]">Origin</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each paramRows as row}
									<tr>
										<td class="mono-num px-2 py-1 text-[var(--text-primary)]">{row.key}</td>
										<td class="mono-num px-2 py-1 text-[var(--text-primary)]">
											{typeof row.value === 'number'
												? Number(row.value).toPrecision(5)
												: JSON.stringify(row.value)}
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
				{/if}

				<!-- Warnings & Downstream Stale Curves -->
				{#if envelope.warnings && envelope.warnings.length > 0}
					<div class="rounded-xs border border-amber-200 bg-amber-50 px-2 py-1.5 text-[10px] text-amber-900">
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

				<!-- Linked SSOT Equation Reference -->
				{#if envelope.ssot_anchor}
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1 flex items-center justify-between text-[10px]">
							<span class="font-semibold text-[var(--text-secondary)]">
								SSOT Reference ({envelope.ssot_anchor})
							</span>
							{#if !ssotMarkdown && !ssotLoading}
								<button
									type="button"
									onclick={loadSsotReference}
									class="text-blue-600 underline hover:text-blue-800"
								>
									Load equation spec
								</button>
							{/if}
						</div>
						{#if ssotLoading}
							<div class="text-[10px] text-[var(--text-muted)]">Loading SSOT reference...</div>
						{:else if ssotError}
							<div class="text-[10px] text-red-600">{ssotError}</div>
						{:else if ssotMarkdown}
							<pre
								class="max-h-40 overflow-auto whitespace-pre-wrap font-mono text-[9.5px] text-[var(--text-primary)]"
							>{ssotMarkdown}</pre>
						{/if}
					</div>
				{/if}
			</div>
		{/if}
	</div>
{/if}
