<script lang="ts">
	import {
		downloadAuditLogsExport,
		fetchFilteredAuditLogs,
		type AdminAuditLogEntry
	} from '$lib/api/adminClient';

	let {
		onError
	}: {
		onError: (msg: string | null) => void;
	} = $props();

	let logs = $state<AdminAuditLogEntry[]>([]);
	let total = $state(0);
	let limit = $state(50);
	let offset = $state(0);
	let isLoading = $state(false);
	let isExporting = $state(false);

	let actorFilter = $state('');
	let actionFilter = $state('');
	let outcomeFilter = $state('');
	let projectIdFilter = $state('');
	let requestIdFilter = $state('');
	let expandedLogId = $state<number | null>(null);

	async function loadLogs(resetOffset = false) {
		if (resetOffset) offset = 0;
		isLoading = true;
		onError(null);
		try {
			const pidNum = projectIdFilter.trim() ? Number(projectIdFilter.trim()) : null;
			const res = await fetchFilteredAuditLogs({
				actor: actorFilter,
				action: actionFilter,
				outcome: outcomeFilter,
				project_id: Number.isFinite(pidNum) ? pidNum : null,
				request_id: requestIdFilter,
				limit,
				offset
			});
			logs = res.logs;
			total = res.total;
		} catch (err: any) {
			onError(err?.message || 'Failed to load audit logs');
		} finally {
			isLoading = false;
		}
	}

	async function handleExport(fmt: 'csv' | 'json') {
		isExporting = true;
		onError(null);
		try {
			const pidNum = projectIdFilter.trim() ? Number(projectIdFilter.trim()) : null;
			await downloadAuditLogsExport(fmt, {
				actor: actorFilter,
				action: actionFilter,
				outcome: outcomeFilter,
				project_id: Number.isFinite(pidNum) ? pidNum : null,
				request_id: requestIdFilter
			});
		} catch (err: any) {
			onError(err?.message || `Failed to export audit logs (${fmt.toUpperCase()})`);
		} finally {
			isExporting = false;
		}
	}

	$effect(() => {
		void loadLogs(false);
	});
</script>

<div class="space-y-3">
	<!-- Filter & Export Bar -->
	<form
		onsubmit={(e) => {
			e.preventDefault();
			void loadLogs(true);
		}}
		class="flex flex-wrap items-end justify-between gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5 text-xs"
	>
		<div class="flex flex-wrap items-end gap-2">
			<label class="block">
				<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Actor</span>
				<input
					type="text"
					bind:value={actorFilter}
					placeholder="username…"
					class="h-7 w-32 rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
				/>
			</label>
			<label class="block">
				<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Event / Method</span>
				<input
					type="text"
					bind:value={actionFilter}
					placeholder="e.g. LOGIN, POST"
					class="h-7 w-32 rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
				/>
			</label>
			<label class="block">
				<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Outcome</span>
				<select
					bind:value={outcomeFilter}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
				>
					<option value="">All Outcomes</option>
					<option value="success">Success</option>
					<option value="client_error">Client Error (4xx)</option>
					<option value="server_error">Server Error (5xx)</option>
				</select>
			</label>
			<label class="block">
				<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Project ID</span>
				<input
					type="number"
					min="1"
					bind:value={projectIdFilter}
					placeholder="ID"
					class="mono-num h-7 w-20 rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
				/>
			</label>
			<label class="block">
				<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">X-Request-Id</span>
				<input
					type="text"
					bind:value={requestIdFilter}
					placeholder="req id…"
					class="mono-num h-7 w-32 rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
				/>
			</label>
			<button
				type="submit"
				disabled={isLoading}
				class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700"
			>
				{isLoading ? 'Filtering…' : 'Apply'}
			</button>
		</div>

		<div class="flex items-center gap-1.5">
			<button
				type="button"
				disabled={isExporting}
				onclick={() => void handleExport('csv')}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 text-[11px] font-semibold text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
			>
				⬇ Export CSV
			</button>
			<button
				type="button"
				disabled={isExporting}
				onclick={() => void handleExport('json')}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 text-[11px] font-semibold text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
			>
				⬇ Export JSON
			</button>
		</div>
	</form>

	<!-- Audit Log Table -->
	<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
		<table class="w-full border-collapse text-left text-xs">
			<thead>
				<tr
					class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]"
				>
					<th class="px-3 py-2">Timestamp (UTC)</th>
					<th class="px-3 py-2">Actor</th>
					<th class="px-3 py-2">Event</th>
					<th class="px-3 py-2">Target</th>
					<th class="px-3 py-2">Summary / Details</th>
				</tr>
			</thead>
			<tbody class="divide-y divide-[var(--border-hairline)]">
				{#if logs.length === 0}
					<tr>
						<td colspan="5" class="px-4 py-6 text-center text-xs text-[var(--text-muted)]">
							No audit log entries match the active filters.
						</td>
					</tr>
				{:else}
					{#each logs as item (item.log_id)}
						<tr class="hover:bg-[var(--bg-subtle)]/50">
							<td class="mono-num px-3 py-1.5 align-top text-[11px] text-[var(--text-muted)] whitespace-nowrap">
								{item.timestamp ? item.timestamp.slice(0, 19).replace('T', ' ') : '—'}
							</td>
							<td class="px-3 py-1.5 align-top font-semibold">{item.username}</td>
							<td class="px-3 py-1.5 align-top">
								<span
									class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] font-bold"
								>
									{item.action}
								</span>
							</td>
							<td class="mono-num px-3 py-1.5 align-top text-[11px] text-[var(--text-secondary)]">
								{item.table_name}#{item.record_id ?? ''}
							</td>
							<td class="px-3 py-1.5 align-top text-[11px]">
								<div class="flex items-start justify-between gap-2">
									<div class="mono-num max-w-md truncate text-[var(--text-muted)]">
										{JSON.stringify(item.changes || {})}
									</div>
									<button
										type="button"
										onclick={() =>
											(expandedLogId = expandedLogId === item.log_id ? null : item.log_id)}
										class="shrink-0 text-[10px] font-semibold text-blue-600 hover:underline"
									>
										{expandedLogId === item.log_id ? 'Hide' : 'Inspect'}
									</button>
								</div>
								{#if expandedLogId === item.log_id}
									<pre
										class="mono-num mt-1.5 max-h-40 overflow-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2 text-[10px] text-[var(--text-primary)]"
									>{JSON.stringify(item.changes || {}, null, 2)}</pre>
								{/if}
							</td>
						</tr>
					{/each}
				{/if}
			</tbody>
		</table>
	</div>

	<!-- Pagination Footer -->
	<div class="flex items-center justify-between text-xs text-[var(--text-muted)]">
		<span class="mono-num">
			Showing {total === 0 ? 0 : offset + 1}–{Math.min(offset + limit, total)} of {total} matching event(s)
		</span>
		<div class="flex items-center gap-2">
			<button
				type="button"
				disabled={offset === 0 || isLoading}
				onclick={() => {
					offset = Math.max(0, offset - limit);
					void loadLogs(false);
				}}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 text-xs disabled:opacity-40"
			>
				← Previous
			</button>
			<button
				type="button"
				disabled={offset + limit >= total || isLoading}
				onclick={() => {
					offset = offset + limit;
					void loadLogs(false);
				}}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 text-xs disabled:opacity-40"
			>
				Next →
			</button>
		</div>
	</div>
</div>
