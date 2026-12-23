<script lang="ts">
	import { untrack } from 'svelte';
	import {
		adminCancelJob,
		adminRunStorageCleanup,
		fetchAdminJobsMonitor,
		type AdminJobItem,
		type AdminJobsOverview
	} from '$lib/api/client';
	import { adminCancelUserJobs } from '$lib/api/adminClient';

	let {
		isActive = false,
		onSuccess,
		onError
	}: {
		isActive: boolean;
		onSuccess: (msg: string | null) => void;
		onError: (msg: string | null) => void;
	} = $props();

	let jobsOverview = $state<AdminJobsOverview | null>(null);
	let adminJobs = $state<AdminJobItem[]>([]);
	let jobsStatusFilter = $state<'all' | 'active' | 'failed' | 'completed'>('all');
	let jobsAutoRefresh = $state(true);
	let jobsLastUpdated = $state<number | null>(null);
	let isLoadingJobs = $state(false);
	let isSweepingStorage = $state(false);
	let cancellingJobId = $state<string | null>(null);
	let confirmCancelJobId = $state<string | null>(null);

	let activeJobsCount = $derived(
		(jobsOverview?.counts?.queued ?? 0) + (jobsOverview?.counts?.running ?? 0)
	);

	let filteredAdminJobs = $derived.by(() => {
		if (jobsStatusFilter === 'active') {
			return adminJobs.filter((j) => j.status === 'queued' || j.status === 'running');
		}
		if (jobsStatusFilter === 'failed') {
			return adminJobs.filter((j) => j.status === 'failed' || j.status === 'cancelled');
		}
		if (jobsStatusFilter === 'completed') {
			return adminJobs.filter((j) => j.status === 'completed');
		}
		return adminJobs;
	});

	$effect(() => {
		if (!isActive) return;
		untrack(() => {
			void loadAdminJobs(false);
		});
		if (!jobsAutoRefresh) return;
		const timer = setInterval(() => {
			void loadAdminJobs(true);
		}, 4000);
		return () => clearInterval(timer);
	});

	async function loadAdminJobs(silent = false) {
		if (!silent) isLoadingJobs = true;
		try {
			const res = await fetchAdminJobsMonitor({ limit: 150 });
			jobsOverview = res.overview;
			adminJobs = res.jobs;
			jobsLastUpdated = res.generated_at;
		} catch (err: any) {
			onError(err?.message || 'Failed to load background job queue status');
		} finally {
			if (!silent) isLoadingJobs = false;
		}
	}

	async function handleAdminCancelJob(job: AdminJobItem) {
		cancellingJobId = job.job_id;
		onError(null);
		onSuccess(null);
		try {
			await adminCancelJob(job.project_id, job.job_id);
			confirmCancelJobId = null;
			onSuccess(`Cancellation requested for job '${job.job_id}'.`);
			await loadAdminJobs(true);
		} catch (err: any) {
			onError(err?.message || 'Failed to cancel job');
		} finally {
			cancellingJobId = null;
		}
	}

	async function handleCancelAllForUser(userId: number, username: string) {
		onError(null);
		onSuccess(null);
		try {
			const res = await adminCancelUserJobs(userId);
			onSuccess(`Cancelled ${res.cancelled_count} active job(s) submitted by '${username}'.`);
			await loadAdminJobs(true);
		} catch (err: any) {
			onError(err?.message || 'Failed to cancel user jobs');
		}
	}

	async function handleSweepStorage() {
		isSweepingStorage = true;
		onError(null);
		onSuccess(null);
		try {
			const res = await adminRunStorageCleanup();
			jobsOverview = res.overview;
			const parts = Object.entries(res.summary)
				.filter(([_, count]) => count > 0)
				.map(([k, count]) => `${k.replace(/_/g, ' ')}: ${count}`);
			onSuccess(
				res.total_removed > 0
					? `Storage sweep removed ${res.total_removed} stale artifact(s) (${parts.join(', ')}).`
					: 'Storage sweep completed — no expired temp files found.'
			);
			await loadAdminJobs(true);
		} catch (err: any) {
			onError(err?.message || 'Failed to sweep stale files');
		} finally {
			isSweepingStorage = false;
		}
	}

	function formatBytesMb(bytes: number | null | undefined): string {
		if (bytes == null || !Number.isFinite(bytes)) return '—';
		const mb = bytes / (1024 * 1024);
		if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GiB`;
		if (mb >= 10) return `${mb.toFixed(1)} MB`;
		return `${mb.toFixed(2)} MB`;
	}

	function formatElapsed(seconds: number | null | undefined): string {
		if (seconds == null || !Number.isFinite(seconds)) return '—';
		if (seconds < 60) return `${seconds.toFixed(1)} s`;
		const mins = Math.floor(seconds / 60);
		const rem = Math.round(seconds % 60);
		if (mins < 60) return `${mins}m ${rem}s`;
		const hrs = Math.floor(mins / 60);
		return `${hrs}h ${mins % 60}m`;
	}

	function formatEpochUtc(ts: number | null | undefined): string {
		if (ts == null || !Number.isFinite(ts)) return '—';
		try {
			return new Date(ts * 1000).toISOString().slice(11, 19) + ' UTC';
		} catch {
			return '—';
		}
	}

	function formatJobType(jobType: string): string {
		switch (jobType) {
			case 'export_deliverables':
				return 'Deliverables Export (.zip)';
			case 'export_preflight':
				return 'Export Pre-Flight';
			case 'import_handover':
				return 'Handover Import (.zip)';
			case 'multi_well_shf_compute':
				return 'Multi-Well SHF Fit';
			case 'multi_well_optimize_fwl':
				return 'Multi-Well FWL Optim';
			case 'multi_well_ml_train':
				return 'Multi-Well PIML Train';
			case 'report_generate':
				return 'CPI / FDP Report';
			case 'cohort_provision_projects':
				return 'Cohort Template Provisioning';
			case 'cohort_batch_export':
				return 'Cohort Grading Bundle (.zip)';
			default:
				return jobType;
		}
	}
</script>

<div class="space-y-3">
	<!-- Overview KPI Strip -->
	<div class="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
			<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">Queue Backend</div>
			{#if jobsOverview}
				<div class="mt-1 text-sm font-bold text-[var(--text-primary)]">
					{jobsOverview.backend_mode === 'redis' ? 'Redis Worker Queue' : 'Local Thread Pool'}
				</div>
				<div class="mt-1 text-[11px]">
					{#if jobsOverview.backend_mode === 'redis'}
						{#if jobsOverview.redis_connected}
							<span class="rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
								✓ Connected
							</span>
						{:else}
							<span
								title={jobsOverview.redis_error || 'Redis unavailable'}
								class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[10px] font-semibold text-red-700"
							>
								✕ Unreachable
							</span>
						{/if}
					{:else}
						<span class="text-[var(--text-muted)]">Max {jobsOverview.local_max_workers} threads</span>
					{/if}
				</div>
			{:else}
				<div class="mt-1 text-xs text-[var(--text-muted)]">Loading…</div>
			{/if}
		</div>

		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
			<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">Queue Depth &amp; Running</div>
			<div class="mt-1 flex items-baseline gap-2">
				<span class="mono-num text-lg font-bold">{jobsOverview ? jobsOverview.queue_depth : '—'}</span>
				<span class="text-[11px] text-[var(--text-muted)]">queued</span>
				<span class="text-[var(--text-muted)]">•</span>
				<span class="mono-num text-sm font-bold text-blue-700">{jobsOverview ? jobsOverview.counts.running : '—'}</span>
				<span class="text-[11px] text-[var(--text-muted)]">running</span>
			</div>
			<div class="mt-1 text-[11px] text-[var(--text-muted)]">
				Completed: <span class="mono-num font-semibold text-emerald-700">{jobsOverview?.counts.completed ?? '—'}</span>
				• Failed: <span class="mono-num font-semibold text-red-700">{jobsOverview?.counts.failed ?? '—'}</span>
			</div>
		</div>

		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
			<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">Busy Workers</div>
			<div class="mt-1 flex items-baseline gap-1.5">
				<span class="mono-num text-lg font-bold">{jobsOverview ? jobsOverview.active_workers.length : '—'}</span>
				<span class="text-[11px] text-[var(--text-muted)]">executing</span>
			</div>
			<div class="mt-1 truncate text-[11px] text-[var(--text-muted)]" title={jobsOverview?.active_workers.join(', ') || ''}>
				{jobsOverview && jobsOverview.active_workers.length > 0
					? jobsOverview.active_workers.join(', ')
					: 'Idle (waiting for tasks)'}
			</div>
		</div>

		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
			<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">Temp Storage Footprint</div>
			<div class="mt-1 flex items-baseline gap-1.5">
				<span class="mono-num text-sm font-bold">{formatBytesMb(jobsOverview?.jobs_dir_bytes)}</span>
				<span class="text-[10px] text-[var(--text-muted)]">/ {formatBytesMb(jobsOverview?.max_disk_bytes)} cap</span>
			</div>
			<div class="mt-1 text-[11px] text-[var(--text-muted)]">
				Parquet cache: <span class="mono-num font-semibold text-[var(--text-primary)]">{formatBytesMb(jobsOverview?.parquet_cache_bytes)}</span>
			</div>
		</div>
	</div>

	<!-- Filter & Maintenance Controls -->
	<div class="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
		<div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter jobs by status">
			{#each [
				{ id: 'all', label: `All (${jobsOverview?.counts.total ?? adminJobs.length})` },
				{ id: 'active', label: `Active (${activeJobsCount})` },
				{
					id: 'failed',
					label: `Failed / Cancelled (${(jobsOverview?.counts.failed ?? 0) + (jobsOverview?.counts.cancelled ?? 0)})`
				},
				{ id: 'completed', label: `Completed (${jobsOverview?.counts.completed ?? 0})` }
			] as pill (pill.id)}
				<button
					type="button"
					onclick={() =>
						(jobsStatusFilter = pill.id as 'all' | 'active' | 'failed' | 'completed')}
					class="rounded-xs border px-2 py-1 text-[11px] font-semibold transition-colors {jobsStatusFilter ===
					pill.id
						? 'border-[var(--accent-primary)] bg-blue-50 text-[var(--accent-primary)]'
						: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
				>
					{pill.label}
				</button>
			{/each}
		</div>

		<div class="flex flex-wrap items-center gap-2">
			<span class="mono-num text-[10px] text-[var(--text-muted)]">
				Updated: {formatEpochUtc(jobsLastUpdated)}
			</span>
			<button
				type="button"
				aria-pressed={jobsAutoRefresh}
				onclick={() => (jobsAutoRefresh = !jobsAutoRefresh)}
				class="h-7 rounded-sm border px-2 text-[11px] font-medium {jobsAutoRefresh
					? 'border-emerald-300 bg-emerald-50 text-emerald-800'
					: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)]'}"
			>
				{jobsAutoRefresh ? '● Live 4s' : '○ Paused'}
			</button>
			<button
				type="button"
				disabled={isLoadingJobs}
				onclick={() => void loadAdminJobs(false)}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
			>
				{isLoadingJobs ? 'Refreshing…' : '↻ Refresh Queue'}
			</button>
			<button
				type="button"
				disabled={isSweepingStorage}
				onclick={handleSweepStorage}
				class="h-7 rounded-sm border border-amber-300 bg-amber-50 px-2.5 text-[11px] font-semibold text-amber-900 hover:bg-amber-100"
			>
				{isSweepingStorage ? 'Sweeping…' : 'Sweep Stale Files'}
			</button>
		</div>
	</div>

	<!-- Jobs Table -->
	<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
		<table class="w-full border-collapse text-left text-xs">
			<thead>
				<tr class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]">
					<th class="px-3 py-2">Task &amp; Job ID</th>
					<th class="px-3 py-2">Project</th>
					<th class="px-3 py-2">Submitted By</th>
					<th class="px-3 py-2">Status</th>
					<th class="px-3 py-2">Progress &amp; Stage</th>
					<th class="px-3 py-2">Worker</th>
					<th class="px-3 py-2 text-right">Elapsed</th>
					<th class="px-3 py-2 text-right">Action</th>
				</tr>
			</thead>
			<tbody class="divide-y divide-[var(--border-hairline)]">
				{#if filteredAdminJobs.length === 0}
					<tr>
						<td colspan="8" class="px-4 py-8 text-center text-xs text-[var(--text-muted)]">
							No background jobs match this filter in the current retention window.
						</td>
					</tr>
				{:else}
					{#each filteredAdminJobs as job (job.job_id)}
						<tr class="hover:bg-[var(--bg-subtle)]/50">
							<td class="px-3 py-2 align-top">
								<div class="font-semibold">{formatJobType(job.job_type)}</div>
								<div class="mono-num text-[10px] text-[var(--text-muted)]" title={job.job_id}>
									{job.job_id.slice(0, 18)}
								</div>
							</td>
							<td class="px-3 py-2 align-top">
								<div class="font-medium">{job.project_name || 'Project'}</div>
								<div class="mono-num text-[10px] text-[var(--text-muted)]">ID #{job.project_id}</div>
							</td>
							<td class="px-3 py-2 align-top text-[11px]">
								<div>{job.submitted_by_username || '—'}</div>
								{#if job.submitted_by_user_id && (job.status === 'queued' || job.status === 'running')}
									<button
										type="button"
										onclick={() =>
											void handleCancelAllForUser(
												job.submitted_by_user_id!,
												job.submitted_by_username || `User #${job.submitted_by_user_id}`
											)}
										class="mt-0.5 text-[10px] font-semibold text-red-600 hover:underline"
									>
										Cancel user's jobs
									</button>
								{/if}
							</td>
							<td class="px-3 py-2 align-top">
								<span class="rounded-xs border px-1.5 py-0.5 text-[10px] font-bold uppercase {job.status === 'running'
									? 'border-blue-200 bg-blue-50 text-blue-700'
									: job.status === 'queued'
										? 'border-amber-200 bg-amber-50 text-amber-800'
										: job.status === 'completed'
											? 'border-emerald-200 bg-emerald-50 text-emerald-800'
											: job.status === 'failed'
												? 'border-red-200 bg-red-50 text-red-700'
												: 'border-slate-200 bg-slate-100 text-slate-600'}">
									{job.status}{job.status === 'queued' && job.queue_position ? ` #${job.queue_position}` : ''}
								</span>
							</td>
							<td class="min-w-[180px] px-3 py-2 align-top">
								<div class="flex items-center gap-2">
									<div class="h-1.5 w-20 overflow-hidden rounded-full bg-slate-200">
										<div
											class="h-full {job.status === 'failed'
												? 'bg-red-500'
												: job.status === 'completed'
													? 'bg-emerald-500'
													: 'bg-blue-600'}"
											style="width: {Math.max(0, Math.min(100, job.progress))}%"
										></div>
									</div>
									<span class="mono-num text-[10px] font-semibold">{job.progress}%</span>
								</div>
								<div class="mt-0.5 text-[11px] text-[var(--text-secondary)]">{job.stage || '—'}</div>
								{#if job.error}
									<div class="mt-0.5 max-w-xs truncate text-[10px] font-medium text-red-700" title={job.error}>
										{job.error_code ? `[${job.error_code}] ` : ''}{job.error}
									</div>
								{/if}
							</td>
							<td class="mono-num px-3 py-2 align-top text-[11px] text-[var(--text-secondary)]">
								{job.worker_id || '—'}
							</td>
							<td class="mono-num px-3 py-2 align-top text-right text-[11px] text-[var(--text-secondary)]">
								{formatElapsed(job.elapsed_seconds)}
							</td>
							<td class="px-3 py-2 align-top text-right">
								{#if job.status === 'queued' || job.status === 'running'}
									{#if confirmCancelJobId === job.job_id}
										<div class="inline-flex items-center gap-1">
											<button
												type="button"
												disabled={cancellingJobId === job.job_id}
												onclick={() => void handleAdminCancelJob(job)}
												class="rounded-xs bg-red-600 px-2 py-0.5 text-[10px] font-bold text-white"
											>
												Confirm
											</button>
											<button
												type="button"
												onclick={() => (confirmCancelJobId = null)}
												class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px]"
											>
												Keep
											</button>
										</div>
									{:else}
										<button
											type="button"
											onclick={() => (confirmCancelJobId = job.job_id)}
											class="rounded-xs border border-red-200 bg-red-50 px-2 py-0.5 text-[10px] font-semibold text-red-700"
										>
											Cancel
										</button>
									{/if}
								{:else}
									<span class="text-[10px] text-[var(--text-muted)]">—</span>
								{/if}
							</td>
						</tr>
					{/each}
				{/if}
			</tbody>
		</table>
	</div>
</div>
