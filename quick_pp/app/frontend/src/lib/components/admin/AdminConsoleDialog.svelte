<script lang="ts">
	import {
		fetchAdminLabHealth,
		fetchAdminProjects,
		fetchCohorts,
		type AdminLabHealth,
		type AdminProjectSummary,
		type CohortSummary
	} from '$lib/api/adminClient';
	import { authState, type AuthUser } from '$lib/state/auth.svelte';
	import AdminAuditTab from './AdminAuditTab.svelte';
	import AdminCohortsTab from './AdminCohortsTab.svelte';
	import AdminJobsTab from './AdminJobsTab.svelte';
	import AdminProjectsTab from './AdminProjectsTab.svelte';
	import AdminSettingsTab from './AdminSettingsTab.svelte';
	import AdminUsersTab from './AdminUsersTab.svelte';

	type TabId = 'users' | 'projects' | 'cohorts' | 'audit' | 'jobs' | 'settings';

	let activeTab = $state<TabId>('users');
	let users = $state<AuthUser[]>([]);
	let projects = $state<AdminProjectSummary[]>([]);
	let cohorts = $state<CohortSummary[]>([]);
	let labHealth = $state<AdminLabHealth | null>(null);
	let isLoading = $state(false);
	let errorMsg = $state<string | null>(null);
	let successMsg = $state<string | null>(null);

	let isGlobalAdmin = $derived(authState.isAdmin);

	$effect(() => {
		if (authState.uamModalOpen && authState.canManageAdminConsole) {
			if (!isGlobalAdmin && !['projects', 'cohorts'].includes(activeTab)) {
				activeTab = 'cohorts';
			}
			void refreshAdminData();
		}
	});

	function handleKeydown(e: KeyboardEvent) {
		if (e.key === 'Escape' && authState.uamModalOpen) {
			authState.uamModalOpen = false;
		}
	}

	async function refreshAdminData() {
		isLoading = true;
		errorMsg = null;
		try {
			const tasks: Promise<any>[] = [
				fetchAdminProjects().then((p) => (projects = p)),
				fetchCohorts(true).then((c) => (cohorts = c))
			];
			if (isGlobalAdmin) {
				tasks.push(
					authState.listUsers().then((u) => (users = u)),
					fetchAdminLabHealth()
						.then((h) => (labHealth = h))
						.catch(() => {
							// Non-fatal if health endpoint is unavailable
						})
				);
			}
			await Promise.all(tasks);
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to load admin console data';
		} finally {
			isLoading = false;
		}
	}

	function formatStorageMb(bytes: number | null | undefined): string {
		if (bytes == null || !Number.isFinite(bytes)) return '—';
		const mb = bytes / (1024 * 1024);
		if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GiB`;
		return `${mb.toFixed(1)} MB`;
	}
</script>

<svelte:window onkeydown={handleKeydown} />

{#if authState.uamModalOpen && authState.canManageAdminConsole}
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-3 backdrop-blur-[1px]"
	>
		<div
			role="dialog"
			aria-modal="true"
			aria-labelledby="admin-console-dialog-title"
			class="flex max-h-[92vh] w-full max-w-7xl flex-col overflow-hidden rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-xl"
		>
			<!-- Modal Header -->
			<div
				class="flex h-11 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4"
			>
				<div class="flex items-center gap-2.5">
					<div
						class="flex h-6 w-6 items-center justify-center rounded-sm bg-[var(--accent-primary)] text-[10px] font-bold text-white"
					>
						{isGlobalAdmin ? 'ADM' : 'LAB'}
					</div>
					<div>
						<h2 id="admin-console-dialog-title" class="text-xs font-bold text-[var(--text-primary)]">
							{isGlobalAdmin
								? 'Admin Console — Access, Projects & University Lab Governance'
								: 'Instructor / TA Lab Administration Console'}
						</h2>
					</div>
				</div>

				<div class="flex items-center gap-2">
					{#if isGlobalAdmin}
						{#if authState.smtpConfigured}
							<span
								title="Outbound invitation emails via {authState.smtpHost}"
								class="hidden rounded-xs border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-800 sm:inline"
							>
								✓ SMTP ({authState.smtpHost})
							</span>
						{:else}
							<span
								title="Configure SMTP_HOST in .env for automatic email delivery"
								class="hidden rounded-xs border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-800 sm:inline"
							>
								⚠ Manual Invite Share
							</span>
						{/if}
					{/if}
					<button
						type="button"
						disabled={isLoading}
						onclick={() => void refreshAdminData()}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
					>
						{isLoading ? 'Syncing…' : '↻ Refresh'}
					</button>
					<button
						type="button"
						aria-label="Close admin console"
						onclick={() => (authState.uamModalOpen = false)}
						class="flex h-7 w-7 items-center justify-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-sm font-bold text-[var(--text-secondary)] hover:bg-red-50 hover:text-red-600"
					>
						×
					</button>
				</div>
			</div>

			<!-- Live Lab Capacity & Health Strip (Global Admin) -->
			{#if isGlobalAdmin && labHealth}
				<div
					class="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-slate-50 px-4 py-1.5 text-[11px]"
				>
					<div class="flex flex-wrap items-center gap-3">
						<span>
							Active (15m): <strong class="mono-num text-emerald-700">{labHealth.active_users_15m}</strong>
							<span class="text-[var(--text-muted)]">/ {labHealth.total_users}</span>
						</span>
						{#if labHealth.locked_out_users > 0}
							<span class="rounded-xs bg-red-100 px-1.5 py-0.5 text-[10px] font-bold text-red-800">
								{labHealth.locked_out_users} locked out
							</span>
						{/if}
						<span>
							Projects: <strong class="mono-num">{labHealth.total_projects}</strong>
							<span class="text-[var(--text-muted)]">
								({labHealth.template_projects} tpl, {labHealth.locked_projects} frozen)
							</span>
						</span>
						<span>
							Cohorts: <strong class="mono-num">{labHealth.active_cohorts}</strong>
						</span>
						<span>
							Queue: <strong class="mono-num">{labHealth.jobs_queue_depth}</strong> queued •
							<strong class="mono-num text-blue-700">{labHealth.jobs_running}</strong> running
						</span>
					</div>
					<div class="mono-num text-[10px] text-[var(--text-muted)]">
						DB: {labHealth.db_dialect}
						{#if labHealth.db_pool_size != null}
							({labHealth.db_pool_checked_out ?? 0}/{labHealth.db_pool_size} pool)
						{/if}
						• Parquet: {formatStorageMb(labHealth.parquet_cache_bytes)} • Jobs: {formatStorageMb(labHealth.jobs_dir_bytes)}
					</div>
				</div>
			{/if}

			<!-- Navigation Tabs -->
			<div
				role="tablist"
				aria-label="Admin console sections"
				class="flex shrink-0 flex-wrap items-center gap-4 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4"
			>
				{#if isGlobalAdmin}
					<button
						type="button"
						role="tab"
						aria-selected={activeTab === 'users'}
						onclick={() => (activeTab = 'users')}
						class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'users'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Users &amp; Security ({users.length})
					</button>
				{/if}
				<button
					type="button"
					role="tab"
					aria-selected={activeTab === 'projects'}
					onclick={() => (activeTab = 'projects')}
					class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'projects'
						? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
						: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Projects &amp; Access ({projects.length})
				</button>
				<button
					type="button"
					role="tab"
					aria-selected={activeTab === 'cohorts'}
					onclick={() => (activeTab = 'cohorts')}
					class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'cohorts'
						? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
						: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Cohorts &amp; Lab ({cohorts.length})
				</button>
				{#if isGlobalAdmin}
					<button
						type="button"
						role="tab"
						aria-selected={activeTab === 'audit'}
						onclick={() => (activeTab = 'audit')}
						class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'audit'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Audit Log
					</button>
					<button
						type="button"
						role="tab"
						aria-selected={activeTab === 'jobs'}
						onclick={() => (activeTab = 'jobs')}
						class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'jobs'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Job Queue &amp; Workers
					</button>
					<button
						type="button"
						role="tab"
						aria-selected={activeTab === 'settings'}
						onclick={() => (activeTab = 'settings')}
						class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'settings'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Lab Policies &amp; Settings
					</button>
				{/if}
			</div>

			<!-- Body Content -->
			<div class="min-h-0 flex-1 space-y-3 overflow-y-auto p-4">
				{#if errorMsg}
					<div
						class="flex items-center justify-between rounded-sm border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
					>
						<span>{errorMsg}</span>
						<button
							type="button"
							aria-label="Dismiss error message"
							onclick={() => (errorMsg = null)}
							class="font-bold"
						>
							×
						</button>
					</div>
				{/if}

				{#if successMsg}
					<div
						class="flex items-center justify-between rounded-sm border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800"
					>
						<span>{successMsg}</span>
						<button
							type="button"
							aria-label="Dismiss success message"
							onclick={() => (successMsg = null)}
							class="font-bold"
						>
							×
						</button>
					</div>
				{/if}

				{#if activeTab === 'users' && isGlobalAdmin}
					<AdminUsersTab
						{users}
						{projects}
						{cohorts}
						onRefresh={refreshAdminData}
						onError={(m) => (errorMsg = m)}
						onSuccess={(m) => (successMsg = m)}
					/>
				{:else if activeTab === 'projects'}
					<AdminProjectsTab
						{projects}
						{users}
						{cohorts}
						{isGlobalAdmin}
						onRefresh={refreshAdminData}
						onError={(m) => (errorMsg = m)}
						onSuccess={(m) => (successMsg = m)}
					/>
				{:else if activeTab === 'cohorts'}
					<AdminCohortsTab
						{cohorts}
						{projects}
						{users}
						{isGlobalAdmin}
						onRefresh={refreshAdminData}
						onError={(m) => (errorMsg = m)}
						onSuccess={(m) => (successMsg = m)}
					/>
				{:else if activeTab === 'audit' && isGlobalAdmin}
					<AdminAuditTab onError={(m) => (errorMsg = m)} />
				{:else if activeTab === 'jobs' && isGlobalAdmin}
					<AdminJobsTab
						isActive={authState.uamModalOpen && activeTab === 'jobs'}
						onError={(m) => (errorMsg = m)}
						onSuccess={(m) => (successMsg = m)}
					/>
				{:else if activeTab === 'settings' && isGlobalAdmin}
					<AdminSettingsTab
						onError={(m) => (errorMsg = m)}
						onSuccess={(m) => (successMsg = m)}
					/>
				{/if}
			</div>
		</div>
	</div>
{/if}
