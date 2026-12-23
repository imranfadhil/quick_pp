<script lang="ts">
	import { untrack } from 'svelte';
	import {
		adminCancelJob,
		adminRunStorageCleanup,
		fetchAdminJobsMonitor,
		postJson,
		type AdminJobItem,
		type AdminJobsOverview
	} from '$lib/api/client';
	import {
		authState,
		type AuditLogItem,
		type AuthUser,
		type InvitationDetails
	} from '$lib/state/auth.svelte';
	import { projectData } from '$lib/state/projectData.svelte';

	let activeTab = $state<'users' | 'projects' | 'audit' | 'jobs'>('users');
	let users = $state<AuthUser[]>([]);
	let auditLogs = $state<AuditLogItem[]>([]);
	let isLoading = $state(false);
	let errorMsg = $state<string | null>(null);
	let successMsg = $state<string | null>(null);

	// Admin Job Queue & Workers monitor state
	let jobsOverview = $state<AdminJobsOverview | null>(null);
	let adminJobs = $state<AdminJobItem[]>([]);
	let jobsStatusFilter = $state<'all' | 'active' | 'failed' | 'completed'>('all');
	let jobsAutoRefresh = $state(true);
	let jobsLastUpdated = $state<number | null>(null);
	let isLoadingJobs = $state(false);
	let isSweepingStorage = $state(false);
	let cancellingJobId = $state<string | null>(null);
	let confirmCancelJobId = $state<string | null>(null);
	let jobsError = $state<string | null>(null);

	// Invite new user state
	let showInviteForm = $state(false);
	let invUsername = $state('');
	let invEmail = $state('');
	let invFullName = $state('');
	let invRole = $state<'user' | 'admin'>('user');
	let invCustomPassword = $state('');
	let invProjectRoles = $state<Record<number, '' | 'viewer' | 'editor' | 'admin'>>({});
	let latestInvitation = $state<InvitationDetails | null>(null);
	let copiedField = $state<string | null>(null);

	// Inline project assignment editor for a specific user
	let editingUserProjects = $state<AuthUser | null>(null);
	let editProjectRoleMap = $state<Record<number, '' | 'viewer' | 'editor' | 'admin'>>({});

	// Personal Account Security & Profile state
	let ownFullName = $state('');
	let isSavingProfile = $state(false);
	let curPassword = $state('');
	let newOwnPassword = $state('');
	let ownTotpCode = $state('');
	let ownError = $state<string | null>(null);
	let ownSuccess = $state<string | null>(null);
	let isSavingOwn = $state(false);

	// Load users, audit logs, and job queue summary whenever UAM modal opens
	$effect(() => {
		if (authState.uamModalOpen && authState.isAdmin) {
			refreshUamData();
		}
	});

	// Poll the admin job queue every 4s while the Job Queue & Workers tab is open
	$effect(() => {
		if (
			!authState.uamModalOpen ||
			!authState.isAdmin ||
			activeTab !== 'jobs' ||
			!jobsAutoRefresh
		) {
			return;
		}
		untrack(() => {
			void loadAdminJobs(true);
		});
		const timer = setInterval(() => {
			void loadAdminJobs(true);
		}, 4000);
		return () => clearInterval(timer);
	});

	// Sync editable profile fields whenever Account modal opens
	$effect(() => {
		if (authState.accountModalOpen) {
			untrack(() => {
				ownFullName = authState.user?.full_name || '';
				ownError = null;
				ownSuccess = null;
			});
		}
	});

	async function loadAdminJobs(silent = false) {
		if (!silent) {
			isLoadingJobs = true;
		}
		try {
			const res = await fetchAdminJobsMonitor({ limit: 150 });
			jobsOverview = res.overview;
			adminJobs = res.jobs;
			jobsLastUpdated = res.generated_at;
			jobsError = null;
		} catch (err: any) {
			jobsError = err?.message || 'Failed to load background job queue status';
		} finally {
			if (!silent) {
				isLoadingJobs = false;
			}
		}
	}

	async function handleAdminCancelJob(job: AdminJobItem) {
		cancellingJobId = job.job_id;
		jobsError = null;
		successMsg = null;
		try {
			await adminCancelJob(job.project_id, job.job_id);
			confirmCancelJobId = null;
			successMsg = `Cancellation requested for job '${job.job_id}'.`;
			await loadAdminJobs(true);
		} catch (err: any) {
			jobsError = err?.message || 'Failed to cancel job';
		} finally {
			cancellingJobId = null;
		}
	}

	async function handleSweepStorage() {
		isSweepingStorage = true;
		jobsError = null;
		successMsg = null;
		try {
			const res = await adminRunStorageCleanup();
			jobsOverview = res.overview;
			const parts = Object.entries(res.summary)
				.filter(([_, count]) => count > 0)
				.map(([k, count]) => `${k.replace(/_/g, ' ')}: ${count}`);
			successMsg =
				res.total_removed > 0
					? `Storage sweep removed ${res.total_removed} stale artifact(s) (${parts.join(', ')}).`
					: 'Storage sweep completed — no expired temp files found.';
			await loadAdminJobs(true);
		} catch (err: any) {
			jobsError = err?.message || 'Failed to sweep stale files';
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
			default:
				return jobType;
		}
	}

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

	async function refreshUamData() {
		isLoading = true;
		errorMsg = null;
		try {
			const [uList, aList] = await Promise.all([
				authState.listUsers(),
				authState.listAuditLogs(75)
			]);
			users = uList;
			auditLogs = aList;
			await loadAdminJobs(true);
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to load UAM data';
		} finally {
			isLoading = false;
		}
	}

	let stats = $derived({
		total: users.length,
		confirmed: users.filter((u) => u.status === 'CONFIRMED' && u.mfa_enabled).length,
		pending: users.filter(
			(u) => u.status === 'FORCE_CHANGE_PASSWORD' || u.status === 'MFA_SETUP_REQUIRED'
		).length,
		disabled: users.filter((u) => !u.is_active || u.status === 'DISABLED').length
	});

	async function handleInviteUser(e: Event) {
		e.preventDefault();
		errorMsg = null;
		successMsg = null;
		isLoading = true;

		const assignments = Object.entries(invProjectRoles)
			.filter(([_, role]) => role === 'viewer' || role === 'editor' || role === 'admin')
			.map(([pid, role]) => ({
				project_id: Number(pid),
				role: role as 'viewer' | 'editor' | 'admin'
			}));

		try {
			const res = await authState.inviteUser({
				username: invUsername.trim(),
				email: invEmail.trim(),
				full_name: invFullName.trim(),
				role: invRole,
				project_assignments: assignments,
				custom_temp_password: invCustomPassword.trim() || undefined
			});
			latestInvitation = res.invitation;
			invUsername = '';
			invEmail = '';
			invFullName = '';
			invRole = 'user';
			invCustomPassword = '';
			invProjectRoles = {};
			showInviteForm = false;
			successMsg = `Invited user '${res.user.username}' successfully.`;
			await refreshUamData();
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to invite user';
		} finally {
			isLoading = false;
		}
	}

	async function handleReinvite(u: AuthUser) {
		errorMsg = null;
		successMsg = null;
		try {
			const res = await authState.reinviteUser(u.user_id);
			latestInvitation = res.invitation;
			successMsg = `Regenerated temporary password and invite link for '${u.username}'.`;
			await refreshUamData();
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to regenerate invitation';
		}
	}

	async function handleResetMfa(u: AuthUser) {
		errorMsg = null;
		successMsg = null;
		try {
			await authState.resetUserMfa(u.user_id);
			successMsg = `Reset MFA for '${u.username}'. They will enroll a new Authenticator QR code on next sign-in.`;
			await refreshUamData();
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to reset MFA';
		}
	}

	async function handleToggleActive(u: AuthUser) {
		errorMsg = null;
		successMsg = null;
		try {
			await authState.updateUser(u.user_id, { is_active: !u.is_active });
			successMsg = `User '${u.username}' ${!u.is_active ? 'enabled' : 'disabled'}.`;
			await refreshUamData();
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to update user status';
		}
	}

	async function handleRoleChange(u: AuthUser, newRole: 'user' | 'admin') {
		errorMsg = null;
		successMsg = null;
		try {
			await authState.updateUser(u.user_id, { role: newRole });
			successMsg = `Updated '${u.username}' global role to '${newRole}'.`;
			await refreshUamData();
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to change user role';
		}
	}

	async function handleDeleteUser(u: AuthUser) {
		errorMsg = null;
		successMsg = null;
		try {
			await authState.deleteUser(u.user_id);
			successMsg = `Deleted user '${u.username}'.`;
			await refreshUamData();
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to delete user';
		}
	}

	function openProjectAssignmentsEditor(u: AuthUser) {
		editingUserProjects = u;
		const map: Record<number, '' | 'viewer' | 'editor' | 'admin'> = {};
		for (const p of projectData.projects) {
			const found = u.project_memberships?.find((m) => m.project_id === p.project_id);
			map[p.project_id] = found ? found.role : '';
		}
		editProjectRoleMap = map;
	}

	async function saveUserProjectAssignments() {
		if (!editingUserProjects) return;
		errorMsg = null;
		const assignments = Object.entries(editProjectRoleMap)
			.filter(([_, role]) => role === 'viewer' || role === 'editor' || role === 'admin')
			.map(([pid, role]) => ({
				project_id: Number(pid),
				role: role as 'viewer' | 'editor' | 'admin'
			}));
		try {
			await authState.updateUser(editingUserProjects.user_id, {
				project_assignments: assignments
			});
			successMsg = `Updated project permissions for '${editingUserProjects.username}'.`;
			editingUserProjects = null;
			await refreshUamData();
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to update project permissions';
		}
	}

	async function copyText(key: string, text: string) {
		try {
			await navigator.clipboard.writeText(text);
			copiedField = key;
			setTimeout(() => (copiedField = null), 2000);
		} catch {
			// Ignore
		}
	}

	async function handleUpdateOwnProfile(e: Event) {
		e.preventDefault();
		ownError = null;
		ownSuccess = null;
		isSavingProfile = true;
		try {
			const res = await authState.updateOwnProfile(ownFullName);
			ownFullName = res.user?.full_name || '';
			ownSuccess = res.message || 'Display name updated successfully.';
		} catch (err: any) {
			ownError = err?.message || 'Failed to update profile';
		} finally {
			isSavingProfile = false;
		}
	}

	async function handleChangeOwnPassword(e: Event) {
		e.preventDefault();
		ownError = null;
		ownSuccess = null;
		isSavingOwn = true;
		try {
			const res = await postJson<{ message: string }>('/quick_pp/auth/change-password', {
				current_password: curPassword,
				new_password: newOwnPassword,
				totp_code: ownTotpCode.replace(/\s+/g, '')
			});
			ownSuccess = res.message || 'Password updated successfully.';
			curPassword = '';
			newOwnPassword = '';
			ownTotpCode = '';
		} catch (err: any) {
			ownError = err?.message || 'Failed to change password';
		} finally {
			isSavingOwn = false;
		}
	}

	function statusBadgeClasses(status: string): string {
		switch (status) {
			case 'CONFIRMED':
				return 'bg-emerald-50 text-emerald-800 border-emerald-200';
			case 'FORCE_CHANGE_PASSWORD':
				return 'bg-amber-50 text-amber-800 border-amber-200';
			case 'MFA_SETUP_REQUIRED':
				return 'bg-blue-50 text-blue-800 border-blue-200';
			case 'DISABLED':
				return 'bg-red-50 text-red-700 border-red-200';
			default:
				return 'bg-slate-100 text-slate-700 border-slate-200';
		}
	}
</script>

<!-- ===================================================================== -->
<!-- 1. ADMIN USER ACCESS MANAGEMENT (UAM) CONSOLE MODAL                   -->
<!-- ===================================================================== -->
{#if authState.uamModalOpen && authState.isAdmin}
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-[1px]"
	>
		<div
			class="flex max-h-[88vh] w-full max-w-5xl flex-col overflow-hidden rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-xl"
		>
			<!-- Modal Header -->
			<div
				class="flex h-11 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4"
			>
				<div class="flex items-center gap-2.5">
					<div
						class="flex h-6 w-6 items-center justify-center rounded-sm bg-[var(--accent-primary)] text-[10px] font-bold text-white"
					>
						UAM
					</div>
					<div>
						<span class="text-xs font-bold text-[var(--text-primary)]">
							User Access Management (UAM) Console
						</span>
						<span class="ml-2 text-[11px] text-[var(--text-muted)]">
							Invite-Only Identity Pool • Mandatory TOTP MFA • Project RBAC
						</span>
					</div>
				</div>

				<div class="flex items-center gap-2">
					{#if authState.smtpConfigured}
						<span
							title="Outbound invitation emails are sent via {authState.smtpHost}"
							class="rounded-xs border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-800"
						>
							✓ SMTP Connected ({authState.smtpHost})
						</span>
					{:else}
						<span
							title="Set SMTP_HOST in .env to enable automatic invitation emails"
							class="rounded-xs border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-800"
						>
							⚠ No SMTP Configured (Manual Credential Share)
						</span>
					{/if}
					<button
						type="button"
						onclick={refreshUamData}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
					>
						↻ Refresh
					</button>
					<button
						type="button"
						onclick={() => (authState.uamModalOpen = false)}
						class="flex h-7 w-7 items-center justify-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-sm font-bold text-[var(--text-secondary)] hover:bg-red-50 hover:text-red-600"
					>
						×
					</button>
				</div>
			</div>

			<!-- Navigation Tabs -->
			<div
				class="flex shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4"
			>
				<div class="flex gap-4">
					<button
						type="button"
						onclick={() => (activeTab = 'users')}
						class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'users'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Users & Invitations ({users.length})
					</button>
					<button
						type="button"
						onclick={() => (activeTab = 'projects')}
						class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab ===
						'projects'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Project Access Matrix ({projectData.projects.length})
					</button>
					<button
						type="button"
						onclick={() => (activeTab = 'audit')}
						class="border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'audit'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						Security Audit Log ({auditLogs.length})
					</button>
					<button
						type="button"
						onclick={() => {
							activeTab = 'jobs';
							void loadAdminJobs(false);
						}}
						class="inline-flex items-center gap-1.5 border-b-2 py-2.5 text-xs font-semibold transition-colors {activeTab === 'jobs'
							? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
							: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						<span>Job Queue & Workers</span>
						{#if activeJobsCount > 0}
							<span class="rounded-xs bg-blue-600 px-1.5 py-0.5 text-[10px] font-bold text-white">
								{activeJobsCount} active
							</span>
						{:else}
							<span class="text-[11px] font-normal text-[var(--text-muted)]">
								({jobsOverview?.counts?.total ?? adminJobs.length})
							</span>
						{/if}
					</button>
				</div>

				{#if activeTab === 'users'}
					<button
						type="button"
						onclick={() => {
							showInviteForm = !showInviteForm;
							latestInvitation = null;
						}}
						class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700"
					>
						{showInviteForm ? 'Close Invite Form' : '+ Invite User'}
					</button>
				{/if}
			</div>

			<!-- Body Content -->
			<div class="min-h-0 flex-1 overflow-y-auto p-4 space-y-3">
				{#if errorMsg}
					<div
						class="flex items-center justify-between rounded-sm border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
					>
						<span>{errorMsg}</span>
						<button type="button" onclick={() => (errorMsg = null)} class="font-bold">×</button>
					</div>
				{/if}

				{#if successMsg}
					<div
						class="flex items-center justify-between rounded-sm border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800"
					>
						<span>{successMsg}</span>
						<button type="button" onclick={() => (successMsg = null)} class="font-bold">×</button>
					</div>
				{/if}

				<!-- Generated Invitation Credentials Card -->
				{#if latestInvitation}
					<div
						class="rounded-sm border border-blue-300 bg-blue-50/70 p-3.5 text-xs text-[var(--text-primary)] shadow-2xs"
					>
						<div class="mb-2 flex items-center justify-between">
							<div class="flex items-center gap-2">
								<span
									class="rounded-xs bg-[var(--accent-primary)] px-1.5 py-0.5 text-[10px] font-bold text-white uppercase"
								>
									New User Invitation Ready
								</span>
								<span class="font-semibold">
									Share these temporary credentials with <span class="mono-num">{latestInvitation.username}</span> ({latestInvitation.email})
								</span>
							</div>
							<button
								type="button"
								onclick={() => (latestInvitation = null)}
								class="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
							>
								Dismiss ×
							</button>
						</div>

						<div class="grid grid-cols-1 gap-2 md:grid-cols-3">
							<div class="rounded-sm border border-blue-200 bg-white p-2">
								<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">
									Username
								</div>
								<div class="mono-num mt-0.5 font-bold">{latestInvitation.username}</div>
							</div>

							<div class="rounded-sm border border-blue-200 bg-white p-2">
								<div class="flex items-center justify-between">
									<span class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">
										Temporary Password
									</span>
									<button
										type="button"
										onclick={() => copyText('pwd', latestInvitation!.temp_password)}
										class="text-[10px] font-semibold text-blue-600 hover:underline"
									>
										{copiedField === 'pwd' ? '✓ Copied' : 'Copy'}
									</button>
								</div>
								<div class="mono-num mt-0.5 font-bold text-blue-900 select-all">
									{latestInvitation.temp_password}
								</div>
							</div>

							<div class="rounded-sm border border-blue-200 bg-white p-2">
								<div class="flex items-center justify-between">
									<span class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">
										Direct Invite Link
									</span>
									<button
										type="button"
										onclick={() => copyText('url', latestInvitation!.invite_url)}
										class="text-[10px] font-semibold text-blue-600 hover:underline"
									>
										{copiedField === 'url' ? '✓ Copied' : 'Copy Link'}
									</button>
								</div>
								<div class="mono-num mt-0.5 truncate text-[11px] text-slate-700 select-all">
									{latestInvitation.invite_url}
								</div>
							</div>
						</div>

						<div class="mt-2.5 flex items-center justify-between text-[11px] text-slate-600">
							{#if latestInvitation.email_sent}
								<span class="font-medium text-emerald-700">✓ {latestInvitation.email_message}</span>
							{:else}
								<span class="rounded-xs border border-amber-300 bg-amber-50 px-2 py-1 text-[11px] font-medium text-amber-900">
									⚠ <strong>No email sent automatically</strong> ({latestInvitation.email_message}) — Please copy and share the Invite Link or Temporary Password manually with the user.
								</span>
							{/if}
							<button
								type="button"
								onclick={() =>
									copyText(
										'bundle',
										`quick_pp Workbench Invitation\nSign-In Link: ${latestInvitation!.invite_url}\nUsername: ${latestInvitation!.username}\nTemporary Password: ${latestInvitation!.temp_password}\n(You will be prompted to set a permanent password and scan an Authenticator MFA QR code on first login.)`
									)}
								class="rounded-sm bg-blue-700 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-800"
							>
								{copiedField === 'bundle' ? '✓ Copied Full Invitation' : 'Copy Full Invitation Message'}
							</button>
						</div>
					</div>
				{/if}

				{#if activeTab === 'users'}
					<!-- KPI Summary Strip -->
					<div class="grid grid-cols-4 gap-2.5">
						<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
							<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">
								Total Accounts
							</div>
							<div class="mono-num mt-0.5 text-base font-bold">{stats.total}</div>
						</div>
						<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
							<div class="text-[10px] font-semibold uppercase text-emerald-700">
								Confirmed & MFA Active
							</div>
							<div class="mono-num mt-0.5 text-base font-bold text-emerald-700">
								{stats.confirmed}
							</div>
						</div>
						<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
							<div class="text-[10px] font-semibold uppercase text-amber-700">
								Pending Onboarding
							</div>
							<div class="mono-num mt-0.5 text-base font-bold text-amber-700">
								{stats.pending}
							</div>
						</div>
						<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
							<div class="text-[10px] font-semibold uppercase text-red-700">
								Disabled Accounts
							</div>
							<div class="mono-num mt-0.5 text-base font-bold text-red-700">
								{stats.disabled}
							</div>
						</div>
					</div>

					<!-- Invite New User Form -->
					{#if showInviteForm}
						<form
							onsubmit={handleInviteUser}
							class="rounded-sm border border-blue-200 bg-[var(--bg-subtle)] p-3.5 space-y-3"
						>
							<div class="flex items-center justify-between border-b border-[var(--border-hairline)] pb-2">
								<span class="text-xs font-bold text-[var(--text-primary)]">
									Invite New User to quick_pp
								</span>
								<span class="text-[11px] text-[var(--text-muted)]">
									Creates user in <span class="mono-num font-semibold">FORCE_CHANGE_PASSWORD</span> state
								</span>
							</div>

							{#if !authState.smtpConfigured}
								<div class="rounded-sm border border-amber-300 bg-amber-50 px-3 py-2 text-[11px] text-amber-900">
									<strong>⚠ Automatic Email Delivery Not Configured (<code class="mono-num">SMTP_HOST</code> is empty):</strong>
									The user account will be created immediately and can sign in using either their <strong>Username</strong> or <strong>Email</strong>, but you will need to manually copy and send them the generated <strong>Direct Invite Link</strong> or <strong>Temporary Password</strong>.
								</div>
							{/if}

							<div class="grid grid-cols-1 gap-3 md:grid-cols-4">
								<label class="block">
									<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
										Username *
									</span>
									<input
										type="text"
										bind:value={invUsername}
										required
										placeholder="e.g. jdoe"
										class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
									/>
								</label>

								<label class="block">
									<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
										Email Address *
									</span>
									<input
										type="email"
										bind:value={invEmail}
										required
										placeholder="jdoe@company.com"
										class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
									/>
								</label>

								<label class="block">
									<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
										Full Name
									</span>
									<input
										type="text"
										bind:value={invFullName}
										placeholder="Jane Doe"
										class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
									/>
								</label>

								<label class="block">
									<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
										Global Role
									</span>
									<select
										bind:value={invRole}
										class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white py-0 pr-6 pl-2 text-xs"
									>
										<option value="user">Standard User (Project-scoped)</option>
										<option value="admin">Global Administrator</option>
									</select>
								</label>
							</div>

							{#if invRole === 'user' && projectData.projects.length > 0}
								<div>
									<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
										Initial Project Access Assignments
									</span>
									<div
										class="grid max-h-28 grid-cols-2 gap-2 overflow-y-auto rounded-sm border border-[var(--border-hairline)] bg-white p-2 md:grid-cols-3"
									>
										{#each projectData.projects as proj (proj.project_id)}
											<div class="flex items-center justify-between gap-2 rounded-xs border border-slate-100 px-2 py-1">
												<span class="truncate text-xs font-medium">{proj.name}</span>
												<select
													bind:value={invProjectRoles[proj.project_id]}
													class="h-6 rounded-xs border border-[var(--border-hairline)] px-1.5 py-0 text-[11px]"
												>
													<option value="">No Access</option>
													<option value="viewer">Viewer</option>
													<option value="editor">Editor</option>
													<option value="admin">Project Admin</option>
												</select>
											</div>
										{/each}
									</div>
								</div>
							{/if}

							<div class="flex items-center justify-end gap-2">
								<button
									type="button"
									onclick={() => (showInviteForm = false)}
									class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-3 text-xs"
								>
									Cancel
								</button>
								<button
									type="submit"
									disabled={isLoading}
									class="h-7 rounded-sm bg-[var(--accent-primary)] px-3.5 text-xs font-semibold text-white hover:bg-blue-700"
								>
									Generate Invitation & Temporary Password
								</button>
							</div>
						</form>
					{/if}

					<!-- Inline User Project Permissions Editor Modal/Card -->
					{#if editingUserProjects}
						<div class="rounded-sm border border-blue-300 bg-blue-50/50 p-3">
							<div class="mb-2 flex items-center justify-between">
								<span class="text-xs font-bold">
									Assign Project Roles for <span class="mono-num text-blue-800">{editingUserProjects.username}</span>
								</span>
								<button
									type="button"
									onclick={() => (editingUserProjects = null)}
									class="text-xs text-[var(--text-muted)]"
								>
									Cancel ×
								</button>
							</div>
							<div class="grid grid-cols-2 gap-2 md:grid-cols-3">
								{#each projectData.projects as proj (proj.project_id)}
									<div class="flex items-center justify-between rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 py-1.5">
										<span class="truncate text-xs font-medium">{proj.name}</span>
										<select
											bind:value={editProjectRoleMap[proj.project_id]}
											class="h-6 rounded-xs border border-[var(--border-hairline)] px-1.5 py-0 text-[11px]"
										>
											<option value="">No Access</option>
											<option value="viewer">Viewer</option>
											<option value="editor">Editor</option>
											<option value="admin">Project Admin</option>
										</select>
									</div>
								{/each}
							</div>
							<div class="mt-2.5 flex justify-end gap-2">
								<button
									type="button"
									onclick={saveUserProjectAssignments}
									class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white"
								>
									Save Project Access
								</button>
							</div>
						</div>
					{/if}

					<!-- Users Table -->
					<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-xs">
							<thead>
								<tr class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]">
									<th class="px-3 py-2">User / Email</th>
									<th class="px-3 py-2">Global Role</th>
									<th class="px-3 py-2">Cognito Status</th>
									<th class="px-3 py-2">Authenticator MFA</th>
									<th class="px-3 py-2">Project Access</th>
									<th class="px-3 py-2">Last Sign-In</th>
									<th class="px-3 py-2 text-right">Admin Actions</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each users as u (u.user_id)}
									<tr class="hover:bg-[var(--bg-subtle)]/60">
										<td class="px-3 py-2">
											<div class="font-semibold text-[var(--text-primary)]">
												{u.username}
												{#if u.full_name}
													<span class="font-normal text-[var(--text-muted)]">({u.full_name})</span>
												{/if}
											</div>
											<div class="text-[11px] text-[var(--text-muted)]">{u.email}</div>
										</td>

										<td class="px-3 py-2">
											<select
												value={u.role}
												disabled={u.user_id === authState.user?.user_id}
												onchange={(e) =>
													handleRoleChange(
														u,
														(e.currentTarget as HTMLSelectElement).value as 'user' | 'admin'
													)}
												class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0 text-[11px] font-semibold"
											>
												<option value="user">USER</option>
												<option value="admin">ADMIN</option>
											</select>
										</td>

										<td class="px-3 py-2">
											<span
												class="inline-block rounded-xs border px-1.5 py-0.5 text-[10px] font-semibold {statusBadgeClasses(
													u.status
												)}"
											>
												{u.status}
											</span>
										</td>

										<td class="px-3 py-2">
											{#if u.mfa_enabled}
												<span
													class="inline-flex items-center gap-1 rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800"
												>
													✓ TOTP Active
												</span>
											{:else}
												<span
													class="inline-flex items-center gap-1 rounded-xs border border-slate-200 bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600"
												>
													○ Pending Setup
												</span>
											{/if}
										</td>

										<td class="px-3 py-2">
											{#if u.role === 'admin'}
												<span class="text-[11px] font-medium text-blue-700">
													All Projects (Global Admin)
												</span>
											{:else}
												<div class="flex items-center gap-1.5">
													<span class="mono-num text-[11px]">
														{u.project_memberships?.length || 0} assigned
													</span>
													<button
														type="button"
														onclick={() => openProjectAssignmentsEditor(u)}
														class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] font-medium text-blue-600 hover:bg-blue-50"
													>
														Configure
													</button>
												</div>
											{/if}
										</td>

										<td class="mono-num px-3 py-2 text-[11px] text-[var(--text-muted)]">
											{u.last_login_at ? u.last_login_at.slice(0, 19).replace('T', ' ') : 'Never'}
										</td>

										<td class="px-3 py-2 text-right">
											<div class="inline-flex items-center gap-1">
												<button
													type="button"
													title="Regenerate Temporary Password & Invite Link"
													onclick={() => handleReinvite(u)}
													class="rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
												>
													Re-Invite
												</button>
												<button
													type="button"
													title="Reset TOTP Authenticator MFA"
													onclick={() => handleResetMfa(u)}
													class="rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-0.5 text-[10px] font-medium text-amber-700 hover:bg-amber-50"
												>
													Reset MFA
												</button>
												{#if u.user_id !== authState.user?.user_id}
													<button
														type="button"
														onclick={() => handleToggleActive(u)}
														class="rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-0.5 text-[10px] font-medium {u.is_active
															? 'text-red-600 hover:bg-red-50'
															: 'text-emerald-700 hover:bg-emerald-50'}"
													>
														{u.is_active ? 'Disable' : 'Enable'}
													</button>
													<button
														type="button"
														onclick={() => handleDeleteUser(u)}
														class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[10px] font-bold text-red-700 hover:bg-red-100"
													>
														Del
													</button>
												{/if}
											</div>
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>

				{:else if activeTab === 'projects'}
					<!-- Project Access Matrix Tab -->
					<div class="rounded-sm border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-xs">
							<thead>
								<tr class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]">
									<th class="px-3 py-2">User</th>
									{#each projectData.projects as proj (proj.project_id)}
										<th class="px-3 py-2">{proj.name}</th>
									{/each}
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each users as u (u.user_id)}
									<tr>
										<td class="px-3 py-2 font-semibold">
											{u.username}
											<span class="ml-1 text-[10px] font-normal text-[var(--text-muted)]">
												({u.role})
											</span>
										</td>
										{#each projectData.projects as proj (proj.project_id)}
											{@const pm = u.project_memberships?.find(
												(m) => m.project_id === proj.project_id
											)}
											<td class="px-3 py-2">
												{#if u.role === 'admin'}
													<span class="rounded-xs bg-blue-50 px-1.5 py-0.5 text-[10px] font-semibold text-blue-700">
														Global Admin
													</span>
												{:else if pm}
													<span class="rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800 uppercase">
														{pm.role}
													</span>
												{:else}
													<span class="text-[11px] text-[var(--text-muted)]">—</span>
												{/if}
											</td>
										{/each}
									</tr>
								{/each}
							</tbody>
						</table>
					</div>

				{:else if activeTab === 'audit'}
					<!-- Security Audit Log Tab -->
					<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-xs">
							<thead>
								<tr class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]">
									<th class="px-3 py-2">Timestamp (UTC)</th>
									<th class="px-3 py-2">Actor</th>
									<th class="px-3 py-2">Event</th>
									<th class="px-3 py-2">Target</th>
									<th class="px-3 py-2">Metadata</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each auditLogs as item (item.log_id)}
									<tr class="hover:bg-[var(--bg-subtle)]/50">
										<td class="mono-num px-3 py-1.5 text-[11px] text-[var(--text-muted)]">
											{item.timestamp ? item.timestamp.slice(0, 19).replace('T', ' ') : ''}
										</td>
										<td class="px-3 py-1.5 font-semibold">{item.username}</td>
										<td class="px-3 py-1.5">
											<span class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] font-bold">
												{item.action}
											</span>
										</td>
										<td class="mono-num px-3 py-1.5 text-[11px] text-[var(--text-secondary)]">
											{item.table_name}#{item.record_id ?? ''}
										</td>
										<td class="mono-num px-3 py-1.5 text-[11px] text-[var(--text-muted)]">
											{JSON.stringify(item.changes || {})}
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>

				{:else if activeTab === 'jobs'}
					<!-- Admin Heavy Job Queue, Worker Health & Storage Hygiene Tab -->
					{#if jobsError}
						<div
							class="flex items-center justify-between rounded-sm border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
						>
							<span>{jobsError}</span>
							<button
								type="button"
								aria-label="Dismiss job queue error"
								onclick={() => (jobsError = null)}
								class="font-bold"
							>
								×
							</button>
						</div>
					{/if}

					<!-- Overview KPI Strip -->
					<div class="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
						<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
							<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">
								Queue Backend
							</div>
							{#if jobsOverview}
								<div class="mt-1 flex items-center gap-1.5">
									<span class="text-sm font-bold text-[var(--text-primary)]">
										{jobsOverview.backend_mode === 'redis' ? 'Redis Worker Queue' : 'Local Thread Pool'}
									</span>
								</div>
								<div class="mt-1 text-[11px]">
									{#if jobsOverview.backend_mode === 'redis'}
										{#if jobsOverview.redis_connected}
											<span class="rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
												✓ Connected
											</span>
										{:else}
											<span
												title={jobsOverview.redis_error || 'Redis connection unavailable'}
												class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[10px] font-semibold text-red-700"
											>
												✕ Unreachable
											</span>
										{/if}
									{:else}
										<span class="text-[var(--text-muted)]">
											Max {jobsOverview.local_max_workers} concurrent thread(s)
										</span>
									{/if}
								</div>
							{:else}
								<div class="mt-1 text-xs text-[var(--text-muted)]">Loading…</div>
							{/if}
						</div>

						<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
							<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">
								Queue Depth & Running
							</div>
							<div class="mt-1 flex items-baseline gap-2">
								<span class="mono-num text-lg font-bold text-[var(--text-primary)]">
									{jobsOverview ? jobsOverview.queue_depth : '—'}
								</span>
								<span class="text-[11px] text-[var(--text-muted)]">queued</span>
								<span class="text-[var(--text-muted)]">•</span>
								<span class="mono-num text-sm font-bold text-blue-700">
									{jobsOverview ? jobsOverview.counts.running : '—'}
								</span>
								<span class="text-[11px] text-[var(--text-muted)]">running</span>
							</div>
							<div class="mt-1 text-[11px] text-[var(--text-muted)]">
								Completed: <span class="mono-num font-semibold text-emerald-700">{jobsOverview?.counts.completed ?? '—'}</span>
								• Failed: <span class="mono-num font-semibold text-red-700">{jobsOverview?.counts.failed ?? '—'}</span>
							</div>
						</div>

						<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
							<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">
								Busy Workers
							</div>
							<div class="mt-1 flex items-baseline gap-1.5">
								<span class="mono-num text-lg font-bold text-[var(--text-primary)]">
									{jobsOverview ? jobsOverview.active_workers.length : '—'}
								</span>
								<span class="text-[11px] text-[var(--text-muted)]">executing</span>
							</div>
							<div class="mt-1 truncate text-[11px] text-[var(--text-muted)]" title={jobsOverview?.active_workers.join(', ') || ''}>
								{#if jobsOverview && jobsOverview.active_workers.length > 0}
									<span class="mono-num">{jobsOverview.active_workers.join(', ')}</span>
								{:else}
									Idle (waiting for tasks)
								{/if}
							</div>
						</div>

						<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
							<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">
								Temp Storage Footprint
							</div>
							<div class="mt-1 flex items-baseline gap-1.5">
								<span class="mono-num text-sm font-bold text-[var(--text-primary)]">
									{formatBytesMb(jobsOverview?.jobs_dir_bytes)}
								</span>
								<span class="text-[10px] text-[var(--text-muted)]">
									/ {formatBytesMb(jobsOverview?.max_disk_bytes)} jobs cap
								</span>
							</div>
							<div class="mt-1 text-[11px] text-[var(--text-muted)]">
								Parquet read cache:
								<span class="mono-num font-semibold text-[var(--text-primary)]">
									{formatBytesMb(jobsOverview?.parquet_cache_bytes)}
								</span>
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
								class="h-7 rounded-sm border px-2 text-[11px] font-medium transition-colors {jobsAutoRefresh
									? 'border-emerald-300 bg-emerald-50 text-emerald-800'
									: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
							>
								{jobsAutoRefresh ? '● Live 4s' : '○ Paused'}
							</button>
							<button
								type="button"
								disabled={isLoadingJobs}
								onclick={() => void loadAdminJobs(false)}
								class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
							>
								{isLoadingJobs ? 'Refreshing…' : '↻ Refresh Queue'}
							</button>
							<button
								type="button"
								disabled={isSweepingStorage}
								onclick={handleSweepStorage}
								class="h-7 rounded-sm border border-amber-300 bg-amber-50 px-2.5 text-[11px] font-semibold text-amber-900 hover:bg-amber-100 disabled:opacity-50"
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
									<th class="px-3 py-2">Task & Job ID</th>
									<th class="px-3 py-2">Project</th>
									<th class="px-3 py-2">Status</th>
									<th class="px-3 py-2">Progress & Stage</th>
									<th class="px-3 py-2">Worker</th>
									<th class="px-3 py-2 text-right">Elapsed</th>
									<th class="px-3 py-2 text-right">Artifact</th>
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
												<div class="font-semibold text-[var(--text-primary)]">
													{formatJobType(job.job_type)}
												</div>
												<div
													class="mono-num text-[10px] text-[var(--text-muted)]"
													title={job.job_id}
												>
													{job.job_id.slice(0, 18)}
												</div>
											</td>
											<td class="px-3 py-2 align-top">
												<div class="font-medium text-[var(--text-primary)]">
													{job.project_name || 'Project'}
												</div>
												<div class="mono-num text-[10px] text-[var(--text-muted)]">
													ID #{job.project_id}
												</div>
											</td>
											<td class="px-3 py-2 align-top">
												{#if job.status === 'running'}
													<span class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[10px] font-bold text-blue-700 uppercase">
														running
													</span>
												{:else if job.status === 'queued'}
													<span class="rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-bold text-amber-800 uppercase">
														queued{job.queue_position ? ` #${job.queue_position}` : ''}
													</span>
												{:else if job.status === 'completed'}
													<span class="rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-bold text-emerald-800 uppercase">
														completed
													</span>
												{:else if job.status === 'failed'}
													<span class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[10px] font-bold text-red-700 uppercase">
														failed
													</span>
												{:else}
													<span class="rounded-xs border border-slate-200 bg-slate-100 px-1.5 py-0.5 text-[10px] font-bold text-slate-600 uppercase">
														cancelled
													</span>
												{/if}
											</td>
											<td class="px-3 py-2 align-top min-w-[200px]">
												<div class="flex items-center gap-2">
													<div class="h-1.5 w-24 overflow-hidden rounded-full bg-slate-200">
														<div
															class="h-full transition-all {job.status === 'failed'
																? 'bg-red-500'
																: job.status === 'completed'
																	? 'bg-emerald-500'
																	: job.status === 'cancelled'
																		? 'bg-slate-400'
																		: 'bg-blue-600'}"
															style="width: {Math.max(0, Math.min(100, job.progress))}%"
														></div>
													</div>
													<span class="mono-num text-[10px] font-semibold text-[var(--text-secondary)]">
														{job.progress}%
													</span>
												</div>
												<div class="mt-0.5 text-[11px] text-[var(--text-secondary)]">
													{job.stage || '—'}
												</div>
												{#if job.error}
													<div
														class="mt-0.5 max-w-xs truncate text-[10px] font-medium text-red-700"
														title={job.error}
													>
														{job.error_code ? `[${job.error_code}] ` : ''}{job.error}
													</div>
												{/if}
											</td>
											<td class="mono-num px-3 py-2 align-top text-[11px] text-[var(--text-secondary)]">
												{job.worker_id || '—'}
												{#if job.heartbeat_at && job.status === 'running'}
													<div class="text-[10px] text-[var(--text-muted)]">
														HB: {formatEpochUtc(job.heartbeat_at)}
													</div>
												{/if}
											</td>
											<td class="mono-num px-3 py-2 align-top text-right text-[11px] text-[var(--text-secondary)]">
												{formatElapsed(job.elapsed_seconds)}
											</td>
											<td class="mono-num px-3 py-2 align-top text-right text-[11px] text-[var(--text-secondary)]">
												{job.artifact_size_bytes != null
													? formatBytesMb(job.artifact_size_bytes)
													: '—'}
											</td>
											<td class="px-3 py-2 align-top text-right">
												{#if job.status === 'queued' || job.status === 'running'}
													{#if confirmCancelJobId === job.job_id}
														<div class="inline-flex items-center gap-1">
															<button
																type="button"
																disabled={cancellingJobId === job.job_id}
																onclick={() => void handleAdminCancelJob(job)}
																class="rounded-xs border border-red-300 bg-red-600 px-2 py-0.5 text-[10px] font-bold text-white hover:bg-red-700 disabled:opacity-50"
															>
																{cancellingJobId === job.job_id ? '…' : 'Confirm'}
															</button>
															<button
																type="button"
																onclick={() => (confirmCancelJobId = null)}
																class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
															>
																Keep
															</button>
														</div>
													{:else}
														<button
															type="button"
															onclick={() => (confirmCancelJobId = job.job_id)}
															class="rounded-xs border border-red-200 bg-red-50 px-2 py-0.5 text-[10px] font-semibold text-red-700 hover:bg-red-100"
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
				{/if}
			</div>
		</div>
	</div>
{/if}

<!-- ===================================================================== -->
<!-- 2. PERSONAL ACCOUNT SECURITY MODAL (Change Own Password & MFA Info)   -->
<!-- ===================================================================== -->
{#if authState.accountModalOpen && authState.user}
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-[1px]"
	>
		<div
			class="w-full max-w-md overflow-hidden rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-xl"
		>
			<div
				class="flex h-10 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4"
			>
				<span class="text-xs font-bold text-[var(--text-primary)]">
					Account Security & Profile
				</span>
				<button
					type="button"
					onclick={() => (authState.accountModalOpen = false)}
					class="text-sm font-bold text-[var(--text-secondary)] hover:text-red-600"
				>
					×
				</button>
			</div>

			<div class="p-4 space-y-3 text-xs">
				<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3 space-y-1">
					<div class="flex items-center justify-between">
						<span class="font-bold text-[var(--text-primary)]">
							{authState.user.username}
							{#if authState.user.full_name}
								<span class="font-normal text-[var(--text-muted)]">({authState.user.full_name})</span>
							{/if}
						</span>
						<span class="rounded-xs bg-blue-100 px-1.5 py-0.5 text-[10px] font-bold text-blue-800 uppercase">
							{authState.user.role}
						</span>
					</div>
					<div class="text-[11px] text-[var(--text-muted)]">{authState.user.email}</div>
					<div class="pt-1 flex items-center gap-2 text-[11px]">
						<span class="text-emerald-700 font-semibold">✓ TOTP MFA Enabled</span>
						<span>•</span>
						<span>Status: {authState.user.status}</span>
					</div>
				</div>

				{#if ownError}
					<div class="rounded-sm border border-red-200 bg-red-50 px-3 py-2 text-[11px] text-red-700">
						{ownError}
					</div>
				{/if}
				{#if ownSuccess}
					<div class="rounded-sm border border-emerald-200 bg-emerald-50 px-3 py-2 text-[11px] text-emerald-800">
						{ownSuccess}
					</div>
				{/if}

				<form
					onsubmit={handleUpdateOwnProfile}
					class="space-y-2 border-b border-[var(--border-hairline)] pb-3"
				>
					<div class="text-xs font-semibold text-[var(--text-primary)]">
						Profile Display Name
					</div>
					<label class="block">
						<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">
							Full Name / Display Name
						</span>
						<div class="flex gap-2">
							<input
								type="text"
								maxlength="255"
								bind:value={ownFullName}
								placeholder="e.g. Dr. Imran Fadhil"
								class="h-7 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs"
							/>
							<button
								type="submit"
								disabled={isSavingProfile ||
									ownFullName.trim() === (authState.user.full_name || '').trim()}
								class="h-7 shrink-0 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white disabled:opacity-50"
							>
								{isSavingProfile ? 'Saving...' : 'Save Name'}
							</button>
						</div>
					</label>
				</form>

				<form onsubmit={handleChangeOwnPassword} class="space-y-2.5">
					<div class="text-xs font-semibold text-[var(--text-primary)]">
						Change Permanent Password
					</div>
					<label class="block">
						<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Current Password</span>
						<input
							type="password"
							bind:value={curPassword}
							required
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] px-2 text-xs"
						/>
					</label>
					<label class="block">
						<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">New Password</span>
						<input
							type="password"
							bind:value={newOwnPassword}
							required
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] px-2 text-xs"
						/>
					</label>
					<label class="block">
						<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">
							6-Digit Authenticator Code
						</span>
						<input
							type="text"
							inputmode="numeric"
							maxlength="6"
							bind:value={ownTotpCode}
							required
							placeholder="000000"
							class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] px-2 text-xs font-bold tracking-widest"
						/>
					</label>

					<div class="flex justify-end gap-2 pt-1">
						<button
							type="button"
							onclick={() => (authState.accountModalOpen = false)}
							class="h-7 rounded-sm border border-[var(--border-hairline)] px-3 text-xs"
						>
							Close
						</button>
						<button
							type="submit"
							disabled={isSavingOwn}
							class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white"
						>
							{isSavingOwn ? 'Updating...' : 'Update Password'}
						</button>
					</div>
				</form>
			</div>
		</div>
	</div>
{/if}
