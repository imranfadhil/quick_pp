<script lang="ts">
	import {
		adminRevokeUserInvite,
		adminRevokeUserSessions,
		adminUnlockUser,
		type AdminProjectSummary,
		type CohortSummary
	} from '$lib/api/adminClient';
	import {
		authState,
		type AuthUser,
		type InvitationDetails
	} from '$lib/state/auth.svelte';

	let {
		users = [],
		projects = [],
		cohorts = [],
		onRefresh,
		onError,
		onSuccess
	}: {
		users: AuthUser[];
		projects: AdminProjectSummary[];
		cohorts: CohortSummary[];
		onRefresh: () => Promise<void>;
		onError: (msg: string | null) => void;
		onSuccess: (msg: string | null) => void;
	} = $props();

	let searchQuery = $state('');
	let roleFilter = $state<'all' | 'admin' | 'user'>('all');
	let statusFilter = $state<
		'all' | 'CONFIRMED' | 'PENDING' | 'DISABLED' | 'LOCKED_OUT'
	>('all');
	let cohortFilter = $state<string>('all');

	let isSubmitting = $state(false);
	let showInviteForm = $state(false);
	let invUsername = $state('');
	let invEmail = $state('');
	let invFullName = $state('');
	let invRole = $state<'user' | 'admin'>('user');
	let invMfaMode = $state<'inherit' | 'required' | 'optional'>('inherit');
	let invExpiresAt = $state('');
	let invCustomPassword = $state('');
	let invProjectRoles = $state<Record<number, '' | 'viewer' | 'editor' | 'admin'>>({});
	let latestInvitation = $state<InvitationDetails | null>(null);
	let copiedField = $state<string | null>(null);

	// Inline profile & policy editor
	let editingProfileUser = $state<AuthUser | null>(null);
	let editFullName = $state('');
	let editEmail = $state('');
	let editMfaMode = $state<'inherit' | 'required' | 'optional'>('inherit');
	let editExpiresAt = $state('');

	// Inline project permissions editor
	let editingUserProjects = $state<AuthUser | null>(null);
	let editProjectRoleMap = $state<Record<number, '' | 'viewer' | 'editor' | 'admin'>>({});

	// Inline confirmation state for sensitive / destructive actions
	let pendingAction = $state<{
		userId: number;
		kind: 'reinvite' | 'reset_mfa' | 'toggle_active' | 'delete' | 'revoke_sessions' | 'revoke_invite';
	} | null>(null);

	let stats = $derived({
		total: users.length,
		confirmed: users.filter((u) => u.status === 'CONFIRMED' && u.is_active).length,
		pending: users.filter(
			(u) => u.status === 'FORCE_CHANGE_PASSWORD' || u.status === 'MFA_SETUP_REQUIRED'
		).length,
		lockedOrDisabled: users.filter((u) => !u.is_active || u.status === 'DISABLED' || u.is_locked_out)
			.length
	});

	let filteredUsers = $derived.by(() => {
		const q = searchQuery.trim().toLowerCase();
		return users.filter((u) => {
			if (q) {
				const hay = `${u.username} ${u.full_name || ''} ${u.email}`.toLowerCase();
				if (!hay.includes(q)) return false;
			}
			if (roleFilter !== 'all' && u.role !== roleFilter) return false;
			if (statusFilter === 'CONFIRMED' && u.status !== 'CONFIRMED') return false;
			if (
				statusFilter === 'PENDING' &&
				u.status !== 'FORCE_CHANGE_PASSWORD' &&
				u.status !== 'MFA_SETUP_REQUIRED'
			) {
				return false;
			}
			if (statusFilter === 'DISABLED' && u.is_active && u.status !== 'DISABLED') return false;
			if (statusFilter === 'LOCKED_OUT' && !u.is_locked_out) return false;
			if (cohortFilter !== 'all') {
				const cid = Number(cohortFilter);
				const inCohort = (u.cohort_memberships || []).some((c) => c.cohort_id === cid);
				if (!inCohort) return false;
			}
			return true;
		});
	});

	async function copyText(key: string, text: string) {
		try {
			await navigator.clipboard.writeText(text);
			copiedField = key;
			setTimeout(() => {
				if (copiedField === key) copiedField = null;
			}, 2000);
		} catch {
			// Ignore clipboard permission errors
		}
	}

	async function handleInviteUser(e: Event) {
		e.preventDefault();
		onError(null);
		onSuccess(null);
		isSubmitting = true;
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
				custom_temp_password: invCustomPassword.trim() || undefined,
				mfa_required:
					invMfaMode === 'inherit' ? null : invMfaMode === 'required',
				expires_at: invExpiresAt ? new Date(invExpiresAt).toISOString() : null
			});
			latestInvitation = res.invitation;
			invUsername = '';
			invEmail = '';
			invFullName = '';
			invRole = 'user';
			invMfaMode = 'inherit';
			invExpiresAt = '';
			invCustomPassword = '';
			invProjectRoles = {};
			showInviteForm = false;
			onSuccess(`Invited user '${res.user.username}' successfully.`);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to invite user');
		} finally {
			isSubmitting = false;
		}
	}

	function openEditProfile(u: AuthUser) {
		editingUserProjects = null;
		editingProfileUser = u;
		editFullName = u.full_name || '';
		editEmail = u.email || '';
		editMfaMode =
			u.mfa_required === true ? 'required' : u.mfa_required === false ? 'optional' : 'inherit';
		editExpiresAt = u.expires_at ? u.expires_at.slice(0, 10) : '';
	}

	async function saveUserProfile(e: Event) {
		e.preventDefault();
		if (!editingProfileUser) return;
		onError(null);
		onSuccess(null);
		isSubmitting = true;
		try {
			await authState.updateUser(editingProfileUser.user_id, {
				full_name: editFullName.trim(),
				email: editEmail.trim(),
				clear_mfa_override: editMfaMode === 'inherit',
				mfa_required:
					editMfaMode === 'inherit' ? undefined : editMfaMode === 'required',
				clear_expires_at: !editExpiresAt.trim(),
				expires_at: editExpiresAt.trim()
					? new Date(`${editExpiresAt.trim()}T23:59:59Z`).toISOString()
					: undefined
			});
			onSuccess(`Updated profile & policy for '${editingProfileUser.username}'.`);
			editingProfileUser = null;
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to update user profile');
		} finally {
			isSubmitting = false;
		}
	}

	function openProjectAssignmentsEditor(u: AuthUser) {
		editingProfileUser = null;
		editingUserProjects = u;
		const map: Record<number, '' | 'viewer' | 'editor' | 'admin'> = {};
		for (const p of projects) {
			const found = u.project_memberships?.find((m) => m.project_id === p.project_id);
			map[p.project_id] = found ? found.role : '';
		}
		editProjectRoleMap = map;
	}

	async function saveUserProjectAssignments() {
		if (!editingUserProjects) return;
		onError(null);
		onSuccess(null);
		isSubmitting = true;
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
			onSuccess(`Updated project permissions for '${editingUserProjects.username}'.`);
			editingUserProjects = null;
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to update project permissions');
		} finally {
			isSubmitting = false;
		}
	}

	async function handleRoleChange(u: AuthUser, newRole: 'user' | 'admin') {
		onError(null);
		onSuccess(null);
		try {
			await authState.updateUser(u.user_id, { role: newRole });
			onSuccess(`Updated '${u.username}' global role to '${newRole}'.`);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to change user role');
		}
	}

	async function handleUnlockUser(u: AuthUser) {
		onError(null);
		onSuccess(null);
		try {
			const res = await adminUnlockUser(u.user_id);
			onSuccess(res.message);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to unlock user');
		}
	}

	async function executePendingAction(u: AuthUser) {
		if (!pendingAction || pendingAction.userId !== u.user_id) return;
		const kind = pendingAction.kind;
		pendingAction = null;
		onError(null);
		onSuccess(null);
		try {
			if (kind === 'reinvite') {
				const res = await authState.reinviteUser(u.user_id);
				latestInvitation = res.invitation;
				onSuccess(`Regenerated temporary password and invite link for '${u.username}'.`);
			} else if (kind === 'reset_mfa') {
				await authState.resetUserMfa(u.user_id);
				onSuccess(
					`Reset MFA and revoked sessions for '${u.username}'. They will enroll a new Authenticator QR code on next sign-in.`
				);
			} else if (kind === 'toggle_active') {
				await authState.updateUser(u.user_id, { is_active: !u.is_active });
				onSuccess(`User '${u.username}' ${!u.is_active ? 'enabled' : 'disabled'}.`);
			} else if (kind === 'delete') {
				await authState.deleteUser(u.user_id);
				onSuccess(`Deleted user '${u.username}'.`);
			} else if (kind === 'revoke_sessions') {
				const res = await adminRevokeUserSessions(u.user_id);
				onSuccess(res.message);
			} else if (kind === 'revoke_invite') {
				const res = await adminRevokeUserInvite(u.user_id);
				onSuccess(res.message);
			}
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'User security action failed');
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

	function pendingActionLabel(
		kind: 'reinvite' | 'reset_mfa' | 'toggle_active' | 'delete' | 'revoke_sessions' | 'revoke_invite',
		u: AuthUser
	): string {
		switch (kind) {
			case 'reinvite':
				return 'Confirm Re-Invite?';
			case 'reset_mfa':
				return 'Confirm MFA Reset?';
			case 'toggle_active':
				return u.is_active ? 'Confirm Disable?' : 'Confirm Enable?';
			case 'delete':
				return 'Delete Permanently?';
			case 'revoke_sessions':
				return 'Force Sign-Out?';
			case 'revoke_invite':
				return 'Revoke Invite Link?';
		}
	}
</script>

<div class="space-y-3">
	<!-- Generated Invitation Credentials Card -->
	{#if latestInvitation}
		<div
			class="rounded-sm border border-blue-300 bg-blue-50/70 p-3.5 text-xs text-[var(--text-primary)] shadow-2xs"
		>
			<div class="mb-2 flex items-center justify-between gap-2">
				<div class="flex flex-wrap items-center gap-2">
					<span
						class="rounded-xs bg-[var(--accent-primary)] px-1.5 py-0.5 text-[10px] font-bold text-white uppercase"
					>
						Invitation Ready
					</span>
					<span class="font-semibold">
						Share credentials with <span class="mono-num">{latestInvitation.username}</span> ({latestInvitation.email})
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
					<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">Username</div>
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

			<div class="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600">
				{#if latestInvitation.email_sent}
					<span class="font-medium text-emerald-700">✓ {latestInvitation.email_message}</span>
				{:else}
					<span
						class="rounded-xs border border-amber-300 bg-amber-50 px-2 py-1 text-[11px] font-medium text-amber-900"
					>
						⚠ {latestInvitation.email_message}
					</span>
				{/if}
				<button
					type="button"
					onclick={() =>
						copyText(
							'bundle',
							`quick_pp Workbench Invitation\nSign-In Link: ${latestInvitation!.invite_url}\nUsername: ${latestInvitation!.username}\nTemporary Password: ${latestInvitation!.temp_password}`
						)}
					class="rounded-sm bg-blue-700 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-800"
				>
					{copiedField === 'bundle' ? '✓ Copied Full Invitation' : 'Copy Full Invitation Message'}
				</button>
			</div>
		</div>
	{/if}

	<!-- KPI Strip -->
	<div class="grid grid-cols-2 gap-2.5 md:grid-cols-4">
		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
			<div class="text-[10px] font-semibold uppercase text-[var(--text-muted)]">Total Accounts</div>
			<div class="mono-num mt-0.5 text-base font-bold">{stats.total}</div>
		</div>
		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
			<div class="text-[10px] font-semibold uppercase text-emerald-700">Active Confirmed</div>
			<div class="mono-num mt-0.5 text-base font-bold text-emerald-700">{stats.confirmed}</div>
		</div>
		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
			<div class="text-[10px] font-semibold uppercase text-amber-700">Pending Onboarding</div>
			<div class="mono-num mt-0.5 text-base font-bold text-amber-700">{stats.pending}</div>
		</div>
		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
			<div class="text-[10px] font-semibold uppercase text-red-700">Locked / Disabled</div>
			<div class="mono-num mt-0.5 text-base font-bold text-red-700">{stats.lockedOrDisabled}</div>
		</div>
	</div>

	<!-- Toolbar: Search, Filters & Invite Action -->
	<div
		class="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2"
	>
		<div class="flex flex-wrap items-center gap-2">
			<input
				type="search"
				aria-label="Search users by username, name, or email"
				bind:value={searchQuery}
				placeholder="Search username, name, email…"
				class="h-7 w-56 rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
			/>
			<select
				aria-label="Filter users by global role"
				bind:value={roleFilter}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
			>
				<option value="all">All Roles</option>
				<option value="admin">Global Admins</option>
				<option value="user">Standard Users</option>
			</select>
			<select
				aria-label="Filter users by status"
				bind:value={statusFilter}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
			>
				<option value="all">All Statuses</option>
				<option value="CONFIRMED">Confirmed</option>
				<option value="PENDING">Pending Onboarding</option>
				<option value="LOCKED_OUT">Locked Out</option>
				<option value="DISABLED">Disabled</option>
			</select>
			{#if cohorts.length > 0}
				<select
					aria-label="Filter users by cohort"
					bind:value={cohortFilter}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
				>
					<option value="all">All Cohorts</option>
					{#each cohorts as c (c.cohort_id)}
						<option value={String(c.cohort_id)}>{c.code} ({c.student_count + c.staff_count})</option>
					{/each}
				</select>
			{/if}
			<span class="mono-num text-[11px] text-[var(--text-muted)]">
				Showing {filteredUsers.length} / {users.length}
			</span>
		</div>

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
	</div>

	<!-- Invite New User Form -->
	{#if showInviteForm}
		<form
			onsubmit={handleInviteUser}
			class="space-y-3 rounded-sm border border-blue-200 bg-[var(--bg-subtle)] p-3.5"
		>
			<div class="flex items-center justify-between border-b border-[var(--border-hairline)] pb-2">
				<span class="text-xs font-bold text-[var(--text-primary)]">Invite New User to quick_pp</span>
				<span class="text-[11px] text-[var(--text-muted)]">
					For 50+ students, use <strong>Cohorts &amp; Lab → Bulk CSV Onboard</strong>
				</span>
			</div>

			<div class="grid grid-cols-1 gap-2.5 md:grid-cols-3 lg:grid-cols-6">
				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">Username *</span>
					<input
						type="text"
						bind:value={invUsername}
						required
						placeholder="e.g. jdoe"
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">Email *</span>
					<input
						type="email"
						bind:value={invEmail}
						required
						placeholder="jdoe@uni.edu"
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">Full Name</span>
					<input
						type="text"
						bind:value={invFullName}
						placeholder="Jane Doe"
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">Global Role</span>
					<select
						bind:value={invRole}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="user">Standard User</option>
						<option value="admin">Global Admin</option>
					</select>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">MFA Policy</span>
					<select
						bind:value={invMfaMode}
						disabled={invRole === 'admin'}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs disabled:opacity-60"
					>
						<option value="inherit">Inherit Cohort / Global</option>
						<option value="required">Required (TOTP)</option>
						<option value="optional">Optional</option>
					</select>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">Account Expiry</span>
					<input
						type="date"
						bind:value={invExpiresAt}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
			</div>

			{#if invRole === 'user' && projects.length > 0}
				<div>
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
						Initial Project Access Assignments
					</span>
					<div
						class="grid max-h-28 grid-cols-2 gap-2 overflow-y-auto rounded-sm border border-[var(--border-hairline)] bg-white p-2 md:grid-cols-3"
					>
						{#each projects as proj (proj.project_id)}
							<div class="flex items-center justify-between gap-2 rounded-xs border border-slate-100 px-2 py-1">
								<span class="truncate text-xs font-medium" title={proj.name}>{proj.name}</span>
								<select
									aria-label="Initial role for {proj.name}"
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
					disabled={isSubmitting}
					class="h-7 rounded-sm bg-[var(--accent-primary)] px-3.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					{isSubmitting ? 'Creating…' : 'Generate Invitation & Temp Password'}
				</button>
			</div>
		</form>
	{/if}

	<!-- Inline Profile & Policy Editor -->
	{#if editingProfileUser}
		<form
			onsubmit={saveUserProfile}
			class="space-y-2.5 rounded-sm border border-blue-300 bg-blue-50/50 p-3"
		>
			<div class="flex items-center justify-between">
				<span class="text-xs font-bold">
					Edit Profile &amp; Security Policy for <span class="mono-num text-blue-800">{editingProfileUser.username}</span>
				</span>
				<button
					type="button"
					onclick={() => (editingProfileUser = null)}
					class="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
				>
					Cancel ×
				</button>
			</div>
			<div class="grid grid-cols-1 gap-2.5 md:grid-cols-4">
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Full Name</span>
					<input
						type="text"
						bind:value={editFullName}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Email</span>
					<input
						type="email"
						bind:value={editEmail}
						required
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">MFA Override</span>
					<select
						bind:value={editMfaMode}
						disabled={editingProfileUser.role === 'admin'}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="inherit">Inherit Cohort / Global</option>
						<option value="required">Require TOTP MFA</option>
						<option value="optional">Optional MFA</option>
					</select>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Account Expiry Date</span>
					<input
						type="date"
						bind:value={editExpiresAt}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
			</div>
			<div class="flex justify-end gap-2">
				<button
					type="button"
					onclick={() => (editingProfileUser = null)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-3 text-xs"
				>
					Cancel
				</button>
				<button
					type="submit"
					disabled={isSubmitting}
					class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white"
				>
					Save Changes
				</button>
			</div>
		</form>
	{/if}

	<!-- Inline Project Permissions Editor -->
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
			<div class="grid max-h-56 grid-cols-1 gap-2 overflow-y-auto md:grid-cols-3">
				{#each projects as proj (proj.project_id)}
					<div
						class="flex items-center justify-between gap-2 rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 py-1.5"
					>
						<span class="truncate text-xs font-medium" title={proj.name}>{proj.name}</span>
						<select
							aria-label="Role for {proj.name}"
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
					disabled={isSubmitting}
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
				<tr
					class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]"
				>
					<th class="px-3 py-2">User / Email / Cohorts</th>
					<th class="px-3 py-2">Global Role</th>
					<th class="px-3 py-2">Status &amp; Lockout</th>
					<th class="px-3 py-2">MFA</th>
					<th class="px-3 py-2">Project Access</th>
					<th class="px-3 py-2">Last Sign-In</th>
					<th class="px-3 py-2 text-right">Actions</th>
				</tr>
			</thead>
			<tbody class="divide-y divide-[var(--border-hairline)]">
				{#if filteredUsers.length === 0}
					<tr>
						<td colspan="7" class="px-4 py-6 text-center text-xs text-[var(--text-muted)]">
							No user accounts match the current search and filters.
						</td>
					</tr>
				{:else}
					{#each filteredUsers as u (u.user_id)}
						<tr class="hover:bg-[var(--bg-subtle)]/60">
							<td class="px-3 py-2 align-top">
								<div class="font-semibold text-[var(--text-primary)]">
									{u.username}
									{#if u.full_name}
										<span class="font-normal text-[var(--text-muted)]">({u.full_name})</span>
									{/if}
								</div>
								<div class="text-[11px] text-[var(--text-muted)]">{u.email}</div>
								{#if u.cohort_memberships && u.cohort_memberships.length > 0}
									<div class="mt-1 flex flex-wrap gap-1">
										{#each u.cohort_memberships as cm (`${cm.cohort_id}-${cm.role}`)}
											<span
												class="rounded-xs border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 text-[9px] font-semibold text-indigo-800"
											>
												{cm.cohort_code} · {cm.role}{cm.group_label ? ` (${cm.group_label})` : ''}
											</span>
										{/each}
									</div>
								{/if}
							</td>

							<td class="px-3 py-2 align-top">
								<select
									aria-label="Global role for {u.username}"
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

							<td class="px-3 py-2 align-top">
								<div class="flex flex-wrap items-center gap-1">
									<span
										class="inline-block rounded-xs border px-1.5 py-0.5 text-[10px] font-semibold {statusBadgeClasses(
											u.status
										)}"
									>
										{u.status}
									</span>
									{#if u.is_locked_out}
										<span
											class="inline-block rounded-xs border border-red-300 bg-red-100 px-1.5 py-0.5 text-[10px] font-bold text-red-800"
										>
											LOCKED
										</span>
									{/if}
								</div>
								{#if u.expires_at}
									<div class="mono-num mt-0.5 text-[10px] text-[var(--text-muted)]">
										Exp: {u.expires_at.slice(0, 10)}
									</div>
								{/if}
							</td>

							<td class="px-3 py-2 align-top">
								{#if u.mfa_enabled}
									<span
										class="inline-flex items-center gap-1 rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800"
									>
										✓ Active
									</span>
								{:else if u.mfa_required === false}
									<span
										class="inline-flex items-center gap-1 rounded-xs border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[10px] text-slate-600"
									>
										Optional
									</span>
								{:else}
									<span
										class="inline-flex items-center gap-1 rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] text-amber-800"
									>
										○ Pending
									</span>
								{/if}
							</td>

							<td class="px-3 py-2 align-top">
								{#if u.role === 'admin'}
									<span class="text-[11px] font-medium text-blue-700">All Projects (Global)</span>
								{:else}
									<div class="flex items-center gap-1.5">
										<span class="mono-num text-[11px]">{u.project_memberships?.length || 0}</span>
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

							<td class="mono-num px-3 py-2 align-top text-[11px] text-[var(--text-muted)]">
								{u.last_login_at ? u.last_login_at.slice(0, 19).replace('T', ' ') : 'Never'}
							</td>

							<td class="px-3 py-2 align-top text-right">
								{#if pendingAction && pendingAction.userId === u.user_id}
									<div class="inline-flex items-center gap-1">
										<span class="text-[10px] font-semibold text-red-700">
											{pendingActionLabel(pendingAction.kind, u)}
										</span>
										<button
											type="button"
											onclick={() => void executePendingAction(u)}
											class="rounded-xs bg-red-600 px-2 py-0.5 text-[10px] font-bold text-white hover:bg-red-700"
										>
											Confirm
										</button>
										<button
											type="button"
											onclick={() => (pendingAction = null)}
											class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px]"
										>
											Cancel
										</button>
									</div>
								{:else}
									<div class="inline-flex flex-wrap justify-end gap-1">
										<button
											type="button"
											onclick={() => openEditProfile(u)}
											class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
										>
											Edit
										</button>
										{#if u.is_locked_out}
											<button
												type="button"
												onclick={() => void handleUnlockUser(u)}
												class="rounded-xs border border-emerald-300 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800 hover:bg-emerald-100"
											>
												Unlock
											</button>
										{/if}
										<button
											type="button"
											title="Regenerate Temporary Password & Invite Link"
											onclick={() => (pendingAction = { userId: u.user_id, kind: 'reinvite' })}
											class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
										>
											Re-Invite
										</button>
										{#if u.has_invite_token}
											<button
												type="button"
												title="Invalidate unused invite link"
												onclick={() =>
													(pendingAction = { userId: u.user_id, kind: 'revoke_invite' })}
												class="rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 hover:bg-amber-100"
											>
												Revoke Inv
											</button>
										{/if}
										<button
											type="button"
											title="Reset TOTP MFA and revoke sessions"
											onclick={() => (pendingAction = { userId: u.user_id, kind: 'reset_mfa' })}
											class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] font-medium text-amber-700 hover:bg-amber-50"
										>
											Reset MFA
										</button>
										<button
											type="button"
											title="Immediately invalidate all active JWT sessions"
											onclick={() =>
												(pendingAction = { userId: u.user_id, kind: 'revoke_sessions' })}
											class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-700 hover:bg-slate-100"
										>
											Sign Out
										</button>
										{#if u.user_id !== authState.user?.user_id}
											<button
												type="button"
												onclick={() =>
													(pendingAction = { userId: u.user_id, kind: 'toggle_active' })}
												class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] font-medium {u.is_active
													? 'text-red-600 hover:bg-red-50'
													: 'text-emerald-700 hover:bg-emerald-50'}"
											>
												{u.is_active ? 'Disable' : 'Enable'}
											</button>
											<button
												type="button"
												onclick={() => (pendingAction = { userId: u.user_id, kind: 'delete' })}
												class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[10px] font-bold text-red-700 hover:bg-red-100"
											>
												Del
											</button>
										{/if}
									</div>
								{/if}
							</td>
						</tr>
					{/each}
				{/if}
			</tbody>
		</table>
	</div>
</div>
