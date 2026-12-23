<script lang="ts">
	import {
		archiveCohort,
		bulkInviteCohort,
		createCohort,
		fetchCohortMembers,
		fetchCohortProgress,
		freezeCohortProjects,
		provisionCohortProjects,
		removeCohortMember,
		resetProjectFromTemplate,
		startCohortBatchExport,
		triageCohortStudent,
		updateCohort,
		upsertCohortMembers,
		type AdminProjectSummary,
		type BulkInviteResponse,
		type CohortMemberItem,
		type CohortProgressItem,
		type CohortSummary
	} from '$lib/api/adminClient';
	import type { AuthUser } from '$lib/state/auth.svelte';

	let {
		cohorts = [],
		projects = [],
		users = [],
		isGlobalAdmin = false,
		onRefresh,
		onError,
		onSuccess
	}: {
		cohorts: CohortSummary[];
		projects: AdminProjectSummary[];
		users: AuthUser[];
		isGlobalAdmin: boolean;
		onRefresh: () => Promise<void>;
		onError: (msg: string | null) => void;
		onSuccess: (msg: string | null) => void;
	} = $props();

	let selectedCohortId = $state<number | null>(null);
	let cohortMembers = $state<CohortMemberItem[]>([]);
	let cohortProgress = $state<CohortProgressItem[]>([]);
	let activeSubView = $state<'roster' | 'bulk' | 'provision' | 'progress'>('roster');
	let isBusy = $state(false);

	// Create cohort state
	let showCreateCohort = $state(false);
	let newCode = $state('');
	let newName = $state('');
	let newDesc = $state('');
	let newMfaPolicy = $state<'inherit' | 'required' | 'optional'>('optional');
	let newAiPolicy = $state<'inherit' | 'enabled' | 'native_only' | 'disabled'>('inherit');
	let newExpiresAt = $state('');

	// Enroll single existing user
	let enrollUserId = $state<string>('');
	let enrollRole = $state<'student' | 'ta' | 'instructor'>('student');
	let enrollGroup = $state('');

	// Bulk CSV invite state
	let csvText = $state('');
	let bulkResult = $state<BulkInviteResponse | null>(null);

	// Template provisioning state
	let selectedTemplateId = $state<string>('');
	let provisionMode = $state<'per_student' | 'per_group'>('per_student');
	let provisionPrefix = $state('');
	let provisionAsync = $state(true);

	// Confirmations & triage credential card
	let confirmArchive = $state(false);
	let archiveDisableStudents = $state(false);
	let triageInvitation = $state<Record<string, any> | null>(null);
	let confirmResetProjectId = $state<number | null>(null);

	let selectedCohort = $derived(
		cohorts.find((c) => c.cohort_id === selectedCohortId) ?? cohorts[0] ?? null
	);

	let templateProjects = $derived(projects.filter((p) => p.is_template));

	$effect(() => {
		const target = selectedCohort;
		if (target) {
			selectedCohortId = target.cohort_id;
			void loadCohortDetails(target.cohort_id);
		}
	});

	async function loadCohortDetails(cid: number) {
		try {
			const [mRes, pRes] = await Promise.all([
				fetchCohortMembers(cid),
				fetchCohortProgress(cid)
			]);
			cohortMembers = mRes.members;
			cohortProgress = pRes.items;
		} catch (err: any) {
			onError(err?.message || 'Failed to load cohort details');
		}
	}

	async function handleCreateCohort(e: Event) {
		e.preventDefault();
		if (!newCode.trim() || !newName.trim()) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			const created = await createCohort({
				code: newCode.trim(),
				name: newName.trim(),
				description: newDesc.trim(),
				mfa_policy: newMfaPolicy,
				ai_policy: newAiPolicy,
				expires_at: newExpiresAt ? new Date(`${newExpiresAt}T23:59:59Z`).toISOString() : null
			});
			newCode = '';
			newName = '';
			newDesc = '';
			newExpiresAt = '';
			showCreateCohort = false;
			selectedCohortId = created.cohort_id;
			onSuccess(`Created cohort '${created.code}'.`);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to create cohort');
		} finally {
			isBusy = false;
		}
	}

	async function handlePolicyChange(
		field: 'mfa_policy' | 'ai_policy',
		value: string
	) {
		if (!selectedCohort) return;
		onError(null);
		onSuccess(null);
		try {
			await updateCohort(selectedCohort.cohort_id, { [field]: value } as any);
			onSuccess(`Updated ${field.replace('_', ' ')} for ${selectedCohort.code}.`);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to update cohort policy');
		}
	}

	async function handleEnrollExisting(e: Event) {
		e.preventDefault();
		if (!selectedCohort || !enrollUserId) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			await upsertCohortMembers(selectedCohort.cohort_id, [
				{
					user_id: Number(enrollUserId),
					role: enrollRole,
					group_label: enrollGroup.trim() || null
				}
			]);
			enrollUserId = '';
			enrollGroup = '';
			onSuccess('Enrolled member in cohort.');
			await onRefresh();
			await loadCohortDetails(selectedCohort.cohort_id);
		} catch (err: any) {
			onError(err?.message || 'Failed to enroll member');
		} finally {
			isBusy = false;
		}
	}

	async function handleRemoveMember(uid: number) {
		if (!selectedCohort) return;
		onError(null);
		try {
			await removeCohortMember(selectedCohort.cohort_id, uid);
			onSuccess('Removed member from cohort.');
			await onRefresh();
			await loadCohortDetails(selectedCohort.cohort_id);
		} catch (err: any) {
			onError(err?.message || 'Failed to remove member');
		}
	}

	async function handleBulkInvite(dryRun: boolean) {
		if (!selectedCohort || !csvText.trim()) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			const res = await bulkInviteCohort(selectedCohort.cohort_id, {
				csv_text: csvText,
				dry_run: dryRun
			});
			bulkResult = res;
			onSuccess(
				dryRun
					? `Dry-run validated: ${res.created_count} new, ${res.enrolled_existing_count} existing, ${res.error_count} error(s).`
					: `Onboarded ${res.created_count} new student(s) and enrolled ${res.enrolled_existing_count} existing account(s).`
			);
			if (!dryRun) {
				await onRefresh();
				await loadCohortDetails(selectedCohort.cohort_id);
			}
		} catch (err: any) {
			onError(err?.message || 'Bulk CSV invite failed');
		} finally {
			isBusy = false;
		}
	}

	function downloadCredentialsCsv() {
		if (!bulkResult?.credentials_csv) return;
		const blob = new Blob([bulkResult.credentials_csv], { type: 'text/csv;charset=utf-8;' });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		a.download = `${bulkResult.cohort_code}_student_credentials.csv`;
		document.body.appendChild(a);
		a.click();
		a.remove();
		URL.revokeObjectURL(url);
	}

	async function handleProvisionWorkspaces(e: Event) {
		e.preventDefault();
		if (!selectedCohort || !selectedTemplateId) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			const res = await provisionCohortProjects(selectedCohort.cohort_id, {
				template_project_id: Number(selectedTemplateId),
				mode: provisionMode,
				name_prefix: provisionPrefix.trim() || undefined,
				skip_existing: true,
				async_mode: provisionAsync
			});
			if (res.async_job) {
				onSuccess(
					`Queued background workspace provisioning job '${res.async_job.job_id}'. Track live progress in Job Queue & Workers.`
				);
			} else {
				onSuccess(
					`Provisioned ${res.created_count} isolated workspace(s) (${res.skipped_count} skipped).`
				);
			}
			await onRefresh();
			await loadCohortDetails(selectedCohort.cohort_id);
		} catch (err: any) {
			onError(err?.message || 'Failed to provision workspaces');
		} finally {
			isBusy = false;
		}
	}

	async function handleFreezeAll(freeze: boolean) {
		if (!selectedCohort) return;
		onError(null);
		onSuccess(null);
		try {
			const res = await freezeCohortProjects(selectedCohort.cohort_id, freeze);
			onSuccess(
				freeze
					? `Frozen ${res.affected_projects} project(s) in ${selectedCohort.code} (Read-Only).`
					: `Unlocked ${res.affected_projects} project(s) in ${selectedCohort.code}.`
			);
			await onRefresh();
			await loadCohortDetails(selectedCohort.cohort_id);
		} catch (err: any) {
			onError(err?.message || 'Failed to update cohort freeze state');
		}
	}

	async function handleBatchExport() {
		if (!selectedCohort) return;
		onError(null);
		onSuccess(null);
		try {
			const job = await startCohortBatchExport(selectedCohort.cohort_id);
			onSuccess(
				`Started grading bundle export job '${job.job_id}'. Download when ready in Job Queue & Workers.`
			);
		} catch (err: any) {
			onError(err?.message || 'Failed to start grading export');
		}
	}

	async function handleArchiveCohort() {
		if (!selectedCohort) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			const res = await archiveCohort(selectedCohort.cohort_id, {
				freeze_projects: true,
				disable_students: archiveDisableStudents
			});
			confirmArchive = false;
			onSuccess(
				`Archived ${selectedCohort.code}: ${res.frozen_projects} project(s) frozen, ${res.disabled_students} student account(s) disabled.`
			);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to archive cohort');
		} finally {
			isBusy = false;
		}
	}

	async function handleTriage(m: CohortMemberItem, action: 'reset_mfa' | 'unlock' | 'reinvite') {
		if (!selectedCohort) return;
		onError(null);
		onSuccess(null);
		try {
			const res = await triageCohortStudent(selectedCohort.cohort_id, m.user_id, action);
			triageInvitation = res.invitation || null;
			onSuccess(res.message);
			await loadCohortDetails(selectedCohort.cohort_id);
		} catch (err: any) {
			onError(err?.message || 'Student triage action failed');
		}
	}

	async function handleResetStudentProject(pid: number) {
		onError(null);
		onSuccess(null);
		try {
			const res = await resetProjectFromTemplate(pid);
			confirmResetProjectId = null;
			onSuccess(`Reset '${res.name}' back to template '${res.template_name}'.`);
			if (selectedCohort) await loadCohortDetails(selectedCohort.cohort_id);
		} catch (err: any) {
			onError(err?.message || 'Failed to reset student project');
		}
	}
</script>

<div class="space-y-3">
	<!-- Cohort Picker Bar -->
	<div
		class="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2"
	>
		<div class="flex flex-wrap items-center gap-2">
			<label class="flex items-center gap-1.5 text-xs font-semibold">
				<span>Cohort:</span>
				<select
					value={selectedCohort ? String(selectedCohort.cohort_id) : ''}
					onchange={(e) => {
						const v = (e.currentTarget as HTMLSelectElement).value;
						selectedCohortId = v ? Number(v) : null;
						bulkResult = null;
						triageInvitation = null;
					}}
					class="h-7 min-w-[220px] rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
				>
					{#if cohorts.length === 0}
						<option value="">No Cohorts Created Yet</option>
					{:else}
						{#each cohorts as c (c.cohort_id)}
							<option value={String(c.cohort_id)}>
								{c.code} — {c.name} ({c.student_count} students){c.is_archived ? ' [Archived]' : ''}
							</option>
						{/each}
					{/if}
				</select>
			</label>
		</div>

		{#if isGlobalAdmin}
			<button
				type="button"
				onclick={() => (showCreateCohort = !showCreateCohort)}
				class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700"
			>
				{showCreateCohort ? 'Close' : '+ New Cohort'}
			</button>
		{/if}
	</div>

	{#if showCreateCohort}
		<form
			onsubmit={handleCreateCohort}
			class="space-y-2.5 rounded-sm border border-blue-200 bg-blue-50/40 p-3"
		>
			<div class="text-xs font-bold text-[var(--text-primary)]">Create Course / Lab Cohort</div>
			<div class="grid grid-cols-1 gap-2.5 md:grid-cols-5">
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Cohort Code *</span>
					<input
						type="text"
						bind:value={newCode}
						required
						placeholder="PETR401-2026S1"
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Course / Lab Name *</span>
					<input
						type="text"
						bind:value={newName}
						required
						placeholder="Petrophysics Lab Section A"
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Student MFA Policy</span>
					<select
						bind:value={newMfaPolicy}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="inherit">Inherit Global</option>
						<option value="required">Required (TOTP)</option>
						<option value="optional">Optional (Lab Friendly)</option>
					</select>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">AI Assistant Policy</span>
					<select
						bind:value={newAiPolicy}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="inherit">Inherit Global</option>
						<option value="enabled">Enabled (All Providers)</option>
						<option value="native_only">Built-in Agent Only</option>
						<option value="disabled">Disabled (Exam Mode)</option>
					</select>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Semester Expiry</span>
					<input
						type="date"
						bind:value={newExpiresAt}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
			</div>
			<div class="flex justify-end gap-2">
				<button
					type="button"
					onclick={() => (showCreateCohort = false)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-3 text-xs"
				>
					Cancel
				</button>
				<button
					type="submit"
					disabled={isBusy}
					class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white"
				>
					Create Cohort
				</button>
			</div>
		</form>
	{/if}

	{#if selectedCohort}
		<!-- Cohort Policy & Quick Lab Actions Strip -->
		<div
			class="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-[var(--border-hairline)] bg-white p-3 text-xs"
		>
			<div class="flex flex-wrap items-center gap-3">
				<div>
					<div class="font-bold text-[var(--text-primary)]">
						{selectedCohort.code} — {selectedCohort.name}
					</div>
					<div class="mono-num text-[11px] text-[var(--text-muted)]">
						{selectedCohort.student_count} students • {selectedCohort.staff_count} staff •
						{selectedCohort.project_count} workspaces ({selectedCohort.locked_project_count} frozen)
					</div>
				</div>
				<label class="flex items-center gap-1 text-[11px]">
					<span class="text-[var(--text-muted)]">MFA:</span>
					<select
						value={selectedCohort.mfa_policy}
						onchange={(e) =>
							void handlePolicyChange('mfa_policy', (e.currentTarget as HTMLSelectElement).value)}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0 text-[11px] font-semibold"
					>
						<option value="inherit">Inherit</option>
						<option value="required">Required</option>
						<option value="optional">Optional</option>
					</select>
				</label>
				<label class="flex items-center gap-1 text-[11px]">
					<span class="text-[var(--text-muted)]">AI / Exam:</span>
					<select
						value={selectedCohort.ai_policy}
						onchange={(e) =>
							void handlePolicyChange('ai_policy', (e.currentTarget as HTMLSelectElement).value)}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0 text-[11px] font-semibold"
					>
						<option value="inherit">Inherit</option>
						<option value="enabled">Enabled</option>
						<option value="native_only">Built-in Only</option>
						<option value="disabled">Exam Mode (Off)</option>
					</select>
				</label>
			</div>

			<div class="flex flex-wrap items-center gap-1.5">
				<button
					type="button"
					onclick={() => void handleFreezeAll(true)}
					class="h-7 rounded-sm border border-amber-300 bg-amber-50 px-2.5 text-[11px] font-semibold text-amber-900 hover:bg-amber-100"
				>
					Freeze All (Deadline)
				</button>
				<button
					type="button"
					onclick={() => void handleFreezeAll(false)}
					class="h-7 rounded-sm border border-emerald-300 bg-emerald-50 px-2.5 text-[11px] font-semibold text-emerald-800 hover:bg-emerald-100"
				>
					Unfreeze All
				</button>
				<button
					type="button"
					onclick={() => void handleBatchExport()}
					class="h-7 rounded-sm border border-blue-200 bg-blue-50 px-2.5 text-[11px] font-semibold text-blue-700 hover:bg-blue-100"
				>
					Export Grading Bundle
				</button>
				{#if isGlobalAdmin && !selectedCohort.is_archived}
					<button
						type="button"
						onclick={() => (confirmArchive = !confirmArchive)}
						class="h-7 rounded-sm border border-red-200 bg-red-50 px-2.5 text-[11px] font-semibold text-red-700 hover:bg-red-100"
					>
						Archive Term…
					</button>
				{/if}
			</div>
		</div>

		{#if confirmArchive}
			<div class="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-red-300 bg-red-50 p-3 text-xs text-red-900">
				<div class="space-y-1">
					<div class="font-bold">Archive Cohort "{selectedCohort.code}"?</div>
					<label class="flex items-center gap-2 text-[11px]">
						<input type="checkbox" bind:checked={archiveDisableStudents} />
						Also disable all student accounts in this cohort &amp; revoke active sessions
					</label>
				</div>
				<div class="flex gap-2">
					<button
						type="button"
						onclick={() => void handleArchiveCohort()}
						class="h-7 rounded-sm bg-red-600 px-3 text-xs font-bold text-white"
					>
						Confirm Archive
					</button>
					<button
						type="button"
						onclick={() => (confirmArchive = false)}
						class="h-7 rounded-sm border border-red-200 bg-white px-3 text-xs"
					>
						Cancel
					</button>
				</div>
			</div>
		{/if}

		<!-- Sub-navigation -->
		<div class="flex gap-2 border-b border-[var(--border-hairline)]">
			{#each [
				['roster', `Roster & TA Triage (${cohortMembers.length})`],
				['bulk', 'Bulk CSV Onboard (50+)'],
				['provision', 'Clone Master Template'],
				['progress', `Grading Progress (${cohortProgress.length})`]
			] as [id, label]}
				<button
					type="button"
					onclick={() => (activeSubView = id as 'roster' | 'bulk' | 'provision' | 'progress')}
					class="border-b-2 px-2 py-1.5 text-xs font-semibold {activeSubView === id
						? 'border-[var(--accent-primary)] text-[var(--accent-primary)]'
						: 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					{label}
				</button>
			{/each}
		</div>

		{#if triageInvitation}
			<div class="rounded-sm border border-blue-300 bg-blue-50 p-2.5 text-xs">
				<div class="flex items-center justify-between font-semibold">
					<span>New Temporary Credentials for {triageInvitation.username}</span>
					<button type="button" onclick={() => (triageInvitation = null)} class="text-[11px]">
						Dismiss ×
					</button>
				</div>
				<div class="mono-num mt-1 text-[11px]">
					Temp Password: <strong>{triageInvitation.temp_password}</strong> • Link:
					<span class="select-all">{triageInvitation.invite_url}</span>
				</div>
			</div>
		{/if}

		{#if activeSubView === 'roster'}
			<form
				onsubmit={handleEnrollExisting}
				class="flex flex-wrap items-end gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5 text-xs"
			>
				<label class="block">
					<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Enroll Existing User</span>
					<select
						bind:value={enrollUserId}
						class="h-7 w-52 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="">— Select User —</option>
						{#each users as u (u.user_id)}
							<option value={String(u.user_id)}>{u.username} ({u.email})</option>
						{/each}
					</select>
				</label>
				<label class="block">
					<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Cohort Role</span>
					<select
						bind:value={enrollRole}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="student">Student</option>
						{#if isGlobalAdmin}
							<option value="ta">Teaching Assistant (TA)</option>
							<option value="instructor">Instructor</option>
						{/if}
					</select>
				</label>
				<label class="block">
					<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Group Label (Optional)</span>
					<input
						type="text"
						bind:value={enrollGroup}
						placeholder="e.g. Group-01"
						class="h-7 w-32 rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<button
					type="submit"
					disabled={!enrollUserId || isBusy}
					class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white disabled:opacity-40"
				>
					Enroll
				</button>
			</form>

			<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
				<table class="w-full border-collapse text-left text-xs">
					<thead>
						<tr
							class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]"
						>
							<th class="px-3 py-2">Member</th>
							<th class="px-3 py-2">Role / Group</th>
							<th class="px-3 py-2">Status &amp; MFA</th>
							<th class="px-3 py-2 text-right">TA Triage &amp; Actions</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[var(--border-hairline)]">
						{#each cohortMembers as m (m.user_id)}
							<tr>
								<td class="px-3 py-2">
									<div class="font-semibold">
										{m.username}
										{#if m.full_name}
											<span class="font-normal text-[var(--text-muted)]">({m.full_name})</span>
										{/if}
									</div>
									<div class="text-[11px] text-[var(--text-muted)]">{m.email}</div>
								</td>
								<td class="px-3 py-2">
									<span
										class="rounded-xs border px-1.5 py-0.5 text-[10px] font-semibold uppercase {m.cohort_role ===
										'student'
											? 'border-slate-200 bg-slate-50 text-slate-700'
											: 'border-indigo-200 bg-indigo-50 text-indigo-800'}"
									>
										{m.cohort_role}
									</span>
									{#if m.group_label}
										<span class="ml-1.5 text-[11px] text-[var(--text-secondary)]">
											{m.group_label}
										</span>
									{/if}
								</td>
								<td class="px-3 py-2 text-[11px]">
									<span>{m.status}</span>
									{#if m.is_locked_out}
										<span class="ml-1 rounded-xs bg-red-100 px-1 text-[10px] font-bold text-red-700">
											LOCKED
										</span>
									{/if}
								</td>
								<td class="px-3 py-2 text-right">
									<div class="inline-flex flex-wrap justify-end gap-1">
										{#if m.cohort_role === 'student'}
											{#if m.is_locked_out}
												<button
													type="button"
													onclick={() => void handleTriage(m, 'unlock')}
													class="rounded-xs border border-emerald-300 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800"
												>
													Unlock
												</button>
											{/if}
											<button
												type="button"
												onclick={() => void handleTriage(m, 'reset_mfa')}
												class="rounded-xs border border-amber-200 bg-white px-1.5 py-0.5 text-[10px] text-amber-800 hover:bg-amber-50"
											>
												Reset MFA
											</button>
											<button
												type="button"
												onclick={() => void handleTriage(m, 'reinvite')}
												class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] hover:bg-[var(--bg-subtle)]"
											>
												Re-Invite
											</button>
										{/if}
										<button
											type="button"
											onclick={() => void handleRemoveMember(m.user_id)}
											class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[10px] text-red-700"
										>
											Remove
										</button>
									</div>
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{:else if activeSubView === 'bulk'}
			<div class="space-y-2.5 text-xs">
				<label class="block">
					<span class="mb-1 block font-semibold">
						Paste Student Roster CSV (`username,email,full_name,role,group_label`)
					</span>
					<textarea
						bind:value={csvText}
						rows="6"
						placeholder="username,email,full_name,role,group_label&#10;s001,s001@uni.edu,Ali Hassan,student,Group-01&#10;s002,s002@uni.edu,Mei Ling,student,Group-01"
						class="mono-num w-full rounded-sm border border-[var(--border-hairline)] bg-white p-2 text-[11px]"
					></textarea>
				</label>
				<div class="flex flex-wrap items-center justify-between gap-2">
					<div class="flex gap-2">
						<button
							type="button"
							disabled={isBusy || !csvText.trim()}
							onclick={() => void handleBulkInvite(true)}
							class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-3 text-xs font-semibold hover:bg-[var(--bg-subtle)] disabled:opacity-40"
						>
							Validate Roster (Dry Run)
						</button>
						<button
							type="button"
							disabled={isBusy || !csvText.trim()}
							onclick={() => void handleBulkInvite(false)}
							class="h-7 rounded-sm bg-[var(--accent-primary)] px-3.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-40"
						>
							Onboard &amp; Generate Credentials
						</button>
					</div>
					{#if bulkResult?.credentials_csv}
						<button
							type="button"
							onclick={downloadCredentialsCsv}
							class="h-7 rounded-sm border border-emerald-300 bg-emerald-50 px-3 text-xs font-semibold text-emerald-800 hover:bg-emerald-100"
						>
							⬇ Download Credentials CSV
						</button>
					{/if}
				</div>

				{#if bulkResult}
					<div class="rounded-sm border border-[var(--border-hairline)] bg-white p-2.5">
						<div class="mb-1.5 font-semibold">
							{bulkResult.dry_run ? 'Dry-Run Preview' : 'Onboarding Results'} —
							<span class="text-emerald-700">{bulkResult.created_count} created</span> •
							<span class="text-blue-700">{bulkResult.enrolled_existing_count} enrolled existing</span> •
							<span class="text-red-700">{bulkResult.error_count} error(s)</span>
						</div>
						<div class="max-h-48 overflow-y-auto">
							<table class="w-full border-collapse text-left text-[11px]">
								<thead>
									<tr class="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--text-muted)]">
										<th class="py-1 pr-2">Username</th>
										<th class="py-1 pr-2">Email</th>
										<th class="py-1 pr-2">Outcome</th>
										<th class="py-1">Detail</th>
									</tr>
								</thead>
								<tbody class="divide-y divide-slate-100">
									{#each bulkResult.results as r, idx (`${r.username}-${idx}`)}
										<tr>
											<td class="mono-num py-1 pr-2 font-semibold">{r.username}</td>
											<td class="py-1 pr-2">{r.email}</td>
											<td class="py-1 pr-2 uppercase font-semibold">{r.outcome}</td>
											<td class="py-1 text-[var(--text-muted)]">{r.detail}</td>
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					</div>
				{/if}
			</div>
		{:else if activeSubView === 'provision'}
			<form
				onsubmit={handleProvisionWorkspaces}
				class="space-y-3 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3 text-xs"
			>
				<div class="font-bold text-[var(--text-primary)]">
					Clone Master Template → Isolated Student / Group Workspaces
				</div>
				<p class="text-[11px] text-[var(--text-muted)]">
					Copies all wells, log curves, formation tops, core samples, fluid systems, SSOT basis, and
					Parquet snapshots into isolated projects where students are <strong>Editor</strong> and
					instructors/TAs are <strong>Project Admin</strong>.
				</p>
				<div class="grid grid-cols-1 gap-2.5 md:grid-cols-3">
					<label class="block">
						<span class="mb-1 block text-[11px] font-medium">Master Template Project *</span>
						<select
							bind:value={selectedTemplateId}
							required
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
						>
							<option value="">— Select Template —</option>
							{#each templateProjects as tp (tp.project_id)}
								<option value={String(tp.project_id)}>
									{tp.name} ({tp.well_count} wells)
								</option>
							{/each}
						</select>
					</label>
					<label class="block">
						<span class="mb-1 block text-[11px] font-medium">Provisioning Mode</span>
						<select
							bind:value={provisionMode}
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
						>
							<option value="per_student">1 Workspace per Student</option>
							<option value="per_group">1 Workspace per Group Label</option>
						</select>
					</label>
					<label class="block">
						<span class="mb-1 block text-[11px] font-medium">Workspace Name Prefix</span>
						<input
							type="text"
							bind:value={provisionPrefix}
							placeholder="{selectedCohort.code} - Lab01"
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
						/>
					</label>
				</div>
				<div class="flex flex-wrap items-center justify-between gap-2">
					<label class="flex items-center gap-2 text-[11px]">
						<input type="checkbox" bind:checked={provisionAsync} />
						Run asynchronously in background worker queue (recommended for 10+ students)
					</label>
					<button
						type="submit"
						disabled={isBusy || !selectedTemplateId}
						class="h-7 rounded-sm bg-[var(--accent-primary)] px-3.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-40"
					>
						{isBusy ? 'Provisioning…' : 'Clone Template to Cohort'}
					</button>
				</div>
			</form>
		{:else if activeSubView === 'progress'}
			<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
				<table class="w-full border-collapse text-left text-xs">
					<thead>
						<tr
							class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]"
						>
							<th class="px-3 py-2">Workspace</th>
							<th class="px-3 py-2">Student(s)</th>
							<th class="px-3 py-2 text-right">Wells</th>
							<th class="px-3 py-2">Completed Modules</th>
							<th class="px-3 py-2">State</th>
							<th class="px-3 py-2 text-right">Action</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[var(--border-hairline)]">
						{#if cohortProgress.length === 0}
							<tr>
								<td colspan="6" class="px-4 py-6 text-center text-xs text-[var(--text-muted)]">
									No student workspaces provisioned for this cohort yet.
								</td>
							</tr>
						{:else}
							{#each cohortProgress as item (item.project_id)}
								<tr>
									<td class="px-3 py-2 font-semibold">{item.project_name}</td>
									<td class="px-3 py-2 text-[11px]">
										{item.student_usernames.join(', ') || '—'}
									</td>
									<td class="mono-num px-3 py-2 text-right">{item.well_count}</td>
									<td class="px-3 py-2">
										{#if item.completed_modules.length === 0}
											<span class="text-[11px] text-[var(--text-muted)]">No saved CalcRuns yet</span>
										{:else}
											<div class="flex flex-wrap gap-1">
												{#each item.completed_modules as mod (mod)}
													<span
														class="rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-800 uppercase"
													>
														{mod}
													</span>
												{/each}
											</div>
										{/if}
									</td>
									<td class="px-3 py-2">
										{#if item.is_locked}
											<span class="rounded-xs bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold text-amber-900">
												FROZEN
											</span>
										{:else}
											<span class="rounded-xs bg-emerald-50 px-1.5 py-0.5 text-[10px] text-emerald-700">
												Editable
											</span>
										{/if}
									</td>
									<td class="px-3 py-2 text-right">
										{#if item.template_source_id}
											{#if confirmResetProjectId === item.project_id}
												<div class="inline-flex items-center gap-1">
													<button
														type="button"
														onclick={() => void handleResetStudentProject(item.project_id)}
														class="rounded-xs bg-amber-600 px-2 py-0.5 text-[10px] font-bold text-white"
													>
														Confirm Reset
													</button>
													<button
														type="button"
														onclick={() => (confirmResetProjectId = null)}
														class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px]"
													>
														Cancel
													</button>
												</div>
											{:else}
												<button
													type="button"
													onclick={() => (confirmResetProjectId = item.project_id)}
													class="rounded-xs border border-amber-300 bg-white px-2 py-0.5 text-[10px] font-medium text-amber-800 hover:bg-amber-50"
												>
													Reset Template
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
	{:else}
		<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-6 text-center text-xs text-[var(--text-muted)]">
			Create a cohort (e.g. <code class="mono-num">PETR401-2026S1</code>) to bulk onboard 50+ students,
			clone a Master Template project, set Exam Mode AI policies, and freeze deadlines.
		</div>
	{/if}
</div>
