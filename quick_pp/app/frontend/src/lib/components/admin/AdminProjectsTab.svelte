<script lang="ts">
	import {
		bulkUpdateProjectMembers,
		resetProjectFromTemplate,
		updateProjectGovernance,
		type AdminProjectSummary,
		type CohortSummary
	} from '$lib/api/adminClient';
	import { authState, type AuthUser } from '$lib/state/auth.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import type { SatBasis } from '$lib/utils/satBasis';

	let {
		projects = [],
		users = [],
		cohorts = [],
		isGlobalAdmin = false,
		onRefresh,
		onError,
		onSuccess
	}: {
		projects: AdminProjectSummary[];
		users: AuthUser[];
		cohorts: CohortSummary[];
		isGlobalAdmin: boolean;
		onRefresh: () => Promise<void>;
		onError: (msg: string | null) => void;
		onSuccess: (msg: string | null) => void;
	} = $props();

	let viewMode = $state<'inventory' | 'matrix'>('inventory');
	let searchQuery = $state('');
	let filterFlag = $state<'all' | 'locked' | 'templates' | 'cohort'>('all');
	let isBusy = $state(false);

	// Create project inline form
	let showCreateForm = $state(false);
	let newName = $state('');
	let newDesc = $state('');
	let newBasis = $state<SatBasis>('total');

	// Selected project for Member / Governance Drawer
	let managingProject = $state<AdminProjectSummary | null>(null);
	let memberRoleDraft = $state<Record<number, '' | 'viewer' | 'editor' | 'admin'>>({});
	let bulkAddUserIds = $state<number[]>([]);
	let bulkAddRole = $state<'viewer' | 'editor' | 'admin'>('editor');
	let ownerDraft = $state<string>('');
	let cohortDraft = $state<string>('');

	// Typed confirmation for project deletion or template reset
	let deleteConfirmProject = $state<AdminProjectSummary | null>(null);
	let deleteTypedName = $state('');
	let resetConfirmProjectId = $state<number | null>(null);

	let filteredProjects = $derived.by(() => {
		const q = searchQuery.trim().toLowerCase();
		return projects.filter((p) => {
			if (q) {
				const hay = `${p.name} ${p.description} ${p.owner_username || ''} ${p.cohort_code || ''}`.toLowerCase();
				if (!hay.includes(q)) return false;
			}
			if (filterFlag === 'locked' && !p.is_locked) return false;
			if (filterFlag === 'templates' && !p.is_template) return false;
			if (filterFlag === 'cohort' && p.cohort_id == null) return false;
			return true;
		});
	});

	function formatBytes(bytes: number): string {
		if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
		const mb = bytes / (1024 * 1024);
		if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GiB`;
		return `${mb.toFixed(1)} MB`;
	}

	function openManageDrawer(p: AdminProjectSummary) {
		managingProject = p;
		ownerDraft = p.owner_user_id != null ? String(p.owner_user_id) : '';
		cohortDraft = p.cohort_id != null ? String(p.cohort_id) : '';
		const map: Record<number, '' | 'viewer' | 'editor' | 'admin'> = {};
		for (const m of p.members) {
			map[m.user_id] = m.project_role;
		}
		memberRoleDraft = map;
		bulkAddUserIds = [];
	}

	async function handleCreateProject(e: Event) {
		e.preventDefault();
		if (!newName.trim()) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			await projectData.createProject(newName.trim(), newDesc.trim(), newBasis);
			newName = '';
			newDesc = '';
			newBasis = 'total';
			showCreateForm = false;
			onSuccess('Project created successfully.');
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to create project');
		} finally {
			isBusy = false;
		}
	}

	async function handleToggleLock(p: AdminProjectSummary) {
		onError(null);
		onSuccess(null);
		try {
			await updateProjectGovernance(p.project_id, { is_locked: !p.is_locked });
			onSuccess(
				!p.is_locked
					? `Project '${p.name}' locked (read-only freeze).`
					: `Project '${p.name}' unlocked for editing.`
			);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to update project lock state');
		}
	}

	async function handleToggleTemplate(p: AdminProjectSummary) {
		onError(null);
		onSuccess(null);
		try {
			await updateProjectGovernance(p.project_id, { is_template: !p.is_template });
			onSuccess(
				!p.is_template
					? `Marked '${p.name}' as a Master Lab Template.`
					: `Removed Master Template flag from '${p.name}'.`
			);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to toggle template status');
		}
	}

	async function handleSaveGovernanceMeta() {
		if (!managingProject) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			await updateProjectGovernance(managingProject.project_id, {
				owner_user_id: ownerDraft ? Number(ownerDraft) : undefined,
				clear_owner: !ownerDraft && isGlobalAdmin,
				cohort_id: cohortDraft ? Number(cohortDraft) : undefined,
				clear_cohort: !cohortDraft && isGlobalAdmin
			});
			onSuccess(`Updated ownership & cohort metadata for '${managingProject.name}'.`);
			await onRefresh();
			const updated = projects.find((x) => x.project_id === managingProject?.project_id);
			if (updated) openManageDrawer(updated);
		} catch (err: any) {
			onError(err?.message || 'Failed to update project governance');
		} finally {
			isBusy = false;
		}
	}

	async function handleSaveProjectMembers() {
		if (!managingProject) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			const assignments: Array<{ user_id: number; role: '' | 'viewer' | 'editor' | 'admin' }> = [];
			for (const [uid, role] of Object.entries(memberRoleDraft)) {
				assignments.push({ user_id: Number(uid), role });
			}
			for (const uid of bulkAddUserIds) {
				assignments.push({ user_id: uid, role: bulkAddRole });
			}
			const res = await bulkUpdateProjectMembers(managingProject.project_id, assignments);
			onSuccess(
				`Saved permissions for '${managingProject.name}' (${res.updated_count} updated, ${res.removed_count} removed).`
			);
			bulkAddUserIds = [];
			await onRefresh();
			const refreshed = projects.find((x) => x.project_id === managingProject?.project_id);
			if (refreshed) openManageDrawer(refreshed);
		} catch (err: any) {
			onError(err?.message || 'Failed to update project members');
		} finally {
			isBusy = false;
		}
	}

	async function handleMatrixCellChange(
		projectId: number,
		userId: number,
		newRole: '' | 'viewer' | 'editor' | 'admin'
	) {
		onError(null);
		onSuccess(null);
		try {
			await bulkUpdateProjectMembers(projectId, [{ user_id: userId, role: newRole }]);
			onSuccess('Updated project access matrix cell.');
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to update project membership');
		}
	}

	async function handleResetFromTemplate(p: AdminProjectSummary) {
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			const res = await resetProjectFromTemplate(p.project_id);
			resetConfirmProjectId = null;
			onSuccess(
				`Reset '${res.name}' back to template '${res.template_name}' (${res.well_count} well(s) restored).`
			);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to reset project from template');
		} finally {
			isBusy = false;
		}
	}

	async function handleConfirmDeleteProject() {
		if (!deleteConfirmProject) return;
		if (deleteTypedName.trim() !== deleteConfirmProject.name) return;
		onError(null);
		onSuccess(null);
		isBusy = true;
		try {
			const targetName = deleteConfirmProject.name;
			await projectData.deleteProject(deleteConfirmProject.project_id);
			if (managingProject?.project_id === deleteConfirmProject.project_id) {
				managingProject = null;
			}
			deleteConfirmProject = null;
			deleteTypedName = '';
			onSuccess(`Permanently deleted project '${targetName}'.`);
			await onRefresh();
		} catch (err: any) {
			onError(err?.message || 'Failed to delete project');
		} finally {
			isBusy = false;
		}
	}

	function toggleBulkUserSelection(uid: number) {
		if (bulkAddUserIds.includes(uid)) {
			bulkAddUserIds = bulkAddUserIds.filter((id) => id !== uid);
		} else {
			bulkAddUserIds = [...bulkAddUserIds, uid];
		}
	}
</script>

<div class="space-y-3">
	<!-- Top Controls -->
	<div
		class="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2"
	>
		<div class="flex flex-wrap items-center gap-2">
			<div class="flex overflow-hidden rounded-xs border border-[var(--border-hairline)] bg-white">
				<button
					type="button"
					onclick={() => (viewMode = 'inventory')}
					class="px-2.5 py-1 text-[11px] font-semibold {viewMode === 'inventory'
						? 'bg-[var(--accent-primary)] text-white'
						: 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
				>
					Projects Inventory ({projects.length})
				</button>
				{#if isGlobalAdmin}
					<button
						type="button"
						onclick={() => (viewMode = 'matrix')}
						class="px-2.5 py-1 text-[11px] font-semibold {viewMode === 'matrix'
							? 'bg-[var(--accent-primary)] text-white'
							: 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
					>
						Interactive Access Matrix
					</button>
				{/if}
			</div>

			<input
				type="search"
				aria-label="Filter projects by name, owner, or cohort"
				bind:value={searchQuery}
				placeholder="Search project, owner, cohort…"
				class="h-7 w-56 rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
			/>
			<select
				aria-label="Filter projects by governance status"
				bind:value={filterFlag}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
			>
				<option value="all">All Projects</option>
				<option value="templates">Master Templates</option>
				<option value="locked">Locked / Frozen</option>
				<option value="cohort">Cohort-Assigned</option>
			</select>
		</div>

		{#if authState.canCreateProject}
			<button
				type="button"
				onclick={() => (showCreateForm = !showCreateForm)}
				class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700"
			>
				{showCreateForm ? 'Close' : '+ New Project'}
			</button>
		{/if}
	</div>

	{#if showCreateForm}
		<form
			onsubmit={handleCreateProject}
			class="grid grid-cols-1 items-end gap-2.5 rounded-sm border border-blue-200 bg-blue-50/40 p-3 md:grid-cols-4"
		>
			<label class="block">
				<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">Project Name *</span>
				<input
					type="text"
					bind:value={newName}
					required
					placeholder="e.g. Lab03_Volve_Master"
					class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
				/>
			</label>
			<label class="block">
				<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">Description</span>
				<input
					type="text"
					bind:value={newDesc}
					placeholder="Field or course lab description"
					class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
				/>
			</label>
			<label class="block">
				<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">SSOT Basis</span>
				<select
					bind:value={newBasis}
					class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
				>
					<option value="total">Total (PHIT / SWT)</option>
					<option value="effective">Effective (PHIE / SWE)</option>
				</select>
			</label>
			<div class="flex justify-end gap-2">
				<button
					type="button"
					onclick={() => (showCreateForm = false)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-3 text-xs"
				>
					Cancel
				</button>
				<button
					type="submit"
					disabled={isBusy}
					class="h-7 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white"
				>
					Create Project
				</button>
			</div>
		</form>
	{/if}

	<!-- Typed-Name Delete Confirmation Card -->
	{#if deleteConfirmProject}
		<div class="rounded-sm border border-red-300 bg-red-50 p-3 text-xs text-red-900">
			<div class="font-bold">
				Permanent Deletion Confirmation — Project "{deleteConfirmProject.name}"
			</div>
			<p class="mt-1 text-[11px]">
				This permanently deletes all {deleteConfirmProject.well_count} well(s), curves, core data, and
				Parquet snapshots. Type <code class="mono-num font-bold">{deleteConfirmProject.name}</code> to
				confirm:
			</p>
			<div class="mt-2 flex flex-wrap items-center gap-2">
				<input
					type="text"
					aria-label="Type project name to confirm permanent deletion"
					bind:value={deleteTypedName}
					placeholder={deleteConfirmProject.name}
					class="h-7 w-64 rounded-sm border border-red-300 bg-white px-2 text-xs"
				/>
				<button
					type="button"
					disabled={isBusy || deleteTypedName.trim() !== deleteConfirmProject.name}
					onclick={() => void handleConfirmDeleteProject()}
					class="h-7 rounded-sm bg-red-600 px-3 text-xs font-bold text-white hover:bg-red-700 disabled:opacity-40"
				>
					Permanently Delete
				</button>
				<button
					type="button"
					onclick={() => {
						deleteConfirmProject = null;
						deleteTypedName = '';
					}}
					class="h-7 rounded-sm border border-red-200 bg-white px-3 text-xs text-red-800"
				>
					Cancel
				</button>
			</div>
		</div>
	{/if}

	<!-- Selected Project Members & Governance Panel -->
	{#if managingProject}
		{@const nonMemberUsers = users.filter(
			(u) => u.role !== 'admin' && !managingProject!.members.some((m) => m.user_id === u.user_id)
		)}
		<div class="space-y-3 rounded-sm border border-blue-300 bg-blue-50/40 p-3.5 text-xs">
			<div class="flex items-center justify-between border-b border-blue-200 pb-2">
				<div>
					<span class="font-bold text-[var(--text-primary)]">
						Manage Access &amp; Governance: {managingProject.name}
					</span>
					<span class="mono-num ml-2 text-[10px] text-[var(--text-muted)]">
						ID #{managingProject.project_id}
					</span>
				</div>
				<button
					type="button"
					onclick={() => (managingProject = null)}
					class="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
				>
					Close ×
				</button>
			</div>

			{#if isGlobalAdmin}
				<div class="grid grid-cols-1 items-end gap-2.5 md:grid-cols-3">
					<label class="block">
						<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
							Project Owner
						</span>
						<select
							bind:value={ownerDraft}
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
						>
							<option value="">— No Explicit Owner —</option>
							{#each users as u (u.user_id)}
								<option value={String(u.user_id)}>{u.username} ({u.full_name || u.email})</option>
							{/each}
						</select>
					</label>
					<label class="block">
						<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
							Assigned Cohort
						</span>
						<select
							bind:value={cohortDraft}
							class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
						>
							<option value="">— Standalone Project —</option>
							{#each cohorts as c (c.cohort_id)}
								<option value={String(c.cohort_id)}>{c.code} — {c.name}</option>
							{/each}
						</select>
					</label>
					<div>
						<button
							type="button"
							disabled={isBusy}
							onclick={() => void handleSaveGovernanceMeta()}
							class="h-7 rounded-sm border border-blue-300 bg-white px-3 text-xs font-semibold text-blue-700 hover:bg-blue-50"
						>
							Save Owner / Cohort
						</button>
					</div>
				</div>
			{/if}

			<div class="grid grid-cols-1 gap-3 lg:grid-cols-2">
				<!-- Current Members -->
				<div class="rounded-sm border border-[var(--border-hairline)] bg-white p-2.5">
					<div class="mb-1.5 text-[11px] font-bold text-[var(--text-primary)]">
						Assigned Members ({managingProject.members.length})
					</div>
					{#if managingProject.members.length === 0}
						<div class="py-3 text-center text-[11px] text-[var(--text-muted)]">
							No explicit members assigned (Global Admins retain access).
						</div>
					{:else}
						<div class="max-h-44 space-y-1.5 overflow-y-auto">
							{#each managingProject.members as m (m.user_id)}
								<div class="flex items-center justify-between gap-2 border-b border-slate-100 pb-1">
									<div class="min-w-0">
										<div class="truncate font-semibold">
											{m.username}
											{#if m.is_owner}
												<span class="ml-1 rounded-xs bg-amber-100 px-1 text-[9px] font-bold text-amber-800">
													OWNER
												</span>
											{/if}
										</div>
										<div class="truncate text-[10px] text-[var(--text-muted)]">{m.email}</div>
									</div>
									<select
										aria-label="Project role for {m.username}"
										bind:value={memberRoleDraft[m.user_id]}
										class="h-6 rounded-xs border border-[var(--border-hairline)] px-1.5 py-0 text-[11px]"
									>
										<option value="">Revoke Access</option>
										<option value="viewer">Viewer</option>
										<option value="editor">Editor</option>
										<option value="admin">Project Admin</option>
									</select>
								</div>
							{/each}
						</div>
					{/if}
				</div>

				<!-- Bulk Add Users to This Project -->
				<div class="rounded-sm border border-[var(--border-hairline)] bg-white p-2.5">
					<div class="mb-1.5 flex items-center justify-between">
						<span class="text-[11px] font-bold text-[var(--text-primary)]">
							Bulk Add Users ({bulkAddUserIds.length} selected)
						</span>
						<select
							aria-label="Role for newly added project members"
							bind:value={bulkAddRole}
							class="h-6 rounded-xs border border-[var(--border-hairline)] px-1.5 py-0 text-[11px]"
						>
							<option value="viewer">Add as Viewer</option>
							<option value="editor">Add as Editor</option>
							<option value="admin">Add as Project Admin</option>
						</select>
					</div>
					{#if nonMemberUsers.length === 0}
						<div class="py-3 text-center text-[11px] text-[var(--text-muted)]">
							All standard users are already assigned to this project.
						</div>
					{:else}
						<div class="max-h-44 space-y-1 overflow-y-auto">
							{#each nonMemberUsers as u (u.user_id)}
								<label
									class="flex cursor-pointer items-center gap-2 rounded-xs px-1.5 py-1 hover:bg-[var(--bg-subtle)]"
								>
									<input
										type="checkbox"
										checked={bulkAddUserIds.includes(u.user_id)}
										onchange={() => toggleBulkUserSelection(u.user_id)}
									/>
									<span class="font-medium">{u.username}</span>
									<span class="truncate text-[10px] text-[var(--text-muted)]">
										{u.full_name || u.email}
									</span>
								</label>
							{/each}
						</div>
					{/if}
				</div>
			</div>

			<div class="flex justify-end gap-2">
				<button
					type="button"
					disabled={isBusy}
					onclick={() => void handleSaveProjectMembers()}
					class="h-7 rounded-sm bg-[var(--accent-primary)] px-3.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					Apply Member Changes
				</button>
			</div>
		</div>
	{/if}

	{#if viewMode === 'inventory'}
		<!-- Projects Inventory Table -->
		<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
			<table class="w-full border-collapse text-left text-xs">
				<thead>
					<tr
						class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]"
					>
						<th class="px-3 py-2">Project &amp; Governance</th>
						<th class="px-3 py-2">Owner</th>
						<th class="px-3 py-2">SSOT Basis</th>
						<th class="px-3 py-2 text-right">Wells</th>
						<th class="px-3 py-2 text-right">Members</th>
						<th class="px-3 py-2 text-right">Parquet</th>
						<th class="px-3 py-2 text-right">Actions</th>
					</tr>
				</thead>
				<tbody class="divide-y divide-[var(--border-hairline)]">
					{#if filteredProjects.length === 0}
						<tr>
							<td colspan="7" class="px-4 py-6 text-center text-xs text-[var(--text-muted)]">
								No projects match the current filter.
							</td>
						</tr>
					{:else}
						{#each filteredProjects as p (p.project_id)}
							<tr class="hover:bg-[var(--bg-subtle)]/50">
								<td class="px-3 py-2 align-top">
									<div class="flex flex-wrap items-center gap-1.5">
										<span class="font-semibold text-[var(--text-primary)]">{p.name}</span>
										<span class="mono-num text-[10px] text-[var(--text-muted)]">#{p.project_id}</span>
										{#if p.is_template}
											<span
												class="rounded-xs border border-purple-200 bg-purple-50 px-1.5 py-0.5 text-[9px] font-bold text-purple-800 uppercase"
											>
												Template
											</span>
										{/if}
										{#if p.is_locked}
											<span
												class="rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-0.5 text-[9px] font-bold text-amber-900 uppercase"
											>
												Frozen
											</span>
										{/if}
										{#if p.cohort_code}
											<span
												class="rounded-xs border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 text-[9px] font-semibold text-indigo-800"
											>
												{p.cohort_code}
											</span>
										{/if}
									</div>
									{#if p.description}
										<div class="mt-0.5 max-w-md truncate text-[11px] text-[var(--text-muted)]">
											{p.description}
										</div>
									{/if}
								</td>
								<td class="px-3 py-2 align-top text-[11px]">
									{p.owner_username || '—'}
								</td>
								<td class="mono-num px-3 py-2 align-top text-[11px] uppercase">
									{p.poro_sat_basis === 'effective' ? 'PHIE / SWE' : 'PHIT / SWT'}
								</td>
								<td class="mono-num px-3 py-2 align-top text-right">{p.well_count}</td>
								<td class="mono-num px-3 py-2 align-top text-right">{p.member_count}</td>
								<td class="mono-num px-3 py-2 align-top text-right text-[11px] text-[var(--text-muted)]">
									{formatBytes(p.parquet_bytes)}
								</td>
								<td class="px-3 py-2 align-top text-right">
									{#if resetConfirmProjectId === p.project_id}
										<div class="inline-flex items-center gap-1">
											<span class="text-[10px] font-semibold text-amber-800">Reset to Template?</span>
											<button
												type="button"
												onclick={() => void handleResetFromTemplate(p)}
												class="rounded-xs bg-amber-600 px-2 py-0.5 text-[10px] font-bold text-white"
											>
												Confirm
											</button>
											<button
												type="button"
												onclick={() => (resetConfirmProjectId = null)}
												class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px]"
											>
												Cancel
											</button>
										</div>
									{:else}
										<div class="inline-flex flex-wrap justify-end gap-1">
											<button
												type="button"
												onclick={() => openManageDrawer(p)}
												class="rounded-xs border border-blue-200 bg-blue-50 px-2 py-0.5 text-[10px] font-semibold text-blue-700 hover:bg-blue-100"
											>
												Members ({p.member_count})
											</button>
											<button
												type="button"
												onclick={() => void handleToggleLock(p)}
												class="rounded-xs border px-1.5 py-0.5 text-[10px] font-medium {p.is_locked
													? 'border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'
													: 'border-amber-200 bg-amber-50 text-amber-900 hover:bg-amber-100'}"
											>
												{p.is_locked ? 'Unlock' : 'Freeze'}
											</button>
											<button
												type="button"
												onclick={() => void handleToggleTemplate(p)}
												class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[10px] font-medium text-purple-700 hover:bg-purple-50"
											>
												{p.is_template ? 'Unmark Tpl' : 'Set Template'}
											</button>
											{#if p.template_source_id && !p.is_template}
												<button
													type="button"
													onclick={() => (resetConfirmProjectId = p.project_id)}
													class="rounded-xs border border-amber-300 bg-white px-1.5 py-0.5 text-[10px] font-medium text-amber-800 hover:bg-amber-50"
												>
													Reset Tpl
												</button>
											{/if}
											<button
												type="button"
												onclick={() => {
													deleteConfirmProject = p;
													deleteTypedName = '';
												}}
												class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[10px] font-bold text-red-700 hover:bg-red-100"
											>
												Delete
											</button>
										</div>
									{/if}
								</td>
							</tr>
						{/each}
					{/if}
				</tbody>
			</table>
		</div>
	{:else}
		<!-- Interactive Project Access Matrix with Horizontal Scroll & Sticky User Column -->
		<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
			<table class="w-full border-collapse text-left text-xs">
				<thead>
					<tr
						class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]"
					>
						<th class="sticky left-0 z-10 border-r border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2 min-w-[160px]">
							User
						</th>
						{#each filteredProjects as proj (proj.project_id)}
							<th class="min-w-[130px] px-2.5 py-2">
								<div class="truncate" title={proj.name}>{proj.name}</div>
								{#if proj.is_locked}
									<span class="text-[9px] text-amber-700">FROZEN</span>
								{/if}
							</th>
						{/each}
					</tr>
				</thead>
				<tbody class="divide-y divide-[var(--border-hairline)]">
					{#each users as u (u.user_id)}
						<tr class="hover:bg-[var(--bg-subtle)]/40">
							<td
								class="sticky left-0 z-10 border-r border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 font-semibold"
							>
								<div>{u.username}</div>
								<div class="text-[10px] font-normal text-[var(--text-muted)]">{u.role}</div>
							</td>
							{#each filteredProjects as proj (proj.project_id)}
								{@const pm = proj.members.find((m) => m.user_id === u.user_id)}
								<td class="px-2.5 py-1.5">
									{#if u.role === 'admin'}
										<span
											class="rounded-xs bg-blue-50 px-1.5 py-0.5 text-[10px] font-semibold text-blue-700"
										>
											Global Admin
										</span>
									{:else}
										<div class="flex items-center gap-1">
											<select
												aria-label="Role for {u.username} on {proj.name}"
												value={pm?.project_role || ''}
												onchange={(e) =>
													void handleMatrixCellChange(
														proj.project_id,
														u.user_id,
														(e.currentTarget as HTMLSelectElement).value as
															| ''
															| 'viewer'
															| 'editor'
															| 'admin'
													)}
												class="h-6 w-full rounded-xs border px-1 py-0 text-[10px] font-semibold {pm
													? 'border-emerald-200 bg-emerald-50 text-emerald-800'
													: 'border-[var(--border-hairline)] bg-white text-[var(--text-muted)]'}"
											>
												<option value="">— None —</option>
												<option value="viewer">VIEWER</option>
												<option value="editor">EDITOR</option>
												<option value="admin">ADMIN</option>
											</select>
											{#if pm?.is_owner}
												<span title="Project Owner" class="text-[10px] text-amber-600">★</span>
											{/if}
										</div>
									{/if}
								</td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{/if}
</div>
