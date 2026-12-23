<script lang="ts">
	import {
		bulkUpdateProjectMembers,
		fetchProjectMembers,
		type ProjectMembersResponse
	} from '$lib/api/adminClient';
	import { authState } from '$lib/state/auth.svelte';

	let data = $state<ProjectMembersResponse | null>(null);
	let roleDraft = $state<Record<number, '' | 'viewer' | 'editor' | 'admin'>>({});
	let addUserId = $state<string>('');
	let addRole = $state<'viewer' | 'editor' | 'admin'>('editor');
	let isLoading = $state(false);
	let isSaving = $state(false);
	let errorMsg = $state<string | null>(null);
	let successMsg = $state<string | null>(null);

	let projectId = $derived(authState.projectMembersModalProjectId);

	$effect(() => {
		if (projectId != null) {
			void loadMembers(projectId);
		} else {
			data = null;
			errorMsg = null;
			successMsg = null;
		}
	});

	function handleKeydown(e: KeyboardEvent) {
		if (e.key === 'Escape' && projectId != null) {
			authState.projectMembersModalProjectId = null;
		}
	}

	async function loadMembers(pid: number) {
		isLoading = true;
		errorMsg = null;
		try {
			const res = await fetchProjectMembers(pid);
			data = res;
			const map: Record<number, '' | 'viewer' | 'editor' | 'admin'> = {};
			for (const m of res.members) {
				map[m.user_id] = m.project_role;
			}
			roleDraft = map;
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to load project members';
		} finally {
			isLoading = false;
		}
	}

	async function handleSave() {
		if (!data) return;
		isSaving = true;
		errorMsg = null;
		successMsg = null;
		try {
			const assignments: Array<{ user_id: number; role: '' | 'viewer' | 'editor' | 'admin' }> = [];
			for (const [uid, role] of Object.entries(roleDraft)) {
				assignments.push({ user_id: Number(uid), role });
			}
			if (addUserId) {
				assignments.push({ user_id: Number(addUserId), role: addRole });
			}
			await bulkUpdateProjectMembers(data.project_id, assignments);
			addUserId = '';
			successMsg = 'Project member access updated.';
			await loadMembers(data.project_id);
		} catch (err: any) {
			errorMsg = err?.message || 'Failed to update project members';
		} finally {
			isSaving = false;
		}
	}
</script>

<svelte:window onkeydown={handleKeydown} />

{#if projectId != null}
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-[1px]"
	>
		<div
			role="dialog"
			aria-modal="true"
			aria-labelledby="project-members-dialog-title"
			class="flex max-h-[82vh] w-full max-w-2xl flex-col overflow-hidden rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-xl"
		>
			<div
				class="flex h-10 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4"
			>
				<h2 id="project-members-dialog-title" class="text-xs font-bold text-[var(--text-primary)]">
					Project Members &amp; Access{data ? ` — ${data.project_name}` : ''}
				</h2>
				<button
					type="button"
					aria-label="Close project members dialog"
					onclick={() => (authState.projectMembersModalProjectId = null)}
					class="flex h-6 w-6 items-center justify-center rounded-xs text-sm font-bold text-[var(--text-secondary)] hover:bg-red-50 hover:text-red-600"
				>
					×
				</button>
			</div>

			<div class="min-h-0 flex-1 space-y-3 overflow-y-auto p-4 text-xs">
				{#if errorMsg}
					<div class="rounded-sm border border-red-200 bg-red-50 px-3 py-2 text-red-700">{errorMsg}</div>
				{/if}
				{#if successMsg}
					<div class="rounded-sm border border-emerald-200 bg-emerald-50 px-3 py-2 text-emerald-800">
						{successMsg}
					</div>
				{/if}

				{#if isLoading || !data}
					<div class="py-8 text-center text-[var(--text-muted)]">Loading project members…</div>
				{:else}
					{@const addable = data.available_users.filter(
						(u) => u.global_role !== 'admin' && !data!.members.some((m) => m.user_id === u.user_id)
					)}
					<div class="flex flex-wrap items-end gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5">
						<label class="flex-1">
							<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Add User to Project</span>
							<select
								bind:value={addUserId}
								class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
							>
								<option value="">— Select Active User —</option>
								{#each addable as u (u.user_id)}
									<option value={String(u.user_id)}>
										{u.username} ({u.full_name || u.email})
									</option>
								{/each}
							</select>
						</label>
						<label class="block">
							<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">Role</span>
							<select
								bind:value={addRole}
								class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
							>
								<option value="viewer">Viewer</option>
								<option value="editor">Editor</option>
								<option value="admin">Project Admin</option>
							</select>
						</label>
					</div>

					<div class="overflow-x-auto rounded-sm border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-xs">
							<thead>
								<tr class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[10px] font-semibold uppercase text-[var(--text-muted)]">
									<th class="px-3 py-2">Member</th>
									<th class="px-3 py-2 text-right">Project Role</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#if data.members.length === 0}
									<tr>
										<td colspan="2" class="px-3 py-4 text-center text-[var(--text-muted)]">
											No explicit project members yet.
										</td>
									</tr>
								{:else}
									{#each data.members as m (m.user_id)}
										<tr>
											<td class="px-3 py-2">
												<div class="font-semibold">
													{m.username}
													{#if m.is_owner}
														<span class="ml-1 rounded-xs bg-amber-100 px-1 text-[9px] font-bold text-amber-800">
															OWNER
														</span>
													{/if}
												</div>
												<div class="text-[11px] text-[var(--text-muted)]">{m.email}</div>
											</td>
											<td class="px-3 py-2 text-right">
												<select
													aria-label="Role for {m.username}"
													bind:value={roleDraft[m.user_id]}
													disabled={m.global_role === 'admin' && !authState.isAdmin}
													class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
												>
													<option value="">Revoke Access</option>
													<option value="viewer">Viewer (Read-Only)</option>
													<option value="editor">Editor</option>
													<option value="admin">Project Admin</option>
												</select>
											</td>
										</tr>
									{/each}
								{/if}
							</tbody>
						</table>
					</div>
				{/if}
			</div>

			<div
				class="flex shrink-0 items-center justify-end gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-2.5"
			>
				<button
					type="button"
					onclick={() => (authState.projectMembersModalProjectId = null)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-3 text-xs"
				>
					Close
				</button>
				<button
					type="button"
					disabled={isSaving || !data}
					onclick={() => void handleSave()}
					class="h-7 rounded-sm bg-[var(--accent-primary)] px-3.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					{isSaving ? 'Saving…' : 'Save Access'}
				</button>
			</div>
		</div>
	</div>
{/if}
