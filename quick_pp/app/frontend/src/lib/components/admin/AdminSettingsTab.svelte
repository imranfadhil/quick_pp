<script lang="ts">
	import {
		fetchWorkspaceSettings,
		updateWorkspaceSettings,
		type WorkspaceSettings
	} from '$lib/api/adminClient';

	let {
		onSuccess,
		onError
	}: {
		onSuccess: (msg: string | null) => void;
		onError: (msg: string | null) => void;
	} = $props();

	let settings = $state<WorkspaceSettings | null>(null);
	let isSaving = $state(false);

	let projectCreationPolicy = $state<'all_users' | 'admins_and_instructors' | 'admins_only'>('all_users');
	let defaultMfaPolicy = $state<'required' | 'optional'>('required');
	let aiAssistantPolicy = $state<'enabled' | 'native_only' | 'disabled'>('enabled');
	let openrouterDailyLimit = $state<number>(50);
	let allowedModelsText = $state('');
	let maxActiveJobsPerUser = $state<number>(2);
	let maxProjectsPerUser = $state<number>(0);
	let inviteTtlHours = $state<number>(72);

	let bannerMessage = $state('');
	let bannerLevel = $state<'info' | 'warning' | 'critical'>('info');

	async function loadSettings() {
		try {
			const data = await fetchWorkspaceSettings();
			settings = data;
			projectCreationPolicy = data.project_creation_policy;
			defaultMfaPolicy = data.default_mfa_policy;
			aiAssistantPolicy = data.ai_assistant_policy;
			openrouterDailyLimit = data.openrouter_daily_user_limit;
			allowedModelsText = (data.openrouter_allowed_models || []).join('\n');
			maxActiveJobsPerUser = data.max_active_jobs_per_user;
			maxProjectsPerUser = data.max_projects_per_user;
			inviteTtlHours = data.invite_ttl_hours;
			bannerMessage = data.announcement_banner?.message || '';
			bannerLevel = data.announcement_banner?.level || 'info';
		} catch (err: any) {
			onError(err?.message || 'Failed to load workspace settings');
		}
	}

	async function handleSave(e: Event) {
		e.preventDefault();
		isSaving = true;
		onError(null);
		onSuccess(null);
		try {
			const models = allowedModelsText
				.split(/[\n,]/)
				.map((s) => s.trim())
				.filter(Boolean);
			const trimmedBanner = bannerMessage.trim();
			const updated = await updateWorkspaceSettings({
				project_creation_policy: projectCreationPolicy,
				default_mfa_policy: defaultMfaPolicy,
				ai_assistant_policy: aiAssistantPolicy,
				openrouter_daily_user_limit: Number(openrouterDailyLimit) || 0,
				openrouter_allowed_models: models,
				max_active_jobs_per_user: Number(maxActiveJobsPerUser) || 0,
				max_projects_per_user: Number(maxProjectsPerUser) || 0,
				invite_ttl_hours: Number(inviteTtlHours) || 72,
				announcement_banner: trimmedBanner
					? { message: trimmedBanner, level: bannerLevel }
					: undefined,
				clear_announcement_banner: !trimmedBanner
			});
			settings = updated;
			onSuccess('Workspace governance & university lab settings saved.');
		} catch (err: any) {
			onError(err?.message || 'Failed to save workspace settings');
		} finally {
			isSaving = false;
		}
	}

	$effect(() => {
		void loadSettings();
	});
</script>

{#if !settings}
	<div class="p-6 text-center text-xs text-[var(--text-muted)]">Loading workspace policies…</div>
{:else}
	<form onsubmit={handleSave} class="space-y-4 text-xs">
		<div class="grid grid-cols-1 gap-3 md:grid-cols-2">
			<!-- Access & Auth Policies -->
			<div class="space-y-2.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3.5">
				<div class="font-bold text-[var(--text-primary)]">Access, Identity &amp; Quotas</div>
				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
						Project Creation Policy
					</span>
					<select
						bind:value={projectCreationPolicy}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="all_users">All Authenticated Users (Default)</option>
						<option value="admins_and_instructors">Global Admins &amp; Cohort Instructors/TAs Only</option>
						<option value="admins_only">Global Administrators Only</option>
					</select>
				</label>

				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
						Default Student MFA Policy (Admins &amp; TAs always require TOTP)
					</span>
					<select
						bind:value={defaultMfaPolicy}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="required">Required Globally (Opt-out per Cohort)</option>
						<option value="optional">Optional for Students (Lab Friendly)</option>
					</select>
				</label>

				<div class="grid grid-cols-3 gap-2">
					<label class="block">
						<span class="mb-1 block text-[10px] font-medium text-[var(--text-secondary)]">
							Max Active Jobs / User
						</span>
						<input
							type="number"
							min="0"
							max="50"
							bind:value={maxActiveJobsPerUser}
							class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
						/>
						<span class="text-[10px] text-[var(--text-muted)]">0 = unlimited</span>
					</label>
					<label class="block">
						<span class="mb-1 block text-[10px] font-medium text-[var(--text-secondary)]">
							Max Projects / User
						</span>
						<input
							type="number"
							min="0"
							max="500"
							bind:value={maxProjectsPerUser}
							class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
						/>
						<span class="text-[10px] text-[var(--text-muted)]">0 = unlimited</span>
					</label>
					<label class="block">
						<span class="mb-1 block text-[10px] font-medium text-[var(--text-secondary)]">
							Invite Expiry (Hours)
						</span>
						<input
							type="number"
							min="1"
							max="720"
							bind:value={inviteTtlHours}
							class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
						/>
					</label>
				</div>
			</div>

			<!-- AI Assistant & Exam Integrity -->
			<div class="space-y-2.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3.5">
				<div class="font-bold text-[var(--text-primary)]">AI Assistant, Exam Mode &amp; LLM Budget</div>
				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
						Global AI Assistant Policy (Overridable per Cohort)
					</span>
					<select
						bind:value={aiAssistantPolicy}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="enabled">Enabled (All Configured Providers)</option>
						<option value="native_only">Built-in Petrophysical Agent Only (No External LLMs)</option>
						<option value="disabled">Disabled Globally (Exam / Assessment Mode)</option>
					</select>
				</label>

				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
						External LLM Daily Quota per Student (Requests / UTC Day; 0 = unlimited)
					</span>
					<input
						type="number"
						min="0"
						max="10000"
						bind:value={openrouterDailyLimit}
						class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>

				<label class="block">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
						Allowed OpenRouter Models (1 per line; leave empty to allow full catalog)
					</span>
					<textarea
						bind:value={allowedModelsText}
						rows="3"
						placeholder="deepseek/deepseek-chat&#10;openai/gpt-4o-mini"
						class="mono-num w-full rounded-sm border border-[var(--border-hairline)] bg-white p-2 text-[11px]"
					></textarea>
				</label>
			</div>
		</div>

		<!-- Live Workspace Announcement Banner -->
		<div class="space-y-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3.5">
			<div class="font-bold text-[var(--text-primary)]">Live Workspace Announcement Banner</div>
			<div class="grid grid-cols-1 gap-2.5 md:grid-cols-4">
				<label class="block md:col-span-3">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">
						Banner Message (leave blank to clear)
					</span>
					<input
						type="text"
						maxlength="500"
						bind:value={bannerMessage}
						placeholder="e.g. Lab 3 workspaces freeze at 17:00 UTC — save your interpretation parameters."
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-xs"
					/>
				</label>
				<label class="block">
					<span class="mb-1 block text-[11px] text-[var(--text-secondary)]">Severity</span>
					<select
						bind:value={bannerLevel}
						class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-white px-2 py-0 text-xs"
					>
						<option value="info">Info (Blue)</option>
						<option value="warning">Warning (Amber)</option>
						<option value="critical">Critical (Red)</option>
					</select>
				</label>
			</div>
		</div>

		<div class="flex justify-end">
			<button
				type="submit"
				disabled={isSaving}
				class="h-8 rounded-sm bg-[var(--accent-primary)] px-4 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
			>
				{isSaving ? 'Saving Settings…' : 'Save Workspace Settings'}
			</button>
		</div>
	</form>
{/if}
