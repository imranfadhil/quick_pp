<script lang="ts">
	import { untrack } from 'svelte';
	import { postJson } from '$lib/api/client';
	import { authState } from '$lib/state/auth.svelte';

	let ownFullName = $state('');
	let isSavingProfile = $state(false);
	let curPassword = $state('');
	let newOwnPassword = $state('');
	let ownTotpCode = $state('');
	let ownError = $state<string | null>(null);
	let ownSuccess = $state<string | null>(null);
	let isSavingOwn = $state(false);

	$effect(() => {
		if (authState.accountModalOpen) {
			untrack(() => {
				ownFullName = authState.user?.full_name || '';
				ownError = null;
				ownSuccess = null;
			});
		}
	});

	function handleKeydown(e: KeyboardEvent) {
		if (e.key === 'Escape' && authState.accountModalOpen) {
			authState.accountModalOpen = false;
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
				totp_code: ownTotpCode.replace(/\s+/g, '') || '000000'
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
</script>

<svelte:window onkeydown={handleKeydown} />

{#if authState.accountModalOpen && authState.user}
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-[1px]"
	>
		<div
			role="dialog"
			aria-modal="true"
			aria-labelledby="account-security-dialog-title"
			class="w-full max-w-md overflow-hidden rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-xl"
		>
			<div
				class="flex h-10 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4"
			>
				<h2 id="account-security-dialog-title" class="text-xs font-bold text-[var(--text-primary)]">
					Account Security &amp; Profile
				</h2>
				<button
					type="button"
					aria-label="Close account security modal"
					onclick={() => (authState.accountModalOpen = false)}
					class="flex h-6 w-6 items-center justify-center rounded-xs text-sm font-bold text-[var(--text-secondary)] hover:bg-red-50 hover:text-red-600"
				>
					×
				</button>
			</div>

			<div class="space-y-3 p-4 text-xs">
				<div class="space-y-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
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
					<div class="flex items-center gap-2 pt-1 text-[11px]">
						{#if authState.user.mfa_enabled}
							<span class="font-semibold text-emerald-700">✓ TOTP MFA Enabled</span>
						{:else}
							<span class="font-medium text-amber-700">○ TOTP MFA Not Enrolled</span>
						{/if}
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
					<div class="text-xs font-semibold text-[var(--text-primary)]">Profile Display Name</div>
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
								{isSavingProfile ? 'Saving…' : 'Save Name'}
							</button>
						</div>
					</label>
				</form>

				<form onsubmit={handleChangeOwnPassword} class="space-y-2.5">
					<div class="text-xs font-semibold text-[var(--text-primary)]">Change Permanent Password</div>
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
					{#if authState.user.mfa_enabled}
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
					{/if}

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
							{isSavingOwn ? 'Updating…' : 'Update Password'}
						</button>
					</div>
				</form>
			</div>
		</div>
	</div>
{/if}
