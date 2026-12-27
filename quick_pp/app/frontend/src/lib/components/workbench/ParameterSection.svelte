<script lang="ts">
	import { untrack, type Snippet } from 'svelte';
	import { workbench } from '$lib/state/workbench.svelte';

	interface Props {
		title: string;
		badge?: string;
		defaultOpen?: boolean;
		children: Snippet;
	}

	let { title, badge, defaultOpen = false, children }: Props = $props();
	let open = $state(false);
	let lastSeenSeq = workbench.sectionBulkAction.seq;
	let initialized = false;

	$effect(() => {
		if (initialized) return;
		initialized = true;
		untrack(() => {
			if (workbench.sectionFocusMode) {
				if (workbench.focusedSectionTitle === title) {
					open = true;
				} else if (defaultOpen && !workbench.focusedSectionTitle) {
					workbench.focusedSectionTitle = title;
					open = true;
				} else {
					open = false;
				}
			} else {
				open = defaultOpen;
			}
		});
	});

	$effect(() => {
		const action = workbench.sectionBulkAction;
		if (action.seq !== lastSeenSeq) {
			lastSeenSeq = action.seq;
			if (action.type === 'expand-all') {
				open = true;
			} else if (action.type === 'collapse-all') {
				open = false;
			} else if (action.type === 'focus') {
				open = workbench.focusedSectionTitle === title;
			}
		}
	});

	function handleToggle() {
		const nextOpen = !open;
		open = nextOpen;
		if (nextOpen) {
			workbench.focusedSectionTitle = title;
			if (workbench.sectionFocusMode) {
				workbench.triggerSectionFocus(title);
			}
		} else if (workbench.focusedSectionTitle === title) {
			workbench.focusedSectionTitle = null;
		}
	}
</script>

<div
	class="border-b border-[var(--border-strong)] bg-[var(--bg-surface)] transition-colors {open
		? 'border-l-[3px] border-l-[var(--scope-accent)]'
		: 'border-l-[3px] border-l-transparent'}"
>
	<button
		type="button"
		onclick={handleToggle}
		aria-expanded={open}
		class="flex h-7 w-full items-center justify-between px-2.5 text-left text-[11px] font-semibold tracking-wide uppercase transition-colors {open
			? 'bg-[var(--scope-accent-soft)] text-[var(--text-primary)] hover:brightness-97'
			: 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:bg-[#dce5f0] hover:text-[var(--text-primary)]'}"
	>
		<span class="flex items-center gap-1.5 truncate">
			<span
				class="inline-block w-3 text-[10px] {open
					? 'text-[var(--scope-accent)]'
					: 'text-[var(--text-muted)]'}"
			>
				{open ? '▾' : '▸'}
			</span>
			<span class="truncate">{title}</span>
		</span>
		{#if badge}
			<span
				class="mono-num shrink-0 whitespace-nowrap rounded-sm border px-1.5 py-0.2 text-[10px] font-medium {open
					? 'border-[var(--scope-accent)]/35 bg-[var(--bg-surface)] text-[var(--scope-accent)]'
					: 'border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
			>
				{badge}
			</span>
		{/if}
	</button>

	{#if open}
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div
			onpointerdown={() => {
				workbench.focusedSectionTitle = title;
			}}
			onfocusin={() => {
				workbench.focusedSectionTitle = title;
			}}
			class="space-y-1 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-2"
		>
			{@render children()}
		</div>
	{/if}
</div>
