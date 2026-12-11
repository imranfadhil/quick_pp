<script lang="ts">
	import { workbench } from '$lib/state/workbench.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { buildAvailabilityInputs } from '$lib/state/crossplotInputs';
	import { crossplotAvailability, familyViews, VIEW_META } from '$lib/utils/crossplotFamilies';
	import { crossplotLabel, type CrossplotId } from '$lib/utils/crossplots';

	let family = $derived(workbench.effectiveFamily);
	let active = $derived(workbench.effectiveCrossplot);
	let inputs = $derived(buildAvailabilityInputs());
	let segments = $derived(
		(family ? familyViews(family) : []).map((id) => {
			const availability = crossplotAvailability(id, inputs);
			const full = crossplotLabel(
				id,
				workbench.scope === 'multi-well' ? projectData.drtMethod : 'fzi'
			);
			const missing = availability.missing.length
				? ` Requires ${availability.missing.join(', ')}.`
				: '';
			return {
				id,
				label: VIEW_META[id].shortLabel,
				enabled: availability.available,
				title: `${full}. ${VIEW_META[id].description}${missing}`
			};
		})
	);

	let buttons = $state<Record<string, HTMLButtonElement | undefined>>({});

	function select(id: CrossplotId, enabled: boolean) {
		if (enabled) workbench.selectCrossplotView(id);
	}

	function onKeydown(event: KeyboardEvent) {
		const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End'];
		if (!keys.includes(event.key)) return;
		const enabled = segments.filter((segment) => segment.enabled);
		if (enabled.length === 0) return;
		event.preventDefault();
		const current = enabled.findIndex((segment) => segment.id === active);
		let next = current;
		if (event.key === 'ArrowRight') next = (current + 1) % enabled.length;
		else if (event.key === 'ArrowLeft') next = (current - 1 + enabled.length) % enabled.length;
		else if (event.key === 'Home') next = 0;
		else next = enabled.length - 1;
		const target = enabled[Math.max(next, 0)];
		workbench.selectCrossplotView(target.id);
		buttons[target.id]?.focus();
	}

	// Keep the active segment visible when the row scrolls horizontally.
	$effect(() => {
		if (active) buttons[active]?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
	});
</script>

{#if segments.length > 1}
	<div
		role="tablist"
		aria-label="Crossplot view"
		tabindex="-1"
		onkeydown={onKeydown}
		class="inline-flex max-w-full min-w-0 overflow-x-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
	>
		{#each segments as segment (segment.id)}
			<button
				bind:this={buttons[segment.id]}
				type="button"
				role="tab"
				aria-selected={segment.id === active}
				aria-disabled={!segment.enabled}
				tabindex={segment.id === active ? 0 : -1}
				title={segment.title}
				onclick={() => select(segment.id, segment.enabled)}
				class="h-5 shrink-0 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {segment.id ===
				active
					? 'bg-blue-600 font-semibold text-white'
					: segment.enabled
						? 'text-[var(--text-secondary)] hover:bg-slate-100'
						: 'cursor-not-allowed text-[var(--text-muted)] opacity-50'}"
			>
				{segment.label}
			</button>
		{/each}
	</div>
{/if}
