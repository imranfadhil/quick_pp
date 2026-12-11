<script lang="ts">
	import { projectData } from '$lib/state/projectData.svelte';
	import { DEFAULT_SECTION_WELL_CAP } from '$lib/utils/multiWellSection';

	interface Props {
		open: boolean;
		onclose: () => void;
	}

	let { open, onclose }: Props = $props();
	let search = $state('');

	let globalWellSet = $derived.by(() => {
		if (
			projectData.wells.length > 0 &&
			projectData.selectedWellNames.length > 0 &&
			projectData.selectedWellNames.length < projectData.wells.length
		) {
			return new Set(projectData.selectedWellNames);
		}
		return null;
	});

	let filteredWells = $derived.by(() => {
		const q = search.trim().toLowerCase();
		return projectData.wells.filter((w) => {
			if (q && !w.name.toLowerCase().includes(q)) return false;
			return true;
		});
	});

	let displayedSet = $derived(new Set(projectData.sectionDisplayWells));

	function selectCoredWells() {
		const cored = projectData.wells
			.filter((w) => (w.core_sample_count ?? w.core_samples_count ?? 0) > 0)
			.map((w) => w.name);
		if (cored.length > 0) projectData.setSectionDisplayWells(cored, true);
	}

	function selectTvdWells() {
		const withTvd = projectData.wells
			.filter((w) => projectData.wellHasTvd(w))
			.map((w) => w.name);
		if (withTvd.length > 0) projectData.setSectionDisplayWells(withTvd, true);
	}
</script>

{#if open}
	<!-- Backdrop to close on outside click -->
	<div
		role="presentation"
		class="fixed inset-0 z-40"
		onclick={onclose}
	></div>
	<div
		role="dialog"
		aria-label="Select wells for Multi-Well Section"
		class="absolute top-8 left-0 z-50 w-80 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 shadow-xl"
	>
		<div class="mb-1.5 flex items-center justify-between gap-2">
			<div>
				<div class="text-xs font-semibold text-[var(--text-primary)]">
					Section Display Wells ({projectData.sectionDisplayWells.length}/{projectData.wells.length})
				</div>
				<div class="text-[9.5px] text-[var(--text-muted)]">
					Controls center canvas only · analysis scope stays in top Filter
				</div>
			</div>
			<button
				type="button"
				onclick={onclose}
				class="flex h-5 w-5 items-center justify-center rounded-xs text-xs text-[var(--text-muted)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
				title="Close"
			>
				×
			</button>
		</div>

		<!-- Quick Preset Chips -->
		<div class="mb-2 flex flex-wrap items-center gap-1 text-[10px]">
			<button
				type="button"
				onclick={() => projectData.resetSectionDisplayWellsToDefault()}
				class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:text-blue-700"
				title="Auto-select top {DEFAULT_SECTION_WELL_CAP} key wells (TVD + evaluated + core)"
			>
				Top {Math.min(DEFAULT_SECTION_WELL_CAP, projectData.wells.length)} Key
			</button>
			<button
				type="button"
				onclick={selectCoredWells}
				class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:text-blue-700"
			>
				Cored
			</button>
			<button
				type="button"
				onclick={selectTvdWells}
				class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:text-blue-700"
			>
				With TVD
			</button>
			<button
				type="button"
				onclick={() => projectData.showAllSectionWells()}
				class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-medium text-blue-700 hover:border-blue-400 hover:bg-blue-50"
			>
				All ({projectData.wells.length})
			</button>
		</div>

		<!-- Search input -->
		<input
			type="text"
			bind:value={search}
			placeholder="Filter wells..."
			class="mb-1.5 h-6.5 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 text-[11px] text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none"
		/>

		<!-- Scrollable Well List -->
		<div
			class="max-h-56 space-y-0.5 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1"
		>
			{#each filteredWells as w (w.name)}
				{@const isShown = displayedSet.has(w.name)}
				{@const hasTvd = projectData.wellHasTvd(w)}
				{@const coreCnt = w.core_sample_count ?? w.core_samples_count ?? 0}
				{@const excludedByGlobal = globalWellSet !== null && !globalWellSet.has(w.name)}
				<label
					class="flex cursor-pointer items-center justify-between gap-1.5 rounded-xs px-1.5 py-1 text-[11px] transition-colors hover:bg-[var(--bg-subtle)] {excludedByGlobal
						? 'opacity-45'
						: ''}"
					title={excludedByGlobal
						? 'Filtered out by global Top Bar well filter'
						: `Toggle ${w.name} in section`}
				>
					<span class="flex min-w-0 items-center gap-1.5">
						<input
							type="checkbox"
							checked={isShown}
							onchange={() => projectData.toggleSectionDisplayWell(w.name)}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
						/>
						<span class="mono-num truncate font-medium text-[var(--text-primary)]">
							{w.name}
						</span>
					</span>
					<span class="flex shrink-0 items-center gap-1 text-[9px]">
						{#if hasTvd}
							<span class="rounded-2xs bg-sky-100 px-1 font-semibold text-sky-800">
								TVD
							</span>
						{:else}
							<span class="rounded-2xs bg-amber-100 px-1 font-semibold text-amber-800">
								MD
							</span>
						{/if}
						{#if coreCnt > 0}
							<span class="rounded-2xs bg-emerald-100 px-1 font-semibold text-emerald-800">
								C:{coreCnt}
							</span>
						{/if}
					</span>
				</label>
			{/each}
			{#if filteredWells.length === 0}
				<div class="py-3 text-center text-[11px] text-[var(--text-muted)]">
					No matching wells
				</div>
			{/if}
		</div>

		<div class="mt-1.5 flex items-center justify-between text-[9.5px] text-[var(--text-muted)]">
			<span>
				{projectData.sectionHasUserSelection
					? '✓ Selection remembered for this project'
					: `Default cap (${DEFAULT_SECTION_WELL_CAP} key wells)`}
			</span>
			<button
				type="button"
				onclick={onclose}
				class="font-semibold text-[var(--accent-primary)] hover:underline"
			>
				Done
			</button>
		</div>
	</div>
{/if}
