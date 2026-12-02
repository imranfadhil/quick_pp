<script lang="ts">
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtDepth } from '$lib/utils/formatters';
	import {
		applyZoneClick,
		fillGapsBetweenSelected,
		getShiftPreviewSet,
		getZoneGapInfo,
		invertZoneSelection,
		selectZoneRange,
		type OrderedZoneItem
	} from '$lib/utils/zoneFilter';

	interface Props {
		zones: OrderedZoneItem[];
		selected: string[];
		onchange: (next: string[]) => void;
		variant?: 'list' | 'chips';
		depthUnit?: 'm' | 'ft';
		title?: string;
		/** Show an explicit "All Zones" reset chip in `chips` variant. */
		showAllZonesChip?: boolean;
		/** Use extra-compact typography for dense multi-well sub-panels. */
		compact?: boolean;
	}

	let {
		zones,
		selected,
		onchange,
		variant = 'list',
		depthUnit = 'm',
		title = 'Formation Zones',
		showAllZonesChip = false,
		compact = false
	}: Props = $props();

	let searchQuery = $state('');
	let anchorZone = $state<string | null>(null);
	let hoveredZone = $state<string | null>(null);
	let isShiftHeld = $state(false);
	let rangeFrom = $state('');
	let rangeTo = $state('');
	let showChipRangeBar = $state(false);

	let orderedNames = $derived(zones.map((z) => z.name));
	let selectedSet = $derived(new Set(selected));

	let visibleZones = $derived.by(() => {
		const q = searchQuery.trim().toLowerCase();
		if (!q) return zones;
		return zones.filter((z) => z.name.toLowerCase().includes(q));
	});

	let visibleNames = $derived(visibleZones.map((z) => z.name));

	let selectedInListCount = $derived(
		orderedNames.reduce((acc, name) => acc + (selectedSet.has(name) ? 1 : 0), 0)
	);

	let gapInfo = $derived(getZoneGapInfo(orderedNames, selected));

	let shiftPreviewSet = $derived(
		isShiftHeld && anchorZone && hoveredZone
			? getShiftPreviewSet(visibleNames, anchorZone, hoveredZone)
			: new Set<string>()
	);

	let shiftPreviewWillSelect = $derived(anchorZone ? selectedSet.has(anchorZone) : true);

	let rangeCount = $derived.by(() => {
		const a = orderedNames.indexOf(rangeFrom);
		const b = orderedNames.indexOf(rangeTo);
		if (a === -1 || b === -1) return 0;
		return Math.abs(b - a) + 1;
	});

	// Keep range dropdown defaults valid when available zones change
	$effect(() => {
		if (orderedNames.length === 0) {
			rangeFrom = '';
			rangeTo = '';
			return;
		}
		if (!rangeFrom || !orderedNames.includes(rangeFrom)) {
			rangeFrom = orderedNames[0];
		}
		if (!rangeTo || !orderedNames.includes(rangeTo)) {
			rangeTo = orderedNames[orderedNames.length - 1];
		}
		if (anchorZone && !orderedNames.includes(anchorZone)) {
			anchorZone = null;
		}
	});

	function handleZoneClick(name: string, shiftKey: boolean) {
		const res = applyZoneClick({
			orderedNames: visibleNames,
			selected,
			clicked: name,
			anchor: anchorZone,
			shiftKey
		});
		anchorZone = res.anchor;
		onchange(res.selected);
	}

	function handleRangeApply(mode: 'replace' | 'add') {
		if (!rangeFrom || !rangeTo) return;
		const next = selectZoneRange({
			orderedNames,
			selected,
			fromZone: rangeFrom,
			toZone: rangeTo,
			mode
		});
		anchorZone = rangeTo;
		onchange(next);
	}

	function handleFillGaps() {
		const next = fillGapsBetweenSelected(orderedNames, selected);
		onchange(next);
	}

	function handleSelectAllVisible() {
		const nextSet = new Set(selected);
		for (const name of visibleNames) nextSet.add(name);
		const next = orderedNames.filter((n) => nextSet.has(n));
		onchange(next);
	}

	function handleInvert() {
		onchange(invertZoneSelection(orderedNames, selected));
	}

	function handleClear() {
		anchorZone = null;
		onchange([]);
	}

	function formatItemDepth(item: OrderedZoneItem): string {
		if (item.depth === null || !Number.isFinite(item.depth)) return '';
		const prefix = item.depthSource === 'median' ? '~' : '';
		return `${prefix}${fmtDepth(depthFromMeters(item.depth, depthUnit), depthUnit)}`;
	}
</script>

<svelte:window
	onkeydown={(e) => {
		if (e.key === 'Shift') isShiftHeld = true;
	}}
	onkeyup={(e) => {
		if (e.key === 'Shift') isShiftHeld = false;
	}}
	onblur={() => {
		isShiftHeld = false;
	}}
/>

{#if variant === 'list'}
	<div class="mb-2 select-none">
		<!-- Header: Title, Count, Quick Actions -->
		<div class="mb-1 flex items-center justify-between gap-2">
			<span class="text-[10px] font-semibold text-[var(--text-muted)] uppercase">
				{title}
				{#if selectedInListCount > 0}
					<span class="mono-num text-[var(--accent-primary)]">
						({selectedInListCount}/{zones.length})
					</span>
				{:else}
					<span class="mono-num font-normal">({zones.length})</span>
				{/if}
			</span>
			<div class="flex items-center gap-1.5 text-[10px]">
				<button
					type="button"
					onclick={handleSelectAllVisible}
					title={searchQuery.trim()
						? 'Select all matching zones'
						: 'Select all zones (so you can uncheck specific ones)'}
					class="font-medium text-blue-600 hover:underline"
				>
					{searchQuery.trim() ? `All (${visibleZones.length})` : 'All'}
				</button>
				{#if selectedInListCount > 0}
					<span class="text-[var(--text-muted)]">·</span>
					<button
						type="button"
						onclick={handleInvert}
						title="Invert zone selection"
						class="font-medium text-slate-600 hover:underline"
					>
						Invert
					</button>
					<span class="text-[var(--text-muted)]">·</span>
					<button
						type="button"
						onclick={handleClear}
						title="Clear zone filter (includes all zones)"
						class="font-medium text-slate-600 hover:underline"
					>
						Clear
					</button>
				{/if}
			</div>
		</div>

		<!-- Explicit From -> To Range Picker (when 3+ zones exist) -->
		{#if zones.length >= 3}
			<div
				class="mb-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<div class="mb-1 flex items-center justify-between text-[10px] text-[var(--text-muted)]">
					<span class="font-medium">Range (stratigraphic)</span>
					{#if rangeCount > 0}
						<span class="mono-num">{rangeCount} zone{rangeCount === 1 ? '' : 's'}</span>
					{/if}
				</div>
				<div class="flex items-center gap-1">
					<select
						aria-label="From zone"
						bind:value={rangeFrom}
						class="h-6 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[11px] text-[var(--text-primary)]"
					>
						{#each zones as z (z.name)}
							<option value={z.name}>{z.name}</option>
						{/each}
					</select>
					<span class="shrink-0 text-[10px] text-[var(--text-muted)]">→</span>
					<select
						aria-label="To zone"
						bind:value={rangeTo}
						class="h-6 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[11px] text-[var(--text-primary)]"
					>
						{#each zones as z (z.name)}
							<option value={z.name}>{z.name}</option>
						{/each}
					</select>
				</div>
				<div class="mt-1 flex items-center justify-end gap-1">
					<button
						type="button"
						onclick={() => handleRangeApply('replace')}
						class="h-5 rounded-xs border border-blue-200 bg-blue-50 px-1.5 text-[10px] font-medium text-blue-700 hover:bg-blue-100"
						title="Replace current zone selection with this range"
					>
						Select
					</button>
					{#if selectedInListCount > 0}
						<button
							type="button"
							onclick={() => handleRangeApply('add')}
							class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
							title="Add this range to the current zone selection"
						>
							+ Add
						</button>
					{/if}
				</div>
			</div>
		{/if}

		<!-- Search input when there are many zones -->
		{#if zones.length >= 6}
			<div class="relative mb-1.5">
				<input
					type="text"
					bind:value={searchQuery}
					placeholder="Filter zones…"
					class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] pr-6 pl-2 text-[11px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
				/>
				{#if searchQuery}
					<button
						type="button"
						onclick={() => (searchQuery = '')}
						aria-label="Clear zone search"
						class="absolute top-1/2 right-1.5 -translate-y-1/2 text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
					>
						×
					</button>
				{/if}
			</div>
		{/if}

		<!-- One-click Fill Gap banner when 2+ non-contiguous zones are selected -->
		{#if gapInfo.missingCount > 0}
			<div
				class="mb-1.5 flex items-center justify-between gap-2 rounded-xs border border-blue-200 bg-blue-50/70 px-2 py-1 text-[10px] text-blue-800"
			>
				<span class="truncate">
					{gapInfo.missingCount} unselected between
					<strong>{gapInfo.firstZone}</strong> &amp; <strong>{gapInfo.lastZone}</strong>
				</span>
				<button
					type="button"
					onclick={handleFillGaps}
					class="shrink-0 rounded-xs bg-blue-600 px-1.5 py-0.5 text-[10px] font-semibold text-white hover:bg-blue-700"
				>
					Fill {gapInfo.missingCount}
				</button>
			</div>
		{/if}

		<!-- Scrollable Stratigraphic Checklist -->
		<div
			class="max-h-56 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1"
			onmouseleave={() => (hoveredZone = null)}
			role="group"
			aria-label={title}
		>
			{#if visibleZones.length === 0}
				<div class="py-3 text-center text-[11px] text-[var(--text-muted)]">
					No zones match "{searchQuery}"
				</div>
			{:else}
				{#each visibleZones as z, idx (z.name)}
					{@const isSelected = selectedSet.has(z.name)}
					{@const prevSelected = idx > 0 && selectedSet.has(visibleZones[idx - 1].name)}
					{@const nextSelected =
						idx < visibleZones.length - 1 && selectedSet.has(visibleZones[idx + 1].name)}
					{@const inPreview = shiftPreviewSet.has(z.name)}
					{@const depthLabel = formatItemDepth(z)}
					<button
						type="button"
						role="checkbox"
						aria-checked={isSelected}
						onclick={(e) => handleZoneClick(z.name, e.shiftKey)}
						onmouseenter={() => (hoveredZone = z.name)}
						title={z.inActiveWell
							? `${z.name}${depthLabel ? ` (${depthLabel})` : ''} — Shift+click to select range`
							: `${z.name}${depthLabel ? ` (project median ${depthLabel})` : ''} — Shift+click to select range`}
						class="relative flex w-full cursor-pointer items-center justify-between gap-1.5 px-1.5 py-0.5 text-left text-xs transition-colors {inPreview
							? shiftPreviewWillSelect
								? 'bg-blue-100/80 text-blue-900'
								: 'bg-rose-50 text-rose-800'
							: isSelected
								? 'bg-blue-50/75 text-[var(--text-primary)]'
								: 'text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]'} {!prevSelected &&
						!nextSelected
							? 'rounded-xs'
							: !prevSelected
								? 'rounded-t-xs'
								: !nextSelected
									? 'rounded-b-xs'
									: ''}"
					>
						{#if isSelected}
							<span
								aria-hidden="true"
								class="pointer-events-none absolute top-0 bottom-0 left-0 w-0.5 bg-blue-500 {!prevSelected
									? 'rounded-t-xs'
									: ''} {!nextSelected ? 'rounded-b-xs' : ''}"
							></span>
						{/if}
						<span class="flex min-w-0 items-center gap-1.5">
							<span
								aria-hidden="true"
								class="flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-xs border text-[9px] font-bold {isSelected
									? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-transparent'}"
							>
								✓
							</span>
							<span
								class="truncate {isSelected ? 'font-medium' : ''} {!z.inActiveWell &&
								z.depthSource === 'median'
									? 'text-[var(--text-secondary)]'
									: ''}"
							>
								{z.name}
							</span>
						</span>
						{#if depthLabel}
							<span class="mono-num shrink-0 text-[10px] text-[var(--text-muted)]">
								{depthLabel}
							</span>
						{/if}
					</button>
				{/each}
			{/if}
		</div>

		{#if zones.length >= 3}
			<div class="mt-1 flex items-center justify-between text-[9.5px] text-[var(--text-muted)]">
				<span>Tip: Shift+click to select a range</span>
				{#if selected.length === 0}
					<span>Empty = all zones</span>
				{/if}
			</div>
		{/if}
	</div>
{:else}
	<!-- Compact `chips` variant for multi-well sidebars -->
	<div class="space-y-1 select-none">
		<div class="flex flex-wrap items-center justify-between gap-1">
			<div class="flex items-center gap-1.5">
				<span
					class="{compact
						? 'text-[9px] text-[var(--text-muted)]'
						: 'text-[10px] text-[var(--text-secondary)]'} font-medium"
				>
					{title}
				</span>
				{#if zones.length >= 3}
					<span class="text-[9px] text-[var(--text-muted)]">(Shift+click range)</span>
				{/if}
			</div>
			<div class="flex items-center gap-1.5">
				{#if gapInfo.missingCount > 0}
					<button
						type="button"
						onclick={handleFillGaps}
						title="Select all zones between {gapInfo.firstZone} and {gapInfo.lastZone}"
						class="rounded-xs border border-blue-200 bg-blue-50 px-1 py-0.25 text-[9px] font-semibold text-blue-700 hover:bg-blue-100"
					>
						Fill {gapInfo.missingCount} between
					</button>
				{/if}
				{#if zones.length >= 4}
					<button
						type="button"
						onclick={() => (showChipRangeBar = !showChipRangeBar)}
						class="text-[9.5px] font-medium text-blue-600 hover:underline"
					>
						{showChipRangeBar ? 'Hide range' : 'Range ▾'}
					</button>
				{/if}
				{#if !showAllZonesChip && selectedInListCount > 0}
					<button
						type="button"
						onclick={handleClear}
						class="text-[10px] font-semibold text-[var(--accent-primary)] hover:underline"
					>
						Clear ({selectedInListCount})
					</button>
				{/if}
			</div>
		</div>

		{#if showChipRangeBar && zones.length >= 4}
			<div
				class="flex flex-wrap items-center gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1"
			>
				<select
					aria-label="From zone"
					bind:value={rangeFrom}
					class="h-5 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px]"
				>
					{#each zones as z (z.name)}
						<option value={z.name}>{z.name}</option>
					{/each}
				</select>
				<span class="text-[9px] text-[var(--text-muted)]">→</span>
				<select
					aria-label="To zone"
					bind:value={rangeTo}
					class="h-5 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px]"
				>
					{#each zones as z (z.name)}
						<option value={z.name}>{z.name}</option>
					{/each}
				</select>
				<button
					type="button"
					onclick={() => handleRangeApply('replace')}
					class="h-5 rounded-xs bg-blue-600 px-1.5 text-[9.5px] font-semibold text-white hover:bg-blue-700"
				>
					Select ({rangeCount})
				</button>
				{#if selectedInListCount > 0}
					<button
						type="button"
						onclick={() => handleRangeApply('add')}
						class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
					>
						+Add
					</button>
				{/if}
			</div>
		{/if}

		<div
			class="flex flex-wrap items-center gap-1"
			onmouseleave={() => (hoveredZone = null)}
			role="group"
			aria-label={title}
		>
			{#if showAllZonesChip}
				<button
					type="button"
					onclick={handleClear}
					class="rounded-xs border {compact
						? 'px-1 py-0.5 text-[9px]'
						: 'px-1.5 py-0.5 text-[10px]'} {selected.length === 0
						? 'border-slate-700 bg-slate-800 font-semibold text-white'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
				>
					All Zones
				</button>
			{/if}
			{#each zones as z (z.name)}
				{@const active = selectedSet.has(z.name)}
				{@const inPreview = shiftPreviewSet.has(z.name)}
				{@const depthLabel = formatItemDepth(z)}
				<button
					type="button"
					onclick={(e) => handleZoneClick(z.name, e.shiftKey)}
					onmouseenter={() => (hoveredZone = z.name)}
					title="{z.name}{depthLabel ? ` (${depthLabel})` : ''} — Shift+click for range"
					class="rounded-xs border transition-colors {compact
						? 'px-1 py-0.5 text-[9px]'
						: 'px-1.5 py-0.5 text-[10px] font-medium'} {inPreview
						? shiftPreviewWillSelect
							? 'border-blue-400 bg-blue-100 font-semibold text-blue-900'
							: 'border-rose-300 bg-rose-50 text-rose-800'
						: active
							? compact
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--accent-primary)] bg-blue-600 font-semibold text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
				>
					{z.name}
				</button>
			{/each}
		</div>
	</div>
{/if}
