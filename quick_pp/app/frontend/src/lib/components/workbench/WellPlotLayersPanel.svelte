<script lang="ts">
	import { Layers, Pin, RotateCcw } from '@lucide/svelte';
	import {
		MAX_PINNED_LAYERS,
		WELL_PLOT_CATEGORIES,
		WELL_PLOT_LAYERS,
		WELL_PLOT_PRESETS,
		countLayerStates,
		matchActivePreset,
		resolveToolbarQuickToggles,
		type WellPlotLayerAccent,
		type WellPlotLayerCategory,
		type WellPlotLayerDef,
		type WellPlotLayerId,
		type WellPlotPresetId
	} from '$lib/utils/wellPlotLayers';

	interface Props {
		available: Record<WellPlotLayerId, boolean>;
		values: Record<WellPlotLayerId, boolean>;
		pinned: WellPlotLayerId[];
		scope: 'single-well' | 'multi-well';
		singleWellStep: string;
		multiWellStep: string;
		contextLayerIds: WellPlotLayerId[];
		fptOverlayScope: 'well' | 'field';
		otherWellsHaveFpt: boolean;
		mobilityOffScaleCount: number;
		ontoggle: (id: WellPlotLayerId) => void;
		ontogglepin: (id: WellPlotLayerId) => { limitReached: boolean };
		onclearpins: () => void;
		onapplypreset: (presetId: WellPlotPresetId) => void;
		onresetall: () => void;
		onsetfptscope: (scope: 'well' | 'field', showTrack?: boolean) => void;
	}

	let {
		available,
		values,
		pinned,
		scope,
		singleWellStep,
		multiWellStep,
		contextLayerIds,
		fptOverlayScope,
		otherWellsHaveFpt,
		mobilityOffScaleCount,
		ontoggle,
		ontogglepin,
		onclearpins,
		onapplypreset,
		onresetall,
		onsetfptscope
	}: Props = $props();

	const ACCENT_STYLES: Record<
		WellPlotLayerAccent,
		{ dot: string; pillOn: string; text: string; checkbox: string }
	> = {
		sky: {
			dot: 'bg-sky-500',
			pillOn: 'border-sky-300 bg-sky-50/90 text-sky-900 dark:border-sky-700 dark:bg-sky-950/60 dark:text-sky-200',
			text: 'text-sky-700 dark:text-sky-400',
			checkbox: 'text-sky-600'
		},
		blue: {
			dot: 'bg-blue-600',
			pillOn: 'border-blue-300 bg-blue-50/90 text-blue-900 dark:border-blue-700 dark:bg-blue-950/60 dark:text-blue-200',
			text: 'text-blue-700 dark:text-blue-400',
			checkbox: 'text-blue-600'
		},
		orange: {
			dot: 'bg-orange-500',
			pillOn: 'border-orange-300 bg-orange-50/90 text-orange-900 dark:border-orange-700 dark:bg-orange-950/60 dark:text-orange-200',
			text: 'text-orange-700 dark:text-orange-400',
			checkbox: 'text-orange-600'
		},
		violet: {
			dot: 'bg-violet-600',
			pillOn: 'border-violet-300 bg-violet-50/90 text-violet-900 dark:border-violet-700 dark:bg-violet-950/60 dark:text-violet-200',
			text: 'text-violet-700 dark:text-violet-400',
			checkbox: 'text-violet-600'
		},
		pink: {
			dot: 'bg-pink-600',
			pillOn: 'border-pink-300 bg-pink-50/90 text-pink-900 dark:border-pink-700 dark:bg-pink-950/60 dark:text-pink-200',
			text: 'text-pink-700 dark:text-pink-400',
			checkbox: 'text-pink-600'
		},
		emerald: {
			dot: 'bg-emerald-600',
			pillOn: 'border-emerald-300 bg-emerald-50/90 text-emerald-900 dark:border-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-200',
			text: 'text-emerald-700 dark:text-emerald-400',
			checkbox: 'text-emerald-600'
		},
		amber: {
			dot: 'bg-amber-500',
			pillOn: 'border-amber-300 bg-amber-50/90 text-amber-900 dark:border-amber-700 dark:bg-amber-950/60 dark:text-amber-200',
			text: 'text-amber-700 dark:text-amber-400',
			checkbox: 'text-amber-600'
		},
		rose: {
			dot: 'bg-rose-600',
			pillOn: 'border-rose-300 bg-rose-50/90 text-rose-900 dark:border-rose-700 dark:bg-rose-950/60 dark:text-rose-200',
			text: 'text-rose-700 dark:text-rose-400',
			checkbox: 'text-rose-600'
		},
		indigo: {
			dot: 'bg-indigo-600',
			pillOn: 'border-indigo-300 bg-indigo-50/90 text-indigo-900 dark:border-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-200',
			text: 'text-indigo-700 dark:text-indigo-400',
			checkbox: 'text-indigo-600'
		},
		slate: {
			dot: 'bg-slate-800 dark:bg-slate-200',
			pillOn: 'border-slate-400 bg-slate-100 text-slate-900 dark:border-slate-500 dark:bg-slate-800 dark:text-slate-100',
			text: 'text-slate-800 dark:text-slate-200',
			checkbox: 'text-slate-800'
		},
		teal: {
			dot: 'bg-teal-600',
			pillOn: 'border-teal-300 bg-teal-50/90 text-teal-900 dark:border-teal-700 dark:bg-teal-950/60 dark:text-teal-200',
			text: 'text-teal-700 dark:text-teal-400',
			checkbox: 'text-teal-600'
		}
	};

	let open = $state(false);
	let buttonEl = $state<HTMLButtonElement | null>(null);
	let panelEl = $state<HTMLDivElement | null>(null);
	let panelStyle = $state('');
	let pinLimitNotice = $state(false);
	let pinNoticeTimer: ReturnType<typeof setTimeout> | null = null;

	const PANEL_WIDTH = 440;

	function computePanelPosition() {
		if (!buttonEl) return;
		const r = buttonEl.getBoundingClientRect();
		const vw = window.innerWidth;
		const panelW = Math.min(PANEL_WIDTH, vw - 16);
		let left = r.left;
		if (left + panelW > vw - 8) {
			left = Math.max(8, r.right - panelW);
		}
		left = Math.max(8, left);
		panelStyle = `top:${r.bottom + 4}px;left:${left}px;width:${panelW}px;`;
	}

	function toggleOpen() {
		if (!open) {
			computePanelPosition();
		}
		open = !open;
	}

	function onWindowPointerDown(e: PointerEvent) {
		if (!open) return;
		const target = e.target as Node | null;
		if (target && (panelEl?.contains(target) || buttonEl?.contains(target))) return;
		open = false;
	}

	function handlePinClick(id: WellPlotLayerId) {
		const res = ontogglepin(id);
		if (res.limitReached) {
			pinLimitNotice = true;
			if (pinNoticeTimer) clearTimeout(pinNoticeTimer);
			pinNoticeTimer = setTimeout(() => {
				pinLimitNotice = false;
			}, 2600);
		} else {
			pinLimitNotice = false;
		}
	}

	let counts = $derived(countLayerStates(available, values));
	let activePreset = $derived(matchActivePreset(available, values));
	let pinnedSet = $derived(new Set(pinned));
	let contextSet = $derived(new Set(contextLayerIds));

	let quickToggles = $derived(
		resolveToolbarQuickToggles({
			pinned,
			available,
			scope,
			singleWellStep,
			multiWellStep
		})
	);

	let leftCategories = $derived(WELL_PLOT_CATEGORIES.filter((c) => c.column === 'left'));
	let rightCategories = $derived(WELL_PLOT_CATEGORIES.filter((c) => c.column === 'right'));

	function layersForCategory(cat: WellPlotLayerCategory): WellPlotLayerDef[] {
		return WELL_PLOT_LAYERS.filter((l) => l.category === cat);
	}
</script>

<svelte:window
	onpointerdown={onWindowPointerDown}
	onkeydown={(e) => e.key === 'Escape' && (open = false)}
	onresize={() => open && computePanelPosition()}
/>

<!-- Layers Popover Trigger -->
<button
	bind:this={buttonEl}
	type="button"
	onclick={toggleOpen}
	aria-expanded={open}
	aria-haspopup="dialog"
	title="Configure well plot tracks, curve overlays, corrections, log blocking, and pinned toolbar toggles"
	class="flex h-5 items-center gap-1 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors {open
		? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950/60 dark:text-blue-300'
		: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800'}"
>
	<Layers class="h-3 w-3 shrink-0" />
	<span>Layers</span>
	{#if counts.availableCount > 0}
		<span
			class="mono-num rounded-2xs px-1 py-0 text-[9px] leading-tight font-semibold {open
				? 'bg-blue-600/15 text-blue-800 dark:bg-blue-400/20 dark:text-blue-200'
				: 'bg-slate-200/80 text-slate-700 dark:bg-slate-700 dark:text-slate-200'}"
		>
			{counts.activeCount}/{counts.availableCount}
		</span>
	{/if}
	<span class="text-[8px] opacity-70">▾</span>
</button>

<!-- Quick-Toggle Strip (User-Pinned + Context-Aware for Active Step) -->
{#if quickToggles.length > 0}
	<div class="flex items-center gap-1">
		{#each quickToggles as item (item.layer.id)}
			{@const isOn = Boolean(values[item.layer.id])}
			{@const accent = ACCENT_STYLES[item.layer.accent]}
			{@const offScaleSuffix =
				item.layer.id === 'mobility' && isOn && mobilityOffScaleCount > 0
					? ` · ${mobilityOffScaleCount} off-scale`
					: ''}
			<button
				type="button"
				onclick={() => ontoggle(item.layer.id)}
				aria-pressed={isOn}
				title="{item.layer.description}{offScaleSuffix} ({item.source === 'pinned'
					? 'Pinned quick toggle'
					: 'Auto quick toggle for active step'})"
				class="flex h-5 cursor-pointer items-center gap-1 rounded-sm border px-1.5 text-[10px] font-medium transition-colors {isOn
					? accent.pillOn
					: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-muted)] hover:bg-slate-100 hover:text-[var(--text-primary)] dark:hover:bg-slate-800'}"
			>
				<span
					class="h-1.5 w-1.5 shrink-0 rounded-full transition-opacity {accent.dot} {isOn
						? 'opacity-100'
						: 'opacity-35'}"
				></span>
				<span class="whitespace-nowrap">{item.layer.shortLabel}</span>
				{#if item.source === 'pinned'}
					<Pin class="h-2.5 w-2.5 shrink-0 opacity-55" />
				{/if}
			</button>
		{/each}
	</div>
{/if}

<!-- Stay-Open Categorized Layers Popover -->
{#if open}
	<div
		bind:this={panelEl}
		style={panelStyle}
		role="dialog"
		aria-label="Well Plot Layers"
		class="fixed z-[200] flex max-h-[calc(100vh-64px)] flex-col overflow-hidden rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[10px] shadow-xl"
	>
		<!-- Header & Presets -->
		<div class="flex flex-col gap-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-2">
			<div class="flex items-center justify-between gap-2">
				<div class="flex items-center gap-1.5">
					<span class="text-[11px] font-semibold text-[var(--text-primary)]">Plot Layers</span>
					<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
						{counts.activeCount} of {counts.availableCount} active
					</span>
				</div>
				<button
					type="button"
					onclick={onresetall}
					title="Turn on all available layers (default view)"
					class="flex h-5 items-center gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800"
				>
					<RotateCcw class="h-2.5 w-2.5" />
					<span>Show all</span>
				</button>
			</div>

			<div class="flex flex-wrap items-center gap-1">
				<span class="mr-0.5 text-[9px] font-semibold tracking-wide text-[var(--text-muted)] uppercase">
					Presets
				</span>
				{#each WELL_PLOT_PRESETS as preset (preset.id)}
					{@const isCurrent = activePreset === preset.id}
					<button
						type="button"
						onclick={() => onapplypreset(preset.id)}
						title={preset.description}
						class="h-5 rounded-xs border px-1.5 text-[9.5px] font-medium transition-colors {isCurrent
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800'}"
					>
						{preset.label}
					</button>
				{/each}
			</div>
		</div>

		<!-- 2-Column Categorized Layer List -->
		<div class="grid grid-cols-1 gap-x-3 gap-y-2 overflow-y-auto p-2.5 sm:grid-cols-2">
			{#each [leftCategories, rightCategories] as colCategories}
				<div class="flex flex-col gap-2.5">
					{#each colCategories as cat (cat.id)}
						<div class="flex flex-col gap-0.5">
							<div
								class="mb-0.5 flex items-center justify-between border-b border-[var(--border-hairline)] pb-0.5 text-[9px] font-bold tracking-wider text-[var(--text-muted)] uppercase"
							>
								<span>{cat.label}</span>
							</div>

							{#each layersForCategory(cat.id) as layer (layer.id)}
								{@const isAvailable = Boolean(available[layer.id])}
								{@const isChecked = Boolean(values[layer.id])}
								{@const isPinned = pinnedSet.has(layer.id)}
								{@const isContext = contextSet.has(layer.id)}
								{@const accent = ACCENT_STYLES[layer.accent]}
								<div
									class="group flex items-center justify-between gap-1 rounded-xs px-1 py-0.5 transition-colors hover:bg-slate-100/80 dark:hover:bg-slate-800/70"
								>
									<label
										class="flex min-w-0 flex-1 items-center gap-1.5 {isAvailable
											? 'cursor-pointer'
											: 'cursor-not-allowed opacity-45'}"
										title={isAvailable
											? layer.description
											: `${layer.description} (No data available in active zone)`}
									>
										<input
											type="checkbox"
											checked={isAvailable && isChecked}
											disabled={!isAvailable}
											onchange={() => ontoggle(layer.id)}
											class="h-3 w-3 shrink-0 rounded-xs border-[var(--border-hairline)] focus:ring-0 {accent.checkbox}"
										/>
										<span class="h-1.5 w-1.5 shrink-0 rounded-full {accent.dot}"></span>
										<span
											class="truncate text-[10.5px] font-medium {isAvailable && isChecked
												? 'text-[var(--text-primary)]'
												: 'text-[var(--text-secondary)]'}"
										>
											{layer.label}
										</span>
										{#if !isAvailable}
											<span class="shrink-0 text-[8.5px] text-[var(--text-muted)]">no data</span>
										{:else}
											<span class="shrink-0 text-[8.5px] text-[var(--text-muted)]">
												{layer.trackHint}
											</span>
										{/if}
									</label>

									<div class="flex shrink-0 items-center gap-1">
										{#if layer.id === 'fptTrack'}
											{#if !isAvailable && otherWellsHaveFpt && fptOverlayScope === 'well'}
												<button
													type="button"
													onclick={() => onsetfptscope('field', true)}
													title="No FPT stations in this well's active zone — click to overlay offset-well Field FPT data"
													class="rounded-2xs border border-blue-200 bg-blue-50 px-1 py-0 text-[8.5px] font-semibold text-blue-700 hover:bg-blue-100 dark:border-blue-800 dark:bg-blue-950/60 dark:text-blue-300"
												>
													Field
												</button>
											{:else if fptOverlayScope === 'field'}
												<button
													type="button"
													onclick={() => onsetfptscope('well')}
													title="Currently showing Field FPT overlay — click to switch back to Well-only FPT"
													class="rounded-2xs border border-blue-300 bg-blue-100/80 px-1 py-0 text-[8.5px] font-semibold text-blue-800 hover:bg-blue-200/70 dark:border-blue-700 dark:bg-blue-950 dark:text-blue-200"
												>
													Field ×
												</button>
											{/if}
										{/if}

										{#if layer.id === 'mobility' && isAvailable && isChecked && mobilityOffScaleCount > 0}
											<span
												class="rounded-2xs bg-pink-100 px-1 py-0 text-[8px] font-semibold text-pink-700 dark:bg-pink-950/60 dark:text-pink-300"
												title="Positive mobility values outside 0.01–10,000 mD/cP in the active depth filter are not shown."
											>
												{mobilityOffScaleCount} off
											</span>
										{/if}

										{#if isContext && isAvailable && !isPinned}
											<span
												class="h-1.5 w-1.5 rounded-full bg-blue-400/70"
												title="Context-aware suggestion for the active workflow step"
											></span>
										{/if}

										<button
											type="button"
											onclick={() => handlePinClick(layer.id)}
											aria-pressed={isPinned}
											title={isPinned
												? 'Unpin from toolbar'
												: `Pin to toolbar for 1-click access (${pinned.length}/${MAX_PINNED_LAYERS})`}
											class="flex h-4 w-4 items-center justify-center rounded-2xs transition-colors {isPinned
												? 'bg-blue-100 text-blue-700 hover:bg-blue-200 dark:bg-blue-950/80 dark:text-blue-300'
												: 'text-[var(--text-muted)] opacity-0 group-hover:opacity-100 hover:bg-slate-200/80 hover:text-[var(--text-primary)] focus:opacity-100 dark:hover:bg-slate-700'}"
										>
											<Pin class="h-2.5 w-2.5 {isPinned ? 'fill-current' : ''}" />
										</button>
									</div>
								</div>
							{/each}
						</div>
					{/each}
				</div>
			{/each}
		</div>

		<!-- Footer -->
		<div
			class="flex items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 text-[9.5px]"
		>
			<div class="flex min-w-0 items-center gap-2">
				{#if pinLimitNotice}
					<span class="font-semibold text-amber-700 dark:text-amber-400">
						Max {MAX_PINNED_LAYERS} pinned — unpin one first
					</span>
				{:else}
					<span class="truncate text-[var(--text-muted)]">
						Pinned ({pinned.length}/{MAX_PINNED_LAYERS}) · hover row to pin to toolbar
					</span>
					{#if pinned.length > 0}
						<button
							type="button"
							onclick={onclearpins}
							class="shrink-0 font-medium text-blue-600 hover:underline dark:text-blue-400"
						>
							Clear pins
						</button>
					{/if}
				{/if}
			</div>
			<button
				type="button"
				onclick={() => (open = false)}
				class="h-5 shrink-0 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800"
			>
				Done
			</button>
		</div>
	</div>
{/if}
