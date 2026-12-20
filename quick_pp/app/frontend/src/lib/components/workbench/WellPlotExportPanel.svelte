<script lang="ts">
	import { untrack } from 'svelte';
	import { convertDepthInputDraft, depthFromMeters, type DepthUnit } from '$lib/utils/depthUnits';
	import {
		HEADER_HEIGHT_ESTIMATE,
		computeStaticSize,
		type ExportFormat,
		type ExportRangeMode,
		type ExportRequest
	} from '$lib/utils/wellPlotExport';

	interface Props {
		unit: DepthUnit;
		indexLabel: string;
		/** Default well name shown in the export title (editable override for manuscript house style). */
		wellName?: string;
		/** [top, bottom] of the current view in meters (plot units). */
		currentRange: [number, number];
		/** [top, bottom] of the full visible interval in meters (plot units). */
		fullRange: [number, number];
		/** Plot-area height on screen (px), used by "Fit to screen". */
		fitPlotHeightPx: number;
		/** Optional recommended export width (px) when extra tracks are visible. */
		exportWidthPx?: number;
		disabled?: boolean;
		busy?: boolean;
		error?: string;
		onexport: (req: ExportRequest) => void;
	}

	let {
		unit,
		indexLabel,
		wellName = '',
		currentRange,
		fullRange,
		fitPlotHeightPx,
		exportWidthPx,
		disabled = false,
		busy = false,
		error = '',
		onexport
	}: Props = $props();

	const SCALE_PRESETS = [
		{ value: 'fit', label: 'Fit to screen' },
		{ value: '100', label: '1:100' },
		{ value: '200', label: '1:200' },
		{ value: '500', label: '1:500' },
		{ value: '1000', label: '1:1000' },
		{ value: '2000', label: '1:2000' },
		{ value: 'custom', label: 'Custom…' }
	];

	let open = $state(false);
	let format = $state<ExportFormat>('png');
	let rangeMode = $state<ExportRangeMode>('current');
	let customTop = $state('');
	let customBottom = $state('');
	let prevUnit: DepthUnit | null = null;
	$effect(() => {
		const nextUnit = unit;
		untrack(() => {
			if (prevUnit !== null && prevUnit !== nextUnit) {
				customTop = convertDepthInputDraft(customTop, prevUnit, nextUnit, 1);
				customBottom = convertDepthInputDraft(customBottom, prevUnit, nextUnit, 1);
			}
			prevUnit = nextUnit;
		});
	});
	let scalePreset = $state('fit');
	let customScale = $state('250');
	let dpi = $state(150);
	let printWidthPreset = $state<'screen' | '170' | '85'>('screen');
	let cleanHeader = $state(false);
	let hideProjectName = $state(false);
	let colorblindSafe = $state(false);
	let wellNameOverride = $state('');
	let lastWellName = '';
	$effect(() => {
		const nextWell = wellName;
		untrack(() => {
			if (nextWell !== lastWellName) {
				if (wellNameOverride === '' || wellNameOverride === lastWellName) {
					wellNameOverride = nextWell;
				}
				lastWellName = nextWell;
			}
		});
	});
	let buttonEl = $state<HTMLButtonElement | null>(null);
	let panelStyle = $state('');

	function toggle() {
		if (!open && buttonEl) {
			const r = buttonEl.getBoundingClientRect();
			panelStyle = `top:${r.bottom + 4}px;right:${Math.max(8, window.innerWidth - r.right)}px;`;
			// Pre-fill the custom range from the current view the first time it is opened.
			if (customTop === '' && customBottom === '') {
				customTop = fmt(currentRange[0]);
				customBottom = fmt(currentRange[1]);
			}
		}
		open = !open;
	}

	function fmt(meters: number): string {
		return depthFromMeters(meters, unit).toFixed(1);
	}

	function parseScale(): number | null {
		if (scalePreset === 'fit') return null;
		const n = scalePreset === 'custom' ? Number(customScale) : Number(scalePreset);
		return Number.isFinite(n) && n > 0 ? n : null;
	}

	let scaleInvalid = $derived(scalePreset === 'custom' && parseScale() === null);

	let customRangeInvalid = $derived.by(() => {
		if (rangeMode !== 'custom') return false;
		const t = Number(customTop);
		const b = Number(customBottom);
		return customTop === '' || customBottom === '' || !Number.isFinite(t) || !Number.isFinite(b) || b <= t;
	});

	let activeRange = $derived.by<[number, number]>(() => {
		if (rangeMode === 'full') return fullRange;
		if (rangeMode === 'custom' && !customRangeInvalid) {
			const f = unit === 'ft' ? 0.3048 : 1;
			return [Number(customTop) * f, Number(customBottom) * f];
		}
		return currentRange;
	});

	let isStaticFormat = $derived(format === 'png' || format === 'svg');

	let estimate = $derived.by(() => {
		if (!isStaticFormat) return null;
		const span = Math.abs(activeRange[1] - activeRange[0]);
		return computeStaticSize({
			spanM: span,
			scaleDenominator: parseScale(),
			fitPlotHeightPx,
			dpi: format === 'svg' ? 96 : dpi,
			headerHeightPx: HEADER_HEIGHT_ESTIMATE,
			cssWidth: exportWidthPx
		});
	});

	let canExport = $derived(
		!disabled &&
			!busy &&
			!customRangeInvalid &&
			!(isStaticFormat && (scaleInvalid || (format === 'png' && estimate && !estimate.ok)))
	);

	function submit() {
		if (!canExport) return;
		const printWidthMm =
			printWidthPreset === '170' ? 170 : printWidthPreset === '85' ? 85 : null;
		const trimmedWell = wellNameOverride.trim();
		onexport({
			format,
			rangeMode,
			customTop: rangeMode === 'custom' ? Number(customTop) : null,
			customBottom: rangeMode === 'custom' ? Number(customBottom) : null,
			scaleDenominator: isStaticFormat ? parseScale() : null,
			dpi,
			cleanHeader,
			hideProjectName,
			wellNameOverride: trimmedWell || undefined,
			printWidthMm,
			minPrintFontPt: printWidthMm ? 7.5 : undefined,
			colorblindSafe
		});
	}

	function onWindowPointerDown(e: PointerEvent) {
		if (!open) return;
		const target = e.target as Node | null;
		if (target && (panelEl?.contains(target) || buttonEl?.contains(target))) return;
		open = false;
	}

	let panelEl = $state<HTMLDivElement | null>(null);

	const labelCls = 'text-[10px] font-semibold text-[var(--text-secondary)]';
	const inputCls =
		'h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px]';
	const radioRow = 'flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-primary)]';
</script>

<svelte:window onpointerdown={onWindowPointerDown} onkeydown={(e) => e.key === 'Escape' && (open = false)} />

<button
	bind:this={buttonEl}
	type="button"
	{disabled}
	title="Export the well plot (header + tracks) as PNG, publication vector SVG, or interactive HTML"
	onclick={toggle}
	class="h-5 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-40 {open
		? 'border-blue-600 bg-blue-50 text-blue-700'
		: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
>
	{busy ? 'Exporting…' : 'Export ▾'}
</button>

{#if open}
	<div
		bind:this={panelEl}
		style={panelStyle}
		class="fixed z-[200] flex w-72 flex-col gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 text-[10px] shadow-lg"
	>
		<div class="flex flex-col gap-1">
			<span class={labelCls}>Format</span>
			<div class="flex gap-2.5">
				<label class={radioRow}>
					<input type="radio" bind:group={format} value="png" class="h-3 w-3" />
					PNG
				</label>
				<label class={radioRow}>
					<input type="radio" bind:group={format} value="svg" class="h-3 w-3" />
					Vector SVG
				</label>
				<label class={radioRow}>
					<input type="radio" bind:group={format} value="html" class="h-3 w-3" />
					HTML
				</label>
			</div>
		</div>

		<div class="flex flex-col gap-1">
			<span class={labelCls}>Depth range ({indexLabel})</span>
			<label class={radioRow}>
				<input type="radio" bind:group={rangeMode} value="current" class="h-3 w-3" />
				Current view
				<span class="mono-num text-[var(--text-muted)]"
					>{fmt(currentRange[0])} – {fmt(currentRange[1])} {unit}</span
				>
			</label>
			<label class={radioRow}>
				<input type="radio" bind:group={rangeMode} value="full" class="h-3 w-3" />
				Full interval
				<span class="mono-num text-[var(--text-muted)]"
					>{fmt(fullRange[0])} – {fmt(fullRange[1])} {unit}</span
				>
			</label>
			<label class={radioRow}>
				<input type="radio" bind:group={rangeMode} value="custom" class="h-3 w-3" />
				Top / bottom
			</label>
			{#if rangeMode === 'custom'}
				<div class="ml-4 flex items-center gap-1">
					<input
						type="text"
						inputmode="decimal"
						bind:value={customTop}
						aria-label="Top depth"
						class="{inputCls} w-20"
					/>
					<span>–</span>
					<input
						type="text"
						inputmode="decimal"
						bind:value={customBottom}
						aria-label="Bottom depth"
						class="{inputCls} w-20"
					/>
					<span class="text-[var(--text-muted)]">{unit}</span>
				</div>
				{#if customRangeInvalid}
					<span class="ml-4 text-red-600">Bottom must be deeper than top.</span>
				{/if}
			{/if}
		</div>

		{#if isStaticFormat}
			<div class="flex flex-col gap-1">
				<span class={labelCls}>Depth scale</span>
				<div class="flex items-center gap-1">
					<select bind:value={scalePreset} aria-label="Depth scale" class="{inputCls} flex-1">
						{#each SCALE_PRESETS as p (p.value)}
							<option value={p.value}>{p.label}</option>
						{/each}
					</select>
					{#if scalePreset === 'custom'}
						<span>1 :</span>
						<input
							type="text"
							inputmode="numeric"
							bind:value={customScale}
							aria-label="Scale denominator"
							class="{inputCls} w-16"
						/>
					{/if}
				</div>
				<div class="flex items-center gap-2">
					<label class="flex flex-1 items-center gap-1 text-[10px] text-[var(--text-primary)]">
						Print width
						<select
							bind:value={printWidthPreset}
							aria-label="Print width"
							class="{inputCls} flex-1"
						>
							<option value="screen">Screen (auto)</option>
							<option value="170">Double col (170 mm)</option>
							<option value="85">Single col (85 mm)</option>
						</select>
					</label>
					{#if format === 'png'}
						<label class="flex items-center gap-1 text-[10px] text-[var(--text-primary)]">
							DPI
							<select bind:value={dpi} aria-label="Resolution DPI" class="{inputCls}">
								<option value={96}>96</option>
								<option value={150}>150</option>
								<option value={200}>200</option>
								<option value={300}>300</option>
							</select>
						</label>
					{/if}
				</div>
				{#if printWidthPreset !== 'screen'}
					<span class="text-[9.5px] text-blue-700">
						Enlarges track headers &amp; zone labels to ≥ 7.5 pt at {printWidthPreset} mm width.
					</span>
				{/if}
				{#if format === 'png' && estimate}
					<span class="mono-num {estimate.ok ? 'text-[var(--text-muted)]' : 'text-red-600'}">
						{#if estimate.ok}
							≈ {estimate.outWidth} × {estimate.outHeight} px
						{:else}
							{estimate.reason}
						{/if}
					</span>
				{:else if format === 'svg'}
					<span class="text-[var(--text-muted)]">
						Editable vector SVG for Inkscape / Illustrator (curves, fills &amp; zone labels stay crisp).
					</span>
				{/if}
			</div>
		{:else}
			<span class="text-[var(--text-muted)]">
				Standalone file with Plotly embedded (works offline). Zoom, pan, hover, dual depth and
				zone labels are kept; the whole visible interval is included.
			</span>
		{/if}

		<div class="flex flex-col gap-1 border-t border-[var(--border-hairline)] pt-1.5">
			<span class={labelCls}>Publication &amp; Accessibility</span>
			<label class="flex items-center gap-1.5 text-[10px] text-[var(--text-primary)]">
				<span class="shrink-0 text-[var(--text-secondary)]">Well title</span>
				<input
					type="text"
					bind:value={wellNameOverride}
					placeholder={wellName || 'e.g. 2/05-H1'}
					aria-label="Display well title"
					class="{inputCls} min-w-0 flex-1"
				/>
			</label>
			<label class={radioRow}>
				<input type="checkbox" bind:checked={cleanHeader} class="h-3 w-3" />
				Clean header (omit logo &amp; export timestamp)
			</label>
			<label class={radioRow}>
				<input type="checkbox" bind:checked={hideProjectName} class="h-3 w-3" />
				Hide project eyebrow
			</label>
			<label class={radioRow}>
				<input type="checkbox" bind:checked={colorblindSafe} class="h-3 w-3" />
				Colorblind / grayscale-safe fills (hatched gas &amp; bad-hole)
			</label>
		</div>

		{#if error}
			<span class="text-red-600">{error}</span>
		{/if}

		<div class="flex justify-end gap-1">
			<button
				type="button"
				onclick={() => (open = false)}
				class="h-5 rounded-sm border border-[var(--border-hairline)] px-2 text-[10px] text-[var(--text-secondary)] hover:bg-slate-100"
			>
				Close
			</button>
			<button
				type="button"
				disabled={!canExport}
				onclick={submit}
				class="h-5 rounded-sm border border-blue-600 bg-blue-600 px-2 text-[10px] font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40"
			>
				{busy ? 'Exporting…' : 'Export'}
			</button>
		</div>
	</div>
{/if}
