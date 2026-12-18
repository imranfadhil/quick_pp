<script lang="ts">
	import {
		wellData,
		type DepthIntervalPreviewResponse,
		type DepthTrimSnapshotEntry
	} from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { depthFromMeters, depthToMeters, roundDepthForInput } from '$lib/utils/depthUnits';
	import { fmtDepth, fmtNum } from '$lib/utils/formatters';
	import {
		computeTrimPreviewBandsM,
		type DepthIntervalCondition,
		type DepthIntervalMode
	} from '$lib/utils/depthIntervalUtils';
	import { toFiniteOrNull } from '$lib/utils/numericGuards';

	export interface TrimSeedRequest {
		mode: DepthIntervalMode;
		condition: DepthIntervalCondition;
		topM?: number | null;
		bottomM?: number | null;
		curves?: string[];
		wellKey?: string;
		seq: number;
	}

	let {
		curveList = [],
		activeCurve = '',
		seedRequest = null,
		onStatusMessage
	}: {
		curveList: string[];
		activeCurve: string;
		seedRequest?: TrimSeedRequest | null;
		onStatusMessage?: (msg: string) => void;
	} = $props();

	let mode = $state<DepthIntervalMode>('trim_well');
	let condition = $state<DepthIntervalCondition>('below');
	let topDepthDisplay = $state<number | string | null>(null);
	let bottomDepthDisplay = $state<number | string | null>(null);
	let inclusive = $state<boolean>(false);
	let selectedCurves = $state<string[]>([]);
	let includeOriBackups = $state<boolean>(true);
	let snapshotBeforeDelete = $state<boolean>(true);
	let pruneAncillary = $state<boolean>(false);

	let preview = $state<DepthIntervalPreviewResponse | null>(null);
	let isPreviewing = $state<boolean>(false);
	let confirmApply = $state<boolean>(false);
	let localError = $state<string | null>(null);

	let snapshots = $state<DepthTrimSnapshotEntry[]>([]);
	let loadingSnapshots = $state<boolean>(false);
	let confirmRestoreVersion = $state<number | null>(null);

	// Track unit so changing ft <-> m converts current inputs cleanly
	let lastUnit = $state<'m' | 'ft'>(depthDisplay.unit);
	$effect(() => {
		const curUnit = depthDisplay.unit;
		if (curUnit !== lastUnit) {
			const prevUnit = lastUnit;
			lastUnit = curUnit;
			const topVal = toFiniteOrNull(topDepthDisplay);
			if (topVal !== null) {
				topDepthDisplay = roundDepthForInput(depthToMeters(topVal, prevUnit), curUnit, 2);
			}
			const botVal = toFiniteOrNull(bottomDepthDisplay);
			if (botVal !== null) {
				bottomDepthDisplay = roundDepthForInput(depthToMeters(botVal, prevUnit), curUnit, 2);
			}
		}
	});

	// Keep default includeOriBackups aligned with mode when user switches mode
	function setMode(nextMode: DepthIntervalMode) {
		mode = nextMode;
		includeOriBackups = nextMode === 'trim_well';
		if (nextMode === 'nullify_curves' && selectedCurves.length === 0 && activeCurve) {
			selectedCurves = [activeCurve];
		}
		preview = null;
		confirmApply = false;
	}

	function parseFiniteOrNull(raw: number | string | null | undefined): number | null {
		return toFiniteOrNull(raw);
	}

	let parsedTopM = $derived.by(() => {
		const v = parseFiniteOrNull(topDepthDisplay);
		return v !== null ? depthToMeters(v, depthDisplay.unit) : null;
	});

	let parsedBottomM = $derived.by(() => {
		const v = parseFiniteOrNull(bottomDepthDisplay);
		return v !== null ? depthToMeters(v, depthDisplay.unit) : null;
	});

	let activeWellKey = $derived(`${workbench.projectId ?? ''}:${workbench.wellId ?? ''}`);

	let boundsGuard = $derived.by((): { blocksFullWell: boolean; message: string | null } => {
		const dr = wellData.depthRange;
		if (!Number.isFinite(dr.min) || !Number.isFinite(dr.max) || dr.max <= dr.min) {
			return { blocksFullWell: false, message: null };
		}
		const minLabel = fmtDepth(depthFromMeters(dr.min, depthDisplay.unit), depthDisplay.unit);
		const maxLabel = fmtDepth(depthFromMeters(dr.max, depthDisplay.unit), depthDisplay.unit);
		if (condition === 'below' && parsedTopM !== null) {
			if (parsedTopM <= dr.min) {
				return {
					blocksFullWell: mode === 'trim_well',
					message: `Cutoff is shallower than well top (${minLabel} MD) — would cover 100% of well.`
				};
			}
			if (parsedTopM >= dr.max) {
				return {
					blocksFullWell: false,
					message: `Cutoff is at or below well bottom (${maxLabel} MD) — no samples deeper than cutoff.`
				};
			}
		} else if (condition === 'above' && parsedBottomM !== null) {
			if (parsedBottomM >= dr.max) {
				return {
					blocksFullWell: mode === 'trim_well',
					message: `Cutoff is deeper than well bottom (${maxLabel} MD) — would cover 100% of well.`
				};
			}
			if (parsedBottomM <= dr.min) {
				return {
					blocksFullWell: false,
					message: `Cutoff is at or above well top (${minLabel} MD) — no samples shallower than cutoff.`
				};
			}
		} else if (condition === 'between' && parsedTopM !== null && parsedBottomM !== null) {
			if (parsedTopM <= dr.min && parsedBottomM >= dr.max) {
				return {
					blocksFullWell: mode === 'trim_well',
					message: `Interval spans full well (${minLabel} – ${maxLabel} MD) — would remove 100% of data.`
				};
			}
		}
		return { blocksFullWell: false, message: null };
	});

	function clearBounds() {
		topDepthDisplay = null;
		bottomDepthDisplay = null;
		preview = null;
		confirmApply = false;
		localError = null;
	}

	// Sync live red-hatched preview overlay onto LogTrackCanvas (skip full-well accidental hatch)
	$effect(() => {
		const dr = wellData.depthRange;
		if (boundsGuard.blocksFullWell) {
			workbench.qaqcTrimPreviewBands = [];
		} else {
			workbench.qaqcTrimPreviewBands = computeTrimPreviewBandsM(
				condition,
				parsedTopM,
				parsedBottomM,
				dr.min,
				dr.max
			);
		}
		return () => {
			workbench.qaqcTrimPreviewBands = [];
		};
	});

	// Hard-reset well-scoped inputs on well switch (Option A: stay on Trim/Null with clean slate)
	let lastWellKey = $state<string>('');
	let lastWellGen = $state<number>(-1);
	$effect(() => {
		const gen = wellData.wellLoadGeneration;
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		const key = `${pid ?? ''}:${wid ?? ''}`;

		if (key !== lastWellKey) {
			const hadPriorWell = lastWellKey !== '';
			lastWellKey = key;
			if (hadPriorWell) {
				topDepthDisplay = null;
				bottomDepthDisplay = null;
				selectedCurves = [];
				preview = null;
				confirmApply = false;
				pruneAncillary = false;
				localError = null;
				confirmRestoreVersion = null;
				workbench.qaqcTrimPreviewBands = [];
			}
		}

		if (pid && wid && gen !== lastWellGen) {
			lastWellGen = gen;
			preview = null;
			confirmApply = false;
			confirmRestoreVersion = null;
			void refreshSnapshots();
		}
	});

	// Apply incoming seed requests (e.g. from Disconnected Log Segment QC banner)
	let lastSeedSeq = $state<number>(-1);
	$effect(() => {
		if (
			seedRequest &&
			seedRequest.seq !== lastSeedSeq &&
			(!seedRequest.wellKey || seedRequest.wellKey === activeWellKey)
		) {
			lastSeedSeq = seedRequest.seq;
			mode = seedRequest.mode;
			condition = seedRequest.condition;
			includeOriBackups = seedRequest.mode === 'trim_well';
			topDepthDisplay =
				seedRequest.topM != null && Number.isFinite(seedRequest.topM)
					? roundDepthForInput(seedRequest.topM, depthDisplay.unit, 2)
					: null;
			bottomDepthDisplay =
				seedRequest.bottomM != null && Number.isFinite(seedRequest.bottomM)
					? roundDepthForInput(seedRequest.bottomM, depthDisplay.unit, 2)
					: null;
			if (seedRequest.curves && seedRequest.curves.length > 0) {
				selectedCurves = [...seedRequest.curves];
			}
			confirmApply = false;
			void runPreview();
		}
	});

	async function refreshSnapshots() {
		loadingSnapshots = true;
		try {
			snapshots = await wellData.listDepthSnapshots();
		} catch {
			snapshots = [];
		} finally {
			loadingSnapshots = false;
		}
	}

	function toggleCurve(c: string) {
		if (selectedCurves.includes(c)) {
			selectedCurves = selectedCurves.filter((x) => x !== c);
		} else {
			selectedCurves = [...selectedCurves, c];
		}
		preview = null;
		confirmApply = false;
	}

	function selectCurvesWithDataInInterval() {
		const dept = wellData.deptCurve;
		if (dept.length === 0) return;
		const bands = computeTrimPreviewBandsM(
			condition,
			parsedTopM,
			parsedBottomM,
			wellData.depthRange.min,
			wellData.depthRange.max
		);
		if (bands.length === 0) return;
		const found: string[] = [];
		for (const c of curveList) {
			if (c.endsWith('_ORI') && !includeOriBackups) continue;
			const arr = wellData.curves[c];
			if (!arr) continue;
			let hit = false;
			for (let i = 0; i < dept.length; i++) {
				const d = dept[i];
				const v = arr[i];
				if (
					typeof d !== 'number' ||
					!Number.isFinite(d) ||
					typeof v !== 'number' ||
					!Number.isFinite(v)
				) {
					continue;
				}
				if (bands.some((b) => d >= b.top && d <= b.bottom)) {
					hit = true;
					break;
				}
			}
			if (hit) found.push(c);
		}
		selectedCurves = found;
		preview = null;
		confirmApply = false;
	}

	function useLassoBounds() {
		const brushed = workbench.brushedDepthIndices;
		if (brushed.size === 0) return;
		const dept = wellData.deptCurve;
		let minD = Infinity;
		let maxD = -Infinity;
		for (const idx of brushed) {
			const d = dept[idx];
			if (typeof d === 'number' && Number.isFinite(d)) {
				if (d < minD) minD = d;
				if (d > maxD) maxD = d;
			}
		}
		if (!Number.isFinite(minD) || !Number.isFinite(maxD)) return;
		condition = 'between';
		topDepthDisplay = roundDepthForInput(minD, depthDisplay.unit, 2);
		bottomDepthDisplay = roundDepthForInput(maxD, depthDisplay.unit, 2);
		preview = null;
		confirmApply = false;
	}

	function buildRequestPayload() {
		const topNum = parseFiniteOrNull(topDepthDisplay);
		const botNum = parseFiniteOrNull(bottomDepthDisplay);
		return {
			mode,
			condition,
			topDepth: condition === 'above' ? null : topNum,
			bottomDepth: condition === 'below' ? null : botNum,
			depthUnit: depthDisplay.unit,
			inclusive,
			curves: mode === 'nullify_curves' ? selectedCurves : undefined,
			includeOriBackups
		};
	}

	let canRunPreview = $derived.by(() => {
		const topNum = parseFiniteOrNull(topDepthDisplay);
		const botNum = parseFiniteOrNull(bottomDepthDisplay);
		if (boundsGuard.blocksFullWell) return false;
		if (mode === 'nullify_curves' && selectedCurves.length === 0) return false;
		if (condition === 'below') return topNum !== null;
		if (condition === 'above') return botNum !== null;
		if (condition === 'between') return topNum !== null && botNum !== null && topNum <= botNum;
		if (condition === 'outside') return topNum !== null && botNum !== null && topNum < botNum;
		return false;
	});

	async function runPreview() {
		if (!canRunPreview) return;
		isPreviewing = true;
		localError = null;
		confirmApply = false;
		try {
			preview = await wellData.previewDepthInterval(buildRequestPayload());
			if (preview.existing_snapshots) {
				snapshots = preview.existing_snapshots;
			}
		} catch (e: any) {
			localError = e?.message || 'Failed to preview depth-interval impact';
			preview = null;
		} finally {
			isPreviewing = false;
		}
	}

	async function executeApply() {
		if (!canRunPreview) return;
		localError = null;
		try {
			const res = await wellData.applyDepthInterval({
				...buildRequestPayload(),
				snapshotBeforeDelete,
				pruneAncillary,
				confirm: true
			});
			confirmApply = false;
			preview = null;
			pruneAncillary = false;
			if (res.applied) {
				topDepthDisplay = null;
				bottomDepthDisplay = null;
				workbench.qaqcTrimPreviewBands = [];
			}
			if (res.existing_snapshots) {
				snapshots = res.existing_snapshots;
			} else {
				await refreshSnapshots();
			}
			const snapTag = res.snapshot_version ? ` (Parquet backup v${res.snapshot_version})` : '';
			onStatusMessage?.(`${res.message}${snapTag} ✓`);
		} catch (e: any) {
			localError = e?.message || 'Failed to delete depth interval data';
		}
	}

	async function executeRestore(version: number) {
		localError = null;
		try {
			const res = await wellData.restoreDepthSnapshot(version);
			confirmRestoreVersion = null;
			preview = null;
			await refreshSnapshots();
			onStatusMessage?.(res.message);
		} catch (e: any) {
			localError = e?.message || `Failed to restore snapshot v${version}`;
		}
	}

	function fmtRangeM(minM: number | null | undefined, maxM: number | null | undefined): string {
		if (minM == null || maxM == null || !Number.isFinite(minM) || !Number.isFinite(maxM)) {
			return '—';
		}
		return `${fmtDepth(depthFromMeters(minM, depthDisplay.unit), depthDisplay.unit)} – ${fmtDepth(depthFromMeters(maxM, depthDisplay.unit), depthDisplay.unit)}`;
	}
</script>

<div class="mt-1.5 space-y-2">
	<!-- Action Mode: Trim Whole Well vs Nullify Selected Curves -->
	<div class="grid grid-cols-2 gap-1">
		<button
			type="button"
			onclick={() => setMode('trim_well')}
			class="rounded-sm border px-1.5 py-1 text-left transition-colors {mode === 'trim_well'
				? 'border-red-500 bg-red-50/80 text-red-900'
				: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
		>
			<div class="text-[10.5px] font-semibold">Trim Well Range</div>
			<div class="text-[9px] opacity-80">Crop all curves &amp; depth grid</div>
		</button>
		<button
			type="button"
			onclick={() => setMode('nullify_curves')}
			class="rounded-sm border px-1.5 py-1 text-left transition-colors {mode ===
			'nullify_curves'
				? 'border-blue-600 bg-blue-50/80 text-blue-900'
				: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
		>
			<div class="text-[10.5px] font-semibold">Nullify Curve(s)</div>
			<div class="text-[9px] opacity-80">Set selected curves to NaN</div>
		</button>
	</div>

	<!-- Depth Interval Condition Rule -->
	<div class="space-y-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
		<div class="flex items-center justify-between gap-2">
			<label for="trim-condition-select" class="text-[11px] font-medium text-[var(--text-primary)]">
				Rule
			</label>
			<select
				id="trim-condition-select"
				bind:value={condition}
				onchange={() => {
					preview = null;
					confirmApply = false;
				}}
				class="h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px] font-medium text-[var(--text-primary)]"
			>
				<option value="below">Delete Below (&gt; Depth)</option>
				<option value="above">Delete Above (&lt; Depth)</option>
				<option value="between">Delete Between [Top, Bottom]</option>
				<option value="outside">Keep Only [Top, Bottom] (Trim Outside)</option>
			</select>
		</div>

		<!-- Dynamic Depth Bound Inputs -->
		{#if condition === 'below'}
			<label class="block">
				<span class="mb-0.5 block text-[10px] font-medium text-[var(--text-muted)]">
					Remove all data deeper than ({depthDisplay.unit} MD)
				</span>
				<input
					type="number"
					step="any"
					placeholder={`e.g. ${roundDepthForInput(wellData.depthRange.max, depthDisplay.unit, 1)}`}
					bind:value={topDepthDisplay}
					oninput={() => {
						preview = null;
						confirmApply = false;
					}}
					class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-semibold text-[var(--text-primary)]"
				/>
			</label>
		{:else if condition === 'above'}
			<label class="block">
				<span class="mb-0.5 block text-[10px] font-medium text-[var(--text-muted)]">
					Remove all data shallower than ({depthDisplay.unit} MD)
				</span>
				<input
					type="number"
					step="any"
					placeholder={`e.g. ${roundDepthForInput(wellData.depthRange.min, depthDisplay.unit, 1)}`}
					bind:value={bottomDepthDisplay}
					oninput={() => {
						preview = null;
						confirmApply = false;
					}}
					class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-semibold text-[var(--text-primary)]"
				/>
			</label>
		{:else}
			<div class="grid grid-cols-2 gap-1.5">
				<label class="block">
					<span class="mb-0.5 block text-[10px] font-medium text-[var(--text-muted)]">
						{condition === 'outside' ? 'Keep Top' : 'Top Depth'} ({depthDisplay.unit} MD)
					</span>
					<input
						type="number"
						step="any"
						placeholder="Top"
						bind:value={topDepthDisplay}
						oninput={() => {
							preview = null;
							confirmApply = false;
						}}
						class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-semibold text-[var(--text-primary)]"
					/>
				</label>
				<label class="block">
					<span class="mb-0.5 block text-[10px] font-medium text-[var(--text-muted)]">
						{condition === 'outside' ? 'Keep Bottom' : 'Bottom Depth'} ({depthDisplay.unit} MD)
					</span>
					<input
						type="number"
						step="any"
						placeholder="Bottom"
						bind:value={bottomDepthDisplay}
						oninput={() => {
							preview = null;
							confirmApply = false;
						}}
						class="mono-num h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-semibold text-[var(--text-primary)]"
					/>
				</label>
			</div>
		{/if}

		<div class="flex flex-wrap items-center justify-between gap-1 pt-0.5">
			{#if condition === 'below' || condition === 'above'}
				<label class="flex cursor-pointer items-center gap-1.5 text-[10px] text-[var(--text-secondary)]">
					<input
						type="checkbox"
						bind:checked={inclusive}
						onchange={() => {
							preview = null;
							confirmApply = false;
						}}
						class="h-3 w-3 rounded-xs accent-red-600"
					/>
					<span>Include exact cutoff ({condition === 'below' ? '≥' : '≤'})</span>
				</label>
			{:else}
				<span class="text-[9.5px] text-[var(--text-muted)]">
					{condition === 'between'
						? 'Inclusive [Top, Bottom] highlighted on track'
						: 'Data outside [Top, Bottom] highlighted on track'}
				</span>
			{/if}

			<div class="flex items-center gap-1">
				{#if topDepthDisplay !== null || bottomDepthDisplay !== null}
					<button
						type="button"
						onclick={clearBounds}
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
						title="Clear depth cutoff inputs and dismiss preview highlight"
					>
						Clear
					</button>
				{/if}
				{#if workbench.brushedDepthIndices.size > 0}
					<button
						type="button"
						onclick={useLassoBounds}
						class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
					>
						Use Lasso Bounds ({workbench.brushedDepthIndices.size})
					</button>
				{/if}
			</div>
		</div>

		{#if boundsGuard.message}
			<div
				class="rounded-xs border px-1.5 py-1 text-[10px] {boundsGuard.blocksFullWell
					? 'border-red-300 bg-red-50 font-medium text-red-800'
					: 'border-amber-300 bg-amber-50 text-amber-900'}"
			>
				{boundsGuard.message}
			</div>
		{/if}
	</div>

	<!-- Curve Multi-Picker when mode === 'nullify_curves' -->
	{#if mode === 'nullify_curves'}
		<div class="space-y-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
			<div class="flex items-center justify-between gap-1">
				<span class="text-[10px] font-semibold text-[var(--text-muted)] uppercase">
					Target Curves ({selectedCurves.length})
				</span>
				<div class="flex items-center gap-1">
					<button
						type="button"
						onclick={selectCurvesWithDataInInterval}
						class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
						title="Auto-select every curve that has valid points in the highlighted interval"
					>
						In Interval
					</button>
					<button
						type="button"
						onclick={() => {
							selectedCurves = curveList.filter((c) => !c.endsWith('_ORI'));
							preview = null;
							confirmApply = false;
						}}
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
					>
						All
					</button>
					{#if selectedCurves.length > 0}
						<button
							type="button"
							onclick={() => {
								selectedCurves = [];
								preview = null;
								confirmApply = false;
							}}
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
						>
							Clear
						</button>
					{/if}
				</div>
			</div>
			<div class="flex max-h-24 flex-wrap gap-1 overflow-y-auto pt-0.5">
				{#each curveList as c (c)}
					{@const checked = selectedCurves.includes(c)}
					<button
						type="button"
						onclick={() => toggleCurve(c)}
						aria-pressed={checked}
						class="mono-num rounded-xs border px-1.5 py-0.5 text-[10px] font-medium transition-colors {checked
							? 'border-blue-600 bg-blue-600 font-semibold text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:border-blue-300'}"
					>
						{c}
					</button>
				{/each}
			</div>
		</div>
	{/if}

	<!-- Safety Options -->
	<div class="space-y-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px]">
		<label class="flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]">
			<input
				type="checkbox"
				bind:checked={includeOriBackups}
				onchange={() => {
					preview = null;
					confirmApply = false;
				}}
				class="h-3.5 w-3.5 rounded-xs accent-blue-600"
			/>
			<span>Also trim matching depths from <span class="mono-num">*_ORI</span> backup curves</span>
		</label>
		<label class="flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]">
			<input
				type="checkbox"
				bind:checked={snapshotBeforeDelete}
				class="h-3.5 w-3.5 rounded-xs accent-emerald-600"
			/>
			<span>Save versioned Parquet backup before deleting (recommended)</span>
		</label>
	</div>

	<!-- Preview Button -->
	<button
		type="button"
		disabled={!canRunPreview || isPreviewing || wellData.isCalculating}
		onclick={runPreview}
		class="h-7 w-full rounded-sm border border-blue-600 bg-blue-50 px-2 text-xs font-semibold text-blue-800 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-45"
	>
		{isPreviewing ? 'Computing Impact…' : 'Preview Deletion Impact'}
	</button>

	{#if localError}
		<div class="rounded-sm border border-red-300 bg-red-50 px-2 py-1.5 text-[10.5px] text-red-800">
			{localError}
		</div>
	{/if}

	<!-- Impact Preview Summary & Confirmation Gate -->
	{#if preview}
		<div class="space-y-1.5 rounded-sm border border-amber-300 bg-amber-50/70 p-2 text-[10.5px]">
			<div class="flex items-center justify-between font-semibold text-amber-950">
				<span>Impact Summary</span>
				<span class="mono-num">
					{preview.total_samples_removed.toLocaleString()} samples · {preview.affected_curves
						.length} curve{preview.affected_curves.length === 1 ? '' : 's'}
				</span>
			</div>

			{#if preview.total_samples_removed === 0}
				<p class="text-[10px] text-amber-900">
					No valid curve samples fall in this interval. Nothing will be deleted.
				</p>
			{:else}
				<div class="space-y-0.5 text-[10px] text-amber-950">
					<div>
						Range:
						<span class="mono-num font-semibold">
							{fmtRangeM(preview.previous_range_m.min, preview.previous_range_m.max)}
						</span>
						→
						<span class="mono-num font-semibold text-emerald-800">
							{fmtRangeM(preview.new_range_m.min, preview.new_range_m.max)}
						</span>
					</div>
					<div>
						Empty depth rows dropped:
						<strong class="mono-num">{preview.rows_removed.toLocaleString()}</strong>
						({preview.remaining_rows.toLocaleString()} rows remaining)
					</div>
				</div>

				<!-- Affected Curves Chips -->
				<div class="flex max-h-20 flex-wrap gap-1 overflow-y-auto pt-0.5">
					{#each preview.affected_curves as ac (ac.curve)}
						<span
							class="mono-num rounded-xs border border-amber-300 bg-white px-1.5 py-0.5 text-[9.5px] text-slate-800"
							title={`${ac.curve}: removes ${ac.samples_removed} pts, keeps ${ac.remaining_samples} pts`}
						>
							<strong>{ac.curve}</strong> −{ac.samples_removed.toLocaleString()}
						</span>
					{/each}
				</div>

				<!-- Ancillary Data Warning -->
				{#if preview.ancillary_in_interval.total > 0}
					{@const anc = preview.ancillary_in_interval}
					<div class="rounded-xs border border-amber-400 bg-white/80 p-1.5 text-[10px] text-amber-950">
						<div class="font-semibold">
							Ancillary records inside interval ({anc.total}):
						</div>
						<div class="mt-0.5 flex flex-wrap gap-x-2 gap-y-0.5 text-[9.5px] text-slate-700">
							{#if anc.counts.formation_tops > 0}
								<span>Tops: {anc.counts.formation_tops}</span>
							{/if}
							{#if anc.counts.core_samples > 0}
								<span>Core: {anc.counts.core_samples}</span>
							{/if}
							{#if anc.counts.pressure_tests > 0}
								<span>Pressure: {anc.counts.pressure_tests}</span>
							{/if}
							{#if anc.counts.fluid_contacts > 0}
								<span>Contacts: {anc.counts.fluid_contacts}</span>
							{/if}
							{#if anc.counts.perforations > 0}
								<span>Perfs: {anc.counts.perforations}</span>
							{/if}
							{#if anc.counts.mud_gas_peaks > 0}
								<span>Mud Gas: {anc.counts.mud_gas_peaks}</span>
							{/if}
							{#if anc.counts.hole_sections > 0}
								<span>Hole Sections: {anc.counts.hole_sections} (kept)</span>
							{/if}
							{#if anc.counts.survey_points > 0}
								<span>Surveys: {anc.counts.survey_points} (kept)</span>
							{/if}
						</div>
						{#if anc.prunable_total > 0}
							<label class="mt-1 flex cursor-pointer items-center gap-1.5 text-[10px] text-red-800">
								<input
									type="checkbox"
									bind:checked={pruneAncillary}
									class="h-3 w-3 rounded-xs accent-red-600"
								/>
								<span>
									Also delete {anc.prunable_total} non-survey ancillary record{anc.prunable_total ===
									1
										? ''
										: 's'} in interval
								</span>
							</label>
						{/if}
					</div>
				{/if}

				{#if preview.would_empty_well}
					<div class="rounded-xs border border-red-300 bg-red-50 p-1.5 text-[10px] font-semibold text-red-800">
						Blocked: this interval would remove all curve data from the well. Narrow the depth bounds.
					</div>
				{:else if !confirmApply}
					<button
						type="button"
						disabled={wellData.isCalculating}
						onclick={() => (confirmApply = true)}
						class="h-7 w-full rounded-sm border border-red-400 bg-white px-2 text-xs font-semibold text-red-700 hover:bg-red-50 disabled:opacity-45"
					>
						{mode === 'trim_well'
							? 'Trim Well Depth Interval...'
							: 'Nullify Selected Curves...'}
					</button>
				{:else}
					<div class="flex items-center gap-1.5 pt-0.5">
						<button
							type="button"
							onclick={() => (confirmApply = false)}
							class="h-7 rounded-sm border border-[var(--border-hairline)] bg-white px-2.5 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-slate-50"
						>
							Cancel
						</button>
						<button
							type="button"
							disabled={wellData.isCalculating}
							onclick={executeApply}
							class="h-7 flex-1 rounded-sm bg-red-600 px-2 text-xs font-semibold text-white hover:bg-red-700 disabled:opacity-45"
						>
							{wellData.isCalculating
								? 'Applying…'
								: `Confirm Delete (${preview.total_samples_removed.toLocaleString()} pts)`}
						</button>
					</div>
				{/if}
			{/if}
		</div>
	{/if}

	<!-- Pre-Trim Parquet Snapshot Restore List -->
	{#if snapshots.length > 0 || loadingSnapshots}
		<div class="space-y-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
			<div class="flex items-center justify-between">
				<span class="text-[10px] font-semibold text-[var(--text-muted)] uppercase">
					Pre-Trim Backups ({snapshots.length})
				</span>
				<button
					type="button"
					onclick={refreshSnapshots}
					class="text-[9.5px] font-medium text-blue-700 hover:underline"
				>
					Refresh
				</button>
			</div>
			<div class="max-h-28 space-y-1 overflow-y-auto">
				{#each snapshots as snap (snap.curve_version)}
					<div
						class="flex items-center justify-between gap-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[10px]"
					>
						<div class="min-w-0 flex-1">
							<div class="mono-num font-semibold text-[var(--text-primary)]">
								Snapshot v{snap.curve_version}
								{#if snap.removed_samples}
									<span class="font-normal text-[var(--text-muted)]">
										(before −{snap.removed_samples.toLocaleString()} pts)
									</span>
								{/if}
							</div>
							{#if snap.previous_range_m}
								<div class="mono-num truncate text-[9px] text-[var(--text-muted)]">
									Orig: {fmtRangeM(snap.previous_range_m.min, snap.previous_range_m.max)}
								</div>
							{:else if snap.summary}
								<div class="truncate text-[9px] text-[var(--text-muted)]">{snap.summary}</div>
							{/if}
						</div>
						{#if confirmRestoreVersion === snap.curve_version}
							<div class="flex shrink-0 items-center gap-1">
								<button
									type="button"
									onclick={() => (confirmRestoreVersion = null)}
									class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] text-[var(--text-secondary)]"
								>
									Cancel
								</button>
								<button
									type="button"
									disabled={wellData.isCalculating}
									onclick={() => executeRestore(snap.curve_version)}
									class="h-5 rounded-xs bg-amber-600 px-1.5 text-[9.5px] font-semibold text-white hover:bg-amber-700"
								>
									Restore
								</button>
							</div>
						{:else}
							<button
								type="button"
								disabled={wellData.isCalculating}
								onclick={() => (confirmRestoreVersion = snap.curve_version)}
								class="h-5 shrink-0 rounded-xs border border-amber-300 bg-amber-50 px-1.5 text-[9.5px] font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-45"
								title={`Restore all curves from Parquet snapshot v${snap.curve_version}`}
							>
								↺ v{snap.curve_version}
							</button>
						{/if}
					</div>
				{/each}
			</div>
		</div>
	{/if}
</div>
