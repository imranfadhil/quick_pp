<script lang="ts">
	import { postJson } from '$lib/api/client';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';

	interface Matrix {
		well_name: string;
		curves: string[];
		matrix: (number | null)[][];
		tail_matrix?: (number | null)[][];
		imputed_matrix?: (number | null)[][];
		depth_order?: 'ascending' | 'descending';
		min_depth: number;
		max_depth: number;
		samples: number[];
	}

	let selectedWell = $state('');
	let rawOnly = $state(true);
	let data = $state<Matrix | null>(null);
	let error = $state('');
	let loading = $state(false);
	let generation = 0;

	let options = $derived(
		workbench.scope === 'single-well'
			? workbench.wellId
				? [workbench.wellId]
				: []
			: projectData.wells
					.map((w) => w.name)
					.filter(
						(name) =>
							!projectData.selectedWellNames.length ||
							projectData.selectedWellNames.includes(name)
					)
	);

	$effect(() => {
		if (!options.includes(selectedWell)) selectedWell = options[0] ?? '';
	});

	$effect(() => {
		const project = workbench.projectId;
		const well = selectedWell;
		const zones = [...workbench.selectedZones];
		const min = workbench.depthFilter?.min ?? null;
		const max = workbench.depthFilter?.max ?? null;
		const rawFlag = rawOnly;
		void workbench.missingMatrixRevision;
		const current = ++generation;
		data = null;
		error = '';
		if (!project || !well || !options.includes(well)) {
			loading = false;
			return;
		}
		loading = true;
		postJson<Matrix>(
			`/quick_pp/workspace/projects/${encodeURIComponent(project)}/qaqc/missing_matrix`,
			{
				well_name: well,
				zones: zones.length ? zones : null,
				min_depth: min,
				max_depth: max,
				depth_order: 'ascending',
				raw_only: rawFlag
			}
		)
			.then((response) => {
				if (current === generation) data = response;
			})
			.catch((e: unknown) => {
				if (current === generation)
					error = e instanceof Error ? e.message : 'Failed to load missing data matrix';
			})
			.finally(() => {
				if (current === generation) loading = false;
			});
	});

	function cellColor(
		missFrac: number | null,
		tailFrac: number | null,
		impFrac: number | null
	): string {
		if (missFrac === null) return '#f1f5f9';
		if (impFrac !== null && impFrac > 0.05) {
			// Imputed interval highlighted in cyan/sky
			return impFrac > 0.5 ? '#0284c7' : '#38bdf8';
		}
		if (missFrac <= 0.001) return '#22a078'; // Present
		const internalFrac = Math.max(0, missFrac - (tailFrac ?? 0));
		if (internalFrac <= 0.001 && (tailFrac ?? 0) > 0) {
			// Unlogged top/bottom tool tail
			return '#cbd5e1';
		}
		// Internal missing gap (amber -> crimson)
		const r = Math.round(239);
		const g = Math.round(140 - Math.min(1, internalFrac) * 85);
		const b = Math.round(68 - Math.min(1, internalFrac) * 20);
		return `rgb(${r}, ${g}, ${b})`;
	}

	function binDepthDisp(fraction: number): string {
		if (!data) return '';
		const dM = data.min_depth + fraction * (data.max_depth - data.min_depth);
		return depthFromMeters(dM, depthDisplay.unit).toFixed(1);
	}
</script>

<div class="flex h-full flex-col bg-[var(--bg-surface)]">
	<div class="shrink-0 border-b border-[var(--border-hairline)] p-2 text-xs">
		<div class="flex flex-wrap items-center justify-between gap-2">
			<div class="font-semibold">Missing Data Matrix ({depthDisplay.unit})</div>
			<label class="flex cursor-pointer items-center gap-1.5 text-[10.5px] text-[var(--text-secondary)]">
				<input type="checkbox" bind:checked={rawOnly} class="h-3 w-3 rounded-xs" />
				<span>Raw petrophysical logs only</span>
			</label>
		</div>
		<label class="mt-1 flex items-center gap-2">
			<span class="text-[11px] text-[var(--text-secondary)]">Well</span>
			<select
				bind:value={selectedWell}
				disabled={options.length < 2}
				class="min-w-0 flex-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1 text-xs"
			>
				{#each options as well}<option value={well}>{well}</option>{/each}
			</select>
		</label>
		<div class="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-[var(--text-secondary)]">
			<span>Depth increases downward.</span>
			<span class="inline-flex items-center gap-1">
				<span class="inline-block h-2.5 w-2.5 rounded-xs bg-[#22a078]"></span> Present
			</span>
			<span class="inline-flex items-center gap-1">
				<span class="inline-block h-2.5 w-2.5 rounded-xs bg-[#ef4444]"></span> Internal gap
			</span>
			<span class="inline-flex items-center gap-1">
				<span class="inline-block h-2.5 w-2.5 rounded-xs bg-[#cbd5e1]"></span> Unlogged tail
			</span>
			<span class="inline-flex items-center gap-1">
				<span class="inline-block h-2.5 w-2.5 rounded-xs bg-[#0284c7]"></span> Imputed (*_IMP)
			</span>
		</div>
	</div>
	{#if loading}
		<p class="p-3 text-xs">Loading missing data…</p>
	{:else if error}
		<p role="alert" class="p-3 text-xs text-red-700">{error}</p>
	{:else if !data}
		<p class="p-3 text-xs text-[var(--text-muted)]">
			Select a project and well to view missing data.
		</p>
	{:else}
		<div class="min-h-0 flex-1 overflow-auto p-1">
			<svg
				width={Math.max(220, 96 + data.curves.length * 46)}
				height="610"
				role="img"
				aria-label={`Missing data by depth for ${data.well_name}, shallower depths at the top`}
			>
				<text x="4" y="72" font-size="10" fill="currentColor">MD ({depthDisplay.unit})</text>
				{#each data.curves as curve, col}
					<text
						x={98 + col * 46}
						y="78"
						transform={`rotate(-48 ${98 + col * 46} 78)`}
						font-size="10"
						font-weight="600"
						fill="currentColor">{curve}</text
					>
					{#each data.matrix[col] as value, row}
						{@const tailVal = data.tail_matrix?.[col]?.[row] ?? 0}
						{@const impVal = data.imputed_matrix?.[col]?.[row] ?? 0}
						<rect
							x={94 + col * 46}
							y={90 + (row * 500) / data.samples.length}
							width="42"
							height={Math.max(1.2, 500 / data.samples.length)}
							fill={cellColor(value, tailVal, impVal)}
						>
							<title
								>{curve}: {value === null
									? 'no samples'
									: `${(value * 100).toFixed(1)}% missing`}{tailVal && tailVal > 0
									? ` (${(tailVal * 100).toFixed(0)}% unlogged tail)`
									: ''}{impVal && impVal > 0
									? ` · ${(impVal * 100).toFixed(0)}% imputed`
									: ''}; MD {depthFromMeters(
									data.min_depth +
										((row + 0.5) * (data.max_depth - data.min_depth)) / data.samples.length,
									depthDisplay.unit
								).toFixed(2)} {depthDisplay.unit}; {data.samples[row]} samples</title
							>
						</rect>
					{/each}
				{/each}
				{#each [0, 0.25, 0.5, 0.75, 1] as fraction}
					<text x="4" y={94 + fraction * 500} font-size="10" fill="currentColor">
						{binDepthDisp(fraction)}
					</text>
				{/each}
			</svg>
		</div>
	{/if}
</div>
