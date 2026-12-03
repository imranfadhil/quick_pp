<script lang="ts">
	import { workbench } from '$lib/state/workbench.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { selectGamma } from '$lib/utils/lithology';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';

	interface Props {
		onchange: () => void;
	}

	let { onchange }: Props = $props();
</script>

<div class="mb-2 space-y-0.5">
	<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
		<span class="text-xs font-medium">Shale indicator</span>
		<select value={workbench.lithoParams.gammaSource}
			onchange={(event) => {
				selectGamma(workbench.lithoParams, {
					gammaSource: event.currentTarget.value as 'gr' | 'cgr' | 'derived_cgr' | 'sp' | 'min_gr_sp'
				});
				onchange();
			}}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs">
			<option value="gr">GR</option>
			<option value="cgr">Selected gamma curve (SGR / CGR)</option>
			<option value="derived_cgr">Derived CGR (Th + K)</option>
			<option value="sp">SP (Legacy / No-GR)</option>
			<option value="min_gr_sp">min(GR, SP) — Hot Sand</option>
		</select>
	</div>
	{#if workbench.lithoParams.gammaSource === 'sp' || workbench.lithoParams.gammaSource === 'min_gr_sp'}
		<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
			<span class="text-xs font-medium">SP curve</span>
			<select value={workbench.lithoParams.spCurve}
				onchange={(event) => {
					workbench.lithoParams.spCurve = event.currentTarget.value;
					onchange();
				}}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs">
				{#if !Object.keys(wellData.curves).includes(workbench.lithoParams.spCurve)}
					<option value={workbench.lithoParams.spCurve}>{workbench.lithoParams.spCurve} (not loaded)</option>
				{/if}
				{#each Object.keys(wellData.curves).sort() as curve}<option value={curve}>{curve}</option>{/each}
			</select>
		</div>
		<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
			<span class="text-xs font-medium">SP polarity</span>
			<select value={workbench.lithoParams.spPolarity}
				onchange={(event) => {
					workbench.lithoParams.spPolarity = event.currentTarget.value as 'normal' | 'reversed';
					onchange();
				}}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs">
				<option value="normal">Normal (Rmf &gt; Rw)</option>
				<option value="reversed">Reversed (Rmf &lt; Rw)</option>
			</select>
		</div>
		<label class="flex cursor-pointer items-center gap-1.5 py-0.5 text-[11px] text-[var(--text-secondary)]">
			<input
				type="checkbox"
				bind:checked={workbench.lithoParams.spDetrend}
				onchange={onchange}
				class="h-3 w-3 rounded-xs border-[var(--border-hairline)]"
			/>
			<span>Auto-detrend SP shale baseline to 0 mV</span>
		</label>
		<div class="grid grid-cols-2 gap-1.5 py-0.5">
			<label class="flex flex-col gap-0.5 text-[10px] text-[var(--text-secondary)]">
				<span>SP Clean (mV, auto if blank)</span>
				<input
					type="number"
					step="1"
					placeholder="Auto P05"
					value={workbench.lithoParams.spClean ?? ''}
					onchange={(e) => {
						const raw = e.currentTarget.value.trim();
						workbench.lithoParams.spClean = raw === '' ? null : Number(raw);
						onchange();
					}}
					class="mono-num h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs text-[var(--text-primary)]"
				/>
			</label>
			<label class="flex flex-col gap-0.5 text-[10px] text-[var(--text-secondary)]">
				<span>SP Shale (mV, auto if blank)</span>
				<input
					type="number"
					step="1"
					placeholder={workbench.lithoParams.spDetrend ? '0' : 'Auto P95'}
					value={workbench.lithoParams.spShale ?? ''}
					onchange={(e) => {
						const raw = e.currentTarget.value.trim();
						workbench.lithoParams.spShale = raw === '' ? null : Number(raw);
						onchange();
					}}
					class="mono-num h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs text-[var(--text-primary)]"
				/>
			</label>
		</div>
		<p class="text-[10px] text-[var(--text-secondary)]">
			WBM only. {workbench.lithoParams.gammaSource === 'min_gr_sp'
				? 'Takes min(Vsh_GR, Vsh_SP) to avoid condemning radioactive/arkosic sands.'
				: 'Uses SP deflection for Vsh when GR is missing or uncalibrated.'}
		</p>
	{:else if workbench.lithoParams.gammaSource === 'cgr'}
		<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
			<span class="text-xs font-medium">Gamma curve</span>
			<select value={workbench.lithoParams.gammaCurve}
				onchange={(event) => {
					selectGamma(workbench.lithoParams, { gammaCurve: event.currentTarget.value });
					onchange();
				}}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs">
				{#if !Object.keys(wellData.curves).includes(workbench.lithoParams.gammaCurve)}
					<option value={workbench.lithoParams.gammaCurve}>{workbench.lithoParams.gammaCurve} (not loaded)</option>
				{/if}
				{#each Object.keys(wellData.curves).sort() as curve}<option value={curve}>{curve}</option>{/each}
			</select>
		</div>
	{:else if workbench.lithoParams.gammaSource === 'derived_cgr'}
		<p class="text-[10px] text-[var(--text-secondary)]">CGR_SYN = Th (ppm) × Th coefficient + K (%) × K coefficient. Verify units and coefficients for the tool before use.</p>
		{#each ['thoriumCurve', 'potassiumCurve'] as key}
			{@const selected = key === 'thoriumCurve' ? workbench.lithoParams.thoriumCurve : workbench.lithoParams.potassiumCurve}
			<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium">{key === 'thoriumCurve' ? 'Thorium (ppm)' : 'Potassium (%)'}</span>
				<select value={selected}
					onchange={(event) => {
						if (key === 'thoriumCurve') workbench.lithoParams.thoriumCurve = event.currentTarget.value;
						else workbench.lithoParams.potassiumCurve = event.currentTarget.value;
						onchange();
					}}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs">
					{#if !Object.keys(wellData.curves).includes(selected)}<option value={selected}>{selected} (not loaded)</option>{/if}
					{#each Object.keys(wellData.curves).sort() as curve}<option value={curve}>{curve}</option>{/each}
				</select>
			</div>
		{/each}
		<NumericScrubber label="Th coefficient" bind:value={workbench.lithoParams.cgrThCoefficient} unit="gAPI/ppm" min={0.01} max={100} step={0.1} onrun={onchange} />
		<NumericScrubber label="K coefficient" bind:value={workbench.lithoParams.cgrKCoefficient} unit="gAPI/%" min={0.01} max={100} step={0.1} onrun={onchange} />
	{/if}
	<p class="text-[10px] text-[var(--text-secondary)]">Calibrate endpoints independently for each gamma response.</p>
</div>
