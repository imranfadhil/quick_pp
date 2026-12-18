<script lang="ts">
	import { untrack } from 'svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import {
		densityToGradient,
		fpt,
		FPT_DENSITY_BOUNDS,
		FPT_FLUID_COLORS,
		FPT_PHASES,
		type FptGroupMode,
		type FptOverride,
		type FptPhase
	} from '$lib/state/fpt.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { zoneSelectionLabel } from '$lib/state/projectParams.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtNum } from '$lib/utils/formatters';

	let fptProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const backendEnv = projectData.getModuleProvenance('fpt');
		if (backendEnv) return backendEnv;
		return {
			module: 'fpt',
			method: `fpt_${fpt.method}`,
			ssot_anchor: 'mw-standalone-fpt',
			ssot_anchors: [
				'mw-standalone-fpt',
				'method-fpt-compartments',
				'method-fpt-remarks-qc'
			],
			triggered_by: 'ui',
			saved: null,
			params_used: {
				regression_method: { value: fpt.method, origin: 'user' },
				group_mode: { value: fpt.groupMode, origin: 'user' },
				excess_reference_mode: { value: fpt.excessRefMode, origin: 'user' },
				shared_regional_water: { value: Boolean(fpt.sharedRegionalWater), origin: 'user' }
			},
			units: {
				pressure: fpt.pressureUnit,
				depth: fpt.depthUnit
			},
			datum: { tvd_source: 'TVDSS (KB/DFE + offshore water depth)' }
		};
	});

	let owcName = $state<'FWL' | 'OWC' | 'GWC'>('FWL');
	let confirmWrite = $state(false);
	let showGroupEditor = $state(false);

	const PHASE_LABEL: Record<FptPhase, string> = { GAS: 'Gas', OIL: 'Oil', WATER: 'Water' };

	// Reset module state when switching projects; isolate & restore saved settings per well scope
	let lastProjectId: string | null = null;
	let lastWellScopeId: string = '';
	$effect(() => {
		const pid = workbench.projectId;
		const _gen = projectData.projectModuleParams;
		const _wellCount = projectData.wells.length;
		const _selWells = [...projectData.selectedWellNames];
		void workbench.selectedZones;
		untrack(() => {
			if (!pid) return;
			if (pid !== lastProjectId) {
				lastProjectId = pid;
				lastWellScopeId = '';
				fpt.reset();
			}
			const nextWellScopeId = `${pid}|${fpt.wellScopeKey()}`;
			if (nextWellScopeId !== lastWellScopeId) {
				const prev = lastWellScopeId || null;
				lastWellScopeId = nextWellScopeId;
				fpt.switchScope(prev);
			} else {
				fpt.restoreSettings(false, false);
			}
		});
		void _gen;
		void _wellCount;
		void _selWells;
	});

	// Keep FPT depth unit synchronized with the global depthDisplay preference
	$effect(() => {
		const globalUnit = depthDisplay.unit;
		untrack(() => {
			if (fpt.depthUnit !== globalUnit) {
				fpt.depthUnit = globalUnit;
			}
		});
	});

	// Debounced live re-analysis whenever scope, settings, or Tops Block/System tags change
	let debounceId: ReturnType<typeof setTimeout> | null = null;
	$effect(() => {
		const topsSig = fpt.isTopsDrivenMode
			? projectData.wells
					.map(
						(w) =>
							`${w.name}:${(w.formation_tops ?? [])
								.map((t) => `${t.name}|${t.fault_block ?? ''}|${t.pressure_system ?? ''}`)
								.join(',')}`
					)
					.join(';')
			: '';
		const sig = JSON.stringify({
			pid: workbench.projectId,
			pu: fpt.pressureUnit,
			du: fpt.depthUnit,
			m: fpt.method,
			n: fpt.nSimulations,
			gu: fpt.gaugeUncertaintyPsi,
			du_err: fpt.depthUncertaintyM,
			zf: fpt.useZoneFilter,
			gm: fpt.groupMode,
			gw: fpt.groupByWell,
			zg: fpt.groupMode === 'custom' ? $state.snapshot(fpt.zoneGroups) : null,
			az: fpt.activeZone,
			zones: workbench.selectedZones,
			blocks: workbench.selectedBlocks,
			systems: workbench.selectedPressureSystems,
			wells: projectData.selectedWellNames,
			topsSig,
			ov: $state.snapshot(fpt.overrides),
			ovz: $state.snapshot(fpt.overridesByZone),
			ref: fpt.refDensity,
			erm: fpt.excessRefMode,
			srw: fpt.sharedRegionalWater,
			srww: $state.snapshot(fpt.sharedRegionalWaterByWell),
			fluids: $state.snapshot(fpt.allowedFluids),
			fluidz: $state.snapshot(fpt.allowedFluidsByZone)
		});
		if (!workbench.projectId) return;
		void sig;
		if (debounceId) clearTimeout(debounceId);
		debounceId = setTimeout(() => {
			untrack(() => void fpt.analyze());
		}, 350);
		return () => {
			if (debounceId) clearTimeout(debounceId);
		};
	});

	let res = $derived(fpt.result);
	let currentOverrides = $derived(fpt.getOverridesForZone());
	let availableZones = $derived(fpt.availableZones);
	let availableGroups = $derived(fpt.availableGroups);
	let activeAllowedFluids = $derived(fpt.getAllowedFluids());
	let activeFluidSystem = $derived(fpt.getFluidSystem());
	let activeGroupCount = $derived(fpt.zoneGroups.filter((g) => g.zones.length > 0).length);
	let ungroupedZones = $derived(availableZones.filter((z) => !fpt.groupForZone(z)));
	let hasTopsTags = $derived(
		fpt.availableBlocks.length > 0 ||
			fpt.availablePressureSystems.length > 0 ||
			projectData.topsCompartmentGroups.length > 0
	);
	let knownBlocks = $derived(
		[
			...new Set([
				...projectData.allBlocks,
				...fpt.availableBlocks
			])
		].sort()
	);
	let knownPressureSystems = $derived(
		[
			...new Set([
				...projectData.allPressureSystems,
				...fpt.availablePressureSystems
			])
		].sort()
	);

	function handleGroupModeChange(next: FptGroupMode) {
		fpt.setGroupMode(next);
		if (next === 'custom' && fpt.zoneGroups.length === 0) {
			showGroupEditor = true;
		} else if (next !== 'custom') {
			showGroupEditor = false;
		}
	}

	let groupCounts = $derived.by(() => {
		const map: Record<string, number> = {};
		for (const p of res?.points ?? []) {
			const g = (p.zone_group || p.zone || 'Unzoned').trim();
			map[g] = (map[g] ?? 0) + 1;
		}
		return map;
	});

	let counts = $derived.by(() => {
		const allPts = res?.points ?? [];
		const pts =
			fpt.activeZone !== 'ALL'
				? allPts.filter(
						(p) =>
							(p.zone_group || p.zone || 'Unzoned').trim().toUpperCase() ===
							fpt.activeZone.trim().toUpperCase()
				  )
				: allPts;
		const by: Record<'GAS' | 'OIL' | 'WATER' | 'UNASSIGNED' | 'QC', number> = {
			GAS: 0,
			OIL: 0,
			WATER: 0,
			UNASSIGNED: 0,
			QC: 0
		};
		for (const p of pts) {
			if (p.test_quality !== 'VALID') by.QC++;
			else by[p.fluid_type] += 1;
		}
		return {
			...by,
			total: pts.length,
			wells: new Set(pts.map((p) => p.well_name)).size,
			missing:
				fpt.activeZone !== 'ALL'
					? pts.filter((p) => p.tvdss === null).length
					: (res?.n_missing_tvdss ?? 0)
		};
	});

	function densityHint(ph: FptPhase, rho: number | null | undefined): string | null {
		if (rho === null || rho === undefined || !Number.isFinite(rho)) return null;
		const [lo, hi] = FPT_DENSITY_BOUNDS[ph];
		return rho < lo || rho > hi ? `outside typical ${lo}–${hi} g/cc` : null;
	}

	function eqGradient(rho: number | null): string {
		if (rho === null || !Number.isFinite(Number(rho))) return '—';
		return `${fmtNum(densityToGradient(Number(rho), fpt.pressureUnit, fpt.depthUnit), 4)} ${fpt.gradientUnit}`;
	}

	function setOverride(ph: FptPhase, patch: Partial<FptOverride>) {
		fpt.setOverride(ph, patch);
	}

	function numOrNull(v: string): number | null {
		if (v.trim() === '') return null;
		const n = Number(v);
		return Number.isFinite(n) ? n : null;
	}

	async function writeContacts(zone?: string) {
		confirmWrite = false;
		await fpt.writeContactsToWells(owcName, zone);
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<!-- Scope summary -->
		<div
			class="border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 py-2 text-[10.5px]"
		>
			<div class="mb-1 flex items-center justify-between">
				<span class="font-semibold text-[var(--text-primary)]"
					>Formation Pressure &amp; Contacts</span
				>
				<span class="mono-num rounded-xs bg-sky-100 px-1 text-[9px] font-bold text-sky-800"
					>STANDALONE</span
				>
			</div>
			<div class="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[var(--text-secondary)]">
				<span>Wells in scope</span>
				<span class="mono-num text-right font-semibold text-[var(--text-primary)]">
					{fpt.scopeWells()?.length ?? projectData.wells.length}/{projectData.wells
						.length}
					<span class="font-normal text-[var(--text-muted)]">({counts.wells} w/ FPT)</span
					>
				</span>
				<span>Zone filter</span>
				<label class="flex items-center justify-end gap-1">
					<input type="checkbox" bind:checked={fpt.useZoneFilter} class="h-3 w-3" />
					<span class="truncate text-right" title={zoneSelectionLabel()}>
						{fpt.useZoneFilter && workbench.selectedZones.length
							? zoneSelectionLabel()
							: 'All zones'}
					</span>
				</label>
				<span>Points</span>
				<span class="mono-num text-right">
					{#each FPT_PHASES as ph (ph)}
						<span
							class="ml-1"
							style="color: {FPT_FLUID_COLORS[ph]}"
							title="{PHASE_LABEL[ph]} (valid)"
						>
							●{counts[ph]}
						</span>
					{/each}
					<span class="ml-1 text-slate-500" title="Unassigned (valid)"
						>○{counts.UNASSIGNED}</span
					>
					<span class="ml-1 text-slate-400" title="Excluded / QC-flagged"
						>⊘{counts.QC}</span
					>
				</span>
			</div>
			{#if counts.missing > 0}
				<div
					class="mt-1 rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[9.5px] text-amber-800"
				>
					{counts.missing} point(s) lack TVDSS (no TVD/TVDSS curve, survey or TVDSS override)
					— ignored.
				</div>
			{/if}

			<!-- Multi-Well Fit Mode (Compare per-well interpretations vs Pool across wells) -->
			{#if (fpt.scopeWells()?.length ?? projectData.wells.length) > 1}
				<div
					class="mt-1.5 flex items-center justify-between gap-1 border-t border-[var(--border-hairline)] pt-1.5 text-[9.5px]"
				>
					<div
						class="flex h-5 items-center rounded-xs border border-[var(--border-hairline)] bg-white p-0.5"
					>
						<button
							type="button"
							onclick={() => fpt.setGroupByWell(true)}
							class="h-4 rounded-xs px-1.5 font-semibold transition-colors {fpt.groupByWell
								? 'bg-[var(--accent-primary)] text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
							title="Keep each well's saved pressure systems, gradients & contacts separate side-by-side"
						>
							Separate by well
						</button>
						<button
							type="button"
							onclick={() => fpt.setGroupByWell(false)}
							class="h-4 rounded-xs px-1.5 font-semibold transition-colors {!fpt.groupByWell
								? 'bg-[var(--accent-primary)] text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
							title="Pool matching zones / groups across selected wells into joint field-wide fits"
						>
							Pool across wells
						</button>
					</div>
					<button
						type="button"
						onclick={() => fpt.syncFromIndividualWells()}
						class="h-5 rounded-xs border border-sky-200 bg-sky-50 px-1.5 text-[9px] font-semibold text-sky-800 hover:bg-sky-100"
						title="Re-import saved groups, overrides & water settings from each selected well"
					>
						↻ Sync wells
					</button>
				</div>
			{/if}

			<!-- Compartment / Pressure System Grouping -->
			{#if availableZones.length > 1 || availableGroups.length > 0 || fpt.zoneGroups.length > 0 || hasTopsTags}
				<div
					class="mt-1.5 flex flex-col gap-1 border-t border-[var(--border-hairline)] pt-1.5"
				>
					<div class="flex items-center justify-between gap-1 text-[10px]">
						<div class="flex items-center gap-1">
							<span class="font-semibold text-[var(--text-primary)]">Group by:</span>
							<select
								value={fpt.groupMode}
								onchange={(e) =>
									handleGroupModeChange(
										(e.currentTarget as HTMLSelectElement).value as FptGroupMode
									)}
								class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[9.5px] font-medium text-[var(--text-primary)]"
								title="How FPT pressure stations are partitioned into compartments"
							>
								<option value="tops">Tops (Block × Sys)</option>
								<option value="pressure_system">Pressure System</option>
								<option value="fault_block">Fault Block</option>
								<option value="zone">Zone</option>
								<option value="custom">Custom Groups</option>
								<option value="none">All (Pooled)</option>
							</select>
						</div>
						<div class="flex items-center gap-1">
							{#if fpt.isTopsDrivenMode && hasTopsTags}
								<span
									class="rounded-xs border border-indigo-200 bg-indigo-50 px-1 py-0.5 text-[8.5px] font-semibold text-indigo-700"
									title="Compartments stay live-synced with Formation Tops Fault Block & Pressure System tags"
								>
									Live · Tops
								</span>
							{/if}
							{#if fpt.groupMode === 'custom'}
								<button
									type="button"
									onclick={() => (showGroupEditor = !showGroupEditor)}
									class="rounded-xs border px-1.5 py-0.5 text-[9px] font-semibold transition-colors {showGroupEditor ||
									activeGroupCount > 0
										? 'border-sky-300 bg-sky-50 text-sky-800 hover:bg-sky-100'
										: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-50'}"
									title="Configure custom pressure system groups"
								>
									{activeGroupCount > 0
										? `Groups (${activeGroupCount})`
										: 'Edit groups'}
									{showGroupEditor ? '▴' : '▾'}
								</button>
							{/if}
						</div>
					</div>
					{#if fpt.groupZones && availableGroups.length > 0}
						<div class="flex flex-wrap gap-1">
							<button
								type="button"
								onclick={() => (fpt.activeZone = 'ALL')}
								class="rounded-xs px-1.5 py-0.5 text-[9.5px] font-semibold transition-colors {fpt.activeZone ===
								'ALL'
									? 'bg-[var(--accent-primary)] text-white'
									: 'bg-slate-100 text-[var(--text-secondary)] hover:bg-slate-200'}"
							>
								All ({res?.points?.length ?? 0})
							</button>
							{#each availableGroups as g (g)}
								{@const zMeta = res?.by_zone?.[g]}
								{@const members = fpt.memberZonesOf(g)}
								{@const isMulti = members.length > 1}
								{@const hasOffset = (zMeta?.zone_offsets?.length ?? 0) > 0}
								{@const metaHint = [
									zMeta?.fault_block ? `Block: ${zMeta.fault_block}` : '',
									zMeta?.pressure_system ? `System: ${zMeta.pressure_system}` : '',
									members.length > 0 ? `Zones: ${members.join(', ')}` : ''
								]
									.filter(Boolean)
									.join(' · ')}
								<button
									type="button"
									onclick={() => (fpt.activeZone = g)}
									title={metaHint || g}
									class="flex items-center gap-1 rounded-xs px-1.5 py-0.5 text-[9.5px] font-medium transition-colors {fpt.activeZone ===
									g
										? 'bg-[var(--accent-primary)] font-semibold text-white'
										: 'bg-slate-100 text-[var(--text-secondary)] hover:bg-slate-200'}"
								>
									<span>{g}</span>
									{#if isMulti}
										<span
											class="rounded-xs px-0.5 text-[8.5px] {fpt.activeZone ===
											g
												? 'bg-white/20 text-white'
												: 'bg-sky-100 text-sky-800'}"
										>
											{members.length}z
										</span>
									{/if}
									{#if hasOffset}
										<span
											class={fpt.activeZone === g
												? 'text-amber-200'
												: 'text-amber-600'}
											title="Pressure offset detected across grouped zones"
											>⚠</span
										>
									{/if}
									<span class="opacity-75">({groupCounts[g] ?? 0})</span>
								</button>
							{/each}
						</div>
					{/if}

					{#if fpt.groupZones && availableGroups.length > 1}
						<label
							class="mt-0.5 flex cursor-pointer items-center justify-between gap-1 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-1 text-[9.5px] text-[var(--text-secondary)] hover:bg-slate-50"
							title="Pool valid Water points across all pressure systems into one regional aquifer line while keeping Gas and Oil fitted independently per system"
						>
							<span class="flex items-center gap-1.5">
								<input
									type="checkbox"
									bind:checked={fpt.sharedRegionalWater}
									class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
								/>
								<span class="font-medium text-[var(--text-primary)]"
									>Shared regional water line</span
								>
							</span>
							{#if fpt.sharedRegionalWater && res?.regional_water}
								<span class="mono-num text-[9px] font-semibold text-blue-700">
									ρ {fmtNum(res.regional_water.density_gcc, 3)} · n={res
										.regional_water.n_points}
								</span>
							{/if}
						</label>
					{/if}

					<!-- Inline Custom Group Manager (explicit override scratchpad) -->
					{#if showGroupEditor && fpt.groupMode === 'custom'}
						<datalist id="fpt-known-blocks">
							{#each knownBlocks as b (b)}
								<option value={b}></option>
							{/each}
						</datalist>
						<datalist id="fpt-known-systems">
							{#each knownPressureSystems as s (s)}
								<option value={s}></option>
							{/each}
						</datalist>
						<div
							class="mt-1 space-y-1.5 rounded-xs border border-sky-200 bg-white p-1.5 text-[10px]"
						>
							<div class="flex items-center justify-between gap-1">
								<span class="font-semibold text-[var(--text-primary)]"
									>Custom Compartment Overrides</span
								>
								<div class="flex items-center gap-1">
									{#if projectData.topsCompartmentGroups.length > 0}
										<button
											type="button"
											onclick={() => fpt.importZoneGroupsFromTops()}
											class="rounded-xs border border-indigo-300 bg-indigo-50 px-1.5 py-0.5 text-[9px] font-semibold text-indigo-800 hover:bg-indigo-100"
											title="Seed custom groups from current Formation Tops Fault Block & Pressure System tags"
										>
											Seed from Tops ({projectData.topsCompartmentGroups.length})
										</button>
									{/if}
									{#if activeGroupCount > 0}
										<button
											type="button"
											disabled={fpt.isSaving}
											onclick={() => fpt.syncZoneGroupsToTops(true)}
											class="rounded-xs border border-teal-300 bg-teal-50 px-1.5 py-0.5 text-[9px] font-semibold text-teal-800 hover:bg-teal-100 disabled:opacity-50"
											title="Write these custom Block & Pressure System assignments back to Formation Tops and switch to live Tops mode"
										>
											↑ Promote to Tops
										</button>
									{/if}
									<button
										type="button"
										onclick={() => fpt.createZoneGroup()}
										class="rounded-xs border border-[var(--accent-primary)] bg-blue-50 px-1.5 py-0.5 text-[9px] font-semibold text-[var(--accent-primary)] hover:bg-blue-100"
									>
										+ New
									</button>
									{#if fpt.zoneGroups.length > 0}
										<button
											type="button"
											onclick={() => fpt.resetZoneGroups()}
											class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[9px] text-[var(--text-muted)] hover:bg-slate-50 hover:text-[var(--text-primary)]"
											title="Remove all custom zone groups"
										>
											Reset
										</button>
									{/if}
								</div>
							</div>
							<p class="text-[9px] leading-snug text-[var(--text-muted)]">
								Override Tops grouping temporarily to test communication hypotheses.
								Optional Block tags keep same-named zones separate across fault
								blocks. Ungrouped zones fall back to Tops / raw zone.
							</p>
							{#if fpt.zoneGroups.length === 0}
								<div
									class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5 text-center text-[9.5px] text-[var(--text-muted)]"
								>
									No custom groups yet. Click <strong>+ New</strong> or
									<strong>Seed from Tops</strong> to start.
								</div>
							{:else}
								<div class="space-y-1.5">
									{#each fpt.zoneGroups as grp (grp.id)}
										<div
											class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
										>
											<div class="mb-1 flex items-center gap-1">
												<input
													type="text"
													value={grp.name}
													onchange={(e) =>
														fpt.renameZoneGroup(
															grp.id,
															(e.currentTarget as HTMLInputElement)
																.value
														)}
													placeholder="Group name"
													class="h-5 flex-1 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[10px] font-semibold text-[var(--text-primary)]"
												/>
												<span
													class="mono-num text-[9px] text-[var(--text-muted)]"
												>
													{grp.zones.length}z
												</span>
												<button
													type="button"
													onclick={() => fpt.deleteZoneGroup(grp.id)}
													class="h-5 w-5 rounded-xs text-[11px] text-[var(--text-muted)] hover:bg-red-50 hover:text-red-600"
													title="Delete group (ungroup its zones)"
												>
													×
												</button>
											</div>
											<div class="mb-1 grid grid-cols-2 gap-1">
												<input
													type="text"
													list="fpt-known-blocks"
													value={grp.fault_block ?? ''}
													onchange={(e) =>
														fpt.setZoneGroupMeta(grp.id, {
															fault_block: (
																e.currentTarget as HTMLInputElement
															).value
														})}
													placeholder="Fault Block (opt.)"
													class="h-4.5 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[9px] text-[var(--text-primary)]"
													title="Scope this group to points in a specific Fault Block"
												/>
												<input
													type="text"
													list="fpt-known-systems"
													value={grp.pressure_system ?? ''}
													onchange={(e) =>
														fpt.setZoneGroupMeta(grp.id, {
															pressure_system: (
																e.currentTarget as HTMLInputElement
															).value
														})}
													placeholder="Pressure System (opt.)"
													class="h-4.5 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[9px] text-[var(--text-primary)]"
													title="Pressure system tag written back when promoting to Tops"
												/>
											</div>
											<div class="flex flex-wrap gap-1">
												{#each availableZones as z (z)}
													{@const owner = fpt.groupForZone(
														z,
														grp.fault_block ?? null,
														grp.well_name ?? null
													)}
													{@const inThis = owner?.id === grp.id}
													{@const inOther = owner && owner.id !== grp.id}
													<button
														type="button"
														onclick={() =>
															fpt.toggleZoneInGroup(grp.id, z)}
														title={inThis
															? `Remove ${z} from ${grp.name}`
															: inOther
																? `Move ${z} from ${owner.name} to ${grp.name}`
																: `Add ${z} to ${grp.name}`}
														class="rounded-xs border px-1.5 py-0.5 text-[9px] transition-colors {inThis
															? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] font-semibold text-white'
															: inOther
																? 'border-amber-200 bg-amber-50 text-amber-800 hover:border-amber-300'
																: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-50'}"
													>
														{inThis ? '✓ ' : '+ '}{z}{#if inOther}
															<span class="opacity-70">
																({owner.name})</span
															>{/if}
													</button>
												{/each}
											</div>
										</div>
									{/each}
								</div>
							{/if}
							{#if ungroupedZones.length > 0 && fpt.zoneGroups.length > 0}
								<div class="text-[9px] text-[var(--text-muted)]">
									Unassigned to custom group: {ungroupedZones.join(', ')}
								</div>
							{/if}
						</div>
					{/if}
				</div>
			{/if}

			<p class="mt-1 text-[9.5px] leading-snug text-[var(--text-muted)]">
				TVDSS is resolved per well from a TVDSS/TVD curve or directional survey (same
				reference as SHF). Compartments follow Formation Tops Block / Pressure System tags
				live, falling back to raw zone when untagged.
			</p>
		</div>

		<ParameterSection
			title="Units & Regression"
			badge="{fpt.gradientUnit} · {fpt.method.toUpperCase()}"
			defaultOpen={false}
		>
			<div class="grid grid-cols-2 gap-1.5 text-[10.5px]">
				<label class="flex flex-col gap-0.5">
					<span class="text-[var(--text-muted)]">Pressure unit</span>
					<select
						bind:value={fpt.pressureUnit}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[11px]"
					>
						<option value="psi">psi</option>
						<option value="bar">bar</option>
						<option value="kPa">kPa</option>
					</select>
				</label>
				<label class="flex flex-col gap-0.5">
					<span class="text-[var(--text-muted)]">Depth unit (TVDSS)</span>
					<select
						value={fpt.depthUnit}
						onchange={(e) => {
							const next = e.currentTarget.value === 'ft' ? 'ft' : 'm';
							fpt.depthUnit = next;
							depthDisplay.setUnit(next);
						}}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[11px]"
					>
						<option value="m">m</option>
						<option value="ft">ft</option>
					</select>
				</label>
				<label class="flex flex-col gap-0.5">
					<span class="text-[var(--text-muted)]">Regression</span>
					<select
						bind:value={fpt.method}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[11px]"
					>
						<option value="ols">OLS</option>
						<option value="huber">Huber (robust)</option>
						<option value="ransac">RANSAC (robust)</option>
					</select>
				</label>
				<label class="flex flex-col gap-0.5">
					<span class="text-[var(--text-muted)]">Monte Carlo runs</span>
					<input
						type="number"
						min="0"
						max="20000"
						step="500"
						bind:value={fpt.nSimulations}
						class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
					/>
				</label>
				<label
					class="flex flex-col gap-0.5"
					title="Pressure gauge repeatability / precision floor (psi) folded into covariance so 2-point and fixed-slope fits yield realistic P10–P90 bands"
				>
					<span class="text-[var(--text-muted)]">Gauge σ (psi)</span>
					<input
						type="number"
						min="0"
						max="50"
						step="0.5"
						value={fpt.gaugeUncertaintyPsi}
						oninput={(e) => {
							const n = numOrNull((e.currentTarget as HTMLInputElement).value);
							fpt.gaugeUncertaintyPsi = n !== null && n >= 0 ? n : 0;
						}}
						class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
					/>
				</label>
				<label
					class="flex flex-col gap-0.5"
					title="TVDSS / directional survey depth uncertainty floor (m)"
				>
					<span class="text-[var(--text-muted)]">TVDSS σ (m)</span>
					<input
						type="number"
						min="0"
						max="25"
						step="0.2"
						value={fpt.depthUncertaintyM}
						oninput={(e) => {
							const n = numOrNull((e.currentTarget as HTMLInputElement).value);
							fpt.depthUncertaintyM = n !== null && n >= 0 ? n : 0;
						}}
						class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
					/>
				</label>
			</div>
		</ParameterSection>

		<ParameterSection
			title="Point QC & Phase Assignment"
			badge={fpt.pendingCount ? `${fpt.pendingCount} unsaved` : 'Saved'}
			defaultOpen={false}
		>
			<!-- Reservoir Fluid System Selector -->
			<div
				class="mb-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px]"
			>
				<div class="flex items-center justify-between gap-1">
					<span class="font-semibold text-[var(--text-primary)]">
						Fluid System
						{#if fpt.activeZone !== 'ALL'}
							<span class="font-normal text-sky-700">({fpt.activeZone})</span>
						{/if}
					</span>
					<div class="flex items-center gap-1.5">
						{#if fpt.hasCustomFluidSystem()}
							<button
								type="button"
								onclick={() => fpt.resetFluidSystem()}
								class="text-[9px] font-medium text-blue-600 hover:underline"
								title="Inherit global fluid system"
							>
								Reset
							</button>
						{/if}
						<span class="mono-num text-[9px] text-[var(--text-muted)]">
							{activeAllowedFluids.map((f) => PHASE_LABEL[f]).join(' + ')}
						</span>
					</div>
				</div>
				<!-- Presets -->
				<div class="mt-1 grid grid-cols-3 gap-1">
					<button
						type="button"
						onclick={() => fpt.setFluidSystem('OIL_WATER')}
						class="h-5 rounded-xs border px-1 text-[9.5px] font-semibold transition-colors {activeFluidSystem ===
						'OIL_WATER'
							? 'border-emerald-400 bg-emerald-50 text-emerald-800'
							: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-50'}"
						title="Oil leg over aquifer (no free gas cap)"
					>
						Oil + Water
					</button>
					<button
						type="button"
						onclick={() => fpt.setFluidSystem('GAS_WATER')}
						class="h-5 rounded-xs border px-1 text-[9.5px] font-semibold transition-colors {activeFluidSystem ===
						'GAS_WATER'
							? 'border-rose-400 bg-rose-50 text-rose-800'
							: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-50'}"
						title="Gas reservoir over aquifer (no oil leg)"
					>
						Gas + Water
					</button>
					<button
						type="button"
						onclick={() => fpt.setFluidSystem('GAS_OIL_WATER')}
						class="h-5 rounded-xs border px-1 text-[9.5px] font-semibold transition-colors {activeFluidSystem ===
						'GAS_OIL_WATER'
							? 'border-sky-400 bg-sky-50 text-sky-800'
							: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-50'}"
						title="Full 3-phase system (gas cap + oil leg + aquifer)"
					>
						Gas + Oil + Wtr
					</button>
				</div>
				<!-- Active fluid checkboxes -->
				<div
					class="mt-1.5 flex items-center justify-between border-t border-[var(--border-hairline)] pt-1 text-[10px]"
				>
					<span class="text-[var(--text-muted)]">Active fluids:</span>
					<div class="flex items-center gap-2">
						{#each FPT_PHASES as ph (ph)}
							{@const active = fpt.isFluidAllowed(ph)}
							<label
								class="flex cursor-pointer items-center gap-1"
								title="Enable or disable {PHASE_LABEL[ph]} in {fpt.activeZone !== 'ALL' ? fpt.activeZone : 'the reservoir'}"
							>
								<input
									type="checkbox"
									checked={active}
									onchange={() => fpt.toggleAllowedFluid(ph)}
									class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
								/>
								<span
									class="flex items-center gap-0.5 font-medium {active
										? 'text-[var(--text-primary)]'
										: 'text-slate-400 line-through'}"
								>
									<span
										class="inline-block h-1.5 w-1.5 rounded-full"
										style="background-color: {FPT_FLUID_COLORS[ph]}"
									></span>
									{PHASE_LABEL[ph]}
								</span>
							</label>
						{/each}
					</div>
				</div>
			</div>

			<p class="text-[10px] leading-snug text-[var(--text-secondary)]">
				Lasso or click points on the plot to assign <strong>Gas / Oil / Water</strong> or
				flag
				<strong>Supercharged / Tight / Excluded</strong>. Edits re-fit live and are saved to
				each well's pressure tests with <em>Save Assignments</em>.
			</p>
			<div
				class="mt-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px]"
			>
				<div class="mb-1 font-semibold text-[var(--text-primary)]">
					Auto-classify (suggestions)
				</div>
				<label class="flex items-center justify-between gap-1">
					<span class="text-[var(--text-muted)]">Flag TIGHT if mobility &lt; (mD/cP)</span
					>
					<input
						type="number"
						step="0.1"
						min="0"
						value={fpt.autoMinMobility ?? ''}
						oninput={(e) =>
							(fpt.autoMinMobility = numOrNull(
								(e.currentTarget as HTMLInputElement).value
							))}
						class="mono-num h-5.5 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
					/>
				</label>
				<label class="mt-0.5 flex items-center gap-1.5">
					<input type="checkbox" bind:checked={fpt.autoSupercharge} class="h-3 w-3" />
					<span>Flag supercharged outliers (RANSAC, 2.5×MAD)</span>
				</label>
				<label class="mt-0.5 flex items-center gap-1.5">
					<input type="checkbox" bind:checked={fpt.autoAssignFluids} class="h-3 w-3" />
					<span
						>Suggest phase for unassigned points (constrained to {activeAllowedFluids
							.map((f) => PHASE_LABEL[f])
							.join(' / ')})</span
					>
				</label>
				<button
					type="button"
					disabled={fpt.isLoading || !res}
					onclick={() => fpt.analyze({ autoClassify: true })}
					class="mt-1 h-6 w-full rounded-xs border border-[var(--accent-primary)] bg-blue-50 text-[10.5px] font-semibold text-[var(--accent-primary)] hover:bg-blue-100 disabled:opacity-50"
				>
					Run Auto-Classify
				</button>
			</div>
			{#if fpt.pendingCount > 0}
				<div class="mt-1 flex items-center gap-1">
					<button
						type="button"
						disabled={fpt.isSaving}
						onclick={() => fpt.saveAssignments()}
						class="h-6 flex-1 rounded-xs bg-[var(--accent-primary)] text-[10.5px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
					>
						{fpt.isSaving ? 'Saving…' : `Save Assignments (${fpt.pendingCount})`}
					</button>
					<button
						type="button"
						disabled={fpt.isSaving}
						onclick={() => fpt.discardEdits()}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-2 text-[10.5px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
					>
						Discard
					</button>
				</div>
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Fluid Gradients"
			badge={fpt.activeZone !== 'ALL'
				? fpt.activeZone
				: res?.by_zone && Object.keys(res.by_zone).length > 1
					? `${Object.keys(res.by_zone).length} zones`
					: res
						? `${Object.keys(res.gradients).length} phase(s)`
						: '—'}
			defaultOpen={false}
		>
			{#if fpt.activeZone === 'ALL' && res?.by_zone && Object.keys(res.by_zone).length > 1}
				<!-- Multi-compartment summary list -->
				<div class="space-y-2">
					{#if fpt.sharedRegionalWater && res.regional_water}
						{@const rw = res.regional_water}
						<div
							class="rounded-xs border border-blue-200 bg-blue-50/70 p-1.5 text-[10px]"
							style="border-left: 3px solid {FPT_FLUID_COLORS.WATER}"
						>
							<div class="flex items-center justify-between">
								<span class="font-semibold text-blue-900"
									>Regional Aquifer (Shared Water)</span
								>
								<span class="mono-num text-[9px] text-blue-700">
									{rw.method} · n={rw.n_points}{rw.r_squared !== null
										? ` · R² ${fmtNum(rw.r_squared, 3)}`
										: ''}
								</span>
							</div>
							<div class="mono-num mt-0.5 flex items-center justify-between text-[10px] text-blue-950">
								<span
									>dP/dz <strong>{fmtNum(rw.gradient, 4)}</strong>
									<span class="text-blue-700">{rw.gradient_unit}</span></span
								>
								<span>ρ <strong>{fmtNum(rw.density_gcc, 3)}</strong> g/cc</span>
							</div>
							{#if rw.offsets?.length}
								<div class="mt-0.5 text-[9px] text-amber-800">
									{#each rw.offsets as off (off.zone_a + off.zone_b)}
										<div>
											⚠ {fmtNum(off.delta_p, 1)} {off.unit} water offset between
											{off.zone_a} &amp; {off.zone_b}
										</div>
									{/each}
								</div>
							{/if}
						</div>
					{/if}
					{#each Object.entries(res.by_zone) as [zName, zRes] (zName)}
						{@const members = zRes.member_zones ?? []}
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px]"
						>
							<div
								class="mb-1 flex items-center justify-between gap-1 border-b border-[var(--border-hairline)] pb-1"
							>
								<div class="min-w-0">
									<div class="truncate font-semibold text-[var(--text-primary)]">
										{zName}
									</div>
									{#if members.length > 1}
										<div class="truncate text-[9px] text-[var(--text-muted)]">
											Zones: {members.join(', ')}
										</div>
									{/if}
								</div>
								<div class="flex shrink-0 items-center gap-1.5">
									<span class="mono-num text-[9.5px] text-[var(--text-muted)]"
										>{zRes.n_points} pts</span
									>
									<button
										type="button"
										onclick={() => (fpt.activeZone = zName)}
										class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
									>
										Focus / Override →
									</button>
								</div>
							</div>
							{#if Object.keys(zRes.gradients).length === 0}
								<div class="text-[9.5px] text-[var(--text-muted)]">
									No fitted gradients in this compartment
								</div>
							{:else}
								<div class="space-y-1">
									{#each FPT_PHASES as ph (ph)}
										{@const g = zRes.gradients[ph]}
										{#if g}
											<div
												class="mono-num flex items-center justify-between border-l-2 pl-1.5 text-[10px]"
												style="border-color: {FPT_FLUID_COLORS[ph]}"
											>
												<span
													><strong style="color: {FPT_FLUID_COLORS[ph]}"
														>{PHASE_LABEL[ph]}</strong
													>
													dP/dz {fmtNum(g.gradient, 4)}
													<span class="text-[var(--text-muted)]"
														>{g.gradient_unit}</span
													></span
												>
												<span
													>ρ <strong>{fmtNum(g.density_gcc, 3)}</strong>
													g/cc {g.r_squared !== null
														? `· R² ${fmtNum(g.r_squared, 3)}`
														: ''}</span
												>
											</div>
										{/if}
									{/each}
								</div>
							{/if}
							{#if zRes.zone_offsets?.length}
								<div
									class="mt-1 rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[9px] text-amber-800"
								>
									{#each zRes.zone_offsets as off (off.phase + off.zone_a + off.zone_b)}
										<div>
											⚠ {PHASE_LABEL[off.phase]} offset: {fmtNum(
												off.delta_p,
												1
											)}
											{off.unit} between {off.zone_a} &amp; {off.zone_b}
										</div>
									{/each}
								</div>
							{/if}
						</div>
					{/each}
				</div>
			{:else}
				{#if fpt.activeZone !== 'ALL'}
					{@const activeMembers = fpt.memberZonesOf(fpt.activeZone)}
					<div
						class="mb-1.5 flex items-center justify-between gap-1 rounded-xs border border-sky-200 bg-sky-50 px-2 py-1 text-[10px] text-sky-900"
					>
						<span class="truncate">
							{activeMembers.length > 1 ? 'System' : 'Zone'}:
							<strong>{fpt.activeZone}</strong>
							{#if activeMembers.length > 1}
								<span class="text-[9px] text-sky-700"
									>({activeMembers.join(', ')})</span
								>
							{/if}
						</span>
						<button
							type="button"
							onclick={() => (fpt.activeZone = 'ALL')}
							class="shrink-0 text-[9.5px] font-medium text-sky-700 hover:underline"
						>
							← View All
						</button>
					</div>
				{/if}
				{@const activeGrads =
					fpt.activeZone !== 'ALL'
						? (res?.by_zone?.[fpt.activeZone]?.gradients ?? res?.gradients)
						: res?.gradients}
				<div class="space-y-1.5">
					{#each FPT_PHASES as ph (ph)}
						{@const allowed = fpt.isFluidAllowed(ph)}
						{@const g = activeGrads?.[ph]}
						{@const ov = currentOverrides[ph]}
						{@const hint = densityHint(ph, g?.density_gcc)}
						<div
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px] {allowed
								? ''
								: 'opacity-50'}"
							style="border-left: 3px solid {allowed
								? FPT_FLUID_COLORS[ph]
								: '#CBD5E1'}"
						>
							<div class="flex items-center justify-between">
								<label class="flex cursor-pointer items-center gap-1.5">
									<input
										type="checkbox"
										checked={allowed}
										onchange={() => fpt.toggleAllowedFluid(ph)}
										class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
										title="Toggle {PHASE_LABEL[ph]} presence in reservoir"
									/>
									<span
										class="font-semibold {allowed
											? ''
											: 'text-slate-400 line-through'}"
										style="color: {allowed ? FPT_FLUID_COLORS[ph] : undefined}"
										>{PHASE_LABEL[ph]}</span
									>
								</label>
								{#if g}
									<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
										{g.method} · n={g.n_points}{g.r_squared !== null
											? ` · R² ${fmtNum(g.r_squared, 4)}`
											: ''}
									</span>
								{:else}
									<span class="text-[9.5px] text-[var(--text-muted)]">no fit</span
									>
								{/if}
							</div>
							{#if g}
								<div class="mono-num mt-0.5 grid grid-cols-2 gap-x-2 text-[10.5px]">
									<span
										>dP/dz <strong>{fmtNum(g.gradient, 4)}</strong>
										<span class="text-[var(--text-muted)]"
											>{g.gradient_unit}</span
										></span
									>
									<span class="text-right"
										>ρ <strong>{fmtNum(g.density_gcc, 3)}</strong> g/cc</span
									>
									<span class="text-[9.5px] text-[var(--text-muted)]"
										>± {fmtNum(g.std_err_gradient, 5)}</span
									>
									<span class="text-right text-[9.5px] text-[var(--text-muted)]"
										>P₀ {fmtNum(g.intercept, 1)}</span
									>
								</div>
								{#if hint}
									<div class="mt-0.5 text-[9.5px] text-amber-700">
										⚠ density {hint}
									</div>
								{/if}
							{/if}
							<label class="mt-1 flex items-center gap-1.5 text-[10px]">
								<input
									type="checkbox"
									checked={ov.enabled}
									onchange={(e) =>
										setOverride(ph, {
											enabled: (e.currentTarget as HTMLInputElement).checked
										})}
									class="h-3 w-3"
								/>
								<span
									>Manual gradient override {fpt.activeZone !== 'ALL'
										? `(${fpt.activeZone})`
										: ''}</span
								>
							</label>
							{#if ov.enabled}
								<div
									class="mt-1 space-y-1 border-t border-dashed border-[var(--border-hairline)] pt-1"
								>
									<div
										class="grid grid-cols-2 gap-1 rounded-xs bg-[var(--bg-subtle)] p-0.5 text-[9.5px]"
									>
										{#each [['fixed', 'Fixed slope'], ['anchor', 'Anchor line']] as [k, lbl] (k)}
											<button
												type="button"
												onclick={() =>
													setOverride(ph, {
														mode: k as 'fixed' | 'anchor'
													})}
												class="h-5 rounded-xs {ov.mode === k
													? 'bg-white font-semibold text-[var(--accent-primary)] shadow-2xs'
													: 'text-[var(--text-secondary)]'}"
												title={k === 'fixed'
													? 'Fix the slope; intercept fitted to the phase points (works with 1 point)'
													: 'Regional line through an anchor point (no points needed)'}
											>
												{lbl}
											</button>
										{/each}
									</div>
									<label
										class="flex items-center justify-between gap-1 text-[10px]"
									>
										<span class="text-[var(--text-muted)]">Density (g/cc)</span>
										<span class="flex items-center gap-1">
											<span
												class="mono-num text-[9px] text-[var(--text-muted)]"
												>= {eqGradient(ov.density)}</span
											>
											<input
												type="number"
												step="0.01"
												value={ov.density ?? ''}
												oninput={(e) =>
													setOverride(ph, {
														density: numOrNull(
															(e.currentTarget as HTMLInputElement)
																.value
														)
													})}
												class="mono-num h-5.5 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
											/>
										</span>
									</label>
									{#if ov.mode === 'anchor'}
										<div class="grid grid-cols-2 gap-1 text-[10px]">
											<label class="flex flex-col">
												<span class="text-[var(--text-muted)]"
													>Anchor TVDSS ({fpt.depthUnit})</span
												>
												<input
													type="number"
													step="0.1"
													value={ov.anchorTvdss ?? ''}
													oninput={(e) =>
														setOverride(ph, {
															anchorTvdss: numOrNull(
																(
																	e.currentTarget as HTMLInputElement
																).value
															)
														})}
													class="mono-num h-5.5 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
												/>
											</label>
											<label class="flex flex-col">
												<span class="text-[var(--text-muted)]"
													>Anchor P ({fpt.pressureUnit})</span
												>
												<input
													type="number"
													step="0.1"
													value={ov.anchorPressure ?? ''}
													oninput={(e) =>
														setOverride(ph, {
															anchorPressure: numOrNull(
																(
																	e.currentTarget as HTMLInputElement
																).value
															)
														})}
													class="mono-num h-5.5 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
												/>
											</label>
										</div>
									{/if}
								</div>
							{/if}
						</div>
					{/each}
					<button
						type="button"
						onclick={() => fpt.resetOverrides()}
						class="text-[10px] font-medium text-blue-600 hover:underline"
					>
						Reset overrides {fpt.activeZone !== 'ALL' ? `for ${fpt.activeZone}` : ''}
					</button>
				</div>
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Fluid Contacts (P10 / P50 / P90)"
			badge={fpt.activeZone !== 'ALL'
				? fpt.activeZone
				: res
					? Object.keys(res.contacts).join(' · ') || 'none'
					: '—'}
			defaultOpen={false}
		>
			{@const activeContacts =
				fpt.activeZone !== 'ALL'
					? (res?.by_zone?.[fpt.activeZone]?.contacts ?? res?.contacts)
					: null}
			{@const allZoneContacts =
				fpt.activeZone === 'ALL'
					? res?.by_zone && Object.keys(res.by_zone).length > 0
						? Object.entries(res.by_zone).flatMap(([zn, zr]) =>
								Object.values(zr.contacts || {}).map((c) => ({ zone: zn, contact: c }))
							)
						: Object.values(res?.contacts || {}).map((c) => ({ zone: 'ALL', contact: c }))
					: []}
			{@const showList =
				fpt.activeZone !== 'ALL'
					? Object.values(activeContacts || {}).map((c) => ({
							zone: fpt.activeZone,
							contact: c
						}))
					: allZoneContacts}

			{@const goc = activeContacts?.GOC}
			{@const fwl = activeContacts?.FWL ?? activeContacts?.OWC ?? activeContacts?.GWC}
			{#if goc && fwl && goc.tvdss_p50 > fwl.tvdss_p50}
				<div
					class="mb-1.5 rounded-xs border border-rose-300 bg-rose-50 p-1.5 text-[9.5px] text-rose-800"
				>
					<strong>⚠ Physical Inversion Detected:</strong> GOC ({fmtNum(goc.tvdss_p50, 1)}
					{res?.units?.depth}) is deeper than FWL ({fmtNum(fwl.tvdss_p50, 1)}
					{res?.units?.depth}). In an unsegmented reservoir, Gas cap must lie above the
					Oil leg. Select <em>Oil + Water</em> if there is no gas cap.
				</div>
			{/if}
			{#if showList.length > 0}
				<div class="space-y-1.5">
					{#each showList as item (item.zone + '::' + item.contact?.contact_type)}
						{@const c = item.contact}
						{#if c}
							{@const isFwlContact =
								c.contact_type === 'FWL' ||
								c.contact_type === 'OWC' ||
								c.contact_type === 'GWC'}
							{@const zRecon =
								item.zone !== 'ALL'
									? (res?.by_zone?.[item.zone]?.log_reconciliation ?? null)
									: (res?.log_reconciliation ?? null)}
							{@const pairTag =
								c.fluid_pair === 'OIL_WATER'
									? 'O/W'
									: c.fluid_pair === 'GAS_WATER'
										? 'G/W'
										: c.fluid_pair === 'GAS_OIL'
											? 'G/O'
											: ''}
							<div
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px]"
								style="border-left: 3px solid {FPT_FLUID_COLORS[c.lower_fluid]}"
							>
								<div class="flex items-center justify-between gap-1">
									<span class="flex flex-wrap items-center gap-1 font-semibold text-[var(--text-primary)]">
										{#if fpt.activeZone === 'ALL' && item.zone !== 'ALL'}<span
												class="font-bold text-slate-500"
												>[{item.zone}]</span
											>{/if}
										<span>{c.label}</span>
										{#if pairTag}
											<span class="mono-num rounded-xs bg-slate-100 px-1 text-[8.5px] font-medium text-slate-600">
												{pairTag}
											</span>
										{/if}
										{#if c.is_extrapolated}
											<span
												class="rounded-xs border border-amber-300 bg-amber-50 px-1 text-[8.5px] font-semibold text-amber-800"
												title="Intersection is projected outside the measured station bracket{c.extrapolation_distance ? ` (${fmtNum(c.extrapolation_distance, 1)} ${res?.units?.depth ?? 'm'})` : ''}"
											>
												Extrapolated
											</span>
										{:else if c.is_bracketed}
											<span
												class="rounded-xs border border-emerald-200 bg-emerald-50 px-1 text-[8.5px] font-semibold text-emerald-700"
												title="Intersection lies strictly between upper and lower measured FPT stations"
											>
												Bracketed
											</span>
										{/if}
									</span>
									<span class="mono-num shrink-0 text-[9.5px] text-[var(--text-muted)]">
										{PHASE_LABEL[c.upper_fluid]} ρ {fmtNum(
											c.upper_density_gcc,
											2
										)} / {PHASE_LABEL[c.lower_fluid]} ρ {fmtNum(
											c.lower_density_gcc,
											2
										)}
									</span>
								</div>
								<div class="mono-num mt-0.5 grid grid-cols-3 gap-1 text-center">
									<div class="rounded-xs bg-white px-1 py-0.5">
										<div class="text-[8.5px] text-[var(--text-muted)]">
											P10 (shallow)
										</div>
										<div>{fmtNum(c.tvdss_p10, 1)}</div>
									</div>
									<div
										class="rounded-xs border border-[var(--accent-primary)] bg-blue-50 px-1 py-0.5"
									>
										<div class="text-[8.5px] text-[var(--text-muted)]">P50</div>
										<div class="font-bold text-[var(--accent-primary)]">
											{fmtNum(c.tvdss_p50, 1)}
										</div>
									</div>
									<div class="rounded-xs bg-white px-1 py-0.5">
										<div class="text-[8.5px] text-[var(--text-muted)]">
											P90 (deep)
										</div>
										<div>{fmtNum(c.tvdss_p90, 1)}</div>
									</div>
								</div>
								<div
									class="mono-num mt-0.5 flex justify-between text-[9.5px] text-[var(--text-muted)]"
								>
									<span
										>{res?.units?.depth ?? 'm'} TVDSS · σ {fmtNum(
											c.std_tvdss,
											2
										)}</span
									>
									<span
										>@ {fmtNum(c.pressure_at_contact, 1)}
										{res?.units?.pressure ?? 'psi'}</span
									>
								</div>
								{#if isFwlContact && zRecon}
									{#if zRecon.status === 'WATER_ABOVE_FWL'}
										<div
											class="mt-1 rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-1 text-[9px] leading-snug text-amber-900"
										>
											<strong>⚠ Log WUT above FWL:</strong> WUT at {fmtNum(
												zRecon.wut_tvdss,
												1
											)}
											{zRecon.depth_unit}
											{#if zRecon.wut_zone}({zRecon.wut_zone}){/if} is
											<strong>{fmtNum(zRecon.water_above_fwl, 1)} {zRecon.depth_unit}</strong>
											above FWL{#if zRecon.implied_buoyancy_pressure !== null}
												(~{fmtNum(zRecon.implied_buoyancy_pressure, 1)}
												{zRecon.pressure_unit} buoyancy){/if}{#if zRecon.odt_tvdss !== null}
												· ODT {fmtNum(zRecon.odt_tvdss, 1)} {zRecon.depth_unit}{/if}. Poor sand entry
											pressure (OWC &gt; FWL) or separate compartment.
										</div>
									{:else if zRecon.status === 'HC_BELOW_FWL'}
										<div
											class="mt-1 rounded-xs border border-rose-300 bg-rose-50 px-1.5 py-1 text-[9px] leading-snug text-rose-900"
										>
											<strong>⚠ Log HC below FWL:</strong> Proved {#if zRecon.odt_tvdss !== null}ODT ({fmtNum(zRecon.odt_tvdss, 1)} {zRecon.depth_unit}){:else if zRecon.gdt_tvdss !== null}GDT ({fmtNum(zRecon.gdt_tvdss, 1)} {zRecon.depth_unit}){:else}pay{/if} extends
											<strong>{fmtNum(zRecon.hc_below_fwl, 1)} {zRecon.depth_unit}</strong>
											below FWL{#if zRecon.wut_tvdss !== null} · WUT {fmtNum(zRecon.wut_tvdss, 1)} {zRecon.depth_unit}{/if} — check supercharging, compartmentalization, or
											TVD datum.
										</div>
									{:else if zRecon.status === 'CONSISTENT' && (zRecon.odt_tvdss !== null || zRecon.wut_tvdss !== null)}
										<div
											class="mt-1 rounded-xs border border-emerald-200 bg-emerald-50/70 px-1.5 py-0.5 text-[9px] text-emerald-800"
										>
											✓ Consistent with logs{#if zRecon.odt_tvdss !== null}
												· ODT {fmtNum(zRecon.odt_tvdss, 1)}{/if}{#if zRecon.wut_tvdss !== null}
												· WUT {fmtNum(zRecon.wut_tvdss, 1)}{/if}
											{zRecon.depth_unit}
										</div>
									{/if}
								{/if}
								{#each c.warnings as w (w)}
									<div class="mt-0.5 text-[9.5px] text-amber-700">⚠ {w}</div>
								{/each}
								{#if isFwlContact}
									{@const shfMembers =
										item.zone !== 'ALL' ? fpt.memberZonesOf(item.zone) : []}
									{@const dispFwlVal = depthFromMeters(
										c.tvdss_p50_m,
										depthDisplay.unit
									)}
									<button
										type="button"
										onclick={() =>
											fpt.applyFwlToShf(
												'FWL',
												item.zone !== 'ALL' ? item.zone : undefined
											)}
										class="mt-1 h-5.5 w-full truncate rounded-xs border border-emerald-300 bg-emerald-50 px-1.5 text-[10px] font-semibold text-emerald-800 hover:bg-emerald-100"
										title="Set the multi-well SHF Free Water Level (Pc = 0) to this FPT FWL (P50){shfMembers.length > 1 ? ` for zones: ${shfMembers.join(', ')}` : ''}"
									>
										Apply as FWL to SHF ({shfMembers.length > 1
											? `${shfMembers.length} zones: ${shfMembers.join(', ')} · `
											: item.zone !== 'ALL'
												? `Zone: ${item.zone} · `
												: ''}{fmtNum(dispFwlVal, 1)} {depthDisplay.unit} TVDSS)
									</button>
								{/if}
							</div>
						{/if}
					{/each}
					<div
						class="rounded-xs border border-[var(--border-hairline)] p-1.5 text-[10px]"
					>
						<div class="flex items-center justify-between gap-1">
							<span class="text-[var(--text-muted)]"
								>Write water intersection as</span
							>
							<select
								bind:value={owcName}
								class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[10px]"
								title="FPT strictly determines FWL (Pc = 0). Only choose OWC/GWC if clean high-perm rock has negligible capillary entry height."
							>
								<option value="FWL">FWL (Recommended · Pc=0)</option>
								<option value="OWC">OWC (assume Pc_entry ≈ 0)</option>
								<option value="GWC">GWC (assume Pc_entry ≈ 0)</option>
							</select>
						</div>
						{#if owcName !== 'FWL'}
							<div class="mt-1 text-[9px] text-amber-700">
								⚠ Equating FPT FWL to {owcName} assumes negligible capillary entry
								height; in poor sand, log {owcName} can sit well above FWL.
							</div>
						{/if}
						{#if !confirmWrite}
							<button
								type="button"
								disabled={fpt.isSaving}
								onclick={() => (confirmWrite = true)}
								class="mt-1 h-5.5 w-full rounded-xs border border-[var(--border-hairline)] bg-white text-[10px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
							>
								Write Contacts to Wells ({fpt.scopeWells()?.length ??
									projectData.wells.length})…
							</button>
						{:else}
							<div class="mt-1 flex items-center gap-1">
								<span class="flex-1 text-[9.5px] text-amber-800"
									>Overwrites same-named contacts (TVDSS→MD per well).</span
								>
								<button
									type="button"
									onclick={() => (confirmWrite = false)}
									class="h-5 rounded-xs border border-[var(--border-hairline)] px-1.5 text-[10px]"
									>Cancel</button
								>
								<button
									type="button"
									onclick={() => writeContacts()}
									class="h-5 rounded-xs bg-[var(--accent-primary)] px-1.5 text-[10px] font-semibold text-white"
									>Confirm</button
								>
							</div>
						{/if}
					</div>
					{#if fpt.lastApplied}
						<div class="text-[9.5px] text-emerald-700">✓ {fpt.lastApplied}</div>
					{/if}
				</div>
			{:else}
				<p class="text-[10px] text-[var(--text-muted)]">
					Contacts need at least two phases with fitted (or overridden) gradients, e.g.
					Oil/Gas + Water (FWL, Pc = 0) or Gas + Oil (GOC). For a hydrocarbon-only well,
					enable a Water
					<em>Anchor line</em> override with a regional aquifer point.
				</p>
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Reference Gradients & Regimes"
			badge={res ? `ρ ${fmtNum(fpt.hydrostaticDensity, 2)} g/cc` : '—'}
		>
			<div class="space-y-2 text-[10.5px]">
				<!-- Hydrostatic Baseline Settings -->
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
				>
					<div class="flex items-center justify-between">
						<label
							class="flex cursor-pointer items-center gap-1.5 font-semibold text-[var(--text-primary)]"
						>
							<input
								type="checkbox"
								bind:checked={fpt.showHydrostaticLine}
								class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
							/>
							<span>Normal Hydrostatic Baseline</span>
						</label>
						<span class="mono-num text-[9px] text-[var(--text-muted)]"
							>= {eqGradient(fpt.hydrostaticDensity)}</span
						>
					</div>
					<p class="mt-0.5 text-[9.5px] text-[var(--text-muted)]">
						Extrapolated from surface (P = 0 @ TVDSS = 0) to benchmark normal, over-, or
						under-pressure regimes.
					</p>
					<label class="mt-1 flex items-center justify-between gap-1 text-[10px]">
						<span class="text-[var(--text-muted)]">Hydrostatic density (g/cc)</span>
						<div class="flex items-center gap-1">
							<input
								type="number"
								step="0.01"
								min="0.8"
								max="1.5"
								value={fpt.hydrostaticDensity}
								oninput={(e) => {
									const n = numOrNull(
										(e.currentTarget as HTMLInputElement).value
									);
									if (n !== null) fpt.hydrostaticDensity = n;
								}}
								class="mono-num h-5.5 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
							/>
							<div class="flex items-center gap-0.5">
								<button
									type="button"
									onclick={() => (fpt.hydrostaticDensity = 1.0)}
									class="rounded-xs border border-[var(--border-hairline)] bg-white px-1 py-0.5 text-[9px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
									title="Freshwater (1.00 g/cc, 0.433 psi/ft)"
								>
									Fresh
								</button>
								<button
									type="button"
									onclick={() => (fpt.hydrostaticDensity = 1.03)}
									class="rounded-xs border border-[var(--border-hairline)] bg-white px-1 py-0.5 text-[9px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
									title="Nominal Brine / Seawater (1.03 g/cc, 0.446 psi/ft)"
								>
									Brine
								</button>
							</div>
						</div>
					</label>
				</div>

				<!-- Excess Pressure Reference -->
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
				>
					<div class="flex items-center justify-between gap-1">
						<span class="font-semibold text-[var(--text-primary)]">
							Excess Pressure Reference
						</span>
						{#if fpt.groupZones && availableGroups.length > 1}
							<div
								class="flex h-4.5 items-center rounded-xs border border-[var(--border-hairline)] bg-white p-0.5 text-[9px]"
							>
								{#each [['shared', 'Shared'], ['per_group', 'Per-group']] as [k, lbl] (k)}
									<button
										type="button"
										onclick={() =>
											(fpt.excessRefMode = k as 'shared' | 'per_group')}
										class="h-3.5 rounded-xs px-1 font-medium {fpt.excessRefMode ===
										k
											? 'bg-[var(--accent-primary)] text-white'
											: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
										title={k === 'shared'
											? 'Single common baseline across all compartments so pressure breaks stand out'
											: 'Each compartment referenced to its own water gradient'}
									>
										{lbl}
									</button>
								{/each}
							</div>
						{/if}
					</div>
					<label class="mt-1 flex items-center justify-between gap-1 text-[10px]">
						<span class="text-[var(--text-muted)]"
							>Reference density (blank = water fit / 1.0)</span
						>
						<input
							type="number"
							step="0.01"
							value={fpt.refDensity ?? ''}
							oninput={(e) =>
								(fpt.refDensity = numOrNull(
									(e.currentTarget as HTMLInputElement).value
								))}
							class="mono-num h-5.5 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[11px]"
						/>
					</label>
					{#if res}
						{@const dispRef =
							fpt.excessRefMode === 'shared' && res.shared_reference
								? res.shared_reference
								: res.reference}
						<p class="mono-num mt-1 text-[9.5px] text-[var(--text-muted)]">
							Datum {fmtNum(dispRef.datum_tvdss, 1)}
							{res.units.depth} @ {fmtNum(dispRef.datum_pressure, 1)}
							{res.units.pressure} · {fmtNum(dispRef.gradient, 4)}
							{res.units.gradient}
							{#if fpt.excessRefMode === 'shared' && res.shared_reference?.source_group && availableGroups.length > 1}
								<span class="text-sky-700">
									· ref: {res.shared_reference.source_group}
								</span>
							{/if}
						</p>
					{/if}
				</div>
			</div>
		</ParameterSection>

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={fptProvenanceEnvelope}
				title="FPT Gradients & Contacts Provenance"
				scopeLevel="project"
				runHistory={projectData.getModuleRunHistory('fpt')}
				onRerun={() => void fpt.analyze()}
			/>
		</div>

		{#if res?.warnings?.length}
			<div
				class="m-2 space-y-0.5 rounded-sm border border-amber-200 bg-amber-50 p-1.5 text-[10px] text-amber-800"
			>
				{#each res.warnings as w, i (i)}
					<div>⚠ {w}</div>
				{/each}
			</div>
		{/if}
		{#if fpt.error}
			<div
				class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]"
			>
				{fpt.error}
			</div>
		{/if}
		{#if fpt.statusMsg}
			<div class="mx-2 mb-2 text-[10px] text-[var(--text-secondary)]">{fpt.statusMsg}</div>
		{/if}
	</div>

	<div
		class="flex h-9 shrink-0 items-center gap-1.5 border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<button
			type="button"
			disabled={fpt.isLoading || !workbench.projectId}
			onclick={() => fpt.analyze()}
			class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{fpt.isLoading ? 'Analysing…' : 'Analyze'}
		</button>
		<button
			type="button"
			disabled={!workbench.projectId}
			onclick={() => fpt.saveSettings()}
			title="Save units, zone groups, regression and overrides for {fpt.settingsLabel()}"
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
		>
			Save Settings
		</button>
	</div>
</div>
