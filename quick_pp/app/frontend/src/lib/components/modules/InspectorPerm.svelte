<script lang="ts">
	import { api, postJson } from '$lib/api/client';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { depthFromMeters, khFromMdMeters, khUnitLabel } from '$lib/utils/depthUnits';
	import { fmtNum } from '$lib/utils/formatters';
	import { thomasStieberAvailable } from '$lib/utils/lithology';
	import { calculateMethodComparison } from '$lib/utils/methodComparison';
	import { satBasisCurves } from '$lib/utils/satBasis';
	import {
		buildPermStatsTooltip,
		gradeCcc,
		gradePermFactor,
		gradePermLogBias,
		gradePermLogRmse,
		gradeR2Parity,
		metricCardToneClass
	} from '$lib/utils/coreParityMetrics';

	// Model parameters live in shared workbench state so they survive module switches and can be
	// restored per zone / depth interval from saved well config.
	const pp = workbench.permParams;
	let basisContract = $derived(satBasisCurves(projectData.poroSatBasis));

	let hasTsAvailable = $derived.by(() => {
		const ps = wellData.curves['PHIT_SAND'];
		return thomasStieberAvailable(workbench.lithoParams.model, Boolean(
			workbench.tsParams.enabled || (ps && ps.some((v) => Number.isFinite(v)))
		));
	});

	async function executePerm(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		const selectionMode = selectionIndices !== null;
		const wellGeneration = wellData.wellLoadGeneration;
		wellData.permeabilityComparison = null;
		wellData.permeabilityComparisonError = null;
		wellData.isCalculating = true;
		wellData.lastError = null;
		const deptArr = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const phitArr = wellData.curves['PHIT'] ?? [];
		const phieArr = wellData.curves['PHIE'] ?? [];
		const vclayArr = wellData.curves['VCLAY'] ?? wellData.curves['VSHALE'] ?? [];
		const vsiltArr = wellData.curves['VSILT'] ?? [];
		const phitSandArr = wellData.curves['PHIT_SAND'] ?? [];
		const vshLamArr = wellData.curves['VSH_LAM'] ?? [];
		const vshDisArr = wellData.curves['VSH_DIS'] ?? [];
		const vshStrArr = wellData.curves['VSH_STR'] ?? [];
		const useTs = hasTsAvailable && workbench.tsParams.useInPerm;
		const cleanArr = (arr: number[]) =>
			arr.length > 0 ? arr.map((v) => (Number.isFinite(v) ? v : null)) : undefined;
		try {
			const { data, error } = await api.POST(
				'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/permeability',
				{
					params: {
						path: { project_id: workbench.projectId, well_name: workbench.wellId }
					},
					body: {
						method: pp.method,
						lithology_model: workbench.lithoParams.model,
						m: pp.m,
						A: pp.A,
						B: pp.B,
						C: pp.C,
						s: pp.s,
						swirr: pp.swirr,
						use_thomas_stieber: useTs,
						depths: cleanArr(deptArr) as number[] | undefined,
						phit: cleanArr(phitArr),
						phie: cleanArr(phieArr),
						sat_basis: projectData.poroSatBasis,
						vclay: cleanArr(vclayArr),
						vshale: cleanArr(wellData.curves['VSHALE'] ?? []),
						vsilt: cleanArr(vsiltArr),
						phit_sand: useTs ? cleanArr(phitSandArr) : undefined,
						vsh_lam: useTs ? cleanArr(vshLamArr) : undefined,
						vsh_dis: useTs ? cleanArr(vshDisArr) : undefined,
						vsh_str: useTs ? cleanArr(vshStrArr) : undefined,
						min_depth: workbench.depthFilter?.min ?? null,
						max_depth: workbench.depthFilter?.max ?? null,
						zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
						save: persist && !selectionMode
					} as any
				}
			);
			if (error || !data) {
				throw new Error(String((error as any)?.detail ?? 'Permeability calculation failed'));
			}
			wellData.mergeComputedCurves(data.data, data.stats, selectionIndices);
			wellData.markModuleComputed('perm', data.data);
			wellData.permCoreMetrics = data.core_metrics;
			if (!selectionMode) {
				try {
					const comparison = await calculateMethodComparison('permeability');
					if (wellGeneration !== wellData.wellLoadGeneration) return;
					wellData.permeabilityComparison = comparison.data;
					wellData.permeabilityComparisonKey = comparison.key;
				} catch (e: unknown) {
					if (wellGeneration !== wellData.wellLoadGeneration) return;
					wellData.permeabilityComparisonError = `Permeability comparison failed: ${e instanceof Error ? e.message : String(e)}`;
					wellData.lastError = wellData.permeabilityComparisonError;
				}
			}
			if (persist) {
				if (selectionMode) {
					await wellData.saveModuleComputed('perm', 'Permeability Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Permeability Saved ✓';
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Permeability error';
		} finally {
			wellData.isCalculating = false;
		}
	}

	async function savePerm() {
		await wellData.saveModuleComputed('perm', 'Permeability Saved ✓');
	}

	// --- DST / well-test kh comparison (read-only unless a PERM_DST curve is saved) ---
	interface DstSubInterval {
		top: number;
		bottom: number;
		gross_thickness: number;
		gross_thickness_md?: number;
		net_thickness: number | null;
		kh_log: number | null;
		kh_log_gross: number | null;
		kh_log_net: number | null;
		kh_share: number | null;
	}

	interface DstKhRow {
		name: string;
		top: number;
		bottom: number;
		interval_count?: number;
		is_commingled?: boolean;
		envelope_thickness?: number;
		thickness_basis?: 'TVD' | 'MD';
		tvd_md_ratio?: number | null;
		intervals?: DstSubInterval[];
		kh_dst: number | null;
		kh_source: 'REPORTED' | 'K_X_H' | 'ESTIMATED' | null;
		kh_log: number | null;
		basis: 'NET' | 'GROSS';
		gross_thickness: number;
		gross_thickness_md?: number;
		net_thickness: number | null;
		ntg: number | null;
		ratio: number | null;
		log10_residual: number | null;
		multiplier: number | null;
		usable: boolean;
		warnings: string[];
	}

	let dstUseNet = $state(true);
	let dstUseTvd = $state(true);
	let dstPhieMin = $state(0.05);
	let dstVshMax = $state(0.5);
	let dstUseSw = $state(false);
	let dstSwMax = $state(0.5);
	let dstRows = $state<DstKhRow[]>([]);
	let dstBasis = $state<string>('');
	let dstThicknessBasis = $state<string>('');
	let dstLoading = $state(false);
	let dstError = $state<string | null>(null);
	let dstSelected = $state<Record<string, boolean>>({});
	let dstExpanded = $state<Record<string, boolean>>({});
	let dstMessage = $state<string | null>(null);

	let hasSwCurve = $derived.by(() => {
		const swCurves = [wellData.curves['SWT'], wellData.curves['SWE'], wellData.curves['SW']];
		return swCurves.some((arr) => Array.isArray(arr) && arr.some((v) => Number.isFinite(v)));
	});

	let hasDstData = $derived(
		wellData.perforations.some((p) =>
			[p.kh_reported, p.k_reported, p.q_oil, p.q_gas, p.q_water, p.pwf, p.p_avg].some(
				(v) => v !== null && v !== undefined
			)
		)
	);

	const KH_SOURCE_LABEL: Record<string, string> = {
		REPORTED: 'Reported',
		K_X_H: 'k × h',
		ESTIMATED: 'Estimated'
	};

	async function runDstComparison(save: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		dstLoading = true;
		dstError = null;
		dstMessage = null;
		try {
			const apply = save ? Object.keys(dstSelected).filter((n) => dstSelected[n]) : [];
			const res = await postJson<{
				basis: string;
				thickness_basis?: string;
				results: DstKhRow[];
				applied: string[];
				saved_rows: number;
			}>(
				`/quick_pp/workspace/projects/${encodeURIComponent(String(workbench.projectId))}/wells/${encodeURIComponent(workbench.wellId)}/dst_kh_comparison`,
				{
					use_net: dstUseNet,
					use_tvd: dstUseTvd,
					phie_min: dstPhieMin,
					vsh_max: dstVshMax,
					sw_max: dstUseNet && dstUseSw && hasSwCurve ? dstSwMax : null,
					sat_basis: projectData.poroSatBasis,
					perforations: wellData.perforations,
					apply_names: apply,
					save
				}
			);
			dstRows = res.results ?? [];
			dstBasis = res.basis ?? '';
			dstThicknessBasis = res.thickness_basis ?? '';
			if (save) {
				dstMessage = res.applied.length
					? `PERM_DST saved (${res.applied.join(', ')}); PERM unchanged`
					: 'No usable test selected; nothing saved';
			}
		} catch (e: unknown) {
			dstError = e instanceof Error ? e.message : String(e);
		} finally {
			dstLoading = false;
		}
	}

	function fmtKh(v: number | null | undefined): string {
		return v === null || v === undefined || !Number.isFinite(v)
			? '–'
			: fmtNum(khFromMdMeters(v, depthDisplay.unit), 1);
	}

	function fmtDepth(v: number | null | undefined): string {
		return v === null || v === undefined || !Number.isFinite(v)
			? '–'
			: fmtNum(depthFromMeters(v, depthDisplay.unit), 1);
	}

	function dstRowKey(row: DstKhRow): string {
		return `${row.name}::${row.top}`;
	}

	function toggleDstExpand(row: DstKhRow) {
		const k = dstRowKey(row);
		dstExpanded[k] = !dstExpanded[k];
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['perm']} />
		<ParameterSection title="Permeability Model" badge={pp.method.toUpperCase()}>
			<div class="grid grid-cols-[1fr_118px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Empirical Equation</span>
				<select
					bind:value={pp.method}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="choo">Choo (Sand-Silt-Clay)</option>
					<option value="kozeny_carman">Kozeny-Carman</option>
					<option value="timur">Timur (Swirr)</option>
					<option value="tixier">Tixier</option>
					<option value="coates">Coates-Dumanoir</option>
				</select>
			</div>
			<div class="mt-1 flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1 text-[9.5px]">
				<span class="text-[var(--text-muted)]">Porosity Input (Project SSOT)</span>
				<span class="mono-num font-semibold text-[var(--accent-primary)]">
					{pp.method === 'choo' ? 'PHIT (Choo clay-explicit)' : `${basisContract.phi} (${basisContract.basis})`}
				</span>
			</div>

			{#if hasTsAvailable}
				<div class="my-1.5 rounded-xs border border-teal-200 bg-teal-50/70 px-2 py-1.5 text-[10.5px]">
					<label class="flex items-center justify-between gap-2 font-medium text-teal-950 cursor-pointer">
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={workbench.tsParams.useInPerm}
								onchange={() => executePerm(false)}
								class="h-3.5 w-3.5 rounded-xs border-teal-400 text-teal-700"
							/>
							<span>Use Thomas-Stieber Thin-Bed Inputs</span>
						</span>
						<span class="rounded-2xs bg-teal-100 px-1 py-0.5 font-mono text-[9px] font-bold text-teal-800">
							{workbench.tsParams.useInPerm ? 'TS Active' : 'Bulk'}
						</span>
					</label>
					<div class="mt-0.5 text-[9.5px] leading-snug text-teal-800">
						{#if workbench.tsParams.useInPerm}
							Evaluates sand lamina <span class="mono-num">k_sand(PHIT_SAND, VSH_DIS)</span> and weights horizontal permeability by <span class="mono-num">(1 − VSH_LAM)</span> while keeping bulk <span class="mono-num">PHIT</span> &amp; <span class="mono-num">VCLAY</span> intact.
						{:else}
							Using standard bulk <span class="mono-num">PHIT</span> and total <span class="mono-num">VCLAY</span>.
						{/if}
					</div>
				</div>
			{/if}

			{#if pp.method === 'choo'}
				<NumericScrubber
					label="Cementation m"
					bind:value={pp.m}
					min={1.0}
					max={4.0}
					step={0.05}
					onrun={() => executePerm(false)}
				/>
				<NumericScrubber
					label="Constant A"
					bind:value={pp.A}
					min={100}
					max={1e8}
					step={10000}
					decimals={0}
					onrun={() => executePerm(false)}
				/>
				<NumericScrubber
					label="Clay Exponent B"
					bind:value={pp.B}
					min={0.5}
					max={8.0}
					step={0.1}
					onrun={() => executePerm(false)}
				/>
				<NumericScrubber
					label="Silt Exponent C"
					bind:value={pp.C}
					min={0.5}
					max={8.0}
					step={0.1}
					onrun={() => executePerm(false)}
				/>
			{:else if pp.method === 'kozeny_carman'}
				<NumericScrubber
					label="Surface Area Factor s"
					bind:value={pp.s}
					min={0.0001}
					max={1.0}
					step={0.001}
					decimals={4}
					onrun={() => executePerm(false)}
				/>
			{:else}
				<NumericScrubber
					label="Irreducible Sw (Swirr)"
					bind:value={pp.swirr}
					unit="v/v"
					min={0.02}
					max={0.8}
					step={0.01}
					onrun={() => executePerm(false)}
				/>
			{/if}
		</ParameterSection>

		{#if wellData.coreComparison.perm.count > 0 || wellData.permCoreMetrics}
			{@const kStat = wellData.coreComparison.perm}
			{@const kCount = kStat.count || wellData.permCoreMetrics?.count || 0}
			{@const kExcl = kStat.excludedCount + kStat.belowFloorCount}
			{@const kRmse = kStat.log10_rmse ?? wellData.permCoreMetrics?.rmse ?? null}
			{@const kBias = kStat.log10_bias ?? (wellData.permCoreMetrics as any)?.log10_bias ?? null}
			{@const kCcc = kStat.ccc ?? (wellData.permCoreMetrics as any)?.ccc ?? null}
			{@const kR2 = kStat.r2 ?? wellData.permCoreMetrics?.r2 ?? null}
			<ParameterSection
				title="Core Permeability Calibration (PERM × CPERM)"
				badge={`n=${kCount}${kExcl > 0 ? ` · ${kExcl} excl` : ''}`}
			>
				<div class="grid grid-cols-4 gap-1 text-center" title={buildPermStatsTooltip(kStat)}>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">log₁₀ RMSE</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradePermLogRmse(kRmse))}">
							{fmtNum(kRmse, 3)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">log₁₀ Bias</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradePermLogBias(kBias))}">
							{kBias !== null && kBias >= 0 ? '+' : ''}{fmtNum(kBias, 2)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">Factor Err</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradePermFactor(kStat.factor_error))}">
							{fmtNum(kStat.factor_error, 2)}×
						</div>
					</div>
					<div
						class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1"
						title={kCcc !== null
							? `Lin's CCC=${fmtNum(kCcc, 3)} | Pearson r=${fmtNum(kStat.pearson_r, 3)} | 1:1 R²=${fmtNum(kR2, 3)}`
							: `1:1 R²=${fmtNum(kR2, 3)}`}
					>
						<div class="text-[9.5px] text-[var(--text-muted)]">{kCcc !== null ? 'CCC' : 'R²₁:₁'}</div>
						<div
							class="mono-num text-[11px] font-bold {metricCardToneClass(
								kCcc !== null ? gradeCcc(kCcc) : gradeR2Parity(kR2)
							)}"
						>
							{fmtNum(kCcc ?? kR2, 3)}
						</div>
					</div>
				</div>
				<div class="mt-1.5 grid grid-cols-2 gap-1">
					<button
						type="button"
						onclick={() => {
							workbench.crossplotTemplateOverride = 'core-qc';
							workbench.coreQcView = 'perm';
						}}
						class="h-6 rounded-xs border border-blue-200 bg-blue-50/80 px-1.5 text-[10px] font-semibold text-blue-700 hover:bg-blue-100"
					>
						PERM × CPERM + Depth →
					</button>
					<button
						type="button"
						onclick={() => {
							workbench.crossplotTemplateOverride = 'core-qc';
							workbench.coreQcView = 'dual';
						}}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 text-[10px] font-semibold text-[var(--text-primary)] hover:bg-slate-100"
					>
						Dual Φ &amp; K Parity →
					</button>
				</div>
			</ParameterSection>
		{/if}
		<!--
			<ParameterSection
				title="Core Permeability Calibration (log10 mD)"
				badge={`n=${wellData.permCoreMetrics.count}`}
			>
				<div class="grid grid-cols-3 gap-1.5 text-center">
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
						<div class="text-[10px] text-[var(--text-muted)]">log10 RMSE</div>
						<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
							{fmtNum(wellData.permCoreMetrics.rmse, 3)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
						<div class="text-[10px] text-[var(--text-muted)]">log10 MAE</div>
						<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
							{fmtNum(wellData.permCoreMetrics.mae, 3)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
						<div class="text-[10px] text-[var(--text-muted)]">R²</div>
						<div class="mono-num text-xs font-bold text-[var(--status-ok)]">
							{fmtNum(wellData.permCoreMetrics.r2, 3)}
						</div>
					</div>
				</div>
			</ParameterSection>
		{/if}

		-->

		<ParameterSection
			title="DST kh Comparison (Perfs × PERM)"
			badge={dstRows.length ? `n=${dstRows.length}` : hasDstData ? 'ready' : 'no data'}
			defaultOpen={false}
		>
			{#if !hasDstData && dstRows.length === 0}
				<p class="text-[10px] text-[var(--text-muted)]">
					Add DST / well-test data in Ancillary &gt; Perfs (kh, or k and h, or oil rate with Pwf, P avg, μ, B, rw, re).
				</p>
			{/if}
			<label class="flex items-center justify-between gap-2 py-0.5 text-xs font-medium text-[var(--text-primary)]">
				<span>Net samples only ({basisContract.phi} ≥ cutoff, VSH ≤ cutoff)</span>
				<input type="checkbox" bind:checked={dstUseNet} class="h-3.5 w-3.5" />
			</label>
			{#if dstUseNet}
				<NumericScrubber label="{basisContract.phi} min" bind:value={dstPhieMin} min={0} max={0.4} step={0.01} decimals={2} />
				<NumericScrubber label="VSH max" bind:value={dstVshMax} min={0.05} max={1} step={0.05} decimals={2} />
				<label
					class="flex items-center justify-between gap-2 py-0.5 text-[11px] font-medium {hasSwCurve ? 'text-[var(--text-primary)]' : 'text-[var(--text-muted)]'}"
					title={hasSwCurve
						? `Restrict net samples to ${basisContract.sw} ≤ cutoff (net pay)`
						: 'Run Saturation first to enable Sw cutoff'}
				>
					<span>Apply {basisContract.sw} max cutoff (net pay)</span>
					<input
						type="checkbox"
						bind:checked={dstUseSw}
						disabled={!hasSwCurve}
						class="h-3.5 w-3.5 disabled:cursor-not-allowed"
					/>
				</label>
				{#if dstUseSw && hasSwCurve}
					<NumericScrubber label="{basisContract.sw} max" bind:value={dstSwMax} min={0.05} max={1} step={0.05} decimals={2} />
				{/if}
			{/if}
			<label
				class="flex items-center justify-between gap-2 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]"
				title="Use true vertical thickness (TVD/TVDSS) from directional survey when available; falls back to MD for vertical wells or missing surveys"
			>
				<span>Integrate along TVD (when survey exists)</span>
				<input type="checkbox" bind:checked={dstUseTvd} class="h-3.5 w-3.5" />
			</label>
			<button
				type="button"
				disabled={dstLoading || !hasDstData}
				onclick={() => runDstComparison(false)}
				class="mt-1 h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
			>
				{dstLoading ? 'Comparing...' : 'Compare kh'}
			</button>
			{#if dstError}
				<div class="mt-1 rounded-sm border border-red-200 bg-red-50 p-1.5 text-[10px] text-[var(--status-error)]">{dstError}</div>
			{/if}
			{#if dstRows.length > 0}
				<div class="mt-1.5 overflow-x-auto">
					<table class="w-full border-collapse text-[10px]">
						<thead>
							<tr class="text-left text-[var(--text-muted)]">
								<th class="px-1 py-0.5">Apply</th>
								<th class="px-1 py-0.5">Test</th>
								<th class="px-1 py-0.5 text-right">kh DST [{khUnitLabel(depthDisplay.unit)}]</th>
								<th class="px-1 py-0.5 text-right">kh log [{khUnitLabel(depthDisplay.unit)}]</th>
								<th class="px-1 py-0.5 text-right">Ratio</th>
								<th class="px-1 py-0.5 text-right">NTG</th>
							</tr>
						</thead>
						<tbody>
							{#each dstRows as row (dstRowKey(row))}
								{@const isCommingled = Boolean(row.is_commingled && (row.intervals?.length ?? 0) > 1)}
								{@const isExpanded = Boolean(dstExpanded[dstRowKey(row)])}
								<tr class="border-t border-[var(--border-hairline)] align-top">
									<td class="px-1 py-0.5">
										<input
											type="checkbox"
											disabled={!row.usable}
											bind:checked={dstSelected[row.name]}
											title={row.usable
												? isCommingled
													? `Apply multiplier to PERM_DST across all ${row.interval_count} perforated intervals only (unperforated gaps untouched)`
													: 'Apply multiplier to PERM_DST inside this interval'
												: 'Not usable for calibration'}
										/>
									</td>
									<td class="px-1 py-0.5">
										<div class="flex items-center gap-1 font-semibold">
											{#if isCommingled}
												<button
													type="button"
													onclick={() => toggleDstExpand(row)}
													class="inline-flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-2xs text-[9px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
													title={isExpanded ? 'Hide selective perforation breakdown' : 'Show selective perforation breakdown'}
													aria-label={isExpanded ? 'Collapse intervals' : 'Expand intervals'}
												>
													{isExpanded ? '▾' : '▸'}
												</button>
											{/if}
											<span>{row.name}</span>
											{#if isCommingled}
												<span
													class="rounded-2xs bg-blue-100 px-1 py-0 text-[8.5px] font-semibold text-blue-800"
													title={`Commingled DST across ${row.interval_count} selective perf intervals`}
												>
													{row.interval_count} perfs
												</span>
											{/if}
										</div>
										<div class="mono-num text-[var(--text-muted)]">
											{fmtDepth(row.top)}–{fmtDepth(row.bottom)} {depthDisplay.unit}
											{#if row.thickness_basis === 'TVD' && row.tvd_md_ratio !== null && row.tvd_md_ratio !== undefined && row.tvd_md_ratio < 0.995}
												<span
													class="text-blue-700/90"
													title={`True vertical perforated thickness (${fmtDepth(row.gross_thickness)} ${depthDisplay.unit} TVT vs ${fmtDepth(row.gross_thickness_md)} ${depthDisplay.unit} MD, cos θ = ${fmtNum(row.tvd_md_ratio, 2)})`}
												>
													· {fmtDepth(row.gross_thickness)} {depthDisplay.unit} TVT ({fmtDepth(row.gross_thickness_md)} MD)
												</span>
											{:else if isCommingled}
												<span class="text-blue-700/90">
													· {fmtDepth(row.gross_thickness)} {depthDisplay.unit} perf
												</span>
											{/if}
										</div>
									</td>
									<td class="mono-num px-1 py-0.5 text-right" title={row.kh_source ? KH_SOURCE_LABEL[row.kh_source] : ''}>
										{fmtKh(row.kh_dst)}
										{#if row.kh_source === 'ESTIMATED'}<span class="text-amber-700">*</span>{/if}
									</td>
									<td class="mono-num px-1 py-0.5 text-right" title={`${row.basis} basis`}>{fmtKh(row.kh_log)}</td>
									<td class="mono-num px-1 py-0.5 text-right font-semibold">
										{row.ratio === null ? '–' : `${fmtNum(row.ratio, 2)}×`}
									</td>
									<td class="mono-num px-1 py-0.5 text-right">
										{row.ntg === null ? '–' : fmtNum(row.ntg, 2)}
									</td>
								</tr>
								{#if isCommingled && isExpanded && row.intervals}
									<tr class="bg-[var(--bg-app)]">
										<td></td>
										<td colspan="5" class="px-1 py-1">
											<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1">
												<div class="mb-0.5 flex items-center justify-between text-[9px] font-semibold text-[var(--text-muted)]">
													<span>Selective perforation breakdown ({row.basis.toLowerCase()} kh, {khUnitLabel(depthDisplay.unit)})</span>
													<span>Share</span>
												</div>
												{#each row.intervals as iv (iv.top + '-' + iv.bottom)}
													<div class="mono-num flex items-center justify-between gap-2 border-t border-[var(--border-hairline)]/60 py-0.5 text-[9.5px]">
														<span class="text-[var(--text-secondary)]">
															{fmtDepth(iv.top)}–{fmtDepth(iv.bottom)} {depthDisplay.unit}
															<span class="text-[var(--text-muted)]">({fmtDepth(iv.gross_thickness)})</span>
														</span>
														<span class="flex items-center gap-2">
															<span class="text-[var(--text-primary)]">{fmtKh(iv.kh_log)}</span>
															<span class="w-8 text-right font-semibold text-blue-700">
																{iv.kh_share === null ? '–' : `${Math.round(iv.kh_share * 100)}%`}
															</span>
														</span>
													</div>
												{/each}
											</div>
										</td>
									</tr>
								{/if}
								{#if row.warnings.length}
									<tr>
										<td></td>
										<td colspan="5" class="px-1 pb-1 text-[9.5px] text-amber-800">{row.warnings.join('; ')}</td>
									</tr>
								{/if}
							{/each}
						</tbody>
					</table>
				</div>
				<p class="mt-1 text-[9.5px] text-[var(--text-muted)]">
					kh in {khUnitLabel(depthDisplay.unit)}, {dstBasis.toLowerCase()} basis{dstThicknessBasis ? `, ${dstThicknessBasis} thickness` : ''}. Rows sharing a Name are summed over the union of perforated intervals. Ratio = kh DST / kh log. * = screening estimate (skin and re assumed).
				</p>
				<button
					type="button"
					disabled={dstLoading || !Object.values(dstSelected).some(Boolean)}
					onclick={() => runDstComparison(true)}
					title="Writes PERM_DST (PERM × ratio inside selected perforated intervals only; unperforated gaps and PERM are untouched)."
					class="mt-1 h-7 w-full rounded-sm border border-blue-200 bg-blue-50/80 px-3 text-xs font-semibold text-blue-700 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-45"
				>
					Save PERM_DST for selected
				</button>
				{#if dstMessage}
					<div class="mt-1 text-[10px] text-[var(--status-ok)]">{dstMessage}</div>
				{/if}
			{/if}
		</ParameterSection>

		{#if wellData.lastError}
			<div class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]">
				{wellData.lastError}
			</div>
		{/if}
	</div>

	<div
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving}
			onclick={() => executePerm(false)}
			class="h-7 flex-1 mr-1.5 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{wellData.isCalculating ? 'Running...' : 'Run (⌘+Enter)'}
		</button>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving || !wellData.hasPendingComputed('perm')}
			onclick={savePerm}
			title={wellData.hasPendingComputed('perm')
				? wellData.getPendingSaveTooltip('perm', 'Save computed Permeability curve directly to the well')
				: 'Run the calculation first to enable saving'}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
		>
			{wellData.isSaving ? 'Saving...' : 'Save'}
		</button>
	</div>
</div>
