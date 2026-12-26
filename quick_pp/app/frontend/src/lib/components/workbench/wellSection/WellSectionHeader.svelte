<script lang="ts">
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { satBasisCurves } from '$lib/utils/satBasis';
	import {
		type FaultBlockSpan,
		type InterWellGapSpec,
		type WellDatumResolution,
		type WellDeviationBadge,
		type WellSectionPreset,
		type WellSectionQaqcLens,
		type WellSectionWellData
	} from '$lib/utils/multiWellSection';

	export interface WellColumnLayout {
		well: WellSectionWellData;
		x: number;
		width: number;
		subtracks: Array<{
			id: string;
			x: number;
			width: number;
			title: string;
			unit?: string;
			leftScale: string;
			rightScale: string;
			scaleRows?: Array<{
				label: string;
				left: string;
				right: string;
				color: string;
				dashed?: boolean;
			}>;
			accentClass: string;
			legendBars: Array<{ color: string; dashed?: boolean; title: string }>;
		}>;
	}

	interface Props {
		columns: WellColumnLayout[];
		faultBlockSpans: FaultBlockSpan[];
		interWellGaps?: InterWellGapSpec[];
		wellDeviationMap?: Map<string, WellDeviationBadge | null>;
		datumOffsets: Map<string, WellDatumResolution>;
		wellKpis: Map<
			string,
			{
				topDepth: number | null;
				hcpv: number;
				avgPhi: number | null;
				kh: number | null;
				badholePct: number | null;
				zoneCount: number;
				matchedZoneCount: number;
			}
		>;
		preset: WellSectionPreset;
		qaqcLens?: WellSectionQaqcLens;
		axisWidth: number;
		totalWidth: number;
		activeZoneLabel: string;
		onmovewell: (wellName: string, dir: -1 | 1) => void;
		onexpandwell: (wellName: string) => void;
		onremovewell: (wellName: string) => void;
		onselectwell: (wellName: string) => void;
	}

	let {
		columns,
		faultBlockSpans,
		interWellGaps = [],
		wellDeviationMap = new Map(),
		datumOffsets,
		wellKpis,
		preset,
		qaqcLens = 'norm',
		axisWidth,
		totalWidth,
		activeZoneLabel,
		onmovewell,
		onexpandwell,
		onremovewell,
		onselectwell
	}: Props = $props();

	let basisInfo = $derived(satBasisCurves(projectData.poroSatBasis));

	function spanGeometry(span: FaultBlockSpan): { left: number; width: number } {
		const first = columns[span.startIdx];
		const last = columns[span.endIdx];
		if (!first || !last) return { left: axisWidth, width: 0 };
		return {
			left: first.x,
			width: Math.max(24, last.x + last.width - first.x)
		};
	}
</script>

<div style="width: {totalWidth}px;" class="shrink-0 select-none bg-[var(--bg-surface)]">
	<!-- Optional Fault Block / Compartment Banner Strip -->
	{#if faultBlockSpans.length > 0}
		<div
			class="relative h-5 border-b border-[var(--border-hairline)] bg-indigo-50/40 text-[8.5px]"
		>
			<div
				style="width: {axisWidth}px;"
				class="absolute inset-y-0 left-0 flex items-center justify-center border-r border-[var(--border-hairline)] bg-[var(--bg-subtle)] font-bold tracking-wider text-[var(--text-muted)] uppercase"
			>
				Block
			</div>
			{#each faultBlockSpans as span, sIdx (`${span.label}-${sIdx}`)}
				{@const geom = spanGeometry(span)}
				<div
					style="left: {geom.left}px; width: {geom.width}px;"
					title="Fault Block / Compartment: {span.label} ({span.wellCount} well{span.wellCount === 1 ? '' : 's'})"
					class="absolute inset-y-0 flex items-center justify-center truncate border-x px-1 font-bold tracking-wide uppercase {span.isUnassigned
						? 'border-slate-200 bg-slate-100/80 text-slate-500'
						: 'border-indigo-200 bg-indigo-100/75 text-indigo-800'}"
				>
					<span class="truncate">{span.label}</span>
				</div>
			{/each}
		</div>
	{/if}

	<!-- Main Per-Well Track Header Strip -->
	<div class="relative h-[88px] border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]">
		<!-- Depth Axis Column Header -->
		<div
			style="width: {axisWidth}px;"
			class="absolute inset-y-0 left-0 flex flex-col items-center justify-between border-r border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1 py-1.5 text-center"
		>
			<span class="text-[8.5px] font-bold tracking-wider text-[var(--text-secondary)] uppercase">
				{#if workbench.sectionDatumMode === 'md'}
					MD
				{:else if workbench.sectionDatumMode === 'flattened-top'}
					Rel Top
				{:else if workbench.sectionDatumMode === 'flattened-fwl'}
					HAFWL
				{:else}
					TVDSS
				{/if}
			</span>
			<span class="mono-num rounded-2xs bg-slate-200/70 px-1 py-0.5 text-[8px] font-semibold text-slate-700">
				{depthDisplay.unit}
			</span>
			<span class="text-[7.5px] font-medium text-[var(--text-muted)]">
				{basisInfo.phi}/{basisInfo.sw}
			</span>
		</div>

		<!-- Per-Well Header Cards -->
		{#each columns as col, wIdx (col.well.well_name)}
			{@const w = col.well}
			{@const isActive = workbench.wellId === w.well_name}
			{@const kpi = wellKpis.get(w.well_name)}
			{@const datumRes = datumOffsets.get(w.well_name)}
			{@const devBadge = wellDeviationMap.get(w.well_name) ?? null}
			{@const rightGap = interWellGaps[wIdx]}
			{#if rightGap && rightGap.distanceLabel && columns[wIdx + 1]}
				{@const gapX = col.x + col.width}
				{@const gapW = Math.max(12, columns[wIdx + 1].x - gapX)}
				<div
					style="left: {gapX}px; width: {gapW}px;"
					title="Surface inter-well spacing ({w.well_name} ↔ {columns[wIdx + 1].well.well_name}): {rightGap.distanceLabel}"
					class="pointer-events-none absolute inset-y-0 flex flex-col items-center justify-center px-0.5 text-center"
				>
					<span class="mono-num truncate text-[6.5px] font-semibold text-slate-500">
						{rightGap.distanceLabel}
					</span>
					<div class="mt-0.5 flex w-full items-center">
						<span class="h-[1px] flex-1 bg-slate-300"></span>
					</div>
				</div>
			{/if}
			<div
				style="left: {col.x}px; width: {col.width}px;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x px-1 py-0.5 transition-colors {isActive
					? 'border-blue-400 bg-blue-50/45'
					: 'border-slate-200/80 bg-[var(--bg-surface)]'}"
			>
				<!-- Row 1: Reorder · Well Name · Focus Expand · Remove -->
				<div class="flex items-center justify-between gap-0.5">
					<div class="flex shrink-0 items-center">
						<button
							type="button"
							disabled={wIdx === 0}
							onclick={() => onmovewell(w.well_name, -1)}
							title="Move well left"
							class="rounded-2xs px-0.5 text-[8px] text-slate-400 hover:bg-slate-200/70 hover:text-slate-700 disabled:opacity-20"
						>
							◀
						</button>
						<button
							type="button"
							disabled={wIdx === columns.length - 1}
							onclick={() => onmovewell(w.well_name, 1)}
							title="Move well right"
							class="rounded-2xs px-0.5 text-[8px] text-slate-400 hover:bg-slate-200/70 hover:text-slate-700 disabled:opacity-20"
						>
							▶
						</button>
					</div>

					<button
						type="button"
						onclick={() => onselectwell(w.well_name)}
						title="Select {w.well_name} as active well"
						class="min-w-0 flex-1 truncate text-center font-sans text-[10px] font-bold hover:underline {isActive
							? 'text-[var(--accent-primary)]'
							: 'text-[var(--text-primary)]'}"
					>
						{w.well_name}
					</button>

					<div class="flex shrink-0 items-center gap-0.5">
						<button
							type="button"
							onclick={() => onexpandwell(w.well_name)}
							title="Expand full single-well logs for {w.well_name} inline (stays in Multi-Well workbench)"
							class="rounded-2xs border border-transparent px-1 text-[9px] font-semibold text-slate-500 hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700"
						>
							⤢
						</button>
						{#if columns.length > 1}
							<button
								type="button"
								onclick={() => onremovewell(w.well_name)}
								title="Remove {w.well_name} from section display"
								class="rounded-2xs px-0.5 text-[9px] text-slate-400 hover:bg-red-50 hover:text-red-600"
							>
								×
							</button>
						{/if}
					</div>
				</div>

				<!-- Row 2: Date / Missing-Datum / Basis Status Badge -->
				<div class="flex items-center justify-between gap-1 text-[7.5px]">
					{#if datumRes?.missingDatum}
						<span
							class="rounded-2xs truncate bg-amber-100 px-1 py-[1px] font-semibold text-amber-800"
							title="Well missing active datum reference ({datumRes.reason})"
						>
							⚠ {datumRes.reason}
						</span>
					{:else if w.well_date}
						<span
							class="mono-num rounded-2xs truncate bg-slate-100 px-1 py-[1px] text-slate-600"
							title="{w.well_date_source === 'spud' ? 'Spud' : 'Log'} Date: {w.spud_date ?? w.log_date ?? w.well_date}"
						>
							{w.well_date}
						</span>
					{:else}
						<span class="text-slate-400">
							{w.has_tvd === false ? 'MD only' : 'TVDSS'}
						</span>
					{/if}

					{#if devBadge}
						<span
							class="mono-num shrink-0 rounded-2xs bg-violet-50 px-1 py-[1px] font-semibold text-violet-700"
							title={devBadge.detail}
						>
							{devBadge.label}
						</span>
					{/if}

					{#if workbench.selectedZones.length > 0 && kpi}
						<span
							class="mono-num shrink-0 rounded-2xs px-1 py-[1px] font-semibold {kpi.matchedZoneCount > 0
								? 'bg-sky-50 text-sky-700'
								: 'bg-slate-100 text-slate-400'}"
							title="Zones penetrated in active filter ({activeZoneLabel})"
						>
							{kpi.matchedZoneCount}/{workbench.selectedZones.length}z
						</span>
					{:else if (w.core_samples?.length ?? 0) > 0}
						<span
							class="mono-num shrink-0 rounded-2xs bg-emerald-50 px-1 py-[1px] font-semibold text-emerald-700"
							title="{w.core_samples?.length} RCA core plugs"
						>
							Core:{w.core_samples?.length}
						</span>
					{/if}
				</div>

				<!-- Row 3: Preset-Specific KPI Summary -->
				<div
					class="mono-num flex items-center justify-between text-[7.5px] whitespace-nowrap text-[var(--text-muted)]"
				>
					{#if preset === 'reservoir'}
						<span title="Mean {basisInfo.phi} ({activeZoneLabel})">
							Φ:{kpi?.avgPhi !== null && kpi?.avgPhi !== undefined ? `${(kpi.avgPhi * 100).toFixed(1)}%` : '—'}
						</span>
						<span class="font-semibold text-teal-700" title="Permeability-thickness kh">
							kh:{kpi?.kh !== null && kpi?.kh !== undefined ? (kpi.kh >= 1000 ? `${(kpi.kh / 1000).toFixed(1)}k` : kpi.kh.toFixed(0)) : '—'}
						</span>
					{:else if preset === 'qaqc'}
						{@const activeLens = w.qaqc_lens ?? qaqcLens}
						{@const stArr = w.qaqc_status ?? []}
						{@const nSt = stArr.length}
						{#if activeLens === 'env_corr' || activeLens === 'env_delta'}
							{@const corrN = stArr.filter((s) => s === 1 || s === 2).length}
							{@const unrelN = stArr.filter((s) => s === 2).length}
							<span
								class="font-semibold text-teal-700"
								title="Fraction of samples modified or flagged by environmental correction"
							>
								Corr:{nSt > 0 ? `${((corrN * 100) / nSt).toFixed(0)}%` : '—'}
							</span>
							<span
								class="font-semibold {unrelN > 0 ? 'text-red-700' : w.qaqc_cond_curve ? 'text-emerald-700' : 'text-[var(--text-muted)]'}"
								title={w.qaqc_cond_curve ? `${w.qaqc_cond_curve} — Unreliable sample fraction` : 'No *_ENV_CORR curve on this well'}
							>
								{!w.qaqc_cond_curve
									? 'No Env'
									: unrelN > 0
										? `Unrel:${((unrelN * 100) / nSt).toFixed(0)}%`
										: 'Env ✓'}
							</span>
						{:else if activeLens === 'bh_recon'}
							{@const recN = stArr.filter((s) => s >= 1).length}
							<span title="Badhole fraction">
								BH:{kpi?.badholePct !== null && kpi?.badholePct !== undefined ? `${kpi.badholePct.toFixed(1)}%` : '—'}
							</span>
							<span class="font-semibold {w.qaqc_cond_curve ? 'text-amber-700' : 'text-[var(--text-muted)]'}">
								{w.qaqc_cond_curve ? `Rec:${nSt > 0 ? ((recN * 100) / nSt).toFixed(0) : 0}%` : 'No Rec'}
							</span>
						{:else if activeLens === 'imputation'}
							{@const impN = stArr.filter((s) => s >= 1).length}
							<span title="Imputed gap sample fraction">
								Imp:{nSt > 0 ? `${((impN * 100) / nSt).toFixed(1)}%` : '—'}
							</span>
							<span class="font-semibold {w.qaqc_cond_curve ? 'text-sky-700' : 'text-[var(--text-muted)]'}">
								{w.qaqc_cond_curve ? 'IMP ✓' : 'No IMP'}
							</span>
						{:else if activeLens === 'badhole_causes'}
							{@const caliN = stArr.filter((s) => (s & 1) !== 0).length}
							{@const drhoN = stArr.filter((s) => (s & 2) !== 0).length}
							{@const rugN = stArr.filter((s) => (s & 4) !== 0).length}
							{@const stndN = stArr.filter((s) => (s & 8) !== 0).length}
							{@const topCause =
								caliN + drhoN + rugN + stndN === 0
									? 'Clean'
									: caliN >= drhoN && caliN >= rugN && caliN >= stndN
										? 'CALI'
										: drhoN >= rugN && drhoN >= stndN
											? 'DRHO'
											: rugN >= stndN
												? 'RUG'
												: 'STND'}
							<span title="Badhole fraction">
								BH:{kpi?.badholePct !== null && kpi?.badholePct !== undefined ? `${kpi.badholePct.toFixed(1)}%` : '—'}
							</span>
							<span class="font-semibold {topCause === 'Clean' ? 'text-emerald-700' : 'text-red-700'}">
								{topCause}
							</span>
						{:else if activeLens === 'net_stack'}
							{@const modN = stArr.filter((s) => s >= 1).length}
							<span title="Samples modified by active conditioning stack">
								Mod:{nSt > 0 ? `${((modN * 100) / nSt).toFixed(0)}%` : '—'}
							</span>
							<span class="font-semibold {w.qaqc_cond_curve ? 'text-indigo-700' : 'text-[var(--text-muted)]'}">
								{w.qaqc_cond_curve ? 'Stack ✓' : 'Raw'}
							</span>
						{:else}
							<span title="Badhole fraction">
								BH:{kpi?.badholePct !== null && kpi?.badholePct !== undefined ? `${kpi.badholePct.toFixed(1)}%` : '—'}
							</span>
							<span class="font-semibold text-blue-700">
								{w.qaqc_norm?.some((v) => v !== null) ? 'Norm ✓' : 'Raw'}
							</span>
						{/if}
					{:else if preset === 'geological'}
						<span title="Shallowest Top">
							Top:{kpi?.topDepth !== null && kpi?.topDepth !== undefined ? `${depthFromMeters(kpi.topDepth, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}` : '—'}
						</span>
						<span class="font-semibold text-amber-800" title="Formation tops count">
							Tops:{w.tops?.length ?? 0}
						</span>
					{:else}
						<span title="Top reservoir depth ({activeZoneLabel})">
							Top:{kpi?.topDepth !== null && kpi?.topDepth !== undefined ? `${depthFromMeters(kpi.topDepth, depthDisplay.unit).toFixed(0)}${depthDisplay.unit}` : '—'}
						</span>
						<span
							class="font-semibold text-emerald-700"
							title="Cumulative Hydrocarbon Pore Volume Column ({activeZoneLabel})"
						>
							HCPV:{depthFromMeters(kpi?.hcpv ?? w.cum_hcpv ?? 0, depthDisplay.unit).toFixed(2)}{depthDisplay.unit}
						</span>
					{/if}
				</div>

				<!-- Row 4: Micro-Track Scale Legends (aligned 1:1 with Canvas2D subtracks) -->
				<div class="relative h-[30px] w-full">
					{#each col.subtracks as st, stIdx (st.id)}
						{@const relLeft = st.x - col.x - 4}
						<div
							style="left: {Math.max(0, relLeft)}px; width: {st.width}px;"
							class="absolute inset-y-0 flex flex-col justify-end overflow-hidden {stIdx > 0
								? 'border-l border-slate-200/90 pl-0.5'
								: 'pr-0.5'}"
						>
							{#if st.scaleRows && st.scaleRows.length > 0}
								<div class="flex flex-col gap-[1px]">
									{#each st.scaleRows as row, rIdx (rIdx)}
										<div
											class="mono-num flex items-center justify-between text-[6px] leading-none font-semibold"
											style="color: {row.color};"
											title="{row.label}: {row.left} → {row.right}"
										>
											<span>{row.left}</span>
											<span class="truncate px-0.5 font-sans font-bold opacity-85">{row.label}</span>
											<span>{row.right}</span>
										</div>
									{/each}
								</div>
							{:else}
								<div
									class="mono-num flex items-center justify-between text-[6.5px] leading-none font-semibold"
								>
									<span class="text-slate-500">{st.leftScale}</span>
									<span class="truncate px-0.5 font-sans font-bold {st.accentClass}">
										{st.title}
									</span>
									<span class="text-slate-500">{st.rightScale}</span>
								</div>
							{/if}
							<div class="mt-[2px] flex w-full items-center gap-0.5">
								{#each st.legendBars as bar, bIdx (bIdx)}
									<div
										class="h-[2px] flex-1 rounded-2xs"
										title={bar.title}
										style={bar.dashed
											? `background: repeating-linear-gradient(to right, ${bar.color} 0 3px, transparent 3px 5px);`
											: `background-color: ${bar.color};`}
									></div>
								{/each}
							</div>
						</div>
					{/each}
				</div>
			</div>
		{/each}
	</div>
</div>
