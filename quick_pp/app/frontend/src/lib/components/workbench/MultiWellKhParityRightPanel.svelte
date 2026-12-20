<script lang="ts">
	import {
		projectData,
		type KhParityQualityNote,
		type KhParityTestRow
	} from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import {
		depthFromMeters,
		khFromMdMeters,
		khUnitLabel
	} from '$lib/utils/depthUnits';
	import { toFiniteOrNull } from '$lib/utils/numericGuards';

	let result = $derived(projectData.multiWellKhParityResult);
	let khUnit = $derived(khUnitLabel(depthDisplay.unit));
	let dUnit = $derived(depthDisplay.unit);

	let selectedTest = $derived.by((): KhParityTestRow | null => {
		const tests = result?.tests ?? [];
		if (tests.length === 0) return null;
		const key = workbench.mwKhParitySelectedTestKey;
		if (key) {
			const match = tests.find((t) => t.test_key === key);
			if (match) return match;
		}
		return tests[0];
	});

	function fmtKh(v: number | null | undefined): string {
		const n = toFiniteOrNull(v);
		if (n === null) return '—';
		const disp = khFromMdMeters(n, depthDisplay.unit);
		if (disp >= 1000) return disp.toFixed(0);
		if (disp >= 10) return disp.toFixed(1);
		return disp.toFixed(2);
	}

	function fmtRatio(v: number | null | undefined): string {
		const n = toFiniteOrNull(v);
		return n === null ? '—' : `${n.toFixed(2)}×`;
	}

	function fmtNum(v: number | null | undefined, dp = 1): string {
		const n = toFiniteOrNull(v);
		return n === null ? '—' : n.toFixed(dp);
	}

	function noteClasses(sev: KhParityQualityNote['severity']): string {
		if (sev === 'critical') return 'border-rose-300 bg-rose-50/80 text-rose-900';
		if (sev === 'warning') return 'border-amber-300 bg-amber-50/80 text-amber-900';
		return 'border-sky-200 bg-sky-50/70 text-sky-900';
	}

	function confBadge(conf: string): string {
		if (conf === 'HIGH') return 'bg-emerald-100 text-emerald-800 border-emerald-200';
		if (conf === 'MEDIUM') return 'bg-amber-100 text-amber-800 border-amber-200';
		if (conf === 'LOW') return 'bg-rose-100 text-rose-800 border-rose-200';
		return 'bg-slate-100 text-slate-600 border-slate-200';
	}

	function diagLabel(code: string): string {
		const map: Record<string, string> = {
			CONSISTENT: 'Dynamically Consistent (0.5×–2.0×)',
			CORE_DST_CONFLICT: 'Core–DST Conflict / False Consistency',
			FRACTURE_OR_SUPERK: 'Macro Enhancement (Fractures / Vugs / Super-k)',
			DAMAGE_OR_KR_BIAS: 'Lower DST kh (Skin / kr(Sw) / Stress / Baffles)',
			MODEL_UNDERPREDICT: 'Log PERM Underpredicts (Core & DST > Log)',
			MODEL_OVERPREDICT: 'Log PERM Overpredicts (Core & DST < Log)',
			LOW_CONFIDENCE_SCREENING: 'Low-Confidence PSS Screening Estimate',
			EXCLUDED: 'Excluded Test Quality',
			NO_TEST_KH: 'Missing Test kh'
		};
		return map[code] ?? code;
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)] text-[var(--text-primary)]">
	<div
		class="flex shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-3 py-2"
	>
		<span class="text-xs font-bold">Comparison Quality &amp; Triage</span>
		<button
			type="button"
			onclick={() => {
				if (typeof window !== 'undefined') {
					window.dispatchEvent(new CustomEvent('quickpp:refresh-kh-parity'));
				}
			}}
			class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[10px] font-semibold hover:bg-[var(--bg-app)]"
		>
			Refresh
		</button>
	</div>

	<div class="min-h-0 flex-1 space-y-3 overflow-y-auto p-3 text-[11px]">
		{#if !result}
			<p class="text-[var(--text-secondary)]">
				Run Multi-Well kh Parity from Step 2 (QA/QC) to inspect comparison quality notes and per-test triage.
			</p>
		{:else}
			<!-- 1. Field-Level Systemic Quality Notes -->
			<section class="space-y-1.5">
				<h3 class="text-[10.5px] font-bold uppercase tracking-wide text-[var(--text-secondary)]">
					Field-Level Quality Notes
				</h3>
				{#if result.field_quality_notes.length === 0}
					<div class="rounded-sm border border-emerald-200 bg-emerald-50/70 p-2 text-[10.5px] text-emerald-900">
						No systemic comparison-basis issues flagged across evaluated tests.
					</div>
				{:else}
					{#each result.field_quality_notes as note}
						<div class="rounded-sm border p-2 {noteClasses(note.severity)}">
							<div class="text-[10.5px] font-bold">{note.title}</div>
							<p class="mt-0.5 text-[10px] leading-snug opacity-90">{note.detail}</p>
							<p class="mt-1 text-[10px] font-medium">
								Action: {note.remediation}
							</p>
						</div>
					{/each}
				{/if}
			</section>

			<!-- 2. Selected Test Inspection -->
			{#if selectedTest}
				<section class="space-y-2 border-t border-[var(--border-hairline)] pt-2.5">
					<div class="flex items-start justify-between gap-2">
						<div>
							<div class="text-xs font-bold">
								{selectedTest.well_name} · {selectedTest.name ?? 'DST'}
							</div>
							<div class="text-[10px] text-[var(--text-secondary)]">
								{selectedTest.zone_display ?? selectedTest.zone} · <strong>{selectedTest.perm_curve}</strong> ·
								{depthFromMeters(selectedTest.top, depthDisplay.unit).toFixed(1)}–{depthFromMeters(selectedTest.bottom, depthDisplay.unit).toFixed(1)}
								{dUnit}
								· {selectedTest.fluid_type ?? 'OIL'} · {selectedTest.kh_source ?? 'NONE'}
							</div>
						</div>
						<span
							class="shrink-0 rounded-sm border px-1.5 py-0.5 text-[10px] font-bold {confBadge(selectedTest.confidence)}"
						>
							{selectedTest.confidence}
						</span>
					</div>

					<div
						class="rounded-sm border p-2 {selectedTest.diagnosis === 'CORE_DST_CONFLICT'
							? 'border-amber-300 bg-amber-50/80 text-amber-950'
							: 'border-[var(--border-hairline)] bg-[var(--bg-app)]'}"
					>
						<div class="text-[10px] font-semibold opacity-75">Diagnosis</div>
						<div class="mt-0.5 text-[11px] font-bold">{diagLabel(selectedTest.diagnosis)}</div>
					</div>

					<!-- Metrics grid -->
					<div class="grid grid-cols-2 gap-1.5">
						<div class="rounded-sm border border-[var(--border-hairline)] p-1.5">
							<div class="text-[9.5px] text-[var(--text-secondary)]">kh_DST ({khUnit})</div>
							<div class="mono-num font-bold">{fmtKh(selectedTest.kh_dst)}</div>
						</div>
						<div class="rounded-sm border border-[var(--border-hairline)] p-1.5">
							<div class="text-[9.5px] text-[var(--text-secondary)]">
								kh_Log ({selectedTest.basis} · {selectedTest.kh_basis === 'effective_kr' ? 'Eff' : 'Abs'})
							</div>
							<div class="mono-num font-bold">{fmtKh(selectedTest.kh_log)} {khUnit}</div>
						</div>
						<div class="rounded-sm border border-[var(--border-hairline)] p-1.5">
							<div class="text-[9.5px] text-[var(--text-secondary)]">DST / Log Ratio</div>
							<div class="mono-num font-bold">{fmtRatio(selectedTest.ratio)}</div>
						</div>
						<div class="rounded-sm border border-[var(--border-hairline)] p-1.5">
							<div class="text-[9.5px] text-[var(--text-secondary)]">PERM Coverage / Basis</div>
							<div class="mono-num font-bold">
								{selectedTest.perm_coverage_pct !== null
									? `${selectedTest.perm_coverage_pct.toFixed(0)}%`
									: '—'} · {selectedTest.thickness_basis}
							</div>
						</div>
					</div>

					<!-- Dual NET vs GROSS Readout -->
					<div class="rounded-sm border border-[var(--border-hairline)] p-2">
						<div class="mb-1 text-[10px] font-bold text-[var(--text-secondary)]">
							Net vs. Gross Basis Readout ({khUnit})
						</div>
						<div class="grid grid-cols-2 gap-1.5 text-[10px]">
							<div
								class="rounded-xs p-1.5 {selectedTest.basis === 'NET'
									? 'border border-[var(--accent-primary)]/40 bg-[var(--accent-primary)]/5'
									: 'bg-[var(--bg-app)]'}"
							>
								<div class="text-[9px] text-[var(--text-muted)]">kh_Log (NET)</div>
								<div class="mono-num font-bold">
									{fmtKh(selectedTest.kh_log_net)}
									<span class="font-normal text-[var(--text-secondary)]">
										({fmtRatio(selectedTest.ratio_net)})
									</span>
								</div>
							</div>
							<div
								class="rounded-xs p-1.5 {selectedTest.basis === 'GROSS'
									? 'border border-[var(--accent-primary)]/40 bg-[var(--accent-primary)]/5'
									: 'bg-[var(--bg-app)]'}"
							>
								<div class="text-[9px] text-[var(--text-muted)]">kh_Log (GROSS)</div>
								<div class="mono-num font-bold">
									{fmtKh(selectedTest.kh_log_gross)}
									<span class="font-normal text-[var(--text-secondary)]">
										({fmtRatio(selectedTest.ratio_gross)})
									</span>
								</div>
							</div>
						</div>
					</div>

					<!-- Perm Transform vs Empirical PERM comparison (when both exist) -->
					{#if selectedTest.alt_perm_curve && selectedTest.alt_ratio !== null}
						<div class="rounded-sm border border-blue-200 bg-blue-50/70 p-2 text-blue-950">
							<div class="text-[10px] font-bold">
								Perm Transform Comparison ({selectedTest.alt_perm_curve} vs. {selectedTest.perm_curve})
							</div>
							<div class="mono-num mt-0.5 flex items-center justify-between text-[10.5px]">
								<span>{selectedTest.alt_perm_curve}: {fmtRatio(selectedTest.alt_ratio)}</span>
								<span class="opacity-60">→</span>
								<span class="font-bold">{selectedTest.perm_curve}: {fmtRatio(selectedTest.ratio)}</span>
							</div>
						</div>
					{/if}

					<!-- Scale ladder summary (4-column including DST / Core) -->
					<div class="rounded-sm border border-[var(--border-hairline)] p-2">
						<div class="mb-1 text-[10px] font-bold text-[var(--text-secondary)]">
							Scale Ladder
						</div>
						<div class="grid grid-cols-4 gap-1 text-center text-[10px]">
							<div class="rounded-xs bg-[var(--bg-app)] p-1">
								<div class="text-[8.5px] text-[var(--text-muted)]">Core / Log</div>
								<div class="mono-num font-bold">{fmtRatio(selectedTest.core_to_log_ratio)}</div>
							</div>
							<div class="rounded-xs bg-[var(--bg-app)] p-1">
								<div class="text-[8.5px] text-[var(--text-muted)]">MDT / Log</div>
								<div class="mono-num font-bold">{fmtRatio(selectedTest.mdt_to_log_ratio)}</div>
							</div>
							<div class="rounded-xs bg-[var(--bg-app)] p-1">
								<div class="text-[8.5px] text-[var(--text-muted)]">DST / Log</div>
								<div class="mono-num font-bold">{fmtRatio(selectedTest.ratio)}</div>
							</div>
							<div
								class="rounded-xs p-1 {selectedTest.diagnosis === 'CORE_DST_CONFLICT'
									? 'border border-amber-300 bg-amber-100/70 text-amber-950'
									: 'bg-[var(--bg-app)]'}"
							>
								<div class="text-[8.5px] opacity-75">DST / Core</div>
								<div class="mono-num font-bold">{fmtRatio(selectedTest.dst_to_core_ratio)}</div>
							</div>
						</div>
					</div>

					<!-- Commingled breakdown if applicable -->
					{#if selectedTest.is_commingled && selectedTest.intervals.length > 1}
						<div class="rounded-sm border border-[var(--border-hairline)] p-2">
							<div class="mb-1 text-[10px] font-bold text-[var(--text-secondary)]">
								Commingled Intervals ({selectedTest.intervals.length})
							</div>
							<div class="space-y-1 text-[10px]">
								{#each selectedTest.intervals as iv}
									<div class="flex items-center justify-between">
										<span class="mono-num">
											{depthFromMeters(iv.top, depthDisplay.unit).toFixed(1)}–{depthFromMeters(iv.bottom, depthDisplay.unit).toFixed(1)} {dUnit}
										</span>
										<span class="mono-num font-semibold">
											{iv.kh_share !== null ? `${(iv.kh_share * 100).toFixed(0)}%` : '—'} kh_Log
										</span>
									</div>
								{/each}
							</div>
						</div>
					{/if}

					<!-- Per-Test Quality Notes -->
					<div class="space-y-1.5">
						<h4 class="text-[10px] font-bold uppercase tracking-wide text-[var(--text-secondary)]">
							Test Quality &amp; Basis Notes ({selectedTest.quality_notes.length})
						</h4>
						{#each selectedTest.quality_notes as note}
							<div class="rounded-sm border p-2 {noteClasses(note.severity)}">
								<div class="text-[10.5px] font-bold">{note.title}</div>
								<p class="mt-0.5 text-[10px] leading-snug opacity-90">{note.detail}</p>
								<p class="mt-1 text-[10px] font-medium">
									Improve: {note.remediation}
								</p>
							</div>
						{/each}
					</div>

					<!-- Extra diagnostics metadata -->
					<div class="grid grid-cols-2 gap-x-2 gap-y-0.5 border-t border-[var(--border-hairline)] pt-2 text-[10px] text-[var(--text-secondary)]">
						<span>Mean Sw:</span>
						<span class="mono-num text-right">{fmtNum(selectedTest.mean_sw, 2)} v/v</span>
						<span>Mean kr Applied:</span>
						<span class="mono-num text-right">{fmtNum(selectedTest.mean_kr_applied, 2)}</span>
						<span>Water Cut:</span>
						<span class="mono-num text-right">
							{selectedTest.water_cut_frac !== null
								? `${(selectedTest.water_cut_frac * 100).toFixed(0)}%`
								: '—'}
						</span>
						<span>Partial Penetration:</span>
						<span class="mono-num text-right">
							{selectedTest.partial_penetration_ratio !== null
								? `${(selectedTest.partial_penetration_ratio * 100).toFixed(0)}%`
								: '—'}
						</span>
					</div>
				</section>
			{/if}
		{/if}
	</div>
</div>
