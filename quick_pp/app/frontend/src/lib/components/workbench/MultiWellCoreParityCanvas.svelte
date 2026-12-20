<script lang="ts">
	import { downloadCoreParityPublicationSvg } from '$lib/api/client';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData, type CoreParityCell } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { downloadCsv, fmtNum } from '$lib/utils/formatters';
	import {
		diagnosisGlyph,
		getCellDiagnosis,
		heatCellTone,
		matchesParityFilter,
		recommendedActionLabel,
		statusBadgeClasses
	} from '$lib/utils/coreParityTriage';

	let result = $derived(projectData.multiWellCoreParityResult);
	let prop = $derived(workbench.mwCoreParityProperty);
	let metric = $derived(workbench.mwCoreParityMatrixMetric);

	type SortKey = 'severity' | 'well' | 'zone' | 'n' | 'bias' | 'rmse' | 'ccc' | 'lag';
	let sortKey = $state<SortKey>('severity');
	let sortAsc = $state<boolean>(true);

	// Publication SVG export popover state
	let showExportPopover = $state<boolean>(false);
	let exportingSvg = $state<boolean>(false);
	let exportError = $state<string | null>(null);
	let exportWidthMm = $state<number>(170);
	let exportNotation = $state<'publication' | 'las'>('publication');
	let exportWellStyle = $state<'ukcs' | 'raw'>('ukcs');
	let exportAnnotateFloor = $state<boolean>(true);

	function csvNum(v: number | null | undefined, digits: number): string {
		return v != null && Number.isFinite(v) ? v.toFixed(digits) : '';
	}

	function exportScorecardCsv() {
		if (!result || filteredCells.length === 0) return;
		const headers = [
			'Well',
			'Zone',
			'Poro_Curve',
			'Poro_n',
			'Poro_Excluded',
			'Poro_Bias_pu',
			'Poro_RMSE_vv',
			'Poro_uRMSE_vv',
			'Poro_CCC',
			'Poro_Within_2pu_pct',
			'Alt_Poro_Curve',
			'Alt_Poro_RMSE_vv',
			'Best_Lag_m',
			'Lag_RMSE_Reduction_pct',
			'Lag_Confidence',
			'Perm_Curve',
			'Perm_n',
			'Perm_Log10_Bias_dec',
			'Perm_Bias_Factor',
			'Perm_Log10_RMSE_dec',
			'Perm_Factor_Error',
			'Perm_CCC',
			'Perm_Within_0p5dec_pct',
			'CGD_n',
			'CGD_Mean_gcc',
			'Model_RhoMa_gcc',
			'CGD_Bias_gcc',
			'CGD_Implied_dPhi_pu',
			'Poro_Status',
			'Poro_Diagnosis',
			'Perm_Status',
			'Perm_Diagnosis',
			'Shift_Applied',
			'Applied_Shift_m',
			'Overburden_Applied',
			'Drying_Method'
		];
		const rows = filteredCells.map((cell) => ({
			Well: cell.well_name,
			Zone: cell.zone,
			Poro_Curve: cell.poro.curve ?? result.poro_curve ?? '',
			Poro_n: cell.poro.count,
			Poro_Excluded: cell.poro.excluded_count,
			Poro_Bias_pu: cell.poro.bias != null ? csvNum(cell.poro.bias * 100, 2) : '',
			Poro_RMSE_vv: csvNum(cell.poro.rmse, 4),
			Poro_uRMSE_vv: csvNum(cell.poro.unbiased_rmse, 4),
			Poro_CCC: csvNum(cell.poro.ccc, 3),
			Poro_Within_2pu_pct: csvNum(cell.poro.within_2pu_pct, 1),
			Alt_Poro_Curve: cell.alt_poro.curve ?? result.alt_poro_curve ?? '',
			Alt_Poro_RMSE_vv: csvNum(cell.alt_poro.rmse, 4),
			Best_Lag_m: cell.lag?.evaluated ? csvNum(cell.lag.best_lag_m, 2) : '',
			Lag_RMSE_Reduction_pct: cell.lag?.evaluated ? csvNum(cell.lag.rmse_reduction_pct, 1) : '',
			Lag_Confidence: cell.lag?.evaluated ? (cell.lag.confidence ?? '') : '',
			Perm_Curve: cell.perm.curve ?? result.perm_curve ?? '',
			Perm_n: cell.perm.count,
			Perm_Log10_Bias_dec: csvNum(cell.perm.log10_bias, 3),
			Perm_Bias_Factor: csvNum(cell.perm.bias_factor, 2),
			Perm_Log10_RMSE_dec: csvNum(cell.perm.log10_rmse, 3),
			Perm_Factor_Error: csvNum(cell.perm.factor_error, 2),
			Perm_CCC: csvNum(cell.perm.ccc, 3),
			Perm_Within_0p5dec_pct: csvNum(cell.perm.within_half_dec_pct, 1),
			CGD_n: cell.cgd.count,
			CGD_Mean_gcc: csvNum(cell.cgd.mean_cgd, 3),
			Model_RhoMa_gcc: csvNum(cell.cgd.mean_rho_ma, 3),
			CGD_Bias_gcc: csvNum(cell.cgd.bias_gcc, 3),
			CGD_Implied_dPhi_pu: csvNum(cell.cgd.implied_phi_bias_pu, 2),
			Poro_Status: cell.diagnosis.status,
			Poro_Diagnosis: cell.diagnosis.diagnosis_label,
			Perm_Status: cell.perm_diagnosis.status,
			Perm_Diagnosis: cell.perm_diagnosis.diagnosis_label,
			Shift_Applied: cell.provenance.shift_applied ? 'Yes' : 'No',
			Applied_Shift_m: cell.provenance.shift_applied ? csvNum(cell.provenance.applied_shift_m, 2) : '',
			Overburden_Applied: cell.provenance.overburden_applied ? 'Yes' : 'No',
			Drying_Method: cell.provenance.drying_method ?? ''
		}));
		const projSlug = (projectData.summary?.name || `project_${workbench.projectId || 'field'}`)
			.replace(/[^a-zA-Z0-9_-]+/g, '_');
		downloadCsv(`${projSlug}_Core_Parity_Scorecard.csv`, headers, rows);
	}

	async function exportPublicationSvg() {
		if (!workbench.projectId || !result) return;
		exportingSvg = true;
		exportError = null;
		try {
			await downloadCoreParityPublicationSvg(workbench.projectId, {
				parity_result: result,
				width_mm: exportWidthMm,
				notation_style: exportNotation,
				well_name_style: exportWellStyle,
				color_by: workbench.mwCoreParityColorBy,
				annotate_perm_floor: exportAnnotateFloor
			});
			showExportPopover = false;
		} catch (e: any) {
			exportError = e?.message || 'Failed to export publication SVG';
		} finally {
			exportingSvg = false;
		}
	}

	function toggleSort(k: SortKey) {
		if (sortKey === k) sortAsc = !sortAsc;
		else {
			sortKey = k;
			sortAsc = k === 'well' || k === 'zone' || k === 'severity';
		}
	}

	let cellMap = $derived.by(() => {
		const m = new Map<string, CoreParityCell>();
		for (const c of result?.cells ?? []) {
			m.set(`${c.well_name}::${c.zone}`, c);
		}
		return m;
	});

	let filteredCells = $derived.by(() => {
		const all = (result?.cells ?? []).filter((c) =>
			matchesParityFilter(c, workbench.mwCoreParityFilter, prop)
		);
		const sevRank: Record<string, number> = {
			MISALIGNED: 0,
			REVIEW: 1,
			LOW_N: 2,
			ALIGNED: 3,
			NO_DATA: 4
		};
		const dir = sortAsc ? 1 : -1;
		return [...all].sort((a, b) => {
			const da = getCellDiagnosis(a, prop);
			const db = getCellDiagnosis(b, prop);
			if (sortKey === 'well') return a.well_name.localeCompare(b.well_name) * dir;
			if (sortKey === 'zone') return a.zone.localeCompare(b.zone) * dir;
			if (sortKey === 'n') {
				const na = prop === 'perm' ? a.perm.count : prop === 'cgd' ? a.cgd.count : a.poro.count;
				const nb = prop === 'perm' ? b.perm.count : prop === 'cgd' ? b.cgd.count : b.poro.count;
				return (na - nb) * dir;
			}
			if (sortKey === 'bias') {
				const ba =
					prop === 'perm'
						? Math.abs(a.perm.log10_bias ?? -1)
						: prop === 'cgd'
							? Math.abs(a.cgd.bias_gcc ?? -1)
							: Math.abs(a.poro.bias ?? -1);
				const bb =
					prop === 'perm'
						? Math.abs(b.perm.log10_bias ?? -1)
						: prop === 'cgd'
							? Math.abs(b.cgd.bias_gcc ?? -1)
							: Math.abs(b.poro.bias ?? -1);
				return (ba - bb) * dir;
			}
			if (sortKey === 'rmse') {
				const ra =
					prop === 'perm'
						? (a.perm.log10_rmse ?? -1)
						: prop === 'cgd'
							? (a.cgd.rmse_gcc ?? -1)
							: (a.poro.rmse ?? -1);
				const rb =
					prop === 'perm'
						? (b.perm.log10_rmse ?? -1)
						: prop === 'cgd'
							? (b.cgd.rmse_gcc ?? -1)
							: (b.poro.rmse ?? -1);
				return (ra - rb) * dir;
			}
			if (sortKey === 'ccc') {
				const ca = prop === 'perm' ? (a.perm.ccc ?? -2) : (a.poro.ccc ?? -2);
				const cb = prop === 'perm' ? (b.perm.ccc ?? -2) : (b.poro.ccc ?? -2);
				return (ca - cb) * dir;
			}
			if (sortKey === 'lag') {
				const la = Math.abs(a.lag?.best_lag_m ?? 0);
				const lb = Math.abs(b.lag?.best_lag_m ?? 0);
				return (la - lb) * dir;
			}
			// default severity
			const sa = sevRank[da.status] ?? 9;
			const sb = sevRank[db.status] ?? 9;
			if (sa !== sb) return (sa - sb) * dir;
			const ra = prop === 'perm' ? (a.perm.log10_rmse ?? -1) : (a.poro.rmse ?? -1);
			const rb = prop === 'perm' ? (b.perm.log10_rmse ?? -1) : (b.poro.rmse ?? -1);
			return (rb - ra) * dir;
		});
	});

	function isSelected(wellName: string, zone: string): boolean {
		return (
			workbench.mwCoreParitySelectedCell?.well_name === wellName &&
			workbench.mwCoreParitySelectedCell?.zone === zone
		);
	}

	function selectCell(cell: CoreParityCell) {
		if (isSelected(cell.well_name, cell.zone)) {
			workbench.mwCoreParitySelectedCell = null;
		} else {
			workbench.mwCoreParitySelectedCell = { well_name: cell.well_name, zone: cell.zone };
			workbench.crossplotTemplateOverride = 'mw-core-parity';
			workbench.rightPaneTab = 'crossplot';
			if (cell.diagnosis.primary_diagnosis === 'DEPTH_MISMATCH' && cell.lag?.evaluated) {
				workbench.mwCoreParityChartTab = 'lag';
			}
			if (typeof window !== 'undefined') {
				window.dispatchEvent(new CustomEvent('quickpp:open-right-crossplot'));
			}
		}
	}

	async function jumpToSingleWell(cell: CoreParityCell) {
		const diag = getCellDiagnosis(cell, prop);
		if (diag.recommended_action === 'perm_transform') {
			workbench.multiWellStep = 'perm-transform';
			return;
		}
		await projectData.selectWell(cell.well_name);
		workbench.scope = 'single-well';
		if (cell.zone && cell.zone !== 'ALL') {
			workbench.selectedZones = [cell.zone];
		}
		if (diag.recommended_action === 'core_shift' || diag.recommended_action === 'core_overburden') {
			workbench.singleWellStep = 'scal';
		} else if (diag.recommended_action === 'badhole_recon') {
			workbench.singleWellStep = 'qaqc';
		} else {
			workbench.singleWellStep = 'litho-poro';
			workbench.crossplotTemplateOverride = 'core-qc';
			workbench.coreQcView = 'poro';
		}
	}

	function inspectInWellSection(cell: CoreParityCell) {
		workbench.mwCoreParitySelectedCell = { well_name: cell.well_name, zone: cell.zone };
		if (!projectData.sectionDisplayWells.includes(cell.well_name)) {
			projectData.sectionDisplayWells = [cell.well_name, ...projectData.sectionDisplayWells];
			projectData.sectionHasUserSelection = true;
		}
		if (cell.zone && cell.zone !== 'ALL') {
			workbench.selectedZones = [cell.zone];
		}
		workbench.mwCoreParityCenterView = 'well-section';
	}

	function formatHeatPrimary(cell: CoreParityCell): string {
		if (prop === 'cgd') {
			if (cell.cgd.count === 0) return '—';
			const b = cell.cgd.bias_gcc;
			return b != null ? `${b >= 0 ? '+' : ''}${b.toFixed(2)}` : '—';
		}
		if (prop === 'perm') {
			if (cell.perm.count === 0) return '—';
			if (metric === 'bias') {
				const b = cell.perm.log10_bias;
				return b != null ? `${b >= 0 ? '+' : ''}${b.toFixed(2)}` : '—';
			}
			if (metric === 'ccc') return fmtNum(cell.perm.ccc, 2);
			return fmtNum(cell.perm.log10_rmse, 2);
		}
		if (cell.poro.count === 0) return '—';
		if (metric === 'bias') {
			const b = cell.poro.bias;
			return b != null ? `${b >= 0 ? '+' : ''}${(b * 100).toFixed(1)}pu` : '—';
		}
		if (metric === 'rmse') {
			const r = cell.poro.rmse;
			return r != null ? `${(r * 100).toFixed(1)}pu` : '—';
		}
		if (metric === 'ccc') return fmtNum(cell.poro.ccc, 2);
		if (metric === 'lag') {
			const l = cell.lag;
			if (!l?.evaluated) return '—';
			return `${l.best_lag_m >= 0 ? '+' : ''}${l.best_lag_m.toFixed(2)}m`;
		}
		// status mode shows bias + glyph
		const b = cell.poro.bias;
		return b != null ? `${b >= 0 ? '+' : ''}${(b * 100).toFixed(1)}` : '—';
	}

	function cellTooltip(cell: CoreParityCell): string {
		const diag = getCellDiagnosis(cell, prop);
		const lines = [`${cell.well_name} · ${cell.zone} [${diag.status}]`, diag.diagnosis_label];
		if (prop === 'poro') {
			lines.push(
				`${cell.poro.curve}: n=${cell.poro.count} (excl ${cell.poro.excluded_count}) | Bias=${cell.poro.bias != null ? (cell.poro.bias * 100).toFixed(2) : '—'} p.u. | RMSE=${cell.poro.rmse != null ? (cell.poro.rmse * 100).toFixed(2) : '—'} p.u. | CCC=${fmtNum(cell.poro.ccc, 3)}`
			);
			if (cell.alt_poro.count > 0) {
				lines.push(
					`Alt ${cell.alt_poro.curve}: RMSE=${cell.alt_poro.rmse != null ? (cell.alt_poro.rmse * 100).toFixed(2) : '—'} p.u. | Bias=${cell.alt_poro.bias != null ? (cell.alt_poro.bias * 100).toFixed(2) : '—'} p.u.`
				);
			}
			if (cell.lag?.evaluated) {
				lines.push(
					`Lag scan: best=${cell.lag.best_lag_m >= 0 ? '+' : ''}${cell.lag.best_lag_m.toFixed(2)}m (RMSE -${cell.lag.rmse_reduction_pct.toFixed(0)}%, conf=${cell.lag.confidence})`
				);
			}
		} else if (prop === 'perm') {
			lines.push(
				`${cell.perm.curve}: n=${cell.perm.count} | log10 RMSE=${fmtNum(cell.perm.log10_rmse, 2)} | Factor Err=${fmtNum(cell.perm.factor_error, 2)}x | Bias=${fmtNum(cell.perm.bias_factor, 2)}x`
			);
		} else {
			lines.push(
				`CGD: n=${cell.cgd.count} | Mean CGD=${fmtNum(cell.cgd.mean_cgd, 3)} | Model ρ_ma=${fmtNum(cell.cgd.mean_rho_ma, 3)} | Implied Δφ=${fmtNum(cell.cgd.implied_phi_bias_pu, 1)} p.u.`
			);
		}
		for (const h of diag.sub_hints ?? []) lines.push(`• ${h}`);
		return lines.join('\n');
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<!-- Top Bar: Mode Switch & Matrix Metric Controls -->
	<div
		class="flex h-9 shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 text-xs"
	>
		<div class="flex items-center gap-2 min-w-0">
			<span class="font-semibold text-[var(--text-primary)] truncate">
				Field Core-to-Log Parity QC
			</span>
			{#if result}
				<span
					class="mono-num rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[10px] font-semibold text-blue-800"
				>
					{prop === 'poro'
						? `CPORE × ${result.poro_curve}`
						: prop === 'perm'
							? `CPERM × ${result.perm_curve}`
							: 'CGD × RHO_MA'}
				</span>
				<span class="text-[10.5px] text-[var(--text-muted)]">
					{result.field_summary.cored_wells} cored wells · {result.field_summary.evaluated_cells} zones
				</span>
			{/if}
		</div>

		<div class="flex items-center gap-2 shrink-0">
			<div
				class="flex items-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
			>
				{#each [['status', 'Status'], ['bias', 'Bias'], ['rmse', 'RMSE'], ['ccc', 'CCC'], ['lag', 'Lag Δz']] as [mKey, mLbl]}
					<button
						type="button"
						onclick={() => (workbench.mwCoreParityMatrixMetric = mKey as any)}
						class="rounded-xs px-1.5 py-0.5 font-medium transition-colors {metric === mKey
							? 'bg-blue-600 text-white font-semibold'
							: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						{mLbl}
					</button>
				{/each}
			</div>

			<div
				class="flex items-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
			>
				<button
					type="button"
					onclick={() => (workbench.mwCoreParityCenterView = 'dashboard')}
					class="rounded-xs px-2 py-0.5 font-medium {workbench.mwCoreParityCenterView === 'dashboard'
						? 'bg-slate-800 text-white font-semibold'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Matrix &amp; Scorecard
				</button>
				<button
					type="button"
					onclick={() => (workbench.mwCoreParityCenterView = 'well-section')}
					class="rounded-xs px-2 py-0.5 font-medium {workbench.mwCoreParityCenterView === 'well-section'
						? 'bg-slate-800 text-white font-semibold'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Well Section
				</button>
			</div>

			{#if result && result.cells.length > 0}
				<div class="relative">
					<button
						type="button"
						onclick={() => (showExportPopover = !showExportPopover)}
						title="Export 4-panel (a)–(d) publication-grade vector SVG figure"
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[10px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
					>
						Export SVG
					</button>
					{#if showExportPopover}
						<div
							class="absolute right-0 top-7 z-30 w-64 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 text-[11px] shadow-lg"
						>
							<div class="mb-2 flex items-center justify-between">
								<span class="font-semibold text-[var(--text-primary)]">
									Publication Figure (SVG)
								</span>
								<button
									type="button"
									aria-label="Close export options"
									onclick={() => (showExportPopover = false)}
									class="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
								>
									×
								</button>
							</div>
							<div class="space-y-2 text-[10.5px]">
								<label class="block">
									<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
										Figure Width (mm)
									</span>
									<select
										bind:value={exportWidthMm}
										class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[10.5px]"
									>
										<option value={170}>170 mm (Double-column)</option>
										<option value={190}>190 mm (Full page)</option>
										<option value={120}>120 mm (1.5-column)</option>
									</select>
								</label>
								<label class="block">
									<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
										Curve Notation
									</span>
									<select
										bind:value={exportNotation}
										class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[10.5px]"
									>
										<option value="publication">Publication (ϕt, ϕe, k_log)</option>
										<option value="las">LAS Mnemonics (PHIT, PERM)</option>
									</select>
								</label>
								<label class="block">
									<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
										Well Name Style
									</span>
									<select
										bind:value={exportWellStyle}
										class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[10.5px]"
									>
										<option value="ukcs">Leading-zero UKCS (2/05-1)</option>
										<option value="raw">As Stored (2-5-1)</option>
									</select>
								</label>
								<label class="flex cursor-pointer items-center gap-1.5">
									<input
										type="checkbox"
										bind:checked={exportAnnotateFloor}
										class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)]"
									/>
									<span class="text-[10.5px] text-[var(--text-secondary)]">
										Annotate 0.001 mD floor &amp; tight-rock cluster
									</span>
								</label>
								{#if exportError}
									<div class="rounded-xs bg-red-50 px-1.5 py-1 text-[10px] text-red-700">
										{exportError}
									</div>
								{/if}
								<button
									type="button"
									disabled={exportingSvg}
									onclick={exportPublicationSvg}
									class="h-7 w-full rounded-xs bg-blue-600 font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
								>
									{exportingSvg ? 'Rendering SVG…' : 'Download 4-Panel SVG'}
								</button>
							</div>
						</div>
					{/if}
				</div>
			{/if}
		</div>
	</div>

	{#if projectData.isComputingCoreParity && !result}
		<div class="flex flex-1 items-center justify-center text-xs text-[var(--text-muted)]">
			Computing field-wide Core-to-Log parity &amp; lag diagnostics...
		</div>
	{:else if !result || result.cells.length === 0}
		<div class="flex flex-1 flex-col items-center justify-center gap-2 p-6 text-center">
			<div class="text-sm font-semibold text-[var(--text-primary)]">
				No Cored Well-Zone Overlaps Found
			</div>
			<p class="max-w-md text-xs text-[var(--text-secondary)]">
				Import RCA core plugs (<span class="mono-num">CPORE</span>, <span class="mono-num">CPERM</span>,
				<span class="mono-num">CGD</span>) and evaluate log porosity (<span class="mono-num">PHIT</span> /
				<span class="mono-num">PHIE</span>) on at least one well to run Field Core-to-Log Parity QC.
			</p>
		</div>
	{:else}
		<div class="flex min-h-0 flex-1 flex-col divide-y divide-[var(--border-hairline)] overflow-hidden">
			<!-- UPPER HALF: Well × Zone Parity Heatmap Matrix -->
			<div class="flex max-h-[44%] min-h-[150px] flex-col overflow-hidden bg-[var(--bg-surface)]">
				<div
					class="flex shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[10.5px]"
				>
					<span class="font-semibold text-[var(--text-primary)]">
						Well × Zone Parity Matrix
						<span class="font-normal text-[var(--text-muted)]">
							(click any cell to isolate crossplot &amp; lag scan)
						</span>
					</span>
					<div class="flex items-center gap-2 text-[9.5px] text-[var(--text-secondary)]">
						<span class="inline-flex items-center gap-1"
							><span class="h-2.5 w-2.5 rounded-2xs bg-emerald-200 border border-emerald-400"></span>Aligned</span
						>
						<span class="inline-flex items-center gap-1"
							><span class="h-2.5 w-2.5 rounded-2xs bg-amber-200 border border-amber-400"></span>Review</span
						>
						<span class="inline-flex items-center gap-1"
							><span class="h-2.5 w-2.5 rounded-2xs bg-red-200 border border-red-400"></span>Misaligned</span
						>
						<span class="inline-flex items-center gap-1"
							><span class="h-2.5 w-2.5 rounded-2xs bg-violet-200 border border-violet-400"></span>↕ Shift</span
						>
					</div>
				</div>

				<div class="flex-1 overflow-auto p-2">
					<table class="w-full border-separate border-spacing-1 text-[10.5px]">
						<thead>
							<tr>
								<th
									class="sticky left-0 z-10 bg-[var(--bg-surface)] px-1.5 py-1 text-left text-[10px] font-semibold text-[var(--text-secondary)]"
								>
									Well
								</th>
								{#each result.zones as zn (zn)}
									<th
										class="px-1.5 py-1 text-center text-[10px] font-semibold text-[var(--text-secondary)] whitespace-nowrap"
									>
										{zn}
									</th>
								{/each}
							</tr>
						</thead>
						<tbody>
							{#each result.wells as wn (wn)}
								<tr>
									<td
										class="mono-num sticky left-0 z-10 bg-[var(--bg-surface)] px-1.5 py-1 font-semibold text-[var(--text-primary)] whitespace-nowrap"
									>
										{wn}
									</td>
									{#each result.zones as zn (zn)}
										{@const cell = cellMap.get(`${wn}::${zn}`)}
										{#if cell}
											{@const diag = getCellDiagnosis(cell, prop)}
											{@const sel = isSelected(wn, zn)}
											{@const nPlug =
												prop === 'perm'
													? cell.perm.count
													: prop === 'cgd'
														? cell.cgd.count
														: cell.poro.count}
											<td class="p-0">
												<button
													type="button"
													onclick={() => selectCell(cell)}
													title={cellTooltip(cell)}
													class="flex w-full min-w-[78px] flex-col items-center justify-center rounded-xs border px-1.5 py-1 transition-all {heatCellTone(
														cell,
														metric,
														prop
													)} {sel
														? 'ring-2 ring-blue-600 ring-offset-1 shadow-xs'
														: 'hover:brightness-95'}"
												>
													<div class="mono-num flex items-center gap-1 text-[10.5px] font-bold leading-tight">
														<span>{diagnosisGlyph(diag.primary_diagnosis)}</span>
														<span>{formatHeatPrimary(cell)}</span>
													</div>
													<div class="mono-num text-[9px] opacity-80 leading-tight">
														n={nPlug}{cell.poro.excluded_count > 0 && prop === 'poro'
															? ` (-${cell.poro.excluded_count})`
															: ''}
													</div>
												</button>
											</td>
										{:else}
											<td
												class="rounded-xs border border-dashed border-slate-100 bg-slate-50/40 text-center text-[9.5px] text-slate-300"
											>
												—
											</td>
										{/if}
									{/each}
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</div>

			<!-- LOWER HALF: Sortable Well × Zone Parity Scorecard -->
			<div class="flex min-h-0 flex-1 flex-col overflow-hidden bg-[var(--bg-surface)]">
				<div
					class="flex shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[10.5px]"
				>
					<span class="font-semibold text-[var(--text-primary)]">
						Well × Zone Parity Scorecard
						<span class="mono-num font-normal text-[var(--text-muted)]">
							({filteredCells.length} of {result.cells.length} shown)
						</span>
					</span>
					<div class="flex items-center gap-1.5">
						{#if workbench.mwCoreParitySelectedCell}
							<button
								type="button"
								onclick={() => (workbench.mwCoreParitySelectedCell = null)}
								class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[10px] font-medium text-blue-700 hover:bg-blue-100"
							>
								Clear Selection ({workbench.mwCoreParitySelectedCell.well_name} · {workbench.mwCoreParitySelectedCell.zone}) ×
							</button>
						{/if}
						<button
							type="button"
							disabled={filteredCells.length === 0}
							onclick={exportScorecardCsv}
							title="Export Well × Zone Parity Scorecard table to CSV"
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-app)] hover:text-[var(--text-primary)] disabled:opacity-40"
						>
							Export CSV
						</button>
					</div>
				</div>

				<div class="flex-1 overflow-auto">
					<table class="w-full border-collapse text-left text-[10.5px]">
						<thead
							class="sticky top-0 z-10 bg-[var(--bg-app)] text-[10px] text-[var(--text-secondary)] shadow-2xs"
						>
							<tr class="h-6 border-b border-[var(--border-hairline)]">
								<th class="px-2 font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('well')}>Well</th>
								<th class="px-2 font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('zone')}>Zone</th>
								<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('n')}>n</th>
								{#if prop === 'poro'}
									<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('bias')}>Bias (p.u.)</th>
									<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('rmse')}>RMSE</th>
									<th class="px-1.5 text-right font-semibold">uRMSE</th>
									<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('ccc')}>CCC</th>
									<th class="px-1.5 text-right font-semibold">±2 p.u.</th>
									<th class="px-1.5 text-right font-semibold" title={`Opposite basis (${result.alt_poro_curve}) RMSE`}>
										{result.alt_poro_curve} RMSE
									</th>
									<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('lag')}>Best Lag</th>
								{:else if prop === 'perm'}
									<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('bias')}>Bias (dec)</th>
									<th class="px-1.5 text-right font-semibold">Bias ×</th>
									<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('rmse')}>Log RMSE</th>
									<th class="px-1.5 text-right font-semibold">Factor Err</th>
									<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('ccc')}>CCC</th>
									<th class="px-1.5 text-right font-semibold">±0.5 dec</th>
								{:else}
									<th class="px-1.5 text-right font-semibold">Mean CGD</th>
									<th class="px-1.5 text-right font-semibold">Model ρ_ma</th>
									<th class="px-1.5 text-right font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('bias')}>Δρ (g/cc)</th>
									<th class="px-1.5 text-right font-semibold">Implied Δφ</th>
								{/if}
								<th class="px-2 font-semibold cursor-pointer hover:text-[var(--text-primary)]" onclick={() => toggleSort('severity')}>Diagnosis</th>
								<th class="px-1.5 font-semibold">Lineage</th>
								<th class="px-2 text-right font-semibold">Action</th>
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#each filteredCells as cell (`${cell.well_name}::${cell.zone}`)}
								{@const diag = getCellDiagnosis(cell, prop)}
								{@const sel = isSelected(cell.well_name, cell.zone)}
								<tr
									onclick={() => selectCell(cell)}
									class="h-7 cursor-pointer transition-colors {sel
										? 'bg-blue-50/90'
										: 'hover:bg-[var(--bg-subtle)]'}"
								>
									<td class="mono-num px-2 font-semibold text-[var(--text-primary)] whitespace-nowrap">
										{cell.well_name}
									</td>
									<td class="px-2 text-[var(--text-secondary)] whitespace-nowrap">
										{cell.zone}
									</td>
									<td class="mono-num px-1.5 text-right">
										{#if prop === 'perm'}
											{cell.perm.count}
										{:else if prop === 'cgd'}
											{cell.cgd.count}
										{:else}
											{cell.poro.count}{#if cell.poro.excluded_count > 0}<span class="text-[9px] text-amber-700"> (-{cell.poro.excluded_count})</span>{/if}
										{/if}
									</td>
									{#if prop === 'poro'}
										<td
											class="mono-num px-1.5 text-right font-semibold {cell.poro.bias != null &&
											Math.abs(cell.poro.bias) > projectData.mwCoreParityParams.biasWarn
												? cell.poro.bias > 0
													? 'text-red-700'
													: 'text-blue-700'
												: 'text-[var(--text-primary)]'}"
										>
											{cell.poro.bias != null
												? `${cell.poro.bias >= 0 ? '+' : ''}${(cell.poro.bias * 100).toFixed(1)}`
												: '—'}
										</td>
										<td class="mono-num px-1.5 text-right font-medium">
											{cell.poro.rmse != null ? cell.poro.rmse.toFixed(3) : '—'}
										</td>
										<td class="mono-num px-1.5 text-right text-[var(--text-secondary)]">
											{cell.poro.unbiased_rmse != null ? cell.poro.unbiased_rmse.toFixed(3) : '—'}
										</td>
										<td class="mono-num px-1.5 text-right">
											{fmtNum(cell.poro.ccc, 2)}
										</td>
										<td class="mono-num px-1.5 text-right">
											{cell.poro.within_2pu_pct != null ? `${cell.poro.within_2pu_pct.toFixed(0)}%` : '—'}
										</td>
										<td class="mono-num px-1.5 text-right text-[var(--text-secondary)]">
											{cell.alt_poro.rmse != null ? cell.alt_poro.rmse.toFixed(3) : '—'}
										</td>
										<td class="mono-num px-1.5 text-right whitespace-nowrap">
											{#if cell.lag?.evaluated}
												<span
													class="{Math.abs(cell.lag.best_lag_m) >= 0.25 &&
													cell.lag.confidence !== 'low'
														? 'font-bold text-violet-700'
														: 'text-[var(--text-muted)]'}"
												>
													{cell.lag.best_lag_m >= 0 ? '+' : ''}{cell.lag.best_lag_m.toFixed(2)}m
												</span>
											{:else}
												—
											{/if}
										</td>
									{:else if prop === 'perm'}
										<td class="mono-num px-1.5 text-right font-semibold">
											{cell.perm.log10_bias != null
												? `${cell.perm.log10_bias >= 0 ? '+' : ''}${cell.perm.log10_bias.toFixed(2)}`
												: '—'}
										</td>
										<td class="mono-num px-1.5 text-right">
											{cell.perm.bias_factor != null ? `${cell.perm.bias_factor.toFixed(2)}×` : '—'}
										</td>
										<td class="mono-num px-1.5 text-right font-medium">
											{fmtNum(cell.perm.log10_rmse, 2)}
										</td>
										<td class="mono-num px-1.5 text-right">
											{cell.perm.factor_error != null ? `${cell.perm.factor_error.toFixed(1)}×` : '—'}
										</td>
										<td class="mono-num px-1.5 text-right">{fmtNum(cell.perm.ccc, 2)}</td>
										<td class="mono-num px-1.5 text-right">
											{cell.perm.within_half_dec_pct != null
												? `${cell.perm.within_half_dec_pct.toFixed(0)}%`
												: '—'}
										</td>
									{:else}
										<td class="mono-num px-1.5 text-right">{fmtNum(cell.cgd.mean_cgd, 3)}</td>
										<td class="mono-num px-1.5 text-right">{fmtNum(cell.cgd.mean_rho_ma, 3)}</td>
										<td class="mono-num px-1.5 text-right font-semibold">
											{cell.cgd.bias_gcc != null
												? `${cell.cgd.bias_gcc >= 0 ? '+' : ''}${cell.cgd.bias_gcc.toFixed(3)}`
												: '—'}
										</td>
										<td class="mono-num px-1.5 text-right">
											{cell.cgd.implied_phi_bias_pu != null
												? `${cell.cgd.implied_phi_bias_pu >= 0 ? '+' : ''}${cell.cgd.implied_phi_bias_pu.toFixed(1)} p.u.`
												: '—'}
										</td>
									{/if}
									<td class="px-2 whitespace-nowrap">
										<span
											class="inline-flex items-center gap-1 rounded-xs border px-1.5 py-0.5 text-[9.5px] font-semibold {statusBadgeClasses(
												diag.status
											)}"
										>
											<span>{diagnosisGlyph(diag.primary_diagnosis)}</span>
											<span>{diag.diagnosis_label}</span>
										</span>
									</td>
									<td class="px-1.5 whitespace-nowrap">
										<div class="flex items-center gap-1 text-[9px]">
											{#if cell.provenance.shift_applied}
												{@const shiftDisp = depthFromMeters(
													cell.provenance.applied_shift_m,
													depthDisplay.unit
												)}
												<span
													title={`Applied shift: ${shiftDisp >= 0 ? '+' : ''}${fmtNum(shiftDisp, 2)}${depthDisplay.unit}`}
													class="rounded-2xs bg-violet-50 px-1 py-0.2 font-medium text-violet-700 border border-violet-200"
												>
													Shifted
												</span>
											{/if}
											{#if cell.provenance.overburden_applied}
												<span
													title="Overburden stress correction applied"
													class="rounded-2xs bg-emerald-50 px-1 py-0.2 font-medium text-emerald-700 border border-emerald-200"
												>
													OB
												</span>
											{/if}
											{#if cell.provenance.drying_method}
												<span
													title={`Core drying: ${cell.provenance.drying_method}`}
													class="rounded-2xs bg-slate-100 px-1 py-0.2 font-medium text-slate-600 border border-slate-200 max-w-[60px] truncate"
												>
													{cell.provenance.drying_method}
												</span>
											{/if}
										</div>
									</td>
									<td
										class="px-2 text-right whitespace-nowrap"
										onclick={(e) => e.stopPropagation()}
									>
										<div class="inline-flex items-center gap-1">
											<button
												type="button"
												onclick={() => inspectInWellSection(cell)}
												title="Inspect this well & zone in Multi-Well Section"
												class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
											>
												Logs
											</button>
											<button
												type="button"
												onclick={() => jumpToSingleWell(cell)}
												title="Open this well & zone in Single-Well to fix"
												class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
											>
												{recommendedActionLabel(diag.recommended_action)}
											</button>
										</div>
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</div>
		</div>
	{/if}
</div>
