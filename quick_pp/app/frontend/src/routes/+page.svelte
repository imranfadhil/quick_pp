<script lang="ts">
	import { onMount, tick, untrack } from 'svelte';
	import { replaceState } from '$app/navigation';
	import { browser } from '$app/environment';
	import { PaneGroup, Pane, PaneResizer } from 'paneforge';
	import { setLayoutPresetHandler } from '$lib/state/layoutActions';
	import {
		buildExpandedSeedLayout,
		CENTER_MIN_PCT,
		COLLAPSED_EPSILON,
		computeLeftMinSize,
		computePresetLayout,
		computeReportDefaultLayout,
		detectMatchingPreset,
		getDefaultPresetForBucket,
		getLayoutBucket,
		LEFT_MAX_PCT,
		loadSavedPaneLayout,
		normalizeReportLayout,
		normalizeThreePaneLayout,
		REPORT_CENTER_MIN_PCT,
		RIGHT_MIN_PCT,
		savePaneLayout,
		type LayoutPresetKey,
		type PaneLayoutBucket
	} from '$lib/utils/paneLayout';

	import LogTrackCanvas from '$lib/components/workbench/LogTrackCanvas.svelte';
	import WellSectionCanvas from '$lib/components/workbench/wellSection/WellSectionCanvas.svelte';
	import CrossplotCanvas from '$lib/components/workbench/CrossplotCanvas.svelte';
	import CompactDataGrid, {
		type GridColumn
	} from '$lib/components/workbench/CompactDataGrid.svelte';
	import ParametersManagementPanel from '$lib/components/workbench/ParametersManagementPanel.svelte';
	import WorkflowBasisSummary from '$lib/components/workbench/WorkflowBasisSummary.svelte';
	import ReportPreviewCanvas from '$lib/components/workbench/ReportPreviewCanvas.svelte';

	import InspectorQaqc from '$lib/components/modules/InspectorQaqc.svelte';
	import InspectorAncillary from '$lib/components/modules/InspectorAncillary.svelte';
	import InspectorLithoPoro from '$lib/components/modules/InspectorLithoPoro.svelte';
	import InspectorPerm from '$lib/components/modules/InspectorPerm.svelte';
	import InspectorSaturation from '$lib/components/modules/InspectorSaturation.svelte';
	import InspectorScal from '$lib/components/modules/InspectorScal.svelte';
	import InspectorToc from '$lib/components/modules/InspectorToc.svelte';
	import InspectorResSum from '$lib/components/modules/InspectorResSum.svelte';
	import InspectorReport from '$lib/components/modules/InspectorReport.svelte';

	import MultiWellInventory from '$lib/components/modules/MultiWellInventory.svelte';
	import MultiWellQaqc from '$lib/components/modules/MultiWellQaqc.svelte';
	import MultiWellRockTyping from '$lib/components/modules/MultiWellRockTyping.svelte';
	import MultiWellPermTransform from '$lib/components/modules/MultiWellPermTransform.svelte';
	import MultiWellEvaluation from '$lib/components/modules/MultiWellEvaluation.svelte';
	import MultiWellSwirr from '$lib/components/modules/MultiWellSwirr.svelte';
	import MultiWellShf from '$lib/components/modules/MultiWellShf.svelte';
	import MultiWellRtClassifierTrainer from '$lib/components/modules/MultiWellRtClassifierTrainer.svelte';
	import MultiWellMlTrainer from '$lib/components/modules/MultiWellMlTrainer.svelte';
	import MultiWellFpt from '$lib/components/modules/MultiWellFpt.svelte';
	import FptPlotCanvas from '$lib/components/workbench/FptPlotCanvas.svelte';
	import MultiWellVolumetrics from '$lib/components/modules/MultiWellVolumetrics.svelte';
	import VolumetricsCanvas from '$lib/components/workbench/VolumetricsCanvas.svelte';
	import VolumetricsRightPanel from '$lib/components/workbench/VolumetricsRightPanel.svelte';
	import MultiWellCoreParityCanvas from '$lib/components/workbench/MultiWellCoreParityCanvas.svelte';
	import MultiWellCoverageCanvas from '$lib/components/workbench/MultiWellCoverageCanvas.svelte';
	import MultiWellKhParityCanvas from '$lib/components/workbench/MultiWellKhParityCanvas.svelte';
	import MultiWellKhParityRightPanel from '$lib/components/workbench/MultiWellKhParityRightPanel.svelte';
	import { fpt } from '$lib/state/fpt.svelte';

	import {
		workbench,
		type MultiWellStep,
		type SingleWellStep
	} from '$lib/state/workbench.svelte';
	import {
		projectData,
		normalizeScalMethod,
		SCAL_METHOD_LABEL
	} from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { currentSelection, moduleParams, selectionKey } from '$lib/state/moduleParams.svelte';
	import { projectParams, zoneSelectionKey } from '$lib/state/projectParams.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { isMeterZonalSummaryColumn } from '$lib/utils/depthUnits';
	import { isCrossplotAvailable } from '$lib/utils/crossplots';
	import { computeEnvCorrQcSummary } from '$lib/utils/envCorrQc';
	import { computeHcCorrQcSummary, resolveHcQcFiltrate } from '$lib/utils/hcCorrQc';
	import { effectiveHcHydrogenIndex } from '$lib/utils/hcFluid';
	import { computeDepthAlignmentQcSummary } from '$lib/utils/depthAlignmentQc';
	import { gammaLabel } from '$lib/utils/lithology';
	import { buildTempPressurePlot } from '$lib/utils/tempPressureProfile';
	import {
		scrollAffordance,
		type ScrollOverflowState
	} from '$lib/utils/scrollAffordance';

	let inspectorScrollState = $state<ScrollOverflowState>({
		canScrollTop: false,
		canScrollBottom: false,
		canScrollLeft: false,
		canScrollRight: false,
		scrollTarget: null
	});

	function scrollInspectorDown() {
		const el = inspectorScrollState.scrollTarget;
		if (!el) return;
		el.scrollBy({ top: Math.max(180, Math.round(el.clientHeight * 0.55)), behavior: 'smooth' });
	}

	// Remember the chosen view per family, including views set directly by inspector buttons.
	$effect(() => {
		const selected = workbench.crossplotTemplateOverride;
		if (selected !== 'auto') workbench.rememberCrossplotView(selected);
	});

	$effect(() => {
		const selected = workbench.crossplotTemplateOverride;
		if (selected !== 'auto' && !isCrossplotAvailable(selected, workbench.scope)) {
			workbench.crossplotTemplateOverride = 'auto';
		}
	});

	// Auto-restore saved single-well module parameters on exact zone / depth-interval match.
	// Re-applies only when the loaded well, the selection key, or the scope changes (not on every
	// config update) so unsaved edits are not overwritten by unrelated config writes.
	let lastParamsRestoreTrigger = '';
	$effect(() => {
		const gen = wellData.wellLoadGeneration;
		const loading = wellData.isLoading;
		const scope = workbench.scope;
		const key = selectionKey(currentSelection());
		if (loading || gen === 0 || scope !== 'single-well' || !workbench.wellId) return;
		const trigger = `${workbench.projectId}|${workbench.wellId}|${gen}|${key}`;
		if (trigger === lastParamsRestoreTrigger) return;
		lastParamsRestoreTrigger = trigger;
		untrack(() => moduleParams.applyForCurrentSelection(wellData.config));
	});

	// Auto-restore saved multi-well (project-level) parameters on exact zone-selection match.
	let lastProjectParamsRestoreTrigger = '';
	$effect(() => {
		const loadGen = projectParams.loadGeneration;
		const scope = workbench.scope;
		const key = zoneSelectionKey(workbench.selectedZones);
		if (loadGen === 0 || scope !== 'multi-well' || !workbench.projectId) return;
		const trigger = `${workbench.projectId}|${loadGen}|${key}`;
		if (trigger === lastProjectParamsRestoreTrigger) return;
		lastProjectParamsRestoreTrigger = trigger;
		untrack(() => projectData.applyProjectParamsForCurrentSelection());
	});

	// Keep SCAL Swirr & Leverett-J / Pc curve fits synchronized with active Well, Zone, and Depth filters, DRT method, and cutoffs
	let lastScalFilterKey = '';
	$effect(() => {
		const wellsKey = Array.from(projectData.selectedWellNames).sort().join(',');
		const zonesKey = zoneSelectionKey(workbench.selectedZones);
		const depthKey = workbench.depthFilter
			? `${workbench.depthFilter.min}:${workbench.depthFilter.max}`
			: 'all';
		const scopeKey = `${workbench.scope}:${workbench.wellId ?? ''}`;
		const drtKey = `${projectData.drtMethod}:${projectData.activeDrtCutoffs.join(',')}`;
		const hasSwirr = Boolean(projectData.swirrResult?.plugs?.length);
		if (!hasSwirr) return;
		const nextKey = `${scopeKey}|${wellsKey}|${zonesKey}|${depthKey}|${drtKey}`;
		if (nextKey === lastScalFilterKey) return;
		lastScalFilterKey = nextKey;
		untrack(() => {
			projectData.recomputeSwirrClientSide(!projectData.swirrManualRuleOverride);
		});
	});

	let initialized = $state(false);
	let isReportMode = $derived(
		(workbench.scope === 'single-well' && workbench.singleWellStep === 'report') ||
			(workbench.scope === 'multi-well' && workbench.multiWellStep === 'report')
	);
	let isFptMode = $derived(workbench.scope === 'multi-well' && workbench.multiWellStep === 'fpt');
	let isVolumetricsMode = $derived(
		workbench.scope === 'multi-well' && workbench.multiWellStep === 'volumetrics'
	);
	let isMwCoreParityMode = $derived(
		workbench.scope === 'multi-well' &&
			workbench.multiWellStep === 'qaqc' &&
			workbench.mwQaqcMode === 'core-parity'
	);
	let isMwKhParityMode = $derived(
		workbench.scope === 'multi-well' &&
			workbench.multiWellStep === 'qaqc' &&
			workbench.mwQaqcMode === 'kh-parity'
	);
	let isMwInventoryMode = $derived(
		workbench.scope === 'multi-well' && workbench.multiWellStep === 'inventory'
	);

	/** FPT grid: clicking a row selects the point on the Pressure vs TVDSS plots. SCAL grids: clicking a row spotlights that sample plug. */
	function handleRightGridRowClick(row: Record<string, any>) {
		if (isFptMode && typeof row?._id === 'number') {
			fpt.selectedIds = [row._id];
			return;
		}
		if (typeof row?._scalPlugId === 'string' && row._scalPlugId) {
			projectData.toggleFocusedScalPlug(row._scalPlugId);
		}
	}

	onMount(() => {
		const openRightCrossplot = () => {
			if (!isReportMode && workbench.rightPaneCollapsed) {
				rightPane?.expand();
			}
		};
		window.addEventListener('quickpp:open-right-crossplot', openRightCrossplot);
		return () => window.removeEventListener('quickpp:open-right-crossplot', openRightCrossplot);
	});

	onMount(async () => {
		const params = new URLSearchParams(window.location.search);
		const urlProj = params.get('project');
		const urlWell = params.get('well');
		const urlScope = params.get('scope');
		const urlStep = params.get('step');

		if (urlScope === 'multi-well' || urlScope === 'single-well') {
			workbench.scope = urlScope;
		}
		if (urlStep) {
			if (workbench.scope === 'multi-well') {
				workbench.multiWellStep = urlStep as MultiWellStep;
				workbench.collapseExpandedSectionWell();
			} else {
				workbench.singleWellStep = urlStep as SingleWellStep;
			}
		}

		const projects = await projectData.loadProjects();
		if (
			urlProj &&
			(projectData.error !== null ||
				projects.some((p) => String(p.project_id) === String(urlProj)))
		) {
			await projectData.selectProject(urlProj, urlWell);
		}
		initialized = true;
	});

	// Keep URL search parameters synchronized with active project, well, scope, and step
	$effect(() => {
		if (!browser || !initialized) return;
		const url = new URL(window.location.href);
		if (workbench.projectId) {
			url.searchParams.set('project', workbench.projectId);
		} else {
			url.searchParams.delete('project');
		}
		if (workbench.wellId) {
			url.searchParams.set('well', workbench.wellId);
		} else {
			url.searchParams.delete('well');
		}
		url.searchParams.set('scope', workbench.scope);
		url.searchParams.set(
			'step',
			workbench.scope === 'single-well' ? workbench.singleWellStep : workbench.multiWellStep
		);
		replaceState(url, {});
	});

	let totalSavedParamsCount = $derived(
		workbench.scope === 'multi-well'
			? Object.values(projectParams.savedCounts).reduce((a, b) => a + (b ?? 0), 0)
			: Object.values(moduleParams.savedCounts).reduce((a, b) => a + (b ?? 0), 0)
	);

	// Dynamic columns & rows for the Bottom-Right Quick Zonal / Context Data Grid
	let rightGridConfig = $derived.by(
		(): { title: string; columns: GridColumn[]; rows: Record<string, any>[] } => {
			if (
				(workbench.effectiveCrossplot === 'relperm' ||
					(workbench.effectiveCrossplot === 'swirr-fit' &&
						workbench.swirrCrossplotTab === 'relperm')) &&
				workbench.scalResult?.swofTable?.length
			) {
				return {
					title: 'Eclipse SWOF Simulation Deck Table',
					columns: [
						{ key: 'SW', label: 'Sw', unit: 'v/v', numeric: true, decimals: 4 },
						{ key: 'KRW', label: 'krw', unit: 'frac', numeric: true, decimals: 5 },
						{ key: 'KROW', label: 'krow', unit: 'frac', numeric: true, decimals: 5 },
						{ key: 'PCOW', label: 'Pcow', unit: 'psi', numeric: true, decimals: 3 }
					],
					rows: workbench.scalResult.swofTable
				};
			}

			if (workbench.scope === 'multi-well' && workbench.multiWellStep === 'fpt') {
				const res = fpt.result;
				const du = res?.units.depth ?? fpt.depthUnit;
				const pu = res?.units.pressure ?? fpt.pressureUnit;
				const edits = fpt.pointEdits;
				return {
					title: res
						? `Formation Pressure Points (${res.n_points} pts${fpt.pendingCount ? ` · ${fpt.pendingCount} unsaved` : ''})`
						: 'Formation Pressure Points — run Analyze',
					columns: [
						{ key: 'WELL', label: 'Well' },
						{ key: 'MD', label: 'MD', unit: 'm', numeric: true, decimals: 1 },
						{ key: 'TVDSS', label: 'TVDSS', unit: du, numeric: true, decimals: 1 },
						{
							key: 'PRESSURE',
							label: 'Pressure',
							unit: pu,
							numeric: true,
							decimals: 2
						},
						{ key: 'EXCESS', label: 'Excess', unit: pu, numeric: true, decimals: 2 },
						{
							key: 'MOBILITY',
							label: 'Mobility',
							unit: 'mD/cP',
							numeric: true,
							decimals: 2
						},
						{ key: 'FLUID', label: 'Fluid' },
						{ key: 'QC', label: 'QC' },
						{ key: 'REVIEW', label: 'Review' },
						{ key: 'FIT', label: 'In Fit' },
						{ key: 'ZONE', label: 'Zone' },
						{ key: 'REMARKS', label: 'Remarks' },
						{ key: 'QC_REASON', label: 'QC Reason' }
					],
					rows: (res?.points ?? []).map((p) => ({
						_id: p.id,
						WELL: p.well_name,
						MD: p.md,
						TVDSS: p.tvdss_display,
						PRESSURE: p.pressure_display,
						EXCESS: p.excess_pressure,
						MOBILITY: p.mobility,
						FLUID: `${p.fluid_type}${edits[String(p.id)]?.fluid_type ? ' *' : ''}`,
						QC: `${p.test_quality}${edits[String(p.id)]?.test_quality ? ' *' : ''}`,
						REVIEW: p.qc_review ? '⚠ Auto' : p.qc_source === 'manual' ? 'Reviewed' : '',
						FIT: p.used_in_fit ? '✓' : '',
						ZONE: p.zone || '—',
						REMARKS: [p.tvdss_source === 'missing' ? 'No TVDSS' : '', p.remarks || '']
							.filter(Boolean)
							.join(' · '),
						QC_REASON: p.qc_reason || ''
					}))
				};
			}

			if (
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'inventory' &&
				projectData.wells.length > 0
			) {
				const selZone = projectData.inventorySelectedZone;
				if (selZone) {
					return {
						title: `Formation Curve Coverage — ${selZone} (${projectData.wells.length} Wells)`,
						columns: [
							{ key: 'WELL', label: 'Well' },
							{
								key: 'TOP_DEPTH',
								label: 'Top',
								unit: 'm',
								numeric: true,
								decimals: 1
							},
							{
								key: 'BASE_DEPTH',
								label: 'Base',
								unit: 'm',
								numeric: true,
								decimals: 1
							},
							{ key: 'COMPUTED_STATUS', label: 'Eval Status' },
							{ key: 'COMPUTED_CURVES', label: 'Computed Curves Present' },
							{ key: 'MISSING_CURVES', label: 'Missing Computed' },
							{ key: 'RAW_CURVES', label: 'Base Logs' }
						],
						rows: projectData.wells.map((w) => {
							const topEntry = (w.formation_tops ?? []).find(
								(t) => t.name.trim().toLowerCase() === selZone.trim().toLowerCase()
							);
							const penetrated =
								topEntry !== undefined ||
								(w.zones ?? []).some(
									(z) => z.trim().toLowerCase() === selZone.trim().toLowerCase()
								);
							const zCurves = projectData.getWellZoneCurves(w, selZone) ?? [];
							const compAll = [
								'VCLAY',
								'PHIT',
								'PERM',
								'SWT',
								'ROCK_FLAG',
								'PERM_TRANS',
								'SHF'
							];
							const compPresent = compAll.filter((c) => zCurves.includes(c));
							const compMissing = compAll.filter((c) => !zCurves.includes(c));
							const rawPresent = ['TVD', 'GR', 'RT', 'NPHI', 'RHOB'].filter((c) =>
								zCurves.includes(c)
							);
							return {
								WELL: w.name,
								TOP_DEPTH: topEntry?.depth ?? null,
								BASE_DEPTH: topEntry?.base_depth ?? null,
								COMPUTED_STATUS: !penetrated
									? 'Not Penetrated'
									: compPresent.length >= 4
										? `Evaluated (${compPresent.length}/7)`
										: compPresent.length > 0
											? `Partial (${compPresent.length}/7)`
											: 'Raw Only (0/7)',
								COMPUTED_CURVES: penetrated ? compPresent.join(', ') || '—' : '—',
								MISSING_CURVES: penetrated ? compMissing.join(', ') || 'None' : '—',
								RAW_CURVES: penetrated ? rawPresent.join(', ') || '—' : '—'
							};
						})
					};
				}

				return {
					title: `Field Well, Core (RCA & SCAL), Tops & Ancillary Inventory (${projectData.wells.length} Wells)`,
					columns: [
						{ key: 'WELL', label: 'Well' },
						{ key: 'TVD', label: 'TVD' },
						{ key: 'MIN_DEPTH', label: 'Top', unit: 'm', numeric: true, decimals: 1 },
						{
							key: 'MAX_DEPTH',
							label: 'Bottom',
							unit: 'm',
							numeric: true,
							decimals: 1
						},
						{ key: 'ROWS', label: 'Rows', numeric: true, decimals: 0 },
						{ key: 'CURVES', label: 'Curves', numeric: true, decimals: 0 },
						{ key: 'RCA_PLUGS', label: 'RCA Plugs', numeric: true, decimals: 0 },
						{ key: 'CORE_PCT', label: 'Core %', unit: '%', numeric: true, decimals: 1 },
						{ key: 'SCAL_PC', label: 'SCAL Pc Pts', numeric: true, decimals: 0 },
						{ key: 'SCAL_PLUGS', label: 'SCAL Plugs', numeric: true, decimals: 0 },
						{ key: 'TOPS', label: 'Tops', numeric: true, decimals: 0 },
						{ key: 'EVAL_ZONES', label: 'Eval Zones' },
						{ key: 'ZONES', label: 'Formations / Zones' },
						{ key: 'CONTACTS', label: 'Fluid Contacts' },
						{ key: 'PERFS', label: 'Perforations' },
						{ key: 'PRESSURE', label: 'Pressure Pts', numeric: true, decimals: 0 },
						{ key: 'SURVEY', label: 'Survey Stns', numeric: true, decimals: 0 }
					],
					rows: projectData.wells.map((w) => {
						const wZones = w.zones ?? [];
						const evalCnt = wZones.filter(
							(z) => projectData.getWellZoneComputedCurves(w, z).length > 0
						).length;
						return {
							WELL: w.name,
							TVD:
								(w.survey_count ?? 0) >= 2
									? `Survey (${w.survey_count})`
									: projectData.wellHasTvd(w)
										? 'Curve'
										: 'No TVD',
							MIN_DEPTH: w.min_depth,
							MAX_DEPTH: w.max_depth,
							ROWS: w.depth_count ?? w.row_count ?? 0,
							CURVES: (w.curves ?? w.available_curves ?? []).length,
							RCA_PLUGS: w.core_sample_count ?? w.core_samples_count ?? 0,
							CORE_PCT: w.core_availability_pct ?? 0,
							SCAL_PC: w.scal_pc_count ?? 0,
							SCAL_PLUGS: w.scal_sample_count ?? 0,
							TOPS: w.formation_top_count ?? w.formation_tops_count ?? wZones.length,
							EVAL_ZONES: wZones.length > 0 ? `${evalCnt}/${wZones.length}` : '—',
							ZONES: wZones.join(', ') || '—',
							CONTACTS:
								(w.fluid_contacts ?? []).length > 0
									? (w.fluid_contacts ?? [])
											.map(
												(c) =>
													`${c.type}${c.depth !== null ? ` @ ${c.depth}m` : ''}`
											)
											.join(', ')
									: (w.fluid_contact_count ?? 0) > 0
										? String(w.fluid_contact_count)
										: '—',
							PERFS:
								(w.perforations ?? []).length > 0
									? (w.perforations ?? [])
											.map(
												(p) =>
													`${p.name}${p.top !== null && p.bottom !== null ? ` ${p.top}–${p.bottom}m` : ''}`
											)
											.join(', ')
									: (w.perforation_count ?? 0) > 0
										? String(w.perforation_count)
										: '—',
							PRESSURE: w.pressure_test_count ?? w.pressure_tests_count ?? 0,
							SURVEY: w.survey_count ?? 0
						};
					})
				};
			}

			if (
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'qaqc' &&
				workbench.mwQaqcMode === 'core-parity' &&
				projectData.multiWellCoreParityResult?.cells?.length
			) {
				const cpRes = projectData.multiWellCoreParityResult;
				const cols: GridColumn[] = [
					{ key: 'WELL_NAME', label: 'Well' },
					{ key: 'ZONE', label: 'Zone' },
					{ key: 'COUNT', label: 'n', numeric: true, decimals: 0 },
					{ key: 'BIAS', label: 'Bias', unit: 'v/v', numeric: true, decimals: 3 },
					{ key: 'RMSE', label: 'RMSE', unit: 'v/v', numeric: true, decimals: 3 },
					{ key: 'CCC', label: 'CCC', numeric: true, decimals: 2 },
					{ key: 'WITHIN_2PU', label: '±2 pu', unit: '%', numeric: true, decimals: 0 },
					{ key: 'LAG_M', label: 'Best Lag', unit: 'm', numeric: true, decimals: 2 },
					{ key: 'STATUS', label: 'Status' },
					{ key: 'DIAGNOSIS', label: 'Diagnosis' }
				];
				return {
					title: `Field Core Parity Scorecard (${cpRes.poro_curve} × CPORE)`,
					columns: cols,
					rows: cpRes.cells.map((c) => ({
						WELL_NAME: c.well_name,
						ZONE: c.zone,
						COUNT: c.poro.count,
						BIAS: c.poro.bias,
						RMSE: c.poro.rmse,
						CCC: c.poro.ccc,
						WITHIN_2PU: c.poro.within_2pu_pct,
						LAG_M: c.lag?.evaluated ? c.lag.best_lag_m : null,
						STATUS: c.diagnosis.status,
						DIAGNOSIS: c.diagnosis.diagnosis_label
					}))
				};
			}

			if (
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'qaqc' &&
				projectData.multiWellQaqcResult?.group_stats?.length
			) {
				const qaqc = projectData.multiWellQaqcResult;
				const cols: GridColumn[] = [
					{ key: 'WELL_NAME', label: 'Well' },
					{ key: 'ZONE', label: 'Zone' },
					{ key: 'COUNT', label: 'Count', numeric: true, decimals: 0 },
					{ key: 'BADHOLE_PCT', label: 'Bad %', unit: '%', numeric: true, decimals: 1 },
					{ key: 'MIN', label: 'Min', numeric: true, decimals: 2 },
					{ key: 'P10', label: 'P10', numeric: true, decimals: 2 },
					{ key: 'P50', label: 'P50', numeric: true, decimals: 2 },
					{ key: 'MEAN', label: 'Mean', numeric: true, decimals: 2 },
					{ key: 'P90', label: 'P90', numeric: true, decimals: 2 },
					{ key: 'MAX', label: 'Max', numeric: true, decimals: 2 },
					...(qaqc.norm_curve
						? [{ key: 'NORM_P50', label: 'Norm P50', numeric: true, decimals: 2 }]
						: []),
					{ key: 'DRIFT', label: 'Drift Δ', numeric: true, decimals: 2 },
					{ key: 'STATUS', label: 'Status' }
				];
				return {
					title: `Multi-Well ${qaqc.active_curve} Distribution Summary (${qaqc.group_by.toUpperCase()})`,
					columns: cols,
					rows: qaqc.group_stats
				};
			}

			const activeScalGridResult =
				workbench.multiWellStep === 'swirr-corr'
					? (projectData.scalFitResult ??
						(projectData.shfResult?.calibration_source !== 'pseudo_j'
							? projectData.shfResult
							: null))
					: projectData.shfResult;
			if (
				workbench.scope === 'multi-well' &&
				((workbench.multiWellStep === 'swirr-corr' &&
					workbench.swirrCrossplotTab === 'scal-fit') ||
					workbench.multiWellStep === 'shf') &&
				activeScalGridResult?.scal_data?.pc?.length
			) {
				const scal = activeScalGridResult.scal_data;
				const plugMeta = new Map<string, { depth: number; zone: string }>();
				for (const p of projectData.swirrResult?.plugs ?? []) {
					const pid = projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample);
					plugMeta.set(pid, {
						depth: p.depth ?? 0,
						zone: projectData.resolveScalSampleZone(p.well, p.depth, p.zone)
					});
				}
				const focusedPid = projectData.focusedScalPlugId
					? projectData.normalizeScalPlugId(projectData.focusedScalPlugId)
					: null;
				const rtFilter = projectData.scalFilterRockType;
				const rows = scal.pc
					.map((pcVal, i) => {
						const wn = scal.well_names?.[i] ?? '';
						const sname = scal.samples?.[i] ?? '';
						const pid = projectData.normalizeScalPlugId(scal.plug_ids?.[i], wn, sname);
						const meta = plugMeta.get(pid);
						const d = scal.depths?.[i] ?? meta?.depth ?? null;
						const zn = projectData.resolveScalSampleZone(
							wn,
							d,
							scal.zones?.[i] ?? meta?.zone
						);
						const rf = scal.rock_flags?.[i] ?? null;
						const isExcl = Boolean(scal.excluded?.[i]);
						const isFocused = focusedPid === pid;
						return {
							_scalPlugId: pid,
							Well: wn,
							Sample: isFocused ? `★ ${sname}` : sname,
							ZONE: zn,
							DEPTH: d,
							ROCK_FLAG: rf,
							PC: pcVal,
							SW: scal.sw?.[i] ?? null,
							SWIRR_CALC: scal.swirr_calc?.[i] ?? null,
							SWN: scal.swn?.[i] ?? null,
							J: scal.j?.[i] ?? null,
							H: scal.h?.[i] ?? null,
							PHIT: scal.phit?.[i] ?? null,
							PERM: scal.perm?.[i] ?? null,
							STATUS: isExcl ? 'Excluded' : isFocused ? 'Focused' : 'Active'
						};
					})
					.filter((r) => {
						if (!projectData.isScalItemInActiveFilter(r.Well, r.DEPTH, r.ZONE))
							return false;
						if (rtFilter !== 'all' && r.ROCK_FLAG !== rtFilter) return false;
						if (focusedPid && r._scalPlugId !== focusedPid) return false;
						return true;
					});
				return {
					title: focusedPid
						? `SCAL Capillary Pressure & Leverett-J — Sample ${focusedPid.replace('::', ' · ')} (click row to clear focus)`
						: 'Multi-Well SCAL Capillary Pressure & Leverett-J Table (click row to spotlight sample)',
					columns: [
						{ key: 'Well', label: 'Well' },
						{ key: 'Sample', label: 'Sample' },
						{ key: 'ZONE', label: 'Zone' },
						{ key: 'DEPTH', label: 'Depth', unit: 'm', numeric: true, decimals: 1 },
						{ key: 'ROCK_FLAG', label: 'RT', numeric: true, decimals: 0 },
						{ key: 'PC', label: 'Pc', unit: 'psi', numeric: true, decimals: 2 },
						{ key: 'SW', label: 'Sw', unit: 'v/v', numeric: true, decimals: 3 },
						{
							key: 'SWIRR_CALC',
							label: 'Swirr',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{ key: 'SWN', label: 'Swn', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: 'J', label: 'J', numeric: true, decimals: 3 },
						{ key: 'H', label: 'Height', unit: 'm', numeric: true, decimals: 1 },
						{ key: 'PHIT', label: 'CPORE', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: 'PERM', label: 'CPERM', unit: 'mD', numeric: true, decimals: 2 },
						{ key: 'STATUS', label: 'Status' }
					],
					rows
				};
			}

			if (
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'swirr-corr' &&
				projectData.swirrResult?.plugs?.length
			) {
				const focusedPid = projectData.focusedScalPlugId
					? projectData.normalizeScalPlugId(projectData.focusedScalPlugId)
					: null;
				const rtFilter = projectData.scalFilterRockType;
				const plugs = projectData.swirrResult.plugs.filter((p) => {
					if (p.in_group === false) return false;
					const zn = projectData.resolveScalSampleZone(p.well, p.depth, p.zone);
					if (!projectData.isScalItemInActiveFilter(p.well, p.depth, zn)) return false;
					if (rtFilter !== 'all' && (p.rt ?? 1) !== rtFilter) return false;
					return true;
				});
				return {
					title: `Multi-Well SCAL Plug Swirr Summary (Ref Pc=${projectData.swirrConfig.referencePcPsi} psi | Methods: ${(projectData.swirrConfig.methods ?? []).length ? (projectData.swirrConfig.methods ?? []).map((m) => SCAL_METHOD_LABEL[m]).join('+') : 'All'} | Cycles: ${(projectData.swirrConfig.cycles ?? []).length ? (projectData.swirrConfig.cycles ?? []).join('+') : 'All'} | n=${plugs.filter((p) => p.included).length}/${plugs.length} in filter — click row to spotlight)`,
					columns: [
						{ key: 'WELL', label: 'Well' },
						{ key: 'SAMPLE', label: 'Sample' },
						{ key: 'ZONE', label: 'Zone' },
						{ key: 'DEPTH', label: 'Depth', unit: 'm', numeric: true, decimals: 1 },
						{ key: 'RT', label: 'RT', numeric: true, decimals: 0 },
						{ key: 'CPORE', label: 'CPORE', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: 'CPERM', label: 'CPERM', unit: 'mD', numeric: true, decimals: 2 },
						{ key: 'RQI', label: 'RQI', unit: 'μm', numeric: true, decimals: 3 },
						{ key: 'FZI', label: 'FZI', unit: 'μm', numeric: true, decimals: 2 },
						{ key: 'MAX_PC', label: 'Max Pc', unit: 'psi', numeric: true, decimals: 1 },
						{ key: 'METHOD', label: 'Method' },
						{ key: 'CYCLE', label: 'Cycle' },
						{ key: 'EXP_TYPE', label: 'Raw Type' },
						{ key: 'FLUID', label: 'Lab Fluid' },
						{
							key: 'SW_AT_MAX_PC',
							label: 'Sw @ Max Pc',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'EXTRACTED_SWIRR',
							label: 'Swirr (Lab)',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'MODELED_SWIRR',
							label: 'Modeled Swirr',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'RESIDUAL',
							label: 'Residual',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{ key: 'STATUS', label: 'Status' },
						{ key: 'QC_FLAGS', label: 'QC Flags' }
					],
					rows: plugs.map((p) => {
						const pid = projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample);
						const isFocused = focusedPid === pid;
						return {
							_scalPlugId: pid,
							WELL: p.well,
							SAMPLE: isFocused ? `★ ${p.sample}` : p.sample,
							ZONE: projectData.resolveScalSampleZone(p.well, p.depth, p.zone),
							DEPTH: p.depth,
							RT: p.rt,
							CPORE: p.cpore,
							CPERM: p.cperm,
							RQI: p.rqi,
							FZI:
								p.fzi ??
								(p.cpore && p.cperm
									? Number(
											(
												(0.0314 * Math.sqrt(p.cperm / p.cpore)) /
												(p.cpore / (1 - p.cpore))
											).toFixed(2)
										)
									: null),
							MAX_PC: p.max_pc,
							METHOD: SCAL_METHOD_LABEL[p.method ?? normalizeScalMethod(p.experiment_type)],
							CYCLE: p.cycle ?? 'drainage',
							EXP_TYPE: (p.experiment_type || 'porous_plate').toUpperCase(),
							FLUID: p.fluid_system ?? '',
							SW_AT_MAX_PC: p.sw_at_max_pc,
							EXTRACTED_SWIRR: p.extracted_swirr,
							MODELED_SWIRR: p.modeled_swirr,
							RESIDUAL: p.residual,
							STATUS: isFocused
								? 'Focused'
								: p.included
									? 'Included'
									: !p.valid_pc
										? 'Low Pc (< Ref)'
										: 'Excluded',
							QC_FLAGS: (p.qc_flags ?? []).join(', ')
						};
					})
				};
			}

			if (
				workbench.scope === 'multi-well' &&
				(workbench.multiWellStep === 'rt-classifier' ||
					workbench.multiWellStep === 'rock-typing') &&
				projectData.rockTypingResult?.diagnostics?.classifier?.class_metrics?.length
			) {
				const clf = projectData.rockTypingResult.diagnostics.classifier;
				const compRows: Array<Record<string, any>> = clf.comparison?.per_drt ?? [];
				const compByDrt = new Map<number, Record<string, any>>(
					compRows.map((r: any) => [Number(r.drt), r])
				);
				return {
					title: `Rock Type Classifier Per-DRT Validation & Propagation Metrics (Acc=${(Number(clf.metrics?.accuracy ?? 0) * 100).toFixed(1)}%, F1=${Number(clf.metrics?.f1_weighted ?? 0).toFixed(3)}, κ=${Number(clf.metrics?.cohen_kappa ?? 0).toFixed(3)})`,
					columns: [
						{ key: 'DRT', label: 'Group' },
						{ key: 'PRECISION', label: 'Precision', numeric: true, decimals: 3 },
						{ key: 'RECALL', label: 'Recall', numeric: true, decimals: 3 },
						{ key: 'F1', label: 'F1 Score', numeric: true, decimals: 3 },
						{ key: 'SUPPORT', label: 'Val Support', numeric: true, decimals: 0 },
						{ key: 'CUTOFF_PTS', label: 'Cutoff Pts', numeric: true, decimals: 0 },
						{ key: 'ML_PTS', label: 'ML Pred Pts', numeric: true, decimals: 0 },
						{ key: 'HYBRID_PTS', label: 'Cut+ML Pts', numeric: true, decimals: 0 }
					],
					rows: (clf.class_metrics ?? []).map((cm: any) => {
						const cr = compByDrt.get(Number(cm.drt));
						return {
							DRT: `DRT ${cm.drt}`,
							PRECISION: cm.precision,
							RECALL: cm.recall,
							F1: cm.f1,
							SUPPORT: cm.support,
							CUTOFF_PTS: cr?.cutoff_count ?? null,
							ML_PTS: cr?.ml_count ?? null,
							HYBRID_PTS: cr?.hybrid_count ?? null
						};
					})
				};
			}

			if (
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'ml-training' &&
				projectData.mlTrainingResult?.parity_rows?.length
			) {
				return {
					title: 'Held-Out Validation Parity & Conformal P10–P90 Bounds',
					columns: [
						{ key: 'WELL_NAME', label: 'Well' },
						{ key: 'DEPTH', label: 'Depth', unit: 'm', numeric: true, decimals: 1 },
						{
							key: 'PHIT_TRUE',
							label: 'Φ True',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'PHIT_PRED',
							label: 'Φ Pred',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'PHIT_P10',
							label: 'Φ P10',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'PHIT_P90',
							label: 'Φ P90',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'SWT_TRUE',
							label: 'Sw True',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'SWT_PRED',
							label: 'Sw Pred',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{ key: 'LOG_PERM_TRUE', label: 'logK True', numeric: true, decimals: 2 },
						{ key: 'LOG_PERM_PRED', label: 'logK Pred', numeric: true, decimals: 2 }
					],
					rows: projectData.mlTrainingResult.parity_rows
				};
			}

			if (
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'volumetrics' &&
				projectData.volumetricResult?.zonal_summary?.length
			) {
				const vr = projectData.volumetricResult;
				const isOil = workbench.multiWellVolumetrics.fluidMetric === 'oil';
				return {
					title: `Zonal Volumetric Breakdown (${isOil ? 'STOIIP MMbbl' : 'GIIP Bcf'})`,
					columns: [
						{ key: 'zone', label: 'Formation' },
						{ key: 'well_count', label: 'Wells', numeric: true, decimals: 0 },
						{
							key: 'mean_net_pay',
							label: 'Net Pay',
							unit: 'm',
							numeric: true,
							decimals: 1
						},
						{ key: 'ntg_pay', label: 'NTG', unit: 'v/v', numeric: true, decimals: 2 },
						{ key: 'mean_phie', label: 'Φe', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: 'mean_sw', label: 'Sw', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: 'mean_hcpt', label: 'HCPT', unit: 'm', numeric: true, decimals: 2 },
						...(isOil
							? [
									{
										key: 'p90_vol',
										label: '1P (P90)',
										unit: 'MMbbl',
										numeric: true,
										decimals: 2
									},
									{
										key: 'p50_vol',
										label: '2P (P50)',
										unit: 'MMbbl',
										numeric: true,
										decimals: 2
									},
									{
										key: 'p10_vol',
										label: '3P (P10)',
										unit: 'MMbbl',
										numeric: true,
										decimals: 2
									},
									{
										key: 'rec_vol',
										label: 'Rec Oil',
										unit: 'MMbbl',
										numeric: true,
										decimals: 2
									}
								]
							: [
									{
										key: 'p90_vol',
										label: '1P (P90)',
										unit: 'Bcf',
										numeric: true,
										decimals: 2
									},
									{
										key: 'p50_vol',
										label: '2P (P50)',
										unit: 'Bcf',
										numeric: true,
										decimals: 2
									},
									{
										key: 'p10_vol',
										label: '3P (P10)',
										unit: 'Bcf',
										numeric: true,
										decimals: 2
									},
									{
										key: 'rec_vol',
										label: 'Rec Gas',
										unit: 'Bcf',
										numeric: true,
										decimals: 2
									}
								])
					],
					rows: vr.zonal_summary.map((z) => ({
						zone: z.zone,
						well_count: z.well_count,
						mean_net_pay: z.mean_net_pay,
						ntg_pay: z.ntg_pay,
						mean_phie: z.mean_phie,
						mean_sw: z.mean_sw,
						mean_hcpt: z.mean_hcpt,
						p90_vol: isOil ? z.stoiip?.p90 : z.giip?.p90,
						p50_vol: isOil ? z.stoiip?.p50 : z.giip?.p50,
						p10_vol: isOil ? z.stoiip?.p10 : z.giip?.p10,
						rec_vol: isOil ? z.rec_oil?.p50 : z.rec_gas?.p50
					}))
				};
			}

			if (workbench.effectiveCrossplot === 'temp-pressure') {
				const tp = buildTempPressurePlot({
					curves: wellData.curves,
					depthsMeters: wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
					indices: wellData.visibleIndices,
					depthUnit: depthDisplay.unit,
					tempUnit: workbench.tempPlotUnit,
					presUnit: workbench.presPlotUnit,
					envParams: workbench.envCorrParams,
					header: wellData.header,
					config: wellData.config,
					survey: wellData.survey,
					pressureTests: wellData.pressureTests,
					tops: wellData.tops,
					holeSections: wellData.holeSections
				}).summary;
				if (tp.tableKind === 'mdt') {
					const pDec = workbench.presPlotUnit === 'MPa' ? 2 : 1;
					return {
						title: tp.tableTitle,
						columns: [
							{
								key: 'TVDSS',
								label: 'TVDSS',
								unit: depthDisplay.unit,
								numeric: true,
								decimals: 1
							},
							{
								key: 'MD',
								label: 'MD',
								unit: depthDisplay.unit,
								numeric: true,
								decimals: 1
							},
							{
								key: 'P_TEST',
								label: 'P_test',
								unit: tp.presUnitLabel,
								numeric: true,
								decimals: pDec
							},
							{
								key: 'P_HYDRO',
								label: 'P_hydro',
								unit: tp.presUnitLabel,
								numeric: true,
								decimals: pDec
							},
							{
								key: 'EXCESS_DP',
								label: 'Excess ΔP',
								unit: tp.presUnitLabel,
								numeric: true,
								decimals: pDec
							},
							{
								key: 'MUD_OB',
								label: 'Mud ΔP',
								unit: tp.presUnitLabel,
								numeric: true,
								decimals: pDec
							},
							{ key: 'EMW_PPG', label: 'EMW', unit: 'ppg', numeric: true, decimals: 2 },
							{
								key: 'MOBILITY',
								label: 'Mobility',
								unit: 'mD/cP',
								numeric: true,
								decimals: 1
							},
							{
								key: 'TEMP',
								label: 'Temp',
								unit: tp.tempUnitLabel,
								numeric: true,
								decimals: 1
							},
							{ key: 'FLUID', label: 'Fluid' },
							{ key: 'QC', label: 'QC' },
							{ key: 'REMARKS', label: 'Remarks' }
						],
						rows: tp.tableRows
					};
				}
				if (tp.tableRows.length > 0) {
					const pDec = workbench.presPlotUnit === 'MPa' ? 2 : 0;
					return {
						title: tp.tableTitle,
						columns: [
							{ key: 'HORIZON', label: 'Horizon / Zone' },
							{
								key: 'TVDSS',
								label: 'TVDSS',
								unit: depthDisplay.unit,
								numeric: true,
								decimals: 1
							},
							{
								key: 'MD',
								label: 'MD',
								unit: depthDisplay.unit,
								numeric: true,
								decimals: 1
							},
							{
								key: 'TEMP',
								label: 'Modeled T',
								unit: tp.tempUnitLabel,
								numeric: true,
								decimals: 1
							},
							{
								key: 'P_HYDRO',
								label: 'Hydrostatic P',
								unit: tp.presUnitLabel,
								numeric: true,
								decimals: pDec
							},
							{
								key: 'P_MUD',
								label: 'Mud Column P',
								unit: tp.presUnitLabel,
								numeric: true,
								decimals: pDec
							},
							{
								key: 'OVERBALANCE',
								label: 'Overbalance ΔP',
								unit: tp.presUnitLabel,
								numeric: true,
								decimals: pDec
							}
						],
						rows: tp.tableRows
					};
				}
			}

			if (workbench.effectiveCrossplot === 'depth-alignment-qc') {
				const da = computeDepthAlignmentQcSummary({
					curves: wellData.curves,
					depthsMeters: wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
					indices: wellData.visibleIndices,
					depthUnit: depthDisplay.unit,
					referenceCurve: workbench.depthAlignParams.referenceCurve,
					maxShiftM: workbench.depthAlignParams.maxShiftM,
					excludeBadhole: workbench.depthAlignParams.excludeBadhole
				});
				if (da.rows.length > 0) {
					return {
						title: `Inter-Log Depth Alignment QC vs ${da.referenceCurve} (n=${da.totalSamples} | Off-Depth: ${da.offDepthCount}, Minor: ${da.minorCount})`,
						columns: [
							{ key: 'CURVE', label: 'Curve' },
							{ key: 'SAMPLES', label: 'Samples', numeric: true, decimals: 0 },
							{
								key: 'SHIFT_DISPLAY',
								label: 'Bulk Δz (+Down)',
								unit: depthDisplay.unit,
								numeric: true,
								decimals: 3
							},
							{
								key: 'SHIFT_SAMPLES',
								label: 'Shift',
								unit: 'samp',
								numeric: true,
								decimals: 2
							},
							{
								key: 'P95_DRIFT_DISPLAY',
								label: 'P95 |Drift|',
								unit: depthDisplay.unit,
								numeric: true,
								decimals: 3
							},
							{ key: 'PEAK_CORR', label: 'Peak NCC', numeric: true, decimals: 3 },
							{ key: 'ZERO_CORR', label: 'Zero-Lag NCC', numeric: true, decimals: 3 },
							{ key: 'CONFIDENCE', label: 'Conf', numeric: true, decimals: 3 },
							{ key: 'STATUS', label: 'Status' }
						],
						rows: da.rows
					};
				}
			}

			if (workbench.effectiveCrossplot === 'env-corr-qc') {
				const eq = computeEnvCorrQcSummary(
					wellData.curves,
					wellData.visibleIndices,
					workbench.envCorrParams
				);
				if (workbench.envQcViewMode === 'invasion' && eq.totalSamples > 0) {
					const n = eq.totalSamples;
					const inv = eq.invasion;
					const unclassPct = Math.max(
						0,
						Number(
							(100 - inv.hcLikePct - inv.waterLikePct - inv.tightPct - inv.anomalousPct).toFixed(1)
						)
					);
					return {
						title: `Invasion Profile Classification (n=${n} | Invaded ${eq.invadedPct}%, Median di=${inv.medianDiIn ?? '—'} in)`,
						columns: [
							{ key: 'REGIME', label: 'Invasion Regime' },
							{ key: 'SHARE_PCT', label: 'Share', unit: '%', numeric: true, decimals: 1 },
							{ key: 'SAMPLES', label: 'Samples', numeric: true, decimals: 0 },
							{ key: 'INTERPRETATION', label: 'Petrophysical Meaning' }
						],
						rows: [
							{
								REGIME: 'HC-like (Code 2)',
								SHARE_PCT: inv.hcLikePct,
								SAMPLES: Math.round((inv.hcLikePct * n) / 100),
								INTERPRETATION: 'Observed Rxo/Rt < Rmf/Rw — movable hydrocarbon flushed by mud filtrate'
							},
							{
								REGIME: 'Water-like (Code 1)',
								SHARE_PCT: inv.waterLikePct,
								SAMPLES: Math.round((inv.waterLikePct * n) / 100),
								INTERPRETATION: 'Observed Rxo/Rt ≈ Rmf/Rw — 100% water-bearing permeable zone'
							},
							{
								REGIME: 'Tight / No Invasion (Code 4)',
								SHARE_PCT: inv.tightPct,
								SAMPLES: Math.round((inv.tightPct * n) / 100),
								INTERPRETATION: 'Rxo ≈ Rt despite Rmf/Rw contrast — tight or impermeable interval'
							},
							{
								REGIME: 'Anomalous Contrast (Code 3)',
								SHARE_PCT: inv.anomalousPct,
								SAMPLES: Math.round((inv.anomalousPct * n) / 100),
								INTERPRETATION: 'Rxo/Rt exceeds Rmf/Rw — check run depth alignment or shoulder beds'
							},
							{
								REGIME: 'Uninformative / OBM (Code 0)',
								SHARE_PCT: unclassPct,
								SAMPLES: Math.round((unclassPct * n) / 100),
								INTERPRETATION: 'Negligible Rmf/Rw contrast, OBM/SBM mud, or non-invertible curve set'
							}
						]
					};
				}
				if (eq.rows.length > 0) {
					return {
						title: `Borehole Env Correction QC Summary (n=${eq.totalSamples} | Washout ${eq.washoutPct}%, |DRHO|>0.15 ${eq.drhoHighPct}%)`,
						columns: [
							{ key: 'CURVE', label: 'Curve' },
							{ key: 'SAMPLES', label: 'Samples', numeric: true, decimals: 0 },
							{
								key: 'GOOD_PCT',
								label: 'Unchanged',
								unit: '%',
								numeric: true,
								decimals: 1
							},
							{
								key: 'CORRECTED_PCT',
								label: 'Corr.',
								unit: '%',
								numeric: true,
								decimals: 1
							},
							{
								key: 'UNRELIABLE_PCT',
								label: 'Unrel.',
								unit: '%',
								numeric: true,
								decimals: 1
							},
							{ key: 'MEAN_CONF', label: 'Mean Conf', numeric: true, decimals: 3 },
							{ key: 'MEAN_DELTA', label: 'Mean Δ', numeric: true, decimals: 4 },
							{ key: 'P95_ABS_DELTA', label: 'P95 |Δ|', numeric: true, decimals: 4 },
							{ key: 'MEAN_SIGMA', label: 'Mean σ', numeric: true, decimals: 4 },
							{ key: 'UNIT', label: 'Unit' },
							{ key: 'DOMINANT_REASON', label: 'Dominant Flag' }
						],
						rows: eq.rows
					};
				}
			}

			if (workbench.effectiveCrossplot === 'hc-corr-qc') {
				const lp = workbench.lithoParams;
				const filt = resolveHcQcFiltrate(
					wellData.holeSections,
					wellData.header,
					workbench.envCorrParams,
					lp.rhoWater
				);
				const hq = computeHcCorrQcSummary(
					wellData.curves,
					wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
					wellData.visibleIndices,
					{
						logCorrectionMode: lp.logCorrectionMode,
						hcCorrectionMethod: lp.hcCorrectionMethod,
						hcFluidMode: lp.hcFluidMode,
						model: lp.model,
						drySandNphi: lp.drySandNphi,
						drySandRhob: lp.drySandRhob,
						drySiltNphi: lp.drySiltNphi,
						drySiltRhob: lp.drySiltRhob,
						dryClayNphi: lp.dryClayNphi,
						dryClayRhob: lp.dryClayRhob,
						fluidNphi: lp.fluidNphi,
						fluidRhob: lp.fluidRhob,
						rhoWater: lp.rhoWater,
						rhoHc: lp.rhoHc,
						hiHc: effectiveHcHydrogenIndex(lp),
						hcShaleCutoff: lp.hcShaleCutoff ?? 0.5,
						hcMaxShc: lp.hcMaxShc ?? 0.85,
						enableCoalFlagging: lp.enableCoalFlagging,
						coalRhobMax: lp.coalRhobMax,
						coalNphiMin: lp.coalNphiMin,
						useEnvCorrected: workbench.envCorrParams.useEnvCorrected,
						confidenceWeighting: workbench.envCorrParams.confidenceWeighting,
						useImputedLogs: lp.useImputedLogs,
						useNormalizedLogs: lp.useNormalizedLogs,
						useRawOriLogs: !lp.useEditedLogs,
						useApparentElecDensity: lp.hcUseApparentDensity,
						hcFluidType: lp.hcFluidType ?? 'auto',
						useFiltrateInCrossplot: lp.hcUseFiltrateInCrossplot ?? true,
						porosityMethod: lp.porosityMethod,
						fluidDensityMode: lp.fluidDensityMode,
						mudType: filt.mudType,
						mudFiltrateDensity: filt.mudFiltrateDensity,
						mudFiltrateSalinity: filt.mudFiltrateSalinity
					},
					wellData.coreSamples
				);
				if (hq.totalSamples > 0) {
					const angleSuffix =
						hq.meanEffAngleDeg !== null ? ` | θ=${hq.meanEffAngleDeg.toFixed(1)}°` : '';
					const coreSuffix =
						hq.coreCount > 0 && hq.coreRmseRaw !== null && hq.coreRmseHc !== null
							? ` | Core RMSE ${hq.coreRmseRaw.toFixed(3)}→${hq.coreRmseHc.toFixed(3)}`
							: '';
					if (workbench.hcQcSummaryTab === 'regimes') {
						return {
							title: `NPHI–RHOB ${hq.activeMode === 'den' ? 'Density' : 'HC'} Correction QC Regimes (n=${hq.totalSamples} | ${hq.methodLabel} | QC ${hq.passCount}/${hq.assertions.length} Pass${coreSuffix})`,
							columns: [
								{ key: 'REGIME', label: 'Regime' },
								{ key: 'SAMPLES', label: 'Samples', numeric: true, decimals: 0 },
								{ key: 'SHARE_PCT', label: 'Share', unit: '%', numeric: true, decimals: 1 },
								{ key: 'MEAN_DNPHI', label: 'Mean ΔNPHI', unit: 'v/v', numeric: true, decimals: 4 },
								{ key: 'MEAN_DRHOB', label: 'Mean ΔRHOB', unit: 'g/cc', numeric: true, decimals: 4 },
								{ key: 'MEAN_DPHIT', label: 'Mean ΔPHIT', unit: 'v/v', numeric: true, decimals: 4 },
								{ key: 'MEAN_SHI', label: 'Mean S_hi', numeric: true, decimals: 3 },
								{ key: 'STATUS', label: 'QC' },
								{ key: 'DETAIL', label: 'Diagnostic Summary' }
							],
							rows: hq.regimeRows
						};
					}
					return {
						title: `NPHI–RHOB ${hq.activeMode === 'den' ? 'Density' : 'HC'} Correction QC Summary (n=${hq.totalSamples} | Flagged ${hq.flaggedPct}%${angleSuffix}${coreSuffix})`,
						columns: [
							{ key: 'CURVE', label: 'Curve / Metric' },
							{ key: 'SAMPLES', label: 'Samples', numeric: true, decimals: 0 },
							{ key: 'FLAGGED_PCT', label: 'Flagged', unit: '%', numeric: true, decimals: 1 },
							{ key: 'MEAN_DELTA_HC', label: 'Mean Δ (HC)', numeric: true, decimals: 4 },
							{ key: 'P95_ABS_DELTA', label: 'P95 |Δ|', numeric: true, decimals: 4 },
							{ key: 'MAX_ABS_DELTA', label: 'Max |Δ|', numeric: true, decimals: 4 },
							{ key: 'WATER_MAX_ABS', label: 'Water Max |Δ|', numeric: true, decimals: 4 },
							{ key: 'OOB_PCT', label: 'OOB', unit: '%', numeric: true, decimals: 1 },
							{ key: 'UNIT', label: 'Unit' }
						],
						rows: hq.curveRows
					};
				}
			}

			if (
				workbench.effectiveCrossplot === 'vsh-qc' &&
				wellData.vshComparison.rows.length > 0
			) {
				const vc = wellData.vshComparison;
				return {
					title: `Vshale Calibration (VSH_GR × VSH_DN) Depth Error Comparison (n=${vc.active.count} | RMSE=${vc.active.rmse ?? '—'}, Bias=${vc.active.bias !== null ? `${vc.active.bias >= 0 ? '+' : ''}${vc.active.bias}` : '—'}, CCC=${vc.active.ccc ?? '—'}, r=${vc.active.pearson_r ?? '—'})`,
					columns: [
						{ key: 'DEPTH', label: 'Depth', unit: 'm', numeric: true, decimals: 2 },
						{ key: 'ZONE', label: 'Zone' },
						{ key: 'REGIME_LABEL', label: 'Regime' },
						{
							key: 'GR',
							label: gammaLabel(workbench.lithoParams),
							unit: 'gAPI',
							numeric: true,
							decimals: 1
						},
						{ key: 'VSH_DN', label: 'VSH_DN', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: 'VSH_GR', label: 'VSH_GR', unit: 'v/v', numeric: true, decimals: 3 },
						{
							key: 'ERR_VSH',
							label: `ΔVsh (${gammaLabel(workbench.lithoParams)}−DN)`,
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{
							key: 'ABS_ERR_VSH',
							label: '|ΔVsh|',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{ key: 'NPHI', label: 'NPHI', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: 'RHOB', label: 'RHOB', unit: 'g/cc', numeric: true, decimals: 3 }
					],
					rows: vc.rows
				};
			}

			if (
				wellData.coreComparison.rows.length > 0 &&
				(workbench.effectiveCrossplot === 'core-qc' ||
					(workbench.scope === 'single-well' &&
						(workbench.singleWellStep === 'litho-poro' ||
							workbench.singleWellStep === 'perm' ||
							workbench.singleWellStep === 'scal')))
			) {
				const cc = wellData.coreComparison;
				const activePoro = cc.activePoroCurve;
				const errKey = activePoro === 'PHIE' ? 'ERR_PHIE' : 'ERR_PHIT';
				const relErrKey = activePoro === 'PHIE' ? 'REL_ERR_PHIE' : 'REL_ERR_PHIT';
				return {
					title: `Core vs. Estimated Depth Error Comparison (n=${cc.rows.length} | ${activePoro} RMSE=${cc.poro.rmse ?? '—'}, K log₁₀RMSE=${cc.perm.log10_rmse ?? '—'})`,
					columns: [
						{ key: 'DEPTH', label: 'Depth', unit: 'm', numeric: true, decimals: 2 },
						{ key: 'SHIFT_M', label: 'ΔDepth', unit: 'm', numeric: true, decimals: 2 },
						{ key: 'SAMPLE', label: 'Sample' },
						{ key: 'ZONE', label: 'Zone' },
						{ key: 'CPORE', label: 'CPORE', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: activePoro, label: activePoro, unit: 'v/v', numeric: true, decimals: 3 },
						{
							key: errKey,
							label: `Δ${activePoro}`,
							unit: 'v/v',
							numeric: true,
							decimals: 4
						},
						{
							key: relErrKey,
							label: 'Φ Err',
							unit: '%',
							numeric: true,
							decimals: 1
						},
						{ key: 'CPERM', label: 'CPERM', unit: 'mD', numeric: true, decimals: 2 },
						{ key: 'PERM', label: 'PERM', unit: 'mD', numeric: true, decimals: 2 },
						{ key: 'ERR_PERM', label: 'ΔPERM', unit: 'mD', numeric: true, decimals: 2 },
						{
							key: 'LOG10_ERR_PERM',
							label: 'Δlog₁₀K',
							unit: 'dec',
							numeric: true,
							decimals: 3
						},
						{
							key: 'FACTOR_PERM',
							label: 'K Ratio',
							unit: '×',
							numeric: true,
							decimals: 2
						}
					],
					rows: cc.rows
				};
			}

			if (wellData.zonalSummary.length > 0) {
				const sample = wellData.zonalSummary[0];
				const cols: GridColumn[] = Object.keys(sample).map((k) => {
					const isDepthOrThick = isMeterZonalSummaryColumn(k);
					return {
						key: k,
						label: k,
						unit: isDepthOrThick ? 'm' : undefined,
						numeric: typeof sample[k] === 'number',
						decimals: isDepthOrThick ? 1 : 3
					};
				});
				return {
					title: 'Zonal Reservoir Summary',
					columns: cols,
					rows: wellData.zonalSummary
				};
			}

			if (wellData.tops.length > 0) {
				const sorted = [...wellData.tops].sort((a, b) => a.depth - b.depth);
				const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
				const phit = wellData.curves['PHIT'] ?? [];
				const phie = wellData.curves['PHIE'] ?? [];
				const vcl = wellData.curves['VCLAY'] ?? wellData.curves['GR'] ?? [];
				// Zone Sw average is on the total basis (SWT, PHIT); SWE is not substituted for it.
				const sw = wellData.curves['SWT'] ?? [];

				const zoneRows = sorted.map((t, idx) => {
					const topD = t.depth;
					const botD =
						idx + 1 < sorted.length ? sorted[idx + 1].depth : wellData.depthRange.max;
					const gross = Math.max(0, botD - topD);

					let phitSum = 0;
					let phitN = 0;
					let phieSum = 0;
					let phieN = 0;
					let vclSum = 0;
					let vclN = 0;
					let swSum = 0;
					let swN = 0;

					dept.forEach((d, i) => {
						if (d >= topD && d < botD) {
							if (Number.isFinite(phit[i])) {
								phitSum += phit[i];
								phitN++;
							}
							if (Number.isFinite(phie[i])) {
								phieSum += phie[i];
								phieN++;
							}
							if (Number.isFinite(vcl[i])) {
								vclSum += vcl[i];
								vclN++;
							}
							if (Number.isFinite(sw[i])) {
								swSum += sw[i];
								swN++;
							}
						}
					});

					return {
						Zone: t.name,
						depth: topD,
						Gross: gross,
						PHIT: phitN > 0 ? phitSum / phitN : null,
						PHIE_QC: phieN > 0 ? phieSum / phieN : null,
						VCLAY: vclN > 0 ? vclSum / vclN : null,
						SW: swN > 0 ? swSum / swN : null
					};
				});

				return {
					title: 'Quick Zonal Metrics (Click row to center log)',
					columns: [
						{ key: 'Zone', label: 'Zone' },
						{ key: 'depth', label: 'Top', unit: 'm', numeric: true, decimals: 1 },
						{ key: 'Gross', label: 'Gross', unit: 'm', numeric: true, decimals: 1 },
						{ key: 'PHIT', label: 'PHIT', unit: 'v/v', numeric: true, decimals: 3 },
						{
							key: 'PHIE_QC',
							label: 'PHIE',
							unit: 'v/v',
							numeric: true,
							decimals: 3
						},
						{ key: 'VCLAY', label: 'VCLAY', unit: 'v/v', numeric: true, decimals: 3 },
						{ key: 'SW', label: 'SW', unit: 'v/v', numeric: true, decimals: 3 }
					],
					rows: zoneRows
				};
			}

			// Fallback: Curve summary statistics table
			const statRows = Object.entries(wellData.stats).map(([curve, s]) => ({
				Curve: curve,
				Top: s.top,
				Bottom: s.bottom,
				Min: s.min,
				Max: s.max,
				Mean: s.mean,
				Std: s.std
			}));

			return {
				title: 'Curve Summary Metrics',
				columns: [
					{ key: 'Curve', label: 'Curve' },
					{ key: 'Top', label: 'Top', unit: 'm', numeric: true, decimals: 1 },
					{ key: 'Bottom', label: 'Bottom', unit: 'm', numeric: true, decimals: 1 },
					{ key: 'Min', label: 'Min', numeric: true, decimals: 3 },
					{ key: 'Max', label: 'Max', numeric: true, decimals: 3 },
					{ key: 'Mean', label: 'Mean', numeric: true, decimals: 3 },
					{ key: 'Std', label: 'Std', numeric: true, decimals: 3 }
				],
				rows: statRows
			};
		}
	);

	// ─── Pane layout API refs & sticky per-scope persistence ────────────────
	let paneContainerWidth = $state(0);
	let layoutGroup = $state<
		{ getLayout: () => number[]; setLayout: (l: number[]) => void } | undefined
	>(undefined);
	let leftPane = $state<{ collapse: () => void; expand: () => void } | undefined>(undefined);
	let rightPane = $state<{ collapse: () => void; expand: () => void } | undefined>(undefined);

	const isBatchEvaluation = $derived(
		workbench.scope === 'multi-well' && workbench.multiWellStep === 'batch-evaluation'
	);
	const leftMinSize = $derived(computeLeftMinSize(paneContainerWidth));
	const activeLayoutBucket = $derived(getLayoutBucket(workbench.scope, isReportMode));
	const hasMeasuredContainer = $derived(paneContainerWidth > 0);

	// Remember pre-collapse widths per bucket so expanding restores the user's prior size.
	const expandedMemory: Record<PaneLayoutBucket, { left?: number; right?: number }> = {
		'single-well': {},
		'multi-well': {},
		report: {}
	};
	let appliedBucket: PaneLayoutBucket | null = null;
	let restoringLayout = false;

	function persistCurrentLayout(bucket: PaneLayoutBucket, layout: number[]) {
		if (layout.length === 3) {
			if (layout[0] > COLLAPSED_EPSILON) expandedMemory[bucket].left = layout[0];
			if (layout[2] > COLLAPSED_EPSILON) expandedMemory[bucket].right = layout[2];
		} else if (layout.length === 2) {
			if (layout[0] > COLLAPSED_EPSILON) expandedMemory[bucket].left = layout[0];
		}
		savePaneLayout(bucket, {
			layout,
			expandedLeft: expandedMemory[bucket].left,
			expandedRight: expandedMemory[bucket].right
		});
	}

	function applyPaneLayout(
		bucket: PaneLayoutBucket,
		targetLayout: number[],
		expandedSeed?: number[]
	) {
		if (!layoutGroup) return;
		restoringLayout = true;
		try {
			if (bucket === 'report' && targetLayout.length === 2) {
				const collapseLeft = targetLayout[0] <= COLLAPSED_EPSILON;
				if (collapseLeft) {
					const seed = expandedSeed ?? computeReportDefaultLayout(paneContainerWidth);
					layoutGroup.setLayout(seed);
					leftPane?.collapse();
				} else {
					layoutGroup.setLayout(targetLayout);
				}
				workbench.leftPaneCollapsed = collapseLeft;
				workbench.rightPaneCollapsed = false;
				workbench.activeLayoutPreset = null;
				return;
			}

			if (targetLayout.length !== 3) return;
			const collapseLeft = targetLayout[0] <= COLLAPSED_EPSILON;
			const collapseRight = targetLayout[2] <= COLLAPSED_EPSILON;
			const fallbackPreset = getDefaultPresetForBucket(
				bucket === 'multi-well' ? 'multi-well' : 'single-well'
			);
			const seed =
				expandedSeed && expandedSeed.length === 3
					? expandedSeed
					: computePresetLayout(fallbackPreset, paneContainerWidth);

			if (collapseLeft && collapseRight) {
				layoutGroup.setLayout(seed);
				leftPane?.collapse();
				rightPane?.collapse();
			} else if (collapseLeft) {
				const seedLeft = seed[0];
				const seedRight = Math.min(targetLayout[2], 100 - seedLeft - CENTER_MIN_PCT);
				layoutGroup.setLayout([seedLeft, 100 - seedLeft - seedRight, seedRight]);
				leftPane?.collapse();
				layoutGroup.setLayout(targetLayout);
			} else if (collapseRight) {
				const seedRight = seed[2];
				const seedLeft = Math.min(targetLayout[0], 100 - seedRight - CENTER_MIN_PCT);
				layoutGroup.setLayout([seedLeft, 100 - seedLeft - seedRight, seedRight]);
				rightPane?.collapse();
				layoutGroup.setLayout(targetLayout);
			} else {
				layoutGroup.setLayout(targetLayout);
			}

			workbench.leftPaneCollapsed = collapseLeft;
			workbench.rightPaneCollapsed = collapseRight;
			workbench.activeLayoutPreset = detectMatchingPreset(targetLayout, paneContainerWidth);
		} finally {
			restoringLayout = false;
		}
	}

	function handleLayoutChange(nextLayout: number[]) {
		if (restoringLayout || appliedBucket !== activeLayoutBucket) return;
		const expectedLen = activeLayoutBucket === 'report' ? 2 : 3;
		if (nextLayout.length !== expectedLen) return;

		workbench.leftPaneCollapsed = nextLayout[0] <= COLLAPSED_EPSILON;
		if (expectedLen === 3) {
			workbench.rightPaneCollapsed = nextLayout[2] <= COLLAPSED_EPSILON;
			workbench.activeLayoutPreset = detectMatchingPreset(nextLayout, paneContainerWidth);
		} else {
			workbench.rightPaneCollapsed = false;
			workbench.activeLayoutPreset = null;
		}
		persistCurrentLayout(activeLayoutBucket, nextLayout);
	}

	function applyLayoutPreset(key: string) {
		if (!layoutGroup) return;

		if (key === '__collapse-left') {
			leftPane?.collapse();
			return;
		}
		if (key === '__expand-left') {
			leftPane?.expand();
			return;
		}
		if (key === '__toggle-left') {
			if (workbench.leftPaneCollapsed) leftPane?.expand();
			else leftPane?.collapse();
			return;
		}
		if (key === '__collapse-right') {
			if (!isReportMode) rightPane?.collapse();
			return;
		}
		if (key === '__expand-right') {
			if (!isReportMode) rightPane?.expand();
			return;
		}
		if (key === '__toggle-right') {
			if (!isReportMode) {
				if (workbench.rightPaneCollapsed) rightPane?.expand();
				else rightPane?.collapse();
			}
			return;
		}
		if (key === '__reset') {
			appliedBucket = activeLayoutBucket;
			if (isReportMode) {
				const target = computeReportDefaultLayout(paneContainerWidth);
				applyPaneLayout('report', target);
				persistCurrentLayout('report', target);
			} else {
				const defaultPreset = getDefaultPresetForBucket(workbench.scope);
				const target = computePresetLayout(defaultPreset, paneContainerWidth);
				applyPaneLayout(activeLayoutBucket, target);
				persistCurrentLayout(activeLayoutBucket, target);
			}
			return;
		}

		if (isReportMode) return;
		const presetKey: LayoutPresetKey =
			key === '1:3:3' || key === 'center' ? key : '1:4:2';

		// Snapshot live expanded widths before collapsing to Full Center.
		const current = layoutGroup.getLayout();
		if (current.length === 3) {
			if (current[0] > COLLAPSED_EPSILON) expandedMemory[activeLayoutBucket].left = current[0];
			if (current[2] > COLLAPSED_EPSILON) expandedMemory[activeLayoutBucket].right = current[2];
		}

		appliedBucket = activeLayoutBucket;
		const target = computePresetLayout(presetKey, paneContainerWidth);
		const seed =
			presetKey === 'center'
				? buildExpandedSeedLayout(
						{
							layout: current,
							expandedLeft: expandedMemory[activeLayoutBucket].left,
							expandedRight: expandedMemory[activeLayoutBucket].right
						},
						getDefaultPresetForBucket(workbench.scope),
						paneContainerWidth
					)
				: undefined;

		applyPaneLayout(activeLayoutBucket, target, seed);
		persistCurrentLayout(activeLayoutBucket, target);
	}

	// Register the handler so StatusBar can call it via layoutActions
	setLayoutPresetHandler(applyLayoutPreset);

	// Restore the saved sticky layout whenever switching between Single-Well, Multi-Well, or Report.
	// Never overrides user pane widths on intra-scope workflow step changes.
	$effect(() => {
		const bucket = activeLayoutBucket;
		const group = layoutGroup;
		const measured = hasMeasuredContainer;
		if (!browser || !group || !measured) {
			if (!group) appliedBucket = null;
			return;
		}
		if (appliedBucket === bucket) return;

		let cancelled = false;
		const width = untrack(() => paneContainerWidth);

		void tick().then(() => {
			if (cancelled || !layoutGroup) return;
			const saved = loadSavedPaneLayout(bucket);
			if (saved?.expandedLeft) expandedMemory[bucket].left = saved.expandedLeft;
			if (saved?.expandedRight) expandedMemory[bucket].right = saved.expandedRight;

			if (bucket === 'report') {
				const defaultReport = computeReportDefaultLayout(width);
				const target = saved
					? (normalizeReportLayout(saved.layout, width) ?? defaultReport)
					: defaultReport;
				const seedLeft = saved?.expandedLeft ?? defaultReport[0];
				const reportSeed: [number, number] = [
					seedLeft,
					Math.round((100 - seedLeft) * 10) / 10
				];
				applyPaneLayout('report', target, reportSeed);
			} else {
				const defaultPreset = getDefaultPresetForBucket(bucket);
				const fallback = computePresetLayout(defaultPreset, width);
				const target = saved
					? (normalizeThreePaneLayout(saved.layout, width) ?? fallback)
					: fallback;
				const seed = buildExpandedSeedLayout(saved, defaultPreset, width);
				applyPaneLayout(bucket, target, seed);
			}
			appliedBucket = bucket;
		});

		return () => {
			cancelled = true;
		};
	});

	function handleWorkbenchLayoutKeydown(e: KeyboardEvent) {
		if (isBatchEvaluation) return;
		if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
		if (e.key.toLowerCase() !== 'b') return;
		const target = e.target as HTMLElement | null;
		if (
			target &&
			(target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))
		) {
			return;
		}
		e.preventDefault();
		if (e.shiftKey) {
			if (!isReportMode) applyLayoutPreset('__toggle-right');
		} else {
			applyLayoutPreset('__toggle-left');
		}
	}

</script>

<svelte:window onkeydown={handleWorkbenchLayoutKeydown} />

<div class="flex h-full w-full flex-col overflow-hidden">
	{#if workbench.projectId && workbench.batchEvaluationAffectedProjects.includes(workbench.projectId)}
		<div
			role="status"
			class="flex items-center justify-between gap-2 border-b border-amber-200 bg-amber-50 px-3 py-1 text-xs text-amber-900"
		>
			<span
				>Batch evaluation changed curves. Reservoir summaries and dependent field
				interpretations may be stale; reload the active well and recompute them.</span
			>
			<button
				type="button"
				class="shrink-0 underline"
				onclick={() =>
					(workbench.batchEvaluationAffectedProjects =
						workbench.batchEvaluationAffectedProjects.filter(
							(id) => id !== workbench.projectId
						))}>Dismiss</button
			>
		</div>
	{/if}
	{#if isBatchEvaluation}
		<MultiWellEvaluation />
	{:else}
		<div class="min-h-0 w-full flex-1" bind:clientWidth={paneContainerWidth}>
		<PaneGroup
			direction="horizontal"
			onLayoutChange={handleLayoutChange}
			class="h-full w-full"
			bind:this={layoutGroup}
		>
			<!-- LEFT PANE (pixel-clamped ~15% default width): Parameter Inspector -->
			<Pane
				bind:this={leftPane}
				collapsible
				collapsedSize={0}
				defaultSize={15}
				minSize={leftMinSize}
				maxSize={LEFT_MAX_PCT}
				class="h-full overflow-hidden"
				onCollapse={() => (workbench.leftPaneCollapsed = true)}
				onExpand={() => (workbench.leftPaneCollapsed = false)}
			>
				<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-inspector)]">
					{#if workbench.scope === 'multi-well' || workbench.singleWellStep !== 'ancillary'}
						<div
							class="z-10 flex h-7 shrink-0 items-center justify-between border-b border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2.5 text-[10px] transition-shadow select-none {inspectorScrollState.canScrollTop
								? 'shadow-[0_2px_6px_-1px_rgba(15,23,42,0.12)]'
								: ''}"
						>
							<span
								class="font-bold tracking-wider text-[var(--text-muted)] uppercase"
							>
								Sections
							</span>
							<div class="flex items-center gap-1">
								<button
									type="button"
									onclick={() => workbench.expandAllSections()}
									title="Expand all parameter sections"
									class="h-5 rounded-xs border border-[var(--border-strong)] bg-[var(--bg-surface)] px-1.5 font-medium text-[var(--text-secondary)] transition-colors hover:bg-slate-100 hover:text-[var(--text-primary)]"
								>
									Show All
								</button>
								<button
									type="button"
									onclick={() => workbench.collapseAllSections()}
									title="Collapse all parameter sections"
									class="h-5 rounded-xs border border-[var(--border-strong)] bg-[var(--bg-surface)] px-1.5 font-medium text-[var(--text-secondary)] transition-colors hover:bg-slate-100 hover:text-[var(--text-primary)]"
								>
									Collapse All
								</button>
								<button
									type="button"
									onclick={() => workbench.toggleFocusMode()}
									title="Show One: only keep the selected section open and automatically close others"
									class="h-5 rounded-xs border px-1.5 font-medium transition-colors {workbench.sectionFocusMode
										? 'border-[var(--scope-accent)] bg-[var(--scope-accent)] font-semibold text-white'
										: 'border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 hover:text-[var(--text-primary)]'}"
								>
									Show One
								</button>
							</div>
						</div>
					{/if}
					<div
						use:scrollAffordance={{
							targetSelector: '.overflow-y-auto',
							onChange: (s) => (inspectorScrollState = s)
						}}
						class="relative min-h-0 flex-1 overflow-hidden"
					>
						{#if inspectorScrollState.canScrollTop}
							<div
								aria-hidden="true"
								class="pointer-events-none absolute top-0 right-2 left-0 z-10 h-3 bg-gradient-to-b from-slate-900/10 to-transparent"
							></div>
						{/if}
						{#if workbench.scope === 'single-well'}
							{#if workbench.singleWellStep === 'qaqc'}
								<InspectorQaqc />
							{:else if workbench.singleWellStep === 'ancillary'}
								<InspectorAncillary />
							{:else if workbench.singleWellStep === 'litho-poro'}
								<InspectorLithoPoro />
							{:else if workbench.singleWellStep === 'perm'}
								<InspectorPerm />
							{:else if workbench.singleWellStep === 'saturation'}
								<InspectorSaturation />
							{:else if workbench.singleWellStep === 'scal'}
								<InspectorScal />
							{:else if workbench.singleWellStep === 'toc'}
								<InspectorToc />
							{:else if workbench.singleWellStep === 'report'}
								<InspectorReport />
							{:else}
								<InspectorResSum />
							{/if}
						{:else if workbench.multiWellStep === 'inventory'}
							<MultiWellInventory />
						{:else if workbench.multiWellStep === 'qaqc'}
							<MultiWellQaqc />
						{:else if workbench.multiWellStep === 'rock-typing'}
							<MultiWellRockTyping />
						{:else if workbench.multiWellStep === 'perm-transform'}
							<MultiWellPermTransform />
						{:else if workbench.multiWellStep === 'swirr-corr'}
							<MultiWellSwirr />
						{:else if workbench.multiWellStep === 'rt-classifier'}
							<MultiWellRtClassifierTrainer />
						{:else if workbench.multiWellStep === 'ml-training'}
							<MultiWellMlTrainer />
						{:else if workbench.multiWellStep === 'fpt'}
							<MultiWellFpt />
						{:else if workbench.multiWellStep === 'volumetrics'}
							<MultiWellVolumetrics />
						{:else if workbench.multiWellStep === 'report'}
							<InspectorReport />
						{:else}
							<MultiWellShf />
						{/if}
						{#if inspectorScrollState.canScrollBottom}
							<div
								aria-hidden="true"
								class="pointer-events-none absolute right-2 bottom-9 left-0 z-10 h-7 bg-gradient-to-t from-slate-900/12 via-slate-900/5 to-transparent"
							></div>
							<button
								type="button"
								onclick={scrollInspectorDown}
								aria-label="Scroll down to see more inspector options"
								title="More options below — click to scroll down"
								class="absolute right-4 bottom-10.5 z-20 flex items-center gap-1 rounded-full border border-[var(--border-strong)] bg-[var(--bg-chrome)]/90 px-2 py-0.5 text-[10px] font-semibold text-white shadow-md backdrop-blur-xs transition-transform hover:scale-105 hover:bg-[var(--scope-accent)]"
							>
								<span>More options</span>
								<span aria-hidden="true">↓</span>
							</button>
						{/if}
					</div>
				</div>
			</Pane>

			<PaneResizer
				title="Drag to resize · Double-click to reset layout"
				ondblclick={() => applyLayoutPreset('__reset')}
				class="relative w-[4px] cursor-col-resize bg-[var(--border-strong)] transition-colors hover:bg-[var(--scope-accent)] active:bg-[var(--scope-accent)]"
			>
				<!-- Left-pane collapse/expand chevron -->
				<button
					type="button"
					title={workbench.leftPaneCollapsed
						? 'Expand Inspector (Ctrl/⌘+B)'
						: 'Collapse Inspector (Ctrl/⌘+B)'}
					ondblclick={(e) => e.stopPropagation()}
					onclick={() => applyLayoutPreset('__toggle-left')}
					class="absolute top-1/2 left-1/2 z-10 flex h-5 w-5 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[10px] text-[var(--text-muted)] opacity-0 shadow-sm transition-opacity hover:border-[var(--accent-primary)] hover:text-[var(--accent-primary)] group-hover:opacity-100 [.group:hover_&]:opacity-100"
					style="opacity: 1;"
				>{workbench.leftPaneCollapsed ? '›' : '‹'}</button>
			</PaneResizer>

			{#if isReportMode}
				<!-- REPORT WORKBENCH (~85% default width): Live A4 Preview & Markdown Editor -->
				<Pane defaultSize={85} minSize={REPORT_CENTER_MIN_PCT} class="h-full overflow-hidden">
					<ReportPreviewCanvas />
				</Pane>
			{:else}
				<!-- CENTER PANE (~57% default width): Synchronized Well Log Canvas or Multi-Well Section -->
				<Pane defaultSize={57} minSize={CENTER_MIN_PCT} class="h-full overflow-hidden">
					{#if isFptMode}
						<FptPlotCanvas initialMode="pressure" />
					{:else if isVolumetricsMode}
						<VolumetricsCanvas />
					{:else if isMwKhParityMode}
						<MultiWellKhParityCanvas />
					{:else if isMwCoreParityMode && workbench.mwCoreParityCenterView === 'dashboard'}
						<MultiWellCoreParityCanvas />
					{:else if isMwCoreParityMode}
						<div class="flex h-full flex-col overflow-hidden">
							<div
								class="flex h-8 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 text-xs"
							>
								<span class="font-semibold text-[var(--text-primary)]">
									Multi-Well Section — Core Parity Inspection
									{#if workbench.mwCoreParitySelectedCell}
										<span class="mono-num ml-1 text-[11px] font-normal text-blue-700">
											({workbench.mwCoreParitySelectedCell.well_name} · {workbench.mwCoreParitySelectedCell.zone})
										</span>
									{/if}
								</span>
								<button
									type="button"
									onclick={() => (workbench.mwCoreParityCenterView = 'dashboard')}
									class="rounded-xs border border-blue-200 bg-blue-50 px-2 py-0.5 text-[10.5px] font-semibold text-blue-700 hover:bg-blue-100"
								>
									← Back to Parity Matrix
								</button>
							</div>
							<div class="min-h-0 flex-1 overflow-hidden">
								<WellSectionCanvas />
							</div>
						</div>
					{:else if isMwInventoryMode && workbench.mwInventoryCenterView === 'coverage'}
						<MultiWellCoverageCanvas />
					{:else if isMwInventoryMode}
						<div class="flex h-full flex-col overflow-hidden">
							<div
								class="flex h-7 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 text-[11px]"
							>
								<span class="font-semibold text-[var(--text-primary)]">
									Multi-Well Section
								</span>
								<button
									type="button"
									onclick={() => (workbench.mwInventoryCenterView = 'coverage')}
									class="rounded-xs border border-blue-200 bg-blue-50 px-2 py-0.5 text-[10px] font-semibold text-blue-800 hover:bg-blue-100"
								>
									⊞ Curve Coverage Matrix &amp; Depth Spans
								</button>
							</div>
							<div class="min-h-0 flex-1 overflow-hidden">
								<WellSectionCanvas />
							</div>
						</div>
					{:else if workbench.scope === 'multi-well'}
						<WellSectionCanvas />
					{:else}
						<LogTrackCanvas />
					{/if}
				</Pane>

				<PaneResizer
					title="Drag to resize · Double-click to reset layout"
					ondblclick={() => applyLayoutPreset('__reset')}
					class="relative w-[4px] cursor-col-resize bg-[var(--border-strong)] transition-colors hover:bg-[var(--scope-accent)] active:bg-[var(--scope-accent)]"
				>
					<!-- Right-pane collapse/expand chevron -->
					<button
						type="button"
						title={workbench.rightPaneCollapsed
							? 'Expand Crossplot/Grid (Ctrl/⌘+Shift+B)'
							: 'Collapse Crossplot/Grid (Ctrl/⌘+Shift+B)'}
						ondblclick={(e) => e.stopPropagation()}
						onclick={() => applyLayoutPreset('__toggle-right')}
						class="absolute top-1/2 left-1/2 z-10 flex h-5 w-5 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[10px] text-[var(--text-muted)] shadow-sm transition-opacity hover:border-[var(--accent-primary)] hover:text-[var(--accent-primary)]"
						style="opacity: 1;"
					>{workbench.rightPaneCollapsed ? '‹' : '›'}</button>
				</PaneResizer>

				<!-- RIGHT PANE (~28% default width): Crossplot & Zonal Data Grid -->
				<Pane
					bind:this={rightPane}
					collapsible
					collapsedSize={0}
					defaultSize={28}
					minSize={RIGHT_MIN_PCT}
					class="h-full overflow-hidden"
					onCollapse={() => (workbench.rightPaneCollapsed = true)}
					onExpand={() => (workbench.rightPaneCollapsed = false)}
				>
					{#if isVolumetricsMode}
						<VolumetricsRightPanel />
					{:else if isMwKhParityMode}
						<MultiWellKhParityRightPanel />
					{:else if workbench.rightPaneTab === 'crossplot'}
						{#if isFptMode}
							<FptPlotCanvas initialMode="excess" />
						{:else}
							<CrossplotCanvas />
						{/if}
					{:else if workbench.rightPaneTab === 'grid'}
						<div class="flex h-full flex-col bg-[var(--bg-surface)]">
							<div
								class="flex h-7 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 text-[11px]"
							>
								<div class="flex items-center gap-1">
									<button
										type="button"
										onclick={() => (workbench.rightGridSubTab = 'data')}
										class="flex h-5.5 items-center gap-1 rounded-xs px-2 font-medium transition-colors {workbench.rightGridSubTab ===
										'data'
											? 'bg-[var(--bg-surface)] font-semibold text-[var(--text-primary)] shadow-2xs'
											: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
									>
										<span>📊</span>
										<span class="max-w-[200px] truncate"
											>{rightGridConfig.title}</span
										>
										<span
											class="mono-num ml-0.5 text-[9.5px] text-[var(--text-muted)]"
										>
											({rightGridConfig.rows.length})
										</span>
									</button>
									<button
										type="button"
										onclick={() => (workbench.rightGridSubTab = 'params')}
										class="flex h-5.5 items-center gap-1 rounded-xs px-2 font-medium transition-colors {workbench.rightGridSubTab ===
										'params'
											? 'bg-[var(--bg-surface)] font-semibold text-[var(--text-primary)] shadow-2xs'
											: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
									>
										<span>⚙</span>
										<span>Parameters & Fits</span>
										{#if totalSavedParamsCount > 0}
											<span
												class="rounded-2xs py-0.2 ml-1 bg-emerald-500/15 px-1 text-[9px] font-semibold text-emerald-700"
											>
												{totalSavedParamsCount}
											</span>
										{/if}
									</button>
									{#if workbench.scope === 'single-well'}
										<button
											type="button"
											onclick={() => (workbench.rightGridSubTab = 'basis')}
											class="flex h-5.5 items-center gap-1 rounded-xs px-2 font-medium transition-colors {workbench.rightGridSubTab ===
											'basis'
												? 'bg-[var(--bg-surface)] font-semibold text-[var(--text-primary)] shadow-2xs'
												: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
										>
											<span>📋</span>
											<span>Basis</span>
										</button>
									{/if}
								</div>
							</div>
							<div class="min-h-0 flex-1">
								{#if workbench.rightGridSubTab === 'data'}
									<CompactDataGrid
										columns={rightGridConfig.columns}
										rows={rightGridConfig.rows}
										navigationMode={workbench.scope === 'single-well'
											? 'pan-on-select'
											: 'none'}
										onrowclick={handleRightGridRowClick}
									/>
								{:else if workbench.rightGridSubTab === 'basis' && workbench.scope === 'single-well'}
									<WorkflowBasisSummary />
								{:else}
									<ParametersManagementPanel />
								{/if}
							</div>
						</div>
					{:else}
						<PaneGroup
							direction="vertical"
							autoSaveId="quick-pp-right-split"
							class="h-full w-full"
						>
							<Pane defaultSize={58} minSize={25} class="w-full overflow-hidden">
								{#if isFptMode}
									<FptPlotCanvas initialMode="excess" />
								{:else}
									<CrossplotCanvas />
								{/if}
							</Pane>

							<PaneResizer
								class="h-[4px] cursor-row-resize bg-[var(--border-strong)] transition-colors hover:bg-[var(--scope-accent)] active:bg-[var(--scope-accent)]"
							/>

							<Pane defaultSize={42} minSize={20} class="w-full overflow-hidden">
								<div class="flex h-full flex-col bg-[var(--bg-surface)]">
									<div
										class="flex h-7 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 text-[11px]"
									>
										<div class="flex items-center gap-1">
											<button
												type="button"
												onclick={() => (workbench.rightGridSubTab = 'data')}
												class="flex h-5.5 items-center gap-1 rounded-xs px-2 font-medium transition-colors {workbench.rightGridSubTab ===
												'data'
													? 'bg-[var(--bg-surface)] font-semibold text-[var(--text-primary)] shadow-2xs'
													: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
											>
												<span>📊</span>
												<span class="max-w-[200px] truncate"
													>{rightGridConfig.title}</span
												>
												<span
													class="mono-num ml-0.5 text-[9.5px] text-[var(--text-muted)]"
												>
													({rightGridConfig.rows.length})
												</span>
											</button>
											<button
												type="button"
												onclick={() =>
													(workbench.rightGridSubTab = 'params')}
												class="flex h-5.5 items-center gap-1 rounded-xs px-2 font-medium transition-colors {workbench.rightGridSubTab ===
												'params'
													? 'bg-[var(--bg-surface)] font-semibold text-[var(--text-primary)] shadow-2xs'
													: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
											>
												<span>⚙</span>
												<span>Parameters & Fits</span>
												{#if totalSavedParamsCount > 0}
													<span
														class="rounded-2xs py-0.2 ml-1 bg-emerald-500/15 px-1 text-[9px] font-semibold text-emerald-700"
													>
														{totalSavedParamsCount}
													</span>
												{/if}
											</button>
											{#if workbench.scope === 'single-well'}
												<button
													type="button"
													onclick={() =>
														(workbench.rightGridSubTab = 'basis')}
													class="flex h-5.5 items-center gap-1 rounded-xs px-2 font-medium transition-colors {workbench.rightGridSubTab ===
													'basis'
														? 'bg-[var(--bg-surface)] font-semibold text-[var(--text-primary)] shadow-2xs'
														: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
												>
													<span>📋</span>
													<span>Basis</span>
												</button>
											{/if}
										</div>
									</div>
									<div class="min-h-0 flex-1">
										{#if workbench.rightGridSubTab === 'data'}
											<CompactDataGrid
												columns={rightGridConfig.columns}
												rows={rightGridConfig.rows}
												navigationMode={workbench.scope === 'single-well'
													? 'pan-on-select'
													: 'none'}
												onrowclick={handleRightGridRowClick}
											/>
										{:else if workbench.rightGridSubTab === 'basis' && workbench.scope === 'single-well'}
											<WorkflowBasisSummary />
										{:else}
											<ParametersManagementPanel />
										{/if}
									</div>
								</div>
							</Pane>
						</PaneGroup>
					{/if}
				</Pane>
			{/if}
		</PaneGroup>
		</div>
	{/if}
</div>
