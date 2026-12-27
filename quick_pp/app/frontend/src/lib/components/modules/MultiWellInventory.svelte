<script lang="ts">
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtDepth } from '$lib/utils/formatters';
	import {
		CURVE_GROUPS,
		INSPECTOR_CURVE_TABS,
		coverageTierGlyph,
		formatCurveHeaderTitle,
		getCurveCellStatus,
		type CurveGroupId,
		type InspectorCurveTab
	} from '$lib/utils/curveAvailability';
	import {
		UNASSIGNED_ZONE_KEY,
		buildZoneAncillaryTooltip,
		buildZoneMatrixCsv,
		collectAvailableFaultBlocks,
		isAncillaryInspectMode,
		lookupWellZoneAncillary,
		orderInventoryZones,
		summarizeZoneAncillaryAcrossWells,
		wellZoneMatchesFaultBlock,
		type ZoneMatrixInspectMode,
		type ZoneSortOrder
	} from '$lib/utils/zoneInventory';

	const COMPUTED_CURVES = [
		'VCLAY',
		'PHIT',
		'PERM',
		'SWT',
		'ROCK_FLAG',
		'PERM_TRANS',
		'SHF'
	] as const;

	const CORE_PETRO_CURVES = ['VCLAY', 'PHIT', 'PERM', 'SWT'] as const;

	let inspectorCurveTab = $state<InspectorCurveTab>('core_qc');
	let hideEmptyCurves = $state(false);

	let activeTabCurves = $derived.by(() => {
		const tab = INSPECTOR_CURVE_TABS.find((t) => t.id === inspectorCurveTab);
		if (!tab || tab.id === 'summary') return [] as string[];
		const base = [...tab.curves];
		if (!hideEmptyCurves || projectData.wells.length === 0) return base;
		const z = projectData.inventorySelectedZone;
		return base.filter((kc) =>
			projectData.wells.some((w) => {
				if (z && !hasWellZone(w, z)) return false;
				return projectData.wellHasCurveInZone(w, kc, z);
			})
		);
	});

	let fieldCurveCounts = $derived.by(() => {
		const z = projectData.inventorySelectedZone;
		const eligibleWells = projectData.wells.filter((w) => (!z ? true : hasWellZone(w, z)));
		const total = eligibleWells.length;
		const counts: Record<string, { present: number; total: number }> = {};
		for (const kc of activeTabCurves) {
			let present = 0;
			for (const w of eligibleWells) {
				if (projectData.wellHasCurveInZone(w, kc, z)) present++;
			}
			counts[kc] = { present, total };
		}
		return counts;
	});

	function groupIdToInspectorTab(gid: CurveGroupId): InspectorCurveTab {
		if (gid === 'depth' || gid === 'core_logs' || gid === 'qc_lith') return 'core_qc';
		if (gid === 'sgr' || gid === 'aux_logs') return 'sgr_aux';
		return 'computed';
	}

	type StratMatrixFilter = 'all' | 'evaluated' | 'missing';

	let stratMatrixFilter = $state<StratMatrixFilter>('all');
	let stratCurveMode = $state<ZoneMatrixInspectMode>('rca_core');
	let zoneSortOrder = $state<ZoneSortOrder>('stratigraphic');
	let selectedFaultBlock = $state<string>('');

	let orderedAllZones = $derived(
		orderInventoryZones(projectData.allZones, projectData.wells, zoneSortOrder)
	);

	let availableFaultBlocks = $derived(collectAvailableFaultBlocks(projectData.wells));

	let hasUnassignedAncillary = $derived(
		projectData.wells.some((w) => Boolean(lookupWellZoneAncillary(w, UNASSIGNED_ZONE_KEY)))
	);

	let isAncillaryMode = $derived(isAncillaryInspectMode(stratCurveMode));

	// Project & Well Management state
	let isEditingProject = $state(false);
	let projNameDraft = $state('');
	let projDescDraft = $state('');
	let confirmDeleteProj = $state(false);

	let editingWellName = $state<string | null>(null);
	let wellNameDraft = $state('');
	let confirmDeleteWellName = $state<string | null>(null);

	function startEditProject() {
		projNameDraft = projectData.summary?.name ?? '';
		projDescDraft = projectData.summary?.description ?? '';
		confirmDeleteProj = false;
		isEditingProject = true;
	}

	async function saveProjectEdit() {
		if (!workbench.projectId || !projNameDraft.trim()) return;
		projectData.error = null;
		try {
			await projectData.renameProject(workbench.projectId, projNameDraft, projDescDraft);
			isEditingProject = false;
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to rename project';
		}
	}

	async function executeDeleteProject() {
		if (!workbench.projectId) return;
		projectData.error = null;
		try {
			await projectData.deleteProject(workbench.projectId);
			confirmDeleteProj = false;
			isEditingProject = false;
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to delete project';
		}
	}

	function startRenameWell(wellName: string) {
		confirmDeleteWellName = null;
		editingWellName = wellName;
		wellNameDraft = wellName;
	}

	async function saveWellRename(oldName: string) {
		if (!wellNameDraft.trim() || wellNameDraft.trim() === oldName) {
			editingWellName = null;
			return;
		}
		projectData.error = null;
		try {
			await projectData.renameWell(oldName, wellNameDraft);
			editingWellName = null;
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to rename well';
		}
	}

	async function executeDeleteWell(wellName: string) {
		projectData.error = null;
		try {
			await projectData.deleteWell(wellName);
			confirmDeleteWellName = null;
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to delete well';
		}
	}

	async function openWellInSingleMode(wellName: string, step?: 'qaqc' | 'ancillary') {
		await projectData.selectWell(wellName);
		workbench.scope = 'single-well';
		if (step) {
			workbench.singleWellStep = step;
		}
	}

	let ancillaryTotals = $derived.by(() => {
		const wells = projectData.wells;
		let rcaSamples = 0;
		let rcaWells = 0;
		let scalPoints = 0;
		let scalPlugs = 0;
		let scalWells = 0;
		let relpermPoints = 0;
		let topsTotal = 0;
		let topsWells = 0;
		let contactsTotal = 0;
		let contactsWells = 0;
		let perfsTotal = 0;
		let perfsWells = 0;
		let holeTotal = 0;
		let holeWells = 0;
		let pressureTotal = 0;
		let pressureWells = 0;
		let surveyTotal = 0;
		let surveyWells = 0;

		for (const w of wells) {
			const rca = w.core_sample_count ?? w.core_samples_count ?? 0;
			if (rca > 0) {
				rcaSamples += rca;
				rcaWells++;
			}
			const scPts = w.scal_pc_count ?? 0;
			const scPlugs = w.scal_sample_count ?? 0;
			const rpPts = w.relperm_count ?? 0;
			if (scPts > 0 || rpPts > 0) {
				scalPoints += scPts;
				scalPlugs += scPlugs;
				relpermPoints += rpPts;
				scalWells++;
			}
			const tops = w.formation_top_count ?? w.formation_tops_count ?? w.zones?.length ?? 0;
			if (tops > 0) {
				topsTotal += tops;
				topsWells++;
			}
			const contacts = w.fluid_contact_count ?? w.fluid_contacts_count ?? 0;
			if (contacts > 0) {
				contactsTotal += contacts;
				contactsWells++;
			}
			const perfs = w.perforation_count ?? w.perforations?.length ?? 0;
			if (perfs > 0) {
				perfsTotal += perfs;
				perfsWells++;
			}
			const holes = (w as any).hole_section_count ?? (w as any).hole_sections?.length ?? 0;
			if (holes > 0) {
				holeTotal += holes;
				holeWells++;
			}
			const press = w.pressure_test_count ?? w.pressure_tests_count ?? 0;
			if (press > 0) {
				pressureTotal += press;
				pressureWells++;
			}
			const surv = w.survey_count ?? 0;
			if (surv > 0) {
				surveyTotal += surv;
				surveyWells++;
			}
		}

		return {
			totalWells: wells.length,
			rcaSamples,
			rcaWells,
			scalPoints,
			scalPlugs,
			scalWells,
			relpermPoints,
			topsTotal,
			topsWells,
			contactsTotal,
			contactsWells,
			perfsTotal,
			perfsWells,
			holeTotal,
			holeWells,
			pressureTotal,
			pressureWells,
			surveyTotal,
			surveyWells
		};
	});

	let activeScopeZone = $derived(projectData.inventorySelectedZone);

	let scopedAncillaryTotals = $derived.by(() => {
		const z = activeScopeZone;
		if (!z) {
			return {
				rcaSamples: ancillaryTotals.rcaSamples,
				rcaWells: ancillaryTotals.rcaWells,
				scalPoints: ancillaryTotals.scalPoints,
				scalPlugs: ancillaryTotals.scalPlugs,
				scalWells: ancillaryTotals.scalWells,
				relpermPoints: ancillaryTotals.relpermPoints,
				relpermPlugs: 0,
				contactsTotal: ancillaryTotals.contactsTotal,
				pressureTotal: ancillaryTotals.pressureTotal,
				pressureValid: projectData.wells.reduce(
					(acc, w) => acc + (w.pressure_valid_count ?? w.pressure_test_count ?? 0),
					0
				),
				perfsTotal: ancillaryTotals.perfsTotal,
				dstTotal: 0,
				penetratedWells: ancillaryTotals.totalWells,
				fieldSummary: null
			};
		}
		const fs = summarizeZoneAncillaryAcrossWells(z, projectData.wells);
		return {
			rcaSamples: fs.rca_plugs,
			rcaWells: fs.cored_wells,
			scalPoints: fs.scal_pc_points,
			scalPlugs: fs.scal_pc_plugs,
			scalWells: fs.scal_pc_wells,
			relpermPoints: fs.relperm_points,
			relpermPlugs: fs.relperm_plugs,
			contactsTotal: fs.contact_count,
			pressureTotal: fs.pressure_total,
			pressureValid: fs.pressure_valid,
			perfsTotal: fs.perforation_count,
			dstTotal: fs.dst_count,
			penetratedWells: fs.penetrated_wells,
			fieldSummary: fs
		};
	});

	let zoneAncillaryRollup = $derived.by(() => {
		const out: Record<string, ReturnType<typeof summarizeZoneAncillaryAcrossWells>> = {};
		for (const z of orderedAllZones) {
			out[z] = summarizeZoneAncillaryAcrossWells(z, projectData.wells, selectedFaultBlock);
		}
		if (hasUnassignedAncillary) {
			out[UNASSIGNED_ZONE_KEY] = summarizeZoneAncillaryAcrossWells(
				UNASSIGNED_ZONE_KEY,
				projectData.wells
			);
		}
		return out;
	});

	function getWellTopEntry(w: (typeof projectData.wells)[number], zoneName: string) {
		return (
			(w.formation_tops ?? []).find(
				(t) => t.name.trim().toLowerCase() === zoneName.trim().toLowerCase()
			) ?? null
		);
	}

	function getWellTopDepth(
		w: (typeof projectData.wells)[number],
		zoneName: string
	): number | null {
		return getWellTopEntry(w, zoneName)?.depth ?? null;
	}

	function hasWellZone(w: (typeof projectData.wells)[number], zoneName: string): boolean {
		return (
			getWellTopDepth(w, zoneName) !== null ||
			(w.zones ?? []).some((z) => z.trim().toLowerCase() === zoneName.trim().toLowerCase()) ||
			lookupWellZoneAncillary(w, zoneName) !== null
		);
	}

	function getTargetCurvesForMode(mode: ZoneMatrixInspectMode): readonly string[] {
		if (mode === 'all_computed' || isAncillaryInspectMode(mode)) return COMPUTED_CURVES;
		if (mode === 'core_petro') return CORE_PETRO_CURVES;
		return [mode];
	}

	function evaluateWellZoneStatus(
		w: (typeof projectData.wells)[number],
		zoneName: string,
		mode: ZoneMatrixInspectMode = stratCurveMode
	): {
		penetrated: boolean;
		topDepth: number | null;
		baseDepth: number | null;
		computedCurves: string[];
		rawCurves: string[];
		targetHitCount: number;
		targetTotalCount: number;
		status: 'absent' | 'complete' | 'partial' | 'none';
	} {
		const topEntry = getWellTopEntry(w, zoneName);
		const topDepth = topEntry?.depth ?? null;
		const baseDepth = topEntry?.base_depth ?? null;
		const penetrated = hasWellZone(w, zoneName);
		if (!penetrated) {
			return {
				penetrated: false,
				topDepth: null,
				baseDepth: null,
				computedCurves: [],
				rawCurves: [],
				targetHitCount: 0,
				targetTotalCount: 0,
				status: 'absent'
			};
		}
		const allZoneCurves = projectData.getWellZoneCurves(w, zoneName) ?? [];
		const computedCurves = COMPUTED_CURVES.filter((c) => allZoneCurves.includes(c));
		const rawCurves = ['TVD', 'TVDSS', 'GR', 'RT', 'NPHI', 'RHOB'].filter((c) =>
			allZoneCurves.includes(c)
		);
		const targets = getTargetCurvesForMode(mode);
		const targetHits = targets.filter((c) => allZoneCurves.includes(c));

		let status: 'complete' | 'partial' | 'none' = 'none';
		if (mode === 'all_computed' || isAncillaryInspectMode(mode)) {
			const coreHits = CORE_PETRO_CURVES.filter((c) => allZoneCurves.includes(c)).length;
			if (coreHits === CORE_PETRO_CURVES.length) {
				status = 'complete';
			} else if (computedCurves.length > 0) {
				status = 'partial';
			} else {
				status = 'none';
			}
		} else if (mode === 'core_petro') {
			if (targetHits.length === CORE_PETRO_CURVES.length) {
				status = 'complete';
			} else if (targetHits.length > 0) {
				status = 'partial';
			} else {
				status = 'none';
			}
		} else {
			status = targetHits.length > 0 ? 'complete' : 'none';
		}

		return {
			penetrated: true,
			topDepth,
			baseDepth,
			computedCurves,
			rawCurves,
			targetHitCount: targetHits.length,
			targetTotalCount: targets.length,
			status
		};
	}

	let zoneCoverageSummary = $derived.by(() => {
		const out: Record<
			string,
			{
				penetratedWells: number;
				completeWells: number;
				partialWells: number;
				evaluatedWells: number;
				anyComputedWells: number;
			}
		> = {};
		for (const zone of orderedAllZones) {
			let penetratedWells = 0;
			let completeWells = 0;
			let partialWells = 0;
			let anyComputedWells = 0;
			for (const w of projectData.wells) {
				if (selectedFaultBlock && !wellZoneMatchesFaultBlock(w, zone, selectedFaultBlock)) {
					continue;
				}
				const st = evaluateWellZoneStatus(w, zone, stratCurveMode);
				if (!st.penetrated) continue;
				penetratedWells++;
				if (st.computedCurves.length > 0) anyComputedWells++;
				if (st.status === 'complete') completeWells++;
				else if (st.status === 'partial') partialWells++;
			}
			out[zone] = {
				penetratedWells,
				completeWells,
				partialWells,
				evaluatedWells: completeWells + partialWells,
				anyComputedWells
			};
		}
		return out;
	});

	let totalEvaluatedFormationsCount = $derived(
		orderedAllZones.filter((z) => (zoneCoverageSummary[z]?.anyComputedWells ?? 0) > 0).length
	);

	function zoneHasActiveAncillaryData(zone: string, mode: ZoneMatrixInspectMode): boolean {
		const a = zoneAncillaryRollup[zone];
		if (!a) return false;
		switch (mode) {
			case 'rca_core':
				return a.rca_plugs > 0;
			case 'scal_pc':
				return a.scal_pc_points > 0;
			case 'relperm':
				return a.relperm_points > 0;
			case 'pressure':
				return a.pressure_total > 0;
			case 'contacts':
				return a.contact_count > 0;
			case 'perfs_dst':
				return a.perforation_count > 0;
			case 'readiness':
				return a.rca_plugs > 0 || a.scal_pc_points > 0 || a.pressure_valid > 0;
			default:
				return false;
		}
	}

	function zoneMissingActiveAncillaryData(zone: string, mode: ZoneMatrixInspectMode): boolean {
		const a = zoneAncillaryRollup[zone];
		if (!a || a.penetrated_wells === 0) return false;
		switch (mode) {
			case 'rca_core':
				return a.cored_wells < a.penetrated_wells;
			case 'scal_pc':
				return a.scal_pc_wells < a.penetrated_wells;
			case 'relperm':
				return a.relperm_wells < a.penetrated_wells;
			case 'pressure':
				return a.pressure_valid_wells < a.penetrated_wells;
			case 'contacts':
				return a.contact_wells < a.penetrated_wells;
			case 'perfs_dst':
				return a.perf_wells < a.penetrated_wells;
			case 'readiness':
				return a.cored_wells === 0 || (zoneCoverageSummary[zone]?.completeWells ?? 0) < a.penetrated_wells;
			default:
				return false;
		}
	}

	let totalWithActiveDataCount = $derived(
		isAncillaryMode
			? orderedAllZones.filter((z) => zoneHasActiveAncillaryData(z, stratCurveMode)).length
			: totalEvaluatedFormationsCount
	);

	let filteredStratZones = $derived.by(() => {
		const base = orderedAllZones.filter((z) => {
			if (selectedFaultBlock && (zoneCoverageSummary[z]?.penetratedWells ?? 0) === 0) {
				return false;
			}
			if (isAncillaryMode) {
				if (stratMatrixFilter === 'evaluated') {
					return zoneHasActiveAncillaryData(z, stratCurveMode);
				}
				if (stratMatrixFilter === 'missing') {
					return zoneMissingActiveAncillaryData(z, stratCurveMode);
				}
				return true;
			}
			const s = zoneCoverageSummary[z];
			if (!s) return true;
			if (stratMatrixFilter === 'evaluated') {
				return s.evaluatedWells > 0;
			}
			if (stratMatrixFilter === 'missing') {
				return s.penetratedWells > 0 && s.completeWells < s.penetratedWells;
			}
			return true;
		});
		if (isAncillaryMode && hasUnassignedAncillary && !selectedFaultBlock) {
			if (
				stratMatrixFilter === 'all' ||
				(stratMatrixFilter === 'evaluated' &&
					zoneHasActiveAncillaryData(UNASSIGNED_ZONE_KEY, stratCurveMode))
			) {
				return [...base, UNASSIGNED_ZONE_KEY];
			}
		}
		return base;
	});

	let maxCellValueForHeat = $derived.by(() => {
		let maxV = 1;
		for (const z of filteredStratZones) {
			for (const w of projectData.wells) {
				const cell = lookupWellZoneAncillary(w, z);
				if (!cell) continue;
				const v =
					stratCurveMode === 'rca_core'
						? cell.rca_plugs
						: stratCurveMode === 'scal_pc'
							? cell.scal_pc_points
							: stratCurveMode === 'relperm'
								? cell.relperm_points
								: stratCurveMode === 'pressure'
									? cell.pressure_valid
									: stratCurveMode === 'contacts'
										? cell.contact_count
										: stratCurveMode === 'perfs_dst'
											? cell.perforation_count
											: 0;
				if (v > maxV) maxV = v;
			}
		}
		return maxV;
	});

	function heatBgClass(value: number, palette: 'amber' | 'indigo' | 'purple' | 'teal' | 'sky' | 'orange'): string {
		if (value <= 0) return 'text-[var(--text-muted)]';
		const ratio = value / maxCellValueForHeat;
		if (palette === 'amber') {
			return ratio >= 0.6
				? 'bg-amber-200/80 font-bold text-amber-950'
				: ratio >= 0.25
					? 'bg-amber-100/85 font-semibold text-amber-900'
					: 'bg-amber-50 font-semibold text-amber-800';
		}
		if (palette === 'indigo') {
			return ratio >= 0.6
				? 'bg-indigo-200/80 font-bold text-indigo-950'
				: 'bg-indigo-50 font-semibold text-indigo-800';
		}
		if (palette === 'purple') {
			return ratio >= 0.6
				? 'bg-purple-200/80 font-bold text-purple-950'
				: 'bg-purple-50 font-semibold text-purple-800';
		}
		if (palette === 'teal') {
			return ratio >= 0.6
				? 'bg-teal-200/80 font-bold text-teal-950'
				: 'bg-teal-50 font-semibold text-teal-800';
		}
		if (palette === 'sky') {
			return 'bg-sky-50 font-semibold text-sky-800';
		}
		return 'bg-orange-50 font-semibold text-orange-800';
	}

	function getZoneQcBadges(zone: string): Array<{ label: string; tone: 'warn' | 'ok'; title: string }> {
		const a = zoneAncillaryRollup[zone];
		if (!a || zone === UNASSIGNED_ZONE_KEY) return [];
		const badges: Array<{ label: string; tone: 'warn' | 'ok'; title: string }> = [];
		if (a.mixed_core_basis) {
			badges.push({
				label: 'Basis',
				tone: 'warn',
				title: `API RP 40 mixed core basis across cored wells in ${zone} (stress: ${a.core_stress_states.join(', ') || '—'}; perm: ${a.core_perm_bases.join(', ') || '—'})`
			});
		}
		if (a.spatial_bias_warning && a.dominant_core_well) {
			badges.push({
				label: 'Bias',
				tone: 'warn',
				title: `Spatial concentration: ${a.dominant_core_well} holds ${a.dominant_core_share_pct}% of ${zone} RCA plugs (${a.cored_wells}/${a.penetrated_wells}w cored)`
			});
		}
		if (a.unshifted_core_wells > 0 && stratCurveMode === 'rca_core') {
			badges.push({
				label: 'Shift',
				tone: 'warn',
				title: `${a.unshifted_core_wells} cored well(s) in ${zone} have unshifted driller depths — verify boundary assignment`
			});
		}
		if (a.pressure_zone_conflicts > 0 && stratCurveMode === 'pressure') {
			badges.push({
				label: 'Tag',
				tone: 'warn',
				title: `${a.pressure_zone_conflicts} MDT point(s) have explicit zone tag conflicting with MD formation top interval`
			});
		}
		if (a.blind_well_ml_ready && stratCurveMode === 'rca_core' && !a.mixed_core_basis) {
			badges.push({
				label: 'ML✓',
				tone: 'ok',
				title: `${a.cored_wells} cored wells in ${zone} — meets ≥3-well threshold for blind-well GroupKFold calibration`
			});
		}
		return badges;
	}

	function exportZoneMatrixCsv() {
		const modeLabel = stratCurveMode;
		const headers = [
			'Zone',
			'Penetrated_Wells',
			isAncillaryMode ? `Summary_${modeLabel}` : `Evaluated_${modeLabel}`,
			...projectData.wells.map((w) => w.name)
		];
		const rows = filteredStratZones.map((zone) => {
			const isUn = zone === UNASSIGNED_ZONE_KEY;
			const zLabel = isUn ? 'Out-of-Zone / Unassigned' : zone;
			const a = zoneAncillaryRollup[zone];
			const zSum = zoneCoverageSummary[zone];
			const pen = isUn ? '' : (zSum?.penetratedWells ?? a?.penetrated_wells ?? 0);
			let sumVal = '';
			if (isAncillaryMode && a) {
				if (stratCurveMode === 'rca_core') sumVal = `${a.rca_plugs} (${a.cored_wells}w)`;
				else if (stratCurveMode === 'scal_pc') sumVal = `${a.scal_pc_points} (${a.scal_pc_plugs}p)`;
				else if (stratCurveMode === 'relperm') sumVal = `${a.relperm_points} (${a.relperm_plugs}p)`;
				else if (stratCurveMode === 'pressure') sumVal = `${a.pressure_valid}/${a.pressure_total}`;
				else if (stratCurveMode === 'contacts') sumVal = `${a.contact_count}`;
				else if (stratCurveMode === 'perfs_dst') sumVal = `${a.perforation_count} (${a.dst_count} DST)`;
				else sumVal = `${a.cored_wells}c/${zSum?.completeWells ?? 0}e`;
			} else if (zSum) {
				sumVal = `${zSum.evaluatedWells}/${zSum.penetratedWells}`;
			}
			const wellCells = projectData.wells.map((w) => {
				if (!isUn && selectedFaultBlock && !wellZoneMatchesFaultBlock(w, zone, selectedFaultBlock)) {
					return '';
				}
				if (isAncillaryMode) {
					const cell = lookupWellZoneAncillary(w, zone);
					if (!cell) return '';
					if (stratCurveMode === 'rca_core') return cell.rca_plugs;
					if (stratCurveMode === 'scal_pc') return cell.scal_pc_points > 0 ? `${cell.scal_pc_points} (${cell.scal_pc_plugs}p)` : 0;
					if (stratCurveMode === 'relperm') return cell.relperm_points > 0 ? `${cell.relperm_points} (${cell.relperm_plugs}p)` : 0;
					if (stratCurveMode === 'pressure') return cell.pressure_total > 0 ? `${cell.pressure_valid}/${cell.pressure_total}` : 0;
					if (stratCurveMode === 'contacts') return cell.contact_types.length > 0 ? cell.contact_types.join(';') : cell.contact_count;
					if (stratCurveMode === 'perfs_dst') return cell.perforation_count;
					const st = evaluateWellZoneStatus(w, zone, 'core_petro');
					const flags = [
						st.status === 'complete' ? 'L' : '',
						cell.rca_plugs > 0 ? 'C' : '',
						cell.scal_pc_points > 0 ? 'S' : '',
						cell.pressure_valid > 0 ? 'P' : ''
					].filter(Boolean);
					return flags.join('+') || '0';
				}
				const st = evaluateWellZoneStatus(w, zone, stratCurveMode);
				if (!st.penetrated) return '';
				return st.topDepth != null
					? `${depthFromMeters(st.topDepth, depthDisplay.unit).toFixed(1)} (${st.status})`
					: st.status;
			});
			return [zLabel, pen, sumVal, ...wellCells];
		});
		const csv = buildZoneMatrixCsv(headers, rows);
		const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
		const url = URL.createObjectURL(blob);
		const aEl = document.createElement('a');
		aEl.href = url;
		const projSlug = (projectData.summary?.name || 'field').replace(/[^a-zA-Z0-9_-]+/g, '_');
		aEl.download = `${projSlug}_zone_inventory_${modeLabel}.csv`;
		aEl.click();
		URL.revokeObjectURL(url);
	}

	function toggleInventoryZoneFilter(zoneName: string) {
		if (zoneName === UNASSIGNED_ZONE_KEY) return;
		if (projectData.inventorySelectedZone === zoneName) {
			projectData.inventorySelectedZone = '';
		} else {
			projectData.inventorySelectedZone = zoneName;
		}
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<ParameterSection title="Field Overview" badge={`${projectData.wells.length} Wells`}>
			<div
				class="mb-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-xs"
			>
				{#if !isEditingProject}
					<div class="flex items-start justify-between gap-2">
						<div class="min-w-0">
							<div class="text-[10px] text-[var(--text-muted)] uppercase">
								Active Project
							</div>
							<div class="truncate font-semibold text-[var(--text-primary)]">
								{projectData.summary?.name || 'No Project Selected'}
							</div>
							{#if projectData.summary?.description}
								<div
									class="mt-0.5 truncate text-[10px] text-[var(--text-secondary)]"
								>
									{projectData.summary.description}
								</div>
							{/if}
						</div>
						{#if workbench.projectId}
							<div class="flex shrink-0 items-center gap-1">
								<button
									type="button"
									title="Rename Project or Edit Description"
									onclick={startEditProject}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
								>
									✎ Rename
								</button>
								{#if !confirmDeleteProj}
									<button
										type="button"
										title="Delete Project"
										onclick={() => (confirmDeleteProj = true)}
										class="h-6 rounded-xs border border-red-200 bg-red-50 px-1.5 text-[10px] font-medium text-red-700 hover:bg-red-100"
									>
										Delete
									</button>
								{:else}
									<button
										type="button"
										onclick={executeDeleteProject}
										class="h-6 rounded-xs bg-red-600 px-1.5 text-[10px] font-bold text-white hover:bg-red-700"
									>
										Confirm?
									</button>
									<button
										type="button"
										onclick={() => (confirmDeleteProj = false)}
										class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px]"
									>
										×
									</button>
								{/if}
							</div>
						{/if}
					</div>
				{:else}
					<div class="space-y-1.5">
						<div class="text-[10px] font-semibold text-[var(--text-secondary)]">
							Edit Project Details
						</div>
						<input
							type="text"
							placeholder="Project Name"
							bind:value={projNameDraft}
							onkeydown={(e) => e.key === 'Enter' && saveProjectEdit()}
							class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs font-medium"
						/>
						<input
							type="text"
							placeholder="Description (optional)"
							bind:value={projDescDraft}
							onkeydown={(e) => e.key === 'Enter' && saveProjectEdit()}
							class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
						/>
						<div class="flex justify-end gap-1">
							<button
								type="button"
								onclick={() => (isEditingProject = false)}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px]"
							>
								Cancel
							</button>
							<button
								type="button"
								onclick={saveProjectEdit}
								class="h-6 rounded-xs bg-[var(--accent-primary)] px-2 text-[10px] font-semibold text-white"
							>
								Save
							</button>
						</div>
					</div>
				{/if}
			</div>

			<div class="grid grid-cols-2 gap-1.5 text-xs">
				<div
					class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
				>
					<div class="text-[10px] text-[var(--text-muted)]">Field Min Depth</div>
					<div class="mono-num font-semibold text-[var(--text-primary)]">
						{projectData.summary?.min_depth != null
							? fmtDepth(
									depthFromMeters(
										projectData.summary.min_depth,
										depthDisplay.unit
									),
									depthDisplay.unit
								)
							: '—'}
					</div>
				</div>
				<div
					class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
				>
					<div class="text-[10px] text-[var(--text-muted)]">Field Max Depth</div>
					<div class="mono-num font-semibold text-[var(--text-primary)]">
						{projectData.summary?.max_depth != null
							? fmtDepth(
									depthFromMeters(
										projectData.summary.max_depth,
										depthDisplay.unit
									),
									depthDisplay.unit
								)
							: '—'}
					</div>
				</div>
			</div>

			<!-- Field-Wide Core (RCA & SCAL) and Ancillary KPI Summary -->
			<div class="mt-1.5 grid grid-cols-3 gap-1 text-[10.5px]">
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
				>
					<div class="text-[9.5px] text-[var(--text-muted)]">RCA Core Plugs</div>
					<div
						class="mono-num font-bold {ancillaryTotals.rcaSamples > 0
							? 'text-amber-700'
							: 'text-[var(--text-muted)]'}"
					>
						{ancillaryTotals.rcaSamples}
						<span class="text-[9px] font-normal text-[var(--text-secondary)]">
							({ancillaryTotals.rcaWells}/{ancillaryTotals.totalWells}w)
						</span>
					</div>
				</div>
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
				>
					<div class="text-[9.5px] text-[var(--text-muted)]">SCAL Pc Pairs</div>
					<div
						class="mono-num font-bold {ancillaryTotals.scalPoints > 0
							? 'text-indigo-700'
							: 'text-[var(--text-muted)]'}"
					>
						{ancillaryTotals.scalPoints}
						<span class="text-[9px] font-normal text-[var(--text-secondary)]">
							({ancillaryTotals.scalWells}/{ancillaryTotals.totalWells}w)
						</span>
					</div>
				</div>
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
				>
					<div class="text-[9.5px] text-[var(--text-muted)]">Formation Tops</div>
					<div
						class="mono-num font-bold {ancillaryTotals.topsTotal > 0
							? 'text-emerald-700'
							: 'text-[var(--text-muted)]'}"
					>
						{ancillaryTotals.topsTotal}
						<span class="text-[9px] font-normal text-[var(--text-secondary)]">
							({projectData.allZones.length}z)
						</span>
					</div>
				</div>
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
				>
					<div class="text-[9.5px] text-[var(--text-muted)]">Fluid Contacts</div>
					<div
						class="mono-num font-semibold {ancillaryTotals.contactsTotal > 0
							? 'text-sky-700'
							: 'text-[var(--text-muted)]'}"
					>
						{ancillaryTotals.contactsTotal}
						<span class="text-[9px] font-normal text-[var(--text-secondary)]">
							({ancillaryTotals.contactsWells}/{ancillaryTotals.totalWells}w)
						</span>
					</div>
				</div>
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
				>
					<div class="text-[9.5px] text-[var(--text-muted)]">Perforations</div>
					<div
						class="mono-num font-semibold {ancillaryTotals.perfsTotal > 0
							? 'text-orange-700'
							: 'text-[var(--text-muted)]'}"
					>
						{ancillaryTotals.perfsTotal}
						<span class="text-[9px] font-normal text-[var(--text-secondary)]">
							({ancillaryTotals.perfsWells}/{ancillaryTotals.totalWells}w)
						</span>
					</div>
				</div>
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
				>
					<div class="text-[9.5px] text-[var(--text-muted)]">Pressure Tests</div>
					<div
						class="mono-num font-semibold {ancillaryTotals.pressureTotal > 0
							? 'text-teal-700'
							: 'text-[var(--text-muted)]'}"
					>
						{ancillaryTotals.pressureTotal}
						<span class="text-[9px] font-normal text-[var(--text-secondary)]">
							({ancillaryTotals.pressureWells}/{ancillaryTotals.totalWells}w)
						</span>
					</div>
				</div>
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
				>
					<div class="text-[9.5px] text-[var(--text-muted)]">Well Surveys</div>
					<div
						class="mono-num font-semibold {ancillaryTotals.surveyTotal > 0
							? 'text-[var(--text-primary)]'
							: 'text-[var(--text-muted)]'}"
					>
						{ancillaryTotals.surveyTotal}
						<span class="text-[9px] font-normal text-[var(--text-secondary)]">
							({ancillaryTotals.surveyWells}/{ancillaryTotals.totalWells}w)
						</span>
					</div>
				</div>
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
				>
					<div class="text-[9.5px] text-[var(--text-muted)]">Hole Sections</div>
					<div
						class="mono-num font-semibold {ancillaryTotals.holeTotal > 0
							? 'text-amber-700'
							: 'text-[var(--text-muted)]'}"
					>
						{ancillaryTotals.holeTotal}
						<span class="text-[9px] font-normal text-[var(--text-secondary)]">
							({ancillaryTotals.holeWells}/{ancillaryTotals.totalWells}w)
						</span>
					</div>
				</div>
			</div>

			<div class="mt-2 flex flex-col gap-1.5">
				<button
					type="button"
					onclick={() => (workbench.importerOpen = true)}
					class="h-7 w-full rounded-sm bg-[var(--accent-primary)] px-2.5 text-xs font-semibold text-white hover:bg-blue-700"
				>
					+ Batch Import LAS / Ancillary Files
				</button>
				<button
					type="button"
					disabled={!workbench.projectId || projectData.wells.length === 0}
					onclick={() => workbench.openDeliverablesExport('static_model')}
					title="Open the Deliverables builder (Static / Dynamic / PRMS) with pre-flight QA/QC gate checks"
					class="h-7 w-full rounded-sm border border-blue-300 bg-blue-50 px-2.5 text-xs font-semibold text-blue-950 hover:bg-blue-100 disabled:opacity-45"
				>
					📦 Export Deliverables...
				</button>
				<button
					type="button"
					disabled={!workbench.projectId || projectData.wells.length === 0}
					onclick={() => workbench.openDeliverablesExport('project_archive')}
					title="Project Archive or Interpretation Package (re-importable into quick_pp)"
					class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
				>
					🗄 Export Archive / Interpretation...
				</button>
			</div>
		</ParameterSection>

		<ParameterSection
			title="Well & Curve Availability Matrix"
			badge={projectData.inventorySelectedZone
				? `Zone: ${projectData.inventorySelectedZone}`
				: 'Whole Well'}
		>
			{#if projectData.allZones.length > 0}
				<div
					class="mb-1.5 flex items-center justify-between gap-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]"
				>
					<label
						for="inv-zone-filter-select"
						class="shrink-0 font-semibold text-[var(--text-secondary)]"
					>
						Formation Scope:
					</label>
					<select
						id="inv-zone-filter-select"
						bind:value={projectData.inventorySelectedZone}
						class="h-5.5 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] font-medium text-[var(--text-primary)]"
					>
						<option value="">All Formations (Whole Well)</option>
						{#each orderedAllZones as z}
							{@const zStat = zoneCoverageSummary[z]}
							{@const zAnc = zoneAncillaryRollup[z]}
							<option value={z}>
								{z} ({zStat?.anyComputedWells ?? 0}/{zStat?.penetratedWells ?? 0} eval{#if (zAnc?.rca_plugs ?? 0) > 0} · {zAnc.rca_plugs} RCA{/if})
							</option>
						{/each}
					</select>
					{#if projectData.inventorySelectedZone}
						<button
							type="button"
							title="Clear formation filter and show whole-well curve availability"
							onclick={() => (projectData.inventorySelectedZone = '')}
							class="h-5.5 shrink-0 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[9.5px] font-semibold text-[var(--accent-primary)] hover:bg-blue-50"
						>
							× Clear
						</button>
					{/if}
				</div>
			{/if}

			<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1">
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-0.5"
					role="tablist"
					aria-label="Curve availability groups"
				>
					{#each INSPECTOR_CURVE_TABS as tab (tab.id)}
						<button
							type="button"
							role="tab"
							aria-selected={inspectorCurveTab === tab.id}
							onclick={() => (inspectorCurveTab = tab.id)}
							class="h-5 rounded-xs px-1.5 text-[9.5px] font-semibold transition-colors {inspectorCurveTab ===
							tab.id
								? 'bg-[var(--accent-primary)] text-white'
								: 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]'}"
						>
							{tab.label}
						</button>
					{/each}
				</div>
				<div class="flex items-center gap-1">
					{#if inspectorCurveTab !== 'summary'}
						<button
							type="button"
							aria-pressed={hideEmptyCurves}
							onclick={() => (hideEmptyCurves = !hideEmptyCurves)}
							title="Hide curves that are missing in all wells for the current scope"
							class="h-5.5 rounded-xs border px-1.5 text-[9px] font-medium transition-colors {hideEmptyCurves
								? 'border-blue-300 bg-blue-50 text-blue-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
						>
							{hideEmptyCurves ? 'Empty Hidden' : 'Hide Empty'}
						</button>
					{/if}
					<button
						type="button"
						aria-pressed={workbench.mwInventoryCenterView === 'coverage'}
						onclick={() =>
							(workbench.mwInventoryCenterView =
								workbench.mwInventoryCenterView === 'coverage'
									? 'well-section'
									: 'coverage')}
						title="Toggle Full-Width Curve Coverage Heatmap & Depth Span Audit in the main canvas"
						class="h-5.5 rounded-xs border px-1.5 text-[9px] font-semibold transition-colors {workbench.mwInventoryCenterView ===
						'coverage'
							? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
							: 'border-blue-300 bg-blue-50 text-blue-800 hover:bg-blue-100'}"
					>
						{workbench.mwInventoryCenterView === 'coverage'
							? '✓ Full Matrix'
							: '⊞ Full Matrix'}
					</button>
				</div>
			</div>

			<div class="overflow-x-auto border border-[var(--border-hairline)]">
				<table class="w-full border-collapse text-left text-[11px]">
					<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
						<tr class="h-6 border-b border-[var(--border-hairline)]">
							<th
								class="sticky left-0 z-10 bg-[var(--bg-subtle)] px-1.5 font-semibold shadow-[1px_0_0_var(--border-hairline)]"
							>
								Well
							</th>
							<th class="px-1 text-right font-semibold">
								{projectData.inventorySelectedZone
									? `Top (${depthDisplay.unit})`
									: 'Rows'}
							</th>
							{#if inspectorCurveTab === 'summary'}
								{#each CURVE_GROUPS as grp (grp.id)}
									<th
										class="px-1 text-center text-[9px] font-semibold"
										title={`${grp.label}: ${grp.curves.join(', ')} (click to inspect individual curves)`}
									>
										<button
											type="button"
											onclick={() =>
												(inspectorCurveTab = groupIdToInspectorTab(grp.id))}
											class="hover:text-[var(--accent-primary)] hover:underline"
										>
											{grp.shortLabel}
										</button>
									</th>
								{/each}
							{:else}
								{#each activeTabCurves as kc (kc)}
									<th
										class="px-1 text-center text-[9px] font-semibold"
										title={formatCurveHeaderTitle(kc)}
									>
										{kc}
									</th>
								{/each}
							{/if}
						</tr>
					</thead>
					<tbody class="divide-y divide-[var(--border-hairline)]">
						{#if projectData.wells.length === 0}
							<tr>
								<td
									colspan={(inspectorCurveTab === 'summary'
										? CURVE_GROUPS.length
										: activeTabCurves.length) + 2}
									class="p-3 text-center text-xs text-[var(--text-muted)]"
								>
									No wells in project. Click Batch Import above.
								</td>
							</tr>
						{:else}
							{#each projectData.wells as w (w.well_id)}
								{@const activeZone = projectData.inventorySelectedZone}
								{@const zonePenetrated = activeZone
									? hasWellZone(w, activeZone)
									: true}
								{@const zoneTopD = activeZone
									? getWellTopDepth(w, activeZone)
									: null}
								<tr
									onclick={() => openWellInSingleMode(w.name)}
									title="Click to inspect well in Single-Well mode"
									class="h-6 cursor-pointer hover:bg-[var(--bg-subtle)] {workbench.wellId ===
									w.name
										? 'bg-blue-50/70'
										: ''} {!zonePenetrated ? 'opacity-45' : ''}"
								>
									<td
										class="mono-num sticky left-0 z-10 px-1.5 font-semibold text-[var(--accent-primary)] shadow-[1px_0_0_var(--border-hairline)] {workbench.wellId ===
										w.name
											? 'bg-blue-50'
											: 'bg-[var(--bg-surface)]'}"
									>
										{#if editingWellName === w.name}
											<!-- svelte-ignore a11y_click_events_have_key_events -->
											<!-- svelte-ignore a11y_no_static_element_interactions -->
											<div
												onclick={(e) => e.stopPropagation()}
												class="flex items-center gap-0.5 py-0.5"
											>
												<input
													type="text"
													bind:value={wellNameDraft}
													onkeydown={(e) => {
														if (e.key === 'Enter')
															saveWellRename(w.name);
														if (e.key === 'Escape')
															editingWellName = null;
													}}
													class="mono-num h-5 w-24 rounded-xs border border-[var(--accent-primary)] bg-white px-1 text-[11px] font-semibold text-[var(--text-primary)]"
												/>
												<button
													type="button"
													title="Save Well Name"
													onclick={() => saveWellRename(w.name)}
													class="flex h-5 w-5 items-center justify-center rounded-xs bg-[var(--accent-primary)] text-[10px] font-bold text-white"
												>
													✓
												</button>
												<button
													type="button"
													title="Cancel Rename"
													onclick={() => (editingWellName = null)}
													class="flex h-5 w-5 items-center justify-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[10px]"
												>
													×
												</button>
											</div>
										{:else}
											<div
												class="group flex items-center justify-between gap-1"
											>
												<span class="truncate">{w.name}</span>
												<!-- svelte-ignore a11y_click_events_have_key_events -->
												<!-- svelte-ignore a11y_no_static_element_interactions -->
												<span
													onclick={(e) => e.stopPropagation()}
													class="flex shrink-0 items-center gap-0.5 opacity-75 group-hover:opacity-100"
												>
													{#if confirmDeleteWellName === w.name}
														<button
															type="button"
															title="Confirm Delete Well"
															onclick={() =>
																executeDeleteWell(w.name)}
															class="h-4 rounded-xs bg-red-600 px-1 text-[9px] font-bold text-white hover:bg-red-700"
														>
															Del?
														</button>
														<button
															type="button"
															title="Cancel"
															onclick={() =>
																(confirmDeleteWellName = null)}
															class="h-4 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[9px] text-[var(--text-secondary)]"
														>
															×
														</button>
													{:else}
														<button
															type="button"
															title="Rename Well {w.name}"
															onclick={() => startRenameWell(w.name)}
															class="flex h-4 w-4 items-center justify-center rounded-xs text-[10px] text-[var(--text-muted)] hover:bg-blue-100 hover:text-[var(--accent-primary)]"
														>
															✎
														</button>
														<button
															type="button"
															title="Delete Well {w.name}"
															onclick={() =>
																(confirmDeleteWellName = w.name)}
															class="flex h-4 w-4 items-center justify-center rounded-xs text-[10px] text-[var(--text-muted)] hover:bg-red-100 hover:text-red-700"
														>
															×
														</button>
													{/if}
												</span>
											</div>
										{/if}
									</td>
									<td
										class="mono-num px-1 text-right text-[var(--text-secondary)]"
									>
										{#if activeZone}
											{#if zoneTopD !== null}
												{depthFromMeters(
													zoneTopD,
													depthDisplay.unit
												).toFixed(1)}
											{:else if zonePenetrated}
												✓
											{:else}
												—
											{/if}
										{:else}
											{w.depth_count ?? (w as any).row_count ?? 0}
										{/if}
									</td>
									{#if inspectorCurveTab === 'summary'}
										{#each CURVE_GROUPS as grp (grp.id)}
											{@const presentList = zonePenetrated
												? grp.curves.filter((c) =>
														projectData.wellHasCurveInZone(
															w,
															c,
															activeZone
														)
													)
												: []}
											{@const missingList = zonePenetrated
												? grp.curves.filter(
														(c) => !presentList.includes(c)
													)
												: [...grp.curves]}
											{@const hit = presentList.length}
											{@const tot = grp.curves.length}
											<td
												class="px-1 text-center"
												title={!zonePenetrated
													? `${w.name}: Formation '${activeZone}' not present in this well`
													: `${w.name} · ${grp.label}: ${hit}/${tot}${presentList.length ? `\nPresent: ${presentList.join(', ')}` : ''}${missingList.length ? `\nMissing: ${missingList.join(', ')}` : ''}`}
											>
												{#if !zonePenetrated}
													<span class="text-[9px] text-[var(--text-muted)]"
														>—</span
													>
												{:else}
													<span
														class="mono-num inline-flex items-center gap-0.5 rounded-xs px-1 py-0.5 text-[9px] font-semibold {hit ===
														tot
															? 'bg-emerald-50 text-emerald-700'
															: hit > 0
																? 'bg-amber-50 text-amber-800'
																: 'bg-slate-100 text-slate-400'}"
													>
														<span>{hit === tot ? '●' : hit > 0 ? '◐' : '○'}</span>
														<span>{hit}/{tot}</span>
													</span>
												{/if}
											</td>
										{/each}
									{:else}
										{#each activeTabCurves as kc (kc)}
											{@const has = projectData.wellHasCurveInZone(
												w,
												kc,
												activeZone
											)}
											{@const status = getCurveCellStatus(
												w,
												kc,
												has,
												activeZone
											)}
											{@const isTvdFromSurvey =
												(kc === 'TVD' || kc === 'TVDSS') &&
												(w.survey_count ?? 0) >= 2}
											{@const spanText =
												status.minDepth !== null && status.maxDepth !== null
													? ` · ${depthFromMeters(status.minDepth, depthDisplay.unit).toFixed(0)}–${depthFromMeters(status.maxDepth, depthDisplay.unit).toFixed(0)} ${depthDisplay.unit}`
													: ''}
											{@const pctText =
												status.coveragePct !== null
													? ` (${status.coveragePct.toFixed(0)}%)`
													: ''}
											{@const srcText =
												status.source &&
												status.source.toUpperCase() !== kc.toUpperCase()
													? ` [src: ${status.source}]`
													: ''}
											<td
												class="px-1 text-center"
												title={!zonePenetrated
													? `${w.name}: Formation '${activeZone}' not present in this well`
													: kc === 'TVD'
														? has
															? isTvdFromSurvey
																? `${w.name}${activeZone ? ` [${activeZone}]` : ''}: TVD available (computed from ${w.survey_count} directional survey stations)`
																: `${w.name}${activeZone ? ` [${activeZone}]` : ''}: TVD available${pctText}${spanText}`
															: `${w.name}${activeZone ? ` [${activeZone}]` : ''}: No TVD curve or directional survey — SHF & Stick Plot disabled for this well`
														: kc === 'TVDSS'
															? has
																? `${w.name}${activeZone ? ` [${activeZone}]` : ''}: TVDSS available (TVD − DF elevation${w.df_elev != null ? ` [${depthFromMeters(Number(w.df_elev), depthDisplay.unit).toFixed(1)}${depthDisplay.unit}]` : ''})`
																: `${w.name}${activeZone ? ` [${activeZone}]` : ''}: No TVDSS / TVD curve or directional survey`
															: has
																? `${w.name}${activeZone ? ` [${activeZone}]` : ''}: ${kc} available${pctText}${spanText}${srcText}`
																: `${w.name}${activeZone ? ` [${activeZone}]` : ''}: ${kc} missing`}
											>
												{#if !zonePenetrated}
													<span class="text-[9px] text-[var(--text-muted)]"
														>—</span
													>
												{:else if status.tier === 'full'}
													<span
														class="inline-block text-[10px] leading-none text-emerald-600"
														aria-label={`${kc} full coverage`}
													>
														{coverageTierGlyph('full')}
													</span>
												{:else if status.tier === 'partial'}
													<span
														class="inline-block text-[10px] leading-none text-amber-600"
														aria-label={`${kc} partial coverage`}
													>
														{coverageTierGlyph('partial')}
													</span>
												{:else if status.tier === 'sparse'}
													<span
														class="inline-block text-[10px] leading-none text-rose-600"
														aria-label={`${kc} sparse coverage`}
													>
														{coverageTierGlyph('sparse')}
													</span>
												{:else}
													<span
														class="inline-block text-[10px] leading-none text-slate-300"
														aria-label={`${kc} missing`}
													>
														{coverageTierGlyph('missing')}
													</span>
												{/if}
											</td>
										{/each}
									{/if}
								</tr>
							{/each}
						{/if}
					</tbody>
					{#if projectData.wells.length > 0 && inspectorCurveTab !== 'summary' && activeTabCurves.length > 0}
						<tfoot class="border-t border-[var(--border-hairline)] bg-[var(--bg-app)]">
							<tr class="h-6">
								<th
									scope="row"
									class="sticky left-0 z-10 bg-[var(--bg-app)] px-1.5 text-[9.5px] font-semibold text-[var(--text-secondary)] shadow-[1px_0_0_var(--border-hairline)]"
								>
									Coverage
								</th>
								<td class="mono-num px-1 text-right text-[9px] text-[var(--text-muted)]">
									{projectData.wells.length}w
								</td>
								{#each activeTabCurves as kc (kc)}
									{@const stat = fieldCurveCounts[kc] ?? { present: 0, total: 0 }}
									{@const pct = stat.total > 0 ? Math.round((stat.present / stat.total) * 100) : 0}
									<td
										class="px-0.5 text-center"
										title={`${kc}: ${stat.present}/${stat.total} wells (${pct}%)`}
									>
										<div class="flex flex-col items-center gap-0.5">
											<span
												class="mono-num text-[8.5px] font-semibold {stat.present ===
													stat.total && stat.total > 0
													? 'text-emerald-700'
													: stat.present > 0
														? 'text-amber-700'
														: 'text-[var(--text-muted)]'}"
											>
												{stat.present}/{stat.total}
											</span>
											<div class="h-1 w-5 overflow-hidden rounded-full bg-slate-200">
												<div
													class="h-full {pct === 100
														? 'bg-emerald-500'
														: pct > 0
															? 'bg-amber-500'
															: 'bg-slate-300'}"
													style={`width: ${pct}%`}
												></div>
											</div>
										</div>
									</td>
								{/each}
							</tr>
						</tfoot>
					{/if}
				</table>
			</div>
			{#if inspectorCurveTab !== 'summary'}
				<div
					class="mt-1 flex flex-wrap items-center justify-between gap-1 text-[9px] text-[var(--text-muted)]"
				>
					<span class="flex items-center gap-2">
						<span><span class="text-emerald-600">●</span> ≥90%</span>
						<span><span class="text-amber-600">◐</span> 50–89%</span>
						<span><span class="text-rose-600">◔</span> &lt;50%</span>
						<span><span class="text-slate-300">○</span> Missing</span>
					</span>
					<span>Click any well row to open</span>
				</div>
			{/if}
		</ParameterSection>

		<ParameterSection
			title="RCA, SCAL & Ancillary Data Matrix"
			badge={activeScopeZone
				? `Zone: ${activeScopeZone} · ${scopedAncillaryTotals.rcaSamples} RCA · ${scopedAncillaryTotals.scalPoints} SCAL`
				: `${ancillaryTotals.rcaSamples} RCA · ${ancillaryTotals.scalPoints} SCAL`}
		>
			{#if activeScopeZone}
				{@const fs = scopedAncillaryTotals.fieldSummary}
				<div
					class="mb-1.5 flex flex-wrap items-center justify-between gap-1 rounded-xs border border-blue-200 bg-blue-50/70 px-2 py-1 text-[9.5px]"
				>
					<div class="flex flex-wrap items-center gap-1.5 text-blue-950">
						<span class="font-semibold">Zone Scope: {activeScopeZone}</span>
						{#if fs}
							<span class="mono-num text-[var(--text-secondary)]">
								{fs.cored_wells}/{fs.penetrated_wells}w cored
								{#if fs.rca_phi_k_pairs > 0}
									· {fs.rca_phi_k_pairs} φ-k
								{/if}
								{#if fs.mean_core_coverage_pct != null}
									· {fs.mean_core_coverage_pct.toFixed(0)}% avg cov
								{/if}
							</span>
							{#if fs.mixed_core_basis}
								<span
									class="rounded-xs bg-red-100 px-1 py-0.5 text-[8.5px] font-semibold text-red-800"
									title={`API RP 40 mixed core basis across wells in ${activeScopeZone}`}
								>
									⚠ Mixed Basis
								</span>
							{/if}
							{#if fs.spatial_bias_warning && fs.dominant_core_well}
								<span
									class="rounded-xs bg-amber-100 px-1 py-0.5 text-[8.5px] font-semibold text-amber-900"
									title={`${fs.dominant_core_well} holds ${fs.dominant_core_share_pct}% of ${activeScopeZone} RCA plugs`}
								>
									⚠ {fs.dominant_core_well} ({fs.dominant_core_share_pct}%)
								</span>
							{/if}
							{#if fs.blind_well_ml_ready && !fs.mixed_core_basis}
								<span
									class="rounded-xs bg-emerald-100 px-1 py-0.5 text-[8.5px] font-semibold text-emerald-800"
									title={`${fs.cored_wells} cored wells in ${activeScopeZone} (≥3 wells for blind-well GroupKFold)`}
								>
									ML Ready ✓
								</span>
							{/if}
						{/if}
					</div>
					<button
						type="button"
						onclick={() => (projectData.inventorySelectedZone = '')}
						class="h-5 rounded-xs border border-blue-200 bg-white px-1.5 text-[9px] font-semibold text-[var(--accent-primary)] hover:bg-blue-50"
					>
						× Whole Well
					</button>
				</div>
			{/if}

			<div class="overflow-x-auto border border-[var(--border-hairline)]">
				<table class="w-full border-collapse text-left text-[10.5px]">
					<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
						<tr class="h-6 border-b border-[var(--border-hairline)]">
							<th class="px-1.5 font-semibold">Well</th>
							<th
								class="px-1 text-right font-semibold"
								title="Routine Core Analysis (CPORE / CPERM plugs)"
							>
								RCA
							</th>
							<th
								class="px-1 text-right font-semibold"
								title="SCAL Capillary Pressure (Pc-Sw pairs & plugs)"
							>
								SCAL Pc
							</th>
							{#if activeScopeZone}
								<th
									class="px-1 text-right font-semibold"
									title="SCAL Relative Permeability (Kr points & plugs in zone)"
								>
									RelPerm
								</th>
							{:else}
								<th
									class="px-1 text-right font-semibold"
									title="Picked Formation Tops / Stratigraphic Zones"
								>
									Tops
								</th>
							{/if}
							<th
								class="px-1 text-center font-semibold"
								title="Fluid Contacts (OWC / GOC / FWL)"
							>
								Contacts
							</th>
							<th
								class="px-1 text-right font-semibold"
								title="MDT / RFT Formation Pressure Tests (valid / total)"
							>
								Press
							</th>
							{#if activeScopeZone}
								<th
									class="px-1 text-right font-semibold"
									title="Perforations & DST / Well Tests overlapping zone"
								>
									Perf
								</th>
							{:else}
								<th
									class="px-1 text-right font-semibold"
									title="Directional Survey Stations (MD / Inc / Azim)"
								>
									Survey
								</th>
							{/if}
						</tr>
					</thead>
					<tbody class="divide-y divide-[var(--border-hairline)]">
						{#if projectData.wells.length === 0}
							<tr>
								<td
									colspan="7"
									class="p-3 text-center text-xs text-[var(--text-muted)]"
								>
									No wells in project.
								</td>
							</tr>
						{:else}
							{#each projectData.wells as w (w.well_id)}
								{@const zCell = activeScopeZone
									? lookupWellZoneAncillary(w, activeScopeZone)
									: null}
								{@const zPenetrated = activeScopeZone
									? hasWellZone(w, activeScopeZone)
									: true}
								{@const zTopEntry = activeScopeZone
									? getWellTopEntry(w, activeScopeZone)
									: null}
								{@const rca = activeScopeZone
									? (zCell?.rca_plugs ?? 0)
									: (w.core_sample_count ?? w.core_samples_count ?? 0)}
								{@const scalPts = activeScopeZone
									? (zCell?.scal_pc_points ?? 0)
									: (w.scal_pc_count ?? 0)}
								{@const scalPlugs = activeScopeZone
									? (zCell?.scal_pc_plugs ?? 0)
									: (w.scal_sample_count ?? 0)}
								{@const rpPts = activeScopeZone
									? (zCell?.relperm_points ?? 0)
									: (w.relperm_count ?? 0)}
								{@const rpPlugs = activeScopeZone
									? (zCell?.relperm_plugs ?? 0)
									: (w.relperm_sample_count ?? 0)}
								{@const tops =
									w.formation_top_count ??
									w.formation_tops_count ??
									w.zones?.length ??
									0}
								{@const contacts = activeScopeZone
									? (zCell?.contact_count ?? 0)
									: (w.fluid_contact_count ?? w.fluid_contacts_count ?? 0)}
								{@const zoneContactTypes = zCell?.contact_types ?? []}
								{@const contactsList = w.fluid_contacts ?? []}
								{@const pressTotal = activeScopeZone
									? (zCell?.pressure_total ?? 0)
									: (w.pressure_test_count ?? w.pressure_tests_count ?? 0)}
								{@const pressValid = activeScopeZone
									? (zCell?.pressure_valid ?? 0)
									: (w.pressure_valid_count ?? pressTotal)}
								{@const perfs = activeScopeZone
									? (zCell?.perforation_count ?? 0)
									: (w.perforation_count ?? 0)}
								{@const dsts = activeScopeZone ? (zCell?.dst_count ?? 0) : 0}
								{@const surv = w.survey_count ?? 0}
								{@const topsTooltip =
									(w.formation_tops ?? []).length > 0
										? (w.formation_tops ?? [])
												.map(
													(t) =>
														`${t.name}: ${t.depth != null ? `${depthFromMeters(Number(t.depth), depthDisplay.unit).toFixed(1)}${depthDisplay.unit}` : '—'}`
												)
												.join(' | ')
										: (w.zones ?? []).join(', ') || 'No formation tops'}
								{@const contactsTooltip = activeScopeZone
									? zoneContactTypes.length > 0
										? `${activeScopeZone}: ${zoneContactTypes.join(', ')}`
										: `No fluid contacts in ${activeScopeZone}`
									: contactsList.length > 0
										? contactsList
												.map(
													(c) =>
														`${c.type} @ ${c.depth != null ? `${depthFromMeters(Number(c.depth), depthDisplay.unit).toFixed(1)}${depthDisplay.unit}` : '—'}`
												)
												.join(' | ')
										: 'No fluid contacts'}
								{@const rcaTooltip = activeScopeZone
									? buildZoneAncillaryTooltip(
											w.name,
											activeScopeZone,
											zCell,
											zTopEntry?.depth ?? null,
											zTopEntry?.base_depth ?? null,
											depthDisplay.unit
										)
									: rca > 0
										? `${rca} RCA core samples (${w.core_availability_pct ?? 0}% log coverage)`
										: 'No RCA core plugs'}
								<tr
									onclick={() => openWellInSingleMode(w.name, 'ancillary')}
									title={`Click to open ${w.name} in Single-Well Ancillary editor`}
									class="h-6 cursor-pointer hover:bg-[var(--bg-subtle)] {workbench.wellId ===
									w.name
										? 'bg-blue-50/70'
										: ''} {!zPenetrated ? 'opacity-45' : ''}"
								>
									<td
										class="mono-num truncate px-1.5 font-semibold text-[var(--accent-primary)]"
									>
										{w.name}
									</td>
									<td class="mono-num px-1 text-right" title={rcaTooltip}>
										{#if !zPenetrated}
											<span class="text-[var(--text-muted)]">—</span>
										{:else if rca > 0}
											<span
												class="rounded-xs bg-amber-50 px-1 py-0.5 font-semibold text-amber-800"
											>
												{rca}
											</span>
										{:else}
											<span class="text-[var(--text-muted)]"
												>{activeScopeZone ? '0' : '—'}</span
											>
										{/if}
									</td>
									<td
										class="mono-num px-1 text-right"
										title={!zPenetrated
											? `${w.name}: ${activeScopeZone} not penetrated`
											: scalPts > 0
												? `${scalPts} Pc-Sw pairs across ${scalPlugs} core plug(s)`
												: 'No SCAL Pc data'}
									>
										{#if !zPenetrated}
											<span class="text-[var(--text-muted)]">—</span>
										{:else if scalPts > 0}
											<span
												class="rounded-xs bg-indigo-50 px-1 py-0.5 font-semibold text-indigo-800"
											>
												{scalPts}{#if scalPlugs > 0}<span
														class="text-[9px] font-normal text-indigo-600"
													>
														({scalPlugs}p)</span
													>{/if}
											</span>
										{:else}
											<span class="text-[var(--text-muted)]"
												>{activeScopeZone ? '0' : '—'}</span
											>
										{/if}
									</td>
									{#if activeScopeZone}
										<td
											class="mono-num px-1 text-right"
											title={!zPenetrated
												? `${w.name}: ${activeScopeZone} not penetrated`
												: rpPts > 0
													? `${rpPts} RelPerm points across ${rpPlugs} plug(s)`
													: `No RelPerm data in ${activeScopeZone}`}
										>
											{#if !zPenetrated}
												<span class="text-[var(--text-muted)]">—</span>
											{:else if rpPts > 0}
												<span
													class="rounded-xs bg-purple-50 px-1 py-0.5 font-semibold text-purple-800"
												>
													{rpPts}{#if rpPlugs > 0}<span
															class="text-[9px] font-normal text-purple-600"
														>
															({rpPlugs}p)</span
														>{/if}
												</span>
											{:else}
												<span class="text-[var(--text-muted)]">0</span>
											{/if}
										</td>
									{:else}
										<td class="mono-num px-1 text-right" title={topsTooltip}>
											{#if tops > 0}
												<span
													class="rounded-xs bg-emerald-50 px-1 py-0.5 font-semibold text-emerald-800"
												>
													{tops}
												</span>
											{:else}
												<span class="text-[var(--text-muted)]">—</span>
											{/if}
										</td>
									{/if}
									<td class="mono-num px-1 text-center" title={contactsTooltip}>
										{#if !zPenetrated}
											<span class="text-[var(--text-muted)]">—</span>
										{:else if activeScopeZone && zoneContactTypes.length > 0}
											<span
												class="rounded-xs bg-sky-50 px-1 py-0.5 text-[9.5px] font-semibold text-sky-800"
											>
												{zoneContactTypes.join(',')}
											</span>
										{:else if !activeScopeZone && contactsList.length > 0}
											<span
												class="rounded-xs bg-sky-50 px-1 py-0.5 text-[9.5px] font-semibold text-sky-800"
											>
												{contactsList.map((c) => c.type).join(',')}
											</span>
										{:else if contacts > 0}
											<span
												class="rounded-xs bg-sky-50 px-1 py-0.5 font-semibold text-sky-800"
											>
												{contacts}
											</span>
										{:else}
											<span class="text-[var(--text-muted)]"
												>{activeScopeZone ? '0' : '—'}</span
											>
										{/if}
									</td>
									<td
										class="mono-num px-1 text-right"
										title={!zPenetrated
											? `${w.name}: ${activeScopeZone} not penetrated`
											: pressTotal > 0
												? `${pressValid} valid / ${pressTotal} total MDT/RFT pressure tests`
												: 'No pressure tests'}
									>
										{#if !zPenetrated}
											<span class="text-[var(--text-muted)]">—</span>
										{:else if pressTotal > 0}
											<span
												class="font-semibold {pressValid > 0
													? 'text-teal-700'
													: 'text-amber-700'}"
											>
												{#if pressValid !== pressTotal}
													{pressValid}/{pressTotal}
												{:else}
													{pressTotal}
												{/if}
											</span>
										{:else}
											<span class="text-[var(--text-muted)]"
												>{activeScopeZone ? '0' : '—'}</span
											>
										{/if}
									</td>
									{#if activeScopeZone}
										<td
											class="mono-num px-1 text-right"
											title={!zPenetrated
												? `${w.name}: ${activeScopeZone} not penetrated`
												: perfs > 0
													? `${perfs} perforation interval(s)${dsts > 0 ? ` (${dsts} with DST/well-test)` : ''}`
													: `No perforations in ${activeScopeZone}`}
										>
											{#if !zPenetrated}
												<span class="text-[var(--text-muted)]">—</span>
											{:else if perfs > 0}
												<span
													class="rounded-xs bg-orange-50 px-1 py-0.5 font-semibold text-orange-800"
												>
													{perfs}{#if dsts > 0}<span
															class="text-[8.5px] font-normal text-orange-600"
														>
															·DST</span
														>{/if}
												</span>
											{:else}
												<span class="text-[var(--text-muted)]">0</span>
											{/if}
										</td>
									{:else}
										<td class="mono-num px-1 text-right">
											{#if surv > 0}
												<span
													class="font-medium text-[var(--text-secondary)]"
												>
													{surv}
												</span>
											{:else}
												<span class="text-[var(--text-muted)]">—</span>
											{/if}
										</td>
									{/if}
								</tr>
							{/each}
						{/if}
					</tbody>
				</table>
			</div>
		</ParameterSection>

		{#if projectData.allZones.length > 0 && projectData.wells.length > 0}
			<ParameterSection
				title="Zone × Well Data Availability Matrix"
				badge={isAncillaryMode
					? `${totalWithActiveDataCount}/${orderedAllZones.length} With Data · ${orderedAllZones.length} Zones`
					: `${totalEvaluatedFormationsCount}/${orderedAllZones.length} Eval · ${orderedAllZones.length} Zones`}
				defaultOpen={true}
			>
				<!-- Filter, Order, Fault Block & Inspector Bar -->
				<div
					class="mb-1.5 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[9.5px]"
				>
					<div class="flex flex-wrap items-center justify-between gap-1">
						<div class="flex flex-wrap items-center gap-1">
							<span class="font-semibold text-[var(--text-secondary)]">Show:</span>
							{#each [['all', `All (${orderedAllZones.length})`], ['evaluated', isAncillaryMode ? `With Data (${totalWithActiveDataCount})` : `Evaluated (${totalEvaluatedFormationsCount})`], ['missing', isAncillaryMode ? 'Uncored / Gaps' : 'Missing / Partial']] as [fKey, fLbl]}
								<button
									type="button"
									onclick={() => (stratMatrixFilter = fKey as StratMatrixFilter)}
									class="rounded-xs border px-1.5 py-0.5 text-[9px] font-medium transition-colors {stratMatrixFilter ===
									fKey
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									{fLbl}
								</button>
							{/each}
						</div>

						<div class="flex items-center gap-1">
							<button
								type="button"
								onclick={() =>
									(zoneSortOrder =
										zoneSortOrder === 'stratigraphic'
											? 'alphabetical'
											: 'stratigraphic')}
								title="Toggle zone ordering between Stratigraphic (shallow-to-deep median MD) and Alphabetical (A–Z)"
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[8.5px] font-semibold text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
							>
								{zoneSortOrder === 'stratigraphic' ? '↓ Strat' : 'A–Z'}
							</button>
							<button
								type="button"
								onclick={exportZoneMatrixCsv}
								title="Download current Zone × Well availability table as CSV"
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[8.5px] font-semibold text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
							>
								CSV ↓
							</button>
						</div>
					</div>

					{#if availableFaultBlocks.length > 0}
						<div class="flex items-center gap-1.5 pt-0.5">
							<label
								for="inv-fault-block-select"
								class="shrink-0 font-semibold text-[var(--text-secondary)]"
							>
								Block:
							</label>
							<select
								id="inv-fault-block-select"
								bind:value={selectedFaultBlock}
								class="h-5 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[9px] font-medium text-[var(--text-primary)]"
							>
								<option value="">All Fault Blocks</option>
								{#each availableFaultBlocks as fb}
									<option value={fb}>{fb}</option>
								{/each}
							</select>
							{#if selectedFaultBlock}
								<button
									type="button"
									onclick={() => (selectedFaultBlock = '')}
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5 text-[8.5px] font-semibold text-[var(--accent-primary)]"
								>
									×
								</button>
							{/if}
						</div>
					{/if}

					<div class="flex flex-wrap items-center gap-1 pt-0.5">
						<span class="font-semibold text-[var(--text-secondary)]">Core & Anc:</span>
						{#each [['rca_core', 'RCA Core'], ['scal_pc', 'SCAL Pc'], ['relperm', 'RelPerm'], ['pressure', 'Pressure'], ['contacts', 'Contacts'], ['perfs_dst', 'Perfs/DST'], ['readiness', 'Readiness']] as [aKey, aLbl]}
							<button
								type="button"
								onclick={() => (stratCurveMode = aKey as ZoneMatrixInspectMode)}
								class="rounded-xs border px-1.5 py-0.5 text-[8.5px] font-medium transition-colors {stratCurveMode ===
								aKey
									? 'border-amber-700 bg-amber-700 font-semibold text-white'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
							>
								{aLbl}
							</button>
						{/each}
					</div>

					<div class="flex flex-wrap items-center gap-1 pt-0.5">
						<span class="font-semibold text-[var(--text-secondary)]">Logs:</span>
						{#each [['all_computed', 'All Computed'], ['core_petro', 'Core Petro'], ['VCLAY', 'VCLAY'], ['PHIT', 'PHIT'], ['PERM', 'PERM'], ['SWT', 'SWT'], ['ROCK_FLAG', 'ROCK_FLAG'], ['PERM_TRANS', 'PERM_TRANS'], ['SHF', 'SHF']] as [cKey, cLbl]}
							<button
								type="button"
								onclick={() => (stratCurveMode = cKey as ZoneMatrixInspectMode)}
								class="mono-num rounded-xs border px-1 py-0.5 text-[8.5px] font-medium transition-colors {stratCurveMode ===
								cKey
									? 'border-slate-800 bg-slate-800 font-semibold text-white'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
							>
								{cLbl}
							</button>
						{/each}
					</div>

					<div
						class="flex flex-wrap items-center justify-between gap-1 pt-0.5 text-[8.5px] text-[var(--text-muted)]"
					>
						{#if isAncillaryMode}
							<span>
								<strong class="text-[var(--text-secondary)]">—</strong> Not penetrated ·
								<strong class="text-[var(--text-secondary)]">0</strong> Penetrated, no data
								{#if stratCurveMode === 'readiness'}
									· <strong>L</strong> Logs · <strong>C</strong> Core · <strong>S</strong> SCAL · <strong>P</strong> MDT
								{/if}
							</span>
						{:else}
							<div class="flex items-center gap-1.5">
								<span class="flex items-center gap-0.5">
									<span class="inline-block h-2 w-2 rounded-full bg-emerald-500"
									></span>Computed
								</span>
								<span class="flex items-center gap-0.5">
									<span class="inline-block h-2 w-2 rounded-full bg-amber-500"
									></span>Partial
								</span>
								<span class="flex items-center gap-0.5">
									<span class="inline-block h-2 w-2 rounded-full bg-slate-300"
									></span>Raw Only
								</span>
								<span class="ml-1">Depths: {depthDisplay.unit} MD</span>
							</div>
						{/if}
					</div>
				</div>

				<div class="overflow-x-auto border border-[var(--border-hairline)]">
					<table class="w-full border-collapse text-left text-[10.5px]">
						<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
							<tr class="h-6 border-b border-[var(--border-hairline)]">
								<th
									class="px-1.5 font-semibold"
									title="Click a formation name to filter the Well & Curve and Ancillary matrices above"
								>
									Zone / Top
								</th>
								<th
									class="px-1 text-center text-[9px] font-semibold"
									title={isAncillaryMode
										? 'Field total and cored/sampled wells over penetrated wells'
										: 'Wells with computed curves / Wells penetrating this formation'}
								>
									{#if stratCurveMode === 'rca_core'}
										RCA
									{:else if stratCurveMode === 'scal_pc'}
										SCAL
									{:else if stratCurveMode === 'relperm'}
										Kr
									{:else if stratCurveMode === 'pressure'}
										MDT
									{:else if stratCurveMode === 'contacts'}
										Cnt
									{:else if stratCurveMode === 'perfs_dst'}
										Perf
									{:else if stratCurveMode === 'readiness'}
										Ready
									{:else}
										Eval
									{/if}
								</th>
								{#each projectData.wells as w (w.well_id)}
									<th
										class="mono-num px-1 text-right text-[9.5px] font-semibold"
										title={w.name}
									>
										{w.name}
									</th>
								{/each}
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#if filteredStratZones.length === 0}
								<tr>
									<td
										colspan={projectData.wells.length + 2}
										class="p-3 text-center text-xs text-[var(--text-muted)]"
									>
										No formations match the selected filter.
									</td>
								</tr>
							{:else}
								{#each filteredStratZones as zone (zone)}
									{@const isUnassigned = zone === UNASSIGNED_ZONE_KEY}
									{@const zSum = zoneCoverageSummary[zone]}
									{@const zAnc = zoneAncillaryRollup[zone]}
									{@const qcBadges = isAncillaryMode ? getZoneQcBadges(zone) : []}
									{@const isSelectedZone =
										!isUnassigned && projectData.inventorySelectedZone === zone}
									<tr
										onclick={() => toggleInventoryZoneFilter(zone)}
										title={isUnassigned
											? 'Ancillary records whose depths fall outside picked formation tops'
											: `Click to filter Well & Curve and Ancillary matrices by '${zone}'`}
										class="h-6 {isUnassigned
											? 'bg-amber-50/40'
											: 'cursor-pointer hover:bg-[var(--bg-subtle)]'} {isSelectedZone
											? 'bg-blue-50/70'
											: ''}"
									>
										<td
											class="max-w-[130px] px-1.5 font-semibold {isUnassigned
												? 'italic text-amber-900'
												: isSelectedZone
													? 'text-[var(--accent-primary)]'
													: 'text-[var(--text-primary)]'}"
											title={isUnassigned
												? 'Out-of-Zone / Unassigned records (above shallowest top, below TD, or in wells without tops)'
												: `${zone} — Click to filter Well & Curve and Ancillary matrices`}
										>
											<div class="flex items-center gap-1">
												<span class="truncate">
													{isUnassigned ? 'Out-of-Zone' : zone}
												</span>
												{#each qcBadges as b}
													<span
														title={b.title}
														class="shrink-0 rounded-xs px-0.5 text-[7.5px] font-bold {b.tone ===
														'warn'
															? 'bg-red-100 text-red-800'
															: 'bg-emerald-100 text-emerald-800'}"
													>
														{b.label}
													</span>
												{/each}
											</div>
										</td>
										<td class="mono-num px-1 text-center whitespace-nowrap">
											{#if isAncillaryMode && zAnc}
												{#if stratCurveMode === 'rca_core'}
													{#if zAnc.rca_plugs > 0}
														<span
															class="rounded-xs bg-amber-100/80 px-1 py-0.5 text-[9px] font-semibold text-amber-950"
															title={`${zAnc.rca_plugs} RCA plugs (${zAnc.rca_phi_k_pairs} φ-k pairs, ${zAnc.rca_grain_density} ρg) across ${zAnc.cored_wells}${isUnassigned ? '' : `/${zAnc.penetrated_wells}`} well(s)${zAnc.mean_core_coverage_pct != null ? ` · Mean coverage ${zAnc.mean_core_coverage_pct.toFixed(0)}%` : ''}`}
														>
															{zAnc.rca_plugs}<span
																class="text-[8px] font-normal text-amber-800"
															>
																({zAnc.cored_wells}{isUnassigned
																	? 'w'
																	: `/${zAnc.penetrated_wells}w`})</span
															>
														</span>
													{:else}
														<span
															class="text-[9px] text-[var(--text-muted)]"
															title={`0/${zAnc.penetrated_wells} penetrated wells cored in ${zone}`}
														>
															0/{zAnc.penetrated_wells}w
														</span>
													{/if}
												{:else if stratCurveMode === 'scal_pc'}
													{#if zAnc.scal_pc_points > 0}
														<span
															class="rounded-xs bg-indigo-100/80 px-1 py-0.5 text-[9px] font-semibold text-indigo-950"
															title={`${zAnc.scal_pc_points} SCAL Pc pairs (${zAnc.scal_pc_plugs} plugs) across ${zAnc.scal_pc_wells} well(s)`}
														>
															{zAnc.scal_pc_points}<span
																class="text-[8px] font-normal text-indigo-700"
															>
																({zAnc.scal_pc_plugs}p)</span
															>
														</span>
													{:else}
														<span
															class="text-[9px] text-[var(--text-muted)]"
															>0</span
														>
													{/if}
												{:else if stratCurveMode === 'relperm'}
													{#if zAnc.relperm_points > 0}
														<span
															class="rounded-xs bg-purple-100/80 px-1 py-0.5 text-[9px] font-semibold text-purple-950"
															title={`${zAnc.relperm_points} RelPerm points (${zAnc.relperm_plugs} plugs) across ${zAnc.relperm_wells} well(s)`}
														>
															{zAnc.relperm_points}<span
																class="text-[8px] font-normal text-purple-700"
															>
																({zAnc.relperm_plugs}p)</span
															>
														</span>
													{:else}
														<span
															class="text-[9px] text-[var(--text-muted)]"
															>0</span
														>
													{/if}
												{:else if stratCurveMode === 'pressure'}
													{#if zAnc.pressure_total > 0}
														<span
															class="rounded-xs px-1 py-0.5 text-[9px] font-semibold {zAnc.pressure_valid >
															0
																? 'bg-teal-100/80 text-teal-950'
																: 'bg-amber-100/80 text-amber-950'}"
															title={`${zAnc.pressure_valid} valid / ${zAnc.pressure_total} total MDT/RFT points across ${zAnc.pressure_wells} well(s)`}
														>
															{zAnc.pressure_valid}/{zAnc.pressure_total}
														</span>
													{:else}
														<span
															class="text-[9px] text-[var(--text-muted)]"
															>0</span
														>
													{/if}
												{:else if stratCurveMode === 'contacts'}
													{#if zAnc.contact_count > 0}
														<span
															class="rounded-xs bg-sky-100/80 px-1 py-0.5 text-[9px] font-semibold text-sky-950"
															title={`${zAnc.contact_count} fluid contact pick(s) across ${zAnc.contact_wells} well(s)`}
														>
															{zAnc.contact_count} ({zAnc.contact_wells}w)
														</span>
													{:else}
														<span
															class="text-[9px] text-[var(--text-muted)]"
															>0</span
														>
													{/if}
												{:else if stratCurveMode === 'perfs_dst'}
													{#if zAnc.perforation_count > 0}
														<span
															class="rounded-xs bg-orange-100/80 px-1 py-0.5 text-[9px] font-semibold text-orange-950"
															title={`${zAnc.perforation_count} perforation(s)${zAnc.dst_count > 0 ? ` (${zAnc.dst_count} with DST/well-test)` : ''} across ${zAnc.perf_wells} well(s)`}
														>
															{zAnc.perforation_count}{#if zAnc.dst_count > 0}·{zAnc.dst_count}T{/if}
														</span>
													{:else}
														<span
															class="text-[9px] text-[var(--text-muted)]"
															>0</span
														>
													{/if}
												{:else}
													<span
														class="rounded-xs bg-slate-100 px-1 py-0.5 text-[8.5px] font-semibold text-slate-800"
														title={`${zAnc.cored_wells} cored · ${zAnc.scal_pc_wells} SCAL · ${zAnc.pressure_valid_wells} valid MDT · ${zSum?.completeWells ?? 0} evaluated out of ${zAnc.penetrated_wells} penetrated wells`}
													>
														{zAnc.cored_wells}c·{zSum?.completeWells ?? 0}e
													</span>
												{/if}
											{:else if !zSum || zSum.penetratedWells === 0}
												<span class="text-[9px] text-[var(--text-muted)]"
													>0w</span
												>
											{:else if zSum.completeWells === zSum.penetratedWells}
												<span
													class="rounded-xs bg-emerald-50 px-1 py-0.5 text-[9px] font-semibold text-emerald-800"
													title={`${zSum.completeWells}/${zSum.penetratedWells} wells evaluated in ${zone}`}
												>
													{zSum.completeWells}/{zSum.penetratedWells}
												</span>
											{:else if zSum.evaluatedWells > 0}
												<span
													class="rounded-xs bg-amber-50 px-1 py-0.5 text-[9px] font-semibold text-amber-800"
													title={`${zSum.evaluatedWells}/${zSum.penetratedWells} wells have computed curves (${zSum.completeWells} complete, ${zSum.partialWells} partial)`}
												>
													{zSum.evaluatedWells}/{zSum.penetratedWells}
												</span>
											{:else}
												<span
													class="rounded-xs bg-slate-100 px-1 py-0.5 text-[9px] font-medium text-slate-600"
													title={`0/${zSum.penetratedWells} wells have computed curves in ${zone} (raw logs only)`}
												>
													0/{zSum.penetratedWells}
												</span>
											{/if}
										</td>
										{#each projectData.wells as w (w.well_id)}
											{@const blockMatch =
												isUnassigned ||
												!selectedFaultBlock ||
												wellZoneMatchesFaultBlock(
													w,
													zone,
													selectedFaultBlock
												)}
											{#if isAncillaryMode}
												{@const cell = blockMatch
													? lookupWellZoneAncillary(w, zone)
													: null}
												{@const topEntry = !isUnassigned
													? getWellTopEntry(w, zone)
													: null}
												{@const ancTooltip = buildZoneAncillaryTooltip(
													w.name,
													zone,
													cell,
													topEntry?.depth ?? null,
													topEntry?.base_depth ?? null,
													depthDisplay.unit
												)}
												<td
													class="mono-num px-1 text-right"
													title={ancTooltip}
												>
													{#if !cell}
														<span class="text-[var(--text-muted)]"
															>—</span
														>
													{:else}
														<button
															type="button"
															onclick={(e) => {
																e.stopPropagation();
																openWellInSingleMode(
																	w.name,
																	'ancillary'
																);
															}}
															class="mono-num inline-flex items-center justify-end rounded-xs px-1 py-0.5 text-[10px] hover:ring-1 hover:ring-[var(--accent-primary)]"
														>
															{#if stratCurveMode === 'rca_core'}
																{#if cell.rca_plugs > 0}
																	<span
																		class="rounded-xs px-1 py-0.5 {heatBgClass(
																			cell.rca_plugs,
																			'amber'
																		)}"
																	>
																		{cell.rca_plugs}
																	</span>
																{:else}
																	<span
																		class="text-[var(--text-muted)]"
																		>0</span
																	>
																{/if}
															{:else if stratCurveMode === 'scal_pc'}
																{#if cell.scal_pc_points > 0}
																	<span
																		class="rounded-xs px-1 py-0.5 {heatBgClass(
																			cell.scal_pc_points,
																			'indigo'
																		)}"
																	>
																		{cell.scal_pc_points}{#if cell.scal_pc_plugs > 0}<span
																				class="text-[8.5px] font-normal opacity-80"
																			>
																				({cell.scal_pc_plugs}p)</span
																			>{/if}
																	</span>
																{:else}
																	<span
																		class="text-[var(--text-muted)]"
																		>0</span
																	>
																{/if}
															{:else if stratCurveMode === 'relperm'}
																{#if cell.relperm_points > 0}
																	<span
																		class="rounded-xs px-1 py-0.5 {heatBgClass(
																			cell.relperm_points,
																			'purple'
																		)}"
																	>
																		{cell.relperm_points}{#if cell.relperm_plugs > 0}<span
																				class="text-[8.5px] font-normal opacity-80"
																			>
																				({cell.relperm_plugs}p)</span
																			>{/if}
																	</span>
																{:else}
																	<span
																		class="text-[var(--text-muted)]"
																		>0</span
																	>
																{/if}
															{:else if stratCurveMode === 'pressure'}
																{#if cell.pressure_total > 0}
																	<span
																		class="rounded-xs px-1 py-0.5 {cell.pressure_valid >
																		0
																			? heatBgClass(
																					cell.pressure_valid,
																					'teal'
																				)
																			: 'bg-amber-50 font-semibold text-amber-800'}"
																	>
																		{cell.pressure_valid ===
																		cell.pressure_total
																			? cell.pressure_total
																			: `${cell.pressure_valid}/${cell.pressure_total}`}
																	</span>
																{:else}
																	<span
																		class="text-[var(--text-muted)]"
																		>0</span
																	>
																{/if}
															{:else if stratCurveMode === 'contacts'}
																{#if cell.contact_count > 0}
																	<span
																		class="rounded-xs px-1 py-0.5 text-[9px] {heatBgClass(
																			cell.contact_count,
																			'sky'
																		)}"
																	>
																		{cell.contact_types.length > 0
																			? cell.contact_types.join(
																					','
																				)
																			: cell.contact_count}
																	</span>
																{:else}
																	<span
																		class="text-[var(--text-muted)]"
																		>0</span
																	>
																{/if}
															{:else if stratCurveMode === 'perfs_dst'}
																{#if cell.perforation_count > 0}
																	<span
																		class="rounded-xs px-1 py-0.5 {heatBgClass(
																			cell.perforation_count,
																			'orange'
																		)}"
																	>
																		{cell.perforation_count}{#if cell.dst_count > 0}<span
																				class="text-[8px] font-normal"
																			>
																				·T</span
																			>{/if}
																	</span>
																{:else}
																	<span
																		class="text-[var(--text-muted)]"
																		>0</span
																	>
																{/if}
															{:else}
																{@const logSt = isUnassigned
																	? null
																	: evaluateWellZoneStatus(
																			w,
																			zone,
																			'core_petro'
																		)}
																<span class="inline-flex gap-0.5">
																	{#if logSt?.status === 'complete'}
																		<span
																			class="rounded-xs bg-emerald-100 px-0.5 text-[8px] font-bold text-emerald-800"
																		>
																			L
																		</span>
																	{/if}
																	{#if cell.rca_plugs > 0}
																		<span
																			class="rounded-xs bg-amber-100 px-0.5 text-[8px] font-bold text-amber-900"
																		>
																			C
																		</span>
																	{/if}
																	{#if cell.scal_pc_points > 0}
																		<span
																			class="rounded-xs bg-indigo-100 px-0.5 text-[8px] font-bold text-indigo-800"
																		>
																			S
																		</span>
																	{/if}
																	{#if cell.pressure_valid > 0}
																		<span
																			class="rounded-xs bg-teal-100 px-0.5 text-[8px] font-bold text-teal-800"
																		>
																			P
																		</span>
																	{/if}
																	{#if logSt?.status !== 'complete' && cell.rca_plugs === 0 && cell.scal_pc_points === 0 && cell.pressure_valid === 0}
																		<span
																			class="text-[var(--text-muted)]"
																			>0</span
																		>
																	{/if}
																</span>
															{/if}
														</button>
													{/if}
												</td>
											{:else}
												{@const st = blockMatch
													? evaluateWellZoneStatus(
															w,
															zone,
															stratCurveMode
														)
													: {
															penetrated: false,
															topDepth: null,
															baseDepth: null,
															computedCurves: [],
															rawCurves: [],
															targetHitCount: 0,
															targetTotalCount: 0,
															status: 'absent' as const
														}}
												{@const missingComp = COMPUTED_CURVES.filter(
													(c) => !st.computedCurves.includes(c)
												)}
												{@const topDisp =
													st.topDepth !== null
														? depthFromMeters(
																st.topDepth,
																depthDisplay.unit
															).toFixed(1)
														: null}
												{@const baseDisp =
													st.baseDepth !== null
														? depthFromMeters(
																st.baseDepth,
																depthDisplay.unit
															).toFixed(1)
														: null}
												{@const cellTooltip = !st.penetrated
													? `${w.name} — ${zone}: Not penetrated`
													: `${w.name} — ${zone} (${topDisp ?? '?'}–${baseDisp ?? 'TD'} ${depthDisplay.unit})\nComputed (${st.computedCurves.length}/7): ${st.computedCurves.length > 0 ? st.computedCurves.join(', ') : 'None'}\nMissing: ${missingComp.length > 0 ? missingComp.join(', ') : 'None'}\nRaw Logs: ${st.rawCurves.join(', ') || 'None'}`}
												<td
													class="mono-num px-1 text-right"
													title={cellTooltip}
												>
													{#if !st.penetrated}
														<span class="text-[var(--text-muted)]"
															>—</span
														>
													{:else}
														<span
															class="inline-flex items-center justify-end gap-1 rounded-xs px-1 py-0.5 {st.status ===
															'complete'
																? 'bg-emerald-50/80 font-semibold text-emerald-900'
																: st.status === 'partial'
																	? 'bg-amber-50/80 font-medium text-amber-900'
																	: 'text-[var(--text-secondary)]'}"
														>
															<span
																class="inline-block h-1.5 w-1.5 shrink-0 rounded-full {st.status ===
																'complete'
																	? 'bg-emerald-500'
																	: st.status === 'partial'
																		? 'bg-amber-500'
																		: 'bg-slate-300'}"
															></span>
															<span>
																{topDisp ?? '✓'}
															</span>
														</span>
													{/if}
												</td>
											{/if}
										{/each}
									</tr>
								{/each}
							{/if}
						</tbody>
					</table>
				</div>
			</ParameterSection>
		{/if}

		{#if projectData.error}
			<div
				class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]"
			>
				{projectData.error}
			</div>
		{/if}
	</div>

	<div
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<span class="text-[11px] text-[var(--text-muted)]">
			Zones: {projectData.allZones.length} | Curves: {projectData.allCurves.length}
		</span>
		<button
			type="button"
			onclick={() => {
				if (workbench.projectId) projectData.selectProject(workbench.projectId);
			}}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
		>
			Refresh Field
		</button>
	</div>
</div>
