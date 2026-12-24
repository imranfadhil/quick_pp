<script lang="ts">
	import { onMount } from 'svelte';
	import { postJson, runMultiWellComputeJob } from '$lib/api/client';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { appStatus } from '$lib/state/status.svelte';
	import { projectData, type ShfFluidSystemMode } from '$lib/state/projectData.svelte';
	import { projectParams } from '$lib/state/projectParams.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters, depthToMeters } from '$lib/utils/depthUnits';
	import { fmtNum, roundInputNum } from '$lib/utils/formatters';
	import { gradeR2Parity, metricCardToneClass } from '$lib/utils/coreParityMetrics';
	import { topMatchesBlockSystemFilter } from '$lib/utils/zoneFilter';

	// Multi-well FWL & Contact Optimizer state
	// Optimizer settings & diagnostics live in shared project state so CrossplotCanvas can render FWL Diagnostics
	const so = projectData.shfOptParams;
	let fwlOptResult = $derived(projectData.shfOptResult);
	let showGroupEditor = $state(false);
	let showAllUngroupedSystems = $state(false);
	let groupZoneSearch = $state('');

	// Dry-run Contact Commit Preview modal state
	let showContactModal = $state(false);
	let isPreviewingContacts = $state(false);
	let contactPreviewRows = $state<any[]>([]);
	let contactPreviewError = $state<string | null>(null);
	let contactCutoffs = $state({
		swPay: 0.65,
		swWater: 0.9,
		phitMin: 0.05,
		vshMax: 0.5,
		requirePay: true,
		preserveNonShf: true
	});
	let selectedCommitSystems = $state<string[]>([]);

	let contactPreviewSystems = $derived.by(() => {
		const seen = new Set<string>();
		const out: string[] = [];
		for (const r of contactPreviewRows) {
			const z = String(r?.zone ?? 'Unzoned').trim() || 'Unzoned';
			if (!seen.has(z)) {
				seen.add(z);
				out.push(z);
			}
		}
		return out;
	});

	let filteredContactPreviewRows = $derived.by(() => {
		if (selectedCommitSystems.length === 0) return [];
		const allowed = new Set(selectedCommitSystems.map((s) => s.toUpperCase()));
		return contactPreviewRows.filter((r) =>
			allowed.has(String(r?.zone ?? 'Unzoned').trim().toUpperCase())
		);
	});

	let dUnit = $derived(depthDisplay.unit);
	function toDispDepth(meters: number, decimals: number = 1): number {
		if (!Number.isFinite(meters)) return 0;
		return Number(depthFromMeters(meters, dUnit).toFixed(decimals));
	}
	function fromDispDepth(displayVal: number): number {
		if (!Number.isFinite(displayVal)) return 0;
		return Number(depthToMeters(displayVal, dUnit).toFixed(2));
	}
	function fmtDispDepth(meters: number | null | undefined, decimals: number = 1): string {
		if (meters === null || meters === undefined || !Number.isFinite(Number(meters))) return '—';
		return fmtNum(depthFromMeters(Number(meters), dUnit), decimals);
	}

	let calculatedZones = $derived.by(() => {
		const sr = projectData.shfResult;
		const allowedZones =
			workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
		const minD = workbench.depthFilter?.min ?? -Infinity;
		const maxD = workbench.depthFilter?.max ?? Infinity;
		const found = new Set<string>();

		if (sr?.zones && sr?.shf) {
			for (let i = 0; i < sr.zones.length; i++) {
				const zn = sr.zones[i]?.trim();
				if (!zn || zn === 'Unknown' || zn === 'None' || zn === 'nan') continue;
				if (allowedZones && !allowedZones.has(zn)) continue;
				const d = sr.depths?.[i];
				if (typeof d === 'number' && (d < minD || d > maxD)) continue;
				const shfVal = sr.shf[i];
				if (typeof shfVal === 'number' && Number.isFinite(shfVal)) {
					found.add(zn);
				}
			}
		}

		for (const zn of Object.keys(projectData.shfParams.fwlByZone)) {
			// Skip custom group names from raw zone list
			const isGrpName = (projectData.shfParams.zoneGroups ?? []).some(
				(g) => g.name.trim().toUpperCase() === zn.trim().toUpperCase()
			);
			if (isGrpName) continue;
			if (!allowedZones || allowedZones.has(zn)) {
				found.add(zn);
			}
		}

		return Array.from(found).sort();
	});

	/** All zones available for grouping (stratigraphically ordered when metadata exists). */
	let availableZones = $derived.by(() => {
		const allowedSet =
			workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
		const hasBlockSysFilter =
			workbench.selectedBlocks.length > 0 || workbench.selectedPressureSystems.length > 0;
		const blockSysMatchingZones = hasBlockSysFilter
			? new Set(
					projectData.wells.flatMap((w) =>
						(w.formation_tops ?? [])
							.filter((t) =>
								topMatchesBlockSystemFilter(
									t,
									workbench.selectedBlocks,
									workbench.selectedPressureSystems
								)
							)
							.map((t) => t.name)
					)
				)
			: null;
		const rawPool = new Set<string>();
		for (const z of projectData.stickPlotResult?.available_zones ?? []) {
			if (z && z !== 'ALL' && z !== 'Unknown') rawPool.add(z);
		}
		for (const z of projectData.allZones ?? []) {
			if (z && z !== 'ALL' && z !== 'Unknown') rawPool.add(z);
		}
		for (const z of calculatedZones) {
			if (z && z !== 'ALL' && z !== 'Unknown') rawPool.add(z);
		}
		const filtered = Array.from(rawPool).filter((z) => {
			if (allowedSet && !allowedSet.has(z)) return false;
			if (blockSysMatchingZones && !blockSysMatchingZones.has(z)) return false;
			return true;
		});

		// Order stratigraphically using projectData.orderedZones if available
		const orderIndex = new Map<string, number>();
		(projectData.orderedZones ?? []).forEach((item, idx) => {
			if (item?.name) orderIndex.set(item.name, idx);
		});
		return filtered.sort((a, b) => {
			const ia = orderIndex.get(a);
			const ib = orderIndex.get(b);
			if (ia !== undefined && ib !== undefined) return ia - ib;
			if (ia !== undefined) return -1;
			if (ib !== undefined) return 1;
			return a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' });
		});
	});

	let activeGroupCount = $derived(
		(projectData.shfParams.zoneGroups ?? []).filter((g) => g.zones.length > 0).length
	);
	let zoneOwnerMap = $derived.by(() => {
		const map = new Map<string, (typeof projectData.shfParams.zoneGroups)[number]>();
		for (const g of projectData.shfParams.zoneGroups ?? []) {
			for (const z of g.zones) {
				map.set(z.trim().toUpperCase(), g);
			}
		}
		return map;
	});
	let ungroupedZones = $derived(
		availableZones.filter((z) => !zoneOwnerMap.has(z.toUpperCase()))
	);
	let filteredEditorZones = $derived.by(() => {
		const q = groupZoneSearch.trim().toLowerCase();
		if (!q) return availableZones;
		return availableZones.filter((z) => z.toLowerCase().includes(q));
	});
	let fptImportCandidate = $derived(projectData.getFptGroupsForShfImport());

	/** Ordered list of hydraulic systems (custom groups + independent zones). */
	let availableSystems = $derived.by(() => {
		const out: Array<{ name: string; members: string[]; isGroup: boolean }> = [];
		const coveredUpper = new Set<string>();
		const availUpper = new Set(availableZones.map((z) => z.toUpperCase()));

		for (const grp of projectData.shfParams.zoneGroups ?? []) {
			const name = grp.name.trim();
			const members = grp.zones.filter((z) =>
				availUpper.size === 0 ? true : availUpper.has(z.toUpperCase())
			);
			if (!name || members.length === 0) continue;
			out.push({ name, members, isGroup: true });
			for (const mz of members) coveredUpper.add(mz.toUpperCase());
		}

		for (const z of availableZones) {
			if (!coveredUpper.has(z.toUpperCase())) {
				out.push({ name: z, members: [z], isGroup: false });
			}
		}

		// Sort systems stratigraphically by their shallowest member zone
		const posMap = new Map(availableZones.map((z, i) => [z.toUpperCase(), i]));
		out.sort((a, b) => {
			const pa = Math.min(...a.members.map((m) => posMap.get(m.toUpperCase()) ?? 9999));
			const pb = Math.min(...b.members.map((m) => posMap.get(m.toUpperCase()) ?? 9999));
			return pa - pb;
		});
		return out;
	});

	let optMetricsBySystem = $derived.by(() => {
		const map = new Map<string, any>();
		for (const row of fwlOptResult?.zone_metrics ?? []) {
			if (row?.zone) map.set(String(row.zone).trim().toUpperCase(), row);
		}
		return map;
	});

	/** Systems with custom groups, explicit overrides, optimizer metrics, or current focus (keeps UI compact for 80+ zone projects). */
	let displayedSystems = $derived.by(() => {
		if (showAllUngroupedSystems || availableSystems.length <= 15) return availableSystems;
		const sp = projectData.shfParams;
		const activeUp = (sp.activeSystem || 'ALL').trim().toUpperCase();
		const explicitKeys = new Set<string>();
		for (const k of Object.keys(sp.fwlByZone ?? {})) explicitKeys.add(k.trim().toUpperCase());
		for (const k of Object.keys(sp.fluidSystemByZone ?? {}))
			explicitKeys.add(k.trim().toUpperCase());
		for (const k of Object.keys(sp.gocByZone ?? {})) explicitKeys.add(k.trim().toUpperCase());
		for (const k of Object.keys(sp.mdtPriorsByZone ?? {}))
			explicitKeys.add(k.trim().toUpperCase());

		const filtered = availableSystems.filter((sys) => {
			const up = sys.name.toUpperCase();
			return (
				sys.isGroup ||
				up === activeUp ||
				explicitKeys.has(up) ||
				optMetricsBySystem.has(up)
			);
		});
		return filtered.length > 0 ? filtered : availableSystems.slice(0, 12);
	});
	let hiddenUngroupedCount = $derived(
		Math.max(0, availableSystems.length - displayedSystems.length)
	);

	/** Target scope & button label for Optimize FWL based on selected hydraulic system. */
	let optimizeTarget = $derived.by(() => {
		const activeSys = (projectData.shfParams.activeSystem || 'ALL').trim();
		if (!so.solvePerZone) {
			return {
				mode: 'global' as const,
				systemName: null as string | null,
				zones:
					workbench.selectedZones.length > 0
						? [...workbench.selectedZones]
						: availableZones.length > 0
							? [...availableZones]
							: null,
				label: `Optimize Field FWL & Contacts (${dUnit})`
			};
		}
		if (activeSys && activeSys !== 'ALL') {
			const members = projectData.shfMemberZonesOf(activeSys);
			return {
				mode: 'single_system' as const,
				systemName: activeSys,
				zones: members.length > 0 ? members : [activeSys],
				label: `Optimize "${activeSys}" (${members.length || 1}z, ${dUnit})`
			};
		}
		if (activeGroupCount > 0 && !showAllUngroupedSystems) {
			const groupedMembers = Array.from(
				new Set(
					(projectData.shfParams.zoneGroups ?? []).flatMap((g) => g.zones).filter(Boolean)
				)
			);
			return {
				mode: 'grouped_systems' as const,
				systemName: null as string | null,
				zones: groupedMembers.length > 0 ? groupedMembers : null,
				label: `Optimize ${activeGroupCount} Grouped System${activeGroupCount === 1 ? '' : 's'} (${dUnit})`
			};
		}
		return {
			mode: 'all_systems' as const,
			systemName: null as string | null,
			zones:
				workbench.selectedZones.length > 0
					? [...workbench.selectedZones]
					: availableZones.length > 0
						? [...availableZones]
						: null,
			label: `Optimize ${availableSystems.length} System${availableSystems.length === 1 ? '' : 's'} (${dUnit})`
		};
	});

	const FLUID_DOT_COLOR: Record<ShfFluidSystemMode, string> = {
		gas: '#EF4444',
		oil: '#10B981',
		gas_oil_water: '#F59E0B',
		auto: '#64748B'
	};

	let isPullingFptPriors = $state(false);
	async function handlePullFptPriors() {
		isPullingFptPriors = true;
		try {
			await projectData.pullFptPriorsForShf();
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to pull FPT priors';
		} finally {
			isPullingFptPriors = false;
		}
	}

	function updateSystemGocDisplay(systemName: string, rawDispVal: string) {
		const trimmed = rawDispVal.trim();
		if (!trimmed) {
			projectData.setShfSystemGoc(systemName, null);
			return;
		}
		const num = Number(trimmed);
		if (!Number.isFinite(num)) return;
		projectData.setShfSystemGoc(systemName, fromDispDepth(num));
	}

	let contactHeaderLabel = $derived.by(() => {
		const fs = projectData.shfParams.fluidSystem ?? 'auto';
		if (fs === 'gas_water' || fs === 'gas') return 'GWC / TTZ';
		if (fs === 'oil_water' || fs === 'oil') return 'OWC / TTZ';
		const hasGas = projectData.stickPlotResult?.wells.some(
			(w) =>
				w.gas_flag?.some((f) => f === 1) ||
				(w.bvg && w.bvg.some((v) => v !== null && Number(v) > 0.005)) ||
				w.contacts?.some(
					(c) => c.type.toUpperCase() === 'GWC' || c.type.toUpperCase() === 'GOC'
				)
		);
		return hasGas ? 'GWC / TTZ' : 'Contact / TTZ';
	});

	const MODEL_META: Record<
		'leverett_j' | 'skelt_harrison' | 'cuddy',
		{ label: string; badge: string; fitTitle: string; formula: string }
	> = {
		leverett_j: {
			label: 'Leverett-J',
			badge: 'J-Curve Fit',
			fitTitle: 'SCAL Leverett-J Curve Fit',
			formula: 'J = a · Swn^(-b)'
		},
		skelt_harrison: {
			label: 'Skelt-Harrison',
			badge: 'Pc Curve Fit',
			fitTitle: 'SCAL Skelt-Harrison Pc Fit',
			formula: 'Sw = 1 - a·exp(-(b/(h+d))^c)'
		},
		cuddy: {
			label: 'Cuddy Bvw',
			badge: 'BVW Fit',
			fitTitle: 'SCAL Cuddy BVW Fit',
			formula: 'BVW = φ·Sw = a · Pc^(-b)'
		}
	};

	const ROCK_COLORS = ['#2563eb', '#16a34a', '#d97706', '#dc2626', '#9333ea', '#0891b2'];

	onMount(() => {
		// Initialize sensible default FWL (TVDSS) based on current well TVDSS range or contact if still at default 2500m
		if (wellData.depthRange.max > 0 && projectData.shfParams.fwl === 2500.0) {
			const tvdssArr = (wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? []).filter(
				(v): v is number => typeof v === 'number' && Number.isFinite(v)
			);
			const contactFwl = wellData.contacts.find(
				(c) => c.type === 'FWL' || c.type === 'OWC' || c.type === 'GWC'
			);
			if (contactFwl) {
				const deptArr = wellData.deptCurve;
				const rawTvdss = wellData.curves['TVDSS'] ?? wellData.curves['TVD'];
				let contactTvdss = contactFwl.depth;
				if (rawTvdss && deptArr.length === rawTvdss.length && deptArr.length > 0) {
					let bestIdx = -1;
					let bestDist = Infinity;
					for (let i = 0; i < deptArr.length; i++) {
						const d = deptArr[i];
						const t = rawTvdss[i];
						if (typeof d === 'number' && typeof t === 'number' && Number.isFinite(t)) {
							const dist = Math.abs(d - contactFwl.depth);
							if (dist < bestDist) {
								bestDist = dist;
								bestIdx = i;
							}
						}
					}
					if (bestIdx >= 0) {
						contactTvdss = Number(
							(rawTvdss[bestIdx] + (contactFwl.depth - deptArr[bestIdx])).toFixed(1)
						);
					}
				}
				projectData.shfParams.fwl = contactTvdss;
			} else if (tvdssArr.length >= 2) {
				const minTvdss = Math.min(...tvdssArr);
				const maxTvdss = Math.max(...tvdssArr);
				projectData.shfParams.fwl = Number(
					(minTvdss + 0.72 * (maxTvdss - minTvdss)).toFixed(1)
				);
			} else {
				projectData.shfParams.fwl = Number(
					(
						wellData.depthRange.min +
						0.72 * (wellData.depthRange.max - wellData.depthRange.min)
					).toFixed(1)
				);
			}
		}
		if (!projectData.shfResult) {
			if (projectData.swirrResult) {
				projectData.recomputeScalFitsFromPlugs(false);
			} else {
				void projectData.ensureSwirrDataLoaded();
			}
		}
	});

	function selectCalibrationSource(src: 'scal' | 'pseudo_j' | 'choo') {
		if (projectData.shfParams.calibrationSource === src) return;
		projectData.shfParams.calibrationSource = src;
		if (src === 'pseudo_j') {
			projectData.shfParams.model = 'leverett_j';
			projectData.shfParams.jSatMode = 'sw';
		} else if (src === 'scal') {
			if (projectData.swirrResult) {
				projectData.recomputeScalFitsFromPlugs(!projectData.shfManualFitOverride);
			}
		}
	}

	function selectShfModel(m: 'leverett_j' | 'skelt_harrison' | 'cuddy') {
		if (projectData.shfParams.model === m && projectData.shfResult?.model === m) return;
		projectData.shfParams.model = m;
		if (projectData.shfParams.calibrationSource !== 'pseudo_j' && projectData.swirrResult) {
			projectData.recomputeScalFitsFromPlugs(true);
		}
	}

	function updatePseudoJFitParam(rf: string, paramKey: 'a' | 'b', rawVal: string) {
		const num = Number(rawVal);
		const sr = projectData.shfResult;
		const existingFits = sr?.fits;
		if (!Number.isFinite(num) || num <= 0 || !existingFits || !sr) return;
		const isGlobalScope = (projectData.shfParams.fitScope ?? 'per_rt') === 'global';
		const baseEntry = existingFits[rf] ?? existingFits['1'] ?? Object.values(existingFits)[0];
		if (!baseEntry) return;
		const nextFits = isGlobalScope
			? Object.fromEntries(
					Object.entries(existingFits).map(([k, entry]) => [k, { ...entry, [paramKey]: num }])
				)
			: {
					...existingFits,
					[rf]: { ...baseEntry, [paramKey]: num }
				};
		const isSwMode = (projectData.shfParams.jSatMode ?? 'sw') === 'sw';
		projectData.shfResult = {
			...sr,
			fits: nextFits,
			fits_sw: isSwMode ? nextFits : sr.fits_sw,
			fits_swn: isSwMode ? sr.fits_swn : nextFits
		};
		projectData.shfSavedFits = {
			model: 'leverett_j',
			calibration_source: 'pseudo_j',
			pseudo_j_form: projectData.shfParams.pseudoJForm,
			pseudo_j_pair: projectData.shfParams.pseudoJPair,
			fit_scope: projectData.shfParams.fitScope ?? 'per_rt',
			j_sat_mode: projectData.shfParams.jSatMode ?? 'sw',
			fits: { ...nextFits }
		};
		void projectData.persistProjectParams([], ['shf']);
	}

	function updateSystemFwlDisplay(systemName: string, rawDispVal: string) {
		const num = Number(rawDispVal);
		if (!Number.isFinite(num)) return;
		projectData.setShfSystemFwl(systemName, fromDispDepth(num));
	}

	function clearZoneFwls() {
		projectData.shfParams.fwlByZone = {};
		projectData.shfParams.activeSystem = 'ALL';
	}

	async function executeShf(resetFits: boolean = false, markDirty: boolean = true) {
		if (!workbench.projectId) return;
		const validTvdWells = projectData.wellsWithTvd.map((w) => w.name);
		if (validTvdWells.length === 0) {
			projectData.error =
				'TVD is required for Saturation Height Function (SHF). None of the selected wells have a TVD curve or directional survey (TVD is never assumed equal to MD).';
			return;
		}
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		try {
			const sp = projectData.shfParams;
			const calSource = sp.calibrationSource ?? 'scal';
			const pjForm = sp.pseudoJForm ?? 'leverett_pc';
			const pjPair = sp.pseudoJPair ?? 'phie_swe';
			const effModel =
				calSource === 'choo'
					? 'choo'
					: calSource === 'pseudo_j'
						? 'leverett_j'
						: sp.model;
			const fitScope = sp.fitScope ?? 'per_rt';
			const jSatMode = sp.jSatMode ?? (calSource === 'pseudo_j' ? 'sw' : 'swn');
			// Prefer active in-memory fits only if calibration source, formulation, pair, scope, and sat mode all match
			const sr = projectData.shfResult;
			const inMemoryFits =
				!resetFits &&
				sr?.model === effModel &&
				(sr?.calibration_source ?? 'scal') === calSource &&
				(calSource !== 'pseudo_j' ||
					((sr?.pseudo_j_form ?? 'leverett_pc') === pjForm &&
						(sr?.pseudo_j_pair ?? 'phie_swe') === pjPair)) &&
				(sr?.fit_scope ?? 'per_rt') === fitScope &&
				(effModel !== 'leverett_j' || (sr?.j_sat_mode ?? 'swn') === jSatMode) &&
				sr?.fits &&
				Object.keys(sr.fits).length > 0
					? sr.fits
					: null;
			const saved = projectData.shfSavedFits;
			const restoredFits =
				!resetFits &&
				saved &&
				saved.model === effModel &&
				(saved.calibration_source ?? 'scal') === calSource &&
				(calSource !== 'pseudo_j' ||
					((saved.pseudo_j_form ?? 'leverett_pc') === pjForm &&
						(saved.pseudo_j_pair ?? 'phie_swe') === pjPair)) &&
				(saved.fit_scope ?? 'per_rt') === fitScope &&
				(effModel !== 'leverett_j' || (saved.j_sat_mode ?? 'swn') === jSatMode) &&
				Object.keys(saved.fits ?? {}).length > 0
					? saved.fits
					: null;
			const customFits = inMemoryFits ?? restoredFits;
			const fwlByZonePayload =
				so.solvePerZone && sp.fwlByZone && Object.keys(sp.fwlByZone).length > 0
					? sp.fwlByZone
					: null;
			const zoneGroupsPayload = so.solvePerZone
				? projectData.buildShfZoneGroupsPayload()
				: [];
			const fluidByZonePayload =
				so.solvePerZone &&
				sp.fluidSystemByZone &&
				Object.keys(sp.fluidSystemByZone).length > 0
					? sp.fluidSystemByZone
					: null;
			const gocByZonePayload =
				so.solvePerZone && sp.gocByZone && Object.keys(sp.gocByZone).length > 0
					? sp.gocByZone
					: null;
			const data = await runMultiWellComputeJob<any>(
				workbench.projectId,
				'shf_compute',
				{
					well_names: validTvdWells,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					fault_blocks:
						workbench.selectedBlocks.length > 0 ? workbench.selectedBlocks : null,
					pressure_systems:
						workbench.selectedPressureSystems.length > 0
							? workbench.selectedPressureSystems
							: null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					model: effModel,
					calibration_source: calSource,
					choo_b0: sp.chooB0 ?? 0.4,
					choo_save_as_shf: !!sp.chooSaveAsShf,
					pseudo_j_form: pjForm,
					pseudo_j_pair: pjPair,
					pseudo_j_vsh_max: sp.pseudoJVshMax ?? 0.45,
					pseudo_j_phi_min: sp.pseudoJPhiMin ?? 0.03,
					pseudo_j_perm_min: sp.pseudoJPermMin ?? 0.01,
					pseudo_j_sw_min: sp.pseudoJSwMin ?? 0.03,
					pseudo_j_sw_max: sp.pseudoJSwMax ?? 0.92,
					pseudo_j_h_min: sp.pseudoJHMin ?? 0.5,
					pseudo_j_use_binning: sp.pseudoJUseBinning ?? true,
					pseudo_j_n_bins: sp.pseudoJNBins ?? 25,
					fit_scope: fitScope,
					j_sat_mode: jSatMode,
					j_non_crossing: !!sp.jNonCrossing,
					unit: 'metric',
					drt_method: projectData.drtMethod,
					cutoffs: [...projectData.activeDrtCutoffs].sort((a, b) => a - b),
					fwl: sp.fwl,
					fwl_by_zone: fwlByZonePayload,
					goc: sp.fluidSystem === 'gas_oil_water' ? sp.goc : null,
					goc_by_zone: gocByZonePayload,
					zone_groups: zoneGroupsPayload.length > 0 ? zoneGroupsPayload : null,
					fluid_system_by_zone: fluidByZonePayload,
					ift: sp.ift,
					theta: sp.theta,
					gw: sp.gw,
					ghc: sp.ghc,
					fluid_system: sp.fluidSystem ?? 'auto',
					ggas: sp.ggas ?? 0.15,
					ift_gas: sp.iftGas ?? 70.0,
					use_fluid_typing: sp.useFluidTyping ?? true,
					swirr_source: sp.swirrSource ?? 'lab_min',
					swirr_config: projectData.swirrConfig,
					fluid_lab_overrides:
						Object.keys(projectData.scalFluidLabOverrides).length > 0
							? Object.fromEntries(
									Object.entries(projectData.scalFluidLabOverrides).map(([k, v]) => [
										k,
										{ ift_lab: v!.iftLab, theta_lab: v!.thetaLab }
									])
								)
							: null,
					fits: customFits,
					save: false
				}
			);
			if (data.provenance) {
				projectData.setModuleProvenance('shf', data.provenance);
			}
			const mergedFits = {
				...(customFits ?? {}),
				...(data.fits ?? {})
			};
			projectData.shfResult = {
				model: data.model ?? effModel,
				calibration_source: data.calibration_source ?? calSource,
				pseudo_j_form: data.pseudo_j_form ?? pjForm,
				pseudo_j_pair: data.pseudo_j_pair ?? pjPair,
				has_real_scal: data.has_real_scal ?? false,
				fit_scope: data.fit_scope ?? fitScope,
				j_sat_mode: data.j_sat_mode ?? jSatMode,
				fits: mergedFits,
				fits_swn: data.fits_swn ?? (jSatMode === 'swn' ? mergedFits : undefined),
				fits_sw: data.fits_sw ?? (jSatMode === 'sw' ? mergedFits : undefined),
				swirr_by_rt: data.swirr_by_rt,
				fit_qc: data.fit_qc,
				fit_warnings: data.fit_warnings ?? [],
				fwl_by_zone: data.fwl_by_zone ?? sp.fwlByZone,
				scal_data: data.scal_data,
				pseudo_j_data: data.pseudo_j_data ?? null,
				choo_data: data.choo_data ?? null,
				...data.data
			};
			if ((data.calibration_source ?? calSource) === 'scal') {
				projectData.scalFitResult = {
					model: data.model ?? effModel,
					fit_scope: data.fit_scope ?? fitScope,
					j_sat_mode: data.j_sat_mode ?? jSatMode,
					fits: mergedFits,
					fits_swn: data.fits_swn ?? (jSatMode === 'swn' ? mergedFits : undefined),
					fits_sw: data.fits_sw ?? (jSatMode === 'sw' ? mergedFits : undefined),
					swirr_by_rt: data.swirr_by_rt,
					fit_qc: data.fit_qc,
					fit_warnings: data.fit_warnings ?? [],
					scal_data: data.scal_data
				};
			}
			projectData.shfSavedFits = {
				model: data.model ?? effModel,
				calibration_source: data.calibration_source ?? calSource,
				pseudo_j_form: data.pseudo_j_form ?? pjForm,
				pseudo_j_pair: data.pseudo_j_pair ?? pjPair,
				fit_scope: data.fit_scope ?? fitScope,
				j_sat_mode: data.j_sat_mode ?? jSatMode,
				fits: { ...mergedFits }
			};
			if (markDirty) {
				projectData.markMultiWellComputed('shf');
				// Auto-persist SHF parameters & fits for the active zone selection
				void projectData.persistProjectParams([], ['shf']);
			}

			// Live-merge SHF curve into active well so LogTrackCanvas Track 6 updates in real time!
			if (workbench.wellId && data.data?.well_names) {
				const wnArr = data.data.well_names;
				const dArr = data.data.depths;
				const shfArr = data.data.shf;
				const wDepths: number[] = [];
				const wShf: (number | null)[] = [];
				for (let i = 0; i < wnArr.length; i++) {
					if (wnArr[i] === workbench.wellId) {
						wDepths.push(dArr[i]);
						wShf.push(shfArr[i] ?? null);
					}
				}
				if (wDepths.length > 0) {
					if ((data.calibration_source ?? calSource) === 'choo') {
						wellData.mergeComputedCurves({
							DEPTH: wDepths,
							SW_CHOO: wShf,
							...(sp.chooSaveAsShf ? { SHF: wShf } : {})
						});
					} else {
						wellData.mergeComputedCurves({
							DEPTH: wDepths,
							SHF: wShf
						});
					}
				}
			}
		} catch (e: any) {
			projectData.error = e?.message || 'SHF error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	let shfDraftParams = $derived.by(() => ({
		model: projectData.shfParams.model,
		calibration_source: projectData.shfParams.calibrationSource ?? 'scal',
		fit_scope: projectData.shfParams.fitScope ?? 'per_rt'
	}));

	let shfProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const backendEnv = projectData.getModuleProvenance('shf');
		if (backendEnv) return backendEnv;
		const sp = projectData.shfParams;
		const calSrc = sp.calibrationSource ?? 'scal';
		const shfMethodAnchor =
			calSrc === 'choo'
				? 'method-shf-choo'
				: calSrc === 'pseudo_j'
					? 'method-shf-pseudo-j'
					: 'method-shf-scal-models';
		return {
			module: 'shf',
			method: `${calSrc === 'choo' ? 'choo' : sp.model}_${calSrc}`,
			basis: calSrc === 'choo' ? 'total' : (projectData.poroSatBasis ?? 'total'),
			ssot_anchor: 'mw-step-5-shf',
			ssot_anchors: [
				'mw-step-5-shf',
				shfMethodAnchor,
				'method-fwl-contact-optimizer'
			],
			triggered_by: 'ui',
			saved: null,
			params_used: {
				model: { value: calSrc === 'choo' ? 'choo' : sp.model, origin: 'user' },
				calibration_source: { value: calSrc, origin: 'user' },
				...(calSrc === 'choo'
					? { choo_b0: { value: sp.chooB0 ?? 0.4, origin: 'user' } }
					: { fit_scope: { value: sp.fitScope ?? 'per_rt', origin: 'user' } }),
				fwl_tvdss: { value: sp.fwl, origin: 'user' },
				ift: { value: sp.ift, origin: 'user' },
				contact_angle: { value: sp.theta, origin: 'user' }
			},
			units: {
				fwl_tvdss: 'm TVDSS',
				ift: 'dyn/cm',
				contact_angle: 'deg',
				SW_SHF: 'v/v',
				SW_CHOO: 'v/v'
			},
			datum: { tvd_source: 'TVDSS (directional survey / TVD curve required)' }
		};
	});

	async function saveShf() {
		await projectData.saveMultiWellComputed('shf');
	}

	async function runOptimizeFwl() {
		if (!workbench.projectId) return;
		const validTvdWells = projectData.wellsWithTvd.map((w) => w.name);
		if (validTvdWells.length === 0) {
			projectData.error =
				'TVD is required for FWL optimization. None of the selected wells have a TVD curve or directional survey (TVD is never assumed equal to MD).';
			return;
		}
		const sp = projectData.shfParams;
		const isIterativePj =
			(sp.calibrationSource ?? 'scal') === 'pseudo_j' && Boolean(so.iterativePseudoJ);
		const maxIters = isIterativePj ? 3 : 1;

		const targetSnap = optimizeTarget;
		const runSingleOptPass = async () => {
			const activeZonesPayload = targetSnap.zones;
			const zoneGroupsPayload = so.solvePerZone
				? projectData.buildShfZoneGroupsPayload()
				: [];
			const fluidByZonePayload =
				so.solvePerZone &&
				sp.fluidSystemByZone &&
				Object.keys(sp.fluidSystemByZone).length > 0
					? sp.fluidSystemByZone
					: null;
			const gocByZonePayload =
				so.solvePerZone && sp.gocByZone && Object.keys(sp.gocByZone).length > 0
					? sp.gocByZone
					: null;
			const mdtPriorsPayload: Record<string, { fwl: number; tolerance?: number }> = {};
			if (so.useMdtPrior && so.solvePerZone && sp.mdtPriorsByZone) {
				for (const [k, p] of Object.entries(sp.mdtPriorsByZone)) {
					if (p && Number.isFinite(p.fwl)) {
						mdtPriorsPayload[k] = {
							fwl: p.fwl,
							...(p.tolerance !== undefined && Number.isFinite(p.tolerance)
								? { tolerance: p.tolerance }
								: {})
						};
					}
				}
			}
			const res = await runMultiWellComputeJob<any>(
				workbench.projectId!,
				'optimize_fwl',
				{
					well_names: validTvdWells,
					zones: activeZonesPayload,
					fault_blocks:
						workbench.selectedBlocks.length > 0 ? workbench.selectedBlocks : null,
					pressure_systems:
						workbench.selectedPressureSystems.length > 0
							? workbench.selectedPressureSystems
							: null,
					model:
						sp.calibrationSource === 'choo'
							? 'choo'
							: sp.calibrationSource === 'pseudo_j'
								? 'leverett_j'
								: sp.model,
					choo_b0: sp.calibrationSource === 'choo' ? (sp.chooB0 ?? 0.4) : null,
					shm_params:
						sp.calibrationSource === 'choo'
							? { b0: sp.chooB0 ?? 0.4 }
							: (projectData.shfResult?.fits ?? null),
					loss: so.optLoss,
					solve_per_zone: so.solvePerZone,
					zone_groups: zoneGroupsPayload.length > 0 ? zoneGroupsPayload : null,
					fluid_system_by_zone: fluidByZonePayload,
					goc: sp.fluidSystem === 'gas_oil_water' ? sp.goc : null,
					goc_by_zone: gocByZonePayload,
					mdt_priors_by_zone:
						Object.keys(mdtPriorsPayload).length > 0 ? mdtPriorsPayload : null,
					pay_weighted: so.payWeighted ?? true,
					ift: sp.ift,
					theta: sp.theta,
					gw: sp.gw,
					ghc: sp.ghc,
					fluid_system: sp.fluidSystem ?? 'auto',
					ggas: sp.ggas ?? 0.15,
					ift_gas: sp.iftGas ?? 70.0,
					use_fluid_typing: sp.useFluidTyping ?? true,
					mdt_fwl: so.useMdtPrior ? so.mdtFwl : null,
					mdt_tolerance:
						so.useMdtPrior &&
						so.mdtTolerance !== null &&
						so.mdtTolerance !== undefined &&
						so.mdtTolerance > 0
							? so.mdtTolerance
							: null,
					mdt_weight: so.mdtWeight,
					pore_volume_weighted: so.poreVolumeWeighted,
					equal_well_weights: so.equalWellWeights,
					pseudo_j_pair: sp.calibrationSource === 'pseudo_j' ? sp.pseudoJPair : null,
					unit: 'metric'
				}
			);
			const prevOpt = projectData.shfOptResult;
			if (targetSnap.mode === 'single_system' && prevOpt && typeof prevOpt === 'object') {
				// Merge single-system optimization results into existing diagnostics without wiping other systems
				const mergedZoneMetrics = [
					...(Array.isArray(prevOpt.zone_metrics) ? prevOpt.zone_metrics : []).filter(
						(r: any) =>
							!(Array.isArray(res?.zone_metrics) ? res.zone_metrics : []).some(
								(nr: any) =>
									String(nr?.zone || '').toUpperCase() ===
									String(r?.zone || '').toUpperCase()
							)
					),
					...(Array.isArray(res?.zone_metrics) ? res.zone_metrics : [])
				];
				projectData.shfOptResult = {
					...prevOpt,
					...res,
					fwl: typeof prevOpt.fwl === 'number' ? prevOpt.fwl : res.fwl,
					fwl_by_zone: {
						...(prevOpt.fwl_by_zone ?? {}),
						...(res.fwl_by_zone ?? {})
					},
					fwl_by_group: {
						...(prevOpt.fwl_by_group ?? {}),
						...(res.fwl_by_group ?? {})
					},
					zone_metrics: mergedZoneMetrics,
					system_grid_profiles: {
						...(prevOpt.system_grid_profiles ?? {}),
						...(res.system_grid_profiles ?? {})
					},
					system_well_metrics: {
						...(prevOpt.system_well_metrics ?? {}),
						...(res.system_well_metrics ?? {})
					}
				};
			} else {
				projectData.shfOptResult = res;
			}

			if (
				targetSnap.mode !== 'single_system' &&
				typeof res?.fwl === 'number' &&
				Number.isFinite(res.fwl)
			) {
				projectData.shfParams.fwl = Number(res.fwl.toFixed(2));
			}
			if (
				so.solvePerZone &&
				res?.fwl_by_zone &&
				typeof res.fwl_by_zone === 'object' &&
				Object.keys(res.fwl_by_zone).length > 0
			) {
				projectData.shfParams.fwlByZone =
					targetSnap.mode === 'single_system' || targetSnap.mode === 'grouped_systems'
						? {
								...(projectData.shfParams.fwlByZone ?? {}),
								...res.fwl_by_zone,
								...(res.fwl_by_group ?? {})
							}
						: {
								...res.fwl_by_zone,
								...(res.fwl_by_group ?? {})
							};
			} else if (!so.solvePerZone) {
				projectData.shfParams.fwlByZone = {};
			}
			return res;
		};

		projectData.isComputingMultiWell = true;
		projectData.error = null;
		let completedIters = 0;
		let finalDeltaM = 0;
		try {
			for (let iter = 0; iter < maxIters; iter++) {
				const prevGlobalFwl = projectData.shfParams.fwl;
				const prevByZone = { ...(projectData.shfParams.fwlByZone ?? {}) };

				await runSingleOptPass();
				completedIters = iter + 1;

				// Compute max FWL shift across global & system FWLs
				let maxShift = Math.abs(projectData.shfParams.fwl - prevGlobalFwl);
				if (so.solvePerZone) {
					for (const [k, v] of Object.entries(projectData.shfParams.fwlByZone ?? {})) {
						if (typeof prevByZone[k] === 'number' && Number.isFinite(v)) {
							maxShift = Math.max(maxShift, Math.abs(v - prevByZone[k]));
						}
					}
				}
				finalDeltaM = maxShift;

				if (isIterativePj && iter < maxIters - 1) {
					// Refit Pseudo-J a,b using updated FWL before next FWL pass
					await executeShf(true, false);
					if (projectData.error) break;
					projectData.isComputingMultiWell = true;
					if (maxShift < 0.5) break;
				}
			}
			void projectData.persistProjectParams([], ['shf']);
		} catch (e: any) {
			projectData.error = e?.message || 'FWL optimization error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
		if (!projectData.error && isIterativePj) {
			await executeShf(true, true);
			if (!projectData.error) {
				appStatus.success(
					`Iterative FWL ↔ Pseudo-J converged in ${completedIters} pass(es) (ΔFWL = ${fmtDispDepth(finalDeltaM, 1)} ${dUnit}).`
				);
			}
		} else if (!projectData.error) {
			const doneLabel = targetSnap.systemName
				? `"${targetSnap.systemName}" FWL (${fmtDispDepth(projectData.getShfSystemFwl(targetSnap.systemName), 1)} ${dUnit} TVDSS)`
				: `FWL (${fmtDispDepth(projectData.shfParams.fwl, 1)} ${dUnit} TVDSS)`;
			appStatus.success(
				`Optimized ${doneLabel}. Click Compute SHF to update SHF curves.`
			);
		}
	}

	let isSavingContacts = $state(false);

	function buildContactsRequestPayload(saveFlag: boolean) {
		const sp = projectData.shfParams;
		const zoneGroupsPayload = so.solvePerZone
			? projectData.buildShfZoneGroupsPayload()
			: [];
		const fluidByZonePayload =
			so.solvePerZone &&
			sp.fluidSystemByZone &&
			Object.keys(sp.fluidSystemByZone).length > 0
				? sp.fluidSystemByZone
				: null;
		return {
			well_names: projectData.wellsWithTvd.map((w) => w.name),
			zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
			save: saveFlag,
			clean_slate: true,
			replace: !contactCutoffs.preserveNonShf,
			preserve_non_shf_contacts: contactCutoffs.preserveNonShf,
			selected_systems:
				saveFlag && selectedCommitSystems.length > 0 ? selectedCommitSystems : null,
			sw_pay_cutoff: contactCutoffs.swPay,
			sw_water_cutoff: contactCutoffs.swWater,
			phit_cutoff: contactCutoffs.phitMin,
			vsh_cutoff: contactCutoffs.vshMax,
			require_pay: contactCutoffs.requirePay,
			fluid_system: sp.fluidSystem ?? 'auto',
			fwl: sp.fwl,
			fwl_by_zone:
				so.solvePerZone && sp.fwlByZone && Object.keys(sp.fwlByZone).length > 0
					? sp.fwlByZone
					: null,
			goc: sp.fluidSystem === 'gas_oil_water' ? sp.goc : null,
			goc_by_zone:
				so.solvePerZone && sp.gocByZone && Object.keys(sp.gocByZone).length > 0
					? sp.gocByZone
					: null,
			zone_groups: zoneGroupsPayload.length > 0 ? zoneGroupsPayload : null,
			fluid_system_by_zone: fluidByZonePayload
		};
	}

	async function openContactPreviewModal(refreshOnly: boolean = false) {
		if (!workbench.projectId) return;
		if (!refreshOnly) showContactModal = true;
		isPreviewingContacts = true;
		contactPreviewError = null;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/contacts/extract_and_save`,
				buildContactsRequestPayload(false)
			);
			const rows: any[] = Array.isArray(res?.contacts) ? res.contacts : [];
			contactPreviewRows = rows;
			const foundSys = Array.from(
				new Set(rows.map((r) => String(r?.zone ?? 'Unzoned').trim() || 'Unzoned'))
			);
			if (!refreshOnly || selectedCommitSystems.length === 0) {
				selectedCommitSystems = foundSys;
			} else {
				const foundUp = new Set(foundSys.map((s) => s.toUpperCase()));
				selectedCommitSystems = selectedCommitSystems.filter((s) =>
					foundUp.has(s.toUpperCase())
				);
				if (selectedCommitSystems.length === 0) selectedCommitSystems = foundSys;
			}
		} catch (e: any) {
			contactPreviewError = e?.message || 'Failed to preview extracted contacts';
			contactPreviewRows = [];
		} finally {
			isPreviewingContacts = false;
		}
	}

	function toggleCommitSystem(sysName: string) {
		const exists = selectedCommitSystems.some(
			(s) => s.toUpperCase() === sysName.toUpperCase()
		);
		if (exists) {
			selectedCommitSystems = selectedCommitSystems.filter(
				(s) => s.toUpperCase() !== sysName.toUpperCase()
			);
		} else {
			selectedCommitSystems = [...selectedCommitSystems, sysName];
		}
	}

	function contactBadgeClass(cType: string): string {
		const t = (cType || '').toUpperCase();
		if (t.startsWith('G')) return 'border-red-200 bg-red-50 text-red-700';
		if (t.startsWith('O')) return 'border-emerald-200 bg-emerald-50 text-emerald-800';
		return 'border-blue-200 bg-blue-50 text-blue-700';
	}

	async function commitPreviewedContacts() {
		if (!workbench.projectId || filteredContactPreviewRows.length === 0) return;
		isSavingContacts = true;
		contactPreviewError = null;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/contacts/extract_and_save`,
				buildContactsRequestPayload(true)
			);
			const count = res.saved_count ?? res.contacts_count ?? 0;
			showContactModal = false;
			appStatus.success(
				`Committed ${count} fluid contact(s) to well ancillary data${contactCutoffs.preserveNonShf ? ' (FPT/Manual contacts preserved)' : ''}.`
			);
			if (workbench.projectId) {
				await projectData.selectProject(workbench.projectId);
			}
		} catch (e: any) {
			contactPreviewError = e?.message || 'Failed to commit fluid contacts';
		} finally {
			isSavingContacts = false;
		}
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['shf']} />
		{#if projectData.activeWells.length > 0 && projectData.wellsWithoutTvd.length > 0}
			{#if projectData.wellsWithTvd.length === 0}
				<div
					class="m-2 rounded-sm border border-red-300 bg-red-50 p-2 text-[11px] leading-snug text-red-900"
				>
					<div class="font-bold">TVDSS Required — SHF &amp; Stick Plot Disabled</div>
					<div class="mt-0.5 text-[10.5px] text-red-800">
						None of the {projectData.activeWells.length} selected well(s) have a
						<span class="mono-num font-semibold">TVDSS</span> /
						<span class="mono-num font-semibold">TVD</span> curve or directional survey (&ge;
						2 stations). True Vertical Depth Subsea is never assumed equal to Measured Depth
						(MD). Import directional surveys or TVDSS/TVD curves to enable SHF &amp; FWL optimization.
					</div>
				</div>
			{:else}
				<div
					class="m-2 rounded-sm border border-amber-300 bg-amber-50 p-2 text-[10.5px] leading-snug text-amber-900"
				>
					<div class="font-semibold">
						{projectData.wellsWithoutTvd.length} well(s) without TVDSS excluded (TVDSS &ne;
						MD):
					</div>
					<div class="mono-num mt-0.5 text-[10px] text-amber-800">
						{projectData.wellsWithoutTvd.map((w) => w.name).join(', ')}
					</div>
				</div>
			{/if}
		{/if}

		<!-- Hydraulic System / Zone Grouping Strip (mirrors MultiWellFpt) -->
		{#if availableZones.length > 1 || (projectData.shfParams.zoneGroups ?? []).length > 0}
			<div
				class="border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 py-2 text-[10px]"
			>
				<div class="flex items-center justify-between gap-1">
					<span class="font-semibold text-[var(--text-primary)]">
						Hydraulic System / Contacts
					</span>
					<div
						class="flex h-5 items-center rounded-xs border border-[var(--border-hairline)] bg-white p-0.5 text-[9.5px]"
					>
						<button
							type="button"
							onclick={() => {
								so.solvePerZone = false;
								projectData.shfParams.activeSystem = 'ALL';
							}}
							class="h-4 rounded-xs px-1.5 font-semibold transition-colors {!so.solvePerZone
								? 'bg-[var(--accent-primary)] text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
							title="Fit a single shared Free Water Level across all selected zones"
						>
							Field-Wide
						</button>
						<button
							type="button"
							onclick={() => (so.solvePerZone = true)}
							class="h-4 rounded-xs px-1.5 font-semibold transition-colors {so.solvePerZone
								? 'bg-[var(--accent-primary)] text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
							title="Group communicating zones into hydraulic systems and solve contacts per system"
						>
							By System
						</button>
					</div>
				</div>

				{#if so.solvePerZone}
					<div class="mt-1.5 flex items-center justify-between gap-1">
						<span class="text-[9.5px] text-[var(--text-muted)]">
							{availableSystems.length} system{availableSystems.length === 1 ? '' : 's'}
							({availableZones.length}z)
						</span>
						<div class="flex items-center gap-1">
							{#if projectData.topsCompartmentGroups.length > 0}
								<button
									type="button"
									onclick={() => projectData.importShfGroupsFromTops()}
									class="rounded-xs border border-indigo-300 bg-indigo-50 px-1.5 py-0.5 text-[9px] font-semibold text-indigo-800 hover:bg-indigo-100"
									title="Auto-populate {projectData.topsCompartmentGroups.length} hydraulic system(s) from Formation Tops Fault Block & Pressure System tags"
								>
									↓ From Tops ({projectData.topsCompartmentGroups.length})
								</button>
							{/if}
							{#if fptImportCandidate}
								<button
									type="button"
									onclick={() => projectData.importShfGroupsFromFpt()}
									class="rounded-xs border border-emerald-300 bg-emerald-50 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-800 hover:bg-emerald-100"
									title="Import {fptImportCandidate.groups.length} hydraulic zone group(s) from {fptImportCandidate.sourceLabel}"
								>
									↓ From FPT ({fptImportCandidate.groups.length})
								</button>
							{/if}
							<button
								type="button"
								onclick={() => (showGroupEditor = !showGroupEditor)}
								class="rounded-xs border px-1.5 py-0.5 text-[9px] font-semibold transition-colors {showGroupEditor ||
								activeGroupCount > 0
									? 'border-sky-300 bg-sky-50 text-sky-800 hover:bg-sky-100'
									: 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)] hover:bg-slate-50'}"
								title="Group hydraulically communicating zones into a shared FWL & contact system"
							>
								{activeGroupCount > 0
									? `Groups (${activeGroupCount})`
									: 'Group zones'}
								{showGroupEditor ? '▴' : '▾'}
							</button>
						</div>
					</div>

					<!-- Active System Pill Bar (compact & scrollable for high-zone-count projects) -->
					{#if availableSystems.length > 0}
						<div class="mt-1.5 flex max-h-24 flex-wrap gap-1 overflow-y-auto pr-0.5">
							<button
								type="button"
								onclick={() => (projectData.shfParams.activeSystem = 'ALL')}
								class="rounded-xs px-1.5 py-0.5 text-[9.5px] font-semibold transition-colors {(projectData
									.shfParams.activeSystem || 'ALL') === 'ALL'
									? 'bg-[var(--accent-primary)] text-white'
									: 'bg-slate-100 text-[var(--text-secondary)] hover:bg-slate-200'}"
							>
								All ({availableSystems.length})
							</button>
							{#each displayedSystems as sys (sys.name)}
								{@const isActive =
									(projectData.shfParams.activeSystem || 'ALL').toUpperCase() ===
									sys.name.toUpperCase()}
								{@const sysFluid = projectData.getShfSystemFluid(sys.name)}
								{@const sysMetric = optMetricsBySystem.get(sys.name.toUpperCase())}
								{@const hasSpreadWarn =
									typeof sysMetric?.fwl_well_spread === 'number' &&
									sysMetric.fwl_well_spread > 5.0}
								<button
									type="button"
									onclick={() => (projectData.shfParams.activeSystem = sys.name)}
									title={sys.isGroup
										? `Shared hydraulic system: ${sys.members.join(', ')}${hasSpreadWarn ? ` · ⚠ ${fmtDispDepth(sysMetric.fwl_well_spread, 1)} ${dUnit} well FWL spread` : ''}`
										: `${sys.name}${hasSpreadWarn ? ` · ⚠ ${fmtDispDepth(sysMetric.fwl_well_spread, 1)} ${dUnit} well FWL spread` : ''}`}
									class="flex items-center gap-1 rounded-xs px-1.5 py-0.5 text-[9.5px] font-medium transition-colors {isActive
										? 'bg-[var(--accent-primary)] font-semibold text-white'
										: 'bg-slate-100 text-[var(--text-secondary)] hover:bg-slate-200'}"
								>
									<span
										class="inline-block h-1.5 w-1.5 rounded-full"
										style="background-color: {isActive
											? '#FFFFFF'
											: FLUID_DOT_COLOR[sysFluid]}"
									></span>
									<span>{sys.name}</span>
									{#if sys.members.length > 1}
										<span
											class="rounded-xs px-0.5 text-[8.5px] {isActive
												? 'bg-white/20 text-white'
												: 'bg-sky-100 text-sky-800'}"
										>
											{sys.members.length}z
										</span>
									{/if}
									{#if hasSpreadWarn}
										<span
											class={isActive ? 'text-amber-200' : 'text-amber-600'}
											title="Per-well optimal FWLs diverge by {fmtDispDepth(
												sysMetric.fwl_well_spread,
												1
											)} {dUnit} — check for fault compartmentalization or tilt"
										>
											⚠
										</span>
									{/if}
								</button>
							{/each}
							{#if hiddenUngroupedCount > 0}
								<button
									type="button"
									onclick={() => (showAllUngroupedSystems = true)}
									class="rounded-xs border border-dashed border-slate-300 bg-white px-1.5 py-0.5 text-[9px] font-semibold text-slate-600 hover:bg-slate-100"
									title="Show all {availableSystems.length} systems including {hiddenUngroupedCount} ungrouped zones"
								>
									+{hiddenUngroupedCount} ungrouped
								</button>
							{:else if showAllUngroupedSystems && availableSystems.length > 15}
								<button
									type="button"
									onclick={() => (showAllUngroupedSystems = false)}
									class="rounded-xs border border-slate-300 bg-white px-1.5 py-0.5 text-[9px] font-semibold text-slate-600 hover:bg-slate-100"
								>
									Collapse ungrouped
								</button>
							{/if}
						</div>
					{/if}

					<!-- Inline Hydraulic System Group Manager -->
					{#if showGroupEditor}
						<div
							class="mt-1.5 space-y-1.5 rounded-xs border border-sky-200 bg-white p-1.5 text-[10px]"
						>
							<div class="flex items-center justify-between gap-1">
								<span class="font-semibold text-[var(--text-primary)]">
									Shared Hydraulic Systems
								</span>
								<div class="flex items-center gap-1">
									<button
										type="button"
										onclick={() => projectData.createShfZoneGroup()}
										class="rounded-xs border border-[var(--accent-primary)] bg-blue-50 px-1.5 py-0.5 text-[9px] font-semibold text-[var(--accent-primary)] hover:bg-blue-100"
									>
										+ New Group
									</button>
									{#if (projectData.shfParams.zoneGroups ?? []).length > 0}
										<button
											type="button"
											onclick={() => projectData.resetShfZoneGroups()}
											class="rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 text-[9px] text-[var(--text-muted)] hover:bg-slate-50 hover:text-[var(--text-primary)]"
											title="Remove all custom zone groups"
										>
											Reset
										</button>
									{/if}
								</div>
							</div>
							<p class="text-[9px] leading-snug text-[var(--text-muted)]">
								Pool communicating zones that share one Free Water Level &amp; fluid
								column. Ungrouped zones are solved independently.
							</p>
							{#if availableZones.length > 15 && (projectData.shfParams.zoneGroups ?? []).length > 0}
								<input
									type="text"
									bind:value={groupZoneSearch}
									placeholder="Filter {availableZones.length} zones..."
									class="h-5.5 w-full rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] text-[var(--text-primary)]"
								/>
							{/if}
							{#if (projectData.shfParams.zoneGroups ?? []).length === 0}
								<div
									class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5 text-center text-[9.5px] text-[var(--text-muted)]"
								>
									No custom systems yet. Click <strong>+ New Group</strong>
									{#if fptImportCandidate}
										or <strong>↓ From FPT</strong>
									{/if}
									to combine communicating zones.
								</div>
							{:else}
								<div class="space-y-1.5">
									{#each projectData.shfParams.zoneGroups as grp (grp.id)}
										<div
											class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
										>
											<div class="mb-1 flex items-center gap-1">
												<input
													type="text"
													value={grp.name}
													onchange={(e) =>
														projectData.renameShfZoneGroup(
															grp.id,
															(e.currentTarget as HTMLInputElement)
																.value
														)}
													placeholder="System name"
													class="h-5 flex-1 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[10px] font-semibold text-[var(--text-primary)]"
												/>
												<span
													class="mono-num text-[9px] text-[var(--text-muted)]"
												>
													{grp.zones.length}z
												</span>
												<button
													type="button"
													onclick={() =>
														projectData.deleteShfZoneGroup(grp.id)}
													class="h-5 w-5 rounded-xs text-[11px] text-[var(--text-muted)] hover:bg-red-50 hover:text-red-600"
													title="Delete group (ungroup its zones)"
												>
													×
												</button>
											</div>
											<div class="flex max-h-28 flex-wrap gap-1 overflow-y-auto pr-0.5">
												{#each filteredEditorZones as z (z)}
													{@const owner = zoneOwnerMap.get(z.toUpperCase())}
													{@const inThis = owner?.id === grp.id}
													{@const inOther = owner && owner.id !== grp.id}
													<button
														type="button"
														onclick={() =>
															projectData.toggleZoneInShfGroup(
																grp.id,
																z
															)}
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
							{#if ungroupedZones.length > 0 && (projectData.shfParams.zoneGroups ?? []).length > 0}
								<div class="text-[9px] text-[var(--text-muted)]">
									Independent: {ungroupedZones.join(', ')}
								</div>
							{/if}
						</div>
					{/if}
				{/if}
			</div>
		{/if}

		<ParameterSection
			title="SHF Method & Multi-Well FWL Optimizer"
			badge={fwlOptResult
				? `FWL=${fmtDispDepth(fwlOptResult.fwl, 1)}${dUnit}`
				: projectData.shfParams.calibrationSource === 'choo'
					? `Choo b0=${fmtNum(projectData.shfParams.chooB0 ?? 0.4, 2)}`
					: projectData.shfParams.calibrationSource === 'pseudo_j'
						? 'Pseudo-J (Logs)'
						: MODEL_META[projectData.shfParams.model].badge}
		>
			<!-- Calibration Source Switcher: Lab SCAL vs Pseudo-J vs Choo Analytical -->
			<div class="mb-2">
				<div class="mb-1 flex items-center justify-between text-[10px]">
					<span class="font-semibold tracking-wider text-[var(--text-muted)] uppercase">
						Calibration Source
					</span>
					<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
						{projectData.shfParams.calibrationSource === 'choo'
							? 'Analytical Dual-Water (No SCAL)'
							: projectData.shfParams.calibrationSource === 'pseudo_j'
								? 'Open-Hole Logs (PERM_TRANS)'
								: 'Laboratory Core Pc'}
					</span>
				</div>
				<div
					class="grid grid-cols-3 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5"
				>
					{#each [['scal', 'Lab SCAL'], ['pseudo_j', 'Pseudo-J'], ['choo', 'Choo (2010)']] as [srcKey, srcLbl]}
						<button
							type="button"
							onclick={() =>
								selectCalibrationSource(srcKey as 'scal' | 'pseudo_j' | 'choo')}
							class="h-6 rounded-xs px-1 text-[10px] font-semibold transition-colors {(projectData
								.shfParams.calibrationSource ?? 'scal') === srcKey
								? 'bg-[var(--accent-primary)] text-white shadow-2xs'
								: 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)]'}"
						>
							{srcLbl}
						</button>
					{/each}
				</div>
			</div>

			{#if (projectData.shfParams.calibrationSource ?? 'scal') === 'scal'}
				{#if projectData.shfResult && projectData.shfResult.has_real_scal === false}
					<div
						class="mb-2 flex items-center justify-between gap-1.5 rounded-xs border border-amber-300 bg-amber-50 px-2 py-1 text-[10px] text-amber-900"
					>
						<span>No lab SCAL Pc plugs loaded (using synthetic preview).</span>
						<button
							type="button"
							onclick={() => selectCalibrationSource('pseudo_j')}
							class="shrink-0 rounded-xs border border-amber-500 bg-white px-1.5 py-0.5 font-semibold text-amber-900 hover:bg-amber-100"
						>
							Use Pseudo-J →
						</button>
					</div>
				{/if}
				<div class="grid grid-cols-3 gap-1">
					{#each [['leverett_j', 'Leverett-J'], ['skelt_harrison', 'Skelt-Harrison'], ['cuddy', 'Cuddy Bvw']] as [m, lbl]}
						<button
							type="button"
							onclick={() => selectShfModel(m as any)}
							class="h-6 rounded-sm border text-[10px] font-medium {projectData.shfParams
								.model === m
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
						>
							{lbl}
						</button>
					{/each}
				</div>
			{:else if (projectData.shfParams.calibrationSource ?? 'scal') === 'choo'}
				<!-- Choo (2010) Analytical Dual-Water SHF Panel -->
				<div
					class="mb-2 space-y-2 rounded-sm border border-emerald-200 bg-emerald-50/40 p-2 text-[10px]"
				>
					<div class="flex items-center justify-between">
						<span class="font-semibold text-[var(--text-primary)]">
							Choo (2010) Dual-Water SHF
						</span>
						<span class="mono-num text-[9px] text-emerald-800">
							Sw = Je(Swb) / J^b(Swb)
						</span>
					</div>

					<NumericScrubber
						label="Clean-Rock Exponent b0"
						unit="dimless"
						bind:value={projectData.shfParams.chooB0}
						min={0.1}
						max={0.9}
						step={0.01}
						decimals={2}
					/>
					<div class="text-[9px] text-[var(--text-muted)]">
						SPWLA-2010-68417 eqs. 16–23 (clean clastic range 0.30–0.50; default 0.40).
						Resistivity-independent when paired with Choo permeability.
					</div>

					<div
						class="flex items-center justify-between rounded-sm border border-emerald-300/60 bg-emerald-50/80 px-2 py-1 text-[10px]"
						title="Choo (2010) eqs. 16-23 include clay-bound water (Swb = 1 - PHIE/PHIT) and output total water saturation"
					>
						<span class="mono-num font-semibold text-emerald-900">
							PHIT + PHIE → SWT (Total Basis Locked)
						</span>
						<span class="text-[9px] text-emerald-700">CBW Incl.</span>
					</div>

					<label class="flex cursor-pointer items-center gap-1.5 text-[10px]">
						<input
							type="checkbox"
							bind:checked={projectData.shfParams.chooSaveAsShf}
							class="h-3 w-3 accent-emerald-600"
						/>
						<span class="text-[var(--text-secondary)]">
							Also write to <code class="mono-num font-semibold">SHF</code> on save
							(default saves <code class="mono-num font-semibold">SW_CHOO</code> only)
						</span>
					</label>

					<div class="rounded-xs border border-amber-200/80 bg-amber-50/60 px-1.5 py-1 text-[9px] text-amber-900">
						Validity: water-wet clastics under primary drainage. Not valid for carbonates,
						mixed/oil-wet rock, or imbibition.
					</div>
				</div>
			{:else}
				<!-- Pseudo-J Configuration Panel -->
				<div
					class="mb-2 space-y-2 rounded-sm border border-blue-200 bg-blue-50/40 p-2 text-[10px]"
				>
					<div>
						<div class="mb-1 flex items-center justify-between">
							<span class="font-semibold text-[var(--text-primary)]">
								Pseudo-J Formulation
							</span>
							<span class="mono-num text-[9px] text-blue-800">
								{projectData.shfParams.pseudoJForm === 'height'
									? 'J = h · √(k/φ)'
									: 'J = 0.217·(Pc/σcosθ)·√(k/φ)'}
							</span>
						</div>
						<div class="grid grid-cols-2 gap-1">
							{#each [['leverett_pc', 'Buoyancy J (Pc / σcosθ)'], ['height', 'Simplified (h · √(k/φ))']] as [fKey, fLbl]}
								<button
									type="button"
									onclick={() => {
										projectData.shfParams.pseudoJForm = fKey as
											| 'leverett_pc'
											| 'height';
									}}
									class="h-6 rounded-sm border px-1 text-[10px] font-medium transition-colors {(projectData
										.shfParams.pseudoJForm ?? 'leverett_pc') === fKey
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
								>
									{fLbl}
								</button>
							{/each}
						</div>
					</div>

					<div>
						<div class="mb-1 flex items-center justify-between">
							<span class="font-semibold text-[var(--text-primary)]">
								Porosity – Saturation Pair (Project SSOT)
							</span>
							<span class="mono-num text-[9px] text-[var(--text-muted)]">
								k = PERM_TRANS only
							</span>
						</div>
						<div
							class="flex items-center justify-between rounded-sm border border-[var(--accent-primary)]/30 bg-blue-50/70 px-2 py-1 text-[10px]"
							title="Controlled globally from the Top Bar Basis Contract toggle"
						>
							<span class="mono-num font-semibold text-[var(--accent-primary)]">
								{projectData.shfParams.pseudoJPair === 'phit_swt'
									? 'PHIT – SWT (Total)'
									: 'PHIE – SWE (Effective)'}
							</span>
							<span class="text-[9px] text-[var(--text-muted)]">Top Bar SSOT</span>
						</div>
					</div>

					<div class="flex flex-wrap items-center justify-between gap-1.5 pt-0.5">
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						>
							{#each [['sw', 'J vs Sw'], ['swn', 'J vs Swn']] as [sKey, sLbl]}
								<button
									type="button"
									onclick={() => projectData.setShfJSatMode(sKey as 'sw' | 'swn')}
									class="h-5 px-1.5 text-[9.5px] font-medium first:border-r first:border-[var(--border-hairline)] {(projectData
										.shfParams.jSatMode ?? 'sw') === sKey
										? 'bg-[var(--accent-primary)] font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{sLbl}
								</button>
							{/each}
						</div>
						<label
							class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-primary)]"
							title="Overlay real laboratory SCAL capillary pressure J-points on the Pseudo-J crossplot for QC"
						>
							<input
								type="checkbox"
								bind:checked={projectData.shfParams.pseudoJOverlayScal}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Overlay Lab SCAL</span>
						</label>
					</div>

					<details class="border-t border-blue-200/70 pt-1.5">
						<summary
							class="cursor-pointer text-[9.5px] font-semibold text-blue-900 select-none hover:underline"
						>
							Log QC Cutoffs &amp; Quantile Binning
						</summary>
						<div class="mt-1.5 space-y-0.5">
							<NumericScrubber
								label="HAFWL Min"
								value={toDispDepth(projectData.shfParams.pseudoJHMin, 1)}
								onchange={(v) =>
									(projectData.shfParams.pseudoJHMin = fromDispDepth(v))}
								unit={dUnit}
								min={0}
								max={dUnit === 'ft' ? 160 : 50}
								step={dUnit === 'ft' ? 1.0 : 0.5}
								decimals={1}
							/>
							<NumericScrubber
								label="Vshale Max"
								bind:value={projectData.shfParams.pseudoJVshMax}
								unit="v/v"
								min={0.05}
								max={1.0}
								step={0.05}
								decimals={2}
							/>
							<NumericScrubber
								label="Porosity Min"
								bind:value={projectData.shfParams.pseudoJPhiMin}
								unit="v/v"
								min={0.005}
								max={0.25}
								step={0.005}
								decimals={3}
							/>
							<NumericScrubber
								label="PERM_TRANS Min"
								bind:value={projectData.shfParams.pseudoJPermMin}
								unit="mD"
								min={0.001}
								max={50}
								step={0.01}
								decimals={3}
							/>
							<NumericScrubber
								label="Sw Min"
								bind:value={projectData.shfParams.pseudoJSwMin}
								unit="v/v"
								min={0.005}
								max={0.5}
								step={0.01}
								decimals={2}
							/>
							<NumericScrubber
								label="Sw Max"
								bind:value={projectData.shfParams.pseudoJSwMax}
								unit="v/v"
								min={0.3}
								max={1.0}
								step={0.02}
								decimals={2}
							/>
						</div>
						<div class="mt-1.5 space-y-1 border-t border-blue-200/60 pt-1.5">
							<label class="flex cursor-pointer items-center gap-1.5 text-[10px]">
								<input
									type="checkbox"
									bind:checked={projectData.shfParams.pseudoJUseBinning}
									class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
								/>
								<span class="font-medium text-[var(--text-primary)]"
									>Log-J Quantile Binning</span
								>
							</label>
							{#if projectData.shfParams.pseudoJUseBinning}
								<NumericScrubber
									label="Quantile Bins"
									bind:value={projectData.shfParams.pseudoJNBins}
									unit="bins"
									min={8}
									max={50}
									step={1}
									decimals={0}
								/>
							{/if}
						</div>
					</details>
				</div>

				{#if projectData.shfResult?.pseudo_j_data?.warnings && projectData.shfResult.pseudo_j_data.warnings.length > 0}
					<div
						class="mb-2 space-y-0.5 rounded-xs border border-amber-300 bg-amber-50 p-1.5 text-[9.5px] leading-snug text-amber-900"
					>
						{#each projectData.shfResult.pseudo_j_data.warnings as warnMsg}
							<div>⚠ {warnMsg}</div>
						{/each}
					</div>
				{/if}
			{/if}

			{#if projectData.shfResult?.fit_qc && Object.keys(projectData.shfResult.fit_qc).length > 0}
				<details class="mb-2 rounded-xs border border-[var(--border-hairline)] p-1.5 text-[10px]">
					<summary class="cursor-pointer font-medium text-[var(--text-secondary)]">
						J-fit QC (Swn domain)
					</summary>
					<table class="mt-1 w-full text-[9.5px] leading-snug">
						<thead>
							<tr class="text-left text-[var(--text-secondary)]">
								<th>RT</th>
								<th>Plugs/Pts</th>
								<th>Swirr</th>
								<th>J entry (90% CI)</th>
								<th>Pd*</th>
							</tr>
						</thead>
						<tbody>
							{#each Object.entries(projectData.shfResult.fit_qc) as [rtKey, q] (rtKey)}
								<tr>
									<td>{q.label}</td>
									<td>{q.n_plugs}/{q.count}</td>
									<td>{q.swirr !== null ? q.swirr.toFixed(2) : '—'}</td>
									<td>
										{q.j_entry.toFixed(3)}
										{#if q.band}({q.band.a_p05.toFixed(3)}–{q.band.a_p95.toFixed(3)}){/if}
									</td>
									<td>{q.pd_extrapolated !== null ? q.pd_extrapolated.toFixed(2) : '—'}</td>
								</tr>
							{/each}
						</tbody>
					</table>
					<div class="mt-0.5 text-[9px] text-[var(--text-secondary)]">
						*Pd = extrapolated entry pressure (psi) from J at Swn = 1, not a measured entry pressure.
					</div>
				</details>
			{/if}
			{#if projectData.shfResult?.fit_warnings && projectData.shfResult.fit_warnings.length > 0}
				<div
					class="mb-2 space-y-0.5 rounded-xs border border-amber-300 bg-amber-50 p-1.5 text-[9.5px] leading-snug text-amber-900"
				>
					{#each projectData.shfResult.fit_warnings as warnMsg (warnMsg)}
						<div>⚠ {warnMsg}</div>
					{/each}
				</div>
			{/if}

			<div class="mt-1.5 flex items-center justify-between text-[11px]">
				<span class="text-[var(--text-secondary)]">Loss Objective:</span>
				<select
					bind:value={so.optLoss}
					class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-6 pl-1.5 text-[11px] font-medium"
				>
					<option value="bvw">BVHC / BVW (Bulk Volume)</option>
					<option value="rmse">RMSE (L2, Sw)</option>
					<option value="huber">Huber Robust (Sw)</option>
					<option value="mae">MAE (L1, Sw)</option>
				</select>
			</div>

			<div class="mt-1 flex flex-wrap items-center justify-between gap-y-1 text-[11px]">
				<label class="flex cursor-pointer items-center gap-1">
					<input
						type="checkbox"
						bind:checked={so.solvePerZone}
						onchange={() => {
							if (
								!so.solvePerZone &&
								Object.keys(projectData.shfParams.fwlByZone).length > 0
							) {
								void clearZoneFwls();
							}
						}}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span class="font-semibold text-[var(--text-primary)]">Per-System FWL</span>
				</label>
				<label class="flex cursor-pointer items-center gap-1">
					<input
						type="checkbox"
						bind:checked={so.poreVolumeWeighted}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Φ-Weighted</span>
				</label>
				<label
					class="flex cursor-pointer items-center gap-1"
					title="Weight residuals by hydrocarbon pore volume (Phi * (1 - Sw)) so oil pay samples drive the FWL depth"
				>
					<input
						type="checkbox"
						bind:checked={so.payWeighted}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Pay-Weighted</span>
				</label>
				<label class="flex cursor-pointer items-center gap-1">
					<input
						type="checkbox"
						bind:checked={so.equalWellWeights}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Equal Well Wt</span>
				</label>
				<label class="flex cursor-pointer items-center gap-1">
					<input
						type="checkbox"
						bind:checked={so.useMdtPrior}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>MDT Prior</span>
				</label>
				{#if (projectData.shfParams.calibrationSource ?? 'scal') === 'pseudo_j'}
					<label
						class="flex cursor-pointer items-center gap-1"
						title="Alternate FWL optimization and Pseudo-J (a, b) refitting up to 3 passes to eliminate initial-FWL bias"
					>
						<input
							type="checkbox"
							bind:checked={so.iterativePseudoJ}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span class="font-medium text-blue-800">Iterative Pseudo-J</span>
					</label>
				{/if}
			</div>

			{#if so.useMdtPrior}
				{@const mdtPriorCount = Object.keys(projectData.shfParams.mdtPriorsByZone ?? {}).length}
				<div
					class="mt-1.5 space-y-1.5 rounded-xs border border-violet-200 bg-violet-50/45 p-1.5 text-[10px]"
				>
					<div class="flex items-center justify-between gap-1">
						<span class="font-semibold text-violet-900">
							FPT / MDT Contact Priors
							{#if mdtPriorCount > 0}
								<span class="mono-num font-normal text-violet-700">
									({mdtPriorCount} keyed)
								</span>
							{/if}
						</span>
						<div class="flex items-center gap-1">
							<button
								type="button"
								disabled={isPullingFptPriors || projectData.isComputingMultiWell}
								onclick={handlePullFptPriors}
								title="Query FPT pressure-gradient analysis and import P50 contacts + P10–P90 tolerance bounds per system"
								class="rounded-xs border border-violet-400 bg-white px-1.5 py-0.5 text-[9px] font-semibold text-violet-800 hover:bg-violet-100 disabled:opacity-50"
							>
								{isPullingFptPriors ? 'Pulling…' : '↓ Pull FPT (P10–P90)'}
							</button>
							{#if mdtPriorCount > 0}
								<button
									type="button"
									onclick={() => projectData.clearShfMdtPriors()}
									class="rounded-xs border border-[var(--border-hairline)] bg-white px-1 py-0.5 text-[9px] text-[var(--text-muted)] hover:text-red-600"
									title="Clear per-system FPT priors"
								>
									×
								</button>
							{/if}
						</div>
					</div>
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber
							label="MDT FWL (TVDSS)"
							value={toDispDepth(so.mdtFwl, 1)}
							onchange={(v) => (so.mdtFwl = fromDispDepth(v))}
							unit="{dUnit} TVDSS"
							min={0}
							max={dUnit === 'ft' ? 35000 : 10000}
							step={dUnit === 'ft' ? 10.0 : 5.0}
							decimals={1}
						/>
						<NumericScrubber
							label="Prior Weight"
							bind:value={so.mdtWeight}
							min={0.1}
							max={10.0}
							step={0.2}
						/>
					</div>
					<NumericScrubber
						label="± Bound Tol (0 = soft)"
						value={so.mdtTolerance ? toDispDepth(so.mdtTolerance, 1) : 0}
						onchange={(v) =>
							(so.mdtTolerance = v > 0 ? fromDispDepth(v) : null)}
						unit={dUnit}
						min={0}
						max={dUnit === 'ft' ? 500 : 150}
						step={dUnit === 'ft' ? 5.0 : 1.0}
						decimals={1}
					/>
				</div>
			{/if}

			<button
				type="button"
				disabled={projectData.isComputingMultiWell || projectData.wellsWithTvd.length === 0}
				onclick={runOptimizeFwl}
				title={projectData.wellsWithTvd.length === 0
					? 'Disabled: No selected wells have TVDSS/TVD or directional survey (TVDSS is never assumed equal to MD)'
					: 'Optimize Free Water Level (FWL) & fluid contacts in TVDSS using wells with valid TVDSS'}
				class="mt-1.5 h-7 w-full rounded-sm border border-blue-600 bg-blue-50 px-2 text-xs font-semibold text-blue-800 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-50"
			>
				{optimizeTarget.label}
			</button>

			{#if fwlOptResult}
				<div
					class="mt-1.5 grid grid-cols-2 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
				>
					<div>
						<span class="text-[var(--text-muted)]">Field Fallback FWL (TVDSS):</span>
						<div class="mono-num font-bold text-blue-700">
							{fmtDispDepth(fwlOptResult.fwl, 1)} {dUnit} TVDSS
						</div>
					</div>
					<div>
						<span class="text-[var(--text-muted)]">{contactHeaderLabel} (TVDSS):</span>
						<div class="mono-num font-semibold">
							{fmtDispDepth(fwlOptResult.owc, 1)} / {fmtDispDepth(
								fwlOptResult.ttz,
								1
							)} {dUnit}
						</div>
					</div>
					<div>
						<span class="text-[var(--text-muted)]">Transition Zone:</span>
						<div class="mono-num font-semibold">
							{fmtDispDepth(fwlOptResult.transition_zone_thickness, 1)} {dUnit}
						</div>
					</div>
					<div
						title="SHF saturation fit RMSE and R² = max(0, 1 − SS_res/SS_tot) (floored at 0; check RMSE for absolute Sw misfit)."
					>
						<span class="text-[var(--text-muted)]">Fit RMSE / R²:</span>
						<div class="mono-num font-semibold">
							{fmtNum(fwlOptResult.rmse, 3)} /
							<span class={metricCardToneClass(gradeR2Parity(fwlOptResult.r2 ?? fwlOptResult.r_squared))}>
								{fmtNum(fwlOptResult.r2 ?? fwlOptResult.r_squared, 3)}
							</span>
						</div>
					</div>
					{#if typeof fwlOptResult.fwl_reconciliation_diff === 'number' && Number.isFinite(fwlOptResult.fwl_reconciliation_diff)}
						{@const diffM = fwlOptResult.fwl_reconciliation_diff}
						<div
							class="col-span-2 flex items-center justify-between border-t border-[var(--border-hairline)] pt-1"
						>
							<span class="text-[var(--text-muted)]">Δ(SHF − MDT FWL):</span>
							<span
								class="mono-num font-semibold {Math.abs(diffM) <= 3.0
									? 'text-emerald-700'
									: Math.abs(diffM) <= 8.0
										? 'text-amber-700'
										: 'text-red-700'}"
							>
								{diffM >= 0 ? '+' : ''}{fmtDispDepth(diffM, 1)} {dUnit}
							</span>
						</div>
					{/if}
				</div>
			{/if}

			{#if (so.solvePerZone || Object.keys(projectData.shfParams.fwlByZone).length > 0) && displayedSystems.length > 0}
				{@const systemRows = displayedSystems.map((sys) => {
					const m = optMetricsBySystem.get(sys.name.toUpperCase());
					return {
						name: sys.name,
						members: sys.members,
						isGroup: sys.isGroup,
						fwl: projectData.getShfSystemFwl(sys.name),
						owc: m?.owc ?? null,
						ttz: m?.ttz ?? null,
						contactType: m?.contact_type ?? null,
						rmse: m?.rmse ?? null,
						wellSpread: m?.fwl_well_spread ?? null
					};
				})}
				<div class="mt-2">
					<div
						class="mb-1 flex items-center justify-between text-[10px] text-[var(--text-secondary)]"
					>
						<span class="font-semibold text-[var(--text-primary)]">
							System FWL &amp; Contacts ({dUnit} TVDSS)
						</span>
						{#if Object.keys(projectData.shfParams.fwlByZone).length > 0}
							<button
								type="button"
								onclick={clearZoneFwls}
								class="text-[10px] font-medium text-blue-700 hover:underline"
							>
								Clear Per-System
							</button>
						{/if}
					</div>
					<div class="max-h-56 overflow-x-auto overflow-y-auto border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-[10px]">
							<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
								<tr class="h-5 border-b border-[var(--border-hairline)]">
									<th class="px-1.5 font-semibold">System</th>
									<th class="px-1 text-center font-semibold">Fluid</th>
									<th class="px-1 text-right font-semibold">FWL ({dUnit})</th>
									<th class="px-1 text-right font-semibold">
										{contactHeaderLabel}
									</th>
									<th class="px-1 text-right font-semibold">RMSE</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each systemRows as sRow (sRow.name)}
									{@const isSelectedSys =
										(
											projectData.shfParams.activeSystem || 'ALL'
										).toUpperCase() === sRow.name.toUpperCase()}
									{@const sysFl = projectData.getShfSystemFluid(sRow.name)}
									{@const sysPrior = projectData.getShfSystemMdtPrior(sRow.name)}
									{@const sysGoc = projectData.getShfSystemGoc(sRow.name)}
									<tr
										onclick={() =>
											(projectData.shfParams.activeSystem = isSelectedSys
												? 'ALL'
												: sRow.name)}
										class="h-6 cursor-pointer transition-colors {isSelectedSys
											? 'bg-blue-50/80'
											: 'hover:bg-slate-50'}"
									>
										<td
											class="max-w-[92px] truncate px-1.5 font-semibold"
											title={sRow.isGroup
												? `${sRow.name}: ${sRow.members.join(', ')}${sysPrior ? ` · FPT P50 ${fmtDispDepth(sysPrior.fwl, 1)}${dUnit}${sysPrior.tolerance ? ` ± ${fmtDispDepth(sysPrior.tolerance, 1)}${dUnit}` : ''}` : ''}`
												: `${sRow.name}${sysPrior ? ` · FPT P50 ${fmtDispDepth(sysPrior.fwl, 1)}${dUnit}${sysPrior.tolerance ? ` ± ${fmtDispDepth(sysPrior.tolerance, 1)}${dUnit}` : ''}` : ''}`}
										>
											<span class="truncate">{sRow.name}</span>
											{#if sRow.members.length > 1}
												<span
													class="ml-0.5 rounded-xs bg-sky-100 px-0.5 text-[8.5px] font-semibold text-sky-800"
												>
													{sRow.members.length}z
												</span>
											{/if}
											{#if sysPrior && so.useMdtPrior}
												<span
													class="ml-0.5 rounded-xs bg-violet-100 px-0.5 text-[8px] font-bold text-violet-800"
													title="FPT P50: {fmtDispDepth(sysPrior.fwl, 1)} {dUnit}{sysPrior.tolerance ? ` (±${fmtDispDepth(sysPrior.tolerance, 1)} ${dUnit})` : ''}"
												>
													MDT
												</span>
											{/if}
											{#if typeof sRow.wellSpread === 'number' && sRow.wellSpread > 5.0}
												<span
													class="ml-0.5 text-amber-600"
													title="Per-well FWL spread: {fmtDispDepth(
														sRow.wellSpread,
														1
													)} {dUnit}"
												>
													⚠
												</span>
											{/if}
										</td>
										<td
											class="px-0.5 text-center"
											onclick={(e) => e.stopPropagation()}
										>
											<select
												value={sysFl}
												onchange={(e) => {
													const nextFl = (
														e.currentTarget as HTMLSelectElement
													).value as ShfFluidSystemMode;
													projectData.setShfSystemFluid(
														sRow.name,
														nextFl
													);
													if (
														nextFl === 'gas_oil_water' &&
														projectData.getShfSystemGoc(sRow.name) ===
															null
													) {
														projectData.setShfSystemGoc(
															sRow.name,
															Math.max(0, sRow.fwl - 25)
														);
													}
												}}
												aria-label="Fluid system for {sRow.name}"
												class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-0.5 text-[9.5px] font-medium"
											>
												<option value="auto">Auto</option>
												<option value="oil">Oil</option>
												<option value="gas">Gas</option>
												<option value="gas_oil_water">3-Ph</option>
											</select>
										</td>
										<td
											class="px-1 text-right"
											onclick={(e) => e.stopPropagation()}
										>
											<div class="flex flex-col items-end gap-0.5 py-0.5">
												<input
													type="number"
													step={dUnit === 'ft' ? '5.0' : '1.0'}
													value={toDispDepth(sRow.fwl, 1)}
													onchange={(e) =>
														updateSystemFwlDisplay(
															sRow.name,
															(e.currentTarget as HTMLInputElement)
																.value
														)}
													class="mono-num h-5 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[10px] font-semibold text-blue-700"
												/>
												{#if sysFl === 'gas_oil_water'}
													<div class="flex items-center gap-0.5">
														<span class="text-[8.5px] font-bold text-red-600"
															>GOC</span
														>
														<input
															type="number"
															step={dUnit === 'ft' ? '5.0' : '1.0'}
															value={sysGoc !== null
																? toDispDepth(sysGoc, 1)
																: ''}
															placeholder="GOC"
															onchange={(e) =>
																updateSystemGocDisplay(
																	sRow.name,
																	(
																		e.currentTarget as HTMLInputElement
																	).value
																)}
															class="mono-num h-4.5 w-14 rounded-xs border border-red-200 bg-red-50/40 px-1 text-right text-[9.5px] font-semibold text-red-700"
														/>
													</div>
												{/if}
											</div>
										</td>
										<td
											class="mono-num px-1 text-right text-[var(--text-secondary)]"
										>
											{sRow.owc != null
												? `${fmtDispDepth(sRow.owc, 0)} / ${fmtDispDepth(sRow.ttz, 0)}`
												: '—'}
										</td>
										<td class="mono-num px-1 text-right">
											{sRow.rmse != null ? fmtNum(sRow.rmse, 3) : '—'}
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				</div>
			{/if}
			<button
				type="button"
				onclick={() => openContactPreviewModal(false)}
				disabled={isSavingContacts ||
					isPreviewingContacts ||
					projectData.isComputingMultiWell ||
					projectData.wellsWithTvd.length === 0}
				class="mt-2.5 flex w-full items-center justify-center gap-1.5 rounded-sm border border-emerald-600 bg-emerald-50 px-2 py-1 text-[11px] font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-50"
				title="Preview extracted fluid limits & contacts (ODT, OUT, OWC, FWL, WUT, GOC, GWC) before committing to well ancillary data"
			>
				{#if isPreviewingContacts}
					Extracting Preview...
				{:else if isSavingContacts}
					Committing Contacts...
				{:else}
					Preview &amp; Commit Contacts to Ancillary
				{/if}
			</button>
		</ParameterSection>

		<ParameterSection
			title="Capillary Pressure & Fluid Parameters"
			badge={projectData.shfParams.calibrationSource === 'choo'
				? 'Choo (2010)'
				: MODEL_META[projectData.shfParams.model].label}
		>
			<div class="mb-2">
				<div class="mb-1 flex items-center justify-between text-[10px]">
					<span class="font-semibold text-[var(--text-primary)]">Fluid System</span>
					<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
						{projectData.shfParams.fluidSystem === 'gas'
							? 'Gas–Water (GWC)'
							: projectData.shfParams.fluidSystem === 'oil'
								? 'Oil–Water (OWC)'
								: projectData.shfParams.fluidSystem === 'gas_oil_water'
									? '3-Phase (GOC + OWC)'
									: 'Auto (From Logs)'}
					</span>
				</div>
				<div class="grid grid-cols-4 gap-1">
					{#each [['auto', 'Auto'], ['oil', 'Oil–Wtr'], ['gas', 'Gas–Wtr'], ['gas_oil_water', '3-Phase']] as [sysKey, sysLabel]}
						<button
							type="button"
							onclick={() => {
								projectData.shfParams.fluidSystem = sysKey as any;
								if (sysKey === 'gas') {
									projectData.shfParams.ift =
										projectData.shfParams.iftGas ?? 70.0;
								} else if (
									sysKey === 'gas_oil_water' &&
									projectData.shfParams.goc === null
								) {
									projectData.shfParams.goc = Math.max(
										0,
										Number((projectData.shfParams.fwl - 25).toFixed(1))
									);
								}
							}}
							class="h-6 rounded-sm border px-1 text-[10px] font-medium {projectData
								.shfParams.fluidSystem === sysKey
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
						>
							{sysLabel}
						</button>
					{/each}
				</div>

				<label class="mt-1.5 flex cursor-pointer items-center gap-1.5 text-[10.5px]">
					<input
						type="checkbox"
						bind:checked={projectData.shfParams.useFluidTyping}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span class="text-[var(--text-secondary)]"
						>Inherit Single-Well FLUID_TYPE / Gas Flags</span
					>
				</label>
			</div>

			<NumericScrubber
				label={projectData.shfParams.fluidSystem === 'gas'
					? 'Free Water Level — GWC (TVDSS)'
					: 'Free Water Level — FWL (TVDSS)'}
				value={toDispDepth(projectData.shfParams.fwl, 1)}
				onchange={(v) => (projectData.shfParams.fwl = fromDispDepth(v))}
				unit="{dUnit} TVDSS"
				min={0}
				max={dUnit === 'ft' ? 35000 : 10000}
				step={dUnit === 'ft' ? 5.0 : 1.0}
				decimals={1}
			/>

			{#if projectData.shfParams.fluidSystem === 'gas_oil_water'}
				<NumericScrubber
					label="Gas-Oil Contact — GOC (TVDSS)"
					value={toDispDepth(
						projectData.shfParams.goc ?? Math.max(0, projectData.shfParams.fwl - 25),
						1
					)}
					onchange={(v) => (projectData.shfParams.goc = fromDispDepth(v))}
					unit="{dUnit} TVDSS"
					min={0}
					max={dUnit === 'ft' ? 35000 : 10000}
					step={dUnit === 'ft' ? 5.0 : 1.0}
					decimals={1}
				/>
			{/if}

			{#if projectData.shfParams.fluidSystem === 'gas' || projectData.shfParams.fluidSystem === 'auto' || projectData.shfParams.fluidSystem === 'gas_oil_water'}
				<NumericScrubber
					label={projectData.shfParams.fluidSystem === 'gas'
						? 'Gas IFT (σ_gw)'
						: 'Gas IFT (Gas cap / intervals)'}
					bind:value={projectData.shfParams.iftGas}
					unit="dyn/cm"
					min={20.0}
					max={85.0}
					step={1.0}
				/>
				<NumericScrubber
					label={projectData.shfParams.fluidSystem === 'gas'
						? 'Gas Gradient (ghc)'
						: 'Gas Gradient (ggas)'}
					bind:value={projectData.shfParams.ggas}
					unit="g/cc"
					min={0.05}
					max={0.5}
					step={0.01}
				/>
			{/if}

			{#if projectData.shfParams.fluidSystem === 'oil' || projectData.shfParams.fluidSystem === 'auto' || projectData.shfParams.fluidSystem === 'gas_oil_water'}
				<NumericScrubber
					label={projectData.shfParams.fluidSystem === 'auto'
						? 'Oil IFT (Oil intervals)'
						: 'Oil IFT (σ_ow)'}
					bind:value={projectData.shfParams.ift}
					unit="dyn/cm"
					min={1.0}
					max={60.0}
					step={0.5}
				/>
				<NumericScrubber
					label={projectData.shfParams.fluidSystem === 'auto'
						? 'Oil Gradient (goil)'
						: 'Oil Gradient (ghc)'}
					bind:value={projectData.shfParams.ghc}
					unit="g/cc"
					min={0.5}
					max={0.98}
					step={0.01}
				/>
			{/if}

			<NumericScrubber
				label="Contact Angle (θ)"
				bind:value={projectData.shfParams.theta}
				unit="deg"
				min={0}
				max={90}
				step={1.0}
			/>
			<NumericScrubber
				label="Water Gradient (gw)"
				bind:value={projectData.shfParams.gw}
				unit="g/cc"
				min={0.9}
				max={1.3}
				step={0.01}
			/>

			{#if projectData.shfParams.model === 'leverett_j' && (projectData.shfParams.jSatMode ?? 'swn') === 'swn'}
				<div class="mt-2 border-t border-[var(--border-hairline)] pt-2">
					<div class="mb-1 flex items-center justify-between text-[10px]">
						<span class="font-semibold text-[var(--text-primary)]">
							Swirr Normalization Method
						</span>
						<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
							{(projectData.shfParams.swirrSource ?? 'lab_min') === 'poro_perm'
								? 'Swn uses modeled Swirr(k, φ)'
								: 'Swn uses plug min(Sw)'}
						</span>
					</div>
					<div class="grid grid-cols-2 gap-1">
						{#each [['lab_min', 'Lab Terminal Sw (Per-Plug)'], ['poro_perm', 'Poro-Perm Correlation (Modeled)']] as [srcKey, srcLabel]}
							<button
								type="button"
								onclick={() =>
									projectData.setShfSwirrSource(
										srcKey as 'lab_min' | 'poro_perm'
									)}
								class="h-6 rounded-sm border px-1.5 text-[10px] font-medium {(projectData
									.shfParams.swirrSource ?? 'lab_min') === srcKey
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{srcLabel}
							</button>
						{/each}
					</div>
				</div>
			{/if}
		</ParameterSection>

		{#if (projectData.shfParams.calibrationSource ?? 'scal') === 'choo'}
			{@const chooData = projectData.shfResult?.choo_data}
			{#if chooData}
				<ParameterSection
					title="Choo Multi-Well Parity (SW_CHOO vs SWT)"
					badge={chooData.parity_overall.rmse !== null
						? `RMSE ${fmtNum(chooData.parity_overall.rmse, 3)}`
						: `b0=${fmtNum(chooData.b0, 2)}`}
				>
					<div class="mb-2 grid grid-cols-4 gap-1 text-center">
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1">
							<div class="text-[8.5px] uppercase text-[var(--text-muted)]">RMSE</div>
							<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
								{chooData.parity_overall.rmse !== null
									? fmtNum(chooData.parity_overall.rmse, 3)
									: '—'}
							</div>
						</div>
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1">
							<div class="text-[8.5px] uppercase text-[var(--text-muted)]">Bias</div>
							<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
								{chooData.parity_overall.bias !== null
									? `${chooData.parity_overall.bias >= 0 ? '+' : ''}${fmtNum(chooData.parity_overall.bias, 3)}`
									: '—'}
							</div>
						</div>
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1">
							<div class="text-[8.5px] uppercase text-[var(--text-muted)]">R²</div>
							<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
								{chooData.parity_overall.r2 !== null
									? fmtNum(chooData.parity_overall.r2, 2)
									: '—'}
							</div>
						</div>
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1">
							<div class="text-[8.5px] uppercase text-[var(--text-muted)]">Samples</div>
							<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
								{chooData.parity_overall.n}
							</div>
						</div>
					</div>
					{#if chooData.parity_by_well.length > 0}
						<div class="max-h-40 overflow-y-auto rounded-xs border border-[var(--border-hairline)]">
							<table class="w-full text-left text-[9.5px]">
								<thead class="sticky top-0 bg-[var(--bg-subtle)] text-[8.5px] uppercase text-[var(--text-muted)]">
									<tr>
										<th class="px-1.5 py-1">Well</th>
										<th class="px-1 py-1 text-right">N</th>
										<th class="px-1 py-1 text-right">RMSE</th>
										<th class="px-1 py-1 text-right">Bias</th>
										<th class="px-1 py-1 text-right">Swb</th>
									</tr>
								</thead>
								<tbody class="divide-y divide-[var(--border-hairline)]">
									{#each chooData.parity_by_well as row}
										<tr>
											<td class="truncate px-1.5 py-0.5 font-medium text-[var(--text-primary)]">
												{row.well}
											</td>
											<td class="mono-num px-1 py-0.5 text-right text-[var(--text-secondary)]">
												{row.n}
											</td>
											<td class="mono-num px-1 py-0.5 text-right text-[var(--text-primary)]">
												{row.rmse !== null ? fmtNum(row.rmse, 3) : '—'}
											</td>
											<td class="mono-num px-1 py-0.5 text-right text-[var(--text-secondary)]">
												{row.bias !== null
													? `${row.bias >= 0 ? '+' : ''}${fmtNum(row.bias, 3)}`
													: '—'}
											</td>
											<td class="mono-num px-1 py-0.5 text-right text-[var(--text-secondary)]">
												{row.mean_swb !== null ? fmtNum(row.mean_swb, 2) : '—'}
											</td>
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					{/if}
				</ParameterSection>
			{/if}
		{:else}
			{@const isPseudoJ = (projectData.shfParams.calibrationSource ?? 'scal') === 'pseudo_j'}
			{@const activeModel = isPseudoJ
				? 'leverett_j'
				: ((projectData.shfResult?.model === 'choo'
					? projectData.shfParams.model
					: projectData.shfResult?.model) ?? projectData.shfParams.model)}
			{@const meta = MODEL_META[activeModel]}
			{@const isSwMode = (projectData.shfParams.jSatMode ?? (isPseudoJ ? 'sw' : 'swn')) === 'sw'}
			{@const activeFormula = isPseudoJ
				? isSwMode
					? 'J_pseudo = a · Sw^(-b)'
					: 'J_pseudo = a · Swn^(-b)'
				: activeModel === 'leverett_j'
					? isSwMode
						? 'J = a · ((Sw − Swr)/(1 − Swr))^(-b)'
						: 'J = a · Swn^(-b)'
					: meta.formula}
			{@const activeFits =
				projectData.shfResult?.fits && Object.keys(projectData.shfResult.fits).length > 0
					? projectData.shfResult.fits
					: (projectData.shfSavedFits?.fits ?? {})}
			{@const isGlobalFit =
				(projectData.shfResult?.fit_scope ??
					projectData.shfParams.fitScope ??
					'per_rt') === 'global'}
			{@const fitEntries = Object.entries(activeFits)}
			{@const displayedFitEntries = isGlobalFit ? fitEntries.slice(0, 1) : fitEntries}
			<ParameterSection
				title={isPseudoJ
					? 'Resultant Pseudo-J Fit Parameters'
					: 'Resultant SCAL Fit Parameters'}
				badge={activeFormula}
			>
				<div
					class="mb-1.5 flex items-center justify-between text-[10px] text-[var(--text-secondary)]"
				>
					<span>
						{#if isPseudoJ}
							Log pts ({projectData.shfResult?.pseudo_j_data?.poro_col ??
								(projectData.shfParams.pseudoJPair === 'phit_swt'
									? 'PHIT'
									: 'PHIE')}–{projectData.shfResult?.pseudo_j_data?.sw_col ??
								(projectData.shfParams.pseudoJPair === 'phit_swt'
									? 'SWT'
									: 'SWE')}):
							<strong class="mono-num text-[var(--text-primary)]">
								{(
									projectData.shfResult?.pseudo_j_data?.total_valid_points ?? 0
								).toLocaleString()}
							</strong>
						{:else}
							SCAL points:
							<strong class="mono-num text-[var(--text-primary)]">
								{projectData.shfResult?.scal_data?.pc?.length ?? 0}
							</strong>
						{/if}
					</span>
					<div class="flex items-center gap-1">
						{#if isPseudoJ}
							<button
								type="button"
								disabled={projectData.isComputingMultiWell}
								onclick={() => executeShf(true, true)}
								title="Re-fit Pseudo-J parameters automatically from logs"
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-primary)] hover:bg-blue-50 hover:text-[var(--accent-primary)] disabled:opacity-50"
							>
								Refit
							</button>
						{/if}
						<div class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
							{#each [['global', 'Global Fit'], ['per_rt', 'Per-RT']] as [sKey, sLbl]}
								<button
									type="button"
									onclick={() => projectData.setShfFitScope(sKey as 'global' | 'per_rt')}
									class="px-1.5 py-0.5 text-[9.5px] font-medium first:border-r first:border-[var(--border-hairline)] {(projectData.shfParams.fitScope ?? 'per_rt') === sKey
										? 'bg-[var(--accent-primary)] font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{sLbl}
								</button>
							{/each}
						</div>
					</div>
				</div>

				{#if displayedFitEntries.length > 0}
					<div class="overflow-x-auto border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-[11px]">
							<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
								<tr class="h-6 border-b border-[var(--border-hairline)]">
									<th class="px-1.5 font-semibold"
										>{isGlobalFit ? 'Scope' : 'RT'}</th
									>
									<th class="px-1.5 text-right font-semibold">a</th>
									<th class="px-1.5 text-right font-semibold">b</th>
									{#if !isPseudoJ && activeModel === 'leverett_j' && isSwMode}
										<th
											class="px-1.5 text-right font-semibold"
											title="Fitted residual water saturation Swr in J = a · ((Sw − Swr)/(1 − Swr))^(-b)"
											>Swr</th
										>
									{/if}
									{#if activeModel === 'skelt_harrison'}
										<th class="px-1.5 text-right font-semibold">c</th>
										<th class="px-1.5 text-right font-semibold">d</th>
									{/if}
									<th class="px-1.5 text-right font-semibold"
										>{isPseudoJ ? 'Sw RMSE' : 'RMSE'}</th
									>
									{#if activeModel !== 'skelt_harrison'}
										<th
											class="px-1.5 text-right font-semibold"
											title="Fit R² = max(0, 1 − SS_res/SS_tot) (floored at 0 when monotonic-constrained or manually edited; check RMSE for misfit)."
										>
											R²
										</th>
									{/if}
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each displayedFitEntries as [rf, fit]}
									{@const rtColor = isGlobalFit
										? '#0F172A'
										: (ROCK_COLORS[(Number(rf) - 1) % ROCK_COLORS.length] ??
											'#2563eb')}
									<tr class="h-6">
										<td class="px-1.5 font-semibold whitespace-nowrap">
											<span
												class="mr-1 inline-block h-2 w-2 rounded-full"
												style="background:{rtColor}"
											></span
											>{isGlobalFit
												? `Global (RT 1..${fitEntries.length})`
												: `RT ${rf}`}
										</td>
										<td
											class="mono-num px-1 text-right text-[10px] font-medium text-[var(--text-primary)]"
										>
											{#if isPseudoJ}
												<input
													type="number"
													step={projectData.shfParams.pseudoJForm ===
													'height'
														? '1.0'
														: '0.01'}
													value={roundInputNum(fit.a, 4)}
													onchange={(e) =>
														updatePseudoJFitParam(
															rf,
															'a',
															e.currentTarget.value
														)}
													class="mono-num h-5 w-16 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
												/>
											{:else}
												{fmtNum(fit.a, 4)}
											{/if}
										</td>
										<td
											class="mono-num px-1 text-right text-[10px] font-medium text-[var(--text-primary)]"
										>
											{#if isPseudoJ}
												<input
													type="number"
													step="0.05"
													value={roundInputNum(fit.b, 3)}
													onchange={(e) =>
														updatePseudoJFitParam(
															rf,
															'b',
															e.currentTarget.value
														)}
													class="mono-num h-5 w-14 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
												/>
											{:else}
												{fmtNum(fit.b, 3)}
											{/if}
										</td>
										{#if !isPseudoJ && activeModel === 'leverett_j' && isSwMode}
											<td
												class="mono-num px-1.5 text-right text-[10px] font-medium text-[var(--text-primary)]"
												title={fit.swr_fixed
													? `Swr fixed at prior (${fmtNum(fit.swr ?? 0, 3)})`
													: Number.isFinite(fit.swr_lo) && Number.isFinite(fit.swr_hi)
														? `95% range: ${fmtNum(fit.swr_lo, 3)}–${fmtNum(fit.swr_hi, 3)}`
														: 'Residual water saturation Swr'}
											>
												{fmtNum(fit.swr ?? 0, 3)}
											</td>
										{/if}
										{#if activeModel === 'skelt_harrison'}
											<td
												class="mono-num px-1.5 text-right text-[10px] font-medium text-[var(--text-primary)]"
											>
												{fmtNum(fit.c ?? 1.5, 2)}
											</td>
											<td
												class="mono-num px-1.5 text-right text-[10px] font-medium text-[var(--text-primary)]"
											>
												{fmtNum(fit.d ?? 1.5, 2)}
											</td>
										{/if}
										<td class="mono-num px-1.5 text-right text-[10px]"
											>{fmtNum(fit.rmse, 3)}</td
										>
										{#if activeModel !== 'skelt_harrison'}
											<td
												class="mono-num px-1.5 text-right text-[10px] font-medium {metricCardToneClass(gradeR2Parity(fit.r2))}"
												title="Fit R² = max(0, 1 − SS_res/SS_tot) floored at 0; check RMSE for misfit."
												>{fmtNum(fit.r2, 3)}</td
											>
										{/if}
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{:else}
					<div
						class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2 text-[10px] text-[var(--text-secondary)]"
					>
						{#if isPseudoJ}
							No Pseudo-J curve fits computed yet. Click <strong>Compute SHF</strong> to
							invert open-hole logs (<span class="mono-num font-semibold"
								>{projectData.shfParams.pseudoJPair === 'phit_swt'
									? 'PHIT–SWT'
									: 'PHIE–SWE'}</span
							>
							+ <span class="mono-num font-semibold">PERM_TRANS</span>) above FWL and
							fit power-law curves per rock type.
						{:else}
							No SCAL curve fits cached yet. Click <strong>Compute SHF</strong> to auto-fit
							curves directly from project SCAL plugs and compute Saturation Height across all
							wells.
						{/if}
					</div>
				{/if}
			</ParameterSection>
		{/if}

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={shfProvenanceEnvelope}
				title="Saturation Height (SHF) Equation & Provenance"
				scopeLevel="project"
				draftParams={shfDraftParams}
				runHistory={projectData.getModuleRunHistory('shf')}
				onRerun={() => void executeShf(false)}
			/>
		</div>

		{#if projectData.error}
			<div
				class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]"
			>
				{projectData.error}
			</div>
		{/if}
	</div>

	<div
		class="flex items-center justify-between gap-1.5 border-t border-[var(--border-hairline)] bg-[var(--bg-app)] p-2"
	>
		<button
			type="button"
			disabled={projectData.isComputingMultiWell ||
				projectData.isSavingMultiWell ||
				projectData.wellsWithTvd.length === 0}
			onclick={() => executeShf(false, true)}
			title={projectData.wellsWithTvd.length === 0
				? 'Disabled: No selected wells have TVD or directional survey (TVD is never assumed equal to MD)'
				: `Compute SHF across ${projectData.wellsWithTvd.length} well(s) with valid TVD`}
			class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
		>
			{projectData.isComputingMultiWell
				? 'Computing...'
				: projectData.wellsWithTvd.length === 0
					? 'Compute SHF (No TVD)'
					: 'Compute SHF (⌘+Enter)'}
		</button>
		<button
			type="button"
			disabled={projectData.isComputingMultiWell ||
				projectData.isSavingMultiWell ||
				!projectData.hasPendingMultiWell('shf')}
			onclick={saveShf}
			title={projectData.hasPendingMultiWell('shf')
				? 'Save computed SHF curves (and any pending upstream Rock Type & Swirr curves) across all project wells'
				: 'Compute or adjust SHF parameters first to enable saving'}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
		>
			{projectData.isSavingMultiWell ? 'Saving...' : 'Save All Wells'}
		</button>
	</div>

	<!-- Dry-Run Contact Commit Preview Modal -->
	{#if showContactModal}
		<div
			class="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
			role="dialog"
			aria-modal="true"
			aria-label="Preview and Commit Fluid Contacts"
		>
			<div
				class="flex max-h-[82vh] w-full max-w-2xl flex-col overflow-hidden rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-xl"
			>
				<!-- Modal Header -->
				<div
					class="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2"
				>
					<div>
						<div class="text-xs font-bold text-[var(--text-primary)]">
							Preview &amp; Commit Fluid Contacts
						</div>
						<div class="text-[10px] text-[var(--text-muted)]">
							Dry-run extraction across {projectData.wellsWithTvd.length} well(s) ·
							Depths shown in {dUnit} TVDSS
						</div>
					</div>
					<button
						type="button"
						onclick={() => (showContactModal = false)}
						class="h-6 w-6 rounded-xs text-sm text-[var(--text-muted)] hover:bg-slate-200 hover:text-[var(--text-primary)]"
						aria-label="Close modal"
					>
						×
					</button>
				</div>

				<!-- Extraction Cutoffs & Replace Policy -->
				<div
					class="space-y-2 border-b border-[var(--border-hairline)] bg-[var(--bg-app)] px-3 py-2 text-[10px]"
				>
					<div class="grid grid-cols-5 items-end gap-2">
						<label class="flex flex-col gap-0.5">
							<span class="text-[var(--text-muted)]">Sw Pay &lt;</span>
							<input
								type="number"
								step="0.05"
								min="0.1"
								max="0.95"
								bind:value={contactCutoffs.swPay}
								class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-right text-[10.5px]"
							/>
						</label>
						<label class="flex flex-col gap-0.5">
							<span class="text-[var(--text-muted)]">Sw Water ≥</span>
							<input
								type="number"
								step="0.05"
								min="0.5"
								max="1.0"
								bind:value={contactCutoffs.swWater}
								class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-right text-[10.5px]"
							/>
						</label>
						<label class="flex flex-col gap-0.5">
							<span class="text-[var(--text-muted)]">PHIT ≥</span>
							<input
								type="number"
								step="0.01"
								min="0.01"
								max="0.3"
								bind:value={contactCutoffs.phitMin}
								class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-right text-[10.5px]"
							/>
						</label>
						<label class="flex flex-col gap-0.5">
							<span class="text-[var(--text-muted)]">VSH ≤</span>
							<input
								type="number"
								step="0.05"
								min="0.1"
								max="1.0"
								bind:value={contactCutoffs.vshMax}
								class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-right text-[10.5px]"
							/>
						</label>
						<button
							type="button"
							disabled={isPreviewingContacts}
							onclick={() => openContactPreviewModal(true)}
							class="h-6 rounded-xs border border-[var(--accent-primary)] bg-blue-50 px-2 text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-blue-100 disabled:opacity-50"
						>
							{isPreviewingContacts ? 'Updating…' : '↻ Re-preview'}
						</button>
					</div>

					<div class="flex flex-wrap items-center justify-between gap-2 pt-0.5">
						<label class="flex cursor-pointer items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={contactCutoffs.preserveNonShf}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span class="font-semibold text-emerald-800">
								Preserve FPT / MDT / Manual contacts (replace SHF/Log contacts only)
							</span>
						</label>
						<label class="flex cursor-pointer items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={contactCutoffs.requirePay}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span class="text-[var(--text-secondary)]">Require confirmed pay</span>
						</label>
					</div>

					{#if contactPreviewSystems.length > 1}
						<div class="flex flex-wrap items-center gap-1 border-t border-[var(--border-hairline)] pt-1.5">
							<span class="mr-1 font-semibold text-[var(--text-secondary)]">
								Systems to commit:
							</span>
							{#each contactPreviewSystems as sysName (sysName)}
								{@const isChecked = selectedCommitSystems.some(
									(s) => s.toUpperCase() === sysName.toUpperCase()
								)}
								<button
									type="button"
									onclick={() => toggleCommitSystem(sysName)}
									class="rounded-xs border px-1.5 py-0.5 text-[9.5px] font-medium transition-colors {isChecked
										? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
										: 'border-[var(--border-hairline)] bg-white text-[var(--text-muted)] hover:bg-slate-50'}"
								>
									{isChecked ? '✓ ' : ''}{sysName}
								</button>
							{/each}
						</div>
					{/if}
				</div>

				<!-- Preview Table Body -->
				<div class="flex-1 overflow-y-auto p-3">
					{#if contactPreviewError}
						<div
							class="rounded-xs border border-red-200 bg-red-50 p-2 text-[11px] text-red-800"
						>
							{contactPreviewError}
						</div>
					{:else if isPreviewingContacts}
						<div class="py-8 text-center text-xs text-[var(--text-muted)]">
							Extracting fluid limits and contacts across selected wells…
						</div>
					{:else if filteredContactPreviewRows.length === 0}
						<div
							class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-app)] py-6 text-center text-xs text-[var(--text-muted)]"
						>
							No contacts matched the current cutoffs and system selection. Adjust
							cutoffs above and click <strong>↻ Re-preview</strong>.
						</div>
					{:else}
						<div class="overflow-x-auto border border-[var(--border-hairline)]">
							<table class="w-full border-collapse text-left text-[10.5px]">
								<thead
									class="sticky top-0 bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
								>
									<tr class="h-6 border-b border-[var(--border-hairline)]">
										<th class="px-2 font-semibold">Well</th>
										<th class="px-2 font-semibold">System / Zone</th>
										<th class="px-2 font-semibold">Type</th>
										<th class="px-2 text-right font-semibold">
											Depth ({dUnit} TVDSS)
										</th>
										<th class="px-2 font-semibold">Source</th>
									</tr>
								</thead>
								<tbody class="divide-y divide-[var(--border-hairline)]">
									{#each filteredContactPreviewRows as row, idx (`${row.well_name}_${row.zone}_${row.contact_type}_${idx}`)}
										<tr class="h-6 hover:bg-slate-50">
											<td class="px-2 font-semibold text-[var(--text-primary)]">
												{row.well_name}
											</td>
											<td class="px-2 text-[var(--text-secondary)]">
												{row.zone || '—'}
											</td>
											<td class="px-2">
												<span
													class="mono-num inline-block rounded-xs border px-1 py-0.2 text-[9px] font-bold {contactBadgeClass(
														row.contact_type
													)}"
												>
													{row.contact_type}
												</span>
											</td>
											<td class="mono-num px-2 text-right font-semibold">
												{fmtDispDepth(row.depth, 1)}
											</td>
											<td
												class="max-w-[220px] truncate px-2 text-[10px] text-[var(--text-muted)]"
												title={row.remarks || row.source}
											>
												{row.source}
											</td>
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					{/if}
				</div>

				<!-- Modal Footer -->
				<div
					class="flex items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-3 py-2"
				>
					<span class="text-[10.5px] text-[var(--text-secondary)]">
						<strong>{filteredContactPreviewRows.length}</strong> contact(s) ready to commit
						{#if !contactCutoffs.preserveNonShf}
							<span class="ml-1 font-semibold text-amber-700">
								· ⚠ Replaces all contacts in scope
							</span>
						{/if}
					</span>
					<div class="flex items-center gap-2">
						<button
							type="button"
							onclick={() => (showContactModal = false)}
							class="h-7 rounded-xs border border-[var(--border-hairline)] bg-white px-3 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-50"
						>
							Cancel
						</button>
						<button
							type="button"
							disabled={isSavingContacts ||
								isPreviewingContacts ||
								filteredContactPreviewRows.length === 0}
							onclick={commitPreviewedContacts}
							class="h-7 rounded-xs bg-emerald-600 px-3 text-xs font-semibold text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
						>
							{isSavingContacts
								? 'Committing...'
								: `Commit ${filteredContactPreviewRows.length} Contact(s)`}
						</button>
					</div>
				</div>
			</div>
		</div>
	{/if}
</div>
