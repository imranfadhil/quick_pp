<script lang="ts">
	import { browser } from '$app/environment';
	import { untrack } from 'svelte';
	import { appStatus } from '$lib/state/status.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtDepth } from '$lib/utils/formatters';
	import { satBasisCurves } from '$lib/utils/satBasis';
	import { topMatchesBlockSystemFilter } from '$lib/utils/zoneFilter';
	import {
		applyHighResSliceToWell,
		buildCorrelationGeometry,
		computeFaultBlockSpans,
		computeInterWellGaps,
		computeWellDeviationBadge,
		getWellPrimaryBlock,
		isDepthInIntervals,
		planHighResViewportSlice,
		PRESET_META,
		qaqcDeltaToleranceForCurve,
		resolveWellDatumOffset,
		resolveWellZoneIntervals,
		rhobScaleBounds,
		WELL_SECTION_QAQC_LENSES,
		wellHasUsableTvd,
		type WellDatumResolution,
		type WellDeviationBadge,
		type WellSectionExportScale,
		type WellSectionPreset,
		type WellSectionQaqcLens,
		type WellSectionWellData,
		type WellZoneInterval
	} from '$lib/utils/multiWellSection';
	import LogTrackCanvas from '../LogTrackCanvas.svelte';
	import WellPickerPopover from './WellPickerPopover.svelte';
	import WellSectionHeader, { type WellColumnLayout } from './WellSectionHeader.svelte';
	import WellSectionRenderer, { type WellSectionExportOptions } from './WellSectionRenderer.svelte';

	const AXIS_WIDTH = 56;
	const WELL_GUTTER_PX = 32; // Space between adjacent wells for crisp inter-well correlation lines, distances & fault dividers
	const PRESET_ORDER: WellSectionPreset[] = ['geological', 'qaqc', 'reservoir', 'fluid', 'composite'];
	const QAQC_CURVE_OPTIONS = ['GR', 'RHOB', 'NPHI', 'RT', 'DTC', 'PEF'];

	let scrollContainerEl = $state<HTMLDivElement | null>(null);
	let rendererRef = $state<{
		exportSectionPng: (arg?: string | WellSectionExportOptions) => void;
		exportSectionSvg: (arg?: string | WellSectionExportOptions) => void;
	} | null>(null);
	let containerWidth = $state<number>(920);
	let showWellPicker = $state<boolean>(false);
	let showExportMenu = $state<boolean>(false);
	let exportScale = $state<WellSectionExportScale>('detailed');
	let exportIncludeTitleAndLegend = $state<boolean>(true);
	let exportIncludeIndexMap = $state<boolean>(true);

	// Interactive depth zoom & inspection state
	let yRange = $state<[number, number] | null>(null);
	let showInspectionLine = $state<boolean>(false);
	let isInspectionLocked = $state<boolean>(false);
	let lockedDepth = $state<number | null>(null);
	let cursorDepth = $state<number | null>(null);
	let hoveredWellName = $state<string | null>(null);

	let activePreset = $derived<WellSectionPreset>(workbench.effectiveSectionPreset);
	let basisInfo = $derived(satBasisCurves(projectData.poroSatBasis));
	let rhobSpec = $derived(rhobScaleBounds(workbench.sectionRhobScale));

	// Sync QAQC curve with MultiWellQaqc result if user ran QAQC on a specific curve
	$effect(() => {
		const qaqcAct = projectData.multiWellQaqcResult?.active_curve;
		if (qaqcAct && activePreset === 'qaqc') {
			untrack(() => {
				if (workbench.sectionQaqcCurve !== qaqcAct) {
					workbench.sectionQaqcCurve = qaqcAct;
				}
			});
		}
	});

	// Measure scroll viewport width
	$effect(() => {
		if (!browser || !scrollContainerEl) return;
		const ro = new ResizeObserver((entries) => {
			for (const entry of entries) {
				const w = Math.floor(entry.contentRect.width);
				if (w > 120) containerWidth = w;
			}
		});
		ro.observe(scrollContainerEl);
		return () => ro.disconnect();
	});

	// Determine effective well list to fetch/display: intersection of sectionDisplayWells with global filter (if active)
	let effectiveTargetWellNames = $derived.by(() => {
		const allWells = projectData.wells;
		if (allWells.length === 0) return [];
		const base =
			projectData.sectionDisplayWells.length > 0
				? projectData.sectionDisplayWells
				: allWells.slice(0, 5).map((w) => w.name);

		const hasGlobalWellFilter =
			projectData.selectedWellNames.length > 0 &&
			projectData.selectedWellNames.length < allWells.length;
		if (!hasGlobalWellFilter) return base;

		const globalSet = new Set(projectData.selectedWellNames);
		const intersected = base.filter((wn) => globalSet.has(wn));
		// If global well filter has zero overlap with sectionDisplayWells, show up to 5 globally selected wells
		return intersected.length > 0 ? intersected : projectData.selectedWellNames.slice(0, 5);
	});

	// Trigger smart cached section load whenever project, displayed wells, preset, basis, QAQC curve/lens, or conditioning revision changes
	let lastFetchSignature = '';
	$effect(() => {
		const pid = workbench.projectId;
		const wellsToLoad = effectiveTargetWellNames;
		const preset = activePreset;
		const basis = projectData.poroSatBasis;
		const qCurve = workbench.sectionQaqcCurve;
		const qLens = workbench.sectionQaqcLens;
		const condRev = workbench.conditioningRevision;
		const stackSig =
			preset === 'qaqc' && qLens === 'net_stack'
				? `${workbench.lithoParams.useImputedLogs ? '1' : '0'}${workbench.envCorrParams.useEnvCorrected ? '1' : '0'}${workbench.lithoParams.badholeRhobUseQaqc ? '1' : '0'}${workbench.lithoParams.useNormalizedLogs ? '1' : '0'}`
				: '';
		if (!pid || wellsToLoad.length === 0 || workbench.expandedSectionWell) return;
		const sig = `${pid}|${preset}|${basis}|${preset === 'qaqc' ? `${qCurve}@${qLens}:${stackSig}` : ''}|r${condRev}|${wellsToLoad.join(',')}`;
		if (sig === lastFetchSignature && projectData.stickPlotResult?.preset === preset) return;
		lastFetchSignature = sig;
		untrack(() => {
			void projectData.loadWellSection({
				preset,
				wellNames: wellsToLoad,
				qaqcCurve: qCurve,
				qaqcLens: qLens,
				includeMdOnly: true
			});
		});
	});

	// Auto-fallback to MD mode if none of the loaded wells have TVDSS/surveys (never silently equate MD == TVDSS)
	let loadedWells = $derived<WellSectionWellData[]>(projectData.stickPlotResult?.wells ?? []);
	let anyWellHasTvd = $derived(loadedWells.some((w) => wellHasUsableTvd(w)));
	let noTvdWellNames = $derived(
		loadedWells.filter((w) => !wellHasUsableTvd(w)).map((w) => w.well_name)
	);

	$effect(() => {
		if (loadedWells.length > 0 && !anyWellHasTvd && workbench.sectionDatumMode === 'structural') {
			workbench.sectionDatumMode = 'md';
		}
	});

	let useTvd = $derived(
		workbench.sectionDatumMode !== 'md' && (anyWellHasTvd || workbench.sectionDatumMode !== 'flattened-top')
	);

	// Available formation tops across loaded wells for stratigraphic datum flattening
	let availableTops = $derived.by(() => {
		const set = new Set<string>();
		for (const w of loadedWells) {
			for (const t of w.tops ?? []) {
				if (t.name) set.add(t.name);
			}
		}
		return Array.from(set).sort();
	});

	let effectiveFlattenTop = $derived.by(() => {
		if (workbench.stickPlotFlattenTop && availableTops.includes(workbench.stickPlotFlattenTop)) {
			return workbench.stickPlotFlattenTop;
		}
		if (workbench.selectedZones.length > 0) {
			const hit = workbench.selectedZones.find((z) => availableTops.includes(z));
			if (hit) return hit;
		}
		return availableTops[0] ?? '';
	});

	let hasSpatialCoords = $derived(
		loadedWells.filter(
			(w) =>
				typeof w.surface_x === 'number' &&
				Number.isFinite(w.surface_x) &&
				typeof w.surface_y === 'number' &&
				Number.isFinite(w.surface_y)
		).length >= 2
	);

	// Live lookup map for SHF computed in MultiWellShf
	let liveShfLookup = $derived.by(() => {
		const sr = projectData.shfResult;
		const rawMap = new Map<string, Array<{ d: number; s: number }>>();
		const map = new Map<string, { depths: number[]; values: number[] }>();
		if (!sr?.well_names || !sr.depths || !sr.shf) return map;
		for (let i = 0; i < sr.well_names.length; i++) {
			const wn = sr.well_names[i];
			const d = sr.depths[i];
			const s = sr.shf[i];
			if (!wn || typeof d !== 'number' || s === null || s === undefined || !Number.isFinite(s)) {
				continue;
			}
			let arr = rawMap.get(wn);
			if (!arr) {
				arr = [];
				rawMap.set(wn, arr);
			}
			arr.push({ d, s });
		}
		for (const [wn, arr] of rawMap.entries()) {
			arr.sort((a, b) => a.d - b.d);
			map.set(wn, { depths: arr.map((x) => x.d), values: arr.map((x) => x.s) });
		}
		return map;
	});

	// Per-well explicit multi-zone intervals (true interval math, no non-contiguous bounding-box leaks)
	let zoneIntervalsByWell = $derived.by(() => {
		const map = new Map<string, WellZoneInterval[]>();
		for (const w of loadedWells) {
			map.set(
				w.well_name,
				resolveWellZoneIntervals(
					w,
					workbench.selectedZones,
					useTvd,
					workbench.selectedBlocks,
					workbench.selectedPressureSystems
				)
			);
		}
		return map;
	});

	// Per-well KPIs computed strictly over active zones
	let wellKpis = $derived.by(() => {
		const map = new Map<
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
		>();
		const hasZoneFilter =
			workbench.selectedZones.length > 0 ||
			workbench.selectedBlocks.length > 0 ||
			workbench.selectedPressureSystems.length > 0;

		for (const w of loadedWells) {
			const intervals = zoneIntervalsByWell.get(w.well_name) ?? [];
			const matchedZoneNames = new Set(intervals.map((iv) => iv.zone.toUpperCase()));
			const axisArr = useTvd ? w.tvd : w.depths;
			const phiArr = w.phi ?? w.phit ?? [];
			const bvoArr = w.bvo ?? [];
			const kArr = w.perm_trans ?? w.perm ?? [];
			const bhArr = w.badhole ?? [];

			if (!hasZoneFilter) {
				map.set(w.well_name, {
					topDepth: useTvd ? w.top_reservoir_tvd : (w.top_reservoir_md ?? w.min_md ?? null),
					hcpv: w.cum_hcpv ?? 0,
					avgPhi: w.avg_phi ?? null,
					kh: w.cum_kh ?? null,
					badholePct: w.badhole_pct ?? null,
					zoneCount: w.tops?.length ?? 0,
					matchedZoneCount: w.tops?.length ?? 0
				});
				continue;
			}

			let minTop = intervals.length > 0 ? intervals[0].top : Infinity;
			let hcpv = 0;
			let kh = 0;
			let phiSum = 0;
			let phiN = 0;
			let bhSum = 0;
			let bhN = 0;
			let prevD: number | null = null;

			for (let i = 0; i < axisArr.length; i++) {
				const d = axisArr[i];
				if (d === null || d === undefined || !Number.isFinite(d)) continue;
				if (!isDepthInIntervals(d, intervals)) {
					prevD = null;
					continue;
				}
				if (d < minTop) minTop = d;
				const dd = prevD !== null ? Math.max(0, Math.min(3.5, Math.abs(d - prevD))) : 0.15;
				const bv = bvoArr[i];
				if (bv !== null && bv !== undefined && Number.isFinite(bv) && bv > 0) {
					hcpv += bv * dd;
				}
				const pv = phiArr[i];
				if (pv !== null && pv !== undefined && Number.isFinite(pv)) {
					phiSum += pv;
					phiN++;
				}
				const kv = kArr[i];
				if (kv !== null && kv !== undefined && Number.isFinite(kv) && kv > 0) {
					kh += kv * dd;
				}
				if (bhArr.length > i) {
					bhSum += bhArr[i] === 1 ? 1 : 0;
					bhN++;
				}
				prevD = d;
			}

			map.set(w.well_name, {
				topDepth: Number.isFinite(minTop) ? minTop : null,
				hcpv,
				avgPhi: phiN > 0 ? phiSum / phiN : null,
				kh: kh > 0 ? kh : null,
				badholePct: bhN > 0 ? (bhSum / bhN) * 100 : (w.badhole_pct ?? null),
				zoneCount: w.tops?.length ?? 0,
				matchedZoneCount: matchedZoneNames.size
			});
		}
		return map;
	});

	// Filter & sort loaded wells for display
	let orderedWells = $derived.by(() => {
		const targetSet = new Set(effectiveTargetWellNames);
		const hasBlockSys =
			workbench.selectedBlocks.length > 0 || workbench.selectedPressureSystems.length > 0;
		const filtered = loadedWells.filter((w) => {
			if (!targetSet.has(w.well_name)) return false;
			if (hasBlockSys) {
				const ok = (w.tops ?? []).some((t) =>
					topMatchesBlockSystemFilter(t, workbench.selectedBlocks, workbench.selectedPressureSystems)
				);
				if (!ok) return false;
			}
			return true;
		});

		const mode = workbench.sectionSortMode;
		if (mode === 'fault-block') {
			return [...filtered].sort((a, b) => {
				const ba = getWellPrimaryBlock(a) ?? '\uffff';
				const bb = getWellPrimaryBlock(b) ?? '\uffff';
				if (ba !== bb) return ba.localeCompare(bb, undefined, { numeric: true, sensitivity: 'base' });
				const ta = wellKpis.get(a.well_name)?.topDepth ?? a.top_reservoir_tvd ?? 1e9;
				const tb = wellKpis.get(b.well_name)?.topDepth ?? b.top_reservoir_tvd ?? 1e9;
				return ta - tb;
			});
		}
		if (mode === 'crest-tvd') {
			return [...filtered].sort((a, b) => {
				const ta = wellKpis.get(a.well_name)?.topDepth ?? a.top_reservoir_tvd ?? a.min_md ?? 1e9;
				const tb = wellKpis.get(b.well_name)?.topDepth ?? b.top_reservoir_tvd ?? b.min_md ?? 1e9;
				return ta - tb;
			});
		}
		if (mode === 'chronological') {
			return [...filtered].sort((a, b) => {
				const da = a.well_date_iso ?? '9999-12-31';
				const db = b.well_date_iso ?? '9999-12-31';
				if (da !== db) return da.localeCompare(db);
				return a.well_name.localeCompare(b.well_name, undefined, { numeric: true });
			});
		}
		if (mode === 'spatial-we') {
			return [...filtered].sort((a, b) => (a.surface_x ?? 1e12) - (b.surface_x ?? 1e12));
		}
		if (mode === 'spatial-ns') {
			return [...filtered].sort((a, b) => (b.surface_y ?? -1e12) - (a.surface_y ?? -1e12));
		}
		if (mode === 'custom' && workbench.stickPlotCustomOrder.length > 0) {
			const idxMap = new Map(workbench.stickPlotCustomOrder.map((n, i) => [n, i]));
			return [...filtered].sort(
				(a, b) => (idxMap.get(a.well_name) ?? 999) - (idxMap.get(b.well_name) ?? 999)
			);
		}
		return filtered;
	});

	// Effective FWL & GOC lookup per well (supports global, per-zone, and hydraulic zoneGroups)
	let wellEffectiveFwlMap = $derived.by(() => {
		const map = new Map<string, number | null>();
		const sp = projectData.shfParams;
		const fallback = Number.isFinite(sp.fwl) && sp.fwl > 0 ? Number(sp.fwl) : null;
		const fwlByZone = sp.fwlByZone ?? projectData.shfResult?.fwl_by_zone ?? {};
		const activeSys = (sp.activeSystem || 'ALL').trim();

		for (const w of orderedWells) {
			// Check well's own FWL/OWC contact first if SHF has not overridden
			const wellContactFwl = (w.contacts ?? []).find(
				(c) => ['FWL', 'OWC', 'GWC'].includes(c.type.toUpperCase()) && c.tvd !== null && Number.isFinite(c.tvd)
			)?.tvd;

			let resolved: number | null = null;
			if (projectData.shfOptParams.solvePerZone && Object.keys(fwlByZone).length > 0) {
				if (activeSys && activeSys !== 'ALL' && Number.isFinite(Number(fwlByZone[activeSys]))) {
					resolved = Number(fwlByZone[activeSys]);
				} else {
					const wZones = workbench.selectedZones.length > 0
						? workbench.selectedZones
						: (w.tops ?? []).map((t) => t.name);
					for (const z of wZones) {
						const grp = projectData.shfGroupForZone(z);
						if (grp && Number.isFinite(Number(fwlByZone[grp.name]))) {
							resolved = Number(fwlByZone[grp.name]);
							break;
						}
						if (Number.isFinite(Number(fwlByZone[z]))) {
							resolved = Number(fwlByZone[z]);
							break;
						}
					}
				}
			}
			map.set(w.well_name, resolved ?? wellContactFwl ?? fallback);
		}
		return map;
	});

	let wellEffectiveGocMap = $derived.by(() => {
		const map = new Map<string, number | null>();
		const sp = projectData.shfParams;
		const globalGoc =
			sp.fluidSystem === 'gas_oil_water' && typeof sp.goc === 'number' && Number.isFinite(sp.goc)
				? sp.goc
				: null;
		for (const w of orderedWells) {
			const cGoc = (w.contacts ?? []).find(
				(c) => c.type.toUpperCase() === 'GOC' && c.tvd !== null && Number.isFinite(c.tvd)
			)?.tvd;
			map.set(w.well_name, cGoc ?? globalGoc);
		}
		return map;
	});

	// Per-well datum offset resolution (honest missing-datum handling)
	let datumOffsets = $derived.by(() => {
		const map = new Map<string, WellDatumResolution>();
		for (const w of orderedWells) {
			map.set(
				w.well_name,
				resolveWellDatumOffset(
					w,
					workbench.sectionDatumMode,
					effectiveFlattenTop,
					wellEffectiveFwlMap.get(w.well_name) ?? null,
					useTvd
				)
			);
		}
		return map;
	});

	// Default vertical depth domain (auto-fits active zones or full interval)
	let defaultYDomain = $derived.by((): [number, number] => {
		let lo = Infinity;
		let hi = -Infinity;
		const hasZoneFilter =
			workbench.selectedZones.length > 0 ||
			workbench.selectedBlocks.length > 0 ||
			workbench.selectedPressureSystems.length > 0;

		for (const w of orderedWells) {
			const dRes = datumOffsets.get(w.well_name);
			if (!dRes || dRes.missingDatum || dRes.offset === null) continue;
			const off = dRes.offset;

			if (hasZoneFilter) {
				const ivs = zoneIntervalsByWell.get(w.well_name) ?? [];
				for (const iv of ivs) {
					if (iv.top - off < lo) lo = iv.top - off;
					if (iv.base - off > hi) hi = iv.base - off;
				}
			} else {
				const wMin = useTvd ? w.min_tvd : (w.min_md ?? null);
				const wMax = useTvd ? w.max_tvd : (w.max_md ?? null);
				if (wMin !== null && Number.isFinite(wMin)) lo = Math.min(lo, wMin - off);
				if (wMax !== null && Number.isFinite(wMax)) hi = Math.max(hi, wMax - off);
			}
		}

		if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) {
			return workbench.sectionDatumMode === 'flattened-top' || workbench.sectionDatumMode === 'flattened-fwl'
				? [-60, 180]
				: [1800, 2600];
		}
		const pad = Math.max(8, (hi - lo) * 0.05);
		return [lo - pad, hi + pad];
	});

	// Reset manual zoom when datum mode, flatten top, or zone selection changes
	let lastAutoRangeKey = '';
	$effect(() => {
		const key = `${workbench.projectId}|${workbench.sectionDatumMode}|${effectiveFlattenTop}|${workbench.selectedZones.join(',')}|${workbench.selectedBlocks.join(',')}`;
		if (key !== lastAutoRangeKey) {
			lastAutoRangeKey = key;
			yRange = null;
		}
	});

	let activeYDomain = $derived<[number, number]>(yRange ?? defaultYDomain);

	// Listen for click-to-zoom events from the Conditioning Audit Flagged Intervals table
	$effect(() => {
		if (!browser) return;
		const handler = (ev: Event) => {
			const detail = (
				ev as CustomEvent<{
					wellName?: string;
					topMd?: number | null;
					baseMd?: number | null;
					topTvd?: number | null;
					baseTvd?: number | null;
				}>
			).detail;
			if (!detail?.wellName) return;
			const dRes = datumOffsets.get(detail.wellName);
			const offset = dRes && !dRes.missingDatum && dRes.offset !== null ? dRes.offset : 0;
			const rawTop = useTvd && detail.topTvd !== null && detail.topTvd !== undefined
				? detail.topTvd
				: detail.topMd;
			const rawBase = useTvd && detail.baseTvd !== null && detail.baseTvd !== undefined
				? detail.baseTvd
				: detail.baseMd;
			if (
				typeof rawTop !== 'number' ||
				typeof rawBase !== 'number' ||
				!Number.isFinite(rawTop) ||
				!Number.isFinite(rawBase)
			) {
				return;
			}
			const lo = Math.min(rawTop, rawBase) - offset;
			const hi = Math.max(rawTop, rawBase) - offset;
			const span = Math.max(hi - lo, 6);
			const pad = Math.max(span * 1.5, 18);
			yRange = [lo - pad, hi + pad];
			const mid = (lo + hi) * 0.5;
			showInspectionLine = true;
			isInspectionLocked = true;
			lockedDepth = mid;
			cursorDepth = mid;
			hoveredWellName = detail.wellName;
		};
		window.addEventListener('quickpp:section-zoom-interval', handler);
		return () => window.removeEventListener('quickpp:section-zoom-interval', handler);
	});

	let activeBucketKey = $derived(
		projectData.sectionBucketKey(
			activePreset,
			workbench.sectionQaqcCurve,
			true,
			workbench.sectionQaqcLens
		)
	);

	// Seamlessly overlay Tier-2 high-res viewport slices onto Tier-1 base wells (zero flicker, bounds preserved)
	let resolvedDisplayInfo = $derived.by(() => {
		const axis: 'tvd' | 'md' = useTvd ? 'tvd' : 'md';
		const slices = projectData.sectionHighResSlices;
		const [yMin, yMax] = activeYDomain;
		let nativeCount = 0;
		let hdSliceCount = 0;
		let overviewCount = 0;

		const wells = orderedWells.map((w) => {
			const dRes = datumOffsets.get(w.well_name);
			const off = dRes && !dRes.missingDatum && dRes.offset !== null ? dRes.offset : 0;
			const res = applyHighResSliceToWell(
				w,
				slices.get(w.well_name),
				activeBucketKey,
				axis,
				yMin + off,
				yMax + off
			);
			if (res.activeTier === 'native') nativeCount++;
			else if (res.activeTier === 'hd-slice') hdSliceCount++;
			else overviewCount++;
			return res.well;
		});

		const lodLabel =
			wells.length === 0
				? ''
				: overviewCount === 0 && hdSliceCount === 0
					? 'HD Native'
					: overviewCount === 0
						? 'HD Viewport'
						: nativeCount + hdSliceCount > 0
							? 'Mixed LOD'
							: 'Overview LOD';

		return {
			wells,
			lodLabel,
			isNative: overviewCount === 0 && hdSliceCount === 0,
			isHd: overviewCount === 0
		};
	});

	// Debounced Tier-2 adaptive viewport LOD refinement (fetches native resolution when zoomed in or zone-filtered)
	let lodTimer: ReturnType<typeof setTimeout> | null = null;
	let lastLodPlanSignature = '';
	$effect(() => {
		const pid = workbench.projectId;
		const preset = activePreset;
		const qCurve = workbench.sectionQaqcCurve;
		const qLens = workbench.sectionQaqcLens;
		const bucketKey = activeBucketKey;
		const domain = activeYDomain;
		const tvdMode = useTvd;
		const baseWells = orderedWells;
		const offsets = datumOffsets;
		const expanded = workbench.expandedSectionWell;
		const isLoadingBase = projectData.isLoadingStickPlot;

		if (lodTimer) {
			clearTimeout(lodTimer);
			lodTimer = null;
		}
		if (!pid || expanded || baseWells.length === 0 || isLoadingBase) {
			if (isLoadingBase) lastLodPlanSignature = '';
			return;
		}

		// Read existingSlices untracked so storing a fetched slice cannot re-trigger this effect in a loop
		const existingSlices = untrack(() => projectData.sectionHighResSlices);
		if (existingSlices.size === 0) {
			lastLodPlanSignature = '';
		}

		const plan = planHighResViewportSlice({
			orderedWells: baseWells,
			datumOffsets: offsets,
			yDomain: domain,
			useTvd: tvdMode,
			bucketKey,
			existingSlices,
			minTargetPoints: 750,
			overscanFrac: 0.25
		});
		if (plan.wellNames.length === 0) return;

		const planSig = `${bucketKey}|${plan.axis}|${plan.wellNames
			.map((wn) => `${wn}:${plan.perWellWindows[wn]?.[0]},${plan.perWellWindows[wn]?.[1]}`)
			.join(';')}`;
		if (planSig === lastLodPlanSignature) return;

		// Faster trigger when auto-zoomed by zone filter, smooth 200ms debounce during interactive wheel/pan
		const delayMs = yRange === null ? 60 : 200;
		lodTimer = setTimeout(() => {
			lodTimer = null;
			lastLodPlanSignature = planSig;
			untrack(() => {
				void projectData.loadWellSectionHighResSlice({
					preset,
					wellNames: plan.wellNames,
					perWellWindows: plan.perWellWindows,
					axis: plan.axis,
					qaqcCurve: qCurve,
					qaqcLens: qLens,
					includeMdOnly: true,
					maxPointsPerWell: 2000
				});
			});
		}, delayMs);

		return () => {
			if (lodTimer) {
				clearTimeout(lodTimer);
				lodTimer = null;
			}
		};
	});

	// Borehole deviation badge per well (flags deviated/horizontal wells on TVDSS panels)
	let wellDeviationMap = $derived.by(() => {
		const map = new Map<string, WellDeviationBadge | null>();
		for (const w of resolvedDisplayInfo.wells) {
			map.set(w.well_name, computeWellDeviationBadge(w));
		}
		return map;
	});

	// Inter-well spacing gutters (Equal vs Proportional XY distance)
	let interWellGapResult = $derived.by(() =>
		computeInterWellGaps(
			resolvedDisplayInfo.wells,
			hasSpatialCoords ? workbench.sectionSpacingMode : 'equal',
			WELL_GUTTER_PX,
			depthDisplay.unit
		)
	);

	// Project well surface coordinates for the A -> A' mini base-map inset on publication exports
	let allProjectWellCoords = $derived(
		loadedWells.map((w) => ({
			name: w.well_name,
			surface_x: w.surface_x,
			surface_y: w.surface_y
		}))
	);

	// Build pixel-exact column & subtrack layout for Header + Canvas2D + SVG
	let layoutSpec = $derived.by(() => {
		const displayWells = resolvedDisplayInfo.wells;
		const n = displayWells.length;
		const showGeoRt = activePreset === 'geological' && workbench.sectionShowGeologicalRt;
		const minW = showGeoRt
			? Math.max(PRESET_META.geological.minWellWidthPx, 172)
			: PRESET_META[activePreset].minWellWidthPx;
		const avail = Math.max(240, containerWidth - AXIS_WIDTH - 12);
		const gaps = interWellGapResult.gaps;
		const totalGutterPx = gaps.reduce((s, g) => s + g.gutterPx, 0);
		const idealWellW = n > 0 ? Math.max(minW, Math.floor((avail - totalGutterPx) / n)) : minW;
		const totalWidth = Math.max(
			containerWidth,
			AXIS_WIDTH + n * idealWellW + totalGutterPx + 12
		);

		let curColX = AXIS_WIDTH + 4;
		const columns: WellColumnLayout[] = displayWells.map((well, idx) => {
			const x = curColX;
			curColX += idealWellW + (gaps[idx]?.gutterPx ?? WELL_GUTTER_PX);
			const innerX = x + 2;
			const innerW = Math.max(40, idealWellW - 4);
			const subtracks: WellColumnLayout['subtracks'] = [];

			const addSubs = (
				defs: Array<{
					id: string;
					frac: number;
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
				}>
			) => {
				let cursor = innerX;
				const sumFrac = defs.reduce((a, b) => a + b.frac, 0);
				defs.forEach((d, dIdx) => {
					const w =
						dIdx === defs.length - 1
							? Math.max(10, innerX + innerW - cursor)
							: Math.max(10, Math.floor((d.frac / sumFrac) * innerW));
					subtracks.push({
						id: d.id,
						x: cursor,
						width: w,
						title: d.title,
						unit: d.unit,
						leftScale: d.leftScale,
						rightScale: d.rightScale,
						scaleRows: d.scaleRows,
						accentClass: d.accentClass,
						legendBars: d.legendBars
					});
					cursor += w;
				});
			};

			if (activePreset === 'geological') {
				const geoDefs: Parameters<typeof addSubs>[0] = [
					{
						id: 'gr',
						frac: showGeoRt ? 0.34 : 0.48,
						title: 'GR/Coal',
						unit: 'API',
						leftScale: '0',
						rightScale: '150',
						accentClass: 'text-emerald-800',
						legendBars: [
							{ color: '#14532D', title: 'Gamma Ray (0–150 gAPI)' },
							{ color: '#18181B', title: 'Coal seam' }
						]
					}
				];
				if (showGeoRt) {
					geoDefs.push({
						id: 'rt',
						frac: 0.24,
						title: 'RT',
						unit: 'Ω·m',
						leftScale: '.2',
						rightScale: '2k',
						accentClass: 'text-red-700',
						legendBars: [{ color: '#DC2626', title: 'Deep Resistivity (0.2–2000 Ω·m, log)' }]
					});
				}
				geoDefs.push({
					id: 'nphi_rhob',
					frac: showGeoRt ? 0.42 : 0.52,
					title: 'N/D',
					leftScale: `.45|${rhobSpec.leftText}`,
					rightScale: `-.15|${rhobSpec.rightText}`,
					scaleRows: [
						{ label: 'NPHI', left: '0.45', right: '-0.15', color: '#2563EB', dashed: true },
						{
							label: 'RHOB',
							left: rhobSpec.leftText,
							right: rhobSpec.rightText,
							color: '#DC2626'
						}
					],
					accentClass: 'text-red-700',
					legendBars: [
						{ color: '#2563EB', dashed: true, title: 'NPHI (0.45 → -0.15 v/v)' },
						{ color: '#DC2626', title: `RHOB (${rhobSpec.label})` }
					]
				});
				addSubs(geoDefs);
			} else if (activePreset === 'qaqc') {
				const cName = (well.qaqc_curve ?? workbench.sectionQaqcCurve ?? 'GR').toUpperCase();
				const qLens: WellSectionQaqcLens = well.qaqc_lens ?? workbench.sectionQaqcLens ?? 'norm';
				const isRhob = cName.includes('RHOB');
				const isNphi = cName.includes('NPHI');
				const isRt = cName.includes('RT') || cName.includes('RES');
				const isDt = cName.includes('DT');
				const isPef = cName.includes('PEF');
				const unitStr = isRhob
					? 'g/cc'
					: isNphi
						? 'v/v'
						: isRt
							? 'Ω·m'
							: isDt
								? 'us/ft'
								: isPef
									? 'b/e'
									: 'API';
				const deltaSpec = qaqcDeltaToleranceForCurve(cName);

				const ribbonMeta: Record<
					WellSectionQaqcLens,
					{ title: string; accentClass: string; legendBars: Array<{ color: string; title: string }> }
				> = {
					env_corr: {
						title: 'QC',
						accentClass: 'text-blue-700',
						legendBars: [
							{ color: '#2563EB', title: 'Corrected (QC_STATUS = 1)' },
							{ color: '#DC2626', title: 'Unreliable (QC_STATUS = 2)' }
						]
					},
					env_delta: {
						title: 'QC',
						accentClass: 'text-blue-700',
						legendBars: [
							{ color: '#2563EB', title: 'Corrected (QC_STATUS = 1)' },
							{ color: '#DC2626', title: 'Unreliable (QC_STATUS = 2)' }
						]
					},
					bh_recon: {
						title: 'Rec',
						accentClass: 'text-amber-700',
						legendBars: [{ color: '#D97706', title: 'Badhole reconstructed interval' }]
					},
					imputation: {
						title: 'Imp',
						accentClass: 'text-sky-700',
						legendBars: [{ color: '#0284C7', title: 'Imputed gap interval (*_IMP_FLAG)' }]
					},
					badhole_causes: {
						title: 'Why',
						accentClass: 'text-red-700',
						legendBars: [
							{ color: '#DC2626', title: 'CALI Washout' },
							{ color: '#EA580C', title: 'High |DRHO|' },
							{ color: '#9333EA', title: 'Rugosity' },
							{ color: '#CA8A04', title: 'Standoff' }
						]
					},
					net_stack: {
						title: 'Mod',
						accentClass: 'text-indigo-700',
						legendBars: [{ color: '#4F46E5', title: 'Modified by active conditioning stack' }]
					},
					norm: {
						title: 'BH',
						accentClass: 'text-red-700',
						legendBars: [{ color: '#DC2626', title: 'Badhole flag' }]
					}
				};

				const curveMeta: Record<
					WellSectionQaqcLens,
					{ title: string; color: string; label: string; accentClass: string }
				> = {
					env_corr: {
						title: `${cName} Env`,
						color: '#0D9488',
						label: `${cName}_ENV_CORR`,
						accentClass: 'text-teal-700'
					},
					env_delta: {
						title: `Δ${cName}`,
						color: '#2563EB',
						label: `${cName} Δ Shift`,
						accentClass: 'text-blue-700'
					},
					bh_recon: {
						title: `${cName} Recon`,
						color: '#D97706',
						label: `${cName} BH Recon`,
						accentClass: 'text-amber-700'
					},
					imputation: {
						title: `${cName} Imp`,
						color: '#0284C7',
						label: `${cName}_IMP`,
						accentClass: 'text-sky-700'
					},
					badhole_causes: {
						title: `${cName} Raw/BH`,
						color: '#DC2626',
						label: `${cName} + Badhole Causes`,
						accentClass: 'text-red-700'
					},
					net_stack: {
						title: `${cName} Stack`,
						color: '#4F46E5',
						label: `${cName} Active Stack`,
						accentClass: 'text-indigo-700'
					},
					norm: {
						title: `${cName} Raw/Norm`,
						color: '#1D4ED8',
						label: `${cName} Normalized`,
						accentClass: 'text-blue-700'
					}
				};

				const rm = ribbonMeta[qLens];
				const cm = curveMeta[qLens];
				addSubs([
					{
						id: 'badhole',
						frac: 0.16,
						title: rm.title,
						leftScale: '',
						rightScale: '',
						accentClass: rm.accentClass,
						legendBars: rm.legendBars
					},
					{
						id: 'qaqc',
						frac: 0.84,
						title: cm.title,
						unit: qLens === 'env_delta' ? deltaSpec.unit : unitStr,
						leftScale:
							qLens === 'env_delta'
								? `-${deltaSpec.range}`
								: isRhob
									? rhobSpec.leftText
									: isNphi
										? '-0.05'
										: isRt
											? '0.2'
											: isDt
												? '40'
												: isPef
													? '0'
													: '0',
						rightScale:
							qLens === 'env_delta'
								? `+${deltaSpec.range}`
								: isRhob
									? rhobSpec.rightText
									: isNphi
										? '0.45'
										: isRt
											? '2k'
											: isDt
												? '140'
												: isPef
													? '10'
													: '150',
						accentClass: cm.accentClass,
						legendBars:
							qLens === 'env_delta'
								? [
										{ color: '#2563EB', title: `Positive Δ (${deltaSpec.unit})` },
										{ color: '#D97706', dashed: true, title: `±${deltaSpec.tol} ${deltaSpec.unit} tol` }
									]
								: [
										{ color: '#64748B', dashed: true, title: `${cName} Raw / Original` },
										{ color: cm.color, title: cm.label }
									]
					}
				]);
			} else if (activePreset === 'reservoir') {
				addSubs([
					{
						id: 'phi_core',
						frac: 0.4,
						title: basisInfo.phi,
						leftScale: '0',
						rightScale: '0.4',
						accentClass: 'text-blue-700',
						legendBars: [
							{ color: '#1D4ED8', title: `${basisInfo.phi} (v/v)` },
							{ color: '#0F172A', title: 'Core CPORE' }
						]
					},
					{
						id: 'drt_strip',
						frac: 0.18,
						title: 'DRT',
						leftScale: '',
						rightScale: '',
						accentClass: 'text-indigo-700',
						legendBars: [
							{ color: '#0284C7', title: 'DRT / Rock Flag' },
							{ color: '#15803D', title: 'Net Pay' }
						]
					},
					{
						id: 'perm_core',
						frac: 0.42,
						title: 'K (mD)',
						leftScale: '.01',
						rightScale: '10k',
						accentClass: 'text-teal-700',
						legendBars: [
							{ color: '#64748B', dashed: true, title: 'PERM (log mD)' },
							{ color: '#0F766E', title: 'PERM_TRANS (log mD)' }
						]
					}
				]);
			} else if (activePreset === 'composite') {
				addSubs([
					{
						id: 'gr',
						frac: 0.24,
						title: 'GR',
						leftScale: '0',
						rightScale: '150',
						accentClass: 'text-emerald-800',
						legendBars: [{ color: '#14532D', title: 'GR / Coal' }]
					},
					{
						id: 'rt',
						frac: 0.22,
						title: 'RT',
						leftScale: '.2',
						rightScale: '2k',
						accentClass: 'text-red-700',
						legendBars: [{ color: '#DC2626', title: 'Deep Resistivity (Ω·m)' }]
					},
					{
						id: 'drt_strip',
						frac: 0.14,
						title: 'DRT',
						leftScale: '',
						rightScale: '',
						accentClass: 'text-indigo-700',
						legendBars: [{ color: '#0284C7', title: 'Rock Type / Pay' }]
					},
					{
						id: 'fluids',
						frac: 0.4,
						title: 'BVHC/SHF',
						leftScale: '0',
						rightScale: '0.4',
						accentClass: 'text-emerald-700',
						legendBars: [
							{ color: '#16A34A', title: 'Oil (BVO)' },
							{ color: '#DC2626', title: 'Gas (BVG)' },
							{ color: '#B91C1C', dashed: true, title: 'SHF Model' }
						]
					}
				]);
			} else {
				// Fluid & SHF preset
				const fluidDefs = [];
				if (workbench.stickPlotShowLogs) {
					fluidDefs.push({
						id: 'gr',
						frac: 0.28,
						title: 'GR/Coal',
						leftScale: '0',
						rightScale: '150',
						accentClass: 'text-emerald-800',
						legendBars: [
							{ color: '#14532D', title: 'GR (0–150)' },
							{ color: '#18181B', title: 'Coal' }
						]
					});
				}
				if (workbench.sectionShowRt) {
					fluidDefs.push({
						id: 'rt',
						frac: 0.26,
						title: 'RT',
						leftScale: '.2',
						rightScale: '2k',
						accentClass: 'text-red-700',
						legendBars: [{ color: '#DC2626', title: 'RT (0.2–2000 Ω·m)' }]
					});
				}
				fluidDefs.push({
					id: 'fluids',
					frac: 0.46,
					title: 'BVO/BVG/SHF',
					leftScale: '0',
					rightScale: '0.4',
					accentClass: 'text-emerald-700',
					legendBars: [
						{ color: '#16A34A', title: 'Oil (Log)' },
						{ color: '#DC2626', title: 'Gas (Log)' },
						{ color: '#B91C1C', dashed: true, title: 'SHF Model' }
					]
				});
				addSubs(fluidDefs);
			}

			return { well, x, width: idealWellW, subtracks };
		});

		return { columns, totalWidth };
	});

	let faultBlockSpans = $derived(computeFaultBlockSpans(orderedWells));

	let activeZoneSet = $derived(
		workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null
	);

	let correlationGeom = $derived(
		buildCorrelationGeometry(
			orderedWells,
			datumOffsets,
			useTvd,
			workbench.sectionBreakFaultBlocks,
			activeZoneSet
		)
	);

	let activeZoneLabel = $derived(
		workbench.selectedZones.length > 0 ? workbench.selectedZones.join(', ') : 'All Zones'
	);

	// SHF FWL/GOC snap targets for locked inspection line
	let activePickTargetSystem = $derived.by(() => {
		const sp = projectData.shfParams;
		if (!projectData.shfOptParams.solvePerZone) return null;
		const act = (sp.activeSystem || 'ALL').trim();
		if (act && act !== 'ALL') return act;
		return null;
	});

	let activePickTargetIs3Phase = $derived.by(() => {
		const sp = projectData.shfParams;
		if (activePickTargetSystem) {
			return projectData.getShfSystemFluid(activePickTargetSystem) === 'gas_oil_water';
		}
		return sp.fluidSystem === 'gas_oil_water';
	});

	function handleSetFwl(tvdss: number) {
		const rounded = Math.round(tvdss * 10) / 10;
		if (activePickTargetSystem) {
			projectData.setShfSystemFwl(activePickTargetSystem, rounded);
			appStatus.info(
				`${activePickTargetSystem} FWL snapped to ${fmtDepth(depthFromMeters(rounded, depthDisplay.unit), depthDisplay.unit)} TVDSS`
			);
		} else {
			projectData.shfParams.fwl = rounded;
			appStatus.info(
				`Field FWL snapped to ${fmtDepth(depthFromMeters(rounded, depthDisplay.unit), depthDisplay.unit)} TVDSS`
			);
		}
	}

	function handleSetGoc(tvdss: number) {
		const rounded = Math.round(tvdss * 10) / 10;
		if (activePickTargetSystem) {
			projectData.setShfSystemGoc(activePickTargetSystem, rounded);
			appStatus.info(
				`${activePickTargetSystem} GOC snapped to ${fmtDepth(depthFromMeters(rounded, depthDisplay.unit), depthDisplay.unit)} TVDSS`
			);
		} else {
			projectData.shfParams.goc = rounded;
			appStatus.info(
				`Field GOC snapped to ${fmtDepth(depthFromMeters(rounded, depthDisplay.unit), depthDisplay.unit)} TVDSS`
			);
		}
	}

	function moveWellOrder(wellName: string, dir: -1 | 1) {
		const currentNames = orderedWells.map((w) => w.well_name);
		const idx = currentNames.indexOf(wellName);
		if (idx < 0) return;
		const targetIdx = idx + dir;
		if (targetIdx < 0 || targetIdx >= currentNames.length) return;
		const next = [...currentNames];
		const [item] = next.splice(idx, 1);
		next.splice(targetIdx, 0, item);
		workbench.stickPlotCustomOrder = next;
		workbench.sectionSortMode = 'custom';
	}

	async function handleExpandWell(wellName: string) {
		workbench.expandSectionWell(wellName);
		if (workbench.wellId !== wellName) {
			await projectData.selectWell(wellName);
		}
	}

	async function stepExpandedWell(dir: -1 | 1) {
		const names = orderedWells.map((w) => w.well_name);
		if (names.length <= 1 || !workbench.expandedSectionWell) return;
		const idx = names.indexOf(workbench.expandedSectionWell);
		const nextIdx = idx < 0 ? 0 : (idx + dir + names.length) % names.length;
		await handleExpandWell(names[nextIdx]);
	}

	function handleKeydown(e: KeyboardEvent) {
		const target = e.target as HTMLElement | null;
		if (
			target &&
			(target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))
		) {
			return;
		}
		if (e.key === 'Escape' && workbench.expandedSectionWell) {
			workbench.collapseExpandedSectionWell();
			return;
		}
		if (workbench.expandedSectionWell) return;
		const k = e.key.toLowerCase();
		if ((k === 'i' || k === 'c') && !e.ctrlKey && !e.metaKey && !e.altKey) {
			e.preventDefault();
			showInspectionLine = !showInspectionLine;
			if (!showInspectionLine) {
				isInspectionLocked = false;
				lockedDepth = null;
			}
		} else if (e.code === 'Space' && showInspectionLine) {
			e.preventDefault();
			if (isInspectionLocked) {
				isInspectionLocked = false;
				lockedDepth = null;
			} else if (cursorDepth !== null) {
				isInspectionLocked = true;
				lockedDepth = cursorDepth;
			}
		}
	}
</script>

<svelte:window onkeydown={handleKeydown} />

{#if workbench.expandedSectionWell}
	<!-- Inline Expanded Single-Well Drill-Down (stays inside Multi-Well workbench!) -->
	<div class="flex h-full w-full flex-col overflow-hidden bg-[var(--bg-surface)]">
		<div
			class="flex h-8 shrink-0 items-center justify-between gap-2 border-b border-blue-200 bg-blue-50/75 px-2.5 text-xs"
		>
			<div class="flex items-center gap-2">
				<button
					type="button"
					onclick={() => workbench.collapseExpandedSectionWell()}
					class="flex h-5.5 items-center gap-1 rounded-xs border border-blue-300 bg-white px-2 text-[11px] font-semibold text-blue-700 shadow-2xs hover:bg-blue-600 hover:text-white"
				>
					← Back to Multi-Well Section
				</button>
				<span class="text-[11px] text-slate-600">
					Focused Well:
					<strong class="mono-num font-bold text-slate-900">
						{workbench.expandedSectionWell}
					</strong>
				</span>
				{#if orderedWells.length > 1}
					<div class="flex items-center gap-0.5">
						<button
							type="button"
							onclick={() => void stepExpandedWell(-1)}
							title="Previous well in section"
							class="flex h-5 w-5 items-center justify-center rounded-xs border border-blue-200 bg-white text-[11px] text-slate-700 hover:bg-blue-100"
						>
							‹
						</button>
						<button
							type="button"
							onclick={() => void stepExpandedWell(1)}
							title="Next well in section"
							class="flex h-5 w-5 items-center justify-center rounded-xs border border-blue-200 bg-white text-[11px] text-slate-700 hover:bg-blue-100"
						>
							›
						</button>
					</div>
				{/if}
			</div>
			<span class="text-[10px] text-slate-500">
				Press <kbd class="rounded-xs border border-slate-300 bg-white px-1 text-[9px]">Esc</kbd> to return
			</span>
		</div>
		<div class="min-h-0 flex-1">
			<LogTrackCanvas />
		</div>
	</div>
{:else}
	<div class="flex h-full w-full flex-col overflow-hidden bg-[var(--bg-surface)] select-none">
		<!-- Top Toolbar Row 1: Presets, Well Display Selector, Sort & Datum -->
		<div
			class="flex min-h-8 shrink-0 flex-wrap items-center justify-between gap-x-2 gap-y-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[10.5px]"
		>
			<div class="flex flex-wrap items-center gap-1.5">
				<!-- Track Template Preset Pills -->
				<div
					role="group"
					aria-label="Multi-well section track preset"
					class="flex h-6 shrink-0 items-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]"
				>
					<button
						type="button"
						onclick={() => (workbench.sectionPreset = 'auto')}
						title="Auto-select track template based on active Multi-Well workflow step"
						class="h-5 rounded-xs px-1.5 font-semibold transition-colors {workbench.sectionPreset ===
						'auto'
							? 'bg-slate-700 text-white'
							: 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'}"
					>
						Auto
					</button>
					{#each PRESET_ORDER as pKey (pKey)}
						{@const isSelected = activePreset === pKey}
						<button
							type="button"
							onclick={() => (workbench.sectionPreset = pKey)}
							title={PRESET_META[pKey].description}
							class="h-5 rounded-xs px-1.5 font-medium transition-colors {isSelected
								? workbench.sectionPreset === 'auto'
									? 'bg-blue-100 font-semibold text-blue-800'
									: 'bg-[var(--accent-primary)] font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							{PRESET_META[pKey].shortLabel}
						</button>
					{/each}
				</div>

				<!-- Section Display Well Picker (decoupled from analysis scope) -->
				<div class="relative shrink-0">
					<button
						type="button"
						onclick={() => (showWellPicker = !showWellPicker)}
						title="Choose which wells are displayed in the Multi-Well Section (persisted per project)"
						class="flex h-6 items-center gap-1 rounded-sm border px-2 text-[10.5px] font-semibold transition-colors {showWellPicker
							? 'border-[var(--accent-primary)] bg-blue-50 text-blue-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-slate-50'}"
					>
						<span>Wells:</span>
						<span class="mono-num text-[var(--accent-primary)]">
							{orderedWells.length}/{projectData.wells.length}
						</span>
						{#if projectData.sectionHasUserSelection}
							<span class="h-1.5 w-1.5 rounded-full bg-emerald-500" title="Custom selection saved"></span>
						{/if}
						<span class="text-[9px] text-[var(--text-muted)]">▾</span>
					</button>
					<WellPickerPopover open={showWellPicker} onclose={() => (showWellPicker = false)} />
				</div>

				<!-- QAQC Active Curve & Conditioning Lens Selector (only in QAQC preset) -->
				{#if activePreset === 'qaqc'}
					<div class="flex shrink-0 items-center gap-1">
						<label class="text-[var(--text-muted)]" for="section-qaqc-curve">Curve:</label>
						<select
							id="section-qaqc-curve"
							bind:value={workbench.sectionQaqcCurve}
							class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-5 pl-1.5 text-[10px] font-semibold text-[var(--text-primary)]"
						>
							{#each QAQC_CURVE_OPTIONS as c (c)}
								<option value={c}>{c}</option>
							{/each}
						</select>
					</div>
					<div class="flex shrink-0 items-center gap-1">
						<label class="text-[var(--text-muted)]" for="section-qaqc-lens">Lens:</label>
						<select
							id="section-qaqc-lens"
							bind:value={workbench.sectionQaqcLens}
							title={WELL_SECTION_QAQC_LENSES.find((l) => l.id === workbench.sectionQaqcLens)?.description ?? ''}
							class="h-5.5 rounded-xs border border-teal-300 bg-teal-50/70 py-0 pr-5 pl-1.5 text-[10px] font-semibold text-teal-900"
						>
							{#each WELL_SECTION_QAQC_LENSES as lens (lens.id)}
								<option value={lens.id}>{lens.label}</option>
							{/each}
						</select>
					</div>
				{/if}

				<!-- Sort Selector -->
				<div class="flex shrink-0 items-center gap-1">
					<span class="text-[var(--text-muted)]">Sort:</span>
					<select
						bind:value={workbench.sectionSortMode}
						class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-5 pl-1.5 text-[10px] font-medium text-[var(--text-primary)]"
					>
						<option value="crest-tvd">Crest → Flank</option>
						{#if projectData.allBlocks.length > 0}
							<option value="fault-block">Fault Block</option>
						{/if}
						<option value="chronological">Chronological</option>
						{#if hasSpatialCoords}
							<option value="spatial-we">West → East</option>
							<option value="spatial-ns">North → South</option>
						{/if}
						<option value="project">Project Order</option>
						<option value="custom">Custom (◀/▶)</option>
					</select>
				</div>

				<!-- Datum Selector -->
				<div class="flex shrink-0 items-center gap-1">
					<span class="text-[var(--text-muted)]">Datum:</span>
					<select
						bind:value={workbench.sectionDatumMode}
						class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-5 pl-1.5 text-[10px] font-medium text-[var(--text-primary)]"
					>
						<option value="structural" disabled={!anyWellHasTvd}>Structural (TVDSS)</option>
						<option value="flattened-top">Stratigraphic (Top)</option>
						<option value="flattened-fwl" disabled={!anyWellHasTvd}>Fluid (FWL / HAFWL)</option>
						<option value="md">Measured Depth (MD)</option>
					</select>
				</div>

				{#if workbench.sectionDatumMode === 'flattened-top' && availableTops.length > 0}
					<select
						bind:value={workbench.stickPlotFlattenTop}
						title="Formation top used as 0-depth stratigraphic datum"
						class="h-5.5 rounded-xs border border-blue-300 bg-blue-50/70 py-0 pr-5 pl-1.5 text-[10px] font-semibold text-blue-900"
					>
						{#each availableTops as topName (topName)}
							<option value={topName}>{topName}</option>
						{/each}
					</select>
				{/if}

				<!-- Multi-Zone Context vs Isolated Toggle + Context Buffer (when global zone filter active) -->
				{#if workbench.selectedZones.length > 0}
					<div class="flex shrink-0 items-center gap-1">
						<div
							class="flex h-5.5 shrink-0 items-center rounded-xs border border-blue-200 bg-blue-50/60 p-0.5 text-[9.5px]"
							title="Context mode dims unselected zones to preserve stratigraphic thickness; Isolated hides them"
						>
							<button
								type="button"
								onclick={() => (workbench.sectionZoneDisplayMode = 'context')}
								class="h-4.5 rounded-2xs px-1.5 font-medium {workbench.sectionZoneDisplayMode ===
								'context'
									? 'bg-blue-600 font-semibold text-white'
									: 'text-blue-800 hover:bg-blue-100'}"
							>
								Context
							</button>
							<button
								type="button"
								onclick={() => (workbench.sectionZoneDisplayMode = 'isolated')}
								class="h-4.5 rounded-2xs px-1.5 font-medium {workbench.sectionZoneDisplayMode ===
								'isolated'
									? 'bg-blue-600 font-semibold text-white'
									: 'text-blue-800 hover:bg-blue-100'}"
							>
								Isolated
							</button>
						</div>
						{#if workbench.sectionZoneDisplayMode === 'context'}
							<select
								bind:value={workbench.sectionContextPaddingM}
								aria-label="Dimmed context padding around filtered zones"
								title="Clip dimmed overburden/underburden context around active zones"
								class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-4 pl-1 text-[9.5px] font-medium text-[var(--text-secondary)]"
							>
								<option value={50}>{depthDisplay.unit === 'ft' ? '±165 ft' : '±50 m'}</option>
								<option value={150}>{depthDisplay.unit === 'ft' ? '±500 ft' : '±150 m'}</option>
								<option value={0}>Full Well</option>
							</select>
						{/if}
					</div>
				{/if}

				<!-- Compatible RHOB Scale Selector (Limestone 1.95-2.95 vs Sandstone 1.85-2.85 g/cc) -->
				{#if activePreset === 'geological' || (activePreset === 'qaqc' && workbench.sectionQaqcCurve.toUpperCase().includes('RHOB'))}
					<div class="flex shrink-0 items-center gap-1">
						<span class="text-[var(--text-muted)]">RHOB:</span>
						<select
							bind:value={workbench.sectionRhobScale}
							aria-label="RHOB display scale"
							title="Switch Neutron-Density RHOB scale between Limestone (1.95–2.95 g/cc) and Sandstone (1.85–2.85 g/cc)"
							class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-5 pl-1.5 text-[10px] font-medium text-[var(--text-primary)]"
						>
							<option value="1.95-2.95">1.95–2.95 g/cc (Ls)</option>
							<option value="1.85-2.85">1.85–2.85 g/cc (Ss)</option>
						</select>
					</div>
				{/if}

				<!-- Inter-Well Spacing Toggle (Equal vs Proportional XY Distance) -->
				{#if hasSpatialCoords}
					<div
						class="flex h-5.5 shrink-0 items-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[9.5px]"
						title="Toggle uniform column gutters vs proportional XY surface spacing"
					>
						<button
							type="button"
							onclick={() => (workbench.sectionSpacingMode = 'equal')}
							class="h-4.5 rounded-2xs px-1.5 font-medium {workbench.sectionSpacingMode === 'equal'
								? 'bg-slate-700 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							Equal
						</button>
						<button
							type="button"
							onclick={() => (workbench.sectionSpacingMode = 'proportional')}
							class="h-4.5 rounded-2xs px-1.5 font-medium {workbench.sectionSpacingMode ===
							'proportional'
								? 'bg-slate-700 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							Distance
						</button>
					</div>
				{/if}
			</div>

			<!-- Right Controls: Overlays, Inspect, Refresh, Zoom & Export -->
			<div class="flex flex-wrap items-center gap-1.5">
				<label
					class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-secondary)]"
					title="Toggle inter-well formation top correlation lines & zone shading"
				>
					<input
						type="checkbox"
						bind:checked={workbench.sectionShowCorrelationLines}
						class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
					/>
					<span>Correlate</span>
				</label>

				{#if activePreset === 'geological'}
					<label
						class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-secondary)]"
						title="Toggle logarithmic Deep Resistivity (RT) track for Triple-Combo correlation (GR | RT | N/D)"
					>
						<input
							type="checkbox"
							bind:checked={workbench.sectionShowGeologicalRt}
							class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
						/>
						<span>RT</span>
					</label>
				{/if}

				{#if activePreset === 'fluid'}
					<label
						class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-secondary)]"
						title="Toggle Gamma Ray / Coal stratigraphy track"
					>
						<input
							type="checkbox"
							bind:checked={workbench.stickPlotShowLogs}
							class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
						/>
						<span>GR</span>
					</label>
					<label
						class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-secondary)]"
						title="Toggle Deep Resistivity (RT) logarithmic track"
					>
						<input
							type="checkbox"
							bind:checked={workbench.sectionShowRt}
							class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
						/>
						<span>RT</span>
					</label>
					<label
						class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-secondary)]"
						title="Overlay porosity envelope"
					>
						<input
							type="checkbox"
							bind:checked={workbench.stickPlotShowPhit}
							class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
						/>
						<span>{basisInfo.phi}</span>
					</label>
				{/if}

				<label
					class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-secondary)]"
					title="Show fluid contacts (TVDSS modes only)"
				>
					<input
						type="checkbox"
						bind:checked={workbench.stickPlotShowContacts}
						disabled={!useTvd}
						class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0 disabled:opacity-40"
					/>
					<span>Contacts</span>
				</label>

				<label
					class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-secondary)]"
					title="Show Core plugs, MDT pressure stations, and Perforations"
				>
					<input
						type="checkbox"
						bind:checked={workbench.sectionShowMarkers}
						class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] focus:ring-0"
					/>
					<span>Markers</span>
				</label>

				<button
					type="button"
					title="Toggle horizontal inspection crosshair across all wells (Shortcut: I or C)"
					onclick={() => {
						showInspectionLine = !showInspectionLine;
						if (!showInspectionLine) {
							isInspectionLocked = false;
							lockedDepth = null;
						}
					}}
					class="flex h-5.5 items-center gap-1 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors {showInspectionLine
						? 'border-indigo-600 bg-indigo-50 text-indigo-700'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
				>
					<span>{showInspectionLine ? 'Inspect ON' : 'Inspect'}</span>
				</button>

				{#if showInspectionLine}
					<button
						type="button"
						title="Lock / unlock crosshair depth (Shortcut: Space)"
						onclick={() => {
							if (isInspectionLocked) {
								isInspectionLocked = false;
								lockedDepth = null;
							} else if (cursorDepth !== null) {
								isInspectionLocked = true;
								lockedDepth = cursorDepth;
							}
						}}
						class="h-5.5 rounded-sm border px-1.5 text-[10px] font-semibold {isInspectionLocked
							? 'border-amber-500 bg-amber-50 text-amber-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{isInspectionLocked ? '🔒 Locked' : '🔓 Lock'}
					</button>
				{/if}

				<button
					type="button"
					disabled={projectData.isLoadingStickPlot}
					onclick={() =>
						void projectData.loadWellSection({
							preset: activePreset,
							wellNames: effectiveTargetWellNames,
							qaqcCurve: workbench.sectionQaqcCurve,
							force: true
						})}
					title="Reload latest curves for displayed section wells"
					class="h-5.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
				>
					{projectData.isLoadingStickPlot ? 'Loading…' : '↻'}
				</button>

				<button
					type="button"
					onclick={() => (yRange = null)}
					title="Reset vertical depth zoom (or double-click canvas)"
					class="h-5.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
				>
					Reset Zoom
				</button>

				<div class="relative flex shrink-0 items-center gap-1">
					<button
						type="button"
						onclick={() => (showExportMenu = !showExportMenu)}
						title="Publication Export Options (SVG / PNG, Vertical Scale, Title/Legend, A–A' Index Map)"
						aria-label="Open Multi-Well Section Export Options"
						aria-expanded={showExportMenu}
						class="flex h-5.5 items-center gap-1 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors {showExportMenu
							? 'border-[var(--accent-primary)] bg-blue-50 text-blue-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						<span>Export</span>
						<span class="text-[8px]">▾</span>
					</button>

					{#if showExportMenu}
						<div
							class="absolute top-6.5 right-0 z-50 w-56 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 text-[10.5px] shadow-lg"
						>
							<div class="mb-2 flex items-center justify-between border-b border-slate-100 pb-1">
								<span class="font-bold text-[var(--text-primary)]">Publication Export</span>
								<button
									type="button"
									onclick={() => (showExportMenu = false)}
									aria-label="Close export options"
									class="rounded-2xs px-1 text-xs text-slate-400 hover:bg-slate-100 hover:text-slate-700"
								>
									×
								</button>
							</div>

							<div class="mb-2">
								<label
									for="mw-export-scale"
									class="mb-0.5 block text-[9.5px] font-semibold text-[var(--text-secondary)]"
								>
									Vertical Scale / Height
								</label>
								<select
									id="mw-export-scale"
									bind:value={exportScale}
									class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium text-[var(--text-primary)]"
								>
									<option value="detailed">Detailed (Auto-Tall)</option>
									<option value="1:2500">1:2,500 Paper Scale</option>
									<option value="1:5000">1:5,000 Paper Scale</option>
									<option value="screen">Current Screen Height</option>
								</select>
							</div>

							<div class="mb-2.5 flex flex-col gap-1 text-[10px] text-[var(--text-secondary)]">
								<label class="flex cursor-pointer items-center gap-1.5">
									<input
										type="checkbox"
										bind:checked={exportIncludeTitleAndLegend}
										class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
									/>
									<span>Title Block &amp; Symbology Legend</span>
								</label>
								<label class="flex cursor-pointer items-center gap-1.5">
									<input
										type="checkbox"
										bind:checked={exportIncludeIndexMap}
										disabled={!hasSpatialCoords}
										class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] disabled:opacity-40"
									/>
									<span>A–A&apos; Mini Index Map Inset</span>
								</label>
							</div>

							<div class="grid grid-cols-2 gap-1.5">
								<button
									type="button"
									onclick={() => {
										rendererRef?.exportSectionSvg({
											filename: `well_section_${activePreset}_${workbench.sectionDatumMode}.svg`,
											scale: exportScale,
											includeTitleAndLegend: exportIncludeTitleAndLegend,
											includeIndexMap: exportIncludeIndexMap
										});
										showExportMenu = false;
									}}
									class="h-6.5 rounded-xs border border-blue-600 bg-blue-600 px-2 text-[10px] font-semibold text-white hover:bg-blue-700"
								>
									Download SVG
								</button>
								<button
									type="button"
									onclick={() => {
										rendererRef?.exportSectionPng({
											filename: `well_section_${activePreset}_${workbench.sectionDatumMode}.png`,
											scale: exportScale,
											includeTitleAndLegend: exportIncludeTitleAndLegend,
											includeIndexMap: exportIncludeIndexMap
										});
										showExportMenu = false;
									}}
									class="h-6.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-semibold text-[var(--text-primary)] hover:bg-slate-100"
								>
									Download PNG
								</button>
							</div>
						</div>
					{/if}
				</div>
			</div>
		</div>

		<!-- Explicit Petrophysical Integrity Banner for MD Mode or Missing TVD Wells -->
		{#if workbench.sectionDatumMode === 'md'}
			<div
				class="flex shrink-0 items-center justify-between border-b border-amber-200 bg-amber-50/90 px-2.5 py-1 text-[10px] text-amber-900"
			>
				<span>
					<strong>MD Mode:</strong> Structural fluid contacts, FWL/GOC lines, and HAFWL are disabled
					because Measured Depth is never equated to True Vertical Depth Subsea (TVDSS).
				</span>
				{#if anyWellHasTvd}
					<button
						type="button"
						onclick={() => (workbench.sectionDatumMode = 'structural')}
						class="shrink-0 font-semibold text-blue-700 underline hover:text-blue-900"
					>
						Switch to Structural TVDSS
					</button>
				{/if}
			</div>
		{:else if noTvdWellNames.length > 0}
			<div
				class="flex shrink-0 items-center justify-between border-b border-amber-200/80 bg-amber-50/60 px-2.5 py-0.5 text-[10px] text-amber-900"
			>
				<span>
					⚠ {noTvdWellNames.length} displayed well{noTvdWellNames.length === 1 ? '' : 's'} lack TVDSS/survey
					({noTvdWellNames.join(', ')}).
				</span>
				<button
					type="button"
					onclick={() => (workbench.sectionDatumMode = 'md')}
					class="shrink-0 font-semibold text-amber-900 underline"
				>
					View in MD Mode
				</button>
			</div>
		{/if}

		<!-- Main Horizontally Scrollable Section Area (Header Strip + Canvas2D/SVG Renderer) -->
		<div
			bind:this={scrollContainerEl}
			class="flex min-h-0 flex-1 flex-col overflow-x-auto overflow-y-hidden"
		>
			{#if projectData.isLoadingStickPlot && orderedWells.length === 0}
				<div class="flex h-full w-full items-center justify-center text-xs text-[var(--text-muted)]">
					Loading {PRESET_META[activePreset].label} ({effectiveTargetWellNames.length} wells)…
				</div>
			{:else if orderedWells.length === 0}
				<div class="flex h-full w-full flex-col items-center justify-center gap-2 p-6 text-center">
					<div class="text-xs font-semibold text-[var(--text-primary)]">
						No wells selected for Multi-Well Section
					</div>
					<p class="max-w-sm text-[11px] text-[var(--text-secondary)]">
						Choose wells from the <strong>Wells</strong> picker above or reset to the default key wells.
					</p>
					<button
						type="button"
						onclick={() => projectData.resetSectionDisplayWellsToDefault()}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--accent-primary)] hover:bg-[var(--bg-subtle)]"
					>
						Load Default Key Wells
					</button>
				</div>
			{:else}
				<WellSectionHeader
					columns={layoutSpec.columns}
					{faultBlockSpans}
					interWellGaps={interWellGapResult.gaps}
					{wellDeviationMap}
					{datumOffsets}
					{wellKpis}
					preset={activePreset}
					qaqcLens={workbench.sectionQaqcLens}
					axisWidth={AXIS_WIDTH}
					totalWidth={layoutSpec.totalWidth}
					{activeZoneLabel}
					onmovewell={moveWellOrder}
					onexpandwell={(wn) => void handleExpandWell(wn)}
					onremovewell={(wn) => projectData.toggleSectionDisplayWell(wn)}
					onselectwell={(wn) => void projectData.selectWell(wn)}
				/>

				<WellSectionRenderer
					bind:this={rendererRef}
					columns={layoutSpec.columns}
					axisWidth={AXIS_WIDTH}
					totalWidth={layoutSpec.totalWidth}
					yDomain={activeYDomain}
					datumMode={workbench.sectionDatumMode}
					flattenTopName={effectiveFlattenTop}
					{useTvd}
					preset={activePreset}
					presetLabel={activePreset === 'geological' && workbench.sectionShowGeologicalRt
						? 'Geological Triple-Combo (GR | RT | N/D)'
						: PRESET_META[activePreset].label}
					{activeZoneLabel}
					qaqcCurve={workbench.sectionQaqcCurve}
					qaqcLens={workbench.sectionQaqcLens}
					rhobScale={workbench.sectionRhobScale}
					zoneDisplayMode={workbench.sectionZoneDisplayMode}
					contextPaddingM={workbench.sectionContextPaddingM}
					spacingMode={hasSpatialCoords ? workbench.sectionSpacingMode : 'equal'}
					interWellGaps={interWellGapResult.gaps}
					totalSectionDistanceMeters={interWellGapResult.totalDistanceMeters}
					{wellDeviationMap}
					{allProjectWellCoords}
					{datumOffsets}
					{zoneIntervalsByWell}
					correlationLinks={correlationGeom.links}
					correlationPolygons={correlationGeom.polygons}
					faultBreakAfterIndices={correlationGeom.faultBreakAfterIndices}
					{liveShfLookup}
					{wellEffectiveFwlMap}
					{wellEffectiveGocMap}
					showCorrelationLines={workbench.sectionShowCorrelationLines}
					showZoneShading={workbench.sectionShowZoneShading}
					showTops={workbench.stickPlotShowTops}
					showContacts={workbench.stickPlotShowContacts}
					showPerfs={workbench.sectionShowMarkers && workbench.stickPlotShowPerfs}
					showMarkers={workbench.sectionShowMarkers}
					showPhit={workbench.stickPlotShowPhit}
					{showInspectionLine}
					{isInspectionLocked}
					{lockedDepth}
					{cursorDepth}
					{hoveredWellName}
					{activePickTargetSystem}
					{activePickTargetIs3Phase}
					onyrangechange={(next) => (yRange = next)}
					onresetzoom={() => (yRange = null)}
					onpointerdepth={(d, wn) => {
						cursorDepth = d;
						hoveredWellName = wn;
					}}
					onselectwell={(wn) => void projectData.selectWell(wn)}
					onexpandwell={(wn) => void handleExpandWell(wn)}
					onsetfwl={handleSetFwl}
					onsetgoc={handleSetGoc}
					onunlockinspection={() => {
						isInspectionLocked = false;
						lockedDepth = null;
					}}
				/>
			{/if}
		</div>

		<!-- Bottom Status & Legend Bar -->
		<div
			class="mono-num flex h-6.5 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 text-[10px] text-[var(--text-secondary)]"
		>
			<div class="flex items-center gap-2 truncate">
				{#if showInspectionLine}
					<span class="font-medium text-indigo-700">
						{isInspectionLocked ? '🔒 Locked' : 'Inspecting'}
						{activeInspectionDepthLabel(
							isInspectionLocked ? lockedDepth : cursorDepth,
							depthDisplay.unit
						)} · [Space] lock · [I] off
					</span>
				{:else}
					<span class="truncate text-[var(--text-muted)]">
						{PRESET_META[activePreset].label} · Scroll to zoom · Drag to pan · Click <strong>⤢</strong> on any well to expand inline · <kbd class="rounded-2xs border border-slate-300 bg-slate-100 px-1 font-sans text-[9px]">I</kbd> inspect
					</span>
				{/if}
			</div>
			<div class="flex shrink-0 items-center gap-2 text-[9.5px]">
				{#if projectData.isRefiningSectionLod}
					<span
						class="rounded-2xs border border-sky-200 bg-sky-50 px-1.5 py-0 text-[9px] font-semibold text-sky-700"
						title="Loading native-resolution depth slice for visible viewport"
					>
						⟳ Refining HD…
					</span>
				{:else if resolvedDisplayInfo.lodLabel}
					<span
						class="rounded-2xs border px-1.5 py-0 text-[9px] font-semibold {resolvedDisplayInfo.isNative
							? 'border-emerald-200 bg-emerald-50 text-emerald-700'
							: resolvedDisplayInfo.isHd
								? 'border-sky-200 bg-sky-50 text-sky-700'
								: 'border-slate-200 bg-slate-100 text-slate-600'}"
						title={resolvedDisplayInfo.isNative
							? 'Displaying 100% native raw log samples in visible depth window'
							: resolvedDisplayInfo.isHd
								? 'High-density viewport slice (~2 samples/px)'
								: 'Multi-curve min-max overview LOD; zoom in for automatic native resolution'}
					>
						{resolvedDisplayInfo.lodLabel}
					</span>
				{/if}
				{#if activePreset === 'geological'}
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-amber-300"></span>Sand/HC Crossover</span>
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-zinc-900"></span>Coal</span>
				{:else if activePreset === 'reservoir'}
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-blue-600"></span>{basisInfo.phi}</span>
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-teal-700"></span>PERM_TRANS</span>
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-full bg-slate-900"></span>Core</span>
				{:else if activePreset === 'qaqc'}
					{#if workbench.sectionQaqcLens === 'env_corr' || workbench.sectionQaqcLens === 'env_delta'}
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-slate-500"></span>Raw</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-teal-600"></span>Env Corr</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-blue-600"></span>Corrected</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-red-600"></span>Unreliable</span>
					{:else if workbench.sectionQaqcLens === 'badhole_causes'}
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-red-600"></span>CALI Washout</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-orange-600"></span>High |DRHO|</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-purple-600"></span>Rugosity</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-yellow-600"></span>Standoff</span>
					{:else if workbench.sectionQaqcLens === 'bh_recon'}
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-slate-500"></span>Raw</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-amber-600"></span>BH Recon</span>
					{:else if workbench.sectionQaqcLens === 'imputation'}
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-slate-500"></span>Raw</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-sky-600"></span>Imputed (*_IMP)</span>
					{:else if workbench.sectionQaqcLens === 'net_stack'}
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-slate-500"></span>Raw (*_ORI)</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-indigo-600"></span>Active Stack</span>
					{:else}
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-slate-500"></span>Raw</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-blue-700"></span>Normalized</span>
						<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-red-600"></span>Badhole</span>
					{/if}
				{:else}
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-red-500/50 border border-red-600"></span>Gas</span>
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-emerald-500/45 border border-emerald-600"></span>Oil</span>
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rounded-2xs bg-blue-500/40 border border-blue-600"></span>Water</span>
					<span class="inline-flex items-center gap-1"><span class="inline-block h-2 w-2 rotate-45 bg-slate-700"></span>MDT</span>
				{/if}
			</div>
		</div>
	</div>
{/if}

<script lang="ts" module>
	function activeInspectionDepthLabel(depthM: number | null, unit: 'm' | 'ft'): string {
		if (depthM === null || !Number.isFinite(depthM)) return '—';
		return fmtDepth(depthFromMeters(depthM, unit), unit);
	}
</script>
