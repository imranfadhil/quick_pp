<script lang="ts">
	import { onDestroy, untrack } from 'svelte';
	import { browser } from '$app/environment';
	import { projectData } from '$lib/state/projectData.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { satCurvesForMethod } from '$lib/utils/satBasis';
	import { findActiveOverrideAtDepth } from '$lib/utils/manualOverrides';
	import {
		GR_EARTH_SHADE_BANDS,
		LITHOLOGY_TRACK_SPECS,
		MINERAL_TO_CURVE_MNEMONIC,
		PETRO_COLORS,
		ROCK_FLAG_0_COLOR,
		ZONE_BAND_COLORS,
		getRockTypeColor,
		getRockTypeFillRgba,
		getFluidVisualEncoding,
		type FluidPaletteMode,
		type LithologyTrackSpec
	} from '$lib/utils/petrophysicsColors';
	import { fmtNum, fmtPerm } from '$lib/utils/formatters';
	import { classifyIntervalOverlay } from '$lib/utils/dataGrid';
	import { depthAxisTicks, depthFromMeters, depthToMeters } from '$lib/utils/depthUnits';
	import { computeBrushedDepthBands } from '$lib/utils/depthIntervalUtils';
	import {
		scrollAffordance,
		type ScrollOverflowState
	} from '$lib/utils/scrollAffordance';

	let trackScrollState = $state<ScrollOverflowState>({
		canScrollTop: false,
		canScrollBottom: false,
		canScrollLeft: false,
		canScrollRight: false,
		scrollTarget: null
	});

	function scrollTracksBy(dx: number) {
		trackScrollState.scrollTarget?.scrollBy({ left: dx, behavior: 'smooth' });
	}
	import {
		analyzeTiePointSegments,
		clampTieLogDepthForMonotonicDrag,
		previewTiePointInsertion,
		selectCorePlugSnapCandidate,
		type CorePlugSnapInput,
		type CorePlugSnapMatch,
		type TieSegmentSeverity
	} from '$lib/utils/coreDepthShift';
	import { findNearestLogIndex } from '$lib/utils/corePlugMerge';
	import {
		TIGHT_CEMENT_CURVES,
		evaluateLithologyClosureQc,
		hasPositiveNonTightCurve,
		isDuplicatePositiveCurve,
		scaleLithologyForPlot,
		stackFluidPoreVolumes
	} from '$lib/utils/lithologyPlot';
	import {
		buildMobilityPoints,
		buildMobilityTrace,
		PERMEABILITY_TRACK_RANGE
	} from '$lib/utils/mobility';
	import {
		POROSITY_TRACK_RANGE,
		RHOB_SCALES,
		buildActiveDepthSpans,
		computeMinTracksWidthPx,
		computeRecommendedExportWidth,
		getTrackLayout,
		hasCurveDataInIndices,
		isIntervalInActiveFilter,
		buildCaliBsFillSeries,
		caliInToTrack1X,
		rhobToTrack3X,
		type RhobScalePreset
	} from '$lib/utils/trackLayout';
	import {
		BULK_VOL_COLORS,
		BULK_VOL_RESIDUAL_PATTERNS,
		BULK_VOL_SCALE_PRESETS,
		DEFAULT_BULK_VOL_SCALE,
		buildBulkVolumeTraces,
		computeBulkVolumeSeries,
		lookupBulkVolumeAtIndex,
		type BulkVolScaleMax
	} from '$lib/utils/bulkVolumes';
	import {
		fpt,
		FPT_FLUID_COLORS,
		type FptPhase,
		type FptResult
	} from '$lib/state/fpt.svelte';
	import {
		buildFptContactPlotItems,
		buildFptTrackPlotItems,
		computeFptTrackXRange,
		hasFptOverlayDataInActiveFilter,
		hasWellPressureTestInActiveFilter,
		isFptContactInActiveFilter,
		lookupFptAtCursorDepth,
		type FptOverlayScope,
		type FptTrackMode
	} from '$lib/utils/fptLogTrack';
	import {
		computeHaworthGasAnalysis,
		extractCurveUnitsFromHeader,
		HAWORTH_CLASSES,
		resolveMudGasCurves
	} from '$lib/utils/mudGas';
	import {
		buildMudGasTrackPlotItems,
		lookupMudGasAtCursorDepth,
		type MudGasTrackMode
	} from '$lib/utils/mudGasLogTrack';
	import { ArrowLeft, ArrowRight, RotateCcw } from '@lucide/svelte';
	import {
		computeLocatePointRange,
		computePanRange,
		computeZoomIntervalRange,
		popZoomBack,
		popZoomForward,
		pushZoomHistory,
		rangesNearlyEqual,
		type DepthIndexKind,
		type ZoomHistoryState
	} from '$lib/utils/depthNavigation';
	import WellPlotExportPanel from './WellPlotExportPanel.svelte';
	import WellPlotLayersPanel from './WellPlotLayersPanel.svelte';
	import {
		DEFAULT_LAYER_VALUES,
		PINNED_LAYERS_STORAGE_KEY,
		WELL_PLOT_PRESETS,
		getContextLayerIds,
		parsePinnedLayers,
		togglePinnedLayer,
		type WellPlotLayerId,
		type WellPlotPresetId
	} from '$lib/utils/wellPlotLayers';
	import quickPpLogo from '$lib/assets/logo.png';
	import { authState } from '$lib/state/auth.svelte';
	import {
		DUAL_DEPTH_WIDTH,
		PERF_COLUMN_WIDTH,
		PLOT_MARGIN,
		SINGLE_DEPTH_WIDTH,
		STATIC_EXPORT_WIDTH,
		ZONE_COLUMN_WIDTH,
		blockToImage,
		buildExportHeaderBlock,
		buildGutterDecor,
		buildHtmlDepthAxis,
		buildInteractiveHtml,
		collectPageCss,
		composeStaticPng,
		composeStaticSvg,
		computePerfColumnLayout,
		computePrintTypographyScale,
		computeStaticSize,
		computeZoneColumnLayout,
		computeZoneColumnWidthForLabels,
		downloadBlob,
		logoToDataUrl,
		makeStepTickFn,
		measureBlock,
		sanitizeFilename,
		scaleDepthStep,
		serializeBlockToSvgGroup,
		simplifyDepthPairs,
		type ExportRequest,
		type PlotPerfItem,
		type PlotZoneItem
	} from '$lib/utils/wellPlotExport';
	import type { DepthTickFn } from '$lib/utils/wellPlotExport';

	let plotContainer = $state<HTMLDivElement | null>(null);
	let PlotlyLib: any = $state(null);
	let plotReady = $state(false);
	function formatLogDepth(value: number | null | undefined, decimals = 1): string {
		if (value === null || value === undefined || !Number.isFinite(value)) return '—';
		return `${depthFromMeters(value, depthDisplay.unit).toFixed(decimals)}${depthDisplay.unit}`;
	}

	function updateDepthTicks(range: [number, number]) {
		if (!plotContainer || !PlotlyLib || depthDisplay.unit !== 'ft') return;
		const { tickvals, ticktext } = depthAxisTicks(range, depthDisplay.unit);
		PlotlyLib.relayout(plotContainer, {
			'yaxis.tickvals': tickvals,
			'yaxis.ticktext': ticktext
		});
	}

	function updateFptAxisRange(range: [number, number]) {
		if (!plotContainer || !PlotlyLib || !fptTrackVisible || !fptOverlayResult) return;
		const nextX = computeFptTrackXRange(
			fptOverlayResult,
			fptTrackMode,
			range,
			effectiveDepthIndex,
			mdToTvdss,
			tvdssToMd,
			fptOverlayScope === 'well' ? workbench.wellId : null
		);
		PlotlyLib.relayout(plotContainer, {
			'xaxis9.range': nextX
		});
	}
	// Depth index mode ('MD' vs 'TVDSS') and dual-depth track display
	let depthIndex = $state<'MD' | 'TVDSS'>('MD');
	let showTvdssTrack = $state(true);

	function getWellTvdssArray(): (number | null)[] | undefined {
		return (
			wellData.curves['TVDSS'] ??
			wellData.curves['TVD'] ??
			wellData.curves['DEPT_TVD'] ??
			wellData.curves['DEPTH_TVD']
		);
	}

	// Precomputed monotonic (MD, TVDSS) mapping pairs for robust interpolation & linear extrapolation
	let depthMappingPairs = $derived.by(() => {
		const deptArr = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'];
		const tvdssArr = getWellTvdssArray();
		if (!deptArr || !tvdssArr || deptArr.length === 0 || tvdssArr.length === 0) {
			return {
				byMd: [] as { md: number; tvdss: number }[],
				byTvdss: [] as { md: number; tvdss: number }[]
			};
		}
		const pairs: Array<{ md: number; tvdss: number }> = [];
		const limit = Math.min(deptArr.length, tvdssArr.length);
		for (let i = 0; i < limit; i++) {
			const m = deptArr[i];
			const z = tvdssArr[i];
			if (
				typeof m === 'number' &&
				Number.isFinite(m) &&
				typeof z === 'number' &&
				Number.isFinite(z)
			) {
				pairs.push({ md: m, tvdss: z });
			}
		}
		if (pairs.length === 0) {
			return { byMd: [], byTvdss: [] };
		}
		const byMd = [...pairs].sort((a, b) => a.md - b.md);
		const byTvdss = [...pairs].sort((a, b) => a.tvdss - b.tvdss);
		return { byMd, byTvdss };
	});

	// Convert TVDSS depth to MD depth with monotonic interpolation & linear extrapolation
	function tvdssToMd(tvdss: number): number {
		if (!Number.isFinite(tvdss)) return tvdss;
		const { byTvdss } = depthMappingPairs;
		if (byTvdss.length === 0) return tvdss;
		if (byTvdss.length === 1) {
			return tvdss + (byTvdss[0].md - byTvdss[0].tvdss);
		}
		// Extrapolate shallow
		if (tvdss <= byTvdss[0].tvdss) {
			const p0 = byTvdss[0];
			const p1 = byTvdss[1];
			const dZ = p1.tvdss - p0.tvdss;
			const slope = Math.abs(dZ) > 1e-4 ? (p1.md - p0.md) / dZ : 1.0;
			return p0.md + (tvdss - p0.tvdss) * slope;
		}
		// Extrapolate deep
		const lastIdx = byTvdss.length - 1;
		if (tvdss >= byTvdss[lastIdx].tvdss) {
			const p0 = byTvdss[lastIdx - 1];
			const p1 = byTvdss[lastIdx];
			const dZ = p1.tvdss - p0.tvdss;
			const slope = Math.abs(dZ) > 1e-4 ? (p1.md - p0.md) / dZ : 1.0;
			return p1.md + (tvdss - p1.tvdss) * slope;
		}
		// Binary search in between
		let lo = 0;
		let hi = byTvdss.length - 1;
		while (lo <= hi) {
			const mid = (lo + hi) >> 1;
			if (byTvdss[mid].tvdss < tvdss) lo = mid + 1;
			else hi = mid - 1;
		}
		const i0 = Math.max(0, lo - 1);
		const i1 = Math.min(byTvdss.length - 1, i0 + 1);
		const p0 = byTvdss[i0];
		const p1 = byTvdss[i1];
		const dZ = p1.tvdss - p0.tvdss;
		const frac = Math.abs(dZ) > 1e-4 ? (tvdss - p0.tvdss) / dZ : 0.0;
		return p0.md + frac * (p1.md - p0.md);
	}

	function mdToTvdss(md: number): number {
		if (!Number.isFinite(md)) return md;
		const { byMd } = depthMappingPairs;
		if (byMd.length === 0) return md;
		if (byMd.length === 1) {
			return md - (byMd[0].md - byMd[0].tvdss);
		}
		// Extrapolate shallow
		if (md <= byMd[0].md) {
			const p0 = byMd[0];
			const p1 = byMd[1];
			const dMd = p1.md - p0.md;
			const slope = Math.abs(dMd) > 1e-4 ? (p1.tvdss - p0.tvdss) / dMd : 1.0;
			return p0.tvdss + (md - p0.md) * slope;
		}
		// Extrapolate deep
		const lastIdx = byMd.length - 1;
		if (md >= byMd[lastIdx].md) {
			const p0 = byMd[lastIdx - 1];
			const p1 = byMd[lastIdx];
			const dMd = p1.md - p0.md;
			const slope = Math.abs(dMd) > 1e-4 ? (p1.tvdss - p0.tvdss) / dMd : 1.0;
			return p1.tvdss + (md - p1.md) * slope;
		}
		// Binary search in between
		let lo = 0;
		let hi = byMd.length - 1;
		while (lo <= hi) {
			const mid = (lo + hi) >> 1;
			if (byMd[mid].md < md) lo = mid + 1;
			else hi = mid - 1;
		}
		const i0 = Math.max(0, lo - 1);
		const i1 = Math.min(byMd.length - 1, i0 + 1);
		const p0 = byMd[i0];
		const p1 = byMd[i1];
		const dMd = p1.md - p0.md;
		const frac = Math.abs(dMd) > 1e-4 ? (md - p0.md) / dMd : 0.0;
		return p0.tvdss + frac * (p1.tvdss - p0.tvdss);
	}

	let hasTvdss = $derived.by(() => {
		const tvdss = getWellTvdssArray();
		return Boolean(
			tvdss &&
			tvdss.some((v) => typeof v === 'number' && Number.isFinite(v) && (v > 0 || v < 0))
		);
	});

	let effectiveDepthIndex = $derived<'MD' | 'TVDSS'>(
		depthIndex === 'TVDSS' && hasTvdss ? 'TVDSS' : 'MD'
	);

	let activeMdSpans = $derived.by(() =>
		buildActiveDepthSpans(wellData.deptCurve, wellData.visibleIndices)
	);
	let activeTvdssSpans = $derived.by<Array<[number, number]>>(() =>
		activeMdSpans.map(([lo, hi]) => {
			const t0 = mdToTvdss(lo);
			const t1 = mdToTvdss(hi);
			return [Math.min(t0, t1), Math.max(t0, t1)];
		})
	);
	function isIntervalActive(topDepth: number, bottomDepth: number): boolean {
		return isIntervalInActiveFilter(topDepth, bottomDepth, {
			hasActiveFilter: wellData.hasActiveFilter,
			isDepthInActiveFilter: (d) => wellData.isDepthInActiveFilter(d),
			activeMdSpans
		});
	}

	let showDualDepth = $derived(hasTvdss && showTvdssTrack);
	let showZoneColumn = $derived(wellData.tops.length > 0);
	let activePerforations = $derived(
		wellData.perforations.filter(
			(p) =>
				Number.isFinite(p.top) &&
				Number.isFinite(p.bottom) &&
				isIntervalActive(p.top, p.bottom)
		)
	);
	let showPerfColumn = $derived(activePerforations.length > 0);
	let depthTrackWidth = $derived(showDualDepth ? DUAL_DEPTH_WIDTH : SINGLE_DEPTH_WIDTH);
	let zoneTrackWidth = $derived(showZoneColumn ? ZONE_COLUMN_WIDTH : 0);
	let perfTrackWidth = $derived(showPerfColumn ? PERF_COLUMN_WIDTH : 0);
	let depthGutterWidth = $derived(depthTrackWidth + zoneTrackWidth + perfTrackWidth);

	// Track actual Plotly plot area left/right/height insets for pixel-accurate header & overlay alignment
	let plotAreaLeft = $state(SINGLE_DEPTH_WIDTH);
	let plotAreaRight = $state(8);
	let plotAreaHeight = $state(600);

	$effect(() => {
		plotAreaLeft = depthGutterWidth;
	});

	function syncPlotBounds() {
		if (!plotContainer) return;
		const fullLayout = (plotContainer as any)._fullLayout;
		const size = fullLayout?._size;
		if (size && typeof size.l === 'number' && typeof size.w === 'number') {
			plotAreaLeft = size.l;
			plotAreaRight = Math.max(0, plotContainer.clientWidth - (size.l + size.w));
			if (typeof size.h === 'number' && size.h > 0) {
				plotAreaHeight = size.h;
			}
		} else {
			plotAreaLeft = depthGutterWidth;
			if (plotContainer.clientHeight > 0) {
				plotAreaHeight = Math.max(
					100,
					plotContainer.clientHeight - PLOT_MARGIN.t - PLOT_MARGIN.b
				);
			}
		}
	}

	$effect(() => {
		if (!browser || !plotContainer) return;
		let rafId = 0;
		const ro = new ResizeObserver(() => {
			cancelAnimationFrame(rafId);
			rafId = requestAnimationFrame(() => {
				if (!plotContainer) return;
				if (PlotlyLib && (plotContainer as any)._fullLayout) {
					PlotlyLib.Plots.resize(plotContainer)
						.then(syncPlotBounds)
						.catch(syncPlotBounds);
				} else {
					syncPlotBounds();
				}
			});
		});
		ro.observe(plotContainer);
		return () => {
			cancelAnimationFrame(rafId);
			ro.disconnect();
		};
	});

	// Track visibility toggles
	let showTsOverlay = $state(true);
	let showDtc = $state(true);
	let showSpectralGr = $state(true);
	let showSp = $state(true);
	let showToc = $state(true);
	let showFluidInPore = $state(true);
	let showEnvCorrections = $state(true);
	let showHcCorrection = $state(true);
	let showLogBlocking = $state(true);
	let showMobility = $state(true);
	let showFptTrack = $state(true);
	let fptTrackMode = $state<FptTrackMode>('excess');
	let fptOverlayScope = $state<FptOverlayScope>('well');
	let showFptContacts = $state(true);
	let fptOverlayResult = $state<FptResult | null>(null);
	let fptOverlayLoading = $state(false);

	let fptActiveFilterOpts = $derived({
		hasActiveFilter: wellData.hasActiveFilter,
		selectedZones: workbench.selectedZones,
		hasDepthFilter: Boolean(workbench.depthFilter),
		isDepthInActiveFilter: (md: number) => wellData.isDepthInActiveFilter(md),
		activeTvdssSpans,
		tvdssToMd
	});
	let otherWellsHaveFpt = $derived(
		projectData.wells.some(
			(w: any) =>
				w?.name !== workbench.wellId &&
				Number(w?.pressure_test_count ?? w?.pressure_tests_count ?? 0) > 0
		)
	);
	let hasWellFptInActiveZone = $derived(
		hasWellPressureTestInActiveFilter(wellData.pressureTests, fptActiveFilterOpts)
	);
	let fptOverlayPresence = $derived(
		hasFptOverlayDataInActiveFilter(fptOverlayResult, {
			...fptActiveFilterOpts,
			scope: fptOverlayScope,
			activeWellName: workbench.wellId
		})
	);
	let hasFptInActiveZone = $derived(
		fptOverlayScope === 'field'
			? hasWellFptInActiveZone || fptOverlayPresence.hasStations
			: hasWellFptInActiveZone
	);
	let hasFptContactsInActiveZone = $derived(fptOverlayPresence.hasContacts);
	let fptTrackVisible = $derived(showFptTrack && hasFptInActiveZone);

	// Conditional Mud Gas (Haworth 1985) track beside Saturation (auto-shown when C1-C3 logs or PDF peaks exist in the active zone)
	let showMudGasTrack = $state(true);
	let mudGasTrackMode = $state<MudGasTrackMode>('flag');
	let mudGasCurveUnits = $derived.by(() => extractCurveUnitsFromHeader(wellData.header));
	let mudGasDetection = $derived.by(() =>
		resolveMudGasCurves(wellData.curves, mudGasCurveUnits)
	);
	let mudGasAnalysis = $derived.by(() => {
		if (!mudGasDetection.available) return null;
		return computeHaworthGasAnalysis(wellData.curves, wellData.visibleIndices, {
			minTotalGas: workbench.saturationParams.mudGasMinTotal ?? 0,
			curveUnits: mudGasCurveUnits
		});
	});
	let activeMudGasPeaks = $derived(
		(wellData.mudGasPeaks || []).filter((p) => {
			if (!Number.isFinite(p.depth) || p.c1 == null || p.c2 == null || p.c3 == null) {
				return false;
			}
			const bot =
				p.depth_bottom != null &&
				Number.isFinite(Number(p.depth_bottom)) &&
				Number(p.depth_bottom) > p.depth
					? Number(p.depth_bottom)
					: p.depth;
			return isIntervalActive(p.depth, bot);
		})
	);
	let hasContinuousMudGas = $derived(Boolean(mudGasAnalysis && mudGasAnalysis.validSamples > 0));
	let hasAncillaryMudGasPeaks = $derived(activeMudGasPeaks.length > 0);
	let hasAnyMudGas = $derived(hasContinuousMudGas || hasAncillaryMudGasPeaks);
	let mudGasTrackVisible = $derived(showMudGasTrack && hasAnyMudGas);
	let hasObmHoleSection = $derived(
		(wellData.holeSections || []).some((sec) => {
			const mt = String(sec.mud_type ?? '').trim().toUpperCase();
			if (mt !== 'OBM' && mt !== 'SBM') return false;
			if (Number.isFinite(sec.top) && Number.isFinite(sec.bottom)) {
				return isIntervalActive(sec.top, sec.bottom);
			}
			return true;
		})
	);

	// Conditional Bulk Volumes track (last rightmost track, 0 -> scaleMax v/v)
	let showBulkVolTrack = $state(true);
	let bulkVolScaleMax = $state<BulkVolScaleMax>(DEFAULT_BULK_VOL_SCALE);
	let showSxo = $state(true);
	// Generic per-curve visibility toggles driven by clickable track-header legend chips
	let hiddenCurves = $state<Record<string, boolean>>({});
	let showSwirrCurve = $derived(!hiddenCurves['SWIRR']);
	let showSwChooCurve = $derived(!hiddenCurves['SW_CHOO']);
	// Paired toggle for badhole-reconstructed RHOB_DEN_CORR/SYN and NPHI_NEU_CORR/SYN on Track 3
	let showBadholeRecon = $derived(!hiddenCurves['DEN_NEU_CORR']);

	function toggleCurveVisibility(key: string) {
		hiddenCurves = {
			...hiddenCurves,
			[key]: !hiddenCurves[key]
		};
	}

	function cycleBulkVolScale() {
		const idx = BULK_VOL_SCALE_PRESETS.indexOf(bulkVolScaleMax);
		bulkVolScaleMax = BULK_VOL_SCALE_PRESETS[(idx + 1) % BULK_VOL_SCALE_PRESETS.length];
	}

	let activeModelSat = $derived(satCurvesForMethod(workbench.saturationParams.method));

	let bulkVolumeAnalysis = $derived.by(() => {
		const curves = wellData.curves;
		const vis = wellData.visibleIndices;
		const pickVis = (mnem: string): (number | null)[] => {
			const arr = curves[mnem];
			if (!arr || arr.length === 0) return [];
			return vis.map((idx) => {
				const v = arr[idx];
				return typeof v === 'number' && Number.isFinite(v) ? v : null;
			});
		};
		const pickStrVis = (mnem: string): (string | null)[] => {
			const arr = curves[mnem] as unknown[] | undefined;
			if (!arr || arr.length === 0) return [];
			return vis.map((idx) => {
				const v = arr[idx];
				return typeof v === 'string' && v.trim() ? v : null;
			});
		};
		const deptArr = curves['DEPT'] ?? curves['DEPTH'] ?? [];
		const depthsVis = vis.map((idx) => {
			const v = deptArr[idx];
			return typeof v === 'number' && Number.isFinite(v) ? v : null;
		});
		const headerMud =
			(wellData.header as Record<string, any> | null | undefined)?.mud_type ?? null;
		return computeBulkVolumeSeries({
			depths: depthsVis,
			phit: pickVis('PHIT'),
			phie: pickVis('PHIE'),
			swt: pickVis('SWT'),
			swe: pickVis('SWE'),
			cbw: pickVis('CBW'),
			bvwe: pickVis('BVWE'),
			bvhRes: pickVis('BVH_RES'),
			bvhMov: pickVis('BVH_MOV'),
			sxot: pickVis('SXOT'),
			sxoTier: pickVis('SXO_TIER'),
			sxoEst: pickVis('SXO_EST'),
			gasFlag: pickVis('GAS_FLAG'),
			oilFlag: pickVis('OIL_FLAG'),
			uncFlag: pickVis('UNC_FLAG'),
			hcFlag: pickVis('HC_FLAG'),
			fluidType: pickStrVis('FLUID_TYPE'),
			sourceRockFlag: pickVis('SOURCE_ROCK_FLAG'),
			coalFlag: pickVis('COAL_FLAG'),
			vgas: pickVis('VGAS'),
			voil: pickVis('VOIL'),
			vunc: pickVis('VUNC'),
			swirr: !showSwirrCurve
				? []
				: pickVis('SWIRR').some((v) => v !== null)
					? pickVis('SWIRR')
					: pickVis('SWIRR_BUCKLES'),
			swirrBasis: activeModelSat.basis,
			holeSections: wellData.holeSections,
			headerMudType: typeof headerMud === 'string' ? headerMud : null
		});
	});
	let hasBulkVolData = $derived(bulkVolumeAnalysis.hasValidData);
	let bulkVolTrackVisible = $derived(showBulkVolTrack && hasBulkVolData);
	let showRockFlagTrack = $state(true);
	let rockFlagTrackVisible = $derived(showRockFlagTrack);

	let trackLayout = $derived(
		getTrackLayout(
			fptTrackVisible,
			mudGasTrackVisible,
			bulkVolTrackVisible,
			rockFlagTrackVisible
		)
	);
	let minCanvasWidthPx = $derived(
		plotAreaLeft + plotAreaRight + computeMinTracksWidthPx(trackLayout)
	);
	let recommendedExportWidth = $derived(
		computeRecommendedExportWidth(trackLayout, STATIC_EXPORT_WIDTH)
	);

	let fptOverlaySeq = 0;
	$effect(() => {
		const pid = workbench.projectId;
		const wellId = workbench.wellId;
		const ptCount = wellData.pressureTests.length;
		const otherHasFpt = otherWellsHaveFpt;
		const du = depthDisplay.unit;
		const scope = fptOverlayScope;
		const rev = fpt.overlayRevision;
		const _modParams = projectData.projectModuleParams;
		const enabled = showFptTrack || showFptContacts;
		const hasSource = scope === 'well' ? ptCount > 0 : ptCount > 0 || otherHasFpt;
		void rev;
		void _modParams;

		if (!pid || !enabled || !hasSource) {
			fptOverlaySeq++;
			fptOverlayResult = null;
			fptOverlayLoading = false;
			return;
		}
		const seq = ++fptOverlaySeq;
		fptOverlayLoading = true;
		untrack(() => {
			void fpt.fetchOverlayAnalysis(wellId, scope, du).then((res) => {
				if (seq !== fptOverlaySeq) return;
				fptOverlayResult = res;
				fptOverlayLoading = false;
			});
		});
	});

	let fptXRangeDisplay = $derived.by<[number, number]>(() => {
		if (!fptOverlayResult) {
			return fptTrackMode === 'excess' ? [-100, 100] : [0, 5000];
		}
		return computeFptTrackXRange(
			fptOverlayResult,
			fptTrackMode,
			yRange,
			effectiveDepthIndex,
			mdToTvdss,
			tvdssToMd,
			fptOverlayScope === 'well' ? workbench.wellId : null
		);
	});
	let rhobScale = $state<RhobScalePreset>('standard');
	let activeRhobScale = $derived(RHOB_SCALES[rhobScale]);
	function toggleRhobScale() {
		rhobScale = rhobScale === 'standard' ? 'unconsolidated' : 'standard';
	}
	let showInspectionLine = $state(false);
	let isInspectionLocked = $state(false);
	let lockedDepth = $state<number | null>(null);
	// Declared before its first use (currentDepthOverride) so SSR does not hit the TDZ
	let activeInspectionDepth = $derived(
		isInspectionLocked && lockedDepth !== null ? lockedDepth : workbench.cursorDepth
	);
	let isPointerOverPlot = $state(false);

	function toggleInspectionLock() {
		if (!showInspectionLine) return;
		isInspectionLocked = !isInspectionLocked;
		if (isInspectionLocked) {
			lockedDepth = workbench.cursorDepth;
		} else {
			lockedDepth = null;
		}
	}

	function unlockInspection() {
		isInspectionLocked = false;
		lockedDepth = null;
	}

	$effect(() => {
		if (isInspectionLocked && lockedDepth !== null) {
			if (workbench.cursorDepth !== lockedDepth) {
				workbench.cursorDepth = lockedDepth;
			}
		}
	});

	let activeOverridesCount = $derived(
		workbench.saturationParams.bypassManualOverrides
			? 0
			: (workbench.saturationParams.manualOverrides ?? []).filter(
					(o) => o.enabled !== false && Number.isFinite(o.top) && Number.isFinite(o.bottom)
				).length
	);
	let hasActiveOverrides = $derived(activeOverridesCount > 0);

	let activeLithoOverridesCount = $derived(
		workbench.lithoParams.bypassManualOverrides
			? 0
			: (workbench.lithoParams.manualOverrides ?? []).filter(
					(o) => o.enabled !== false && Number.isFinite(o.top) && Number.isFinite(o.bottom)
				).length
	);
	let hasActiveLithoOverrides = $derived(activeLithoOverridesCount > 0);

	let currentDepthOverride = $derived.by(() =>
		findActiveOverrideAtDepth(
			workbench.saturationParams.manualOverrides,
			activeInspectionDepth,
			workbench.saturationParams.bypassManualOverrides
		)
	);

	let currentDepthLithoOverride = $derived.by(() =>
		findActiveOverrideAtDepth(
			workbench.lithoParams.manualOverrides,
			activeInspectionDepth,
			workbench.lithoParams.bypassManualOverrides
		)
	);

	const DTC_ALIASES = ['DTC', 'DT', 'DTCO', 'AC', 'DT4P'] as const;
	const RT_ALIASES = [
		'RT',
		'RD',
		'RDEP',
		'RDEEP',
		'LLD',
		'RILD',
		'ILD',
		'AT90',
		'AF90',
		'AHT90',
		'HRLT',
		'HRLD',
		'RESD',
		'RLA5'
	] as const;
	const RM_ALIASES = [
		'RM',
		'RMED',
		'RILM',
		'ILM',
		'LLM',
		'LL8',
		'M2R6',
		'AT60',
		'AT30',
		'AHT60',
		'AHT30',
		'RLA3',
		'RLA4',
		'RESM'
	] as const;
	const RS_ALIASES = [
		'RS',
		'RSHAL',
		'RSHA',
		'LLS',
		'SFL',
		'RLL3',
		'RLA1',
		'AT10',
		'AHT10',
		'AT20',
		'AHT20',
		'RESS'
	] as const;
	const RXO_ALIASES = ['RXO', 'RXOZ', 'MSFL', 'RMLL', 'MLL', 'MCFL', 'MICRO', 'RFOC'] as const;
	const PEF_ALIASES = ['PEF', 'PE', 'PEFZ', 'PEFA'] as const;
	const DRHO_ALIASES = ['DRHO', 'HDRA', 'DCOR', 'RHOC'] as const;

	function hasCurveData(
		aliases: readonly string[],
		predicate?: (v: number) => boolean
	): boolean {
		return hasCurveDataInIndices(
			wellData.curves,
			aliases,
			wellData.visibleIndices,
			wellData.hasActiveFilter,
			predicate
		);
	}

	let hasCali = $derived(hasCurveData(['CALI']));
	let hasBs = $derived(hasCurveData(['BS']));
	let hasBadhole = $derived(hasCurveData(['BADHOLE', 'BAD_HOLE', 'BAD_HOLE_FLAG'], (v) => v >= 0.5));
	let hasGr = $derived(hasCurveData(['GR']));
	let hasRt = $derived(hasCurveData(RT_ALIASES, (v) => v > 0));
	let hasRm = $derived(hasCurveData(RM_ALIASES, (v) => v > 0));
	let hasRs = $derived(hasCurveData(RS_ALIASES, (v) => v > 0));
	let hasRxo = $derived(hasCurveData(RXO_ALIASES, (v) => v > 0));
	let hasRxoEst = $derived(hasCurveData(['RXO_EST'], (v) => v > 0));
	let hasRtMod = $derived(hasCurveData(['RT_MOD'], (v) => v > 0));
	let hasRsandTs = $derived(hasCurveData(['RSAND_TS'], (v) => v > 0));
	let hasRhob = $derived(hasCurveData(['RHOB']));
	let hasNphi = $derived(hasCurveData(['NPHI']));
	let hasDtc = $derived(hasCurveData(DTC_ALIASES, (v) => v > 0));
	let hasPef = $derived(hasCurveData(PEF_ALIASES, (v) => v >= 0));
	let hasDrho = $derived(hasCurveData(DRHO_ALIASES));
	let hasRhobDenCorr = $derived(
		hasCurveData(['RHOB_DEN_CORR']) && hasCurveData(['DEN_CORR_FLAG'], (v) => v >= 0.5)
	);
	let hasRhobSyn = $derived(hasRhobDenCorr && hasCurveData(['RHOB_SYN']));
	let hasNphiNeuCorr = $derived(
		hasCurveData(['NPHI_NEU_CORR']) && hasCurveData(['NEU_CORR_FLAG'], (v) => v >= 0.5)
	);
	let hasNphiSyn = $derived(hasNphiNeuCorr && hasCurveData(['NPHI_SYN']));
	let hasPhie = $derived(hasCurveData(['PHIE']));
	let hasCorePor = $derived(
		hasCurveData(['CPORE', 'CORE_PORO'], (v) => v > 0) ||
			wellData.coreSamples.some((s) => {
				const rawD = Number(s.depth ?? s.DEPTH);
				if (!Number.isFinite(rawD) || !wellData.isDepthInActiveFilter(rawD)) return false;
				const p = Number(s.porosity ?? s.CPORE ?? s.poro);
				return Number.isFinite(p) && p > 0;
			})
	);
	let hasPermTrans = $derived(hasCurveData(['PERM_TRANS'], (v) => v > 0));
	let hasCorePerm = $derived(
		hasCurveData(['CPERM', 'CORE_PERM'], (v) => v > 0) ||
			wellData.coreSamples.some((s) => {
				const rawD = Number(s.depth ?? s.DEPTH);
				if (!Number.isFinite(rawD) || !wellData.isDepthInActiveFilter(rawD)) return false;
				const k = Number(s.permeability ?? s.CPERM ?? s.perm);
				return Number.isFinite(k) && k > 0;
			})
	);

	const POTA_ALIASES = [
		'POTA',
		'POTA.',
		'HFKO',
		'HFKO.',
		'POT',
		'POT.',
		'K',
		'K.',
		'POTA_NORM'
	] as const;
	const THOR_ALIASES = ['THOR', 'THOR.', 'HTHO', 'HTHO.', 'TH', 'TH.', 'THO'] as const;
	const URAN_ALIASES = ['URAN', 'URAN.', 'HURA', 'HURA.', 'U', 'U.', 'URA'] as const;

	let hasPota = $derived.by(() => {
		if (hasCurveData(POTA_ALIASES, (v) => v > 0)) return true;
		for (const key of Object.keys(wellData.curves)) {
			const clean = key.toUpperCase().replace(/\.+$/, '').trim();
			if (clean === 'POTA' || clean === 'HFKO' || clean === 'POT' || clean === 'K') {
				if (hasCurveData([key], (v) => v > 0)) return true;
			}
		}
		return false;
	});

	let hasThor = $derived(hasCurveData(THOR_ALIASES, (v) => v > 0));
	let hasUran = $derived(hasCurveData(URAN_ALIASES, (v) => v > 0));
	let hasCgr = $derived(hasCurveData(['CGR'], (v) => v > 0));

	let hasSpectralGr = $derived(hasPota || hasThor || hasUran || hasCgr);
	const SP_ALIASES = ['SP_NORM', 'SP', 'SSP'] as const;
	let spCurveKey = $derived.by<string | null>(() => {
		for (const mnem of SP_ALIASES) {
			if (hasCurveData([mnem])) {
				return mnem;
			}
		}
		return null;
	});
	let hasSp = $derived(spCurveKey !== null);
	let spTrackRange = $derived.by<{ min: number; max: number }>(() => {
		if (!spCurveKey) return { min: -160, max: 40 };
		const arr = wellData.curves[spCurveKey];
		if (!arr || arr.length === 0) return { min: -160, max: 40 };
		const vis = wellData.visibleIndices;
		const vals: number[] = [];
		if (vis.length > 0) {
			for (const i of vis) {
				const v = arr[i];
				if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
			}
		} else {
			for (const v of arr) {
				if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
			}
		}
		if (vals.length === 0) return { min: -160, max: 40 };
		vals.sort((a, b) => a - b);
		const p01 = vals[Math.floor((vals.length - 1) * 0.01)];
		const p99 = vals[Math.floor((vals.length - 1) * 0.99)];
		const span = Math.max(100, (p99 - p01) * 1.25);
		const mid = 0.5 * (p01 + p99);
		const rLo = Math.floor((mid - 0.5 * span) / 20) * 20;
		const rHi = Math.ceil((mid + 0.5 * span) / 20) * 20;
		return rHi > rLo ? { min: rLo, max: rHi } : { min: -160, max: 40 };
	});
	let hasToc = $derived(hasCurveData(['TOC']));
	let hasDeltaLogR = $derived(hasCurveData(['DELTA_LOG_R']));
	let hasTocCurves = $derived(hasToc || hasDeltaLogR);
	let hasActiveModelSw = $derived(hasCurveData([activeModelSat.sw]));
	let hasSwirr = $derived(hasCurveData(['SWIRR', 'SWIRR_BUCKLES']));
	let hasShf = $derived(hasCurveData(['SHF', 'SW_SHF']));
	let hasSwChoo = $derived(hasCurveData(['SW_CHOO']));
	let activeSxoMnem = $derived(
		activeModelSat.basis === 'effective' && hasCurveData(['SXOE'])
			? 'SXOE'
			: hasCurveData(['SXOT'])
				? 'SXOT'
				: hasCurveData(['SXO_EST'])
					? 'SXO_EST'
					: null
	);
	let hasSxoCurve = $derived(activeSxoMnem !== null && !hasObmHoleSection);
	let hasVoil = $derived(hasCurveData(['VOIL']));
	let hasVgas = $derived(hasCurveData(['VGAS']));
	let hasFluidCurves = $derived(
		hasVoil || hasVgas || hasCurveData(['SWT', activeModelSat.sw])
	);
	let hasPhitCurve = $derived(hasCurveData(['PHIT']));
	let hasFluidToggle = $derived(hasFluidCurves || hasPhitCurve);
	let poroHeaderLabels = $derived(
		[hasPhitCurve && 'PHIT', hasPhie && 'PHIE', hasCorePor && 'CORE'].filter(Boolean) as string[]
	);
	const ENV_CORRECTION_CURVES = [
		'GR_ENV_CORR',
		'RT_ENV_CORR',
		'NPHI_ENV_CORR',
		'RHOB_ENV_CORR'
	] as const;
	let hasEnvCorrections = $derived(hasCurveData(ENV_CORRECTION_CURVES));

	let trackHeaderHeight = $derived.by(() => {
		const track2Rows =
			(hasRt ? 1 : 0) +
			(hasRm ? 1 : 0) +
			(hasRs ? 1 : 0) +
			(hasRxo || (showEnvCorrections && hasRxoEst) ? 1 : 0) +
			1 +
			(showToc && hasDeltaLogR ? 1 : 0);
		const track3Rows =
			(hasRhob || hasRhobDenCorr ? 1 : 0) +
			(hasRhobDenCorr ? 1 : 0) +
			(hasNphi ? 1 : 0) +
			(hasNphiNeuCorr ? 1 : 0) +
			(hasDtc && showDtc ? 1 : 0) +
			(hasPef ? 1 : 0) +
			(hasDrho ? 1 : 0);
		const maxRows = Math.max(track2Rows, track3Rows);
		return Math.max(62, maxRows * 12 + 8);
	});

	let hasTsComputed = $derived(hasCurveData(['VSH_LAM', 'PHIT_SAND', 'VSH_STR']));

	const ENHANCED_CURVES = ['GR_ENH', 'NPHI_ENH', 'RHOB_ENH'] as const;
	let hasEnhancedLogs = $derived(hasCurveData(ENHANCED_CURVES));
	let showEnhancedOverlay = $state(true);
	let enhancedOverlayActive = $derived(hasEnhancedLogs && showEnhancedOverlay);

	const IMPUTED_CURVES = [
		'GR_IMP',
		'RHOB_IMP',
		'NPHI_IMP',
		'DTC_IMP',
		'DTS_IMP',
		'RT_IMP',
		'PEF_IMP'
	] as const;
	let hasImputedLogs = $derived(hasCurveData(IMPUTED_CURVES));
	let imputedOverlayActive = $derived(
		hasImputedLogs &&
			(workbench.imputationPreviewActive ||
				workbench.lithoParams.useImputedLogs ||
				workbench.singleWellStep === 'qaqc')
	);

	let hasHcCorrection = $derived(
		workbench.lithoParams.enableHcCorrection && hasCurveData(['NPHI_HC', 'RHOB_HC'])
	);
	let hcCorrectionActive = $derived(hasHcCorrection && showHcCorrection);

	let hasLogBlocking = $derived(
		hasCurveData(['PHIT_BLK', 'PHIE_BLK', `${activeModelSat.sw}_BLK`]) ||
			hasCurveData(['PERM_BLK'], (v) => v > 0)
	);
	let logBlockingActive = $derived(hasLogBlocking && showLogBlocking);

	let hasCpiUncertainty = $derived(
		hasCurveData([
			'PHIT_P10',
			'PHIT_P90',
			'PHIE_P10',
			'PHIE_P90',
			'SW_P10',
			'SW_P90',
			'SWE_P10',
			'SWE_P90',
			'PERM_P10',
			'PERM_P90'
		])
	);
	let cpiUncertaintyActive = $derived(hasCpiUncertainty && workbench.logShowUncertainty);

	let tsOverlayActive = $derived(
		workbench.tsParams.enabled && workbench.tsParams.showOverlay && showTsOverlay && hasTsComputed
	);
	let mobilityData = $derived.by(() =>
		buildMobilityPoints(wellData.pressureTests, (depth) =>
			wellData.isDepthInActiveFilter(depth)
		)
	);

	// Interactive dragging state for Formation Tops & Fluid Contacts
	let draggingMarker = $state<{
		kind: 'top' | 'contact';
		id: string;
		name: string;
		depth: number;
		plotDepth?: number;
	} | null>(null);

	let hasContactsInActiveZone = $derived(
		draggingMarker?.kind === 'contact' ||
			wellData.contacts.some((c) => {
				if (!Number.isFinite(c.depth)) return false;
				if (!wellData.hasActiveFilter) return true;
				if (activeTvdssSpans.length > 0) {
					return activeTvdssSpans.some(([lo, hi]) => c.depth >= lo && c.depth <= hi);
				}
				return wellData.isDepthInActiveFilter(tvdssToMd(c.depth));
			})
	);

	// User-pinnable quick toggles (persisted in localStorage) + categorized Layers popover bindings
	let pinnedLayers = $state<WellPlotLayerId[]>(
		browser ? parsePinnedLayers(window.localStorage.getItem(PINNED_LAYERS_STORAGE_KEY)) : []
	);

	function persistPinnedLayers(next: WellPlotLayerId[]) {
		pinnedLayers = next;
		if (browser) {
			try {
				window.localStorage.setItem(PINNED_LAYERS_STORAGE_KEY, JSON.stringify(next));
			} catch {
				// Ignore storage quota or privacy-mode errors
			}
		}
	}

	function handleTogglePin(id: WellPlotLayerId): { limitReached: boolean } {
		const res = togglePinnedLayer(pinnedLayers, id);
		if (!res.limitReached) {
			persistPinnedLayers(res.pinned);
		}
		return { limitReached: res.limitReached };
	}

	function handleClearPins() {
		persistPinnedLayers([]);
	}

	let hasCoreGhostData = $derived(
		wellData.getBaseCorePlugs().some(
			(p) =>
				Number.isFinite(p.raw_depth) &&
				wellData.isDepthInActiveFilter(p.raw_depth) &&
				((p.porosity !== null && Number.isFinite(p.porosity) && p.porosity > 0) ||
					(p.permeability !== null && Number.isFinite(p.permeability) && p.permeability > 0))
		)
	);

	let layerAvailable = $derived<Record<WellPlotLayerId, boolean>>({
		dualDepth: hasTvdss,
		fptTrack: hasFptInActiveZone || (fptOverlayScope === 'field' && fptOverlayLoading),
		rockFlagTrack: true,
		mudGasTrack: hasAnyMudGas,
		bulkVolTrack: hasBulkVolData,
		sp: hasSp,
		spectralGr: hasSpectralGr,
		dtc: hasDtc,
		fluidInPore: hasFluidToggle,
		toc: hasTocCurves,
		mobility: mobilityData.points.length > 0 || mobilityData.outsideRange > 0,
		sxo: hasSxoCurve || (hasBulkVolData && bulkVolumeAnalysis.provenance !== 'obm'),
		envCorr: hasEnvCorrections,
		hcCorr: hasHcCorrection,
		enhancedLogs: hasEnhancedLogs,
		logBlocking: hasLogBlocking,
		cpiUncertainty: hasCpiUncertainty,
		tsOverlay: workbench.tsParams.enabled && hasTsComputed,
		contacts: hasContactsInActiveZone,
		fptContacts: hasFptContactsInActiveZone,
		coreTies: wellData.coreTiePoints.length > 0 || workbench.coreTiePick.active,
		coreGhost: hasCoreGhostData
	});

	let layerValues = $derived<Record<WellPlotLayerId, boolean>>({
		dualDepth: showTvdssTrack,
		fptTrack: showFptTrack,
		rockFlagTrack: showRockFlagTrack,
		mudGasTrack: showMudGasTrack,
		bulkVolTrack: showBulkVolTrack,
		sp: showSp,
		spectralGr: showSpectralGr,
		dtc: showDtc,
		fluidInPore: showFluidInPore,
		toc: showToc,
		mobility: showMobility,
		sxo: showSxo,
		envCorr: showEnvCorrections,
		hcCorr: showHcCorrection,
		enhancedLogs: showEnhancedOverlay,
		logBlocking: showLogBlocking,
		cpiUncertainty: workbench.logShowUncertainty,
		tsOverlay: showTsOverlay && workbench.tsParams.showOverlay,
		contacts: workbench.logShowContacts,
		fptContacts: showFptContacts,
		coreTies: workbench.coreTiePick.showTieOverlay || workbench.coreTiePick.active,
		coreGhost: workbench.coreTiePick.showUnshiftedGhost
	});

	let contextLayerIds = $derived(
		getContextLayerIds(workbench.scope, workbench.singleWellStep, workbench.multiWellStep)
	);

	function setPlotLayer(id: WellPlotLayerId, next: boolean) {
		switch (id) {
			case 'dualDepth':
				showTvdssTrack = next;
				break;
			case 'fptTrack':
				showFptTrack = next;
				break;
			case 'rockFlagTrack':
				showRockFlagTrack = next;
				break;
			case 'mudGasTrack':
				showMudGasTrack = next;
				break;
			case 'bulkVolTrack':
				showBulkVolTrack = next;
				break;
			case 'sp':
				showSp = next;
				break;
			case 'spectralGr':
				showSpectralGr = next;
				break;
			case 'dtc':
				showDtc = next;
				break;
			case 'fluidInPore':
				showFluidInPore = next;
				break;
			case 'toc':
				showToc = next;
				break;
			case 'mobility':
				showMobility = next;
				break;
			case 'sxo':
				showSxo = next;
				break;
			case 'envCorr':
				showEnvCorrections = next;
				break;
			case 'hcCorr':
				showHcCorrection = next;
				break;
			case 'enhancedLogs':
				showEnhancedOverlay = next;
				break;
			case 'logBlocking':
				showLogBlocking = next;
				break;
			case 'cpiUncertainty':
				workbench.logShowUncertainty = next;
				break;
			case 'tsOverlay':
				showTsOverlay = next;
				workbench.tsParams.showOverlay = next;
				break;
			case 'contacts':
				workbench.logShowContacts = next;
				break;
			case 'fptContacts':
				showFptContacts = next;
				break;
			case 'coreTies':
				if (!next && workbench.coreTiePick.active) {
					workbench.cancelCoreTiePick();
				}
				workbench.coreTiePick = {
					...workbench.coreTiePick,
					showTieOverlay: next
				};
				break;
			case 'coreGhost':
				workbench.coreTiePick = {
					...workbench.coreTiePick,
					showUnshiftedGhost: next
				};
				break;
		}
	}

	function togglePlotLayer(id: WellPlotLayerId) {
		setPlotLayer(id, !layerValues[id]);
	}

	function applyLayerPreset(presetId: WellPlotPresetId) {
		const preset = WELL_PLOT_PRESETS.find((p) => p.id === presetId);
		if (!preset) return;
		for (const [id, val] of Object.entries(preset.values) as [WellPlotLayerId, boolean][]) {
			if (layerAvailable[id]) {
				setPlotLayer(id, val);
			}
		}
	}

	function resetAllLayers() {
		for (const [id, val] of Object.entries(DEFAULT_LAYER_VALUES) as [WellPlotLayerId, boolean][]) {
			if (id === 'coreTies' || id === 'coreGhost') {
				if (layerAvailable[id]) setPlotLayer(id, val);
			} else {
				setPlotLayer(id, val);
			}
		}
	}

	function handleSetFptScope(scope: 'well' | 'field', showTrack?: boolean) {
		fptOverlayScope = scope;
		if (showTrack !== undefined) {
			showFptTrack = showTrack;
		}
	}

	// Interactive Depth Interval Selection state (Well Plot -> Crossplot brushing)
	let intervalSelectMode = $state<boolean>(false);
	let selectingInterval = $state<{ startDepth: number; currentDepth: number } | null>(null);

	// Interactive Core Depth-Matching tie-point picking, dragging & unshifted ghost state
	let showCoreUnshiftedGhost = $derived(workbench.coreTiePick.showUnshiftedGhost);
	let showCoreTieOverlay = $derived(
		workbench.coreTiePick.active ||
			(workbench.coreTiePick.showTieOverlay && wellData.coreTiePoints.length > 0)
	);
	let tieSegmentAnalyses = $derived(analyzeTiePointSegments(wellData.coreTiePoints));
	let pickHoverState = $state<{
		plotDepth: number;
		mdDepth: number;
		pct: number;
		snappedPlug: CorePlugSnapMatch | null;
		altKey: boolean;
	} | null>(null);
	let pickDragState = $state<{
		startClientY: number;
		coreRawDepth: number;
		coreDisplayDepth: number;
		plugLabel: string | null;
		plugSource: 'shifted' | 'ghost' | null;
		dotXPct: number | null;
		currentLogMd: number;
		moved: boolean;
	} | null>(null);
	let tieDragState = $state<{ idx: number; depthMd: number } | null>(null);

	$effect(() => {
		if (!workbench.coreTiePick.active) {
			pickHoverState = null;
			pickDragState = null;
		} else if (intervalSelectMode) {
			intervalSelectMode = false;
		}
	});

	// Current visible Y (depth) range on the plot
	let yRange = $state<[number, number]>([1000, 1100]);
	let lastFilterKey = '';
	let lastWellForTableFocus: string | null = null;
	let zoomHistory = $state<ZoomHistoryState>({ back: [], forward: [] });
	let lastCommittedYRange: [number, number] | null = null;
	let programmaticRelayoutDepth = 0;
	let lastHandledNavSeq = 0;
	let arrivalHighlight = $state<
		| { kind: 'point'; depth: number; label?: string; seq: number }
		| { kind: 'interval'; top: number; bottom: number; label?: string; seq: number }
		| null
	>(null);
	let arrivalTimer: ReturnType<typeof setTimeout> | null = null;

	function targetDepthToPlot(depth: number, sourceIndex: DepthIndexKind = 'MD'): number {
		if (sourceIndex === 'TVDSS') {
			return effectiveDepthIndex === 'TVDSS' ? depth : tvdssToMd(depth);
		}
		return effectiveDepthIndex === 'TVDSS' ? mdToTvdss(depth) : depth;
	}

	function triggerArrivalHighlight(
		highlight:
			| { kind: 'point'; depth: number; label?: string; seq: number }
			| { kind: 'interval'; top: number; bottom: number; label?: string; seq: number }
	) {
		if (arrivalTimer) {
			clearTimeout(arrivalTimer);
			arrivalTimer = null;
		}
		arrivalHighlight = highlight;
		arrivalTimer = setTimeout(() => {
			if (arrivalHighlight?.seq === highlight.seq) {
				arrivalHighlight = null;
			}
			arrivalTimer = null;
		}, 1800);
	}

	function applyProgrammaticYRange(nextRange: [number, number], recordHistory: boolean) {
		if (!Number.isFinite(nextRange[0]) || !Number.isFinite(nextRange[1])) return;
		const prevRange: [number, number] = [yRange[0], yRange[1]];
		if (recordHistory) {
			zoomHistory = pushZoomHistory(zoomHistory, prevRange, nextRange);
		}
		yRange = [nextRange[0], nextRange[1]];
		lastCommittedYRange = [nextRange[0], nextRange[1]];
		if (PlotlyLib && plotContainer && plotReady) {
			programmaticRelayoutDepth += 1;
			try {
				const res = PlotlyLib.relayout(plotContainer, {
					'yaxis.range': [nextRange[0], nextRange[1]]
				});
				if (res && typeof res.finally === 'function') {
					res.finally(() => {
						programmaticRelayoutDepth = Math.max(0, programmaticRelayoutDepth - 1);
					});
				} else {
					programmaticRelayoutDepth = Math.max(0, programmaticRelayoutDepth - 1);
				}
			} catch {
				programmaticRelayoutDepth = Math.max(0, programmaticRelayoutDepth - 1);
			}
			updateDepthTicks(yRange);
			updateFptAxisRange(yRange);
		}
	}

	function zoomBack() {
		const res = popZoomBack(zoomHistory, [yRange[0], yRange[1]]);
		if (!res.range) return;
		zoomHistory = res.history;
		applyProgrammaticYRange(res.range, false);
	}

	function zoomForward() {
		const res = popZoomForward(zoomHistory, [yRange[0], yRange[1]]);
		if (!res.range) return;
		zoomHistory = res.history;
		applyProgrammaticYRange(res.range, false);
	}

	function getDefaultDepthRange(): [number, number] {
		const indices = wellData.visibleIndices;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		if (indices.length > 0 && dept.length > 0) {
			const rawMinD = dept[indices[0]];
			const rawMaxD = dept[indices[indices.length - 1]];
			if (Number.isFinite(rawMinD) && Number.isFinite(rawMaxD) && rawMaxD >= rawMinD) {
				if (effectiveDepthIndex === 'TVDSS') {
					const t0 = mdToTvdss(rawMinD);
					const t1 = mdToTvdss(rawMaxD);
					return [Math.max(t0, t1), Math.min(t0, t1)];
				}
				return [rawMaxD, rawMinD]; // Reversed depth axis (top = shallow, bottom = deep)
			}
		}
		const dr = wellData.depthRange;
		if (effectiveDepthIndex === 'TVDSS') {
			const topT = mdToTvdss(dr.min);
			const botT = mdToTvdss(dr.max);
			return [Math.max(topT, botT), Math.min(topT, botT)];
		}
		return [dr.max, dr.min];
	}

	function syncYRangeIfFilterChanged(): [number, number] {
		const indices = wellData.visibleIndices;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const minD =
			indices.length > 0 && dept.length > 0 ? dept[indices[0]] : wellData.depthRange.min;
		const maxD =
			indices.length > 0 && dept.length > 0
				? dept[indices[indices.length - 1]]
				: wellData.depthRange.max;
		const key = `${workbench.wellId ?? ''}:${effectiveDepthIndex}:${indices.length}:${minD}:${maxD}`;
		const defaultRange = getDefaultDepthRange();
		if (key !== lastFilterKey) {
			lastFilterKey = key;
			yRange = [defaultRange[0], defaultRange[1]];
			lastCommittedYRange = [defaultRange[0], defaultRange[1]];
			zoomHistory = { back: [], forward: [] };
			arrivalHighlight = null;
			if (workbench.wellId !== lastWellForTableFocus) {
				lastWellForTableFocus = workbench.wellId;
				workbench.setFocusedTableDepth(null);
			}
		}
		return defaultRange;
	}

	$effect(() => {
		if (!browser) return;
		wellData.logCanvasMounted = true;
		import('plotly.js-dist-min').then((mod) => {
			PlotlyLib = mod.default || mod;
		});
		return () => {
			wellData.logCanvasMounted = false;
			wellData.completeWellRenderStatus();
		};
	});

	// Sync initial or filtered depth range when well or filter changes
	$effect(() => {
		syncYRangeIfFilterChanged();
	});

	// Unified non-compounding depth navigation (pan / locate / interval zoom)
	$effect(() => {
		const req = workbench.depthNavRequest;
		if (!req || req.seq === lastHandledNavSeq || !PlotlyLib || !plotContainer || !plotReady) {
			return;
		}
		lastHandledNavSeq = req.seq;

		const sourceIndex = req.index ?? 'MD';
		const fullRange = getDefaultDepthRange();
		const currentRange: [number, number] = untrack(() => [yRange[0], yRange[1]]);
		let nextRange: [number, number];

		if (
			req.kind === 'interval' &&
			req.top !== undefined &&
			req.bottom !== undefined &&
			Number.isFinite(req.top) &&
			Number.isFinite(req.bottom)
		) {
			const tPlot = targetDepthToPlot(req.top, sourceIndex);
			const bPlot = targetDepthToPlot(req.bottom, sourceIndex);
			const lo = Math.min(tPlot, bPlot);
			const hi = Math.max(tPlot, bPlot);
			nextRange = computeZoomIntervalRange(lo, hi, fullRange);
			if (req.pulse !== false) {
				triggerArrivalHighlight({
					kind: 'interval',
					top: lo,
					bottom: hi,
					label: req.label,
					seq: req.seq
				});
			}
		} else {
			if (!Number.isFinite(req.depth)) return;
			const targetPlotD = targetDepthToPlot(req.depth, sourceIndex);
			if (req.mode === 'pan') {
				nextRange = computePanRange(targetPlotD, currentRange, fullRange);
			} else if (req.mode === 'zoom') {
				nextRange = computeLocatePointRange(targetPlotD, currentRange, fullRange, {
					minSpanM: 40,
					maxTargetSpanM: 80,
					fullSpanFraction: 0.1,
					forceTargetSpan: true
				});
			} else {
				nextRange = computeLocatePointRange(targetPlotD, currentRange, fullRange);
			}
			if (req.pulse !== false) {
				triggerArrivalHighlight({
					kind: 'point',
					depth: targetPlotD,
					label: req.label,
					seq: req.seq
				});
			}
		}

		applyProgrammaticYRange(nextRange, true);
	});

	// Passive indicator for the currently selected table row (never moves the viewport on its own)
	let focusedTableOverlay = $derived.by(() => {
		const target = workbench.focusedTableDepth;
		if (!target) return null;
		const [r0, r1] = yRange;
		if (!Number.isFinite(r0) || !Number.isFinite(r1) || r0 === r1) return null;
		const viewMin = Math.min(r0, r1);
		const viewMax = Math.max(r0, r1);
		const srcIdx = target.index ?? 'MD';

		if (target.kind === 'interval') {
			const tPlot = targetDepthToPlot(target.top, srcIdx);
			const bPlot = targetDepthToPlot(target.bottom, srcIdx);
			const lo = Math.min(tPlot, bPlot);
			const hi = Math.max(tPlot, bPlot);
			if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
			const metrics = classifyIntervalOverlay(lo, hi, viewMin, viewMax);
			if (!metrics) return null;
			return {
				kind: 'interval' as const,
				top: lo,
				bottom: hi,
				label: target.label,
				status: metrics.status,
				metrics,
				target
			};
		}

		const dPlot = targetDepthToPlot(target.depth, srcIdx);
		if (!Number.isFinite(dPlot)) return null;
		const status = dPlot < viewMin ? 'above' : dPlot > viewMax ? 'below' : 'in-view';
		return {
			kind: 'point' as const,
			depth: dPlot,
			label: target.label,
			status,
			target
		};
	});

	function panToFocusedTableTarget() {
		const target = workbench.focusedTableDepth;
		if (!target) return;
		if (target.kind === 'interval') {
			workbench.zoomToDepthInterval(target.top, target.bottom, {
				index: target.index,
				label: target.label
			});
		} else {
			workbench.panToDepth(target.depth, {
				index: target.index,
				label: target.label
			});
		}
	}

	function resolvePlotDepthsArray(): number[] {
		const deptAll = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		if (effectiveDepthIndex !== 'TVDSS' || !hasTvdss) return deptAll;
		const tvdssAll = getWellTvdssArray();
		return deptAll.map((d, i) => {
			const tv = tvdssAll && i < tvdssAll.length ? tvdssAll[i] : null;
			if (typeof tv === 'number' && Number.isFinite(tv)) return tv;
			return mdToTvdss(d);
		});
	}

	// Compute brushed depth intervals for translucent cobalt highlight bands
	let brushedIntervals = $derived.by(() =>
		computeBrushedDepthBands(
			workbench.brushedDepthIndices,
			resolvePlotDepthsArray(),
			wellData.visibleIndices
		)
	);

	function resolveActiveLithoSpecs(indices: number[]): Array<{
		spec: LithologyTrackSpec;
		arr: (number | null)[];
	}> {
		const pick = (mnemonic: string): (number | null)[] => {
			let arr = wellData.curves[mnemonic];
			if (!arr) {
				const clean = mnemonic.toUpperCase().replace(/\.+$/, '').trim();
				for (const key of Object.keys(wellData.curves)) {
					if (key.toUpperCase().replace(/\.+$/, '').trim() === clean) {
						arr = wellData.curves[key];
						break;
					}
				}
			}
			if (!arr) return [];
			return indices.map((i) => (Number.isFinite(arr[i]) ? arr[i] : null));
		};

		const tightFlag = pick('TIGHT_FLAG');
		const hasTightFlagRows = tightFlag.some((v) => v !== null && v >= 0.5);
		const tightEnabled =
			hasTightFlagRows ||
			Boolean(workbench.lithoParams.enableTightFlagging) ||
			(workbench.lithoParams.manualOverrides ?? []).some(
				(o) => o.enabled !== false && o.tightMode === 'flag'
			);
		const tightMineralCols: readonly string[] = tightEnabled ? TIGHT_CEMENT_CURVES : [];

		const vcalcCheck = pick('VCALC');
		const vdoloCheck = pick('VDOLO');
		const hasNonTightCarbonateCols =
			hasPositiveNonTightCurve(vcalcCheck, tightFlag, 1e-4) ||
			hasPositiveNonTightCurve(vdoloCheck, tightFlag, 1e-4);

		const hasNonTightComplexCols = LITHOLOGY_TRACK_SPECS.some((s) => {
			if (['VCLAY', 'VSILT', 'VSAND', 'VCOAL', 'VCALC', 'VDOLO'].includes(s.mnemonic))
				return false;
			const a = pick(s.mnemonic);
			return hasPositiveNonTightCurve(a, tightFlag, 1e-4);
		});

		const activeModel = workbench.lithoParams.model;
		const coalEnabled = workbench.lithoParams.enableCoalFlagging;
		const allowedMultiMinSet = new Set(
			workbench.lithoParams.minerals.map(
				(m) => MINERAL_TO_CURVE_MNEMONIC[m.toUpperCase()] ?? `V${m.toUpperCase()}`
			)
		);
		if (coalEnabled) {
			allowedMultiMinSet.add('VCOAL');
		}
		for (const tm of tightMineralCols) {
			allowedMultiMinSet.add(tm);
		}

		const out: Array<{ spec: LithologyTrackSpec; arr: (number | null)[] }> = [];

		for (const spec of LITHOLOGY_TRACK_SPECS) {
			if (
				activeModel === 'multi_mineral' &&
				!allowedMultiMinSet.has(spec.mnemonic) &&
				!pick(spec.mnemonic).some((v) => v !== null && v > 1e-4)
			) {
				continue;
			}
			if (
				activeModel === 'ssc' &&
				!hasNonTightCarbonateCols &&
				!hasNonTightComplexCols &&
				!['VCLAY', 'VSILT', 'VSAND', 'VCOAL', ...tightMineralCols].includes(spec.mnemonic)
			) {
				continue;
			}
			if (
				activeModel === 'carbonate' &&
				!['VCLAY', 'VCALC', 'VDOLO', 'VCOAL', ...tightMineralCols].includes(spec.mnemonic)
			) {
				continue;
			}
			if (
				(activeModel === 'sand_shale' ||
					activeModel === 'vsh_nd' ||
					activeModel === 'vsh_gr' ||
					activeModel === 'vsh_bulk') &&
				!hasNonTightCarbonateCols &&
				!hasNonTightComplexCols &&
				!['VCLAY', 'VSAND', 'VCOAL', ...tightMineralCols].includes(spec.mnemonic)
			) {
				continue;
			}

			let arr = pick(spec.mnemonic);
			if (!arr.some((v) => v !== null && v > 1e-4) && spec.altMnemonic) {
				arr = pick(spec.altMnemonic);
			}
			if (!arr.some((v) => v !== null && v > 1e-4)) continue;

			// Guard against legacy seeded duplicate VSAND==VCALC or VSILT==VDOLO on carbonate wells
			if (
				spec.mnemonic === 'VSAND' &&
				activeModel !== 'ssc' &&
				hasPositiveNonTightCurve(vcalcCheck, tightFlag, 1e-4) &&
				isDuplicatePositiveCurve(arr, vcalcCheck)
			) {
				continue;
			}
			if (
				spec.mnemonic === 'VSILT' &&
				activeModel !== 'ssc' &&
				hasPositiveNonTightCurve(vdoloCheck, tightFlag, 1e-4) &&
				isDuplicatePositiveCurve(arr, vdoloCheck)
			) {
				continue;
			}

			// When Thomas-Stieber is estimated and active, split VCLAY fill into VSH_LAM + VSH_DIS + VSH_STR
			// on rows where TS was computed, while falling back per-row to bulk VCLAY outside brushed/interval TS runs.
			if (spec.mnemonic === 'VCLAY' && tsOverlayActive) {
				const vlam = pick('VSH_LAM');
				const vdis = pick('VSH_DIS');
				const vstr = pick('VSH_STR');
				const isTsRow = (i: number) =>
					(vlam[i] !== null && Number.isFinite(vlam[i]!)) ||
					(vdis[i] !== null && Number.isFinite(vdis[i]!)) ||
					(vstr[i] !== null && Number.isFinite(vstr[i]!));
				const hasLam = vlam.some((v) => v !== null && v > 1e-4);
				const hasDis = vdis.some((v) => v !== null && v > 1e-4);
				const hasStr = vstr.some((v) => v !== null && v > 1e-4);
				if (hasLam || hasDis || hasStr) {
					const vclayFallback = arr.map((v, i) => (isTsRow(i) ? 0 : v));
					if (vclayFallback.some((v) => v !== null && v > 1e-4)) {
						out.push({ spec, arr: vclayFallback });
					}
					// Stack structural, laminated, then dispersed so fills sum back to bulk VCLAY on TS rows
					if (hasStr) {
						out.push({
							spec: {
								mnemonic: 'VSH_STR',
								mineralName: 'SHALE_STR',
								shortLabel: 'Structural Shale',
								fillRgba: 'rgba(185, 28, 28, 0.55)',
								fillHex: PETRO_COLORS.vshStrFill,
								strokeHex: PETRO_COLORS.vshStrStroke,
								nphiEndpoint: 0.3,
								rhobEndpoint: 2.55
							},
							arr: vstr
						});
					}
					out.push({
						spec: {
							mnemonic: 'VSH_LAM',
							mineralName: 'SHALE_LAM',
							shortLabel: 'Laminated Shale',
							fillRgba: 'rgba(71, 85, 105, 0.72)',
							fillHex: PETRO_COLORS.vshLamFill,
							strokeHex: PETRO_COLORS.vshLamStroke,
							nphiEndpoint: 0.3,
							rhobEndpoint: 2.55
						},
						arr: vlam
					});
					if (hasDis) {
						out.push({
							spec: {
								mnemonic: 'VSH_DIS',
								mineralName: 'SHALE_DIS',
								shortLabel: 'Dispersed Clay',
								fillRgba: 'rgba(203, 213, 225, 0.65)',
								fillHex: PETRO_COLORS.vshDisFill,
								strokeHex: PETRO_COLORS.vshDisStroke,
								nphiEndpoint: 0.3,
								rhobEndpoint: 2.55
							},
							arr: vdis
						});
					}
					continue;
				}
			}

			out.push({ spec, arr });
		}
		return out;
	}

	let activeLithoSpecs = $derived.by(() => {
		void wellData.curves;
		void wellData.visibleIndices;
		void workbench.lithoParams.model;
		void workbench.lithoParams.minerals;
		void projectData.drtMethod;
		void projectData.activeDrtCutoffs;
		void projectData.rockTypingResult;
		void workbench.lithoParams.enableCoalFlagging;
		void workbench.lithoParams.enableTightFlagging;
		void workbench.lithoParams.manualOverrides;
		void tsOverlayActive;
		return resolveActiveLithoSpecs(wellData.visibleIndices);
	});

	let lithoClosureQc = $derived.by(() => {
		const specs = activeLithoSpecs;
		if (specs.length === 0) {
			return evaluateLithologyClosureQc([], []);
		}
		const phitCurve = wellData.curves['PHIT'];
		const visiblePhit = wellData.visibleIndices.map((i) =>
			phitCurve && Number.isFinite(phitCurve[i]) ? phitCurve[i] : null
		);
		return evaluateLithologyClosureQc(
			specs.map((s) => s.arr),
			visiblePhit
		);
	});

	function resolveRockTypeSeries(indices: number[]): {
		flags: (number | null)[];
		mlFlags: (number | null)[];
		indicatorValues: (number | null)[];
		indicatorLabel: string;
		uniqueFlags: number[];
		hasZero: boolean;
		maxFlag: number;
		isPreview: boolean;
		hasMl: boolean;
	} {
		const method = projectData.drtMethod;
		const indicatorLabel =
			method === 'winland'
				? 'R35'
				: method === 'lucia'
					? 'RFN'
					: method === 'vshale'
						? (projectData.rockTypingResult?.vsh_label ?? 'VSHALE')
						: 'FZI';
		const rawRf = wellData.curves['ROCK_FLAG'] ?? wellData.curves['DRT'];
		const rawMl = wellData.curves['ROCK_FLAG_ML'];
		const rawInd =
			wellData.curves[indicatorLabel] ??
			(method === 'vshale'
				? (wellData.curves['VSHALE'] ?? wellData.curves['VCLAY'] ?? wellData.curves['VSH_GR'])
				: undefined) ??
			wellData.curves['FZI'] ??
			wellData.curves['R35'] ??
			wellData.curves['RFN'];

		let flags: (number | null)[] = indices.map((i) => {
			const v = rawRf?.[i];
			return typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.round(v) : null;
		});
		let mlFlags: (number | null)[] = indices.map((i) => {
			const v = rawMl?.[i];
			return typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.round(v) : null;
		});
		let indicatorValues: (number | null)[] = indices.map((i) => {
			const v = rawInd?.[i];
			return typeof v === 'number' && Number.isFinite(v) ? v : null;
		});
		let isPreview = false;

		// Prefer active projectData.rockTypingResult for the current well over stale DB curves when available
		const rtRes = projectData.rockTypingResult;
		const deptAll = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		if (rtRes && workbench.wellId) {
			const depthToFlag = new Map<number, number>();
			const depthToFlagExact = new Map<number, number>();
			const depthToMl = new Map<number, number>();
			const depthToMlExact = new Map<number, number>();
			const depthToInd = new Map<number, number>();
			let hasLogResForWell = false;
			const indArr =
				method === 'winland'
					? rtRes.r35
					: method === 'lucia'
						? rtRes.rfn
						: method === 'vshale'
							? rtRes.vsh
							: rtRes.fzi;

			if (Array.isArray(rtRes.well_names)) {
				for (let j = 0; j < rtRes.well_names.length; j++) {
					if (rtRes.well_names[j] === workbench.wellId) {
						const dNum = Number(rtRes.depths[j]);
						const dKey = Math.round(dNum * 100);
						const rfVal = rtRes.rock_flags?.[j];
						if (typeof rfVal === 'number' && Number.isFinite(rfVal) && rfVal >= 0) {
							depthToFlag.set(dKey, Math.round(rfVal));
						}
						const mlVal = rtRes.rock_flags_ml?.[j];
						if (typeof mlVal === 'number' && Number.isFinite(mlVal) && mlVal >= 0) {
							depthToMl.set(dKey, Math.round(mlVal));
						}
						const iv = indArr?.[j];
						if (typeof iv === 'number' && Number.isFinite(iv)) {
							depthToInd.set(dKey, iv);
						}
					}
				}
			}

			if (Array.isArray(rtRes.log_well_names) && Array.isArray(rtRes.log_depths)) {
				for (let j = 0; j < rtRes.log_well_names.length; j++) {
					if (rtRes.log_well_names[j] === workbench.wellId) {
						hasLogResForWell = true;
						const dNum = Number(rtRes.log_depths[j]);
						const dKey = Math.round(dNum * 100);
						const dKeyExact = Math.round(dNum * 1000);
						const rfVal = rtRes.log_rock_flags?.[j];
						if (typeof rfVal === 'number' && Number.isFinite(rfVal) && rfVal >= 0) {
							const roundedRf = Math.round(rfVal);
							depthToFlag.set(dKey, roundedRf);
							depthToFlagExact.set(dKeyExact, roundedRf);
						}
						const mlVal = rtRes.log_rock_flags_ml?.[j];
						if (typeof mlVal === 'number' && Number.isFinite(mlVal) && mlVal >= 0) {
							const roundedMl = Math.round(mlVal);
							depthToMl.set(dKey, roundedMl);
							depthToMlExact.set(dKeyExact, roundedMl);
						}
					}
				}
			}

			if (hasLogResForWell) {
				flags = indices.map((i) => {
					const dNum = Number(deptAll[i]);
					return (
						depthToFlagExact.get(Math.round(dNum * 1000)) ??
						depthToFlag.get(Math.round(dNum * 100)) ??
						null
					);
				});
				mlFlags = indices.map((i) => {
					const dNum = Number(deptAll[i]);
					return (
						depthToMlExact.get(Math.round(dNum * 1000)) ??
						depthToMl.get(Math.round(dNum * 100)) ??
						null
					);
				});
			} else {
				if (depthToFlag.size > 0) {
					flags = indices.map((i, idx) => {
						const matched = depthToFlag.get(Math.round(Number(deptAll[i]) * 100));
						return matched !== undefined ? matched : flags[idx];
					});
				}
				if (depthToMl.size > 0) {
					mlFlags = indices.map((i, idx) => {
						const matched = depthToMl.get(Math.round(Number(deptAll[i]) * 100));
						return matched !== undefined ? matched : mlFlags[idx];
					});
				}
			}
			if (depthToInd.size > 0 && !indicatorValues.some((v) => v !== null)) {
				indicatorValues = indices.map(
					(i) => depthToInd.get(Math.round(Number(deptAll[i]) * 100)) ?? null
				);
			}
		}

		// Apply ML rock type predictions (RT_ML) to fill uncored intervals or replace full log only when ML propagation is active
		const hasMl = mlFlags.some((v) => v !== null && v >= 0);
		if (
			hasMl &&
			projectData.drtClassifierPropagated &&
			projectData.drtPropagationMode !== 'cutoff_only'
		) {
			if (projectData.drtPropagationMode === 'full_ml') {
				flags = flags.map((f, idx) => mlFlags[idx] ?? (f !== null && f >= 0 ? f : null));
			} else {
				flags = flags.map((f, idx) => (f !== null && f >= 0 ? f : mlFlags[idx]));
			}
		}

		// Live fallback calculation from PHIT & PERM if ROCK_FLAG is completely absent (do not overwrite valid DRT 0 intervals)
		if (!flags.some((v) => v !== null && v >= 0)) {
			const phitCurve = wellData.curves['PHIT'];
			const permCurve =
				wellData.curves['PERM'] ??
				wellData.curves['PERM_TRANS'] ??
				wellData.curves['CPERM'];
			if (phitCurve && permCurve) {
				const cutoffs = [...projectData.activeDrtCutoffs]
					.filter((c) => Number.isFinite(c))
					.sort((a, b) => a - b);
				const kCount = cutoffs.length + 1;
				const higherIsBetter = method !== 'lucia';
				const computedFlags: (number | null)[] = [];
				const computedInd: (number | null)[] = [];
				for (const idx of indices) {
					const phi = phitCurve[idx];
					const k = permCurve[idx];
					if (
						typeof phi === 'number' &&
						Number.isFinite(phi) &&
						phi > 0.001 &&
						phi < 0.95 &&
						typeof k === 'number' &&
						Number.isFinite(k) &&
						k > 1e-5
					) {
						let indVal: number;
						if (method === 'winland') {
							indVal = Math.pow(
								10,
								0.732 + 0.588 * Math.log10(k) - 0.864 * Math.log10(phi * 100.0)
							);
						} else if (method === 'lucia') {
							const logPhi = Math.log10(phi);
							indVal = Math.pow(
								10,
								(9.789 + 8.671 * logPhi - Math.log10(k)) / (12.084 + 8.297 * logPhi)
							);
						} else {
							const rqi = 0.0314 * Math.sqrt(k / phi);
							const phiz = phi / (1.0 - phi);
							indVal = rqi / phiz;
						}
						if (Number.isFinite(indVal) && indVal > 0) {
							let bin = 0;
							while (bin < cutoffs.length && indVal >= cutoffs[bin]) {
								bin++;
							}
							const rf = higherIsBetter ? kCount - bin : bin + 1;
							computedFlags.push(rf);
							computedInd.push(indVal);
							continue;
						}
					}
					computedFlags.push(null);
					computedInd.push(null);
				}
				if (computedFlags.some((v) => v !== null)) {
					flags = computedFlags;
					if (!indicatorValues.some((v) => v !== null)) {
						indicatorValues = computedInd;
					}
					isPreview = true;
				}
			}
		}

		const uniqueSet = new Set<number>();
		let hasZero = false;
		for (const v of flags) {
			if (v !== null && v >= 1) uniqueSet.add(v);
			else if (v === 0) hasZero = true;
		}
		const uniqueFlags = Array.from(uniqueSet).sort((a, b) => a - b);
		const maxFlag = Math.max(
			uniqueFlags.length > 0 ? uniqueFlags[uniqueFlags.length - 1] : 0,
			projectData.activeDrtCutoffs.length + 1,
			4
		);

		return {
			flags,
			mlFlags,
			indicatorValues,
			indicatorLabel,
			uniqueFlags,
			hasZero,
			maxFlag,
			isPreview,
			hasMl
		};
	}

	let activeRockTypeInfo = $derived.by(() => {
		void wellData.curves;
		void wellData.visibleIndices;
		void projectData.drtMethod;
		void projectData.activeDrtCutoffs;
		void projectData.rockTypingResult;
		void projectData.drtClassifierPropagated;
		void projectData.drtPropagationMode;
		return resolveRockTypeSeries(wellData.visibleIndices);
	});

	let cporeTraceIdx = -1;
	let cpermTraceIdx = -1;

	function buildCoreMarkerData(indices: number[], plotDepthsAll: number[]) {
		const cporeX: number[] = [];
		const cporeY: number[] = [];
		const cporeCustom: Array<[number, string]> = [];
		const cpermX: number[] = [];
		const cpermY: number[] = [];
		const cpermCustom: Array<[number, string]> = [];

		// Union discrete core plug records (exact plug depths + sample IDs, updated live on depth shift)
		// with any uncovered log-grid CPORE / CPERM curve plugs so partial SCAL/RCA rows never hide LAS core.
		const mdDeptAll = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const coveredPoroIdx = new Set<number>();
		const coveredPermIdx = new Set<number>();

		if (wellData.coreSamples.length > 0) {
			const seenPoro = new Set<string>();
			const seenPerm = new Set<string>();
			let sampleSeq = 1;
			for (const s of wellData.coreSamples) {
				const rawD = Number(s.depth ?? s.DEPTH);
				if (!Number.isFinite(rawD) || !wellData.isDepthInActiveFilter(rawD)) continue;
				const d = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawD) : rawD;
				const sName = String(s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`).trim();
				const label = `${formatLogDepth(d, 2)}${sName ? ` • ${sName}` : ''}`;

				const p = Number(s.porosity ?? s.CPORE ?? s.poro);
				const hasP = Number.isFinite(p) && p > 0;
				const k = Number(s.permeability ?? s.CPERM ?? s.perm);
				const hasK = Number.isFinite(k) && k > 0;

				if ((hasP || hasK) && mdDeptAll.length > 0) {
					const { idx } = findNearestLogIndex(mdDeptAll, rawD, 0.5);
					if (idx >= 0) {
						if (hasP) coveredPoroIdx.add(idx);
						if (hasK) coveredPermIdx.add(idx);
					}
				}

				if (hasP) {
					const normP = p > 1 ? p / 100 : p;
					const key = `${d.toFixed(3)}_${normP.toFixed(5)}`;
					if (!seenPoro.has(key)) {
						seenPoro.add(key);
						cporeX.push(normP);
						cporeY.push(d);
						cporeCustom.push([normP, label]);
					}
				}

				if (hasK) {
					const key = `${d.toFixed(3)}_${k.toPrecision(6)}`;
					if (!seenPerm.has(key)) {
						seenPerm.add(key);
						cpermX.push(k);
						cpermY.push(d);
						cpermCustom.push([k, label]);
					}
				}
			}
		}

		// Always scan log-grid CPORE / CPERM curves for any plug indices not already covered by
		// discrete coreSamples, collapsing legacy consecutive merge_asof duplicate rows jointly.
		const cporeRaw = wellData.curves['CPORE'] ?? wellData.curves['CORE_PORO'];
		const cpermRaw = wellData.curves['CPERM'] ?? wellData.curves['CORE_PERM'];
		if (cporeRaw || cpermRaw) {
			const rawPairs: Array<{ idx: number; d: number; p: number | null; k: number | null }> = [];
			for (const i of indices) {
				const d = plotDepthsAll[i];
				if (!Number.isFinite(d)) continue;
				const pVal = cporeRaw && !coveredPoroIdx.has(i) ? cporeRaw[i] : Number.NaN;
				const kVal = cpermRaw && !coveredPermIdx.has(i) ? cpermRaw[i] : Number.NaN;
				const p =
					typeof pVal === 'number' && Number.isFinite(pVal) && pVal > 0 ? pVal : null;
				const k =
					typeof kVal === 'number' && Number.isFinite(kVal) && kVal > 0 ? kVal : null;
				if (p !== null || k !== null) {
					rawPairs.push({ idx: i, d, p, k });
				}
			}
			const sameNullable = (a: number | null, b: number | null): boolean => {
				if (a === null && b === null) return true;
				if (a === null || b === null) return false;
				return Math.abs(a - b) <= 1e-6;
			};
			let i = 0;
			while (i < rawPairs.length) {
				let j = i + 1;
				while (
					j < rawPairs.length &&
					sameNullable(rawPairs[j].p, rawPairs[i].p) &&
					sameNullable(rawPairs[j].k, rawPairs[i].k) &&
					Math.abs(rawPairs[j].d - rawPairs[j - 1].d) <= 0.35
				) {
					j++;
				}
				const runLen = j - i;
				const pickIdx = runLen >= 2 && runLen <= 4 ? i + Math.floor(runLen / 2) : i;
				const pt = rawPairs[pickIdx];
				const lbl = formatLogDepth(pt.d, 2);
				if (pt.p !== null) {
					const normP = pt.p > 1 ? pt.p / 100 : pt.p;
					cporeX.push(normP);
					cporeY.push(pt.d);
					cporeCustom.push([normP, lbl]);
				}
				if (pt.k !== null) {
					cpermX.push(pt.k);
					cpermY.push(pt.d);
					cpermCustom.push([pt.k, lbl]);
				}
				i = runLen >= 2 && runLen <= 4 ? j : i + 1;
			}
		}

		return { cporeX, cporeY, cporeCustom, cpermX, cpermY, cpermCustom };
	}

	function buildCoreGhostMarkerData() {
		const cporeGhostX: number[] = [];
		const cporeGhostY: number[] = [];
		const cporeGhostCustom: Array<[number, string]> = [];
		const cpermGhostX: number[] = [];
		const cpermGhostY: number[] = [];
		const cpermGhostCustom: Array<[number, string]> = [];

		if (!showCoreUnshiftedGhost) {
			return {
				cporeGhostX,
				cporeGhostY,
				cporeGhostCustom,
				cpermGhostX,
				cpermGhostY,
				cpermGhostCustom
			};
		}

		const plugs = wellData.getBaseCorePlugs();
		for (const p of plugs) {
			const rawD = p.raw_depth;
			if (!Number.isFinite(rawD) || !wellData.isDepthInActiveFilter(rawD)) continue;
			const d = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawD) : rawD;
			const label = `${formatLogDepth(d, 2)}${p.sample_name ? ` • ${p.sample_name}` : ''} (Unshifted)`;
			if (p.porosity !== null && Number.isFinite(p.porosity) && p.porosity > 0) {
				cporeGhostX.push(p.porosity);
				cporeGhostY.push(d);
				cporeGhostCustom.push([p.porosity, label]);
			}
			if (p.permeability !== null && Number.isFinite(p.permeability) && p.permeability > 0) {
				cpermGhostX.push(p.permeability);
				cpermGhostY.push(d);
				cpermGhostCustom.push([p.permeability, label]);
			}
		}

		return {
			cporeGhostX,
			cporeGhostY,
			cporeGhostCustom,
			cpermGhostX,
			cpermGhostY,
			cpermGhostCustom
		};
	}

	function buildTracesAndLayout(opts?: { paletteMode?: FluidPaletteMode }) {
		const fluidEnc = getFluidVisualEncoding(opts?.paletteMode ?? 'standard');
		// Clone into a plain (non-Proxy) array inside untrack so Plotly never mutates or tracks Svelte's $state Proxy
		const currentYRange: [number, number] = untrack(() => [yRange[0], yRange[1]]);
		const indices = wellData.visibleIndices;
		const deptAll = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const tvdssAll = getWellTvdssArray();
		const plotDepthsAll: number[] =
			effectiveDepthIndex === 'TVDSS' && hasTvdss
				? deptAll.map((d, i) => {
						const tv = tvdssAll && i < tvdssAll.length ? tvdssAll[i] : null;
						if (typeof tv === 'number' && Number.isFinite(tv)) return tv;
						return mdToTvdss(d);
					})
				: deptAll;
		const depth = indices.map((i) => plotDepthsAll[i]);
		cporeTraceIdx = -1;
		cpermTraceIdx = -1;
		if (depth.length === 0) return { traces: [], layout: {} };

		const pick = (mnemonic: string): (number | null)[] => {
			const arr = wellData.curves[mnemonic];
			if (!arr) return [];
			return indices.map((i) => (Number.isFinite(arr[i]) ? arr[i] : null));
		};

		// Detect depth discontinuities (e.g. filtered-out intermediate zones or missing depth intervals)
		// so neither curve lines nor polygon fills bridge across gaps.
		let stepSum = 0;
		let stepCount = 0;
		for (let k = 1; k < indices.length && stepCount < 200; k++) {
			if (indices[k] === indices[k - 1] + 1) {
				const dd = Math.abs(plotDepthsAll[indices[k]] - plotDepthsAll[indices[k - 1]]);
				if (Number.isFinite(dd) && dd > 1e-4 && dd < 5) {
					stepSum += dd;
					stepCount++;
				}
			}
		}
		const nominalStep = stepCount > 0 ? stepSum / stepCount : 0.1524;
		const gapThreshold = Math.max(nominalStep * 3.5, 0.8);

		const segments: Array<{ start: number; end: number }> = [];
		let segStart = 0;
		for (let k = 1; k < indices.length; k++) {
			const prevRaw = indices[k - 1];
			const curRaw = indices[k];
			const dPrev = plotDepthsAll[prevRaw];
			const dCur = plotDepthsAll[curRaw];
			const isIndexJump = curRaw !== prevRaw + 1;
			const isDepthJump =
				!Number.isFinite(dPrev) ||
				!Number.isFinite(dCur) ||
				Math.abs(dCur - dPrev) > gapThreshold;
			if (isIndexJump || isDepthJump) {
				segments.push({ start: segStart, end: k - 1 });
				segStart = k;
			}
		}
		segments.push({ start: segStart, end: indices.length - 1 });

		// Decimate SVG traces on ultra-dense wells (>2500 rows) so all 7 tracks render purely in
		// crisp SVG ('scatter') without WebGL ('scattergl') buffer clear warnings or context overhead,
		// while preserving exact segment boundaries and inserting dual gap-sentinel rows at
		// [prevEndDepth, nextStartDepth] so lines break (null) and fills pinch horizontally to 0.
		const svgStride = depth.length > 2500 ? Math.ceil(depth.length / 2500) : 1;
		// Preserve badhole/infill splice transition indices and their immediate good-hole anchors
		// even when svgStride > 1 so Track 3 overlays always connect cleanly at washout shoulders.
		const pinVisIndices = new Set<number>();
		if (svgStride > 1) {
			const denFlagPin = pick('DEN_CORR_FLAG');
			const neuFlagPin = pick('NEU_CORR_FLAG');
			for (const flgArr of [denFlagPin, neuFlagPin]) {
				for (let k = 0; k < flgArr.length; k++) {
					const curOn = flgArr[k] !== null && (flgArr[k] as number) >= 0.5;
					const prevOn = k > 0 && flgArr[k - 1] !== null && (flgArr[k - 1] as number) >= 0.5;
					if (curOn !== prevOn) {
						pinVisIndices.add(k);
						if (k > 0) pinVisIndices.add(k - 1);
					}
				}
			}
		}
		const sampleGrid: Array<{ depth: number; visIdx: number; visEndIdx: number }> = [];
		for (let s = 0; s < segments.length; s++) {
			const seg = segments[s];
			if (s > 0) {
				const prevEndDepth = depth[segments[s - 1].end];
				const curStartDepth = depth[seg.start];
				sampleGrid.push({ depth: prevEndDepth, visIdx: -1, visEndIdx: -1 });
				sampleGrid.push({ depth: curStartDepth, visIdx: -1, visEndIdx: -1 });
			}
			for (let i = seg.start; i <= seg.end; i += svgStride) {
				const endIdx = Math.min(seg.end + 1, i + svgStride);
				sampleGrid.push({ depth: depth[i], visIdx: i, visEndIdx: endIdx });
				if (pinVisIndices.size > 0 && svgStride > 1) {
					for (let j = i + 1; j < endIdx; j++) {
						if (pinVisIndices.has(j)) {
							sampleGrid.push({ depth: depth[j], visIdx: j, visEndIdx: j + 1 });
						}
					}
				}
			}
			if (sampleGrid[sampleGrid.length - 1].visIdx !== seg.end) {
				sampleGrid.push({ depth: depth[seg.end], visIdx: seg.end, visEndIdx: seg.end + 1 });
			}
		}

		const svgDepth = sampleGrid.map((g) => g.depth);
		const decimateSvg = <T,>(arr: T[]): (T | null)[] =>
			sampleGrid.map((g) => (g.visIdx >= 0 ? arr[g.visIdx] : null));

		// Helper to pinch single 'tozerox' / baseline fills horizontally at the exact start and end
		// depth of every valid interval so null or filtered-out gaps never form diagonal fill ramps.
		const buildZeroPinchedFill = (
			vals: (number | null)[],
			depths: number[],
			baseline = 0
		): { x: number[]; y: number[] } => {
			const fx: number[] = [];
			const fy: number[] = [];
			const n = depths.length;
			const isValid = (idx: number) =>
				idx >= 0 &&
				idx < n &&
				vals[idx] !== null &&
				Number.isFinite(vals[idx]!) &&
				Number.isFinite(depths[idx]);
			for (let i = 0; i < n; i++) {
				const d = depths[i];
				if (!Number.isFinite(d)) continue;
				if (isValid(i)) {
					const v = vals[i]!;
					if (!isValid(i - 1)) {
						fx.push(baseline);
						fy.push(d);
					}
					fx.push(v);
					fy.push(d);
					if (!isValid(i + 1)) {
						fx.push(baseline);
						fy.push(d);
					}
				} else {
					fx.push(baseline);
					fy.push(d);
				}
			}
			return { x: fx, y: fy };
		};

		// Helper to pinch 'tonextx' pair fills (e.g. GAS_XOVER, PHIT_SAND_UPLIFT) so base === top
		// at the exact boundary depths of every valid interval, leaving empty gaps with zero area.
		const buildPairPinchedFill = (
			baseVals: (number | null)[],
			topVals: (number | null)[],
			depths: number[],
			fallbackVal = 0
		): { baseX: number[]; topX: number[]; y: number[] } => {
			const baseX: number[] = [];
			const topX: number[] = [];
			const fy: number[] = [];
			const n = depths.length;
			const isValid = (idx: number) =>
				idx >= 0 &&
				idx < n &&
				baseVals[idx] !== null &&
				Number.isFinite(baseVals[idx]!) &&
				topVals[idx] !== null &&
				Number.isFinite(topVals[idx]!) &&
				Number.isFinite(depths[idx]);
			let lastPinch = fallbackVal;
			for (let i = 0; i < n; i++) {
				if (baseVals[i] !== null && Number.isFinite(baseVals[i]!)) {
					lastPinch = baseVals[i]!;
					break;
				}
			}
			for (let i = 0; i < n; i++) {
				const d = depths[i];
				if (!Number.isFinite(d)) continue;
				if (isValid(i)) {
					const b = baseVals[i]!;
					const t = topVals[i]!;
					lastPinch = b;
					if (!isValid(i - 1)) {
						baseX.push(b);
						topX.push(b);
						fy.push(d);
					}
					baseX.push(b);
					topX.push(t);
					fy.push(d);
					if (!isValid(i + 1)) {
						baseX.push(b);
						topX.push(b);
						fy.push(d);
					}
				} else {
					baseX.push(lastPinch);
					topX.push(lastPinch);
					fy.push(d);
				}
			}
			return { baseX, topX, y: fy };
		};

		const traces: any[] = [];

		// Track 1 (xaxis): GR (0-200) with Earth-Shade bands (light low GR -> dark high GR), CALI (6-16), SP
		const gr = pick('GR');
		if (gr.length) {
			const grForFill = decimateSvg(gr);
			const grPinched = buildZeroPinchedFill(grForFill, svgDepth, 0);
			for (let b = 0; b < GR_EARTH_SHADE_BANDS.length; b++) {
				const band = GR_EARTH_SHADE_BANDS[b];
				const clampedGr = grPinched.x.map((v) => Math.max(0, Math.min(v, band.maxGr)));
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `GR_BAND_${band.maxGr}`,
					x: clampedGr,
					y: grPinched.y,
					xaxis: 'x',
					yaxis: 'y',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					fill: b === 0 ? 'tozerox' : 'tonextx',
					fillcolor: band.fillRgba,
					hoverinfo: 'skip',
					showlegend: false
				});
			}

			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GR',
				x: grForFill,
				y: svgDepth,
				xaxis: 'x',
				yaxis: 'y',
				line: { color: PETRO_COLORS.gr, width: 1.4 },
				hovertemplate: 'GR: %{x:.1f} gAPI<extra></extra>'
			});
			const grEnvCorr = pick('GR_ENV_CORR');
			if (showEnvCorrections && grEnvCorr.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'GR_ENV_CORR',
					x: decimateSvg(grEnvCorr),
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: PETRO_COLORS.gr, width: 1.7, dash: 'dash' },
					hovertemplate: 'GR_ENV_CORR: %{x:.1f} gAPI<extra></extra>'
				});
			}
			const grEnh = pick('GR_ENH');
			if (enhancedOverlayActive && grEnh.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'GR_ENH',
					x: decimateSvg(grEnh),
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: '#16A34A', width: 1.1 },
					hovertemplate: 'GR_ENH: %{x:.1f} gAPI<extra></extra>'
				});
			}
			if (imputedOverlayActive) {
				const grImp = pick('GR_IMP');
				const grImpFlag = pick('GR_IMP_FLAG');
				if (grImp.some((v) => v !== null) && grImpFlag.some((v) => v !== null && v >= 0.5)) {
					const grRawBase = pick('GR');
					const grImpMasked = grImp.map((val, k) => {
						const isF = grImpFlag[k] !== null && grImpFlag[k]! >= 0.5;
						if (isF) return val;
						const adj =
							(k > 0 && grImpFlag[k - 1] !== null && grImpFlag[k - 1]! >= 0.5) ||
							(k + 1 < grImp.length && grImpFlag[k + 1] !== null && grImpFlag[k + 1]! >= 0.5);
						return adj ? (grRawBase[k] !== null ? grRawBase[k] : val) : null;
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'GR_IMP',
						x: decimateSvg(grImpMasked),
						y: svgDepth,
						xaxis: 'x',
						yaxis: 'y',
						connectgaps: false,
						line: { color: '#0284C7', width: 2.0, dash: '4px,2px' },
						hovertemplate: 'GR_IMP (Imputed): %{x:.1f} gAPI<extra></extra>'
					});
				}
			}
			const showVshBaselines =
				workbench.singleWellStep === 'litho-poro' ||
				workbench.crossplotTemplateOverride === 'vsh-qc';
			if (showVshBaselines) {
				const grCleanLine = pick('GR_CLEAN_LINE');
				const grShaleLine = pick('GR_SHALE_LINE');
				if (grCleanLine.some((v) => v !== null)) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'GR_CLEAN',
						x: decimateSvg(grCleanLine),
						y: svgDepth,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#D97706', width: 1.4, dash: 'dash' },
						hovertemplate: 'GR Clean: %{x:.1f} gAPI<extra></extra>'
					});
				}
				if (grShaleLine.some((v) => v !== null)) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'GR_SHALE',
						x: decimateSvg(grShaleLine),
						y: svgDepth,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#059669', width: 1.4, dash: 'dash' },
						hovertemplate: 'GR Shale: %{x:.1f} gAPI<extra></extra>'
					});
				}
			}
		}

		// Track 1 Spectral GR overlay (POTA: 0-10%, THOR: 0-50 ppm, URAN: 0-20 ppm, CGR: 0-200 gAPI)
		if (showSpectralGr) {
			if (hasCgr) {
				const cgrArr = pick('CGR');
				if (cgrArr.length > 0 && cgrArr.some((v) => v !== null && v > 0)) {
					const cgrDec = decimateSvg(cgrArr);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'CGR',
						x: cgrDec,
						y: svgDepth,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: PETRO_COLORS.cgr, width: 1.2, dash: 'dash' },
						hovertemplate: 'CGR: %{x:.1f} gAPI<extra></extra>'
					});
				}
			}

			if (hasPota) {
				let potaData: (number | null)[] = [];
				for (const mnem of POTA_ALIASES) {
					const p = pick(mnem);
					if (p.some((v) => v !== null && v > 0)) {
						potaData = p;
						break;
					}
				}
				if (potaData.length > 0) {
					const potaDec = decimateSvg(potaData);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'POTA',
						x: potaDec.map((v) =>
							v !== null ? Math.max(0, Math.min(200, v * 20.0)) : null
						), // 0-10% -> 0-200
						customdata: potaDec,
						y: svgDepth,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: PETRO_COLORS.pota, width: 1.2 },
						hovertemplate: 'POTA: %{customdata:.2f} %<extra></extra>'
					});
				}
			}

			if (hasThor) {
				let thorData: (number | null)[] = [];
				for (const mnem of THOR_ALIASES) {
					const p = pick(mnem);
					if (p.some((v) => v !== null && v > 0)) {
						thorData = p;
						break;
					}
				}
				if (thorData.length > 0) {
					const thorDec = decimateSvg(thorData);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'THOR',
						x: thorDec.map((v) =>
							v !== null ? Math.max(0, Math.min(200, v * 4.0)) : null
						), // 0-50 ppm -> 0-200
						customdata: thorDec,
						y: svgDepth,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: PETRO_COLORS.thor, width: 1.2, dash: 'dash' },
						hovertemplate: 'THOR: %{customdata:.1f} ppm<extra></extra>'
					});
				}
			}

			if (hasUran) {
				let uranData: (number | null)[] = [];
				for (const mnem of URAN_ALIASES) {
					const p = pick(mnem);
					if (p.some((v) => v !== null && v > 0)) {
						uranData = p;
						break;
					}
				}
				if (uranData.length > 0) {
					const uranDec = decimateSvg(uranData);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'URAN',
						x: uranDec.map((v) =>
							v !== null ? Math.max(0, Math.min(200, v * 10.0)) : null
						), // 0-20 ppm -> 0-200
						customdata: uranDec,
						y: svgDepth,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: PETRO_COLORS.uran, width: 1.2, dash: 'dot' },
						hovertemplate: 'URAN: %{customdata:.1f} ppm<extra></extra>'
					});
				}
			}
		}
		const cali = pick('CALI');
		const bs = pick('BS');
		const hasBsCurve = bs.some((v) => v !== null);
		const hasCaliCurve = cali.some((v) => v !== null);
		const bsDec = hasBsCurve ? decimateSvg(bs) : [];
		const caliDec = hasCaliCurve ? decimateSvg(cali) : [];

		// Right-half (x = 100..200) CALI vs BS shading:
		// rose/red for washout (CALI > BS), teal for mudcake / tight hole (CALI < BS)
		if (hasBsCurve && hasCaliCurve) {
			const caliFill = buildCaliBsFillSeries(caliDec, bsDec, svgDepth);
			if (caliFill.hasWashout) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'CALI_WASHOUT_BASE',
					x: caliFill.bsX,
					y: caliFill.y,
					xaxis: 'x',
					yaxis: 'y',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'CALI_WASHOUT',
					x: caliFill.washoutX,
					y: caliFill.y,
					xaxis: 'x',
					yaxis: 'y',
					fill: 'tonextx',
					fillcolor: 'rgba(239, 68, 68, 0.30)',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
			}
			if (caliFill.hasMudcake) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'CALI_MUDCAKE_BASE',
					x: caliFill.bsX,
					y: caliFill.y,
					xaxis: 'x',
					yaxis: 'y',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'CALI_MUDCAKE',
					x: caliFill.mudcakeX,
					y: caliFill.y,
					xaxis: 'x',
					yaxis: 'y',
					fill: 'tonextx',
					fillcolor: 'rgba(13, 148, 136, 0.28)',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
			}
		}

		if (hasBsCurve) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'BS',
				x: bsDec.map((v) => caliInToTrack1X(v)),
				customdata: bsDec,
				y: svgDepth,
				xaxis: 'x',
				yaxis: 'y',
				line: { color: '#475569', width: 1.05, dash: '4px,2px' },
				hovertemplate: 'BS: %{customdata:.2f} in<extra></extra>'
			});
		}
		if (hasCaliCurve) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'CALI',
				x: caliDec.map((v) => caliInToTrack1X(v)), // mapped onto right half 100-200 (6-16 in)
				customdata: caliDec,
				y: svgDepth,
				xaxis: 'x',
				yaxis: 'y',
				line: { color: '#1E293B', width: 1.15 },
				hovertemplate: 'CALI: %{customdata:.2f} in<extra></extra>'
			});
		}
		if (hasSp && showSp && spCurveKey) {
			const spArr = pick(spCurveKey);
			if (spArr.some((v) => v !== null)) {
				const spDec = decimateSvg(spArr);
				const { min: spLo, max: spHi } = spTrackRange;
				const spSpan = Math.max(1e-6, spHi - spLo);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: spCurveKey === 'SP_NORM' ? 'SP_NORM' : 'SP',
					x: spDec.map((v) =>
						v !== null ? Math.max(0, Math.min(200, ((v - spLo) / spSpan) * 200)) : null
					),
					customdata: spDec,
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: PETRO_COLORS.sp, width: 1.25, dash: 'dash' },
					hovertemplate: `${spCurveKey === 'SP_NORM' ? 'SP (detrended)' : 'SP'}: %{customdata:.1f} mV<extra></extra>`
				});
			}
		}
		const badholeArr =
			pick('BADHOLE').length > 0
				? pick('BADHOLE')
				: pick('BAD_HOLE').length > 0
					? pick('BAD_HOLE')
					: pick('BAD_HOLE_FLAG');
		if (badholeArr.some((v) => v !== null && v >= 0.5)) {
			// Use continuous 200 baseline and step to 186 only where BADHOLE >= 0.5
			// so Plotly 'tonextx' never bridges across unflagged (null) or gap-sentinel intervals.
			// Max-pool over svgStride so thin badhole flags are preserved without 50k+ SVG vertices.
			const bhBase = new Array(svgDepth.length).fill(200);
			const bhTop = sampleGrid.map((g) => {
				if (g.visIdx < 0) return 200;
				for (let j = g.visIdx; j < g.visEndIdx; j++) {
					const v = badholeArr[j];
					if (v !== null && v >= 0.5) return 186;
				}
				return 200;
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'BADHOLE_BASE',
				x: bhBase,
				y: svgDepth,
				xaxis: 'x',
				yaxis: 'y',
				line: { width: 0, color: 'rgba(0,0,0,0)', shape: 'hv' },
				hoverinfo: 'skip',
				showlegend: false
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'BADHOLE',
				x: bhTop,
				y: svgDepth,
				xaxis: 'x',
				yaxis: 'y',
				fill: 'tonextx',
				fillcolor: fluidEnc.badhole.fillcolor,
				...(fluidEnc.badhole.fillpattern ? { fillpattern: fluidEnc.badhole.fillpattern } : {}),
				line: { width: 0, color: 'rgba(0,0,0,0)', shape: 'hv' },
				hoverinfo: 'skip',
				showlegend: false
			});
		}

		// Track 2 (xaxis2): Resistivity (Log 0.2 - 2000 ohm.m)
		// Industry standard 4-curve radial array:
		// Deep (RT, solid red), Medium (RM, dashed blue), Shallow (RS, dotted teal), Flushed-Zone (RXO, dash-dot amber)
		const resistivitySpecs: Array<{
			primary: string;
			aliases: readonly string[];
			color: string;
			dash: string;
			width: number;
		}> = [
			{
				primary: 'RT',
				aliases: RT_ALIASES.slice(1),
				color: PETRO_COLORS.rt,
				dash: 'solid',
				width: 1.4
			},
			{
				primary: 'RM',
				aliases: RM_ALIASES.slice(1),
				color: PETRO_COLORS.rm,
				dash: '4px,2px',
				width: 1.3
			},
			{
				primary: 'RS',
				aliases: RS_ALIASES.slice(1),
				color: PETRO_COLORS.rs,
				dash: 'dot',
				width: 1.25
			},
			{
				primary: 'RXO',
				aliases: RXO_ALIASES.slice(1),
				color: PETRO_COLORS.rxo,
				dash: 'dashdot',
				width: 1.25
			}
		];

		const resolvedRes: Array<{
			spec: (typeof resistivitySpecs)[number];
			activeMnem: string;
			arr: Array<number | null>;
		}> = [];
		for (const spec of resistivitySpecs) {
			let activeMnem = spec.primary;
			let arr = pick(spec.primary);
			if (!arr.some((v) => v !== null && v > 0)) {
				for (const alias of spec.aliases) {
					const altArr = pick(alias);
					if (altArr.some((v) => v !== null && v > 0)) {
						activeMnem = alias;
						arr = altArr;
						break;
					}
				}
			}
			if (arr.some((v) => v !== null && v > 0)) {
				resolvedRes.push({ spec, activeMnem, arr });
			}
		}

		// Deduplicate legacy alias copies where RS was cloned identically from RXO
		const rxoEntry = resolvedRes.find((r) => r.spec.primary === 'RXO');
		for (const item of resolvedRes) {
			if (item.spec.primary === 'RS' && rxoEntry) {
				let same = true;
				let compared = 0;
				for (let k = 0; k < item.arr.length; k++) {
					const a = item.arr[k];
					const b = rxoEntry.arr[k];
					if (a !== null && b !== null) {
						compared++;
						if (Math.abs(a - b) > 1e-6 * Math.max(1, Math.abs(a))) {
							same = false;
							break;
						}
					} else if (a !== b) {
						same = false;
						break;
					}
				}
				if (same && compared > 0) continue;
			}
			const dimForTs = tsOverlayActive && item.spec.primary !== 'RT';
			const arrDec = decimateSvg(item.arr);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: item.activeMnem,
				x: arrDec.map((v) => (v !== null && v > 0 ? v : null)),
				y: svgDepth,
				xaxis: 'x2',
				yaxis: 'y',
				opacity: dimForTs ? 0.22 : 1.0,
				line: { color: item.spec.color, width: item.spec.width, dash: item.spec.dash },
				hovertemplate: `${item.activeMnem}: %{x:.2f} ohm.m<extra></extra>`
			});
		}

		const rtEnvCorr = pick('RT_ENV_CORR');
		if (showEnvCorrections && rtEnvCorr.some((v) => v !== null && v > 0)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RT_ENV_CORR',
				x: decimateSvg(rtEnvCorr).map((v) => (v !== null && v > 0 ? v : null)),
				y: svgDepth,
				xaxis: 'x2',
				yaxis: 'y',
				line: { color: PETRO_COLORS.rt, width: 1.7, dash: 'dash' },
				hovertemplate: 'RT_ENV_CORR: %{x:.2f} ohm.m<extra></extra>'
			});
		}

		const rxoEst = pick('RXO_EST');
		if (showEnvCorrections && rxoEst.some((v) => v !== null && v > 0)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RXO_EST',
				x: decimateSvg(rxoEst).map((v) => (v !== null && v > 0 ? v : null)),
				y: svgDepth,
				xaxis: 'x2',
				yaxis: 'y',
				opacity: tsOverlayActive ? 0.22 : 0.9,
				line: { color: PETRO_COLORS.rxoEst, width: 1.35, dash: '3px,2px' },
				hovertemplate: 'RXO_EST: %{x:.2f} ohm.m<extra></extra>'
			});
		}

		if (imputedOverlayActive) {
			const rtImp = pick('RT_IMP');
			const rtImpFlag = pick('RT_IMP_FLAG');
			if (
				rtImp.some((v) => v !== null && v > 0) &&
				rtImpFlag.some((v) => v !== null && v >= 0.5)
			) {
				const rtBase = pick('RT');
				const rtImpMasked = rtImp.map((val, k) => {
					const isF = rtImpFlag[k] !== null && rtImpFlag[k]! >= 0.5;
					if (isF) return val !== null && val > 0 ? val : null;
					const adj =
						(k > 0 && rtImpFlag[k - 1] !== null && rtImpFlag[k - 1]! >= 0.5) ||
						(k + 1 < rtImp.length && rtImpFlag[k + 1] !== null && rtImpFlag[k + 1]! >= 0.5);
					const b = rtBase[k];
					return adj ? (b !== null && b > 0 ? b : val !== null && val > 0 ? val : null) : null;
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RT_IMP',
					x: decimateSvg(rtImpMasked),
					y: svgDepth,
					xaxis: 'x2',
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#0284C7', width: 2.0, dash: '4px,2px' },
					hovertemplate: 'RT_IMP (Imputed): %{x:.2f} ohm.m<extra></extra>'
				});
			}
		}

		if (tsOverlayActive) {
			const rtMod = pick('RT_MOD');
			if (rtMod.some((v) => v !== null && v > 0)) {
				const rtModDec = decimateSvg(rtMod);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RT_MOD',
					x: rtModDec.map((v) => (v !== null && v > 0 ? v : null)),
					y: svgDepth,
					xaxis: 'x2',
					yaxis: 'y',
					connectgaps: false,
					line: { color: PETRO_COLORS.rtMod, width: 1.65, dash: '4px,2px' },
					hovertemplate: 'RT_MOD (Hagiwara TS): %{x:.2f} ohm.m<extra></extra>'
				});
			}
			const rsandTs = pick('RSAND_TS');
			if (rsandTs.some((v) => v !== null && v > 0)) {
				const rsandDec = decimateSvg(rsandTs);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RSAND_TS',
					x: rsandDec.map((v) => (v !== null && v > 0 ? v : null)),
					y: svgDepth,
					xaxis: 'x2',
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#0D9488', width: 1.6, dash: '2px,2px' },
					hovertemplate: 'RSAND_TS (Sand Lamina): %{x:.2f} ohm.m<extra></extra>'
				});
			}
		}

		// Passey Porosity-Equivalent Resistivity Overlay on Track 2 (when in TOC step or DELTA_LOG_R present)
		const dlogr = pick('DELTA_LOG_R');
		if (showToc && dlogr.some((v) => v !== null)) {
			let rtVals = pick('RT');
			if (!rtVals.some((v) => v !== null && v > 0)) {
				for (const mnem of [
					'RD',
					'RDEP',
					'RDEEP',
					'LLD',
					'AHT90',
					'AT90',
					'ILD',
					'RES_DEEP'
				]) {
					const alt = pick(mnem);
					if (alt.some((v) => v !== null && v > 0)) {
						rtVals = alt;
						break;
					}
				}
			}
			if (rtVals.some((v) => v !== null && v > 0)) {
				const rPoro = rtVals.map((r, i) => {
					const dlr = dlogr[i];
					if (r !== null && r > 0 && dlr !== null && Number.isFinite(dlr)) {
						const val = r / Math.pow(10, dlr);
						return Number.isFinite(val) && val > 0 ? val : null;
					}
					return null;
				});
				if (rPoro.some((v) => v !== null)) {
					const rPoroDec = decimateSvg(rPoro);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'R_poro (Passey)',
						x: rPoroDec.map((v) => (v !== null && v > 0 ? v : null)),
						y: svgDepth,
						xaxis: 'x2',
						yaxis: 'y',
						line: { color: '#0284c7', width: 1.6, dash: '4px,2px' },
						hovertemplate: 'R_poro (Passey Overlay): %{x:.2f} ohm.m<extra></extra>'
					});
				}
			}
		}

		// Track 3 (xaxis3): NPHI (0.45 -> -0.15, right-to-left), RHOB (1.95 -> 2.95, left-to-right),
		// DTC (140 -> 40 us/ft, right-to-left), PEF (0 -> 10 b/e, left-to-right), and DRHO (-0.25 -> 0.25 g/cc, left-to-right)
		// Normalize onto NPHI scale [0.45 -> -0.15]: x_eq = 0.45 - ((val - min) / (max - min)) * 0.6
		const nphi = pick('NPHI');
		const rhob = pick('RHOB');
		const nphiEnvCorr = pick('NPHI_ENV_CORR');
		const rhobEnvCorr = pick('RHOB_ENV_CORR');
		let activeDtcMnem = 'DTC';
		let dtc = pick('DTC');
		if (!dtc.some((v) => v !== null && v > 0)) {
			for (const alias of DTC_ALIASES) {
				const alt = pick(alias);
				if (alt.some((v) => v !== null && v > 0)) {
					activeDtcMnem = alias;
					dtc = alt;
					break;
				}
			}
		}
		let pef = pick('PEF');
		if (!pef.some((v) => v !== null && v >= 0)) {
			for (const alias of PEF_ALIASES.slice(1)) {
				const alt = pick(alias);
				if (alt.some((v) => v !== null && v >= 0)) {
					pef = alt;
					break;
				}
			}
		}
		let drho = pick('DRHO');
		if (!drho.some((v) => v !== null)) {
			for (const alias of DRHO_ALIASES.slice(1)) {
				const alt = pick(alias);
				if (alt.some((v) => v !== null)) {
					drho = alt;
					break;
				}
			}
		}
		const rhobAsNphi = rhob.map((r) => rhobToTrack3X(r, rhobScale));
		const dtcAsNphi = dtc.map((v) =>
			v !== null && v > 0 ? 0.45 - ((140 - v) / (140 - 40)) * 0.6 : null
		);
		const pefAsNphi = pef.map((p) => (p !== null && p >= 0 ? 0.45 - (p / 10.0) * 0.6 : null));
		const drhoAsNphi = drho.map((d) =>
			d !== null ? 0.45 - ((d - -0.25) / (0.25 - -0.25)) * 0.6 : null
		);

		if (nphi.length && rhob.length) {
			// Gas Crossover Shading: fill yellow ONLY where NPHI crosses to the right of RHOB (nphi < rhobAsNphi).
			// Pinch base === top at the exact start and end depths of every valid interval so null/gap intervals show nothing.
			const nphiFill = decimateSvg(nphi);
			const rhobEqFill = decimateSvg(rhobAsNphi);
			const gasTopRaw = svgDepth.map((_, i) => {
				const n = nphiFill[i];
				const rEq = rhobEqFill[i];
				return n !== null && Number.isFinite(n) && rEq !== null && Number.isFinite(rEq)
					? n < rEq
						? rEq
						: n
					: null;
			});
			const gasPinched = buildPairPinchedFill(nphiFill, gasTopRaw, svgDepth, 0.45);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GAS_XOVER_BASE',
				x: gasPinched.baseX,
				y: gasPinched.y,
				xaxis: 'x3',
				yaxis: 'y',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GAS_XOVER',
				x: gasPinched.topX,
				y: gasPinched.y,
				xaxis: 'x3',
				yaxis: 'y',
				fill: 'tonextx',
				fillcolor: fluidEnc.gasXover.fillcolor,
				...(fluidEnc.gasXover.fillpattern ? { fillpattern: fluidEnc.gasXover.fillpattern } : {}),
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
		}

		// Light fill from DRHO = 0 (which maps to 0.15 on Track 3's [0.45 -> -0.15] scale) to DRHO curve
		if (drho.some((v) => v !== null)) {
			const drhoZeroEq = 0.15;
			const drhoPinched = buildZeroPinchedFill(decimateSvg(drhoAsNphi), svgDepth, drhoZeroEq);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'DRHO_ZERO_BASE',
				x: drhoPinched.y.map(() => drhoZeroEq),
				y: drhoPinched.y,
				xaxis: 'x3',
				yaxis: 'y',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'DRHO_FILL',
				x: drhoPinched.x,
				y: drhoPinched.y,
				xaxis: 'x3',
				yaxis: 'y',
				fill: 'tonextx',
				fillcolor: 'rgba(245, 158, 11, 0.16)',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
		}

		if (pef.some((v) => v !== null && v >= 0)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PEF',
				x: decimateSvg(pefAsNphi),
				customdata: decimateSvg(pef),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: 'rgba(168, 85, 247, 0.55)', width: 1.0, dash: 'dot' },
				hovertemplate: 'PEF: %{customdata:.2f} b/e<extra></extra>'
			});
		}
		if (drho.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'DRHO',
				x: decimateSvg(drhoAsNphi),
				customdata: decimateSvg(drho),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: 'rgba(217, 119, 6, 0.6)', width: 1.0, dash: 'dot' },
				hovertemplate: 'DRHO: %{customdata:.3f} g/cc<extra></extra>'
			});
		}
		if (nphi.length) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI',
				x: decimateSvg(nphi),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: PETRO_COLORS.nphi, width: 1.45, dash: '4px,2px' },
				hovertemplate: 'NPHI: %{x:.3f} v/v<extra></extra>'
			});
		}
		if (showEnvCorrections && nphiEnvCorr.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI_ENV_CORR',
				x: decimateSvg(nphiEnvCorr),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: PETRO_COLORS.nphi, width: 1.7, dash: 'dash' },
				hovertemplate: 'NPHI_ENV_CORR: %{x:.3f} v/v<extra></extra>'
			});
		}
		const nphiEnh = pick('NPHI_ENH');
		if (enhancedOverlayActive && nphiEnh.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI_ENH',
				x: decimateSvg(nphiEnh),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: '#2563EB', width: 1.1 },
				hovertemplate: 'NPHI_ENH: %{x:.3f} v/v<extra></extra>'
			});
		}
		if (rhob.length) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB',
				x: decimateSvg(rhobAsNphi),
				customdata: decimateSvg(rhob),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: PETRO_COLORS.rhob, width: 1.45 },
				hovertemplate: 'RHOB: %{customdata:.3f} g/cc<extra></extra>'
			});
		}
		if (showEnvCorrections && rhobEnvCorr.some((v) => v !== null)) {
			const rhobEnvAsNphi = rhobEnvCorr.map((r) => rhobToTrack3X(r, rhobScale));
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB_ENV_CORR',
				x: decimateSvg(rhobEnvAsNphi),
				customdata: decimateSvg(rhobEnvCorr),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: PETRO_COLORS.rhob, width: 1.7, dash: 'dash' },
				hovertemplate: 'RHOB_ENV_CORR: %{customdata:.3f} g/cc<extra></extra>'
			});
		}
		const rhobEnh = pick('RHOB_ENH');
		if (enhancedOverlayActive && rhobEnh.some((v) => v !== null)) {
			const rhobEnhDec = decimateSvg(rhobEnh);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB_ENH',
				x: rhobEnhDec.map((r) => rhobToTrack3X(r, rhobScale)),
				customdata: rhobEnhDec,
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: '#DC2626', width: 1.1 },
				hovertemplate: 'RHOB_ENH: %{customdata:.3f} g/cc<extra></extra>'
			});
		}
		if (showDtc && dtc.some((v) => v !== null && v > 0)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: activeDtcMnem,
				x: decimateSvg(dtcAsNphi),
				customdata: decimateSvg(dtc),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: PETRO_COLORS.dt, width: 1.35, dash: '5px,2px,1.5px,2px' },
				hovertemplate: `${activeDtcMnem}: %{customdata:.1f} µs/ft<extra></extra>`
			});
		}
		if (hcCorrectionActive) {
			const nphiHc = pick('NPHI_HC');
			const rhobHc = pick('RHOB_HC');
			if (nphiHc.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'NPHI_HC',
					x: decimateSvg(nphiHc),
					y: svgDepth,
					xaxis: 'x3',
					yaxis: 'y',
					line: { color: '#1D4ED8', width: 1.1, dash: 'dot' },
					hovertemplate: 'NPHI_HC: %{x:.3f}<extra></extra>'
				});
			}
			if (rhobHc.some((v) => v !== null)) {
				const rhobHcDec = decimateSvg(rhobHc);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RHOB_HC',
					x: rhobHcDec.map((r) => rhobToTrack3X(r, rhobScale)),
					customdata: rhobHcDec,
					y: svgDepth,
					xaxis: 'x3',
					yaxis: 'y',
					line: { color: '#B91C1C', width: 1.1, dash: 'dot' },
					hovertemplate: 'RHOB_HC: %{customdata:.3f} g/cc<extra></extra>'
				});
			}
		}
		// Helper: mask reconstructed curve strictly to repaired intervals + 1 anchor vertex on each
		// shoulder so Track 3 stays uncluttered in good hole while connecting cleanly at boundaries.
		const maskReconWithAnchors = (
			corrVals: (number | null)[],
			baseVals: (number | null)[],
			flagVals: (number | null)[]
		): (number | null)[] => {
			const nV = corrVals.length;
			const isRep = flagVals.map((f) => f !== null && f >= 0.5);
			return corrVals.map((val, k) => {
				if (isRep[k]) return val;
				const adjRep = (k > 0 && isRep[k - 1]) || (k + 1 < nV && isRep[k + 1]);
				if (adjRep) return baseVals[k] !== null ? baseVals[k] : val;
				return null;
			});
		};
		// Overlay badhole-reconstructed RHOB_DEN_CORR and continuous RHOB_SYN QC curve on Track 3 when present
		const rhobDenCorr = pick('RHOB_DEN_CORR');
		const denCorrFlag = pick('DEN_CORR_FLAG');
		if (
			showBadholeRecon &&
			rhobDenCorr.some((v) => v !== null) &&
			denCorrFlag.some((v) => v !== null && v >= 0.5)
		) {
			const rhobSyn = pick('RHOB_SYN');
			if (rhobSyn.some((v) => v !== null)) {
				const rhobSynDec = decimateSvg(rhobSyn);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RHOB_SYN',
					x: rhobSynDec.map((r) => rhobToTrack3X(r, rhobScale)),
					customdata: rhobSynDec,
					y: svgDepth,
					xaxis: 'x3',
					yaxis: 'y',
					line: { color: 'rgba(217, 119, 6, 0.45)', width: 1.0, dash: 'dot' },
					hovertemplate: 'RHOB_SYN (QC): %{customdata:.3f} g/cc<extra></extra>'
				});
			}
			const rhobAnchorSrc = hcCorrectionActive && pick('RHOB_HC').some((v) => v !== null) ? pick('RHOB_HC') : rhob;
			const rhobDenAnchored = maskReconWithAnchors(rhobDenCorr, rhobAnchorSrc, denCorrFlag);
			const rhobDenDec = decimateSvg(rhobDenAnchored);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB_DEN_CORR',
				x: rhobDenDec.map((r) => rhobToTrack3X(r, rhobScale)),
				customdata: rhobDenDec,
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#D97706', width: 1.5, dash: '4px,2px' },
				hovertemplate: 'RHOB_DEN_CORR: %{customdata:.3f} g/cc<extra></extra>'
			});
		}
		// Overlay badhole-reconstructed NPHI_NEU_CORR and continuous NPHI_SYN QC curve on Track 3 when present
		const nphiNeuCorr = pick('NPHI_NEU_CORR');
		const neuCorrFlag = pick('NEU_CORR_FLAG');
		if (
			showBadholeRecon &&
			nphiNeuCorr.some((v) => v !== null) &&
			neuCorrFlag.some((v) => v !== null && v >= 0.5)
		) {
			const nphiSyn = pick('NPHI_SYN');
			if (nphiSyn.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'NPHI_SYN',
					x: decimateSvg(nphiSyn),
					y: svgDepth,
					xaxis: 'x3',
					yaxis: 'y',
					line: { color: 'rgba(2, 132, 199, 0.45)', width: 1.0, dash: 'dot' },
					hovertemplate: 'NPHI_SYN (QC): %{x:.3f} v/v<extra></extra>'
				});
			}
			const nphiAnchorSrc = hcCorrectionActive && pick('NPHI_HC').some((v) => v !== null) ? pick('NPHI_HC') : nphi;
			const nphiNeuAnchored = maskReconWithAnchors(nphiNeuCorr, nphiAnchorSrc, neuCorrFlag);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI_NEU_CORR',
				x: decimateSvg(nphiNeuAnchored),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#0284C7', width: 1.5, dash: '4px,2px' },
				hovertemplate: 'NPHI_NEU_CORR: %{x:.3f} v/v<extra></extra>'
			});
		}
		// Overlay QA/QC Missing-Data Imputed segments (*_IMP masked to *_IMP_FLAG == 1) on Track 3
		if (imputedOverlayActive) {
			const rhobImp = pick('RHOB_IMP');
			const rhobImpFlag = pick('RHOB_IMP_FLAG');
			if (
				rhobImp.some((v) => v !== null) &&
				rhobImpFlag.some((v) => v !== null && v >= 0.5)
			) {
				const rhobImpAnchored = maskReconWithAnchors(rhobImp, rhob, rhobImpFlag);
				const rhobImpDec = decimateSvg(rhobImpAnchored);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RHOB_IMP',
					x: rhobImpDec.map((r) => rhobToTrack3X(r, rhobScale)),
					customdata: rhobImpDec,
					y: svgDepth,
					xaxis: 'x3',
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#E11D48', width: 2.0, dash: '4px,2px' },
					hovertemplate: 'RHOB_IMP (Imputed): %{customdata:.3f} g/cc<extra></extra>'
				});
			}
			const nphiImp = pick('NPHI_IMP');
			const nphiImpFlag = pick('NPHI_IMP_FLAG');
			if (
				nphiImp.some((v) => v !== null) &&
				nphiImpFlag.some((v) => v !== null && v >= 0.5)
			) {
				const nphiImpAnchored = maskReconWithAnchors(nphiImp, nphi, nphiImpFlag);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'NPHI_IMP',
					x: decimateSvg(nphiImpAnchored),
					y: svgDepth,
					xaxis: 'x3',
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#0891B2', width: 2.0, dash: '4px,2px' },
					hovertemplate: 'NPHI_IMP (Imputed): %{x:.3f} v/v<extra></extra>'
				});
			}
			const dtcImp = pick('DTC_IMP');
			const dtcImpFlag = pick('DTC_IMP_FLAG');
			if (
				showDtc &&
				dtcImp.some((v) => v !== null && v > 0) &&
				dtcImpFlag.some((v) => v !== null && v >= 0.5)
			) {
				const dtcImpAnchored = maskReconWithAnchors(dtcImp, dtc, dtcImpFlag);
				const dtcImpDec = decimateSvg(dtcImpAnchored);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'DTC_IMP',
					x: dtcImpDec.map((d) =>
						d !== null && d > 0 ? 0.45 - ((140 - d) / (140 - 40)) * 0.6 : null
					),
					customdata: dtcImpDec,
					y: svgDepth,
					xaxis: 'x3',
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#059669', width: 2.0, dash: '4px,2px' },
					hovertemplate: 'DTC_IMP (Imputed): %{customdata:.1f} µs/ft<extra></extra>'
				});
			}
		}
		// Overlay badhole-reconstructed DTC_CORR on Track 3 when DTC is shown and repaired
		const dtcCorr = pick('DTC_CORR');
		const dtcCorrFlag = pick('DTC_CORR_FLAG');
		if (
			showDtc &&
			dtcCorr.some((v) => v !== null) &&
			dtcCorrFlag.some((v) => v !== null && v >= 0.5)
		) {
			const dtcCorrDec = decimateSvg(dtcCorr);
			const dtcCorrPos = dtcCorrDec.filter((v): v is number => v !== null && v > 0);
			const dtcCorrIsMetric =
				dtcCorrPos.length > 0 &&
				dtcCorrPos.slice().sort((a, b) => a - b)[Math.floor(dtcCorrPos.length / 2)] > 220;
			const dtcCorrScale = dtcCorrIsMetric ? 3.28084 : 1.0;
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'DTC_CORR',
				x: dtcCorrDec.map((v) =>
					v !== null && v > 0 ? 0.45 - ((140 - v / dtcCorrScale) / (140 - 40)) * 0.6 : null
				),
				customdata: dtcCorrDec,
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: '#9333EA', width: 1.35, dash: '4px,2px' },
				hovertemplate: `DTC_CORR: %{customdata:.1f} ${dtcCorrIsMetric ? 'µs/m' : 'µs/ft'}<extra></extra>`
			});
		}

		// Track 4 (xaxis4): Evaluated Lithology (stacked mineral volumes, 0 -> 1 v/v matrix)
		const phit = pick('PHIT');
		const phitConstructed = pick('PHIT_CONSTRUCTED');
		const phie = pick('PHIE');
		const isMultiMineral = workbench.lithoParams.model === 'multi_mineral';
		const lithoToPlot = activeLithoSpecs;
		if (lithoToPlot.length > 0) {
			const rawLithArrs = lithoToPlot.map(({ arr }) => decimateSvg(arr));
			const decPhitForLitho = decimateSvg(phit);
			const includePoreInLitho =
				showFluidInPore &&
				decPhitForLitho.some((v) => v !== null && Number.isFinite(v));
			const decLithArrs = scaleLithologyForPlot(
				rawLithArrs,
				decPhitForLitho,
				includePoreInLitho
			);
			const hasLithAt = (idx: number) =>
				idx >= 0 &&
				idx < svgDepth.length &&
				decLithArrs.some((da) => da[idx] !== null && Number.isFinite(da[idx]!));

			// Build zero-pinched depth and volume arrays so stacked 'tozerox'/'tonextx' mineral fills
			// step horizontally to 0 at the exact boundary of any null or filtered-out interval.
			const lithFillDepth: number[] = [];
			const lithPinchedVols: number[][] = lithoToPlot.map(() => []);
			for (let i = 0; i < svgDepth.length; i++) {
				const d = svgDepth[i];
				if (hasLithAt(i)) {
					if (!hasLithAt(i - 1)) {
						lithFillDepth.push(d);
						for (let m = 0; m < lithoToPlot.length; m++) lithPinchedVols[m].push(0);
					}
					lithFillDepth.push(d);
					for (let m = 0; m < lithoToPlot.length; m++) {
						const v = decLithArrs[m][i];
						lithPinchedVols[m].push(v !== null && Number.isFinite(v) && v > 0 ? v : 0);
					}
					if (!hasLithAt(i + 1)) {
						lithFillDepth.push(d);
						for (let m = 0; m < lithoToPlot.length; m++) lithPinchedVols[m].push(0);
					}
				} else {
					lithFillDepth.push(d);
					for (let m = 0; m < lithoToPlot.length; m++) lithPinchedVols[m].push(0);
				}
			}

			let cumFillVol = new Array(lithFillDepth.length).fill(0);
			let cumStrokeVol = new Array(svgDepth.length).fill(0);
			let hasPrevLithTrace = false;
			const strokeTraces: any[] = [];

			// Push all stacked fill traces consecutively FIRST so Plotly 'tonextx' always fills
			// against the immediately preceding *_FILL trace (which shares lithFillDepth and has no nulls),
			// then push the stroke/hover line traces afterwards.
			for (let m = 0; m < lithoToPlot.length; m++) {
				const { spec } = lithoToPlot[m];
				const pinchedRaw = lithPinchedVols[m];
				const nextFillCum = lithFillDepth.map((_, i) =>
					Math.min(1, cumFillVol[i] + pinchedRaw[i])
				);

				const decArr = decLithArrs[m];
				const rawArr = rawLithArrs[m];
				const rawStrokeVals = svgDepth.map((_, i) => {
					const v = decArr[i];
					return v !== null && Number.isFinite(v) && v > 0 ? v : 0;
				});
				const nextStrokeCum = svgDepth.map((_, i) =>
					Math.min(1, cumStrokeVol[i] + rawStrokeVals[i])
				);

				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${spec.mnemonic}_FILL`,
					x: nextFillCum,
					y: lithFillDepth,
					xaxis: 'x4',
					yaxis: 'y',
					fill: hasPrevLithTrace ? 'tonextx' : 'tozerox',
					fillcolor: spec.fillRgba,
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				strokeTraces.push({
					type: 'scatter',
					mode: 'lines',
					name: spec.mnemonic,
					// Only plot stroke & hover where the mineral has non-zero volume (>0.001 v/v)
					// so zero-volume minerals (e.g. VCALC=0 in clastics) never hijack hover tooltips.
					x: svgDepth.map((_, i) =>
						hasLithAt(i) && rawStrokeVals[i] > 1e-3 ? nextStrokeCum[i] : null
					),
					customdata: includePoreInLitho
						? decArr.map((bulk, i) => [bulk, rawArr[i]])
						: decArr,
					y: svgDepth,
					xaxis: 'x4',
					yaxis: 'y',
					connectgaps: false,
					line: { color: spec.strokeHex, width: 0.9 },
					hovertemplate: includePoreInLitho
						? `${spec.mnemonic} (${spec.shortLabel}): %{customdata[0]:.3f} v/v bulk (%{customdata[1]:.3f} matrix)<extra></extra>`
						: `${spec.mnemonic} (${spec.shortLabel}): %{customdata:.3f} v/v (matrix)<extra></extra>`
				});

				cumFillVol = nextFillCum;
				cumStrokeVol = nextStrokeCum;
				hasPrevLithTrace = true;
			}
			traces.push(...strokeTraces);
		}

		// Pore fluids stacked on top of the mineral matrix so the lithology track reads
		// as "matrix + hydrocarbon + water = 1 v/v". VOIL / VGAS are bulk v/v volumes
		// (already PHIT x (1 - Sw)), so they are drawn as-is; water is the residual
		// pore volume PHIT x Sw and is stacked last.
		const hydrocarbonCurves = ['VOIL', 'VGAS'] as const;
		const hydrocarbonArrs = hydrocarbonCurves.map((m) => pick(m));
		const decPhitForFluid = decimateSvg(phit);
		// Water band = PHIT x SWT (total basis). SWE is never substituted here because PHIT x SWE is invalid.
		const swArr = pick('SWT');
		const decSw = decimateSvg(swArr);
		const hasFluidData =
			hydrocarbonArrs.some((arr) => arr.some((v) => v !== null)) ||
			swArr.some((v) => v !== null);
		if (showFluidInPore && hasFluidData) {
			// Water band = PHIT x Sw (residual pore volume).
			const waterArr: (number | null)[] = decPhitForFluid.map((phi, i) => {
				const sw = decSw[i];
				return phi !== null && sw !== null && Number.isFinite(sw) ? phi * sw : null;
			});
			const decHydrocarbonArrs = hydrocarbonArrs.map((arr) => decimateSvg(arr));
			const stack = stackFluidPoreVolumes(decHydrocarbonArrs, decPhitForFluid, waterArr);
			const bandNames = [...hydrocarbonCurves, 'VWATER'];
			const bandRgba: Record<string, string> = {
				VOIL: fluidEnc.oil.poreFill,
				VGAS: fluidEnc.gas.poreFill,
				VWATER: fluidEnc.water.fill
			};
			const bandPatterns: Record<string, typeof fluidEnc.gas.fillpattern> = {
				VOIL: fluidEnc.oil.fillpattern,
				VGAS: fluidEnc.gas.fillpattern
			};

			// Zero-pinch the fluid stack onto the same depth grid as the mineral fills so
			// 'tonexty' fills never bridge a null interval.
			const fluidDepth: number[] = [];
			const fluidBase: number[] = [];
			const fluidTops: number[][] = bandNames.map(() => []);
			const hasFluidAt = (idx: number) =>
				idx >= 0 &&
				idx < svgDepth.length &&
				stack.base[idx] !== null &&
				Number.isFinite(stack.base[idx]!);

			for (let i = 0; i < svgDepth.length; i++) {
				const d = svgDepth[i];
				if (hasFluidAt(i)) {
					const b = stack.base[i]!;
					if (!hasFluidAt(i - 1)) {
						fluidDepth.push(d);
						fluidBase.push(b);
						for (const arr of fluidTops) arr.push(b);
					}
					fluidDepth.push(d);
					fluidBase.push(b);
					for (let f = 0; f < bandNames.length; f++) {
						const t = stack.tops[f][i];
						fluidTops[f].push(t !== null && Number.isFinite(t) ? t : b);
					}
					if (!hasFluidAt(i + 1)) {
						fluidDepth.push(d);
						fluidBase.push(b);
						for (const arr of fluidTops) arr.push(b);
					}
				} else {
					const prev = fluidBase.length ? fluidBase[fluidBase.length - 1] : 0;
					fluidDepth.push(d);
					fluidBase.push(prev);
					for (const arr of fluidTops) arr.push(prev);
				}
			}

			// Invisible base line at the matrix top; the first fluid fill stacks against it.
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'FLUID_BASE',
				x: fluidBase,
				y: fluidDepth,
				xaxis: 'x4',
				yaxis: 'y',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});

			for (let f = 0; f < bandNames.length; f++) {
				const mnemonic = bandNames[f];
				const pattern = bandPatterns[mnemonic];
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${mnemonic}_PORE_FILL`,
					x: fluidTops[f],
					y: fluidDepth,
					xaxis: 'x4',
					yaxis: 'y',
					// 'tonexty' fills back to the previous trace (matrix top, then each fluid band),
					// so the stack reads as matrix -> oil -> gas -> water without gaps.
					fill: 'tonexty',
					fillcolor: bandRgba[mnemonic],
					...(pattern ? { fillpattern: pattern } : {}),
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
			}
		}

		// Track 5 (xaxis5): porosity in true v/v on its own 0 -> 0.5 axis.
		// customdata always carries the true v/v value for hover precision.
		const poroTrackX = (arr: (number | null)[]): (number | null)[] => arr;

		// Shaded P90–P10 porosity uncertainty ribbon rendered underneath PHIT/PHIE & core plugs
		// so core-vs-uncertainty calibration is immediately legible.
		// Uses buildPairPinchedFill so null gaps pinch to zero area instead of drawing
		// stray vertical tonextx return chords across the track.
		if (cpiUncertaintyActive) {
			const useEffUnc = workbench.resSumParams.satBasis === 'effective';
			const phiP10Key = useEffUnc ? 'PHIE_P10' : 'PHIT_P10';
			const phiP90Key = useEffUnc ? 'PHIE_P90' : 'PHIT_P90';
			const phiUncLabel = useEffUnc ? 'PHIE' : 'PHIT';
			const phiP10 = pick(phiP10Key);
			const phiP90 = pick(phiP90Key);
			if (phiP10.some((v) => v !== null) && phiP90.some((v) => v !== null)) {
				const phiLowDec = decimateSvg(phiP10); // 10th stat pct = PRMS P90 (Low)
				const phiHighDec = decimateSvg(phiP90); // 90th stat pct = PRMS P10 (High)
				const phiBandLow = phiLowDec.map((lo, idx) => {
					const hi = phiHighDec[idx];
					return lo !== null && Number.isFinite(lo) && hi !== null && Number.isFinite(hi)
						? Math.min(lo, hi)
						: null;
				});
				const phiBandHigh = phiHighDec.map((hi, idx) => {
					const lo = phiLowDec[idx];
					return lo !== null && Number.isFinite(lo) && hi !== null && Number.isFinite(hi)
						? Math.max(lo, hi)
						: null;
				});
				const phiPinched = buildPairPinchedFill(phiBandLow, phiBandHigh, svgDepth, 0);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${phiUncLabel}_UNC_BASE`,
					x: phiPinched.baseX,
					y: phiPinched.y,
					xaxis: 'x5',
					yaxis: 'y',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${phiUncLabel}_UNC_BAND`,
					x: phiPinched.topX,
					y: phiPinched.y,
					xaxis: 'x5',
					yaxis: 'y',
					fill: 'tonextx',
					fillcolor: 'rgba(99, 102, 241, 0.22)',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${phiUncLabel}_P90_LOW`,
					x: poroTrackX(phiBandLow),
					customdata: phiBandLow,
					y: svgDepth,
					xaxis: 'x5',
					yaxis: 'y',
					line: { color: 'rgba(79, 70, 229, 0.55)', width: 0.9 },
					hovertemplate: `${phiUncLabel} P90 (Low): %{customdata:.3f} v/v<extra></extra>`
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${phiUncLabel}_P10_HIGH`,
					x: poroTrackX(phiBandHigh),
					customdata: phiBandHigh,
					y: svgDepth,
					xaxis: 'x5',
					yaxis: 'y',
					line: { color: 'rgba(79, 70, 229, 0.55)', width: 0.9 },
					hovertemplate: `${phiUncLabel} P10 (High): %{customdata:.3f} v/v<extra></extra>`
				});
			}
		}

		if (phit.some((v) => v !== null)) {
			const phitDec = decimateSvg(phit);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIT',
				x: poroTrackX(phitDec),
				customdata: phitDec,
				y: svgDepth,
				xaxis: 'x5',
				yaxis: 'y',
				line: { color: PETRO_COLORS.phit, width: 1.6 },
				hovertemplate: 'PHIT: %{customdata:.3f} v/v<extra></extra>'
			});
		}
		if (
			isMultiMineral &&
			phit.some((v) => v !== null) &&
			phitConstructed.some((v) => v !== null)
		) {
			const phitConstructedDec = decimateSvg(phitConstructed);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIT_CONSTRUCTED',
				x: poroTrackX(phitConstructedDec),
				customdata: phitConstructedDec,
				y: svgDepth,
				xaxis: 'x5',
				yaxis: 'y',
				line: { color: 'rgba(71, 85, 105, 0.72)', width: 1.2, dash: '5px,3px' },
				hovertemplate: 'PHIT (constructed): %{customdata:.3f} v/v<extra></extra>'
			});
		}
		if (phie.some((v) => v !== null)) {
			const phieDec = decimateSvg(phie);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIE',
				x: poroTrackX(phieDec),
				customdata: phieDec,
				y: svgDepth,
				xaxis: 'x5',
				yaxis: 'y',
				line: { color: PETRO_COLORS.phie, width: 1.2, dash: '4px,3px' },
				hovertemplate: 'PHIE: %{customdata:.3f} v/v<extra></extra>'
			});
		}

		if (imputedOverlayActive) {
			const rtImp = pick('RT_IMP');
			const rtImpFlag = pick('RT_IMP_FLAG');
			if (
				rtImp.some((v) => v !== null && v > 0) &&
				rtImpFlag.some((v) => v !== null && v >= 0.5)
			) {
				const rtBase = pick('RT');
				const rtImpMasked = rtImp.map((val, k) => {
					const isF = rtImpFlag[k] !== null && rtImpFlag[k]! >= 0.5;
					if (isF) return val !== null && val > 0 ? val : null;
					const adj =
						(k > 0 && rtImpFlag[k - 1] !== null && rtImpFlag[k - 1]! >= 0.5) ||
						(k + 1 < rtImp.length && rtImpFlag[k + 1] !== null && rtImpFlag[k + 1]! >= 0.5);
					const b = rtBase[k];
					return adj ? (b !== null && b > 0 ? b : val !== null && val > 0 ? val : null) : null;
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'RT_IMP',
					x: decimateSvg(rtImpMasked),
					y: svgDepth,
					xaxis: 'x2',
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#0284C7', width: 2.0, dash: '4px,2px' },
					hovertemplate: 'RT_IMP (Imputed): %{x:.2f} ohm.m<extra></extra>'
				});
			}
		}

		if (tsOverlayActive) {
			const phitSand = pick('PHIT_SAND');
			if (phitSand.some((v) => v !== null)) {
				const psandFill = decimateSvg(phitSand);
				if (phit.some((v) => v !== null)) {
					const phitFill = decimateSvg(phit);
					const upliftBaseRaw = svgDepth.map((_, i) => {
						const p = phitFill[i];
						const ps = psandFill[i];
						return p !== null &&
							Number.isFinite(p) &&
							ps !== null &&
							Number.isFinite(ps)
							? p
							: null;
					});
					const upliftTopRaw = svgDepth.map((_, i) => {
						const p = phitFill[i];
						const ps = psandFill[i];
						return p !== null &&
							Number.isFinite(p) &&
							ps !== null &&
							Number.isFinite(ps)
							? Math.max(p, ps)
							: null;
					});
					const upliftPinched = buildPairPinchedFill(
						upliftBaseRaw,
						upliftTopRaw,
						svgDepth,
						0
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'PHIT_SAND_BASE',
						x: upliftPinched.baseX,
						y: upliftPinched.y,
						xaxis: 'x5',
						yaxis: 'y',
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip',
						showlegend: false
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'PHIT_SAND_UPLIFT',
						x: upliftPinched.topX,
						y: upliftPinched.y,
						xaxis: 'x5',
						yaxis: 'y',
						fill: 'tonextx',
						fillcolor: 'rgba(4, 120, 87, 0.32)',
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip',
						showlegend: false
					});
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PHIT_SAND',
					x: poroTrackX(psandFill),
					customdata: psandFill,
					y: svgDepth,
					xaxis: 'x5',
					yaxis: 'y',
					connectgaps: false,
					line: { color: PETRO_COLORS.phitSand, width: 2.2, dash: '6px,3px' },
					hovertemplate: 'PHIT_SAND (TS): %{customdata:.3f} v/v<extra></extra>'
				});
			}
		}

		// Upscaled blocked porosity on Track 5 (true v/v)
		if (logBlockingActive) {
			const phiBlkMnem =
				workbench.resSumParams.satBasis === 'effective' && pick('PHIE_BLK').some((v) => v !== null)
					? 'PHIE_BLK'
					: 'PHIT_BLK';
			const phitBlk = pick(phiBlkMnem);
			if (phitBlk.some((v) => v !== null)) {
				const phitBlkDec = decimateSvg(phitBlk);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: phiBlkMnem,
					x: poroTrackX(phitBlkDec),
					customdata: phitBlkDec,
					y: svgDepth,
					xaxis: 'x5',
					yaxis: 'y',
					line: { color: '#0F172A', width: 1.5, shape: 'hv' },
					hovertemplate: `${phiBlkMnem}: %{customdata:.3f} v/v<extra></extra>`
				});
			}
		}

		// Core porosity plugs plotted on the porosity axis (true v/v, same 0 -> 0.5 scale).
		const { cporeX, cporeY, cporeCustom, cpermX, cpermY, cpermCustom } = buildCoreMarkerData(
			indices,
			plotDepthsAll
		);
		const {
			cporeGhostX,
			cporeGhostY,
			cporeGhostCustom,
			cpermGhostX,
			cpermGhostY,
			cpermGhostCustom
		} = buildCoreGhostMarkerData();
		if (cporeGhostX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CPORE_UNSHIFTED',
				x: cporeGhostX,
				customdata: cporeGhostCustom,
				y: cporeGhostY,
				xaxis: 'x5',
				yaxis: 'y',
				marker: {
					color: 'rgba(217, 119, 6, 0.14)',
					size: 6,
					symbol: 'circle-open',
					line: { color: 'rgba(217, 119, 6, 0.72)', width: 1.3 }
				},
				hovertemplate:
					'Unshifted Core Poro: %{customdata[0]:.3f} v/v (%{customdata[1]})<extra></extra>'
			});
		}
		if (cporeX.length > 0) {
			cporeTraceIdx = traces.length;
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CPORE',
				x: cporeX,
				customdata: cporeCustom,
				y: cporeY,
				xaxis: 'x5',
				yaxis: 'y',
				marker: {
					color: PETRO_COLORS.core,
					size: 6,
					symbol: 'circle',
					line: { color: '#FFFFFF', width: 0.9 }
				},
				hovertemplate:
					'Core Poro: %{customdata[0]:.3f} v/v (%{customdata[1]})<extra></extra>'
			});
		}

		// Track 4 (xaxis4): Total Organic Carbon (TOC wt%, scaled 0 -> 10 wt% across [0, 1]).
		// TOC stays on the lithology axis: it is a kerogen/matrix overlay, not a v/v porosity curve.
		const tocVals = pick('TOC');
		if (showToc && tocVals.some((v) => v !== null)) {
			const tocDec = decimateSvg(tocVals);
			const scaleToc = (arr: (number | null)[]): (number | null)[] =>
				arr.map((v) =>
					v !== null && Number.isFinite(v) ? Math.min(Math.max(v / 10.0, 0), 1.0) : null
				);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'TOC',
				x: scaleToc(tocDec),
				customdata: tocDec,
				y: svgDepth,
				xaxis: 'x4',
				yaxis: 'y',
				line: { color: '#059669', width: 2.0 },
				hovertemplate: 'TOC: %{customdata:.2f} wt%<extra></extra>'
			});
		}

		// Track 6 (xaxis6): Permeability (Log 0.01 - 10000 mD) + PERM_TRANS + PERM_BLK + CPERM points
		const perm = pick('PERM');
		if (perm.some((v) => v !== null && v > 0)) {
			const permDec = decimateSvg(perm);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PERM',
				x: permDec.map((v) => (v !== null && v > 0 ? v : null)),
				y: svgDepth,
				xaxis: 'x6',
				yaxis: 'y',
				line: { color: PETRO_COLORS.perm, width: 1.5 },
				hovertemplate: 'PERM: %{x:.2f} mD<extra></extra>'
			});
		}
		let permTrans = pick('PERM_TRANS');
		if (
			!permTrans.some((v) => v !== null && v > 0) &&
			projectData.permTransformResult &&
			workbench.wellId &&
			Array.isArray(projectData.permTransformResult.well_names)
		) {
			const ptRes = projectData.permTransformResult;
			const depthToPt = new Map<number, number>();
			for (let j = 0; j < ptRes.well_names.length; j++) {
				if (ptRes.well_names[j] === workbench.wellId) {
					const dKey = Math.round(Number(ptRes.depths[j]) * 100);
					const ptVal = ptRes.perm_pred?.[j];
					if (typeof ptVal === 'number' && Number.isFinite(ptVal) && ptVal > 0) {
						depthToPt.set(dKey, ptVal);
					}
				}
			}
			if (depthToPt.size > 0) {
				permTrans = indices.map(
					(i) => depthToPt.get(Math.round(Number(deptAll[i]) * 100)) ?? null
				);
			}
		}
		if (permTrans.some((v) => v !== null && v > 0)) {
			const permTransDec = decimateSvg(permTrans);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PERM_TRANS',
				x: permTransDec.map((v) => (v !== null && v > 0 ? v : null)),
				y: svgDepth,
				xaxis: 'x6',
				yaxis: 'y',
				line: { color: '#7C3AED', width: 1.6, dash: '4px,2px' },
				hovertemplate: 'PERM_TRANS: %{x:.2f} mD<extra></extra>'
			});
		}
		if (cpiUncertaintyActive) {
			const permP10 = pick('PERM_P10');
			const permP90 = pick('PERM_P90');
			if (permP10.some((v) => v !== null && v > 0) && permP90.some((v) => v !== null && v > 0)) {
				const permP10Dec = decimateSvg(permP10);
				const permP90Dec = decimateSvg(permP90);
				const permBandLow = permP10Dec.map((lo, idx) => {
					const hi = permP90Dec[idx];
					return lo !== null && hi !== null && lo > 0 && hi > 0 ? Math.min(lo, hi) : null;
				});
				const permBandHigh = permP90Dec.map((hi, idx) => {
					const lo = permP10Dec[idx];
					return lo !== null && hi !== null && lo > 0 && hi > 0 ? Math.max(lo, hi) : null;
				});
				const permPinched = buildPairPinchedFill(permBandLow, permBandHigh, svgDepth, 0.01);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PERM_UNC_BASE',
					x: permPinched.baseX,
					y: permPinched.y,
					xaxis: 'x6',
					yaxis: 'y',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PERM_UNC_BAND',
					x: permPinched.topX,
					y: permPinched.y,
					xaxis: 'x6',
					yaxis: 'y',
					fill: 'tonextx',
					fillcolor: 'rgba(217, 119, 6, 0.16)',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PERM_P90_LOW',
					x: permBandLow,
					y: svgDepth,
					xaxis: 'x6',
					yaxis: 'y',
					line: { color: 'rgba(217, 119, 6, 0.55)', width: 0.9 },
					hovertemplate: 'PERM P90 (Low): %{x:.2f} mD<extra></extra>'
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PERM_P10_HIGH',
					x: permBandHigh,
					y: svgDepth,
					xaxis: 'x6',
					yaxis: 'y',
					line: { color: 'rgba(217, 119, 6, 0.55)', width: 0.9 },
					hovertemplate: 'PERM P10 (High): %{x:.2f} mD<extra></extra>'
				});
			}
		}
		if (logBlockingActive) {
			const permBlk = pick('PERM_BLK');
			if (permBlk.some((v) => v !== null && v > 0)) {
				const permBlkDec = decimateSvg(permBlk);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PERM_BLK',
					x: permBlkDec.map((v) => (v !== null && v > 0 ? v : null)),
					y: svgDepth,
					xaxis: 'x6',
					yaxis: 'y',
					line: { color: '#0F172A', width: 1.5, shape: 'hv' },
					hovertemplate: 'PERM_BLK: %{x:.2f} mD<extra></extra>'
				});
			}
		}
		if (cpermGhostX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CPERM_UNSHIFTED',
				x: cpermGhostX,
				customdata: cpermGhostCustom,
				y: cpermGhostY,
				xaxis: 'x6',
				yaxis: 'y',
				marker: {
					color: 'rgba(217, 119, 6, 0.14)',
					size: 6,
					symbol: 'diamond-open',
					line: { color: 'rgba(217, 119, 6, 0.72)', width: 1.3 }
				},
				hovertemplate: 'Unshifted Core Perm: %{x:.2f} mD (%{customdata[1]})<extra></extra>'
			});
		}
		if (cpermX.length > 0) {
			cpermTraceIdx = traces.length;
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CPERM',
				x: cpermX,
				customdata: cpermCustom,
				y: cpermY,
				xaxis: 'x6',
				yaxis: 'y',
				marker: {
					color: PETRO_COLORS.core,
					size: 6,
					symbol: 'diamond',
					line: { color: '#FFFFFF', width: 0.9 }
				},
				hovertemplate: 'Core Perm: %{x:.2f} mD (%{customdata[1]})<extra></extra>'
			});
		}
		if (showMobility && mobilityData.points.length > 0) {
			const plotMobilityPoints =
				effectiveDepthIndex === 'TVDSS'
					? mobilityData.points.map((p) => ({ ...p, depth: mdToTvdss(p.depth) }))
					: mobilityData.points;
			traces.push(
				buildMobilityTrace(plotMobilityPoints, (depth) => formatLogDepth(depth, 2))
			);
		}

		// Track 7 (xaxis7): Discrete Rock Type (ROCK_FLAG) small track between PERM and SW
		// Emulates ROCK_FLAG from well_log_config.py (one-hot color-filled bands + ROCK_FLAG_0 warm background)
		// and improves it with zero-bleed stepped ('hv') rectangular blocks, unified ROCK_TYPE_PALETTE colors,
		// a stepped reservoir-quality staircase curve, and rich DRT + indicator (FZI / R35 / RFN) hover tooltips.
		const rtInfo = activeRockTypeInfo;
		if (rockFlagTrackVisible && (rtInfo.uniqueFlags.length > 0 || rtInfo.hasZero)) {
			const sampleFlagAt = (sIdx: number): number => {
				const g = sampleGrid[sIdx];
				if (!g || g.visIdx < 0) return -1;
				if (svgStride <= 1) {
					const v = rtInfo.flags[g.visIdx];
					return v !== null && Number.isFinite(v) && v >= 0 ? v : -1;
				}
				const counts = new Map<number, number>();
				let bestFlag = -1;
				let bestCount = 0;
				let sawZero = false;
				for (let j = g.visIdx; j < g.visEndIdx; j++) {
					const v = rtInfo.flags[j];
					if (v !== null && Number.isFinite(v)) {
						if (v >= 1) {
							const nextC = (counts.get(v) ?? 0) + 1;
							counts.set(v, nextC);
							if (nextC > bestCount) {
								bestCount = nextC;
								bestFlag = v;
							}
						} else if (v === 0) {
							sawZero = true;
						}
					}
				}
				return bestFlag >= 1 ? bestFlag : sawZero ? 0 : -1;
			};

			const svgFlags = svgDepth.map((_, sIdx) => sampleFlagAt(sIdx));

			// Pinch 'hv' rock flag fills with -1 sentinels at the exact start/end depths of every
			// valid rock-flag interval so 'hv' never stretches a rock-type block across null/filtered gaps.
			const rfFillDepth: number[] = [];
			const rfFillFlags: number[] = [];
			for (let sIdx = 0; sIdx < svgDepth.length; sIdx++) {
				const d = svgDepth[sIdx];
				const f = svgFlags[sIdx];
				const prevValid = sIdx > 0 && svgFlags[sIdx - 1] >= 0;
				const nextValid = sIdx + 1 < svgDepth.length && svgFlags[sIdx + 1] >= 0;
				if (f >= 0) {
					if (!prevValid) {
						rfFillDepth.push(d);
						rfFillFlags.push(-1);
					}
					rfFillDepth.push(d);
					rfFillFlags.push(f);
					if (!nextValid) {
						rfFillDepth.push(d);
						rfFillFlags.push(-1);
					}
				} else {
					rfFillDepth.push(d);
					rfFillFlags.push(-1);
				}
			}

			// Background ROCK_FLAG_0 trace (unflagged / non-reservoir intervals, matching well_log_config.py)
			if (rfFillFlags.some((f) => f === 0)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'ROCK_FLAG_0',
					x: rfFillFlags.map((f) => (f === 0 ? 1 : 0)),
					y: rfFillDepth,
					xaxis: 'x7',
					yaxis: 'y',
					fill: 'tozerox',
					fillcolor: ROCK_FLAG_0_COLOR,
					line: { width: 0, color: 'rgba(0,0,0,0)', shape: 'hv' },
					hoverinfo: 'skip',
					showlegend: false
				});
			}

			// Discrete one-hot ROCK_FLAG_k color-filled block traces (crisp stepped 'hv' blocks across [0, 1])
			for (const flagVal of rtInfo.uniqueFlags) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `ROCK_FLAG_${flagVal}`,
					x: rfFillFlags.map((f) => (f === flagVal ? 1 : 0)),
					y: rfFillDepth,
					xaxis: 'x7',
					yaxis: 'y',
					fill: 'tozerox',
					fillcolor: getRockTypeFillRgba(flagVal, 0.82),
					line: { width: 0, color: 'rgba(0,0,0,0)', shape: 'hv' },
					hoverinfo: 'skip',
					showlegend: false
				});
			}

			// Stepped reservoir-quality staircase curve (DRT 1 on right -> DRT K on left) + unified rich hover tooltip
			const maxF = Math.max(rtInfo.maxFlag, 2);
			const stepX = svgDepth.map((_, sIdx) => {
				const f = svgFlags[sIdx];
				if (!f || f < 1) return null;
				return Number((0.92 - ((f - 1) / Math.max(1, maxF - 1)) * 0.8).toFixed(3));
			});
			const hoverText = svgDepth.map((_, sIdx) => {
				const rawIdx = sampleGrid[sIdx]?.visIdx ?? -1;
				const f = svgFlags[sIdx];
				if (rawIdx < 0 || f === null || f === undefined || f < 0) return 'Unflagged';
				const indVal = rtInfo.indicatorValues[rawIdx];
				const mlVal = rtInfo.mlFlags[rawIdx];
				let txt = f === 0 ? 'DRT 0 (Non-Reservoir)' : `DRT ${f}`;
				if (indVal !== null && Number.isFinite(indVal)) {
					txt += ` | ${rtInfo.indicatorLabel}: ${indVal.toFixed(2)}`;
				}
				if (mlVal !== null && mlVal >= 0 && mlVal !== f) {
					txt += ` (ML: ${mlVal === 0 ? 'DRT 0' : `DRT ${mlVal}`})`;
				}
				return txt;
			});

			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'ROCK_FLAG',
				x: stepX,
				text: hoverText,
				y: svgDepth,
				xaxis: 'x7',
				yaxis: 'y',
				line: { color: 'rgba(15, 23, 42, 0.78)', width: 1.15, shape: 'hv' },
				hovertemplate: '<b>Rock Type:</b> %{text}<extra></extra>'
			});
		}

		// Track 8 (xaxis8): Fluid Saturation (1.0 -> 0.0).
		// Plots only the single active curve for the chosen saturation model (SWT for Archie/Waxman-Smits/Dual Water;
		// SWE for Simandoux/Indonesian), with water & hydrocarbon phase fills anchored to that curve.
		const satB = satCurvesForMethod(workbench.saturationParams.method);
		const swActive = pick(satB.sw);
		if (swActive.some((v) => v !== null)) {
			const swDec = decimateSvg(swActive);
			const swClamped = swDec.map((v) =>
				v !== null && Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : null
			);

			// Fluid Phase Shading (Gas: Red, Oil: Green, Unconfirmed: Amber) from active Sw to 1.0
			// Bridge single-sample dropout holes in flags where Sw <= 0.65 to maintain smooth visual fills
			const bridgeFlagDropouts = (flags: (number | null)[]) => {
				const res = [...flags];
				for (let i = 1; i < res.length - 1; i++) {
					if (res[i] !== 1 && res[i - 1] === 1 && res[i + 1] === 1) {
						const sw = swClamped[i];
						if (sw !== null && sw <= 0.65) {
							res[i] = 1;
						}
					}
				}
				return res;
			};
			const gasFlagDec = bridgeFlagDropouts(decimateSvg(pick('GAS_FLAG')));
			const oilFlagDec = bridgeFlagDropouts(decimateSvg(pick('OIL_FLAG')));
			const uncFlagDec = bridgeFlagDropouts(decimateSvg(pick('UNC_FLAG')));

			// Align Track 8 HC shading with Bulk Volumes: when Sxo is active (WBM), split each fluid
			// phase into solid vivid Movable HC (Sw -> Sxo) and dark hatched Residual HC (Sxo -> 1.0).
			const track8SxoDec =
				showSxo && activeSxoMnem && !hasObmHoleSection
					? decimateSvg(pick(activeSxoMnem)).map((v, i) => {
							const sw = swClamped[i];
							if (sw === null || v === null || !Number.isFinite(v)) return null;
							return Math.max(sw, Math.min(1, v));
						})
					: null;
			const splitTrack8Sxo = Boolean(track8SxoDec && track8SxoDec.some((v) => v !== null));

			const pushTrack8PhaseFill = (
				flagDec: (number | null)[],
				phaseKey: 'gas' | 'oil' | 'unconfirmed',
				tag: string
			) => {
				if (!flagDec.some((v) => v === 1)) return;
				if (splitTrack8Sxo && track8SxoDec) {
					// 1. Residual (immobile) HC: Sxo -> 1.0 (dark hatched)
					const resBase = swClamped.map((sw, i) =>
						flagDec[i] === 1 && sw !== null ? 1.0 : null
					);
					const resTop = swClamped.map((sw, i) => {
						if (flagDec[i] !== 1 || sw === null) return null;
						const sxo = track8SxoDec[i];
						return sxo !== null ? sxo : sw;
					});
					const resPinched = buildPairPinchedFill(resBase, resTop, svgDepth, 1.0);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${tag}_RES_BASE`,
						x: resPinched.baseX,
						y: resPinched.y,
						xaxis: 'x8',
						yaxis: 'y',
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip',
						showlegend: false
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${tag}_RES_SHADE`,
						x: resPinched.topX,
						y: resPinched.y,
						xaxis: 'x8',
						yaxis: 'y',
						fill: 'tonextx',
						fillcolor: fluidEnc[phaseKey].resFill,
						fillpattern: fluidEnc[phaseKey].resPattern,
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip',
						showlegend: false
					});

					// 2. Movable HC: Sw -> Sxo (solid vivid)
					const movBase = swClamped.map((sw, i) => {
						if (flagDec[i] !== 1 || sw === null) return null;
						const sxo = track8SxoDec[i];
						return sxo !== null ? sxo : 1.0;
					});
					const movTop = swClamped.map((sw, i) =>
						flagDec[i] === 1 && sw !== null ? sw : null
					);
					const movPinched = buildPairPinchedFill(movBase, movTop, svgDepth, 1.0);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${tag}_BASE`,
						x: movPinched.baseX,
						y: movPinched.y,
						xaxis: 'x8',
						yaxis: 'y',
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip',
						showlegend: false
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${tag}_PAY_SHADE`,
						x: movPinched.topX,
						y: movPinched.y,
						xaxis: 'x8',
						yaxis: 'y',
						fill: 'tonextx',
						fillcolor: fluidEnc[phaseKey].movFill,
						...(fluidEnc[phaseKey].fillpattern
							? { fillpattern: fluidEnc[phaseKey].fillpattern }
							: {}),
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip',
						showlegend: false
					});
				} else {
					// Unified Total HC fill: Sw -> 1.0
					const base = swClamped.map((_, i) => (flagDec[i] === 1 ? 1.0 : null));
					const top = swClamped.map((sw, i) =>
						flagDec[i] === 1 && sw !== null ? sw : null
					);
					const pinched = buildPairPinchedFill(base, top, svgDepth, 1.0);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${tag}_BASE`,
						x: pinched.baseX,
						y: pinched.y,
						xaxis: 'x8',
						yaxis: 'y',
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip',
						showlegend: false
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${tag}_PAY_SHADE`,
						x: pinched.topX,
						y: pinched.y,
						xaxis: 'x8',
						yaxis: 'y',
						fill: 'tonextx',
						fillcolor: fluidEnc[phaseKey].payFill,
						...(fluidEnc[phaseKey].fillpattern
							? { fillpattern: fluidEnc[phaseKey].fillpattern }
							: {}),
						line: { width: 0, color: 'rgba(0,0,0,0)' },
						hoverinfo: 'skip',
						showlegend: false
					});
				}
			};

			pushTrack8PhaseFill(gasFlagDec, 'gas', 'GAS');
			pushTrack8PhaseFill(oilFlagDec, 'oil', 'OIL');
			pushTrack8PhaseFill(uncFlagDec, 'unconfirmed', 'UNC');

			const swPinched = buildZeroPinchedFill(swClamped, svgDepth, 0);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'SW_FILL',
				x: swPinched.x,
				y: swPinched.y,
				xaxis: 'x8',
				yaxis: 'y',
				fill: 'tozerox',
				fillcolor: fluidEnc.water.fill,
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: satB.sw,
				x: swDec,
				y: svgDepth,
				xaxis: 'x8',
				yaxis: 'y',
				line: { color: PETRO_COLORS.water, width: 1.5 },
				hovertemplate: `${satB.sw}: %{x:.3f} v/v<extra></extra>`
			});
		}
		// Block log on the active basis only; the other basis block log is not drawn.
		if (logBlockingActive) {
			const swBlkMnem = `${satB.sw}_BLK`;
			const swtBlk = pick(swBlkMnem);
			if (swtBlk.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: swBlkMnem,
					x: decimateSvg(swtBlk),
					y: svgDepth,
					xaxis: 'x8',
					yaxis: 'y',
					line: { color: '#0F172A', width: 1.5, shape: 'hv' },
					hovertemplate: `${swBlkMnem}: %{x:.3f} v/v<extra></extra>`
				});
			}
		}
		if (cpiUncertaintyActive) {
			const swP10Key = satB.basis === 'effective' ? 'SWE_P10' : 'SW_P10';
			const swP90Key = satB.basis === 'effective' ? 'SWE_P90' : 'SW_P90';
			const swP10 = pick(swP10Key);
			const swP90 = pick(swP90Key);
			if (swP10.some((v) => v !== null) && swP90.some((v) => v !== null)) {
				const swLowDec = decimateSvg(swP10); // low Sw = PRMS P10 (High HC)
				const swHighDec = decimateSvg(swP90); // high Sw = PRMS P90 (Low HC)
				const swBandLow = swLowDec.map((lo, idx) => {
					const hi = swHighDec[idx];
					return lo !== null && Number.isFinite(lo) && hi !== null && Number.isFinite(hi)
						? Math.min(lo, hi)
						: null;
				});
				const swBandHigh = swHighDec.map((hi, idx) => {
					const lo = swLowDec[idx];
					return lo !== null && Number.isFinite(lo) && hi !== null && Number.isFinite(hi)
						? Math.max(lo, hi)
						: null;
				});
				const swPinched = buildPairPinchedFill(swBandLow, swBandHigh, svgDepth, 1.0);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${satB.sw}_UNC_BASE`,
					x: swPinched.baseX,
					y: swPinched.y,
					xaxis: 'x8',
					yaxis: 'y',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${satB.sw}_UNC_BAND`,
					x: swPinched.topX,
					y: swPinched.y,
					xaxis: 'x8',
					yaxis: 'y',
					fill: 'tonextx',
					fillcolor: 'rgba(49, 46, 129, 0.20)',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${satB.sw}_P10_HIGH_HC`,
					x: swBandLow,
					y: svgDepth,
					xaxis: 'x8',
					yaxis: 'y',
					line: { color: 'rgba(49, 46, 129, 0.78)', width: 0.95, dash: '3px,2px' },
					hovertemplate: `${satB.sw} P10 (High HC): %{x:.3f} v/v<extra></extra>`
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${satB.sw}_P90_LOW_HC`,
					x: swBandHigh,
					y: svgDepth,
					xaxis: 'x8',
					yaxis: 'y',
					line: { color: 'rgba(49, 46, 129, 0.78)', width: 0.95, dash: '3px,2px' },
					hovertemplate: `${satB.sw} P90 (Low HC): %{x:.3f} v/v<extra></extra>`
				});
			}
		}
		const shf = pick('SHF').length ? pick('SHF') : pick('SW_SHF');
		const shfMnem = pick('SHF').length ? 'SHF' : 'SW_SHF';
		if (shf.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: shfMnem,
				x: decimateSvg(shf),
				y: svgDepth,
				xaxis: 'x8',
				yaxis: 'y',
				line: { color: '#DC2626', width: 1.35, dash: '4px,2px' },
				hovertemplate: `${shfMnem}: %{x:.3f} v/v<extra></extra>`
			});
		}
		const swChoo = pick('SW_CHOO');
		if (showSwChooCurve && swChoo.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'SW_CHOO',
				x: decimateSvg(swChoo),
				y: svgDepth,
				xaxis: 'x8',
				yaxis: 'y',
				line: { color: '#059669', width: 1.35, dash: '5px,2px,1px,2px' },
				hovertemplate: `SW_CHOO (Choo SHF): %{x:.3f} v/v<extra></extra>`
			});
		}
		const rawSwirr = pick('SWIRR');
		const hasPrimarySwirr = rawSwirr.some((v) => v !== null);
		const swirr = hasPrimarySwirr ? rawSwirr : pick('SWIRR_BUCKLES');
		const swirrLabel = hasPrimarySwirr ? 'SWIRR' : 'SWIRR_BUCKLES';
		if (showSwirrCurve && swirr.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: swirrLabel,
				x: decimateSvg(swirr),
				y: svgDepth,
				xaxis: 'x8',
				yaxis: 'y',
				line: { color: '#D97706', width: 1.35, dash: '2px,2px' },
				hovertemplate: `${swirrLabel}: %{x:.3f} v/v<extra></extra>`
			});
		}
		if (showSxo && activeSxoMnem && !hasObmHoleSection) {
			const sxoArr = pick(activeSxoMnem);
			if (sxoArr.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: activeSxoMnem,
					x: decimateSvg(sxoArr),
					y: svgDepth,
					xaxis: 'x8',
					yaxis: 'y',
					line: { color: '#7C3AED', width: 1.15, dash: '3px,2px' },
					hovertemplate: `${activeSxoMnem} (Flushed): %{x:.3f} v/v<extra></extra>`
				});
			}
		}
		const payFlags = pick('PAY_FLAGS');
		if (payFlags.some((v) => v !== null && v > 0)) {
			const payDec = decimateSvg(payFlags).map((v) => (v !== null && v > 0 ? 0.12 : null));
			const payPinched = buildZeroPinchedFill(payDec, svgDepth, 0);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PAY_FILL',
				x: payPinched.x,
				y: payPinched.y,
				xaxis: 'x8',
				yaxis: 'y',
				fill: 'tozerox',
				fillcolor: 'rgba(22, 163, 74, 0.65)',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PAY',
				x: payDec,
				y: svgDepth,
				xaxis: 'x8',
				yaxis: 'y',
				line: { color: '#15803D', width: 0.5 },
				hovertemplate: 'Pay Flag: %{x}<extra></extra>'
			});
		}

		// Active Manual Overrides Indicator on Track 7
		const activeOverrides = workbench.saturationParams.bypassManualOverrides
			? []
			: (workbench.saturationParams.manualOverrides ?? []).filter(
					(o) => o.enabled !== false && Number.isFinite(o.top) && Number.isFinite(o.bottom)
				);
		for (const ov of activeOverrides) {
			const rawT = Math.min(ov.top, ov.bottom);
			const rawB = Math.max(ov.top, ov.bottom);
			const t = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawT) : rawT;
			const b = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawB) : rawB;
			const flLabel = ov.fluidType && ov.fluidType !== 'AUTO' ? ov.fluidType : 'Auto';
			const swtLabel = ov.swtMode && ov.swtMode !== 'keep' ? ov.swtMode : 'Model';
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `OVERRIDE_${ov.id}`,
				showlegend: false,
				xaxis: 'x8',
				yaxis: 'y',
				x: [0.03, 0.03],
				y: [t, b],
				line: { color: '#8B5CF6', width: 4.0, dash: 'solid' },
				hovertemplate: `<b>Manual Override</b><br>Fluid: ${flLabel}<br>${satB.sw}: ${swtLabel}<extra></extra>`
			});
		}

		const activeLithoOverrides = workbench.lithoParams.bypassManualOverrides
			? []
			: (workbench.lithoParams.manualOverrides ?? []).filter(
					(o) => o.enabled !== false && Number.isFinite(o.top) && Number.isFinite(o.bottom)
				);
		for (const ov of activeLithoOverrides) {
			const rawT = Math.min(ov.top, ov.bottom);
			const rawB = Math.max(ov.top, ov.bottom);
			const t = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawT) : rawT;
			const b = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawB) : rawB;
			const coalLabel = ov.coalMode === 'flag' ? 'Coal' : ov.coalMode === 'clear' ? 'Clear Coal' : 'Auto';
			const bhLabel = ov.badholeMode === 'flag' ? 'Badhole' : ov.badholeMode === 'clear' ? 'Clear Badhole' : 'Auto';
			const strokeColor = ov.coalMode === 'flag' ? '#0F172A' : (ov.badholeMode === 'flag' ? '#DC2626' : '#6366F1');
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `LITHO_OVERRIDE_${ov.id}`,
				showlegend: false,
				xaxis: 'x4',
				yaxis: 'y',
				x: [0.03, 0.03],
				y: [t, b],
				line: { color: strokeColor, width: 4.0, dash: 'solid' },
				hovertemplate: `<b>Manual Lithology Override</b><br>Coal: ${coalLabel}<br>Badhole: ${bhLabel}<extra></extra>`
			});
		}

		// Background shapes & native annotations for Formation Top intervals & Crossplot Lasso Brushing
		const shapes: any[] = [];
		const annotations: any[] = [];
		const seenTopKeys = new Set<string>();
		const sortedTops = [...wellData.tops]
			.sort((a, b) => a.depth - b.depth)
			.filter((t) => {
				const key = `${t.name.trim().toUpperCase()}@${t.depth.toFixed(1)}`;
				if (seenTopKeys.has(key)) return false;
				seenTopKeys.add(key);
				return true;
			});
		const wellMaxDepth =
			effectiveDepthIndex === 'TVDSS'
				? mdToTvdss(wellData.depthRange.max)
				: wellData.depthRange.max;
		for (let i = 0; i < sortedTops.length; i++) {
			const rawTopD = sortedTops[i].depth;
			const rawBotD =
				i + 1 < sortedTops.length ? sortedTops[i + 1].depth : wellData.depthRange.max;
			const topD = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawTopD) : rawTopD;
			const botD = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawBotD) : rawBotD;
			shapes.push({
				type: 'rect',
				xref: 'paper',
				yref: 'y',
				x0: 0,
				x1: 1,
				y0: topD,
				y1: botD,
				fillcolor: ZONE_BAND_COLORS[i % ZONE_BAND_COLORS.length],
				line: { width: 0 },
				layer: 'below'
			});
			shapes.push({
				type: 'line',
				xref: 'paper',
				yref: 'y',
				x0: 0,
				x1: 1,
				y0: topD,
				y1: topD,
				line: { color: 'rgba(37, 99, 235, 0.8)', width: 1, dash: 'dash' },
				layer: 'above'
			});
		}

		// Perforation / DST intervals: subtle translucent tint across all tracks
		// (the vertical orange bar and labels live in the dedicated PERF / DST left-gutter rail)
		const perfList = [...activePerforations].sort((a, b) => a.top - b.top);
		for (const perf of perfList) {
			const rawPTop = Math.min(perf.top, perf.bottom);
			const rawPBot = Math.max(perf.top, perf.bottom);
			const pTop = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawPTop) : rawPTop;
			const pBot = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawPBot) : rawPBot;
			shapes.push({
				type: 'rect',
				xref: 'paper',
				yref: 'y',
				x0: 0,
				x1: 1,
				y0: pTop,
				y1: pBot,
				fillcolor: 'rgba(234, 88, 12, 0.07)',
				line: { width: 0 },
				layer: 'below'
			});
		}

		const gridColor = '#E2E8F0';
		const axisCommon = {
			showgrid: true,
			gridcolor: gridColor,
			zeroline: false,
			side: 'top',
			showticklabels: false,
			fixedrange: true
		};

		// Track 9 (xaxis9): Formation Pressure Test (FPT) track placed right next to PERM / Mobility
		let fptAxisConfig: any = null;
		if (fptTrackVisible && fptOverlayResult && trackLayout.fpt) {
			const logDepthsArr = (wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? []) as number[];
			const fptBuild = buildFptTrackPlotItems({
				res: fptOverlayResult,
				mode: fptTrackMode,
				depthIndex: effectiveDepthIndex,
				visibleDepthRangeM: currentYRange,
				fptDomain: trackLayout.fpt.domain,
				activeWellName: workbench.wellId,
				scope: fptOverlayScope,
				showFullWidthContacts: showFptContacts,
				showHydrostatic: fpt.showHydrostaticLine,
				hydrostaticDensity: fpt.hydrostaticDensity,
				mdToTvdss,
				tvdssToMd,
				formatDepth: (depthM) => formatLogDepth(depthM, 1),
				logDepths: logDepthsArr,
				logCurves: wellData.curves
			});
			traces.push(...fptBuild.traces);
			shapes.push(...fptBuild.shapes);
			annotations.push(...fptBuild.annotations);
			fptAxisConfig = {
				...axisCommon,
				domain: trackLayout.fpt.domain,
				range: fptBuild.xRange
			};
		} else if (showFptContacts && fptOverlayResult && hasFptContactsInActiveZone) {
			// FPT track hidden (no stations in active zone), but a projected fluid contact crosses
			// through the active zone — keep its full-width line & P10–P90 band across Tracks 1–8.
			const contactItems = buildFptContactPlotItems({
				res: fptOverlayResult,
				depthIndex: effectiveDepthIndex,
				labelX: 0.998,
				tvdssToMd,
				formatDepth: (depthM) => formatLogDepth(depthM, 1),
				filterContact: (c) => isFptContactInActiveFilter(c, fptActiveFilterOpts)
			});
			shapes.push(...contactItems.shapes);
			annotations.push(...contactItems.annotations);
		}

		// Track 10 (xaxis10): Mud Gas (Haworth 1985) Fluid Type & Wh/Bh track beside Track 8 (SAT)
		let mudGasAxisConfig: any = null;
		if (mudGasTrackVisible && trackLayout.mudGas) {
			const mgBuild = buildMudGasTrackPlotItems({
				analysis: mudGasAnalysis,
				ancillaryPeaks: activeMudGasPeaks,
				mode: mudGasTrackMode,
				depthIndex: effectiveDepthIndex,
				minTotalGas: workbench.saturationParams.mudGasMinTotal ?? 0,
				mdToTvdss,
				formatDepth: (depthM) => formatLogDepth(depthM, 1)
			});
			traces.push(...mgBuild.traces);
			shapes.push(...mgBuild.shapes);
			mudGasAxisConfig = {
				...axisCommon,
				...mgBuild.axisConfig,
				domain: trackLayout.mudGas.domain
			};
		}

		// Track 11 (xaxis11): Bulk Volumes (Bound Water, Effective Water, Residual & Movable HC; 0 -> scaleMax v/v)
		let bulkVolAxisConfig: any = null;
		if (bulkVolTrackVisible && trackLayout.bulkVol) {
			const headerMud =
				(wellData.header as Record<string, any> | null | undefined)?.mud_type ?? null;
			const mdDepthDec = decimateSvg(pick('DEPT').length ? pick('DEPT') : pick('DEPTH'));
			const fluidTypeArr = wellData.curves['FLUID_TYPE'] as unknown[] | undefined;
			const fluidTypeVis =
				fluidTypeArr && fluidTypeArr.length > 0
					? indices.map((i) => {
							const v = fluidTypeArr[i];
							return typeof v === 'string' && v.trim() ? v : null;
						})
					: [];
			const bvSeriesDec = computeBulkVolumeSeries({
				depths: mdDepthDec,
				phit: decimateSvg(pick('PHIT')),
				phie: decimateSvg(pick('PHIE')),
				swt: decimateSvg(pick('SWT')),
				swe: decimateSvg(pick('SWE')),
				cbw: decimateSvg(pick('CBW')),
				bvwe: decimateSvg(pick('BVWE')),
				bvhRes: decimateSvg(pick('BVH_RES')),
				bvhMov: decimateSvg(pick('BVH_MOV')),
				sxot: decimateSvg(pick('SXOT')),
				sxoTier: decimateSvg(pick('SXO_TIER')),
				sxoEst: decimateSvg(pick('SXO_EST')),
				gasFlag: decimateSvg(pick('GAS_FLAG')),
				oilFlag: decimateSvg(pick('OIL_FLAG')),
				uncFlag: decimateSvg(pick('UNC_FLAG')),
				hcFlag: decimateSvg(pick('HC_FLAG')),
				fluidType: decimateSvg(fluidTypeVis),
				sourceRockFlag: decimateSvg(pick('SOURCE_ROCK_FLAG')),
				coalFlag: decimateSvg(pick('COAL_FLAG')),
				vgas: decimateSvg(pick('VGAS')),
				voil: decimateSvg(pick('VOIL')),
				vunc: decimateSvg(pick('VUNC')),
				swirr: showSwirrCurve ? decimateSvg(swirr) : [],
				swirrBasis: satB.basis,
				holeSections: wellData.holeSections,
				headerMudType: typeof headerMud === 'string' ? headerMud : null
			});
			traces.push(
				...buildBulkVolumeTraces(bvSeriesDec, svgDepth, {
					xaxis: 'x11',
					splitMovableResidual: showSxo,
					paletteMode: opts?.paletteMode
				})
			);
			bulkVolAxisConfig = {
				...axisCommon,
				domain: trackLayout.bulkVol.domain,
				range: [0, bulkVolScaleMax],
				dtick: bulkVolScaleMax === 1.0 ? 0.25 : 0.1
			};
		}

		const layout: any = {
			autosize: true,
			margin: { l: depthGutterWidth, r: 8, t: 6, b: 8, autoexpand: false },
			paper_bgcolor: '#FFFFFF',
			plot_bgcolor: '#FFFFFF',
			showlegend: false,
			hovermode: 'closest',
			dragmode: 'pan',
			shapes,
			annotations,
			yaxis: {
				range: currentYRange,
				tickmode: 'array',
				...depthAxisTicks(currentYRange, depthDisplay.unit),
				showgrid: true,
				gridcolor: gridColor,
				automargin: false,
				showticklabels: false,
				ticks: '',
				title: {
					text: ''
				}
			},
			xaxis: {
				...axisCommon,
				domain: trackLayout.gr.domain,
				range: [0, 200],
				dtick: 50
			},
			xaxis2: {
				...axisCommon,
				domain: trackLayout.res.domain,
				type: 'log',
				range: [Math.log10(0.2), Math.log10(2000)],
				dtick: 1,
				gridcolor: '#CBD5E1',
				gridwidth: 1.2,
				minor: {
					dtick: 'D1',
					showgrid: true,
					gridcolor: '#F1F5F9',
					gridwidth: 1
				}
			},
			xaxis3: {
				...axisCommon,
				domain: trackLayout.porLogs.domain,
				range: [0.45, -0.15],
				dtick: 0.15
			},
			xaxis4: {
				...axisCommon,
				domain: trackLayout.litho.domain,
				range: [0, 1],
				dtick: 0.25
			},
			// Track 5: dedicated porosity axis in true v/v. The old combined lithology
			// track stretched porosity x2 so it could share a single 0 -> 1 axis.
			xaxis5: {
				...axisCommon,
				domain: trackLayout.porosity.domain,
				range: [POROSITY_TRACK_RANGE[0], POROSITY_TRACK_RANGE[1]],
				dtick: 0.1
			},
			xaxis6: {
				...axisCommon,
				domain: trackLayout.perm.domain,
				type: 'log',
				range: PERMEABILITY_TRACK_RANGE.map(Math.log10),
				dtick: 1,
				gridcolor: '#CBD5E1',
				gridwidth: 1.2,
				minor: {
					dtick: 'D1',
					showgrid: true,
					gridcolor: '#F1F5F9',
					gridwidth: 1
				}
			},
			...(rockFlagTrackVisible && trackLayout.drt
				? {
						xaxis7: {
							...axisCommon,
							domain: trackLayout.drt.domain,
							range: [0, 1],
							showgrid: false,
							zeroline: false
						}
					}
				: {}),
			xaxis8: {
				...axisCommon,
				domain: trackLayout.sat.domain,
				range: [1, 0],
				dtick: 0.25
			},
			...(fptAxisConfig ? { xaxis9: fptAxisConfig } : {}),
			...(mudGasAxisConfig ? { xaxis10: mudGasAxisConfig } : {}),
			...(bulkVolAxisConfig ? { xaxis11: bulkVolAxisConfig } : {})
		};

		return { traces, layout };
	}

	const NON_CORE_TRACK_MNEMONICS = [
		'DEPT',
		'DEPTH',
		'GR',
		'GR_ENV_CORR',
		'GR_CLEAN_LINE',
		'GR_SHALE_LINE',
		'CGR',
		'POTA',
		'POTA.',
		'HFKO',
		'HFKO.',
		'THOR',
		'THOR.',
		'HTHO',
		'HTHO.',
		'URAN',
		'URAN.',
		'HURA',
		'HURA.',
		'CALI',
		'BS',
		'SP',
		'SP_NORM',
		'SSP',
		'BADHOLE',
		'BAD_HOLE',
		'BAD_HOLE_FLAG',
		'RT',
		'RT_ENV_CORR',
		'RD',
		'RDEP',
		'RDEEP',
		'LLD',
		'RILD',
		'ILD',
		'AT90',
		'AF90',
		'AHT90',
		'HRLT',
		'HRLD',
		'RESD',
		'RLA5',
		'RM',
		'RMED',
		'RILM',
		'ILM',
		'LLM',
		'LL8',
		'M2R6',
		'AT60',
		'AT30',
		'AHT60',
		'AHT30',
		'RLA3',
		'RLA4',
		'RESM',
		'RS',
		'RSHAL',
		'RSHA',
		'RLL3',
		'RLA1',
		'AT10',
		'AHT10',
		'AT20',
		'AHT20',
		'RESS',
		'SFL',
		'LLS',
		'RXO',
		'RXOZ',
		'MSFL',
		'RMLL',
		'MLL',
		'MCFL',
		'MICRO',
		'RFOC',
		'RXO_EST',
		'RT_MOD',
		'RSAND_TS',
		'TS_OOB_FLAG',
		'TS_SINGULARITY_FLAG',
		'NPHI',
		'RHOB',
		'NPHI_ENV_CORR',
		'RHOB_ENV_CORR',
		'DTC',
		'DT',
		'DTCO',
		'AC',
		'DT4P',
		'PEF',
		'PE',
		'PEFZ',
		'PEFA',
		'DRHO',
		'HDRA',
		'DCOR',
		'RHOC',
		'NPHI_HC',
		'RHOB_HC',
		'RHOB_DEN_CORR',
		'RHOB_SYN',
		'NPHI_NEU_CORR',
		'NPHI_SYN',
		'DTC_CORR',
		'DTC_SYN',
		'DTS_CORR',
		'DTS_SYN',
		'PHIT',
		'PHIE',
		'PHIT_SAND',
		'PHIE_TS',
		'PHIT_BLK',
		'PHIE_BLK',
		'PHIT_P10',
		'PHIT_P90',
		'PHIE_P10',
		'PHIE_P90',
		'VCLAY',
		'VSHALE',
		'VSILT',
		'VSAND',
		'VCALC',
		'VDOLO',
		'VANHY',
		'VHALI',
		'VCOAL',
		'VSH_LAM',
		'VSH_DIS',
		'VSH_STR',
		'VSH_TS',
		'PERM',
		'PERM_TRANS',
		'PERM_P10',
		'PERM_P90',
		'PERM_BLK',
		'ROCK_FLAG',
		'DRT',
		'ROCK_FLAG_ML',
		'FZI',
		'R35',
		'RFN',
		'SWT',
		'SWE',
		'SXOT',
		'SXOE',
		'SXO_TIER',
		'SXO_EST',
		'CBW',
		'BVWE',
		'BVW',
		'BVHC',
		'BVH_RES',
		'BVH_MOV',
		'SWT_BLK',
		'SWE_BLK',
		'SW_P10',
		'SW_P90',
		'SWE_P10',
		'SWE_P90',
		'PAY_PROB',
		'SHF',
		'SW_SHF',
		'SW_CHOO',
		'SWIRR',
		'SWIRR_BUCKLES',
		'PAY_FLAGS',
		'VOIL',
		'VGAS',
		'VUNC',
		'VWATER',
		// Resolution-enhanced overlays: track their data so re-running the
		// enhancement (e.g. on a new selection) forces a Plotly re-render.
		'GR_ENH',
		'NPHI_ENH',
		'RHOB_ENH',
		// Source Rock / TOC curves: track them so running Passey TOC triggers Plotly re-render.
		'TOC',
		'TOC_PASSEY',
		'DELTA_LOG_R'
	] as const;

	let lastBaseTrackDeps: unknown[] | null = null;
	let lastCoreDeps: unknown[] | null = null;

	// Render or update Plotly chart reactively when curves or filters change
	// (Brushed intervals are rendered in the HTML overlay so brushing never triggers Plotly.react or zoom resets)
	$effect(() => {
		// Track dependencies
		const curves = wellData.curves;
		const visIndices = wellData.visibleIndices;
		const tops = wellData.tops;
		const perforations = wellData.perforations;
		const coreSamples = wellData.coreSamples;
		const renderGen = wellData.wellLoadGeneration;

		const currentBaseDeps: unknown[] = [
			workbench.singleWellStep,
			visIndices,
			tops,
			perforations,
			showPerfColumn,
			showDtc,
			rhobScale,
			showSpectralGr,
			showSp,
			spTrackRange,
			showToc,
			showFluidInPore,
			showEnvCorrections,
			showMobility,
			mobilityData,
			fptTrackVisible,
			rockFlagTrackVisible,
			hasFptContactsInActiveZone,
			fptOverlayResult,
			fptTrackMode,
			fptOverlayScope,
			showFptContacts,
			fpt.showHydrostaticLine,
			fpt.hydrostaticDensity,
			mudGasTrackVisible,
			mudGasTrackMode,
			mudGasAnalysis,
			activeMudGasPeaks,
			bulkVolTrackVisible,
			bulkVolScaleMax,
			showSxo,
			hiddenCurves,
			wellData.holeSections,
			workbench.saturationParams.mudGasMinTotal,
			depthDisplay.unit,
			effectiveDepthIndex,
			showDualDepth,
			tsOverlayActive,
			enhancedOverlayActive,
			imputedOverlayActive,
			workbench.imputationPreviewActive,
			workbench.lithoParams.useImputedLogs,
			hcCorrectionActive,
			logBlockingActive,
			cpiUncertaintyActive,
			workbench.lithoParams.enableHcCorrection,
			workbench.lithoParams.model,
			workbench.lithoParams.minerals,
			workbench.lithoParams.enableCoalFlagging,
			workbench.saturationParams.method,
			projectData.drtMethod,
			projectData.activeDrtCutoffs,
			projectData.rockTypingResult,
			projectData.drtClassifierPropagated,
			projectData.drtPropagationMode,
			showCoreUnshiftedGhost,
			renderGen,
			...NON_CORE_TRACK_MNEMONICS.map((m) => curves[m])
		];
		const currentCoreDeps: unknown[] = [
			curves['CPORE'],
			curves['CORE_PORO'],
			curves['CPERM'],
			curves['CORE_PERM'],
			coreSamples
		];

		if (!PlotlyLib || !plotContainer) return;

		const baseUnchanged =
			plotReady &&
			lastBaseTrackDeps !== null &&
			lastBaseTrackDeps.length === currentBaseDeps.length &&
			lastBaseTrackDeps.every((v, i) => v === currentBaseDeps[i]);

		const coreUnchanged =
			lastCoreDeps !== null &&
			lastCoreDeps.length === currentCoreDeps.length &&
			lastCoreDeps.every((v, i) => v === currentCoreDeps[i]);

		lastBaseTrackDeps = currentBaseDeps;
		lastCoreDeps = currentCoreDeps;

		// Fast path 1: Only non-plotted curves changed (e.g. VSH_GR / VSH_DN during Vsh calibration) -> skip!
		if (baseUnchanged && coreUnchanged) {
			return;
		}

		let cancelled = false;
		let preRenderRaf = 0;
		let postRenderRaf = 0;
		let renderTimer: ReturnType<typeof setTimeout> | null = null;

		// Fast path 2: Only CPORE / CPERM / coreSamples changed (e.g. Core Depth Shift slider drag)
		// -> restyle just the 1-2 core marker traces in <0.5ms instead of rebuilding all 44 traces!
		if (baseUnchanged && !coreUnchanged && (cporeTraceIdx >= 0 || cpermTraceIdx >= 0)) {
			preRenderRaf = requestAnimationFrame(() => {
				if (cancelled || !PlotlyLib || !plotContainer) return;
				const deptAll = curves['DEPT'] ?? curves['DEPTH'] ?? [];
				const tvdssAll = getWellTvdssArray();
				const plotDepthsAll: number[] =
					effectiveDepthIndex === 'TVDSS' && hasTvdss
						? deptAll.map((d, i) => {
								const tv = tvdssAll && i < tvdssAll.length ? tvdssAll[i] : null;
								if (typeof tv === 'number' && Number.isFinite(tv)) return tv;
								return mdToTvdss(d);
							})
						: deptAll;
				const { cporeX, cporeY, cporeCustom, cpermX, cpermY, cpermCustom } = untrack(() =>
					buildCoreMarkerData(visIndices, plotDepthsAll)
				);
				if (cporeTraceIdx >= 0) {
					PlotlyLib.restyle(
						plotContainer,
						{ x: [cporeX], y: [cporeY], customdata: [cporeCustom] },
						[cporeTraceIdx]
					);
				}
				if (cpermTraceIdx >= 0) {
					PlotlyLib.restyle(
						plotContainer,
						{ x: [cpermX], y: [cpermY], customdata: [cpermCustom] },
						[cpermTraceIdx]
					);
				}
			});
			return () => {
				cancelled = true;
				if (preRenderRaf) cancelAnimationFrame(preRenderRaf);
			};
		}

		const runPlotRender = () => {
			if (cancelled || !PlotlyLib || !plotContainer) return;
			const defaultDepthRange = untrack(() => syncYRangeIfFilterChanged());
			const { traces, layout } = untrack(() => buildTracesAndLayout());
			untrack(() =>
				PlotlyLib.react(plotContainer, traces, layout, {
					responsive: true,
					displaylogo: false,
					scrollZoom: true,
					modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d', 'toImage', 'resetScale2d']
				})
			)
				.then(() => {
					if (cancelled) return;
					syncPlotBounds();
					const fullYAxis = (plotContainer as any)?._fullLayout?.yaxis;
					if (fullYAxis) {
						fullYAxis._rangeInitial0 = defaultDepthRange[0];
						fullYAxis._rangeInitial1 = defaultDepthRange[1];
					}
					if (!plotReady && plotContainer) {
						plotReady = true;
						let hoverRaf = 0;
						(plotContainer as any).on('plotly_hover', (ev: any) => {
							if (isInspectionLocked) return;
							const pt = ev?.points?.[0];
							if (pt && typeof pt.y === 'number' && Number.isFinite(pt.y)) {
								const nextY =
									effectiveDepthIndex === 'TVDSS' ? tvdssToMd(pt.y) : pt.y;
								cancelAnimationFrame(hoverRaf);
								hoverRaf = requestAnimationFrame(() => {
									if (isInspectionLocked) return;
									workbench.cursorDepth = nextY;
								});
							}
						});
						const extractRelayoutRange = (ev: any): [number, number] | null => {
							if (
								ev?.['yaxis.range[0]'] !== undefined &&
								ev?.['yaxis.range[1]'] !== undefined
							) {
								return [Number(ev['yaxis.range[0]']), Number(ev['yaxis.range[1]'])];
							}
							if (Array.isArray(ev?.['yaxis.range'])) {
								return [Number(ev['yaxis.range'][0]), Number(ev['yaxis.range'][1])];
							}
							const fullRange = (plotContainer as any)?._fullLayout?.yaxis?.range;
							if (Array.isArray(fullRange) && fullRange.length === 2) {
								return [Number(fullRange[0]), Number(fullRange[1])];
							}
							return null;
						};
						let relayoutRaf = 0;
						(plotContainer as any).on('plotly_relayouting', (ev: any) => {
							const nextRange = extractRelayoutRange(ev);
							cancelAnimationFrame(relayoutRaf);
							relayoutRaf = requestAnimationFrame(() => {
								if (
									nextRange &&
									Number.isFinite(nextRange[0]) &&
									Number.isFinite(nextRange[1])
								) {
									yRange = [nextRange[0], nextRange[1]];
								}
							});
						});
						(plotContainer as any).on('plotly_relayout', (ev: any) => {
							cancelAnimationFrame(relayoutRaf);
							if (
								ev?.['yaxis.tickvals'] !== undefined ||
								ev?.['xaxis9.range'] !== undefined
							) {
								return;
							}
							const nextRange = extractRelayoutRange(ev);
							if (
								nextRange &&
								Number.isFinite(nextRange[0]) &&
								Number.isFinite(nextRange[1])
							) {
								if (
									programmaticRelayoutDepth === 0 &&
									lastCommittedYRange &&
									!rangesNearlyEqual(lastCommittedYRange, nextRange)
								) {
									zoomHistory = pushZoomHistory(
										zoomHistory,
										lastCommittedYRange,
										nextRange
									);
								}
								yRange = [nextRange[0], nextRange[1]];
								lastCommittedYRange = [nextRange[0], nextRange[1]];
								updateDepthTicks(yRange);
								updateFptAxisRange(yRange);
							}
							relayoutRaf = requestAnimationFrame(() => {
								syncPlotBounds();
							});
						});
					}
					// Wait one animation frame after Plotly updates DOM so the browser paints
					// the new well tracks on screen before marking the well status as "Loaded well xxx".
					postRenderRaf = requestAnimationFrame(() => {
						if (!cancelled) {
							wellData.completeWellRenderStatus(renderGen);
						}
					});
				})
				.catch(() => {
					if (!cancelled) {
						wellData.completeWellRenderStatus(renderGen);
					}
				});
		};

		if (untrack(() => wellData.isRenderingPlot)) {
			// Yield one paint frame so the status bar visibly updates to "Rendering well plot..."
			// before buildTracesAndLayout() and Plotly.react() execute on the main thread.
			preRenderRaf = requestAnimationFrame(() => {
				renderTimer = setTimeout(runPlotRender, 0);
			});
		} else {
			preRenderRaf = requestAnimationFrame(runPlotRender);
		}

		return () => {
			cancelled = true;
			if (preRenderRaf) cancelAnimationFrame(preRenderRaf);
			if (postRenderRaf) cancelAnimationFrame(postRenderRaf);
			if (renderTimer) clearTimeout(renderTimer);
		};
	});

	// Convert a depth value to CSS top percentage inside the plot area (margin top=6px, bottom=8px)
	function depthToPercent(depth: number): number | null {
		const [d0, d1] = yRange;
		if (!Number.isFinite(d0) || !Number.isFinite(d1) || d0 === d1) return null;
		const topD = Math.min(d0, d1);
		const botD = Math.max(d0, d1);
		const span = botD - topD;
		if (span <= 0) return null;
		const ratio = (depth - topD) / span;
		if (ratio < 0 || ratio > 1) return null;
		return ratio * 100;
	}

	function depthToUnclampedPercent(depth: number): number | null {
		const [d0, d1] = yRange;
		if (!Number.isFinite(d0) || !Number.isFinite(d1) || d0 === d1) return null;
		const topD = Math.min(d0, d1);
		const botD = Math.max(d0, d1);
		const span = botD - topD;
		if (span <= 0) return null;
		return ((depth - topD) / span) * 100;
	}

	function mdToPlotDepth(md: number): number {
		return effectiveDepthIndex === 'TVDSS' ? mdToTvdss(md) : md;
	}

	function formatDeltaDisplay(deltaM: number): string {
		const v = depthFromMeters(deltaM, depthDisplay.unit);
		return `${v >= 0 ? '+' : ''}${fmtNum(v, 2)} ${depthDisplay.unit}`;
	}

	function getTieSeverityForIndex(idx: number): TieSegmentSeverity {
		let worst: TieSegmentSeverity = 'ok';
		for (const seg of tieSegmentAnalyses) {
			if (seg.fromIdx === idx || seg.toIdx === idx) {
				if (seg.severity === 'bad') return 'bad';
				if (seg.severity === 'warn') worst = 'warn';
			}
		}
		return worst;
	}

	function poroValueToPlotXPct(poro: number): number | null {
		if (!Number.isFinite(poro) || poro <= 0) return null;
		const normP = poro > 1 ? poro / 100 : poro;
		const r0 = Number(POROSITY_TRACK_RANGE[0]);
		const r1 = Number(POROSITY_TRACK_RANGE[1]);
		const span = r1 - r0;
		if (span === 0) return null;
		const frac = Math.min(1, Math.max(0, (normP - r0) / span));
		const [d0, d1] = trackLayout.porosity.domain;
		return (d0 + frac * (d1 - d0)) * 100;
	}

	function permValueToPlotXPct(perm: number): number | null {
		if (!Number.isFinite(perm) || perm <= 0) return null;
		const log0 = Math.log10(PERMEABILITY_TRACK_RANGE[0]);
		const log1 = Math.log10(PERMEABILITY_TRACK_RANGE[1]);
		if (log1 === log0) return null;
		const frac = Math.min(1, Math.max(0, (Math.log10(perm) - log0) / (log1 - log0)));
		const [d0, d1] = trackLayout.perm.domain;
		return (d0 + frac * (d1 - d0)) * 100;
	}

	function findNearestVisibleCorePlug(
		clientY: number,
		clientX: number,
		plotTop: number,
		plotHeight: number,
		plotLeft: number,
		plotWidth: number,
		viewMin: number,
		viewMax: number,
		maxPx: number = 14,
		allowGhostSnap: boolean = false
	): CorePlugSnapMatch | null {
		const span = viewMax - viewMin;
		if (!Number.isFinite(span) || span <= 0 || plotHeight <= 0) return null;

		const xRel = plotWidth > 0 ? (clientX - plotLeft) / plotWidth : -1;
		const preferTrack: 'porosity' | 'perm' | null =
			xRel >= trackLayout.porosity.domain[0] && xRel <= trackLayout.porosity.domain[1]
				? 'porosity'
				: xRel >= trackLayout.perm.domain[0] && xRel <= trackLayout.perm.domain[1]
					? 'perm'
					: null;

		const basePlugs = wellData.getBaseCorePlugs();
		const inputs: CorePlugSnapInput[] = [];

		for (const p of basePlugs) {
			const dispD = wellData.computeShiftedCoreDepth(p.raw_depth);
			const filterD = allowGhostSnap ? p.raw_depth : dispD;
			if (!Number.isFinite(filterD) || !wellData.isDepthInActiveFilter(filterD)) continue;
			const xPoroPct =
				p.porosity !== null && Number.isFinite(p.porosity) && p.porosity > 0
					? poroValueToPlotXPct(p.porosity)
					: null;
			const xPermPct =
				p.permeability !== null && Number.isFinite(p.permeability) && p.permeability > 0
					? permValueToPlotXPct(p.permeability)
					: null;
			inputs.push({
				rawDepth: p.raw_depth,
				displayedDepth: dispD,
				label: p.sample_name,
				xPoroPct,
				xPermPct,
				hasVisibleMarker: xPoroPct !== null || xPermPct !== null
			});
		}

		return selectCorePlugSnapCandidate({
			plugs: inputs,
			cursorY: clientY,
			cursorX: clientX,
			plotTop,
			plotHeight,
			plotLeft,
			plotWidth,
			viewMin,
			viewMax,
			mdToPlotDepth,
			maxPx,
			allowGhostSnap,
			preferTrack
		});
	}

	function startTiePointDrag(e: PointerEvent, idx: number) {
		if (e.button !== 0 || !plotContainer) return;
		const tp = wellData.coreTiePoints[idx];
		if (!tp) return;
		e.preventDefault();
		e.stopPropagation();

		wellData.pushCoreShiftUndoSnapshot();
		tieDragState = { idx, depthMd: tp.logDepth };
		workbench.setCoreTieHovered(idx);

		const rect = plotContainer.getBoundingClientRect();
		const plotTop = rect.top + 6;
		const plotHeight = Math.max(1, rect.height - 14);
		const [maxD, minD] = yRange;
		const viewMin = Math.min(minD, maxD);
		const viewMax = Math.max(minD, maxD);

		let dragRaf = 0;
		const onMove = (moveEvent: PointerEvent) => {
			const relY = Math.min(1, Math.max(0, (moveEvent.clientY - plotTop) / plotHeight));
			const plotD = viewMin + relY * (viewMax - viewMin);
			const rawNextMd = effectiveDepthIndex === 'TVDSS' ? tvdssToMd(plotD) : plotD;
			const clampedMd = moveEvent.shiftKey
				? rawNextMd
				: clampTieLogDepthForMonotonicDrag(wellData.coreTiePoints, idx, rawNextMd);
			const nextMd = Number(clampedMd.toFixed(3));
			tieDragState = { idx, depthMd: nextMd };
			workbench.cursorDepth = nextMd;
			if (dragRaf) cancelAnimationFrame(dragRaf);
			dragRaf = requestAnimationFrame(() => {
				dragRaf = 0;
				wellData.updateCoreTiePoint(
					idx,
					{ logDepth: nextMd },
					{ sort: false, recordHistory: false }
				);
			});
		};

		const cleanup = () => {
			if (dragRaf) {
				cancelAnimationFrame(dragRaf);
				dragRaf = 0;
			}
			window.removeEventListener('pointermove', onMove);
			window.removeEventListener('pointerup', onUp);
			window.removeEventListener('pointercancel', onCancel);
		};

		const onUp = () => {
			cleanup();
			if (tieDragState) {
				wellData.updateCoreTiePoint(
					idx,
					{ logDepth: tieDragState.depthMd },
					{ sort: true, recordHistory: false }
				);
			}
			tieDragState = null;
		};

		const onCancel = () => {
			cleanup();
			tieDragState = null;
		};

		window.addEventListener('pointermove', onMove);
		window.addEventListener('pointerup', onUp);
		window.addEventListener('pointercancel', onCancel);
	}

	interface GutterTick {
		key: string;
		text: string;
		pct: number;
	}

	function computeDepthGutterTicks(
		range: readonly [number, number],
		tickFn: DepthTickFn = depthAxisTicks
	) {
		const [d0, d1] = range;
		if (!Number.isFinite(d0) || !Number.isFinite(d1) || d0 === d1) {
			return {
				primary: [] as GutterTick[],
				primaryMinor: [] as number[],
				secondary: [] as GutterTick[]
			};
		}

		const unit = depthDisplay.unit;
		const viewMin = Math.min(d0, d1);
		const viewMax = Math.max(d0, d1);
		const span = viewMax - viewMin;
		if (span <= 0) {
			return {
				primary: [] as GutterTick[],
				primaryMinor: [] as number[],
				secondary: [] as GutterTick[]
			};
		}

		// 1. Primary Ticks
		const primaryAxis = tickFn([viewMin, viewMax], unit);
		const primaryTicks: GutterTick[] = [];
		const primaryMinor: number[] = [];

		for (let i = 0; i < primaryAxis.tickvals.length; i++) {
			const valM = primaryAxis.tickvals[i];
			const ratio = (valM - viewMin) / span;
			if (ratio >= -0.01 && ratio <= 1.01) {
				const pct = Math.max(0, Math.min(100, ratio * 100));
				primaryTicks.push({
					key: `prim_${i}_${valM}`,
					text: primaryAxis.ticktext[i],
					pct
				});
			}
		}

		// Minor ticks between primary major ticks
		if (primaryAxis.tickvals.length >= 2) {
			const stepM = Math.abs(primaryAxis.tickvals[1] - primaryAxis.tickvals[0]);
			const subStepM = stepM / 5;
			const startVal = primaryAxis.tickvals[0] - stepM;
			const endVal = primaryAxis.tickvals[primaryAxis.tickvals.length - 1] + stepM;
			for (let v = startVal; v <= endVal; v += subStepM) {
				const isMajor = primaryAxis.tickvals.some(
					(mv) => Math.abs(mv - v) < subStepM * 0.1
				);
				if (!isMajor) {
					const ratio = (v - viewMin) / span;
					if (ratio >= 0 && ratio <= 1) {
						primaryMinor.push(ratio * 100);
					}
				}
			}
		}

		// 2. Secondary Ticks (only when showDualDepth is true)
		const secondaryTicks: GutterTick[] = [];
		if (showDualDepth) {
			let secMinM: number;
			let secMaxM: number;
			if (effectiveDepthIndex === 'TVDSS') {
				// Primary is TVDSS, secondary is MD
				const mdTop = tvdssToMd(viewMin);
				const mdBot = tvdssToMd(viewMax);
				secMinM = Math.min(mdTop, mdBot);
				secMaxM = Math.max(mdTop, mdBot);
			} else {
				// Primary is MD, secondary is TVDSS
				const tvTop = mdToTvdss(viewMin);
				const tvBot = mdToTvdss(viewMax);
				secMinM = Math.min(tvTop, tvBot);
				secMaxM = Math.max(tvTop, tvBot);
			}

			if (Number.isFinite(secMinM) && Number.isFinite(secMaxM) && secMaxM > secMinM) {
				const secAxis = tickFn([secMinM, secMaxM], unit);
				for (let j = 0; j < secAxis.tickvals.length; j++) {
					const secValM = secAxis.tickvals[j];
					const primEquivM =
						effectiveDepthIndex === 'TVDSS' ? mdToTvdss(secValM) : tvdssToMd(secValM);
					const ratio = (primEquivM - viewMin) / span;
					if (ratio >= -0.01 && ratio <= 1.01) {
						const pct = Math.max(0, Math.min(100, ratio * 100));
						secondaryTicks.push({
							key: `sec_${j}_${secValM}`,
							text: secAxis.ticktext[j],
							pct
						});
					}
				}
			}
		}

		return { primary: primaryTicks, primaryMinor, secondary: secondaryTicks };
	}

	let depthGutterTicks = $derived.by(() => computeDepthGutterTicks(yRange));

	// Deduplicated, sorted formation zones in active plot depth units (meters) for the dedicated ZONES column
	let sortedPlotZones = $derived.by<PlotZoneItem[]>(() => {
		if (!wellData.tops.length) return [];
		const seen = new Set<string>();
		const sorted = [...wellData.tops]
			.sort((a, b) => a.depth - b.depth)
			.filter((t) => {
				const key = `${t.name.trim().toUpperCase()}@${t.depth.toFixed(1)}`;
				if (seen.has(key)) return false;
				seen.add(key);
				return true;
			});
		return sorted.map((t, i) => {
			const rawTopD = t.depth;
			const rawBotD = i + 1 < sorted.length ? sorted[i + 1].depth : wellData.depthRange.max;
			const topM = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawTopD) : rawTopD;
			const botM = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawBotD) : rawBotD;
			const tooltip = hasTvdss
				? `${t.name} — ${formatLogDepth(rawTopD)} MD · ${formatLogDepth(mdToTvdss(rawTopD))} TVDSS`
				: `${t.name} — ${formatLogDepth(rawTopD)}`;
			return {
				name: t.name,
				topM,
				botM,
				color: ZONE_BAND_COLORS[i % ZONE_BAND_COLORS.length],
				tooltip
			};
		});
	});

	let zoneColumnLayout = $derived.by(() =>
		showZoneColumn
			? computeZoneColumnLayout(sortedPlotZones, yRange, plotAreaHeight)
			: { bands: [], lines: [], labels: [] }
	);

	// Sorted perforation / DST intervals in active plot depth units (meters) for the dedicated PERF / DST rail
	let sortedPlotPerfs = $derived.by<PlotPerfItem[]>(() => {
		if (!activePerforations.length) return [];
		return [...activePerforations]
			.sort((a, b) => Math.min(a.top, a.bottom) - Math.min(b.top, b.bottom))
			.map((p) => {
				const rawTop = Math.min(p.top, p.bottom);
				const rawBot = Math.max(p.top, p.bottom);
				const topM = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawTop) : rawTop;
				const botM = effectiveDepthIndex === 'TVDSS' ? mdToTvdss(rawBot) : rawBot;
				const thick = Math.abs(rawBot - rawTop);
				const tvdssTxt = hasTvdss
					? ` · TVDSS ${formatLogDepth(mdToTvdss(rawTop))}–${formatLogDepth(mdToTvdss(rawBot))}`
					: '';
				const descTxt = p.description ? ` — ${p.description}` : '';
				return {
					name: p.name,
					topM: Math.min(topM, botM),
					botM: Math.max(topM, botM),
					tooltip: `${p.name}: ${formatLogDepth(rawTop)}–${formatLogDepth(rawBot)} MD (${formatLogDepth(thick)})${tvdssTxt}${descTxt}`
				};
			});
	});

	let perfColumnLayout = $derived.by(() =>
		showPerfColumn ? computePerfColumnLayout(sortedPlotPerfs, yRange, plotAreaHeight) : []
	);

	// ---- Export (PNG / interactive HTML) ----
	let headerEl = $state<HTMLElement | null>(null);
	let exportBusy = $state(false);
	let exportError = $state('');
	let exportCurrentRange = $derived<[number, number]>([
		Math.min(yRange[0], yRange[1]),
		Math.max(yRange[0], yRange[1])
	]);
	let exportFullRange = $derived.by<[number, number]>(() => {
		const r = getDefaultDepthRange();
		return [Math.min(r[0], r[1]), Math.max(r[0], r[1])];
	});
	let exportFitPlotHeight = $derived(
		Math.max(
			100,
			(plotContainer?.clientHeight ?? 800) - PLOT_MARGIN.t - PLOT_MARGIN.b
		)
	);

	/** Fluid contacts are an HTML overlay in the app, so redraw them as Plotly shapes for export. */
	function exportContactDecor(top: number, bottom: number) {
		const shapes: any[] = [];
		const annotations: any[] = [];
		if (!workbench.logShowContacts) return { shapes, annotations };
		for (const contact of wellData.contacts) {
			const plotD =
				effectiveDepthIndex === 'TVDSS' ? contact.depth : tvdssToMd(contact.depth);
			if (!Number.isFinite(plotD) || plotD < top || plotD > bottom) continue;
			shapes.push({
				type: 'line',
				xref: 'paper',
				yref: 'y',
				x0: 0,
				x1: 1,
				y0: plotD,
				y1: plotD,
				line: { color: 'rgba(225, 29, 72, 0.9)', width: 2, dash: 'dot' },
				layer: 'above'
			});
			annotations.push({
				xref: 'paper',
				yref: 'y',
				x: 0.997,
				y: plotD,
				xanchor: 'right',
				yanchor: 'bottom',
				text: `◆ ${contact.type} (${formatLogDepth(contact.depth)})`,
				showarrow: false,
				captureevents: false,
				font: { family: 'JetBrains Mono, monospace', size: 9, color: '#9F1239' },
				bgcolor: 'rgba(255, 241, 242, 0.95)',
				bordercolor: '#FECDD3',
				borderwidth: 1,
				borderpad: 1.5
			});
		}
		return { shapes, annotations };
	}

	async function runWellPlotExport(req: ExportRequest) {
		if (!PlotlyLib || !plotContainer || !headerEl) return;
		exportBusy = true;
		exportError = '';
		try {
			const paletteMode: FluidPaletteMode = req.colorblindSafe ? 'colorblind' : 'standard';
			const { traces, layout } = untrack(() => buildTracesAndLayout({ paletteMode }));
			if (!traces.length) throw new Error('Nothing to export: no visible data.');

			// 1. Resolve the depth range in plot units (meters), top < bottom.
			const full = untrack(() => getDefaultDepthRange());
			const fullTop = Math.min(full[0], full[1]);
			const fullBottom = Math.max(full[0], full[1]);
			let top: number;
			let bottom: number;
			if (req.rangeMode === 'full') {
				[top, bottom] = [fullTop, fullBottom];
			} else if (req.rangeMode === 'custom') {
				const t = depthToMeters(req.customTop ?? NaN, depthDisplay.unit);
				const b = depthToMeters(req.customBottom ?? NaN, depthDisplay.unit);
				if (!Number.isFinite(t) || !Number.isFinite(b) || b <= t) {
					throw new Error('Invalid top / bottom depth.');
				}
				top = Math.max(fullTop, t);
				bottom = Math.min(fullBottom, b);
				if (bottom <= top) throw new Error('Top / bottom is outside the well interval.');
			} else {
				top = Math.min(yRange[0], yRange[1]);
				bottom = Math.max(yRange[0], yRange[1]);
			}
			const span = bottom - top;
			if (!Number.isFinite(span) || span <= 0) throw new Error('Empty depth range.');

			const unit = depthDisplay.unit;
			const well = req.wellNameOverride?.trim() || workbench.wellId || 'well';
			const rangeText = `${depthFromMeters(top, unit).toFixed(1)}–${depthFromMeters(bottom, unit).toFixed(1)} ${unit}`;
			const now = new Date();
			const pad2 = (n: number) => String(n).padStart(2, '0');
			const stamp = `${now.getFullYear()}-${pad2(now.getMonth() + 1)}-${pad2(now.getDate())} ${pad2(now.getHours())}:${pad2(now.getMinutes())}`;
			const logoSrc = req.cleanHeader ? undefined : await logoToDataUrl(quickPpLogo);
			const rawProjectName =
				projectData.projects.find(
					(p) => String(p.project_id) === String(workbench.projectId)
				)?.name ??
				projectData.summary?.name ??
				undefined;
			const projectName = req.hideProjectName ? undefined : rawProjectName;
			const exporter = req.cleanHeader
				? undefined
				: authState.user?.full_name?.trim() || authState.user?.username || undefined;
			const makeTitle = (scaleLabel: string) => ({
				project: projectName,
				main: well,
				fields: [
					{ label: `Interval (${effectiveDepthIndex})`, value: rangeText },
					{ label: 'Scale', value: scaleLabel }
				],
				exportedBy: exporter,
				exportedAt: stamp,
				version: req.cleanHeader ? undefined : authState.appVersion || undefined,
				logoSrc,
				cleanHeader: Boolean(req.cleanHeader)
			});
			const baseName = sanitizeFilename(
				`${well}_${effectiveDepthIndex}_${depthFromMeters(top, unit).toFixed(0)}-${depthFromMeters(bottom, unit).toFixed(0)}${unit}`
			);
			const css = collectPageCss();
			const contacts = exportContactDecor(top, bottom);
			const viewRange: [number, number] = [bottom, top]; // reversed: shallow at the top
			const stdMargin = { r: PLOT_MARGIN.r, t: PLOT_MARGIN.t, b: PLOT_MARGIN.b, autoexpand: false };

			if (req.format === 'png' || req.format === 'svg') {
				const width = recommendedExportWidth;
				const fontScale = computePrintTypographyScale(
					width,
					req.printWidthMm,
					req.minPrintFontPt ?? 7.5
				);
				const zones = untrack(() => sortedPlotZones);
				const visibleZones = zones.filter((z) => z.botM >= top && z.topM <= bottom);
				const depthW = Math.round(depthTrackWidth * Math.min(1.4, fontScale));
				const zoneW = showZoneColumn
					? computeZoneColumnWidthForLabels(visibleZones.length ? visibleZones : zones, {
							fontScale
						})
					: 0;
				const perfW = perfTrackWidth;
				const gutterW = depthW + zoneW + perfW;
				const header = buildExportHeaderBlock({
					headerEl,
					width,
					gutterWidth: gutterW,
					rightPad: PLOT_MARGIN.r,
					collapseDual: false,
					zoneWidth: zoneW,
					fontScale,
					colorblindSafe: Boolean(req.colorblindSafe),
					title: makeTitle(req.scaleDenominator ? `1:${req.scaleDenominator}` : 'Fit to screen')
				});
				const svgHeader =
					req.format === 'svg' ? serializeBlockToSvgGroup(header, width) : null;
				const headerHeight = svgHeader ? svgHeader.height : measureBlock(header, width);
				const size = computeStaticSize({
					spanM: span,
					scaleDenominator: req.scaleDenominator,
					fitPlotHeightPx: exportFitPlotHeight,
					dpi: req.format === 'svg' ? 96 : req.dpi,
					headerHeightPx: headerHeight,
					cssWidth: width
				});
				if (req.format === 'png' && !size.ok) throw new Error(size.reason);

				const tickFn: DepthTickFn = req.scaleDenominator
					? makeStepTickFn(scaleDepthStep(req.scaleDenominator, unit))
					: depthAxisTicks;
				const gutterTicks = untrack(() => computeDepthGutterTicks(viewRange, tickFn));
				const plotAreaH = Math.max(40, size.plotCssHeight - PLOT_MARGIN.t - PLOT_MARGIN.b);
				const zoneLayout = showZoneColumn
					? computeZoneColumnLayout(zones, viewRange, plotAreaH, {
							minGapPx: Math.round(12 * fontScale),
							padPx: Math.round(7 * fontScale)
						})
					: null;
				const perfs = untrack(() => sortedPlotPerfs);
				const perfLayout = showPerfColumn
					? computePerfColumnLayout(perfs, viewRange, plotAreaH, {
							minGapPx: Math.round(14 * fontScale),
							padPx: Math.round(8 * fontScale)
						})
					: null;
				const gutter = buildGutterDecor(
					gutterTicks,
					showDualDepth,
					depthW,
					zoneLayout,
					zoneW,
					perfLayout,
					perfW,
					{ fontScale }
				);
				const exportLayout = {
					...layout,
					autosize: false,
					width,
					height: size.plotCssHeight,
					margin: { l: gutterW, ...stdMargin },
					yaxis: {
						...layout.yaxis,
						range: viewRange,
						tickmode: 'array',
						...tickFn(viewRange, unit)
					},
					shapes: [...(layout.shapes ?? []), ...gutter.shapes, ...contacts.shapes],
					annotations: [
						...(layout.annotations ?? []),
						...gutter.annotations,
						...contacts.annotations
					]
				};

				const scaleTag = req.scaleDenominator ? `_1to${req.scaleDenominator}` : '';
				if (req.format === 'svg') {
					const plotSvgDataUrl: string = await PlotlyLib.toImage(
						{ data: traces, layout: exportLayout },
						{ format: 'svg', width, height: size.plotCssHeight }
					);
					const svgText = composeStaticSvg({
						headerSvgGroup: svgHeader!.svgGroup,
						headerHeight,
						plotSvgDataUrl,
						cssWidth: width,
						plotCssHeight: size.plotCssHeight,
						printWidthMm: req.printWidthMm
					});
					const blob = new Blob([svgText], { type: 'image/svg+xml;charset=utf-8' });
					downloadBlob(blob, `${baseName}${scaleTag}.svg`);
				} else {
					const headerImg = await blockToImage(header, width, headerHeight, css);
					const plotDataUrl: string = await PlotlyLib.toImage(
						{ data: traces, layout: exportLayout },
						{ format: 'png', width, height: size.plotCssHeight, scale: size.pixelRatio }
					);
					const blob = await composeStaticPng({
						headerImg,
						headerHeight,
						plotDataUrl,
						cssWidth: width,
						plotCssHeight: size.plotCssHeight,
						pixelRatio: size.pixelRatio
					});
					downloadBlob(blob, `${baseName}${scaleTag}.png`);
				}
			} else {
				const depthW = depthTrackWidth;
				const zoneW = zoneTrackWidth;
				const perfW = perfTrackWidth;
				const gutterW = depthW + zoneW + perfW;
				const width = Math.max(960, plotContainer.clientWidth + 0);
				const height = Math.max(500, plotContainer.clientHeight);
				const header = buildExportHeaderBlock({
					headerEl,
					width,
					gutterWidth: gutterW,
					rightPad: PLOT_MARGIN.r,
					collapseDual: false,
					title: makeTitle('Interactive')
				});
				const exportLayout = {
					...layout,
					autosize: false,
					width,
					height,
					margin: { l: gutterW, ...stdMargin },
					yaxis: buildHtmlDepthAxis(layout.yaxis ?? {}, viewRange, [fullBottom, fullTop], unit),
					shapes: [...(layout.shapes ?? []), ...contacts.shapes],
					annotations: [...(layout.annotations ?? []), ...contacts.annotations]
				};
				const mdTvdssPairs = showDualDepth
					? untrack(() => simplifyDepthPairs(depthMappingPairs.byMd))
					: [];
				const zones = showZoneColumn ? untrack(() => sortedPlotZones) : [];
				const perfs = showPerfColumn ? untrack(() => sortedPlotPerfs) : [];
				const plotlyModule: any = await import('plotly.js-dist-min/plotly.min.js?raw');
				const html = buildInteractiveHtml({
					title: `${well} well log`,
					css,
					headerBlock: header,
					width,
					height,
					plotlySource: plotlyModule.default as string,
					data: traces,
					layout: exportLayout,
					imageFilename: baseName,
					gutter: {
						unit,
						effectiveDepthIndex,
						showDualDepth,
						depthTrackWidth: depthW,
						zoneTrackWidth: zoneW,
						perfTrackWidth: perfW,
						mdTvdssPairs,
						zones,
						perfs
					}
				});
				downloadBlob(new Blob([html], { type: 'text/html;charset=utf-8' }), `${baseName}.html`);
			}
		} catch (err) {
			console.error('Well plot export failed', err);
			exportError = err instanceof Error ? err.message : String(err);
		} finally {
			exportBusy = false;
		}
	}

	// Convert a depth interval [top, bottom] to clipped CSS { topPct, heightPct } inside [0, 100]%
	function intervalToOverlayBox(
		topDepth: number,
		bottomDepth: number
	): { topPct: number; heightPct: number } | null {
		const [maxD, minD] = yRange;
		const viewMin = Math.min(minD, maxD);
		const viewMax = Math.max(minD, maxD);
		const span = viewMax - viewMin;
		if (!Number.isFinite(span) || span <= 0) return null;

		const d0 = Math.min(topDepth, bottomDepth);
		const d1 = Math.max(topDepth, bottomDepth);
		if (d1 < viewMin || d0 > viewMax) return null;

		const clippedTop = Math.max(viewMin, d0);
		const clippedBot = Math.min(viewMax, d1);
		const topPct = ((clippedTop - viewMin) / span) * 100;
		const heightPct = Math.max(0.35, ((clippedBot - clippedTop) / span) * 100);
		return { topPct, heightPct };
	}

	function selectDepthIntervalIndices(d0: number, d1: number, append: boolean = false) {
		const minD = Math.min(d0, d1);
		const maxD = Math.max(d0, d1);
		const plotDepths = resolvePlotDepthsArray();
		const next: number[] = append ? Array.from(workbench.brushedDepthIndices) : [];
		for (const idx of wellData.visibleIndices) {
			const d = plotDepths[idx];
			if (typeof d === 'number' && Number.isFinite(d) && d >= minD && d <= maxD) {
				next.push(idx);
			}
		}
		workbench.setBrushedIndices(next);
	}

	function handlePlotPointerDownCapture(e: PointerEvent) {
		if (e.button !== 0 || !plotContainer) return;

		// Ignore clicks directly on interactive overlay handles/buttons or Plotly modebar
		const targetEl = e.target as HTMLElement | null;
		if (targetEl?.closest('[data-overlay-interactive="true"], .modebar')) return;

		if (workbench.logAlignTiePick.active && workbench.logAlignTiePick.targetCurve) {
			const rect = plotContainer.getBoundingClientRect();
			const plotLeft = rect.left + plotAreaLeft;
			if (e.clientX < plotLeft) return;

			e.preventDefault();
			e.stopPropagation();

			const plotTop = rect.top + 6;
			const plotHeight = Math.max(1, rect.height - 14);
			const [maxD, minD] = yRange;
			const viewMin = Math.min(minD, maxD);
			const viewMax = Math.max(minD, maxD);
			if (!Number.isFinite(viewMin) || !Number.isFinite(viewMax) || viewMax <= viewMin) return;

			const relY = Math.min(1, Math.max(0, (e.clientY - plotTop) / plotHeight));
			const plotD = viewMin + relY * (viewMax - viewMin);
			const clickedMd = Number(
				(effectiveDepthIndex === 'TVDSS' ? tvdssToMd(plotD) : plotD).toFixed(3)
			);

			const lp = workbench.logAlignTiePick;
			const targetCurve = lp.targetCurve;
			if (!targetCurve) return;
			if (lp.step === 'pick_ref' && lp.pendingSourceDepthM !== null) {
				workbench.addLogAlignTiePoint(targetCurve, lp.pendingSourceDepthM, clickedMd);
				workbench.logAlignTiePick = {
					...lp,
					step: 'pick_source',
					pendingSourceDepthM: null
				};
			} else {
				workbench.logAlignTiePick = {
					...lp,
					step: 'pick_ref',
					pendingSourceDepthM: clickedMd
				};
			}
			return;
		}

		if (workbench.coreTiePick.active) {
			const rect = plotContainer.getBoundingClientRect();
			const plotLeft = rect.left + plotAreaLeft;
			const plotWidth = Math.max(1, rect.width - plotAreaLeft - plotAreaRight);
			if (e.clientX < plotLeft) return;

			e.preventDefault();
			e.stopPropagation();

			const plotTop = rect.top + 6;
			const plotHeight = Math.max(1, rect.height - 14);
			const [maxD, minD] = yRange;
			const viewMin = Math.min(minD, maxD);
			const viewMax = Math.max(minD, maxD);
			if (!Number.isFinite(viewMin) || !Number.isFinite(viewMax) || viewMax <= viewMin) return;

			const clientYToMd = (clientY: number) => {
				const relY = Math.min(1, Math.max(0, (clientY - plotTop) / plotHeight));
				const plotD = viewMin + relY * (viewMax - viewMin);
				return Number((effectiveDepthIndex === 'TVDSS' ? tvdssToMd(plotD) : plotD).toFixed(3));
			};

			const clickedMd = clientYToMd(e.clientY);
			const pick = workbench.coreTiePick;
			const allowGhostSnap = showCoreUnshiftedGhost && e.altKey;

			// Case 1: Re-picking a single field of an existing tie-point row
			if (pick.editingIdx !== null && pick.editingField !== null) {
				if (pick.editingField === 'coreDepth') {
					const snap = findNearestVisibleCorePlug(
						e.clientY,
						e.clientX,
						plotTop,
						plotHeight,
						plotLeft,
						plotWidth,
						viewMin,
						viewMax,
						14,
						allowGhostSnap
					);
					const rawD = snap
						? snap.rawDepth
						: allowGhostSnap
							? clickedMd
							: wellData.invertShiftedCoreDepth(clickedMd);
					wellData.updateCoreTiePoint(
						pick.editingIdx,
						{ coreDepth: rawD },
						{ sort: true, recordHistory: true }
					);
				} else {
					wellData.updateCoreTiePoint(
						pick.editingIdx,
						{ logDepth: clickedMd },
						{ sort: true, recordHistory: true }
					);
				}
				workbench.cancelCoreTiePick();
				return;
			}

			// Case 2: Completing step 2 (target log depth) of a two-click tie-point pick
			if (pick.step === 'log' && pick.pendingCoreRawDepth !== null) {
				wellData.addCoreTiePoint(pick.pendingCoreRawDepth, clickedMd, true);
				workbench.coreTiePick = {
					...workbench.coreTiePick,
					step: 'core',
					pendingCoreRawDepth: null,
					pendingCoreDisplayDepth: null,
					pendingPlugLabel: null,
					pendingPlugSource: null,
					pendingDotXPct: null
				};
				return;
			}

			// Case 3: Step 1 (core feature pick) — supports BOTH Click->Click and Press->Drag->Release
			const snap = findNearestVisibleCorePlug(
				e.clientY,
				e.clientX,
				plotTop,
				plotHeight,
				plotLeft,
				plotWidth,
				viewMin,
				viewMax,
				14,
				allowGhostSnap
			);
			const coreRawDepth = snap
				? snap.rawDepth
				: allowGhostSnap
					? clickedMd
					: wellData.invertShiftedCoreDepth(clickedMd);
			const coreDisplayDepth = snap ? snap.displayedDepth : clickedMd;
			const plugLabel = snap ? snap.label : null;
			const plugSource: 'shifted' | 'ghost' = snap
				? snap.source
				: allowGhostSnap
					? 'ghost'
					: 'shifted';
			const dotXPct = snap ? snap.dotXPct : null;

			pickDragState = {
				startClientY: e.clientY,
				coreRawDepth,
				coreDisplayDepth,
				plugLabel,
				plugSource,
				dotXPct,
				currentLogMd: clickedMd,
				moved: false
			};

			const DRAG_THRESHOLD_PX = 8;
			const onMove = (moveEvent: PointerEvent) => {
				if (!pickDragState) return;
				const dy = Math.abs(moveEvent.clientY - pickDragState.startClientY);
				const curMd = clientYToMd(moveEvent.clientY);
				pickDragState = {
					...pickDragState,
					currentLogMd: curMd,
					moved: dy >= DRAG_THRESHOLD_PX
				};
				workbench.cursorDepth = curMd;
			};

			const cleanup = () => {
				window.removeEventListener('pointermove', onMove);
				window.removeEventListener('pointerup', onUp);
				window.removeEventListener('pointercancel', onCancel);
			};

			const onUp = (upEvent: PointerEvent) => {
				const st = pickDragState;
				pickDragState = null;
				cleanup();
				if (!st) return;

				const didDrag = Math.abs(upEvent.clientY - st.startClientY) >= DRAG_THRESHOLD_PX;
				if (didDrag) {
					const endLogMd = clientYToMd(upEvent.clientY);
					wellData.addCoreTiePoint(st.coreRawDepth, endLogMd, true);
					workbench.coreTiePick = {
						...workbench.coreTiePick,
						step: 'core',
						pendingCoreRawDepth: null,
						pendingCoreDisplayDepth: null,
						pendingPlugLabel: null,
						pendingPlugSource: null,
						pendingDotXPct: null
					};
				} else {
					workbench.coreTiePick = {
						...workbench.coreTiePick,
						step: 'log',
						pendingCoreRawDepth: st.coreRawDepth,
						pendingCoreDisplayDepth: st.coreDisplayDepth,
						pendingPlugLabel: st.plugLabel,
						pendingPlugSource: st.plugSource,
						pendingDotXPct: st.dotXPct
					};
				}
			};

			const onCancel = () => {
				pickDragState = null;
				cleanup();
			};

			window.addEventListener('pointermove', onMove);
			window.addEventListener('pointerup', onUp);
			window.addEventListener('pointercancel', onCancel);
			return;
		}

		if (!intervalSelectMode && !e.shiftKey) return;

		e.preventDefault();
		e.stopPropagation();

		const rect = plotContainer.getBoundingClientRect();
		const plotTop = rect.top + 6;
		const plotHeight = Math.max(1, rect.height - 14);
		const [maxD, minD] = yRange;
		const viewMin = Math.min(minD, maxD);
		const viewMax = Math.max(minD, maxD);

		const clientYToDepth = (clientY: number) => {
			const relY = Math.min(1, Math.max(0, (clientY - plotTop) / plotHeight));
			return Number((viewMin + relY * (viewMax - viewMin)).toFixed(2));
		};

		const startD = clientYToDepth(e.clientY);
		const appendSelection = e.ctrlKey || e.metaKey;
		selectingInterval = { startDepth: startD, currentDepth: startD };
		workbench.cursorDepth = effectiveDepthIndex === 'TVDSS' ? tvdssToMd(startD) : startD;

		const onMove = (moveEvent: PointerEvent) => {
			if (!selectingInterval) return;
			const curD = clientYToDepth(moveEvent.clientY);
			selectingInterval = { ...selectingInterval, currentDepth: curD };
			workbench.cursorDepth = effectiveDepthIndex === 'TVDSS' ? tvdssToMd(curD) : curD;
		};

		const onUp = (upEvent: PointerEvent) => {
			if (selectingInterval) {
				const endD = clientYToDepth(upEvent.clientY);
				if (Math.abs(endD - selectingInterval.startDepth) < 0.05 && !appendSelection) {
					workbench.setBrushedIndices([]);
				} else {
					selectDepthIntervalIndices(selectingInterval.startDepth, endD, appendSelection);
				}
			}
			selectingInterval = null;
			window.removeEventListener('pointermove', onMove);
			window.removeEventListener('pointerup', onUp);
		};

		window.addEventListener('pointermove', onMove);
		window.addEventListener('pointerup', onUp);
	}

	function startMarkerDrag(
		e: PointerEvent,
		kind: 'top' | 'contact',
		id: string,
		name: string,
		initialDepth: number
	) {
		e.preventDefault();
		e.stopPropagation();
		if (!plotContainer) return;

		const initialPlotD =
			kind === 'contact'
				? effectiveDepthIndex === 'TVDSS'
					? initialDepth
					: tvdssToMd(initialDepth)
				: effectiveDepthIndex === 'TVDSS'
					? mdToTvdss(initialDepth)
					: initialDepth;
		draggingMarker = { kind, id, name, depth: initialDepth, plotDepth: initialPlotD };
		const rect = plotContainer.getBoundingClientRect();
		const plotTop = rect.top + 6;
		const plotHeight = Math.max(1, rect.height - 14);
		const [maxD, minD] = yRange;

		const onMove = (moveEvent: PointerEvent) => {
			if (!draggingMarker) return;
			const relY = Math.min(1, Math.max(0, (moveEvent.clientY - plotTop) / plotHeight));
			const newPlotD = Number((minD + relY * (maxD - minD)).toFixed(1));
			let markerStoredDepth: number;
			if (draggingMarker.kind === 'top') {
				markerStoredDepth =
					effectiveDepthIndex === 'TVDSS'
						? Number(tvdssToMd(newPlotD).toFixed(1))
						: newPlotD;
			} else {
				markerStoredDepth =
					effectiveDepthIndex === 'TVDSS'
						? newPlotD
						: Number(mdToTvdss(newPlotD).toFixed(1));
			}
			draggingMarker = { ...draggingMarker, depth: markerStoredDepth, plotDepth: newPlotD };
			workbench.cursorDepth =
				effectiveDepthIndex === 'TVDSS' ? tvdssToMd(newPlotD) : newPlotD;
		};

		const onUp = () => {
			if (draggingMarker) {
				if (draggingMarker.kind === 'top') {
					wellData.updateTopDepth(draggingMarker.id, draggingMarker.depth, true);
				} else {
					wellData.updateContactDepth(draggingMarker.id, draggingMarker.depth, true);
				}
			}
			draggingMarker = null;
			window.removeEventListener('pointermove', onMove);
			window.removeEventListener('pointerup', onUp);
		};

		window.addEventListener('pointermove', onMove);
		window.addEventListener('pointerup', onUp);
	}

	function resetZoom() {
		const [maxD, minD] = getDefaultDepthRange();
		applyProgrammaticYRange([maxD, minD], true);
	}

	let readout = $derived(wellData.getReadoutAtDepth(activeInspectionDepth));
	let inspectionRockFlag = $derived.by<number | null>(() => {
		if (activeInspectionDepth !== null && activeRockTypeInfo.flags.length > 0) {
			const vis = wellData.visibleIndices;
			const deptArr = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
			let bestIdx = -1;
			let bestDist = Infinity;
			for (let k = 0; k < vis.length && k < activeRockTypeInfo.flags.length; k++) {
				const d = deptArr[vis[k]];
				if (typeof d === 'number' && Number.isFinite(d)) {
					const dist = Math.abs(d - activeInspectionDepth);
					if (dist < bestDist) {
						bestDist = dist;
						bestIdx = k;
					}
				}
			}
			if (bestIdx >= 0 && bestDist <= 0.5) {
				const f = activeRockTypeInfo.flags[bestIdx];
				if (f !== null && f !== undefined && Number.isFinite(f) && f >= 0) {
					return Math.round(f);
				}
			}
		}
		const fallback = readout.ROCK_FLAG ?? readout.ROCK_FLAG_ML ?? readout.DRT;
		if (fallback !== null && fallback !== undefined && Number.isFinite(Number(fallback)) && Number(fallback) >= 0) {
			return Math.round(Number(fallback));
		}
		return null;
	});
	let fptCursorInfo = $derived.by(() => {
		if (!fptTrackVisible || !fptOverlayResult || !showInspectionLine || activeInspectionDepth === null) {
			return null;
		}
		const cursorPlotD =
			effectiveDepthIndex === 'TVDSS'
				? mdToTvdss(activeInspectionDepth)
				: activeInspectionDepth;
		const curLogFluid: FptPhase | null =
			readout.GAS_FLAG !== null && readout.GAS_FLAG !== undefined && readout.GAS_FLAG > 0
				? 'GAS'
				: readout.OIL_FLAG !== null && readout.OIL_FLAG !== undefined && readout.OIL_FLAG > 0
					? 'OIL'
					: readout.SWT !== null && readout.SWT !== undefined && readout.SWT >= 0.7
						? 'WATER'
						: null;
		return lookupFptAtCursorDepth(
			cursorPlotD,
			fptOverlayResult,
			effectiveDepthIndex,
			workbench.wellId,
			mdToTvdss,
			tvdssToMd,
			curLogFluid
		);
	});

	let mudGasCursorInfo = $derived.by(() => {
		if (!mudGasTrackVisible || !showInspectionLine || activeInspectionDepth === null) {
			return null;
		}
		return lookupMudGasAtCursorDepth(
			activeInspectionDepth,
			mudGasAnalysis,
			activeMudGasPeaks,
			workbench.saturationParams.mudGasMinTotal ?? 0
		);
	});

	let bulkVolCursorInfo = $derived.by(() => {
		if (!bulkVolTrackVisible || !showInspectionLine || activeInspectionDepth === null) {
			return null;
		}
		const vis = wellData.visibleIndices;
		const deptArr = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		let bestVisIdx = -1;
		let bestDist = Infinity;
		for (let k = 0; k < vis.length && k < bulkVolumeAnalysis.n; k++) {
			const d = deptArr[vis[k]];
			if (typeof d === 'number' && Number.isFinite(d)) {
				const dist = Math.abs(d - activeInspectionDepth);
				if (dist < bestDist) {
					bestDist = dist;
					bestVisIdx = k;
				}
			}
		}
		if (bestVisIdx < 0 || bestDist > 1.5) return null;
		return lookupBulkVolumeAtIndex(bulkVolumeAnalysis, bestVisIdx);
	});

	let inspectionPct = $derived(
		showInspectionLine && activeInspectionDepth !== null
			? depthToPercent(
					effectiveDepthIndex === 'TVDSS'
						? mdToTvdss(activeInspectionDepth)
						: activeInspectionDepth
				)
			: null
	);

	let pointerMoveRaf = 0;
	function handlePlotPointerMove(e: PointerEvent) {
		if (!plotContainer) return;
		if (workbench.coreTiePick.active && !pickDragState && !tieDragState) {
			const rect = plotContainer.getBoundingClientRect();
			const plotLeft = rect.left + plotAreaLeft;
			const plotWidth = Math.max(1, rect.width - plotAreaLeft - plotAreaRight);
			if (e.clientX < plotLeft) {
				pickHoverState = null;
				return;
			}
			const plotTop = rect.top + 6;
			const plotHeight = Math.max(1, rect.height - 14);
			const [maxD, minD] = yRange;
			if (Number.isFinite(maxD) && Number.isFinite(minD) && maxD !== minD) {
				const viewMin = Math.min(minD, maxD);
				const viewMax = Math.max(minD, maxD);
				const relY = Math.min(1, Math.max(0, (e.clientY - plotTop) / plotHeight));
				const plotDepth = viewMin + relY * (viewMax - viewMin);
				const mdDepth = Number(
					(effectiveDepthIndex === 'TVDSS' ? tvdssToMd(plotDepth) : plotDepth).toFixed(3)
				);
				const allowGhostSnap = showCoreUnshiftedGhost && e.altKey;
				const snappedPlug =
					workbench.coreTiePick.step === 'core'
						? findNearestVisibleCorePlug(
								e.clientY,
								e.clientX,
								plotTop,
								plotHeight,
								plotLeft,
								plotWidth,
								viewMin,
								viewMax,
								14,
								allowGhostSnap
							)
						: null;
				const pct = snappedPlug
					? (depthToPercent(mdToPlotDepth(snappedPlug.displayedDepth)) ?? relY * 100)
					: relY * 100;
				pickHoverState = { plotDepth, mdDepth, pct, snappedPlug, altKey: allowGhostSnap };
				workbench.cursorDepth = mdDepth;
			}
			return;
		}
		if (
			!showInspectionLine ||
			isInspectionLocked ||
			draggingMarker ||
			selectingInterval ||
			tieDragState
		)
			return;
		const rect = plotContainer.getBoundingClientRect();
		const plotTop = rect.top + 6;
		const plotHeight = Math.max(1, rect.height - 14);
		const [maxD, minD] = yRange;
		if (!Number.isFinite(maxD) || !Number.isFinite(minD) || maxD === minD) return;

		const relY = Math.min(1, Math.max(0, (e.clientY - plotTop) / plotHeight));
		const nextDepth = Number((minD + relY * (maxD - minD)).toFixed(2));

		cancelAnimationFrame(pointerMoveRaf);
		pointerMoveRaf = requestAnimationFrame(() => {
			if (isInspectionLocked) return;
			workbench.cursorDepth =
				effectiveDepthIndex === 'TVDSS' ? tvdssToMd(nextDepth) : nextDepth;
		});
	}

	$effect(() => {
		if (!browser) return;
		const handleKeyDown = (e: KeyboardEvent) => {
			if (e.key === 'Escape' && workbench.coreTiePick.active) {
				e.preventDefault();
				workbench.cancelCoreTiePick();
				return;
			}
			const target = e.target as HTMLElement | null;
			if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;
			if (
				(e.ctrlKey || e.metaKey) &&
				e.key.toLowerCase() === 'z' &&
				(workbench.singleWellStep === 'scal' ||
					workbench.coreTiePick.active ||
					wellData.coreShiftDirty)
			) {
				if (e.shiftKey && wellData.canRedoCoreShift) {
					e.preventDefault();
					wellData.redoCoreDepthShift();
					return;
				}
				if (!e.shiftKey && wellData.canUndoCoreShift) {
					e.preventDefault();
					wellData.undoCoreDepthShift();
					return;
				}
			}
			if (e.altKey && !e.ctrlKey && !e.metaKey && e.key === 'ArrowLeft') {
				if (zoomHistory.back.length > 0) {
					e.preventDefault();
					zoomBack();
				}
				return;
			}
			if (e.altKey && !e.ctrlKey && !e.metaKey && e.key === 'ArrowRight') {
				if (zoomHistory.forward.length > 0) {
					e.preventDefault();
					zoomForward();
				}
				return;
			}
			if (e.key === 'i' || e.key === 'I' || e.key === 'c' || e.key === 'C') {
				showInspectionLine = !showInspectionLine;
				if (!showInspectionLine) unlockInspection();
			} else if (e.code === 'Space' || e.key === ' ') {
				if (showInspectionLine) {
					e.preventDefault();
					toggleInspectionLock();
				}
			}
		};
		window.addEventListener('keydown', handleKeyDown);
		return () => {
			window.removeEventListener('keydown', handleKeyDown);
		};
	});

	onDestroy(() => {
		cancelAnimationFrame(pointerMoveRaf);
		if (arrivalTimer) {
			clearTimeout(arrivalTimer);
			arrivalTimer = null;
		}
		if (PlotlyLib && plotContainer) {
			PlotlyLib.purge(plotContainer);
		}
	});
</script>

<div class="flex h-full w-full flex-col bg-[var(--bg-surface)] select-none">
	<!-- Sub-toolbar for Track Controls -->
	<div
		class="flex h-7 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 text-[11px]"
	>
		<div class="flex items-center gap-2 overflow-hidden">
			{#if workbench.scope === 'multi-well' && !workbench.expandedSectionWell}
				<button
					type="button"
					onclick={() => workbench.collapseExpandedSectionWell()}
					class="h-5 shrink-0 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-blue-50"
				>
					← Multi-Well Section
				</button>
			{/if}
			<span class="min-w-0 truncate font-semibold text-[var(--text-primary)]">
				{workbench.wellId ?? 'No Well Selected'}
			</span>
			<span class="mono-num shrink-0 text-[var(--text-muted)]">
				[{formatLogDepth(Math.min(yRange[0], yRange[1]))} – {formatLogDepth(
					Math.max(yRange[0], yRange[1])
				)}
				{effectiveDepthIndex}]
			</span>
		</div>

		<div class="flex shrink-0 items-center gap-1.5">
			<label
				class="flex items-center gap-1 text-[10px] text-[var(--text-secondary)]"
				title="Select primary vertical depth index: MD (Measured Depth) or TVDSS (True Vertical Depth Sub-Sea)"
			>
				<span class="hidden xl:inline">Index</span>
				<select
					bind:value={depthIndex}
					aria-label="Depth Index"
					class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] font-medium"
				>
					<option value="MD">MD</option>
					<option value="TVDSS" disabled={!hasTvdss}
						>TVDSS{!hasTvdss ? ' (no curve)' : ''}</option
					>
				</select>
			</label>

			<WellPlotLayersPanel
				available={layerAvailable}
				values={layerValues}
				pinned={pinnedLayers}
				scope={workbench.scope}
				singleWellStep={workbench.singleWellStep}
				multiWellStep={workbench.multiWellStep}
				{contextLayerIds}
				{fptOverlayScope}
				{otherWellsHaveFpt}
				mobilityOffScaleCount={mobilityData.outsideRange}
				ontoggle={togglePlotLayer}
				ontogglepin={handleTogglePin}
				onclearpins={handleClearPins}
				onapplypreset={applyLayerPreset}
				onresetall={resetAllLayers}
				onsetfptscope={handleSetFptScope}
			/>

			<span class="h-3.5 w-px bg-[var(--border-hairline)]" aria-hidden="true"></span>

			<button
				type="button"
				title="Toggle horizontal cursor inspection line across all tracks (Shortcut: 'I' or 'C')"
				onclick={() => {
					showInspectionLine = !showInspectionLine;
					if (!showInspectionLine) unlockInspection();
				}}
				class="flex h-5 items-center gap-1 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors {showInspectionLine
					? 'border-indigo-600 bg-indigo-50 text-indigo-700 dark:border-indigo-500 dark:bg-indigo-950/60 dark:text-indigo-300'
					: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800'}"
			>
				<svg
					class="h-3 w-3 shrink-0"
					viewBox="0 0 24 24"
					fill="none"
					stroke="currentColor"
					stroke-width="2"
				>
					<path d="M4 12h16" stroke-width="2.5" />
					<path d="M12 4v16" stroke-dasharray="2 2" stroke-width="1.5" />
				</svg>
				<span>{showInspectionLine ? 'Inspect ON' : 'Inspect'}</span>
			</button>
			{#if showInspectionLine}
				<button
					type="button"
					title="Lock / freeze inspection line at current depth (Shortcut: Space)"
					onclick={toggleInspectionLock}
					class="flex h-5 items-center gap-1 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors {isInspectionLocked
						? 'border-amber-500 bg-amber-50 text-amber-800 shadow-2xs dark:border-amber-600 dark:bg-amber-950/60 dark:text-amber-200'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800'}"
				>
					<span>{isInspectionLocked ? '🔒 Locked' : '🔓 Lock'}</span>
				</button>
			{/if}
			<button
				type="button"
				title="Drag vertically on tracks to select a depth interval and highlight points on the Crossplot (or hold Shift + Drag anytime)"
				onclick={() => (intervalSelectMode = !intervalSelectMode)}
				class="h-5 rounded-sm border px-1.5 text-[10px] font-semibold transition-colors {intervalSelectMode
					? 'border-blue-600 bg-blue-600 text-white'
					: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800'}"
			>
				{intervalSelectMode ? 'Selecting (Drag)' : 'Interval'}
			</button>
			<WellPlotExportPanel
				unit={depthDisplay.unit}
				indexLabel={effectiveDepthIndex}
				wellName={workbench.wellId ?? ''}
				currentRange={exportCurrentRange}
				fullRange={exportFullRange}
				fitPlotHeightPx={exportFitPlotHeight}
				exportWidthPx={recommendedExportWidth}
				disabled={!plotReady || wellData.isLoading}
				busy={exportBusy}
				error={exportError}
				onexport={runWellPlotExport}
			/>
			<div class="flex items-center gap-0.5">
				<button
					type="button"
					onclick={zoomBack}
					disabled={zoomHistory.back.length === 0}
					title="Previous depth view (Alt+←)"
					aria-label="Previous depth view"
					class="flex h-5 w-5 items-center justify-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-35 dark:hover:bg-slate-800"
				>
					<ArrowLeft class="h-3 w-3" />
				</button>
				{#if zoomHistory.forward.length > 0}
					<button
						type="button"
						onclick={zoomForward}
						title="Next depth view (Alt+→)"
						aria-label="Next depth view"
						class="flex h-5 w-5 items-center justify-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800"
					>
						<ArrowRight class="h-3 w-3" />
					</button>
				{/if}
				<button
					type="button"
					onclick={resetZoom}
					title="Reset Depth Zoom (full well)"
					aria-label="Reset Depth Zoom"
					class="flex h-5 w-5 items-center justify-center rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100 dark:hover:bg-slate-800"
				>
					<RotateCcw class="h-3 w-3" />
				</button>
			</div>
		</div>
	</div>

	<!-- Synchronized horizontal-scroll wrapper so 9–11 tracks keep legible headers on narrow panes -->
	<div class="relative flex min-h-0 flex-1 overflow-hidden">
		{#if trackScrollState.canScrollLeft}
			<div
				aria-hidden="true"
				class="pointer-events-none absolute top-0 bottom-2 left-0 z-20 w-5 bg-gradient-to-r from-slate-900/12 to-transparent"
			></div>
			<button
				type="button"
				onclick={() => scrollTracksBy(-260)}
				aria-label="Scroll log tracks left"
				title="More log tracks to the left — click to scroll"
				class="absolute top-2 left-2 z-30 flex items-center gap-1 rounded-full border border-[var(--border-strong)] bg-[var(--bg-chrome)]/90 px-2 py-0.5 text-[10px] font-semibold text-white shadow-md backdrop-blur-xs transition-transform hover:scale-105 hover:bg-[var(--scope-accent)]"
			>
				<span aria-hidden="true">←</span>
				<span>Tracks</span>
			</button>
		{/if}
		<div
			use:scrollAffordance={{ onChange: (s) => (trackScrollState = s) }}
			class="flex min-h-0 flex-1 flex-col overflow-x-auto overflow-y-hidden"
		>
		<div style="min-width: {minCanvasWidthPx}px;" class="flex min-h-0 flex-1 flex-col">
	<!-- Vertically Stacked Petrophysical Track Scale Headers (aligned with Plotly track domains) -->
	<div
		bind:this={headerEl}
		style="padding-left: {plotAreaLeft}px; padding-right: {plotAreaRight}px;"
		class="relative flex shrink-0 items-stretch border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[9px] leading-tight"
	>
		<!-- Depth & Zones Track Scale Header (placed in the left gutter area: 0 to plotAreaLeft) -->
		<div
			style="width: {plotAreaLeft}px;"
			class="absolute top-0 bottom-0 left-0 flex border-r border-slate-300 bg-slate-50 font-sans select-none"
		>
			<div style="width: {depthTrackWidth}px;" class="flex h-full shrink-0">
				{#if showDualDepth}
					<!-- Column 1: Primary Depth Header -->
					<div
						class="flex w-1/2 flex-col items-center justify-center border-r border-slate-200 px-0.5 py-1 text-center"
					>
						<span class="text-[8.5px] leading-tight font-bold text-slate-800">
							{effectiveDepthIndex === 'TVDSS' ? 'TVDSS' : 'Reference'}
						</span>
						<span class="text-[7.5px] font-medium text-slate-500">
							({depthDisplay.unit.toUpperCase()})
						</span>
					</div>
					<!-- Column 2: Secondary Depth Header -->
					<div
						class="flex w-1/2 flex-col items-center justify-center bg-sky-50/50 px-0.5 py-1 text-center"
					>
						<span class="text-[8.5px] leading-tight font-bold text-sky-900">
							{effectiveDepthIndex === 'TVDSS' ? 'Reference' : 'TVDSS'}
						</span>
						<span class="text-[7.5px] font-medium text-sky-600">
							({depthDisplay.unit.toUpperCase()})
						</span>
					</div>
				{:else}
					<div class="flex w-full flex-col items-center justify-center px-1 py-1 text-center">
						<span class="text-[8.5px] leading-tight font-bold text-slate-800">
							{effectiveDepthIndex === 'TVDSS' ? 'TVDSS' : 'DEPTH'}
						</span>
						<span class="text-[7.5px] font-medium text-slate-500">
							({depthDisplay.unit.toUpperCase()})
						</span>
					</div>
				{/if}
			</div>
			{#if showZoneColumn}
				<div
					style="width: {zoneTrackWidth}px;"
					class="flex h-full shrink-0 flex-col items-center justify-center border-l border-slate-300 bg-slate-50/90 px-1 py-1 text-center"
				>
					<span class="text-[8.5px] leading-tight font-bold tracking-wide text-blue-900">
						ZONES
					</span>
					<span class="text-[7.5px] font-medium text-slate-500">Tops</span>
				</div>
			{/if}
			{#if showPerfColumn}
				<div
					style="width: {perfTrackWidth}px;"
					class="flex h-full shrink-0 flex-col items-center justify-center border-l border-slate-300 bg-orange-50/50 px-0.5 py-1 text-center"
				>
					<span class="text-[8px] leading-tight font-bold tracking-wide text-orange-800">
						PERF
					</span>
					<span class="text-[7px] font-medium text-orange-700/80">DST</span>
				</div>
			{/if}
		</div>

		<div style="height: {trackHeaderHeight}px;" class="relative flex w-full">
			<!-- Track 1: GR (0 - 200 gAPI) & right-half CALI / BS (6 - 16 in) -->
			<div
				style="left: {trackLayout.gr.left}%; width: {trackLayout.gr.width}%;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 px-1 py-0.5"
			>
				{#if hasCali || hasBs || hasBadhole}
					<div class="-mx-1 flex items-center">
						<!-- Left half: compact CALI-BS shade legend & BH flag -->
						<div class="flex w-1/2 items-center gap-1 overflow-hidden px-1 text-[7px] leading-none">
							{#if hasCali && hasBs}
								<span
									class="inline-flex items-center gap-0.5 font-semibold text-red-700"
									title="Washout: CALI > BS (rose fill)"
								>
									<span
										class="rounded-2xs inline-block h-1.5 w-1.5 border border-red-400 bg-red-500/35"
									></span>WO
								</span>
								<span
									class="inline-flex items-center gap-0.5 font-semibold text-teal-700"
									title="Mudcake / tight hole: CALI < BS (teal fill)"
								>
									<span
										class="rounded-2xs inline-block h-1.5 w-1.5 border border-teal-500 bg-teal-500/35"
									></span>MC
								</span>
							{/if}
							{#if hasBadhole}
								<span
									data-cb-swatch="badhole"
									class="rounded-2xs bg-red-100 px-0.5 text-[7px] font-bold text-red-700"
									title="Badhole flag (red strip on right edge)">BH</span
								>
							{/if}
						</div>
						<!-- Right half: CALI / BS (6 - 16 in) aligned with x = 100..200 -->
						{#if hasCali || hasBs}
							<div class="flex w-1/2 flex-col border-l border-slate-300/80 px-0.5">
								<div
									class="mono-num flex items-center justify-between text-[7.5px] font-medium whitespace-nowrap"
									style="color: {PETRO_COLORS.cali}"
								>
									<span>6</span>
									<span class="font-sans text-[7.5px] font-semibold">
										{hasCali && hasBs ? 'CALI/BS' : hasCali ? 'CALI' : 'BS'}
									</span>
									<span>16</span>
								</div>
								<div class="mt-0.5 h-0 w-full border-t border-slate-600"></div>
							</div>
						{/if}
					</div>
				{/if}
				{#if hasSpectralGr && showSpectralGr}
					<div
						class="flex items-center justify-between px-0.5 text-[7px] leading-none font-semibold"
					>
						{#if hasPota}
							<span style="color: {PETRO_COLORS.pota}">K: 0-10%</span>
						{/if}
						{#if hasThor}
							<span style="color: {PETRO_COLORS.thor}">Th: 0-50</span>
						{/if}
						{#if hasUran}
							<span style="color: {PETRO_COLORS.uran}">U: 0-20</span>
						{/if}
					</div>
				{/if}
				{#if hasSp && showSp}
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[7.5px] leading-none font-semibold whitespace-nowrap"
							style="color: {PETRO_COLORS.sp}"
						>
							<span>{spTrackRange.min}</span>
							<span class="font-sans text-[7.5px] font-semibold">
								{spCurveKey === 'SP_NORM' ? 'SP_NORM' : 'SP'} (mV)
							</span>
							<span>{spTrackRange.max}</span>
						</div>
						<div
							class="mt-0.5 h-0 w-full border-t border-dashed"
							style="border-color: {PETRO_COLORS.sp}"
						></div>
					</div>
				{/if}
				{#if hasGr || (!hasCali && !hasBs && !hasSp && !hasSpectralGr)}
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between font-semibold whitespace-nowrap"
							style="color: {PETRO_COLORS.gr}"
						>
							<span>0</span>
							<span class="font-sans text-[9.5px] font-bold">
								{#if hasSpectralGr && showSpectralGr}
									GR / SGR (gAPI) ►
								{:else}
									GR (gAPI) ►
								{/if}
							</span>
							<span>200</span>
						</div>
						<div
							class="h-0.5 w-full rounded-full"
							style="background: {PETRO_COLORS.gr}"
						></div>
					</div>
				{/if}
			</div>

			<!-- Track 2: RT, RM, RS, RXO (0.2 - 2000 ohm.m, 4-decade log scale) -->
			<div
				style="left: {trackLayout.res.left}%; width: {trackLayout.res.width}%;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 px-1 py-0.5"
			>
				{#if hasRt || (!hasRm && !hasRs && !hasRxo && !(showEnvCorrections && hasRxoEst))}
					<!-- Deep Resistivity: RT (solid red) -->
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
							style="color: {PETRO_COLORS.rt}"
						>
							<span>0.2</span>
							<span class="font-sans text-[8px] font-bold">RT (Ω·m) ►</span>
							<span>2000</span>
						</div>
						<div
							class="mt-[1px] h-[1.5px] w-full"
							style="background: {PETRO_COLORS.rt}"
						></div>
					</div>
				{/if}

				{#if tsOverlayActive && (hasRtMod || hasRsandTs)}
					{@const dimmedResList = [hasRm && 'RM', hasRs && 'RS', hasRxo && 'RXO'].filter(Boolean)}
					{#if hasRtMod}
						<!-- Hagiwara Modeled Resistivity: RT_MOD (dashed purple) -->
						<div class="flex flex-col">
							<div
								class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
								style="color: {PETRO_COLORS.rtMod}"
							>
								<span>0.2</span>
								<span class="font-sans text-[8px] font-bold">RT_MOD (TS) ►</span>
								<span>2000</span>
							</div>
							<div
								class="mt-[1px] h-0 w-full border-t-[1.5px] border-dashed"
								style="border-color: {PETRO_COLORS.rtMod}"
							></div>
						</div>
					{/if}
					{#if hasRsandTs}
						<!-- Inverted Sand-Lamina Resistivity: RSAND_TS (dotted teal) -->
						<div class="flex flex-col">
							<div
								class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap text-teal-700"
							>
								<span>0.2</span>
								<span class="font-sans text-[8px] font-bold">RSAND_TS ►</span>
								<span>2000</span>
							</div>
							<div
								class="mt-[1px] h-0 w-full border-t-[1.5px] border-dotted border-teal-700"
							></div>
						</div>
					{/if}

					<!-- Dimmed secondary resistivities & Log Decade Ticks -->
					<div class="flex flex-col">
						{#if dimmedResList.length > 0}
							<div
								class="mono-num flex items-center justify-center text-[7.5px] leading-none font-medium whitespace-nowrap text-slate-500 opacity-55"
							>
								<span class="font-sans">{dimmedResList.join(' / ')} (dimmed)</span>
							</div>
						{/if}
						<div
							class="mono-num relative h-2.5 w-full text-[7px] font-medium text-slate-500"
						>
							{#each [[1, '1'], [10, '10'], [100, '100'], [1000, '1k']] as [val, lbl]}
								{@const pct =
									((Math.log10(Number(val)) - Math.log10(0.2)) /
										(Math.log10(2000) - Math.log10(0.2))) *
									100}
								<span
									style="left: {pct}%;"
									class="absolute bottom-0 -translate-x-1/2 leading-none"
								>
									{lbl}
								</span>
							{/each}
						</div>
					</div>
				{:else}
					{#if hasRm}
						<!-- Medium Resistivity: RM (dashed blue) -->
						<div class="flex flex-col">
							<div
								class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
								style="color: {PETRO_COLORS.rm}"
							>
								<span>0.2</span>
								<span class="font-sans text-[8px] font-bold">RM (Ω·m) ►</span>
								<span>2000</span>
							</div>
							<div
								class="mt-[1px] h-0 w-full border-t-[1.5px] border-dashed"
								style="border-color: {PETRO_COLORS.rm}"
							></div>
						</div>
					{/if}

					{#if hasRs}
						<!-- Shallow Resistivity: RS (dotted teal) -->
						<div class="flex flex-col">
							<div
								class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
								style="color: {PETRO_COLORS.rs}"
							>
								<span>0.2</span>
								<span class="font-sans text-[8px] font-bold">RS (Ω·m) ►</span>
								<span>2000</span>
							</div>
							<div
								class="mt-[1px] h-0 w-full border-t-[1.5px] border-dotted"
								style="border-color: {PETRO_COLORS.rs}"
							></div>
						</div>
					{/if}

					{#if hasRxo || (showEnvCorrections && hasRxoEst)}
						<!-- Flushed-Zone Resistivity: RXO / RXO_EST (dash-dot amber) -->
						<div class="flex flex-col">
							<div
								class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
								style="color: {hasRxo ? PETRO_COLORS.rxo : PETRO_COLORS.rxoEst}"
							>
								<span>0.2</span>
								<span class="font-sans text-[8px] font-bold"
									>{hasRxo
										? showEnvCorrections && hasRxoEst
											? 'RXO / EST ►'
											: 'RXO (Ω·m) ►'
										: 'RXO_EST ►'}</span
								>
								<span>2000</span>
							</div>
							<div
								class="mt-[1px] h-0 w-full border-t-[1.5px] border-dashed"
								style="border-color: {hasRxo ? PETRO_COLORS.rxo : PETRO_COLORS.rxoEst}"
							></div>
						</div>
					{/if}

					<!-- Log Decade Ticks -->
					<div
						class="mono-num relative h-2.5 w-full text-[7px] font-medium text-slate-500"
					>
						{#each [[1, '1'], [10, '10'], [100, '100'], [1000, '1k']] as [val, lbl]}
							{@const pct =
								((Math.log10(Number(val)) - Math.log10(0.2)) /
									(Math.log10(2000) - Math.log10(0.2))) *
								100}
							<span
								style="left: {pct}%;"
								class="absolute bottom-0 -translate-x-1/2 leading-none"
							>
								{lbl}
							</span>
						{/each}
					</div>

					{#if showToc && hasDeltaLogR}
						<div class="flex flex-col">
							<div
								class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap text-sky-700"
							>
								<span>0.2</span>
								<span class="font-sans text-[8px] font-bold">R_poro (Passey) ►</span
								>
								<span>2000</span>
							</div>
							<div
								class="mt-[1px] h-0 w-full border-t-[1.5px] border-dashed border-sky-600"
							></div>
						</div>
					{/if}
				{/if}
			</div>

			<!-- Track 3: Vertically Stacked RHOB, RHOB_DEN_CORR, NPHI, DTC, PEF, DRHO (present curves only) -->
			<div
				style="left: {trackLayout.porLogs.left}%; width: {trackLayout.porLogs.width}%;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 px-1 py-0.5"
			>
				{#if hasRhob || hasRhobDenCorr || (!hasNphi && !(hasDtc && showDtc) && !hasPef && !hasDrho)}
					<!-- Row 1: RHOB (clickable scale toggle: Standard 1.95–2.95 ↔ Unconsolidated Sandstone 1.85–2.85 g/cc) -->
					<button
						type="button"
						onclick={toggleRhobScale}
						title="RHOB scale: {activeRhobScale.label}. Click to toggle between Standard (1.95–2.95) and Unconsolidated Sandstone (1.85–2.85 g/cc)."
						class="group -mx-0.5 flex w-[calc(100%+4px)] cursor-pointer flex-col rounded-2xs px-0.5 text-left transition-colors hover:bg-red-50/80"
					>
						<div
							class="mono-num flex w-full items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
							style="color: {PETRO_COLORS.rhob}"
						>
							<span>{activeRhobScale.min.toFixed(2)}</span>
							<span class="inline-flex items-center gap-0.5 font-sans text-[8px] font-bold">
								<span>RHOB (g/cc) ►</span>
								<span
									data-export-hide
									class="text-[7px] font-normal opacity-55 transition-opacity group-hover:opacity-100"
									>⇄</span
								>
							</span>
							<span>{activeRhobScale.max.toFixed(2)}</span>
						</div>
						<div
							class="mt-[1px] h-[1.5px] w-full"
							style="background: {PETRO_COLORS.rhob}"
						></div>
					</button>
				{/if}

				{#if hasRhobDenCorr}
					<!-- Row 1b: Badhole-reconstructed RHOB_DEN_CORR (dashed amber) & optional RHOB_SYN QC curve (paired with NPHI_NEU_CORR) -->
					<button
						type="button"
						onclick={() => toggleCurveVisibility('DEN_NEU_CORR')}
						aria-pressed={showBadholeRecon}
						class="flex w-full cursor-pointer flex-col rounded-2xs transition-opacity hover:bg-amber-100/60 focus-visible:ring-1 focus-visible:ring-amber-500 focus-visible:outline-none"
						title={showBadholeRecon
							? hasRhobSyn
								? 'Hide badhole-reconstructed RHOB_DEN_CORR / SYN & NPHI_NEU_CORR / SYN (paired)'
								: 'Hide badhole-reconstructed RHOB_DEN_CORR & NPHI_NEU_CORR (paired)'
							: hasRhobSyn
								? 'Show badhole-reconstructed RHOB_DEN_CORR / SYN & NPHI_NEU_CORR / SYN (paired)'
								: 'Show badhole-reconstructed RHOB_DEN_CORR & NPHI_NEU_CORR (paired)'}
					>
						<div
							class="mono-num flex w-full items-center justify-center text-[7.5px] leading-none font-semibold whitespace-nowrap text-[#D97706] {showBadholeRecon
								? ''
								: 'opacity-45'}"
						>
							<span class="truncate font-sans font-bold {showBadholeRecon ? '' : 'line-through'}">
								{hasRhobSyn ? 'RHOB_DEN_CORR / SYN ►' : 'RHOB_DEN_CORR ►'}
							</span>
						</div>
						<div
							class="mt-[1px] h-0 w-full border-t-[1.5px] border-dashed border-[#D97706] transition-opacity {showBadholeRecon
								? ''
								: 'opacity-25'}"
						></div>
					</button>
				{/if}

				{#if hasNphi}
					<!-- Row 2: NPHI (0.45 <- -0.15 v/v, increases right to left, dashed blue) -->
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
							style="color: {PETRO_COLORS.nphi}"
						>
							<span>0.45</span>
							<span class="font-sans text-[8px] font-bold">◄ NPHI (v/v)</span>
							<span>-0.15</span>
						</div>
						<div
							class="mt-[1px] h-0 w-full border-t-[1.5px] border-dashed"
							style="border-color: {PETRO_COLORS.nphi}"
						></div>
					</div>
				{/if}

				{#if hasNphiNeuCorr}
					<!-- Row 2a: Badhole-reconstructed NPHI_NEU_CORR (dashed sky-blue) & optional NPHI_SYN QC curve (paired with RHOB_DEN_CORR) -->
					<button
						type="button"
						onclick={() => toggleCurveVisibility('DEN_NEU_CORR')}
						aria-pressed={showBadholeRecon}
						class="flex w-full cursor-pointer flex-col rounded-2xs transition-opacity hover:bg-sky-100/60 focus-visible:ring-1 focus-visible:ring-sky-500 focus-visible:outline-none"
						title={showBadholeRecon
							? hasNphiSyn
								? 'Hide badhole-reconstructed NPHI_NEU_CORR / SYN & RHOB_DEN_CORR / SYN (paired)'
								: 'Hide badhole-reconstructed NPHI_NEU_CORR & RHOB_DEN_CORR (paired)'
							: hasNphiSyn
								? 'Show badhole-reconstructed NPHI_NEU_CORR / SYN & RHOB_DEN_CORR / SYN (paired)'
								: 'Show badhole-reconstructed NPHI_NEU_CORR & RHOB_DEN_CORR (paired)'}
					>
						<div
							class="mono-num flex w-full items-center justify-center text-[7.5px] leading-none font-semibold whitespace-nowrap text-[#0284C7] {showBadholeRecon
								? ''
								: 'opacity-45'}"
						>
							<span class="truncate font-sans font-bold {showBadholeRecon ? '' : 'line-through'}">
								{hasNphiSyn ? '◄ NPHI_NEU_CORR / SYN' : '◄ NPHI_NEU_CORR'}
							</span>
						</div>
						<div
							class="mt-[1px] h-0 w-full border-t-[1.5px] border-dashed border-[#0284C7] transition-opacity {showBadholeRecon
								? ''
								: 'opacity-25'}"
						></div>
					</button>
				{/if}

				{#if hasDtc && showDtc}
					<!-- Row 2b: DTC (140 <- 40 us/ft, increases right to left, dash-dot emerald) -->
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
							style="color: {PETRO_COLORS.dt}"
						>
							<span>140</span>
							<span class="font-sans text-[8px] font-bold">◄ DTC (µs/ft)</span>
							<span>40</span>
						</div>
						<div
							class="mt-[1px] h-0 w-full border-t-[1.5px] border-dashed"
							style="border-color: {PETRO_COLORS.dt}"
						></div>
					</div>
				{/if}

				{#if hasPef}
					<!-- Row 3: PEF (0 -> 10 b/e, increases left to right, light dotted purple) -->
					<div class="flex flex-col opacity-75">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-medium whitespace-nowrap"
							style="color: {PETRO_COLORS.pef}"
						>
							<span>0</span>
							<span class="font-sans text-[8px] font-semibold">PEF (b/e) ►</span>
							<span>10</span>
						</div>
						<div
							class="mt-[1px] h-0 w-full border-t border-dotted"
							style="border-color: {PETRO_COLORS.pef}"
						></div>
					</div>
				{/if}

				{#if hasDrho}
					<!-- Row 4: DRHO (-0.25 -> 0.25 g/cc, increases left to right, light dotted amber with zero-fill) -->
					<div class="flex flex-col opacity-80">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-medium whitespace-nowrap"
							style="color: {PETRO_COLORS.drho}"
						>
							<span>-0.25</span>
							<span class="font-sans text-[8px] font-semibold">DRHO (g/cc) ►</span>
							<span>0.25</span>
						</div>
						<div
							class="mt-[1px] h-0 w-full border-t border-dotted"
							style="border-color: {PETRO_COLORS.drho}"
						></div>
					</div>
				{/if}
			</div>

			<!-- Track 4: LITH (0 -> 1 v/v matrix) + kerogen TOC overlay -->
			<div
				style="left: {trackLayout.litho.left}%; width: {trackLayout.litho.width}%;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 px-1 py-0.5"
			>
				{#if tsOverlayActive}
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap text-slate-700"
						>
							<span>0</span>
							<span class="font-sans text-[8px] font-bold">LITH (LAM/DIS/STR) ►</span>
							<span>1.0</span>
						</div>
						<div class="mt-[1px] flex h-[2px] w-full overflow-hidden rounded-full">
							<div
								class="h-full w-1/4"
								style="background: {PETRO_COLORS.vshStrFill}"
							></div>
							<div
								class="h-full w-1/4"
								style="background: {PETRO_COLORS.vshLamFill}"
							></div>
							<div
								class="h-full w-1/4"
								style="background: {PETRO_COLORS.vshDisFill}"
							></div>
							<div
								class="h-full w-1/4"
								style="background: {PETRO_COLORS.sandFill}"
							></div>
						</div>
					</div>
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
							style="color: {PETRO_COLORS.phit}"
						>
							<span>0</span>
							<span class="font-sans text-[8px] font-bold">PHIT / CORE ►</span>
							<span>0.5</span>
						</div>
						<div
							class="mt-[1px] h-[1.5px] w-full"
							style="background: {PETRO_COLORS.phie}"
						></div>
					</div>
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap"
							style="color: {PETRO_COLORS.phitSand}"
						>
							<span>0</span>
							<span class="font-sans text-[8px] font-bold">PHIT_SAND (TS) ►</span>
							<span>0.5</span>
						</div>
						<div
							class="mt-[1px] h-0 w-full border-t-[2.2px] border-dashed"
							style="border-color: {PETRO_COLORS.phitSand}"
						></div>
					</div>
				{:else}
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap text-slate-700"
						>
							<span>0</span>
							<span class="inline-flex items-center gap-1 font-sans text-[8px] font-bold">
								<span>LITHOLOGY ►</span>
								{#if lithoClosureQc.hasIssue && lithoClosureQc.badgeLabel}
									<span
										class="rounded-2xs border border-amber-400/90 bg-amber-50 px-1 py-0 text-[7px] leading-tight font-semibold text-amber-800"
										title={lithoClosureQc.tooltip ?? undefined}
									>
										⚠ {lithoClosureQc.badgeLabel}
									</span>
								{/if}
							</span>
							<span>1.0</span>
						</div>
						{#if activeLithoSpecs.length > 0}
							<div class="mt-0.5 flex flex-wrap items-center justify-center gap-1">
								{#each activeLithoSpecs as item (item.spec.mnemonic)}
									<span
										class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[7px] leading-tight font-semibold text-slate-700 shadow-2xs"
										title="{item.spec.mnemonic} ({item.spec.shortLabel})"
									>
										<span
											class="rounded-2xs inline-block h-1.5 w-1.5 border"
											style="background-color: {item.spec
												.fillHex}; border-color: {item.spec.strokeHex};"
										></span>
										<span>{item.spec.mnemonic}</span>
									</span>
								{/each}
							</div>
						{:else}
							<div class="mt-0.5 h-[1.5px] w-full bg-slate-400"></div>
						{/if}
					</div>
					{#if showToc && hasToc}
						<div class="flex flex-col">
							<div
								class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap text-emerald-700"
							>
								<span>0</span>
								<span class="font-sans text-[8px] font-bold">TOC (wt%) ►</span>
								<span>10.0</span>
							</div>
							<div class="mt-0.5 h-[1.5px] w-full bg-emerald-600"></div>
						</div>
					{/if}
				{/if}
				{#if showFluidInPore && hasFluidCurves}
					<div
						class="mt-0.5 flex flex-wrap items-center justify-center gap-1"
						title="Bulk rock view: matrix (1 − PHIT) + pore fluids (VOIL / VGAS / VWATER) = 1 v/v."
					>
						{#each [{ key: 'VOIL', swatch: 'oil', label: 'OIL', color: PETRO_COLORS.oil, show: hasVoil }, { key: 'VGAS', swatch: 'gas', label: 'GAS', color: PETRO_COLORS.gas, show: hasVgas }, { key: 'SW', swatch: 'water', label: 'WATER', color: PETRO_COLORS.water, show: hasFluidCurves }] as fluid (fluid.key)}
							{#if fluid.show}
								<span
									class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[7px] leading-tight font-semibold text-slate-700 shadow-2xs"
								>
									<span
										data-cb-swatch={fluid.swatch}
										class="rounded-2xs inline-block h-1.5 w-1.5 border border-slate-300"
										style="background-color: {fluid.color};"
									></span>
									<span>{fluid.label}</span>
								</span>
							{/if}
						{/each}
					</div>
				{:else if showFluidInPore && hasPhitCurve}
					<div
						class="mt-0.5 flex items-center justify-center"
						title="Bulk rock view: solid matrix (1 − PHIT) + unfilled pore space = 1 v/v."
					>
						<span
							class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[7px] leading-tight font-semibold text-slate-600 shadow-2xs"
						>
							<span
								class="rounded-2xs inline-block h-1.5 w-1.5 border border-slate-300 bg-white"
							></span>
							<span>PORE</span>
						</span>
					</div>
				{:else if !showFluidInPore && hasPhitCurve}
					<div
						class="mt-0.5 flex items-center justify-center"
						title="Matrix-only view: mineral volumes normalized across 0–1 v/v (pore space excluded)."
					>
						<span
							class="rounded-2xs inline-flex items-center border border-slate-200/80 bg-slate-50 px-1 py-0 text-[7px] leading-tight font-medium text-slate-500"
						>
							Matrix only (0–1)
						</span>
					</div>
				{/if}
			</div>
			<!-- Track 5: PHIT / PHIE / CORE (0 -> 0.5 v/v true scale, present curves only) -->
			<div
				style="left: {trackLayout.porosity.left}%; width: {trackLayout.porosity.width}%;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 px-1 py-0.5"
			>
				<div
					class="mono-num flex items-center justify-between font-semibold whitespace-nowrap"
					style="color: {PETRO_COLORS.phie}"
				>
					<span class="text-[7px]">0</span>
					<span class="font-sans text-[7.5px] font-bold">
						{poroHeaderLabels.length > 0 ? poroHeaderLabels.join('/') : 'POROSITY'} ►
					</span>
					<span class="text-[7px]">0.5</span>
				</div>
				<div class="flex flex-col">
					<div
						class="mono-num relative h-3 w-full text-[7.5px] font-medium text-slate-500"
					>
						{#each [[0.1, '.1'], [0.2, '.2'], [0.3, '.3'], [0.4, '.4']] as [val, lbl]}
							{@const pct =
								((Number(val) - POROSITY_TRACK_RANGE[0]) /
									(POROSITY_TRACK_RANGE[1] - POROSITY_TRACK_RANGE[0])) *
								100}
							<span
								style="left: {pct}%;"
								class="absolute bottom-0.5 -translate-x-1/2 leading-none"
							>
								{lbl}
							</span>
							<span
								style="left: {pct}%; background: {PETRO_COLORS.phit};"
								class="absolute bottom-0 h-1 w-[1px] -translate-x-1/2 opacity-70"
							></span>
						{/each}
					</div>
					<div class="flex w-full items-center gap-0.5">
						{#if hasPhitCurve || poroHeaderLabels.length === 0}
							<div
								class="h-[1.5px] flex-1"
								style="background: {PETRO_COLORS.phit}"
								title="PHIT (total porosity, solid blue)"
							></div>
						{/if}
						{#if hasPhie}
							<div
								class="h-0 flex-1 border-t-[1.5px] border-dashed"
								style="border-color: {PETRO_COLORS.phie}"
								title="PHIE (effective porosity, dashed blue)"
							></div>
						{/if}
						{#if hasCorePor}
							<div
								class="h-[1.5px] flex-1 border-t-[1.5px] border-dashed"
								style="border-color: {PETRO_COLORS.core}"
								title="CPORE (core plugs)"
							></div>
						{/if}
					</div>
				</div>
			</div>

			<!-- Track 6: PERM & PERM_TRANS (0.01 - 10000 mD, 6-decade log scale) -->
			<div
				style="left: {trackLayout.perm.left}%; width: {trackLayout.perm.width}%;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 px-1 py-0.5"
			>
				<div
					class="mono-num flex items-center justify-between font-semibold whitespace-nowrap"
					style="color: {PETRO_COLORS.perm}"
				>
					<span>0.01</span>
					<span class="font-sans text-[8.5px] font-bold">
						PERM{#if hasCorePerm} / CORE{/if}{#if hasPermTrans}<span style="color: #7C3AED">
								/ P_TR</span
							>{/if} (mD) ►
					</span>
					<span>10k</span>
				</div>
				{#if showMobility && (mobilityData.points.length > 0 || mobilityData.outsideRange > 0)}
					<div
						class="flex items-center justify-between text-[8px] font-semibold whitespace-nowrap text-pink-700"
						title="Separate mobility scale; equal positions do not imply equal permeability. {mobilityData.outsideRange} valid mobility point(s) outside 0.01–10,000 mD/cP in the active depth filter."
					>
						<span>0.01</span>
						<span>▲ MOBILITY (mD/cP)</span>
						<span>10k</span>
					</div>
				{/if}
				<div class="flex flex-col">
					<div
						class="mono-num relative h-3 w-full text-[7.5px] font-medium text-slate-500"
					>
						{#each [[0.1, '.1'], [1, '1'], [10, '10'], [100, '100'], [1000, '1k']] as [val, lbl]}
							{@const pct =
								((Math.log10(Number(val)) - Math.log10(0.01)) /
									(Math.log10(10000) - Math.log10(0.01))) *
								100}
							<span
								style="left: {pct}%;"
								class="absolute bottom-0.5 -translate-x-1/2 leading-none"
							>
								{lbl}
							</span>
							<span
								style="left: {pct}%; background: {PETRO_COLORS.perm};"
								class="absolute bottom-0 h-1 w-[1px] -translate-x-1/2 opacity-70"
							></span>
						{/each}
					</div>
					<div class="flex w-full items-center gap-0.5">
						<div class="h-[1.5px] flex-1" style="background: {PETRO_COLORS.perm}"></div>
						{#if hasPermTrans}
							<div
								class="h-[1.5px] flex-1 border-t border-dashed border-[#7C3AED]"
							></div>
						{/if}
					</div>
				</div>
			</div>

			<!-- Track 6B: FPT Formation / Excess Pressure, Gradients & Contacts (next to PERM/Mobility) -->
			{#if fptTrackVisible && trackLayout.fpt}
				{@const fptPu = fptOverlayResult?.units?.pressure ?? fpt.pressureUnit}
				{@const xLo = fptXRangeDisplay[0]}
				{@const xHi = fptXRangeDisplay[1]}
				{@const xMid = 0.5 * (xLo + xHi)}
				<div
					style="left: {trackLayout.fpt.left}%; width: {trackLayout.fpt.width}%;"
					class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 bg-sky-50/25 px-1 py-0.5"
				>
					<div class="flex items-center justify-between gap-0.5 whitespace-nowrap">
						<span class="font-sans text-[8px] font-bold text-sky-900">
							FPT {fptTrackMode === 'excess' ? 'EXC' : 'P'} ({fptPu})
						</span>
						<div class="flex items-center gap-0.5 text-[7px]">
							<button
								type="button"
								onclick={() =>
									(fptTrackMode =
										fptTrackMode === 'excess' ? 'pressure' : 'excess')}
								class="rounded-2xs border border-sky-300 bg-white px-1 py-0 font-semibold text-sky-800 hover:bg-sky-100"
								title="Switch between Excess Pressure (best gradient separation) and Formation Pressure"
							>
								{fptTrackMode === 'excess' ? 'Exc' : 'P'}
							</button>
							<button
								type="button"
								onclick={() =>
									(fptOverlayScope =
										fptOverlayScope === 'well' ? 'field' : 'well')}
								class="rounded-2xs border px-1 py-0 font-semibold {fptOverlayScope ===
								'field'
									? 'border-indigo-400 bg-indigo-50 text-indigo-800'
									: 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100'}"
								title={fptOverlayScope === 'well'
									? 'Showing this well FPT analysis — click to overlay Field-wide gradients & offset wells'
									: 'Showing Field-wide FPT analysis + offset wells — click to show this well only'}
							>
								{fptOverlayScope === 'well' ? 'Well' : 'Field'}
							</button>
						</div>
					</div>
					<div
						class="flex items-center justify-between text-[7.5px] leading-none whitespace-nowrap text-slate-600"
					>
						<span class="flex items-center gap-1 font-semibold">
							<span style="color: {FPT_FLUID_COLORS.GAS}">●G</span>
							<span style="color: {FPT_FLUID_COLORS.OIL}">●O</span>
							<span style="color: {FPT_FLUID_COLORS.WATER}">●W</span>
						</span>
						{#if fptOverlayLoading}
							<span class="text-[7px] text-sky-600">loading…</span>
						{:else if effectiveDepthIndex === 'MD'}
							<span
								class="text-[7px] text-slate-500"
								title="Gradients mapped along well trajectory via TVDSS(MD)">MD~</span
							>
						{:else}
							<span class="text-[7px] text-slate-500">TVDSS</span>
						{/if}
					</div>
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between text-[7.5px] leading-none font-medium text-slate-600"
						>
							<span>{fmtNum(xLo, 0)}</span>
							<span class="opacity-75">{fmtNum(xMid, 0)}</span>
							<span>{fmtNum(xHi, 0)}</span>
						</div>
						<div class="mt-0.5 flex h-[1.5px] w-full gap-0.5">
							<div
								class="flex-1"
								style="background: {FPT_FLUID_COLORS.GAS}"
							></div>
							<div
								class="flex-1"
								style="background: {FPT_FLUID_COLORS.OIL}"
							></div>
							<div
								class="flex-1"
								style="background: {FPT_FLUID_COLORS.WATER}"
							></div>
						</div>
					</div>
				</div>
			{/if}

			<!-- Track 7: ROCK_FLAG / DRT (Compact Rock Type Track between PERM and SW) -->
			{#if rockFlagTrackVisible && trackLayout.drt}
			<div
				style="left: {trackLayout.drt.left}%; width: {trackLayout.drt.width}%;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 bg-slate-50/40 px-0.5 py-0.5"
				title="Discrete Rock Type (ROCK_FLAG) — {activeRockTypeInfo.indicatorLabel} ({activeRockTypeInfo.isPreview
					? 'Live Preview from PHIT & PERM'
					: 'Computed'})"
			>
				<div class="flex flex-col items-center">
					<span
						class="font-sans text-[8px] leading-none font-bold tracking-tight text-slate-800"
					>
						ROCK_FLAG
					</span>
					<span
						class="rounded-2xs mt-0.5 bg-slate-200/80 px-1 py-0 text-[7px] leading-tight font-semibold text-slate-700"
					>
						{activeRockTypeInfo.indicatorLabel}{activeRockTypeInfo.hasMl ? ' · ML' : ''}
					</span>
				</div>
				{#if activeRockTypeInfo.uniqueFlags.length > 0 || activeRockTypeInfo.hasZero}
					<div class="flex flex-wrap items-center justify-center gap-0.5 px-0.5">
						{#if activeRockTypeInfo.hasZero}
							<span
								class="mono-num rounded-2xs inline-flex h-3 min-w-[12px] items-center justify-center px-0.5 text-[7px] font-bold text-white shadow-2xs"
								style="background-color: {getRockTypeColor(0)}"
								title="DRT 0 (Non-Reservoir)"
							>
								0
							</span>
						{/if}
						{#each activeRockTypeInfo.uniqueFlags.slice(0, 6) as rf (rf)}
							<span
								class="mono-num rounded-2xs inline-flex h-3 min-w-[12px] items-center justify-center px-0.5 text-[7px] font-bold text-white shadow-2xs"
								style="background-color: {getRockTypeColor(rf)}"
								title="DRT {rf}"
							>
								{rf}
							</span>
						{/each}
					</div>
					<div class="flex h-0.5 w-full overflow-hidden rounded-full">
						{#if activeRockTypeInfo.hasZero}
							<div class="h-full flex-1" style="background: {getRockTypeColor(0)}"></div>
						{/if}
						{#each activeRockTypeInfo.uniqueFlags as rf (rf)}
							<div
								class="h-full flex-1"
								style="background: {getRockTypeColor(rf)}"
							></div>
						{/each}
					</div>
				{:else}
					<div class="text-center text-[7px] text-slate-400">No DRT</div>
					<div class="h-0.5 w-full rounded-full bg-slate-300"></div>
				{/if}
			</div>
			{/if}

			<!-- Track 8: SW (1.0 <- 0.0 v/v), Fluid Types & Pay / Override Flags -->
			<div
				style="left: {trackLayout.sat.left}%; width: {trackLayout.sat.width}%;"
				class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/70 px-1 py-0.5"
			>
				<!-- Top row: Saturation Scale & Curves (active model SWT/SWE, SWIRR, SHF) -->
				<div class="flex flex-col">
					<div
						class="mono-num flex items-center justify-between text-[8px] leading-none font-semibold whitespace-nowrap text-slate-700"
					>
						<span>1.0</span>
						<span class="inline-flex items-center gap-1 font-sans text-[8px] font-bold">
							<span style="color: {PETRO_COLORS.water}">◄ {activeModelSat.sw}</span>
							{#if !hasActiveModelSw}
								<span
									class="text-[#B45309] font-semibold"
									title="The active model curve ({activeModelSat.sw}) is not available. Re-run Saturation."
									>· missing</span
								>
							{/if}
							{#if hasSwirr}
								<button
									type="button"
									onclick={() => toggleCurveVisibility('SWIRR')}
									aria-pressed={showSwirrCurve}
									title={showSwirrCurve
										? 'Hide SWIRR on Saturation and Bulk Volumes tracks'
										: 'Show SWIRR on Saturation and Bulk Volumes tracks'}
									class="cursor-pointer rounded-2xs px-0.5 font-semibold text-[#D97706] transition-opacity hover:bg-amber-100/70 focus-visible:ring-1 focus-visible:ring-amber-500 focus-visible:outline-none {showSwirrCurve
										? ''
										: 'line-through opacity-45'}"
								>· SWIRR</button>
							{/if}
							{#if hasShf}
								<span class="text-[#DC2626] font-semibold" title="Saturation Height Model (dashed red)">· SHF</span>
							{/if}
							{#if hasSwChoo}
								<button
									type="button"
									onclick={() => toggleCurveVisibility('SW_CHOO')}
									aria-pressed={showSwChooCurve}
									title={showSwChooCurve
										? 'Hide SW_CHOO (Choo SHF cross-check) on Saturation track'
										: 'Show SW_CHOO (Choo SHF cross-check) on Saturation track'}
									class="cursor-pointer rounded-2xs px-0.5 font-semibold text-[#059669] transition-opacity hover:bg-emerald-100/70 focus-visible:ring-1 focus-visible:ring-emerald-500 focus-visible:outline-none {showSwChooCurve
										? ''
										: 'line-through opacity-45'}"
								>· SW_CHOO</button>
							{/if}
							{#if showSxo && hasSxoCurve}
								<span class="text-[#7C3AED] font-semibold" title="Flushed-Zone Water Saturation ({activeSxoMnem}, dashed purple)">· Sxo</span>
							{/if}
						</span>
						<span>0.0</span>
					</div>
					<div class="mt-0.5 flex w-full items-center gap-0.5">
						<div class="h-[1.5px] flex-1" style="background: {PETRO_COLORS.water}" title="{activeModelSat.sw} (solid blue)"></div>
						{#if hasSwirr}
							<div
								class="h-0 flex-1 border-t-[1.5px] border-dotted border-[#D97706] transition-opacity {showSwirrCurve
									? ''
									: 'opacity-25'}"
								title={showSwirrCurve ? 'SWIRR (dotted orange)' : 'SWIRR hidden'}
							></div>
						{/if}
						{#if hasShf}
							<div class="h-0 flex-1 border-t-[1.5px] border-dashed border-[#DC2626]" title="SHF (dashed red)"></div>
						{/if}
						{#if hasSwChoo}
							<div
								class="h-0 flex-1 border-t-[1.5px] border-dashed border-[#059669] transition-opacity {showSwChooCurve
									? ''
									: 'opacity-25'}"
								title={showSwChooCurve ? 'SW_CHOO (dash-dot green)' : 'SW_CHOO hidden'}
							></div>
						{/if}
						{#if showSxo && hasSxoCurve}
							<div class="h-0 flex-1 border-t-[1.5px] border-dashed border-[#7C3AED]" title="{activeSxoMnem} (dashed purple)"></div>
						{/if}
					</div>
				</div>

				<!-- Middle row: Fluid Phase Shading Legend chips (Gas, Oil, Water, Unconfirmed) emulating Lithology chips -->
				<div class="flex flex-wrap items-center justify-center gap-0.5">
					<span
						class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[7px] leading-tight font-semibold text-slate-700 shadow-2xs"
						title="Gas Pay Phase: Red shade between Sw and 1.0"
					>
						<span
							data-cb-swatch="gas"
							class="rounded-2xs inline-block h-1.5 w-1.5 border border-red-600 bg-red-500"
						></span>
						<span>Gas</span>
					</span>
					<span
						class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[7px] leading-tight font-semibold text-slate-700 shadow-2xs"
						title="Oil Pay Phase: Green shade between Sw and 1.0"
					>
						<span
							data-cb-swatch="oil"
							class="rounded-2xs inline-block h-1.5 w-1.5 border border-emerald-600 bg-emerald-500"
						></span>
						<span>Oil</span>
					</span>
					<span
						class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[7px] leading-tight font-semibold text-slate-700 shadow-2xs"
						title="Water Saturation: Light blue shade between 0.0 and Sw"
					>
						<span
							data-cb-swatch="water"
							class="rounded-2xs inline-block h-1.5 w-1.5 border border-blue-500 bg-blue-300"
						></span>
						<span>Water</span>
					</span>
					<span
						class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[7px] leading-tight font-semibold text-slate-700 shadow-2xs"
						title="Unconfirmed Hydrocarbon: Amber shade between Sw and 1.0"
					>
						<span
							class="rounded-2xs inline-block h-1.5 w-1.5 border border-amber-600 bg-amber-500"
						></span>
						<span>Unconf</span>
					</span>
				</div>

				<!-- Bottom row: Track Edge Flags (Pay Flag strip & Manual Override strip) -->
				<div class="flex items-center justify-between border-t border-slate-200/70 pt-0.5">
					<span
						class="rounded-2xs inline-flex items-center gap-1 border border-emerald-300/80 bg-emerald-50/90 px-1 py-0 text-[7px] leading-tight font-bold text-emerald-800 shadow-2xs"
						title="Net Pay Flag: Green vertical strip on track edge"
					>
						<span class="inline-block h-2 w-1 rounded-xs bg-[#15803D]"></span>
						<span>Pay Flag</span>
					</span>
					<span
						class="rounded-2xs inline-flex items-center gap-1 border {hasActiveOverrides
							? 'border-purple-300 bg-purple-50 text-purple-900 font-bold'
							: 'border-slate-200 bg-slate-50/80 text-slate-500 font-medium opacity-75'} px-1 py-0 text-[7px] leading-tight shadow-2xs"
						title="Manual Saturation Overrides: Purple vertical bar indicator ({activeOverridesCount} active)"
					>
						<span class="inline-block h-2 w-1 rounded-xs bg-[#8B5CF6]"></span>
						<span>Override{hasActiveOverrides ? ` (${activeOverridesCount})` : ''}</span>
					</span>
				</div>
			</div>

			<!-- Track 9: Mud Gas (Haworth 1985) Fluid Type & Wh/Bh Crossover -->
			{#if mudGasTrackVisible && trackLayout.mudGas}
				<div
					style="left: {trackLayout.mudGas.left}%; width: {trackLayout.mudGas.width}%;"
					class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-r border-slate-200/70 bg-orange-50/20 px-0.5 py-0.5"
				>
					<div class="flex items-center justify-between gap-0.5 leading-none">
						<button
							type="button"
							onclick={() => (workbench.crossplotTemplateOverride = 'mud-gas')}
							class="truncate text-[8px] font-bold text-orange-800 hover:underline"
							title="Haworth (1985) Mud Gas Fluid Typing — click to open 4-track Mud Gas plot"
						>
							MUD GAS
						</button>
						<button
							type="button"
							onclick={() =>
								(mudGasTrackMode = mudGasTrackMode === 'flag' ? 'ratios' : 'flag')}
							class="rounded-2xs border border-orange-300/80 bg-white/90 px-1 py-0 text-[7px] font-bold text-orange-800 hover:bg-orange-100"
							title="Toggle between Haworth Fluid Flag (+ ΣGas hairline) and Wh/Bh log crossover"
						>
							{mudGasTrackMode === 'flag' ? 'FLAG' : 'Wh/Bh'}
						</button>
					</div>

					{#if mudGasTrackMode === 'flag'}
						<div class="flex flex-wrap items-center justify-center gap-0.5 text-[6.5px] leading-tight">
							{#each [
								[1, 'DG'],
								[2, 'G'],
								[4, 'C'],
								[3, 'HG'],
								[5, 'O'],
								[6, 'RO']
							] as [code, abbr]}
								{@const meta = HAWORTH_CLASSES[code as number]}
								<span
									class="inline-flex items-center gap-0.5 font-semibold text-slate-700"
									title={meta.label}
								>
									<span
										class="inline-block h-1.5 w-1.5 rounded-2xs"
										style="background: {meta.color}"
									></span>
									<span>{abbr}</span>
								</span>
							{/each}
						</div>
						<div class="flex items-center justify-between border-t border-slate-200/70 pt-0.5 text-[6.5px] leading-none text-slate-600">
							<span class="mono-num" title="Normalized log Total Gas hairline (10 to 100,000 ppm)">ΣG 10–10⁵</span>
							{#if hasObmHoleSection}
								<span
									class="rounded-2xs bg-amber-100 px-0.5 font-bold text-amber-900"
									title="OBM/SBM detected in hole sections: heavier gases may partition into mud oil"
								>
									OBM
								</span>
							{:else if !mudGasDetection.available && hasAncillaryMudGasPeaks}
								<span
									class="rounded-2xs bg-slate-200/80 px-0.5 font-bold text-slate-700"
									title="Discrete PDF / ancillary peaks"
								>
									PDF
								</span>
							{:else if mudGasDetection.completeness === 'c1_c3'}
								<span
									class="rounded-2xs bg-amber-100 px-0.5 font-bold text-amber-900"
									title="C1–C3 only (Character Ratio Ch unavailable)"
								>
									C1-3
								</span>
							{/if}
						</div>
					{:else}
						<div class="flex items-center justify-center gap-1 text-[7px] font-bold leading-none">
							<span class="text-red-600">Wh%</span>
							<span class="text-teal-700">Bh</span>
						</div>
						<div class="mono-num flex items-center justify-between border-t border-slate-200/70 pt-0.5 text-[7px] leading-none text-slate-600">
							<span>0.1</span>
							<span>10</span>
							<span>1k</span>
						</div>
					{/if}
				</div>
			{/if}

			<!-- Last Track: Bulk Volumes (Bound Water, Effective Water, Residual HC, Movable HC; 0 -> scaleMax v/v) -->
			{#if bulkVolTrackVisible && trackLayout.bulkVol}
				<div
					style="left: {trackLayout.bulkVol.left}%; width: {trackLayout.bulkVol.width}%;"
					class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-r border-slate-200/70 bg-emerald-50/15 px-1 py-0.5"
				>
					<!-- Top row: 0 -> Scale & clickable preset (0.3 / 0.5 / 1.0 v/v) -->
					<div class="flex flex-col">
						<div
							class="mono-num flex items-center justify-between gap-0.5 text-[8px] leading-none font-semibold whitespace-nowrap text-slate-700"
						>
							<span>0</span>
							<button
								type="button"
								onclick={() => (workbench.crossplotTemplateOverride = 'bulk-vol-qc')}
								class="truncate font-sans text-[8px] font-bold text-slate-800 hover:text-emerald-700 hover:underline"
								title="Bulk Volumes (v/v) — click to open right-pane Buckles & Flushed-Zone Mobility QC"
							>
								BULK VOL ►
							</button>
							<button
								type="button"
								onclick={cycleBulkVolScale}
								class="rounded-2xs border border-emerald-300/90 bg-white/95 px-1 py-0 text-[7.5px] font-bold text-emerald-800 hover:bg-emerald-50"
								title="Click to cycle Bulk Volumes scale (0.3 / 0.5 / 1.0 v/v)"
							>
								{bulkVolScaleMax.toFixed(1)}
							</button>
						</div>
						<div class="mt-0.5 flex w-full items-center gap-0.5">
							<div
								class="h-[1.5px] flex-1"
								style="background: {BULK_VOL_COLORS.phitStroke}"
								title="PHIT outer envelope (solid dark)"
							></div>
							<div
								class="h-[1.5px] flex-1"
								style="background: {BULK_VOL_COLORS.bvwStroke}"
								title="BVW water/HC boundary (solid blue)"
							></div>
							{#if showSxo && bulkVolumeAnalysis.provenance !== 'obm'}
								<div
									class="h-0 flex-1 border-t-[1.5px] border-dashed"
									style="border-color: {BULK_VOL_COLORS.bvwXoStroke}"
									title="Residual / Movable HC boundary (dashed)"
								></div>
							{/if}
						</div>
					</div>

					<!-- Middle row: Compact bulk-fluid legend chips -->
					<div class="flex flex-wrap items-center justify-center gap-0.5">
						<span
							class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[6.5px] leading-tight font-semibold text-slate-700 shadow-2xs"
							title="Clay-Bound Water (CBW = PHIT − PHIE)"
						>
							<span
								class="rounded-2xs inline-block h-1.5 w-1.5"
								style="background: {BULK_VOL_COLORS.cbwHex}"
							></span>
							<span>CBW</span>
						</span>
						<span
							class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[6.5px] leading-tight font-semibold text-slate-700 shadow-2xs"
							title="Effective Water (BVWE = PHIE × SWE)"
						>
							<span
								class="rounded-2xs inline-block h-1.5 w-1.5"
								style="background: {BULK_VOL_COLORS.bvweHex}"
							></span>
							<span>Eff W</span>
						</span>
						{#if !showSxo || bulkVolumeAnalysis.provenance === 'obm'}
							<span
								class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[6.5px] leading-tight font-semibold text-slate-700 shadow-2xs"
								title={bulkVolumeAnalysis.provenance === 'obm'
									? 'Total Hydrocarbon (OBM/SBM collapses Residual & Movable HC into BVHC, phase-colored: green Oil, red Gas)'
									: 'Total Hydrocarbon (enable Sxo layer to split Residual vs. Movable HC)'}
							>
								<span class="inline-flex overflow-hidden rounded-2xs">
									<span class="h-1.5 w-1" style="background: {BULK_VOL_COLORS.movHex.oil}"></span>
									<span class="h-1.5 w-1" style="background: {BULK_VOL_COLORS.movHex.gas}"></span>
								</span>
								<span>Tot HC</span>
							</span>
						{:else}
							<span
								class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[6.5px] leading-tight font-semibold text-slate-700 shadow-2xs"
								title="Residual / Immobile Hydrocarbon (diagonal hatched: dark green Oil / dark red Gas / dark amber Unconfirmed)"
							>
								<span class="inline-flex overflow-hidden rounded-2xs border border-slate-300/70">
									<span
										class="h-1.5 w-1.5"
										style="background: repeating-linear-gradient(-45deg, {BULK_VOL_COLORS.resHex.oil}, {BULK_VOL_COLORS.resHex.oil} 1.5px, rgba(22,101,52,0.2) 1.5px, rgba(22,101,52,0.2) 3px)"
									></span>
									<span
										class="h-1.5 w-1.5"
										style="background: repeating-linear-gradient(-45deg, {BULK_VOL_COLORS.resHex.gas}, {BULK_VOL_COLORS.resHex.gas} 1.5px, rgba(239,68,68,0.2) 1.5px, rgba(239,68,68,0.2) 3px)"
									></span>
								</span>
								<span>Res</span>
							</span>
							<span
								class="rounded-2xs inline-flex items-center gap-0.5 border border-slate-200/80 bg-white/95 px-1 py-0 text-[6.5px] leading-tight font-semibold text-slate-700 shadow-2xs"
								title="Movable Hydrocarbon (solid vivid: bright green Oil / bright red Gas / amber Unconfirmed)"
							>
								<span class="inline-flex overflow-hidden rounded-2xs">
									<span class="h-1.5 w-1.5" style="background: {BULK_VOL_COLORS.movHex.oil}"></span>
									<span class="h-1.5 w-1.5" style="background: {BULK_VOL_COLORS.movHex.gas}"></span>
								</span>
								<span>Mov</span>
							</span>
						{/if}
					</div>

					<!-- Bottom row: Unit + SWIRR indicator + Sxo provenance badge -->
					<div
						class="flex items-center justify-between border-t border-slate-200/70 pt-0.5 text-[6.5px] leading-none text-slate-600"
					>
						<span class="mono-num">
							v/v{#if bulkVolumeAnalysis.hasSwirr}<span
									class="ml-1 font-semibold text-amber-700"
									title="Dotted amber line: Capillary-bound water (BVW_IRR)"
									>· Irr</span
								>{/if}
						</span>
						<span
							class="rounded-2xs px-1 py-0 font-bold {!showSxo && bulkVolumeAnalysis.provenance !== 'obm'
								? 'bg-slate-200/90 text-slate-600'
								: bulkVolumeAnalysis.provenance === 'rxo'
									? 'bg-emerald-100 text-emerald-800'
									: bulkVolumeAnalysis.provenance === 'obm'
										? 'bg-amber-100 text-amber-900'
										: 'bg-slate-200/90 text-slate-700'}"
							title={!showSxo && bulkVolumeAnalysis.provenance !== 'obm'
								? 'Sxo split hidden via Layers → Sxo toggle (showing Total HC)'
								: bulkVolumeAnalysis.provenanceTitle}
						>
							{!showSxo && bulkVolumeAnalysis.provenance !== 'obm'
								? 'Sxo off'
								: bulkVolumeAnalysis.provenanceLabel}
						</span>
					</div>
				</div>
			{/if}
		</div>
	</div>

	<!-- Multi-Track Plot Canvas + Interactive Draggable Formation Tops & Fluid Contacts -->
	<!-- svelte-ignore a11y_no_static_element_interactions -->
	<div
		onpointerdowncapture={handlePlotPointerDownCapture}
		onpointermove={handlePlotPointerMove}
		onpointerenter={() => (isPointerOverPlot = true)}
		onpointerleave={() => {
			isPointerOverPlot = false;
			pickHoverState = null;
		}}
		class="relative min-h-0 flex-1 overflow-hidden {intervalSelectMode ||
		workbench.coreTiePick.active
			? 'cursor-crosshair'
			: ''}"
	>
		<div bind:this={plotContainer} class="h-full w-full"></div>

		{#if wellData.isLoading || wellData.isRenderingPlot}
			<div
				class="pointer-events-none absolute inset-0 z-20 flex items-start justify-center bg-white/45 pt-4 backdrop-blur-[1px]"
			>
				<div
					class="flex items-center gap-2 rounded-xs border border-blue-200 bg-white/95 px-3 py-1.5 text-[11px] font-medium text-slate-700 shadow-sm"
				>
					<span
						class="inline-block h-3 w-3 animate-spin rounded-full border-[1.75px] border-blue-600 border-t-transparent"
					></span>
					<span>
						{wellData.isLoading
							? `Loading well ${workbench.wellId ?? ''}...`
							: `Rendering well plot for ${workbench.wellId ?? ''}...`}
					</span>
				</div>
			</div>
		{/if}

		<!-- Interactive Depth & Zones Gutter Overlay (MD, TVDSS & dedicated ZONES tracks) -->
		<div
			style="width: {plotAreaLeft}px;"
			class="pointer-events-none absolute top-[6px] bottom-[8px] left-0 overflow-hidden border-r border-slate-300 bg-white select-none"
		>
			<div style="width: {depthTrackWidth}px;" class="absolute top-0 bottom-0 left-0">
				{#if showDualDepth}
					<!-- Primary Depth Column (Left) -->
					<div class="absolute top-0 bottom-0 left-0 w-1/2 border-r border-slate-200">
						{#each depthGutterTicks.primary as tick (tick.key)}
							<div
								style="top: {tick.pct}%;"
								class="absolute right-0 left-0 flex -translate-y-1/2 items-center justify-between pr-0.5 pl-1 font-mono text-[8.5px] font-medium text-slate-800"
							>
								<span class="truncate leading-none">{tick.text}</span>
								<div class="h-[1px] w-2 shrink-0 bg-slate-400"></div>
							</div>
						{/each}
						{#each depthGutterTicks.primaryMinor as minPct, idx (`pmin_${idx}`)}
							<div
								style="top: {minPct}%;"
								class="absolute right-0 h-[1px] w-1 -translate-y-1/2 bg-slate-300"
							></div>
						{/each}
					</div>

					<!-- Secondary Depth Column (Right: TVDSS or MD) -->
					<div class="absolute top-0 right-0 bottom-0 w-1/2 bg-sky-50/20">
						{#each depthGutterTicks.secondary as tick (tick.key)}
							<div
								style="top: {tick.pct}%;"
								class="absolute right-0 left-0 flex -translate-y-1/2 items-center justify-between pr-1 pl-0.5 font-mono text-[8.5px] font-medium text-sky-900"
							>
								<div class="h-[1px] w-2 shrink-0 bg-sky-400"></div>
								<span class="ml-auto truncate leading-none">{tick.text}</span>
							</div>
						{/each}
					</div>
				{:else}
					<!-- Single Column Depth Track -->
					<div class="absolute inset-0">
						{#each depthGutterTicks.primary as tick (tick.key)}
							<div
								style="top: {tick.pct}%;"
								class="absolute right-0 left-0 flex -translate-y-1/2 items-center justify-between pr-1 pl-1.5 font-mono text-[8.5px] font-medium text-slate-800"
							>
								<span class="truncate leading-none">{tick.text}</span>
								<div class="h-[1px] w-2.5 shrink-0 bg-slate-400"></div>
							</div>
						{/each}
						{#each depthGutterTicks.primaryMinor as minPct, idx (`smin_${idx}`)}
							<div
								style="top: {minPct}%;"
								class="absolute right-0 h-[1px] w-1.5 -translate-y-1/2 bg-slate-300"
							></div>
						{/each}
					</div>
				{/if}
			</div>

			{#if showZoneColumn}
				<!-- Dedicated Formation Zones Column (between Depth and GR) -->
				<div
					style="left: {depthTrackWidth}px; width: {zoneTrackWidth}px;"
					class="absolute top-0 bottom-0 overflow-hidden border-l border-slate-300 bg-white"
				>
					{#each zoneColumnLayout.bands as band (band.key)}
						<div
							style="top: {band.topPct}%; height: {band.heightPct}%; background: {band.color};"
							class="absolute right-0 left-0"
						></div>
					{/each}
					{#each zoneColumnLayout.lines as linePct, lIdx (`zline_${lIdx}`)}
						<div
							style="top: {linePct}%;"
							class="absolute right-0 left-0 border-t border-dashed border-blue-600/75"
						></div>
					{/each}
					<svg
						viewBox="0 0 {zoneTrackWidth} {Math.max(40, Math.round(plotAreaHeight))}"
						preserveAspectRatio="none"
						class="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
					>
						{#each zoneColumnLayout.labels as lbl (lbl.key)}
							{#if !lbl.pinned}
								{@const y1 = (lbl.labelPct / 100) * Math.max(40, plotAreaHeight)}
								{@const y2 = (lbl.topPct / 100) * Math.max(40, plotAreaHeight)}
								{#if lbl.shifted}
									<line
										x1={zoneTrackWidth - 9}
										y1={y1}
										x2={zoneTrackWidth}
										y2={y2}
										stroke="rgba(37, 99, 235, 0.75)"
										stroke-width="0.9"
									/>
								{:else}
									<line
										x1={zoneTrackWidth - 5}
										y1={y2}
										x2={zoneTrackWidth}
										y2={y2}
										stroke="rgba(37, 99, 235, 0.9)"
										stroke-width="1.2"
									/>
								{/if}
							{/if}
						{/each}
					</svg>
					{#each zoneColumnLayout.labels as lbl (lbl.key)}
						<div
							style="top: {lbl.labelPct}%;"
							title={lbl.tooltip}
							class="pointer-events-auto absolute right-[9px] left-[3px] -translate-y-1/2 truncate rounded-2xs bg-white/80 px-0.5 font-mono text-[8.5px] leading-[1.05] font-semibold {lbl.pinned
								? 'text-slate-600'
								: 'text-blue-900'}"
						>
							{lbl.name}
						</div>
					{/each}
				</div>
			{/if}

			{#if showPerfColumn}
				<!-- Dedicated Slim Perforation / DST Rail (between Zones and GR) -->
				<div
					style="left: {depthTrackWidth + zoneTrackWidth}px; width: {perfTrackWidth}px;"
					class="absolute top-0 bottom-0 overflow-hidden border-l border-slate-300 bg-white"
				>
					{#each zoneColumnLayout.lines as linePct, lIdx (`pline_${lIdx}`)}
						<div
							style="top: {linePct}%;"
							class="absolute right-0 left-0 border-t border-dashed border-blue-600/40"
						></div>
					{/each}
					{#each perfColumnLayout as perf (perf.key)}
						<div
							style="top: {perf.topPct}%; height: {perf.heightPct}%;"
							class="absolute right-0 left-0 bg-orange-600/8"
						></div>
						<div
							style="top: {perf.topPct}%; height: {perf.heightPct}%;"
							title={perf.tooltip}
							class="pointer-events-auto absolute right-0 w-[5px] border-y border-l border-orange-900/80 bg-orange-600"
						></div>
					{/each}
					<svg
						viewBox="0 0 {perfTrackWidth} {Math.max(40, Math.round(plotAreaHeight))}"
						preserveAspectRatio="none"
						class="pointer-events-none absolute inset-0 h-full w-full overflow-visible"
					>
						{#each perfColumnLayout as perf (perf.key)}
							{#if perf.shifted}
								{@const y1 = (perf.labelPct / 100) * Math.max(40, plotAreaHeight)}
								{@const y2 = (perf.midPct / 100) * Math.max(40, plotAreaHeight)}
								<line
									x1={perfTrackWidth - 8}
									y1={y1}
									x2={perfTrackWidth - 5}
									y2={y2}
									stroke="rgba(234, 88, 12, 0.85)"
									stroke-width="0.9"
								/>
							{/if}
						{/each}
					</svg>
					{#each perfColumnLayout as perf (perf.key)}
						<div
							style="top: {perf.labelPct}%;"
							title={perf.tooltip}
							class="pointer-events-auto absolute right-[7px] left-[2px] -translate-y-1/2 truncate rounded-2xs border border-orange-300 bg-orange-50/95 px-0.5 font-mono text-[8px] leading-[1.05] font-bold text-orange-900"
						>
							{perf.name}
						</div>
					{/each}
				</div>
			{/if}
		</div>

		<!-- Overlay container aligned with Plotly's plot area (Brushed Intervals & Fluid Contacts) -->
		<div
			style="left: {plotAreaLeft}px; right: {plotAreaRight}px;"
			class="pointer-events-none absolute top-[6px] bottom-[8px] overflow-hidden"
		>
			{#each brushedIntervals as band, bIdx (bIdx)}
				{@const box = intervalToOverlayBox(band.top, band.bottom)}
				{#if box !== null}
					<div
						style="top: {box.topPct}%; height: {box.heightPct}%; min-height: 3px;"
						class="pointer-events-none absolute right-0 left-0 border-y border-l-4 border-blue-600/85 border-l-blue-600 bg-blue-500/22"
					></div>
				{/if}
			{/each}

			{#if workbench.qaqcTrimPreviewBands.length > 0}
				{#each workbench.qaqcTrimPreviewBands as tBand, tIdx (tIdx)}
					{@const plotTop =
						effectiveDepthIndex === 'TVDSS' && hasTvdss ? mdToTvdss(tBand.top) : tBand.top}
					{@const plotBot =
						effectiveDepthIndex === 'TVDSS' && hasTvdss
							? mdToTvdss(tBand.bottom)
							: tBand.bottom}
					{@const tBox = intervalToOverlayBox(
						Math.min(plotTop, plotBot),
						Math.max(plotTop, plotBot)
					)}
					{#if tBox !== null}
						<div
							style="top: {tBox.topPct}%; height: {tBox.heightPct}%; min-height: 4px; background-image: repeating-linear-gradient(-45deg, rgba(220, 38, 38, 0.2), rgba(220, 38, 38, 0.2) 6px, rgba(254, 226, 226, 0.14) 6px, rgba(254, 226, 226, 0.14) 12px);"
							class="pointer-events-none absolute right-0 left-0 border-y-2 border-l-4 border-red-600/90 border-l-red-600"
						>
							<span
								class="mono-num absolute top-1 right-2 rounded-xs bg-red-600/90 px-1.5 py-0.5 text-[9px] font-bold tracking-wide text-white shadow-xs"
							>
								{tBand.label || 'DELETE PREVIEW'}
							</span>
						</div>
					{/if}
				{/each}
			{/if}

			<!-- Passive indicator for selected table row (never moves the viewport unless clicked when off-screen) -->
			{#if focusedTableOverlay}
				{#if focusedTableOverlay.status === 'in-view'}
					{#if focusedTableOverlay.kind === 'interval'}
						{@const m = focusedTableOverlay.metrics}
						{#if m.useEdgeBracketOnly}
							<!-- Wide/enclosing interval: show slim left-edge bracket + dismissible chip instead of washing the whole plot blue -->
							<div
								style="top: {m.topPct}%; height: {m.heightPct}%; min-height: 4px;"
								class="pointer-events-none absolute left-0 z-15 w-[3px] bg-sky-500/80"
							></div>
							{#if m.topInView}
								<div
									style="top: {m.topPct}%;"
									class="pointer-events-none absolute right-0 left-0 z-15 border-t border-dashed border-sky-500/75"
								></div>
							{/if}
							{#if m.bottomInView}
								<div
									style="top: {m.topPct + m.heightPct}%;"
									class="pointer-events-none absolute right-0 left-0 z-15 border-t border-dashed border-sky-500/75"
								></div>
							{/if}
							<div
								class="mono-num pointer-events-auto absolute top-1.5 left-2 z-25 flex items-center gap-1 rounded-full border border-sky-400/80 bg-sky-50/90 px-2 py-0.5 text-[9.5px] font-semibold text-sky-900 shadow-xs backdrop-blur-xs"
							>
								<span>
									{focusedTableOverlay.label ? `${focusedTableOverlay.label} · ` : 'Interval: '}
									{formatLogDepth(focusedTableOverlay.top)}–{formatLogDepth(focusedTableOverlay.bottom)}
								</span>
								<button
									type="button"
									onclick={() => workbench.setFocusedTableDepth(null)}
									title="Clear depth highlight"
									aria-label="Clear depth highlight"
									class="ml-0.5 inline-flex h-3.5 w-3.5 cursor-pointer items-center justify-center rounded-full text-sky-700 hover:bg-sky-200/80 hover:text-sky-950"
								>
									×
								</button>
							</div>
						{:else}
							<div
								style="top: {m.topPct}%; height: {m.heightPct}%; min-height: 3px;"
								class="pointer-events-none absolute right-0 left-0 z-15 border-l-2 border-l-sky-500/80 bg-sky-400/8 {m.topInView
									? 'border-t border-dashed border-t-sky-500/75'
									: ''} {m.bottomInView ? 'border-b border-dashed border-b-sky-500/75' : ''}"
							></div>
						{/if}
					{:else}
						{@const selPct = depthToPercent(focusedTableOverlay.depth)}
						{#if selPct !== null}
							<div
								style="top: {selPct}%;"
								class="pointer-events-none absolute right-0 left-0 z-15 -translate-y-1/2 border-t border-dashed border-sky-500/75"
							></div>
						{/if}
					{/if}
				{:else}
					<div
						class="mono-num pointer-events-auto absolute left-2 z-25 flex items-center gap-1 rounded-full border border-sky-400/80 bg-sky-50/95 px-2 py-0.5 text-[9.5px] font-semibold text-sky-900 shadow-xs backdrop-blur-xs {focusedTableOverlay.status ===
						'above'
							? 'top-1.5'
							: 'bottom-1.5'}"
					>
						<button
							type="button"
							onclick={panToFocusedTableTarget}
							title="Selected table row is outside the current depth window. Click to navigate."
							class="flex cursor-pointer items-center gap-1 hover:text-sky-700"
						>
							<span>{focusedTableOverlay.status === 'above' ? '↑' : '↓'}</span>
							<span>
								{focusedTableOverlay.label ? `${focusedTableOverlay.label} · ` : 'Selected: '}
								{focusedTableOverlay.kind === 'interval'
									? `${formatLogDepth(focusedTableOverlay.top)}–${formatLogDepth(focusedTableOverlay.bottom)}`
									: formatLogDepth(focusedTableOverlay.depth)}
							</span>
						</button>
						<button
							type="button"
							onclick={() => workbench.setFocusedTableDepth(null)}
							title="Clear depth highlight"
							aria-label="Clear depth highlight"
							class="ml-0.5 inline-flex h-3.5 w-3.5 cursor-pointer items-center justify-center rounded-full text-sky-700 hover:bg-sky-200/80 hover:text-sky-950"
						>
							×
						</button>
					</div>
				{/if}
			{/if}

			<!-- Brief arrival beacon triggered by explicit Locate / Pan / Zoom navigation -->
			{#if arrivalHighlight}
				{#key arrivalHighlight.seq}
					{#if arrivalHighlight.kind === 'interval'}
						{@const arrBox = intervalToOverlayBox(
							arrivalHighlight.top,
							arrivalHighlight.bottom
						)}
						{#if arrBox !== null}
							<div
								style="top: {arrBox.topPct}%; height: {arrBox.heightPct}%; min-height: 4px;"
								class="qpp-arrival-beacon pointer-events-none absolute right-0 left-0 z-20 border-y-2 border-amber-500 bg-amber-400/20 shadow-[0_0_12px_rgba(245,158,11,0.35)]"
							>
								<span
									class="mono-num absolute top-0.5 left-1.5 rounded-xs border border-amber-400 bg-amber-950/90 px-1.5 py-0.2 text-[9px] font-semibold text-amber-50 shadow-xs"
								>
									⌖ {arrivalHighlight.label ? `${arrivalHighlight.label} · ` : ''}{formatLogDepth(
										arrivalHighlight.top
									)}–{formatLogDepth(arrivalHighlight.bottom)}
								</span>
							</div>
						{/if}
					{:else}
						{@const arrPct = depthToPercent(arrivalHighlight.depth)}
						{#if arrPct !== null}
							<div
								style="top: {arrPct}%;"
								class="qpp-arrival-beacon pointer-events-none absolute right-0 left-0 z-20 -translate-y-1/2 border-t-2 border-amber-500 shadow-[0_0_10px_rgba(245,158,11,0.65)]"
							>
								<span
									class="mono-num absolute -top-3.5 left-1.5 rounded-xs border border-amber-400 bg-amber-950/90 px-1.5 py-0.2 text-[9px] font-semibold text-amber-50 shadow-xs"
								>
									◎ {arrivalHighlight.label ? `${arrivalHighlight.label} · ` : ''}{formatLogDepth(
										arrivalHighlight.depth
									)}
								</span>
							</div>
						{/if}
					{/if}
				{/key}
			{/if}

			{#if selectingInterval}
				{@const liveBox = intervalToOverlayBox(
					selectingInterval.startDepth,
					selectingInterval.currentDepth
				)}
				{#if liveBox !== null}
					<div
						style="top: {liveBox.topPct}%; height: {liveBox.heightPct}%; min-height: 3px;"
						class="pointer-events-none absolute right-0 left-0 border-y-2 border-dashed border-blue-700 bg-blue-500/28"
					>
						<span
							class="mono-num py-0.2 absolute top-0.5 left-1.5 rounded-xs border border-blue-300 bg-blue-950/90 px-1.5 text-[9.5px] font-semibold text-white shadow-xs"
						>
							{formatLogDepth(
								Math.min(
									selectingInterval.startDepth,
									selectingInterval.currentDepth
								)
							)} – {formatLogDepth(
								Math.max(
									selectingInterval.startDepth,
									selectingInterval.currentDepth
								)
							)}
						</span>
					</div>
				{/if}
			{/if}

			{#if workbench.logShowContacts}
				{#each wellData.contacts as contact (contact.id)}
					{@const isDragging =
						draggingMarker?.kind === 'contact' && draggingMarker.id === contact.id}
					{@const activeDepth =
						isDragging && draggingMarker ? draggingMarker.depth : contact.depth}
					{@const activePlotDepth =
						isDragging && draggingMarker?.plotDepth !== undefined
							? draggingMarker.plotDepth
							: effectiveDepthIndex === 'TVDSS'
								? contact.depth
								: tvdssToMd(contact.depth)}
					{@const pct = depthToPercent(activePlotDepth)}
					{#if pct !== null}
						<!-- svelte-ignore a11y_no_static_element_interactions -->
						<div
							onpointerdown={(e) =>
								startMarkerDrag(
									e,
									'contact',
									contact.id,
									contact.type,
									activeDepth
								)}
							style="top: {pct}%;"
							title="Drag vertically to adjust Fluid Contact ({contact.type}) — TVDSS: {formatLogDepth(
								activeDepth
							)}{Math.abs(activePlotDepth - activeDepth) > 0.5
								? ` (MD: ${formatLogDepth(activePlotDepth)})`
								: ''}"
							class="group pointer-events-auto absolute right-0 left-0 -translate-y-1/2 cursor-ns-resize py-1"
						>
							<div
								class="w-full border-t-2 border-dotted border-rose-600/90 group-hover:border-solid"
							></div>
							<span
								class="mono-num absolute -top-2.5 right-2 rounded-xs border border-rose-200 bg-rose-50/95 px-1 py-0 text-[9px] font-semibold text-rose-800 shadow-2xs"
							>
								◆ {contact.type} ({formatLogDepth(activeDepth)}{Math.abs(
									activePlotDepth - activeDepth
								) > 0.5
									? ` TVDss / ${formatLogDepth(activePlotDepth)} MD`
									: ''})
							</span>
						</div>
					{/if}
				{/each}
			{/if}

			{#if showCoreTieOverlay}
				{@const tieAnchorLeftPct = Math.min(
					92,
					Math.max(5, trackLayout.porosity.left + trackLayout.porosity.width)
				)}
				<!-- Core Depth-Matching Tie-Point Vectors & Draggable Handles -->
				<svg
					viewBox="0 0 100 100"
					preserveAspectRatio="none"
					class="pointer-events-none absolute inset-0 z-15 h-full w-full overflow-visible"
				>
					{#each wellData.coreTiePoints as tp, tIdx (`tie_vec_${tIdx}`)}
						{@const activeLogMd =
							tieDragState && tieDragState.idx === tIdx
								? tieDragState.depthMd
								: tp.logDepth}
						{@const rawPct = depthToUnclampedPercent(mdToPlotDepth(tp.coreDepth))}
						{@const logPct = depthToUnclampedPercent(mdToPlotDepth(activeLogMd))}
						{#if rawPct !== null && logPct !== null && !(Math.max(rawPct, logPct) < -5 || Math.min(rawPct, logPct) > 105)}
							{@const sev = getTieSeverityForIndex(tIdx)}
							{@const isHovered =
								workbench.coreTiePick.hoveredIdx === tIdx ||
								tieDragState?.idx === tIdx}
							{@const strokeCol =
								sev === 'bad'
									? '#DC2626'
									: sev === 'warn'
										? '#D97706'
										: '#2563EB'}
							<line
								x1={tieAnchorLeftPct}
								y1={rawPct}
								x2={tieAnchorLeftPct}
								y2={logPct}
								stroke={strokeCol}
								stroke-width={isHovered ? '0.45' : '0.28'}
								stroke-dasharray={isHovered ? 'none' : '0.9 0.5'}
								opacity={isHovered ? '0.95' : '0.78'}
							/>
						{/if}
					{/each}
				</svg>

				{#each wellData.coreTiePoints as tp, tIdx (`tie_handle_${tIdx}`)}
					{@const activeLogMd =
						tieDragState && tieDragState.idx === tIdx
							? tieDragState.depthMd
							: tp.logDepth}
					{@const rawPlotD = mdToPlotDepth(tp.coreDepth)}
					{@const logPlotD = mdToPlotDepth(activeLogMd)}
					{@const rawPct = depthToPercent(rawPlotD)}
					{@const logPct = depthToPercent(logPlotD)}
					{@const sev = getTieSeverityForIndex(tIdx)}
					{@const isHovered =
						workbench.coreTiePick.hoveredIdx === tIdx || tieDragState?.idx === tIdx}
					{@const shiftM = activeLogMd - tp.coreDepth}

					{#if rawPct !== null}
						<!-- Unshifted Raw Core Anchor Line -->
						<div
							style="top: {rawPct}%;"
							class="pointer-events-none absolute right-0 left-0 z-15 -translate-y-1/2"
						>
							<div
								class="w-full border-t border-dashed {isHovered
									? 'border-amber-600/90'
									: 'border-amber-500/45'}"
							></div>
							<span
								style="left: {tieAnchorLeftPct}%;"
								class="mono-num absolute -top-2 -translate-x-1/2 rounded-2xs border border-amber-300/90 bg-amber-50/90 px-1 text-[7.5px] font-semibold text-amber-900"
							>
								C#{tIdx + 1}
							</span>
						</div>
					{/if}

					{#if logPct !== null}
						<!-- Draggable Target Log Anchor Handle -->
						<!-- svelte-ignore a11y_no_static_element_interactions -->
						<div
							data-overlay-interactive="true"
							onpointerdown={(e) => startTiePointDrag(e, tIdx)}
							onpointerenter={() => workbench.setCoreTieHovered(tIdx)}
							onpointerleave={() => {
								if (workbench.coreTiePick.hoveredIdx === tIdx) {
									workbench.setCoreTieHovered(null);
								}
							}}
							style="top: {logPct}%;"
							title="Drag vertically to adjust Tie #{tIdx + 1} target log depth (Core {formatLogDepth(
								rawPlotD,
								2
							)} → Log {formatLogDepth(logPlotD, 2)}, Δ {formatDeltaDisplay(shiftM)})"
							class="group pointer-events-auto absolute right-0 left-0 z-20 -translate-y-1/2 cursor-ns-resize py-1"
						>
							<div
								class="w-full border-t-[1.5px] transition-colors {sev === 'bad'
									? 'border-red-600/90'
									: sev === 'warn'
										? 'border-amber-600/90'
										: 'border-blue-600/85'} {isHovered
									? 'border-solid shadow-[0_0_6px_rgba(37,99,235,0.45)]'
									: 'border-dashed group-hover:border-solid'}"
							></div>
							<div
								style="left: {tieAnchorLeftPct}%;"
								class="mono-num absolute -top-2.5 flex -translate-x-1/2 items-center gap-1 rounded-xs border px-1.5 py-0 text-[8.5px] font-bold shadow-xs transition-transform {sev ===
								'bad'
									? 'border-red-400 bg-red-50/95 text-red-900'
									: sev === 'warn'
										? 'border-amber-400 bg-amber-50/95 text-amber-950'
										: isHovered
											? 'scale-105 border-blue-600 bg-blue-600 text-white'
											: 'border-blue-300 bg-blue-50/95 text-blue-900'}"
							>
								<span>T#{tIdx + 1}</span>
								<span>{formatDeltaDisplay(shiftM)}</span>
								<button
									type="button"
									data-overlay-interactive="true"
									title="Remove Tie #{tIdx + 1}"
									onclick={(ev) => {
										ev.stopPropagation();
										wellData.removeCoreTiePoint(tIdx);
									}}
									class="ml-0.5 rounded-2xs px-0.5 leading-none opacity-75 hover:bg-black/15 hover:opacity-100"
								>
									×
								</button>
							</div>
						</div>
					{/if}
				{/each}
			{/if}

			{#if workbench.coreTiePick.active}
				<!-- Active Pick-Mode Guide Banner -->
				<div
					data-overlay-interactive="true"
					class="pointer-events-auto absolute top-1.5 left-1/2 z-35 flex -translate-x-1/2 items-center gap-2 rounded-xs border border-blue-400 bg-blue-950/92 px-2.5 py-1 text-[10px] font-medium text-white shadow-md backdrop-blur-xs"
				>
					<span class="inline-block h-2 w-2 animate-pulse rounded-full bg-amber-400"></span>
					{#if workbench.coreTiePick.editingIdx !== null && workbench.coreTiePick.editingField !== null}
						<span>
							Re-pick <strong>Tie #{workbench.coreTiePick.editingIdx + 1}</strong>
							{workbench.coreTiePick.editingField === 'coreDepth'
								? 'Core Depth'
								: 'Target Log Depth'} on plot
						</span>
					{:else if workbench.coreTiePick.step === 'log' && workbench.coreTiePick.pendingCoreRawDepth !== null}
						<span>
							Step 2/2: Click <strong>Target Log Depth</strong> for Core
							<span class="mono-num font-bold text-amber-300"
								>{formatLogDepth(
									mdToPlotDepth(workbench.coreTiePick.pendingCoreRawDepth),
									2
								)}</span
							>
							{#if workbench.coreTiePick.pendingPlugLabel}
								<span class="text-blue-200"
									>({workbench.coreTiePick.pendingPlugLabel})</span
								>
							{/if}
						</span>
					{:else}
						<span>
							Step 1/2: Click a <strong>Shifted Core Plug</strong> (or press &amp; drag directly to target log depth){#if showCoreUnshiftedGhost}
								<span class="ml-1 text-amber-200">(Hold Alt to snap raw ghost)</span>
							{/if}
						</span>
					{/if}
					<button
						type="button"
						data-overlay-interactive="true"
						onclick={() => workbench.cancelCoreTiePick()}
						class="ml-1 rounded-2xs border border-white/25 bg-white/10 px-1.5 py-0.5 text-[9.5px] font-semibold text-white hover:bg-white/20"
					>
						Done (Esc)
					</button>
				</div>

				<!-- Live Rubber-Band (Step 2 Click->Click OR Press->Drag) -->
				{#if pickDragState?.moved || (workbench.coreTiePick.step === 'log' && workbench.coreTiePick.pendingCoreRawDepth !== null)}
					{@const anchorCoreRaw =
						pickDragState?.coreRawDepth ?? workbench.coreTiePick.pendingCoreRawDepth!}
					{@const anchorDispMd =
						pickDragState?.coreDisplayDepth ??
						workbench.coreTiePick.pendingCoreDisplayDepth ??
						anchorCoreRaw}
					{@const anchorLabel =
						pickDragState?.plugLabel ?? workbench.coreTiePick.pendingPlugLabel}
					{@const anchorSource =
						pickDragState?.plugSource ?? workbench.coreTiePick.pendingPlugSource ?? 'shifted'}
					{@const anchorDotXPct =
						pickDragState?.dotXPct ?? workbench.coreTiePick.pendingDotXPct}
					{@const targetLogMd =
						pickDragState?.currentLogMd ??
						pickHoverState?.mdDepth ??
						anchorDispMd}
					{@const band = intervalToOverlayBox(
						mdToPlotDepth(anchorDispMd),
						mdToPlotDepth(targetLogMd)
					)}
					{@const anchorPct = depthToPercent(mdToPlotDepth(anchorDispMd))}
					{@const targetPct = depthToPercent(mdToPlotDepth(targetLogMd))}
					{@const liveShiftM = targetLogMd - anchorCoreRaw}
					{@const livePreview = previewTiePointInsertion(wellData.coreTiePoints, {
						coreDepth: anchorCoreRaw,
						logDepth: targetLogMd
					})}
					{@const isShiftedAnchor =
						anchorSource !== 'ghost' && Math.abs(anchorDispMd - anchorCoreRaw) > 0.05}
					{#if band !== null}
						<div
							style="top: {band.topPct}%; height: {band.heightPct}%;"
							class="pointer-events-none absolute right-0 left-0 z-25 {livePreview.worstSeverity ===
							'bad'
								? 'bg-red-500/18'
								: livePreview.worstSeverity === 'warn'
									? 'bg-amber-500/16'
									: 'bg-blue-500/16'}"
						></div>
					{/if}
					{#if anchorPct !== null}
						<div
							style="top: {anchorPct}%;"
							class="pointer-events-none absolute right-0 left-0 z-25 -translate-y-1/2 border-t-2 border-dashed {anchorSource ===
							'ghost'
								? 'border-amber-500'
								: 'border-sky-500'}"
						>
							{#if anchorDotXPct !== null}
								<span
									style="left: {anchorDotXPct}%;"
									class="absolute top-0 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 shadow-xs {anchorSource ===
									'ghost'
										? 'border-amber-500 bg-amber-400/25'
										: 'border-sky-500 bg-sky-400/25'}"
								></span>
							{/if}
							<span
								class="mono-num absolute -top-2.5 left-2 rounded-2xs border px-1.5 py-0 text-[9px] font-semibold {anchorSource ===
								'ghost'
									? 'border-amber-300 bg-amber-950/90 text-amber-200'
									: 'border-sky-300 bg-slate-900/92 text-sky-100'}"
							>
								{#if anchorSource === 'ghost'}
									Ghost {anchorLabel ?? 'Core'} · Raw {formatLogDepth(
										mdToPlotDepth(anchorCoreRaw),
										2
									)}
								{:else if isShiftedAnchor}
									{anchorLabel ? `${anchorLabel} · ` : ''}@ {formatLogDepth(
										mdToPlotDepth(anchorDispMd),
										2
									)} (Raw {formatLogDepth(mdToPlotDepth(anchorCoreRaw), 2)})
								{:else}
									{anchorLabel ? `${anchorLabel} · ` : ''}Core {formatLogDepth(
										mdToPlotDepth(anchorCoreRaw),
										2
									)}
								{/if}
							</span>
						</div>
					{/if}
					{#if targetPct !== null}
						<div
							style="top: {targetPct}%;"
							class="pointer-events-none absolute right-0 left-0 z-25 -translate-y-1/2 border-t-2 {livePreview.worstSeverity ===
							'bad'
								? 'border-red-600'
								: livePreview.worstSeverity === 'warn'
									? 'border-amber-600'
									: 'border-blue-600'}"
						>
							<span
								class="mono-num absolute -top-2.5 right-2 rounded-2xs border px-1.5 py-0 text-[9px] font-bold text-white shadow-xs {livePreview.worstSeverity ===
								'bad'
									? 'border-red-300 bg-red-950/95'
									: livePreview.worstSeverity === 'warn'
										? 'border-amber-300 bg-amber-950/95 text-amber-100'
										: 'border-blue-300 bg-blue-950/92'}"
							>
								→ Log {formatLogDepth(mdToPlotDepth(targetLogMd), 2)} (Δ {formatDeltaDisplay(
									liveShiftM
								)}){#if livePreview.summary}
									{' · '}{livePreview.summary}
								{/if}{#if livePreview.replaced}
									{' · Updates tie'}
								{/if}
							</span>
						</div>
					{/if}
				{:else if pickHoverState}
					<!-- Step 1 Hover Crosshair + Core Plug Snap Indicator -->
					{@const snap = pickHoverState.snappedPlug}
					{@const isGhostHover = snap?.source === 'ghost' || pickHoverState.altKey}
					<div
						style="top: {pickHoverState.pct}%;"
						class="pointer-events-none absolute right-0 left-0 z-25 -translate-y-1/2 border-t-[1.5px] {snap
							? isGhostHover
								? 'border-amber-500 shadow-[0_0_6px_rgba(245,158,11,0.5)]'
								: 'border-sky-500 shadow-[0_0_6px_rgba(14,165,233,0.5)]'
							: 'border-dashed border-sky-500/75'}"
					>
						{#if snap && snap.dotXPct !== null}
							<span
								style="left: {snap.dotXPct}%;"
								class="absolute top-0 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 shadow-xs {isGhostHover
									? 'border-amber-500 bg-amber-400/25'
									: 'border-sky-500 bg-sky-400/25'}"
							></span>
						{/if}
						<span
							class="mono-num absolute -top-2.5 right-2 rounded-2xs border px-1.5 py-0 text-[9px] font-semibold shadow-xs {snap
								? isGhostHover
									? 'border-amber-300 bg-amber-950/92 text-amber-200'
									: 'border-sky-300 bg-slate-900/92 text-sky-100'
								: 'border-slate-300 bg-slate-900/88 text-white'}"
						>
							{#if workbench.coreTiePick.editingField === 'logDepth'}
								Target Log {formatLogDepth(pickHoverState.plotDepth, 2)}
							{:else if snap}
								{#if snap.source === 'ghost'}
									◎ Ghost {snap.label} · Raw {formatLogDepth(mdToPlotDepth(snap.rawDepth), 2)}
								{:else if Math.abs(snap.displayedDepth - snap.rawDepth) > 0.05}
									◎ Snap {snap.label} @ {formatLogDepth(
										mdToPlotDepth(snap.displayedDepth),
										2
									)} (Raw {formatLogDepth(mdToPlotDepth(snap.rawDepth), 2)})
								{:else}
									◎ Snap {snap.label} · Raw {formatLogDepth(mdToPlotDepth(snap.rawDepth), 2)}
								{/if}
							{:else if pickHoverState.altKey}
								Raw Core {formatLogDepth(pickHoverState.plotDepth, 2)}
							{:else}
								Core @ {formatLogDepth(pickHoverState.plotDepth, 2)} (Raw {formatLogDepth(
									mdToPlotDepth(wellData.invertShiftedCoreDepth(pickHoverState.mdDepth)),
									2
								)})
							{/if}
						</span>
					</div>
				{/if}
			{/if}

			<!-- Toggleable Horizontal Inspection Crosshair & Track-Respective Hover Value Boxes -->
			{#if showInspectionLine && inspectionPct !== null && !workbench.coreTiePick.active}
				{@const isAbove = inspectionPct > 20}
				<!-- Horizontal line spanning all tracks -->
				<div
					style="top: {inspectionPct}%;"
					class="pointer-events-none absolute right-0 left-0 z-25 -translate-y-1/2 border-t-[1.5px] {isInspectionLocked
						? 'border-amber-500 shadow-[0_0_8px_rgba(245,158,11,0.55)]'
						: 'border-indigo-500/95 shadow-[0_0_8px_rgba(99,102,241,0.45)]'}"
				>
					{#if isInspectionLocked}
						<div
							class="rounded-2xs py-0.2 pointer-events-auto absolute -top-3 left-2 flex items-center gap-1 border border-amber-300 bg-amber-50/95 px-1.5 text-[8px] font-bold text-amber-900 shadow-xs backdrop-blur-xs"
						>
							<span
								>🔒 Locked at {formatLogDepth(
									readout.DEPT ?? activeInspectionDepth
								)}</span
							>
							<button
								type="button"
								onclick={unlockInspection}
								class="ml-0.5 text-[9px] font-bold text-amber-700 hover:text-amber-950 cursor-pointer"
								title="Unlock crosshair (Space)"
							>
								×
							</button>
						</div>
					{/if}
				</div>

				<!-- Track-respective hover boxes anchored with a 24px gap so curve response at the line is always visible -->
				<div
					style={isAbove
						? `bottom: ${100 - inspectionPct}%; margin-bottom: 24px;`
						: `top: ${inspectionPct}%; margin-top: 24px;`}
					class="pointer-events-none absolute right-0 left-0 z-30"
				>
					<!-- Track 1: Lithology / GR / CALI -->
					<div
						style="left: {trackLayout.gr.left}%; width: {trackLayout.gr.width}%;"
						class="absolute {isAbove
							? 'bottom-0'
							: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-1.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
					>
						<div
							class="flex items-center justify-between border-b border-slate-300 pb-0.5 font-bold text-slate-700"
						>
							<span>T1 · LITH</span>
							<span class="mono-num text-[7.5px] text-slate-600"
								>{formatLogDepth(readout.DEPT ?? activeInspectionDepth)}</span
							>
						</div>
						<div class="flex items-center justify-between">
							<span class="font-bold" style="color: {PETRO_COLORS.gr}">GR</span>
							<span class="mono-num font-semibold"
								>{fmtNum(readout.GR, 1)}
								<span class="text-[7px] text-slate-400">gAPI</span></span
							>
						</div>
						{#if hasSpectralGr && showSpectralGr}
							{#if readout.CGR !== null && readout.CGR !== undefined}
								<div class="flex items-center justify-between">
									<span class="font-bold" style="color: {PETRO_COLORS.cgr}"
										>CGR</span
									>
									<span class="mono-num font-semibold"
										>{fmtNum(readout.CGR, 1)}
										<span class="text-[7px] text-slate-400">gAPI</span></span
									>
								</div>
							{/if}
							{#if readout.POTA !== null && readout.POTA !== undefined}
								<div class="flex items-center justify-between">
									<span class="font-bold" style="color: {PETRO_COLORS.pota}"
										>POTA</span
									>
									<span class="mono-num font-semibold"
										>{fmtNum(readout.POTA, 2)}
										<span class="text-[7px] text-slate-400">%</span></span
									>
								</div>
							{/if}
							{#if readout.THOR !== null && readout.THOR !== undefined}
								<div class="flex items-center justify-between">
									<span class="font-bold" style="color: {PETRO_COLORS.thor}"
										>THOR</span
									>
									<span class="mono-num font-semibold"
										>{fmtNum(readout.THOR, 1)}
										<span class="text-[7px] text-slate-400">ppm</span></span
									>
								</div>
							{/if}
							{#if readout.URAN !== null && readout.URAN !== undefined}
								<div class="flex items-center justify-between">
									<span class="font-bold" style="color: {PETRO_COLORS.uran}"
										>URAN</span
									>
									<span class="mono-num font-semibold"
										>{fmtNum(readout.URAN, 1)}
										<span class="text-[7px] text-slate-400">ppm</span></span
									>
								</div>
							{/if}
						{/if}
						{#if readout.CALI !== null && readout.CALI !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold text-amber-700">CALI</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.CALI, 2)}<span
										class="text-[7px] text-slate-400">"</span
									></span
								>
							</div>
						{/if}
						{#if readout.BS !== null && readout.BS !== undefined}
							<div class="flex items-center justify-between text-slate-600">
								<span class="font-semibold">BS</span>
								<span class="mono-num"
									>{fmtNum(readout.BS, 2)}<span class="text-[7px]">"</span></span
								>
							</div>
						{/if}
					</div>

					<!-- Track 2: Resistivity -->
					<div
						style="left: {trackLayout.res.left}%; width: {trackLayout.res.width}%;"
						class="absolute {isAbove
							? 'bottom-0'
							: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-1.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
					>
						<div
							class="flex items-center justify-between border-b border-slate-300 pb-0.5 font-bold text-slate-700"
						>
							<span>T2 · RES</span>
							<span class="text-[7.5px] text-slate-600">Ω·m</span>
						</div>
						<div class="flex items-center justify-between">
							<span class="font-bold" style="color: {PETRO_COLORS.rt}">RT</span>
							<span class="mono-num font-semibold"
								>{fmtNum(
									readout.RT ?? readout.RD ?? readout.RDEP ?? readout.RDEEP ?? readout.LLD,
									2
								)}</span
							>
						</div>
						{#if showEnvCorrections && readout.RT_ENV_CORR !== null && readout.RT_ENV_CORR !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.rt}"
									>RT_ENV</span
								>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.RT_ENV_CORR, 2)}</span
								>
							</div>
						{/if}
						{#if tsOverlayActive && readout.RT_MOD !== null && readout.RT_MOD !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.rtMod}"
									>RT_MOD</span
								>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.RT_MOD, 2)}</span
								>
							</div>
						{/if}
						{#if tsOverlayActive && readout.RSAND_TS !== null && readout.RSAND_TS !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold text-teal-700">RSAND_TS</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.RSAND_TS, 2)}</span
								>
							</div>
						{:else if tsOverlayActive && readout.TS_SINGULARITY_FLAG !== null && readout.TS_SINGULARITY_FLAG !== undefined && readout.TS_SINGULARITY_FLAG >= 0.5}
							<div class="flex items-center justify-between text-amber-800">
								<span class="font-bold">RSAND_TS</span>
								<span class="mono-num font-semibold">SING</span>
							</div>
						{/if}
						{#if (readout.RM ?? readout.RMED ?? readout.ILM ?? readout.RLA3) !== null && (readout.RM ?? readout.RMED ?? readout.ILM ?? readout.RLA3) !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.rm}">RM</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.RM ?? readout.RMED ?? readout.ILM ?? readout.RLA3, 2)}</span
								>
							</div>
						{/if}
						{#if (readout.RS ?? readout.RSHAL ?? readout.RSHA ?? readout.LLS ?? readout.SFL ?? readout.RLA1) !== null && (readout.RS ?? readout.RSHAL ?? readout.RSHA ?? readout.LLS ?? readout.SFL ?? readout.RLA1) !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.rs}">RS</span>
								<span class="mono-num font-semibold"
									>{fmtNum(
										readout.RS ??
											readout.RSHAL ??
											readout.RSHA ??
											readout.LLS ??
											readout.SFL ??
											readout.RLA1,
										2
									)}</span
								>
							</div>
						{/if}
						{#if (readout.RXO ?? readout.RXOZ ?? readout.MSFL ?? readout.RMLL ?? readout.MLL) !== null && (readout.RXO ?? readout.RXOZ ?? readout.MSFL ?? readout.RMLL ?? readout.MLL) !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.rxo}">RXO</span>
								<span class="mono-num font-semibold"
									>{fmtNum(
										readout.RXO ??
											readout.RXOZ ??
											readout.MSFL ??
											readout.RMLL ??
											readout.MLL,
										2
									)}</span
								>
							</div>
						{/if}
						{#if showEnvCorrections && readout.RXO_EST !== null && readout.RXO_EST !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.rxoEst}"
									>RXO_EST</span
								>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.RXO_EST, 2)}</span
								>
							</div>
						{/if}
					</div>

					<!-- Track 3: Density / Neutron / Sonic -->
					<div
						style="left: {trackLayout.porLogs.left}%; width: {trackLayout.porLogs.width}%;"
						class="absolute {isAbove
							? 'bottom-0'
							: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-1.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
					>
						<div
							class="flex items-center justify-between border-b border-slate-300 pb-0.5 font-bold text-slate-700"
						>
							<span>T3 · POR LOGS</span>
							<span class="text-[7.5px] text-slate-600">D-N-S</span>
						</div>
						<div class="flex items-center justify-between">
							<span class="font-bold" style="color: {PETRO_COLORS.rhob}">RHOB</span>
							<span class="mono-num font-semibold"
								>{fmtNum(readout.RHOB, 3)}
								<span class="text-[7px] text-slate-400">g/cc</span></span
							>
						</div>
						<div class="flex items-center justify-between">
							<span class="font-bold" style="color: {PETRO_COLORS.nphi}">NPHI</span>
							<span class="mono-num font-semibold"
								>{fmtNum(readout.NPHI, 3)}
								<span class="text-[7px] text-slate-400">v/v</span></span
							>
						</div>
						{#if hcCorrectionActive && readout.RHOB_HC !== null && readout.RHOB_HC !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold text-red-700">RHOB_HC</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.RHOB_HC, 3)}
									<span class="text-[7px] text-slate-600">g/cc</span></span
								>
							</div>
						{/if}
						{#if hcCorrectionActive && readout.NPHI_HC !== null && readout.NPHI_HC !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold text-blue-700">NPHI_HC</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.NPHI_HC, 3)}
									<span class="text-[7px] text-slate-600">v/v</span></span
								>
							</div>
						{/if}
						{#if showBadholeRecon && readout.RHOB_DEN_CORR !== null && readout.RHOB_DEN_CORR !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold text-amber-700">RHOB_DEN</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.RHOB_DEN_CORR, 3)}
									<span class="text-[7px] text-slate-600">g/cc</span></span
								>
							</div>
						{/if}
						{#if showBadholeRecon && readout.NPHI_NEU_CORR !== null && readout.NPHI_NEU_CORR !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold text-sky-700">NPHI_NEU</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.NPHI_NEU_CORR, 3)}
									<span class="text-[7px] text-slate-600">v/v</span></span
								>
							</div>
						{/if}
						{#if hasDtc && showDtc && (readout.DTC ?? readout.DT ?? readout.DTCO ?? readout.AC ?? readout.DT4P) !== null && (readout.DTC ?? readout.DT ?? readout.DTCO ?? readout.AC ?? readout.DT4P) !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.dt}">DTC</span>
								<span class="mono-num font-semibold"
									>{fmtNum(
										readout.DTC ??
											readout.DT ??
											readout.DTCO ??
											readout.AC ??
											readout.DT4P,
										1
									)} <span class="text-[7px] text-slate-400">µs/ft</span></span
								>
							</div>
						{/if}
						{#if readout.PEF !== null && readout.PEF !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.pef}">PEF</span>
								<span class="mono-num font-semibold">{fmtNum(readout.PEF, 2)}</span>
							</div>
						{/if}
						{#if readout.DRHO !== null && readout.DRHO !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.drho}"
									>DRHO</span
								>
								<span class="mono-num font-semibold">{fmtNum(readout.DRHO, 3)}</span
								>
							</div>
						{/if}
					</div>

					<!-- Track 4: Lithology (mineral volumes + kerogen TOC overlay) -->
					<div
						style="left: {trackLayout.litho.left}%; width: {trackLayout.litho.width}%;"
						class="absolute {isAbove
							? 'bottom-0'
							: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-1.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
					>
						<div
							class="flex items-center justify-between border-b border-slate-300 pb-0.5 font-bold text-slate-700"
						>
							<span>T4 · LITH</span>
							<span class="text-[7.5px] text-slate-600">v/v</span>
						</div>
						{#if tsOverlayActive && (readout.VSH_LAM !== null && readout.VSH_LAM !== undefined || readout.VSH_DIS !== null && readout.VSH_DIS !== undefined || readout.VSH_STR !== null && readout.VSH_STR !== undefined)}
							<div class="flex items-center justify-between">
								<span class="font-bold text-slate-700">VSH_LAM</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VSH_LAM, 3)}</span
								>
							</div>
							<div class="flex items-center justify-between">
								<span class="font-bold text-sky-700">VSH_DIS</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VSH_DIS, 3)}</span
								>
							</div>
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.vshStrStroke}"
									>VSH_STR</span
								>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VSH_STR, 3)}</span
								>
							</div>
							{#if readout.VSH_LAM !== null && readout.VSH_LAM !== undefined}
								<div class="flex items-center justify-between text-teal-800">
									<span class="font-bold">NTG_TS</span>
									<span class="mono-num font-semibold"
										>{fmtNum(Math.max(0, 1 - readout.VSH_LAM), 3)}</span
									>
								</div>
							{/if}
							{#if readout.TS_OOB_FLAG !== null && readout.TS_OOB_FLAG !== undefined && readout.TS_OOB_FLAG >= 0.5}
								<div class="mt-0.5 rounded-xs bg-amber-100 px-1 text-center text-[7px] font-bold text-amber-900">
									TS OOB (Projected)
								</div>
							{/if}
						{:else}
							<div class="flex items-center justify-between">
								<span class="font-bold text-amber-800">VCLAY</span>
								<span class="mono-num font-semibold"
									>{fmtNum(
										readout.VCLAY ?? readout.VSH ?? readout.VSH_GR,
										3
									)}</span
								>
							</div>
						{/if}
						{#if readout.VSAND !== null && readout.VSAND !== undefined && readout.VSAND > 0.001}
							<div class="flex items-center justify-between">
								<span class="font-bold text-yellow-700">VSAND</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VSAND, 3)}</span
								>
							</div>
						{/if}
						{#if readout.VSILT !== null && readout.VSILT !== undefined && readout.VSILT > 0.001}
							<div class="flex items-center justify-between">
								<span class="font-bold text-orange-700">VSILT</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VSILT, 3)}</span
								>
							</div>
						{/if}
						{#if readout.VCALC !== null && readout.VCALC !== undefined && readout.VCALC > 0.001}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.calcStroke}"
									>VCALC</span
								>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VCALC, 3)}</span
								>
							</div>
						{/if}
						{#if readout.VDOLO !== null && readout.VDOLO !== undefined && readout.VDOLO > 0.001}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.doloStroke}"
									>VDOLO</span
								>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VDOLO, 3)}</span
								>
							</div>
						{/if}
						{#if readout.VCOAL !== null && readout.VCOAL !== undefined && readout.VCOAL > 0.001}
							<div class="flex items-center justify-between">
								<span class="font-bold text-slate-700">VCOAL</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VCOAL, 3)}</span
								>
							</div>
						{/if}
						{#if readout.VANHY !== null && readout.VANHY !== undefined && readout.VANHY > 0.001}
							<div class="flex items-center justify-between">
								<span class="font-bold text-indigo-700">VANHY</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VANHY, 3)}</span
								>
							</div>
						{/if}
						{#if (readout.VPYRI ?? readout.VPYR ?? 0) > 0.001}
							<div class="flex items-center justify-between">
								<span class="font-bold text-amber-800">VPYR</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VPYRI ?? readout.VPYR, 3)}</span
								>
							</div>
						{/if}
						{#if (readout.VSIDE ?? readout.VSID ?? 0) > 0.001}
							<div class="flex items-center justify-between">
								<span class="font-bold text-amber-800">VSID</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.VSIDE ?? readout.VSID, 3)}</span
								>
							</div>
						{/if}
						{#if (readout.VOIL ?? 0) > 0.001 || (readout.VGAS ?? 0) > 0.001 || (readout.VWATER ?? 0) > 0.001}
							<div class="mt-0.5 border-t border-slate-200 pt-0.5">
								{#if (readout.VOIL ?? 0) > 0.001}
									<div class="flex items-center justify-between">
										<span class="font-bold text-emerald-700">VOIL</span>
										<span class="mono-num font-semibold"
											>{fmtNum(readout.VOIL, 3)}</span
										>
									</div>
								{/if}
								{#if (readout.VGAS ?? 0) > 0.001}
									<div class="flex items-center justify-between">
										<span class="font-bold text-red-600">VGAS</span>
										<span class="mono-num font-semibold"
											>{fmtNum(readout.VGAS, 3)}</span
										>
									</div>
								{/if}
								{#if (readout.VWATER ?? 0) > 0.001}
									<div class="flex items-center justify-between">
										<span class="font-bold text-blue-600">VWATER</span>
										<span class="mono-num font-semibold"
											>{fmtNum(readout.VWATER, 3)}</span
										>
									</div>
								{/if}
							</div>
						{/if}
						{#if readout.TOC !== null && readout.TOC !== undefined}
							<div
								class="flex items-center justify-between border-t border-slate-200 pt-0.5 text-emerald-800"
							>
								<span class="font-bold">TOC</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.TOC, 2)}
									<span class="text-[7px]">wt%</span></span
								>
							</div>
						{/if}
						{#if readout.DELTA_LOG_R !== null && readout.DELTA_LOG_R !== undefined}
							<div class="flex items-center justify-between text-slate-700">
								<span class="font-bold">ΔlogR</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.DELTA_LOG_R, 3)}</span
								>
							</div>
						{/if}
					</div>

					<!-- Track 5: Porosity (true v/v on a 0 -> 0.5 scale) -->
					<div
						style="left: {trackLayout.porosity.left}%; width: {trackLayout.porosity.width}%;"
						class="absolute {isAbove
							? 'bottom-0'
							: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-1.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
					>
						<div
							class="flex items-center justify-between border-b border-slate-300 pb-0.5 font-bold text-slate-700"
						>
							<span>T5 · PORO</span>
							<span class="text-[7.5px] text-slate-600">v/v</span>
						</div>
						<div
							class="mt-0.5 flex items-center justify-between border-t border-slate-300 pt-0.5"
						>
							<span class="font-bold" style="color: {PETRO_COLORS.phit}">PHIT</span>
							<span class="mono-num font-semibold"
								>{fmtNum(readout.PHIT, 3)}
								<span class="text-[7px] text-slate-400">v/v</span></span
							>
						</div>
						{#if readout.PHIE !== null && readout.PHIE !== undefined}
							<div class="flex items-center justify-between text-slate-600">
								<span class="font-bold">PHIE</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.PHIE, 3)}
									<span class="text-[7px]">v/v</span></span
								>
							</div>
						{/if}
						{#if tsOverlayActive && readout.PHIT_SAND !== null && readout.PHIT_SAND !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold" style="color: {PETRO_COLORS.phitSand}"
									>PHIT_S</span
								>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.PHIT_SAND, 3)}
									<span class="text-[7px] text-slate-400">v/v</span></span
								>
							</div>
							{#if readout.PHIE_TS !== null && readout.PHIE_TS !== undefined}
								<div class="flex items-center justify-between text-blue-800">
									<span class="font-bold">PHIE_TS</span>
									<span class="mono-num font-semibold"
										>{fmtNum(readout.PHIE_TS, 3)}
										<span class="text-[7px] text-slate-400">v/v</span></span
									>
								</div>
							{/if}
							{#if readout.PHIT !== null && readout.PHIT !== undefined && readout.PHIT_SAND > readout.PHIT + 0.001}
								<div class="flex items-center justify-between text-teal-800">
									<span class="font-bold">ΔΦ_TS</span>
									<span class="mono-num font-semibold"
										>+{fmtNum(readout.PHIT_SAND - readout.PHIT, 3)}
										<span class="text-[7px] text-slate-400">v/v</span></span
									>
								</div>
							{/if}
						{/if}
						{#if logBlockingActive && (readout.PHIT_BLK ?? readout.PHIE_BLK) !== null && (readout.PHIT_BLK ?? readout.PHIE_BLK) !== undefined}
							<div class="flex items-center justify-between text-slate-700">
								<span class="font-bold">{readout.PHIE_BLK != null && workbench.resSumParams.satBasis === 'effective' ? 'PHIE_BLK' : 'PHIT_BLK'}</span>
								<span class="mono-num font-semibold"
									>{fmtNum(workbench.resSumParams.satBasis === 'effective' ? (readout.PHIE_BLK ?? readout.PHIT_BLK) : readout.PHIT_BLK, 3)}
									<span class="text-[7px]">v/v</span></span
								>
							</div>
						{/if}
						{#if cpiUncertaintyActive}
							{@const phiLowVal = workbench.resSumParams.satBasis === 'effective' ? readout.PHIE_P10 : readout.PHIT_P10}
							{@const phiHighVal = workbench.resSumParams.satBasis === 'effective' ? readout.PHIE_P90 : readout.PHIT_P90}
							{#if phiLowVal !== null && phiLowVal !== undefined && phiHighVal !== null && phiHighVal !== undefined}
								<div class="flex items-center justify-between text-indigo-700">
									<span class="font-bold">P90–P10</span>
									<span class="mono-num font-semibold"
										>{fmtNum(phiLowVal, 3)}–{fmtNum(phiHighVal, 3)}</span
									>
								</div>
							{/if}
						{/if}
						{#if (readout.CPORE ?? readout.CORE_PORO) !== null && (readout.CPORE ?? readout.CORE_PORO) !== undefined}
							<div class="flex items-center justify-between text-cyan-700">
								<span class="font-bold">CPORE</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.CPORE ?? readout.CORE_PORO, 3)}
									<span class="text-[7px]">v/v</span></span
								>
							</div>
						{/if}
					</div>

					<!-- Track 6: Permeability -->
					<div
						style="left: {trackLayout.perm.left}%; width: {trackLayout.perm.width}%;"
						class="absolute {isAbove
							? 'bottom-0'
							: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-1.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
					>
						<div
							class="flex items-center justify-between border-b border-slate-300 pb-0.5 font-bold text-slate-700"
						>
							<span>T6 · PERM</span>
							<span class="text-[7.5px] text-slate-600">mD</span>
						</div>
						<div class="flex items-center justify-between">
							<span class="font-bold" style="color: {PETRO_COLORS.perm}">PERM</span>
							<span class="mono-num font-semibold">{fmtPerm(readout.PERM)}</span>
						</div>
						{#if (readout.CPERM ?? readout.CORE_PERM) !== null && (readout.CPERM ?? readout.CORE_PERM) !== undefined}
							<div class="flex items-center justify-between text-cyan-700">
								<span class="font-bold">CPERM</span>
								<span class="mono-num font-semibold"
									>{fmtPerm(readout.CPERM ?? readout.CORE_PERM)}</span
								>
							</div>
						{/if}
						{#if readout.PERM_TRANS !== null && readout.PERM_TRANS !== undefined}
							<div class="flex items-center justify-between">
								<span class="font-bold text-purple-700">PERM_TR</span>
								<span class="mono-num font-semibold"
									>{fmtPerm(readout.PERM_TRANS)}</span
								>
							</div>
						{/if}
						{#if logBlockingActive && readout.PERM_BLK !== null && readout.PERM_BLK !== undefined}
							<div class="flex items-center justify-between text-slate-700">
								<span class="font-bold">PERM_BLK</span>
								<span class="mono-num font-semibold"
									>{fmtPerm(readout.PERM_BLK)}</span
								>
							</div>
						{/if}
					</div>

					<!-- Track 6B: FPT Formation Pressure & Fluid QC -->
					{#if fptTrackVisible && trackLayout.fpt}
						{@const fptPu = fptOverlayResult?.units?.pressure ?? fpt.pressureUnit}
						<div
							style="left: {trackLayout.fpt.left}%; width: {trackLayout.fpt.width}%;"
							class="absolute {isAbove
								? 'bottom-0'
								: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-1.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
						>
							<div
								class="flex items-center justify-between border-b border-slate-300 pb-0.5 font-bold text-slate-700"
							>
								<span>FPT</span>
								<span class="text-[7.5px] text-slate-600">{fptPu}</span>
							</div>
							{#if fptCursorInfo}
								{@const pt = fptCursorInfo.point}
								<div class="flex items-center justify-between">
									<span class="font-bold text-slate-700">P</span>
									<span class="mono-num font-semibold"
										>{fmtNum(pt.pressure_display, 1)}</span
									>
								</div>
								{#if pt.excess_pressure !== null && Number.isFinite(pt.excess_pressure)}
									<div class="flex items-center justify-between">
										<span class="font-bold text-sky-700">Exc</span>
										<span class="mono-num font-semibold"
											>{fmtNum(pt.excess_pressure, 1)}</span
										>
									</div>
								{/if}
								<div class="flex items-center justify-between">
									<span
										class="font-bold"
										style="color: {FPT_FLUID_COLORS[pt.fluid_type]}"
										>{pt.fluid_type}</span
									>
									<span class="text-[7px] text-slate-600">{pt.test_quality}</span>
								</div>
								{#if pt.mobility !== null && pt.mobility !== undefined}
									<div class="flex items-center justify-between text-pink-700">
										<span class="font-bold">Mob</span>
										<span class="mono-num font-semibold"
											>{fmtNum(pt.mobility, 2)}</span
										>
									</div>
								{/if}
								{#if fptCursorInfo.mismatch && fptCursorInfo.logFluid}
									<div
										class="rounded-2xs bg-amber-100 px-1 py-0 text-[7px] font-bold text-amber-900"
									>
										⚠ Log: {fptCursorInfo.logFluid}
									</div>
								{/if}
							{:else}
								<span class="text-[7.5px] text-slate-500">No station nearby</span>
							{/if}
						</div>
					{/if}

					<!-- Track 7: Discrete Rock Type (DRT / ROCK_FLAG) -->
					{#if rockFlagTrackVisible && trackLayout.drt}
					<div
						style="left: {trackLayout.drt.left}%; width: {trackLayout.drt.width}%;"
						class="absolute {isAbove
							? 'bottom-0'
							: 'top-0'} inspection-box flex flex-col items-center gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-0.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
					>
						<span
							class="border-b border-slate-300 pb-0.5 text-[7.5px] font-bold text-slate-700"
							>DRT</span
						>
						{#if inspectionRockFlag !== null}
							<span
								class="mono-num rounded-2xs mt-0.5 px-1 py-0 text-[8px] font-bold text-white shadow-2xs"
								style="background-color: {getRockTypeColor(inspectionRockFlag)}"
								title={inspectionRockFlag === 0
									? 'DRT 0 (Non-Reservoir)'
									: `DRT ${inspectionRockFlag}`}
							>
								{inspectionRockFlag === 0 ? '0 (NR)' : inspectionRockFlag}
							</span>
						{:else}
							<span class="mt-0.5 text-[7.5px] text-slate-600">—</span>
						{/if}
					</div>
					{/if}

					<!-- Track 8: Water Saturation & Pay -->
					<div
						style="left: {trackLayout.sat.left}%; width: {trackLayout.sat.width}%;"
						class="absolute {isAbove
							? 'bottom-0'
							: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-slate-300 bg-white/95 px-1.5 py-1 text-[8px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
					>
						<div
							class="flex items-center justify-between border-b border-slate-300 pb-0.5 font-bold text-slate-700"
						>
							<span>T8 · SAT</span>
							{#if readout.GAS_FLAG !== null && readout.GAS_FLAG !== undefined && readout.GAS_FLAG > 0}
								<span
									class="rounded-2xs border border-red-300 bg-red-100 px-1 py-0 text-[7px] font-bold text-red-700"
									>GAS</span
								>
							{:else if readout.OIL_FLAG !== null && readout.OIL_FLAG !== undefined && readout.OIL_FLAG > 0}
								<span
									class="rounded-2xs border border-emerald-300 bg-emerald-100 px-1 py-0 text-[7px] font-bold text-emerald-700"
									>OIL</span
								>
							{:else if readout.UNC_FLAG !== null && readout.UNC_FLAG !== undefined && readout.UNC_FLAG > 0}
								<span
									class="rounded-2xs border border-amber-300 bg-amber-100 px-1 py-0 text-[7px] font-bold text-amber-700"
									>UNCONF</span
								>
							{:else}
								<span
									class="rounded-2xs border border-blue-200 bg-blue-50 px-1 py-0 text-[7px] font-semibold text-blue-700"
									>WATER</span
								>
							{/if}
						</div>
						<div class="flex items-center justify-between">
							<span class="font-bold" style="color: {PETRO_COLORS.water}">{activeModelSat.sw}</span>
							<span class="mono-num font-semibold"
								>{fmtNum(readout[activeModelSat.sw] ?? (activeModelSat.sw === 'SWT' ? readout.SW : null), 3)}
								<span class="text-[7px] text-slate-400">v/v</span></span
							>
						</div>
						{#if logBlockingActive && readout[`${activeModelSat.sw}_BLK`] !== null && readout[`${activeModelSat.sw}_BLK`] !== undefined}
							<div class="flex items-center justify-between text-slate-700">
								<span class="font-bold">{activeModelSat.sw}_BLK</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout[`${activeModelSat.sw}_BLK`], 3)}
									<span class="text-[7px]">v/v</span></span
								>
							</div>
						{/if}
						{#if cpiUncertaintyActive}
							{@const swLowHcVal = activeModelSat.basis === 'effective' ? readout.SWE_P90 : readout.SW_P90}
							{@const swHighHcVal = activeModelSat.basis === 'effective' ? readout.SWE_P10 : readout.SW_P10}
							{#if swLowHcVal !== null && swLowHcVal !== undefined && swHighHcVal !== null && swHighHcVal !== undefined}
								<div class="flex items-center justify-between text-indigo-800">
									<span class="font-bold">P90–P10</span>
									<span class="mono-num font-semibold"
										>{fmtNum(swLowHcVal, 3)}–{fmtNum(swHighHcVal, 3)}</span
									>
								</div>
							{/if}
							{#if readout.PAY_PROB !== null && readout.PAY_PROB !== undefined}
								<div class="flex items-center justify-between text-emerald-700">
									<span class="font-bold">P(Pay)</span>
									<span class="mono-num font-semibold"
										>{Math.round(Number(readout.PAY_PROB) * 100)}%</span
									>
								</div>
							{/if}
						{/if}
						{#if (readout.SHF ?? readout.SW_SHF) !== null && (readout.SHF ?? readout.SW_SHF) !== undefined}
							<div class="flex items-center justify-between text-red-700">
								<span class="font-bold">SHF</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.SHF ?? readout.SW_SHF, 3)}</span
								>
							</div>
						{/if}
						{#if showSwChooCurve && readout.SW_CHOO !== null && readout.SW_CHOO !== undefined}
							<div class="flex items-center justify-between text-emerald-700">
								<span class="font-bold">SW_CHOO</span>
								<span class="mono-num font-semibold">{fmtNum(readout.SW_CHOO, 3)}</span>
							</div>
						{/if}
						{#if showSwirrCurve && readout.SWIRR !== null && readout.SWIRR !== undefined}
							<div class="flex items-center justify-between text-amber-700">
								<span class="font-bold">SWIRR</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout.SWIRR, 3)}</span
								>
							</div>
						{/if}
						{#if showSxo && activeSxoMnem && !hasObmHoleSection && readout[activeSxoMnem] !== null && readout[activeSxoMnem] !== undefined}
							<div class="flex items-center justify-between text-violet-700">
								<span class="font-bold">{activeSxoMnem}</span>
								<span class="mono-num font-semibold"
									>{fmtNum(readout[activeSxoMnem], 3)}</span
								>
							</div>
						{/if}
						{#if Number(readout.PAY_FLAGS ?? readout.PAY_FLAG ?? 0) > 0 || currentDepthOverride || currentDepthLithoOverride || Number(readout.BADHOLE ?? 0) >= 0.5 || Number(readout.TIGHT_FLAG ?? 0) >= 0.5}
							<div
								class="mt-0.5 flex flex-wrap items-center gap-1 border-t border-slate-200/80 pt-0.5"
							>
								{#if Number(readout.PAY_FLAGS ?? readout.PAY_FLAG ?? 0) > 0}
									<span
										class="rounded-2xs inline-flex items-center gap-0.5 bg-[#15803D] px-1 py-0 text-[7px] font-bold text-white shadow-2xs"
										title="Net Pay Interval"
									>
										PAY
									</span>
								{/if}
								{#if currentDepthOverride}
									<span
										class="rounded-2xs inline-flex items-center gap-0.5 bg-[#8B5CF6] px-1 py-0 text-[7px] font-bold text-white shadow-2xs"
										title="Manual Saturation Override: {currentDepthOverride.fluidType} ({currentDepthOverride.swtMode})"
									>
										OVR: {currentDepthOverride.fluidType}
									</span>
								{/if}
								{#if currentDepthLithoOverride}
									{#if currentDepthLithoOverride.coalMode === 'flag'}
										<span
											class="rounded-2xs inline-flex items-center gap-0.5 bg-slate-900 px-1 py-0 text-[7px] font-bold text-white shadow-2xs"
											title="Manual Lithology Override: Coal Seam"
										>
											OVR: COAL
										</span>
									{:else if currentDepthLithoOverride.coalMode === 'clear'}
										<span
											class="rounded-2xs inline-flex items-center gap-0.5 bg-slate-500 px-1 py-0 text-[7px] font-bold text-white shadow-2xs"
											title="Manual Lithology Override: Clear Coal"
										>
											OVR: NO_COAL
										</span>
									{/if}
									{#if currentDepthLithoOverride.tightMode === 'flag'}
										<span
											class="rounded-2xs inline-flex items-center gap-0.5 bg-sky-700 px-1 py-0 text-[7px] font-bold text-white shadow-2xs"
											title="Manual Lithology Override: Tight / Cement ({currentDepthLithoOverride.tightMineral ?? 'CALCITE'})"
										>
											OVR: {currentDepthLithoOverride.tightMineral && currentDepthLithoOverride.tightMineral !== 'KEEP'
												? currentDepthLithoOverride.tightMineral
												: 'TIGHT'}
										</span>
									{:else if currentDepthLithoOverride.tightMode === 'clear'}
										<span
											class="rounded-2xs inline-flex items-center gap-0.5 bg-sky-500 px-1 py-0 text-[7px] font-bold text-white shadow-2xs"
											title="Manual Lithology Override: Clear Tight Streak"
										>
											OVR: NO_TIGHT
										</span>
									{/if}
									{#if currentDepthLithoOverride.badholeMode === 'flag'}
										<span
											class="rounded-2xs inline-flex items-center gap-0.5 bg-red-700 px-1 py-0 text-[7px] font-bold text-white shadow-2xs"
											title="Manual Lithology Override: Badhole Interval"
										>
											OVR: BADHOLE
										</span>
									{:else if currentDepthLithoOverride.badholeMode === 'clear'}
										<span
											class="rounded-2xs inline-flex items-center gap-0.5 bg-emerald-600 px-1 py-0 text-[7px] font-bold text-white shadow-2xs"
											title="Manual Lithology Override: Clear Badhole (Good Hole)"
										>
											OVR: GOOD_HOLE
										</span>
									{/if}
								{/if}
								{#if Number(readout.TIGHT_FLAG ?? 0) >= 0.5}
									<span
										class="rounded-2xs bg-sky-700/90 px-1 py-0 text-[7px] font-bold text-white"
										title="Tight / Cement Streak Flagged"
									>
										TIGHT
									</span>
								{/if}
								{#if Number(readout.BADHOLE ?? 0) >= 0.5}
									<span
										class="rounded-2xs bg-red-800/90 px-1 py-0 text-[7px] font-bold text-white"
									>
										BADHOLE
									</span>
								{/if}
							</div>
						{/if}
					</div>

					<!-- Track 9: Mud Gas (Haworth) Fluid Hover Readout -->
					{#if mudGasTrackVisible && trackLayout.mudGas}
						<div
							style="left: {trackLayout.mudGas.left}%; width: {trackLayout.mudGas.width}%;"
							class="absolute {isAbove
								? 'bottom-0'
								: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-orange-300 bg-white/95 px-1 py-1 text-[7.5px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
						>
							<div class="flex items-center justify-between border-b border-orange-200 pb-0.5 font-bold text-orange-800">
								<span>GAS</span>
								{#if mudGasCursorInfo}
									<span
										class="rounded-2xs px-1 py-0 text-[6.5px] font-bold text-white"
										style="background: {mudGasCursorInfo.hcMeta.color}"
									>
										{mudGasCursorInfo.hcMeta.shortLabel}
									</span>
								{/if}
							</div>
							{#if mudGasCursorInfo}
								{#if mudGasCursorInfo.peakName}
									<div class="truncate text-[7px] font-semibold text-slate-700">
										◆ {mudGasCursorInfo.peakName}
									</div>
								{/if}
								<div class="mono-num flex items-center justify-between text-[7px]">
									<span class="text-red-700">Wh</span>
									<span class="font-semibold"
										>{mudGasCursorInfo.wh !== null ? `${mudGasCursorInfo.wh.toFixed(1)}%` : '—'}</span
									>
								</div>
								<div class="mono-num flex items-center justify-between text-[7px]">
									<span class="text-teal-700">Bh</span>
									<span class="font-semibold"
										>{mudGasCursorInfo.bh !== null ? mudGasCursorInfo.bh.toFixed(1) : '—'}</span
									>
								</div>
								{#if mudGasCursorInfo.ch !== null}
									<div class="mono-num flex items-center justify-between text-[7px]">
										<span class="text-purple-700">Ch</span>
										<span class="font-semibold">{mudGasCursorInfo.ch.toFixed(2)}</span>
									</div>
								{/if}
								{#if mudGasCursorInfo.totalGas !== null}
									<div class="mono-num flex items-center justify-between text-[7px] text-slate-600">
										<span>ΣG</span>
										<span>{Math.round(mudGasCursorInfo.totalGas).toLocaleString()}</span>
									</div>
								{/if}
								{#if mudGasCursorInfo.gqr !== null}
									<div
										class="mono-num flex items-center justify-between text-[6.5px] {mudGasCursorInfo.gqFlag === 1
											? 'text-emerald-700'
											: 'font-bold text-amber-700'}"
									>
										<span>GQR</span>
										<span>{mudGasCursorInfo.gqr.toFixed(2)}</span>
									</div>
								{/if}
							{:else}
								<span class="text-[7px] text-slate-400">No show</span>
							{/if}
						</div>
					{/if}

					<!-- Last Track: Bulk Volumes Hover Readout -->
					{#if bulkVolTrackVisible && trackLayout.bulkVol}
						<div
							style="left: {trackLayout.bulkVol.left}%; width: {trackLayout.bulkVol.width}%;"
							class="absolute {isAbove
								? 'bottom-0'
								: 'top-0'} inspection-box flex flex-col gap-0.5 rounded-xs border border-emerald-300 bg-white/95 px-1.5 py-1 text-[7.5px] leading-tight text-slate-900 shadow-md backdrop-blur-sm"
						>
							<div
								class="flex items-center justify-between border-b border-emerald-200 pb-0.5 font-bold text-emerald-900"
							>
								<span>BULK VOL</span>
								{#if bulkVolCursorInfo}
									{#if bulkVolCursorInfo.phase === 'non_reservoir'}
										<span
											class="rounded-2xs bg-slate-200 px-1 py-0 text-[6.5px] font-bold text-slate-700"
											title="Non-reservoir / source-rock / non-pay interval"
											>Non-Res</span
										>
									{:else if bulkVolCursorInfo.isObm}
										<span class="rounded-2xs bg-amber-100 px-1 py-0 text-[6.5px] font-bold text-amber-900"
											>OBM</span
										>
									{:else if !showSxo}
										<span class="rounded-2xs bg-slate-200 px-1 py-0 text-[6.5px] font-bold text-slate-600"
											>Tot HC</span
										>
									{:else if bulkVolCursorInfo.movablePct !== null}
										<span
											class="mono-num rounded-2xs bg-emerald-100 px-1 py-0 text-[6.5px] font-bold text-emerald-800"
											title="Movable fraction of Total HC"
											>{bulkVolCursorInfo.movablePct.toFixed(0)}% mov</span
										>
									{/if}
								{/if}
							</div>
							{#if bulkVolCursorInfo}
								<div class="mono-num flex items-center justify-between">
									<span class="font-semibold text-slate-700">PHIT</span>
									<span class="font-bold">{bulkVolCursorInfo.phit.toFixed(3)}</span>
								</div>
								<div class="mono-num flex items-center justify-between">
									<span class="font-semibold" style="color: {BULK_VOL_COLORS.cbwHex}">CBW</span>
									<span>{bulkVolCursorInfo.cbw.toFixed(3)}</span>
								</div>
								<div class="mono-num flex items-center justify-between">
									<span class="font-semibold text-sky-700">Eff W</span>
									<span>{bulkVolCursorInfo.bvwe.toFixed(3)}</span>
								</div>
								{#if bulkVolCursorInfo.bvwFree !== null}
									<div class="mono-num flex items-center justify-between text-[7px] text-amber-700">
										<span>Free W</span>
										<span>{bulkVolCursorInfo.bvwFree.toFixed(3)}</span>
									</div>
								{/if}
								{#if bulkVolCursorInfo.phase === 'non_reservoir'}
									<div class="mono-num flex items-center justify-between border-t border-slate-200/80 pt-0.5">
										<span
											class="font-semibold"
											style="color: {BULK_VOL_COLORS.nonResHex}"
											title="Apparent PHIT - BVW gap in non-reservoir / organic-shale rock (excluded from pay)"
											>Non-Res Gap</span
										>
										<span class="text-slate-600">{bulkVolCursorInfo.bvhc.toFixed(3)}</span>
									</div>
								{:else if bulkVolCursorInfo.isObm || !showSxo}
									<div class="mono-num flex items-center justify-between border-t border-slate-200/80 pt-0.5">
										<span
											class="font-bold"
											style="color: {bulkVolCursorInfo.phase === 'gas'
												? BULK_VOL_COLORS.movHex.gas
												: bulkVolCursorInfo.phase === 'oil'
													? BULK_VOL_COLORS.movHex.oil
													: BULK_VOL_COLORS.movHex.unconfirmed}"
											>Tot HC</span
										>
										<span class="font-bold">{bulkVolCursorInfo.bvhc.toFixed(3)}</span>
									</div>
								{:else}
									<div class="mono-num flex items-center justify-between border-t border-slate-200/80 pt-0.5">
										<span
											class="font-semibold"
											style="color: {bulkVolCursorInfo.phase === 'gas'
												? BULK_VOL_COLORS.resHex.gas
												: bulkVolCursorInfo.phase === 'oil'
													? BULK_VOL_COLORS.resHex.oil
													: BULK_VOL_COLORS.resHex.unconfirmed}"
											>Res HC</span
										>
										<span>{(bulkVolCursorInfo.bvhRes ?? 0).toFixed(3)}</span>
									</div>
									<div class="mono-num flex items-center justify-between">
										<span
											class="font-bold"
											style="color: {bulkVolCursorInfo.phase === 'gas'
												? BULK_VOL_COLORS.movHex.gas
												: bulkVolCursorInfo.phase === 'oil'
													? BULK_VOL_COLORS.movHex.oil
													: BULK_VOL_COLORS.movHex.unconfirmed}"
											>Mov HC</span
										>
										<span class="font-bold">{(bulkVolCursorInfo.bvhMov ?? 0).toFixed(3)}</span>
									</div>
									{#if bulkVolCursorInfo.mhi !== null}
										<div class="mono-num flex items-center justify-between text-[6.5px] text-slate-500">
											<span>Sw/Sxo</span>
											<span>{bulkVolCursorInfo.mhi.toFixed(2)}</span>
										</div>
									{/if}
								{/if}
							{:else}
								<span class="text-[7px] text-slate-400">No data</span>
							{/if}
						</div>
					{/if}
				</div>
			{/if}
		</div>
	</div>
		</div>
	</div>
		{#if trackScrollState.canScrollRight}
			<div
				aria-hidden="true"
				class="pointer-events-none absolute top-0 right-0 bottom-2 z-20 w-5 bg-gradient-to-l from-slate-900/12 to-transparent"
			></div>
			<button
				type="button"
				onclick={() => scrollTracksBy(260)}
				aria-label="Scroll log tracks right"
				title="More log tracks to the right — click to scroll"
				class="absolute top-2 right-2 z-30 flex items-center gap-1 rounded-full border border-[var(--border-strong)] bg-[var(--bg-chrome)]/90 px-2 py-0.5 text-[10px] font-semibold text-white shadow-md backdrop-blur-xs transition-transform hover:scale-105 hover:bg-[var(--scope-accent)]"
			>
				<span>More tracks</span>
				<span aria-hidden="true">→</span>
			</button>
		{/if}
	</div>

	<!-- Lasso / Interval Selection Toolbar (visible only when interval/depths are selected) -->
	{#if workbench.brushedDepthIndices.size > 0}
		<div
			class="mono-num flex h-7 shrink-0 items-center justify-end border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5 text-[11px] text-[var(--text-secondary)]"
		>
			<div class="flex items-center gap-1">
				{#if workbench.scope === 'single-well'}
					{#if workbench.singleWellStep === 'litho-poro'}
						<select
							value=""
							title="Split brushed depths into contiguous intervals and apply a manual lithology flag override"
							onchange={(e) => {
								const v = e.currentTarget.value;
								e.currentTarget.value = '';
								if (!v) return;
								if (v.startsWith('tight:')) {
									workbench.requestLithoQuickFlag({
										tightMode: 'flag',
										tightMineral: v.slice(6) as any,
										clearSelectionAfter: true
									});
								} else if (v === 'clear-tight') {
									workbench.requestLithoQuickFlag({
										tightMode: 'clear',
										clearSelectionAfter: true
									});
								} else if (v === 'coal') {
									workbench.requestLithoQuickFlag({
										coalMode: 'flag',
										clearSelectionAfter: true
									});
								} else if (v === 'clear-coal') {
									workbench.requestLithoQuickFlag({
										coalMode: 'clear',
										clearSelectionAfter: true
									});
								} else if (v === 'badhole') {
									workbench.requestLithoQuickFlag({
										badholeMode: 'flag',
										clearSelectionAfter: true
									});
								} else if (v === 'clear-badhole') {
									workbench.requestLithoQuickFlag({
										badholeMode: 'clear',
										clearSelectionAfter: true
									});
								}
							}}
							class="h-5 rounded-xs border border-sky-300 bg-white px-1.5 text-[10px] font-semibold text-sky-900 hover:border-sky-500"
						>
							<option value="" disabled>Flag selection ▾</option>
							<option value="tight:CALCITE">💎 Tight: Calcite (VCALC)</option>
							<option value="tight:DOLOMITE">💎 Tight: Dolomite (VDOLO)</option>
							<option value="tight:ANHYDRITE">💎 Tight: Anhydrite (VANHY)</option>
							<option value="tight:ANKERITE">💎 Tight: Ankerite (VANKE)</option>
							<option value="tight:SIDERITE">💎 Tight: Siderite (VSIDE)</option>
							<option value="tight:KEEP">💎 Tight (Keep Litho)</option>
							<option value="coal">⬛ Coal (VCOAL)</option>
							<option value="badhole">🔴 Badhole</option>
							<option value="clear-tight">⚪ Clear Tight</option>
							<option value="clear-coal">⚪ Clear Coal</option>
							<option value="clear-badhole">🟢 Clear Badhole</option>
						</select>
					{/if}
					<label
						class="flex items-center gap-1 rounded-xs border px-1.5 py-0.5 text-[10px] font-medium {workbench.useBrushedCalculationFilter
							? 'border-amber-300 bg-amber-100 text-amber-900'
							: 'border-blue-200 bg-blue-50 text-blue-700'}"
						title="When enabled, calculation results update only the selected rows. Other rows are preserved."
					>
						<input
							type="checkbox"
							bind:checked={workbench.useBrushedCalculationFilter}
							class="h-3 w-3 rounded-sm"
						/>
						Apply to selection
					</label>
				{/if}
				<button
					type="button"
					onclick={() => workbench.setBrushedIndices([])}
					class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[10px] font-medium text-blue-700 hover:bg-blue-100"
				>
					Lasso: {workbench.brushedDepthIndices.size} pts (Clear ×)
				</button>
			</div>
		</div>
	{/if}
</div>

<style>
	@keyframes qpp-arrival-fade {
		0% {
			opacity: 0;
		}
		10% {
			opacity: 1;
		}
		65% {
			opacity: 0.92;
		}
		100% {
			opacity: 0;
		}
	}

	.qpp-arrival-beacon {
		animation: qpp-arrival-fade 1.8s ease-out forwards;
	}
</style>
