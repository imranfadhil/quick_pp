<script lang="ts">
	import { onDestroy, untrack } from 'svelte';
	import { browser } from '$app/environment';
	import { krTestKey, wellData } from '$lib/state/wellData.svelte';
	import {
		projectData,
		normalizeScalMethod,
		scalPlugGroupMask,
		normalizeKrMethod,
		SCAL_METHOD_LABEL,
		SCAL_METHOD_ORDER,
		SCAL_METHOD_SYMBOL,
		type ScalMethod
	} from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import {
		getCurveUnit,
		getRockTypeColor,
		LITHOLOGY_TRACK_SPECS,
		PETRO_COLORS
	} from '$lib/utils/petrophysicsColors';
	import { POROSITY_TRACK_RANGE } from '$lib/utils/trackLayout';
	import { findNearestLogIndex } from '$lib/utils/corePlugMerge';
	import { fmtDepth, fmtNum } from '$lib/utils/formatters';
	import {
		evalPermTransformEquation,
		formatPermFitLabel,
		getFitExtraCoeffs,
		PERM_PREDICTOR_SHORT_LABEL
	} from '$lib/utils/permTransform';
	import {
		applyFluidTypingChrome,
		buildFluidTypingMethodView,
		fluidTypingNotes,
		resolveFluidTypingView,
		type FluidSampleClass
	} from '$lib/utils/fluidTypingViews';
	import {
		crossplotLabel,
		fluidTypingDensityEndpoints,
		nphiRhobAxisRanges,
		nphiRhobCrossover,
		nphiRhobCrossoverLine,
		resolveCrossplot,
		type CrossplotId
	} from '$lib/utils/crossplots';
	import {
		brushSupportFor,
		crossplotAvailability,
		crossplotFamilyGroups,
		familyDefinition,
		familyOf,
		type FamilyId
	} from '$lib/utils/crossplotFamilies';
	import { buildAvailabilityInputs } from '$lib/state/crossplotInputs';
	import CrossplotViewToggle from './CrossplotViewToggle.svelte';
	import {
		BADHOLE_MARKER,
		COAL_MARKER,
		TIGHT_MARKER,
		buildBadholeFlagTrace,
		buildCoalFlagTrace,
		buildTightFlagTrace,
		classifySampleFlag,
		isFlaggedTraceName,
		resolveSampleFlags
	} from '$lib/utils/crossplotFlags';
	import {
		spectralCrossplotPoints,
		spectralPlotNote,
		spectralYAxisRange
	} from '$lib/utils/spectralCrossplot';
	import {
		detectTriaxialCurves,
		listWellZonesForTs,
		resolveRowZoneNames,
		resolveTsVshArray
	} from '$lib/utils/thomasStieberZones';
	import {
		curveDepthSeries,
		enhancedVsRawSeries,
		ENHANCED_CURVE_PAIRS
	} from '$lib/utils/curveDepth';
	import {
		buildEnvCorrQcPlot,
		computeEnvCorrQcSummary,
		ENV_QC_TRACK_FILTERS
	} from '$lib/utils/envCorrQc';
	import {
		buildHcCorrQcPlot,
		computeHcCorrQcSummary,
		resolveBaselineCurve,
		resolveHcQcFiltrate,
		type HcQcParamsInput
	} from '$lib/utils/hcCorrQc';
	import {
		buildRhobReconQcPlot,
		computeRhobReconQcSummary,
		type RhobReconQcParamsInput
	} from '$lib/utils/rhobReconQc';
	import {
		buildImputationQcPlot,
		summarizeImputationQc,
		type ImputationGapWindow
	} from '$lib/utils/imputationQc';
	import MissingDataMatrix from './MissingDataMatrix.svelte';
	import MultiWellConditioningAuditPanel from './MultiWellConditioningAuditPanel.svelte';
	import {
		buildBulkVolumesQcPlot,
		type BulkVolQcColorBy,
		type BulkVolQcSummary,
		type BulkVolQcViewMode
	} from '$lib/utils/bulkVolumesQc';
	import {
		TRACK_HEADER_MARGIN_L,
		TRACK_HEADER_MARGIN_R,
		type TrackHeaderSpec
	} from '$lib/utils/trackHeader';
	import { effectiveHcHydrogenIndex } from '$lib/utils/hcFluid';
	import {
		CARBONATE_M_MODEL_IDS,
		EMPIRICAL_M_MODELS,
		SANDSTONE_M_MODEL_IDS,
		evaluateEmpiricalM,
		isEmpiricalMModel,
		isUnitAContinuousMModel,
		type EmpiricalContinuousMModel
	} from '$lib/utils/continuousM';
	import {
		buildDepthAlignmentQcPlot,
		computeDepthAlignmentQcSummary
	} from '$lib/utils/depthAlignmentQc';
	import { buildTempPressurePlot } from '$lib/utils/tempPressureProfile';
	import {
		applyVshGrTransform,
		gammaEndpoints,
		gammaLabel,
		VSH_GR_TRANSFORM_OPTIONS
	} from '$lib/utils/lithology';
	import {
		buildPermStatsTooltip,
		buildPoroStatsTooltip,
		buildVshStatsTooltip,
		computePermAxisExponents,
		computePermParityStats,
		computePoroAxisRange,
		gradeCcc,
		gradePearsonR,
		gradePermFactor,
		gradePermLogBias,
		gradePermLogRmse,
		gradePoroBias,
		gradePoroRmse,
		gradeR2Parity,
		gradeVshBias,
		gradeVshRmse,
		gradeWithin10Pu,
		gradeWithin2Pu,
		gradeWithinHalfDec,
		gradeWithinOneDec,
		metricToneClass
	} from '$lib/utils/coreParityMetrics';
	import {
		buildPoreThroatInterpolator,
		meanDensityOnGrid,
		unclampedScalSwn,
		poreThroatDistribution,
		resolvePlugLabAndResPc
	} from '$lib/utils/poreThroat';
	import {
		buildBqvDryClayCurve,
		computeCalibrationMedianDepth,
		estimateBqvReferenceRw,
		estimateQvFromSwb,
		estimateTempAndRw,
		fillMissingCurve,
		fitBqvCrossplot,
		fitBqvCrossplotLine,
		fitBqvCrossplotWithFixedIntercept,
		resolveBqvCalibrationIndices,
		resolveFluidSystemWaterAtDepth
	} from '$lib/utils/saturation';
	import { exponentAxisRange } from '$lib/utils/electricalZones';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import {
		calculateWaterLegCalibration,
		resolveDepthToMeters
	} from '$lib/utils/waterLegCalibration';
	import CoreDepthShiftPanel from '$lib/components/workbench/CoreDepthShiftPanel.svelte';
	import VshCalibrationPanel from '$lib/components/workbench/VshCalibrationPanel.svelte';
	import PorosityComparisonCanvas from '$lib/components/workbench/PorosityComparisonCanvas.svelte';
	import PermeabilityComparisonCanvas from '$lib/components/workbench/PermeabilityComparisonCanvas.svelte';
	import PermBucklesCanvas from '$lib/components/workbench/PermBucklesCanvas.svelte';
	import RtExplainabilityCanvas from '$lib/components/workbench/RtExplainabilityCanvas.svelte';
	import MultiWellCoreParityRightPanel from '$lib/components/workbench/MultiWellCoreParityRightPanel.svelte';
	import {
		buildPublicationPlotlySpec,
		decodeSvgDataUrl,
		downloadDataUrl,
		downloadSvgString,
		injectSvgPhysicalDimensions,
		OKABE_ITO_CATEGORICAL,
		OKABE_ITO_EXTENDED,
		pngScaleForFormat,
		QUANTILE_REF_STYLES,
		type PublicationAspectRatio,
		type PublicationExportFormat,
		type PublicationNotationStyle,
		type PublicationPaletteMode,
		type PublicationWellNameStyle
	} from '$lib/utils/crossplotExport';
	import { getJson } from '$lib/api/client';
	import { satCurvesForMethod } from '$lib/utils/satBasis';
	import {
		buildMudGasPlotData,
		computeHaworthGasAnalysis,
		extractCurveUnitsFromHeader
	} from '$lib/utils/mudGas';
	import {
		buildHingleRtTicks,
		computeHingleXMax,
		defaultHingleEndpoints,
		hingleIsoSwRay,
		hingleX,
		type HingleYAxis
	} from '$lib/utils/hingle';

	let plotEl = $state<HTMLDivElement | null>(null);
	let PlotlyLib: any = $state(null);
	let eventsBound = $state(false);

	// Generic Publication SVG / high-DPI PNG export state for single-panel Plotly crossplots
	let showPubExportPopover = $state<boolean>(false);
	let pubExporting = $state<boolean>(false);
	let pubExportError = $state<string | null>(null);
	let pubFormat = $state<PublicationExportFormat>('svg');
	let pubWidthMm = $state<number>(170);
	let pubAspect = $state<PublicationAspectRatio>('match');
	let pubNotation = $state<PublicationNotationStyle>('publication');
	let pubWellStyle = $state<PublicationWellNameStyle>('ukcs');
	let pubPaletteMode = $state<PublicationPaletteMode>('colorblind');
	let pubShowLegend = $state<boolean>(true);

	async function exportCrossplotPublicationFigure() {
		if (!browser || !PlotlyLib || !plotEl || !canExportPlotlySvg) return;
		const srcData = (plotEl as any).data;
		const srcLayout = (plotEl as any).layout;
		if (!Array.isArray(srcData) || srcData.length === 0) {
			pubExportError = 'No rendered plot data to export.';
			return;
		}
		const viewportAspect =
			plotEl.clientWidth > 0 && plotEl.clientHeight > 0
				? plotEl.clientWidth / plotEl.clientHeight
				: null;
		pubExporting = true;
		pubExportError = null;
		const tmpDiv = document.createElement('div');
		tmpDiv.style.position = 'fixed';
		tmpDiv.style.left = '-10000px';
		tmpDiv.style.top = '-10000px';
		tmpDiv.style.visibility = 'hidden';
		document.body.appendChild(tmpDiv);
		try {
			const spec = buildPublicationPlotlySpec(srcData, srcLayout || {}, {
				widthMm: pubWidthMm,
				aspectRatio: pubAspect,
				viewportAspect,
				notationStyle: pubNotation,
				wellNameStyle: pubWellStyle,
				paletteMode: pubPaletteMode,
				showLegend: pubShowLegend
			});
			await PlotlyLib.newPlot(tmpDiv, spec.data, spec.layout, {
				staticPlot: true,
				displayModeBar: false,
				responsive: false
			});
			const scopeSlug =
				workbench.scope === 'single-well'
					? workbench.wellId || 'well'
					: projectData.summary?.name || `project_${workbench.projectId || 'field'}`;
			const cleanSlug = `${scopeSlug}_${effectiveMode || 'crossplot'}`.replace(
				/[^a-zA-Z0-9_-]+/g,
				'_'
			);
			if (pubFormat === 'svg') {
				const dataUrl: string = await PlotlyLib.toImage(tmpDiv, {
					format: 'svg',
					width: spec.widthPx,
					height: spec.heightPx
				});
				const svgRaw = decodeSvgDataUrl(dataUrl);
				const svgSized = injectSvgPhysicalDimensions(
					svgRaw,
					pubWidthMm,
					spec.heightMm,
					spec.widthPx,
					spec.heightPx
				);
				downloadSvgString(`${cleanSlug}.svg`, svgSized);
			} else {
				const scale = pngScaleForFormat(pubFormat);
				const dpiTag = pubFormat === 'png-600' ? '600dpi' : '300dpi';
				const pngUrl: string = await PlotlyLib.toImage(tmpDiv, {
					format: 'png',
					width: spec.widthPx,
					height: spec.heightPx,
					scale
				});
				downloadDataUrl(`${cleanSlug}_${dpiTag}.png`, pngUrl);
			}
			showPubExportPopover = false;
		} catch (e: any) {
			pubExportError = e?.message || 'Failed to export publication figure';
		} finally {
			try {
				PlotlyLib.purge(tmpDiv);
			} catch {
				// ignore
			}
			tmpDiv.remove();
			pubExporting = false;
		}
	}

	// Active draggable endpoint on NPHI-RHOB or Thomas-Stieber plot
	let activeEndpointKey = $state<'sand' | 'silt' | 'clay' | 'calc' | 'dolo' | 'ts-sand' | 'ts-shale' | null>(null);

	// SHF crossplot sub-view ('height_profile' = Sw vs HAFWL; 'scal_fit' = SCAL/Pseudo-J fits; 'fwl_diag' = FWL sensitivity & well tilt)
	let shfView = $state<'scal_fit' | 'height_profile' | 'fwl_diag'>('height_profile');
	let shfLogScale = $state<boolean>(false);
	let swirrLogY = $state<boolean>(false);
	// Pickett / Hingle sub-view and Hingle Y-axis / matrix intercept overrides
	let pickettView = $state<'pickett' | 'hingle'>('pickett');
	let showTsStructuralGrid = $state(true);
	let plotResizeTick = $state(0);

	const TS_ZONE_PALETTE = OKABE_ITO_CATEGORICAL;
	let hingleYAxis = $state<HingleYAxis>('PHIT');
	let hingleRhoMaOverride = $state<number | null>(null);
	let hingleDtMaOverride = $state<number | null>(null);
	// Bulk Volumes QC sub-view controls (Buckles + Sxo Mobility / OBM Zonal Breakdown)
	let bulkVolQcViewMode = $state<BulkVolQcViewMode>('dual');
	let bulkVolQcColorBy = $state<BulkVolQcColorBy>('phase');
	let bulkVolQcBasis = $state<'auto' | 'total' | 'effective'>('auto');
	// Mud/fluid system for the M-N plot: freshwater (WBM) vs saltwater mud.
	// Drives the fluid endpoints (DT_fluid, rho_fluid) used to auto-calculate M and N.
	let mnMudType = $state<'fresh' | 'salt'>('fresh');
	let showCoreShiftDrawer = $state<boolean>(false);
	let corePoroZoom = $state<boolean>(false);
	let showVshCalibDrawer = $state<boolean>(false);
	let emptyPlotMessage = $state<string | null>(null);

	const SW_COMP_MARGIN_L = TRACK_HEADER_MARGIN_L;
	const SW_COMP_MARGIN_R = TRACK_HEADER_MARGIN_R;
	const SW_COMP_DOMAINS = {
		res: [0.0, 0.14] as [number, number],
		m: [0.16, 0.26] as [number, number],
		n: [0.285, 0.385] as [number, number],
		poro: [0.41, 0.54] as [number, number],
		qv: [0.565, 0.665] as [number, number],
		vsh: [0.69, 0.775] as [number, number],
		sw: [0.8, 1.0] as [number, number]
	};

	type SwCompHeaderTrack = TrackHeaderSpec;

	let swCompHeaderTracks = $state<SwCompHeaderTrack[]>([]);
	let swCompHiddenTraces = $state<Record<string, boolean>>({});
	let swCompBasisMode = $state<'native' | 'total' | 'effective'>('native');
	let imputationQcZoomResetRev = $state(0);

	function toggleSwCompTrace(traceName: string) {
		const nextHidden = !swCompHiddenTraces[traceName];
		swCompHiddenTraces = { ...swCompHiddenTraces, [traceName]: nextHidden };
		if (!PlotlyLib || !plotEl) return;
		const data: any[] = (plotEl as any)?.data ?? [];
		const indicesToUpdate: number[] = [];
		for (let i = 0; i < data.length; i++) {
			if (data[i]?.name === traceName) indicesToUpdate.push(i);
		}
		if (indicesToUpdate.length > 0) {
			void PlotlyLib.restyle(
				plotEl,
				{ visible: nextHidden ? 'legendonly' : true },
				indicesToUpdate
			);
		}
	}
	let spectralReferences = $state<Record<string, { POTA: number; THOR: number; PEF: number }>>(
		{}
	);
	let spectralReferenceError = $state<string | null>(null);

	$effect(() => {
		const projectId = workbench.projectId;
		if (!browser || !projectId) return;
		let cancelled = false;
		spectralReferenceError = null;
		getJson<Record<string, { POTA: number; THOR: number; PEF: number }>>(
			`/quick_pp/workspace/projects/${encodeURIComponent(projectId)}/spectral_mineral_references`
		)
			.then((data) => {
				if (!cancelled) spectralReferences = data;
			})
			.catch((error: unknown) => {
				if (!cancelled)
					spectralReferenceError = error instanceof Error ? error.message : String(error);
			});
		return () => {
			cancelled = true;
		};
	});

	let effectiveMode = $derived(workbench.effectiveCrossplot);

	let tsXplotZones = $derived(
		effectiveMode === 'thomas-stieber' || effectiveMode === 'klein-anisotropy'
			? listWellZonesForTs(wellData.curves, wellData.tops, wellData.visibleIndices)
			: []
	);
	let tsXplotActiveZone = $derived.by(() => {
		if (workbench.tsParams.mode !== 'by_zone' || tsXplotZones.length === 0) return null;
		const az = workbench.tsParams.activeZone;
		if (az && tsXplotZones.includes(az)) return az;
		return tsXplotZones[0] ?? null;
	});
	let tsXplotLiveQc = $derived.by(() => {
		if (effectiveMode !== 'thomas-stieber') return null;
		const phitArr = wellData.curves['PHIT'] ?? [];
		const vshTsArr = wellData.curves['VSH_TS'];
		const vclayArr = resolveTsVshArray(
			wellData.curves,
			workbench.tsParams.vshSource,
			workbench.tsParams.vclayShaleEndpoint
		);
		const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
		const focusZone = tsXplotActiveZone;
		const rowZones = focusZone ? resolveRowZoneNames(wellData.curves, wellData.tops) : null;
		const zEntry = focusZone ? workbench.tsParams.zoneParams[focusZone] : null;
		const phiSd = zEntry?.drySandPoro ?? workbench.tsParams.drySandPoro;
		const phiSh = zEntry?.dryShalePoro ?? workbench.tsParams.dryShalePoro;
		let total = 0;
		let oob = 0;
		for (const idx of wellData.visibleIndices) {
			if (focusZone && rowZones && rowZones[idx] !== focusZone) continue;
			const flag = classifySampleFlag(sampleFlags, idx);
			if (flag === 'coal' || flag === 'tight' || flag === 'badhole') continue;
			const phi = phitArr[idx];
			let vsh = vshTsArr ? vshTsArr[idx] : Number.NaN;
			if (!Number.isFinite(vsh)) {
				const vc = vclayArr[idx];
				if (Number.isFinite(vc)) vsh = Math.min(1, Math.max(0, vc));
			}
			if (!Number.isFinite(phi) || !Number.isFinite(vsh)) continue;
			total++;
			const vshC = Math.min(1, Math.max(0, vsh));
			const phiLow = vshC <= phiSd ? phiSd - vshC * (1 - phiSh) : vshC * phiSh;
			const phiHigh =
				vshC <= 1 - phiSd
					? phiSd + vshC * phiSh
					: phiSh + (1 - vshC) * (1 - phiSh);
			if (phi < phiLow - 1e-6 || phi > phiHigh + 1e-6) oob++;
		}
		return {
			total,
			oobPct: total > 0 ? Number(((100 * oob) / total).toFixed(1)) : 0,
			disabled: Boolean(focusZone && zEntry && !zEntry.enabled)
		};
	});

	function stepTsXplotZone(delta: number) {
		if (tsXplotZones.length === 0) return;
		const curIdx = tsXplotActiveZone ? tsXplotZones.indexOf(tsXplotActiveZone) : 0;
		const nextIdx = (curIdx + delta + tsXplotZones.length) % tsXplotZones.length;
		workbench.tsParams.activeZone = tsXplotZones[nextIdx];
	}

	// Auto-focus active zone on TS crossplot when brushing rows that lie inside a single zone
	$effect(() => {
		if (effectiveMode !== 'thomas-stieber' || workbench.tsParams.mode !== 'by_zone') return;
		const brushed = workbench.brushedDepthIndices;
		if (brushed.size === 0 || tsXplotZones.length === 0) return;
		const rowZones = resolveRowZoneNames(wellData.curves, wellData.tops);
		const zonesHit = new Set<string>();
		for (const idx of brushed) {
			const z = rowZones[idx];
			if (z) zonesHit.add(z);
			if (zonesHit.size > 1) return;
		}
		if (zonesHit.size === 1) {
			const singleZone = Array.from(zonesHit)[0];
			if (tsXplotZones.includes(singleZone) && workbench.tsParams.activeZone !== singleZone) {
				workbench.tsParams.activeZone = singleZone;
			}
		}
	});
	let isRtExplainView = $derived(
		effectiveMode === 'phi-k' &&
			workbench.scope === 'multi-well' &&
			(workbench.multiWellStep === 'rock-typing' || workbench.multiWellStep === 'rt-classifier') &&
			projectData.rockTypingPlotView === 'explain'
	);
	let canExportPlotlySvg = $derived(
		effectiveMode !== null &&
			effectiveMode !== 'porosity-comparison' &&
			effectiveMode !== 'permeability-comparison' &&
			effectiveMode !== 'perm-buckles' &&
			effectiveMode !== 'mw-core-parity' &&
			effectiveMode !== 'mw-missing-matrix' &&
			effectiveMode !== 'mw-conditioning-audit' &&
			!(effectiveMode === 'imputation-qc' && workbench.imputationQcViewMode === 'matrix') &&
			!isRtExplainView
	);
	let autoMode = $derived(resolveCrossplot(workbench.crossplotContext, 'auto'));
	let plotGroups = $derived(crossplotFamilyGroups(workbench.crossplotContext));
	let availabilityInputs = $derived(buildAvailabilityInputs());
	let selectedFamilyValue = $derived(
		workbench.crossplotTemplateOverride === 'auto' ? 'auto' : (workbench.effectiveFamily ?? 'auto')
	);

	function viewAvailable(id: CrossplotId) {
		return crossplotAvailability(id, availabilityInputs).available;
	}

	/** Why a family has no usable view, or null when at least one view is available. */
	function familyUnavailableReason(views: readonly CrossplotId[]): string | null {
		const results = views.map((view) => crossplotAvailability(view, availabilityInputs));
		if (results.some((result) => result.available)) return null;
		return Array.from(new Set(results.flatMap((result) => result.missing))).join(', ');
	}

	function onFamilyChange(event: Event) {
		const value = (event.currentTarget as HTMLSelectElement).value;
		if (value === 'auto') workbench.crossplotTemplateOverride = 'auto';
		else workbench.selectCrossplotFamily(value as FamilyId, viewAvailable);
	}

	/** Whether the active view shows and accepts brushing (see `VIEW_META.brush`). */
	let brushSupport = $derived(
		effectiveMode ? brushSupportFor(effectiveMode, workbench.scope) : 'none'
	);

	function onPaneKeydown(event: KeyboardEvent) {
		if (event.key !== 'Escape' || workbench.brushedDepthIndices.size === 0) return;
		const target = event.target as HTMLElement | null;
		if (target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)) return;
		workbench.setBrushedIndices([]);
	}

	let autoLabel = $derived.by(() => {
		if (!autoMode) return 'No recommended plot';
		const family = familyOf(autoMode, workbench.scope);
		return family
			? `${familyDefinition(family).label} · ${plotLabel(autoMode)}`
			: plotLabel(autoMode);
	});
	let spectralNote = $derived.by(() => {
		if (effectiveMode !== 'th-k' && effectiveMode !== 'pef-k' && effectiveMode !== 'pef-th-k')
			return null;
		const points = spectralCrossplotPoints(
			effectiveMode,
			{
				...wellData.curves,
				POTA: wellData.curves[workbench.lithoParams.potassiumCurve] ?? [],
				THOR: wellData.curves[workbench.lithoParams.thoriumCurve] ?? []
			},
			wellData.visibleIndices
		);
		return spectralPlotNote(effectiveMode, points.y);
	});

	function plotLabel(id: NonNullable<typeof effectiveMode>) {
		return crossplotLabel(id, workbench.scope === 'multi-well' ? projectData.drtMethod : 'fzi');
	}

	function getEmptyPlotMessage(mode: typeof effectiveMode, traces: any[]): string | null {
		const hasTrace = (matches: (name: string) => boolean) =>
			traces.some(
				(trace) =>
					matches(String(trace.name ?? '')) &&
					(Array.isArray(trace.x)
						? trace.x.length > 0
						: Array.isArray(trace.y) && trace.y.length > 0)
			);
		switch (mode) {
			case 'depth-alignment-qc':
				return traces.length > 0
					? null
					: 'Need at least two overlapping curves (≥ 20 samples) in the active interval to evaluate depth alignment.';
			case 'env-corr-qc':
				return traces.length > 0
					? null
					: 'No borehole or sensor log curves available in the current depth and zone selection.';
			case 'rhob-recon-qc':
				return traces.length > 0
					? null
					: 'No RHOB log curve available in the current depth and zone selection.';
			case 'imputation-qc':
				return null;
			case 'hc-corr-qc':
				return traces.length > 0
					? null
					: 'No NPHI and RHOB log curves available in the current depth and zone selection.';
			case 'temp-pressure':
				return traces.length > 0
					? null
					: 'No depth or well log interval available in the current selection.';
			case 'enhanced-vs-raw':
				return traces.some((trace) =>
					trace.x?.some((value: number | null) => value !== null)
				)
					? null
					: 'No resolution-enhanced curves found. Run Raw Log Resolution Enhancement in Data & QAQC first.';
			case 'curve-depth':
				return traces.some((trace) =>
					trace.x?.some((value: number | null) => value !== null)
				)
					? null
					: 'No curve values in the current depth and zone selection.';
			case 'histogram':
				return hasTrace(() => true)
					? null
					: 'No values for the selected curve. Select a populated curve or adjust the depth and zone filters.';
			case 'mw-distribution':
				return projectData.multiWellQaqcResult?.plot_data?.well_names?.length
					? null
					: 'No multi-well distribution data. Load wells and run Data & QAQC.';
			case 'nphi-rhob':
				return hasTrace((name) => name.startsWith('Log Data') || isFlaggedTraceName(name))
					? null
					: 'No paired NPHI and RHOB values in the current selection. Load the curves or adjust the filters.';
			case 'rhob-pef':
				return hasTrace(
					(name) =>
						name.startsWith('Log Data') ||
						name.startsWith('Barite / High PEF') ||
						isFlaggedTraceName(name)
				)
					? null
					: 'No paired PEF and RHOB values in the current selection. Load a PEF curve or switch to NPHI–RHOB.';
			case 'mn-plot':
				return hasTrace((name) => name === 'Log Data (M-N)' || isFlaggedTraceName(name))
					? null
					: 'No paired NPHI and RHOB values in the current selection. M-N auto-calculates from RHOB, NPHI and sonic (DTC); load the curves or adjust the filters.';
			case 'thomas-stieber':
				return hasTrace(
					(name) =>
						name.startsWith('Log Data') ||
						name.includes('(GR)') ||
						name.includes('(log10 Rt)') ||
						isFlaggedTraceName(name) ||
						workbench.tsParams.xplotColorBy === 'zone'
				)
					? null
					: 'No paired porosity and shale-volume values in the current selection. Calculate them or adjust the filters.';
			case 'klein-anisotropy':
				return hasTrace(
					(name) =>
						name.includes('Measured') ||
						name.includes('Modeled') ||
						isFlaggedTraceName(name)
				)
					? null
					: 'No triaxial RV/RH curves or Thomas-Stieber laminated outputs available in the current selection. Run Thomas-Stieber or load triaxial RV/RH logs.';
			case 'pickett':
				return hasTrace(
					(name) =>
						name === 'Pickett (Rt vs Φ)' ||
						name.startsWith('Hingle (') ||
						isFlaggedTraceName(name)
				)
					? null
					: 'No valid RT and PHIT pairs in the current selection. Load or calculate the curves, or adjust the filters.';
			case 'fluid-typing':
				return hasTrace(
					(name) =>
						name?.includes('Pay') ||
						name?.includes('Leg') ||
						name?.includes('Non-Pay') ||
						isFlaggedTraceName(name)
				)
					? null
					: 'No valid samples for this fluid-typing view in the current selection. Ensure the required logs are loaded and saturation is run.';
			case 'bulk-vol-qc':
				return hasTrace((name) => !name?.startsWith('BVW=') && name !== 'Sxo = Sw (1:1)' && name !== 'MHI = 0.7' && !name?.startsWith('Poupon'))
					? null
					: 'No valid PHIT and SWT/SWE samples in the current selection. Run Porosity and Saturation first.';
			case 'mud-gas':
				return hasTrace(() => true)
					? null
					: 'No mud-gas log curves (C1–C3) or ancillary mud-gas peaks in the current selection. Import a mud-gas LAS/CSV log or enter PDF gas peaks under Ancillary → Mud Gas.';
			case 'bqv':
				return hasTrace(
					(name) =>
						name === 'Log samples' ||
						name === 'Other visible samples' ||
						isFlaggedTraceName(name)
				)
					? null
					: 'No valid RT, porosity and shale-volume samples in the current selection. Check the curves and filters.';
			case 'sw-comparison':
				return hasTrace(() => true)
					? null
					: 'No saturation or shale-volume data in the current selection. Calculate the curves or adjust the filters.';
			case 'water-leg-m':
				return hasTrace((name) => name === 'Water-leg samples' || isFlaggedTraceName(name))
					? null
					: 'No valid water-leg samples in the selected interval. Select a 100% water zone or adjust the depth filter.';
			case 'toc-tracks':
				return hasTrace(() => true)
					? null
					: 'No source rock or log data in the current selection. Run Source Rock (TOC) or adjust the filters.';
			case 'core-qc':
				return wellData.coreComparison.rows.length
					? null
					: 'No matched core and log data in the current selection. Load core samples and calculate porosity or permeability.';
			case 'perm-parity':
				if (!projectData.permTransformResult)
					return 'No permeability transform yet. Fit the porosity–permeability transform in the Perm Transform step first.';
				return permParitySummary && permParitySummary.count > 0
					? null
					: 'No paired core permeability (CPERM) and PERM_TRANS samples in the current selection. Load core permeability, fit the transform, then check the well, zone and depth filters.';
			case 'vsh-qc':
				return wellData.vshComparison.rows.length
					? null
					: 'No Vsh calibration data in the current selection. Check GR, NPHI and RHOB curves and filters.';
			case 'th-k':
			case 'pef-k':
			case 'pef-th-k':
				return hasTrace((name) => name === 'Spectral log samples' || isFlaggedTraceName(name))
					? null
					: 'No valid paired spectral log values in the selection. Check POTA (%), THOR (ppm), PEF and the depth filters; Th/K requires positive K and Th.';
			case 'grain-density':
				return hasTrace((name) => name === 'Core grain density')
					? null
					: 'No core grain density (CGD) paired with a GR/CGR driver in the selection. Add grain density in Well & Ancillary → RCA and check the driver log.';
			case 'shf':
				if (workbench.scope === 'multi-well' && shfView === 'fwl_diag') {
					return traces.length > 0
						? null
						: 'Run "Optimize FWL & Contacts" in the left panel to view the FWL sensitivity loss curve and per-well tilt diagnostics.';
				}
				return null;
			default:
				return null;
		}
	}

	/**
	 * Core-parity calibration for the multi-well Perm Transform step: pairs measured core
	 * permeability (CPERM) against the transformed PERM_TRANS curve, honouring the active
	 * well / zone / depth filters. Returns per-rock-type point groups plus log10 fit statistics.
	 */
	function computePermParity() {
		const ptRes = projectData.permTransformResult;
		if (!ptRes) return null;
		const allowedWells =
			projectData.wells.length > 0 &&
			projectData.selectedWellNames.length < projectData.wells.length
				? new Set(projectData.selectedWellNames)
				: null;
		const allowedZones =
			workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
		const minD = workbench.depthFilter?.min ?? -Infinity;
		const maxD = workbench.depthFilter?.max ?? Infinity;
		const ptZones = ptRes.zones as (string | null)[] | undefined;
		// The parity x-axis is always the measured core permeability (CPERM), independent
		// of the fitting data source, so the transform is validated against real core.
		const permLbl = 'CPERM';
		const predLbl = 'PERM_TRANS';
		const corePerm = ptRes.perm_core ?? [];
		const hasCorePerm = corePerm.some(
			(v) => typeof v === 'number' && Number.isFinite(v) && v > 0
		);
		// Legacy payloads (before the raw core curves were returned) only carry the fitting
		// series, which is measured core solely when the transform was fitted on core data.
		// Never fall back to the log PERM series here: that would plot calculated log
		// permeability under a measured-core axis label.
		const coreFallback = ptRes.data_source === 'core' ? ptRes.perm : null;

		const grouped = new Map<
			number,
			{ x: number[]; y: number[]; wells: string[]; depths: number[] }
		>();
		const allX: number[] = [];
		const allY: number[] = [];

		for (let i = 0; i < ptRes.phit.length; i++) {
			const wn = ptRes.well_names[i];
			if (allowedWells && !allowedWells.has(wn)) continue;
			const d = ptRes.depths?.[i];
			if (typeof d === 'number' && (d < minD || d > maxD)) continue;
			if (allowedZones && ptZones && (!ptZones[i] || !allowedZones.has(String(ptZones[i]))))
				continue;
			// Prefer the raw measured core K; fall back to the fitting-series K only when the
			// payload carries no core curve at all and the transform was fitted on core data.
			const kCoreRaw = hasCorePerm ? corePerm[i] : coreFallback?.[i];
			const kCore = typeof kCoreRaw === 'number' && Number.isFinite(kCoreRaw) ? kCoreRaw : null;
			const kPredRaw = ptRes.perm_pred?.[i];
			if (kCore === null || kCore <= 0) continue;
			if (typeof kPredRaw !== 'number' || !Number.isFinite(kPredRaw) || kPredRaw <= 0)
				continue;
			const kPred = kPredRaw;
			const rfRaw = ptRes.rock_flags[i];
			const rf =
				rfRaw !== null && rfRaw !== undefined && Number.isFinite(Number(rfRaw))
					? Number(rfRaw)
					: 0;
			if (!grouped.has(rf)) grouped.set(rf, { x: [], y: [], wells: [], depths: [] });
			const g = grouped.get(rf)!;
			g.x.push(kCore);
			g.y.push(kPred);
			g.wells.push(wn);
			g.depths.push(typeof d === 'number' ? d : NaN);
			allX.push(kCore);
			allY.push(kPred);
		}

		const stats = computePermParityStats(
			allX.map((core, i) => ({ core, pred: allY[i] }))
		);
		const fitSlope = stats.count >= 2 ? stats.slope : null;
		const fitIntercept = stats.count >= 2 ? stats.intercept : null;

		return {
			grouped,
			allX,
			allY,
			permLbl,
			predLbl,
			fitSlope,
			fitIntercept,
			stats,
			r2: stats.r2,
			ccc: stats.ccc,
			pearsonR: stats.pearson_r,
			rmse: stats.log10_rmse,
			mae: stats.log10_mae,
			bias: stats.log10_bias,
			factorError: stats.factor_error,
			withinHalfPct: stats.within_half_dec_pct,
			withinOnePct: stats.within_one_dec_pct,
			count: stats.count
		};
	}

	let permParitySummary = $derived.by(() =>
		effectiveMode === 'perm-parity' ? computePermParity() : null
	);

	let bqvPlotData = $derived.by(() => {
		const visibleIndices = wellData.visibleIndices;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const tsPhit = wellData.curves['PHIT_SAND'];
		const useTs =
			workbench.lithoParams.model !== 'vsh_bulk' &&
			workbench.tsParams.useInSaturation &&
			Boolean(tsPhit?.some((value) => Number.isFinite(value)));
		const rawRt = wellData.curves['RT'] ?? [];
		const rawPhi = wellData.curves['PHIT'] ?? [];
		const rtArr = useTs ? fillMissingCurve(wellData.curves['RSAND_TS'], rawRt) : rawRt;
		const phiArr = useTs ? fillMissingCurve(tsPhit, rawPhi) : rawPhi;
		const dryClay = buildBqvDryClayCurve({
			vclay: wellData.curves['VCLAY'],
			vshale: wellData.curves['VSHALE'],
			phit: phiArr,
			useTs,
			vshDis: wellData.curves['VSH_DIS'],
			vshLam: wellData.curves['VSH_LAM'],
			phitSh: wellData.curves['PHIT_SH']
		});
		const vclKey = dryClay.label;
		const vclArr = dryClay.values;
		const rtKey = useTs && wellData.curves['RSAND_TS'] !== undefined ? 'RSAND_TS' : 'RT';
		const phiKey = useTs && tsPhit !== undefined ? 'PHIT_SAND' : 'PHIT';
		const params = workbench.saturationParams;
		const m = params.m;
		const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
		const allRawFit = fitBqvCrossplot(rtArr, phiArr, vclArr, dept, visibleIndices, m);
		const normalPoints = [];
		const coalPoints = [];
		const badholePoints = [];
		for (const pt of allRawFit.points) {
			const flag = classifySampleFlag(sampleFlags, pt.index);
			if (flag === 'coal') coalPoints.push(pt);
			else if (flag === 'badhole') badholePoints.push(pt);
			else normalPoints.push(pt);
		}
		const allFit = { ...allRawFit, points: normalPoints };
		const selection = resolveBqvCalibrationIndices(visibleIndices, {
			mode: params.bqvIntervalMode ?? 'selection',
			brushedIndices: workbench.brushedDepthIndices,
			pinnedIndices: params.bqvPinnedIndices,
			selectedZone: params.bqvSelectedZone,
			topDepthM: resolveDepthToMeters(params.bqvTopDepth, depthDisplay.unit, dept),
			bottomDepthM: resolveDepthToMeters(params.bqvBottomDepth, depthDisplay.unit, dept),
			depths: dept,
			resolveZoneAtDepth: (d: number) => wellData.resolveZoneAtDepth(d),
			fwlM: params.fwl > 0 ? params.fwl : null,
			belowFwlOnly: params.bqvBelowFwlOnly ?? true
		});
		const selectedFit = fitBqvCrossplot(
			rtArr,
			phiArr,
			vclArr,
			dept,
			selection.indices,
			m,
			sampleFlags
		);
		const defaultReferenceDepth = visibleIndices.reduce(
			(maxDepth, index) =>
				Number.isFinite(dept[index]) ? Math.max(maxDepth, dept[index]) : maxDepth,
			wellData.depthRange.max
		);
		const referenceDepth =
			params.bqvReferenceDepth ??
			computeCalibrationMedianDepth(selection.indices, dept, defaultReferenceDepth);
		const tvd = wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? dept;
		const fallbackTvd = wellData.curves['DEPTH'] ?? dept;
		const tempCurveForBqv =
			(workbench.envCorrParams.useEnvCorrected ? wellData.curves['ENV_TEMP_C'] : undefined) ??
			wellData.curves['TEMP_C'] ??
			wellData.curves['TEMP'];
		const referenceRw = estimateBqvReferenceRw(
			params,
			dept,
			tvd,
			fallbackTvd,
			visibleIndices,
			referenceDepth,
			{
				tops: wellData.tops,
				fluidSystems: projectData.fluidSystems,
				useFluidSystems: params.useFluidSystems ?? true,
				tempCurve: tempCurveForBqv
			}
		);
		const anchoredAutoFit = fitBqvCrossplotWithFixedIntercept(
			selectedFit.points,
			params.a > 0 && referenceRw.rw > 0 ? 1 / (params.a * referenceRw.rw) : Number.NaN
		);
		const fit =
			params.bqvFitMode === 'manual'
				? fitBqvCrossplotLine(
						selectedFit.points,
						params.bqvManualSlope,
						params.bqvManualIntercept
					)
				: anchoredAutoFit;
		return {
			allFit,
			coalPoints,
			badholePoints,
			fit,
			selection,
			rtKey,
			phiKey,
			vclKey,
			m,
			referenceRw
		};
	});

	let bqvPlotSummary = $derived.by(() => {
		const points = bqvPlotData.fit.points;
		const depths = points.map((point) => point.depth);
		return {
			visibleCount: bqvPlotData.allFit.points.length,
			coalCount: bqvPlotData.coalPoints.length,
			badholeCount: bqvPlotData.badholePoints.length,
			fitCount: points.length,
			minDepth: depths.length > 0 ? Math.min(...depths) : null,
			maxDepth: depths.length > 0 ? Math.max(...depths) : null,
			hasSelection: workbench.brushedDepthIndices.size > 0,
			selectionSource: bqvPlotData.selection.source,
			selectionLabel: bqvPlotData.selection.label,
			fit: bqvPlotData.fit,
			mode: workbench.saturationParams.bqvFitMode,
			rw: bqvPlotData.referenceRw.rw,
			effectiveBqv:
				bqvPlotData.fit.slope === null
					? null
					: bqvPlotData.fit.slope * workbench.saturationParams.a
		};
	});

	function pinBqvSelectionFromPlot() {
		if (workbench.brushedDepthIndices.size === 0) return;
		const visibleBrushed = wellData.visibleIndices.filter((idx) =>
			workbench.brushedDepthIndices.has(idx)
		);
		if (visibleBrushed.length === 0) return;
		workbench.saturationParams.bqvPinnedIndices = visibleBrushed;
		workbench.saturationParams.bqvIntervalMode = 'selection';
		workbench.setBrushedIndices([]);
	}

	/** Gamma-log fallback order used when no multi-log driver is selected. */
	const GD_GAMMA_FALLBACKS = ['CGR', 'SGR', 'GR', 'GAMMA'];

	/**
	 * Drivers offered on the grain-density crossplot X axis: the calibrated multi-log drivers,
	 * the single driver, gamma fallbacks, and any other candidate log present in the well.
	 */
	const gdPlotDriverOptions = $derived.by(() => {
		const sp = workbench.scalParams;
		const result: string[] = [];
		const add = (name: string | null | undefined) => {
			if (!name) return;
			const hit = Object.keys(wellData.curves).find(
				(c) => c.toUpperCase() === String(name).toUpperCase()
			);
			if (hit && !result.some((c) => c.toUpperCase() === hit.toUpperCase())) result.push(hit);
		};
		(sp.gd_driver_cols ?? []).forEach(add);
		add(sp.gd_driver_col);
		GD_GAMMA_FALLBACKS.forEach(add);
		Object.keys(wellData.curves)
			.filter((c) =>
				/^(CGR|SGR|GR|GAMMA|RHOB|NPHI|M_LITH|N_LITH|AI|DPHI|VSH|DTC|DTS)$/i.test(c)
			)
			.forEach(add);
		return result;
	});

	const MW_PALETTE = OKABE_ITO_EXTENDED;

	$effect(() => {
		if (!browser) return;
		import('plotly.js-dist-min').then((mod) => {
			PlotlyLib = mod.default || mod;
		});
	});

	$effect(() => {
		if (!browser || !plotEl) return;
		let rafId = 0;
		let settleTimer: ReturnType<typeof setTimeout> | null = null;
		let lastW = Math.round(plotEl.clientWidth);
		let lastH = Math.round(plotEl.clientHeight);
		const ro = new ResizeObserver(() => {
			cancelAnimationFrame(rafId);
			rafId = requestAnimationFrame(() => {
				if (PlotlyLib && plotEl && (plotEl as any)._fullLayout) {
					PlotlyLib.Plots.resize(plotEl);
				}
			});
			const w = Math.round(plotEl?.clientWidth ?? 0);
			const h = Math.round(plotEl?.clientHeight ?? 0);
			if (Math.abs(w - lastW) > 4 || Math.abs(h - lastH) > 4) {
				lastW = w;
				lastH = h;
				if (settleTimer) clearTimeout(settleTimer);
				settleTimer = setTimeout(() => {
					plotResizeTick += 1;
				}, 120);
			}
		});
		ro.observe(plotEl);
		return () => {
			cancelAnimationFrame(rafId);
			if (settleTimer) clearTimeout(settleTimer);
			ro.disconnect();
		};
	});

	function buildCrossplot() {
		const indices = wellData.visibleIndices;
		const deptAll = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const traces: any[] = [];
		const shapes: any[] = [];

		const baseLayout: any = {
			autosize: true,
			margin: { l: 52, r: 18, t: 32, b: 44 },
			paper_bgcolor: '#FFFFFF',
			plot_bgcolor: '#FFFFFF',
			dragmode: 'lasso',
			hovermode: 'closest',
			showlegend: true,
			font: { family: 'Inter, Arial, Helvetica, sans-serif', size: 10, color: '#0F172A' },
			legend: {
				orientation: 'h',
				x: 0,
				y: 1.02,
				xanchor: 'left',
				yanchor: 'bottom',
				font: { family: 'Inter, Arial, Helvetica, sans-serif', size: 10, color: '#334155' }
			},
			xaxis: {
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: false,
				automargin: true,
				tickfont: { family: 'JetBrains Mono, Consolas, Menlo, monospace', size: 10, color: '#64748B' },
				titlefont: { family: 'Inter, Arial, Helvetica, sans-serif', size: 11, color: '#0F172A' }
			},
			yaxis: {
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: false,
				automargin: true,
				tickfont: { family: 'JetBrains Mono, Consolas, Menlo, monospace', size: 10, color: '#64748B' },
				titlefont: { family: 'Inter, Arial, Helvetica, sans-serif', size: 11, color: '#0F172A' }
			}
		};

		const dUnit = depthDisplay.unit;
		const toDispDepth = (m: number) => depthFromMeters(m, dUnit);
		const toDispDepthOrNull = (m: number | null) =>
			m !== null && Number.isFinite(m) ? depthFromMeters(m, dUnit) : null;

		if (effectiveMode === 'th-k' || effectiveMode === 'pef-k' || effectiveMode === 'pef-th-k') {
			baseLayout.margin.t = 70;
			const points = spectralCrossplotPoints(
				effectiveMode,
				{
					...wellData.curves,
					POTA: wellData.curves[workbench.lithoParams.potassiumCurve] ?? [],
					THOR: wellData.curves[workbench.lithoParams.thoriumCurve] ?? []
				},
				indices
			);
			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
			const normX: number[] = [];
			const normY: number[] = [];
			const normDepths: (number | null)[] = [];
			const normIdx: number[] = [];
			const coalX: number[] = [];
			const coalY: number[] = [];
			const coalDepths: (number | null)[] = [];
			const coalIdx: number[] = [];
			const bhX: number[] = [];
			const bhY: number[] = [];
			const bhDepths: (number | null)[] = [];
			const bhIdx: number[] = [];

			for (let i = 0; i < points.x.length; i++) {
				const idx = points.customdata[i];
				const dispD = toDispDepthOrNull(points.depths[i]);
				const flag = classifySampleFlag(sampleFlags, idx);
				if (flag === 'coal') {
					coalX.push(points.x[i]);
					coalY.push(points.y[i]);
					coalDepths.push(dispD);
					coalIdx.push(idx);
				} else if (flag === 'badhole') {
					bhX.push(points.x[i]);
					bhY.push(points.y[i]);
					bhDepths.push(dispD);
					bhIdx.push(idx);
				} else {
					normX.push(points.x[i]);
					normY.push(points.y[i]);
					normDepths.push(dispD);
					normIdx.push(idx);
				}
			}

			const fmtDepthLabel = (depth: number | null) =>
				depth === null ? 'Depth unavailable' : `Depth: ${fmtNum(depth, 2)} ${dUnit}`;

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Spectral log samples',
				x: normX,
				y: normY,
				customdata: normIdx,
				text: normDepths.map(fmtDepthLabel),
				marker: {
					size: 5.5,
					color: normDepths,
					colorscale: 'Viridis',
					opacity: 0.82,
					colorbar: { title: { text: `Depth (${dUnit})` }, thickness: 10 }
				},
				hovertemplate: '%{text}<br>X: %{x:.3g}<br>Y: %{y:.3g}<extra></extra>'
			});

			if (coalX.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coalX,
						y: coalY,
						customdata: coalIdx,
						text: coalDepths.map(fmtDepthLabel),
						hovertemplate: 'COAL<br>%{text}<br>X: %{x:.3g}<br>Y: %{y:.3g}<extra></extra>'
					})
				);
			}

			if (bhX.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: bhX,
						y: bhY,
						customdata: bhIdx,
						text: bhDepths.map(fmtDepthLabel),
						hovertemplate: 'BADHOLE<br>%{text}<br>X: %{x:.3g}<br>Y: %{y:.3g}<extra></extra>'
					})
				);
			}
			const refX: number[] = [];
			const refY: number[] = [];
			const refNames: string[] = [];
			for (const [name, ref] of Object.entries(spectralReferences)) {
				const x = effectiveMode === 'pef-th-k' ? ref.THOR / ref.POTA : ref.POTA;
				const y = effectiveMode === 'th-k' ? ref.THOR : ref.PEF;
				if (
					!Number.isFinite(x) ||
					!Number.isFinite(y) ||
					(effectiveMode === 'pef-th-k' && x <= 0)
				)
					continue;
				refX.push(x);
				refY.push(y);
				refNames.push(name);
			}
			if (refX.length)
				traces.push({
					type: 'scatter',
					mode: 'markers+text',
					name: 'Illustrative mineral endpoints',
					x: refX,
					y: refY,
					text: refNames,
					textposition: 'top center',
					textfont: { size: 9, color: '#334155' },
					marker: {
						size: 9,
						color: '#FFFFFF',
						symbol: 'diamond',
						line: { color: '#334155', width: 1.5 }
					},
					hovertemplate:
						'%{text}<br>X: %{x:.3g}<br>Y: %{y:.3g}<extra>Configured endpoint; not a classification</extra>'
				});
			baseLayout.xaxis.title = {
				text: effectiveMode === 'pef-th-k' ? 'Th/K (ppm / %)' : 'Potassium (%)'
			};
			baseLayout.yaxis.title = {
				text: effectiveMode === 'th-k' ? 'Thorium (ppm)' : 'Photoelectric factor (b/e)'
			};
			if (effectiveMode === 'pef-th-k') baseLayout.xaxis.type = 'log';
			const yRange = spectralYAxisRange(effectiveMode);
			if (yRange) baseLayout.yaxis.range = yRange;
			if (effectiveMode === 'th-k') {
				const maxK = points.x.reduce((max, value) => Math.max(max, value), 5);
				const maxTh = points.y.reduce((max, value) => Math.max(max, value), 25);
				for (const ratio of [0.3, 0.6, 2, 3.5, 12, 25]) {
					const xEnd = Math.min(maxK, maxTh / ratio);
					shapes.push({
						type: 'line',
						x0: 0,
						y0: 0,
						x1: xEnd,
						y1: xEnd * ratio,
						line: { color: '#94A3B8', width: 1, dash: 'dot' }
					});
					traces.push({
						type: 'scatter',
						mode: 'text',
						x: [xEnd],
						y: [xEnd * ratio],
						text: [`${ratio}`],
						textposition: 'top left',
						textfont: { size: 9, color: '#64748B' },
						hoverinfo: 'skip',
						showlegend: false
					});
				}
				baseLayout.shapes = shapes;
			}
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'grain-density') {
			baseLayout.margin.t = 70;
			const sp = workbench.scalParams;
			const multivariate =
				sp.gd_mode === 'multivariate' &&
				sp.gd_driver_cols.length > 0 &&
				sp.gd_coef.length > 0;

			// Resolve the x-axis driver: the explicit crossplot selection when it is available,
			// else the first selected multi-log driver (multivariate), else the
			// calibrated/single gamma driver with CGR/GR fallbacks.
			const curveNames = Object.keys(wellData.curves);
			const upperMap = new Map(curveNames.map((c) => [c.toUpperCase(), c]));
			const plotChoice = sp.gd_plot_driver_col ?? null;
			const driverCandidates = multivariate
				? [plotChoice, ...sp.gd_driver_cols, sp.gd_driver_col]
				: [plotChoice, sp.gd_driver_col, ...GD_GAMMA_FALLBACKS];
			let driverCol: string | null = null;
			for (const cand of driverCandidates) {
				const hit = upperMap.get(String(cand || '').toUpperCase());
				if (hit) {
					driverCol = hit;
					break;
				}
			}
			const driverCurve = driverCol ? (wellData.curves[driverCol] ?? []) : [];
			const cgdCurve =
				wellData.curves['CGD'] ??
				wellData.curves['GRDEN'] ??
				wellData.curves['RHOMAA'] ??
				wellData.curves['CGRAIN_DENSITY'] ??
				[];

			// Collect (driver, CGD) pairs: prefer discrete core plug samples, then a CGD curve.
			const xPts: number[] = [];
			const yPts: number[] = [];
			const depthPts: Array<number | null> = [];

			const nearestDriver = (depth: number): number => {
				if (deptAll.length === 0 || driverCurve.length !== deptAll.length)
					return Number.NaN;
				let lo = 0;
				let hi = deptAll.length - 1;
				while (lo < hi) {
					const mid = (lo + hi) >> 1;
					if (deptAll[mid] < depth) lo = mid + 1;
					else hi = mid;
				}
				if (lo > 0 && Math.abs(deptAll[lo - 1] - depth) < Math.abs(deptAll[lo] - depth))
					lo = lo - 1;
				return Math.abs(deptAll[lo] - depth) <= 0.5 ? driverCurve[lo] : Number.NaN;
			};

			const readCgd = (s: Record<string, any>): number => {
				for (const key of [
					'grain_density',
					'CGD',
					'grainDensity',
					'GRDEN',
					'RHOG',
					'rhog',
					'rhoma',
					'RHOMA'
				]) {
					const v = Number(s[key]);
					if (Number.isFinite(v) && v > 0) return v;
				}
				return Number.NaN;
			};

			const coveredCgdIdx = new Set<number>();
			if (wellData.coreSamples.length > 0) {
				wellData.coreSamples.forEach((s, idx) => {
					const origS = wellData.originalCoreSamples[idx];
					const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
					const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
					if (wellData.hasActiveFilter && !wellData.isCorePlugInActiveFilter(dRaw, dCur))
						return;
					const cgd = readCgd(s);
					if (!Number.isFinite(cgd)) return;
					const sampleVal = Number(s[driverCol ?? '']);
					const driver = Number.isFinite(sampleVal) ? sampleVal : nearestDriver(dCur);
					if (!Number.isFinite(driver)) return;
					const { idx: nearIdx } = findNearestLogIndex(deptAll, dCur, 0.5);
					if (nearIdx >= 0) coveredCgdIdx.add(nearIdx);
					xPts.push(driver);
					yPts.push(cgd);
					depthPts.push(Number.isFinite(dCur) ? dCur : null);
				});
			}
			if (cgdCurve.length === deptAll.length && driverCurve.length === deptAll.length) {
				for (const i of indices) {
					if (coveredCgdIdx.has(i)) continue;
					const cgd = Number(cgdCurve[i]);
					const driver = Number(driverCurve[i]);
					if (Number.isFinite(cgd) && cgd > 0 && Number.isFinite(driver)) {
						xPts.push(driver);
						yPts.push(cgd);
						depthPts.push(Number.isFinite(deptAll[i]) ? deptAll[i] : null);
					}
				}
			}

			if (xPts.length > 0) {
				const dispDepthPts = depthPts.map(toDispDepthOrNull);
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'Core grain density',
					x: xPts,
					y: yPts,
					text: dispDepthPts.map((d) =>
						d === null ? 'Depth unavailable' : `Depth: ${fmtNum(d, 2)} ${dUnit}`
					),
					marker: {
						size: 7,
						color: dispDepthPts.map((d) => (d === null ? 0 : d)),
						colorscale: 'Viridis',
						opacity: 0.85,
						colorbar: { title: { text: `Depth (${dUnit})` }, thickness: 10 }
					},
					hovertemplate:
						'%{text}<br>Driver: %{x:.3g}<br>CGD: %{y:.4g} g/cc<extra></extra>'
				});

				const clamp = (v: number) =>
					Math.min(sp.gd_rho_ma_max, Math.max(sp.gd_rho_ma_min, v));
				const xMin = Math.min(...xPts);
				const xMax = Math.max(...xPts);
				const lineX = [xMin, xMax];

				if (multivariate) {
					// Sweep the plotted driver while holding the other drivers at their fitted
					// centers (z = 0), which is the marginal 1-D slice of the multi-log model.
					const xIdx = sp.gd_driver_cols.findIndex(
						(c) => c.toUpperCase() === (driverCol ?? '').toUpperCase()
					);
					if (xIdx >= 0 && sp.gd_intercept !== null) {
						const lineY = lineX.map((x) => {
							const z = (x - (sp.gd_center[xIdx] ?? 0)) / (sp.gd_scale[xIdx] || 1);
							return clamp((sp.gd_intercept ?? 0) + (sp.gd_coef[xIdx] ?? 0) * z);
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Multi-log fit (${sp.gd_driver_cols.length} drivers)`,
							x: lineX,
							y: lineY,
							line: { color: '#DC2626', width: 2 },
							hovertemplate:
								'Driver: %{x:.3g}<br>ρma: %{y:.4g} g/cc<extra>Multi-log fit</extra>'
						});
					}
				} else if (sp.gd_calibrated && Number.isFinite(sp.gd_k)) {
					const lineY = lineX.map((x) =>
						clamp(sp.gd_rho_ma_clean + sp.gd_k * (x - sp.gd_driver_clean))
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Fit: ρma = ${fmtNum(sp.gd_rho_ma_clean, 2)} + ${fmtNum(sp.gd_k, 5)}·(driver − ${fmtNum(sp.gd_driver_clean, 1)})`,
						x: lineX,
						y: lineY,
						line: { color: '#DC2626', width: 2 },
						hovertemplate:
							'Driver: %{x:.3g}<br>ρma: %{y:.4g} g/cc<extra>Calibrated fit</extra>'
					});
				}
			}

			baseLayout.xaxis.title = {
				text: `${driverCol ?? 'GR/CGR'} (${multivariate ? 'driver unit' : 'GAPI'})`
			};
			baseLayout.yaxis.title = { text: 'Grain / Matrix Density (g/cc)' };
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'temp-pressure') {
			const tpPlot = buildTempPressurePlot({
				curves: wellData.curves,
				depthsMeters: deptAll,
				indices,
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
			});
			tpPlot.layout.uirevision = `temp-pressure-${workbench.projectId}-${workbench.wellId}-${depthDisplay.unit}-${workbench.tempPlotUnit}-${workbench.presPlotUnit}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
			return { traces: tpPlot.traces, layout: tpPlot.layout };
		}

		if (effectiveMode === 'depth-alignment-qc') {
			const daPlot = buildDepthAlignmentQcPlot({
				curves: wellData.curves,
				depthsMeters: deptAll,
				indices,
				depthUnit: depthDisplay.unit,
				viewMode: workbench.depthAlignViewMode,
				referenceCurve: workbench.depthAlignParams.referenceCurve,
				focusCurve: workbench.depthAlignFocusCurve,
				maxShiftM: workbench.depthAlignParams.maxShiftM,
				excludeBadhole: workbench.depthAlignParams.excludeBadhole
			});
			daPlot.layout.uirevision = `depth-align-qc-${workbench.projectId}-${workbench.wellId}-${depthDisplay.unit}-${workbench.depthAlignViewMode}-${workbench.depthAlignParams.referenceCurve}-${daPlot.activeTarget ?? ''}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
			return { traces: daPlot.traces, layout: daPlot.layout };
		}

		if (effectiveMode === 'env-corr-qc') {
			const envPlot = buildEnvCorrQcPlot({
				curves: wellData.curves,
				depthsMeters: deptAll,
				indices,
				depthUnit: depthDisplay.unit,
				viewMode: workbench.envQcViewMode,
				trackFilter: workbench.envQcTrackFilter,
				showSigma: workbench.envQcShowSigma,
				showFluidRes: workbench.envQcShowFluidRes,
				envParams: workbench.envCorrParams
			});
			envPlot.layout.uirevision = `env-corr-qc-${workbench.projectId}-${workbench.wellId}-${depthDisplay.unit}-${workbench.envQcViewMode}-${workbench.envQcTrackFilter}-${workbench.envQcShowFluidRes}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
			return { traces: envPlot.traces, layout: envPlot.layout };
		}

		if (effectiveMode === 'hc-corr-qc') {
			const hcPlot = buildHcCorrQcPlot({
				curves: wellData.curves,
				depthsMeters: deptAll,
				indices,
				depthUnit: depthDisplay.unit,
				viewMode: workbench.hcQcViewMode,
				impactTrack: workbench.hcQcImpactTrack,
				showFluidProps: workbench.hcQcShowFluidProps,
				params: buildHcQcParams(),
				coreSamples: wellData.coreSamples
			});
			for (const t of hcPlot.traces) {
				if (t?.name && swCompHiddenTraces[t.name]) {
					t.visible = 'legendonly';
				}
			}
			hcPlot.layout.uirevision = `hc-corr-qc-${workbench.projectId}-${workbench.wellId}-${depthDisplay.unit}-${workbench.hcQcViewMode}-${workbench.hcQcImpactTrack}-${workbench.hcQcShowFluidProps}-${workbench.lithoParams.logCorrectionMode}-${workbench.lithoParams.hcCorrectionMethod}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
			return {
				traces: hcPlot.traces,
				layout: hcPlot.layout,
				swCompHeaderTracks: hcPlot.headerTracks
			};
		}

		if (effectiveMode === 'rhob-recon-qc') {
			const reconPlot = buildRhobReconQcPlot({
				curves: wellData.curves,
				depthsMeters: deptAll,
				indices,
				depthUnit: depthDisplay.unit,
				viewMode: workbench.rhobReconQcViewMode,
				impactTrack: workbench.rhobReconQcImpactTrack,
				depthTrackGroup: workbench.rhobReconQcDepthTrackGroup,
				curveMode: workbench.rhobReconQcCurve,
				params: buildRhobReconQcParams(),
				coreSamples: wellData.coreSamples
			});
			for (const t of reconPlot.traces) {
				if (t?.name && swCompHiddenTraces[t.name]) {
					t.visible = 'legendonly';
				}
			}
			reconPlot.layout.uirevision = `rhob-recon-qc-${workbench.projectId}-${workbench.wellId}-${depthDisplay.unit}-${workbench.rhobReconQcViewMode}-${workbench.rhobReconQcDepthTrackGroup}-${workbench.rhobReconQcImpactTrack}-${workbench.rhobReconQcCurve}-${workbench.badholeRhobParams.method}-${workbench.badholeRhobParams.nphiScope}-${workbench.badholeRhobParams.dtcScope}-${workbench.badholeRhobParams.dtsScope}-${workbench.lithoParams.badholeRhobMethod}-${workbench.lithoParams.badholeNphiScope}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
			return {
				traces: reconPlot.traces,
				layout: reconPlot.layout,
				swCompHeaderTracks: reconPlot.headerTracks
			};
		}

		if (effectiveMode === 'imputation-qc') {
			const impSummary = summarizeImputationQc(
				wellData.curves,
				deptAll,
				indices,
				workbench.imputationSummaries,
				workbench.wellId
			);
			const activeGap: ImputationGapWindow | null =
				workbench.imputationQcActiveGapIdx > 0 &&
				workbench.imputationQcActiveGapIdx <= impSummary.allGaps.length
					? impSummary.allGaps[workbench.imputationQcActiveGapIdx - 1]
					: null;
			const impPlot = buildImputationQcPlot({
				curves: wellData.curves,
				depthsMeters: deptAll,
				indices,
				depthUnit: depthDisplay.unit,
				viewMode:
					workbench.imputationQcViewMode === 'matrix'
						? 'depth'
						: workbench.imputationQcViewMode,
				selectedTarget: workbench.imputationQcTargetCurve,
				showSyn: workbench.imputationQcShowSyn,
				focusGap: activeGap,
				summaries: workbench.imputationSummaries,
				activeWellId: workbench.wellId
			});
			for (const t of impPlot.traces) {
				if (t?.name && swCompHiddenTraces[t.name]) {
					t.visible = 'legendonly';
				}
			}
			const uirevTarget =
				workbench.imputationQcViewMode === 'depth' ? 'all' : workbench.imputationQcTargetCurve;
			impPlot.layout.uirevision = `imputation-qc-${workbench.projectId}-${workbench.wellId}-${depthDisplay.unit}-${workbench.imputationQcViewMode}-${uirevTarget}-${workbench.imputationQcShowSyn}-${workbench.imputationQcActiveGapIdx}-${imputationQcZoomResetRev}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
			return {
				traces: impPlot.traces,
				layout: impPlot.layout,
				swCompHeaderTracks: impPlot.headerTracks
			};
		}

		if (effectiveMode === 'enhanced-vs-raw') {
			const series = enhancedVsRawSeries(
				wellData.curves,
				deptAll,
				indices,
				workbench.enhanceCompareCurve ?? undefined
			);
			const colorFor = (raw: string) =>
				raw === 'GR' ? '#16A34A' : raw === 'NPHI' ? '#2563EB' : '#DC2626';
			// Each curve family (GR, NPHI, RHOB) gets its own side-by-side track with
			// an independent x-axis scale, all sharing a single depth (y) axis. The
			// tracks are laid out as horizontal subplots across the plot width.
			const trackCount = Math.max(series.length, 1);
			const gap = 0.045;
			const trackWidth = (1 - gap * (trackCount - 1)) / trackCount;
			const xAxisKey = (index: number) => (index === 0 ? 'x' : `x${index + 1}`);
			const yAxisKey = (index: number) => (index === 0 ? 'y' : `y${index + 1}`);
			const xAxisLayoutKey = (index: number) => (index === 0 ? 'xaxis' : `xaxis${index + 1}`);
			const yAxisLayoutKey = (index: number) => (index === 0 ? 'yaxis' : `yaxis${index + 1}`);

			series.forEach((item, index) => {
				const xref = xAxisKey(index);
				const yref = yAxisKey(index);
				const color = colorFor(item.raw);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${item.raw} (raw)`,
					x: item.rawPoints.x,
					y: item.rawPoints.y.map(toDispDepthOrNull),
					xaxis: xref,
					yaxis: yref,
					connectgaps: false,
					line: { color, width: 1, dash: 'dot' },
					opacity: 0.65,
					legendgroup: item.raw,
					hovertemplate: `${item.raw} raw<br>Value: %{x:.4g}<br>Depth: %{y:.2f} ${dUnit}<extra></extra>`
				});
				if (item.reconPoints) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${item.raw}_RECON`,
						x: item.reconPoints.x,
						y: item.reconPoints.y.map(toDispDepthOrNull),
						xaxis: xref,
						yaxis: yref,
						connectgaps: false,
						line: { color, width: 1, dash: 'dash' },
						opacity: 0.5,
						legendgroup: item.raw,
						hovertemplate: `${item.raw}_RECON<br>Value: %{x:.4g}<br>Depth: %{y:.2f} ${dUnit}<extra></extra>`
					});
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${item.enhanced} (enhanced)`,
					x: item.enhPoints.x,
					y: item.enhPoints.y.map(toDispDepthOrNull),
					xaxis: xref,
					yaxis: yref,
					connectgaps: false,
					line: { color, width: 1.8 },
					legendgroup: item.raw,
					hovertemplate: `${item.enhanced}<br>Value: %{x:.4g}<br>Depth: %{y:.2f} ${dUnit}<extra></extra>`
				});
			});

			series.forEach((item, index) => {
				const color = colorFor(item.raw);
				const start = index * (trackWidth + gap);
				const end = start + trackWidth;
				baseLayout[xAxisLayoutKey(index)] = {
					domain: [start, Math.min(1, end)],
					anchor: yAxisKey(index),
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					automargin: true,
					fixedrange: true,
					side: 'top',
					title: {
						text: `${item.label} (${getCurveUnit(item.enhanced)})`,
						font: { family: 'Inter', size: 11, color }
					},
					tickfont: { family: 'JetBrains Mono', size: 9, color },
					linecolor: color,
					tickcolor: color
				};
				// First track keeps the depth tick labels; the rest share the scale
				// via matches but hide duplicate labels to save horizontal space.
				baseLayout[yAxisLayoutKey(index)] = {
					anchor: xAxisKey(index),
					autorange: 'reversed',
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: false,
					automargin: true,
					...(index === 0
						? { title: { text: `Depth (${dUnit})` } }
						: { matches: 'y', showticklabels: false }),
					tickfont: { family: 'JetBrains Mono', size: 10, color: '#64748B' }
				};
			});

			baseLayout.dragmode = 'pan';
			baseLayout.margin = { ...baseLayout.margin, t: 52 };
			baseLayout.legend = { orientation: 'h', y: -0.12, font: { size: 9 } };
			baseLayout.uirevision = `enhanced-vs-raw-${workbench.projectId}-${workbench.wellId}-${dUnit}`;
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'curve-depth') {
			const selected = workbench.selectedQaqcCurve;
			const comparison = workbench.qaqcEditComparison;
			const currentComparison =
				comparison?.projectId === workbench.projectId &&
				comparison?.wellId === workbench.wellId &&
				comparison?.wellLoadGeneration === wellData.wellLoadGeneration
					? comparison
					: null;
			const series = curveDepthSeries(
				wellData.curves,
				deptAll,
				indices,
				selected,
				workbench.qaqcEditorMode,
				workbench.qaqcSpliceRuns,
				currentComparison
			);
			const colors = ['#64748B', '#D97706', '#0D9488', '#9333EA', '#EA580C'];
			series.forEach((item, index) => {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: item.name,
					x: item.x,
					y: item.y.map(toDispDepthOrNull),
					customdata: item.customdata,
					connectgaps: false,
					line: {
						color: item.role === 'result' ? '#2563EB' : colors[index % colors.length],
						width: item.role === 'result' ? 2 : 1.3,
						dash: item.role === 'result' ? 'solid' : 'dash'
					},
					hovertemplate: `${item.name}<br>Value: %{x:.4g}<br>Depth: %{y:.2f} ${dUnit}<extra></extra>`
				});
			});
			const unit = getCurveUnit(selected);
			baseLayout.xaxis.title = { text: unit ? `Curve value (${unit})` : 'Curve value' };
			baseLayout.xaxis.fixedrange = true;
			baseLayout.yaxis.autorange = 'reversed';
			baseLayout.yaxis.fixedrange = false;
			baseLayout.yaxis.title = { text: `Depth (${dUnit})` };
			baseLayout.dragmode = 'pan';
			baseLayout.uirevision = `curve-depth-${workbench.projectId}-${workbench.wellId}-${selected}-${dUnit}`;
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'histogram') {
			const defaultCurve = workbench.singleWellStep === 'toc' ? 'TOC' : 'GR';
			const curveName =
				workbench.singleWellStep === 'toc'
					? workbench.selectedQaqcCurve && wellData.curves[workbench.selectedQaqcCurve]
						? workbench.selectedQaqcCurve
						: wellData.curves[defaultCurve]
							? defaultCurve
							: 'GR'
					: workbench.selectedQaqcCurve || 'GR';
			const raw = wellData.curves[curveName] ?? [];
			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
			const vals: number[] = [];
			const normalVals: number[] = [];
			const coalVals: number[] = [];
			const badholeVals: number[] = [];
			for (const i of indices) {
				const v = raw[i];
				if (!Number.isFinite(v)) continue;
				vals.push(v);
				const flag = classifySampleFlag(sampleFlags, i);
				if (flag === 'coal') coalVals.push(v);
				else if (flag === 'badhole') badholeVals.push(v);
				else normalVals.push(v);
			}
			const hasFlaggedHist = coalVals.length > 0 || badholeVals.length > 0;
			const st = wellData.stats[curveName];
			const oriName = !curveName.endsWith('_ORI') ? `${curveName}_ORI` : null;
			const oriRaw = oriName ? wellData.curves[oriName] : undefined;
			let hasOriTrace = false;

			// Align bin edges across good-hole, coal, and badhole traces
			let sharedBins: { start: number; end: number; size: number } | undefined;
			if (hasFlaggedHist && vals.length > 1) {
				let minV = Infinity;
				let maxV = -Infinity;
				for (const v of vals) {
					if (v < minV) minV = v;
					if (v > maxV) maxV = v;
				}
				if (Number.isFinite(minV) && Number.isFinite(maxV) && maxV > minV) {
					const step = (maxV - minV) / 40;
					sharedBins = { start: minV, end: maxV + step * 1e-6, size: step };
				}
			}

			if (oriRaw && oriRaw.length > 0) {
				const oriVals = indices.map((i) => oriRaw[i]).filter((v) => Number.isFinite(v));
				if (oriVals.length > 0) {
					hasOriTrace = true;
					traces.push({
						type: 'histogram',
						name: `${oriName} (Original)`,
						x: oriVals,
						...(sharedBins ? { xbins: sharedBins } : { nbinsx: 40 }),
						marker: {
							color: 'rgba(148, 163, 184, 0.45)',
							line: { color: '#64748B', width: 1 }
						}
					});
					baseLayout.barmode = 'overlay';
				}
			}

			if (hasFlaggedHist) {
				if (normalVals.length > 0) {
					traces.push({
						type: 'histogram',
						name: `${curveName} (Good Hole)`,
						x: normalVals,
						...(sharedBins ? { xbins: sharedBins } : { nbinsx: 40 }),
						marker: {
							color: 'rgba(37, 99, 235, 0.7)',
							line: { color: '#1D4ED8', width: 1 }
						}
					});
				}
				if (badholeVals.length > 0) {
					traces.push({
						type: 'histogram',
						name: `Badhole Flagged (${badholeVals.length})`,
						x: badholeVals,
						...(sharedBins ? { xbins: sharedBins } : { nbinsx: 40 }),
						marker: {
							color: 'rgba(220, 38, 38, 0.65)',
							line: { color: '#B91C1C', width: 1 }
						}
					});
				}
				if (coalVals.length > 0) {
					traces.push({
						type: 'histogram',
						name: `Coal Flagged (${coalVals.length})`,
						x: coalVals,
						...(sharedBins ? { xbins: sharedBins } : { nbinsx: 40 }),
						marker: {
							color: 'rgba(30, 41, 59, 0.85)',
							line: { color: '#0F172A', width: 1 }
						}
					});
				}
				if (!hasOriTrace) {
					baseLayout.barmode = 'stack';
				}
			} else {
				traces.push({
					type: 'histogram',
					name: curveName,
					x: vals,
					nbinsx: 40,
					marker: {
						color: 'rgba(37, 99, 235, 0.7)',
						line: { color: '#1D4ED8', width: 1 }
					}
				});
			}

			if (st) {
				for (const [label, val, col] of [
					['P10', st.p10, '#D97706'],
					['P50', st.p50, '#16A34A'],
					['P90', st.p90, '#DC2626']
				] as const) {
					if (val !== null && val !== undefined) {
						shapes.push({
							type: 'line',
							xref: 'x',
							yref: 'paper',
							x0: val,
							x1: val,
							y0: 0,
							y1: 1,
							line: { color: col, width: 1.5, dash: 'dash' }
						});
					}
				}
			}

			baseLayout.dragmode = 'zoom';
			baseLayout.xaxis.title = { text: `${curveName} Distribution` };
			baseLayout.yaxis.title = { text: 'Frequency (Count)' };
			baseLayout.shapes = shapes;
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'mw-distribution') {
			const qaqc = projectData.multiWellQaqcResult;
			const curveName = qaqc?.active_curve || workbench.selectedQaqcCurve || 'GR';
			const plotType = workbench.mwQaqcPlotType;
			const groupBy = workbench.mwQaqcGroupBy;
			const useLog = workbench.mwQaqcLogScale;
			const cmpMode = workbench.mwQaqcCompareMode;
			const pd = qaqc?.plot_data;

			if (!pd || !pd.well_names || pd.well_names.length === 0) {
				baseLayout.xaxis.title = { text: `${curveName} (Loading Multi-Well Data...)` };
				return { traces, layout: baseLayout };
			}

			// Multi-Well NPHI vs RHOB Crossplot colored by Well or Zone
			if (plotType === 'nphi-rhob') {
				const grouped = new Map<string, { x: number[]; y: number[]; labels: string[] }>();
				let minRhob = 1.85;
				for (let i = 0; i < pd.well_names.length; i++) {
					const x = pd.nphi?.[i];
					const y = pd.rhob?.[i];
					if (
						typeof x !== 'number' ||
						typeof y !== 'number' ||
						!Number.isFinite(x) ||
						!Number.isFinite(y)
					) {
						continue;
					}
					if (y < minRhob && y > 0.8) minRhob = y;
					const wn = pd.well_names[i];
					const zn = pd.zones?.[i] || 'ALL';
					const key =
						groupBy === 'zone' ? zn : groupBy === 'well_zone' ? `${wn} · ${zn}` : wn;
					if (!grouped.has(key)) grouped.set(key, { x: [], y: [], labels: [] });
					const g = grouped.get(key)!;
					g.x.push(x);
					g.y.push(y);
					g.labels.push(`${wn} (${zn}) @ ${fmtNum(pd.depths?.[i], 1)}m`);
				}

				let colorIdx = 0;
				for (const [grpName, g] of grouped.entries()) {
					const col = MW_PALETTE[colorIdx % MW_PALETTE.length];
					colorIdx++;
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: grpName,
						x: g.x,
						y: g.y,
						text: g.labels,
						marker: { size: 5, color: col, opacity: 0.78 },
						hovertemplate: '%{text}<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
					});
				}

				const lp = workbench.lithoParams;
				if (lp.model === 'sand_shale') {
					traces.push({
						type: 'scatter',
						mode: 'lines+markers+text',
						name: 'Sand-Shale Endpoints',
						x: [lp.drySandNphi, lp.dryClayNphi, lp.fluidNphi, lp.drySandNphi],
						y: [lp.drySandRhob, lp.dryClayRhob, lp.fluidRhob, lp.drySandRhob],
						text: ['Sand', 'Clay', 'Fluid', ''],
						textposition: 'top center',
						textfont: { family: 'Inter', size: 10, color: '#0F172A' },
						line: { color: '#0F172A', width: 1.5, dash: 'dot' },
						marker: { size: 8, color: '#0F172A', symbol: 'diamond' }
					});
				} else {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Silt Line',
						x: [lp.fluidNphi, lp.drySiltNphi],
						y: [lp.fluidRhob, lp.drySiltRhob],
						line: { color: '#EA580C', width: 1.5, dash: 'dash' },
						hovertemplate: 'Silt Line (θ=%{text}°)<extra></extra>',
						text: [lp.siltLineAngle.toFixed(1), lp.siltLineAngle.toFixed(1)]
					});
					traces.push({
						type: 'scatter',
						mode: 'lines+markers+text',
						name: 'SSC Endpoints',
						x: [
							lp.drySandNphi,
							lp.drySiltNphi,
							lp.dryClayNphi,
							lp.fluidNphi,
							lp.drySandNphi
						],
						y: [
							lp.drySandRhob,
							lp.drySiltRhob,
							lp.dryClayRhob,
							lp.fluidRhob,
							lp.drySandRhob
						],
						text: ['Sand', 'Silt', 'Clay', 'Fluid', ''],
						textposition: 'top center',
						textfont: { family: 'Inter', size: 10, color: '#0F172A' },
						line: { color: '#0F172A', width: 1.5, dash: 'dot' },
						marker: { size: 8, color: '#0F172A', symbol: 'diamond' }
					});
				}

				const { xRange, yRange } = nphiRhobAxisRanges({
					fluidNphi: lp.fluidNphi,
					fluidRhob: lp.fluidRhob,
					minRhob,
					maxRhob: 2.95
				});
				baseLayout.dragmode = 'zoom';
				baseLayout.xaxis.title = { text: 'NPHI (v/v)' };
				baseLayout.xaxis.range = xRange;
				baseLayout.yaxis.title = { text: 'RHOB (g/cc)' };
				baseLayout.yaxis.range = yRange;
				return { traces, layout: baseLayout };
			}

			const overlayArr =
				cmpMode === 'norm' && pd.norm_values?.length === pd.values.length
					? pd.norm_values
					: cmpMode === 'corr' && pd.corr_values?.length === pd.values.length
						? pd.corr_values
						: cmpMode === 'imp' && pd.imp_values?.length === pd.values.length
							? pd.imp_values
							: cmpMode === 'bh_recon' &&
								  pd.bh_recon_values?.length === pd.values.length
								? pd.bh_recon_values
								: null;
			const overlayName =
				cmpMode === 'norm'
					? qaqc?.norm_curve || `${curveName}_NORM`
					: cmpMode === 'corr'
						? qaqc?.corr_curve || `${curveName}_ENV_CORR`
						: cmpMode === 'imp'
							? qaqc?.imp_curve || `${curveName}_IMP`
							: cmpMode === 'bh_recon'
								? qaqc?.bh_recon_curve || `${curveName} (BH Recon)`
								: null;

			const fSt = qaqc?.field_stats?.[curveName];

			if (plotType === 'box' || plotType === 'violin') {
				if (groupBy === 'well_zone' && !overlayArr) {
					// Group by Zone across Wells on X-axis
					const byZone = new Map<string, { x: string[]; y: number[] }>();
					for (let i = 0; i < pd.values.length; i++) {
						const v = pd.values[i];
						if (typeof v !== 'number' || !Number.isFinite(v) || (useLog && v <= 0))
							continue;
						const wn = pd.well_names[i];
						const zn = pd.zones?.[i] || 'ALL';
						if (!byZone.has(zn)) byZone.set(zn, { x: [], y: [] });
						const g = byZone.get(zn)!;
						g.x.push(wn);
						g.y.push(v);
					}
					let zIdx = 0;
					for (const [zn, g] of byZone.entries()) {
						const col = MW_PALETTE[zIdx % MW_PALETTE.length];
						zIdx++;
						traces.push({
							type: plotType,
							name: zn,
							x: g.x,
							y: g.y,
							box: plotType === 'violin' ? { visible: true } : undefined,
							meanline: { visible: true },
							boxpoints: false,
							marker: { color: col },
							line: { color: col, width: 1.5 }
						});
					}
					baseLayout.boxmode = 'group';
					baseLayout.violinmode = 'group';
				} else if (overlayArr && overlayName) {
					// Side-by-side Raw vs Normalized/Corrected per Well or Zone
					const rawX: string[] = [];
					const rawY: number[] = [];
					const ovrX: string[] = [];
					const ovrY: number[] = [];
					for (let i = 0; i < pd.values.length; i++) {
						const lbl =
							groupBy === 'zone'
								? pd.zones?.[i] || 'ALL'
								: groupBy === 'well_zone'
									? `${pd.well_names[i]} (${pd.zones?.[i] || 'ALL'})`
									: pd.well_names[i];
						const vRaw = pd.values[i];
						if (
							typeof vRaw === 'number' &&
							Number.isFinite(vRaw) &&
							(!useLog || vRaw > 0)
						) {
							rawX.push(lbl);
							rawY.push(vRaw);
						}
						const vOvr = overlayArr[i];
						if (
							typeof vOvr === 'number' &&
							Number.isFinite(vOvr) &&
							(!useLog || vOvr > 0)
						) {
							ovrX.push(lbl);
							ovrY.push(vOvr);
						}
					}
					traces.push({
						type: plotType,
						name: `${curveName} (Raw)`,
						x: rawX,
						y: rawY,
						box: plotType === 'violin' ? { visible: true } : undefined,
						meanline: { visible: true },
						boxpoints: false,
						marker: { color: 'rgba(100, 116, 139, 0.65)' },
						line: { color: '#475569', width: 1.5 }
					});
					traces.push({
						type: plotType,
						name: overlayName,
						x: ovrX,
						y: ovrY,
						box: plotType === 'violin' ? { visible: true } : undefined,
						meanline: { visible: true },
						boxpoints: false,
						marker: { color: 'rgba(37, 99, 235, 0.75)' },
						line: { color: '#1D4ED8', width: 1.5 }
					});
					baseLayout.boxmode = 'group';
					baseLayout.violinmode = 'group';
				} else {
					// Distinct colored box/violin per Well or Zone
					const groups = new Map<string, number[]>();
					for (let i = 0; i < pd.values.length; i++) {
						const v = pd.values[i];
						if (typeof v !== 'number' || !Number.isFinite(v) || (useLog && v <= 0))
							continue;
						const lbl = groupBy === 'zone' ? pd.zones?.[i] || 'ALL' : pd.well_names[i];
						if (!groups.has(lbl)) groups.set(lbl, []);
						groups.get(lbl)!.push(v);
					}
					let cIdx = 0;
					for (const [lbl, vals] of groups.entries()) {
						const col = MW_PALETTE[cIdx % MW_PALETTE.length];
						cIdx++;
						traces.push({
							type: plotType,
							name: lbl,
							x: vals.map(() => lbl),
							y: vals,
							box: plotType === 'violin' ? { visible: true } : undefined,
							meanline: { visible: true },
							boxpoints: false,
							marker: { color: col },
							line: { color: col, width: 1.5 }
						});
					}
				}

				// Field P10 / P50 / P90 horizontal reference lines (Okabe-Ito + distinct dashes)
				if (fSt) {
					for (const [val, refStyle] of [
						[fSt.p10, QUANTILE_REF_STYLES.p10],
						[fSt.p50, QUANTILE_REF_STYLES.p50],
						[fSt.p90, QUANTILE_REF_STYLES.p90]
					] as const) {
						if (val !== null && val !== undefined && (!useLog || val > 0)) {
							shapes.push({
								type: 'line',
								xref: 'paper',
								yref: 'y',
								x0: 0,
								x1: 1,
								y0: val,
								y1: val,
								line: { color: refStyle.color, width: 1.4, dash: refStyle.dash }
							});
						}
					}
				}

				baseLayout.dragmode = 'zoom';
				baseLayout.xaxis.tickangle = -28;
				baseLayout.xaxis.title = {
					text: groupBy === 'zone' ? 'Formation Zone' : 'Well',
					standoff: 12
				};
				baseLayout.yaxis.title = { text: `${curveName} Value` };
				if (useLog) baseLayout.yaxis.type = 'log';
				baseLayout.shapes = shapes;
				return { traces, layout: baseLayout };
			}

			// Histogram or Empirical CDF mode across groups
			const groups = new Map<string, { raw: number[]; ovr: number[] }>();
			for (let i = 0; i < pd.values.length; i++) {
				const lbl =
					groupBy === 'zone'
						? pd.zones?.[i] || 'ALL'
						: groupBy === 'well_zone'
							? `${pd.well_names[i]} · ${pd.zones?.[i] || 'ALL'}`
							: pd.well_names[i];
				if (!groups.has(lbl)) groups.set(lbl, { raw: [], ovr: [] });
				const g = groups.get(lbl)!;
				const vRaw = pd.values[i];
				if (typeof vRaw === 'number' && Number.isFinite(vRaw) && (!useLog || vRaw > 0)) {
					g.raw.push(vRaw);
				}
				if (overlayArr) {
					const vOvr = overlayArr[i];
					if (
						typeof vOvr === 'number' &&
						Number.isFinite(vOvr) &&
						(!useLog || vOvr > 0)
					) {
						g.ovr.push(vOvr);
					}
				}
			}

			let cIdx = 0;
			for (const [lbl, g] of groups.entries()) {
				const col = MW_PALETTE[cIdx % MW_PALETTE.length];
				cIdx++;
				if (plotType === 'histogram') {
					if (g.raw.length > 0) {
						traces.push({
							type: 'histogram',
							name: overlayArr && overlayName ? `${lbl} (Raw)` : lbl,
							x: g.raw,
							nbinsx: 45,
							opacity: overlayArr ? 0.35 : 0.55,
							marker: { color: col, line: { color: col, width: 1 } }
						});
					}
					if (overlayArr && overlayName && g.ovr.length > 0) {
						traces.push({
							type: 'histogram',
							name: `${lbl} (${overlayName})`,
							x: g.ovr,
							nbinsx: 45,
							opacity: 0.65,
							marker: { color: col, line: { color: '#0F172A', width: 1.2 } }
						});
					}
				} else {
					// Empirical CDF
					if (g.raw.length > 1) {
						const sorted = [...g.raw].sort((a, b) => a - b);
						const n = sorted.length;
						const ys = sorted.map((_, idx) => (idx / (n - 1)) * 100);
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: overlayArr && overlayName ? `${lbl} (Raw)` : lbl,
							x: sorted,
							y: ys,
							line: {
								color: col,
								width: overlayArr ? 1.4 : 2.0,
								dash: overlayArr ? 'dot' : 'solid'
							}
						});
					}
					if (overlayArr && overlayName && g.ovr.length > 1) {
						const sortedOvr = [...g.ovr].sort((a, b) => a - b);
						const n = sortedOvr.length;
						const ys = sortedOvr.map((_, idx) => (idx / (n - 1)) * 100);
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${lbl} (${overlayName})`,
							x: sortedOvr,
							y: ys,
							line: { color: col, width: 2.2, dash: 'solid' }
						});
					}
				}
			}

			if (fSt) {
				for (const [val, refStyle] of [
					[fSt.p10, QUANTILE_REF_STYLES.p10],
					[fSt.p50, QUANTILE_REF_STYLES.p50],
					[fSt.p90, QUANTILE_REF_STYLES.p90]
				] as const) {
					if (val !== null && val !== undefined && (!useLog || val > 0)) {
						shapes.push({
							type: 'line',
							xref: 'x',
							yref: 'paper',
							x0: val,
							x1: val,
							y0: 0,
							y1: 1,
							line: { color: refStyle.color, width: 1.4, dash: refStyle.dash }
						});
					}
				}
			}

			baseLayout.dragmode = 'zoom';
			baseLayout.barmode = 'overlay';
			baseLayout.xaxis.title = { text: `${curveName} Value` };
			if (useLog) baseLayout.xaxis.type = 'log';
			baseLayout.yaxis.title = {
				text: plotType === 'cdf' ? 'Cumulative Probability (%)' : 'Frequency (Count)'
			};
			baseLayout.shapes = shapes;
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'nphi-rhob') {
			const useEnh = workbench.enhanceParams.useEnhancedLogs;
			const useHc =
				workbench.lithoParams.logCorrectionMode === 'hc' &&
				(workbench.lithoParams.enableHcCorrection || workbench.lithoParams.useHcCorrected);
			const baselineParams = {
				useRawOriLogs: !workbench.lithoParams.useEditedLogs,
				useImputedLogs: workbench.lithoParams.useImputedLogs,
				useNormalizedLogs: workbench.lithoParams.useNormalizedLogs,
				useEnvCorrected: workbench.envCorrParams.useEnvCorrected,
				confidenceWeighting: workbench.envCorrParams.confidenceWeighting,
				coalRhobMax: workbench.lithoParams.coalRhobMax,
				coalNphiMin: workbench.lithoParams.coalNphiMin
			};
			const baseNphi =
				resolveBaselineCurve(wellData.curves, 'NPHI', indices, baselineParams)?.values ??
				wellData.curves['NPHI'] ??
				[];
			const baseRhob =
				resolveBaselineCurve(wellData.curves, 'RHOB', indices, baselineParams)?.values ??
				wellData.curves['RHOB'] ??
				[];
			const hasFiniteCurve = (arr?: Array<number | null>) =>
				Boolean(arr && arr.some((v) => v !== null && Number.isFinite(v)));
			const fillImputedGaps = (
				primary: Array<number | null>,
				fallback: Array<number | null>
			): Array<number | null> => {
				if (!workbench.lithoParams.useImputedLogs) return primary;
				const len = Math.max(primary.length, fallback.length);
				const out: Array<number | null> = new Array(len);
				for (let i = 0; i < len; i++) {
					const v = primary[i];
					out[i] =
						typeof v === 'number' && Number.isFinite(v)
							? v
							: (fallback[i] ?? null);
				}
				return out;
			};
			const baseNphiPlot =
				useHc && hasFiniteCurve(wellData.curves['NPHI_HC'])
					? fillImputedGaps(wellData.curves['NPHI_HC']!, baseNphi)
					: useEnh && hasFiniteCurve(wellData.curves['NPHI_ENH'])
						? fillImputedGaps(wellData.curves['NPHI_ENH']!, baseNphi)
						: baseNphi;
			const baseRhobPlot =
				useHc && hasFiniteCurve(wellData.curves['RHOB_HC'])
					? fillImputedGaps(wellData.curves['RHOB_HC']!, baseRhob)
					: useEnh && hasFiniteCurve(wellData.curves['RHOB_ENH'])
						? fillImputedGaps(wellData.curves['RHOB_ENH']!, baseRhob)
						: baseRhob;
			const useBhReconRhob =
				workbench.lithoParams.badholeTreatment === 'reconstruct' &&
				hasFiniteCurve(wellData.curves['RHOB_DEN_CORR']) &&
				hasFiniteCurve(wellData.curves['DEN_CORR_FLAG']);
			const useBhReconNphi =
				workbench.lithoParams.badholeTreatment === 'reconstruct' &&
				workbench.lithoParams.badholeNphiScope !== 'rhob_only' &&
				hasFiniteCurve(wellData.curves['NPHI_NEU_CORR']) &&
				(hasFiniteCurve(wellData.curves['NEU_CORR_FLAG']) ||
					hasFiniteCurve(wellData.curves['DEN_CORR_FLAG']));
			const nphiArr = useBhReconNphi
				? baseNphiPlot.map((v, i) => {
						const nf = wellData.curves['NEU_CORR_FLAG']?.[i];
						const df = wellData.curves['DEN_CORR_FLAG']?.[i];
						const nv = wellData.curves['NPHI_NEU_CORR']?.[i];
						const isNeuRepaired =
							nf !== null && nf !== undefined && Number.isFinite(nf) && nf >= 0.5;
						const isMildEnvRepaired =
							df !== null &&
							df !== undefined &&
							Number.isFinite(df) &&
							df >= 0.5 &&
							v !== null &&
							v !== undefined &&
							Number.isFinite(v) &&
							nv !== null &&
							nv !== undefined &&
							Number.isFinite(nv) &&
							Math.abs(nv - v) > 1e-6;
						return (isNeuRepaired || isMildEnvRepaired) &&
							nv !== null &&
							nv !== undefined &&
							Number.isFinite(nv)
							? nv
							: v;
					})
				: baseNphiPlot;
			const rhobArr = useBhReconRhob
				? baseRhobPlot.map((v, i) => {
						const df = wellData.curves['DEN_CORR_FLAG']?.[i];
						const rv = wellData.curves['RHOB_DEN_CORR']?.[i];
						return df !== null &&
							df !== undefined &&
							Number.isFinite(df) &&
							df >= 0.5 &&
							rv !== null &&
							rv !== undefined &&
							Number.isFinite(rv)
							? rv
							: v;
					})
				: baseRhobPlot;
			const grArr =
				workbench.envCorrParams.useEnvCorrected && hasFiniteCurve(wellData.curves['GR_ENV_CORR'])
					? wellData.curves['GR_ENV_CORR']!
					: workbench.lithoParams.useImputedLogs && hasFiniteCurve(wellData.curves['GR_IMP'])
						? wellData.curves['GR_IMP']!
						: (wellData.curves['GR'] ?? []);
			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);

			const xs: number[] = [];
			const ys: number[] = [];
			const colors: number[] = [];
			const customIdx: number[] = [];
			const coalXs: number[] = [];
			const coalYs: number[] = [];
			const coalIdx: number[] = [];
			const tightXs: number[] = [];
			const tightYs: number[] = [];
			const tightIdx: number[] = [];
			const badholeXs: number[] = [];
			const badholeYs: number[] = [];
			const badholeIdx: number[] = [];
			let minRhob = 1.85;

			for (const idx of indices) {
				const x = nphiArr[idx];
				const y = rhobArr[idx];
				if (typeof x === 'number' && Number.isFinite(x) && typeof y === 'number' && Number.isFinite(y)) {
					if (y < minRhob && y > 0.8) minRhob = y;
					const flag = classifySampleFlag(sampleFlags, idx);
					if (flag === 'coal') {
						coalXs.push(x);
						coalYs.push(y);
						coalIdx.push(idx);
					} else if (flag === 'tight') {
						tightXs.push(x);
						tightYs.push(y);
						tightIdx.push(idx);
					} else if (flag === 'badhole') {
						badholeXs.push(x);
						badholeYs.push(y);
						badholeIdx.push(idx);
					} else {
						xs.push(x);
						ys.push(y);
						const g = grArr[idx];
						colors.push(typeof g === 'number' && Number.isFinite(g) ? g : 50);
						customIdx.push(idx);
					}
				}
			}

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Log Data (Color: GR)',
				x: xs,
				y: ys,
				customdata: customIdx,
				marker: {
					size: 5.5,
					color: colors,
					colorscale: 'Viridis',
					opacity: 0.82,
					colorbar: {
						title: { text: 'GR', font: { size: 9 } },
						thickness: 10,
						len: 0.75,
						tickfont: { family: 'JetBrains Mono', size: 8 }
					}
				},
				hovertemplate: 'NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
			});

			if (coalXs.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coalXs,
						y: coalYs,
						customdata: coalIdx,
						hovertemplate: 'COAL<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
					})
				);
			}

			if (tightXs.length > 0) {
				traces.push(
					buildTightFlagTrace({
						x: tightXs,
						y: tightYs,
						customdata: tightIdx,
						hovertemplate: 'TIGHT / CEMENT<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
					})
				);
			}

			if (badholeXs.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: badholeXs,
						y: badholeYs,
						customdata: badholeIdx,
						hovertemplate: 'BADHOLE<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
					})
				);
			}

			// Show pre-correction HC-flagged or Badhole-reconstructed baseline points when active
			const hcFlagArr = wellData.curves['HC_FLAG'] ?? [];
			const denFlagArr = wellData.curves['DEN_CORR_FLAG'] ?? [];
			const neuFlagArr = wellData.curves['NEU_CORR_FLAG'] ?? [];
			const rawNphiArr = baseNphi;
			const rawRhobArr = baseRhob;
			if (
				useHc &&
				workbench.lithoParams.logCorrectionMode === 'hc' &&
				wellData.curves['NPHI_HC'] &&
				hcFlagArr.length > 0
			) {
				const rawHcXs: number[] = [];
				const rawHcYs: number[] = [];
				const rawHcIdx: number[] = [];
				for (const idx of indices) {
					const rn = rawNphiArr[idx];
					const rr = rawRhobArr[idx];
					if (
						Number.isFinite(hcFlagArr[idx]) &&
						hcFlagArr[idx] >= 0.5 &&
						typeof rn === 'number' &&
						Number.isFinite(rn) &&
						typeof rr === 'number' &&
						Number.isFinite(rr)
					) {
						rawHcXs.push(rn);
						rawHcYs.push(rr);
						rawHcIdx.push(idx);
					}
				}
				if (rawHcXs.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Raw HC Pre-Shift (${rawHcXs.length})`,
						x: rawHcXs,
						y: rawHcYs,
						customdata: rawHcIdx,
						marker: {
							size: 5.5,
							color: 'rgba(16, 185, 129, 0.18)',
							symbol: 'triangle-up-open',
							line: { color: '#059669', width: 1.2 }
						},
						hovertemplate:
							'Raw HC (Pre-Shift)<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
					});
				}
			}
			if (
				(useBhReconRhob && denFlagArr.length > 0) ||
				(useBhReconNphi && neuFlagArr.length > 0)
			) {
				const rawDenXs: number[] = [];
				const rawDenYs: number[] = [];
				const rawDenIdx: number[] = [];
				let neuRepairedCount = 0;
				for (const idx of indices) {
					const rn = rawNphiArr[idx];
					const rr = rawRhobArr[idx];
					const isDenF = Number.isFinite(denFlagArr[idx]) && denFlagArr[idx] >= 0.5;
					const isNeuF =
						useBhReconNphi && Number.isFinite(neuFlagArr[idx]) && neuFlagArr[idx] >= 0.5;
					if (isNeuF) neuRepairedCount++;
					if (
						(isDenF || isNeuF) &&
						typeof rn === 'number' &&
						Number.isFinite(rn) &&
						typeof rr === 'number' &&
						Number.isFinite(rr)
					) {
						rawDenXs.push(rn);
						rawDenYs.push(rr);
						rawDenIdx.push(idx);
					}
				}
				if (rawDenXs.length > 0) {
					const rawBhLabel =
						neuRepairedCount > 0
							? `Raw Badhole Pre-Recon (${rawDenXs.length})`
							: `Raw Badhole RHOB (${rawDenXs.length})`;
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: rawBhLabel,
						x: rawDenXs,
						y: rawDenYs,
						customdata: rawDenIdx,
						marker: {
							size: 5,
							color: 'rgba(217, 119, 6, 0.18)',
							symbol: 'circle-open',
							line: { color: '#D97706', width: 1.1 }
						},
						hovertemplate:
							'Raw Badhole (Pre-Reconstruct)<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f}<extra></extra>'
					});
				}
			}

			// Ternary SSC triangle & mineral endpoints
			const lp = workbench.lithoParams;
			const maxRhobAxis =
				lp.model === 'carbonate' ? Math.max(2.98, lp.dryDoloRhob + 0.08) : 2.95;
			const { xRange: nphiRhobXRange, yRange: nphiRhobYRange } = nphiRhobAxisRanges({
				fluidNphi: lp.fluidNphi,
				fluidRhob: lp.fluidRhob,
				minRhob,
				maxRhob: maxRhobAxis
			});
			if (lp.enableCoalFlagging) {
				shapes.push({
					type: 'rect',
					xref: 'x',
					yref: 'y',
					x0: lp.coalNphiMin,
					x1: nphiRhobXRange[1],
					y0: nphiRhobYRange[1],
					y1: lp.coalRhobMax,
					fillcolor: 'rgba(30, 41, 59, 0.08)',
					line: { color: '#1E293B', width: 1.2, dash: 'dash' }
				});
			}
			if (lp.model === 'multi_mineral') {
				const activeSet = new Set(lp.minerals.map((m) => m.toUpperCase()));
				const activeSpecs = LITHOLOGY_TRACK_SPECS.filter((s) =>
					activeSet.has(s.mineralName)
				);
				const mx = [...activeSpecs.map((s) => s.nphiEndpoint), lp.fluidNphi];
				const my = [...activeSpecs.map((s) => s.rhobEndpoint), lp.fluidRhob];
				const mLabels = [...activeSpecs.map((s) => s.shortLabel), 'Fluid'];
				const mColors = [...activeSpecs.map((s) => s.strokeHex), '#2563EB'];

				traces.push({
					type: 'scatter',
					mode: 'markers+text',
					name: 'Mineral Endpoints',
					x: mx,
					y: my,
					text: mLabels,
					textposition: 'top center',
					textfont: { family: 'Inter', size: 10, color: '#0F172A' },
					marker: {
						size: 9.5,
						color: mColors,
						symbol: 'diamond',
						line: { color: '#FFFFFF', width: 1.5 }
					}
				});
			} else if (lp.model === 'carbonate') {
				if (lp.carbonateModel === 'single') {
					const isDolo = lp.carbonateType === 'dolostone';
					const mNphi = isDolo ? lp.dryDoloNphi : lp.dryCalcNphi;
					const mRhob = isDolo ? lp.dryDoloRhob : lp.dryCalcRhob;
					const mLabel = isDolo ? 'Dolomite' : 'Calcite';
					const mColor = isDolo ? '#7E22CE' : '#0284C7';
					traces.push({
						type: 'scatter',
						mode: 'lines+markers+text',
						name: `Carbonate (${mLabel}) Endpoints`,
						x: [mNphi, lp.dryClayNphi, lp.fluidNphi, mNphi],
						y: [mRhob, lp.dryClayRhob, lp.fluidRhob, mRhob],
						text: [mLabel, 'Clay', 'Fluid', ''],
						textposition: 'top center',
						textfont: { family: 'Inter', size: 10, color: '#0F172A' },
						line: { color: mColor, width: 1.5, dash: 'dot' },
						marker: {
							size: 9.5,
							color: [mColor, '#475569', '#2563EB', mColor],
							symbol: 'diamond',
							line: { color: '#FFFFFF', width: 1.5 }
						}
					});
				} else {
					traces.push({
						type: 'scatter',
						mode: 'lines+markers+text',
						name: 'Calcite–Dolomite Wedge',
						x: [lp.dryCalcNphi, lp.dryDoloNphi, lp.fluidNphi, lp.dryCalcNphi],
						y: [lp.dryCalcRhob, lp.dryDoloRhob, lp.fluidRhob, lp.dryCalcRhob],
						text: ['Calcite', 'Dolomite', 'Fluid', ''],
						textposition: 'top center',
						textfont: { family: 'Inter', size: 10, color: '#0F172A' },
						line: { color: '#0284C7', width: 1.6, dash: 'dot' },
						marker: {
							size: 9.5,
							color: ['#0284C7', '#7E22CE', '#2563EB', '#0284C7'],
							symbol: 'diamond',
							line: { color: '#FFFFFF', width: 1.5 }
						}
					});
					traces.push({
						type: 'scatter',
						mode: 'lines+markers+text',
						name: 'Dry Clay Reference',
						x: [lp.dryClayNphi, lp.fluidNphi],
						y: [lp.dryClayRhob, lp.fluidRhob],
						text: ['Clay', ''],
						textposition: 'top center',
						textfont: { family: 'Inter', size: 10, color: '#475569' },
						line: { color: '#64748B', width: 1.2, dash: 'dash' },
						marker: {
							size: [9, 0],
							color: ['#475569', '#2563EB'],
							symbol: 'diamond',
							line: { color: '#FFFFFF', width: 1.5 }
						}
					});
				}
			} else if (lp.model === 'sand_shale') {
				traces.push({
					type: 'scatter',
					mode: 'lines+markers+text',
					name: 'Sand-Shale Endpoints',
					x: [lp.drySandNphi, lp.dryClayNphi, lp.fluidNphi, lp.drySandNphi],
					y: [lp.drySandRhob, lp.dryClayRhob, lp.fluidRhob, lp.drySandRhob],
					text: ['Sand', 'Clay', 'Fluid', ''],
					textposition: 'top center',
					textfont: { family: 'Inter', size: 10, color: '#0F172A' },
					line: { color: '#2563EB', width: 1.5, dash: 'dot' },
					marker: {
						size: 9,
						color: ['#CA8A04', '#475569', '#2563EB', '#CA8A04'],
						symbol: 'diamond',
						line: { color: '#FFFFFF', width: 1.5 }
					}
				});
			} else {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Silt Line',
					x: [lp.fluidNphi, lp.drySiltNphi],
					y: [lp.fluidRhob, lp.drySiltRhob],
					line: { color: '#EA580C', width: 1.5, dash: 'dash' },
					hovertemplate: 'Silt Line (θ=%{text}°)<extra></extra>',
					text: [lp.siltLineAngle.toFixed(1), lp.siltLineAngle.toFixed(1)]
				});
				traces.push({
					type: 'scatter',
					mode: 'lines+markers+text',
					name: 'SSC Endpoints',
					x: [
						lp.drySandNphi,
						lp.drySiltNphi,
						lp.dryClayNphi,
						lp.fluidNphi,
						lp.drySandNphi
					],
					y: [
						lp.drySandRhob,
						lp.drySiltRhob,
						lp.dryClayRhob,
						lp.fluidRhob,
						lp.drySandRhob
					],
					text: ['Sand', 'Silt', 'Clay', 'Fluid', ''],
					textposition: 'top center',
					textfont: { family: 'Inter', size: 10, color: '#0F172A' },
					line: { color: '#2563EB', width: 1.5, dash: 'dot' },
					marker: {
						size: 9,
						color: ['#CA8A04', '#EA580C', '#475569', '#2563EB', '#CA8A04'],
						symbol: 'diamond',
						line: { color: '#FFFFFF', width: 1.5 }
					}
				});
			}

			baseLayout.xaxis.title = { text: 'NPHI (v/v)' };
			baseLayout.xaxis.range = nphiRhobXRange;
			baseLayout.yaxis.title = { text: 'RHOB (g/cc)' };
			baseLayout.yaxis.range = nphiRhobYRange; // Standard petrophysical inverted density axis
			baseLayout.shapes = shapes;
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'rhob-pef') {
			const lp = workbench.lithoParams;
			const useU = lp.carbonateLinearizePef;
			const useHc =
				lp.logCorrectionMode === 'hc' && (lp.enableHcCorrection || lp.useHcCorrected);
			const pefArr = wellData.curves['PEF'] ?? [];
			const rhobArr =
				useHc && wellData.curves['RHOB_HC']
					? wellData.curves['RHOB_HC']
					: (wellData.curves['RHOB'] ?? []);
			const grArr = wellData.curves['GR'] ?? [];
			const sampleFlags = resolveSampleFlags(wellData.curves, lp);

			const xs: number[] = [];
			const ys: number[] = [];
			const colors: number[] = [];
			const customIdx: number[] = [];
			const bariteXs: number[] = [];
			const bariteYs: number[] = [];
			const bariteIdx: number[] = [];
			const coalXs: number[] = [];
			const coalYs: number[] = [];
			const coalIdx: number[] = [];
			const tightXs: number[] = [];
			const tightYs: number[] = [];
			const tightIdx: number[] = [];
			const badholeXs: number[] = [];
			const badholeYs: number[] = [];
			const badholeIdx: number[] = [];
			let minRhob = 1.9;
			let maxX = useU ? 16 : 8;

			for (const idx of indices) {
				const pef = pefArr[idx];
				const rhob = rhobArr[idx];
				if (!Number.isFinite(pef) || !Number.isFinite(rhob)) continue;
				const x = useU ? pef * rhob : pef;
				if (rhob < minRhob && rhob > 0.8) minRhob = rhob;
				if (x > maxX && x < (useU ? 35 : 15)) maxX = x;
				const flag = classifySampleFlag(sampleFlags, idx);
				if (flag === 'coal') {
					coalXs.push(x);
					coalYs.push(rhob);
					coalIdx.push(idx);
				} else if (pef > 10.0) {
					bariteXs.push(x);
					bariteYs.push(rhob);
					bariteIdx.push(idx);
				} else if (flag === 'tight') {
					tightXs.push(x);
					tightYs.push(rhob);
					tightIdx.push(idx);
				} else if (flag === 'badhole') {
					badholeXs.push(x);
					badholeYs.push(rhob);
					badholeIdx.push(idx);
				} else {
					xs.push(x);
					ys.push(rhob);
					colors.push(Number.isFinite(grArr[idx]) ? grArr[idx] : 50);
					customIdx.push(idx);
				}
			}

			traces.push({
				type: 'scattergl',
				mode: 'markers',
				name: useU ? 'Log Data (U = PEF × RHOB)' : 'Log Data (PEF)',
				x: xs,
				y: ys,
				customdata: customIdx,
				marker: {
					size: 5,
					color: colors,
					colorscale: 'Earth',
					cmin: 0,
					cmax: 150,
					opacity: 0.78,
					colorbar: { title: { text: 'GR', font: { size: 10 } }, thickness: 10, len: 0.5 }
				},
				hovertemplate: `${useU ? 'U' : 'PEF'}=%{x:.2f}, RHOB=%{y:.3f} g/cc<extra></extra>`
			});

			if (coalXs.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						type: 'scattergl',
						x: coalXs,
						y: coalYs,
						customdata: coalIdx,
						hovertemplate: `COAL<br>${useU ? 'U' : 'PEF'}=%{x:.2f}, RHOB=%{y:.3f} g/cc<extra></extra>`
					})
				);
			}

			if (tightXs.length > 0) {
				traces.push(
					buildTightFlagTrace({
						type: 'scattergl',
						x: tightXs,
						y: tightYs,
						customdata: tightIdx,
						hovertemplate: `TIGHT / CEMENT<br>${useU ? 'U' : 'PEF'}=%{x:.2f}, RHOB=%{y:.3f} g/cc<extra></extra>`
					})
				);
			}

			if (badholeXs.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						type: 'scattergl',
						x: badholeXs,
						y: badholeYs,
						customdata: badholeIdx,
						hovertemplate: `BADHOLE<br>${useU ? 'U' : 'PEF'}=%{x:.2f}, RHOB=%{y:.3f} g/cc<extra></extra>`
					})
				);
			}

			if (bariteXs.length > 0) {
				traces.push({
					type: 'scattergl',
					mode: 'markers',
					name: `Barite / High PEF > 10 (${bariteXs.length})`,
					x: bariteXs,
					y: bariteYs,
					customdata: bariteIdx,
					marker: { size: 6, color: '#D97706', symbol: 'triangle-up', opacity: 0.85 },
					hovertemplate: `Barite / High PEF<br>${useU ? 'U' : 'PEF'}=%{x:.2f}, RHOB=%{y:.3f} g/cc<extra></extra>`
				});
			}

			const calcX = useU ? lp.pefCalc * lp.dryCalcRhob : lp.pefCalc;
			const doloX = useU ? lp.pefDolo * lp.dryDoloRhob : lp.pefDolo;
			const clayX = useU ? lp.pefClay * lp.dryClayRhob : lp.pefClay;
			const fluidX = useU ? lp.pefFluid * lp.fluidRhob : lp.pefFluid;

			traces.push({
				type: 'scatter',
				mode: 'lines+markers+text',
				name: 'Calcite–Dolomite Wedge',
				x: [calcX, doloX, fluidX, calcX],
				y: [lp.dryCalcRhob, lp.dryDoloRhob, lp.fluidRhob, lp.dryCalcRhob],
				text: ['Calcite', 'Dolomite', 'Fluid', ''],
				textposition: 'top center',
				textfont: { family: 'Inter', size: 10, color: '#0F172A' },
				line: { color: '#0284C7', width: 1.6, dash: 'dot' },
				marker: {
					size: 9.5,
					color: ['#0284C7', '#7E22CE', '#2563EB', '#0284C7'],
					symbol: 'diamond',
					line: { color: '#FFFFFF', width: 1.5 }
				}
			});

			traces.push({
				type: 'scatter',
				mode: 'lines+markers+text',
				name: 'Dry Clay Reference',
				x: [clayX, fluidX],
				y: [lp.dryClayRhob, lp.fluidRhob],
				text: ['Clay', ''],
				textposition: 'top center',
				textfont: { family: 'Inter', size: 10, color: '#475569' },
				line: { color: '#64748B', width: 1.2, dash: 'dash' },
				marker: {
					size: [9, 0],
					color: ['#475569', '#2563EB'],
					symbol: 'diamond',
					line: { color: '#FFFFFF', width: 1.5 }
				}
			});

			const pefShapes: any[] = [];
			if (!useU) {
				pefShapes.push({
					type: 'line',
					x0: 10,
					x1: 10,
					y0: 1.0,
					y1: 3.0,
					line: { color: '#D97706', width: 1.2, dash: 'dash' }
				});
			}

			baseLayout.xaxis.title = {
				text: useU ? 'Volumetric Photoelectric U = PEF × RHOB (b/cm³)' : 'PEF (b/e)'
			};
			baseLayout.xaxis.range = [0, Math.max(useU ? 16 : 8, Math.min(useU ? 32 : 12, maxX + 1))];
			baseLayout.yaxis.title = { text: 'RHOB (g/cc)' };
			baseLayout.yaxis.range = [Math.max(2.98, lp.dryDoloRhob + 0.08), Math.min(1.85, Math.max(1.0, minRhob - 0.05))];
			baseLayout.shapes = pefShapes;
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'thomas-stieber') {
			const phitArr = wellData.curves['PHIT'] ?? [];
			const vshTsArr = wellData.curves['VSH_TS'];
			const vclayArr = resolveTsVshArray(
				wellData.curves,
				workbench.tsParams.vshSource,
				workbench.tsParams.vclayShaleEndpoint
			);
			const grArr = wellData.curves['GR'] ?? [];
			const rtArr =
				wellData.curves['RT'] ??
				wellData.curves['RD'] ??
				wellData.curves['RDEP'] ??
				wellData.curves['RDEEP'] ??
				wellData.curves['LLD'] ??
				[];
			const vshLamArr = wellData.curves['VSH_LAM'];
			const vshDisArr = wellData.curves['VSH_DIS'];
			const vshStrArr = wellData.curves['VSH_STR'];
			const phitSandArr = wellData.curves['PHIT_SAND'];
			const tsOobArr = wellData.curves['TS_OOB_FLAG'];
			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
			const rowZones = resolveRowZoneNames(wellData.curves, wellData.tops);
			const focusZone = tsXplotActiveZone;
			const zoneEntry = focusZone ? workbench.tsParams.zoneParams[focusZone] : null;
			const activeZoneDisabled = Boolean(focusZone && zoneEntry && !zoneEntry.enabled);
			const colorBy = workbench.tsParams.xplotColorBy ?? 'gr';
			const showContext = Boolean(focusZone && workbench.tsParams.showContextZones);

			const xs: number[] = [];
			const ys: number[] = [];
			const colors: number[] = [];
			const customIdx: number[] = [];
			const hoverTexts: string[] = [];
			const ctxXs: number[] = [];
			const ctxYs: number[] = [];
			const ctxTexts: string[] = [];
			const coalXs: number[] = [];
			const coalYs: number[] = [];
			const coalIdx: number[] = [];
			const tightXs: number[] = [];
			const tightYs: number[] = [];
			const tightIdx: number[] = [];
			const badholeXs: number[] = [];
			const badholeYs: number[] = [];
			const badholeIdx: number[] = [];
			const byZoneTraces = new Map<
				string,
				{ x: number[]; y: number[]; customdata: number[]; text: string[] }
			>();

			for (const idx of indices) {
				const phi = phitArr[idx];
				let vsh = vshTsArr ? vshTsArr[idx] : Number.NaN;
				if (!Number.isFinite(vsh)) {
					const vc = vclayArr[idx];
					if (Number.isFinite(vc)) {
						vsh = Math.min(1, Math.max(0, vc));
					}
				}
				if (!Number.isFinite(vsh) || !Number.isFinite(phi)) continue;

				const zName = rowZones[idx] || 'Unassigned';
				const inFocus = !focusZone || zName === focusZone;

				if (!inFocus) {
					if (showContext) {
						ctxXs.push(vsh);
						ctxYs.push(phi);
						ctxTexts.push(
							`${zName} (context)<br>Vsh: ${vsh.toFixed(3)} v/v<br>PHIT: ${phi.toFixed(3)} v/v`
						);
					}
					continue;
				}

				const flag = classifySampleFlag(sampleFlags, idx);
				if (flag === 'coal') {
					coalXs.push(vsh);
					coalYs.push(phi);
					coalIdx.push(idx);
				} else if (flag === 'tight') {
					tightXs.push(vsh);
					tightYs.push(phi);
					tightIdx.push(idx);
				} else if (flag === 'badhole') {
					badholeXs.push(vsh);
					badholeYs.push(phi);
					badholeIdx.push(idx);
				} else {
					const vlam = vshLamArr?.[idx];
					const vdis = vshDisArr?.[idx];
					const vstr = vshStrArr?.[idx];
					const ps = phitSandArr?.[idx];
					const oob = tsOobArr?.[idx];
					const rtVal = rtArr[idx];
					let hText = `${zName !== 'Unassigned' ? `Zone: ${zName}<br>` : ''}Vsh: ${vsh.toFixed(3)} v/v<br>PHIT: ${phi.toFixed(3)} v/v`;
					if (typeof rtVal === 'number' && Number.isFinite(rtVal) && rtVal > 0) {
						hText += `<br>Rt: ${rtVal.toFixed(2)} Ω·m`;
					}
					if (typeof vlam === 'number' && Number.isFinite(vlam)) {
						const dStr =
							typeof vdis === 'number' && Number.isFinite(vdis) ? vdis.toFixed(3) : '—';
						const sStr =
							typeof vstr === 'number' && Number.isFinite(vstr) ? vstr.toFixed(3) : '—';
						const pStr =
							typeof ps === 'number' && Number.isFinite(ps) ? ps.toFixed(3) : '—';
						hText += `<br>Vlam: ${vlam.toFixed(3)} · Vdis: ${dStr} · Vstr: ${sStr}`;
						hText += `<br>Φsand: ${pStr} v/v${typeof oob === 'number' && oob >= 0.5 ? ' (OOB)' : ''}`;
					}
					if (colorBy === 'zone') {
						let bucket = byZoneTraces.get(zName);
						if (!bucket) {
							bucket = { x: [], y: [], customdata: [], text: [] };
							byZoneTraces.set(zName, bucket);
						}
						bucket.x.push(vsh);
						bucket.y.push(phi);
						bucket.customdata.push(idx);
						bucket.text.push(hText);
					} else {
						xs.push(vsh);
						ys.push(phi);
						if (colorBy === 'rt') {
							colors.push(
								typeof rtVal === 'number' && Number.isFinite(rtVal) && rtVal > 0.05
									? Math.log10(rtVal)
									: Number.NaN
							);
						} else {
							colors.push(Number.isFinite(grArr[idx]) ? grArr[idx] : vsh * 150);
						}
						customIdx.push(idx);
						hoverTexts.push(hText);
					}
				}
			}

			if (ctxXs.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'Other Zones (Context)',
					x: ctxXs,
					y: ctxYs,
					text: ctxTexts,
					marker: {
						size: 4,
						color: '#94A3B8',
						opacity: 0.18
					},
					hovertemplate: '%{text}<extra></extra>'
				});
			}

			if (colorBy === 'zone') {
				let zColorIdx = 0;
				for (const [zLabel, b] of byZoneTraces.entries()) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: zLabel,
						x: b.x,
						y: b.y,
						customdata: b.customdata,
						text: b.text,
						marker: {
							size: 5.8,
							color: TS_ZONE_PALETTE[zColorIdx % TS_ZONE_PALETTE.length],
							opacity: 0.82
						},
						hovertemplate: '%{text}<extra></extra>'
					});
					zColorIdx++;
				}
			} else {
				const isRtColor = colorBy === 'rt';
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: focusZone
						? `${focusZone} (${isRtColor ? 'log10 Rt' : 'GR'})`
						: isRtColor
							? 'Log Data (Color: log10 Rt)'
							: 'Log Data (Color: GR)',
					x: xs,
					y: ys,
					customdata: customIdx,
					text: hoverTexts,
					marker: {
						size: 5.5,
						color: colors,
						colorscale: isRtColor ? 'Portland' : 'Viridis',
						opacity: 0.84,
						colorbar: {
							title: { text: isRtColor ? 'log₁₀(Rt)' : 'GR', font: { size: 9 } },
							thickness: 10,
							len: 0.75,
							tickfont: { family: 'JetBrains Mono', size: 8 }
						}
					},
					hovertemplate: '%{text}<extra></extra>'
				});
			}

			if (coalXs.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coalXs,
						y: coalYs,
						customdata: coalIdx,
						hovertemplate:
							'COAL (nullified in TS)<br>Vsh: %{x:.3f} v/v<br>PHIT: %{y:.3f} v/v<extra></extra>'
					})
				);
			}

			if (tightXs.length > 0) {
				traces.push(
					buildTightFlagTrace({
						x: tightXs,
						y: tightYs,
						customdata: tightIdx,
						hovertemplate:
							'TIGHT<br>Vsh: %{x:.3f} v/v<br>PHIT: %{y:.3f} v/v<extra></extra>'
					})
				);
			}

			if (badholeXs.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: badholeXs,
						y: badholeYs,
						customdata: badholeIdx,
						hovertemplate: 'BADHOLE<br>Vsh: %{x:.3f} v/v<br>PHIT: %{y:.3f} v/v<extra></extra>'
					})
				);
			}

			const phiSand = zoneEntry?.drySandPoro ?? workbench.tsParams.drySandPoro;
			const phiShale = zoneEntry?.dryShalePoro ?? workbench.tsParams.dryShalePoro;
			const A: [number, number] = [0, phiSand];
			const B: [number, number] = [1, phiShale];
			const C: [number, number] = [phiSand, Number((phiSand * phiShale).toFixed(4))];
			const D: [number, number] = [
				Number((1 - phiSand).toFixed(4)),
				Number((phiSand + (1 - phiSand) * phiShale).toFixed(4))
			];

			// Subtle domain shading for valid Thomas-Stieber parallelogram (A-C-B-D)
			shapes.push({
				type: 'path',
				xref: 'x',
				yref: 'y',
				layer: 'below',
				path: `M ${A[0]},${A[1]} L ${C[0]},${C[1]} L ${B[0]},${B[1]} Z`,
				fillcolor: activeZoneDisabled
					? 'rgba(148, 163, 184, 0.05)'
					: 'rgba(13, 148, 136, 0.045)',
				line: { width: 0 }
			});
			shapes.push({
				type: 'path',
				xref: 'x',
				yref: 'y',
				layer: 'below',
				path: `M ${A[0]},${A[1]} L ${D[0]},${D[1]} L ${B[0]},${B[1]} Z`,
				fillcolor: activeZoneDisabled
					? 'rgba(148, 163, 184, 0.035)'
					: 'rgba(220, 38, 38, 0.032)',
				line: { width: 0 }
			});

			// Light Φe = 0 (clay-bound water limit) reference ray from origin (0,0) to C
			shapes.push({
				type: 'line',
				xref: 'x',
				yref: 'y',
				x0: 0,
				y0: 0,
				x1: C[0],
				y1: C[1],
				line: { color: 'rgba(100, 116, 139, 0.4)', width: 1.1, dash: 'dot' }
			});

			const tsAnnotations: Array<Record<string, unknown>> = [];

			// Laminated & Φsand isolines inside the lower dispersed triangle (A-B-C)
			// and dual structural-laminated isolines inside the upper structural triangle (A-B-D)
			for (const t of [0.2, 0.4, 0.6, 0.8]) {
				const diagX = A[0] + t * (B[0] - A[0]);
				const diagY = A[1] + t * (B[1] - A[1]);

				// Lower triangle: constant Vsh,lam isoline (parallel to A-C)
				const lamLowX1 = C[0] + t * (B[0] - C[0]);
				const lamLowY1 = C[1] + t * (B[1] - C[1]);
				shapes.push({
					type: 'line',
					xref: 'x',
					yref: 'y',
					x0: diagX,
					y0: diagY,
					x1: lamLowX1,
					y1: lamLowY1,
					line: {
						color: activeZoneDisabled
							? 'rgba(100, 116, 139, 0.22)'
							: 'rgba(37, 99, 235, 0.38)',
						width: 1,
						dash: 'dot'
					}
				});
				// Label Vsh,lam % along the A-B laminated diagonal with frosted pill for readability
				tsAnnotations.push({
					x: diagX,
					y: diagY,
					xref: 'x',
					yref: 'y',
					text: t === 0.2 ? 'Vlam 20%' : `${Math.round(t * 100)}%`,
					showarrow: false,
					xanchor: 'center',
					yanchor: 'middle',
					bgcolor: 'rgba(239, 246, 255, 0.92)',
					bordercolor: activeZoneDisabled
						? 'rgba(100, 116, 139, 0.35)'
						: 'rgba(37, 99, 235, 0.45)',
					borderwidth: 1,
					borderpad: 1.5,
					font: {
						family: 'JetBrains Mono',
						size: 8.5,
						color: activeZoneDisabled ? '#64748B' : '#1E40AF'
					}
				});

				// Lower triangle: constant Φsand isoline (radiating from B to A-C)
				const disX0 = A[0] + t * (C[0] - A[0]);
				const disY0 = A[1] + t * (C[1] - A[1]);
				shapes.push({
					type: 'line',
					xref: 'x',
					yref: 'y',
					x0: disX0,
					y0: disY0,
					x1: B[0],
					y1: B[1],
					line: {
						color: activeZoneDisabled
							? 'rgba(100, 116, 139, 0.22)'
							: 'rgba(13, 148, 136, 0.42)',
						width: 1.05,
						dash: 'dot'
					}
				});
				tsAnnotations.push({
					x: disX0,
					y: disY0,
					xref: 'x',
					yref: 'y',
					text: `Φs ${Math.round(disY0 * 100)}%`,
					showarrow: false,
					xanchor: 'right',
					yanchor: 'middle',
					xshift: -5,
					bgcolor: 'rgba(240, 253, 250, 0.94)',
					bordercolor: activeZoneDisabled
						? 'rgba(100, 116, 139, 0.35)'
						: 'rgba(13, 148, 136, 0.5)',
					borderwidth: 1,
					borderpad: 1.5,
					font: {
						family: 'JetBrains Mono',
						size: 8.5,
						color: activeZoneDisabled ? '#64748B' : '#0F766E'
					}
				});

				// Upper structural triangle (A-B-D) dual isolines
				if (showTsStructuralGrid) {
					const lamHiX1 = D[0] + t * (B[0] - D[0]);
					const lamHiY1 = D[1] + t * (B[1] - D[1]);
					shapes.push({
						type: 'line',
						xref: 'x',
						yref: 'y',
						x0: diagX,
						y0: diagY,
						x1: lamHiX1,
						y1: lamHiY1,
						line: { color: 'rgba(37, 99, 235, 0.24)', width: 1, dash: 'dot' }
					});
					const strX0 = A[0] + t * (D[0] - A[0]);
					const strY0 = A[1] + t * (D[1] - A[1]);
					shapes.push({
						type: 'line',
						xref: 'x',
						yref: 'y',
						x0: strX0,
						y0: strY0,
						x1: B[0],
						y1: B[1],
						line: { color: 'rgba(220, 38, 38, 0.28)', width: 1.05, dash: 'dot' }
					});
					tsAnnotations.push({
						x: strX0,
						y: strY0,
						xref: 'x',
						yref: 'y',
						text: `Φs ${Math.round(strY0 * 100)}%`,
						showarrow: false,
						xanchor: 'center',
						yanchor: 'bottom',
						yshift: 5,
						bgcolor: 'rgba(255, 241, 242, 0.94)',
						bordercolor: activeZoneDisabled
							? 'rgba(100, 116, 139, 0.35)'
							: 'rgba(220, 38, 38, 0.45)',
						borderwidth: 1,
						borderpad: 1.5,
						font: {
							family: 'JetBrains Mono',
							size: 8.5,
							color: activeZoneDisabled ? '#64748B' : '#B91C1C'
						}
					});
				}
			}

			// Subtle domain watermarks (or disabled-zone banner)
			tsAnnotations.push({
				x: (A[0] + B[0] + C[0]) / 3,
				y: (A[1] + B[1] + C[1]) / 3,
				xref: 'x',
				yref: 'y',
				text: 'Dispersed + Laminated',
				showarrow: false,
				font: { family: 'Inter', size: 9, color: 'rgba(15, 118, 110, 0.65)' }
			});
			tsAnnotations.push({
				x: (A[0] + B[0] + D[0]) / 3,
				y: (A[1] + B[1] + D[1]) / 3,
				xref: 'x',
				yref: 'y',
				text: 'Structural + Laminated (or Gas/HC)',
				showarrow: false,
				font: { family: 'Inter', size: 9, color: 'rgba(185, 28, 28, 0.6)' }
			});
			if (activeZoneDisabled && focusZone) {
				tsAnnotations.push({
					x: 0.5,
					y: 0.98,
					xref: 'paper',
					yref: 'paper',
					text: `TS Disabled for ${focusZone} (Conventional Bulk)`,
					showarrow: false,
					xanchor: 'center',
					yanchor: 'top',
					bgcolor: 'rgba(241, 245, 249, 0.95)',
					bordercolor: '#94A3B8',
					borderwidth: 1,
					borderpad: 3,
					font: { family: 'Inter', size: 10, color: '#475569' }
				});
			}

			const edgeDash = activeZoneDisabled ? 'dash' : 'solid';
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Laminated Shale (A–B)',
				x: [A[0], B[0]],
				y: [A[1], B[1]],
				line: { color: activeZoneDisabled ? '#94A3B8' : '#2563EB', width: 2.0, dash: edgeDash },
				hoverinfo: 'skip'
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Dispersed (A–C)',
				x: [A[0], C[0]],
				y: [A[1], C[1]],
				line: { color: activeZoneDisabled ? '#94A3B8' : '#0D9488', width: 2.0, dash: edgeDash },
				hoverinfo: 'skip'
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Structural (A–D)',
				x: [A[0], D[0]],
				y: [A[1], D[1]],
				line: { color: activeZoneDisabled ? '#94A3B8' : '#DC2626', width: 2.0, dash: edgeDash },
				hoverinfo: 'skip'
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Structural Envelope (D–B)',
				x: [D[0], B[0]],
				y: [D[1], B[1]],
				line: {
					color: activeZoneDisabled ? '#94A3B8' : '#DC2626',
					width: 1.5,
					dash: 'dash'
				},
				hoverinfo: 'skip'
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Clay-Supported (C–B, Φe=0)',
				x: [C[0], B[0]],
				y: [C[1], B[1]],
				line: { color: '#475569', width: 1.5, dash: 'dash' },
				hoverinfo: 'skip'
			});

			const tsVertices: Array<{
				key: 'A' | 'B' | 'C' | 'D';
				legendName: string;
				hoverText: string;
				coord: [number, number];
				color: string;
				badgeBg: string;
				badgeText: string;
				xanchor: 'left' | 'center' | 'right';
				yanchor: 'top' | 'middle' | 'bottom';
				xshift: number;
				yshift: number;
			}> = [
				{
					key: 'A',
					legendName: `A · Clean Sand (Φmax=${phiSand.toFixed(2)})`,
					hoverText: `Vertex A — Clean Sand${focusZone ? ` (${focusZone})` : ''}<br>Vsh: 0.000 v/v<br>PHIT (Φmax): ${phiSand.toFixed(3)} v/v`,
					coord: A,
					color: '#CA8A04',
					badgeBg: 'rgba(254, 252, 232, 0.96)',
					badgeText: '#92400E',
					xanchor: 'right',
					yanchor: 'middle',
					xshift: -8,
					yshift: 0
				},
				{
					key: 'B',
					legendName: `B · Pure Shale (Φsh=${phiShale.toFixed(2)})`,
					hoverText: `Vertex B — Pure Shale${focusZone ? ` (${focusZone})` : ''}<br>Vsh: 1.000 v/v<br>PHIT (Φsh): ${phiShale.toFixed(3)} v/v`,
					coord: B,
					color: '#475569',
					badgeBg: 'rgba(248, 250, 252, 0.96)',
					badgeText: '#0F172A',
					xanchor: 'left',
					yanchor: 'middle',
					xshift: 8,
					yshift: 0
				},
				{
					key: 'C',
					legendName: `C · Dispersed (${C[0].toFixed(2)}, ${C[1].toFixed(3)})`,
					hoverText: `Vertex C — Max Dispersed (Pore-Filling)<br>Vsh: ${C[0].toFixed(3)} v/v<br>PHIT: ${C[1].toFixed(3)} v/v`,
					coord: C,
					color: '#0D9488',
					badgeBg: 'rgba(240, 253, 250, 0.96)',
					badgeText: '#0F766E',
					xanchor: 'center',
					yanchor: 'top',
					xshift: 0,
					yshift: -8
				},
				{
					key: 'D',
					legendName: `D · Structural (${D[0].toFixed(2)}, ${D[1].toFixed(3)})`,
					hoverText: `Vertex D — Max Structural (Grain-Replacing)<br>Vsh: ${D[0].toFixed(3)} v/v<br>PHIT: ${D[1].toFixed(3)} v/v`,
					coord: D,
					color: '#DC2626',
					badgeBg: 'rgba(255, 241, 242, 0.96)',
					badgeText: '#991B1B',
					xanchor: 'center',
					yanchor: 'bottom',
					xshift: 0,
					yshift: 8
				}
			];

			for (const v of tsVertices) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: v.legendName,
					x: [v.coord[0]],
					y: [v.coord[1]],
					marker: {
						size: 10,
						color: v.color,
						symbol: 'diamond',
						line: { color: '#FFFFFF', width: 1.5 }
					},
					hovertemplate: `${v.hoverText}<extra></extra>`
				});
				tsAnnotations.push({
					x: v.coord[0],
					y: v.coord[1],
					xref: 'x',
					yref: 'y',
					text: `<b>${v.key}</b>`,
					showarrow: false,
					xanchor: v.xanchor,
					yanchor: v.yanchor,
					xshift: v.xshift,
					yshift: v.yshift,
					bgcolor: v.badgeBg,
					bordercolor: v.color,
					borderwidth: 1.2,
					borderpad: 2.5,
					font: { family: 'Inter', size: 10.5, color: v.badgeText }
				});
			}

			baseLayout.xaxis.title = { text: 'Vshale (v/v)' };
			baseLayout.xaxis.range = [-0.11, 1.09];
			baseLayout.yaxis.title = { text: 'Total Porosity PHIT (v/v)' };
			baseLayout.yaxis.range = [0, Math.max(0.42, phiSand + (1 - phiSand) * phiShale + 0.08)];
			// Dynamically reserve top margin for wrapped horizontal legend items so legend never covers the top of the plot
			const tsLegendCount = traces.filter((t) => t.showlegend !== false && t.name).length;
			const plotWidthPx = Math.max(260, plotEl?.clientWidth ?? 600);
			const approxCols = Math.max(1, Math.floor((plotWidthPx - 60) / 165));
			const approxRows = Math.ceil(tsLegendCount / approxCols);
			baseLayout.margin = {
				...baseLayout.margin,
				t: Math.max(36, approxRows * 20 + 14)
			};
			baseLayout.legend = {
				...baseLayout.legend,
				y: 1.02,
				yanchor: 'bottom',
				font: { family: 'Inter', size: 9.5, color: '#334155' }
			};
			baseLayout.uirevision = `thomas-stieber-${workbench.projectId}-${workbench.wellId}-${workbench.tsParams.mode}-${focusZone ?? 'all'}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
			baseLayout.shapes = shapes;
			baseLayout.annotations = tsAnnotations;
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'klein-anisotropy') {
			const triax = detectTriaxialCurves(wellData.curves);
			const rowZones = resolveRowZoneNames(wellData.curves, wellData.tops);
			const focusZone = tsXplotActiveZone;
			const zoneEntry = focusZone ? workbench.tsParams.zoneParams[focusZone] : null;
			const rhSh = Math.max(0.2, zoneEntry?.rhShale ?? workbench.tsParams.rhShale);
			const rvSh = Math.max(rhSh, zoneEntry?.rvShale ?? workbench.tsParams.rvShale);
			const rsandPrior = Math.max(0.5, zoneEntry?.rsand ?? workbench.tsParams.rsand);
			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);

			const rvArr = triax.rvCurve ? (wellData.curves[triax.rvCurve] ?? []) : [];
			const rhArr = triax.rhCurve ? (wellData.curves[triax.rhCurve] ?? []) : [];
			const vshLamArr = wellData.curves['VSH_LAM'] ?? [];
			const rsandTsArr = wellData.curves['RSAND_TS'] ?? [];
			const grArr = wellData.curves['GR'] ?? [];

			const xs: number[] = [];
			const ys: number[] = [];
			const colors: number[] = [];
			const customIdx: number[] = [];
			const hoverTexts: string[] = [];
			const coalXs: number[] = [];
			const coalYs: number[] = [];
			const coalIdx: number[] = [];
			const badholeXs: number[] = [];
			const badholeYs: number[] = [];
			const badholeIdx: number[] = [];

			const isMeasured = triax.hasPair;
			for (const idx of indices) {
				const zName = rowZones[idx] || 'Unassigned';
				if (focusZone && zName !== focusZone) continue;

				let rhVal = Number.NaN;
				let rvVal = Number.NaN;
				const vlam = vshLamArr[idx];
				const rsandEff =
					typeof rsandTsArr[idx] === 'number' && Number.isFinite(rsandTsArr[idx]) && rsandTsArr[idx] > 0.05
						? rsandTsArr[idx]
						: rsandPrior;

				if (isMeasured) {
					rhVal = rhArr[idx];
					rvVal = rvArr[idx];
				} else if (typeof vlam === 'number' && Number.isFinite(vlam)) {
					const vl = Math.max(0, Math.min(0.99, vlam));
					const ch = vl / rhSh + (1 - vl) / rsandEff;
					rhVal = 1 / Math.max(ch, 1e-6);
					rvVal = vl * rvSh + (1 - vl) * rsandEff;
				}
				if (!Number.isFinite(rhVal) || !Number.isFinite(rvVal) || rhVal <= 0.05 || rvVal <= 0.05) {
					continue;
				}
				const flag = classifySampleFlag(sampleFlags, idx);
				if (flag === 'coal') {
					coalXs.push(rhVal);
					coalYs.push(rvVal);
					coalIdx.push(idx);
				} else if (flag === 'badhole') {
					badholeXs.push(rhVal);
					badholeYs.push(rvVal);
					badholeIdx.push(idx);
				} else {
					xs.push(rhVal);
					ys.push(rvVal);
					colors.push(
						typeof vlam === 'number' && Number.isFinite(vlam)
							? vlam
							: Number.isFinite(grArr[idx])
								? grArr[idx] / 150
								: 0.5
					);
					customIdx.push(idx);
					const aniso = Math.sqrt(Math.max(rvVal / rhVal, 1e-4));
					hoverTexts.push(
						`${zName !== 'Unassigned' ? `Zone: ${zName}<br>` : ''}Rh: ${rhVal.toFixed(2)} Ω·m<br>Rv: ${rvVal.toFixed(2)} Ω·m<br>λ = √(Rv/Rh): ${aniso.toFixed(2)}${typeof vlam === 'number' && Number.isFinite(vlam) ? `<br>Vlam: ${vlam.toFixed(3)} v/v` : ''}`
					);
				}
			}

			// Klein–Martin–Allen (1997) / Hagiwara (1995) anisotropic butterfly grid
			const kleinAnnotations: Array<Record<string, unknown>> = [];
			const rsandCurves = [2, 5, 10, 20, 50, 100];
			for (const rSd of rsandCurves) {
				if (rSd <= rhSh * 1.1) continue;
				const gx: number[] = [];
				const gy: number[] = [];
				for (let k = 0; k <= 30; k++) {
					const vl = k / 30;
					const rh = 1 / (vl / rhSh + (1 - vl) / rSd);
					const rv = vl * rvSh + (1 - vl) * rSd;
					gx.push(rh);
					gy.push(rv);
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: rSd === 20 ? 'Const Rsand (Klein)' : `Rsand=${rSd}`,
					showlegend: rSd === 20,
					x: gx,
					y: gy,
					line: { color: 'rgba(13, 148, 136, 0.45)', width: 1.15, dash: 'dot' },
					hoverinfo: 'skip'
				});
				kleinAnnotations.push({
					x: Math.log10(rSd),
					y: Math.log10(rSd),
					xref: 'x',
					yref: 'y',
					text: `${rSd} Ω·m`,
					showarrow: false,
					xanchor: 'left',
					yanchor: 'top',
					xshift: 4,
					yshift: -2,
					bgcolor: 'rgba(240, 253, 250, 0.9)',
					bordercolor: 'rgba(13, 148, 136, 0.4)',
					borderwidth: 0.8,
					borderpad: 1,
					font: { family: 'JetBrains Mono', size: 8, color: '#0F766E' }
				});
			}

			// Constant Vsh,lam curves across Rsand in [0.5, 200] ohm.m
			for (const vl of [0.2, 0.4, 0.6, 0.8]) {
				const lx: number[] = [];
				const ly: number[] = [];
				for (let k = 0; k <= 28; k++) {
					const rSd = Math.pow(10, -0.2 + (k / 28) * 2.5);
					const rh = 1 / (vl / rhSh + (1 - vl) / rSd);
					const rv = vl * rvSh + (1 - vl) * rSd;
					lx.push(rh);
					ly.push(rv);
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: vl === 0.4 ? 'Const Vlam (20–80%)' : `Vlam=${Math.round(vl * 100)}%`,
					showlegend: vl === 0.4,
					x: lx,
					y: ly,
					line: { color: 'rgba(37, 99, 235, 0.42)', width: 1.1, dash: 'dash' },
					hoverinfo: 'skip'
				});
				const rLabel = 80;
				const rhLbl = 1 / (vl / rhSh + (1 - vl) / rLabel);
				const rvLbl = vl * rvSh + (1 - vl) * rLabel;
				kleinAnnotations.push({
					x: Math.log10(rhLbl),
					y: Math.log10(rvLbl),
					xref: 'x',
					yref: 'y',
					text: `${Math.round(vl * 100)}%`,
					showarrow: false,
					bgcolor: 'rgba(239, 246, 255, 0.92)',
					bordercolor: 'rgba(37, 99, 235, 0.45)',
					borderwidth: 0.8,
					borderpad: 1,
					font: { family: 'JetBrains Mono', size: 8, color: '#1E40AF' }
				});
			}

			// Isotropic 1:1 line (Rv = Rh)
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Isotropic (Rv = Rh)',
				x: [0.2, 500],
				y: [0.2, 500],
				line: { color: '#475569', width: 1.5, dash: 'dash' },
				hoverinfo: 'skip'
			});

			// Pure shale anchor (Rh,sh, Rv,sh)
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Shale (${rhSh.toFixed(2)}, ${rvSh.toFixed(2)} Ω·m)`,
				x: [rhSh],
				y: [rvSh],
				marker: {
					size: 10,
					color: '#475569',
					symbol: 'diamond',
					line: { color: '#FFFFFF', width: 1.5 }
				},
				hovertemplate: `Pure Shale Anchor<br>Rh,sh: ${rhSh.toFixed(2)} Ω·m<br>Rv,sh: ${rvSh.toFixed(2)} Ω·m<extra></extra>`
			});

			// Data scatter
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: isMeasured
					? `Measured ${triax.rvCurve}/${triax.rhCurve}${focusZone ? ` (${focusZone})` : ''}`
					: `Modeled (Rv, Rh)${focusZone ? ` (${focusZone})` : ''}`,
				x: xs,
				y: ys,
				customdata: customIdx,
				text: hoverTexts,
				marker: {
					size: 5.5,
					color: colors,
					colorscale: 'Viridis',
					cmin: 0,
					cmax: 1,
					opacity: 0.84,
					colorbar: {
						title: { text: 'Vlam', font: { size: 9 } },
						thickness: 10,
						len: 0.75,
						tickfont: { family: 'JetBrains Mono', size: 8 }
					}
				},
				hovertemplate: '%{text}<extra></extra>'
			});

			if (coalXs.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coalXs,
						y: coalYs,
						customdata: coalIdx,
						hovertemplate:
							'COAL<br>Rh: %{x:.2f} Ω·m<br>Rv: %{y:.2f} Ω·m<extra></extra>'
					})
				);
			}
			if (badholeXs.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: badholeXs,
						y: badholeYs,
						customdata: badholeIdx,
						hovertemplate:
							'BADHOLE<br>Rh: %{x:.2f} Ω·m<br>Rv: %{y:.2f} Ω·m<extra></extra>'
					})
				);
			}

			if (!isMeasured) {
				kleinAnnotations.push({
					x: 0.5,
					y: 0.98,
					xref: 'paper',
					yref: 'paper',
					text: 'Modeled (Rv, Rh) from TS · Load triaxial RV/RH for measured tensor inversion',
					showarrow: false,
					xanchor: 'center',
					yanchor: 'top',
					bgcolor: 'rgba(241, 245, 249, 0.94)',
					bordercolor: '#94A3B8',
					borderwidth: 1,
					borderpad: 2.5,
					font: { family: 'Inter', size: 9, color: '#334155' }
				});
			}

			baseLayout.xaxis.type = 'log';
			baseLayout.yaxis.type = 'log';
			baseLayout.xaxis.title = { text: 'Horizontal Resistivity Rh (Ω·m)' };
			baseLayout.yaxis.title = { text: 'Vertical Resistivity Rv (Ω·m)' };
			baseLayout.xaxis.range = [-0.5, 2.5];
			baseLayout.yaxis.range = [-0.5, 2.6];
			baseLayout.margin = { ...baseLayout.margin, t: 56 };
			baseLayout.annotations = kleinAnnotations;
			baseLayout.uirevision = `klein-anisotropy-${workbench.projectId}-${workbench.wellId}-${focusZone ?? 'all'}`;
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'perm-parity') {
			const parity = computePermParity();
			const [minExp, maxExp] = computePermAxisExponents(
				parity?.allX ?? [],
				parity?.allY ?? []
			);
			const minVal = Math.pow(10, minExp);
			const maxVal = Math.pow(10, maxExp);
			const permLbl = parity?.permLbl ?? 'CPERM';
			const predLbl = parity?.predLbl ?? 'PERM_TRANS';

			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: '1:1 Parity',
				x: [minVal, maxVal],
				y: [minVal, maxVal],
				line: { color: '#0F172A', width: 1.6 }
			});
			const halfDecFactor = Math.pow(10, 0.5);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: '±0.5 dec (×3.16)',
				x: [minVal, maxVal, null, minVal, maxVal],
				y: [
					minVal * halfDecFactor,
					maxVal * halfDecFactor,
					null,
					minVal / halfDecFactor,
					maxVal / halfDecFactor
				],
				line: { color: '#94A3B8', width: 1.1, dash: 'dash' },
				hoverinfo: 'skip'
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: '±1.0 dec (×10)',
				x: [minVal, maxVal, null, minVal, maxVal],
				y: [minVal * 10, maxVal * 10, null, minVal / 10, maxVal / 10],
				line: { color: '#CBD5E1', width: 1.0, dash: 'dot' },
				hoverinfo: 'skip'
			});

			if (parity && parity.fitSlope !== null && parity.fitIntercept !== null) {
				const y0 = Math.pow(10, parity.fitSlope * minExp + parity.fitIntercept);
				const y1 = Math.pow(10, parity.fitSlope * maxExp + parity.fitIntercept);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Fit (slope=${fmtNum(parity.fitSlope, 2)})`,
					x: [minVal, maxVal],
					y: [y0, y1],
					line: { color: '#7C3AED', width: 1.8, dash: 'dot' }
				});
			}

			if (parity) {
				const sortedGrouped = [...parity.grouped.entries()].sort(([a], [b]) => {
					if (a === 0 && b !== 0) return 1;
					if (b === 0 && a !== 0) return -1;
					return a - b;
				});
				for (const [rf, g] of sortedGrouped) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name:
							rf === 0
								? `Non-Res (${permLbl}×${predLbl})`
								: `RT ${rf} (${permLbl}×${predLbl})`,
						x: g.x,
						y: g.y,
						text: g.wells.map(
							(w, idx) =>
								`${w} @ ${Number.isFinite(g.depths[idx]) ? fmtNum(toDispDepth(g.depths[idx]), 2) : '—'}${dUnit}<br>` +
								`${permLbl}: ${fmtNum(g.x[idx], 2)} mD | ${predLbl}: ${fmtNum(g.y[idx], 2)} mD<br>` +
								`Δlog₁₀: ${Math.log10(g.y[idx]) - Math.log10(g.x[idx]) >= 0 ? '+' : ''}${fmtNum(Math.log10(g.y[idx]) - Math.log10(g.x[idx]), 3)} dec`
						),
						hovertemplate: '%{text}<extra></extra>',
						marker: {
							size: 6.5,
							symbol: 'diamond',
							color: getRockTypeColor(rf),
							line: { color: '#0F172A', width: 0.7 }
						}
					});
				}
			}

			baseLayout.xaxis.title = { text: `Measured Core Permeability — ${permLbl} (mD)` };
			baseLayout.xaxis.type = 'log';
			baseLayout.xaxis.range = [minExp, maxExp];
			baseLayout.yaxis.title = { text: `Transformed Permeability — ${predLbl} (mD)` };
			baseLayout.yaxis.type = 'log';
			baseLayout.yaxis.range = [minExp, maxExp];
			baseLayout.margin = { l: 54, r: 16, t: 24, b: 82 };
			baseLayout.legend = {
				orientation: 'h',
				x: 0,
				y: -0.2,
				xanchor: 'left',
				yanchor: 'top',
				font: { family: 'Inter', size: 10, color: '#334155' }
			};
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'phi-k') {
			// Check if Cloud Transform Variogram & Distribution QC sub-view is active
			if (
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'perm-transform' &&
				projectData.permTransformPlotView === 'cloud-qc' &&
				projectData.permTransformResult?.cloud_diagnostics
			) {
				const cDiag = projectData.permTransformResult.cloud_diagnostics;
				const vDiag = cDiag.variogram;
				const qc = cDiag.qc;
				const hist = qc?.histogram;
				const qcTraces: any[] = [];
				const qcShapes: any[] = [];
				const qcAnnotations: any[] = [];

				const effRange = Number(vDiag?.active_range ?? cDiag.vertical_range);
				const effNugget = Number(vDiag?.active_nugget ?? cDiag.nugget);
				const rawModel = String(vDiag?.model ?? cDiag.variogram_model ?? 'exponential');
				const modelLabel = rawModel.charAt(0).toUpperCase() + rawModel.slice(1);

				const expLags = vDiag?.lags ?? [];
				const expGamma = vDiag?.semivariance ?? [];
				const modLags = vDiag?.model_lags ?? [];
				const modGamma = vDiag?.model_gamma ?? [];

				const maxLagPlot = Math.max(
					modLags.length ? Math.max(...modLags) : 0,
					expLags.length ? Math.max(...expLags) : 0,
					Number.isFinite(effRange) && effRange > 0 ? effRange * 2.5 : 10,
					1
				);
				const maxGammaObs = Math.max(
					1.0,
					expGamma.length ? Math.max(...expGamma) : 0,
					modGamma.length ? Math.max(...modGamma) : 0
				);
				const yMaxVar = Math.max(1.25, maxGammaObs * 1.15);

				// Left panel (x / y): 1D Vertical Experimental & Fitted Semivariogram
				if (expLags.length) {
					const counts = vDiag?.lag_counts ?? [];
					const maxCnt = counts.length ? Math.max(...counts, 1) : 1;
					const markerSizes = expLags.map((_, idx) => {
						const cnt = counts[idx];
						if (!Number.isFinite(cnt) || maxCnt <= 1) return 7.5;
						return 6.5 + 4.5 * Math.sqrt(Math.max(0, cnt) / maxCnt);
					});
					qcTraces.push({
						type: 'scatter',
						mode: 'markers',
						name: 'Experimental γ(h)',
						x: expLags,
						y: expGamma,
						xaxis: 'x',
						yaxis: 'y',
						text: expLags.map(
							(lag, idx) =>
								`<b>Experimental Lag</b><br>Lag h: ${fmtNum(lag, 2)}<br>Semivariance γ(h): ${fmtNum(expGamma[idx], 3)}<br>Pairs: ${counts[idx] != null ? counts[idx].toLocaleString() : '—'}`
						),
						hovertemplate: '%{text}<extra></extra>',
						marker: {
							size: markerSizes,
							color: '#7C3AED',
							opacity: 0.9,
							line: { color: '#FFFFFF', width: 1.2 }
						}
					});
				}
				if (modLags.length) {
					qcTraces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${modelLabel} Fit`,
						x: modLags,
						y: modGamma,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#0F172A', width: 2.2 },
						hovertemplate: `<b>${modelLabel} Model</b><br>Lag h: %{x:.2f}<br>γ(h): %{y:.3f}<extra></extra>`
					});
				}

				// Unit Sill reference line (γ = 1.0) & Active Range indicator (h = a)
				qcShapes.push({
					type: 'line',
					xref: 'x',
					yref: 'y',
					x0: 0,
					x1: maxLagPlot,
					y0: 1.0,
					y1: 1.0,
					line: { color: '#94A3B8', width: 1.2, dash: 'dash' }
				});
				qcAnnotations.push({
					text: 'Sill = 1.0',
					x: maxLagPlot * 0.99,
					y: 1.0,
					xref: 'x',
					yref: 'y',
					xanchor: 'right',
					yanchor: 'bottom',
					yshift: 2,
					showarrow: false,
					font: { family: 'JetBrains Mono', size: 9, color: '#64748B' }
				});
				if (Number.isFinite(effRange) && effRange > 0 && effRange <= maxLagPlot * 0.98) {
					const placeLeft = effRange > maxLagPlot * 0.72;
					qcShapes.push({
						type: 'line',
						xref: 'x',
						yref: 'y',
						x0: effRange,
						x1: effRange,
						y0: 0,
						y1: 1.0,
						line: { color: '#0D9488', width: 1.2, dash: 'dot' }
					});
					qcAnnotations.push({
						text: `a=${fmtNum(effRange, 2)}`,
						x: effRange,
						y: 0.04,
						xref: 'x',
						yref: 'y',
						xanchor: placeLeft ? 'right' : 'left',
						xshift: placeLeft ? -4 : 4,
						yanchor: 'bottom',
						showarrow: false,
						bgcolor: 'rgba(255,255,255,0.85)',
						borderpad: 1,
						font: { family: 'JetBrains Mono', size: 9, color: '#0F766E' }
					});
				}
				if (vDiag?.warning) {
					qcAnnotations.push({
						text: `⚠ ${vDiag.warning.length > 52 ? vDiag.warning.slice(0, 50) + '…' : vDiag.warning}`,
						x: 0.215,
						y: 0.98,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'center',
						yanchor: 'top',
						showarrow: false,
						bgcolor: 'rgba(254, 243, 199, 0.92)',
						bordercolor: '#F59E0B',
						borderwidth: 0.8,
						borderpad: 3,
						font: { family: 'Inter', size: 9, color: '#92400E' }
					});
				}

				// Right panel (x2 / y2 + y3): Reference vs Simulated log10(K) PDF & Empirical CDF
				let maxDensity = 0.5;
				if (hist?.log_k_centers?.length) {
					const kMdLabels = hist.log_k_centers.map((lk) => {
						const kVal = Math.pow(10, lk);
						if (!Number.isFinite(kVal)) return '—';
						if (kVal < 0.01) return kVal.toExponential(1);
						if (kVal < 10) return fmtNum(kVal, 2);
						return fmtNum(kVal, 1);
					});
					maxDensity = Math.max(
						...(hist.core_density ?? [0]),
						...(hist.sim_density ?? [0]),
						0.1
					);
					qcTraces.push({
						type: 'bar',
						name: 'Ref PDF',
						x: hist.log_k_centers,
						y: hist.core_density,
						customdata: kMdLabels,
						xaxis: 'x2',
						yaxis: 'y2',
						marker: {
							color: 'rgba(13, 148, 136, 0.30)',
							line: { color: 'rgba(15, 118, 110, 0.78)', width: 0.9 }
						},
						hovertemplate:
							'log₁₀(K): %{x:.2f} (%{customdata} mD)<br>Ref PDF: %{y:.3f}<extra></extra>'
					});
					qcTraces.push({
						type: 'bar',
						name: 'Sim Cloud PDF',
						x: hist.log_k_centers,
						y: hist.sim_density,
						customdata: kMdLabels,
						xaxis: 'x2',
						yaxis: 'y2',
						marker: {
							color: 'rgba(124, 58, 237, 0.28)',
							line: { color: 'rgba(109, 40, 217, 0.78)', width: 0.9 }
						},
						hovertemplate:
							'log₁₀(K): %{x:.2f} (%{customdata} mD)<br>Sim Cloud PDF: %{y:.3f}<extra></extra>'
					});
					qcTraces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Ref CDF',
						x: hist.log_k_centers,
						y: hist.core_cdf,
						customdata: kMdLabels,
						xaxis: 'x2',
						yaxis: 'y3',
						line: { color: '#0F766E', width: 2.3 },
						hovertemplate:
							'log₁₀(K): %{x:.2f} (%{customdata} mD)<br>Ref CDF: %{y:.1%}<extra></extra>'
					});
					qcTraces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Sim Cloud CDF',
						x: hist.log_k_centers,
						y: hist.sim_cdf,
						customdata: kMdLabels,
						xaxis: 'x2',
						yaxis: 'y3',
						line: { color: '#7C3AED', width: 2.3, dash: 'dash' },
						hovertemplate:
							'log₁₀(K): %{x:.2f} (%{customdata} mD)<br>Sim Cloud CDF: %{y:.1%}<extra></extra>'
					});

					// P50 (CDF = 0.5) horizontal guide across Panel 2
					qcShapes.push({
						type: 'line',
						xref: 'paper',
						yref: 'y3',
						x0: 0.55,
						x1: 1.0,
						y0: 0.5,
						y1: 0.5,
						line: { color: '#CBD5E1', width: 1, dash: 'dot' }
					});
					qcAnnotations.push({
						text: 'P50',
						x: 0.555,
						y: 0.5,
						xref: 'paper',
						yref: 'y3',
						xanchor: 'left',
						yanchor: 'bottom',
						yshift: 1,
						showarrow: false,
						font: { family: 'JetBrains Mono', size: 8.5, color: '#94A3B8' }
					});
				} else {
					qcAnnotations.push({
						text: 'No distribution samples available',
						x: 0.775,
						y: 0.5,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'center',
						yanchor: 'middle',
						showarrow: false,
						font: { family: 'Inter', size: 11, color: '#94A3B8' }
					});
				}

				const varRatioStr =
					qc?.variance_ratio != null ? fmtNum(qc.variance_ratio, 2) : '—';
				const ksDisplay =
					qc?.ks_pvalue != null
						? qc.ks_pvalue < 0.001
							? '<0.001'
							: `=${fmtNum(qc.ks_pvalue, 3)}`
						: '=—';
				const lcStr =
					qc?.lorenz_core != null && qc?.lorenz_sim != null
						? `Lc ${fmtNum(qc.lorenz_core, 2)} vs ${fmtNum(qc.lorenz_sim, 2)}`
						: '';
				const pairsSuffix =
					vDiag?.pair_count != null && vDiag.pair_count > 0
						? ` · n=${vDiag.pair_count.toLocaleString()}`
						: '';

				qcAnnotations.push(
					{
						text: `<b>1D Vertical Variogram</b><br><span style="font-size:9.5px;color:#64748B">${modelLabel} · a=${fmtNum(effRange, 2)} · C₀=${fmtNum(effNugget, 2)}${pairsSuffix}</span>`,
						x: 0.215,
						y: 1.03,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'center',
						yanchor: 'bottom',
						align: 'center',
						showarrow: false,
						font: { family: 'Inter', size: 11, color: '#0F172A' }
					},
					{
						text: `<b>Distribution Parity</b><br><span style="font-size:9.5px;color:#64748B">σ² ratio=${varRatioStr} · KS p${ksDisplay}${lcStr ? ` · ${lcStr}` : ''}</span>`,
						x: 0.775,
						y: 1.03,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'center',
						yanchor: 'bottom',
						align: 'center',
						showarrow: false,
						font: { family: 'Inter', size: 11, color: '#0F172A' }
					}
				);

				const cloudQcLayout: any = {
					...baseLayout,
					dragmode: 'zoom',
					barmode: 'overlay',
					bargap: 0.08,
					margin: { l: 54, r: 54, t: 56, b: 84 },
					legend: {
						orientation: 'h',
						x: 0.5,
						y: -0.22,
						xanchor: 'center',
						yanchor: 'top',
						bgcolor: 'rgba(255,255,255,0.9)',
						tracegroupgap: 10,
						font: { family: 'Inter', size: 10, color: '#334155' }
					},
					xaxis: {
						...baseLayout.xaxis,
						domain: [0, 0.43],
						range: [-maxLagPlot * 0.02, maxLagPlot * 1.04],
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'Vertical Lag h (depth units)',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 8
						}
					},
					yaxis: {
						...baseLayout.yaxis,
						domain: [0, 1],
						range: [-0.04, yMaxVar],
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'Semivariance γ(h)',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 6
						}
					},
					xaxis2: {
						...baseLayout.xaxis,
						domain: [0.55, 1.0],
						anchor: 'y2',
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'log₁₀(Permeability, mD)',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 8
						}
					},
					yaxis2: {
						...baseLayout.yaxis,
						domain: [0, 1],
						anchor: 'x2',
						range: [0, maxDensity * 1.15],
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'PDF Density',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 6
						}
					},
					yaxis3: {
						...baseLayout.yaxis,
						anchor: 'x2',
						overlaying: 'y2',
						side: 'right',
						range: [0, 1.05],
						tickvals: [0, 0.2, 0.4, 0.6, 0.8, 1.0],
						showgrid: false,
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'CDF',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 6
						}
					},
					shapes: qcShapes,
					annotations: qcAnnotations
				};
				return { traces: qcTraces, layout: cloudQcLayout };
			}

			// Check if multi-well rock typing specialized sub-views are active
			if (
				workbench.scope === 'multi-well' &&
				(workbench.multiWellStep === 'rock-typing' ||
					workbench.multiWellStep === 'rt-classifier') &&
				(projectData.rockTypingResult ||
					projectData.rockTypingPlotView === 'vsh-k' ||
					projectData.rockTypingPlotView === 'neuden-vsh' ||
					projectData.rockTypingPlotView === 'facies') &&
				(projectData.rockTypingPlotView !== 'phi-k' ||
					workbench.multiWellStep === 'rt-classifier')
			) {
				const rt = projectData.rockTypingResult;
				const diag = rt?.diagnostics ?? {};
				const methodLbl =
					projectData.drtMethod === 'winland'
						? 'R35'
						: projectData.drtMethod === 'lucia'
							? 'RFN'
							: projectData.drtMethod === 'vshale'
								? (rt?.vsh_label ?? 'Vshale')
								: 'FZI';

				if (projectData.rockTypingPlotView === 'vsh-k') {
					const allowedWellsVk =
						projectData.wells.length > 0 &&
						projectData.selectedWellNames.length < projectData.wells.length
							? new Set(projectData.selectedWellNames)
							: null;
					const allowedZonesVk =
						workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
					const minDVk = workbench.depthFilter?.min ?? -Infinity;
					const maxDVk = workbench.depthFilter?.max ?? Infinity;
					const vshLbl = rt?.vsh_label ?? 'VSHALE';
					const mwIsCoreVk = (rt?.data_source ?? projectData.drtDataSource) !== 'log';
					const poroLblVk =
						rt?.poro_label ?? (mwIsCoreVk ? 'CPORE' : projectData.drtLogPoroCurve);
					const permLblVk = rt?.perm_label ?? (mwIsCoreVk ? 'CPERM' : 'PERM');

					const groupedVk = new Map<
						number,
						{ vsh: number[]; perm: number[]; phit: number[]; wells: string[] }
					>();

					const activeWellVshByDepth = new Map<number, number>();
					const prefVshKey =
						projectData.drtVshCurve !== 'auto'
							? projectData.drtVshCurve
							: (rt?.vsh_label ?? 'VSHALE');
					const localVshCurve =
						wellData.curves[prefVshKey] ??
						wellData.curves['VSHALE'] ??
						wellData.curves['VCLAY'] ??
						wellData.curves['VSH_GR'] ??
						wellData.curves['VSH_DN'] ??
						wellData.curves['VSH'] ??
						[];
					for (let wi = 0; wi < deptAll.length; wi++) {
						const wd = deptAll[wi];
						const wv = localVshCurve[wi];
						if (Number.isFinite(wd) && Number.isFinite(wv)) {
							activeWellVshByDepth.set(Math.round(wd * 100), wv);
						}
					}

					const hasRtVsh = Boolean(
						rt &&
						Array.isArray(rt.vsh) &&
						rt.vsh.some((v) => v !== null && v !== undefined && Number.isFinite(v))
					);

					if (rt && Array.isArray(rt.phit) && rt.phit.length > 0 && hasRtVsh) {
						const rtZonesVk = (rt as any).zones as (string | null)[] | undefined;
						for (let i = 0; i < rt.phit.length; i++) {
							const wn = rt.well_names?.[i] ?? '';
							if (allowedWellsVk && !allowedWellsVk.has(wn)) continue;
							const d = rt.depths?.[i];
							if (typeof d === 'number' && (d < minDVk || d > maxDVk)) continue;
							if (
								allowedZonesVk &&
								rtZonesVk &&
								(!rtZonesVk[i] || !allowedZonesVk.has(String(rtZonesVk[i])))
							)
								continue;
							let vshV = rt.vsh?.[i];
							if (
								(vshV === null || vshV === undefined || !Number.isFinite(vshV)) &&
								wn === workbench.wellId &&
								typeof d === 'number'
							) {
								vshV = activeWellVshByDepth.get(Math.round(d * 100)) ?? null;
							}
							const pV = rt.phit?.[i];
							const kV = rt.perm?.[i];
							if (
								vshV === null ||
								vshV === undefined ||
								!Number.isFinite(vshV) ||
								!Number.isFinite(pV)
							)
								continue;
							const rf =
								rt.method === projectData.drtMethod &&
								rt.rock_flags?.[i] !== null &&
								rt.rock_flags?.[i] !== undefined &&
								Number.isFinite(Number(rt.rock_flags[i]))
									? Number(rt.rock_flags[i])
									: (projectData.classifyRockType(pV, kV, vshV) ?? 1);
							if (!groupedVk.has(rf))
								groupedVk.set(rf, { vsh: [], perm: [], phit: [], wells: [] });
							const g = groupedVk.get(rf)!;
							g.vsh.push(Number(vshV));
							g.perm.push(Number.isFinite(kV) && (kV as number) > 0 ? Number(kV) : NaN);
							g.phit.push(Number(pV));
							g.wells.push(wn);
						}
					}

					if (groupedVk.size === 0) {
						const pArr =
							(mwIsCoreVk ? wellData.curves['CPORE'] : wellData.curves['PHIT']) ??
							wellData.curves['PHIT'] ??
							wellData.curves['CPORE'] ??
							[];
						const kArr =
							(mwIsCoreVk ? wellData.curves['CPERM'] : wellData.curves['PERM']) ??
							wellData.curves['PERM'] ??
							wellData.curves['CPERM'] ??
							[];
						for (const idx of indices) {
							const vv = localVshCurve[idx];
							const pv = pArr[idx];
							const kv = kArr[idx];
							if (!Number.isFinite(vv) || !Number.isFinite(pv)) continue;
							const rf = projectData.classifyRockType(pv, kv, vv) ?? 1;
							if (!groupedVk.has(rf))
								groupedVk.set(rf, { vsh: [], perm: [], phit: [], wells: [] });
							const g = groupedVk.get(rf)!;
							g.vsh.push(vv);
							g.perm.push(Number.isFinite(kv) && kv > 0 ? kv : NaN);
							g.phit.push(pv);
							g.wells.push(workbench.wellId ?? '');
						}
					}

					const sortedVk = [...groupedVk.entries()].sort(([a], [b]) => {
						if (a === 0 && b !== 0) return 1;
						if (b === 0 && a !== 0) return -1;
						return a - b;
					});

					let minKSeen = 1e-2;
					let maxKSeen = 1e4;
					let maxPhiSeen = 0.38;
					for (const [rf, g] of sortedVk) {
						const kValidIdx: number[] = [];
						for (let j = 0; j < g.vsh.length; j++) {
							if (Number.isFinite(g.perm[j]) && g.perm[j] > 0) {
								kValidIdx.push(j);
								minKSeen = Math.min(minKSeen, g.perm[j]);
								maxKSeen = Math.max(maxKSeen, g.perm[j]);
							}
							if (Number.isFinite(g.phit[j])) {
								maxPhiSeen = Math.max(maxPhiSeen, g.phit[j]);
							}
						}
						const nameLbl = Number(rf) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${rf}`;
						if (kValidIdx.length > 0) {
							traces.push({
								type: 'scatter',
								mode: 'markers',
								name: nameLbl,
								legendgroup: `drt_${rf}`,
								x: kValidIdx.map((j) => g.vsh[j]),
								y: kValidIdx.map((j) => g.perm[j]),
								text: kValidIdx.map((j) => g.wells[j]),
								xaxis: 'x',
								yaxis: 'y',
								marker: { size: 6, color: getRockTypeColor(rf), opacity: 0.82 },
								hovertemplate: `Well: %{text}<br>${vshLbl}: %{x:.3f}<br>${permLblVk}: %{y:.2f} mD<extra>${nameLbl}</extra>`
							});
						}
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `${nameLbl} (${poroLblVk})`,
							legendgroup: `drt_${rf}`,
							showlegend: kValidIdx.length === 0,
							x: g.vsh,
							y: g.phit,
							text: g.wells,
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { size: 5.5, color: getRockTypeColor(rf), opacity: 0.78 },
							hovertemplate: `Well: %{text}<br>${vshLbl}: %{x:.3f}<br>${poroLblVk}: %{y:.3f}<extra>${nameLbl}</extra>`
						});
					}

					const vshCutoffsToDraw =
						projectData.drtMethod === 'vshale'
							? [...projectData.vshaleCutoffs]
									.filter((c) => Number.isFinite(c) && c > 0 && c < 1)
									.sort((a, b) => a - b)
							: [];
					const yLogLow = Math.pow(10, Math.floor(Math.log10(Math.max(1e-3, minKSeen))));
					const yLogHigh = Math.pow(10, Math.ceil(Math.log10(Math.max(10, maxKSeen))));
					for (let ci = 0; ci < vshCutoffsToDraw.length; ci++) {
						const cVal = vshCutoffsToDraw[ci];
						if (!Number.isFinite(cVal)) continue;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Vsh Cutoff ${ci + 1} (${cVal})`,
							x: [cVal, cVal],
							y: [yLogLow, yLogHigh],
							xaxis: 'x',
							yaxis: 'y',
							line: { color: '#DC2626', width: 1.5, dash: 'dash' }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Vsh Cutoff ${ci + 1}`,
							showlegend: false,
							x: [cVal, cVal],
							y: [0, Math.min(0.5, maxPhiSeen * 1.1)],
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#DC2626', width: 1.5, dash: 'dash' }
						});
					}

					if (projectData.drtIncludeNonReservoir) {
						const nrVsh = projectData.drtNonResVshCutoff;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Non-Res Vsh (${nrVsh})`,
							x: [nrVsh, nrVsh],
							y: [yLogLow, yLogHigh],
							xaxis: 'x',
							yaxis: 'y',
							line: { color: '#475569', width: 1.4, dash: 'dot' }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'Non-Res Vsh',
							showlegend: false,
							x: [nrVsh, nrVsh],
							y: [0, Math.min(0.5, maxPhiSeen * 1.1)],
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#475569', width: 1.4, dash: 'dot' }
						});
					}

					const vshKLayout: Record<string, any> = {
						...baseLayout,
						xaxis: {
							...baseLayout.xaxis,
							domain: [0, 0.46],
							title: { text: `${vshLbl} (v/v)` },
							range: [-0.02, 1.02]
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: `${permLblVk} (mD)` },
							type: 'log'
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.56, 1.0],
							anchor: 'y2',
							title: { text: `${vshLbl} (v/v)` },
							range: [-0.02, 1.02]
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							title: { text: `${poroLblVk} (v/v)` },
							range: [0, Math.min(0.5, Math.max(0.35, maxPhiSeen * 1.1))]
						}
					};
					return { traces, layout: vshKLayout };
				}

				if (projectData.rockTypingPlotView === 'neuden-vsh') {
					const allowedWellsNd =
						projectData.wells.length > 0 &&
						projectData.selectedWellNames.length < projectData.wells.length
							? new Set(projectData.selectedWellNames)
							: null;
					const allowedZonesNd =
						workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
					const minDNd = workbench.depthFilter?.min ?? -Infinity;
					const maxDNd = workbench.depthFilter?.max ?? Infinity;
					const vshLblNd = rt?.vsh_label ?? 'VSHALE';
					const colorByVshNd = projectData.rockTypingColorBy === 'vshale';
					const colorByFaciesNd = projectData.rockTypingColorBy === 'facies';

					const ptsNphi: number[] = [];
					const ptsRhob: number[] = [];
					const ptsVsh: number[] = [];
					const ptsRf: number[] = [];
					const ptsWell: string[] = [];
					const ptsFacies: (string | null)[] = [];
					const ptsFaciesCode: (number | null)[] = [];

					if (rt && Array.isArray(rt.nphi) && Array.isArray(rt.rhob) && rt.nphi.length > 0) {
						const rtZonesNd = (rt as any).zones as (string | null)[] | undefined;
						const rtFaciesNd = (rt as any).facies as (string | null)[] | undefined;
						const rtFaciesCodeNd = (rt as any).facies_codes as (number | null)[] | undefined;
						for (let i = 0; i < rt.nphi.length; i++) {
							const wn = rt.well_names?.[i] ?? '';
							if (allowedWellsNd && !allowedWellsNd.has(wn)) continue;
							const d = rt.depths?.[i];
							if (typeof d === 'number' && (d < minDNd || d > maxDNd)) continue;
							if (
								allowedZonesNd &&
								rtZonesNd &&
								(!rtZonesNd[i] || !allowedZonesNd.has(String(rtZonesNd[i])))
							)
								continue;
							const nv = rt.nphi[i];
							const rv = rt.rhob[i];
							if (
								nv === null ||
								nv === undefined ||
								rv === null ||
								rv === undefined ||
								!Number.isFinite(nv) ||
								!Number.isFinite(rv)
							)
								continue;
							const vv = rt.vsh?.[i];
							const rfVal =
								rt.method === projectData.drtMethod &&
								rt.rock_flags?.[i] !== null &&
								rt.rock_flags?.[i] !== undefined &&
								Number.isFinite(Number(rt.rock_flags[i]))
									? Number(rt.rock_flags[i])
									: (projectData.classifyRockType(rt.phit?.[i], rt.perm?.[i], vv) ??
										1);
							ptsNphi.push(Number(nv));
							ptsRhob.push(Number(rv));
							ptsVsh.push(
								vv !== null && vv !== undefined && Number.isFinite(vv) ? Number(vv) : NaN
							);
							ptsRf.push(rfVal);
							ptsWell.push(wn);
							ptsFacies.push(rtFaciesNd?.[i] ?? null);
							ptsFaciesCode.push(rtFaciesCodeNd?.[i] ?? null);
						}
					} else {
						const baseNArr =
							wellData.curves['NPHI_HC'] ??
							wellData.curves['NPHI'] ??
							wellData.curves['TNPH'] ??
							[];
						const baseRArr =
							wellData.curves['RHOB_HC'] ??
							wellData.curves['RHOB'] ??
							wellData.curves['RHOZ'] ??
							[];
						const nNeuCorrRt = wellData.curves['NPHI_NEU_CORR'];
						const nNeuFlagRt = wellData.curves['NEU_CORR_FLAG'];
						const rDenCorrRt = wellData.curves['RHOB_DEN_CORR'];
						const rDenFlagRt = wellData.curves['DEN_CORR_FLAG'];
						const nArr =
							nNeuCorrRt && nNeuFlagRt
								? baseNArr.map((v, i) =>
										Number.isFinite(nNeuFlagRt[i]) &&
										nNeuFlagRt[i] >= 0.5 &&
										Number.isFinite(nNeuCorrRt[i])
											? nNeuCorrRt[i]
											: v
									)
								: baseNArr;
						const rArr =
							rDenCorrRt && rDenFlagRt
								? baseRArr.map((v, i) =>
										Number.isFinite(rDenFlagRt[i]) &&
										rDenFlagRt[i] >= 0.5 &&
										Number.isFinite(rDenCorrRt[i])
											? rDenCorrRt[i]
											: v
									)
								: baseRArr;
						const prefNdVsh =
							projectData.drtVshCurve !== 'auto' ? projectData.drtVshCurve : 'VSHALE';
						const vArr =
							wellData.curves[prefNdVsh] ??
							wellData.curves['VSHALE'] ??
							wellData.curves['VCLAY'] ??
							wellData.curves['VSH_GR'] ??
							[];
						const rfArr = wellData.curves['ROCK_FLAG'] ?? [];
						const pArrNd = wellData.curves['PHIT'] ?? wellData.curves['CPORE'] ?? [];
						const kArrNd = wellData.curves['PERM'] ?? wellData.curves['CPERM'] ?? [];
						for (const idx of indices) {
							const nv = nArr[idx];
							const rv = rArr[idx];
							if (!Number.isFinite(nv) || !Number.isFinite(rv)) continue;
							const vv = Number.isFinite(vArr[idx]) ? vArr[idx] : NaN;
							ptsNphi.push(nv);
							ptsRhob.push(rv);
							ptsVsh.push(vv);
							const fallbackRf =
								projectData.drtMethod === 'vshale'
									? (projectData.classifyRockType(pArrNd[idx], kArrNd[idx], vv) ?? 1)
									: Number.isFinite(rfArr[idx])
										? Math.round(rfArr[idx])
										: 1;
							ptsRf.push(fallbackRf);
							ptsWell.push(workbench.wellId ?? '');
						}
					}

					const hasNdVsh = ptsVsh.some((v) => Number.isFinite(v));
					const hasNdFacies = ptsFacies.some((v) => Boolean(v));
					if (colorByFaciesNd && hasNdFacies) {
						const byFacNd = new Map<
							string,
							{ rank: number; label: string; x: number[]; y: number[]; txt: string[] }
						>();
						for (let i = 0; i < ptsNphi.length; i++) {
							const fName = ptsFacies[i];
							const fRank = ptsFaciesCode[i] ?? 9999;
							const key = fName ? `${fRank}__${fName}` : '__unlabelled';
							const label = fName ? `${fRank}: ${fName}` : 'Unlabelled';
							if (!byFacNd.has(key)) {
								byFacNd.set(key, { rank: fRank, label, x: [], y: [], txt: [] });
							}
							const b = byFacNd.get(key)!;
							b.x.push(ptsNphi[i]);
							b.y.push(ptsRhob[i]);
							b.txt.push(
								`${ptsWell[i]} · Facies: ${label} · DRT ${ptsRf[i]}${Number.isFinite(ptsVsh[i]) ? ` · ${vshLblNd}=${ptsVsh[i].toFixed(3)}` : ''}`
							);
						}
						const sortedFacNd = [...byFacNd.entries()].sort(([, a], [, b]) => {
							if (a.rank !== b.rank) return a.rank - b.rank;
							return a.label.localeCompare(b.label);
						});
						for (const [k, b] of sortedFacNd) {
							traces.push({
								type: 'scatter',
								mode: 'markers',
								name: b.label,
								x: b.x,
								y: b.y,
								text: b.txt,
								marker: {
									size: 5.5,
									color: k === '__unlabelled' ? '#CBD5E1' : getRockTypeColor(b.rank),
									opacity: k === '__unlabelled' ? 0.45 : 0.86
								},
								hovertemplate:
									'%{text}<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f} g/cc<extra></extra>'
							});
						}
					} else if (colorByVshNd && hasNdVsh) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `${vshLblNd} Shading`,
							showlegend: false,
							x: ptsNphi,
							y: ptsRhob,
							text: ptsWell.map(
								(w, idx) =>
									`${w} · DRT ${ptsRf[idx]} · ${vshLblNd}=${Number.isFinite(ptsVsh[idx]) ? ptsVsh[idx].toFixed(3) : '—'}`
							),
							marker: {
								size: 5.5,
								color: ptsVsh.map((v) => (Number.isFinite(v) ? v : 0.5)),
								cmin: 0,
								cmax: 1,
								colorscale: [
									[0.0, '#F59E0B'],
									[0.25, '#10B981'],
									[0.5, '#0EA5E9'],
									[0.75, '#6366F1'],
									[1.0, '#334155']
								],
								showscale: true,
								colorbar: {
									title: {
										text: 'Vsh',
										side: 'top',
										font: { family: 'Inter', size: 9.5, color: '#475569' }
									},
									thickness: 8,
									len: 0.52,
									x: 1.015,
									xanchor: 'left',
									y: 0.38,
									yanchor: 'middle',
									nticks: 5,
									outlinewidth: 0,
									tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
								},
								opacity: 0.85
							},
							hovertemplate:
								'%{text}<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f} g/cc<extra></extra>'
						});
					} else {
						const byRfNd = new Map<
							number,
							{ x: number[]; y: number[]; txt: string[] }
						>();
						for (let i = 0; i < ptsNphi.length; i++) {
							const rf = ptsRf[i];
							if (!byRfNd.has(rf)) byRfNd.set(rf, { x: [], y: [], txt: [] });
							const b = byRfNd.get(rf)!;
							b.x.push(ptsNphi[i]);
							b.y.push(ptsRhob[i]);
							b.txt.push(
								`${ptsWell[i]}${Number.isFinite(ptsVsh[i]) ? ` · ${vshLblNd}=${ptsVsh[i].toFixed(3)}` : ''}`
							);
						}
						const sortedNd = [...byRfNd.entries()].sort(([a], [b]) => {
							if (a === 0 && b !== 0) return 1;
							if (b === 0 && a !== 0) return -1;
							return a - b;
						});
						for (const [rf, b] of sortedNd) {
							traces.push({
								type: 'scatter',
								mode: 'markers',
								name: Number(rf) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${rf}`,
								x: b.x,
								y: b.y,
								text: b.txt,
								marker: { size: 6, color: getRockTypeColor(rf), opacity: 0.82 },
								hovertemplate:
									'Well: %{text}<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f} g/cc<extra></extra>'
							});
						}
					}

					// Sand–Shale visual reference triangle (Dry Sand, Dry Shale/Clay, Fluid) — purely visual; DRT k & cutoffs come from the 1D Vshale curve
					const lp = workbench.lithoParams;
					const savedEp = rt?.litho_endpoints ?? null;
					const sandPt: [number, number] = [
						Number.isFinite(Number(savedEp?.dry_sand_point?.[0]))
							? Number(savedEp!.dry_sand_point[0])
							: lp.drySandNphi,
						Number.isFinite(Number(savedEp?.dry_sand_point?.[1]))
							? Number(savedEp!.dry_sand_point[1])
							: lp.drySandRhob
					];
					const clayPt: [number, number] = [
						Number.isFinite(Number(savedEp?.dry_clay_point?.[0]))
							? Number(savedEp!.dry_clay_point[0])
							: lp.dryClayNphi,
						Number.isFinite(Number(savedEp?.dry_clay_point?.[1]))
							? Number(savedEp!.dry_clay_point[1])
							: lp.dryClayRhob
					];
					const fluidPt: [number, number] = [
						Number.isFinite(Number(savedEp?.fluid_point?.[0]))
							? Number(savedEp!.fluid_point[0])
							: lp.fluidNphi,
						Number.isFinite(Number(savedEp?.fluid_point?.[1]))
							? Number(savedEp!.fluid_point[1])
							: lp.fluidRhob
					];

					traces.push({
						type: 'scatter',
						mode: 'lines+markers+text',
						name: 'Sand–Shale Line',
						x: [sandPt[0], clayPt[0], fluidPt[0], sandPt[0]],
						y: [sandPt[1], clayPt[1], fluidPt[1], sandPt[1]],
						text: ['Sand', 'Shale', 'Fluid', ''],
						textposition: 'top center',
						textfont: { family: 'Inter', size: 10, color: '#0F172A' },
						line: { color: '#2563EB', width: 1.5, dash: 'dot' },
						marker: {
							size: 9,
							color: ['#CA8A04', '#475569', '#2563EB', '#CA8A04'],
							symbol: 'diamond',
							line: { color: '#FFFFFF', width: 1.5 }
						},
						hovertemplate:
							'<b>%{text}</b><br>NPHI: %{x:.3f} · RHOB: %{y:.3f} g/cc<extra>Visual Reference</extra>'
					});

					const activeVshCutoffsNd =
						projectData.drtMethod === 'vshale'
							? [...projectData.vshaleCutoffs]
									.filter((c) => Number.isFinite(c) && c > 0 && c < 1)
									.sort((a, b) => a - b)
							: [0.25, 0.5, 0.75];

					// Data-calibrated cutoff rays: each point is projected from Fluid onto the Sand–Shale
					// baseline (apparent fraction fSS). For every optimal Vsh cutoff c, the ray position is the
					// fSS split that best separates samples with Vsh ≤ c from Vsh > c, so the rays line up with
					// the actual DRT clusters regardless of the Vshale model (SSC, GR, HC-corrected logs, ...).
					const ssDx = clayPt[0] - sandPt[0];
					const ssDy = clayPt[1] - sandPt[1];
					const fssVals: number[] = [];
					const fssVsh: number[] = [];
					for (let i = 0; i < ptsNphi.length; i++) {
						const vv = ptsVsh[i];
						if (!Number.isFinite(vv)) continue;
						const dX = ptsNphi[i] - fluidPt[0];
						const dY = ptsRhob[i] - fluidPt[1];
						const den = dX * ssDy - dY * ssDx;
						if (Math.abs(den) < 1e-9) continue;
						const tSS = (dX * (fluidPt[1] - sandPt[1]) - dY * (fluidPt[0] - sandPt[0])) / den;
						if (!Number.isFinite(tSS) || tSS < -0.5 || tSS > 1.5) continue;
						fssVals.push(tSS);
						fssVsh.push(vv);
					}
					const orderFss = fssVals.map((_, i) => i).sort((a, b) => fssVals[a] - fssVals[b]);
					const calibrateFss = (cut: number): number | null => {
						const n = orderFss.length;
						if (n < 10) return null;
						const totalAbove = orderFss.reduce((acc, i) => acc + (fssVsh[i] > cut ? 1 : 0), 0);
						if (totalAbove === 0 || totalAbove === n) return null;
						// errors(split k) = (#above among first k) + (#below among remaining)
						let aboveLeft = 0;
						let bestErr = n - totalAbove; // k = 0: all predicted "above"
						let bestK = 0;
						for (let k = 1; k <= n; k++) {
							if (fssVsh[orderFss[k - 1]] > cut) aboveLeft++;
							const belowRight = n - k - (totalAbove - aboveLeft);
							const err = aboveLeft + belowRight;
							if (err < bestErr) {
								bestErr = err;
								bestK = k;
							}
						}
						if (bestK <= 0 || bestK >= n) return null;
						return 0.5 * (fssVals[orderFss[bestK - 1]] + fssVals[orderFss[bestK]]);
					};

					let prevFss = -Infinity;
					for (const vFrac of activeVshCutoffsNd) {
						const isCutoffLine = projectData.drtMethod === 'vshale';
						const calFss = isCutoffLine ? calibrateFss(vFrac) : null;
						let fPos = calFss ?? vFrac;
						if (fPos <= prevFss) fPos = prevFss + 0.01;
						prevFss = fPos;
						const nx0 = sandPt[0] + ssDx * fPos;
						const ry0 = sandPt[1] + ssDy * fPos;
						const lineName = isCutoffLine
							? `Vsh Cutoff ${vFrac.toFixed(3)}`
							: `Vsh ${(vFrac * 100).toFixed(0)}%`;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: lineName,
							x: [nx0, fluidPt[0]],
							y: [ry0, fluidPt[1]],
							line: {
								color: isCutoffLine ? '#DC2626' : '#64748B',
								width: isCutoffLine ? 1.5 : 1.1,
								dash: 'dash'
							},
							hovertemplate: `${lineName}<extra>Visual Sand–Shale Reference</extra>`
						});
					}

					let minRhobNd = 1.85;
					for (const rv of ptsRhob) {
						if (rv < minRhobNd && rv > 0.8) minRhobNd = rv;
					}
					const yMaxNd = Math.max(2.95, sandPt[1] + 0.2, clayPt[1] + 0.2);
					const { xRange: xRangeNd, yRange: yRangeNd } = nphiRhobAxisRanges({
						fluidNphi: fluidPt[0],
						fluidRhob: fluidPt[1],
						minRhob: minRhobNd,
						maxRhob: yMaxNd,
						extraMaxNphi: clayPt[0] + 0.14
					});

					const ndLayout: Record<string, any> = {
						...baseLayout,
						margin: {
							...baseLayout.margin,
							t: 44,
							r: colorByVshNd && hasNdVsh ? 52 : baseLayout.margin.r
						},
						xaxis: {
							...baseLayout.xaxis,
							title: { text: 'Neutron Porosity NPHI (v/v)' },
							range: xRangeNd
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: 'Bulk Density RHOB (g/cc)' },
							range: yRangeNd
						}
					};
					return { traces, layout: ndLayout };
				}

				if (
					projectData.rockTypingPlotView === 'lorenz' &&
					diag.lorenz?.lorenz_curve?.storage_cdf
				) {
					const lc = diag.lorenz.lorenz_curve;
					const infPts = (diag.lorenz.inflection_points ?? []) as Array<
						Record<string, any>
					>;
					const lorenzCoeff = diag.lorenz.lorenz_coeff ?? 0;

					// 1:1 Homogeneous line
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Homogeneous (Lc=0)',
						x: [0, 1],
						y: [0, 1],
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#94A3B8', width: 1.2, dash: 'dash' }
					});

					// Modified Lorenz curve
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Lorenz Curve (Lc=${fmtNum(lorenzCoeff, 2)})`,
						x: lc.storage_cdf,
						y: lc.flow_cdf,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#2563EB', width: 2.5 }
					});

					// Piecewise linear flow unit segments
					const segX = [0, ...infPts.map((p) => Number(p.storage_cdf)), 1];
					const segY = [0, ...infPts.map((p) => Number(p.flow_cdf)), 1];
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Flow Unit Segments',
						x: segX,
						y: segY,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#F59E0B', width: 1.6, dash: 'dot' }
					});

					if (infPts.length > 0) {
						const fmtCut = (v: unknown) => {
							const n = Number(v);
							return Number.isFinite(n) ? (Math.abs(n) >= 10 ? n.toFixed(1) : n.toFixed(3)) : String(v);
						};
						traces.push({
							type: 'scatter',
							mode: 'markers+text',
							name: 'Inflection Cutoffs',
							x: infPts.map((p) => Number(p.storage_cdf)),
							y: infPts.map((p) => Number(p.flow_cdf)),
							text: infPts.map((p) => `${methodLbl}=${fmtCut(p.cutoff)}`),
							// Points close to the top/right edge get their label placed inside the plot area
							textposition: infPts.map((p) =>
								Number(p.flow_cdf) > 0.82
									? Number(p.storage_cdf) > 0.55
										? 'bottom left'
										: 'bottom right'
									: 'middle right'
							),
							textfont: { family: 'Inter', size: 10, color: '#0F172A' },
							cliponaxis: false,
							xaxis: 'x',
							yaxis: 'y',
							marker: {
								size: 9,
								color: '#DC2626',
								symbol: 'diamond',
								line: { color: '#FFFFFF', width: 1.5 }
							}
						});
					}

					// Right subplot: Cumulative Probability vs log10(Indicator) (or linear Indicator for Vshale)
					const isLogIndLorenz = lc.indicator_is_log !== false;
					const indAxisTitle = isLogIndLorenz ? `log₁₀(${methodLbl})` : `${methodLbl} (v/v)`;
					if (Array.isArray(lc.log_indicator) && Array.isArray(lc.cum_prob)) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `Cum. Prob ${indAxisTitle}`,
							x: lc.log_indicator,
							y: lc.cum_prob,
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { size: 5, color: '#0F172A', opacity: 0.75 }
						});
						for (const p of infPts) {
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `Cutoff ${p.cutoff}`,
								x: [Number(p.log_indicator), Number(p.log_indicator)],
								y: [0, 1],
								xaxis: 'x2',
								yaxis: 'y2',
								showlegend: false,
								line: { color: '#DC2626', width: 1.3, dash: 'dash' }
							});
						}
					}

					const dualLayout: Record<string, any> = {
						...baseLayout,
						margin: { ...baseLayout.margin, t: Math.max(64, Number(baseLayout.margin?.t ?? 0)) },
						xaxis: {
							...baseLayout.xaxis,
							domain: [0, 0.45],
							title: { text: 'Cum. Storage Capacity (ΣΦh)' },
							range: [-0.02, 1.04]
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: 'Cum. Flow Capacity (ΣKh)' },
							range: [-0.02, 1.06]
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.55, 1.0],
							anchor: 'y2',
							title: { text: indAxisTitle }
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							title: { text: 'Cumulative Probability' },
							range: [-0.02, 1.06]
						}
					};
					return { traces, layout: dualLayout };
				}

				if (projectData.rockTypingPlotView === 'gmm' && diag.gmm?.distribution?.x_grid) {
					const dist = diag.gmm.distribution;
					const kScores = (diag.gmm.k_scores ?? []) as Array<Record<string, any>>;
					const cutLogs = (diag.gmm.cutoffs_log ?? []) as number[];
					const isLog = diag.gmm.log_scale !== false;

					traces.push({
						type: 'bar',
						name: `${isLog ? `log₁₀(${methodLbl})` : methodLbl} Hist`,
						x: dist.bin_centers,
						y: dist.hist_density,
						xaxis: 'x',
						yaxis: 'y',
						marker: { color: '#CBD5E1', opacity: 0.65 }
					});

					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'GMM Total PDF',
						x: dist.x_grid,
						y: dist.total_pdf,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#0F172A', width: 2.2 }
					});

					if (Array.isArray(dist.component_pdfs)) {
						dist.component_pdfs.forEach((pdfArr: number[], idx: number) => {
							const compNum = idx + 1;
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `Gaussian ${compNum}`,
								x: dist.x_grid,
								y: pdfArr,
								xaxis: 'x',
								yaxis: 'y',
								line: { color: getRockTypeColor(compNum), width: 1.8, dash: 'dot' }
							});
						});
					}

					const maxPdf = Math.max(...(dist.total_pdf ?? [1]), 1);
					for (const cVal of cutLogs) {
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'GMM Cutoff',
							x: [cVal, cVal],
							y: [0, maxPdf * 1.05],
							xaxis: 'x',
							yaxis: 'y',
							showlegend: false,
							line: { color: '#DC2626', width: 1.5, dash: 'dash' }
						});
					}

					if (kScores.length > 0) {
						const ks = kScores.map((s) => Number(s.k));
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: 'Silhouette Score',
							x: ks,
							y: kScores.map((s) => Number(s.silhouette)),
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#2563EB', width: 2 },
							marker: { size: 6 }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: 'Norm. BIC Score',
							x: ks,
							y: kScores.map((s) => Number(s.bic_norm ?? 0)),
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#10B981', width: 2, dash: 'dot' },
							marker: { size: 6 }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: 'Combined Score',
							x: ks,
							y: kScores.map((s) => Number(s.combined_score)),
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#D97706', width: 2.4 },
							marker: { size: 7, symbol: 'diamond' }
						});
					}

					const gmmLayout: Record<string, any> = {
						...baseLayout,
						barmode: 'overlay',
						xaxis: {
							...baseLayout.xaxis,
							domain: [0, 0.46],
							title: { text: isLog ? `log₁₀(${methodLbl})` : methodLbl }
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: 'Probability Density' }
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.56, 1.0],
							anchor: 'y2',
							dtick: 1,
							title: { text: 'Number of Rock Types (k)' }
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							title: { text: 'Silhouette / Normalized BIC Score' }
						}
					};
					return { traces, layout: gmmLayout };
				}

				if (projectData.rockTypingPlotView === 'carbonate' && rt) {
					const phitArr = rt.phit ?? [];
					const permArr = rt.perm ?? [];
					const phiIpArr = rt.phi_ip ?? rt.phit ?? [];
					const phisArr = rt.phis ?? [];
					const vugFlags = rt.vuggy_flags ?? [];
					const rfs = rt.rock_flags ?? [];
					const carbZones = (rt as any).zones as (string | null)[] | undefined;
					const carbWells =
						projectData.wells.length > 0 &&
						projectData.selectedWellNames.length < projectData.wells.length
							? new Set(projectData.selectedWellNames)
							: null;
					const carbAllowedZones =
						workbench.selectedZones.length > 0
							? new Set(workbench.selectedZones)
							: null;
					const carbMinD = workbench.depthFilter?.min ?? -Infinity;
					const carbMaxD = workbench.depthFilter?.max ?? Infinity;

					const vugX: number[] = [];
					const vugY: number[] = [];
					const matX: number[] = [];
					const matY: number[] = [];
					const phitVsPhisX: number[] = [];
					const phitVsPhisY: number[] = [];
					const phitVsPhisColor: string[] = [];

					for (let i = 0; i < phitArr.length; i++) {
						const wn = rt.well_names?.[i] ?? '';
						if (carbWells && !carbWells.has(wn)) continue;
						const d = rt.depths?.[i];
						if (d != null && (d < carbMinD || d > carbMaxD)) continue;
						if (carbAllowedZones && carbZones && carbZones.length > i) {
							const z = carbZones[i] || 'Unknown';
							if (!carbAllowedZones.has(z)) continue;
						}
						const pt = phitArr[i];
						const k = permArr[i];
						const pip = phiIpArr[i] ?? pt;
						const ps = phisArr[i];
						const isVug = vugFlags[i] === 1;
						const rf = rfs[i] ?? 1;
						if (Number.isFinite(pt) && Number.isFinite(k) && (k as number) > 0) {
							if (isVug) {
								vugX.push(pip as number);
								vugY.push(k as number);
							} else {
								matX.push(pip as number);
								matY.push(k as number);
							}
						}
						if (
							Number.isFinite(pt) &&
							ps !== null &&
							ps !== undefined &&
							Number.isFinite(ps)
						) {
							phitVsPhisX.push(pt as number);
							phitVsPhisY.push(ps as number);
							phitVsPhisColor.push(isVug ? '#DC2626' : getRockTypeColor(rf));
						}
					}

					if (matX.length > 0) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: 'Interparticle Φ_ip vs K',
							x: matX,
							y: matY,
							xaxis: 'x',
							yaxis: 'y',
							marker: { size: 5.5, color: '#2563EB', opacity: 0.65 }
						});
					}
					if (vugX.length > 0) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `Vuggy (Φ_sec ≥ ${projectData.phiSecCutoff})`,
							x: vugX,
							y: vugY,
							xaxis: 'x',
							yaxis: 'y',
							marker: { size: 7, color: '#DC2626', symbol: 'diamond', opacity: 0.9 }
						});
					}

					// Lucia RFN reference lines on left subplot
					const luciaGrid = Array.from({ length: 33 }, (_, i) => 0.04 + i * 0.01);
					for (const rfnVal of [0.5, 1.5, 2.5, 3.5]) {
						const logRfn = Math.log10(rfnVal);
						const kCurve = luciaGrid.map((phi) =>
							Math.pow(
								10,
								9.7892 -
									12.0838 * logRfn +
									(8.6711 - 8.2965 * logRfn) * Math.log10(phi)
							)
						);
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `RFN=${rfnVal}`,
							x: luciaGrid,
							y: kCurve,
							xaxis: 'x',
							yaxis: 'y',
							line: { color: '#64748B', width: 1.2, dash: 'dash' }
						});
					}

					// Right subplot: Total Porosity (PHIT) vs Sonic Porosity (PHIS)
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Φ_T = Φ_sonic (Φ_sec=0)',
						x: [0, 0.4],
						y: [0, 0.4],
						xaxis: 'x2',
						yaxis: 'y2',
						line: { color: '#64748B', width: 1.2, dash: 'dash' }
					});
					const cSec = projectData.phiSecCutoff;
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Vuggy Threshold (Φ_sec=${cSec})`,
						x: [cSec, 0.4],
						y: [0, 0.4 - cSec],
						xaxis: 'x2',
						yaxis: 'y2',
						line: { color: '#DC2626', width: 1.4, dash: 'dot' }
					});
					if (phitVsPhisX.length > 0) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: 'Φ_T vs Φ_sonic',
							x: phitVsPhisX,
							y: phitVsPhisY,
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { size: 5.5, color: phitVsPhisColor, opacity: 0.8 }
						});
					}

					const carbLayout: Record<string, any> = {
						...baseLayout,
						xaxis: {
							...baseLayout.xaxis,
							domain: [0, 0.46],
							title: { text: 'Interparticle Porosity Φ_ip (v/v)' },
							range: [0, 0.38]
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: 'Permeability (mD)' },
							type: 'log',
							range: [-2, 4.5]
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.56, 1.0],
							anchor: 'y2',
							title: { text: 'Total Porosity Φ_T (v/v)' },
							range: [0, 0.38]
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							title: { text: 'Sonic Porosity Φ_sonic (v/v)' },
							range: [0, 0.38]
						}
					};
					return { traces, layout: carbLayout };
				}

				if (
					(projectData.rockTypingPlotView === 'classifier' ||
						(workbench.multiWellStep === 'rt-classifier' &&
							projectData.rockTypingPlotView !== 'phi-k' &&
							projectData.rockTypingPlotView !== 'explain')) &&
					diag.classifier?.contingency_table
				) {
					const ct = diag.classifier.contingency_table;
					const labels: number[] = ct.labels ?? [];
					const counts: number[][] = ct.counts ?? [];
					const normRecall: number[][] = ct.norm_recall ?? [];
					const featImps: Array<{ feature: string; importance: number }> =
						diag.classifier.feature_importances ?? [];
					const compRows: Array<Record<string, any>> =
						diag.classifier.comparison?.per_drt ?? [];
					const strLabels = labels.map((l) =>
						Number(l) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${l}`
					);

					const textGrid = counts.map((row, rIdx) =>
						row.map(
							(val, cIdx) =>
								`${val} (${((normRecall[rIdx]?.[cIdx] ?? 0) * 100).toFixed(0)}%)`
						)
					);

					traces.push({
						type: 'heatmap',
						name: 'Contingency Matrix',
						x: strLabels,
						y: strLabels,
						z: normRecall,
						text: textGrid,
						texttemplate: '%{text}',
						colorscale: 'Blues',
						zmin: 0,
						zmax: 1,
						showscale: false,
						xaxis: 'x',
						yaxis: 'y',
						hovertemplate:
							'True: %{y}<br>Predicted: %{x}<br>Recall: %{z:.2%}<br>Count: %{text}<extra></extra>'
					});

					if (compRows.length > 0) {
						const compLabels = compRows.map((r) =>
							Number(r.drt) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${r.drt}`
						);
						traces.push({
							type: 'bar',
							name: 'Pure Cutoffs (ROCK_FLAG_CUTOFF)',
							x: compLabels,
							y: compRows.map((r) => Number(r.cutoff_count ?? 0)),
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { color: '#475569' }
						});
						traces.push({
							type: 'bar',
							name: 'ML Predicted (ROCK_FLAG_ML)',
							x: compLabels,
							y: compRows.map((r) => Number(r.ml_count ?? 0)),
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { color: '#059669' }
						});
						traces.push({
							type: 'bar',
							name: 'Cutoffs + ML Fill',
							x: compLabels,
							y: compRows.map((r) => Number(r.hybrid_count ?? 0)),
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { color: '#2563EB' }
						});
					}

					if (featImps.length > 0) {
						const revFeats = [...featImps].reverse();
						traces.push({
							type: 'bar',
							orientation: 'h',
							name: 'Feature Importance',
							x: revFeats.map((f) => Number(f.importance)),
							y: revFeats.map((f) => f.feature),
							xaxis: compRows.length > 0 ? 'x3' : 'x2',
							yaxis: compRows.length > 0 ? 'y3' : 'y2',
							marker: { color: '#2563EB' },
							showlegend: false,
							hovertemplate: '%{y}: %{x:.1%}<extra></extra>'
						});
					}

					const clfLayout: Record<string, any> =
						compRows.length > 0
							? {
									...baseLayout,
									barmode: 'group',
									xaxis: {
										...baseLayout.xaxis,
										domain: [0, 0.45],
										title: { text: 'Predicted ML Rock Type' }
									},
									yaxis: {
										...baseLayout.yaxis,
										autorange: 'reversed',
										title: { text: 'True Cutoff-Binned Rock Type' }
									},
									xaxis2: {
										...baseLayout.xaxis,
										domain: [0.56, 1.0],
										anchor: 'y2',
										title: { text: 'Cutoff vs. ML DRT Distribution' }
									},
									yaxis2: {
										...baseLayout.yaxis,
										domain: [0.55, 1.0],
										anchor: 'x2',
										title: { text: 'Samples (n)' }
									},
									xaxis3: {
										...baseLayout.xaxis,
										domain: [0.56, 1.0],
										anchor: 'y3',
										title: { text: 'Feature Importance (MDI)' }
									},
									yaxis3: {
										...baseLayout.yaxis,
										domain: [0.0, 0.38],
										anchor: 'x3',
										title: { text: 'Feature' }
									}
								}
							: {
									...baseLayout,
									xaxis: {
										...baseLayout.xaxis,
										domain: [0, 0.48],
										title: { text: 'Predicted ML Rock Type' }
									},
									yaxis: {
										...baseLayout.yaxis,
										autorange: 'reversed',
										title: { text: 'True Cutoff-Binned Rock Type' }
									},
									xaxis2: {
										...baseLayout.xaxis,
										domain: [0.6, 1.0],
										anchor: 'y2',
										title: { text: 'Feature Importance (MDI)' }
									},
									yaxis2: {
										...baseLayout.yaxis,
										anchor: 'x2',
										title: { text: 'Input Feature' }
									}
								};
					return { traces, layout: clfLayout };
				}

				if (projectData.rockTypingPlotView === 'facies') {
					const fc = diag.facies_comparison;
					if (!fc?.has_facies) {
						const emptyFacLayout: Record<string, any> = {
							...baseLayout,
							xaxis: { visible: false },
							yaxis: { visible: false },
							annotations: [
								{
									text: 'No geological Facies labels found on RCA plugs in the selected wells/zones.<br>Import or enter Facies in Well & Ancillary → RCA, then compute rock typing.',
									xref: 'paper',
									yref: 'paper',
									x: 0.5,
									y: 0.5,
									showarrow: false,
									font: { family: 'Inter', size: 12, color: '#64748B' }
								}
							]
						};
						return { traces, layout: emptyFacLayout };
					}

					const ct = fc.contingency ?? {};
					const facLabels: string[] = ct.facies_labels ?? [];
					const facNames: string[] = ct.facies_names ?? [];
					const facRanks: number[] = ct.facies_ranks ?? [];
					const drtLabelsNum: number[] = ct.drt_labels ?? [];
					const counts: number[][] = ct.counts ?? [];
					const normRow: number[][] = ct.norm_row ?? [];
					const drtStrLabels = drtLabelsNum.map((d) =>
						Number(d) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${d}`
					);

					const textGrid = counts.map((row, rIdx) =>
						row.map(
							(val, cIdx) =>
								`${val} (${((normRow[rIdx]?.[cIdx] ?? 0) * 100).toFixed(0)}%)`
						)
					);

					traces.push({
						type: 'heatmap',
						name: 'Facies vs DRT',
						x: drtStrLabels,
						y: facLabels,
						z: normRow,
						text: textGrid,
						texttemplate: '%{text}',
						colorscale: 'Blues',
						zmin: 0,
						zmax: 1,
						showscale: false,
						xaxis: 'x',
						yaxis: 'y',
						hovertemplate:
							'Geologist Facies: %{y}<br>Estimated: %{x}<br>Row Share: %{z:.1%}<br>Plugs: %{text}<extra></extra>'
					});

					// Right panel: Active indicator distribution per ordered facies with DRT cutoff lines
					const rtFacArr = (rt as any)?.facies as (string | null)[] | undefined;
					const rtIndArr = ((rt as any)?.drt_value ??
						(projectData.drtMethod === 'winland'
							? rt?.r35
							: projectData.drtMethod === 'lucia'
								? rt?.rfn
								: projectData.drtMethod === 'vshale'
									? rt?.vsh
									: rt?.fzi)) as (number | null)[] | undefined;
					const isLogInd =
						projectData.drtMethod === 'fzi' || projectData.drtMethod === 'winland';

					if (Array.isArray(rtFacArr) && Array.isArray(rtIndArr)) {
						for (let fi = 0; fi < facNames.length; fi++) {
							const fName = facNames[fi];
							const fLabel = facLabels[fi] ?? fName;
							const fRank = facRanks[fi] ?? fi + 1;
							const yVals: number[] = [];
							const hoverTxt: string[] = [];
							for (let i = 0; i < rtFacArr.length; i++) {
								if (rtFacArr[i] !== fName) continue;
								const iv = rtIndArr[i];
								if (iv === null || iv === undefined || !Number.isFinite(Number(iv)))
									continue;
								const numIv = Number(iv);
								if (isLogInd && numIv <= 0) continue;
								yVals.push(numIv);
								const wn = rt?.well_names?.[i] ?? '';
								const dVal = rt?.depths?.[i];
								const rfVal = rt?.rock_flags?.[i];
								hoverTxt.push(
									`${wn}${typeof dVal === 'number' ? ` @ ${dVal.toFixed(2)}m` : ''}${rfVal != null ? ` · DRT ${rfVal}` : ''}`
								);
							}
							if (yVals.length > 0) {
								traces.push({
									type: 'box',
									name: fLabel,
									y: yVals,
									text: hoverTxt,
									boxpoints: yVals.length <= 200 ? 'all' : 'outliers',
									jitter: 0.35,
									pointpos: 0,
									marker: {
										color: getRockTypeColor(fRank),
										size: 4.5,
										opacity: 0.72
									},
									line: { color: getRockTypeColor(fRank), width: 1.5 },
									xaxis: 'x2',
									yaxis: 'y2',
									showlegend: false,
									hovertemplate: `${fLabel}<br>%{text}<br>${methodLbl}: %{y:.3f}<extra></extra>`
								});
							}
						}
					}

					const sortedCuts = [...projectData.activeDrtCutoffs]
						.filter((c) => Number.isFinite(c) && (!isLogInd || c > 0))
						.sort((a, b) => a - b);
					const cutoffShapes = sortedCuts.map((cVal) => ({
						type: 'line',
						xref: 'x2 domain',
						yref: 'y2',
						x0: 0,
						x1: 1,
						y0: cVal,
						y1: cVal,
						line: { color: '#DC2626', width: 1.2, dash: 'dash' }
					}));

					const fm = fc.metrics ?? {};
					const titleStats = [
						fm.spearman_rho != null ? `ρ=${Number(fm.spearman_rho).toFixed(2)}` : null,
						fm.weighted_kappa != null ? `κ=${Number(fm.weighted_kappa).toFixed(2)}` : null,
						fm.within_one_agreement_pct != null
							? `±1=${fm.within_one_agreement_pct}%`
							: null
					]
						.filter(Boolean)
						.join(' · ');

					const facLayout: Record<string, any> = {
						...baseLayout,
						margin: { l: 96, r: 22, t: 38, b: 56 },
						title: {
							text: `Geologist Facies (1..N) vs. Estimated ${methodLbl} DRT${titleStats ? ` (${titleStats})` : ''}`,
							font: { family: 'Inter', size: 11.5, color: '#0F172A' },
							x: 0.5
						},
						xaxis: {
							...baseLayout.xaxis,
							domain: [0.0, 0.45],
							title: { text: `Estimated Rock Type (${methodLbl})` }
						},
						yaxis: {
							...baseLayout.yaxis,
							autorange: 'reversed',
							title: { text: 'Geologist Facies (Ordinal 1..N)' }
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.55, 1.0],
							anchor: 'y2',
							title: { text: 'Geologist Facies (1 = Best)' }
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							type: isLogInd ? 'log' : 'linear',
							title: { text: `${methodLbl} Distribution & DRT Cutoffs` }
						},
						shapes: cutoffShapes
					};
					return { traces, layout: facLayout };
				}
			}
			const mwSource =
				workbench.scope === 'multi-well'
					? workbench.multiWellStep === 'perm-transform' &&
						projectData.permTransformResult
						? projectData.permTransformResult
						: (projectData.rockTypingResult ?? projectData.permTransformResult)
					: null;
			let fallbackLogPoroLbl: 'PHIE' | 'PHIT' =
				workbench.scope === 'multi-well'
					? workbench.multiWellStep === 'perm-transform'
						? projectData.permTransformLogPoroCurve
						: projectData.drtLogPoroCurve
					: workbench.corePoroCurve;
			if (workbench.scope === 'multi-well' && mwSource) {
				const rt = mwSource;
				const allowedWells =
					projectData.wells.length > 0 &&
					projectData.selectedWellNames.length < projectData.wells.length
						? new Set(projectData.selectedWellNames)
						: null;
				const allowedZones =
					workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
				const minD = workbench.depthFilter?.min ?? -Infinity;
				const maxD = workbench.depthFilter?.max ?? Infinity;
				const rtZones = (rt as any).zones as (string | null)[] | undefined;
				const rtVshArr = (rt as any).vsh as (number | null)[] | undefined;
				const rtFaciesArr = (rt as any).facies as (string | null)[] | undefined;
				const rtFaciesCodeArr = (rt as any).facies_codes as (number | null)[] | undefined;
				const vshColLbl = (rt as any).vsh_label ?? 'VSHALE';
				const wellVshFallback = new Map<number, number>();
				if (
					workbench.multiWellStep === 'rock-typing' &&
					projectData.rockTypingColorBy === 'vshale'
				) {
					const wVshCurve =
						wellData.curves['VSHALE'] ??
						wellData.curves['VCLAY'] ??
						wellData.curves['VSH_GR'] ??
						wellData.curves['VSH_DN'] ??
						wellData.curves['VSH'] ??
						[];
					for (let wi = 0; wi < deptAll.length; wi++) {
						const wd = deptAll[wi];
						const wv = wVshCurve[wi];
						if (Number.isFinite(wd) && Number.isFinite(wv)) {
							wellVshFallback.set(Math.round(wd * 100), wv);
						}
					}
				}
				const shadeByFacies =
					workbench.multiWellStep === 'rock-typing' &&
					projectData.rockTypingColorBy === 'facies' &&
					Array.isArray(rtFaciesArr) &&
					rtFaciesArr.some((v) => Boolean(v));
				const shadeByVshale =
					workbench.multiWellStep === 'rock-typing' &&
					projectData.rockTypingColorBy === 'vshale' &&
					((Array.isArray(rtVshArr) &&
						rtVshArr.some((v) => v !== null && v !== undefined && Number.isFinite(v))) ||
						wellVshFallback.size > 0);

				const grouped = new Map<
					number,
					{
						x: number[];
						y: number[];
						wells: string[];
						vsh: (number | null)[];
						facies: (string | null)[];
					}
				>();
				const groupedByFacies = new Map<
					string,
					{ rank: number; label: string; x: number[]; y: number[]; txt: string[] }
				>();
				const vshShadeX: number[] = [];
				const vshShadeY: number[] = [];
				const vshShadeC: number[] = [];
				const vshShadeMeta: string[] = [];

				rt.phit.forEach((p, i) => {
					const wn = rt.well_names[i];
					if (allowedWells && !allowedWells.has(wn)) return;
					const d = rt.depths?.[i];
					if (typeof d === 'number' && (d < minD || d > maxD)) return;
					if (
						allowedZones &&
						rtZones &&
						(!rtZones[i] || !allowedZones.has(String(rtZones[i])))
					)
						return;
					const k = rt.perm[i];
					let vv = rtVshArr?.[i] ?? null;
					if (
						(vv === null || !Number.isFinite(vv)) &&
						wn === workbench.wellId &&
						typeof d === 'number'
					) {
						vv = wellVshFallback.get(Math.round(d * 100)) ?? null;
					}
					if (p === null || k === null || !Number.isFinite(p) || !Number.isFinite(k) || k <= 0)
						return;
					const rfRaw =
						(rt as any).method &&
						workbench.multiWellStep === 'rock-typing' &&
						(rt as any).method !== projectData.drtMethod
							? projectData.classifyRockType(p, k, vv)
							: rt.rock_flags[i];
					if (rfRaw === null || rfRaw === undefined || !Number.isFinite(Number(rfRaw)))
						return;
					const rf = Number(rfRaw);
					const fName = rtFaciesArr?.[i] ?? null;
					const fRank = rtFaciesCodeArr?.[i] ?? null;
					{
						if (!grouped.has(rf))
							grouped.set(rf, { x: [], y: [], wells: [], vsh: [], facies: [] });
						const g = grouped.get(rf)!;
						g.x.push(p);
						g.y.push(k);
						g.wells.push(wn);
						g.vsh.push(vv);
						g.facies.push(fName ? `${fRank ?? '?'}: ${fName}` : null);
						if (shadeByFacies) {
							const fk = fName ? `${fRank ?? 9999}__${fName}` : '__unlabelled';
							const fl = fName ? `${fRank ?? '?'}: ${fName}` : 'Unlabelled';
							if (!groupedByFacies.has(fk)) {
								groupedByFacies.set(fk, {
									rank: fRank ?? 9999,
									label: fl,
									x: [],
									y: [],
									txt: []
								});
							}
							const fg = groupedByFacies.get(fk)!;
							fg.x.push(p);
							fg.y.push(k);
							fg.txt.push(`${wn} · Facies: ${fl} · DRT ${rf}`);
						}
						if (shadeByVshale && vv !== null && Number.isFinite(vv)) {
							vshShadeX.push(p);
							vshShadeY.push(k);
							vshShadeC.push(Number(vv));
							vshShadeMeta.push(
								`${wn} · DRT ${rf}${fName ? ` · Facies: ${fName}` : ''} · ${vshColLbl}: ${Number(vv).toFixed(3)}`
							);
						}
					}
				});

				const hasPermFits = Boolean(projectData.permTransformResult?.fits);
				const activeMwLogPoro =
					workbench.multiWellStep === 'perm-transform'
						? projectData.permTransformLogPoroCurve
						: projectData.drtLogPoroCurve;
				const mwIsCore =
					((mwSource as any)?.data_source ??
						(workbench.multiWellStep === 'perm-transform'
							? projectData.permTransformDataSource
							: projectData.drtDataSource)) !== 'log';
				const poroLbl = (mwSource as any)?.poro_label ?? (mwIsCore ? 'CPORE' : activeMwLogPoro);
				const permLbl = (mwSource as any)?.perm_label ?? (mwIsCore ? 'CPERM' : 'PERM');

				if (shadeByFacies && groupedByFacies.size > 0) {
					const sortedFac = [...groupedByFacies.entries()].sort(([, a], [, b]) => {
						if (a.rank !== b.rank) return a.rank - b.rank;
						return a.label.localeCompare(b.label);
					});
					for (const [fk, fg] of sortedFac) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: fg.label,
							x: fg.x,
							y: fg.y,
							text: fg.txt,
							marker: {
								size: hasPermFits ? 5 : 6,
								color: fk === '__unlabelled' ? '#CBD5E1' : getRockTypeColor(fg.rank),
								opacity: fk === '__unlabelled' ? 0.45 : hasPermFits ? 0.65 : 0.88
							},
							hovertemplate: `%{text}<br>${poroLbl}: %{x:.3f}<br>${permLbl}: %{y:.2f} mD<extra></extra>`
						});
					}
				} else if (shadeByVshale && vshShadeX.length > 0) {
					baseLayout.margin = { ...baseLayout.margin, t: 42, r: 52 };
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `${poroLbl}–${permLbl} (${vshColLbl})`,
						showlegend: false,
						x: vshShadeX,
						y: vshShadeY,
						text: vshShadeMeta,
						marker: {
							size: hasPermFits ? 5 : 6,
							color: vshShadeC,
							cmin: 0,
							cmax: 1,
							colorscale: [
								[0.0, '#F59E0B'],
								[0.25, '#10B981'],
								[0.5, '#0EA5E9'],
								[0.75, '#6366F1'],
								[1.0, '#334155']
							],
							showscale: true,
							colorbar: {
								title: {
									text: 'Vsh',
									side: 'top',
									font: { family: 'Inter', size: 9.5, color: '#475569' }
								},
								thickness: 8,
								len: 0.52,
								x: 1.015,
								xanchor: 'left',
								y: 0.38,
								yanchor: 'middle',
								nticks: 5,
								outlinewidth: 0,
								tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
							},
							opacity: hasPermFits ? 0.55 : 0.86
						},
						hovertemplate: `%{text}<br>${poroLbl}: %{x:.3f}<br>${permLbl}: %{y:.2f} mD<extra></extra>`
					});
				} else {
					const sortedGrouped = [...grouped.entries()].sort(([a], [b]) => {
						if (a === 0 && b !== 0) return 1;
						if (b === 0 && a !== 0) return -1;
						return a - b;
					});
					for (const [rf, g] of sortedGrouped) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name:
								Number(rf) === 0
									? `DRT 0 Non-Res (${poroLbl}/${permLbl})`
									: `DRT ${rf} (${poroLbl}/${permLbl})`,
							x: g.x,
							y: g.y,
							text: g.wells.map((w, idx) => {
								const parts = [w];
								if (g.facies[idx]) parts.push(`Facies=${g.facies[idx]}`);
								if (g.vsh[idx] !== null && Number.isFinite(g.vsh[idx])) {
									parts.push(`${vshColLbl}=${Number(g.vsh[idx]).toFixed(2)}`);
								}
								return parts.join(' · ');
							}),
							marker: {
								size: hasPermFits ? 5 : 6,
								color: getRockTypeColor(rf),
								opacity: hasPermFits ? 0.38 : 0.82
							},
							hovertemplate: `Well: %{text}<br>${poroLbl}: %{x:.3f}<br>${permLbl}: %{y:.2f} mD<extra></extra>`
						});
					}
				}
			} else {
				const phieArr = wellData.curves['PHIE'] ?? [];
				const phitArr = wellData.curves['PHIT'] ?? [];
				const hasFiniteVal = (arr: number[]) =>
					arr.some((v) => typeof v === 'number' && Number.isFinite(v) && v > 0);
				if (fallbackLogPoroLbl === 'PHIE' && !hasFiniteVal(phieArr) && hasFiniteVal(phitArr)) {
					fallbackLogPoroLbl = 'PHIT';
				} else if (
					fallbackLogPoroLbl === 'PHIT' &&
					!hasFiniteVal(phitArr) &&
					hasFiniteVal(phieArr)
				) {
					fallbackLogPoroLbl = 'PHIE';
				}
				const logPhiArr = fallbackLogPoroLbl === 'PHIE' ? phieArr : phitArr;
				const permArr = wellData.curves['PERM'] ?? [];
				const cporeArr = wellData.curves['CPORE'] ?? [];
				const cpermArr = wellData.curves['CPERM'] ?? [];
				const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);

				const lx: number[] = [];
				const ly: number[] = [];
				const lIdx: number[] = [];
				const coalLx: number[] = [];
				const coalLy: number[] = [];
				const coalLIdx: number[] = [];
				const bhLx: number[] = [];
				const bhLy: number[] = [];
				const bhLIdx: number[] = [];
				const cx: number[] = [];
				const cy: number[] = [];
				const cIdx: number[] = [];

				for (const idx of indices) {
					const p = logPhiArr[idx];
					const k = permArr[idx];
					if (Number.isFinite(p) && Number.isFinite(k) && k > 0) {
						const flag = classifySampleFlag(sampleFlags, idx);
						if (flag === 'coal') {
							coalLx.push(p);
							coalLy.push(k);
							coalLIdx.push(idx);
						} else if (flag === 'badhole') {
							bhLx.push(p);
							bhLy.push(k);
							bhLIdx.push(idx);
						} else {
							lx.push(p);
							ly.push(k);
							lIdx.push(idx);
						}
					}
					const cp = cporeArr[idx];
					const ck = cpermArr[idx];
					if (Number.isFinite(cp) && Number.isFinite(ck) && ck > 0) {
						cx.push(cp);
						cy.push(ck);
						cIdx.push(idx);
					}
				}

				const mwPrecomputeSource =
					workbench.scope === 'multi-well'
						? workbench.multiWellStep === 'perm-transform'
							? projectData.permTransformDataSource
							: projectData.drtDataSource
						: null;

				if (lx.length > 0 && mwPrecomputeSource !== 'core') {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Log Poro-Perm (${fallbackLogPoroLbl})`,
						x: lx,
						y: ly,
						customdata: lIdx,
						marker: { size: 5, color: PETRO_COLORS.perm, opacity: 0.7 }
					});
				}
				if (coalLx.length > 0 && mwPrecomputeSource !== 'core') {
					traces.push(
						buildCoalFlagTrace({
							x: coalLx,
							y: coalLy,
							customdata: coalLIdx,
							hovertemplate: `COAL<br>${fallbackLogPoroLbl}: %{x:.3f} v/v<br>PERM: %{y:.2f} mD<extra></extra>`
						})
					);
				}
				if (bhLx.length > 0 && mwPrecomputeSource !== 'core') {
					traces.push(
						buildBadholeFlagTrace({
							x: bhLx,
							y: bhLy,
							customdata: bhLIdx,
							hovertemplate: `BADHOLE<br>${fallbackLogPoroLbl}: %{x:.3f} v/v<br>PERM: %{y:.2f} mD<extra></extra>`
						})
					);
				}
				if (cx.length > 0 && mwPrecomputeSource !== 'log') {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: 'Core Plugs',
						x: cx,
						y: cy,
						customdata: cIdx,
						marker: { size: 7, color: PETRO_COLORS.core, symbol: 'diamond' }
					});
				}
			}

			// Iso-cutoff reference curves for active DRT method (FZI, Winland R35, or Lucia RFN)
			const phiGrid = Array.from({ length: 35 }, (_, i) => 0.02 + i * 0.01);
			const activeDrtMethod =
				workbench.scope === 'multi-well' ? projectData.drtMethod : 'fzi';
			const activeCutoffs =
				workbench.scope === 'multi-well'
					? projectData.activeDrtCutoffs
					: projectData.fziCutoffs;

			if (activeDrtMethod === 'winland') {
				for (const r35Val of activeCutoffs) {
					if (!Number.isFinite(r35Val) || r35Val <= 0) continue;
					const kCurve = phiGrid.map((phi) =>
						Math.pow(
							10,
							(Math.log10(r35Val) - 0.732 + 0.864 * Math.log10(phi * 100)) / 0.588
						)
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `R35=${r35Val} μm`,
						x: phiGrid,
						y: kCurve,
						line: { color: '#94A3B8', width: 1, dash: 'dash' },
						hoverinfo: 'skip'
					});
				}
			} else if (activeDrtMethod === 'lucia') {
				const luciaPhiGrid = phiGrid.filter((p) => p >= 0.035);
				for (const rfnVal of activeCutoffs) {
					if (!Number.isFinite(rfnVal) || rfnVal <= 0) continue;
					const logRfn = Math.log10(rfnVal);
					const kCurve = luciaPhiGrid.map((phi) =>
						Math.pow(
							10,
							9.7892 - 12.0838 * logRfn + (8.6711 - 8.2965 * logRfn) * Math.log10(phi)
						)
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `RFN=${rfnVal}`,
						x: luciaPhiGrid,
						y: kCurve,
						line: { color: '#94A3B8', width: 1, dash: 'dash' },
						hoverinfo: 'skip'
					});
				}
			} else if (activeDrtMethod === 'vshale') {
				const sepRows = (projectData.rockTypingResult?.diagnostics?.phi_k_separation
					?.per_drt ?? []) as Array<Record<string, any>>;
				if (!projectData.permTransformResult?.fits && sepRows.length > 0) {
					for (const row of sepRows) {
						const drtNum = Number(row.drt);
						const slp = Number(row.slope);
						const icp = Number(row.intercept);
						if (!Number.isFinite(drtNum) || !Number.isFinite(slp) || !Number.isFinite(icp))
							continue;
						const p0 = Math.max(0.02, Number(row.phi_min ?? 0.04));
						const p1 = Math.min(0.42, Number(row.phi_max ?? 0.32));
						if (p1 <= p0) continue;
						const subGrid = Array.from({ length: 12 }, (_, gi) => p0 + ((p1 - p0) * gi) / 11);
						const kTrend = subGrid.map((p) =>
							Math.pow(10, Math.max(-4, Math.min(6, slp * p + icp)))
						);
						const trendLbl = `DRT ${drtNum} Trend${row.r2 != null ? ` (R²=${Number(row.r2).toFixed(2)})` : ''}`;
						// White halo underneath so the trend stays readable over same-coloured or Vsh-shaded points
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${trendLbl} halo`,
							legendgroup: `drt_trend_${drtNum}`,
							showlegend: false,
							x: subGrid,
							y: kTrend,
							line: { color: '#FFFFFF', width: 6.5 },
							hoverinfo: 'skip'
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: trendLbl,
							legendgroup: `drt_trend_${drtNum}`,
							x: subGrid,
							y: kTrend,
							line: { color: '#0F172A', width: 4.2 },
							showlegend: false,
							hoverinfo: 'skip'
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: trendLbl,
							legendgroup: `drt_trend_${drtNum}`,
							x: subGrid,
							y: kTrend,
							line: { color: getRockTypeColor(drtNum), width: 2.6 },
							hovertemplate: `${trendLbl}<br>log₁₀K = ${slp.toFixed(2)}·Φ ${icp >= 0 ? '+' : '−'} ${Math.abs(icp).toFixed(2)}<br>Φ=%{x:.3f} · K=%{y:.2f} mD<extra></extra>`
						});
					}
				}
			} else {
				for (const fziVal of activeCutoffs) {
					if (!Number.isFinite(fziVal) || fziVal <= 0) continue;
					const kCurve = phiGrid.map(
						(phi) =>
							1014 * Math.pow(fziVal, 2) * (Math.pow(phi, 3) / Math.pow(1 - phi, 2))
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `FZI=${fziVal}`,
						x: phiGrid,
						y: kCurve,
						line: { color: '#94A3B8', width: 1, dash: 'dash' },
						hoverinfo: 'skip'
					});
				}
			}

			// Fitted Perm Transform curve(s): Global Fit (1 shared curve + iso-Vsh contours if multivariate) or per Rock Type
			if (workbench.scope === 'multi-well' && projectData.permTransformResult) {
				const ptRes = projectData.permTransformResult;
				const ptEq =
					ptRes.equation_type ?? projectData.permTransformEquationType ?? 'power_law';
				const ptExtraPreds = ptRes.extra_predictors ?? [];
				const isMultiPt = ptExtraPreds.length > 0;
				const isGlobalPt =
					(ptRes.fit_scope ?? projectData.permTransformFitScope ?? 'per_rt') === 'global';
				const buildRefExtra = (
					fitObj: { predictor_medians?: Record<string, number> },
					vshOverride?: number
				) => {
					const ref: Record<string, number> = {
						VSHALE: vshOverride ?? fitObj.predictor_medians?.['VSHALE'] ?? 0.15,
						SWIRR: fitObj.predictor_medians?.['SWIRR'] ?? 0.25,
						DT: fitObj.predictor_medians?.['DT'] ?? 70.0
					};
					return ref;
				};
				const fmtRefSuffix = (fitObj: { predictor_medians?: Record<string, number> }) => {
					if (!isMultiPt) return '';
					const parts = ptExtraPreds
						.map((p) => {
							const v = fitObj.predictor_medians?.[p];
							if (v === undefined || !Number.isFinite(v)) return null;
							return `${PERM_PREDICTOR_SHORT_LABEL[p]}=${fmtNum(v, p === 'DT' ? 1 : 2)}`;
						})
						.filter(Boolean);
					return parts.length > 0 ? ` @ med ${parts.join(', ')}` : '';
				};

				if (ptEq === 'cloud_transform' && ptRes.cloud_diagnostics) {
					const cDiag = ptRes.cloud_diagnostics;
					// Optional translucent overlay of simulated cloud points (log_phit vs PERM_TRANS)
					if (projectData.permTransformCloudShowSimOverlay) {
						const simPhiRaw = ptRes.log_phit ?? ptRes.phit ?? [];
						const simKRaw = ptRes.perm_pred ?? [];
						const simX: number[] = [];
						const simY: number[] = [];
						const allowedWSim =
							projectData.wells.length > 0 &&
							projectData.selectedWellNames.length < projectData.wells.length
								? new Set(projectData.selectedWellNames)
								: null;
						const allowedZSim =
							workbench.selectedZones.length > 0
								? new Set(workbench.selectedZones)
								: null;
						const minDSim = workbench.depthFilter?.min ?? -Infinity;
						const maxDSim = workbench.depthFilter?.max ?? Infinity;
						for (let i = 0; i < simPhiRaw.length; i++) {
							const wn = ptRes.well_names[i];
							if (allowedWSim && !allowedWSim.has(wn)) continue;
							const d = ptRes.depths?.[i];
							if (typeof d === 'number' && (d < minDSim || d > maxDSim)) continue;
							if (
								allowedZSim &&
								ptRes.zones &&
								(!ptRes.zones[i] || !allowedZSim.has(String(ptRes.zones[i])))
							)
								continue;
							const p = simPhiRaw[i];
							const k = simKRaw[i];
							if (
								p !== null &&
								p !== undefined &&
								Number.isFinite(p) &&
								p > 0 &&
								k !== null &&
								k !== undefined &&
								Number.isFinite(k) &&
								k > 0
							) {
								simX.push(p);
								simY.push(k);
							}
						}
						if (simX.length > 0) {
							const maxPts = 1500;
							const stride = simX.length > maxPts ? Math.ceil(simX.length / maxPts) : 1;
							const subX = stride > 1 ? simX.filter((_, idx) => idx % stride === 0) : simX;
							const subY = stride > 1 ? simY.filter((_, idx) => idx % stride === 0) : simY;
							traces.unshift({
								type: 'scattergl',
								mode: 'markers',
								name:
									cDiag.realization_index === -1
										? 'Simulated Cloud (P50)'
										: `Simulated Cloud (Real #${cDiag.realization_index + 1})`,
								x: subX,
								y: subY,
								marker: {
									size: 4,
									color: 'rgba(124, 58, 237, 0.28)',
									symbol: 'circle'
								},
								hovertemplate: 'Simulated Cloud<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>'
							});
						}
					}

					const pushCloudEnvelope = (
						env: { phi: number[]; p10: number[]; p25: number[]; p50: number[]; p75: number[]; p90: number[] },
						labelPrefix: string,
						lineColor: string,
						fillOuter: string,
						fillInner: string,
						showBands: boolean
					) => {
						if (!env?.phi?.length) return;
						if (showBands) {
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `${labelPrefix} P90`,
								x: env.phi,
								y: env.p90,
								line: { color: lineColor, width: 1, dash: 'dot' },
								showlegend: false,
								hovertemplate: `${labelPrefix} P90<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
							});
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `${labelPrefix} P10–P90`,
								x: env.phi,
								y: env.p10,
								fill: 'tonexty',
								fillcolor: fillOuter,
								line: { color: lineColor, width: 1, dash: 'dot' },
								hovertemplate: `${labelPrefix} P10<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
							});
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `${labelPrefix} P75`,
								x: env.phi,
								y: env.p75,
								line: { width: 0 },
								showlegend: false,
								hoverinfo: 'skip'
							});
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `${labelPrefix} P25–P75`,
								x: env.phi,
								y: env.p25,
								fill: 'tonexty',
								fillcolor: fillInner,
								line: { width: 0 },
								hoverinfo: 'skip'
							});
						}
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${labelPrefix} P50 halo`,
							x: env.phi,
							y: env.p50,
							showlegend: false,
							hoverinfo: 'skip',
							line: { color: '#FFFFFF', width: 4.5 }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${labelPrefix} P50`,
							x: env.phi,
							y: env.p50,
							line: { color: lineColor, width: 2.6 },
							hovertemplate: `${labelPrefix} P50<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
						});
					};

					if (isGlobalPt || !cDiag.envelopes || Object.keys(cDiag.envelopes).length === 0) {
						pushCloudEnvelope(
							cDiag.global_envelope,
							'Cloud',
							'#6D28D9',
							'rgba(124, 58, 237, 0.11)',
							'rgba(124, 58, 237, 0.19)',
							true
						);
					} else {
						const rtKeys = Object.keys(cDiag.envelopes).sort((a, b) => Number(a) - Number(b));
						for (const rfKey of rtKeys) {
							const rtCol = getRockTypeColor(rfKey);
							pushCloudEnvelope(
								cDiag.envelopes[rfKey],
								`RT ${rfKey} Cloud`,
								rtCol,
								'rgba(124, 58, 237, 0.06)',
								'rgba(124, 58, 237, 0.12)',
								rtKeys.length <= 4
							);
						}
					}
				} else if (isGlobalPt) {
					const gFit =
						ptRes.global_fit ??
						Object.entries(ptRes.fits || {}).find(([k]) => Number(k) >= 1)?.[1];
					if (gFit && Number.isFinite(gFit.a) && Number.isFinite(gFit.b)) {
						const gExtra = getFitExtraCoeffs(gFit, ptExtraPreds);
						const gRef = buildRefExtra(gFit);
						const kFit = phiGrid.map(
							(phi) =>
								evalPermTransformEquation(
									phi,
									gFit.a,
									gFit.b,
									ptEq,
									ptExtraPreds,
									gExtra,
									gRef
								) ?? NaN
						);
						const gLbl = formatPermFitLabel(gFit.a, gFit.b, ptEq, ptExtraPreds, gExtra);
						const gRefNote = fmtRefSuffix(gFit);

						// For Global multivariate fits with VSHALE, render iso-Vsh contours (0.0 clean & 0.40 shaly)
						if (isMultiPt && ptExtraPreds.includes('VSHALE') && (gExtra['VSHALE'] ?? 0) !== 0) {
							for (const [isoVsh, isoName, isoColor] of [
								[0.0, 'Iso Vsh=0.00 (clean)', '#16A34A'],
								[0.4, 'Iso Vsh=0.40 (shaly)', '#D97706']
							] as const) {
								const isoRef = buildRefExtra(gFit, isoVsh);
								const kIso = phiGrid.map(
									(phi) =>
										evalPermTransformEquation(
											phi,
											gFit.a,
											gFit.b,
											ptEq,
											ptExtraPreds,
											gExtra,
											isoRef
										) ?? NaN
								);
								traces.push({
									type: 'scatter',
									mode: 'lines',
									name: isoName,
									x: phiGrid,
									y: kIso,
									line: { color: isoColor, width: 1.5, dash: 'dash' },
									hovertemplate: `${isoName} (${gLbl})<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
								});
							}
						}

						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'Global Fit halo',
							x: phiGrid,
							y: kFit,
							showlegend: false,
							hoverinfo: 'skip',
							line: {
								color: '#FFFFFF',
								width: 5.5,
								dash: 'solid'
							}
						});
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: `Global Fit (${gLbl}${gRefNote})`,
							x: phiGrid,
							y: kFit,
							line: {
								color: '#0F172A',
								width: 2.8,
								dash: 'solid'
							},
							marker: {
								size: phiGrid.map((_, idx) => (idx % 6 === 0 ? 5.5 : 0)),
								color: '#FFFFFF',
								line: { color: '#0F172A', width: 1.8 }
							},
							hovertemplate: `Global Fit (${gLbl}${gRefNote}, R²=${fmtNum(gFit.r2, 3)})<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
						});
					}
				} else if (ptRes.fits) {
					for (const [rf, fit] of Object.entries(ptRes.fits)) {
						if (
							!fit ||
							!(Number(rf) >= 1) ||
							!Number.isFinite(fit.a) ||
							!Number.isFinite(fit.b)
						)
							continue;
						const fExtra = getFitExtraCoeffs(fit, ptExtraPreds);
						const fRef = buildRefExtra(fit);
						const kFit = phiGrid.map(
							(phi) =>
								evalPermTransformEquation(
									phi,
									fit.a,
									fit.b,
									ptEq,
									ptExtraPreds,
									fExtra,
									fRef
								) ?? NaN
						);
						const fLbl = formatPermFitLabel(fit.a, fit.b, ptEq, ptExtraPreds, fExtra);
						const fRefNote = fmtRefSuffix(fit);
						const rtCol = getRockTypeColor(rf);
						// High-contrast dark casing halo behind the fitted line so it stands out over same-color points
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Fit RT ${rf} halo`,
							x: phiGrid,
							y: kFit,
							showlegend: false,
							hoverinfo: 'skip',
							line: {
								color: '#0F172A',
								width: 5.5,
								dash: 'solid'
							}
						});
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: `Fit RT ${rf}${fRefNote}`,
							x: phiGrid,
							y: kFit,
							line: {
								color: rtCol,
								width: 2.8,
								dash: 'solid'
							},
							marker: {
								size: phiGrid.map((_, idx) => (idx % 6 === 0 ? 5.5 : 0)),
								color: '#FFFFFF',
								line: { color: rtCol, width: 1.8 }
							},
							hovertemplate: `RT ${rf} Fit (${fLbl}${fRefNote}, R²=${fmtNum(fit.r2, 3)})<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
						});
					}
				}
			}

			const isMwPhiK = workbench.scope === 'multi-well';
			const isCoreAxis =
				isMwPhiK &&
				((mwSource as any)?.data_source ??
					(workbench.multiWellStep === 'perm-transform'
						? projectData.permTransformDataSource
						: projectData.drtDataSource)) !== 'log';
			const isCoreMultiAxis =
				isCoreAxis &&
				workbench.multiWellStep === 'perm-transform' &&
				(((projectData.permTransformResult?.extra_predictors?.length ?? 0) > 0) ||
					projectData.permTransformExtraPredictors.length > 0);
			const mwLogPoroAxisLbl =
				(mwSource as any)?.poro_label ??
				(workbench.multiWellStep === 'perm-transform'
					? projectData.permTransformLogPoroCurve
					: projectData.drtLogPoroCurve);
			baseLayout.xaxis.title = {
				text: isMwPhiK
					? isCoreAxis
						? isCoreMultiAxis
							? `Log Porosity at Core Depths — ${mwLogPoroAxisLbl} (v/v)`
							: 'Core Porosity — CPORE (v/v)'
						: `Calculated Log Porosity — ${mwLogPoroAxisLbl} (v/v)`
					: `Porosity — ${fallbackLogPoroLbl} (v/v)`
			};
			baseLayout.xaxis.range = [0, 0.38];
			baseLayout.yaxis.title = {
				text: isMwPhiK
					? isCoreAxis
						? 'Core Permeability — CPERM (mD)'
						: 'Calculated Log Permeability — PERM (mD)'
					: 'Permeability (mD)'
			};
			baseLayout.yaxis.type = 'log';
			baseLayout.yaxis.range = [-2, 4.5];
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'sw-comparison') {
			const vshKey = 'VSHALE';
			const vclay = wellData.curves['VCLAY'] ?? [];
			const vsilt = wellData.curves['VSILT'] ?? [];
			const savedVshale = wellData.curves['VSHALE'] ?? [];
			const isSscModel = workbench.lithoParams.model === 'ssc';
			const getVshale = (index: number) => {
				const saved = savedVshale[index];
				if (Number.isFinite(saved) && saved >= 0 && saved <= 1) return saved;
				const clay = vclay[index];
				const silt = vsilt[index];
				if (isSscModel && Number.isFinite(clay) && Number.isFinite(silt)) {
					return clay + silt;
				}
				if (!isSscModel && Number.isFinite(clay)) {
					return clay;
				}
				return savedVshale[index];
			};

			const sp = workbench.saturationParams;
			const tempCurveForSat =
				(workbench.envCorrParams.useEnvCorrected ? wellData.curves['ENV_TEMP_C'] : undefined) ??
				wellData.curves['TEMP_C'] ??
				wellData.curves['TEMP'];
			const getRwAtDepth = (depthM: number, sampleIdx?: number) => {
				if (sp.rwMode === 'pickett' && Number.isFinite(sp.rwPickett) && sp.rwPickett > 0) {
					return sp.rwPickett;
				}
				const water = resolveFluidSystemWaterAtDepth(
					depthM,
					wellData.tops,
					projectData.fluidSystems,
					sp.waterSalinity,
					sp.useFluidSystems ?? true
				);
				const tOv =
					sampleIdx != null && tempCurveForSat && Number.isFinite(tempCurveForSat[sampleIdx])
						? tempCurveForSat[sampleIdx]
						: null;
				return estimateTempAndRw(depthM, sp, {
					overrideTempC: tOv,
					overrideSalinityPpm: water.salinityPpm,
					overrideRwRef: water.rwRef,
					overrideRwRefTempC: water.rwRefTempC
				}).rw;
			};

			const percentile = (arr: number[], p: number): number => {
				if (arr.length === 0) return NaN;
				const sorted = [...arr].sort((a, b) => a - b);
				const pos = Math.max(0, Math.min(sorted.length - 1, (sorted.length - 1) * p));
				const lo = Math.floor(pos);
				const hi = Math.ceil(pos);
				return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
			};
			const finiteNums = (arr: (number | null)[]): number[] =>
				arr.filter((v): v is number => v !== null && Number.isFinite(v));

			// Exclude coal intervals from all saturation comparison tracks so coal seams
			// leave clean breaks instead of distorting curves and dynamic axis scales.
			const coalFlagCurve = wellData.curves['COAL_FLAG'] ?? [];
			const vcoalCurve = wellData.curves['VCOAL'] ?? [];
			const isCoalIdx = (idx: number): boolean => {
				const cf = coalFlagCurve[idx];
				if (Number.isFinite(cf) && cf >= 0.5) return true;
				const vc = vcoalCurve[idx];
				if (Number.isFinite(vc) && vc >= 0.5) return true;
				return false;
			};

			// Shared m / a / porosity / shale-porosity curves used across Tracks 1–6
			const mStarCurve = wellData.curves['M_STAR'] ?? [];
			const mCalcCurve = wellData.curves['M_CALC'] ?? wellData.curves['M_CONTINUOUS'] ?? [];
			const phitRaw = wellData.curves['PHIT'] ?? [];
			const phieRaw = wellData.curves['PHIE'] ?? [];
			const qvCurve = wellData.curves['QV'] ?? wellData.curves['QVN'] ?? [];
			const isQvnMode = sp.qvMethod === 'qvn';
			const isEmpiricalActive = isEmpiricalMModel(sp.continuousMModel);
			const isContinuousM =
				sp.applyContinuousM &&
				(isEmpiricalActive ||
					(Number.isFinite(sp.waterLegFitSlope) &&
						Number.isFinite(sp.waterLegFitIntercept)) ||
					mCalcCurve.length > 0);
			const mArchie = Number.isFinite(sp.m) && sp.m > 0 ? sp.m : 2.0;
			const aEff =
				isContinuousM && isUnitAContinuousMModel(sp.continuousMModel)
					? 1.0
					: Number.isFinite(sp.a) && sp.a > 0
						? sp.a
						: 1.0;

			// Resolve log-derived PHIT_SH up front so Track 3 (Porosity) and Track 4 (Qvn fallback)
			// share the exact same smooth shale-porosity values.
			const phitShCurve = wellData.curves['PHIT_SH'] ?? [];
			const phidCurve = wellData.curves['PHID'] ?? [];
			const hasFiniteSwCurve = (arr?: Array<number | null>) =>
				Boolean(arr && arr.some((v) => v !== null && Number.isFinite(v)));
			const useEnhSw = workbench.enhanceParams.useEnhancedLogs;
			const useHcSw =
				workbench.lithoParams.logCorrectionMode === 'hc' &&
				(workbench.lithoParams.enableHcCorrection || workbench.lithoParams.useHcCorrected);
			const rhobSwCurve =
				useEnhSw && hasFiniteSwCurve(wellData.curves['RHOB_ENH'])
					? wellData.curves['RHOB_ENH']!
					: useHcSw && hasFiniteSwCurve(wellData.curves['RHOB_HC'])
						? wellData.curves['RHOB_HC']!
						: (wellData.curves['RHOB'] ?? []);
			const shalePoroCandidates: number[] = [];
			for (const idx of indices) {
				if (isCoalIdx(idx)) continue;
				const vsh = getVshale(idx);
				if (!Number.isFinite(vsh) || vsh < 0.65) continue;
				const phiCand = Number.isFinite(phidCurve[idx])
					? phidCurve[idx]
					: Number.isFinite(phitRaw[idx])
						? phitRaw[idx]
						: Number.isFinite(rhobSwCurve[idx])
							? (2.65 - rhobSwCurve[idx]) / 1.65
							: NaN;
				if (Number.isFinite(phiCand) && phiCand > 0 && phiCand <= 0.6) {
					shalePoroCandidates.push(Math.max(0.02, Math.min(0.5, phiCand)));
				}
			}
			const fallbackShalePoro =
				shalePoroCandidates.length >= 3 ? percentile(shalePoroCandidates, 0.5) : 0.15;
			const phiShByIdx = new Map<number, number>();
			for (const idx of indices) {
				if (isCoalIdx(idx)) continue;
				const savedPhiSh = phitShCurve[idx];
				const phiSh =
					Number.isFinite(savedPhiSh) && savedPhiSh >= 0 && savedPhiSh <= 1.0
						? savedPhiSh
						: fallbackShalePoro;
				if (Number.isFinite(phiSh) && phiSh >= 0 && phiSh <= 1.0) {
					phiShByIdx.set(idx, phiSh);
				}
			}

			const getMVal = (idx: number, phi: number): number | null => {
				if (isCoalIdx(idx)) return null;
				if (!isContinuousM) return Number.isFinite(phi) && phi > 0 ? mArchie : null;
				if (!(Number.isFinite(phi) && phi > 0)) return null;
				if (Number.isFinite(mCalcCurve[idx]) && mCalcCurve[idx] > 0) {
					return mCalcCurve[idx];
				}
				if (isEmpiricalMModel(sp.continuousMModel)) {
					return evaluateEmpiricalM(sp.continuousMModel, phi, sp.waterSalinity);
				}
				if (
					Number.isFinite(sp.waterLegFitSlope) &&
					Number.isFinite(sp.waterLegFitIntercept)
				) {
					return Math.max(
						1.0,
						Math.min(3.5, sp.waterLegFitSlope! * phi + sp.waterLegFitIntercept!)
					);
				}
				return mArchie;
			};

			// --- TRACK 1: Rw, Rt & Ro (log) ---
			// X-Axis: 'x' (xaxis)
			const rtRaw =
				wellData.curves['RT'] ??
				wellData.curves['RD'] ??
				wellData.curves['RDEP'] ??
				wellData.curves['LLD'] ??
				[];
			const rwCurve = wellData.curves['RW'] ?? [];
			const rwbCurve = wellData.curves['RWB'] ?? [];
			const rtX: (number | null)[] = [];
			const rtY: number[] = [];
			const rwX: (number | null)[] = [];
			const rwY: number[] = [];
			const rwbX: (number | null)[] = [];
			const rwbY: number[] = [];
			const roX: (number | null)[] = [];
			const roY: number[] = [];

			const getTempCAtDepth = (depthM: number): number => {
				const sTemp = Number.isFinite(sp.surfaceTemp) ? sp.surfaceTemp : 25.0;
				const tGrad = Number.isFinite(sp.tempGradient) ? sp.tempGradient : 30.0;
				if (sp.measSystem === 'imperial') {
					const tvdKft = (depthM * 3.28084) / 1000.0;
					const tempF = sTemp + tGrad * tvdKft;
					return Math.max(5, Math.min(250, ((tempF - 32.0) * 5.0) / 9.0));
				}
				return Math.max(5, Math.min(250, sTemp + tGrad * (depthM / 1000.0)));
			};

			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const coal = isCoalIdx(idx);
				const rtVal = rtRaw[idx];
				rtX.push(!coal && Number.isFinite(rtVal) && rtVal > 0 ? rtVal : null);
				rtY.push(d);

				const rwVal =
					Number.isFinite(rwCurve[idx]) && rwCurve[idx] > 0
						? rwCurve[idx]
						: getRwAtDepth(d, idx);
				rwX.push(!coal && Number.isFinite(rwVal) && rwVal > 0 ? rwVal : null);
				rwY.push(d);

				let rwbVal: number | null = null;
				if (!coal) {
					if (Number.isFinite(rwbCurve[idx]) && rwbCurve[idx] > 0) {
						rwbVal = rwbCurve[idx];
					} else if ((sp.rwbMode ?? 'shale') === 'constant') {
						rwbVal = Math.max(1e-4, sp.rwb || 0.1);
					} else if (sp.rwbMode === 'clavier_temp') {
						const tC = getTempCAtDepth(d);
						rwbVal = Math.max(1e-4, (0.146 * (25.0 + 21.5)) / (tC + 21.5));
					} else {
						const phiSh = phiShByIdx.get(idx) ?? fallbackShalePoro;
						const mValForRwb = getMVal(idx, phitRaw[idx]) ?? mArchie;
						const rshVal = Number.isFinite(sp.rsh) && sp.rsh > 0 ? sp.rsh : 2.0;
						rwbVal = Math.max(1e-4, (Math.pow(Math.max(1e-3, phiSh), mValForRwb) * rshVal) / aEff);
					}
				}
				rwbX.push(rwbVal !== null && Number.isFinite(rwbVal) && rwbVal > 0 ? rwbVal : null);
				rwbY.push(d);

				let roVal: number | null = null;
				if (!coal && Number.isFinite(rwVal) && rwVal > 0) {
					const phi = phitRaw[idx];
					const mVal = getMVal(idx, phi);
					if (mVal !== null && Number.isFinite(phi) && phi > 0.01 && phi <= 0.6) {
						const cand = (aEff * rwVal) / Math.pow(phi, mVal);
						if (Number.isFinite(cand) && cand > 0 && cand <= 1e5) {
							roVal = cand;
						}
					}
				}
				roX.push(roVal);
				roY.push(d);
			}

			const rtFinite = finiteNums(rtX);
			const roFinite = finiteNums(roX);
			const rwFinite = finiteNums(rwX);
			const rwbFinite = finiteNums(rwbX);

			if (rtFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Rt',
					x: rtX,
					y: rtY.map(toDispDepth),
					xaxis: 'x',
					line: { color: '#DC2626', width: 1.5 },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Rt: %{x:.2f} ohm·m<extra></extra>`
				});
			}
			if (roFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Ro',
					x: roX,
					y: roY.map(toDispDepth),
					xaxis: 'x',
					line: { color: '#0891B2', width: 1.3, dash: 'dot' },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Ro (100% Sw): %{x:.2f} ohm·m<extra></extra>`
				});
			}
			if (rwFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Rw',
					x: rwX,
					y: rwY.map(toDispDepth),
					xaxis: 'x',
					line: { color: '#2563EB', width: 1.5, dash: 'dash' },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Rw: %{x:.4f} ohm·m<extra></extra>`
				});
			}
			if (rwbFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Rwb',
					x: rwbX,
					y: rwbY.map(toDispDepth),
					xaxis: 'x',
					line: { color: '#7C3AED', width: 1.2, dash: 'dashdot' },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Rwb (DW bound): %{x:.4f} ohm·m<extra></extra>`
				});
			}

			// --- TRACK 2: m & m* (linear, data-driven scale) ---
			// X-Axis: 'x3' (xaxis3)
			const mX: (number | null)[] = [];
			const mY: number[] = [];
			const mStarX: (number | null)[] = [];
			const mStarY: number[] = [];

			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const coal = isCoalIdx(idx);
				const phi = phitRaw[idx];
				const mVal = getMVal(idx, phi);
				mX.push(mVal);
				mY.push(d);

				let mStarVal: number | null = null;
				if (!coal && mVal !== null && Number.isFinite(phi) && phi > 0) {
					if (Number.isFinite(mStarCurve[idx]) && mStarCurve[idx] > 0) {
						mStarVal = mStarCurve[idx];
					} else if (phi > 0.01 && phi < 0.6) {
						// Clean-rock cementation exponent m is used directly as intrinsic m*
						// so Waxman-Smits applies clay conductivity rather than cancelling it.
						mStarVal = mVal;
					}
				}
				mStarX.push(
					mStarVal !== null &&
						Number.isFinite(mStarVal) &&
						mStarVal >= 1.0 &&
						mStarVal <= 4.0
						? mStarVal
						: null
				);
				mStarY.push(d);
			}

			const mFinite = finiteNums(mX);
			const mStarFinite = finiteNums(mStarX);

			if (mFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: isContinuousM
						? isEmpiricalMModel(sp.continuousMModel)
							? `m (${EMPIRICAL_M_MODELS[sp.continuousMModel].shortLabel} continuous)`
							: 'm (Calibrated continuous)'
						: 'm (Archie)',
					x: mX,
					y: mY.map(toDispDepth),
					xaxis: 'x3',
					line: {
						color: isContinuousM ? '#0284C7' : '#64748B',
						width: isContinuousM ? 1.6 : 1.2,
						dash: isContinuousM ? 'solid' : 'dot'
					},
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>m: %{x:.2f}<extra></extra>`
				});
			}
			if (mStarFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'm* (WS)',
					x: mStarX,
					y: mStarY.map(toDispDepth),
					xaxis: 'x3',
					line: { color: '#7C3AED', width: 1.6 },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>m*: %{x:.2f}<extra></extra>`
				});
			}

			// --- TRACK 3: Porosity — PHIT, PHIE, log-derived PHIT_SH & CPORE (linear 0 -> 0.5, matching center pane) ---
			// X-Axis: 'x4' (xaxis4)
			const phitX: (number | null)[] = [];
			const phitY: number[] = [];
			const phieX: (number | null)[] = [];
			const phieY: number[] = [];
			const phitShX: (number | null)[] = [];
			const phitShY: number[] = [];
			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const coal = isCoalIdx(idx);
				const phi = phitRaw[idx];
				phitX.push(!coal && Number.isFinite(phi) && phi >= 0 && phi <= 0.6 ? phi : null);
				phitY.push(d);

				const pe = phieRaw[idx];
				phieX.push(!coal && Number.isFinite(pe) && pe >= 0 && pe <= 0.6 ? pe : null);
				phieY.push(d);

				const phiSh = phiShByIdx.get(idx) ?? null;
				phitShX.push(!coal && phiSh !== null ? phiSh : null);
				phitShY.push(d);
			}
			const phitFinite = finiteNums(phitX);
			const phieFinite = finiteNums(phieX);
			const phitShFinite = finiteNums(phitShX);

			if (phitFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PHIT',
					x: phitX,
					y: phitY.map(toDispDepth),
					xaxis: 'x4',
					line: { color: '#0284C7', width: 1.5 },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>PHIT: %{x:.3f} v/v<extra></extra>`
				});
			}
			if (phieFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PHIE',
					x: phieX,
					y: phieY.map(toDispDepth),
					xaxis: 'x4',
					line: { color: PETRO_COLORS.phie, width: 1.3, dash: 'dot' },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>PHIE: %{x:.3f} v/v<extra></extra>`
				});
			}
			if (phitShFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'PHIT_SH',
					x: phitShX,
					y: phitShY.map(toDispDepth),
					xaxis: 'x4',
					line: { color: PETRO_COLORS.shaleStroke, width: 1.4, dash: 'dash' },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>PHIT_SH: %{x:.3f} v/v<extra></extra>`
				});
			}

			const isSampleInActiveFilter = (s: any, depth: number) => {
				if (!Number.isFinite(depth)) return false;
				if (!wellData.hasActiveFilter) return true;
				const sampleZone = s?.zone ?? s?.formation ?? s?.name;
				if (
					workbench.selectedZones.length > 0 &&
					typeof sampleZone === 'string' &&
					sampleZone.trim()
				) {
					const allowed = new Set(workbench.selectedZones.map((z) => z.trim()));
					if (!allowed.has(sampleZone.trim())) return false;
				}
				return wellData.isDepthInActiveFilter(depth);
			};

			// Discrete CPORE core samples + uncovered LAS-imported CPORE curve plugs
			const cporeX: number[] = [];
			const cporeY: number[] = [];
			const cporeLabels: string[] = [];
			const coveredCporeIdx = new Set<number>();
			if (wellData.coreSamples && wellData.coreSamples.length > 0) {
				const seenPoro = new Set<string>();
				let sampleSeq = 1;
				wellData.coreSamples.forEach((s, idx) => {
					const origS = wellData.originalCoreSamples?.[idx];
					const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
					const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
					const sd = Number.isFinite(dCur) ? dCur : dRaw;
					if (!isSampleInActiveFilter(s, sd)) return;
					const pRaw = Number(s.porosity ?? s.CPORE ?? s.poro);
					const pVal =
						Number.isFinite(pRaw) && pRaw > 0
							? pRaw > 1.0
								? pRaw / 100.0
								: pRaw
							: null;
					if (pVal !== null && pVal >= 0 && pVal <= 0.6) {
						const { idx: nearIdx } = findNearestLogIndex(deptAll, sd, 0.5);
						if (nearIdx >= 0) coveredCporeIdx.add(nearIdx);
						const key = `${sd.toFixed(3)}_${pVal.toFixed(5)}`;
						if (!seenPoro.has(key)) {
							seenPoro.add(key);
							cporeX.push(pVal);
							cporeY.push(sd);
							const sName = String(
								s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`
							).trim();
							cporeLabels.push(sName);
						}
					}
				});
			}

			// Always union any uncovered LAS CPORE curve points so partial SCAL/RCA rows never hide LAS core
			const cporeRaw = wellData.curves['CPORE'] ?? wellData.curves['CORE_PORO'];
			if (cporeRaw && cporeRaw.length === deptAll.length) {
				for (const idx of indices) {
					if (coveredCporeIdx.has(idx)) continue;
					const d = deptAll[idx];
					const pRaw = Number(cporeRaw[idx]);
					const pVal =
						Number.isFinite(pRaw) && pRaw > 0
							? pRaw > 1.0
								? pRaw / 100.0
								: pRaw
							: null;
					if (Number.isFinite(d) && pVal !== null && pVal >= 0 && pVal <= 0.6) {
						cporeX.push(pVal);
						cporeY.push(d);
						cporeLabels.push('');
					}
				}
			}

			if (cporeX.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'CPORE',
					x: cporeX,
					y: cporeY.map(toDispDepth),
					xaxis: 'x4',
					text: cporeLabels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
					marker: {
						symbol: 'circle',
						color: '#0F172A',
						size: 6,
						line: { color: '#FFFFFF', width: 0.5 }
					},
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>CPORE: %{x:.3f} v/v%{text}<extra></extra>`
				});
			}

			// --- TRACK 4: Qv / Qvn & Qv core (linear, dynamic scale) ---
			// X-Axis: 'x5' (xaxis5)
			const isDwQvMode = (sp.qvMethod ?? 'cec') === 'dual_water';
			const qvLabel = isQvnMode ? 'Qvn' : isDwQvMode ? 'Qv (DW)' : 'Qv';
			const qvUnit = isQvnMode ? 'v/v' : 'meq/mL';
			const swbCurveForQv = wellData.curves['SWB'] ?? [];
			const salCurveForQv = wellData.curves['RW_SAL'] ?? [];
			const qvLogX: (number | null)[] = [];
			const qvLogY: number[] = [];
			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const coal = isCoalIdx(idx);
				let qVal: number | null = null;
				if (!coal) {
					const rawQ = qvCurve[idx];
					if (Number.isFinite(rawQ)) {
						qVal = rawQ;
					} else if (isDwQvMode) {
						const pt = phitRaw[idx];
						const pe = phieRaw[idx];
						const swbVal = Number.isFinite(swbCurveForQv[idx])
							? swbCurveForQv[idx]
							: Number.isFinite(pt) && pt > 1e-4 && Number.isFinite(pe)
								? Math.max(0, Math.min(1, 1 - pe / pt))
								: Number.NaN;
						if (Number.isFinite(swbVal)) {
							const salVal = Number.isFinite(salCurveForQv[idx])
								? salCurveForQv[idx]
								: sp.waterSalinity;
							qVal = estimateQvFromSwb(swbVal, salVal);
						}
					} else {
						const phi = phitRaw[idx];
						const rawClay = Number.isFinite(vclay[idx]) ? vclay[idx] : getVshale(idx);
						if (Number.isFinite(phi) && phi > 0.02 && Number.isFinite(rawClay) && rawClay >= 0) {
							const vclayBulk = Math.max(0, Math.min(1, rawClay * Math.max(0, 1 - phi)));
							const phiSh = phiShByIdx.get(idx) ?? 0.15;
							const vclayWet = Math.min(1, vclayBulk / Math.max(0.2, 1 - Math.min(0.8, phiSh)));
							const rhoClay = Number.isFinite(sp.rhoDryClay) && sp.rhoDryClay > 0 ? sp.rhoDryClay : 2.71;
							const cecClay = Number.isFinite(sp.cecClay) && sp.cecClay >= 0 ? sp.cecClay : 0.1;
							qVal = isQvnMode
								? Math.min(1.0, (vclayWet * phiSh) / phi)
								: (vclayBulk * rhoClay * cecClay) / phi;
						}
					}
				}
				qvLogX.push(qVal !== null && Number.isFinite(qVal) && qVal >= 0 && qVal <= 5.0 ? qVal : null);
				qvLogY.push(d);
			}
			const qvLogFinite = finiteNums(qvLogX);
			if (qvLogFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: qvLabel,
					x: qvLogX,
					y: qvLogY.map(toDispDepth),
					xaxis: 'x5',
					line: { color: '#D97706', width: 1.5 },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>${qvLabel}: %{x:.3f} ${qvUnit}<extra></extra>`
				});
			}

			// Discrete Qv Core samples
			const qvCoreX: number[] = [];
			const qvCoreY: number[] = [];
			const qvCoreLabels: string[] = [];
			const coveredQvIdx = new Set<number>();
			if (wellData.coreSamples && wellData.coreSamples.length > 0) {
				const seenQv = new Set<string>();
				let sampleSeq = 1;
				wellData.coreSamples.forEach((s, idx) => {
					const origS = wellData.originalCoreSamples?.[idx];
					const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
					const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
					const sd = Number.isFinite(dCur) ? dCur : dRaw;
					if (!isSampleInActiveFilter(s, sd)) return;
					const qvRaw = Number(s.qv ?? s.QV ?? s.qv_core ?? s.QV_CORE);
					if (Number.isFinite(sd) && Number.isFinite(qvRaw) && qvRaw >= 0) {
						const { idx: nearIdx } = findNearestLogIndex(deptAll, sd, 0.5);
						if (nearIdx >= 0) coveredQvIdx.add(nearIdx);
						const key = `${sd.toFixed(3)}_${qvRaw.toFixed(4)}`;
						if (!seenQv.has(key)) {
							seenQv.add(key);
							qvCoreX.push(qvRaw);
							qvCoreY.push(sd);
							const sName = String(
								s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`
							).trim();
							qvCoreLabels.push(sName);
						}
					}
				});
			}

			const qvCoreRaw = wellData.curves['QV_CORE'];
			if (qvCoreRaw && qvCoreRaw.length === deptAll.length) {
				for (const idx of indices) {
					if (coveredQvIdx.has(idx)) continue;
					const d = deptAll[idx];
					const qvRaw = Number(qvCoreRaw[idx]);
					if (Number.isFinite(d) && Number.isFinite(qvRaw) && qvRaw >= 0) {
						qvCoreX.push(qvRaw);
						qvCoreY.push(d);
						qvCoreLabels.push('');
					}
				}
			}

			if (qvCoreX.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'Qv Core',
					x: qvCoreX,
					y: qvCoreY.map(toDispDepth),
					xaxis: 'x5',
					text: qvCoreLabels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
					marker: {
						symbol: 'diamond',
						color: '#B45309',
						size: 6,
						line: { color: '#FFFFFF', width: 0.6 }
					},
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Qv Core: %{x:.3f} meq/mL%{text}<extra></extra>`
				});
			}

			// Discrete core m / n (cementation / saturation exponent) calibration points
			const collectCoreExponent = (
				keys: string[],
				lo: number,
				hi: number
			): { x: number[]; y: number[]; labels: string[] } => {
				const out = { x: [] as number[], y: [] as number[], labels: [] as string[] };
				if (!wellData.coreSamples || wellData.coreSamples.length === 0) return out;
				const seen = new Set<string>();
				let sampleSeq = 1;
				wellData.coreSamples.forEach((s: any, idx: number) => {
					const origS = wellData.originalCoreSamples?.[idx];
					const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
					const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
					const sd = Number.isFinite(dCur) ? dCur : dRaw;
					if (!isSampleInActiveFilter(s, sd)) return;
					let raw = NaN;
					for (const k of keys) {
						const v = s[k];
						if (v !== null && v !== undefined && String(v).trim() !== '') {
							raw = Number(v);
							break;
						}
					}
					if (!Number.isFinite(sd) || !Number.isFinite(raw) || raw < lo || raw > hi) return;
					const key = `${sd.toFixed(3)}_${raw.toFixed(4)}`;
					if (seen.has(key)) return;
					seen.add(key);
					out.x.push(raw);
					out.y.push(sd);
					out.labels.push(String(s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`).trim());
				});
				return out;
			};
			const mCore = collectCoreExponent(
				[
					'm',
					'M',
					'm_core',
					'M_CORE',
					'core_m',
					'CORE_M',
					'cementation',
					'cementation_factor',
					'cementation_exponent',
					'cement_exp',
					'm_exp',
					'm_exponent'
				],
				0.5,
				6
			);
			const nCore = collectCoreExponent(
				[
					'n',
					'N',
					'n_core',
					'N_CORE',
					'core_n',
					'CORE_N',
					'saturation_exponent',
					'sat_exponent',
					'sat_exp',
					'n_exp',
					'n_exponent'
				],
				0.5,
				8
			);

			if (mCore.x.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'm Core',
					x: mCore.x,
					y: mCore.y.map(toDispDepth),
					xaxis: 'x3',
					text: mCore.labels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
					marker: {
						symbol: 'diamond',
						color: '#0369A1',
						size: 7,
						line: { color: '#FFFFFF', width: 0.6 }
					},
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>m Core: %{x:.2f}%{text}<extra></extra>`
				});
			}

			// --- n track: Archie / per-zone saturation exponent (N_CALC or scalar) & core n ---
			// X-Axis: 'x7' (xaxis7)
			const nCalcCurve = wellData.curves['N_CALC'] ?? [];
			const nArchie = Number.isFinite(sp.n) && sp.n > 0 ? sp.n : 2.0;
			const nLogX: (number | null)[] = [];
			const nLogY: number[] = [];
			let nHasCurve = false;
			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const nCurveVal = nCalcCurve[idx];
				if (Number.isFinite(nCurveVal) && nCurveVal > 0) {
					nHasCurve = true;
					nLogX.push(isCoalIdx(idx) ? null : nCurveVal);
				} else {
					nLogX.push(isCoalIdx(idx) ? null : nArchie);
				}
				nLogY.push(d);
			}
			const nLogFinite = finiteNums(nLogX);
			if (nLogFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: nHasCurve ? 'n (Zone / Calc)' : 'n (Archie)',
					x: nLogX,
					y: nLogY.map(toDispDepth),
					xaxis: 'x7',
					line: { color: nHasCurve ? '#7C3AED' : '#64748B', width: nHasCurve ? 1.5 : 1.2, dash: nHasCurve ? 'solid' : 'dot' },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>n: %{x:.2f}<extra></extra>`
				});
			}
			if (nCore.x.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'n Core',
					x: nCore.x,
					y: nCore.y.map(toDispDepth),
					xaxis: 'x7',
					text: nCore.labels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
					marker: {
						symbol: 'diamond',
						color: '#BE123C',
						size: 7,
						line: { color: '#FFFFFF', width: 0.6 }
					},
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>n Core: %{x:.2f}%{text}<extra></extra>`
				});
			}

			// --- TRACK 5: VSHALE ---
			// X-Axis: 'x6' (xaxis6)
			const vshX: (number | null)[] = [];
			const vshY: number[] = [];
			const vshIndices: number[] = [];
			for (const idx of indices) {
				const depth = deptAll[idx];
				if (!Number.isFinite(depth)) continue;
				const coal = isCoalIdx(idx);
				const vsh = getVshale(idx);
				vshX.push(!coal && Number.isFinite(vsh) && vsh >= 0 && vsh <= 1 ? vsh : null);
				vshY.push(toDispDepth(depth));
				vshIndices.push(idx);
			}

			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: vshKey,
				x: vshX,
				y: vshY,
				xaxis: 'x6',
				customdata: vshIndices,
				line: { color: '#16A34A', width: 1.5 },
				fill: 'tozerox',
				fillcolor: 'rgba(22, 163, 74, 0.16)',
				hovertemplate: `${vshKey}: %{x:.3f} v/v<br>Depth: %{y:.2f} ${dUnit}<extra></extra>`
			});

			// --- TRACK 6: Sw Comparison ---
			// X-Axis: 'x2' (xaxis2)
			// Supports comparing models on their native basis, or aligned on a common Total (SWT)
			// or Effective (SWE) basis so models are directly comparable without Swb offset.
			const basisMode = swCompBasisMode;
			const models =
				basisMode === 'total'
					? ([
							{ key: 'SWT_ARCHIE', label: 'Archie (SWT)', short: 'Archie', color: '#64748B', method: 'archie', derivedFromSwt: false },
							{ key: 'SWT_WAXMAN', label: 'Waxman-Smits (SWT)', short: 'WS', color: '#2563EB', method: 'waxman_smits', derivedFromSwt: false },
							{ key: 'SWT_SIMANDOUX', label: 'Simandoux (SWT)', short: 'Sim', color: '#D97706', method: 'simandoux', derivedFromSwt: false },
							{ key: 'SWT_INDONESIAN', label: 'Indonesian (SWT)', short: 'Indon', color: '#059669', method: 'indonesian', derivedFromSwt: false },
							{ key: 'SWT_DUAL_WATER', label: 'Dual Water (SWT)', short: 'DW', color: '#7C3AED', method: 'dual_water', derivedFromSwt: false }
						] as const)
					: basisMode === 'effective'
						? ([
								{ key: 'SWE_ARCHIE', label: 'Archie (SWE)', short: 'Archie', color: '#64748B', method: 'archie', derivedFromSwt: true },
								{ key: 'SWE_WAXMAN', label: 'Waxman-Smits (SWE)', short: 'WS', color: '#2563EB', method: 'waxman_smits', derivedFromSwt: true },
								{ key: 'SWE_SIMANDOUX', label: 'Simandoux (SWE)', short: 'Sim', color: '#D97706', method: 'simandoux', derivedFromSwt: false },
								{ key: 'SWE_INDONESIAN', label: 'Indonesian (SWE)', short: 'Indon', color: '#059669', method: 'indonesian', derivedFromSwt: false },
								{ key: 'SWE_DUAL_WATER', label: 'Dual Water (SWE)', short: 'DW', color: '#7C3AED', method: 'dual_water', derivedFromSwt: true }
							] as const)
						: ([
								{ key: 'SWT_ARCHIE', label: 'Archie (SWT)', short: 'Archie(t)', color: '#64748B', method: 'archie', derivedFromSwt: false },
								{ key: 'SWT_WAXMAN', label: 'Waxman-Smits (SWT)', short: 'WS(t)', color: '#2563EB', method: 'waxman_smits', derivedFromSwt: false },
								{ key: 'SWE_SIMANDOUX', label: 'Simandoux (SWE)', short: 'Sim(e)', color: '#D97706', method: 'simandoux', derivedFromSwt: false },
								{ key: 'SWE_INDONESIAN', label: 'Indonesian (SWE)', short: 'Indon(e)', color: '#059669', method: 'indonesian', derivedFromSwt: false },
								{ key: 'SWT_DUAL_WATER', label: 'Dual Water (SWT)', short: 'DW(t)', color: '#7C3AED', method: 'dual_water', derivedFromSwt: false }
							] as const);

			// Clay-bound water floor Swb (prefer backend SWB curve, fallback to 1 - PHIE / PHIT)
			const swbCurve = wellData.curves['SWB'] ?? [];
			const swbX: (number | null)[] = [];
			const swbY: number[] = [];
			if (basisMode !== 'effective') {
				for (const idx of indices) {
					const d = deptAll[idx];
					if (!Number.isFinite(d)) continue;
					const coal = isCoalIdx(idx);
					const savedSwb = swbCurve[idx];
					const pt = phitRaw[idx];
					const pe = phieRaw[idx];
					if (!coal && Number.isFinite(savedSwb) && savedSwb >= 0 && savedSwb <= 1) {
						swbX.push(savedSwb);
					} else if (
						!coal &&
						Number.isFinite(pt) &&
						pt > 1e-4 &&
						Number.isFinite(pe) &&
						pe >= 0
					) {
						swbX.push(Math.max(0, Math.min(1, 1 - pe / pt)));
					} else {
						swbX.push(null);
					}
					swbY.push(toDispDepth(d));
				}
			}
			const swbFinite = finiteNums(swbX);
			if (swbFinite.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Swb',
					x: swbX,
					y: swbY,
					xaxis: 'x2',
					line: { color: '#94A3B8', width: 1.1, dash: 'dot' },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Swb (bound): %{x:.3f} v/v<extra></extra>`
				});
			}

			for (const model of models) {
				const modelSw = wellData.curves[model.key] ?? [];
				const xs: (number | null)[] = [];
				const ys: number[] = [];
				const customIdx: number[] = [];
				const vshAtDepth: (number | null)[] = [];
				for (const idx of indices) {
					const depth = deptAll[idx];
					if (!Number.isFinite(depth)) continue;
					const coal = isCoalIdx(idx);
					const vsh = getVshale(idx);
					const modelValue = modelSw[idx];
					// In All SWE mode, SWT->SWE conversion SWE = (SWT - Swb)/(1 - Swb) has
					// error gain PHIT/PHIE = 1/(1 - Swb) and becomes singular in non-reservoir
					// shales (low PHIE, high Swb, or high Vsh), causing rail-to-rail 0<->1 spikes.
					let singularSwe = false;
					if (basisMode === 'effective' && model.derivedFromSwt) {
						const pt = phitRaw[idx];
						const pe = phieRaw[idx];
						const swbLocal =
							Number.isFinite(pt) && pt > 1e-4 && Number.isFinite(pe) && pe >= 0
								? Math.max(0, Math.min(1, 1 - pe / pt))
								: Number.isFinite(swbCurve[idx])
									? swbCurve[idx]
									: 0;
						if (
							(Number.isFinite(pe) && pe < 0.015) ||
							swbLocal > 0.75 ||
							(Number.isFinite(vsh) && vsh > 0.75)
						) {
							singularSwe = true;
						}
					}
					xs.push(
						!coal &&
							!singularSwe &&
							Number.isFinite(modelValue) &&
							modelValue >= 0 &&
							modelValue <= 1
							? modelValue
							: null
					);
					ys.push(toDispDepth(depth));
					customIdx.push(idx);
					vshAtDepth.push(!coal && Number.isFinite(vsh) && vsh >= 0 && vsh <= 1 ? vsh : null);
				}
				const isSelected = workbench.saturationParams.method === model.method;
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: model.label,
					x: xs,
					y: ys,
					xaxis: 'x2',
					customdata: customIdx,
					text: vshAtDepth,
					opacity: isSelected ? 1.0 : 0.72,
					line: { color: model.color, width: isSelected ? 2.2 : 1.2 },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>${model.label}: %{x:.3f}<br>${vshKey}: %{text:.3f}<extra></extra>`
				});
			}

			// Core water saturation (CSW / Dean-Stark) markers if available
			const cswX: number[] = [];
			const cswY: number[] = [];
			const cswLabels: string[] = [];
			const coveredCswIdx = new Set<number>();
			if (wellData.coreSamples && wellData.coreSamples.length > 0) {
				const seenCsw = new Set<string>();
				let sampleSeq = 1;
				wellData.coreSamples.forEach((s, idx) => {
					const origS = wellData.originalCoreSamples?.[idx];
					const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
					const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
					const sd = Number.isFinite(dCur) ? dCur : dRaw;
					if (!isSampleInActiveFilter(s, sd)) return;
					const swRaw = Number(s.sw ?? s.SW ?? s.csw ?? s.CSW ?? s.sw_core ?? s.SW_CORE);
					const swVal =
						Number.isFinite(swRaw) && swRaw >= 0
							? swRaw > 1.0
								? swRaw / 100.0
								: swRaw
							: null;
					if (swVal !== null && swVal >= 0 && swVal <= 1.0) {
						const { idx: nearIdx } = findNearestLogIndex(deptAll, sd, 0.5);
						if (nearIdx >= 0) coveredCswIdx.add(nearIdx);
						const key = `${sd.toFixed(3)}_${swVal.toFixed(4)}`;
						if (!seenCsw.has(key)) {
							seenCsw.add(key);
							cswX.push(swVal);
							cswY.push(sd);
							const sName = String(
								s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`
							).trim();
							cswLabels.push(sName);
						}
					}
				});
			}
			const cswRaw = wellData.curves['CSW'] ?? wellData.curves['SW_CORE'];
			if (cswRaw && cswRaw.length === deptAll.length) {
				for (const idx of indices) {
					if (coveredCswIdx.has(idx)) continue;
					const d = deptAll[idx];
					const swRaw = Number(cswRaw[idx]);
					const swVal =
						Number.isFinite(swRaw) && swRaw >= 0
							? swRaw > 1.0
								? swRaw / 100.0
								: swRaw
							: null;
					if (Number.isFinite(d) && swVal !== null && swVal >= 0 && swVal <= 1.0) {
						cswX.push(swVal);
						cswY.push(d);
						cswLabels.push('');
					}
				}
			}
			if (cswX.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'CSW (Core)',
					x: cswX,
					y: cswY.map(toDispDepth),
					xaxis: 'x2',
					text: cswLabels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
					marker: {
						symbol: 'circle',
						color: '#0F172A',
						size: 6,
						line: { color: '#FFFFFF', width: 0.6 }
					},
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>CSW: %{x:.3f} v/v%{text}<extra></extra>`
				});
			}

			baseLayout.dragmode = 'pan';
			const baseX = { ...baseLayout.xaxis };
			// Track 1: Rw, Rwb, Rt & Ro (decade-snapped dynamic log scale with minor gridlines)
			const minRwVal = rwFinite.length > 0 ? Math.min(...rwFinite) : 0.05;
			const minRwbVal = rwbFinite.length > 0 ? Math.min(...rwbFinite) : minRwVal;
			const minRtVal = rtFinite.length > 0 ? Math.min(...rtFinite) : 0.2;
			const minResVal = Math.min(minRwVal, minRwbVal, minRtVal, 0.02);
			const xMinLog = Math.min(-2, Math.floor(Math.log10(Math.max(1e-4, minResVal))));
			const p98Rt =
				rtFinite.length >= 20
					? percentile(rtFinite, 0.98)
					: rtFinite.length > 0
						? Math.max(...rtFinite)
						: 10;
			const maxRwVal = rwFinite.length > 0 ? Math.max(...rwFinite) : 0.1;
			const refMaxRes = Math.max(p98Rt, maxRwVal, 10);
			const xMaxLog =
				refMaxRes > 1000
					? Math.log10(2000)
					: Math.max(1, Math.min(3, Math.ceil(Math.log10(refMaxRes))));
			const formatLogTick = (logExp: number): string => {
				const v = Math.pow(10, logExp);
				if (v >= 1000) return String(Math.round(v));
				if (v >= 1) return String(Number(v.toFixed(1)));
				return String(Number(v.toFixed(4)));
			};

			baseLayout.xaxis = {
				...baseX,
				domain: SW_COMP_DOMAINS.res,
				title: undefined,
				automargin: false,
				type: 'log',
				range: [xMinLog, xMaxLog],
				dtick: 1,
				minor: {
					dtick: 'D1',
					showgrid: true,
					gridcolor: '#F1F5F9',
					gridwidth: 1
				},
				anchor: 'y',
				fixedrange: true
			};

			// Track 2: m & m* (dynamic data-driven linear scale)
			const allMVals = [...mFinite, ...mStarFinite, ...mCore.x];
			const [mRangeMin, mRangeMax] = exponentAxisRange(allMVals, [1.5, 2.5]);
			baseLayout.xaxis3 = {
				...baseX,
				domain: SW_COMP_DOMAINS.m,
				title: undefined,
				automargin: false,
				type: 'linear',
				range: [mRangeMin, mRangeMax],
				anchor: 'y',
				fixedrange: true
			};
			// Track n: saturation exponent (Archie scalar & core n), dynamic linear scale
			const allNVals = [...nLogFinite, ...nCore.x];
			const [nRangeMin, nRangeMax] = exponentAxisRange(allNVals, [1.5, 2.5]);
			baseLayout.xaxis7 = {
				...baseX,
				domain: SW_COMP_DOMAINS.n,
				title: undefined,
				automargin: false,
				type: 'linear',
				range: [nRangeMin, nRangeMax],
				anchor: 'y',
				fixedrange: true
			};
			// Track 3: Porosity — PHIT, PHIE, PHIT_SH & CPORE (linear 0 -> 0.5 matching center pane)
			baseLayout.xaxis4 = {
				...baseX,
				domain: SW_COMP_DOMAINS.poro,
				title: undefined,
				automargin: false,
				type: 'linear',
				range: [POROSITY_TRACK_RANGE[0], POROSITY_TRACK_RANGE[1]],
				anchor: 'y',
				fixedrange: true
			};
			// Track 4: Qv / Qvn & Qv Core (dynamic linear scale)
			const allQvVals = [...qvLogFinite, ...qvCoreX].filter((v) => Number.isFinite(v));
			const qvP98 =
				allQvVals.length >= 20
					? percentile(allQvVals, 0.98)
					: allQvVals.length > 0
						? Math.max(...allQvVals)
						: 1.0;
			const qvCap = isQvnMode ? 2.0 : 3.0;
			const qvStep = qvP98 <= 0.6 ? 0.1 : 0.25;
			const qvUpper = Math.max(
				0.5,
				Math.min(qvCap, Math.ceil((qvP98 * 1.15) / qvStep) * qvStep)
			);
			baseLayout.xaxis5 = {
				...baseX,
				domain: SW_COMP_DOMAINS.qv,
				title: undefined,
				automargin: false,
				type: 'linear',
				range: [0, qvUpper],
				anchor: 'y',
				fixedrange: true
			};
			// Track 5: VSHALE (linear)
			baseLayout.xaxis6 = {
				...baseX,
				domain: SW_COMP_DOMAINS.vsh,
				title: undefined,
				automargin: false,
				type: 'linear',
				range: [0, 1],
				anchor: 'y',
				fixedrange: true
			};
			// Track 6: Sw comparison (linear reversed)
			baseLayout.xaxis2 = {
				...baseX,
				domain: SW_COMP_DOMAINS.sw,
				title: undefined,
				automargin: false,
				type: 'linear',
				range: [1, 0],
				anchor: 'y',
				fixedrange: true
			};

			// Reference lines: Rsh (for Simandoux/Indonesian) & Sw pay cutoff
			const swShapes: any[] = [];
			const swAnnotations: any[] = [];
			if (
				(sp.method === 'simandoux' || sp.method === 'indonesian') &&
				Number.isFinite(sp.rsh) &&
				sp.rsh > 0 &&
				sp.rsh >= Math.pow(10, xMinLog) &&
				sp.rsh <= Math.pow(10, xMaxLog)
			) {
				swShapes.push({
					type: 'line',
					xref: 'x',
					yref: 'paper',
					x0: sp.rsh,
					x1: sp.rsh,
					y0: 0,
					y1: 1,
					line: { color: '#64748B', width: 1, dash: 'dashdot' }
				});
				swAnnotations.push({
					xref: 'x',
					yref: 'paper',
					x: Math.log10(sp.rsh),
					y: 0.995,
					text: `Rsh=${sp.rsh.toFixed(1)}`,
					showarrow: false,
					xanchor: Math.log10(sp.rsh) > 0.5 * (xMinLog + xMaxLog) ? 'right' : 'left',
					yanchor: 'top',
					font: { family: 'Inter', size: 8.5, color: '#475569' },
					bgcolor: 'rgba(255,255,255,0.8)'
				});
			}
			if (Number.isFinite(sp.swPayCutoff) && sp.swPayCutoff > 0 && sp.swPayCutoff < 1) {
				swShapes.push({
					type: 'line',
					xref: 'x2',
					yref: 'paper',
					x0: sp.swPayCutoff,
					x1: sp.swPayCutoff,
					y0: 0,
					y1: 1,
					line: { color: '#DC2626', width: 1, dash: 'dot' }
				});
				swAnnotations.push({
					xref: 'x2',
					yref: 'paper',
					x: sp.swPayCutoff,
					y: 0.995,
					text: `Sw=${sp.swPayCutoff.toFixed(2)}`,
					showarrow: false,
					// Track 6 is reversed [1, 0], so values >= 0.5 sit on the left half -> anchor left to keep text inside Track 6
					xanchor: sp.swPayCutoff >= 0.5 ? 'left' : 'right',
					yanchor: 'top',
					font: { family: 'Inter', size: 8.5, color: '#B91C1C' },
					bgcolor: 'rgba(255,255,255,0.8)'
				});
			}
			if (swShapes.length > 0) baseLayout.shapes = swShapes;
			if (swAnnotations.length > 0) baseLayout.annotations = swAnnotations;

			// Build per-track header metadata aligned to the 6 domains
			const mTraceName = isContinuousM
				? isEmpiricalMModel(sp.continuousMModel)
					? `m (${EMPIRICAL_M_MODELS[sp.continuousMModel].shortLabel} continuous)`
					: 'm (Calibrated continuous)'
				: 'm (Archie)';
			const mShortLabel = isContinuousM
				? isEmpiricalMModel(sp.continuousMModel)
					? `m (${EMPIRICAL_M_MODELS[sp.continuousMModel].shortLabel})`
					: 'm (Cal)'
				: 'm';
			const headerTracks: SwCompHeaderTrack[] = [
				{
					key: 'res',
					title: 'Resistivity (Ω·m)',
					leftLabel: formatLogTick(xMinLog),
					rightLabel: formatLogTick(xMaxLog),
					domain: SW_COMP_DOMAINS.res,
					items: [
						...(rtFinite.length > 0
							? [{ traceName: 'Rt', label: 'Rt', title: 'True formation resistivity (Rt)', color: '#DC2626', kind: 'solid' as const }]
							: []),
						...(roFinite.length > 0
							? [{ traceName: 'Ro', label: 'Ro', title: '100% water-bearing resistivity (a·Rw / Φ^m)', color: '#0891B2', kind: 'dotted' as const }]
							: []),
						...(rwFinite.length > 0
							? [{ traceName: 'Rw', label: 'Rw', title: 'Formation water resistivity (Rw)', color: '#2563EB', kind: 'dashed' as const }]
							: []),
						...(rwbFinite.length > 0
							? [{ traceName: 'Rwb', label: 'Rwb', title: 'Dual Water clay-bound water resistivity (Rwb)', color: '#7C3AED', kind: 'dashed' as const }]
							: [])
					]
				},
				{
					key: 'm',
					title: 'm & m*',
					leftLabel: String(mRangeMin),
					rightLabel: String(mRangeMax),
					domain: SW_COMP_DOMAINS.m,
					items: [
						...(mFinite.length > 0
							? [{
									traceName: mTraceName,
									label: mShortLabel,
									title: mTraceName,
									color: isContinuousM ? '#0284C7' : '#64748B',
									kind: isContinuousM ? ('solid' as const) : ('dotted' as const)
								}]
							: []),
						...(mStarFinite.length > 0
							? [{ traceName: 'm* (WS)', label: 'm*', title: 'Waxman-Smits intrinsic cementation exponent (m*)', color: '#7C3AED', kind: 'solid' as const }]
							: []),
						...(mCore.x.length > 0
							? [{ traceName: 'm Core', label: 'Core', title: 'Core cementation exponent m measurements', color: '#0369A1', kind: 'diamond' as const }]
							: [])
					]
				},
				{
					key: 'n',
					title: 'n',
					leftLabel: String(nRangeMin),
					rightLabel: String(nRangeMax),
					domain: SW_COMP_DOMAINS.n,
					items: [
						...(nLogFinite.length > 0
							? [{ traceName: 'n (Archie)', label: 'n', title: 'Saturation exponent n (from saturation parameters)', color: '#64748B', kind: 'dotted' as const }]
							: []),
						...(nCore.x.length > 0
							? [{ traceName: 'n Core', label: 'Core', title: 'Core saturation exponent n measurements', color: '#BE123C', kind: 'diamond' as const }]
							: [])
					]
				},
				{
					key: 'poro',
					title: 'Porosity (v/v)',
					leftLabel: String(POROSITY_TRACK_RANGE[0]),
					rightLabel: String(POROSITY_TRACK_RANGE[1]),
					domain: SW_COMP_DOMAINS.poro,
					items: [
						...(phitFinite.length > 0
							? [{ traceName: 'PHIT', label: 'PHIT', title: 'Total porosity (PHIT)', color: '#0284C7', kind: 'solid' as const }]
							: []),
						...(phieFinite.length > 0
							? [{ traceName: 'PHIE', label: 'PHIE', title: 'Effective porosity (PHIE)', color: PETRO_COLORS.phie, kind: 'dotted' as const }]
							: []),
						...(phitShFinite.length > 0
							? [{ traceName: 'PHIT_SH', label: 'PHIT_SH', title: 'Log-derived shale porosity (PHIT_SH)', color: PETRO_COLORS.shaleStroke, kind: 'dashed' as const }]
							: []),
						...(cporeX.length > 0
							? [{ traceName: 'CPORE', label: 'CPORE', title: 'Core porosity plugs (CPORE)', color: '#0F172A', kind: 'marker' as const }]
							: [])
					]
				},
				{
					key: 'qv',
					title: `${qvLabel} (${qvUnit})`,
					leftLabel: '0',
					rightLabel: String(Number(qvUpper.toFixed(2))),
					domain: SW_COMP_DOMAINS.qv,
					items: [
						...(qvLogFinite.length > 0
							? [{ traceName: qvLabel, label: qvLabel, title: isQvnMode ? 'Normalized clay counterion concentration (Qvn)' : 'Cation exchange capacity per unit pore volume (Qv)', color: '#D97706', kind: 'solid' as const }]
							: []),
						...(qvCoreX.length > 0
							? [{ traceName: 'Qv Core', label: 'Core', title: 'Core Qv measurements', color: '#B45309', kind: 'diamond' as const }]
							: [])
					]
				},
				{
					key: 'vsh',
					title: `${vshKey} (v/v)`,
					leftLabel: '0',
					rightLabel: '1',
					domain: SW_COMP_DOMAINS.vsh,
					items: [
						{ traceName: vshKey, label: vshKey, title: 'Shale volume (v/v)', color: '#16A34A', kind: 'fill' as const }
					]
				},
				{
					key: 'sw',
					title:
						basisMode === 'total'
							? 'Swt (v/v)'
							: basisMode === 'effective'
								? 'Swe (v/v)'
								: 'Sw (v/v)',
					leftLabel: '1',
					rightLabel: '0',
					reversed: true,
					domain: SW_COMP_DOMAINS.sw,
					items: [
						...models.map((m) => ({
							traceName: m.label,
							label: m.short,
							title: `${m.label}${workbench.saturationParams.method === m.method ? ' (Active)' : ''}`,
							color: m.color,
							kind: 'solid' as const,
							emphasized: workbench.saturationParams.method === m.method
						})),
						...(swbFinite.length > 0
							? [{ traceName: 'Swb', label: 'Swb', title: 'Clay-bound water saturation floor (1 − PHIE/PHIT)', color: '#94A3B8', kind: 'dotted' as const }]
							: []),
						...(cswX.length > 0
							? [{ traceName: 'CSW (Core)', label: 'CSW', title: 'Core water saturation (CSW)', color: '#0F172A', kind: 'marker' as const }]
							: [])
					]
				}
			];

			// Apply any user-toggled curve visibility from the per-track headers
			for (const t of traces) {
				if (t?.name && swCompHiddenTraces[t.name]) {
					t.visible = 'legendonly';
				}
			}

			// Native Plotly legend disabled — per-track HTML headers sit directly above each track
			baseLayout.showlegend = false;
			baseLayout.margin = { l: SW_COMP_MARGIN_L, r: SW_COMP_MARGIN_R, t: 6, b: 24 };
			baseLayout.yaxis.autorange = 'reversed';
			baseLayout.yaxis.automargin = false;
			baseLayout.yaxis.title = { text: `Depth (${dUnit})`, standoff: 6 };
			baseLayout.yaxis.fixedrange = false;
			baseLayout.uirevision = `sw-comp-${workbench.projectId}-${workbench.wellId}-${dUnit}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
			return { traces, layout: baseLayout, swCompHeaderTracks: headerTracks };
		}

		if (effectiveMode === 'toc-tracks') {
			const tp = workbench.tocParams;
			const pType = tp.porosityType; // 'sonic' | 'density' | 'neutron'

			// --- TRACK 1: Vshale / Lithology ---
			// X-Axis: 'x' (xaxis)
			const vclay = wellData.curves['VCLAY'] ?? [];
			const vsilt = wellData.curves['VSILT'] ?? [];
			const savedVshale = wellData.curves['VSHALE'] ?? [];
			const vshGr = wellData.curves['VSH_GR'] ?? [];
			const isSscModel = workbench.lithoParams.model === 'ssc';
			const getVshale = (index: number) => {
				const saved = savedVshale[index];
				if (Number.isFinite(saved) && saved >= 0 && saved <= 1) return saved;
				const clay = vclay[index];
				const silt = vsilt[index];
				if (isSscModel && Number.isFinite(clay) && Number.isFinite(silt))
					return clay + silt;
				if (!isSscModel && Number.isFinite(clay)) return clay;
				const vg = vshGr[index];
				if (Number.isFinite(vg) && vg >= 0 && vg <= 1) return vg;
				return Number.isFinite(saved) ? saved : null;
			};

			const vshX: (number | null)[] = [];
			const vshY: (number | null)[] = [];

			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const vsh = getVshale(idx);
				vshX.push(
					vsh !== null && Number.isFinite(vsh) ? Math.max(0, Math.min(1, vsh)) : null
				);
				vshY.push(d);
			}

			if (vshX.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'VSHALE',
					x: vshX,
					y: vshY.map(toDispDepthOrNull),
					xaxis: 'x',
					line: { color: '#16A34A', width: 1.6 },
					fill: 'tozerox',
					fillcolor: 'rgba(22, 163, 74, 0.16)',
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Vshale: %{x:.3f} v/v<extra></extra>`
				});
			}

			// --- TRACK 2: Deep Resistivity & Passey Porosity Overlay ---
			// X-Axis: 'x2' (xaxis2, log)
			const rtRaw =
				wellData.curves['RT'] ??
				wellData.curves['RD'] ??
				wellData.curves['RDEP'] ??
				wellData.curves['RDEEP'] ??
				wellData.curves['LLD'] ??
				wellData.curves['AHT90'] ??
				wellData.curves['ILD'] ??
				[];
			const dlogrRaw = wellData.curves['DELTA_LOG_R'] ?? [];

			const rtX: (number | null)[] = [];
			const rtY: (number | null)[] = [];
			const rPoroX: (number | null)[] = [];
			const rPoroY: (number | null)[] = [];

			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const r = rtRaw[idx];
				const validR = Number.isFinite(r) && r > 0 ? r : null;
				rtX.push(validR);
				rtY.push(d);

				const dlr = dlogrRaw[idx];
				if (validR !== null && dlr !== null && Number.isFinite(dlr)) {
					const rp = validR / Math.pow(10, dlr);
					rPoroX.push(Number.isFinite(rp) && rp > 0 ? rp : null);
				} else {
					rPoroX.push(null);
				}
				rPoroY.push(d);
			}

			if (rtX.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Rt',
					x: rtX,
					y: rtY.map(toDispDepthOrNull),
					xaxis: 'x2',
					line: { color: '#DC2626', width: 1.6 },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Rt: %{x:.2f} \u03a9\u00b7m<extra></extra>`
				});
			}

			if (rPoroX.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'R_poro (Overlay)',
					x: rPoroX,
					y: rPoroY.map(toDispDepthOrNull),
					xaxis: 'x2',
					line: { color: '#0284C7', width: 1.5, dash: 'dash' },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>R_poro: %{x:.2f} \u03a9\u00b7m<extra></extra>`
				});
			}

			// --- TRACK 3: Porosity Curve (Sonic DTC, RHOB, or NPHI) ---
			// X-Axis: 'x3' (xaxis3)
			let poroRaw: number[] = [];
			let poroName = 'DTC';
			let poroUnit = '\u00b5s/ft';
			let poroColor = '#0EA5E9';
			let poroRange: [number, number] = [140, 40]; // Sonic: standard reversed scale
			let poroDtick = 20;

			if (pType === 'density') {
				const basePoroR =
					wellData.curves['RHOB_HC'] ??
					wellData.curves['RHOB'] ??
					wellData.curves['DEN'] ??
					[];
				const pDenC = wellData.curves['RHOB_DEN_CORR'];
				const pDenF = wellData.curves['DEN_CORR_FLAG'];
				poroRaw =
					pDenC && pDenF
						? basePoroR.map((v, i) =>
								Number.isFinite(pDenF[i]) && pDenF[i] >= 0.5 && Number.isFinite(pDenC[i])
									? pDenC[i]
									: v
							)
						: basePoroR;
				poroName = 'RHOB';
				poroUnit = 'g/cm\u00b3';
				poroColor = '#EF4444';
				poroRange = [1.95, 2.95];
				poroDtick = 0.2;
			} else if (pType === 'neutron') {
				const basePoroN =
					wellData.curves['NPHI_HC'] ??
					wellData.curves['NPHI'] ??
					wellData.curves['NEU'] ??
					[];
				const pNeuC = wellData.curves['NPHI_NEU_CORR'];
				const pNeuF = wellData.curves['NEU_CORR_FLAG'];
				poroRaw =
					pNeuC && pNeuF
						? basePoroN.map((v, i) =>
								Number.isFinite(pNeuF[i]) && pNeuF[i] >= 0.5 && Number.isFinite(pNeuC[i])
									? pNeuC[i]
									: v
							)
						: basePoroN;
				poroName = 'NPHI';
				poroUnit = 'v/v';
				poroColor = '#3B82F6';
				poroRange = [0.45, -0.15]; // Neutron: standard reversed scale
				poroDtick = 0.15;
			} else {
				poroRaw =
					wellData.curves['DTC'] ??
					wellData.curves['DT'] ??
					wellData.curves['DTCO'] ??
					wellData.curves['AC'] ??
					wellData.curves['DT4P'] ??
					[];
				poroName = 'DTC';
				poroUnit = '\u00b5s/ft';
				poroColor = '#0EA5E9';
				poroRange = [140, 40];
				poroDtick = 20;
			}

			const pX: (number | null)[] = [];
			const pY: (number | null)[] = [];
			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const v = poroRaw[idx];
				pX.push(Number.isFinite(v) ? v : null);
				pY.push(d);
			}

			if (pX.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: poroName,
					x: pX,
					y: pY.map(toDispDepthOrNull),
					xaxis: 'x3',
					line: { color: poroColor, width: 1.6 },
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>${poroName}: %{x:.2f} ${poroUnit}<extra></extra>`
				});
			}

			const shapes: any[] = [];
			const pBaseline = tp.poroBaseline;
			if (Number.isFinite(pBaseline) && pBaseline > 0) {
				shapes.push({
					type: 'line',
					xref: 'x3',
					yref: 'paper',
					x0: pBaseline,
					x1: pBaseline,
					y0: 0,
					y1: 1,
					line: { color: poroColor, width: 1.2, dash: 'dot' }
				});
			}

			const rBaseline = tp.rBaseline;
			if (Number.isFinite(rBaseline) && rBaseline > 0) {
				shapes.push({
					type: 'line',
					xref: 'x2',
					yref: 'paper',
					x0: rBaseline,
					x1: rBaseline,
					y0: 0,
					y1: 1,
					line: { color: '#DC2626', width: 1.2, dash: 'dot' }
				});
			}

			// --- TRACK 4: Total Organic Carbon (TOC wt%) ---
			// X-Axis: 'x4' (xaxis4)
			const tocRaw = wellData.curves['TOC'] ?? wellData.curves['TOC_PASSEY'] ?? [];
			const tocX: (number | null)[] = [];
			const tocY: (number | null)[] = [];

			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const t = tocRaw[idx];
				tocX.push(Number.isFinite(t) ? t : null);
				tocY.push(d);
			}

			if (tocX.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'TOC',
					x: tocX,
					y: tocY.map(toDispDepthOrNull),
					xaxis: 'x4',
					line: { color: '#059669', width: 2.2 },
					fill: 'tozerox',
					fillcolor: 'rgba(5, 150, 105, 0.12)',
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>TOC: %{x:.2f} wt%<extra></extra>`
				});
			}

			// Add TOC cutoff reference lines
			shapes.push({
				type: 'line',
				xref: 'x4',
				yref: 'paper',
				x0: 1.0,
				x1: 1.0,
				y0: 0,
				y1: 1,
				line: { color: '#64748B', width: 1.0, dash: 'dot' }
			});
			shapes.push({
				type: 'line',
				xref: 'x4',
				yref: 'paper',
				x0: 2.0,
				x1: 2.0,
				y0: 0,
				y1: 1,
				line: { color: '#D97706', width: 1.2, dash: 'dash' }
			});

			// Core TOC samples (if present)
			const coreTocX: number[] = [];
			const coreTocY: number[] = [];
			const coreTocLabels: string[] = [];
			if (wellData.coreSamples && wellData.coreSamples.length > 0) {
				wellData.coreSamples.forEach((s) => {
					const sd = Number(s.depth ?? s.DEPTH);
					const tocVal = Number(s.toc ?? s.TOC ?? s.core_toc ?? s.CORE_TOC);
					if (Number.isFinite(sd) && Number.isFinite(tocVal) && tocVal >= 0) {
						if (
							workbench.depthFilter &&
							(sd < workbench.depthFilter.min || sd > workbench.depthFilter.max)
						) {
							return;
						}
						coreTocX.push(tocVal);
						coreTocY.push(sd);
						coreTocLabels.push(String(s.sample_name ?? s.SAMPLE ?? 'Core Plug'));
					}
				});
			}
			if (coreTocX.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'Core TOC',
					x: coreTocX,
					y: coreTocY.map(toDispDepth),
					xaxis: 'x4',
					marker: {
						symbol: 'circle',
						color: '#0F172A',
						size: 6,
						line: { color: '#FFFFFF', width: 1 }
					},
					text: coreTocLabels,
					hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Core TOC: %{x:.2f} wt%<br>%{text}<extra></extra>`
				});
			}

			baseLayout.dragmode = 'pan';
			baseLayout.shapes = shapes;

			const trackAxisBase = {
				showgrid: true,
				gridcolor: '#E2E8F0',
				zeroline: false,
				automargin: true,
				tickfont: { family: 'JetBrains Mono', size: 10, color: '#64748B' },
				titlefont: { family: 'Inter', size: 11, color: '#0F172A' },
				anchor: 'y',
				fixedrange: true
			};

			// Track 1: VSHALE (linear [0, 1])
			baseLayout.xaxis = {
				...trackAxisBase,
				domain: [0.0, 0.22],
				title: { text: 'Vshale (v/v)' },
				type: 'linear',
				range: [0, 1],
				dtick: 0.25
			};

			// Track 2: Rt & R_poro (log [0.2, 2000])
			baseLayout.xaxis2 = {
				...trackAxisBase,
				domain: [0.26, 0.48],
				title: { text: 'Rt & R_poro (\u03a9\u00b7m)' },
				type: 'log',
				range: [Math.log10(0.2), Math.log10(2000)],
				dtick: 1
			};

			// Track 3: Porosity (DTC, RHOB, or NPHI)
			baseLayout.xaxis3 = {
				...trackAxisBase,
				domain: [0.52, 0.74],
				title: { text: `${poroName} (${poroUnit})` },
				type: 'linear',
				range: poroRange,
				dtick: poroDtick
			};

			// Track 4: TOC wt% (linear [0, 10])
			baseLayout.xaxis4 = {
				...trackAxisBase,
				domain: [0.78, 1.0],
				title: { text: 'TOC (wt%)' },
				type: 'linear',
				range: [0, 10],
				dtick: 2
			};

			baseLayout.yaxis.autorange = 'reversed';
			baseLayout.yaxis.title = { text: `Depth (${dUnit})` };
			baseLayout.yaxis.fixedrange = false;
			baseLayout.uirevision = `toc-tracks-${workbench.projectId}-${workbench.wellId}-${dUnit}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;

			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'water-leg-m') {
			const sp = workbench.saturationParams;
			const vshKey = 'VSHALE';
			const vshRaw = wellData.curves[vshKey] ?? wellData.curves['VCLAY'] ?? [];
			const rtRaw =
				wellData.curves['RT'] ??
				wellData.curves['RD'] ??
				wellData.curves['RDEP'] ??
				wellData.curves['LLD'] ??
				[];
			const phitRaw = wellData.curves['PHIT'] ?? wellData.curves['PHIE'] ?? [];
			const rwCurve = wellData.curves['RW'] ?? [];

			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
			const calib = calculateWaterLegCalibration(
				deptAll,
				phitRaw,
				rtRaw,
				vshRaw,
				rwCurve,
				indices,
				depthDisplay.unit,
				sp,
				(d: number) => wellData.resolveZoneAtDepth(d),
				sampleFlags,
				{
					phie: wellData.curves['PHIE'],
					phitSh: wellData.curves['PHIT_SH'],
					swb: wellData.curves['SWB'],
					rwb: wellData.curves['RWB']
				},
				{
					tops: wellData.tops,
					fluidSystems: projectData.fluidSystems,
					useFluidSystems: sp.useFluidSystems ?? true,
					tempCurve:
						(workbench.envCorrParams.useEnvCorrected ? wellData.curves['ENV_TEMP_C'] : undefined) ??
						wellData.curves['TEMP_C'] ??
						wellData.curves['TEMP']
				}
			);
			const { xs, ys, vshs, depths, customIdx, coal, badhole, meanM, slope, intercept, r2 } =
				calib;

			if (calib.validCount > 0) {
				sp.waterLegCalibratedM = calib.meanM;
				sp.waterLegFitSlope = calib.slope;
				sp.waterLegFitIntercept = calib.intercept;
			}

			// 1. Water-leg scatter points
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Water-leg samples',
				x: xs,
				y: ys,
				customdata: customIdx,
				text: depths.map(
					(d, i) =>
						`Depth: ${toDispDepth(d).toFixed(2)} ${dUnit}<br>Φ: ${xs[i].toFixed(3)}<br>m: ${ys[i].toFixed(2)}<br>Vsh: ${vshs[i].toFixed(2)}`
				),
				marker: {
					size: 6.5,
					color: vshs,
					colorscale: 'Viridis',
					cmin: 0,
					cmax: 1,
					colorbar: {
						title: { text: 'Vsh (v/v)', font: { size: 10, color: '#64748B' } },
						thickness: 10,
						len: 0.65,
						y: 0.5
					},
					line: { color: '#0F172A', width: 0.5 },
					opacity: 0.85
				},
				hovertemplate: '%{text}<extra></extra>'
			});

			if (coal.xs.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coal.xs,
						y: coal.ys,
						customdata: coal.customIdx,
						text: coal.depths.map(
							(d, i) =>
								`COAL (excluded from fit)<br>Depth: ${toDispDepth(d).toFixed(2)} ${dUnit}<br>Φ: ${coal.xs[i].toFixed(3)}<br>m: ${coal.ys[i].toFixed(2)}<br>Vsh: ${coal.vshs[i].toFixed(2)}`
						),
						hovertemplate: '%{text}<extra></extra>'
					})
				);
			}

			if (badhole.xs.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: badhole.xs,
						y: badhole.ys,
						customdata: badhole.customIdx,
						text: badhole.depths.map(
							(d, i) =>
								`BADHOLE (excluded from fit)<br>Depth: ${toDispDepth(d).toFixed(2)} ${dUnit}<br>Φ: ${badhole.xs[i].toFixed(3)}<br>m: ${badhole.ys[i].toFixed(2)}<br>Vsh: ${badhole.vshs[i].toFixed(2)}`
						),
						hovertemplate: '%{text}<extra></extra>'
					})
				);
			}

			// 2. Linear Regression Fit
			if (xs.length >= 3) {
				const phiLine = [0.03, 0.4];
				const mLine = phiLine.map((p) =>
					Math.max(1.0, Math.min(3.5, slope * p + intercept))
				);
				const isFitActive = sp.continuousMModel === 'calibrated';
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Fit: m = ${slope >= 0 ? '+' : ''}${slope.toFixed(2)}·Φ + ${intercept.toFixed(2)} (R²=${r2.toFixed(2)})${isFitActive ? ' [Active]' : ''}`,
					x: phiLine,
					y: mLine,
					line: {
						color: '#0284C7',
						width: isFitActive ? 2.5 : 1.5,
						dash: isFitActive ? 'solid' : 'dash'
					},
					hoverinfo: 'skip'
				});
			}

			// 3. Mean m line
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `Mean m = ${meanM.toFixed(2)}`,
				x: [0.02, 0.42],
				y: [meanM, meanM],
				line: { color: '#2563EB', width: 1.5, dash: 'dash' },
				hoverinfo: 'skip'
			});

			// 4. Lithology-grouped Empirical Reference Curves
			const phiGrid = Array.from({ length: 40 }, (_, i) => 0.02 + i * 0.01);
			const activeModel = sp.continuousMModel;
			let refModelIds: EmpiricalContinuousMModel[];
			if (isEmpiricalMModel(activeModel)) {
				refModelIds =
					EMPIRICAL_M_MODELS[activeModel].group === 'sandstone'
						? SANDSTONE_M_MODEL_IDS
						: CARBONATE_M_MODEL_IDS;
			} else {
				// Calibrated mode: show representative sandstone and carbonate envelopes for comparison
				refModelIds = ['sethi', 'byrnes_cluff', 'borai', 'shell_lucia'];
			}

			for (const modelId of refModelIds) {
				const meta = EMPIRICAL_M_MODELS[modelId];
				const isActive = activeModel === modelId;
				const mVals = phiGrid.map((p) => evaluateEmpiricalM(modelId, p, sp.waterSalinity));
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${meta.shortLabel} Ref${isActive ? ' [Active]' : ''}`,
					x: phiGrid,
					y: mVals,
					line: {
						color: meta.color,
						width: isActive ? 2.5 : 1.5,
						dash: isActive ? 'solid' : 'dot'
					},
					hoverinfo: 'skip'
				});
			}

			// 6. Archie default m = 2.0 Reference
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Archie m=2.0 Baseline',
				x: [0.02, 0.42],
				y: [2.0, 2.0],
				line: { color: '#94A3B8', width: 1.2, dash: 'dashdot' },
				hoverinfo: 'skip'
			});

			baseLayout.xaxis = {
				...baseLayout.xaxis,
				title: {
					text:
						sp.waterLegMethod === 'indonesian'
							? 'Effective Porosity Φe (v/v)'
							: 'Total Porosity Φt (v/v)'
				},
				range: [0, 0.42],
				fixedrange: false
			};
			baseLayout.yaxis = {
				...baseLayout.yaxis,
				title: {
					text:
						sp.waterLegMethod === 'dual_water'
							? 'Intrinsic Cementation Exponent (m0)'
							: 'Cementation Exponent (m)'
				},
				range: [1.2, 3.2],
				fixedrange: false
			};
			baseLayout.legend = {
				orientation: 'h',
				x: 0,
				y: 1.05,
				xanchor: 'left',
				yanchor: 'bottom',
				font: { family: 'Inter', size: 9.5, color: '#334155' }
			};

			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'bqv') {
			const { allFit, coalPoints, badholePoints, fit, selection, rtKey, phiKey, vclKey, m } =
				bqvPlotData;
			const isSubset = selection.source !== 'all';
			const hasFlagged = coalPoints.length > 0 || badholePoints.length > 0;
			const xs = allFit.points.map((point) => point.x);
			const ys = allFit.points.map((point) => point.y);
			const depths = allFit.points.map((point) => point.depth);
			const customIdx = allFit.points.map((point) => point.index);

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: isSubset ? 'Other visible samples' : 'Log samples',
				showlegend: hasFlagged,
				x: xs,
				y: ys,
				customdata: customIdx,
				text: depths.map(toDispDepth),
				marker: {
					size: isSubset ? 5 : 6,
					color: isSubset ? '#94A3B8' : '#2563EB',
					opacity: isSubset ? 0.35 : 0.7,
					line: { color: '#FFFFFF', width: isSubset ? 0.4 : 0.6 }
				},
				hovertemplate:
					`Depth: %{text:.2f} ${dUnit}<br>${vclKey}/${phiKey}: %{x:.4f}<br>` +
					`1/(${rtKey}·${phiKey}<sup>${m}</sup>): %{y:.4f} 1/ohm·m<extra></extra>`
			});

			if (isSubset && fit.points.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: selection.label,
					showlegend: hasFlagged,
					x: fit.points.map((point) => point.x),
					y: fit.points.map((point) => point.y),
					customdata: fit.points.map((point) => point.index),
					text: fit.points.map((point) => toDispDepth(point.depth)),
					marker: {
						size: 7,
						color: selection.source === 'pinned' ? '#059669' : '#2563EB',
						opacity: 0.88,
						line: { color: '#FFFFFF', width: 0.7 }
					},
					hovertemplate:
						`${selection.label}<br>Depth: %{text:.2f} ${dUnit}<br>${vclKey}/${phiKey}: %{x:.4f}<br>` +
						`1/(${rtKey}·${phiKey}<sup>${m}</sup>): %{y:.4f} 1/ohm·m<extra></extra>`
				});
			}

			if (coalPoints.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coalPoints.map((p) => p.x),
						y: coalPoints.map((p) => p.y),
						customdata: coalPoints.map((p) => p.index),
						text: coalPoints.map((p) => toDispDepth(p.depth)),
						hovertemplate:
							`COAL (excluded from fit)<br>Depth: %{text:.2f} ${dUnit}<br>${vclKey}/${phiKey}: %{x:.4f}<br>` +
							`1/(${rtKey}·${phiKey}<sup>${m}</sup>): %{y:.4f} 1/ohm·m<extra></extra>`
					})
				);
			}

			if (badholePoints.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: badholePoints.map((p) => p.x),
						y: badholePoints.map((p) => p.y),
						customdata: badholePoints.map((p) => p.index),
						text: badholePoints.map((p) => toDispDepth(p.depth)),
						hovertemplate:
							`BADHOLE (excluded from fit)<br>Depth: %{text:.2f} ${dUnit}<br>${vclKey}/${phiKey}: %{x:.4f}<br>` +
							`1/(${rtKey}·${phiKey}<sup>${m}</sup>): %{y:.4f} 1/ohm·m<extra></extra>`
					})
				);
			}

			if (fit.slope !== null && fit.intercept !== null) {
				const { slope, intercept, r2 } = fit;
				const a = workbench.saturationParams.a;
				const effectiveBqv = slope * a;
				const fitXs = fit.points.map((point) => point.x);
				const minX = Math.min(...fitXs);
				const maxX = Math.max(...fitXs);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'BQv fit',
					showlegend: false,
					x: [minX, maxX],
					y: [slope * minX + intercept, slope * maxX + intercept],
					line: { color: '#DC2626', width: 2, dash: 'dash' },
					hovertemplate:
						`Fit slope (BQv/a): ${fmtNum(slope, 4)}<br>` +
						`Effective BQv (a×slope): ${fmtNum(effectiveBqv, 4)}<br>` +
						`Intercept (1/aRw): ${fmtNum(intercept, 4)} 1/ohm·m<br>` +
						`R²: ${r2 === null ? '—' : fmtNum(r2, 4)}<extra></extra>`
				});
			}

			baseLayout.showlegend = hasFlagged;
			baseLayout.margin.t = hasFlagged ? 32 : 10;
			baseLayout.xaxis.title = { text: `${vclKey} / ${phiKey} (v/v)` };
			baseLayout.xaxis.range = [0, 5];
			baseLayout.yaxis.title = {
				text: `1 / (${rtKey} · ${phiKey}<sup>${m}</sup>) (1 / ohm·m)`
			};
			baseLayout.yaxis.range = [0, 50];
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'mn-plot') {
			// Burke's M-N mineral-identification crossplot. M and N are fully
			// auto-calculated from RHOB, NPHI and sonic (DTC) — no manual picking
			// is needed to place the points. Mirrors the backend formula in
			// quick_pp.machine_learning.feature_engineering.mn_lithology_parameters:
			//   M = ((DT_fluid - DT) / (RHOB - rho_fluid)) * 0.01
			//   N = (NPHI_fluid - NPHI) / (RHOB - rho_fluid)
			// Sonic is optional: where DTC is missing we fall back to a
			// Gardner density-derived synthetic slowness so the N axis still
			// discriminates minerals even in density/neutron-only wells.
			const rhobArr = wellData.curves['RHOB'] ?? [];
			const nphiArr = wellData.curves['NPHI'] ?? [];
			const DTC_ALIASES = ['DTC', 'DT', 'DTCO', 'AC', 'DT4P'];
			let dtcArr: number[] = [];
			for (const alias of DTC_ALIASES) {
				const c = wellData.curves[alias];
				if (c && c.some((v) => Number.isFinite(v) && v > 20)) {
					dtcArr = c;
					break;
				}
			}
			const colorCurve = wellData.curves['VCLAY'] !== undefined ? 'VCLAY' : 'GR';
			const vclArr = wellData.curves['VCLAY'] ?? wellData.curves['GR'] ?? [];

			// Fluid endpoints (Schlumberger Lith-7). Freshwater mud (WBM):
			// DT_fluid=189 µs/ft, rho_fluid=1.0. Saltwater mud: DT_fluid=185 µs/ft,
			// and rho_fluid tracks the well's actual filtrate density rather than a
			// fixed chart value: the explicit rhoWater from the lithology params if
			// the user set it, otherwise a salinity-derived brine density
			// (ρ_brine ≈ 1.0 + 0.695·(ppm/1e6), the standard surface approximation).
			// NPHI_fluid stays at 1.0 for both systems.
			const isSalt = mnMudType === 'salt';
			const lp = workbench.lithoParams;
			const brineFromSalinity = 1.0 + 0.695 * ((lp.fluidSalinityPpm ?? 0) / 1e6);
			const saltRhoFluid =
				Number.isFinite(lp.rhoWater) && lp.rhoWater > 1.0 ? lp.rhoWater : brineFromSalinity;
			const dtFluid = isSalt ? 185.0 : 189.0;
			const rhoFluid = isSalt ? saltRhoFluid : 1.0;
			const nphiFluid = 1.0;

			const gardnerDtc = (rhob: number): number => {
				const rhobSafe = Math.min(Math.max(rhob, 1.5), 3.1);
				const vp = Math.pow(rhobSafe / 0.23, 4);
				const dtc = 1e6 / Math.min(Math.max(vp, 3500), 25000);
				return Math.min(Math.max(dtc, 40), 220);
			};

			const sampleFlags = resolveSampleFlags(wellData.curves, lp);

			const xs: number[] = [];
			const ys: number[] = [];
			const cols: number[] = [];
			const customIdx: number[] = [];
			const coalXs: number[] = [];
			const coalYs: number[] = [];
			const coalIdx: number[] = [];
			const tightXs: number[] = [];
			const tightYs: number[] = [];
			const tightIdx: number[] = [];
			const badholeXs: number[] = [];
			const badholeYs: number[] = [];
			const badholeIdx: number[] = [];
			let sonicMeasured = 0;
			let total = 0;

			for (const idx of indices) {
				const rhob = rhobArr[idx];
				const nphi = nphiArr[idx];
				if (!Number.isFinite(rhob) || !Number.isFinite(nphi)) continue;
				total++;
				const rawDtc = dtcArr[idx];
				const hasSonic = Number.isFinite(rawDtc) && rawDtc > 20;
				const dtc = hasSonic ? rawDtc : gardnerDtc(rhob);
				if (hasSonic) sonicMeasured++;

				let denom = rhob - rhoFluid;
				if (Math.abs(denom) < 0.1) denom = denom >= 0 ? 0.1 : -0.1;

				let m = ((dtFluid - dtc) / denom) * 0.01;
				let n = (nphiFluid - nphi) / denom;
				m = Math.min(Math.max(m, -0.5), 2.0);
				n = Math.min(Math.max(n, -0.5), 2.0);

				const flag = classifySampleFlag(sampleFlags, idx);
				if (flag === 'coal') {
					coalXs.push(n);
					coalYs.push(m);
					coalIdx.push(idx);
				} else if (flag === 'tight') {
					tightXs.push(n);
					tightYs.push(m);
					tightIdx.push(idx);
				} else if (flag === 'badhole') {
					badholeXs.push(n);
					badholeYs.push(m);
					badholeIdx.push(idx);
				} else {
					xs.push(n);
					ys.push(m);
					cols.push(Number.isFinite(vclArr[idx]) ? vclArr[idx] : 0.2);
					customIdx.push(idx);
				}
			}

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Log Data (M-N)',
				x: xs,
				y: ys,
				customdata: customIdx,
				marker: {
					size: 5.5,
					color: cols,
					colorscale: 'YlGnBu',
					showscale: true,
					opacity: 0.85,
					colorbar: {
						title: { text: colorCurve, font: { size: 9 } },
						thickness: 10,
						len: 0.75,
						tickfont: { family: 'JetBrains Mono', size: 8 }
					}
				},
				hovertemplate: 'N: %{x:.3f}<br>M: %{y:.3f}<extra></extra>'
			});

			if (coalXs.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coalXs,
						y: coalYs,
						customdata: coalIdx,
						hovertemplate: 'COAL<br>N: %{x:.3f}<br>M: %{y:.3f}<extra></extra>'
					})
				);
			}

			if (tightXs.length > 0) {
				traces.push(
					buildTightFlagTrace({
						x: tightXs,
						y: tightYs,
						customdata: tightIdx,
						hovertemplate: 'TIGHT / CEMENT<br>N: %{x:.3f}<br>M: %{y:.3f}<extra></extra>'
					})
				);
			}

			if (badholeXs.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: badholeXs,
						y: badholeYs,
						customdata: badholeIdx,
						hovertemplate: 'BADHOLE<br>N: %{x:.3f}<br>M: %{y:.3f}<extra></extra>'
					})
				);
			}

			// Mineral identification endpoints, derived from canonical matrix
			// properties (rho_ma, NPHI_ma, DT_ma) so they track the selected mud
			// system via the same M/N definition used for the log data:
			//   M = ((DT_fluid - DT_ma) / (rho_ma - rho_fluid)) * 0.01
			//   N = (NPHI_fluid - NPHI_ma) / (rho_ma - rho_fluid)
			const MINERAL_MATRIX: Array<{
				name: string;
				rhoMa: number;
				nphiMa: number;
				dtMa: number;
			}> = [
				{ name: 'Quartz sandstone', rhoMa: 2.65, nphiMa: -0.035, dtMa: 55.5 },
				{ name: 'Calcite (limestone)', rhoMa: 2.71, nphiMa: 0.0, dtMa: 47.6 },
				{ name: 'Dolomite', rhoMa: 2.87, nphiMa: 0.02, dtMa: 43.5 },
				{ name: 'Anhydrite', rhoMa: 2.98, nphiMa: -0.005, dtMa: 50.0 },
				{ name: 'Gypsum', rhoMa: 2.35, nphiMa: 0.49, dtMa: 52.0 }
			];
			const MINERAL_POINTS = MINERAL_MATRIX.map((mineral) => {
				const d = mineral.rhoMa - rhoFluid;
				return {
					name: mineral.name,
					n: (nphiFluid - mineral.nphiMa) / d,
					m: ((dtFluid - mineral.dtMa) / d) * 0.01
				};
			});
			traces.push({
				type: 'scatter',
				mode: 'markers+text',
				name: 'Mineral endpoints',
				x: MINERAL_POINTS.map((p) => p.n),
				y: MINERAL_POINTS.map((p) => p.m),
				text: MINERAL_POINTS.map((p) => p.name),
				textposition: 'top center',
				textfont: { family: 'Inter', size: 9, color: '#0F172A' },
				marker: { size: 9, color: '#0F172A', symbol: 'diamond' },
				hovertemplate:
					'%{text}<br>N: %{x:.3f}<br>M: %{y:.3f}<extra>Fixed reference endpoint</extra>'
			});

			baseLayout.dragmode = 'lasso';
			baseLayout.xaxis.title = { text: 'N  (neutron-density)' };
			baseLayout.xaxis.range = [0.3, 0.8];
			baseLayout.yaxis.title = { text: 'M  (sonic-density)' };
			baseLayout.yaxis.range = [0.5, 1.1];
			baseLayout.annotations = [
				{
					xref: 'paper',
					yref: 'paper',
					x: 0,
					y: 1.08,
					xanchor: 'left',
					yanchor: 'bottom',
					showarrow: false,
					font: { family: 'Inter', size: 9.5, color: '#64748B' },
					text:
						total === 0
							? ''
							: `${isSalt ? `Saltwater mud (ρf=${rhoFluid.toFixed(2)}, DTf=185)` : 'Freshwater mud (ρf=1.0, DTf=189)'} · ` +
								(sonicMeasured === total
									? 'Sonic: measured DTC'
									: sonicMeasured === 0
										? 'Sonic: Gardner density estimate (no DTC)'
										: `Sonic: ${sonicMeasured}/${total} measured DTC, remainder Gardner-estimated`)
				}
			];
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'pickett') {
			const rtArr = wellData.curves['RT'] ?? [];
			const colorCurve = wellData.curves['VCLAY'] !== undefined ? 'VCLAY' : 'GR';
			const vclArr = wellData.curves['VCLAY'] ?? wellData.curves['GR'] ?? [];
			const sp = workbench.saturationParams;
			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);

			if (pickettView === 'hingle') {
				const activeYAxis: HingleYAxis =
					hingleYAxis === 'RHOB' && wellData.curves['RHOB']?.length
						? 'RHOB'
						: hingleYAxis === 'DTC' && wellData.curves['DTC']?.length
							? 'DTC'
							: 'PHIT';
				const yArr = wellData.curves[activeYAxis] ?? [];
				const spec = defaultHingleEndpoints(activeYAxis, workbench.lithoParams);
				const matrixVal =
					activeYAxis === 'RHOB' &&
					hingleRhoMaOverride !== null &&
					Number.isFinite(hingleRhoMaOverride)
						? hingleRhoMaOverride
						: activeYAxis === 'DTC' &&
							  hingleDtMaOverride !== null &&
							  Number.isFinite(hingleDtMaOverride)
							? hingleDtMaOverride
							: spec.matrixVal;
				const fluidVal = spec.fluidVal;
				const mEff = Number.isFinite(sp.m) && sp.m > 0 ? sp.m : 2.0;

				const xs: number[] = [];
				const ys: number[] = [];
				const cols: number[] = [];
				const customIdx: number[] = [];
				const hoverRt: string[] = [];
				const coalXs: number[] = [];
				const coalYs: number[] = [];
				const coalIdx: number[] = [];
				const coalHover: string[] = [];
				const badholeXs: number[] = [];
				const badholeYs: number[] = [];
				const badholeIdx: number[] = [];
				const badholeHover: string[] = [];

				for (const idx of indices) {
					const rt = rtArr[idx];
					const yv = yArr[idx];
					if (
						Number.isFinite(rt) &&
						rt > 0 &&
						Number.isFinite(yv) &&
						(activeYAxis !== 'PHIT' || yv >= 0)
					) {
						const hx = hingleX(rt, mEff);
						if (!Number.isFinite(hx)) continue;
						const rtInfo = `Rt: ${rt.toFixed(2)} ohm.m (Rt^-1/m: ${hx.toFixed(3)})`;
						const flag = classifySampleFlag(sampleFlags, idx);
						if (flag === 'coal') {
							coalXs.push(hx);
							coalYs.push(yv);
							coalIdx.push(idx);
							coalHover.push(rtInfo);
						} else if (flag === 'badhole') {
							badholeXs.push(hx);
							badholeYs.push(yv);
							badholeIdx.push(idx);
							badholeHover.push(rtInfo);
						} else {
							xs.push(hx);
							ys.push(yv);
							cols.push(Number.isFinite(vclArr[idx]) ? vclArr[idx] : 0.2);
							customIdx.push(idx);
							hoverRt.push(rtInfo);
						}
					}
				}

				const yFmt = activeYAxis === 'PHIT' ? ':.3f' : activeYAxis === 'RHOB' ? ':.3f' : ':.1f';
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Hingle (${activeYAxis} vs Rt^-1/m)`,
					x: xs,
					y: ys,
					text: hoverRt,
					customdata: customIdx,
					marker: {
						size: 5.5,
						color: cols,
						colorscale: 'YlGnBu',
						showscale: true,
						opacity: 0.85,
						colorbar: {
							title: { text: colorCurve, font: { size: 9 } },
							thickness: 10,
							len: 0.75,
							tickfont: { family: 'JetBrains Mono', size: 8 }
						}
					},
					hovertemplate: `%{text}<br>${activeYAxis}: %{y${yFmt}} ${spec.unit}<extra></extra>`
				});

				if (coalXs.length > 0) {
					traces.push(
						buildCoalFlagTrace({
							x: coalXs,
							y: coalYs,
							customdata: coalIdx,
							text: coalHover,
							hovertemplate: `COAL<br>%{text}<br>${activeYAxis}: %{y${yFmt}} ${spec.unit}<extra></extra>`
						})
					);
				}

				if (badholeXs.length > 0) {
					traces.push(
						buildBadholeFlagTrace({
							x: badholeXs,
							y: badholeYs,
							customdata: badholeIdx,
							text: badholeHover,
							hovertemplate: `BADHOLE<br>%{text}<br>${activeYAxis}: %{y${yFmt}} ${spec.unit}<extra></extra>`
						})
					);
				}

				// Archie Iso-Saturation rays fanning linearly from (0, matrixVal)
				for (const [sw, label, col] of [
					[1.0, 'Sw=100% (Ro)', '#2563EB'],
					[0.5, 'Sw=50%', '#D97706'],
					[0.2, 'Sw=20%', '#16A34A']
				] as const) {
					const ray = hingleIsoSwRay({
						a: sp.a,
						m: mEff,
						n: sp.n,
						rw: sp.rwPickett,
						sw,
						matrixVal,
						fluidVal,
						phiMax: 0.45
					});
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: label,
						x: ray.x,
						y: ray.y,
						line: { color: col, width: 1.5, dash: sw === 1.0 ? 'solid' : 'dash' }
					});
				}

				if (activeYAxis === 'RHOB' || activeYAxis === 'DTC') {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `${spec.matrixSymbol}=${matrixVal.toFixed(activeYAxis === 'RHOB' ? 2 : 1)} ${spec.unit}`,
						x: [0],
						y: [matrixVal],
						marker: {
							symbol: 'diamond',
							size: 9,
							color: '#DC2626',
							line: { color: '#FFFFFF', width: 1 }
						},
						hovertemplate: `${spec.matrixSymbol}: %{y${yFmt}} ${spec.unit} (Φ=0, Rt=∞)<extra></extra>`
					});
				}

				const allXs = [...xs, ...coalXs, ...badholeXs];
				const allYs = [...ys, ...coalYs, ...badholeYs];
				const xMax = computeHingleXMax(xs.length ? xs : allXs, sp.a, mEff, sp.rwPickett);
				const ticks = buildHingleRtTicks(xMax, mEff);
				baseLayout.xaxis.title = {
					text: `True Resistivity Rt (ohm.m) · linear in Rt^(-1/m), m=${mEff.toFixed(2)}`
				};
				baseLayout.xaxis.type = 'linear';
				baseLayout.xaxis.range = [0, xMax];
				baseLayout.xaxis.tickmode = 'array';
				baseLayout.xaxis.tickvals = ticks.tickvals;
				baseLayout.xaxis.ticktext = ticks.ticktext;

				baseLayout.yaxis.title = { text: spec.yTitle };
				baseLayout.yaxis.type = 'linear';
				if (activeYAxis === 'RHOB') {
					const dataMin = allYs.length ? Math.min(...allYs) : 1.95;
					const dataMax = allYs.length ? Math.max(...allYs) : 2.9;
					const yTop = Math.min(dataMin - 0.05, matrixVal - 0.4 * Math.abs(fluidVal - matrixVal));
					const yBot = Math.max(dataMax + 0.05, matrixVal + 0.15);
					// Inverted Y-axis so porosity increases upward (standard Hingle convention)
					baseLayout.yaxis.range = [yBot, yTop];
				} else if (activeYAxis === 'DTC') {
					const dataMin = allYs.length ? Math.min(...allYs) : 45;
					const dataMax = allYs.length ? Math.max(...allYs) : 125;
					const yBot = Math.min(dataMin - 5, matrixVal - 5);
					const yTop = Math.max(dataMax + 5, matrixVal + 0.4 * (fluidVal - matrixVal));
					baseLayout.yaxis.range = [yBot, yTop];
				} else {
					const dataMax = allYs.length ? Math.max(...allYs) : 0.35;
					baseLayout.yaxis.range = [0, Math.min(Math.max(dataMax * 1.1, 0.4), 1.0)];
				}
				return { traces, layout: baseLayout };
			}

			const phiArr = wellData.curves['PHIT'] ?? [];
			const xs: number[] = [];
			const ys: number[] = [];
			const cols: number[] = [];
			const customIdx: number[] = [];
			const coalXs: number[] = [];
			const coalYs: number[] = [];
			const coalIdx: number[] = [];
			const badholeXs: number[] = [];
			const badholeYs: number[] = [];
			const badholeIdx: number[] = [];

			for (const idx of indices) {
				const rt = rtArr[idx];
				const phi = phiArr[idx];
				if (Number.isFinite(rt) && rt > 0 && Number.isFinite(phi) && phi > 0.005) {
					const flag = classifySampleFlag(sampleFlags, idx);
					if (flag === 'coal') {
						coalXs.push(rt);
						coalYs.push(phi);
						coalIdx.push(idx);
					} else if (flag === 'badhole') {
						badholeXs.push(rt);
						badholeYs.push(phi);
						badholeIdx.push(idx);
					} else {
						xs.push(rt);
						ys.push(phi);
						cols.push(Number.isFinite(vclArr[idx]) ? vclArr[idx] : 0.2);
						customIdx.push(idx);
					}
				}
			}

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Pickett (Rt vs Φ)',
				x: xs,
				y: ys,
				customdata: customIdx,
				marker: {
					size: 5.5,
					color: cols,
					colorscale: 'YlGnBu',
					showscale: true,
					opacity: 0.85,
					colorbar: {
						title: { text: colorCurve, font: { size: 9 } },
						thickness: 10,
						len: 0.75,
						tickfont: { family: 'JetBrains Mono', size: 8 }
					}
				},
				hovertemplate: 'Rt: %{x:.2f} ohm.m<br>Φ: %{y:.3f} v/v<extra></extra>'
			});

			if (coalXs.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coalXs,
						y: coalYs,
						customdata: coalIdx,
						hovertemplate: 'COAL<br>Rt: %{x:.2f} ohm.m<br>Φ: %{y:.3f} v/v<extra></extra>'
					})
				);
			}

			if (badholeXs.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: badholeXs,
						y: badholeYs,
						customdata: badholeIdx,
						hovertemplate: 'BADHOLE<br>Rt: %{x:.2f} ohm.m<br>Φ: %{y:.3f} v/v<extra></extra>'
					})
				);
			}

			// Archie Iso-Saturation lines (Sw = 100%, 50%, 20%): Rt = (a * Rw) / (Sw^n * phi^m)
			// In Salinity & Temp mode with multiple active pressure systems, draw per-system Sw=100%
			// reference lines so distinct salinity regimes aren't collapsed into a misleading median.
			const phiLine = [0.02, 0.4];
			const pickettSystemLines: Array<{ name: string; rw: number }> = [];
			if (sp.rwMode === 'salinity_temp' && (sp.useFluidSystems ?? true) && projectData.fluidSystems.length > 0) {
				const deptP = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
				const tvdP = wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? deptP;
				const rwCurveP = wellData.curves['RW'] ?? [];
				const tCurveP =
					(workbench.envCorrParams.useEnvCorrected ? wellData.curves['ENV_TEMP_C'] : undefined) ??
					wellData.curves['TEMP_C'] ??
					wellData.curves['TEMP'];
				const bySys = new Map<string, number[]>();
				for (const idx of wellData.visibleIndices) {
					const d = deptP[idx];
					if (!Number.isFinite(d)) continue;
					const w = resolveFluidSystemWaterAtDepth(
						d,
						wellData.tops,
						projectData.fluidSystems,
						sp.waterSalinity,
						true
					);
					const sysKey = w.fromFluidSystem && w.systemName ? w.systemName : 'Fallback';
					const rwV =
						Number.isFinite(rwCurveP[idx]) && rwCurveP[idx] > 0
							? rwCurveP[idx]
							: estimateTempAndRw(Number.isFinite(tvdP[idx]) ? tvdP[idx] : d, sp, {
									overrideTempC: tCurveP && Number.isFinite(tCurveP[idx]) ? tCurveP[idx] : null,
									overrideSalinityPpm: w.salinityPpm,
									overrideRwRef: w.rwRef,
									overrideRwRefTempC: w.rwRefTempC
								}).rw;
					if (!bySys.has(sysKey)) bySys.set(sysKey, []);
					bySys.get(sysKey)!.push(rwV);
				}
				for (const [sName, vals] of bySys.entries()) {
					if (vals.length === 0) continue;
					vals.sort((a, b) => a - b);
					const med = vals[Math.floor(vals.length / 2)];
					if (Number.isFinite(med) && med > 0) pickettSystemLines.push({ name: sName, rw: med });
				}
			}

			if (pickettSystemLines.length > 1) {
				const sysPalette = OKABE_ITO_CATEGORICAL;
				pickettSystemLines.forEach((sys, sIdx) => {
					const col = sysPalette[sIdx % sysPalette.length];
					const rtLine = phiLine.map(
						(p) => (sp.a * sys.rw) / Math.pow(p, sp.m)
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Ro (${sys.name} · Rw=${sys.rw.toFixed(3)})`,
						x: rtLine,
						y: phiLine,
						line: { color: col, width: 1.75, dash: 'solid' }
					});
				});
			} else {
				const effRw = pickettSystemLines.length === 1 ? pickettSystemLines[0].rw : sp.rwPickett;
				const rwLabelSuffix =
					pickettSystemLines.length === 1 ? ` · ${pickettSystemLines[0].name}` : '';
				for (const [sw, label, col] of [
					[1.0, `Sw=100% (Ro${rwLabelSuffix})`, '#2563EB'],
					[0.5, 'Sw=50%', '#D97706'],
					[0.2, 'Sw=20%', '#16A34A']
				] as const) {
					const rtLine = phiLine.map(
						(p) => (sp.a * effRw) / (Math.pow(sw, sp.n) * Math.pow(p, sp.m))
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: label,
						x: rtLine,
						y: phiLine,
						line: { color: col, width: 1.5, dash: sw === 1.0 ? 'solid' : 'dash' }
					});
				}
			}

			baseLayout.xaxis.title = { text: 'True Resistivity Rt (ohm.m)' };
			baseLayout.xaxis.type = 'log';
			baseLayout.xaxis.range = [-1, 3.5];
			baseLayout.yaxis.title = { text: 'Porosity Φ (v/v)' };
			baseLayout.yaxis.type = 'log';
			baseLayout.yaxis.range = [-2, -0.3];
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'fluid-typing') {
			const nphiArr = wellData.curves['NPHI'] ?? [];
			const rhobArr = wellData.curves['RHOB'] ?? [];
			const gasFlag = wellData.curves['GAS_FLAG'] ?? [];
			const oilFlag = wellData.curves['OIL_FLAG'] ?? [];
			const uncFlag = wellData.curves['UNC_FLAG'] ?? [];
			const fluidTypeArr = wellData.curves['FLUID_TYPE'] ?? [];
			// Water-leg test uses the active saturation model's native curves (PHIE/SWE or PHIT/SWT).
			const fluidBasis = satCurvesForMethod(workbench.saturationParams.method);
			const swtArr = wellData.curves[fluidBasis.sw] ?? [];
			const phitArr = wellData.curves[fluidBasis.phi] ?? [];
			const vshArr = wellData.curves['VSHALE'] ?? wellData.curves['VCLAY'] ?? [];
			const phitCutoff = workbench.saturationParams.phitCutoff ?? 0.05;
			const vshCutoff = workbench.saturationParams.vshCutoff ?? 0.5;
			const swPayCutoff = workbench.saturationParams.swPayCutoff ?? 0.65;

			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);

			// One classification per sample, shared by every fluid-typing view (colours = active method).
			const classifyFluidSample = (idx: number): FluidSampleClass => {
				const flag = classifySampleFlag(sampleFlags, idx);
				if (flag === 'coal') return 'coal';
				if (flag === 'badhole') return 'badhole';
				const ftStr = String(fluidTypeArr[idx] ?? '');
				if (gasFlag[idx] === 1 || ftStr === 'GAS') return 'gas';
				if (oilFlag[idx] === 1 || ftStr === 'OIL') return 'oil';
				if (uncFlag[idx] === 1 || ftStr === 'UNCONFIRMED') return 'unc';
				// Only true reservoir rock with Sw > cutoff is Water Leg
				const isRes =
					typeof phitArr[idx] === 'number' &&
					phitArr[idx] >= phitCutoff &&
					(typeof vshArr[idx] !== 'number' || vshArr[idx] <= vshCutoff);
				if (
					ftStr === 'WATER' ||
					(isRes && typeof swtArr[idx] === 'number' && swtArr[idx] > swPayCutoff)
				) {
					return 'water';
				}
				// All shales and non-reservoir rock are Non-Pay / Shale
				return 'other';
			};

			const ftMethod = workbench.saturationParams.fluidTypingMethod;
			const ftView = resolveFluidTypingView(workbench.fluidTypingView, ftMethod);
			if (ftView === 'rho_hc' || ftView === 'sonic_vp_vs') {
				const sp = workbench.saturationParams;
				return buildFluidTypingMethodView({
					view: ftView,
					activeMethod: ftMethod,
					indices,
					curves: wellData.curves,
					depthM: wellData.curves['DEPTH'] ?? wellData.curves['DEPT'],
					toDisplayDepth: toDispDepth,
					depthUnit: dUnit,
					classify: classifyFluidSample,
					gasCutoff: ftView === 'rho_hc' ? (sp.rhoHcCutoff ?? 0.4) : (sp.vpVsCutoff ?? 1.6),
					// Classifier defaults (`rho_hc_oil_cutoff`, `vp_vs_oil_cutoff`); unused without the unconfirmed class.
					oilCutoff: sp.allowUnconfirmed === false ? null : ftView === 'rho_hc' ? 0.55 : 1.7,
					baseLayout
				});
			}

			// Same matrix / fluid densities as the backend classifier (sent as fluid_typing_rho_ma/_fl).
			const ftCrossoverGas = workbench.saturationParams.gasCrossoverCutoff ?? 0.04;
			const ftCrossoverOil = 0.01; // classifier default `crossover_oil_cutoff`
			const {
				rhoMa: ftRhoMa,
				rhoFl: ftRhoFl,
				label: ftMatrixLabel
			} = fluidTypingDensityEndpoints(workbench.lithoParams);
			const crossoverText = (xs: number[], ys: number[]) =>
				xs.map((x, i) => nphiRhobCrossover(x, ys[i], ftRhoMa, ftRhoFl).toFixed(3));
			const crossoverHover = (name: string) =>
				`${name}<br>NPHI: %{x:.3f} v/v<br>RHOB: %{y:.3f} g/cc<br>Δφ (Φ_D−Φ_N): %{text}<extra></extra>`;

			const gasXs: number[] = [],
				gasYs: number[] = [],
				gasCustom: number[] = [];
			const oilXs: number[] = [],
				oilYs: number[] = [],
				oilCustom: number[] = [];
			const uncXs: number[] = [],
				uncYs: number[] = [],
				uncCustom: number[] = [];
			const waterXs: number[] = [],
				waterYs: number[] = [],
				waterCustom: number[] = [];
			const otherXs: number[] = [],
				otherYs: number[] = [],
				otherCustom: number[] = [];
			const coalXs: number[] = [],
				coalYs: number[] = [],
				coalCustom: number[] = [];
			const badholeXs: number[] = [],
				badholeYs: number[] = [],
				badholeCustom: number[] = [];
			let minRhob = 1.8;

			for (const idx of indices) {
				const x = nphiArr[idx];
				const y = rhobArr[idx];
				if (Number.isFinite(x) && Number.isFinite(y)) {
					if (y < minRhob && y > 0.8) minRhob = y;
					const cls = classifyFluidSample(idx);
					if (cls === 'coal') {
						coalXs.push(x);
						coalYs.push(y);
						coalCustom.push(idx);
					} else if (cls === 'badhole') {
						badholeXs.push(x);
						badholeYs.push(y);
						badholeCustom.push(idx);
					} else if (cls === 'gas') {
						gasXs.push(x);
						gasYs.push(y);
						gasCustom.push(idx);
					} else if (cls === 'oil') {
						oilXs.push(x);
						oilYs.push(y);
						oilCustom.push(idx);
					} else if (cls === 'unc') {
						uncXs.push(x);
						uncYs.push(y);
						uncCustom.push(idx);
					} else if (cls === 'water') {
						waterXs.push(x);
						waterYs.push(y);
						waterCustom.push(idx);
					} else {
						otherXs.push(x);
						otherYs.push(y);
						otherCustom.push(idx);
					}
				}
			}

			if (gasXs.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Gas Pay (${gasXs.length} pts)`,
					x: gasXs,
					y: gasYs,
					customdata: gasCustom,
					text: crossoverText(gasXs, gasYs),
					marker: { size: 6.5, color: '#ef4444', symbol: 'circle', opacity: 0.9 },
					hovertemplate: crossoverHover('Gas Pay')
				});
			}
			if (oilXs.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Oil Pay (${oilXs.length} pts)`,
					x: oilXs,
					y: oilYs,
					customdata: oilCustom,
					text: crossoverText(oilXs, oilYs),
					marker: { size: 6.0, color: '#16a34a', symbol: 'circle', opacity: 0.9 },
					hovertemplate: crossoverHover('Oil Pay')
				});
			}
			if (uncXs.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Unconfirmed HC (${uncXs.length} pts)`,
					x: uncXs,
					y: uncYs,
					customdata: uncCustom,
					text: crossoverText(uncXs, uncYs),
					marker: { size: 6.0, color: '#f59e0b', symbol: 'diamond', opacity: 0.9 },
					hovertemplate: crossoverHover('Unconfirmed HC')
				});
			}
			if (waterXs.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Water Leg (${waterXs.length} pts)`,
					x: waterXs,
					y: waterYs,
					customdata: waterCustom,
					text: crossoverText(waterXs, waterYs),
					marker: { size: 5.5, color: '#2563eb', symbol: 'circle', opacity: 0.8 },
					hovertemplate: crossoverHover('Water Leg')
				});
			}
			if (otherXs.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Non-Pay / Shale (${otherXs.length} pts)`,
					x: otherXs,
					y: otherYs,
					customdata: otherCustom,
					text: crossoverText(otherXs, otherYs),
					marker: { size: 4.5, color: '#94a3b8', opacity: 0.5, symbol: 'circle' },
					hovertemplate: crossoverHover('Non-Pay')
				});
			}
			if (coalXs.length > 0) {
				traces.push(
					buildCoalFlagTrace({
						x: coalXs,
						y: coalYs,
						customdata: coalCustom,
						hovertemplate: 'COAL<br>NPHI: %{x:.3f} v/v<br>RHOB: %{y:.3f} g/cc<extra></extra>'
					})
				);
			}
			if (badholeXs.length > 0) {
				traces.push(
					buildBadholeFlagTrace({
						x: badholeXs,
						y: badholeYs,
						customdata: badholeCustom,
						hovertemplate: 'BADHOLE<br>NPHI: %{x:.3f} v/v<br>RHOB: %{y:.3f} g/cc<extra></extra>'
					})
				);
			}

			// Zero-crossover reference line (Φ_D = Φ_N) from the active matrix / fluid densities.
			const zeroLine = nphiRhobCrossoverLine(ftRhoMa, ftRhoFl, 0);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `${ftMatrixLabel} (ρma ${ftRhoMa.toFixed(2)})`,
				x: zeroLine.x,
				y: zeroLine.y,
				line: { color: '#64748b', width: 1.5, dash: 'dash' },
				hoverinfo: 'skip'
			});

			// Crossover decision boundaries (what the neutron-density method would apply).
			{
				const gasLine = nphiRhobCrossoverLine(ftRhoMa, ftRhoFl, ftCrossoverGas);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Gas: Δφ ≥ ${ftCrossoverGas.toFixed(2)}`,
					x: gasLine.x,
					y: gasLine.y,
					line: { color: '#ef4444', width: 1.2, dash: 'dot' },
					hoverinfo: 'skip'
				});
				if (workbench.saturationParams.allowUnconfirmed !== false) {
					const oilLine = nphiRhobCrossoverLine(ftRhoMa, ftRhoFl, ftCrossoverOil);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Oil: Δφ ≤ ${ftCrossoverOil.toFixed(2)}`,
						x: oilLine.x,
						y: oilLine.y,
						line: { color: '#16a34a', width: 1.2, dash: 'dot' },
						hoverinfo: 'skip'
					});
				}
			}

			const lp = workbench.lithoParams;
			traces.push({
				type: 'scatter',
				mode: 'markers+text',
				name: 'Fluid Point',
				x: [lp.fluidNphi],
				y: [lp.fluidRhob],
				text: ['Fluid'],
				textposition: 'top center',
				textfont: { family: 'Inter', size: 10, color: '#0F172A' },
				marker: {
					size: 8,
					color: '#2563EB',
					symbol: 'diamond',
					line: { color: '#FFFFFF', width: 1.2 }
				},
				showlegend: false,
				hoverinfo: 'skip'
			});

			// Neutron-density crossover discriminates gas only. Say so, and flag empty classifications.
			applyFluidTypingChrome(
				baseLayout,
				fluidTypingNotes({
					view: 'neutron_density',
					activeMethod: ftMethod,
					hcPointCount: gasXs.length + oilXs.length + uncXs.length
				})
			);
			const { xRange, yRange } = nphiRhobAxisRanges({
				fluidNphi: lp.fluidNphi,
				fluidRhob: lp.fluidRhob,
				minRhob,
				maxRhob: 3.0
			});
			baseLayout.xaxis.title = { text: 'Neutron Porosity NPHI (v/v)' };
			baseLayout.xaxis.range = xRange;
			baseLayout.yaxis.title = { text: 'Bulk Density RHOB (g/cc)' };
			baseLayout.yaxis.range = yRange; // Inverted bulk density standard in petrophysics
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'bulk-vol-qc') {
			const resolvedBasis: 'total' | 'effective' =
				bulkVolQcBasis === 'auto'
					? satCurvesForMethod(workbench.saturationParams.method).basis
					: bulkVolQcBasis;
			const headerMud =
				(wellData.header as Record<string, any> | null | undefined)?.mud_type ?? null;
			const built = buildBulkVolumesQcPlot({
				curves: wellData.curves,
				visibleIndices: indices,
				brushedIndices: workbench.brushedDepthIndices,
				holeSections: wellData.holeSections,
				headerMudType: typeof headerMud === 'string' ? headerMud : null,
				zonesColumn: wellData.zonesColumn,
				tops: wellData.tops,
				basis: resolvedBasis,
				viewMode: bulkVolQcViewMode,
				colorBy: bulkVolQcColorBy,
				flushExponent: workbench.saturationParams.flushExponent ?? 0.2,
				phitCutoff: workbench.saturationParams.phitCutoff,
				swPayCutoff: workbench.saturationParams.swPayCutoff,
				backendQc: wellData.flushedZoneQc,
				depthUnit: depthDisplay.unit,
				depthToDisplay: (d) => depthFromMeters(d, depthDisplay.unit),
				formatDepth: (d) => `${depthFromMeters(d, depthDisplay.unit).toFixed(1)}${depthDisplay.unit}`
			});
			return { traces: built.traces, layout: built.layout };
		}

		if (effectiveMode === 'mud-gas') {
			const unitMap = extractCurveUnitsFromHeader(wellData.header);
			const minTg = workbench.saturationParams.mudGasMinTotal ?? 0;
			const analysis = computeHaworthGasAnalysis(wellData.curves, indices, {
				minTotalGas: minTg,
				curveUnits: unitMap
			});
			const filterMin = workbench.depthFilter?.min ?? null;
			const filterMax = workbench.depthFilter?.max ?? null;
			const visiblePeaks = (wellData.mudGasPeaks || []).filter((pk) => {
				if (filterMin !== null && pk.depth < filterMin) return false;
				if (filterMax !== null && pk.depth > filterMax) return false;
				return true;
			});
			return buildMudGasPlotData(
				analysis,
				depthDisplay.unit,
				(m) => depthFromMeters(m, depthDisplay.unit),
				baseLayout,
				visiblePeaks,
				minTg
			);
		}

		function buildScalCurveFitTraces() {
			const sp = projectData.shfParams;
			const sr =
				effectiveMode === 'swirr-fit'
					? (projectData.scalFitResult ??
						(projectData.shfResult?.calibration_source !== 'pseudo_j'
							? projectData.shfResult
							: null))
					: (projectData.shfResult ?? projectData.scalFitResult);
			const activeModel = sr?.model ?? sp.model ?? 'leverett_j';
			const scal = sr?.scal_data;

			if (!scal || !Array.isArray(scal.pc) || scal.pc.length === 0) {
				baseLayout.dragmode = 'zoom';
				baseLayout.xaxis.title = {
					text: 'No SCAL curve points loaded — click "Auto-Fit SCAL Swirr" in the left panel'
				};
				baseLayout.yaxis.title = { text: 'Leverett-J / Capillary Pressure Pc' };
				return { traces, layout: baseLayout };
			}

			const SAMPLE_PALETTE = OKABE_ITO_EXTENDED;
			const SAMPLE_SYMBOLS = [
				'circle',
				'diamond',
				'square',
				'triangle-up',
				'pentagon',
				'hexagon',
				'star',
				'triangle-down'
			];

			const excludedSet = new Set(projectData.swirrConfig.excludedScalPointIds || []);
			const selectedSet = new Set(projectData.selectedScalPointIds || []);
			const groupMode = projectData.scalGroupMode;
			const connectPlugs = projectData.scalConnectPlugs;
			const showSampleLabels = projectData.scalShowSampleLabels;
			const focusedPlugId = projectData.focusedScalPlugId
				? projectData.normalizeScalPlugId(projectData.focusedScalPlugId)
				: null;
			const rtFilter = projectData.scalFilterRockType;

			// Map plug metadata from swirrResult.plugs for depth/zone fallback and test method
			const plugMetaMap = new Map<string, { depth: number; zone: string; method: ScalMethod }>();
			for (const p of projectData.swirrResult?.plugs ?? []) {
				const pid = projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample);
				const zn = projectData.resolveScalSampleZone(p.well, p.depth, p.zone);
				plugMetaMap.set(pid, {
					depth: p.depth ?? 0,
					zone: zn,
					method: p.method ?? normalizeScalMethod(p.experiment_type)
				});
			}
			const methodOf = (plugId: string): ScalMethod => plugMetaMap.get(plugId)?.method ?? 'other';

			type ScalPointItem = {
				idx: number;
				rf: number;
				well: string;
				sample: string;
				plugId: string;
				rawPtId: string;
				cdata: string;
				depth: number;
				zone: string;
				pc: number;
				sw: number;
				swn: number;
				swirrCalc: number | null;
				j: number;
				h: number;
				bvw: number;
				phit: number;
				perm: number;
				isExcl: boolean;
			};

			const byPlug = new Map<string, ScalPointItem[]>();
			const exclPts = {
				swn: [] as number[],
				sw: [] as number[],
				j: [] as number[],
				pc: [] as number[],
				bvw: [] as number[],
				labels: [] as string[],
				ptIds: [] as string[]
			};
			const selPts = {
				swn: [] as number[],
				sw: [] as number[],
				j: [] as number[],
				pc: [] as number[],
				bvw: [] as number[],
				labels: [] as string[],
				ptIds: [] as string[]
			};

			for (let i = 0; i < scal.pc.length; i++) {
				const rf = scal.rock_flags?.[i] ?? 1;
				if (rtFilter !== 'all' && rf !== rtFilter) continue;
				const wn = scal.well_names?.[i] ?? 'Well';
				const sname = scal.samples?.[i] ?? 'Sample';
				const plugId = projectData.normalizeScalPlugId(scal.plug_ids?.[i], wn, sname);
				const meta = plugMetaMap.get(plugId);
				const depthVal = scal.depths?.[i] ?? meta?.depth ?? 0;
				const zoneVal = projectData.resolveScalSampleZone(
					wn,
					depthVal,
					scal.zones?.[i] ?? meta?.zone
				);
				if (!projectData.isScalItemInActiveFilter(wn, depthVal, zoneVal)) continue;

				const rawPtId = scal.point_ids?.[i] || `${plugId}::${i}`;
				const isExcl = Boolean(scal.excluded?.[i]) || excludedSet.has(rawPtId);
				const cdata = `scal_pt::${rawPtId}`;
				const phitVal = scal.phit?.[i] ?? 0;
				const permVal = scal.perm?.[i] ?? 0;
				const swirrCalcVal =
					typeof scal.swirr_calc?.[i] === 'number' && Number.isFinite(scal.swirr_calc[i])
						? scal.swirr_calc[i]
						: null;
				const lbl =
					`<b>${wn} · Sample ${sname}</b> [RT ${rf}]<br>` +
					`Depth: ${depthVal > 0 ? fmtNum(toDispDepth(depthVal), 2) + ' ' + dUnit : '—'} | Zone: ${zoneVal}<br>` +
					`CPORE: ${fmtNum(phitVal, 3)} v/v | CPERM: ${fmtNum(permVal, 2)} mD<br>` +
					`Pc=${fmtNum(scal.pc[i], 2)} psi | Sw=${fmtNum(scal.sw[i], 3)}, Swirr=${swirrCalcVal !== null ? fmtNum(swirrCalcVal, 3) : '—'}, Swn=${fmtNum(scal.swn[i], 3)}`;

				if (selectedSet.has(rawPtId)) {
					selPts.swn.push(scal.swn[i]);
					selPts.sw.push(scal.sw[i]);
					selPts.j.push(scal.j[i]);
					selPts.pc.push(scal.pc[i]);
					selPts.bvw.push(scal.bvw[i]);
					selPts.labels.push(lbl);
					selPts.ptIds.push(cdata);
				}

				if (isExcl) {
					exclPts.swn.push(scal.swn[i]);
					exclPts.sw.push(scal.sw[i]);
					exclPts.j.push(scal.j[i]);
					exclPts.pc.push(scal.pc[i]);
					exclPts.bvw.push(scal.bvw[i]);
					exclPts.labels.push(lbl);
					exclPts.ptIds.push(cdata);
					continue;
				}

				if (!byPlug.has(plugId)) byPlug.set(plugId, []);
				byPlug.get(plugId)!.push({
					idx: i,
					rf,
					well: wn,
					sample: sname,
					plugId,
					rawPtId,
					cdata,
					depth: depthVal,
					zone: zoneVal,
					pc: scal.pc[i],
					sw: scal.sw[i],
					swn: scal.swn[i],
					swirrCalc: swirrCalcVal,
					j: scal.j[i],
					h: scal.h[i],
					bvw: scal.bvw[i],
					phit: phitVal,
					perm: permVal,
					isExcl
				});
			}

			// Sort points within each plug in ascending Pc order so connected lines trace drainage monotonically
			for (const [, pts] of byPlug.entries()) {
				pts.sort((a, b) => a.pc - b.pc);
			}

			const allActivePts = Array.from(byPlug.values()).flat();
			const maxJ = Math.max(2.0, ...allActivePts.map((p) => p.j).filter(Number.isFinite));
			const maxPc = Math.max(15.0, ...allActivePts.map((p) => p.pc).filter(Number.isFinite));
			const maxH = Math.max(30.0, ...allActivePts.map((p) => p.h).filter(Number.isFinite));
			const maxBvw = Math.max(
				0.25,
				...allActivePts.map((p) => p.bvw).filter(Number.isFinite)
			);
			const conv = (sp.unit ?? 'metric') === 'metric' ? 0.433 * 3.28084 : 0.433;
			const gradPsi = Math.max((sp.gw - sp.ghc) * conv, 1e-4);
			const useRawSw = (sp.jSatMode ?? 'swn') === 'sw';
			const satSym = useRawSw ? 'Sw' : 'Swn';

			const getPointX = (p: ScalPointItem) =>
				activeModel === 'leverett_j'
					? useRawSw
						? p.sw
						: p.swn
					: activeModel === 'skelt_harrison'
						? p.sw
						: p.bvw;
			const getPointY = (p: ScalPointItem) => (activeModel === 'leverett_j' ? p.j : p.pc);
			const formatPointHover = (p: ScalPointItem, stepIdx: number, totalSteps: number) =>
				`<b>${p.well} · Sample ${p.sample}</b> (Step ${stepIdx + 1}/${totalSteps}) · RT ${p.rf} · ${SCAL_METHOD_LABEL[methodOf(p.plugId)]}<br>` +
				`Depth: ${p.depth > 0 ? fmtNum(toDispDepth(p.depth), 2) + ' ' + dUnit : '—'} | Zone: ${p.zone}<br>` +
				`CPORE: ${fmtNum(p.phit, 3)} v/v | CPERM: ${fmtNum(p.perm, 2)} mD<br>` +
				`Pc: ${fmtNum(p.pc, 2)} psi | Sw: ${fmtNum(p.sw, 3)} | Swirr: ${p.swirrCalc !== null ? fmtNum(p.swirrCalc, 3) : '—'} | Swn: ${fmtNum(p.swn, 3)} | J: ${fmtNum(p.j, 3)}<br>` +
				`<i>Click to exclude ${projectData.scalClickFilterTarget === 'plug' ? 'sample' : 'point'} (Shift+Click for sample)</i>`;

			if (groupMode === 'sample') {
				const sortedPlugs = Array.from(byPlug.entries()).sort(([, a], [, b]) => {
					const pa = a[0];
					const pb = b[0];
					if (pa.rf !== pb.rf) return pa.rf - pb.rf;
					if (pa.well !== pb.well) return pa.well.localeCompare(pb.well);
					return pa.sample.localeCompare(pb.sample, undefined, { numeric: true });
				});

				sortedPlugs.forEach(([plugId, pts], pIdx) => {
					if (pts.length === 0) return;
					const p0 = pts[0];
					const isFocused = focusedPlugId === plugId;
					const isDimmed = Boolean(focusedPlugId && !isFocused);
					const col = SAMPLE_PALETTE[pIdx % SAMPLE_PALETTE.length];
					const sym =
						SAMPLE_SYMBOLS[
							Math.floor(pIdx / SAMPLE_PALETTE.length) % SAMPLE_SYMBOLS.length
						];
					const showTxt = showSampleLabels || isFocused;
					const modeStr = connectPlugs
						? showTxt
							? 'lines+markers+text'
							: 'lines+markers'
						: showTxt
							? 'markers+text'
							: 'markers';

					traces.push({
						type: 'scatter',
						mode: modeStr,
						name: `${p0.sample} (${p0.well}) [RT${p0.rf} · ${SCAL_METHOD_LABEL[methodOf(plugId)]}]`,
						x: pts.map(getPointX),
						y: pts.map(getPointY),
						customdata: pts.map((p) => p.cdata),
						text: pts.map((p, idx) =>
							isFocused
								? `${p.sample}#${idx + 1}`
								: idx === pts.length - 1 || !connectPlugs
									? p.sample
									: ''
						),
						textposition: 'top center',
						textfont: {
							family: 'JetBrains Mono',
							size: isFocused ? 9.5 : 8.5,
							color: col
						},
						hovertext: pts.map((p, idx) => formatPointHover(p, idx, pts.length)),
						hovertemplate: `%{hovertext}<extra>${p0.well} · ${p0.sample} (RT ${p0.rf})</extra>`,
						line: connectPlugs
							? {
									color: col,
									width: isFocused ? 2.6 : 1.35,
									dash: 'solid'
								}
							: undefined,
						marker: {
							size: isFocused ? 9 : 7,
							symbol: sym,
							color: col,
							opacity: isDimmed ? 0.2 : 0.92,
							line: {
								width: isFocused ? 1.5 : 0.7,
								color: isFocused ? '#0F172A' : '#FFFFFF'
							}
						},
						opacity: isDimmed ? 0.22 : 1.0
					});
				});
			} else {
				// Group by Rock Type (with optional per-plug line connections and focused sample spotlight)
				const plugsByRt = new Map<number, Array<[string, ScalPointItem[]]>>();
				for (const [plugId, pts] of byPlug.entries()) {
					if (pts.length === 0) continue;
					const rf = pts[0].rf;
					if (!plugsByRt.has(rf)) plugsByRt.set(rf, []);
					plugsByRt.get(rf)!.push([plugId, pts]);
				}
				const sortedRts = [...plugsByRt.keys()].sort((a, b) => a - b);
				// When several test methods are on the plot, split each RT trace by method and
				// encode the method as the marker symbol (colour stays = RT).
				const methodsPresent = new Set([...byPlug.keys()].map(methodOf));
				const splitByMethod = methodsPresent.size > 1;
				const rtMethodGroups: Array<{
					rf: number;
					method: ScalMethod | null;
					entries: Array<[string, ScalPointItem[]]>;
				}> = [];
				for (const rf of sortedRts) {
					const entries = plugsByRt.get(rf)!;
					if (!splitByMethod) {
						rtMethodGroups.push({ rf, method: null, entries });
						continue;
					}
					for (const m of SCAL_METHOD_ORDER) {
						const sub = entries.filter(([pid]) => methodOf(pid) === m);
						if (sub.length > 0) rtMethodGroups.push({ rf, method: m, entries: sub });
					}
				}

				for (const { rf, method: grpMethod, entries: plugEntries } of rtMethodGroups) {
					const color = getRockTypeColor(rf);
					const xVals: (number | null)[] = [];
					const yVals: (number | null)[] = [];
					const cdataVals: (string | null)[] = [];
					const hoverVals: (string | null)[] = [];
					const txtVals: string[] = [];
					let ptCount = 0;

					for (const [, pts] of plugEntries) {
						pts.forEach((p, idx) => {
							xVals.push(getPointX(p));
							yVals.push(getPointY(p));
							cdataVals.push(p.cdata);
							hoverVals.push(formatPointHover(p, idx, pts.length));
							txtVals.push(
								showSampleLabels && (idx === pts.length - 1 || !connectPlugs)
									? p.sample
									: ''
							);
							ptCount++;
						});
						if (connectPlugs) {
							xVals.push(null);
							yVals.push(null);
							cdataVals.push(null);
							hoverVals.push(null);
							txtVals.push('');
						}
					}

					const isDimmed = Boolean(focusedPlugId);
					const modeStr = connectPlugs
						? showSampleLabels
							? 'lines+markers+text'
							: 'lines+markers'
						: showSampleLabels
							? 'markers+text'
							: 'markers';

					traces.push({
						type: 'scatter',
						mode: modeStr,
						name: grpMethod
							? `SCAL RT ${rf} · ${SCAL_METHOD_LABEL[grpMethod]} (${ptCount})`
							: `SCAL RT ${rf} (${ptCount})`,
						x: xVals,
						y: yVals,
						customdata: cdataVals,
						text: txtVals,
						textposition: 'top center',
						textfont: { family: 'JetBrains Mono', size: 8.5, color },
						hovertext: hoverVals,
						hovertemplate: `%{hovertext}<extra>RT ${rf}${grpMethod ? ' · ' + SCAL_METHOD_LABEL[grpMethod] : ''}</extra>`,
						connectgaps: false,
						line: connectPlugs
							? {
									color,
									width: 1.1,
									dash: 'dot'
								}
							: undefined,
						marker: {
							size: 6.5,
							color,
							symbol: grpMethod ? SCAL_METHOD_SYMBOL[grpMethod] : 'circle',
							opacity: isDimmed ? 0.25 : 0.88,
							line: { width: 0.5, color: '#fff' }
						},
						opacity: isDimmed ? 0.28 : 1.0
					});
				}

				if (focusedPlugId && byPlug.has(focusedPlugId)) {
					const fPts = byPlug.get(focusedPlugId)!;
					if (fPts.length > 0) {
						const p0 = fPts[0];
						const rtCol = getRockTypeColor(p0.rf);
						traces.push({
							type: 'scatter',
							mode: 'lines+markers+text',
							name: `★ ${p0.sample} (${p0.well}) [RT ${p0.rf}]`,
							x: fPts.map(getPointX),
							y: fPts.map(getPointY),
							customdata: fPts.map((p) => p.cdata),
							text: fPts.map((p, idx) => `${p.sample}#${idx + 1}`),
							textposition: 'top center',
							textfont: { family: 'JetBrains Mono', size: 9.5, color: '#0F172A' },
							hovertext: fPts.map((p, idx) => formatPointHover(p, idx, fPts.length)),
							hovertemplate: `%{hovertext}<extra>FOCUSED · ${p0.well} · ${p0.sample}</extra>`,
							line: { color: rtCol, width: 2.6, dash: 'solid' },
							marker: {
								size: 9.5,
								symbol: 'diamond',
								color: rtCol,
								line: { width: 1.8, color: '#0F172A' }
							}
						});
					}
				}
			}

			// Render Excluded SCAL Points trace (grey 'x' markers)
			if (exclPts.ptIds.length > 0) {
				const exclX =
					activeModel === 'leverett_j'
						? useRawSw
							? exclPts.sw
							: exclPts.swn
						: activeModel === 'skelt_harrison'
							? exclPts.sw
							: exclPts.bvw;
				const exclY = activeModel === 'leverett_j' ? exclPts.j : exclPts.pc;
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Excluded Pts (${exclPts.ptIds.length})`,
					x: exclX,
					y: exclY,
					customdata: exclPts.ptIds,
					text: exclPts.labels,
					hovertemplate:
						'%{text}<br>Val=%{y:.3f}<br><i>Excluded — click to restore point</i><extra>EXCLUDED</extra>',
					marker: {
						size: 7.5,
						symbol: 'x',
						color: '#94A3B8',
						opacity: 0.75,
						line: { width: 1, color: '#64748B' }
					}
				});
			}

			// Render Box/Lasso Selected SCAL Points highlight trace
			if (selPts.ptIds.length > 0) {
				const selX =
					activeModel === 'leverett_j'
						? useRawSw
							? selPts.sw
							: selPts.swn
						: activeModel === 'skelt_harrison'
							? selPts.sw
							: selPts.bvw;
				const selY = activeModel === 'leverett_j' ? selPts.j : selPts.pc;
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Selected (${selPts.ptIds.length})`,
					x: selX,
					y: selY,
					customdata: selPts.ptIds,
					text: selPts.labels,
					hoverinfo: 'skip',
					marker: {
						size: 10.5,
						symbol: 'circle-open',
						color: '#F59E0B',
						line: { width: 2.2, color: '#D97706' }
					}
				});
			}

			// Overlay fitted curves (single shared curve in Global scope, or per Rock Type)
			const isGlobalFitScope =
				(sp.fitScope ?? sr?.fit_scope ?? 'per_rt') === 'global';
			const activeFits =
				activeModel === 'leverett_j'
					? useRawSw
						? sr?.fits_sw && Object.keys(sr.fits_sw).length > 0
							? sr.fits_sw
							: sr?.fits
						: sr?.fits_swn && Object.keys(sr.fits_swn).length > 0
							? sr.fits_swn
							: sr?.fits
					: sr?.fits;
			// Leverett-J curves on the active axis:
			//  - Swn view: the Swn fit J = a*Swn^-b (solid) with its plug-bootstrap band.
			//  - Sw view: the Sw-domain fit J = a*((Sw-Swr)/(1-Swr))^-b with its fitted Swr (solid,
			//    drawn in the loop below), plus the Swn fit mapped onto Sw with the RT median lab /
			//    poro-perm Swirr (dashed) so the two Swirr estimates can be compared.
			if (activeModel === 'leverett_j' && sr?.fits_swn) {
				const swnFits = Object.entries(sr.fits_swn).sort(
					([k1], [k2]) => Number(k1) - Number(k2)
				);
				const swnToPlot = isGlobalFitScope ? swnFits.slice(0, 1) : swnFits;
				// Backend supplies per-RT median Swirr; fall back to the same median from the plotted points.
				const swirrMap: Record<string, number> = { ...(sr.swirr_by_rt ?? {}) };
				if (Object.keys(swirrMap).length === 0 && sr.scal_data?.swirr_calc?.length) {
					const byRt = new Map<string, number[]>();
					const allVals: number[] = [];
					sr.scal_data.swirr_calc.forEach((v: number, i: number) => {
						if (!Number.isFinite(v) || sr.scal_data?.excluded?.[i]) return;
						const k = String(sr.scal_data?.rock_flags?.[i] ?? 1);
						if (!byRt.has(k)) byRt.set(k, []);
						byRt.get(k)!.push(v);
						allVals.push(v);
					});
					const med = (arr: number[]) => {
						const s = [...arr].sort((p, q) => p - q);
						const m = Math.floor(s.length / 2);
						return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
					};
					for (const [k, arr] of byRt) swirrMap[k] = med(arr);
					if (allVals.length) swirrMap['_global'] = med(allVals);
				}
				const bandFill = (hex: string) =>
					/^#[0-9a-fA-F]{6}$/.test(hex)
						? `${hex}26`
						: 'rgba(100,116,139,0.15)';
				for (const [rfKey, fit] of swnToPlot) {
					const a = Number(fit.a);
					const b = Math.abs(Number(fit.b));
					if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0 || b <= 0) continue;
					const swirrRaw = isGlobalFitScope
						? (swirrMap['_global'] ?? swirrMap[rfKey])
						: (swirrMap[rfKey] ?? swirrMap['_global']);
					const swirr = useRawSw ? Number(swirrRaw) : 0;
					if (useRawSw && !Number.isFinite(swirr)) continue;
					const toAxis = (swn: number) => (useRawSw ? swirr + (1 - swirr) * swn : swn);
					const color = isGlobalFitScope ? '#0F172A' : getRockTypeColor(Number(rfKey));
					const qc = sr.fit_qc?.[rfKey];
					const prefix = isGlobalFitScope ? 'Global' : `RT ${rfKey}`;

					// Bootstrap (plug-clustered) 5-95% envelope of the Swn fit (Swn view only)
					if (!useRawSw && qc?.band && qc.band.grid.length > 1) {
						const bx = qc.band.grid.map(toAxis);
						const showBand = (ys: number[]) => ys.map((y) => (y <= maxJ * 1.35 ? y : maxJ * 1.35));
						traces.push({
							type: 'scatter',
							mode: 'lines',
							x: bx,
							y: showBand(qc.band.hi),
							line: { width: 0, color },
							hoverinfo: 'skip',
							showlegend: false
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${prefix} 90% band`,
							x: bx,
							y: showBand(qc.band.lo),
							line: { width: 0, color },
							fill: 'tonexty',
							fillcolor: bandFill(color),
							hoverinfo: 'skip',
							showlegend: false
						});
					}

					if (useRawSw) {
						const xs: number[] = [];
						const ys: number[] = [];
						for (let k = 0; k <= 80; k++) {
							const swn = 0.02 * Math.pow(1.0 / 0.02, k / 80);
							const jVal = a * Math.pow(swn, -b);
							if (jVal <= maxJ * 1.35) {
								xs.push(toAxis(swn));
								ys.push(jVal);
							}
						}
						const hoverBits = [
							`Swirr=${swirr.toFixed(3)}`,
							qc ? `plugs=${qc.n_plugs}, pts=${qc.count}` : '',
							qc?.pd_extrapolated != null
								? `Pd*≈${qc.pd_extrapolated.toFixed(2)} psi`
								: ''
						]
							.filter(Boolean)
							.join(' · ');
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${prefix} Swn-fit ref: ${a < 0.01 ? a.toFixed(3) : a.toFixed(2)}·Swn^-${b.toFixed(2)} (lab Swirr ${swirr.toFixed(2)})`,
							x: xs,
							y: ys,
							text: xs.map(() => hoverBits),
							hovertemplate: `Sw=%{x:.3f}<br>J=%{y:.3f}<br>%{text}<extra>${prefix} Swn-fit (reference)</extra>`,
							line: { color, width: 1.3, dash: 'dash' }
						});
					}
				}
			}

			if (activeFits) {
				const sortedFitEntries = Object.entries(activeFits).sort(
					([k1], [k2]) => Number(k1) - Number(k2)
				);
				const entriesToPlot = isGlobalFitScope
					? sortedFitEntries.slice(0, 1)
					: sortedFitEntries;
				for (const [rfKey, fit] of entriesToPlot) {
					const rfNum = Number(rfKey);
					const color = isGlobalFitScope ? '#0F172A' : getRockTypeColor(rfNum);
					const lineWidth = isGlobalFitScope ? 2.6 : 2.2;
					const fitPrefix = isGlobalFitScope ? 'Global Fit' : `Fit RT ${rfKey}`;
					const a = Number(fit.a ?? 0.2);
					const b = Math.abs(Number(fit.b ?? 0.3));
					if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0 || b <= 0) continue;

					if (activeModel === 'leverett_j') {
						// Sw view: J = a*((Sw - Swr)/(1 - Swr))^-b; legacy fits without swr use Swr = 0.
						const swrRaw = useRawSw ? Number((fit as { swr?: number }).swr ?? 0) : 0;
						const swr = Number.isFinite(swrRaw) ? Math.min(Math.max(swrRaw, 0), 0.95) : 0;
						const xs: number[] = [];
						const ys: number[] = [];
						for (let k = 0; k <= 80; k++) {
							const swnVal = 0.02 * Math.pow(1.0 / 0.02, k / 80);
							const jVal = a * Math.pow(swnVal, -b);
							if (jVal <= maxJ * 1.35) {
								xs.push(swr + (1 - swr) * swnVal);
								ys.push(jVal);
							}
						}
						const aStr = a < 0.01 ? a.toFixed(3) : a.toFixed(2);
						const f = fit as {
							swr?: number;
							swr_lo?: number;
							swr_hi?: number;
							swr_resolved?: boolean;
							swr_fixed?: boolean;
						};
						let swrNote = '';
						if (useRawSw) {
							const range =
								Number.isFinite(f.swr_lo) && Number.isFinite(f.swr_hi) && !f.swr_fixed
									? ` [${Number(f.swr_lo).toFixed(2)}–${Number(f.swr_hi).toFixed(2)}]`
									: '';
							const flag = f.swr_fixed
								? ', fixed'
								: f.swr_resolved === false
									? ', poorly constrained'
									: '';
							swrNote = ` Swr ${swr.toFixed(2)}${range}${flag}`;
						}
						const eqStr = useRawSw
							? `${aStr}·((Sw−${swr.toFixed(2)})/(1−${swr.toFixed(2)}))^-${b.toFixed(2)}`
							: `${aStr}·${satSym}^-${b.toFixed(2)}`;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${fitPrefix} (${eqStr})${swrNote ? ' ·' + swrNote : ''}`,
							x: xs,
							y: ys,
							line: {
								color,
								width: lineWidth,
								dash: useRawSw && f.swr_resolved === false && !f.swr_fixed ? 'dot' : 'solid'
							}
						});
					} else if (activeModel === 'skelt_harrison') {
						const c = Number(fit.c ?? 1.5);
						const d = Number(fit.d ?? 1.5);
						const xs: number[] = [];
						const ys: number[] = [];
						for (let k = 0; k <= 75; k++) {
							const hVal = 0.05 * Math.pow((maxH * 1.25) / 0.05, k / 75);
							const pcVal = hVal * gradPsi;
							const swVal =
								1.0 -
								a *
									Math.exp(
										-Math.pow(Math.max(b, 1e-4) / Math.max(hVal + d, 1e-4), c)
									);
							if (swVal >= 0 && swVal <= 1.0 && pcVal <= maxPc * 1.25) {
								xs.push(swVal);
								ys.push(pcVal);
							}
						}
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${fitPrefix} (a=${a.toFixed(2)}, b=${b.toFixed(1)})`,
							x: xs,
							y: ys,
							line: { color, width: lineWidth }
						});
					} else {
						const xs: number[] = [];
						const ys: number[] = [];
						for (let k = 0; k <= 60; k++) {
							const pcVal = 0.1 * Math.pow((maxPc * 1.25) / 0.1, k / 60);
							const bvwVal = a * Math.pow(pcVal, -b);
							if (bvwVal > 0 && bvwVal <= Math.max(maxBvw * 1.35, 0.45)) {
								xs.push(bvwVal);
								ys.push(pcVal);
							}
						}
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${fitPrefix} (${a.toFixed(3)}·Pc^-${b.toFixed(2)})`,
							x: xs,
							y: ys,
							line: { color, width: 2.2 }
						});
					}
				}
			}

			baseLayout.dragmode = 'zoom';
			if (activeModel === 'leverett_j') {
				baseLayout.xaxis.title = {
					text: useRawSw
						? 'Water Saturation Sw (v/v)'
						: 'Normalized Water Saturation Swn (v/v)'
				};
				baseLayout.yaxis.title = { text: 'Leverett J-Function (unitless)' };
				if (shfLogScale) {
					baseLayout.xaxis.type = 'log';
					baseLayout.yaxis.type = 'log';
				} else {
					baseLayout.xaxis.range = [0, 1.02];
					baseLayout.yaxis.range = [0, Number((maxJ * 1.15).toFixed(2))];
				}
			} else if (activeModel === 'skelt_harrison') {
				baseLayout.xaxis.title = { text: 'Water Saturation Sw (v/v)' };
				baseLayout.yaxis.title = { text: 'Capillary Pressure Pc (psi)' };
				if (shfLogScale) {
					baseLayout.xaxis.type = 'log';
					baseLayout.yaxis.type = 'log';
				} else {
					baseLayout.xaxis.range = [0, 1.02];
					baseLayout.yaxis.range = [0, Number((maxPc * 1.15).toFixed(2))];
				}
			} else {
				baseLayout.xaxis.title = { text: 'Bulk Volume Water BVW = Φ·Sw (v/v)' };
				baseLayout.yaxis.title = { text: 'Capillary Pressure Pc (psi)' };
				if (shfLogScale) {
					baseLayout.xaxis.type = 'log';
					baseLayout.yaxis.type = 'log';
				} else {
					baseLayout.xaxis.range = [0, Number((maxBvw * 1.2).toFixed(3))];
					baseLayout.yaxis.range = [0, Number((maxPc * 1.15).toFixed(2))];
				}
			}
			return { traces, layout: baseLayout };
		}

		function buildPseudoJTraces() {
			const sp = projectData.shfParams;
			const sr = projectData.shfResult;
			const pj = sr?.pseudo_j_data;
			const form = pj?.formulation ?? sp.pseudoJForm ?? 'leverett_pc';
			const pair = pj?.pair ?? sp.pseudoJPair ?? 'phie_swe';
			const poroLbl = pj?.poro_col ?? (pair === 'phit_swt' ? 'PHIT' : 'PHIE');
			const swLbl = pj?.sw_col ?? (pair === 'phit_swt' ? 'SWT' : 'SWE');
			const useRawSw = (sp.jSatMode ?? sr?.j_sat_mode ?? 'sw') === 'sw';
			const satSym = useRawSw ? swLbl : 'Swn';
			const isHeightForm = form === 'height';
			const depthUnitLbl = (sp.unit ?? 'metric') === 'imperial' ? 'ft' : 'm';

			if (!pj || !Array.isArray(pj.j) || pj.j.length === 0) {
				baseLayout.dragmode = 'zoom';
				baseLayout.xaxis.title = {
					text: `No Pseudo-J points computed yet — click "Compute SHF" (${poroLbl}–${swLbl}, PERM_TRANS)`
				};
				baseLayout.yaxis.title = {
					text: isHeightForm
						? `Pseudo-J = h·√(k/φ) (${depthUnitLbl}·√mD)`
						: 'Pseudo-J = 0.217·(Pc/σcosθ)·√(k/φ)'
				};
				return { traces, layout: baseLayout };
			}

			const allowedWells =
				projectData.wells.length > 0 &&
				projectData.selectedWellNames.length < projectData.wells.length
					? new Set(projectData.selectedWellNames)
					: null;
			const allowedZones =
				workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
			const minD = workbench.depthFilter?.min ?? -Infinity;
			const maxD = workbench.depthFilter?.max ?? Infinity;

			const satArr = useRawSw ? pj.sw : pj.swn;
			const byRf = new Map<
				number,
				{ x: number[]; y: number[]; hover: string[] }
			>();
			let maxJ = 0.01;
			let minJ = Infinity;

			for (let i = 0; i < pj.j.length; i++) {
				const wn = pj.well_names?.[i] ?? '';
				if (allowedWells && wn && !allowedWells.has(wn)) continue;
				const zn = pj.zones?.[i] ?? '';
				if (allowedZones && zn && !allowedZones.has(zn)) continue;
				const d = pj.depths?.[i];
				if (typeof d === 'number' && (d < minD || d > maxD)) continue;

				const sVal = satArr?.[i];
				const jVal = pj.j[i];
				if (
					typeof sVal !== 'number' ||
					typeof jVal !== 'number' ||
					!Number.isFinite(sVal) ||
					!Number.isFinite(jVal) ||
					sVal <= 0 ||
					jVal <= 0
				) {
					continue;
				}
				const rf = pj.rock_flags?.[i] ?? 1;
				if (!byRf.has(rf)) byRf.set(rf, { x: [], y: [], hover: [] });
				const grp = byRf.get(rf)!;
				grp.x.push(sVal);
				grp.y.push(jVal);
				const hVal = pj.h?.[i];
				const pcVal = pj.pc?.[i];
				const phiVal = pj.poro?.[i];
				const kVal = pj.perm?.[i];
				grp.hover.push(
					`<b>${wn}</b> @ ${Number.isFinite(d) ? d.toFixed(1) : '—'} ${depthUnitLbl} (${zn || '—'})<br>` +
						`RT ${rf} · HAFWL=${Number.isFinite(hVal) ? hVal.toFixed(1) : '—'} ${depthUnitLbl} · Pc=${Number.isFinite(pcVal) ? pcVal.toFixed(1) : '—'} psi<br>` +
						`${poroLbl}=${Number.isFinite(phiVal) ? phiVal.toFixed(3) : '—'} · PERM_TRANS=${Number.isFinite(kVal) ? kVal.toFixed(2) : '—'} mD<br>` +
						`${satSym}=${sVal.toFixed(3)} · J_pseudo=${jVal.toFixed(3)}`
				);
				if (jVal > maxJ) maxJ = jVal;
				if (jVal < minJ) minJ = jVal;
			}

			// 1. Raw log cloud per Rock Type
			for (const [rf, g] of [...byRf.entries()].sort((a, b) => a[0] - b[0])) {
				const color = getRockTypeColor(rf);
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Logs RT ${rf} (${g.x.length})`,
					x: g.x,
					y: g.y,
					hovertext: g.hover,
					hovertemplate: `%{hovertext}<extra>Pseudo-J · RT ${rf}</extra>`,
					marker: {
						size: 4.5,
						color,
						opacity: 0.36
					}
				});
			}

			// 2. Quantile-binned centroids per Rock Type (if binning enabled)
			const binnedList = useRawSw ? (pj.binned_sw ?? []) : (pj.binned_swn ?? []);
			if (binnedList.length > 0) {
				const binByRf = new Map<
					number,
					{ x: number[]; y: number[]; hover: string[] }
				>();
				for (const bp of binnedList) {
					if (
						!Number.isFinite(bp.sw) ||
						!Number.isFinite(bp.j) ||
						bp.sw <= 0 ||
						bp.j <= 0
					) {
						continue;
					}
					const rf = bp.rock_flag ?? 1;
					if (!binByRf.has(rf)) binByRf.set(rf, { x: [], y: [], hover: [] });
					const g = binByRf.get(rf)!;
					g.x.push(bp.sw);
					g.y.push(bp.j);
					g.hover.push(
						`<b>Bin Median (RT ${rf})</b><br>${satSym}=${bp.sw.toFixed(3)} · J_pseudo=${bp.j.toFixed(3)}<br>Samples in bin: ${bp.count}`
					);
					if (bp.j > maxJ) maxJ = bp.j;
					if (bp.j < minJ) minJ = bp.j;
				}
				for (const [rf, g] of [...binByRf.entries()].sort((a, b) => a[0] - b[0])) {
					const color = getRockTypeColor(rf);
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Binned RT ${rf}`,
						x: g.x,
						y: g.y,
						hovertext: g.hover,
						hovertemplate: `%{hovertext}<extra>Bin Median</extra>`,
						marker: {
							size: 7.5,
							symbol: 'circle',
							color,
							opacity: 0.95,
							line: { width: 1.2, color: '#FFFFFF' }
						}
					});
				}
			}

			// 3. Optional Lab SCAL Overlay (real core Pc J-points in the matching formulation)
			const scal = sr?.scal_data;
			const canOverlayScal =
				Boolean(sp.pseudoJOverlayScal) &&
				sr?.has_real_scal !== false &&
				scal &&
				Array.isArray(scal.pc) &&
				scal.pc.length > 0;
			if (canOverlayScal && scal) {
				const scalByRf = new Map<
					number,
					{ x: number[]; y: number[]; hover: string[] }
				>();
				const scalSatArr = useRawSw ? scal.sw : scal.swn;
				for (let i = 0; i < scal.pc.length; i++) {
					if (scal.excluded?.[i]) continue;
					const sVal = scalSatArr?.[i];
					let jScal = isHeightForm ? scal.j_height?.[i] : scal.j?.[i];
					if (
						isHeightForm &&
						(jScal === undefined || !Number.isFinite(jScal)) &&
						Number.isFinite(scal.h?.[i]) &&
						Number.isFinite(scal.perm?.[i]) &&
						Number.isFinite(scal.phit?.[i]) &&
						scal.phit[i] > 0
					) {
						jScal = scal.h[i] * Math.sqrt(Math.max(0, scal.perm[i]) / scal.phit[i]);
					}
					if (
						typeof sVal !== 'number' ||
						typeof jScal !== 'number' ||
						!Number.isFinite(sVal) ||
						!Number.isFinite(jScal) ||
						sVal <= 0 ||
						jScal <= 0
					) {
						continue;
					}
					const rf = scal.rock_flags?.[i] ?? 1;
					if (!scalByRf.has(rf)) scalByRf.set(rf, { x: [], y: [], hover: [] });
					const g = scalByRf.get(rf)!;
					g.x.push(sVal);
					g.y.push(jScal);
					g.hover.push(
						`<b>Lab SCAL · ${scal.samples?.[i] ?? 'Plug'}</b> (${scal.well_names?.[i] ?? '—'})<br>` +
							`RT ${rf} · Pc_res=${Number.isFinite(scal.pc?.[i]) ? scal.pc[i].toFixed(2) : '—'} psi<br>` +
							`CPORE=${Number.isFinite(scal.phit?.[i]) ? scal.phit[i].toFixed(3) : '—'} · CPERM=${Number.isFinite(scal.perm?.[i]) ? scal.perm[i].toFixed(2) : '—'} mD<br>` +
							`${useRawSw ? 'Sw' : 'Swn'}=${sVal.toFixed(3)} · J_SCAL=${jScal.toFixed(3)}`
					);
					if (jScal > maxJ) maxJ = jScal;
					if (jScal < minJ) minJ = jScal;
				}
				for (const [rf, g] of [...scalByRf.entries()].sort((a, b) => a[0] - b[0])) {
					const color = getRockTypeColor(rf);
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Lab SCAL RT ${rf} (${g.x.length})`,
						x: g.x,
						y: g.y,
						hovertext: g.hover,
						hovertemplate: `%{hovertext}<extra>Lab SCAL Overlay</extra>`,
						marker: {
							size: 8,
							symbol: 'diamond',
							color,
							opacity: 0.92,
							line: { width: 1.5, color: '#0F172A' }
						}
					});
				}
			}

			// 4. Fitted Pseudo-J Power-Law Curves (Global or Per-RT)
			const isGlobalFitScope =
				(sp.fitScope ?? sr?.fit_scope ?? 'per_rt') === 'global';
			const activeFits = useRawSw
				? sr?.fits_sw && Object.keys(sr.fits_sw).length > 0
					? sr.fits_sw
					: sr?.fits
				: sr?.fits_swn && Object.keys(sr.fits_swn).length > 0
					? sr.fits_swn
					: sr?.fits;
			if (activeFits) {
				const sortedEntries = Object.entries(activeFits).sort(
					([k1], [k2]) => Number(k1) - Number(k2)
				);
				const entriesToPlot = isGlobalFitScope
					? sortedEntries.slice(0, 1)
					: sortedEntries;
				for (const [rfKey, fit] of entriesToPlot) {
					const rfNum = Number(rfKey);
					const color = isGlobalFitScope ? '#0F172A' : getRockTypeColor(rfNum);
					const fitPrefix = isGlobalFitScope ? 'Global Fit' : `Fit RT ${rfKey}`;
					const a = Number(fit.a ?? 0.2);
					const b = Math.abs(Number(fit.b ?? 0.3));
					if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0 || b <= 0) continue;
					const xs: number[] = [];
					const ys: number[] = [];
					for (let k = 0; k <= 65; k++) {
						const satVal = 0.03 * Math.pow(1.0 / 0.03, k / 65);
						const jVal = a * Math.pow(satVal, -b);
						if (Number.isFinite(jVal) && jVal > 0 && jVal <= maxJ * 1.6) {
							xs.push(satVal);
							ys.push(jVal);
						}
					}
					const aStr = a >= 10 ? a.toFixed(1) : a < 0.01 ? a.toFixed(3) : a.toFixed(2);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${fitPrefix} (${aStr}·${satSym}^-${b.toFixed(2)})`,
						x: xs,
						y: ys,
						line: { color, width: isGlobalFitScope ? 2.6 : 2.3 }
					});
				}
			}

			baseLayout.dragmode = 'zoom';
			baseLayout.xaxis.title = {
				text: useRawSw
					? `Log Water Saturation ${swLbl} (v/v) [${poroLbl}–${swLbl}, PERM_TRANS]`
					: `Normalized Water Saturation Swn (v/v) [${poroLbl}–${swLbl}, PERM_TRANS]`
			};
			baseLayout.yaxis.title = {
				text: isHeightForm
					? `Pseudo-J = h·√(k/φ) (${depthUnitLbl}·√mD)`
					: 'Pseudo-J = 0.217·(Pc/σcosθ)·√(k/φ) (unitless)'
			};
			if (shfLogScale) {
				baseLayout.xaxis.type = 'log';
				baseLayout.yaxis.type = 'log';
			} else {
				baseLayout.xaxis.range = [0, 1.02];
				baseLayout.yaxis.range = [0, Number((maxJ * 1.15).toFixed(2))];
			}
			return { traces, layout: baseLayout };
		}

		// SHF mode: SCAL Curve Fit / Pseudo-J Fit or Sw vs Height Above FWL
		function buildChooTraces() {
			const sp = projectData.shfParams;
			const sr = projectData.shfResult;
			const cd = sr?.choo_data;
			const plotView = sp.chooPlotView ?? 'j_swb';
			const colorBy = sp.chooColorBy ?? 'well';

			if (!cd || !Array.isArray(cd.sw_choo) || cd.sw_choo.length === 0) {
				baseLayout.dragmode = 'zoom';
				baseLayout.xaxis.title = {
					text:
						plotView === 'parity'
							? 'Log Total Water Saturation SWT (v/v)'
							: 'Total Water Saturation Sw (v/v) — Click "Compute SHF" to evaluate Choo (2010)'
				};
				baseLayout.yaxis.title = {
					text:
						plotView === 'parity'
							? 'Choo Capillary Water Saturation SW_CHOO (v/v)'
							: 'Leverett J (dimless)'
				};
				return { traces, layout: baseLayout };
			}

			const allowedWells =
				projectData.wells.length > 0 &&
				projectData.selectedWellNames.length < projectData.wells.length
					? new Set(projectData.selectedWellNames)
					: null;
			const allowedZones =
				workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
			const minD = workbench.depthFilter?.min ?? -Infinity;
			const maxD = workbench.depthFilter?.max ?? Infinity;

			const activeSys =
				projectData.shfOptParams.solvePerZone &&
				sp.activeSystem &&
				sp.activeSystem !== 'ALL'
					? sp.activeSystem
					: null;
			const activeSysMembers = activeSys
				? new Set(projectData.shfMemberZonesOf(activeSys).map((z) => z.toUpperCase()))
				: null;

			const idxList: number[] = [];
			for (let i = 0; i < cd.sw_choo.length; i++) {
				const wn = cd.well_names?.[i];
				if (allowedWells && wn && !allowedWells.has(wn)) continue;
				const zn = cd.zones?.[i];
				if (allowedZones && zn && !allowedZones.has(zn)) continue;
				if (activeSysMembers && (!zn || !activeSysMembers.has(zn.toUpperCase()))) continue;
				const d = cd.depths?.[i];
				if (typeof d === 'number' && (d < minD || d > maxD)) continue;
				idxList.push(i);
			}

			const PALETTE = [
				'#2563eb',
				'#16a34a',
				'#d97706',
				'#dc2626',
				'#9333ea',
				'#0891b2',
				'#db2777',
				'#4f46e5',
				'#0d9488',
				'#ea580c'
			];

			if (plotView === 'parity') {
				const addGroupScatter = (
					name: string,
					xs: number[],
					ys: number[],
					texts: string[],
					color: string
				) => {
					if (xs.length === 0) return;
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name,
						x: xs,
						y: ys,
						text: texts,
						hovertemplate: '%{text}<extra></extra>',
						marker: { size: 5.5, color, opacity: 0.78 }
					});
				};

				if (colorBy === 'swb') {
					const xs: number[] = [];
					const ys: number[] = [];
					const cs: number[] = [];
					const texts: string[] = [];
					for (const i of idxList) {
						const obs = cd.swt?.[i];
						const pred = cd.sw_choo[i];
						const swb = cd.swb[i];
						if (obs !== null && obs !== undefined && Number.isFinite(obs) && Number.isFinite(pred)) {
							xs.push(obs);
							ys.push(pred);
							cs.push(Number.isFinite(swb) ? swb : 0);
							texts.push(
								`${cd.well_names[i]} | ${cd.zones[i]}<br>SWT=${obs.toFixed(3)}, SW_CHOO=${pred.toFixed(3)}, Swb=${(swb ?? 0).toFixed(2)}`
							);
						}
					}
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: 'SW_CHOO vs SWT',
						x: xs,
						y: ys,
						text: texts,
						hovertemplate: '%{text}<extra></extra>',
						marker: {
							size: 5.5,
							color: cs,
							colorscale: 'Viridis',
							cmin: 0,
							cmax: 0.6,
							opacity: 0.82,
							colorbar: { title: { text: 'Swb (v/v)', font: { size: 10 } }, thickness: 11 }
						}
					});
				} else {
					const groups = new Map<string, { xs: number[]; ys: number[]; texts: string[] }>();
					for (const i of idxList) {
						const obs = cd.swt?.[i];
						const pred = cd.sw_choo[i];
						if (obs === null || obs === undefined || !Number.isFinite(obs) || !Number.isFinite(pred)) continue;
						const gk = colorBy === 'zone' ? (cd.zones[i] || 'Unknown') : (cd.well_names[i] || 'Well');
						if (!groups.has(gk)) groups.set(gk, { xs: [], ys: [], texts: [] });
						const g = groups.get(gk)!;
						g.xs.push(obs);
						g.ys.push(pred);
						g.texts.push(
							`${cd.well_names[i]} | ${cd.zones[i]}<br>SWT=${obs.toFixed(3)}, SW_CHOO=${pred.toFixed(3)}, Swb=${(cd.swb[i] ?? 0).toFixed(2)}`
						);
					}
					let ci = 0;
					for (const [gk, g] of groups.entries()) {
						addGroupScatter(gk, g.xs, g.ys, g.texts, PALETTE[ci % PALETTE.length]);
						ci++;
					}
				}

				// 1:1 line and ±0.10 v/v error bands
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '1:1 Parity',
					x: [0, 1],
					y: [0, 1],
					line: { color: '#0f172a', width: 1.5, dash: 'solid' },
					hoverinfo: 'skip'
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '±0.10 v/v',
					x: [0, 0.9, null, 0.1, 1],
					y: [0.1, 1, null, 0, 0.9],
					line: { color: '#64748b', width: 1.1, dash: 'dot' },
					hoverinfo: 'skip'
				});

				const pm = cd.parity_overall;
				const statsSuffix =
					pm && pm.rmse !== null
						? ` — RMSE=${pm.rmse.toFixed(3)}, Bias=${(pm.bias ?? 0) >= 0 ? '+' : ''}${(pm.bias ?? 0).toFixed(3)}, R²=${pm.r2 !== null ? pm.r2.toFixed(2) : '—'}`
						: '';
				baseLayout.dragmode = 'zoom';
				baseLayout.xaxis.title = { text: `Log Total Water Saturation SWT (v/v)${statsSuffix}` };
				baseLayout.yaxis.title = { text: 'Choo Capillary Water Saturation SW_CHOO (v/v)' };
				baseLayout.xaxis.range = [0, 1];
				baseLayout.yaxis.range = [0, 1];
				return { traces, layout: baseLayout };
			}

			// Default Choo view: J vs Sw with Python SSOT iso-Swb reference curves
			const useSwt = idxList.some((i) => cd.swt?.[i] !== null && cd.swt?.[i] !== undefined);
			if (colorBy === 'swb') {
				const xs: number[] = [];
				const ys: number[] = [];
				const cs: number[] = [];
				const texts: string[] = [];
				for (const i of idxList) {
					const xVal = useSwt && cd.swt?.[i] !== null && cd.swt?.[i] !== undefined ? cd.swt[i]! : cd.sw_choo[i];
					const jVal = cd.j[i];
					if (Number.isFinite(xVal) && Number.isFinite(jVal) && jVal > 0) {
						xs.push(xVal);
						ys.push(jVal);
						cs.push(Number.isFinite(cd.swb[i]) ? cd.swb[i] : 0);
						texts.push(
							`${cd.well_names[i]} | ${cd.zones[i]}<br>${useSwt ? 'SWT' : 'SW_CHOO'}=${xVal.toFixed(3)}, J=${jVal.toFixed(3)}, Swb=${(cd.swb[i] ?? 0).toFixed(2)}`
						);
					}
				}
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: useSwt ? 'Log SWT vs J' : 'SW_CHOO vs J',
					x: xs,
					y: ys,
					text: texts,
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						size: 5.5,
						color: cs,
						colorscale: 'Viridis',
						cmin: 0,
						cmax: 0.6,
						opacity: 0.8,
						colorbar: { title: { text: 'Swb (v/v)', font: { size: 10 } }, thickness: 11 }
					}
				});
			} else {
				const groups = new Map<string, { xs: number[]; ys: number[]; texts: string[] }>();
				for (const i of idxList) {
					const xVal = useSwt && cd.swt?.[i] !== null && cd.swt?.[i] !== undefined ? cd.swt[i]! : cd.sw_choo[i];
					const jVal = cd.j[i];
					if (!Number.isFinite(xVal) || !Number.isFinite(jVal) || jVal <= 0) continue;
					const gk = colorBy === 'zone' ? (cd.zones[i] || 'Unknown') : (cd.well_names[i] || 'Well');
					if (!groups.has(gk)) groups.set(gk, { xs: [], ys: [], texts: [] });
					const g = groups.get(gk)!;
					g.xs.push(xVal);
					g.ys.push(jVal);
					g.texts.push(
						`${cd.well_names[i]} | ${cd.zones[i]}<br>${useSwt ? 'SWT' : 'SW_CHOO'}=${xVal.toFixed(3)}, J=${jVal.toFixed(3)}, Swb=${(cd.swb[i] ?? 0).toFixed(2)}`
					);
				}
				let ci = 0;
				for (const [gk, g] of groups.entries()) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: gk,
						x: g.xs,
						y: g.ys,
						text: g.texts,
						hovertemplate: '%{text}<extra></extra>',
						marker: { size: 5, color: PALETTE[ci % PALETTE.length], opacity: 0.7 }
					});
					ci++;
				}
			}

			// Overlay Python SSOT iso-Swb reference curves with distinct line styles
			const isoDashes = ['solid', 'dash', 'dot', 'dashdot'];
			const isoColors = ['#0f766e', '#0369a1', '#b45309', '#991b1b'];
			(cd.iso_swb_curves ?? []).forEach((curve, idx) => {
				if (!curve?.sw?.length || !curve?.j?.length) return;
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Choo Swb=${curve.swb.toFixed(2)} (b0=${cd.b0.toFixed(2)})`,
					x: curve.sw,
					y: curve.j,
					line: {
						color: isoColors[idx % isoColors.length],
						width: 2,
						dash: isoDashes[idx % isoDashes.length]
					},
					hovertemplate: `Iso-Swb=${curve.swb.toFixed(2)}: Sw=%{x:.3f}, J=%{y:.3f}<extra></extra>`
				});
			});

			baseLayout.dragmode = 'zoom';
			baseLayout.xaxis.title = {
				text: useSwt
					? `Log Total Water Saturation SWT (v/v) vs Choo iso-Swb (b0=${cd.b0.toFixed(2)})`
					: `Choo Capillary Water Saturation SW_CHOO (v/v) (b0=${cd.b0.toFixed(2)})`
			};
			baseLayout.xaxis.range = [0, 1];
			baseLayout.yaxis.title = { text: 'Leverett J = 0.2166·(Pc/σcosθ)·√(k/φt) (dimless)' };
			if (shfLogScale) {
				baseLayout.yaxis.type = 'log';
			}
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'shf') {
			const sp = projectData.shfParams;
			const fwl = sp.fwl;
			const sr = projectData.shfResult;
			const scal = sr?.scal_data;
			const isPseudoJMode = (sp.calibrationSource ?? 'scal') === 'pseudo_j';
			const isChooMode = (sp.calibrationSource ?? 'scal') === 'choo';

			if (workbench.scope === 'multi-well' && shfView === 'fwl_diag') {
				const opt = projectData.shfOptResult;
				if (!opt) {
					baseLayout.xaxis.title = { text: `Candidate FWL (${dUnit} TVDSS)` };
					baseLayout.yaxis.title = { text: 'Objective Loss' };
					return { traces: [], layout: baseLayout };
				}

				const activeSys =
					projectData.shfOptParams.solvePerZone &&
					sp.activeSystem &&
					sp.activeSystem !== 'ALL'
						? sp.activeSystem
						: null;

				// Resolve system-specific or global grid profile & well metrics
				const sysProfiles = opt.system_grid_profiles ?? {};
				const sysWellMap = opt.system_well_metrics ?? {};
				const matchedSysKey = activeSys
					? Object.keys(sysProfiles).find(
							(k) => k.trim().toUpperCase() === activeSys.trim().toUpperCase()
						)
					: undefined;

				const gridProfile: Array<{ fwl: number; objective_loss: number }> =
					matchedSysKey && Array.isArray(sysProfiles[matchedSysKey]) && sysProfiles[matchedSysKey].length > 0
						? sysProfiles[matchedSysKey]
						: Array.isArray(opt.grid_profile)
							? opt.grid_profile
							: [];

				const sysMetricRow = matchedSysKey
					? (opt.zone_metrics ?? []).find(
							(r: any) =>
								String(r?.zone || '').trim().toUpperCase() ===
								matchedSysKey.trim().toUpperCase()
						)
					: null;

				const refFwlM: number =
					typeof sysMetricRow?.fwl === 'number'
						? sysMetricRow.fwl
						: typeof opt.fwl === 'number'
							? opt.fwl
							: sp.fwl;
				const refOwcM: number | null =
					typeof sysMetricRow?.owc === 'number'
						? sysMetricRow.owc
						: typeof opt.owc === 'number'
							? opt.owc
							: null;
				const refContactType: string =
					sysMetricRow?.contact_type ?? (sp.fluidSystem === 'gas' ? 'GWC' : 'OWC');
				const sysPriorObj = matchedSysKey
					? projectData.getShfSystemMdtPrior(matchedSysKey)
					: null;
				const mdtFwlM: number | null =
					typeof sysMetricRow?.mdt_fwl === 'number' && Number.isFinite(sysMetricRow.mdt_fwl)
						? sysMetricRow.mdt_fwl
						: sysPriorObj
							? sysPriorObj.fwl
							: typeof opt.mdt_fwl === 'number' && Number.isFinite(opt.mdt_fwl)
								? opt.mdt_fwl
								: null;
				const mdtTolM: number | null =
					typeof sysMetricRow?.mdt_tolerance === 'number' &&
					Number.isFinite(sysMetricRow.mdt_tolerance) &&
					sysMetricRow.mdt_tolerance > 0
						? sysMetricRow.mdt_tolerance
						: sysPriorObj?.tolerance && sysPriorObj.tolerance > 0
							? sysPriorObj.tolerance
							: projectData.shfOptParams.mdtTolerance &&
								  projectData.shfOptParams.mdtTolerance > 0
								? projectData.shfOptParams.mdtTolerance
								: null;

				const wellRowsRaw: any[] =
					matchedSysKey && Array.isArray(sysWellMap[matchedSysKey]) && sysWellMap[matchedSysKey].length > 0
						? sysWellMap[matchedSysKey]
						: Array.isArray(opt.well_metrics)
							? opt.well_metrics
							: [];

				const hasWellBars = wellRowsRaw.length > 0;
				const diagTraces: any[] = [];
				const diagShapes: any[] = [];
				const diagAnnotations: any[] = [];

				if (gridProfile.length > 0) {
					const xs = gridProfile.map((p) => toDispDepth(Number(p.fwl)));
					const ys = gridProfile.map((p) => Number(p.objective_loss));
					const yMin = Math.min(...ys);
					const yMax = Math.max(...ys);

					diagTraces.push({
						type: 'scatter',
						mode: 'lines',
						name: matchedSysKey ? `${matchedSysKey} Loss` : 'Field Loss',
						x: xs,
						y: ys,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#2563EB', width: 2 },
						fill: 'tozeroy',
						fillcolor: 'rgba(37, 99, 235, 0.08)',
						hovertemplate: `FWL: %{x:.1f} ${dUnit}<br>Loss: %{y:.4f}<extra></extra>`
					});

					const fwlDisp = toDispDepth(refFwlM);
					diagShapes.push({
						type: 'line',
						xref: 'x',
						yref: 'y',
						x0: fwlDisp,
						x1: fwlDisp,
						y0: yMin,
						y1: yMax,
						line: { color: '#1D4ED8', width: 2, dash: 'dash' }
					});
					diagAnnotations.push({
						xref: 'x',
						yref: 'y',
						x: fwlDisp,
						y: yMax,
						xanchor: 'left',
						yanchor: 'top',
						showarrow: false,
						text: ` FWL ${fwlDisp.toFixed(1)}${dUnit}`,
						font: { family: 'JetBrains Mono', size: 9, color: '#1D4ED8' },
						bgcolor: 'rgba(239, 246, 255, 0.9)'
					});

					if (refOwcM !== null && Number.isFinite(refOwcM)) {
						const owcDisp = toDispDepth(refOwcM);
						const owcCol = refContactType === 'GWC' ? '#DC2626' : '#15803D';
						diagShapes.push({
							type: 'line',
							xref: 'x',
							yref: 'y',
							x0: owcDisp,
							x1: owcDisp,
							y0: yMin,
							y1: yMax,
							line: { color: owcCol, width: 1.5, dash: 'dot' }
						});
						diagAnnotations.push({
							xref: 'x',
							yref: 'y',
							x: owcDisp,
							y: yMin + (yMax - yMin) * 0.82,
							xanchor: 'right',
							yanchor: 'top',
							showarrow: false,
							text: `${refContactType} ${owcDisp.toFixed(1)}${dUnit} `,
							font: { family: 'JetBrains Mono', size: 8.5, color: owcCol },
							bgcolor: 'rgba(255, 255, 255, 0.85)'
						});
					}

					if (mdtFwlM !== null) {
						const mdtDisp = toDispDepth(mdtFwlM);
						if (mdtTolM !== null && mdtTolM > 0) {
							const loDisp = toDispDepth(mdtFwlM - mdtTolM);
							const hiDisp = toDispDepth(mdtFwlM + mdtTolM);
							diagShapes.push({
								type: 'rect',
								xref: 'x',
								yref: 'y',
								x0: loDisp,
								x1: hiDisp,
								y0: yMin,
								y1: yMax,
								fillcolor: 'rgba(124, 58, 237, 0.12)',
								line: { width: 0 },
								layer: 'below'
							});
						}
						diagShapes.push({
							type: 'line',
							xref: 'x',
							yref: 'y',
							x0: mdtDisp,
							x1: mdtDisp,
							y0: yMin,
							y1: yMax,
							line: { color: '#7C3AED', width: 1.6, dash: 'dashdot' }
						});
						diagAnnotations.push({
							xref: 'x',
							yref: 'y',
							x: mdtDisp,
							y: yMin + (yMax - yMin) * 0.65,
							xanchor: 'left',
							yanchor: 'top',
							showarrow: false,
							text:
								mdtTolM !== null && mdtTolM > 0
									? ` MDT ${mdtDisp.toFixed(1)} ±${toDispDepth(mdtTolM).toFixed(1)}${dUnit}`
									: ` MDT ${mdtDisp.toFixed(1)}${dUnit}`,
							font: { family: 'JetBrains Mono', size: 8.5, color: '#7C3AED' },
							bgcolor: 'rgba(245, 243, 255, 0.9)'
						});
					}
				}

				if (hasWellBars) {
					const sortedW = [...wellRowsRaw].sort((a, b) => {
						const oa = Number(
							a.fwl_offset_from_system ?? a.fwl_offset_from_global ?? 0
						);
						const ob = Number(
							b.fwl_offset_from_system ?? b.fwl_offset_from_global ?? 0
						);
						return oa - ob;
					});
					const wellLabels = sortedW.map((r) => String(r.well_name ?? r.WELL_NAME ?? 'Well'));
					const offsetsM = sortedW.map((r) =>
						Number(r.fwl_offset_from_system ?? r.fwl_offset_from_global ?? 0)
					);
					const offsetsDisp = offsetsM.map((m) => toDispDepth(m));
					const barColors = offsetsM.map((m) =>
						Math.abs(m) <= 3.0 ? '#16A34A' : Math.abs(m) <= 8.0 ? '#D97706' : '#DC2626'
					);
					const hoverText = sortedW.map((r, idx) => {
						const fw = Number(r.fwl_well ?? refFwlM);
						const nS = Number(r.n_samples ?? 0);
						const sign = offsetsDisp[idx] >= 0 ? '+' : '';
						return (
							`<b>${wellLabels[idx]}</b><br>` +
							`Well FWL: ${toDispDepth(fw).toFixed(1)} ${dUnit}<br>` +
							`Offset: ${sign}${offsetsDisp[idx].toFixed(1)} ${dUnit}<br>` +
							`Samples: ${nS}`
						);
					});

					diagTraces.push({
						type: 'bar',
						orientation: 'h',
						name: 'Well ΔFWL',
						x: offsetsDisp,
						y: wellLabels,
						xaxis: 'x2',
						yaxis: 'y2',
						marker: { color: barColors, opacity: 0.85 },
						text: hoverText,
						hovertemplate: '%{text}<extra></extra>',
						showlegend: false
					});

					diagShapes.push({
						type: 'line',
						xref: 'x2',
						yref: 'y2',
						x0: 0,
						x1: 0,
						y0: -0.5,
						y1: wellLabels.length - 0.5,
						line: { color: '#334155', width: 1.2 }
					});
				}

				const scopeTitle = matchedSysKey
					? `FWL Sensitivity — ${matchedSysKey}`
					: 'FWL Sensitivity — Field-Wide';
				const layoutDiag: any = {
					autosize: true,
					paper_bgcolor: '#FFFFFF',
					plot_bgcolor: '#F8FAFC',
					margin: { l: hasWellBars ? 72 : 52, r: 16, t: 28, b: 36 },
					showlegend: false,
					dragmode: 'pan',
					hovermode: 'closest',
					title: {
						text: scopeTitle,
						font: { family: 'Inter', size: 11, color: '#0F172A' },
						x: 0.02,
						xanchor: 'left'
					},
					xaxis: {
						domain: [0, 1],
						anchor: 'y',
						title: {
							text: `Candidate FWL (${dUnit} TVDSS)`,
							font: { family: 'Inter', size: 9.5, color: '#475569' }
						},
						showgrid: true,
						gridcolor: '#E2E8F0',
						tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#475569' }
					},
					yaxis: {
						domain: hasWellBars ? [0.54, 0.96] : [0.08, 0.96],
						anchor: 'x',
						title: {
							text: `Loss (${String(projectData.shfOptParams.optLoss ?? 'bvw').toUpperCase()})`,
							font: { family: 'Inter', size: 9.5, color: '#475569' }
						},
						showgrid: true,
						gridcolor: '#E2E8F0',
						tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#475569' }
					},
					shapes: diagShapes,
					annotations: diagAnnotations
				};

				if (hasWellBars) {
					layoutDiag.xaxis2 = {
						domain: [0, 1],
						anchor: 'y2',
						title: {
							text: `Per-Well FWL Offset ΔFWL (${dUnit}: green ≤ ${toDispDepth(3).toFixed(0)}, amber ≤ ${toDispDepth(8).toFixed(0)}, red > ${toDispDepth(8).toFixed(0)})`,
							font: { family: 'Inter', size: 9, color: '#475569' }
						},
						showgrid: true,
						gridcolor: '#E2E8F0',
						zeroline: true,
						zerolinecolor: '#475569',
						tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#475569' }
					};
					layoutDiag.yaxis2 = {
						domain: [0.06, 0.38],
						anchor: 'x2',
						automargin: true,
						tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#334155' }
					};
				}

				return { traces: diagTraces, layout: layoutDiag };
			}

			if (workbench.scope === 'multi-well' && shfView === 'scal_fit') {
				if (isChooMode) {
					return buildChooTraces();
				}
				if (isPseudoJMode) {
					return buildPseudoJTraces();
				}
				if (scal && Array.isArray(scal.pc) && scal.pc.length > 0) {
					return buildScalCurveFitTraces();
				}
			}

			if (workbench.scope === 'multi-well' && sr) {
				const allowedWells =
					projectData.wells.length > 0 &&
					projectData.selectedWellNames.length < projectData.wells.length
						? new Set(projectData.selectedWellNames)
						: null;
				const minD = workbench.depthFilter?.min ?? -Infinity;
				const maxD = workbench.depthFilter?.max ?? Infinity;

				const activeSys =
					projectData.shfOptParams.solvePerZone &&
					sp.activeSystem &&
					sp.activeSystem !== 'ALL'
						? sp.activeSystem
						: null;
				const activeSysMembers = activeSys
					? new Set(projectData.shfMemberZonesOf(activeSys).map((z) => z.toUpperCase()))
					: null;
				const allowedZones =
					workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
				const fwlLookup = new Map<string, number>();
				if (projectData.shfOptParams.solvePerZone) {
					const rawMap = sp.fwlByZone ?? sr.fwl_by_zone ?? {};
					for (const [k, v] of Object.entries(rawMap)) {
						if (k && typeof v === 'number' && Number.isFinite(v)) {
							fwlLookup.set(k.trim().toUpperCase(), v);
						}
					}
					for (const grp of sp.zoneGroups ?? []) {
						const gf = fwlLookup.get(grp.name.trim().toUpperCase());
						if (gf !== undefined) {
							for (const mz of grp.zones) fwlLookup.set(mz.trim().toUpperCase(), gf);
						}
					}
				}
				const grouped = new Map<number, { sw: number[]; hafwl: number[] }>();
				sr.depths.forEach((d, i) => {
					const wn = sr.well_names?.[i];
					if (allowedWells && wn && !allowedWells.has(wn)) return;
					const zn = sr.zones?.[i];
					if (allowedZones && zn && !allowedZones.has(zn)) return;
					if (activeSysMembers && (!zn || !activeSysMembers.has(zn.toUpperCase()))) return;
					if (typeof d === 'number' && (d < minD || d > maxD)) return;
					const s = sr.shf[i];
					const rf = sr.rock_flags[i] ?? 1;
					const effFwl =
						projectData.shfOptParams.solvePerZone && zn
							? (fwlLookup.get(zn.trim().toUpperCase()) ?? fwl)
							: fwl;
					const tvdssVal = sr.tvd?.[i] ?? d;
					const h = typeof tvdssVal === 'number' ? effFwl - tvdssVal : NaN;
					if (Number.isFinite(s) && Number.isFinite(h) && h >= 0) {
						if (!grouped.has(rf)) grouped.set(rf, { sw: [], hafwl: [] });
						grouped.get(rf)!.sw.push(s as number);
						grouped.get(rf)!.hafwl.push(h);
					}
				});
				for (const [rf, g] of grouped.entries()) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `RT ${rf}`,
						x: g.sw,
						y: g.hafwl.map(toDispDepth),
						marker: { size: 5.5, color: getRockTypeColor(rf), opacity: 0.85 }
					});
				}
			} else {
				const swArr =
					wellData.curves['SHF'] ??
					wellData.curves[satCurvesForMethod(workbench.saturationParams.method).sw] ??
					[];
				const tvdssArr = wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? deptAll;
				const xs: number[] = [];
				const ys: number[] = [];
				for (const idx of indices) {
					const sw = swArr[idx];
					const dSub = tvdssArr[idx] ?? deptAll[idx];
					const h = fwl - dSub;
					if (Number.isFinite(sw) && Number.isFinite(h)) {
						xs.push(sw);
						ys.push(toDispDepth(h));
					}
				}
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'Sw vs HAFWL (TVDSS)',
					x: xs,
					y: ys,
					marker: { size: 5.5, color: PETRO_COLORS.water }
				});
			}

			baseLayout.dragmode = 'pan';
			baseLayout.xaxis.title = { text: 'Water Saturation Sw (v/v)' };
			baseLayout.xaxis.range = [0, 1];
			baseLayout.xaxis.fixedrange = true;
			baseLayout.yaxis.fixedrange = false;
			baseLayout.yaxis.title = { text: `Height Above FWL — HAFWL (${dUnit} TVDSS)` };
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'core-qc') {
			const cc = wellData.coreComparison;
			const subView = workbench.coreQcView;
			const activePoro = cc.activePoroCurve;
			const getPhi = (r: (typeof cc.rows)[number]) => (activePoro === 'PHIE' ? r.PHIE : r.PHIT);
			const getErrPhi = (r: (typeof cc.rows)[number]) =>
				activePoro === 'PHIE' ? r.ERR_PHIE : r.ERR_PHIT;
			const getAbsErrPhi = (r: (typeof cc.rows)[number]) =>
				activePoro === 'PHIE' ? r.ABS_ERR_PHIE : r.ABS_ERR_PHIT;
			const getRelErrPhi = (r: (typeof cc.rows)[number]) =>
				activePoro === 'PHIE' ? r.REL_ERR_PHIE : r.REL_ERR_PHIT;

			const poroRows = cc.rows.filter(
				(r) => r.CPORE !== null && getPhi(r) !== null && getErrPhi(r) !== null
			);
			const permRows = cc.rows.filter(
				(r) => r.CPERM !== null && r.PERM !== null && r.LOG10_ERR_PERM !== null
			);
			const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
			const coreFlagSuffix = (logIndex: number) => {
				const f = classifySampleFlag(sampleFlags, logIndex);
				return f === 'badhole'
					? ' · ⚠ BADHOLE log depth'
					: f === 'coal'
						? ' · COAL log depth'
						: f === 'tight'
							? ' · TIGHT / CEMENT log depth'
							: '';
			};
			let coreBhLegendShown = false;
			let coreCoalLegendShown = false;
			const pushCoreFlagHalos = (
				rows: typeof poroRows,
				getX: (r: (typeof poroRows)[number]) => number,
				getY: (r: (typeof poroRows)[number]) => number,
				xAxis: string,
				yAxis: string
			) => {
				const bhRows = rows.filter((r) => classifySampleFlag(sampleFlags, r.logIndex) === 'badhole');
				const coalRows = rows.filter((r) => classifySampleFlag(sampleFlags, r.logIndex) === 'coal');
				if (bhRows.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Badhole Log Depth (${bhRows.length})`,
						legendgroup: 'core-badhole',
						showlegend: !coreBhLegendShown,
						x: bhRows.map(getX),
						y: bhRows.map(getY),
						xaxis: xAxis,
						yaxis: yAxis,
						hoverinfo: 'skip',
						marker: {
							size: 11.5,
							color: 'rgba(220, 38, 38, 0.12)',
							symbol: 'circle-open',
							line: { color: '#DC2626', width: 2 }
						}
					});
					coreBhLegendShown = true;
				}
				if (coalRows.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Coal Log Depth (${coalRows.length})`,
						legendgroup: 'core-coal',
						showlegend: !coreCoalLegendShown,
						x: coalRows.map(getX),
						y: coalRows.map(getY),
						xaxis: xAxis,
						yaxis: yAxis,
						hoverinfo: 'skip',
						marker: {
							size: 11.5,
							color: 'rgba(30, 41, 59, 0.12)',
							symbol: 'square-open',
							line: { color: '#0F172A', width: 2 }
						}
					});
					coreCoalLegendShown = true;
				}
			};

			const buildPoroParityTraces = (xAxis: string, yAxis: string) => {
				const [minP, maxP] = computePoroAxisRange(
					poroRows.map((r) => r.CPORE!),
					poroRows.map((r) => getPhi(r)!),
					corePoroZoom
				);

				const stemX: (number | null)[] = [];
				const stemY: (number | null)[] = [];
				for (const r of poroRows) {
					stemX.push(r.CPORE!, r.CPORE!, null);
					stemY.push(r.CPORE!, getPhi(r)!, null);
				}
				if (stemX.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Φ Residual',
						x: stemX,
						y: stemY,
						xaxis: xAxis,
						yaxis: yAxis,
						showlegend: false,
						hoverinfo: 'skip',
						line: { color: 'rgba(100, 116, 139, 0.45)', width: 1.2 }
					});
				}

				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '1:1 Parity',
					x: [minP, maxP],
					y: [minP, maxP],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#0F172A', width: 1.6 }
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '±0.02 v/v (±2 p.u.)',
					x: [minP, maxP, null, minP, maxP],
					y: [minP + 0.02, maxP + 0.02, null, minP - 0.02, maxP - 0.02],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#94A3B8', width: 1.1, dash: 'dash' },
					hoverinfo: 'skip'
				});

				if (cc.poro.count > 1) {
					const fitY0 = cc.poro.slope * minP + cc.poro.intercept;
					const fitY1 = cc.poro.slope * maxP + cc.poro.intercept;
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Φ Fit (${cc.poro.slope.toFixed(2)}x${cc.poro.intercept >= 0 ? '+' : ''}${cc.poro.intercept.toFixed(3)})`,
						x: [minP, maxP],
						y: [fitY0, fitY1],
						xaxis: xAxis,
						yaxis: yAxis,
						line: { color: '#2563EB', width: 1.8, dash: 'dot' }
					});
				}

				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `${activePoro} vs CPORE`,
					x: poroRows.map((r) => r.CPORE!),
					y: poroRows.map((r) => getPhi(r)!),
					xaxis: xAxis,
					yaxis: yAxis,
					customdata: poroRows.map((r) => r.logIndex),
					text: poroRows.map((r) => {
						const phi = getPhi(r);
						const err = getErrPhi(r)!;
						const rel = getRelErrPhi(r);
						return (
							`${r.SAMPLE} @ ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})${coreFlagSuffix(r.logIndex)}<br>` +
							`CPORE: ${fmtNum(r.CPORE, 4)} v/v | ${activePoro}: ${fmtNum(phi, 4)} v/v<br>` +
							`Error (${activePoro}−CPORE): ${err >= 0 ? '+' : ''}${fmtNum(err, 4)} v/v (${fmtNum(rel, 1)}%)`
						);
					}),
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						size: 7,
						color: poroRows.map((r) => {
							const ae = getAbsErrPhi(r) ?? 0;
							return ae <= 0.02 ? '#16A34A' : ae <= 0.04 ? '#D97706' : '#DC2626';
						}),
						line: { color: '#0F172A', width: 0.8 }
					}
				});

				pushCoreFlagHalos(
					poroRows,
					(r) => r.CPORE!,
					(r) => getPhi(r)!,
					xAxis,
					yAxis
				);

				return [minP, maxP] as const;
			};

			const buildPermParityTraces = (xAxis: string, yAxis: string) => {
				const [minExp, maxExp] = computePermAxisExponents(
					permRows.map((r) => r.CPERM!),
					permRows.map((r) => r.PERM!)
				);
				const minVal = Math.pow(10, minExp);
				const maxVal = Math.pow(10, maxExp);

				const stemX: (number | null)[] = [];
				const stemY: (number | null)[] = [];
				for (const r of permRows) {
					stemX.push(r.CPERM!, r.CPERM!, null);
					stemY.push(r.CPERM!, r.PERM!, null);
				}
				if (stemX.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'K Residual',
						x: stemX,
						y: stemY,
						xaxis: xAxis,
						yaxis: yAxis,
						showlegend: false,
						hoverinfo: 'skip',
						line: { color: 'rgba(100, 116, 139, 0.45)', width: 1.2 }
					});
				}

				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: xAxis === 'x' ? '1:1 Parity' : '1:1 K Parity',
					showlegend: xAxis === 'x',
					x: [minVal, maxVal],
					y: [minVal, maxVal],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#0F172A', width: 1.6 }
				});
				const halfDecFactor = Math.pow(10, 0.5);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '±0.5 dec (×3.16)',
					x: [minVal, maxVal, null, minVal, maxVal],
					y: [
						minVal * halfDecFactor,
						maxVal * halfDecFactor,
						null,
						minVal / halfDecFactor,
						maxVal / halfDecFactor
					],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#94A3B8', width: 1.1, dash: 'dash' },
					hoverinfo: 'skip'
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '±1.0 dec (×10)',
					x: [minVal, maxVal, null, minVal, maxVal],
					y: [minVal * 10, maxVal * 10, null, minVal / 10, maxVal / 10],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#CBD5E1', width: 1.0, dash: 'dot' },
					hoverinfo: 'skip'
				});

				if (cc.perm.count > 1) {
					const y0 = Math.pow(10, cc.perm.slope * minExp + cc.perm.intercept);
					const y1 = Math.pow(10, cc.perm.slope * maxExp + cc.perm.intercept);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `K Fit (slope=${cc.perm.slope.toFixed(2)})`,
						x: [minVal, maxVal],
						y: [y0, y1],
						xaxis: xAxis,
						yaxis: yAxis,
						line: { color: '#7C3AED', width: 1.8, dash: 'dot' }
					});
				}

				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'PERM vs CPERM',
					x: permRows.map((r) => r.CPERM!),
					y: permRows.map((r) => r.PERM!),
					xaxis: xAxis,
					yaxis: yAxis,
					customdata: permRows.map((r) => r.logIndex),
					text: permRows.map(
						(r) =>
							`${r.SAMPLE} @ ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})${coreFlagSuffix(r.logIndex)}<br>` +
							`CPERM: ${fmtNum(r.CPERM, 2)} mD | PERM: ${fmtNum(r.PERM, 2)} mD<br>` +
							`log10 Error: ${r.LOG10_ERR_PERM! >= 0 ? '+' : ''}${fmtNum(r.LOG10_ERR_PERM, 3)} dec (${fmtNum(r.FACTOR_PERM, 2)}×)`
					),
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						size: 7,
						symbol: 'diamond',
						color: permRows.map((r) => {
							const ae = r.ABS_LOG10_ERR_PERM ?? 0;
							return ae <= 0.5 ? '#16A34A' : ae <= 1.0 ? '#D97706' : '#DC2626';
						}),
						line: { color: '#0F172A', width: 0.8 }
					}
				});

				pushCoreFlagHalos(
					permRows,
					(r) => r.CPERM!,
					(r) => r.PERM!,
					xAxis,
					yAxis
				);

				return [minExp, maxExp] as const;
			};

			const buildPoroDepthErrorTraces = (xAxis: string, yAxis: string) => {
				const stemX: (number | null)[] = [];
				const stemY: (number | null)[] = [];
				for (const r of poroRows) {
					const rd = toDispDepth(r.DEPTH);
					stemX.push(0, getErrPhi(r)!, null);
					stemY.push(rd, rd, null);
				}
				if (stemX.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'ΔΦ Stem',
						x: stemX,
						y: stemY,
						xaxis: xAxis,
						yaxis: yAxis,
						showlegend: false,
						hoverinfo: 'skip',
						line: { color: 'rgba(37, 99, 235, 0.45)', width: 1.4 }
					});
				}
				if (poroRows.length > 0) {
					const minD = toDispDepth(Math.min(...poroRows.map((r) => r.DEPTH)));
					const maxD = toDispDepth(Math.max(...poroRows.map((r) => r.DEPTH)));
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Zero Error',
						showlegend: false,
						x: [0, 0],
						y: [minD, maxD],
						xaxis: xAxis,
						yaxis: yAxis,
						hoverinfo: 'skip',
						line: { color: '#0F172A', width: 1.3 }
					});
					if (cc.poro.rmse !== null) {
						const rm = cc.poro.rmse;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `±RMSE (±${fmtNum(rm, 3)})`,
							x: [rm, rm, null, -rm, -rm],
							y: [minD, maxD, null, minD, maxD],
							xaxis: xAxis,
							yaxis: yAxis,
							hoverinfo: 'skip',
							line: { color: '#DC2626', width: 1.1, dash: 'dash' }
						});
					}
				}
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Δ${activePoro} (${activePoro}−CPORE)`,
					x: poroRows.map((r) => getErrPhi(r)!),
					y: poroRows.map((r) => toDispDepth(r.DEPTH)),
					xaxis: xAxis,
					yaxis: yAxis,
					customdata: poroRows.map((r) => r.logIndex),
					text: poroRows.map((r) => {
						const phi = getPhi(r);
						const err = getErrPhi(r)!;
						const rel = getRelErrPhi(r);
						return (
							`${r.SAMPLE} @ ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})<br>` +
							`${activePoro}: ${fmtNum(phi, 4)} | CPORE: ${fmtNum(r.CPORE, 4)} v/v<br>` +
							`Δ${activePoro}: ${err >= 0 ? '+' : ''}${fmtNum(err, 4)} v/v (${fmtNum(rel, 1)}%)`
						);
					}),
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						size: 6.5,
						color: poroRows.map((r) => {
							const ae = getAbsErrPhi(r) ?? 0;
							return ae <= 0.02 ? '#16A34A' : ae <= 0.04 ? '#D97706' : '#DC2626';
						}),
						line: { color: '#0F172A', width: 0.7 }
					}
				});
			};

			const buildPermDepthErrorTraces = (xAxis: string, yAxis: string) => {
				const stemX: (number | null)[] = [];
				const stemY: (number | null)[] = [];
				for (const r of permRows) {
					const rd = toDispDepth(r.DEPTH);
					stemX.push(0, r.LOG10_ERR_PERM!, null);
					stemY.push(rd, rd, null);
				}
				if (stemX.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'ΔlogK Stem',
						x: stemX,
						y: stemY,
						xaxis: xAxis,
						yaxis: yAxis,
						showlegend: false,
						hoverinfo: 'skip',
						line: { color: 'rgba(124, 58, 237, 0.45)', width: 1.4 }
					});
				}
				if (permRows.length > 0) {
					const minD = toDispDepth(Math.min(...permRows.map((r) => r.DEPTH)));
					const maxD = toDispDepth(Math.max(...permRows.map((r) => r.DEPTH)));
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Zero Error',
						showlegend: false,
						x: [0, 0],
						y: [minD, maxD],
						xaxis: xAxis,
						yaxis: yAxis,
						hoverinfo: 'skip',
						line: { color: '#0F172A', width: 1.3 }
					});
					if (cc.perm.log10_rmse !== null) {
						const rm = cc.perm.log10_rmse;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `±log10 RMSE (±${fmtNum(rm, 2)})`,
							x: [rm, rm, null, -rm, -rm],
							y: [minD, maxD, null, minD, maxD],
							xaxis: xAxis,
							yaxis: yAxis,
							hoverinfo: 'skip',
							line: { color: '#DC2626', width: 1.1, dash: 'dash' }
						});
					}
				}
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'Δlog10(PERM/CPERM)',
					x: permRows.map((r) => r.LOG10_ERR_PERM!),
					y: permRows.map((r) => toDispDepth(r.DEPTH)),
					xaxis: xAxis,
					yaxis: yAxis,
					customdata: permRows.map((r) => r.logIndex),
					text: permRows.map(
						(r) =>
							`${r.SAMPLE} @ ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})<br>` +
							`PERM: ${fmtNum(r.PERM, 2)} | CPERM: ${fmtNum(r.CPERM, 2)} mD<br>` +
							`Δlog10(K): ${r.LOG10_ERR_PERM! >= 0 ? '+' : ''}${fmtNum(r.LOG10_ERR_PERM, 3)} dec (${fmtNum(r.FACTOR_PERM, 2)}×)`
					),
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						size: 6.5,
						symbol: 'diamond',
						color: permRows.map((r) => {
							const ae = r.ABS_LOG10_ERR_PERM ?? 0;
							return ae <= 0.5 ? '#16A34A' : ae <= 1.0 ? '#D97706' : '#DC2626';
						}),
						line: { color: '#0F172A', width: 0.7 }
					}
				});
			};

			if (subView === 'dual') {
				const [poroMin, poroMax] = buildPoroParityTraces('x', 'y');
				const [minExp, maxExp] = buildPermParityTraces('x2', 'y2');

				baseLayout.xaxis.domain = [0, 0.45];
				baseLayout.xaxis.title = { text: 'Core Porosity CPORE (v/v)' };
				baseLayout.xaxis.range = [poroMin, poroMax];
				baseLayout.yaxis.title = { text: `Estimated ${activePoro} (v/v)` };
				baseLayout.yaxis.range = [poroMin, poroMax];

				baseLayout.xaxis2 = {
					...baseLayout.xaxis,
					domain: [0.55, 1.0],
					anchor: 'y2',
					type: 'log',
					range: [minExp, maxExp],
					title: { text: 'Core Perm CPERM (mD)' }
				};
				baseLayout.yaxis2 = {
					...baseLayout.yaxis,
					anchor: 'x2',
					type: 'log',
					range: [minExp, maxExp],
					title: { text: 'Estimated PERM (mD)' }
				};
			} else if (subView === 'poro') {
				const [poroMin, poroMax] = buildPoroParityTraces('x', 'y');
				buildPoroDepthErrorTraces('x2', 'y2');

				baseLayout.dragmode = 'pan';
				baseLayout.xaxis.domain = [0, 0.48];
				baseLayout.xaxis.title = { text: 'Core Porosity CPORE (v/v)' };
				baseLayout.xaxis.range = [poroMin, poroMax];
				baseLayout.yaxis.title = { text: `Estimated ${activePoro} (v/v)` };
				baseLayout.yaxis.range = [poroMin, poroMax];

				baseLayout.xaxis2 = {
					...baseLayout.xaxis,
					domain: [0.58, 1.0],
					anchor: 'y2',
					fixedrange: true,
					zeroline: true,
					zerolinecolor: '#0F172A',
					title: { text: `Δ${activePoro} = ${activePoro} − CPORE (v/v)` }
				};
				baseLayout.yaxis2 = {
					...baseLayout.yaxis,
					anchor: 'x2',
					fixedrange: false,
					autorange: 'reversed',
					title: { text: `Depth (${dUnit})` }
				};
			} else if (subView === 'perm') {
				const [minExp, maxExp] = buildPermParityTraces('x', 'y');
				buildPermDepthErrorTraces('x2', 'y2');

				baseLayout.dragmode = 'pan';
				baseLayout.xaxis.domain = [0, 0.48];
				baseLayout.xaxis.type = 'log';
				baseLayout.xaxis.range = [minExp, maxExp];
				baseLayout.xaxis.title = { text: 'Core Perm CPERM (mD)' };
				baseLayout.yaxis.type = 'log';
				baseLayout.yaxis.range = [minExp, maxExp];
				baseLayout.yaxis.title = { text: 'Estimated PERM (mD)' };

				baseLayout.xaxis2 = {
					...baseLayout.xaxis,
					domain: [0.58, 1.0],
					anchor: 'y2',
					type: 'linear',
					range: undefined,
					fixedrange: true,
					zeroline: true,
					zerolinecolor: '#0F172A',
					title: { text: 'Δlog10(K) = log10(PERM/CPERM) (dec)' }
				};
				baseLayout.yaxis2 = {
					...baseLayout.yaxis,
					anchor: 'x2',
					type: 'linear',
					range: undefined,
					fixedrange: false,
					autorange: 'reversed',
					title: { text: `Depth (${dUnit})` }
				};
			} else {
				buildPoroDepthErrorTraces('x', 'y');
				buildPermDepthErrorTraces('x2', 'y2');

				baseLayout.dragmode = 'pan';
				baseLayout.xaxis.domain = [0, 0.45];
				baseLayout.xaxis.fixedrange = true;
				baseLayout.xaxis.zeroline = true;
				baseLayout.xaxis.zerolinecolor = '#0F172A';
				baseLayout.xaxis.title = { text: `Δ${activePoro} = ${activePoro} − CPORE (v/v)` };
				baseLayout.yaxis.fixedrange = false;
				baseLayout.yaxis.autorange = 'reversed';
				baseLayout.yaxis.title = { text: `Depth (${dUnit})` };

				baseLayout.xaxis2 = {
					...baseLayout.xaxis,
					domain: [0.55, 1.0],
					anchor: 'y2',
					fixedrange: true,
					zeroline: true,
					zerolinecolor: '#0F172A',
					title: { text: 'Δlog10(K) = log10(PERM/CPERM) (dec)' }
				};
				baseLayout.yaxis2 = {
					...baseLayout.yaxis,
					anchor: 'x2',
					matches: 'y',
					fixedrange: false,
					autorange: 'reversed',
					title: { text: `Depth (${dUnit})` }
				};
			}

			// Keep legend cleanly below subplots so it never overlaps Plotly's top-right modebar
			baseLayout.margin = { l: 54, r: 16, t: 24, b: 82 };
			baseLayout.legend = {
				orientation: 'h',
				x: 0,
				y: -0.2,
				xanchor: 'left',
				yanchor: 'top',
				font: { family: 'Inter', size: 10, color: '#334155' }
			};

			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'vsh-qc') {
			const vc = wellData.vshComparison;
			const subView = workbench.vshQcView;
			const lp = workbench.lithoParams;
			const { clean: gammaClean, shale: gammaShale } = gammaEndpoints(lp);
			const sourceLabel = gammaLabel(lp);
			const allRows = vc.rows;
			const sandRows = allRows.filter((r) => r.REGIME === 'clean_sand');
			const shaleRows = allRows.filter((r) => r.REGIME === 'clean_shale');
			const transRows = allRows.filter((r) => r.REGIME === 'transition');
			const exclRows = allRows.filter((r) => r.REGIME === 'excluded');
			const coalExclRows = exclRows.filter((r) => r.REGIME_LABEL.startsWith('Coal'));
			const badholeExclRows = exclRows.filter((r) => r.REGIME_LABEL.startsWith('Badhole'));
			const hcExclRows = exclRows.filter(
				(r) => !r.REGIME_LABEL.startsWith('Coal') && !r.REGIME_LABEL.startsWith('Badhole')
			);

			const buildVshParityTraces = (xAxis: string, yAxis: string) => {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '1:1 Parity',
					x: [0, 1],
					y: [0, 1],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#0F172A', width: 1.6 }
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: '±0.10 v/v',
					x: [0, 0.9, null, 0.1, 1.0],
					y: [0.1, 1.0, null, 0.0, 0.9],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#94A348', width: 1.1, dash: 'dash' },
					hoverinfo: 'skip'
				});

				if (vc.activeRows.length > 1) {
					const y0 = vc.active.intercept;
					const y1 = vc.active.slope + vc.active.intercept;
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Fit (${vc.active.slope.toFixed(2)}x${vc.active.intercept >= 0 ? '+' : ''}${vc.active.intercept.toFixed(2)})`,
						x: [0, 1],
						y: [y0, y1],
						xaxis: xAxis,
						yaxis: yAxis,
						line: { color: '#2563EB', width: 1.8, dash: 'dot' }
					});
				}

				const groups: Array<{
					name: string;
					legendgroup: string;
					rows: typeof allRows;
					marker: Record<string, any>;
				}> = [
					{
						name: 'Silty / Transition',
						legendgroup: 'vsh-trans',
						rows: transRows,
						marker: { size: 5, symbol: 'circle', color: '#64748B', opacity: 0.45 }
					},
					{
						name: `HC Sand (Excluded, ${hcExclRows.length})`,
						legendgroup: 'vsh-hc-excl',
						rows: hcExclRows,
						marker: { size: 4.5, symbol: 'x', color: '#94A3B8', opacity: 0.55 }
					},
					{
						name: `Badhole Flagged (${badholeExclRows.length})`,
						legendgroup: 'vsh-badhole',
						rows: badholeExclRows,
						marker: { ...BADHOLE_MARKER }
					},
					{
						name: `Coal Flagged (${coalExclRows.length})`,
						legendgroup: 'vsh-coal',
						rows: coalExclRows,
						marker: { ...COAL_MARKER }
					},
					{
						name: 'Clean Water Sand',
						legendgroup: 'vsh-sand',
						rows: sandRows,
						marker: { size: 6.5, symbol: 'diamond', color: '#D97706', opacity: 0.88 }
					},
					{
						name: 'Clean Shale',
						legendgroup: 'vsh-shale',
						rows: shaleRows,
						marker: { size: 6.5, symbol: 'circle', color: '#059669', opacity: 0.88 }
					}
				];

				for (const g of groups) {
					if (g.rows.length === 0) continue;
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: g.name,
						legendgroup: g.legendgroup,
						showlegend: xAxis === 'x',
						x: g.rows.map((r) => r.VSH_DN),
						y: g.rows.map((r) => r.VSH_GR),
						xaxis: xAxis,
						yaxis: yAxis,
						customdata: g.rows.map((r) => r.logIndex),
						text: g.rows.map(
							(r) =>
								`Depth: ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE}) · ${r.REGIME_LABEL}<br>` +
								`${sourceLabel}: ${fmtNum(r.GR, 1)} gAPI | VSH_DN: ${fmtNum(r.VSH_DN, 3)} | VSH_GR: ${fmtNum(r.VSH_GR, 3)}<br>` +
								`ΔVsh (GR−DN): ${r.ERR_VSH >= 0 ? '+' : ''}${fmtNum(r.ERR_VSH, 3)} v/v`
						),
						hovertemplate: '%{text}<extra></extra>',
						marker: g.marker
					});
				}
				const coreRows = allRows.filter((r) => r.CORE_VCLAY !== null);
				if (coreRows.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Core XRD (${vc.coreParity.curveName ?? 'Core'}, n=${coreRows.length})`,
						legendgroup: 'vsh-core-xrd',
						showlegend: xAxis === 'x',
						x: coreRows.map((r) => r.CORE_VCLAY),
						y: coreRows.map((r) => r.VSH_GR),
						xaxis: xAxis,
						yaxis: yAxis,
						customdata: coreRows.map((r) => r.logIndex),
						text: coreRows.map(
							(r) =>
								`Depth: ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})<br>` +
								`Core Clay: ${fmtNum(r.CORE_VCLAY, 3)} | VSH_GR: ${fmtNum(r.VSH_GR, 3)}`
						),
						hovertemplate: '%{text}<extra></extra>',
						marker: {
							size: 8.5,
							symbol: 'star',
							color: '#7C3AED',
							line: { color: '#FFFFFF', width: 1 }
						}
					});
				}
			};

			const buildGrCalibrationTraces = (xAxis: string, yAxis: string) => {
				const maxGr = Math.max(
					sourceLabel === 'GR' ? 180 : 1,
					sourceLabel === 'GR' ? gammaShale + 25 : gammaShale * 1.15,
					allRows.reduce((max, row) => Math.max(max, row.GR), 0)
				);

				const grGroups: Array<{
					name: string;
					legendgroup: string;
					rows: typeof allRows;
					marker: Record<string, any>;
				}> = [
					{
						name: 'Silty / Transition',
						legendgroup: 'vsh-trans',
						rows: transRows,
						marker: { size: 5, symbol: 'circle', color: '#64748B', opacity: 0.45 }
					},
					{
						name: `HC Sand (Excluded, ${hcExclRows.length})`,
						legendgroup: 'vsh-hc-excl',
						rows: hcExclRows,
						marker: { size: 4.5, symbol: 'x', color: '#94A3B8', opacity: 0.55 }
					},
					{
						name: `Badhole Flagged (${badholeExclRows.length})`,
						legendgroup: 'vsh-badhole',
						rows: badholeExclRows,
						marker: { ...BADHOLE_MARKER }
					},
					{
						name: `Coal Flagged (${coalExclRows.length})`,
						legendgroup: 'vsh-coal',
						rows: coalExclRows,
						marker: { ...COAL_MARKER }
					},
					{
						name: 'Clean Water Sand',
						legendgroup: 'vsh-sand',
						rows: sandRows,
						marker: { size: 6.5, symbol: 'diamond', color: '#D97706', opacity: 0.88 }
					},
					{
						name: 'Clean Shale',
						legendgroup: 'vsh-shale',
						rows: shaleRows,
						marker: { size: 6.5, symbol: 'circle', color: '#059669', opacity: 0.88 }
					}
				];

				for (const g of grGroups) {
					if (g.rows.length === 0) continue;
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: g.name,
						legendgroup: g.legendgroup,
						showlegend: xAxis === 'x',
						x: g.rows.map((r) => r.GR),
						y: g.rows.map((r) => r.VSH_DN),
						xaxis: xAxis,
						yaxis: yAxis,
						customdata: g.rows.map((r) => r.logIndex),
						text: g.rows.map(
							(r) =>
								`Depth: ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE}) · ${r.REGIME_LABEL}<br>` +
								`${sourceLabel}: ${fmtNum(r.GR, 1)} gAPI | VSH_DN: ${fmtNum(r.VSH_DN, 3)} | VSH_GR: ${fmtNum(r.VSH_GR, 3)}`
						),
						hovertemplate: '%{text}<extra></extra>',
						marker: g.marker
					});
				}

				// Reference nonlinear transform curves (faint dashed) so curvature is visible against data
				const activeTr = lp.vshGrTransform ?? 'linear';
				const rhoSh = Number.isFinite(lp.vshGrRhoShale) ? lp.vshGrRhoShale : 2.65;
				const medRhob =
					allRows.length > 0
						? allRows.reduce((acc, r) => acc + r.RHOB, 0) / allRows.length
						: 2.45;
				const sampleTransformCurve = (tr: string) => {
					const xs: number[] = [0];
					const ys: number[] = [0];
					const steps = 40;
					for (let s = 0; s <= steps; s++) {
						const igr = s / steps;
						const grVal = gammaClean + igr * (gammaShale - gammaClean);
						xs.push(grVal);
						ys.push(applyVshGrTransform(igr, tr, medRhob, rhoSh));
					}
					xs.push(maxGr);
					ys.push(1);
					return { xs, ys };
				};

				const refStyles: Record<string, { color: string; dash: string }> = {
					linear: { color: 'rgba(100, 116, 139, 0.55)', dash: 'dot' },
					larionov_tertiary: { color: 'rgba(217, 119, 6, 0.55)', dash: 'dash' },
					larionov_older: { color: 'rgba(5, 150, 105, 0.55)', dash: 'dashdot' },
					clavier: { color: 'rgba(124, 58, 237, 0.55)', dash: 'longdash' },
					steiber: { color: 'rgba(220, 38, 38, 0.5)', dash: 'dot' }
				};
				for (const opt of VSH_GR_TRANSFORM_OPTIONS) {
					if (opt.value === activeTr || opt.value === 'density_ratio') continue;
					const style = refStyles[opt.value];
					if (!style) continue;
					const { xs, ys } = sampleTransformCurve(opt.value);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${opt.shortLabel} (ref)`,
						x: xs,
						y: ys,
						xaxis: xAxis,
						yaxis: yAxis,
						line: { color: style.color, width: 1.3, dash: style.dash },
						hoverinfo: 'name'
					});
				}

				const activeCurve = sampleTransformCurve(activeTr);
				const activeTrLabel =
					VSH_GR_TRANSFORM_OPTIONS.find((o) => o.value === activeTr)?.shortLabel ?? 'Linear';
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Active: ${activeTrLabel}`,
					x: activeCurve.xs,
					y: activeCurve.ys,
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#2563EB', width: 2.6 }
				});

				const coreGrRows = allRows.filter((r) => r.CORE_VCLAY !== null);
				if (coreGrRows.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Core XRD (${vc.coreParity.curveName ?? 'Core'})`,
						showlegend: xAxis === 'x',
						x: coreGrRows.map((r) => r.GR),
						y: coreGrRows.map((r) => r.CORE_VCLAY),
						xaxis: xAxis,
						yaxis: yAxis,
						customdata: coreGrRows.map((r) => r.logIndex),
						text: coreGrRows.map(
							(r) =>
								`Depth: ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit}<br>${sourceLabel}: ${fmtNum(r.GR, 1)} gAPI | Core Clay: ${fmtNum(r.CORE_VCLAY, 3)}`
						),
						hovertemplate: '%{text}<extra></extra>',
						marker: {
							size: 8.5,
							symbol: 'star',
							color: '#7C3AED',
							line: { color: '#FFFFFF', width: 1 }
						}
					});
				}

				traces.push({
					type: 'scatter',
					mode: 'markers+text',
					name: `${sourceLabel} Endpoints`,
					x: [gammaClean, gammaShale],
					y: [0, 1],
					xaxis: xAxis,
					yaxis: yAxis,
					text: [
						`${sourceLabel} Clean (${gammaClean.toFixed(0)})`,
						`${sourceLabel} Shale (${gammaShale.toFixed(0)})`
					],
					textposition: ['top right', 'bottom left'],
					textfont: { family: 'Inter', size: 10, color: '#1E3A8A' },
					marker: {
						size: 9.5,
						symbol: 'diamond',
						color: ['#D97706', '#059669'],
						line: { color: '#FFFFFF', width: 1.5 }
					}
				});

				return maxGr;
			};

			const buildVshDepthOverlayTraces = (xAxis: string, yAxis: string) => {
				const lineY: (number | null)[] = [];
				const vshDnLineX: (number | null)[] = [];
				const vshGrLineX: (number | null)[] = [];
				const lineCustom: (number | null)[] = [];

				const fillY: number[] = [];
				const vshDnFillX: number[] = [];
				const vshGrFillX: number[] = [];

				for (let i = 0; i < allRows.length; i++) {
					const r = allRows[i];
					const prev = i > 0 ? allRows[i - 1] : null;
					const next = i + 1 < allRows.length ? allRows[i + 1] : null;
					const isGapBefore =
						prev !== null &&
						(r.logIndex !== prev.logIndex + 1 || Math.abs(r.DEPTH - prev.DEPTH) > 1.5);
					const isGapAfter =
						next !== null &&
						(next.logIndex !== r.logIndex + 1 || Math.abs(next.DEPTH - r.DEPTH) > 1.5);

					if (isGapBefore) {
						lineY.push(null);
						vshDnLineX.push(null);
						vshGrLineX.push(null);
						lineCustom.push(null);
					}
					const rd = toDispDepth(r.DEPTH);
					lineY.push(rd);
					vshDnLineX.push(r.VSH_DN);
					vshGrLineX.push(r.VSH_GR);
					lineCustom.push(r.logIndex);

					if (i === 0 || isGapBefore) {
						fillY.push(rd);
						vshDnFillX.push(r.VSH_DN);
						vshGrFillX.push(r.VSH_DN);
					}
					fillY.push(rd);
					vshDnFillX.push(r.VSH_DN);
					vshGrFillX.push(r.VSH_GR);
					if (i === allRows.length - 1 || isGapAfter) {
						fillY.push(rd);
						vshDnFillX.push(r.VSH_DN);
						vshGrFillX.push(r.VSH_DN);
					}
				}

				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'VSH_DN_FILL_BASE',
					x: vshDnFillX,
					y: fillY,
					xaxis: xAxis,
					yaxis: yAxis,
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'VSH_GR_FILL',
					x: vshGrFillX,
					y: fillY,
					xaxis: xAxis,
					yaxis: yAxis,
					fill: 'tonextx',
					fillcolor: 'rgba(37, 99, 235, 0.14)',
					line: { width: 0, color: 'rgba(0,0,0,0)' },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'VSH_DN (Neutron-Density)',
					x: vshDnLineX,
					y: lineY,
					xaxis: xAxis,
					yaxis: yAxis,
					customdata: lineCustom,
					line: { color: '#0F172A', width: 1.5 },
					hovertemplate: `Depth: %{y:.1f}${dUnit}<br>VSH_DN: %{x:.3f}<extra></extra>`
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `VSH_GR (Calibrated ${sourceLabel})`,
					x: vshGrLineX,
					y: lineY,
					xaxis: xAxis,
					yaxis: yAxis,
					customdata: lineCustom,
					line: { color: '#16A34A', width: 1.5 },
					hovertemplate: `Depth: %{y:.1f}${dUnit}<br>VSH_GR: %{x:.3f}<extra></extra>`
				});
			};

			const buildVshDepthResidualTraces = (xAxis: string, yAxis: string) => {
				const activePts = vc.activeRows;
				if (allRows.length > 0) {
					const minD = toDispDepth(Math.min(...allRows.map((r) => r.DEPTH)));
					const maxD = toDispDepth(Math.max(...allRows.map((r) => r.DEPTH)));
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Zero Error',
						showlegend: false,
						x: [0, 0],
						y: [minD, maxD],
						xaxis: xAxis,
						yaxis: yAxis,
						hoverinfo: 'skip',
						line: { color: '#0F172A', width: 1.3 }
					});
					if (vc.active.rmse !== null) {
						const rm = vc.active.rmse;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `±RMSE (±${fmtNum(rm, 3)})`,
							x: [rm, rm, null, -rm, -rm],
							y: [minD, maxD, null, minD, maxD],
							xaxis: xAxis,
							yaxis: yAxis,
							hoverinfo: 'skip',
							line: { color: '#DC2626', width: 1.1, dash: 'dash' }
						});
					}
				}
				const errLineX: (number | null)[] = [];
				const errLineY: (number | null)[] = [];
				for (let i = 0; i < allRows.length; i++) {
					const r = allRows[i];
					const prev = i > 0 ? allRows[i - 1] : null;
					if (
						prev !== null &&
						(r.logIndex !== prev.logIndex + 1 || Math.abs(r.DEPTH - prev.DEPTH) > 1.5)
					) {
						errLineX.push(null);
						errLineY.push(null);
					}
					errLineX.push(r.ERR_VSH);
					errLineY.push(toDispDepth(r.DEPTH));
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'ΔVsh Profile',
					showlegend: false,
					x: errLineX,
					y: errLineY,
					xaxis: xAxis,
					yaxis: yAxis,
					hoverinfo: 'skip',
					line: { color: 'rgba(100, 116, 139, 0.45)', width: 1.1 }
				});
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'ΔVsh (VSH_GR − VSH_DN)',
					x: activePts.map((r) => r.ERR_VSH),
					y: activePts.map((r) => toDispDepth(r.DEPTH)),
					xaxis: xAxis,
					yaxis: yAxis,
					customdata: activePts.map((r) => r.logIndex),
					text: activePts.map(
						(r) =>
							`Depth: ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE}) · ${r.REGIME_LABEL}<br>` +
							`VSH_GR: ${fmtNum(r.VSH_GR, 3)} | VSH_DN: ${fmtNum(r.VSH_DN, 3)}<br>` +
							`ΔVsh: ${r.ERR_VSH >= 0 ? '+' : ''}${fmtNum(r.ERR_VSH, 3)} v/v`
					),
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						size: 5.5,
						color: activePts.map((r) =>
							r.ABS_ERR_VSH <= 0.05
								? '#16A34A'
								: r.ABS_ERR_VSH <= 0.1
									? '#D97706'
									: '#DC2626'
						)
					}
				});
			};

			if (subView === 'dual') {
				buildVshParityTraces('x', 'y');
				buildVshDepthOverlayTraces('x2', 'y2');

				baseLayout.xaxis.domain = [0, 0.47];
				baseLayout.xaxis.range = [-0.03, 1.03];
				baseLayout.dragmode = 'pan';
				baseLayout.xaxis.title = { text: 'VSH_DN (Density-Neutron, v/v)' };
				baseLayout.yaxis.range = [-0.03, 1.03];
				baseLayout.yaxis.title = { text: 'VSH_GR (Gamma Ray, v/v)' };

				baseLayout.xaxis2 = {
					...baseLayout.xaxis,
					domain: [0.57, 1.0],
					anchor: 'y2',
					range: [0, 1],
					fixedrange: true,
					title: { text: 'VSH_DN vs. VSH_GR (v/v)' }
				};
				baseLayout.yaxis2 = {
					...baseLayout.yaxis,
					anchor: 'x2',
					range: undefined,
					fixedrange: false,
					autorange: 'reversed',
					title: { text: `Depth (${dUnit})` }
				};
			} else if (subView === 'gr-fit') {
				const maxGr = buildGrCalibrationTraces('x', 'y');
				buildVshParityTraces('x2', 'y2');

				baseLayout.xaxis.domain = [0, 0.47];
				baseLayout.xaxis.range = [0, Number((maxGr * 1.05).toFixed(0))];
				baseLayout.xaxis.title = { text: `${sourceLabel} (gAPI)` };
				baseLayout.yaxis.range = [-0.03, 1.05];
				baseLayout.yaxis.title = { text: 'VSH_DN & Calibration Curve (v/v)' };

				baseLayout.xaxis2 = {
					...baseLayout.xaxis,
					domain: [0.57, 1.0],
					anchor: 'y2',
					range: [-0.03, 1.03],
					title: { text: 'VSH_DN (v/v)' }
				};
				baseLayout.yaxis2 = {
					...baseLayout.yaxis,
					anchor: 'x2',
					range: [-0.03, 1.03],
					title: { text: 'VSH_GR (v/v)' }
				};
			} else if (subView === 'histogram') {
				const goodGr = allRows
					.filter((r) => r.REGIME !== 'excluded')
					.map((r) => r.GR)
					.filter(Number.isFinite)
					.sort((a, b) => a - b);
				const maxGrHist = Math.max(
					sourceLabel === 'GR' ? 180 : 1,
					gammaShale + 25,
					goodGr.length ? goodGr[goodGr.length - 1] * 1.05 : 150
				);
				const pct = (f: number) => {
					if (!goodGr.length) return Number.NaN;
					const idx = (goodGr.length - 1) * f;
					const lo = Math.floor(idx);
					return goodGr[lo] + (goodGr[Math.ceil(idx)] - goodGr[lo]) * (idx - lo);
				};
				const p5 = pct(0.05);
				const p95 = pct(0.95);

				traces.push({
					type: 'histogram',
					name: `Good-Hole ${sourceLabel} (n=${goodGr.length})`,
					x: goodGr,
					nbinsx: 32,
					xaxis: 'x',
					yaxis: 'y',
					marker: { color: 'rgba(37, 99, 235, 0.55)', line: { color: '#1D4ED8', width: 0.7 } }
				});

				const cdfY = goodGr.map((_, i) =>
					goodGr.length > 1 ? (i / (goodGr.length - 1)) * 100 : 50
				);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Empirical CDF',
					x: goodGr,
					y: cdfY,
					xaxis: 'x2',
					yaxis: 'y2',
					line: { color: '#2563EB', width: 2.0 },
					hovertemplate: `${sourceLabel}: %{x:.1f} gAPI<br>Percentile: %{y:.1f}%<extra></extra>`
				});

				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${sourceLabel} Clean (${gammaClean.toFixed(1)})`,
					x: [gammaClean, gammaClean],
					y: [0, 100],
					xaxis: 'x2',
					yaxis: 'y2',
					line: { color: '#D97706', width: 2.0, dash: 'dash' }
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${sourceLabel} Shale (${gammaShale.toFixed(1)})`,
					x: [gammaShale, gammaShale],
					y: [0, 100],
					xaxis: 'x2',
					yaxis: 'y2',
					line: { color: '#059669', width: 2.0, dash: 'dash' }
				});
				if (Number.isFinite(p5) && Number.isFinite(p95)) {
					traces.push({
						type: 'scatter',
						mode: 'markers+text',
						name: 'P5 / P95 (Good-Hole)',
						x: [p5, p95],
						y: [5, 95],
						xaxis: 'x2',
						yaxis: 'y2',
						text: [`P5: ${p5.toFixed(1)}`, `P95: ${p95.toFixed(1)}`],
						textposition: ['top right', 'bottom left'],
						textfont: { family: 'Inter', size: 10, color: '#334155' },
						marker: { size: 7.5, symbol: 'diamond', color: ['#D97706', '#059669'] }
					});
				}

				baseLayout.xaxis.domain = [0, 0.47];
				baseLayout.xaxis.range = [0, Number(maxGrHist.toFixed(0))];
				baseLayout.xaxis.title = { text: `${sourceLabel} Good-Hole Distribution (gAPI)` };
				baseLayout.yaxis.title = { text: 'Sample Count' };

				baseLayout.xaxis2 = {
					...baseLayout.xaxis,
					domain: [0.57, 1.0],
					anchor: 'y2',
					range: [0, Number(maxGrHist.toFixed(0))],
					title: { text: `${sourceLabel} (gAPI)` }
				};
				baseLayout.yaxis2 = {
					...baseLayout.yaxis,
					anchor: 'x2',
					range: [0, 102],
					title: { text: 'Cumulative Frequency (%)' }
				};
				baseLayout.shapes = [
					...(baseLayout.shapes ?? []),
					{
						type: 'line',
						xref: 'x',
						yref: 'paper',
						x0: gammaClean,
						x1: gammaClean,
						y0: 0,
						y1: 1,
						line: { color: '#D97706', width: 2, dash: 'dash' }
					},
					{
						type: 'line',
						xref: 'x',
						yref: 'paper',
						x0: gammaShale,
						x1: gammaShale,
						y0: 0,
						y1: 1,
						line: { color: '#059669', width: 2, dash: 'dash' }
					}
				];
			} else {
				buildVshDepthOverlayTraces('x', 'y');
				buildVshDepthResidualTraces('x2', 'y2');

				baseLayout.dragmode = 'pan';
				baseLayout.xaxis.domain = [0, 0.46];
				baseLayout.xaxis.range = [0, 1];
				baseLayout.xaxis.fixedrange = true;
				baseLayout.xaxis.title = { text: 'VSH_DN vs. VSH_GR (v/v)' };
				baseLayout.yaxis.fixedrange = false;
				baseLayout.yaxis.autorange = 'reversed';
				baseLayout.yaxis.title = { text: `Depth (${dUnit})` };

				baseLayout.xaxis2 = {
					...baseLayout.xaxis,
					domain: [0.56, 1.0],
					anchor: 'y2',
					range: [-0.45, 0.45],
					fixedrange: true,
					zeroline: true,
					zerolinecolor: '#0F172A',
					title: { text: 'ΔVsh = VSH_GR − VSH_DN (v/v)' }
				};
				baseLayout.yaxis2 = {
					...baseLayout.yaxis,
					anchor: 'x2',
					matches: 'y',
					fixedrange: false,
					autorange: 'reversed',
					title: { text: `Depth (${dUnit})` }
				};
			}

			return { traces, layout: baseLayout };
		}

		if (
			effectiveMode === 'relperm' ||
			(effectiveMode === 'swirr-fit' && workbench.swirrCrossplotTab === 'relperm')
		) {
			const sr = workbench.scalResult;
			const sp = workbench.scalParams;
			const viewFs = projectData.relpermFluidSystem;
			const isLogY = projectData.relpermPlotScale === 'semilog';
			const isNorm = projectData.relpermPlotSpace === 'normalized';
			const useSlAxis = projectData.relpermGasXAxis === 'sl';

			// --- 3-Phase Oil Rel-Perm Ternary Preview (Stone I / Stone II / Baker) ---
			if (viewFs === 'three_phase') {
				const tp = sr?.threePhase;
				if (tp && tp.sw.length > 0) {
					traces.push({
						type: 'scatterternary',
						mode: 'markers',
						name: `kro (${tp.model.toUpperCase()})`,
						a: tp.so,
						b: tp.sw,
						c: tp.sg,
						marker: {
							size: 8,
							color: tp.kro,
							colorscale: 'Viridis',
							cmin: 0,
							cmax: Math.max(tp.krow_at_swc, 0.1),
							colorbar: { title: { text: 'kro' }, thickness: 12, len: 0.75 },
							line: { width: 0.4, color: 'rgba(15,23,42,0.25)' }
						},
						hovertemplate:
							'So: %{a:.3f}<br>Sw: %{b:.3f}<br>Sg: %{c:.3f}<br>kro: %{marker.color:.4f}<extra>3-Phase</extra>'
					});
					baseLayout.ternary = {
						sum: 1,
						aaxis: { title: { text: 'So (Oil)' }, min: 0, tickformat: '.1f' },
						baxis: { title: { text: 'Sw (Water)' }, min: 0, tickformat: '.1f' },
						caxis: { title: { text: 'Sg (Gas)' }, min: 0, tickformat: '.1f' },
						bgcolor: '#F8FAFC'
					};
					baseLayout.title = {
						text: `3-Phase Oil Rel-Perm (${tp.model.toUpperCase()}) · ${tp.consistent ? 'KROW(Swc)=KROG(0) ✓' : `Δ=${tp.endpoint_delta.toFixed(4)} ⚠`}`,
						font: { size: 12 }
					};
					delete baseLayout.xaxis;
					delete baseLayout.yaxis;
				} else {
					baseLayout.xaxis.title = { text: 'Click "Refresh 3-Phase Contour Grid" to evaluate Stone I / II / Baker' };
					baseLayout.xaxis.range = [0, 1];
					baseLayout.yaxis.range = [0, 1];
				}
				return { traces, layout: baseLayout };
			}

			const fs: 'water_oil' | 'gas_oil' | 'gas_water' = viewFs;
			const fmtLogY = (arr: number[]) =>
				isLogY ? arr.map((v) => (v > 1e-4 ? v : null)) : arr;

			// Build primary phase arrays from backend result (or live client fallback)
			let xVals: number[] = [];
			let xNormVals: number[] = [];
			let y1: number[] = [];
			let y2: number[] = [];
			let fVals: number[] = [];
			let p1Name = 'krw (Water)';
			let p2Name = 'kro (Oil)';
			let fName = 'fw (Fractional Flow)';
			let p1Color = '#2563EB';
			let p2Color = '#16A34A';
			let xTitle = isNorm ? 'Normalized Saturation Swn (frac)' : 'Water Saturation Sw (v/v)';

			if (fs === 'gas_oil') {
				p1Name = 'krg (Gas)';
				p2Name = 'krog (Oil in Gas)';
				fName = 'fg (Gas Fractional Flow)';
				p1Color = '#DC2626';
				p2Color = '#16A34A';
				xTitle = isNorm
					? 'Normalized Gas Saturation Sgn (frac)'
					: useSlAxis
						? 'Total Liquid Saturation Sl = 1 − Sg (v/v)'
						: 'Gas Saturation Sg (v/v)';

				const sgMax = Math.max(0.15, 1 - sp.swirr);
				const sgMaxMob = Math.max(sp.sgc + 0.05, sgMax - sp.sorg);
				const krog0 = projectData.relpermSyncKroEndpoint ? sp.kro_max : sp.krog_max;
				const sg =
					sr?.fluid_system === 'gas_oil' && sr.sg?.length
						? sr.sg
						: Array.from({ length: 41 }, (_, i) => Number(((i / 40) * sgMax).toFixed(4)));
				const sgn =
					sr?.fluid_system === 'gas_oil' && sr.sgn?.length
						? sr.sgn
						: sg.map((g) => Math.min(1, Math.max(0, (g - sp.sgc) / Math.max(1e-6, sgMaxMob - sp.sgc))));
				y1 =
					sr?.fluid_system === 'gas_oil' && sr.krg?.length
						? sr.krg
						: sg.map((g, idx) => (g <= sp.sgc ? 0 : sp.krg_max * Math.pow(sgn[idx], sp.ng)));
				y2 =
					sr?.fluid_system === 'gas_oil' && sr.krog?.length
						? sr.krog
						: sg.map((g) => {
								const so = Math.min(1, Math.max(0, (sgMaxMob - g) / Math.max(1e-6, sgMaxMob)));
								return krog0 * Math.pow(so, sp.nog);
							});
				fVals =
					sr?.fluid_system === 'gas_oil' && sr.fg?.length
						? sr.fg
						: sg.map((_, i) => {
								const mg = y1[i] / Math.max(1e-6, sp.mu_g);
								const mo = y2[i] / Math.max(1e-6, sp.mu_o);
								return mg + mo > 0 ? mg / (mg + mo) : 0;
							});
				xVals = useSlAxis ? sg.map((g) => Number((1 - g).toFixed(4))) : sg;
				xNormVals = sgn;
			} else if (fs === 'gas_water') {
				p1Name = 'krw (Water)';
				p2Name = 'krg (Gas)';
				fName = 'fw (Water Fractional Flow)';
				p1Color = '#2563EB';
				p2Color = '#DC2626';
				xTitle = isNorm ? 'Normalized Water Saturation Swn (frac)' : 'Water Saturation Sw (v/v)';

				const sw =
					sr?.fluid_system === 'gas_water' && sr.sw?.length
						? sr.sw
						: Array.from({ length: 41 }, (_, i) => Number((i / 40).toFixed(3)));
				const se =
					sr?.fluid_system === 'gas_water' && sr.se?.length
						? sr.se
						: sw.map((s) =>
								Math.min(1, Math.max(0, (s - sp.swirr) / Math.max(1e-6, 1 - sp.swirr - sp.sgr)))
							);
				y1 =
					sr?.fluid_system === 'gas_water' && sr.krw?.length
						? sr.krw
						: se.map((e) => sp.krw_max * Math.pow(e, sp.nw));
				y2 =
					sr?.fluid_system === 'gas_water' && sr.krg?.length
						? sr.krg
						: se.map((e) => sp.krg_max * Math.pow(1 - e, sp.ng));
				fVals =
					sr?.fluid_system === 'gas_water' && sr.fw?.length
						? sr.fw
						: sw.map((_, i) => {
								const mw = y1[i] / Math.max(1e-6, sp.mu_w);
								const mg = y2[i] / Math.max(1e-6, sp.mu_g);
								return mw + mg > 0 ? mw / (mw + mg) : 0;
							});
				xVals = sw;
				xNormVals = se;
			} else {
				const sw =
					sr?.fluid_system !== 'gas_oil' && sr?.sw?.length
						? sr.sw
						: Array.from({ length: 41 }, (_, i) => Number((i / 40).toFixed(3)));
				const se =
					sr?.fluid_system !== 'gas_oil' && sr?.se?.length
						? sr.se
						: sw.map((s) =>
								Math.min(1, Math.max(0, (s - sp.swirr) / Math.max(1e-6, 1 - sp.swirr - sp.sor)))
							);
				y1 =
					sr?.fluid_system !== 'gas_oil' && sr?.krw?.length
						? sr.krw
						: se.map((e) => sp.krw_max * Math.pow(e, sp.nw));
				y2 =
					sr?.fluid_system !== 'gas_oil' && sr?.kro?.length
						? sr.kro
						: se.map((e) => sp.kro_max * Math.pow(1 - e, sp.no));
				fVals =
					sr?.fluid_system !== 'gas_oil' && sr?.fw?.length
						? sr.fw
						: sw.map((_, i) => {
								const kw = y1[i] / Math.max(1e-6, sp.mu_w);
								const ko = y2[i] / Math.max(1e-6, sp.mu_o);
								return kw + ko > 0 ? kw / (kw + ko) : 0;
							});
				xVals = sw;
				xNormVals = se;
			}

			const plotX = isNorm ? xNormVals : xVals;
			const max1 = Math.max(...y1, 1e-6);
			const max2 = Math.max(...y2, 1e-6);
			const plotY1 = isNorm ? y1.map((v) => v / max1) : y1;
			const plotY2 = isNorm ? y2.map((v) => v / max2) : y2;

			// Optional P10/P90 Uncertainty Shaded Bands (Actual space only)
			if (!isNorm && projectData.relpermShowUncertainty && sr?.uncertainty?.fluid_system === fs) {
				const env = sr.uncertainty.envelopes;
				const lo = env?.pessimistic;
				const hi = env?.optimistic;
				if (lo && hi) {
					const xEnv =
						fs === 'gas_oil'
							? (useSlAxis ? (lo.sg ?? []).map((g: number) => 1 - g) : (lo.sg ?? []))
							: (lo.sw ?? []);
					const p1Lo = fs === 'gas_oil' ? lo.krg : lo.krw;
					const p1Hi = fs === 'gas_oil' ? hi.krg : hi.krw;
					const p2Lo = fs === 'gas_oil' ? lo.krog : fs === 'gas_water' ? lo.krg : lo.kro;
					const p2Hi = fs === 'gas_oil' ? hi.krog : fs === 'gas_water' ? hi.krg : hi.kro;
					if (xEnv.length && p1Lo && p1Hi) {
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'P10–P90 Band (Phase 1)',
							showlegend: false,
							x: xEnv,
							y: fmtLogY(p1Hi),
							line: { width: 0 },
							hoverinfo: 'skip'
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'P10/P90 Envelope',
							x: xEnv,
							y: fmtLogY(p1Lo),
							fill: 'tonexty',
							fillcolor: fs === 'gas_oil' ? 'rgba(220,38,38,0.12)' : 'rgba(37,99,235,0.12)',
							line: { width: 0 },
							hoverinfo: 'skip'
						});
					}
					if (xEnv.length && p2Lo && p2Hi) {
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'P10–P90 Band (Phase 2)',
							showlegend: false,
							x: xEnv,
							y: fmtLogY(p2Hi),
							line: { width: 0 },
							hoverinfo: 'skip'
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							showlegend: false,
							x: xEnv,
							y: fmtLogY(p2Lo),
							fill: 'tonexty',
							fillcolor: fs === 'gas_water' ? 'rgba(220,38,38,0.10)' : 'rgba(22,163,74,0.12)',
							line: { width: 0 },
							hoverinfo: 'skip'
						});
					}
				}
			}

			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: isNorm ? `${p1Name} / kr°` : p1Name,
				x: plotX,
				y: fmtLogY(plotY1),
				line: { color: p1Color, width: 2.2 },
				hovertemplate: '%{x:.3f} → %{y:.4f}<extra>' + p1Name + '</extra>'
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: isNorm ? `${p2Name} / kr°` : p2Name,
				x: plotX,
				y: fmtLogY(plotY2),
				line: { color: p2Color, width: 2.2 },
				hovertemplate: '%{x:.3f} → %{y:.4f}<extra>' + p2Name + '</extra>'
			});
			if (!isNorm && !isLogY) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: fName,
					x: plotX,
					y: fVals,
					line: { color: '#D97706', width: 1.5, dash: 'dash' },
					hovertemplate: '%{x:.3f} → %{y:.4f}<extra>' + fName + '</extra>'
				});
			}

			// Optional Buckley-Leverett Welge Tangent overlay
			if (
				!isNorm &&
				!isLogY &&
				projectData.relpermShowWelge &&
				sr?.welge &&
				sr.welge.tangent_x?.length >= 2 &&
				!(fs === 'gas_oil' && useSlAxis)
			) {
				traces.push({
					type: 'scatter',
					mode: 'lines+markers',
					name: `Welge Tangent (Sf=${sr.welge.sw_f?.toFixed(2)}, Sbt=${sr.welge.sw_avg_bt?.toFixed(2)})`,
					x: sr.welge.tangent_x,
					y: sr.welge.tangent_y,
					line: { color: '#92400E', width: 1.8, dash: 'dot' },
					marker: { size: [6, 9, 8], symbol: ['circle', 'star', 'diamond'], color: '#B45309' },
					hovertemplate: 'Sat: %{x:.3f}<br>f: %{y:.3f}<extra>Welge</extra>'
				});
			}

			// Optional Hysteresis Scanning Curve overlay (Killough / Carlson)
			if (!isNorm && projectData.relpermShowHysteresis && sr?.hysteresis) {
				const h = sr.hysteresis;
				const hx = (arr: number[]) =>
					fs === 'gas_oil' && useSlAxis ? arr.map((v) => 1 - v) : arr;
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Hyst. Imbibition (C=${h.land.land_c})`,
					x: hx(h.s),
					y: fmtLogY(h.kr_imbibition),
					line: { color: '#7C3AED', width: 1.5, dash: 'dot' }
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${h.model === 'carlson' ? 'Carlson' : 'Killough'} Scan (Srev=${h.s_rev}, Str=${h.s_trapped})`,
					x: hx(h.s_scan),
					y: fmtLogY(h.kr_scan),
					line: { color: '#7C3AED', width: 2.2 }
				});
			}

			// Measured lab Kr points (SCAL ancillary), filtered by fluid_system, process, exclusions, method & RT
			const krExcluded = new Set(projectData.relpermExcludedTests);
			const krWantImb = projectData.relpermProcess === 'imbibition';
			const krMethodFilter = projectData.relpermMethods;
			const krActiveRt = workbench.relpermActiveRt;
			const krSource = (
				wellData.projectScalKr.length > 0 ? wellData.projectScalKr : wellData.scalKr
			).filter((r) => {
				const rowFs = String(r.fluid_system || 'water_oil').toLowerCase();
				if (rowFs !== fs) return false;
				if ((String(r.process || 'drainage').toLowerCase() === 'imbibition') !== krWantImb)
					return false;
				if (krExcluded.has(krTestKey(r.well_name, r.sample_name, r.depth, r.process, rowFs)))
					return false;
				if (
					krMethodFilter.length > 0 &&
					!krMethodFilter.includes(normalizeKrMethod(r.method))
				)
					return false;
				if (krActiveRt && krActiveRt !== 'all') {
					const rtNum = Number(projectData.classifyRockType(r.porosity, r.permeability)) || 1;
					if (String(rtNum) !== krActiveRt) return false;
				}
				return true;
			});

			// Group by plug test first so normalized-space mode normalizes each plug by its own endpoints
			const byPlug = new Map<string, { rt: number; rows: Record<string, any>[] }>();
			for (const r of krSource) {
				const pk = krTestKey(r.well_name, r.sample_name, r.depth, r.process, fs);
				let g = byPlug.get(pk);
				if (!g) {
					g = {
						rt: Number(projectData.classifyRockType(r.porosity, r.permeability)) || 1,
						rows: []
					};
					byPlug.set(pk, g);
				}
				g.rows.push(r);
			}

			const krByRt = new Map<
				number,
				{ x1: number[]; y1: number[]; t1: string[]; x2: number[]; y2: number[]; t2: string[] }
			>();
			for (const plug of byPlug.values()) {
				const rawSats = plug.rows
					.map((r) => Number(fs === 'gas_oil' ? (r.sg ?? r.sw) : r.sw))
					.filter(Number.isFinite);
				if (rawSats.length === 0) continue;
				const sMin = Math.min(...rawSats);
				const sMax = Math.max(...rawSats);
				const span = Math.max(sMax - sMin, 1e-6);
				const p1Key = fs === 'gas_oil' ? 'krg' : 'krw';
				const p2Key = fs === 'gas_oil' ? 'krog' : fs === 'gas_water' ? 'krg' : 'kro';
				const p1Vals = plug.rows.map((r) => Number(r[p1Key])).filter(Number.isFinite);
				const p2Vals = plug.rows
					.map((r) => Number(r[p2Key] ?? (fs === 'gas_oil' ? r.kro : undefined)))
					.filter(Number.isFinite);
				const k1End = p1Vals.length ? Math.max(...p1Vals, 1e-6) : 1;
				const k2End = p2Vals.length ? Math.max(...p2Vals, 1e-6) : 1;

				if (!krByRt.has(plug.rt)) {
					krByRt.set(plug.rt, { x1: [], y1: [], t1: [], x2: [], y2: [], t2: [] });
				}
				const outG = krByRt.get(plug.rt)!;
				for (const r of plug.rows) {
					const sRaw = Number(fs === 'gas_oil' ? (r.sg ?? r.sw) : r.sw);
					if (!Number.isFinite(sRaw)) continue;
					const xCoord = isNorm
						? (sRaw - sMin) / span
						: fs === 'gas_oil' && useSlAxis
							? 1 - sRaw
							: sRaw;
					const label = `${r.well_name ? r.well_name + ' · ' : ''}${r.sample_name ?? ''}${r.process ? ' · ' + r.process : ''}`;
					const v1 = r[p1Key];
					if (v1 !== null && v1 !== undefined && Number.isFinite(Number(v1))) {
						const nv = isNorm ? Number(v1) / k1End : Number(v1);
						if (!isLogY || nv > 1e-4) {
							outG.x1.push(xCoord);
							outG.y1.push(nv);
							outG.t1.push(label);
						}
					}
					const v2 = r[p2Key] ?? (fs === 'gas_oil' ? r.kro : null);
					if (v2 !== null && v2 !== undefined && Number.isFinite(Number(v2))) {
						const nv = isNorm ? Number(v2) / k2End : Number(v2);
						if (!isLogY || nv > 1e-4) {
							outG.x2.push(xCoord);
							outG.y2.push(nv);
							outG.t2.push(label);
						}
					}
				}
			}

			const sym1 = fs === 'gas_oil' ? 'triangle-up' : 'circle';
			const sym2 = fs === 'gas_water' ? 'triangle-up' : 'diamond';
			const lbl1 = fs === 'gas_oil' ? 'krg' : 'krw';
			const lbl2 = fs === 'gas_oil' ? 'krog' : fs === 'gas_water' ? 'krg' : 'kro';
			for (const [rt, g] of [...krByRt.entries()].sort((a, b) => a[0] - b[0])) {
				const col = getRockTypeColor(rt);
				if (g.x1.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Lab ${lbl1} · RT ${rt}`,
						legendgroup: `lab-kr-${rt}`,
						x: g.x1,
						y: g.y1,
						text: g.t1,
						marker: { size: 7, symbol: sym1, color: col, line: { color: '#0F172A', width: 0.8 } },
						hovertemplate: `%{text}<br>Sat: %{x:.3f}<br>${lbl1}: %{y:.4f}<extra>Lab</extra>`
					});
				}
				if (g.x2.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Lab ${lbl2} · RT ${rt}`,
						legendgroup: `lab-kr-${rt}`,
						x: g.x2,
						y: g.y2,
						text: g.t2,
						marker: { size: 7, symbol: sym2, color: col, line: { color: '#0F172A', width: 0.8 } },
						hovertemplate: `%{text}<br>Sat: %{x:.3f}<br>${lbl2}: %{y:.4f}<extra>Lab</extra>`
					});
				}
			}

			baseLayout.dragmode = 'zoom';
			baseLayout.xaxis.title = { text: xTitle };
			baseLayout.xaxis.range = [0, 1];
			baseLayout.yaxis.title = {
				text: isNorm
					? 'Normalized Relative Permeability kr / kr° (frac)'
					: isLogY
						? 'Relative Permeability (log10)'
						: 'Relative Permeability / Fractional Flow (frac)'
			};
			if (isLogY) {
				baseLayout.yaxis.type = 'log';
				baseLayout.yaxis.range = [-4, 0.05];
			} else {
				baseLayout.yaxis.type = 'linear';
				baseLayout.yaxis.range = [0, 1.05];
			}
			return { traces, layout: baseLayout };
		}

		if (effectiveMode === 'swirr-fit') {
			const sr = projectData.swirrResult;
			const cfg = projectData.swirrConfig;
			const tab = workbench.swirrCrossplotTab;

			if (tab === 'scal-fit') {
				return buildScalCurveFitTraces();
			}

			if (!sr || !sr.plugs || sr.plugs.length === 0) {
				baseLayout.dragmode = 'zoom';
				baseLayout.xaxis.title = {
					text: 'No SCAL plugs loaded — click "Reset Auto-Fit" in the left panel'
				};
				baseLayout.yaxis.title = { text: 'Irreducible Water Saturation Swirr (v/v)' };
				return { traces, layout: baseLayout };
			}

			const filteredPlugs = sr.plugs.filter(
				(p) =>
					p.in_group !== false &&
					projectData.isScalItemInActiveFilter(p.well, p.depth, p.zone) &&
					(projectData.scalFilterRockType === 'all' ||
						(p.rt ?? 1) === projectData.scalFilterRockType)
			);
			const focusedPlugId = projectData.focusedScalPlugId
				? projectData.normalizeScalPlugId(projectData.focusedScalPlugId)
				: null;
			const SAMPLE_PALETTE_PLUGS = OKABE_ITO_EXTENDED;

			if (tab === 'pore-throat') {
				const sp = projectData.shfParams;
				const plugFluidOverrides = projectData.swirrConfig.plugFluidOverrides || {};
				const curves = filteredPlugs.flatMap((plug, index) => {
					const phi = Math.max(1e-4, plug.cpore || 0.15);
					const perm = Math.max(1e-4, plug.cperm || 10);
					const rt = plug.rt ?? 1;
					const normPid = projectData.normalizeScalPlugId(
						plug.plug_id,
						plug.well,
						plug.sample
					);
					const swFull = plug.sw_curve ?? [];
					const grp = scalPlugGroupMask(plug, cfg.methods, cfg.cycles);
					const useMask =
						grp.ptMask.some(Boolean) && grp.ptMask.length === swFull.length;
					const sw = useMask ? swFull.filter((_, i) => grp.ptMask[i]) : swFull;
					const swMin = sw.length ? Math.min(...sw) : (plug.sw_at_max_pc ?? 0.12);
					const swirr =
						sp.swirrSource === 'poro_perm'
							? Math.min(0.85, Math.max(0.01, projectData.evalSwirrValue(phi, perm, rt)))
							: Math.min(0.85, Math.max(0.01, swMin * 0.96));
					const { fluid, pcLabCurve: pcLabFull } = resolvePlugLabAndResPc(
						plug,
						sp.ift,
						sp.theta,
						plugFluidOverrides[normPid] ?? plugFluidOverrides[plug.plug_id],
						projectData.scalFluidLabOverrides
					);
					const pcLabCurve = useMask
						? pcLabFull.filter((_, i) => grp.ptMask[i])
						: pcLabFull;
					const points = poreThroatDistribution(
						pcLabCurve,
						// Unclamped Swn: the [0.005, 0.99] clamp creates flat tails and false slopes.
						sw.map((value) => (Number.isFinite(value) ? unclampedScalSwn(value, swirr) : NaN)),
						fluid.iftLab,
						fluid.thetaLab
					);
					return points.length
						? [
								{
									plug,
									index,
									rt,
									points,
									interp: buildPoreThroatInterpolator(points),
									// Washburn factor (µm·psi) is implied by logR, so radius = 10^logR µm.
									included: plug.included !== false
								}
							]
						: [];
				});
				const rockTypes = [...new Set(curves.map((curve) => curve.rt))].sort(
					(a, b) => a - b
				);
				const columns = rockTypes.length <= 3 ? rockTypes.length : rockTypes.length === 4 ? 2 : 3;
				const rows = Math.ceil(rockTypes.length / columns);
				baseLayout.annotations = [];
				baseLayout.dragmode = 'zoom';

				// One common scale for every PRT panel so distributions can be compared directly.
				let gxMin = Infinity;
				let gxMax = -Infinity;
				let gyMin = 0;
				let gyMax = 0;
				const allDensities: number[] = [];
				for (const curve of curves) {
					for (const point of curve.points) {
						if (point.logRadius < gxMin) gxMin = point.logRadius;
						if (point.logRadius > gxMax) gxMax = point.logRadius;
						if (point.distribution < gyMin) gyMin = point.distribution;
						if (point.distribution > gyMax) gyMax = point.distribution;
						allDensities.push(point.distribution);
					}
				}
				const hasExtent = Number.isFinite(gxMin) && Number.isFinite(gxMax);
				const xPad = hasExtent ? Math.max(0.05, (gxMax - gxMin) * 0.04) : 0;
				const sharedXRange = hasExtent
					? [Math.floor((gxMin - xPad) * 4) / 4, Math.ceil((gxMax + xPad) * 4) / 4]
					: undefined;

				// Per-PRT mean of the plotted curves on one shared log-radius grid. A grid point only
				// counts samples whose measured range covers it, and needs at least half the samples
				// (minimum 2) so the mean does not jump where coverage drops to one sample.
				const meanByRt = new Map<
					number,
					{ logR: number[]; mean: number[]; count: number[]; nSamples: number }
				>();
				if (sharedXRange) {
					const grid: number[] = [];
					for (let g = sharedXRange[0]; g <= sharedXRange[1] + 1e-9; g += 0.05) {
						grid.push(Math.round(g * 1000) / 1000);
					}
					for (const rt of rockTypes) {
						// Every panel with data gets a mean, over all samples drawn in that panel.
						const members = curves.filter((c) => c.rt === rt && c.interp);
						if (!members.length) continue;
						const m = meanDensityOnGrid(
							members.map((c) => c.interp!),
							grid
						);
						if (m.logR.length > 1) meanByRt.set(rt, { ...m, nSamples: members.length });
					}
				}
				for (const m of meanByRt.values()) {
					for (const v of m.mean) {
						if (v > gyMax) gyMax = v;
						if (v < gyMin) gyMin = v;
					}
				}
				// Optional robust y limit: one sparse-data spike should not flatten every panel.
				let yClipNote = '';
				let yTop = gyMax;
				if (workbench.poreThroatClipY && allDensities.length >= 10) {
					const sortedD = [...allDensities].sort((a, b) => a - b);
					const p98 = sortedD[Math.min(sortedD.length - 1, Math.floor(0.98 * sortedD.length))];
					if (p98 > 0 && p98 < gyMax) {
						yTop = p98;
						yClipNote = `y clipped at P98 (${p98.toFixed(2)}); data max ${gyMax.toFixed(2)}`;
					}
				}
				const sharedYRange = hasExtent
					? [gyMin < 0 ? gyMin * 1.05 : 0, Math.max(yTop * 1.05, 1e-3)]
					: undefined;
				const fillColor = (hex: string, alpha: number) => {
					const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
					if (!m) return hex;
					const n = parseInt(m[1], 16);
					return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
				};
				const countByRt = new Map<number, number>();
				curves.forEach((curve) => countByRt.set(curve.rt, (countByRt.get(curve.rt) ?? 0) + 1));

				rockTypes.forEach((rt, index) => {
					const column = index % columns;
					const row = Math.floor(index / columns);
					// Uniform padding inside each grid cell; extra left room for y tick labels.
					const padL = (column === 0 ? 0.11 : 0.06) / columns;
					const padR = 0.06 / columns;
					const xDomain = [column / columns + padL, (column + 1) / columns - padR];
					const yDomain = [
						1 - (row + 1) / rows + 0.16 / rows,
						1 - row / rows - 0.1 / rows
					];
					const suffix = index === 0 ? '' : String(index + 1);
					baseLayout[`xaxis${suffix}`] = {
						...baseLayout.xaxis,
						domain: xDomain,
						anchor: `y${suffix}`,
						// Same x range and synchronized zoom/pan across all panels.
						...(sharedXRange ? { range: sharedXRange, autorange: false } : {}),
						...(index === 0 ? {} : { matches: 'x' }),
						dtick: 0.5,
						showticklabels: true,
						title: { text: 'Log₁₀ radius (µm)', standoff: 4 }
					};
					baseLayout[`yaxis${suffix}`] = {
						...baseLayout.yaxis,
						domain: yDomain,
						anchor: `x${suffix}`,
						// Same y range; tick labels and title only on the first panel of each row.
						...(sharedYRange ? { range: sharedYRange, autorange: false } : {}),
						...(index === 0 ? {} : { matches: 'y' }),
						showticklabels: column === 0,
						title: column === 0 ? { text: 'dSwn / dLog₁₀R' } : { text: '' }
					};
					baseLayout.annotations.push({
						text: `PRT ${rt} (n=${countByRt.get(rt) ?? 0})`,
						// Anchored to the panel's own x-domain so the title is always centred on it.
						x: 0.5,
						y: 1,
						xref: `x${suffix} domain`,
						yref: `y${suffix} domain`,
						xanchor: 'center',
						yanchor: 'bottom',
						yshift: 4,
						showarrow: false,
						font: { size: 12, color: '#334155' }
					});

					// Pore-size class bands (cutoffs in µm are user-editable, conventions vary).
					const c1 = Number(workbench.poreThroatMicroMesoUm);
					const c2 = Number(workbench.poreThroatMesoMacroUm);
					if (
						workbench.poreThroatShowClasses &&
						sharedXRange &&
						c1 > 0 &&
						c2 > c1
					) {
						const [xLo, xHi] = sharedXRange;
						const clampX = (v: number) => Math.min(xHi, Math.max(xLo, v));
						const edges = [xLo, clampX(Math.log10(c1)), clampX(Math.log10(c2)), xHi];
						const bands = [
							{ label: 'Micro', fill: 'rgba(59, 130, 246, 0.07)' },
							{ label: 'Meso', fill: 'rgba(16, 185, 129, 0.07)' },
							{ label: 'Macro', fill: 'rgba(245, 158, 11, 0.09)' }
						];
						bands.forEach((band, bi) => {
							const x0 = edges[bi];
							const x1 = edges[bi + 1];
							if (x1 - x0 <= 1e-9) return;
							baseLayout.shapes = [
								...(baseLayout.shapes ?? []),
								{
									type: 'rect',
									xref: `x${suffix}`,
									yref: `y${suffix} domain`,
									x0,
									x1,
									y0: 0,
									y1: 1,
									fillcolor: band.fill,
									line: { width: 0 },
									layer: 'below'
								}
							];
							baseLayout.annotations.push({
								text: band.label,
								x: (x0 + x1) / 2,
								y: 0.985,
								xref: `x${suffix}`,
								yref: `y${suffix} domain`,
								yanchor: 'top',
								showarrow: false,
								font: { size: 9, color: '#94A3B8' }
							});
						});
					}
				});
				if (yClipNote) {
					baseLayout.annotations.push({
						text: yClipNote,
						x: 1,
						y: 1.03,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'right',
						showarrow: false,
						font: { size: 10, color: '#B45309' }
					});
				}
				const legendSeenRt = new Set<number>();
				curves.forEach(({ plug, index, rt, points, interp }) => {
					const axisIndex = rockTypes.indexOf(rt);
					const suffix = axisIndex === 0 ? '' : String(axisIndex + 1);
					const id = projectData.normalizeScalPlugId(
						plug.plug_id,
						plug.well,
						plug.sample
					);
					const focused = focusedPlugId === id;
					const color =
						projectData.scalGroupMode === 'sample'
							? SAMPLE_PALETTE_PLUGS[index % SAMPLE_PALETTE_PLUGS.length]
							: getRockTypeColor(rt);
					traces.push({
						type: 'scatter',
						mode: 'lines+markers',
						// By-RT mode: one legend entry per PRT instead of one per sample.
						name:
							projectData.scalGroupMode === 'sample'
								? `${plug.sample} (${plug.well}) [PRT ${rt}]`
								: `PRT ${rt}`,
						legendgroup: projectData.scalGroupMode === 'sample' ? id : `pt-rt-${rt}`,
						showlegend:
							projectData.scalGroupMode === 'sample' ? true : !legendSeenRt.has(rt),
						xaxis: `x${suffix}`,
						yaxis: `y${suffix}`,
						x: points.map((point) => point.logRadius),
						y: points.map((point) => point.distribution),
						// Light translucent fill so overlapping samples stay readable.
						fill: 'tozeroy',
						fillcolor: fillColor(color, focused ? 0.35 : 0.12),
						line: {
							color,
							width: focused ? 2.5 : 1.5,
							dash: plug.included ? 'solid' : 'dot'
						},
						// Square end markers = first/last measured Pc point (the sample's coverage).
						marker: {
							color,
							size: points.map((_, i) =>
								i === 0 || i === points.length - 1 ? (focused ? 9 : 7) : focused ? 6 : 4
							),
							symbol: points.map((_, i) =>
								i === 0 || i === points.length - 1 ? 'square' : 'circle'
							)
						},
						customdata: points.map((point) => [Math.pow(10, point.logRadius), point.saturation]),
						opacity: focusedPlugId && !focused ? 0.2 : plug.included ? 0.95 : 0.45,
						hovertemplate:
							`<b>${plug.well} · Sample ${plug.sample}</b> (PRT ${rt})<br>` +
							`Radius: %{customdata[0]:.3g} µm (log₁₀ %{x:.3f})<br>` +
							`Swn: %{customdata[1]:.3f} | dSwn/dLog₁₀R: %{y:.3f}<extra></extra>`
					});

					legendSeenRt.add(rt);

					// R50: radius where the interpolated Swn crosses 0.5 (median pore-throat radius).
					const l50 = interp?.logRAtSwn(0.5) ?? null;
					if (interp && l50 !== null && Number.isFinite(l50)) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: 'R50 (Swn = 0.5)',
							legendgroup: 'pt-r50',
							showlegend: false,
							xaxis: `x${suffix}`,
							yaxis: `y${suffix}`,
							x: [l50],
							y: [interp.densityAt(l50)],
							marker: {
								symbol: 'star',
								size: focused ? 13 : 10,
								color,
								line: { color: '#0F172A', width: 1 }
							},
							opacity: focusedPlugId && !focused ? 0.2 : plug.included ? 1 : 0.5,
							hovertemplate:
								`<b>${plug.well} · Sample ${plug.sample}</b><br>` +
								`R50: ${Math.pow(10, l50).toPrecision(3)} µm (log₁₀ ${l50.toFixed(3)})` +
								`<extra>Swn = 0.5</extra>`
						});
					}
				});

				// Mean per PRT on the shared grid.
				[...meanByRt.entries()].forEach(([rt, m], meanIdx) => {
					const axisIndex = rockTypes.indexOf(rt);
					const suffix = axisIndex === 0 ? '' : String(axisIndex + 1);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Mean',
						legendgroup: 'pt-mean',
						showlegend: meanIdx === 0,
						xaxis: `x${suffix}`,
						yaxis: `y${suffix}`,
						x: m.logR,
						y: m.mean,
						customdata: m.count.map((c, i) => [c, Math.pow(10, m.logR[i])]),
						line: { color: '#0F172A', width: 2.5 },
						hovertemplate:
							`<b>PRT ${rt} mean</b><br>Radius: %{customdata[1]:.3g} µm<br>` +
							`dSwn/dLog₁₀R: %{y:.3f}<br>Samples at this radius: %{customdata[0]}` +
							`<extra></extra>`
					});
				});
				// One legend entry for the R50 stars.
				const firstR50 = traces.find((t: any) => t.legendgroup === 'pt-r50');
				if (firstR50) firstR50.showlegend = true;
				if (!curves.length) {
					baseLayout.annotations.push({
						text: 'No valid pore-throat curves. Check filters, IFT, contact angle, and at least two distinct positive Pc points per sample.',
						x: 0.5,
						y: 0.5,
						xref: 'paper',
						yref: 'paper',
						showarrow: false
					});
				}
				return { traces, layout: baseLayout };
			}

			if (tab === 'pc-qc') {
				const seenRt = new Set<number>();
				filteredPlugs.forEach((c, cIdx) => {
					if (!c.pc_curve?.length || !c.sw_curve?.length) return;
					const grp = scalPlugGroupMask(c, cfg.methods, cfg.cycles);
					const useMask =
						grp.ptMask.some(Boolean) && grp.ptMask.length === c.sw_curve.length;
					const keptIndices = c.sw_curve
						.map((_, idx) => idx)
						.filter((idx) => !useMask || grp.ptMask[idx] !== false);
					if (keptIndices.length === 0) return;
					const swPts = keptIndices.map((idx) => c.sw_curve[idx]);
					const pcPts = keptIndices.map((idx) => c.pc_curve[idx]);
					const normPid = projectData.normalizeScalPlugId(c.plug_id, c.well, c.sample);
					const pZone = projectData.resolveScalSampleZone(c.well, c.depth, c.zone);
					const rt = c.rt ?? 1;
					const bySample = projectData.scalGroupMode === 'sample';
					const isFocused = focusedPlugId === normPid;
					const isDimmed = Boolean(focusedPlugId && !isFocused);
					const col = bySample
						? SAMPLE_PALETTE_PLUGS[cIdx % SAMPLE_PALETTE_PLUGS.length]
						: getRockTypeColor(rt);
					const showLeg = bySample ? true : !seenRt.has(rt);
					seenRt.add(rt);
					traces.push({
						type: 'scatter',
						mode:
							projectData.scalShowSampleLabels || isFocused
								? 'lines+markers+text'
								: 'lines+markers',
						name: bySample ? `${c.sample} (${c.well}) [RT${rt}]` : `RT ${rt} Pc Curve`,
						legendgroup: bySample ? normPid : `rt-${rt}`,
						showlegend: showLeg,
						x: swPts,
						y: pcPts,
						customdata: keptIndices.map((idx) => `scal_pt::${normPid}::${idx}`),
						text: keptIndices.map((_, pos) =>
							pos === keptIndices.length - 1 ? `${c.sample}` : ''
						),
						textposition: 'top left',
						textfont: { family: 'JetBrains Mono', size: 8.5, color: col },
						line: {
							color: col,
							width: isFocused ? 2.6 : c.included ? 1.6 : 1.0,
							dash: c.included ? 'solid' : 'dot'
						},
						marker: {
							size: isFocused ? 7 : 4.5,
							color: col,
							opacity: isDimmed ? 0.18 : c.included ? 0.88 : 0.35
						},
						opacity: isDimmed ? 0.2 : c.included ? 0.9 : 0.35,
						hovertemplate:
							`<b>${c.well} · Sample ${c.sample}</b> (RT ${rt})<br>` +
							`Depth: ${c.depth > 0 ? fmtNum(toDispDepth(c.depth), 2) + ' ' + dUnit : '—'} | Zone: ${pZone}<br>` +
							`CPORE: ${fmtNum(c.cpore, 3)} | CPERM: ${fmtNum(c.cperm, 2)} mD<br>` +
							`Sw: %{x:.3f} v/v | Pc: %{y:.1f} psi<extra></extra>`
					});
				});

				const extractedPlugs = filteredPlugs.filter(
					(p) => p.extracted_swirr !== null && Number.isFinite(p.extracted_swirr)
				);
				if (extractedPlugs.length > 0) {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Extracted Swirr @ Ref Pc`,
						x: extractedPlugs.map((p) => p.extracted_swirr),
						y: extractedPlugs.map((p) =>
							cfg.extractionMode === 'interp_pc' ? cfg.referencePcPsi : p.max_pc
						),
						customdata: extractedPlugs.map((p) =>
							projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample)
						),
						marker: {
							size: 8.5,
							symbol: extractedPlugs.map((p) =>
								p.included
									? SCAL_METHOD_SYMBOL[p.method ?? normalizeScalMethod(p.experiment_type)]
									: 'x'
							),
							color: extractedPlugs.map((p) =>
								p.included ? getRockTypeColor(p.rt) : '#94A3B8'
							),
							line: { color: '#0F172A', width: 1 }
						},
						text: extractedPlugs.map(
							(p) =>
								`<b>${p.well} · Sample ${p.sample}</b> (RT ${p.rt})<br>` +
								`Depth: ${p.depth > 0 ? fmtNum(toDispDepth(p.depth), 2) + ' ' + dUnit : '—'} | Zone: ${projectData.resolveScalSampleZone(p.well, p.depth, p.zone)}<br>` +
								`Extracted Swirr: ${fmtNum(p.extracted_swirr, 3)} v/v | Max Pc: ${fmtNum(p.max_pc, 1)} psi (${SCAL_METHOD_LABEL[p.method ?? normalizeScalMethod(p.experiment_type)]}${p.cycle && p.cycle !== 'drainage' ? ', ' + p.cycle : ''})<br>` +
								`<i>Click to ${p.included ? 'exclude' : 're-include'} plug</i>`
						),
						hovertemplate: '%{text}<extra></extra>'
					});
				}

				shapes.push({
					type: 'line',
					xref: 'paper',
					yref: 'y',
					x0: 0,
					x1: 1,
					y0: cfg.referencePcPsi,
					y1: cfg.referencePcPsi,
					line: { color: '#DC2626', width: 1.5, dash: 'dash' }
				});

				baseLayout.dragmode = 'zoom';
				baseLayout.shapes = shapes;
				baseLayout.xaxis.title = { text: 'Water Saturation Sw (v/v)' };
				baseLayout.xaxis.range = [0, 1.02];
				baseLayout.yaxis.title = {
					text: `Capillary Pressure Pc (${(cfg.pcDomain ?? 'lab') === 'reservoir' ? 'Res' : 'Lab'}, psi) — Ref Pc = ${cfg.referencePcPsi} psi`
				};
				baseLayout.yaxis.type = swirrLogY ? 'log' : 'linear';
				return { traces, layout: baseLayout };
			}

			if (tab === 'scal-drt') {
				const activeDrt = projectData.drtMethod;
				const rawCutoffs = projectData.activeDrtCutoffs || [0.5, 1.2, 2.5, 5.0];
				const cutoffs = [...rawCutoffs]
					.map(Number)
					.filter(Number.isFinite)
					.sort((a, b) => a - b);
				const nCut = cutoffs.length;
				const phiGrid = Array.from({ length: 100 }, (_, i) => 0.01 + i * 0.0039);

				// 1. Background field points from rockTypingResult if available
				const rtRes = projectData.rockTypingResult;
				if (rtRes?.phit && rtRes?.perm && rtRes.phit.length > 0) {
					const bgX: number[] = [];
					const bgY: number[] = [];
					for (let i = 0; i < rtRes.phit.length; i++) {
						const pVal = rtRes.phit[i];
						const kVal = rtRes.perm[i];
						if (
							Number.isFinite(pVal) &&
							Number.isFinite(kVal) &&
							pVal > 0 &&
							pVal < 0.5 &&
							kVal > 0
						) {
							bgX.push(pVal);
							bgY.push(kVal);
						}
					}
					if (bgX.length > 0) {
						traces.push({
							type: 'scattergl',
							mode: 'markers',
							name: `Field Core / Log Background (n=${bgX.length})`,
							x: bgX,
							y: bgY,
							marker: { size: 3.5, color: '#CBD5E1', opacity: 0.35 },
							hoverinfo: 'skip'
						});
					}
				}

				// 2. DRT Iso-lines (Cutoff lines)
				if (activeDrt === 'winland') {
					for (let i = 0; i < cutoffs.length; i++) {
						const r35 = cutoffs[i];
						if (!Number.isFinite(r35) || r35 <= 0) continue;
						const kCurve = phiGrid.map((phi) =>
							Math.pow(
								10,
								(Math.log10(r35) - 0.732 + 0.864 * Math.log10(phi * 100)) / 0.588
							)
						);
						const rtAbove = nCut - i;
						const rtBelow = nCut - i + 1;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `R35 = ${r35} μm (RT ${rtAbove} / RT ${rtBelow})`,
							x: phiGrid,
							y: kCurve,
							line: { color: '#64748B', width: 1.5, dash: 'dash' },
							hovertemplate: `R35 Cutoff: ${r35} μm<extra></extra>`
						});
					}
				} else if (activeDrt === 'lucia') {
					const luciaPhiGrid = phiGrid.filter((p) => p >= 0.035);
					for (let i = 0; i < cutoffs.length; i++) {
						const rfn = cutoffs[i];
						if (!Number.isFinite(rfn) || rfn <= 0) continue;
						const logRfn = Math.log10(rfn);
						const kCurve = luciaPhiGrid.map((phi) =>
							Math.pow(
								10,
								9.7892 -
									12.0838 * logRfn +
									(8.6711 - 8.2965 * logRfn) * Math.log10(phi)
							)
						);
						const rtAbove = i + 1;
						const rtBelow = i + 2;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `RFN = ${rfn} (RT ${rtAbove} / RT ${rtBelow})`,
							x: luciaPhiGrid,
							y: kCurve,
							line: { color: '#64748B', width: 1.5, dash: 'dash' },
							hovertemplate: `RFN Cutoff: ${rfn}<extra></extra>`
						});
					}
				} else if (activeDrt === 'vshale') {
					const sepRowsScal = (rtRes?.diagnostics?.phi_k_separation?.per_drt ?? []) as Array<
						Record<string, any>
					>;
					for (const row of sepRowsScal) {
						const drtNum = Number(row.drt);
						const slp = Number(row.slope);
						const icp = Number(row.intercept);
						if (!Number.isFinite(drtNum) || !Number.isFinite(slp) || !Number.isFinite(icp))
							continue;
						const p0 = Math.max(0.02, Number(row.phi_min ?? 0.04) - 0.015);
						const p1 = Math.min(0.42, Number(row.phi_max ?? 0.32) + 0.015);
						if (p1 <= p0) continue;
						const subGrid = [p0, 0.5 * (p0 + p1), p1];
						const kTrend = subGrid.map((p) =>
							Math.pow(10, Math.max(-4, Math.min(6, slp * p + icp)))
						);
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Vsh RT ${drtNum} Trend`,
							x: subGrid,
							y: kTrend,
							line: { color: getRockTypeColor(drtNum), width: 1.5, dash: 'dash' },
							hoverinfo: 'skip'
						});
					}
				} else {
					// FZI: k = 1014.2 * FZI^2 * phi^3 / (1 - phi)^2
					for (let i = 0; i < cutoffs.length; i++) {
						const fzi = cutoffs[i];
						if (!Number.isFinite(fzi) || fzi <= 0) continue;
						const kCurve = phiGrid.map(
							(phi) =>
								1014.2 *
								Math.pow(fzi, 2) *
								(Math.pow(phi, 3) / Math.pow(1 - phi, 2))
						);
						const rtAbove = nCut - i;
						const rtBelow = nCut - i + 1;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `FZI = ${fzi} μm (RT ${rtAbove} / RT ${rtBelow})`,
							x: phiGrid,
							y: kCurve,
							line: { color: '#64748B', width: 1.5, dash: 'dash' },
							hovertemplate: `FZI Cutoff: ${fzi} μm<extra></extra>`
						});
					}
				}

				// 3. SCAL Plugs by Rock Type
				const numCutoffs = cutoffs.length;
				const cutoffRts = Array.from(
					{ length: Math.max(3, numCutoffs + 1) },
					(_, i) => i + 1
				);
				const plugRts = filteredPlugs
					.map((p) => p.rt)
					.filter((r) => r != null && Number.isFinite(r));
				const allRtKeys = Array.from(new Set([...cutoffRts, ...plugRts])).sort(
					(a, b) => a - b
				);

				for (const rt of allRtKeys) {
					const grp = filteredPlugs.filter((p) => (p.rt ?? 1) === rt);
					const col = getRockTypeColor(rt);
					const isNonRes = rt >= numCutoffs + 1;
					const labelSuffix = isNonRes ? ' (Non-Res)' : '';

					if (grp.length === 0) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `RT ${rt}${labelSuffix} (n=0)`,
							x: [],
							y: [],
							marker: { size: 8, color: col, symbol: 'circle' }
						});
						continue;
					}

					traces.push({
						type: 'scatter',
						mode: projectData.scalShowSampleLabels ? 'markers+text' : 'markers',
						name: `RT ${rt}${labelSuffix} Plugs (n=${grp.length})`,
						x: grp.map((p) => p.cpore),
						y: grp.map((p) => p.cperm),
						customdata: grp.map((p) =>
							projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample)
						),
						text: grp.map((p) => p.sample),
						textposition: 'top center',
						textfont: { family: 'JetBrains Mono', size: 9, color: col },
						marker: {
							size: grp.map((p) => {
								const normPid = projectData.normalizeScalPlugId(
									p.plug_id,
									p.well,
									p.sample
								);
								return focusedPlugId === normPid ? 11.5 : 8.5;
							}),
							color: col,
							symbol: grp.map((p) => (p.included ? 'circle' : 'x')),
							opacity: grp.map((p) => {
								const normPid = projectData.normalizeScalPlugId(
									p.plug_id,
									p.well,
									p.sample
								);
								if (focusedPlugId) return focusedPlugId === normPid ? 1.0 : 0.25;
								return p.included ? 0.95 : 0.45;
							}),
							line: {
								color: '#0F172A',
								width: grp.map((p) => {
									const normPid = projectData.normalizeScalPlugId(
										p.plug_id,
										p.well,
										p.sample
									);
									return focusedPlugId === normPid ? 2.0 : 0.8;
								})
							}
						},
						hovertext: grp.map((p) => {
							const pZone = projectData.resolveScalSampleZone(
								p.well,
								p.depth,
								p.zone
							);
							const fziVal =
								p.fzi ??
								(0.0314 * Math.sqrt(p.cperm / p.cpore)) / (p.cpore / (1 - p.cpore));
							return (
								`<b>${p.well} · Sample ${p.sample}</b> (RT ${p.rt}${isNonRes ? ' - Non-Reservoir' : ''})<br>` +
								`Depth: ${p.depth > 0 ? fmtNum(toDispDepth(p.depth), 1) + ' ' + dUnit : '—'} | Zone: ${pZone}<br>` +
								`CPORE: ${fmtNum(p.cpore, 3)} v/v | CPERM: ${fmtNum(p.cperm, 2)} mD<br>` +
								`FZI: ${fmtNum(fziVal, 2)} μm | RQI: ${fmtNum(p.rqi, 3)} μm<br>` +
								`Lab Swirr: ${p.extracted_swirr != null ? fmtNum(p.extracted_swirr, 3) : '—'}<br>` +
								`Status: <b>${p.included ? 'Included in Swirr fit' : 'Excluded'}</b><br>` +
								`<i>Click point to toggle include/exclude</i>`
							);
						}),
						hovertemplate: '%{hovertext}<extra></extra>'
					});
				}

				baseLayout.dragmode = 'zoom';
				baseLayout.xaxis.title = { text: 'Core Porosity CPORE (v/v)' };
				baseLayout.xaxis.range = [0, 0.42];
				baseLayout.yaxis.title = { text: 'Core Permeability CPERM (mD)' };
				baseLayout.yaxis.type = 'log';
				baseLayout.yaxis.range = [-2.2, 4.5];
				return { traces, layout: baseLayout };
			}

			// Tab 1: Swirr vs sqrt(k/phi) (or CPERM for semilog_k)
			const isSemilogK = cfg.equationType === 'semilog_k';
			const getPlugX = (p: { cpore: number; cperm: number }) =>
				isSemilogK
					? Math.max(1e-4, p.cperm)
					: Math.sqrt(Math.max(1e-6, p.cperm) / Math.max(1e-4, p.cpore));

			const includedByRt = new Map<number, typeof filteredPlugs>();
			const excludedPlugs: typeof filteredPlugs = [];
			const allValidX: number[] = [];

			for (const p of filteredPlugs) {
				const xv = getPlugX(p);
				if (Number.isFinite(xv) && xv > 0) allValidX.push(xv);
				if (
					p.included &&
					p.extracted_swirr !== null &&
					Number.isFinite(p.extracted_swirr)
				) {
					const rt = p.rt ?? 1;
					if (!includedByRt.has(rt)) includedByRt.set(rt, []);
					includedByRt.get(rt)!.push(p);
				} else if (
					(p.extracted_swirr !== null && Number.isFinite(p.extracted_swirr)) ||
					(p.sw_at_max_pc !== null && Number.isFinite(p.sw_at_max_pc))
				) {
					excludedPlugs.push(p);
				}
			}

			if (projectData.scalGroupMode === 'sample') {
				filteredPlugs
					.filter(
						(p) =>
							p.included &&
							p.extracted_swirr !== null &&
							Number.isFinite(p.extracted_swirr)
					)
					.forEach((p, idx) => {
						const normPid = projectData.normalizeScalPlugId(
							p.plug_id,
							p.well,
							p.sample
						);
						const isFocused = focusedPlugId === normPid;
						const isDimmed = Boolean(focusedPlugId && !isFocused);
						const col = SAMPLE_PALETTE_PLUGS[idx % SAMPLE_PALETTE_PLUGS.length];
						const pZone = projectData.resolveScalSampleZone(p.well, p.depth, p.zone);
						traces.push({
							type: 'scatter',
							mode:
								projectData.scalShowSampleLabels || isFocused
									? 'markers+text'
									: 'markers',
							name: `${p.sample} (${p.well}) [RT${p.rt}]`,
							x: [getPlugX(p)],
							y: [p.extracted_swirr],
							customdata: [normPid],
							text: [p.sample],
							textposition: 'top center',
							textfont: { family: 'JetBrains Mono', size: 8.5, color: col },
							marker: {
								size: isFocused ? 10 : 8,
								color: col,
								symbol: isFocused ? 'diamond' : 'circle',
								opacity: isDimmed ? 0.22 : 0.92,
								line: { color: '#0F172A', width: isFocused ? 1.5 : 0.8 }
							},
							hovertext: [
								`<b>${p.well} · Sample ${p.sample}</b> (${p.depth > 0 ? fmtNum(p.depth, 1) + 'm' : '—'} · ${pZone}) · RT ${p.rt}<br>` +
									`CPORE: ${fmtNum(p.cpore, 3)} v/v | CPERM: ${fmtNum(p.cperm, 2)} mD | √(k/φ): ${fmtNum(Math.sqrt(p.cperm / p.cpore), 2)}<br>` +
									`Lab Swirr: ${fmtNum(p.extracted_swirr, 3)} | Modeled: ${fmtNum(p.modeled_swirr, 3)} | Residual: ${p.residual !== null ? (p.residual >= 0 ? '+' : '') + fmtNum(p.residual, 3) : '—'}<br>` +
									`<i>Click point to exclude from regression</i>`
							],
							hovertemplate: '%{hovertext}<extra></extra>'
						});
					});
			} else {
				for (const [rt, grp] of Array.from(includedByRt.entries()).sort(
					(a, b) => a[0] - b[0]
				)) {
					const col = getRockTypeColor(rt);
					traces.push({
						type: 'scatter',
						mode: projectData.scalShowSampleLabels ? 'markers+text' : 'markers',
						name: `RT ${rt} Plugs (n=${grp.length})`,
						x: grp.map((p) => getPlugX(p)),
						y: grp.map((p) => p.extracted_swirr),
						customdata: grp.map((p) =>
							projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample)
						),
						text: grp.map((p) => p.sample),
						textposition: 'top center',
						textfont: { family: 'JetBrains Mono', size: 8.5, color: col },
						marker: {
							size: grp.map((p) =>
								focusedPlugId ===
								projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample)
									? 10.5
									: 7.5
							),
							color: col,
							symbol: grp.map((p) =>
								focusedPlugId ===
								projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample)
									? 'diamond'
									: 'circle'
							),
							opacity: grp.map((p) =>
								focusedPlugId &&
								focusedPlugId !==
									projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample)
									? 0.25
									: 0.9
							),
							line: { color: '#0F172A', width: 0.8 }
						},
						hovertext: grp.map(
							(p) =>
								`<b>${p.well} · Sample ${p.sample}</b> (${p.depth > 0 ? fmtNum(p.depth, 1) + 'm' : '—'} · ${projectData.resolveScalSampleZone(p.well, p.depth, p.zone)}) · RT ${p.rt}<br>` +
								`CPORE: ${fmtNum(p.cpore, 3)} v/v | CPERM: ${fmtNum(p.cperm, 2)} mD | √(k/φ): ${fmtNum(Math.sqrt(p.cperm / p.cpore), 2)}<br>` +
								`Lab Swirr: ${fmtNum(p.extracted_swirr, 3)} | Modeled: ${fmtNum(p.modeled_swirr, 3)} | Residual: ${p.residual !== null ? (p.residual >= 0 ? '+' : '') + fmtNum(p.residual, 3) : '—'}<br>` +
								`<i>Click point to exclude from regression</i>`
						),
						hovertemplate: '%{hovertext}<extra></extra>'
					});
				}
			}

			if (excludedPlugs.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Excluded / Low Pc (${excludedPlugs.length})`,
					x: excludedPlugs.map((p) => getPlugX(p)),
					y: excludedPlugs.map((p) => p.extracted_swirr ?? p.sw_at_max_pc),
					customdata: excludedPlugs.map((p) => p.plug_id),
					marker: {
						size: 7,
						color: '#94A3B8',
						symbol: 'x',
						opacity: 0.75,
						line: { color: '#64748B', width: 1 }
					},
					text: excludedPlugs.map(
						(p) =>
							`<b>${p.well} · Sample ${p.sample}</b> (RT ${p.rt}) · ${!p.valid_pc ? `Low Pc (${fmtNum(p.max_pc, 0)} < ${cfg.referencePcPsi} psi)` : 'Manually Excluded'}<br>` +
							`CPORE: ${fmtNum(p.cpore, 3)} v/v | CPERM: ${fmtNum(p.cperm, 2)} mD<br>` +
							`Sw @ Max Pc: ${fmtNum(p.extracted_swirr ?? p.sw_at_max_pc, 3)} v/v<br>` +
							`<i>Click point to toggle exclusion</i>`
					),
					hovertemplate: '%{text}<extra></extra>'
				});
			}

			// Overlay fitted correlation curve(s)
			const xMin = allValidX.length > 0 ? Math.max(1e-3, Math.min(...allValidX) * 0.65) : 0.1;
			const xMax = allValidX.length > 0 ? Math.max(...allValidX) * 1.45 : 200;
			const nGrid = 60;
			const logMin = Math.log10(xMin);
			const logMax = Math.log10(Math.max(xMin * 10, xMax));
			const xGrid = Array.from({ length: nGrid }, (_, i) =>
				Math.pow(10, logMin + (i / (nGrid - 1)) * (logMax - logMin))
			);

			const evalRuleAtX = (
				rule: { a: number; b: number; c?: number | null },
				xv: number,
				meanPhi: number
			) => {
				let raw = 0.1;
				if (cfg.equationType === 'rqi_power') {
					raw = rule.a * Math.pow(Math.max(xv, 1e-6), -rule.b);
				} else if (cfg.equationType === 'semilog_k') {
					raw = rule.a - rule.b * Math.log10(Math.max(xv, 1e-4));
				} else {
					const phi = Math.max(meanPhi, 0.01);
					const kFromX = xv * xv * phi;
					raw =
						rule.a *
						(Math.pow(phi, rule.b) / Math.pow(Math.max(kFromX, 1e-4), rule.c ?? 0.5));
				}
				return Math.min(cfg.swirrMax, Math.max(cfg.swirrMin, raw));
			};

			const incPlugsAll = sr.plugs.filter((p) => p.included);
			const globalMeanPhi =
				incPlugsAll.length > 0
					? incPlugsAll.reduce((acc, p) => acc + p.cpore, 0) / incPlugsAll.length
					: 0.18;

			if (cfg.fitScope === 'global') {
				const gRule = cfg.rules['global'];
				if (gRule) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Global Fit (R²=${fmtNum(gRule.r2, 2)})`,
						x: xGrid,
						y: xGrid.map((xv) => evalRuleAtX(gRule, xv, globalMeanPhi)),
						line: { color: '#0F172A', width: 2.3 }
					});
				}
			} else {
				const rtKeys = Object.keys(cfg.rules)
					.filter((k) => k !== 'global')
					.sort((a, b) => Number(a) - Number(b));
				for (const rk of rtKeys) {
					const rule = cfg.rules[rk];
					if (!rule) continue;
					const rtNum = Number(rk);
					const rtGrp = includedByRt.get(rtNum) ?? [];
					const rtMeanPhi =
						rtGrp.length > 0
							? rtGrp.reduce((acc, p) => acc + p.cpore, 0) / rtGrp.length
							: globalMeanPhi;
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `RT ${rk} Fit (R²=${fmtNum(rule.r2, 2)})`,
						x: xGrid,
						y: xGrid.map((xv) => evalRuleAtX(rule, xv, rtMeanPhi)),
						line: { color: getRockTypeColor(rtNum), width: 2.0, dash: 'solid' }
					});
				}
			}

			// Physical clamp bounds
			for (const [bVal] of [
				[cfg.swirrMin, 'Swirr Min'],
				[cfg.swirrMax, 'Swirr Max']
			] as const) {
				shapes.push({
					type: 'line',
					xref: 'paper',
					yref: 'y',
					x0: 0,
					x1: 1,
					y0: bVal,
					y1: bVal,
					line: { color: '#94A3B8', width: 1, dash: 'dot' }
				});
			}

			baseLayout.dragmode = 'zoom';
			baseLayout.shapes = shapes;
			baseLayout.xaxis.type = 'log';
			baseLayout.xaxis.title = {
				text: isSemilogK
					? 'Core Permeability CPERM (mD)'
					: 'Reservoir Quality Proxy √(CPERM / CPORE) [√mD]'
			};
			baseLayout.yaxis.type = swirrLogY ? 'log' : 'linear';
			if (!swirrLogY) {
				baseLayout.yaxis.range = [0, Math.min(1.0, Math.max(0.65, cfg.swirrMax + 0.05))];
			}
			baseLayout.yaxis.title = {
				text: `Irreducible Water Saturation Swirr @ ${cfg.referencePcPsi} psi (v/v)`
			};
			return { traces, layout: baseLayout };
		}

		return { traces, layout: baseLayout };
	}

	function applyBrushedSelectionOverlay(traces: any[]) {
		const brushed = workbench.brushedDepthIndices;
		if (brushed.size === 0) return;

		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const grouped = new Map<
			string,
			{
				xAxis: string;
				yAxis: string;
				xs: number[];
				ys: number[];
				idxs: number[];
				texts: string[];
				seen: Set<string>;
			}
		>();

		for (const t of traces) {
			if (!Array.isArray(t.customdata) || !Array.isArray(t.x) || !Array.isArray(t.y)) {
				continue;
			}
			const isMarkerTrace = typeof t.mode === 'string' && t.mode.includes('markers');
			if (isMarkerTrace && t.marker) {
				const baseOp = typeof t.marker.opacity === 'number' ? t.marker.opacity : 0.82;
				t.marker = { ...t.marker, opacity: Math.min(baseOp, 0.24) };
			}

			const xAxis = t.xaxis ?? 'x';
			const yAxis = t.yaxis ?? 'y';
			const key = `${xAxis}:${yAxis}`;
			if (!grouped.has(key)) {
				grouped.set(key, {
					xAxis,
					yAxis,
					xs: [],
					ys: [],
					idxs: [],
					texts: [],
					seen: new Set()
				});
			}
			const grp = grouped.get(key)!;

			for (let k = 0; k < t.customdata.length; k++) {
				const idx = t.customdata[k];
				if (typeof idx !== 'number' || !brushed.has(idx)) continue;
				const xv = t.x[k];
				const yv = t.y[k];
				if (
					typeof xv !== 'number' ||
					typeof yv !== 'number' ||
					!Number.isFinite(xv) ||
					!Number.isFinite(yv)
				) {
					continue;
				}
				const ptKey = `${idx}:${xv.toFixed(4)}:${yv.toFixed(4)}`;
				if (grp.seen.has(ptKey)) continue;
				grp.seen.add(ptKey);
				grp.xs.push(xv);
				grp.ys.push(yv);
				grp.idxs.push(idx);
				const dVal = dept[idx];
				const customTxt =
					Array.isArray(t.text) && typeof t.text[k] === 'string' ? t.text[k] : null;
				grp.texts.push(
					customTxt ??
						`Selected @ ${Number.isFinite(dVal) ? fmtNum(dVal, 2) + 'm' : '#' + idx}<br>X: ${fmtNum(xv, 3)} | Y: ${fmtNum(yv, 3)}`
				);
			}
		}

		let firstSubplot = true;
		for (const grp of grouped.values()) {
			if (grp.xs.length === 0) continue;
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Selected (${grp.xs.length})`,
				meta: 'brushed-highlight',
				showlegend: firstSubplot,
				x: grp.xs,
				y: grp.ys,
				xaxis: grp.xAxis,
				yaxis: grp.yAxis,
				customdata: grp.idxs,
				text: grp.texts,
				hovertemplate: '%{text}<extra></extra>',
				marker: {
					size: 8,
					color: '#06B6D4',
					symbol: 'circle',
					opacity: 0.98,
					line: { color: '#0F172A', width: 1.5 }
				}
			});
			firstSubplot = false;
		}
	}

	$effect(() => {
		if (!PlotlyLib || !plotEl) return;
		const mode = effectiveMode;
		if (
			mode === 'porosity-comparison' ||
			mode === 'permeability-comparison' ||
			mode === 'perm-buckles' ||
			mode === 'mw-core-parity' ||
			mode === 'mw-missing-matrix' ||
			mode === 'mw-conditioning-audit'
		)
			return;
		void wellData.visibleIndices;
		void workbench.selectedZones;
		void workbench.depthFilter;
		void workbench.brushedDepthIndices;
		void depthDisplay.unit;

		const touchSampleFlagDeps = () => {
			void wellData.curves['COAL_FLAG'];
			void wellData.curves['COAL_FLAG_BASE'];
			void wellData.curves['VCOAL'];
			void wellData.curves['TIGHT_FLAG'];
			void wellData.curves['TIGHT_FLAG_BASE'];
			void wellData.curves['BADHOLE'];
			void wellData.curves['BAD_HOLE'];
			void wellData.curves['BAD_HOLE_FLAG'];
			void workbench.lithoParams.enableCoalFlagging;
			void workbench.lithoParams.enableTightFlagging;
			void workbench.lithoParams.tightMineral;
			void workbench.lithoParams.bypassManualOverrides;
			void workbench.lithoParams.manualOverrides;
		};

		if (mode === 'th-k' || mode === 'pef-k' || mode === 'pef-th-k') {
			touchSampleFlagDeps();
			void spectralReferences;
			void wellData.curves['POTA'];
			void wellData.curves['THOR'];
			void wellData.curves['PEF'];
			void wellData.curves[workbench.lithoParams.potassiumCurve];
			void wellData.curves[workbench.lithoParams.thoriumCurve];
			void workbench.lithoParams.potassiumCurve;
			void workbench.lithoParams.thoriumCurve;
			void wellData.curves['DEPT'];
			void wellData.curves['DEPTH'];
		} else if (mode === 'core-qc') {
			touchSampleFlagDeps();
			void wellData.coreComparison;
			void workbench.coreQcView;
			void workbench.corePoroCurve;
			void corePoroZoom;
		} else if (mode === 'perm-parity') {
			void projectData.permTransformResult;
			void projectData.permTransformResult?.perm_pred;
			void projectData.permTransformResult?.perm_core;
			void projectData.permTransformResult?.rock_flags;
			void projectData.selectedWellNames;
			void workbench.selectedZones;
			void workbench.depthFilter;
		} else if (mode === 'grain-density') {
			void wellData.coreSamples;
			void wellData.curves['CGD'];
			void wellData.curves['CGR'];
			void wellData.curves['GR'];
			void wellData.curves[workbench.scalParams.gd_driver_col];
			void workbench.scalParams.gd_driver_col;
			void workbench.scalParams.gd_plot_driver_col;
			void workbench.scalParams.gd_mode;
			void workbench.scalParams.gd_calibrated;
			void workbench.scalParams.gd_k;
			void workbench.scalParams.gd_rho_ma_clean;
			void workbench.scalParams.gd_driver_clean;
			void workbench.scalParams.gd_intercept;
			void workbench.scalParams.gd_coef;
			void workbench.scalParams.gd_center;
			void workbench.scalParams.gd_scale;
			for (const col of workbench.scalParams.gd_driver_cols) {
				void wellData.curves[col];
			}
			void wellData.curves['DEPT'];
			void wellData.curves['DEPTH'];
		} else if (mode === 'vsh-qc') {
			void wellData.vshComparison;
			void workbench.vshQcView;
			void workbench.vshCalibScope;
			void workbench.vshShaleCutoff;
			void workbench.vshSandCutoff;
			void workbench.lithoParams.grClean;
			void workbench.lithoParams.grClay;
		} else if (mode === 'nphi-rhob') {
			void wellData.curves['NPHI'];
			void wellData.curves['RHOB'];
			void wellData.curves['NPHI_ORI'];
			void wellData.curves['RHOB_ORI'];
			void wellData.curves['NPHI_NORM'];
			void wellData.curves['RHOB_NORM'];
			void wellData.curves['NPHI_ENV_CORR'];
			void wellData.curves['RHOB_ENV_CORR'];
			void wellData.curves['NPHI_QC_CONF'];
			void wellData.curves['RHOB_QC_CONF'];
			void wellData.curves['NPHI_ENH'];
			void wellData.curves['RHOB_ENH'];
			void wellData.curves['NPHI_HC'];
			void wellData.curves['RHOB_HC'];
			void wellData.curves['GR'];
			void wellData.curves['GR_ENV_CORR'];
			void wellData.curves['COAL_FLAG'];
			void wellData.curves['COAL_FLAG_BASE'];
			void wellData.curves['VCOAL'];
			void wellData.curves['TIGHT_FLAG'];
			void wellData.curves['TIGHT_FLAG_BASE'];
			void wellData.curves['BADHOLE'];
			void wellData.curves['BAD_HOLE'];
			void wellData.curves['BAD_HOLE_FLAG'];
			void wellData.curves['HC_FLAG'];
			void wellData.curves['RHOB_DEN_CORR'];
			void wellData.curves['DEN_CORR_FLAG'];
			void wellData.curves['NPHI_NEU_CORR'];
			void wellData.curves['NEU_CORR_FLAG'];
			void wellData.curves['DTC_CORR'];
			void wellData.curves['DTC_SYN'];
			void wellData.curves['DTC_CORR_FLAG'];
			void wellData.curves['DTS_CORR'];
			void wellData.curves['DTS_SYN'];
			void wellData.curves['DTS_CORR_FLAG'];
			void workbench.lithoParams.badholeTreatment;
			void workbench.lithoParams.badholeNphiScope;
			void wellData.curves['RHOB_IMP'];
			void wellData.curves['RHOB_IMP_FLAG'];
			void wellData.curves['NPHI_IMP'];
			void wellData.curves['NPHI_IMP_FLAG'];
			void wellData.curves['GR_IMP'];
			void workbench.envCorrParams.useEnvCorrected;
			void workbench.envCorrParams.confidenceWeighting;
			void workbench.lithoParams.useEditedLogs;
			void workbench.lithoParams.useImputedLogs;
			void workbench.lithoParams.useNormalizedLogs;
			void workbench.enhanceParams.useEnhancedLogs;
			void workbench.lithoParams.logCorrectionMode;
			void workbench.lithoParams.enableHcCorrection;
			void workbench.lithoParams.useHcCorrected;
			void workbench.lithoParams.model;
			void workbench.lithoParams.carbonateModel;
			void workbench.lithoParams.carbonateType;
			void workbench.lithoParams.carbonateMethod;
			void workbench.lithoParams.dryCalcNphi;
			void workbench.lithoParams.dryCalcRhob;
			void workbench.lithoParams.dryDoloNphi;
			void workbench.lithoParams.dryDoloRhob;
			void workbench.lithoParams.minerals;
			void workbench.lithoParams.drySandNphi;
			void workbench.lithoParams.drySandRhob;
			void workbench.lithoParams.drySiltNphi;
			void workbench.lithoParams.drySiltRhob;
			void workbench.lithoParams.dryClayNphi;
			void workbench.lithoParams.dryClayRhob;
			void workbench.lithoParams.fluidNphi;
			void workbench.lithoParams.fluidRhob;
			void workbench.lithoParams.siltLineAngle;
			void workbench.lithoParams.enableCoalFlagging;
			void workbench.lithoParams.enableTightFlagging;
			void workbench.lithoParams.tightMineral;
			void workbench.lithoParams.bypassManualOverrides;
			void workbench.lithoParams.manualOverrides;
			void workbench.lithoParams.coalRhobMax;
			void workbench.lithoParams.coalNphiMin;
		} else if (mode === 'rhob-pef') {
			touchSampleFlagDeps();
			void wellData.curves['PEF'];
			void wellData.curves['RHOB'];
			void wellData.curves['RHOB_HC'];
			void wellData.curves['GR'];
			void workbench.lithoParams.logCorrectionMode;
			void workbench.lithoParams.enableHcCorrection;
			void workbench.lithoParams.useHcCorrected;
			void workbench.lithoParams.carbonateLinearizePef;
			void workbench.lithoParams.dryCalcRhob;
			void workbench.lithoParams.dryDoloRhob;
			void workbench.lithoParams.dryClayRhob;
			void workbench.lithoParams.fluidRhob;
			void workbench.lithoParams.pefCalc;
			void workbench.lithoParams.pefDolo;
			void workbench.lithoParams.pefClay;
			void workbench.lithoParams.pefFluid;
		} else if (mode === 'thomas-stieber' || mode === 'klein-anisotropy') {
			touchSampleFlagDeps();
			void plotResizeTick;
			void wellData.curves['PHIT'];
			void wellData.curves['VSH_TS'];
			void wellData.curves['VCLAY'];
			void wellData.curves['VSHALE'];
			void wellData.curves['GR'];
			void wellData.curves['RT'];
			void wellData.curves['RD'];
			void wellData.curves['RDEP'];
			void wellData.curves['RDEEP'];
			void wellData.curves['LLD'];
			void wellData.curves['RV'];
			void wellData.curves['RH'];
			void wellData.curves['VSH_LAM'];
			void wellData.curves['VSH_DIS'];
			void wellData.curves['VSH_STR'];
			void wellData.curves['PHIT_SAND'];
			void wellData.curves['RSAND_TS'];
			void wellData.curves['TS_OOB_FLAG'];
			void wellData.tops;
			void workbench.tsParams.mode;
			void workbench.tsParams.vshSource;
			void workbench.tsParams.vclayShaleEndpoint;
			void workbench.tsParams.activeZone;
			void workbench.tsParams.zoneParams;
			void workbench.tsParams.showContextZones;
			void workbench.tsParams.xplotColorBy;
			void workbench.tsParams.drySandPoro;
			void workbench.tsParams.dryShalePoro;
			void workbench.tsParams.rsand;
			void workbench.tsParams.rvShale;
			void workbench.tsParams.rhShale;
			void showTsStructuralGrid;
		} else if (mode === 'histogram') {
			touchSampleFlagDeps();
			const cName = workbench.selectedQaqcCurve || 'GR';
			void wellData.curves[cName];
			void wellData.curves[`${cName}_ORI`];
			void wellData.stats[cName];
		} else if (mode === 'temp-pressure') {
			void wellData.curves;
			void wellData.header;
			void wellData.pressureTests;
			void wellData.tops;
			void depthDisplay.unit;
			void workbench.tempPlotUnit;
			void workbench.presPlotUnit;
			void workbench.envCorrParams.mudWeight;
			void workbench.envCorrParams.surfaceTemp;
			void workbench.envCorrParams.tempGrad;
			void workbench.envCorrParams.offshore;
			void workbench.envCorrParams.waterDepth;
			void workbench.envCorrParams.seabedTempC;
			void workbench.projectId;
			void workbench.wellId;
			void wellData.wellLoadGeneration;
		} else if (mode === 'depth-alignment-qc') {
			void wellData.curves;
			void depthDisplay.unit;
			void workbench.depthAlignViewMode;
			void workbench.depthAlignFocusCurve;
			void workbench.depthAlignParams.referenceCurve;
			void workbench.depthAlignParams.maxShiftM;
			void workbench.depthAlignParams.excludeBadhole;
			void workbench.projectId;
			void workbench.wellId;
			void wellData.wellLoadGeneration;
		} else if (mode === 'env-corr-qc') {
			void wellData.curves;
			void depthDisplay.unit;
			void workbench.envQcViewMode;
			void workbench.envQcTrackFilter;
			void workbench.envQcShowSigma;
			void workbench.envQcShowFluidRes;
			void workbench.envCorrParams.bitsizeDefault;
			void workbench.envCorrParams.washoutThold;
			void workbench.envCorrParams.mudType;
			void workbench.envCorrParams.salinityPpm;
			void workbench.envCorrParams.rmf;
			void workbench.envCorrParams.rmfTempC;
			void workbench.envCorrParams.formationSalinityPpm;
			void workbench.envCorrParams.surfaceTemp;
			void workbench.envCorrParams.tempGrad;
			void workbench.envCorrParams.offshore;
			void workbench.envCorrParams.waterDepth;
			void workbench.envCorrParams.seabedTempC;
			void workbench.projectId;
			void workbench.wellId;
			void wellData.wellLoadGeneration;
		} else if (mode === 'rhob-recon-qc') {
			void wellData.curves;
			void wellData.coreSamples;
			void depthDisplay.unit;
			void workbench.rhobReconQcViewMode;
			void workbench.rhobReconQcDepthTrackGroup;
			void workbench.rhobReconQcImpactTrack;
			void workbench.rhobReconQcCurve;
			void workbench.badholeRhobParams.method;
			void workbench.badholeRhobParams.nphiScope;
			void workbench.badholeRhobParams.dtcScope;
			void workbench.badholeRhobParams.dtsScope;
			void workbench.lithoParams.badholeRhobMethod;
			void workbench.lithoParams.badholeNphiScope;
			void workbench.lithoParams.badholeTreatment;
			void workbench.badholeRhobLastMeta;
			void workbench.lithoParams.drySandRhob;
			void workbench.lithoParams.dryCalcRhob;
			void workbench.lithoParams.dryDoloRhob;
			void workbench.lithoParams.fluidRhob;
			void workbench.envCorrParams.useEnvCorrected;
			void workbench.enhanceParams.useEnhancedLogs;
			void workbench.lithoParams.useImputedLogs;
			void workbench.projectId;
			void workbench.wellId;
			void wellData.wellLoadGeneration;
		} else if (mode === 'imputation-qc') {
			void wellData.curves;
			void depthDisplay.unit;
			void workbench.imputationQcViewMode;
			void workbench.imputationQcTargetCurve;
			void workbench.imputationQcShowSyn;
			void workbench.imputationQcActiveGapIdx;
			void imputationQcZoomResetRev;
			void workbench.imputationSummaries;
			void workbench.imputationPreviewActive;
			void workbench.projectId;
			void workbench.wellId;
			void wellData.wellLoadGeneration;
		} else if (mode === 'hc-corr-qc') {
			void wellData.curves;
			void wellData.coreSamples;
			void depthDisplay.unit;
			void workbench.hcQcViewMode;
			void workbench.hcQcImpactTrack;
			void workbench.hcQcShowFluidProps;
			void workbench.lithoParams.logCorrectionMode;
			void workbench.lithoParams.hcCorrectionMethod;
			void workbench.lithoParams.hcFluidMode;
			void workbench.lithoParams.model;
			void workbench.lithoParams.drySandNphi;
			void workbench.lithoParams.drySandRhob;
			void workbench.lithoParams.drySiltNphi;
			void workbench.lithoParams.drySiltRhob;
			void workbench.lithoParams.dryClayNphi;
			void workbench.lithoParams.dryClayRhob;
			void workbench.lithoParams.fluidNphi;
			void workbench.lithoParams.fluidRhob;
			void workbench.lithoParams.rhoWater;
			void workbench.lithoParams.rhoHc;
			void workbench.lithoParams.hiHc;
			void workbench.lithoParams.hcHiAuto;
			void workbench.lithoParams.hcFluidType;
			void workbench.lithoParams.hcShaleCutoff;
			void workbench.lithoParams.hcMaxShc;
			void workbench.lithoParams.hcUseFiltrateInCrossplot;
			void workbench.lithoParams.enableCoalFlagging;
			void workbench.lithoParams.coalRhobMax;
			void workbench.lithoParams.coalNphiMin;
			void workbench.lithoParams.hcUseApparentDensity;
			void workbench.envCorrParams.useEnvCorrected;
			void workbench.envCorrParams.confidenceWeighting;
			void workbench.envCorrParams.mudType;
			void workbench.envCorrParams.salinityPpm;
			void wellData.holeSections;
			void wellData.header;
			void workbench.lithoParams.useNormalizedLogs;
			void workbench.lithoParams.useImputedLogs;
			void workbench.lithoParams.useEditedLogs;
			void workbench.projectId;
			void workbench.wellId;
			void wellData.wellLoadGeneration;
		} else if (mode === 'curve-depth') {
			void wellData.curves;
			void workbench.selectedQaqcCurve;
			void workbench.qaqcEditorMode;
			void workbench.qaqcSpliceRuns;
			void workbench.qaqcEditComparison;
			void workbench.projectId;
			void workbench.wellId;
			void wellData.wellLoadGeneration;
		} else if (mode === 'sw-comparison') {
			void wellData.curves['DEPT'];
			void wellData.curves['DEPTH'];
			void wellData.curves['RT'];
			void wellData.curves['RD'];
			void wellData.curves['RDEP'];
			void wellData.curves['LLD'];
			void wellData.curves['RW'];
			void wellData.curves['M_STAR'];
			void wellData.curves['M_CALC'];
			void wellData.curves['N_CALC'];
			void wellData.curves['A_CALC'];
			void wellData.curves['PHIT'];
			void wellData.curves['PHIE'];
			void wellData.curves['PHIT_SH'];
			void wellData.curves['PHID'];
			void wellData.curves['NPHI'];
			void wellData.curves['NPHI_ENH'];
			void wellData.curves['NPHI_HC'];
			void wellData.curves['RHOB'];
			void wellData.curves['RHOB_ENH'];
			void wellData.curves['RHOB_HC'];
			void wellData.curves['CPORE'];
			void wellData.curves['CSW'];
			void wellData.curves['SW_CORE'];
			void wellData.curves['QV'];
			void wellData.curves['QVN'];
			void wellData.curves['QV_CORE'];
			void wellData.curves['VSHALE'];
			void wellData.curves['VCLAY'];
			void wellData.curves['VSILT'];
			void wellData.curves['COAL_FLAG'];
			void wellData.curves['VCOAL'];
			void wellData.curves['SWT_ARCHIE'];
			void wellData.curves['SWT_WAXMAN'];
			void wellData.curves['SWT_SIMANDOUX'];
			void wellData.curves['SWT_INDONESIAN'];
			void wellData.curves['SWT_DUAL_WATER'];
			void wellData.curves['SWE_ARCHIE'];
			void wellData.curves['SWE_WAXMAN'];
			void wellData.curves['SWE_SIMANDOUX'];
			void wellData.curves['SWE_INDONESIAN'];
			void wellData.curves['SWE_DUAL_WATER'];
			void wellData.curves['SWB'];
			void wellData.curves['RWB'];
			void swCompBasisMode;
			void wellData.coreSamples;
			void workbench.enhanceParams.useEnhancedLogs;
			void workbench.lithoParams.useImputedLogs;
			void workbench.lithoParams.logCorrectionMode;
			void workbench.lithoParams.enableHcCorrection;
			void workbench.lithoParams.useHcCorrected;
			void workbench.saturationParams.method;
			void workbench.saturationParams.a;
			void workbench.saturationParams.m;
			void workbench.saturationParams.applyContinuousM;
			void workbench.saturationParams.continuousMModel;
			void workbench.saturationParams.waterLegFitSlope;
			void workbench.saturationParams.waterLegFitIntercept;
			void workbench.saturationParams.qvMethod;
			void workbench.saturationParams.rsh;
			void workbench.saturationParams.swbMode;
			void workbench.saturationParams.swb;
			void workbench.saturationParams.rwbMode;
			void workbench.saturationParams.rwb;
			void workbench.saturationParams.swPayCutoff;
		} else if (mode === 'toc-tracks') {
			void wellData.curves['DEPT'];
			void wellData.curves['DEPTH'];
			void wellData.curves['VSHALE'];
			void wellData.curves['VCLAY'];
			void wellData.curves['VSILT'];
			void wellData.curves['COAL_FLAG'];
			void wellData.curves['VCOAL'];
			void wellData.curves['VSH_GR'];
			void wellData.curves['RT'];
			void wellData.curves['RD'];
			void wellData.curves['RDEP'];
			void wellData.curves['LLD'];
			void wellData.curves['AHT90'];
			void wellData.curves['DELTA_LOG_R'];
			void wellData.curves['DTC'];
			void wellData.curves['DT'];
			void wellData.curves['RHOB'];
			void wellData.curves['RHOB_HC'];
			void wellData.curves['NPHI'];
			void wellData.curves['NPHI_HC'];
			void wellData.curves['TOC'];
			void wellData.curves['TOC_PASSEY'];
			void wellData.coreSamples;
			void workbench.tocParams.porosityType;
			void workbench.tocParams.rBaseline;
			void workbench.tocParams.poroBaseline;
			void wellData.curves['VSHALE'];
			void wellData.curves['VCLAY'];
			void wellData.curves['VSILT'];
			void wellData.curves['COAL_FLAG'];
			void wellData.curves['VCOAL'];
			void wellData.curves['SWE_SIMANDOUX'];
			void wellData.curves['SWE_INDONESIAN'];
			void wellData.curves['SWT_ARCHIE'];
			void wellData.curves['SWT_WAXMAN'];
			void wellData.curves['SWT_DUAL_WATER'];
			void workbench.saturationParams.method;
			void workbench.saturationParams.m;
			void workbench.saturationParams.waterSalinity;
			void workbench.saturationParams.useFluidSystems;
			void projectData.fluidSystems;
			void workbench.saturationParams.surfaceTemp;
			void workbench.saturationParams.tempGradient;
			void workbench.saturationParams.rwMode;
			void workbench.saturationParams.rwPickett;
			void workbench.saturationParams.measSystem;
			void workbench.lithoParams.model;
			void workbench.selectedZones;
			void workbench.depthFilter;
			void wellData.visibleIndices;
			void wellData.tops;
			void wellData.curves['M_CALC'];
			void wellData.curves['M_CONTINUOUS'];
			void workbench.saturationParams.applyContinuousM;
			void workbench.saturationParams.continuousMModel;
			void workbench.saturationParams.waterLegFitSlope;
			void workbench.saturationParams.waterLegFitIntercept;
		} else if (mode === 'mud-gas') {
			void wellData.curves['DEPT'];
			void wellData.curves['DEPTH'];
			void wellData.curves['TGAS'];
			void wellData.curves['TG'];
			void wellData.curves['C1'];
			void wellData.curves['C2'];
			void wellData.curves['C3'];
			void wellData.curves['IC4'];
			void wellData.curves['NC4'];
			void wellData.curves['C4'];
			void wellData.curves['IC5'];
			void wellData.curves['NC5'];
			void wellData.curves['C5'];
			void wellData.curves['GAS_WH'];
			void wellData.curves['GAS_BH'];
			void wellData.curves['GAS_CH'];
			void wellData.curves['HC_TYPE_FLAG'];
			void wellData.header;
			void wellData.mudGasPeaks;
			void wellData.visibleIndices;
			void depthDisplay.unit;
			void workbench.saturationParams.mudGasMinTotal;
			void workbench.depthFilter;
		} else if (mode === 'water-leg-m') {
			touchSampleFlagDeps();
			void wellData.curves['DEPT'];
			void wellData.curves['DEPTH'];
			void wellData.curves['RT'];
			void wellData.curves['RD'];
			void wellData.curves['RDEP'];
			void wellData.curves['LLD'];
			void wellData.curves['PHIT'];
			void wellData.curves['PHIE'];
			void wellData.curves['VSHALE'];
			void wellData.curves['VCLAY'];
			void wellData.curves['RW'];
			void wellData.curves['PHIT_SH'];
			void wellData.curves['SWB'];
			void wellData.curves['RWB'];
			void workbench.saturationParams.continuousMModel;
			void workbench.saturationParams.waterLegIntervalMode;
			void workbench.saturationParams.waterLegSelectedZone;
			void workbench.saturationParams.waterLegTopDepth;
			void workbench.saturationParams.waterLegBottomDepth;
			void workbench.saturationParams.waterLegMethod;
			void workbench.saturationParams.waterLegVshCutoff;
			void workbench.saturationParams.fwl;
			void workbench.saturationParams.rsh;
			void workbench.saturationParams.swbMode;
			void workbench.saturationParams.swb;
			void workbench.saturationParams.rwbMode;
			void workbench.saturationParams.rwb;
			void workbench.saturationParams.surfaceTemp;
			void workbench.saturationParams.tempGradient;
			void workbench.saturationParams.waterSalinity;
			void workbench.saturationParams.useFluidSystems;
			void projectData.fluidSystems;
			void workbench.saturationParams.rwMode;
			void workbench.saturationParams.rwPickett;
			void wellData.tops;
			void wellData.visibleIndices;
		} else if (mode === 'bqv') {
			touchSampleFlagDeps();
			void wellData.curves['RT'];
			void wellData.curves['PHIT'];
			void wellData.curves['VCLAY'];
			void wellData.curves['VSHALE'];
			void wellData.curves['PHIT_SAND'];
			void wellData.curves['RSAND_TS'];
			void wellData.curves['VSH_DIS'];
			void wellData.curves['VSH_LAM'];
			void wellData.curves['PHIT_SH'];
			void workbench.lithoParams.model;
			void workbench.tsParams.useInSaturation;
			void workbench.saturationParams.fwl;
			void workbench.saturationParams.bqvBelowFwlOnly;
			void workbench.saturationParams.m;
			void workbench.saturationParams.a;
			void workbench.saturationParams.rwMode;
			void workbench.saturationParams.rwPickett;
			void workbench.saturationParams.measSystem;
			void workbench.saturationParams.waterSalinity;
			void workbench.saturationParams.useFluidSystems;
			void projectData.fluidSystems;
			void workbench.saturationParams.surfaceTemp;
			void workbench.saturationParams.tempGradient;
			void workbench.saturationParams.bqvReferenceDepth;
			void workbench.saturationParams.bqvFitMode;
			void workbench.saturationParams.bqvManualSlope;
			void workbench.saturationParams.bqvManualIntercept;
			void workbench.saturationParams.bqvIntervalMode;
			void workbench.saturationParams.bqvSelectedZone;
			void workbench.saturationParams.bqvTopDepth;
			void workbench.saturationParams.bqvBottomDepth;
			void workbench.saturationParams.bqvPinnedIndices;
			void wellData.tops;
			void depthDisplay.unit;
		} else if (mode === 'fluid-typing') {
			touchSampleFlagDeps();
			for (const c of [
				'NPHI',
				'RHOB',
				'DTC',
				'DTS',
				'RHO_HC',
				'GAS_FLAG',
				'OIL_FLAG',
				'UNC_FLAG',
				'FLUID_TYPE',
				'SWT',
				'SWE',
				'PHIT',
				'PHIE',
				'VSHALE',
				'VCLAY',
				'DEPT',
				'DEPTH'
			]) {
				void wellData.curves[c];
			}
			void workbench.fluidTypingView;
			void workbench.saturationParams.method;
			void workbench.saturationParams.fluidTypingMethod;
			void workbench.saturationParams.gasCrossoverCutoff;
			void workbench.saturationParams.rhoHcCutoff;
			void workbench.saturationParams.vpVsCutoff;
			void workbench.saturationParams.allowUnconfirmed;
			void workbench.saturationParams.phitCutoff;
			void workbench.saturationParams.vshCutoff;
			void workbench.saturationParams.swPayCutoff;
			void workbench.lithoParams.model;
			void workbench.lithoParams.carbonateModel;
			void workbench.lithoParams.carbonateType;
			void workbench.lithoParams.drySandRhob;
			void workbench.lithoParams.dryCalcRhob;
			void workbench.lithoParams.dryDoloRhob;
			void workbench.lithoParams.fluidNphi;
			void workbench.lithoParams.fluidRhob;
		} else if (mode === 'bulk-vol-qc') {
			for (const c of [
				'PHIT',
				'PHIE',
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
				'GAS_FLAG',
				'OIL_FLAG',
				'UNC_FLAG',
				'VGAS',
				'VOIL',
				'VUNC',
				'SWIRR',
				'BADHOLE',
				'ROCK_FLAG',
				'DRT',
				'DEPT',
				'DEPTH'
			]) {
				void wellData.curves[c];
			}
			void bulkVolQcViewMode;
			void bulkVolQcColorBy;
			void bulkVolQcBasis;
			void wellData.holeSections;
			void wellData.flushedZoneQc;
			void wellData.tops;
			void wellData.zonesColumn;
			void workbench.saturationParams.method;
			void workbench.saturationParams.flushExponent;
			void workbench.saturationParams.phitCutoff;
			void workbench.saturationParams.swPayCutoff;
			void depthDisplay.unit;
		} else if (mode === 'pickett') {
			touchSampleFlagDeps();
			void pickettView;
			void hingleYAxis;
			void hingleRhoMaOverride;
			void hingleDtMaOverride;
			void wellData.curves['PHIT'];
			void wellData.curves['RHOB'];
			void wellData.curves['DTC'];
			void wellData.curves['RT'];
			void wellData.curves['VCLAY'];
			void wellData.curves['GR'];
			void wellData.curves['RW'];
			void wellData.tops;
			void projectData.fluidSystems;
			void workbench.saturationParams.rwMode;
			void workbench.saturationParams.useFluidSystems;
			void workbench.saturationParams.waterSalinity;
			void workbench.saturationParams.rwPickett;
			void workbench.saturationParams.a;
			void workbench.saturationParams.m;
			void workbench.saturationParams.n;
			void workbench.lithoParams.model;
			void workbench.lithoParams.carbonateType;
			void workbench.lithoParams.drySandRhob;
			void workbench.lithoParams.dryCalcRhob;
			void workbench.lithoParams.dryDoloRhob;
			void workbench.lithoParams.fluidRhob;
			void workbench.lithoParams.sonicFluidDt;
		} else if (mode === 'relperm') {
			void workbench.scalResult;
			void wellData.projectScalKr;
			void wellData.scalKr;
			void projectData.relpermFluidSystem;
			void projectData.relpermPlotScale;
			void projectData.relpermPlotSpace;
			void projectData.relpermGasXAxis;
			void projectData.relpermShowWelge;
			void projectData.relpermShowUncertainty;
			void projectData.relpermShowHysteresis;
			void projectData.relpermThreePhaseModel;
			void projectData.relpermSyncKroEndpoint;
			void projectData.relpermExcludedTests;
			void projectData.relpermProcess;
			void projectData.relpermMethods;
			void workbench.relpermActiveRt;
			void workbench.scalParams.swirr;
			void workbench.scalParams.sor;
			void workbench.scalParams.sgc;
			void workbench.scalParams.sorg;
			void workbench.scalParams.sgr;
			void workbench.scalParams.krw_max;
			void workbench.scalParams.kro_max;
			void workbench.scalParams.krg_max;
			void workbench.scalParams.krog_max;
			void workbench.scalParams.nw;
			void workbench.scalParams.no;
			void workbench.scalParams.ng;
			void workbench.scalParams.nog;
			void workbench.scalParams.mu_w;
			void workbench.scalParams.mu_o;
			void workbench.scalParams.mu_g;
		} else if (mode === 'swirr-fit') {
			void projectData.swirrResult;
			void projectData.selectedWellNames;
			void workbench.selectedZones;
			void workbench.depthFilter;
			void projectData.swirrConfig.equationType;
			void projectData.swirrConfig.fitScope;
			void projectData.swirrConfig.extractionMode;
			void projectData.swirrConfig.referencePcPsi;
			void projectData.swirrConfig.swirrMin;
			void projectData.swirrConfig.swirrMax;
			void projectData.swirrConfig.rules;
			void projectData.swirrConfig.excludedPlugIds;
			void projectData.swirrConfig.excludedScalPointIds;
			void projectData.swirrConfig.methods;
			void projectData.swirrConfig.cycles;
			void projectData.scalFluidLabOverrides;
			void projectData.selectedScalPointIds;
			void projectData.scalFitResult;
			void projectData.shfResult;
			void projectData.shfParams.calibrationSource;
			void projectData.shfParams.chooB0;
			void projectData.shfParams.chooColorBy;
			void projectData.shfParams.chooPlotView;
			void projectData.shfParams.pseudoJForm;
			void projectData.shfParams.pseudoJPair;
			void projectData.shfParams.pseudoJOverlayScal;
			void projectData.shfParams.model;
			void projectData.shfParams.jSatMode;
			void projectData.shfParams.jNonCrossing;
			void projectData.shfParams.swirrSource;
			void projectData.shfParams.zoneGroups;
			void projectData.shfParams.activeSystem;
			void projectData.shfParams.fwlByZone;
			void projectData.shfOptParams.solvePerZone;
			void workbench.scalResult;
			void wellData.projectScalKr;
			void wellData.scalKr;
			void projectData.relpermFluidSystem;
			void projectData.relpermPlotScale;
			void projectData.relpermPlotSpace;
			void projectData.relpermGasXAxis;
			void projectData.relpermShowWelge;
			void projectData.relpermShowUncertainty;
			void projectData.relpermShowHysteresis;
			void projectData.relpermThreePhaseModel;
			void projectData.relpermSyncKroEndpoint;
			void projectData.relpermExcludedTests;
			void projectData.relpermProcess;
			void projectData.relpermMethods;
			void workbench.relpermActiveRt;
			void workbench.scalParams.model;
			void workbench.scalParams.sgc;
			void workbench.scalParams.sorg;
			void workbench.scalParams.sgr;
			void workbench.scalParams.krg_max;
			void workbench.scalParams.krog_max;
			void workbench.scalParams.ng;
			void workbench.scalParams.nog;
			void workbench.scalParams.swirr;
			void workbench.scalParams.sor;
			void workbench.scalParams.krw_max;
			void workbench.scalParams.kro_max;
			void workbench.scalParams.nw;
			void workbench.scalParams.no;
			void workbench.scalParams.mu_w;
			void workbench.scalParams.mu_o;
			void workbench.swirrCrossplotTab;
			void workbench.poreThroatClipY;
			void workbench.poreThroatShowClasses;
			void workbench.poreThroatMicroMesoUm;
			void workbench.poreThroatMesoMacroUm;
			void swirrLogY;
			void shfLogScale;
			void projectData.scalGroupMode;
			void projectData.scalConnectPlugs;
			void projectData.scalShowSampleLabels;
			void projectData.focusedScalPlugId;
			void projectData.scalFilterRockType;
			void projectData.shfParams.swirrSource;
			void projectData.shfParams.fitScope;
			void projectData.shfParams.jSatMode;
			void projectData.shfParams.ift;
			void projectData.shfParams.theta;
			void projectData.swirrConfig.plugRtOverrides;
			void projectData.swirrConfig.pointRtOverrides;
			void projectData.swirrConfig.plugFluidOverrides;
			void projectData.drtMethod;
			void projectData.fziCutoffs;
			void projectData.winlandCutoffs;
			void projectData.luciaCutoffs;
			void projectData.vshaleCutoffs;
		} else {
			touchSampleFlagDeps();
			void wellData.curves;
			void projectData.selectedWellNames;
			void workbench.selectedZones;
			void workbench.depthFilter;
			void projectData.drtMethod;
			void projectData.fziCutoffs;
			void projectData.winlandCutoffs;
			void projectData.luciaCutoffs;
			void projectData.vshaleCutoffs;
			void projectData.rockTypingPlotView;
			void projectData.permTransformPlotView;
			void projectData.permTransformCloudShowSimOverlay;
			void projectData.rockTypingColorBy;
			void projectData.drtVshCurve;
			void workbench.lithoParams.model;
			void workbench.lithoParams.drySandNphi;
			void workbench.lithoParams.drySandRhob;
			void workbench.lithoParams.drySiltNphi;
			void workbench.lithoParams.drySiltRhob;
			void workbench.lithoParams.dryClayNphi;
			void workbench.lithoParams.dryClayRhob;
			void workbench.lithoParams.fluidNphi;
			void workbench.lithoParams.fluidRhob;
			void projectData.drtIncludeNonReservoir;
			void projectData.drtNonResVshCutoff;
			void projectData.drtCutoffMethod;
			void projectData.useInterparticlePorosity;
			void projectData.luciaVuggyOverride;
			void projectData.phiSecCutoff;
			void projectData.drtDataSource;
			void projectData.drtLogPoroCurve;
			void projectData.permTransformDataSource;
			void projectData.permTransformLogPoroCurve;
			void workbench.corePoroCurve;
			void projectData.rockTypingResult;
			void projectData.permTransformResult;
			void projectData.permTransformResult?.fits;
			void projectData.permTransformResult?.global_fit;
			void projectData.permTransformFitScope;
			void projectData.permTransformEquationType;
			void projectData.permTransformExtraPredictors;
			void projectData.permTransformVshCurve;
			void projectData.permTransformConstrainPhysical;
			void projectData.scalFitResult;
			void projectData.shfResult;
			void projectData.swirrConfig.excludedScalPointIds;
			void projectData.swirrConfig.methods;
			void projectData.swirrConfig.cycles;
			void projectData.scalFluidLabOverrides;
			void projectData.shfParams.jNonCrossing;
			void projectData.selectedScalPointIds;
			void projectData.scalGroupMode;
			void projectData.scalConnectPlugs;
			void projectData.scalShowSampleLabels;
			void projectData.focusedScalPlugId;
			void projectData.scalFilterRockType;
			void projectData.shfParams.swirrSource;
			void projectData.shfParams.fitScope;
			void projectData.shfParams.jSatMode;
			void projectData.shfParams.fwl;
			void projectData.shfParams.fwlByZone;
			void projectData.shfParams.model;
			void projectData.shfOptResult;
			void projectData.swirrConfig.plugRtOverrides;
			void projectData.swirrConfig.pointRtOverrides;
			void projectData.swirrConfig.plugFluidOverrides;
			void shfView;
			void shfLogScale;
			void projectData.multiWellQaqcResult;
			void workbench.selectedQaqcCurve;
			void workbench.mwQaqcGroupBy;
			void workbench.mwQaqcPlotType;
			void workbench.mwQaqcCompareMode;
			void workbench.mwQaqcExcludeBadhole;
			void workbench.mwQaqcLogScale;
		}

		let cancelled = false;
		const rafId = requestAnimationFrame(() => {
			if (cancelled || !PlotlyLib || !plotEl) return;
			const { traces, layout, swCompHeaderTracks: nextSwHeaders } = untrack(() => {
				const res = buildCrossplot() as {
					traces: any[];
					layout: any;
					swCompHeaderTracks?: SwCompHeaderTrack[];
				};
				applyBrushedSelectionOverlay(res.traces);
				return res;
			});
			swCompHeaderTracks =
				mode === 'sw-comparison' ||
				mode === 'hc-corr-qc' ||
				mode === 'rhob-recon-qc' ||
				mode === 'imputation-qc'
					? (nextSwHeaders ?? [])
					: [];
			emptyPlotMessage = untrack(() => getEmptyPlotMessage(mode, traces));
			layout.autosize = true;
			const depthPlot =
				(mode === 'depth-alignment-qc' && workbench.depthAlignViewMode === 'drift') ||
				mode === 'env-corr-qc' ||
				(mode === 'hc-corr-qc' && workbench.hcQcViewMode !== 'vectors') ||
				(mode === 'rhob-recon-qc' &&
					workbench.rhobReconQcViewMode !== 'parity' &&
					workbench.rhobReconQcViewMode !== 'xplot') ||
				(mode === 'imputation-qc' && workbench.imputationQcViewMode === 'depth') ||
				mode === 'enhanced-vs-raw' ||
				mode === 'temp-pressure' ||
				mode === 'curve-depth' ||
				mode === 'sw-comparison' ||
				mode === 'toc-tracks' ||
				(mode === 'shf' &&
					!(
						workbench.scope === 'multi-well' &&
						(shfView === 'scal_fit' || shfView === 'fwl_diag')
					)) ||
				(mode === 'core-qc' && workbench.coreQcView !== 'dual') ||
				(mode === 'vsh-qc' && workbench.vshQcView !== 'gr-fit');
			if (depthPlot && !layout.uirevision) {
				layout.uirevision = `${mode}-${workbench.projectId}-${workbench.wellId}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}-${workbench.coreQcView}-${workbench.corePoroCurve}-${workbench.vshQcView}`;
			} else if (
				!layout.uirevision &&
				mode &&
				workbench.scope === 'single-well' &&
				brushSupportFor(mode, 'single-well') === 'lasso'
			) {
				// Scatter views rebuild on every brush change; a stable revision key keeps the
				// user's zoom, pan and lasso/select tool across those rebuilds.
				// The axis type and title are part of the key, so zoom resets when an axis changes meaning.
				const axisSignature = ['xaxis', 'yaxis']
					.map((axisName) => {
						const axis = layout[axisName];
						const title = typeof axis?.title === 'string' ? axis.title : (axis?.title?.text ?? '');
						return `${axis?.type ?? ''}:${title}`;
					})
					.join('|');
				layout.uirevision = `${mode}-xy-${workbench.projectId}-${workbench.wellId}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}-${axisSignature}`;
			}
			const visibleLegendTraces = traces.filter(
				(t: any) => t.showlegend !== false && t.name
			).length;
			const hasTraceColorbar = traces.some(
				(t: any) => Boolean(t?.marker?.showscale || t?.marker?.colorbar)
			);
			const isCloudQcPlot =
				mode === 'phi-k' &&
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'perm-transform' &&
				projectData.permTransformPlotView === 'cloud-qc' &&
				Boolean(projectData.permTransformResult?.cloud_diagnostics);
			if (
				visibleLegendTraces > 5 &&
				!hasTraceColorbar &&
				!isCloudQcPlot &&
				mode !== 'core-qc' &&
				mode !== 'perm-parity' &&
				mode !== 'sw-comparison' &&
				mode !== 'depth-alignment-qc' &&
				mode !== 'env-corr-qc' &&
				mode !== 'hc-corr-qc' &&
				mode !== 'rhob-recon-qc' &&
				mode !== 'imputation-qc' &&
				mode !== 'temp-pressure'
			) {
				layout.legend = {
					orientation: 'v',
					x: 1.01,
					y: 1,
					xanchor: 'left',
					yanchor: 'top',
					font: { family: 'Inter', size: 10, color: '#334155' }
				};
			}
			// Promote dense marker-only scatter clouds (>2,000 points) to WebGL scattergl
			// so student laptops stay responsive on 5k-30k sample crossplots while keeping
			// small traces, lines, fills, text labels, and publication SVG export unchanged.
			const renderTraces = traces.map((t: any) => {
				return t &&
					t.type === 'scatter' &&
					t.mode === 'markers' &&
					!t.fill &&
					Array.isArray(t.x) &&
					t.x.length > 2000
					? { ...t, type: 'scattergl' }
					: t;
			});
			untrack(() =>
				PlotlyLib.react(plotEl, renderTraces, layout, {
					responsive: true,
					displaylogo: false,
					scrollZoom: depthPlot,
					modeBarButtonsToAdd: ['lasso2d', 'select2d'],
					toImageButtonOptions: {
						format: 'png',
						scale: 3
					}
				})
			).then(() => {
				if (cancelled || !plotEl) return;
				for (const axisName of [
					'xaxis',
					'xaxis2',
					'xaxis3',
					'xaxis4',
					'xaxis5',
					'xaxis6',
					'xaxis7',
					'yaxis',
					'yaxis2'
				]) {
					const axisLayout = layout[axisName];
					const fullAxis = (plotEl as any)._fullLayout?.[axisName];
					if (!axisLayout || !fullAxis) continue;
					const initialRange = Array.isArray(axisLayout.range)
						? axisLayout.range
						: fullAxis.range;
					if (Array.isArray(initialRange) && initialRange.length === 2) {
						fullAxis._rangeInitial0 = initialRange[0];
						fullAxis._rangeInitial1 = initialRange[1];
					}
				}
				if (!eventsBound && plotEl) {
					eventsBound = true;
					(plotEl as any).on('plotly_selected', (ev: any) => {
						if (!ev || !ev.points) {
							return;
						}
						if (!ev.range && !ev.lassoPoints && ev.points.length === 0) {
							return;
						}
						const selected = new Set<number>();
						const selectedScalPts = new Set<string>();
						for (const pt of ev.points) {
							if (typeof pt.customdata === 'number') {
								selected.add(pt.customdata);
							} else if (
								typeof pt.customdata === 'string' &&
								pt.customdata.startsWith('scal_pt::')
							) {
								selectedScalPts.add(pt.customdata.slice('scal_pt::'.length));
							}
						}
						if (selectedScalPts.size > 0) {
							projectData.setSelectedScalPoints(Array.from(selectedScalPts));
						} else if (selected.size > 0 && brushSupport !== 'none') {
							workbench.setBrushedIndices(Array.from(selected));
						}
					});
					(plotEl as any).on('plotly_deselect', () => {
						workbench.setBrushedIndices([]);
						if (projectData.selectedScalPointIds.length > 0) {
							projectData.setSelectedScalPoints([]);
						}
					});
					// Click-to-place endpoint on NPHI-RHOB or Thomas-Stieber crossplot when an endpoint is armed
					(plotEl as any).on('plotly_click', (ev: any) => {
						if (!activeEndpointKey) {
							const pt = ev?.points?.[0];
							if (
								typeof pt?.customdata === 'string' &&
								pt.customdata.startsWith('scal_pt::')
							) {
								const rawPtId = pt.customdata.slice('scal_pt::'.length);
								const parts = rawPtId.split('::');
								const plugId =
									parts.length >= 3
										? `${parts[0]}::${parts[1]}`
										: parts.length === 2
											? projectData.normalizeScalPlugId(parts[0])
											: '';
								if (plugId && Boolean(ev?.event?.altKey)) {
									projectData.toggleFocusedScalPlug(plugId);
									return;
								}
								const isPlugExcluded =
									plugId &&
									(projectData.swirrConfig.excludedPlugIds || []).some(
										(id) => projectData.normalizeScalPlugId(id) === plugId
									);
								if (
									plugId &&
									(projectData.scalClickFilterTarget === 'plug' ||
										Boolean(ev?.event?.shiftKey) ||
										isPlugExcluded)
								) {
									projectData.toggleSwirrPlugExclusion(plugId);
								} else {
									projectData.toggleScalPointExclusion(rawPtId);
								}
								return;
							}
							if (
								effectiveMode === 'swirr-fit' &&
								typeof pt?.customdata === 'string' &&
								pt.customdata.includes(':')
							) {
								projectData.toggleSwirrPlugExclusion(pt.customdata);
								return;
							}
							if (
								(effectiveMode === 'core-qc' ||
									effectiveMode === 'vsh-qc' ||
									effectiveMode === 'env-corr-qc' ||
									effectiveMode === 'hc-corr-qc' ||
									effectiveMode === 'temp-pressure') &&
								typeof pt?.customdata === 'number'
							) {
								const dept =
									wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
								const d = dept[pt.customdata];
								if (Number.isFinite(d)) workbench.scrollToDepth(d);
							}
							return;
						}
						const pt = ev?.points?.[0];
						if (!pt || typeof pt.x !== 'number' || typeof pt.y !== 'number') return;
						const x = Number(pt.x.toFixed(3));
						const y = Number(pt.y.toFixed(3));
						if (effectiveMode === 'nphi-rhob') {
							if (activeEndpointKey === 'sand') {
								workbench.lithoParams.drySandNphi = x;
								workbench.lithoParams.drySandRhob = y;
								workbench.updateSiltEndpointFromAngle();
							} else if (activeEndpointKey === 'calc') {
								workbench.lithoParams.dryCalcNphi = x;
								workbench.lithoParams.dryCalcRhob = y;
							} else if (activeEndpointKey === 'dolo') {
								workbench.lithoParams.dryDoloNphi = x;
								workbench.lithoParams.dryDoloRhob = y;
							} else if (activeEndpointKey === 'silt') {
								const dx = x - workbench.lithoParams.fluidNphi;
								const dy = y - workbench.lithoParams.fluidRhob;
								const angle = Math.atan2(dy, dx) * (180 / Math.PI);
								if (Number.isFinite(angle)) {
									workbench.lithoParams.siltLineAngle = Number(
										Math.max(90, Math.min(170, angle)).toFixed(1)
									);
									workbench.updateSiltEndpointFromAngle();
								}
							} else if (activeEndpointKey === 'clay') {
								workbench.lithoParams.dryClayNphi = x;
								workbench.lithoParams.dryClayRhob = y;
								workbench.updateSiltEndpointFromAngle();
							}
						} else if (effectiveMode === 'rhob-pef') {
							const pefVal = workbench.lithoParams.carbonateLinearizePef && y > 0.1
								? Number((x / y).toFixed(2))
								: Number(x.toFixed(2));
							if (activeEndpointKey === 'calc') {
								workbench.lithoParams.pefCalc = Math.max(0.5, pefVal);
								workbench.lithoParams.dryCalcRhob = y;
							} else if (activeEndpointKey === 'dolo') {
								workbench.lithoParams.pefDolo = Math.max(0.5, pefVal);
								workbench.lithoParams.dryDoloRhob = y;
							} else if (activeEndpointKey === 'clay') {
								workbench.lithoParams.pefClay = Math.max(0.5, pefVal);
								workbench.lithoParams.dryClayRhob = y;
							}
						} else if (effectiveMode === 'thomas-stieber') {
							const focusZ = tsXplotActiveZone;
							if (workbench.tsParams.mode === 'by_zone' && focusZ) {
								const prev = workbench.tsParams.zoneParams[focusZ] ?? {
									enabled: true,
									drySandPoro: workbench.tsParams.drySandPoro,
									dryShalePoro: workbench.tsParams.dryShalePoro,
									rsand: workbench.tsParams.rsand,
									rvShale: workbench.tsParams.rvShale,
									rhShale: workbench.tsParams.rhShale,
									theta: workbench.tsParams.theta
								};
								const next = { ...prev };
								if (activeEndpointKey === 'ts-sand') {
									next.drySandPoro = Number(Math.max(0.12, Math.min(0.45, y)).toFixed(3));
									next.sandInherited = false;
									if (next.dryShalePoro > next.drySandPoro - 0.04) {
										next.dryShalePoro = Number(
											Math.max(0.02, next.drySandPoro - 0.04).toFixed(3)
										);
									}
								} else if (activeEndpointKey === 'ts-shale') {
									const maxSh = Math.max(0.02, next.drySandPoro - 0.04);
									next.dryShalePoro = Number(
										Math.max(0.02, Math.min(0.3, maxSh, y)).toFixed(3)
									);
									next.shaleInherited = false;
								}
								workbench.tsParams.zoneParams = {
									...workbench.tsParams.zoneParams,
									[focusZ]: next
								};
							} else if (activeEndpointKey === 'ts-sand') {
								workbench.tsParams.drySandPoro = Number(
									Math.max(0.12, Math.min(0.45, y)).toFixed(3)
								);
							} else if (activeEndpointKey === 'ts-shale') {
								const maxSh = Math.max(0.02, workbench.tsParams.drySandPoro - 0.04);
								workbench.tsParams.dryShalePoro = Number(
									Math.max(0.02, Math.min(0.3, maxSh, y)).toFixed(3)
								);
							}
						}
						activeEndpointKey = null;
					});
				}
			});
		});

		return () => {
			cancelled = true;
			cancelAnimationFrame(rafId);
		};
	});

	let brushedSummary = $derived.by(() => {
		const b = workbench.brushedDepthIndices;
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		if (b.size === 0 || dept.length === 0) return null;
		const depths = Array.from(b)
			.map((i) => dept[i])
			.filter(Number.isFinite);
		if (!depths.length) return null;
		return {
			count: depths.length,
			min: Math.min(...depths),
			max: Math.max(...depths)
		};
	});

	let depthAlignSummary = $derived.by(() =>
		effectiveMode === 'depth-alignment-qc'
			? computeDepthAlignmentQcSummary({
					curves: wellData.curves,
					depthsMeters: wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
					indices: wellData.visibleIndices,
					depthUnit: depthDisplay.unit,
					referenceCurve: workbench.depthAlignParams.referenceCurve,
					maxShiftM: workbench.depthAlignParams.maxShiftM,
					excludeBadhole: workbench.depthAlignParams.excludeBadhole
				})
			: null
	);

	function buildHcQcParams(): HcQcParamsInput {
		const lp = workbench.lithoParams;
		const filt = resolveHcQcFiltrate(
			wellData.holeSections,
			wellData.header,
			workbench.envCorrParams,
			lp.rhoWater
		);
		return {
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
		};
	}

	let envQcSummary = $derived.by(() =>
		effectiveMode === 'env-corr-qc'
			? computeEnvCorrQcSummary(
					wellData.curves,
					wellData.visibleIndices,
					workbench.envCorrParams
				)
			: null
	);

	let showHcQcChecks = $state(false);
	let showRhobReconQcChecks = $state(false);

	function buildRhobReconQcParams(): RhobReconQcParamsInput {
		const lp = workbench.lithoParams;
		const rhoMa =
			lp.model === 'carbonate'
				? lp.carbonateModel === 'single' && lp.carbonateType === 'dolostone'
					? lp.dryDoloRhob
					: lp.dryCalcRhob
				: lp.drySandRhob;
		const activeMethod =
			workbench.singleWellStep === 'qaqc'
				? workbench.badholeRhobParams.method
				: lp.badholeRhobMethod;
		const lastMeta =
			workbench.badholeRhobLastMeta?.wellId === workbench.wellId
				? workbench.badholeRhobLastMeta
				: null;
		const drySandPoint: [number, number] =
			lp.model === 'carbonate'
				? lp.carbonateModel === 'single' && lp.carbonateType === 'dolostone'
					? [lp.dryDoloNphi, lp.dryDoloRhob]
					: [lp.dryCalcNphi, lp.dryCalcRhob]
				: [lp.drySandNphi, lp.drySandRhob];
		return {
			method: activeMethod,
			methodUsed: lastMeta?.methodUsed,
			predictorsUsed: lastMeta?.predictorsUsed,
			nphiMethodUsed: lastMeta?.nphiMethodUsed,
			nphiPredictorsUsed: lastMeta?.nphiPredictorsUsed,
			nphiScope:
				lastMeta?.nphiScope ??
				(workbench.singleWellStep === 'qaqc'
					? workbench.badholeRhobParams.nphiScope
					: lp.badholeNphiScope),
			dtcMethodUsed: lastMeta?.dtcMethodUsed,
			dtcPredictorsUsed: lastMeta?.dtcPredictorsUsed,
			dtcScope: lastMeta?.dtcScope ?? workbench.badholeRhobParams.dtcScope,
			dtsMethodUsed: lastMeta?.dtsMethodUsed,
			dtsPredictorsUsed: lastMeta?.dtsPredictorsUsed,
			dtsScope: lastMeta?.dtsScope ?? workbench.badholeRhobParams.dtsScope,
			rhoMa,
			rhoFl: lp.fluidRhob,
			drySandPoint,
			dryClayPoint: [lp.dryClayNphi, lp.dryClayRhob],
			fluidPoint: [lp.fluidNphi, lp.fluidRhob],
			useEnvCorrected: workbench.envCorrParams.useEnvCorrected,
			useEnhancedLogs: workbench.enhanceParams.useEnhancedLogs,
			useImputedLogs: lp.useImputedLogs,
			bitsizeDefault: workbench.badholeParams.bitsizeDefault
		};
	}

	let rhobReconQcSummary = $derived.by(() =>
		effectiveMode === 'rhob-recon-qc'
			? computeRhobReconQcSummary(
					wellData.curves,
					wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
					wellData.visibleIndices,
					buildRhobReconQcParams(),
					wellData.coreSamples
				)
			: null
	);

	let imputationQcSummary = $derived.by(() =>
		effectiveMode === 'imputation-qc'
			? summarizeImputationQc(
					wellData.curves,
					wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
					wellData.visibleIndices,
					workbench.imputationSummaries,
					workbench.wellId
				)
			: null
	);

	let hcQcSummary = $derived.by(() =>
		effectiveMode === 'hc-corr-qc'
			? computeHcCorrQcSummary(
					wellData.curves,
					wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
					wellData.visibleIndices,
					buildHcQcParams(),
					wellData.coreSamples
				)
			: null
	);

	let bulkVolQcSummary = $derived.by<BulkVolQcSummary | null>(() => {
		if (effectiveMode !== 'bulk-vol-qc') return null;
		const resolvedBasis: 'total' | 'effective' =
			bulkVolQcBasis === 'auto'
				? satCurvesForMethod(workbench.saturationParams.method).basis
				: bulkVolQcBasis;
		const headerMud =
			(wellData.header as Record<string, any> | null | undefined)?.mud_type ?? null;
		return buildBulkVolumesQcPlot({
			curves: wellData.curves,
			visibleIndices: wellData.visibleIndices,
			brushedIndices: workbench.brushedDepthIndices,
			holeSections: wellData.holeSections,
			headerMudType: typeof headerMud === 'string' ? headerMud : null,
			zonesColumn: wellData.zonesColumn,
			tops: wellData.tops,
			basis: resolvedBasis,
			viewMode: bulkVolQcViewMode,
			colorBy: bulkVolQcColorBy,
			flushExponent: workbench.saturationParams.flushExponent ?? 0.2,
			phitCutoff: workbench.saturationParams.phitCutoff,
			swPayCutoff: workbench.saturationParams.swPayCutoff,
			backendQc: wellData.flushedZoneQc,
			depthUnit: depthDisplay.unit,
			depthToDisplay: (d) => depthFromMeters(d, depthDisplay.unit)
		}).summary;
	});

	let tempPresSummary = $derived.by(() =>
		effectiveMode === 'temp-pressure'
			? buildTempPressurePlot({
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
				}).summary
			: null
	);

	let isScalCrossplotActive = $derived(
		(effectiveMode === 'swirr-fit' && workbench.swirrCrossplotTab !== 'relperm') ||
			(effectiveMode === 'shf' &&
				shfView === 'scal_fit' &&
				(projectData.shfParams.calibrationSource ?? 'scal') !== 'pseudo_j')
	);

	let scalQcSummary = $derived.by(() => {
		const plugs = projectData.swirrResult?.plugs ?? [];
		const scal = projectData.scalFitResult?.scal_data ?? projectData.shfResult?.scal_data;
		const groupMethods = projectData.swirrConfig.methods ?? [];
		const groupCycles = projectData.swirrConfig.cycles ?? [];
		const sampleMap = new Map<
			string,
			{
				plugId: string;
				well: string;
				sample: string;
				rt: number;
				depth: number;
				zone: string;
				pts: number;
			}
		>();
		const rts = new Set<number>();

		if (plugs.length > 0) {
			for (const p of plugs) {
				if (p.in_group === false) continue;
				const zn = projectData.resolveScalSampleZone(p.well, p.depth, p.zone);
				if (!projectData.isScalItemInActiveFilter(p.well, p.depth, zn)) continue;
				const rt = p.rt ?? 1;
				rts.add(rt);
				if (
					projectData.scalFilterRockType !== 'all' &&
					rt !== projectData.scalFilterRockType
				)
					continue;
				const pid = projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample);
				sampleMap.set(pid, {
					plugId: pid,
					well: p.well,
					sample: p.sample,
					rt,
					depth: p.depth ?? 0,
					zone: zn,
					pts: scalPlugGroupMask(p, groupMethods, groupCycles).ptMask.filter(Boolean).length
				});
			}
		} else if (scal && Array.isArray(scal.pc)) {
			for (let i = 0; i < scal.pc.length; i++) {
				const wn = scal.well_names?.[i] ?? 'Well';
				const sname = scal.samples?.[i] ?? 'Sample';
				const d = scal.depths?.[i] ?? 0;
				const zn = projectData.resolveScalSampleZone(wn, d, scal.zones?.[i]);
				if (!projectData.isScalItemInActiveFilter(wn, d, zn)) continue;
				const rt = scal.rock_flags?.[i] ?? 1;
				rts.add(rt);
				if (
					projectData.scalFilterRockType !== 'all' &&
					rt !== projectData.scalFilterRockType
				)
					continue;
				const pid = projectData.normalizeScalPlugId(scal.plug_ids?.[i], wn, sname);
				const prev = sampleMap.get(pid);
				if (prev) {
					prev.pts += 1;
				} else {
					sampleMap.set(pid, {
						plugId: pid,
						well: wn,
						sample: sname,
						rt,
						depth: d,
						zone: zn,
						pts: 1
					});
				}
			}
		}

		const samples = Array.from(sampleMap.values()).sort((a, b) => {
			if (a.rt !== b.rt) return a.rt - b.rt;
			if (a.well !== b.well) return a.well.localeCompare(b.well);
			return a.sample.localeCompare(b.sample, undefined, { numeric: true });
		});
		const totalPts = samples.reduce((acc, s) => acc + s.pts, 0);
		return {
			samples,
			rts: Array.from(rts).sort((a, b) => a - b),
			totalPts
		};
	});

	onDestroy(() => {
		if (PlotlyLib && plotEl) {
			PlotlyLib.purge(plotEl);
		}
	});
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_static_element_interactions -->
<div
	tabindex="-1"
	onkeydown={onPaneKeydown}
	class="flex h-full w-full flex-col bg-[var(--bg-surface)] outline-none select-none"
>
	<!-- Crossplot Header Bar -->
	<div
		class="flex min-h-7 shrink-0 flex-wrap items-center justify-between gap-x-2 gap-y-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px]"
	>
		<div class="flex min-w-0 max-w-full items-center gap-1.5">
			<span class="font-semibold text-[var(--text-primary)]">Crossplot:</span>
			<select
				value={selectedFamilyValue}
				onchange={onFamilyChange}
				class="h-5 max-w-[195px] truncate rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[11px] font-medium text-[var(--text-primary)] focus:outline-none"
			>
				<option value="auto">Auto — {autoLabel}</option>
				{#each plotGroups as group (group.label)}
					<optgroup label={group.label}>
						{#each group.families as family (family.id)}
							{@const reason = familyUnavailableReason(family.views)}
							<option
								value={family.id}
								disabled={reason !== null && selectedFamilyValue !== family.id}
								title={reason ? `Requires ${reason}` : undefined}
							>
								{family.label}{reason ? ` (requires ${reason})` : ''}
							</option>
						{/each}
					</optgroup>
				{/each}
			</select>
			<CrossplotViewToggle />
			{#if canExportPlotlySvg}
				<div class="relative shrink-0">
					<button
						type="button"
						onclick={() => (showPubExportPopover = !showPubExportPopover)}
						title="Export publication-ready vector SVG or 300/600 DPI PNG (with journal width, aspect, notation, well-name, and palette options)"
						class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-semibold text-[var(--text-secondary)] hover:bg-slate-100 hover:text-[var(--text-primary)]"
					>
						Export
					</button>
					{#if showPubExportPopover}
						<div
							class="absolute right-0 top-6 z-40 w-64 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 text-[11px] shadow-lg"
						>
							<div class="mb-2 flex items-center justify-between">
								<span class="font-semibold text-[var(--text-primary)]">
									Publication Export
								</span>
								<button
									type="button"
									aria-label="Close publication export options"
									onclick={() => (showPubExportPopover = false)}
									class="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
								>
									×
								</button>
							</div>
							<div class="space-y-2 text-[10.5px]">
								<label class="block">
									<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
										Format
									</span>
									<select
										bind:value={pubFormat}
										class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[10px]"
									>
										<option value="svg">SVG (Vector)</option>
										<option value="png-300">PNG (300 DPI)</option>
										<option value="png-600">PNG (600 DPI)</option>
									</select>
								</label>
								<div class="grid grid-cols-2 gap-1.5">
									<label class="block">
										<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
											Width (mm)
										</span>
										<select
											bind:value={pubWidthMm}
											class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[10px]"
										>
											<option value={80}>80 mm (1-col)</option>
											<option value={120}>120 mm (1.5-col)</option>
											<option value={170}>170 mm (2-col)</option>
											<option value={220}>220 mm (Wide / Slide)</option>
										</select>
									</label>
									<label class="block">
										<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
											Aspect
										</span>
										<select
											bind:value={pubAspect}
											class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[10px]"
										>
											<option value="match">Match view</option>
											<option value="2:1">2 : 1 (Wide)</option>
											<option value="16:9">16 : 9</option>
											<option value="16:10">16 : 10</option>
											<option value="4:3">4 : 3</option>
											<option value="1:1">1 : 1</option>
										</select>
									</label>
								</div>
								<label class="block">
									<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
										Curve Notation
									</span>
									<select
										bind:value={pubNotation}
										class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[10px]"
									>
										<option value="publication">Publication (φt, ρb, k log)</option>
										<option value="las">LAS Mnemonics (PHIT, RHOB)</option>
									</select>
								</label>
								<label class="block">
									<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
										Well Names
									</span>
									<select
										bind:value={pubWellStyle}
										class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[10px]"
									>
										<option value="ukcs">Leading-zero UKCS (2/05-1)</option>
										<option value="raw">As Stored (2-5-1)</option>
									</select>
								</label>
								<label class="block">
									<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]">
										Color Palette
									</span>
									<select
										bind:value={pubPaletteMode}
										class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[10px]"
									>
										<option value="colorblind">Colorblind-safe (Okabe-Ito)</option>
										<option value="screen">Match screen</option>
										<option value="grayscale">Grayscale (B&amp;W print)</option>
									</select>
								</label>
								<label class="flex cursor-pointer items-center gap-1.5">
									<input
										type="checkbox"
										bind:checked={pubShowLegend}
										class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)]"
									/>
									<span class="text-[10.5px] text-[var(--text-secondary)]">
										Include legend
									</span>
								</label>
								{#if pubExportError}
									<div class="rounded-xs bg-red-50 px-1.5 py-1 text-[10px] text-red-700">
										{pubExportError}
									</div>
								{/if}
								<button
									type="button"
									disabled={pubExporting}
									onclick={exportCrossplotPublicationFigure}
									class="h-7 w-full rounded-xs bg-blue-600 font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
								>
									{#if pubExporting}
										Exporting {pubFormat === 'svg' ? 'SVG' : 'PNG'}…
									{:else if pubFormat === 'png-600'}
										Download 600 DPI PNG
									{:else if pubFormat === 'png-300'}
										Download 300 DPI PNG
									{:else}
										Download Publication SVG
									{/if}
								</button>
							</div>
						</div>
					{/if}
				</div>
			{/if}
		</div>

		{#if effectiveMode === 'grain-density'}
			<div class="flex items-center gap-1">
				<span class="text-[10px] text-[var(--text-muted)]">X axis:</span>
				<select
					bind:value={workbench.scalParams.gd_plot_driver_col}
					class="h-5 max-w-[200px] truncate rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[11px] font-medium text-[var(--text-primary)] focus:outline-none"
				>
					{#each gdPlotDriverOptions as opt (opt)}
						<option value={opt}
							>{opt}{workbench.scalParams.gd_driver_cols.includes(opt)
								? ' (driver)'
								: ''}</option
						>
					{/each}
				</select>
			</div>
		{/if}

		{#if effectiveMode === 'mn-plot'}
			<div class="flex items-center gap-1">
				<span class="text-[10px] text-[var(--text-muted)]">Mud:</span>
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
				>
					{#each [['fresh', 'Freshwater (WBM)', 'Freshwater mud: ρf=1.0 g/cc, DTf=189 µs/ft'], ['salt', 'Saltwater', 'Saltwater mud: DTf=185 µs/ft; ρf tracks the well filtrate density (rhoWater / salinity)']] as [mKey, mLbl, mTip]}
						<button
							type="button"
							title={mTip}
							onclick={() => (mnMudType = mKey as 'fresh' | 'salt')}
							class="h-5 px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors first:border-r first:border-[var(--border-hairline)] {mnMudType ===
							mKey
								? 'bg-blue-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{mLbl}
						</button>
					{/each}
				</div>
			</div>
		{/if}

		{#if effectiveMode === 'fluid-typing'}
			{@const ftActive = workbench.saturationParams.fluidTypingMethod}
			{@const ftShown = resolveFluidTypingView(workbench.fluidTypingView, ftActive)}
			{@const hasRhoHc = (wellData.curves['RHO_HC']?.length ?? 0) > 0}
			{@const hasSonic =
				(wellData.curves['DTC']?.length ?? 0) > 0 && (wellData.curves['DTS']?.length ?? 0) > 0}
			<div class="flex items-center gap-1">
				<span class="text-[10px] text-[var(--text-muted)]">View:</span>
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					title="View only. The classification method is set in the Saturation inspector."
				>
					{#each [['neutron_density', 'ΦN–ρb', 'Neutron-density crossover (gas indicator)', true], ['rho_hc', 'ρ_hc', 'Apparent hydrocarbon density vs depth', hasRhoHc], ['sonic_vp_vs', 'Vp/Vs', 'Dipole sonic Vp/Vs vs depth (needs DTC and DTS)', hasSonic]] as [vKey, vLbl, vTip, vOk]}
						<button
							type="button"
							disabled={!vOk}
							title={vOk
								? `${vTip}${ftActive === vKey ? ' · active classification method' : ''}`
								: `${vTip} · curves not available`}
							onclick={() => (workbench.fluidTypingView = vKey as any)}
							class="h-5 px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors border-r border-[var(--border-hairline)] last:border-r-0 disabled:cursor-not-allowed disabled:opacity-40 {ftShown ===
							vKey
								? 'bg-blue-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{vLbl}{ftActive === vKey ? ' ●' : ''}
						</button>
					{/each}
				</div>
				<button
					type="button"
					title="Open the Haworth mud-gas ratio plot"
					onclick={() => workbench.selectCrossplotView('mud-gas')}
					class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium whitespace-nowrap text-[var(--text-secondary)] hover:bg-slate-100"
				>
					Mud Gas{ftActive === 'mud_gas' ? ' ●' : ''} ↗
				</button>
			</div>
		{/if}

		{#if effectiveMode === 'bulk-vol-qc'}
			<div class="flex flex-wrap items-center gap-1.5">
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					title="Choose Bulk Volumes QC layout"
				>
					{#each [['dual', 'Dual', 'Buckles plot + Flushed-Zone Mobility QC (or OBM zonal breakdown)'], ['buckles', 'Buckles', 'Full-height Buckles plot (Porosity vs Sw with constant-BVW hyperbolas)'], ['mobility', bulkVolQcSummary?.isPureObm ? 'Zonal' : 'Sxo QC', bulkVolQcSummary?.isPureObm ? 'Zonal Bulk-Volume stacked breakdown (OBM)' : 'Full-height Flushed-Zone Mobility QC (Sxo vs Sw)']] as [vKey, vLbl, vTip]}
						<button
							type="button"
							title={vTip}
							onclick={() => (bulkVolQcViewMode = vKey as BulkVolQcViewMode)}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {bulkVolQcViewMode ===
							vKey
								? 'bg-emerald-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{vLbl}
						</button>
					{/each}
				</div>
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					title="Porosity / Saturation basis for Buckles & Sxo axes"
				>
					{#each [['auto', 'Auto'], ['total', 'PHIT/SWT'], ['effective', 'PHIE/SWE']] as [bKey, bLbl]}
						<button
							type="button"
							onclick={() => (bulkVolQcBasis = bKey as 'auto' | 'total' | 'effective')}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {bulkVolQcBasis ===
							bKey
								? 'bg-slate-800 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{bLbl}
						</button>
					{/each}
				</div>
				<div class="flex items-center gap-1">
					<span class="text-[10px] text-[var(--text-muted)]">Color:</span>
					<select
						bind:value={bulkVolQcColorBy}
						class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0 text-[10px] font-medium text-[var(--text-primary)] focus:outline-none"
					>
						<option value="phase">Fluid Phase</option>
						<option value="depth">Depth ({depthDisplay.unit})</option>
						<option value="tier">Sxo Tier</option>
						<option value="zone">Zone</option>
						<option value="drt">Rock Type</option>
					</select>
				</div>
			</div>
		{/if}

		{#if effectiveMode === 'depth-alignment-qc'}
			<div class="flex flex-wrap items-center gap-1">
				{#if depthAlignSummary && depthAlignSummary.rows.length > 0 && workbench.depthAlignViewMode === 'drift'}
					<select
						value={workbench.depthAlignFocusCurve ?? ''}
						onchange={(e) => {
							const v = (e.currentTarget as HTMLSelectElement).value;
							workbench.depthAlignFocusCurve = v || null;
						}}
						title="Select target curve to inspect against {depthAlignSummary.referenceCurve}"
						class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[10.5px] font-medium text-[var(--text-primary)] focus:outline-none"
					>
						<option value="">Auto (Worst Shift)</option>
						{#each depthAlignSummary.rows as r (r.CURVE)}
							<option value={r.CURVE}>
								{r.CURVE} ({r.SHIFT_DISPLAY >= 0 ? '+' : ''}{r.SHIFT_DISPLAY} {depthDisplay.unit})
							</option>
						{/each}
					</select>
				{/if}
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
				>
					{#each [['drift', 'Drift & Overlay', '3-track synchronized depth composite: Scaled curve overlay + shifted preview, bed-boundary |∂f/∂z|, and sliding-window drift Δz(z)'], ['correlogram', 'Correlogram', 'Bed-boundary normalized cross-correlation NCC(Δz) vs lag across all evaluated curves']] as [mKey, mLbl, mTip]}
						<button
							type="button"
							title={mTip}
							onclick={() =>
								(workbench.depthAlignViewMode = mKey as 'drift' | 'correlogram')}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.depthAlignViewMode ===
							mKey
								? 'bg-blue-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{mLbl}
						</button>
					{/each}
				</div>
			</div>
		{/if}

		{#if effectiveMode === 'env-corr-qc'}
			<div class="flex flex-wrap items-center gap-1">
				{#if workbench.envQcViewMode !== 'invasion'}
					<select
						bind:value={workbench.envQcTrackFilter}
						title="Focus a sensor family alongside the Hole Condition (CALI/BS + DRHO) track, or show all 6 tracks"
						class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[10.5px] font-medium text-[var(--text-primary)] focus:outline-none"
					>
						{#each ENV_QC_TRACK_FILTERS as opt (opt.id)}
							<option value={opt.id}>{opt.label}</option>
						{/each}
					</select>
				{/if}
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
				>
					{#each [['overlay', 'Overlay', 'Raw vs. *_ENV_CORR overlays with differential shading and ±1σ uncertainty band'], ['delta', 'Δ Shift', 'Correction residuals (*_CORR_DELTA) centered at 0 against tool tolerance limits'], ['invasion', 'Invasion', '3-track radial invasion profile: Borehole & di vs. tool investigation (10"/30"/80"), Rw/Rmf/Rxo/Rt, and log10(Rxo/Rt) movable-HC ratio']] as [mKey, mLbl, mTip]}
						<button
							type="button"
							title={mTip}
							onclick={() =>
								(workbench.envQcViewMode = mKey as 'overlay' | 'delta' | 'invasion')}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.envQcViewMode ===
							mKey
								? 'bg-blue-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{mLbl}
						</button>
					{/each}
				</div>
				{#if workbench.envQcViewMode !== 'invasion'}
					<button
						type="button"
						title="Show or hide ±1σ per-sample uncertainty band (*_SIGMA) from hole quality, assumed inputs, and model error"
						onclick={() => (workbench.envQcShowSigma = !workbench.envQcShowSigma)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors {workbench.envQcShowSigma
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						±1σ
					</button>
				{/if}
				{#if workbench.envQcViewMode === 'overlay' && (workbench.envQcTrackFilter === 'all' || workbench.envQcTrackFilter === 'RT')}
					<button
						type="button"
						title="Overlay formation-temperature Rw, Rmf, and borehole mud Rm on the Resistivity track (widens log scale to 0.01 Ω·m)"
						onclick={() => (workbench.envQcShowFluidRes = !workbench.envQcShowFluidRes)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors {workbench.envQcShowFluidRes
							? 'border-violet-600 bg-violet-50 font-semibold text-violet-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						Rw · Rmf · Rm
					</button>
				{/if}
			</div>
		{/if}

		{#if effectiveMode === 'imputation-qc'}
			<div class="flex flex-wrap items-center gap-1">
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
				>
					{#each [
						['depth', 'Depth QC', 'Multi-track depth plot: raw curve vs. imputed segments with gap shading & OOF synthetic QC'],
						['parity', 'Blind Holdout', 'Contiguous-block holdout CV predicted vs. observed parity plot'],
						['distributions', 'Distributions', 'Observed vs. imputed value histogram and NPHI–RHOB trend overlay'],
						['matrix', 'Missing Matrix', 'Top-down depth missingness matrix (internal gaps vs. unlogged tails vs. imputed)']
					] as [mKey, mLbl, mTip]}
						<button
							type="button"
							title={mTip}
							onclick={() =>
								(workbench.imputationQcViewMode = mKey as
									| 'depth'
									| 'parity'
									| 'distributions'
									| 'matrix')}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.imputationQcViewMode ===
							mKey
								? 'bg-sky-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{mLbl}
						</button>
					{/each}
				</div>
				{#if imputationQcSummary && imputationQcSummary.curves.length > 0 && (workbench.imputationQcViewMode === 'parity' || workbench.imputationQcViewMode === 'distributions')}
					<div
						class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					>
						{#each imputationQcSummary.curves as cInfo}
							{@const activeCurve =
								(workbench.imputationQcTargetCurve || imputationQcSummary.curves[0]?.curve) ===
								cInfo.curve}
							<button
								type="button"
								onclick={() => {
									workbench.imputationQcTargetCurve = cInfo.curve;
									workbench.imputationQcActiveGapIdx = 0;
								}}
								class="mono-num h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {activeCurve
									? 'bg-cyan-700 font-semibold text-white'
									: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
							>
								{cInfo.curve} ({cInfo.filledCount})
							</button>
						{/each}
					</div>
				{/if}
				{#if workbench.imputationQcViewMode === 'depth' && imputationQcSummary && imputationQcSummary.curves.some((c) => c.hasSyn)}
					<button
						type="button"
						onclick={() => (workbench.imputationQcShowSyn = !workbench.imputationQcShowSyn)}
						title="Toggle continuous out-of-fold synthetic prediction (*_IMP_SYN) in good hole"
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium whitespace-nowrap {workbench.imputationQcShowSyn
							? 'border-teal-600 bg-teal-50 text-teal-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
					>
						{workbench.imputationQcShowSyn ? '✓' : '○'} OOF Syn
					</button>
				{/if}
				{#if workbench.imputationQcViewMode === 'depth' && imputationQcSummary && imputationQcSummary.allGaps.length > 0}
					{@const nGaps = imputationQcSummary.allGaps.length}
					{@const idx = workbench.imputationQcActiveGapIdx}
					<div
						class="inline-flex items-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[10px]"
					>
						<button
							type="button"
							title="Previous imputed gap"
							onclick={() =>
								(workbench.imputationQcActiveGapIdx = idx <= 1 ? nGaps : idx - 1)}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[var(--text-secondary)] hover:bg-slate-100"
						>
							‹
						</button>
						<button
							type="button"
							title="Click to reset zoom to full active interval"
							onclick={() => {
								workbench.imputationQcActiveGapIdx = 0;
								imputationQcZoomResetRev += 1;
							}}
							class="mono-num h-5 border-r border-[var(--border-hairline)] px-1.5 font-medium text-sky-800 hover:bg-sky-50"
						>
							{idx === 0 ? `All (${nGaps} gaps)` : `Gap ${idx}/${nGaps}`}
						</button>
						<button
							type="button"
							title="Next imputed gap"
							onclick={() =>
								(workbench.imputationQcActiveGapIdx = idx >= nGaps ? 1 : idx + 1)}
							class="h-5 px-1.5 text-[var(--text-secondary)] hover:bg-slate-100"
						>
							›
						</button>
					</div>
				{/if}
			</div>
		{/if}

		{#if effectiveMode === 'rhob-recon-qc'}
			<div class="flex flex-wrap items-center gap-1">
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
				>
					{#each [
						['depth', 'Depth QC', 'Depth strip: Borehole/Guards · Predictors · RHOB · [NPHI] · Impact'],
						['xplot', 'N–D Recovery', '2D NPHI–RHOB crossplot showing raw washout points migrating back onto the good-hole cloud & lithology triangle'],
						['parity', 'Good-Hole Parity', '2D Measured vs. Synthetic (RHOB or NPHI) in gauge hole colored by GR + badhole overlay'],
						['residuals', 'Residuals', 'Zero-centered depth residual & badhole recovery plus Δ recovery vs. DCALI washout scaling']
					] as [mKey, mLbl, mTip]}
						<button
							type="button"
							title={mTip}
							onclick={() =>
								(workbench.rhobReconQcViewMode = mKey as 'depth' | 'parity' | 'residuals' | 'xplot')}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.rhobReconQcViewMode ===
							mKey
								? 'bg-amber-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{mLbl}
						</button>
					{/each}
				</div>
				{#if (workbench.rhobReconQcViewMode === 'parity' || workbench.rhobReconQcViewMode === 'residuals') && (rhobReconQcSummary?.hasNphiSynthetic || rhobReconQcSummary?.hasNphiReconstructed || rhobReconQcSummary?.hasDtcSynthetic || rhobReconQcSummary?.hasDtcReconstructed || rhobReconQcSummary?.hasDtsSynthetic || rhobReconQcSummary?.hasDtsReconstructed)}
					{@const reconCurveOpts = [
						['rhob', 'RHOB', 'Inspect bulk density blind parity / residuals'],
						...(rhobReconQcSummary?.hasNphiSynthetic || rhobReconQcSummary?.hasNphiReconstructed
							? [['nphi', 'NPHI', 'Inspect neutron porosity blind parity / residuals']]
							: []),
						...(rhobReconQcSummary?.hasDtcSynthetic || rhobReconQcSummary?.hasDtcReconstructed
							? [['dtc', 'DTC', 'Inspect compressional sonic blind parity / residuals']]
							: []),
						...(rhobReconQcSummary?.hasDtsSynthetic || rhobReconQcSummary?.hasDtsReconstructed
							? [['dts', 'DTS', 'Inspect shear sonic blind parity / residuals']]
							: [])
					]}
					<div
						class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					>
						{#each reconCurveOpts as [cKey, cLbl, cTip]}
							<button
								type="button"
								title={cTip}
								onclick={() =>
									(workbench.rhobReconQcCurve = cKey as 'rhob' | 'nphi' | 'dtc' | 'dts')}
								class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.rhobReconQcCurve ===
								cKey
									? 'bg-sky-700 font-semibold text-white'
									: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
							>
								{cLbl}
							</button>
						{/each}
					</div>
				{/if}
				{#if workbench.rhobReconQcViewMode === 'depth'}
					{#if rhobReconQcSummary?.hasRawDtc || rhobReconQcSummary?.hasRawDts}
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						>
							{#each [
								['nuclear', 'Nuclear', 'Depth strip: Borehole (+DRHO) · GR/DTC · RHOB · NPHI · PHID/ΔRHOB'],
								['sonic', 'Sonic', 'Depth strip: Borehole (+DRHO) · GR · DTC (Raw/SYN/Recon) · DTS · Vp/Vs']
							] as [gKey, gLbl, gTip]}
								<button
									type="button"
									title={gTip}
									onclick={() =>
										(workbench.rhobReconQcDepthTrackGroup = gKey as 'nuclear' | 'sonic')}
									class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.rhobReconQcDepthTrackGroup ===
									gKey
										? 'bg-purple-700 font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{gLbl}
								</button>
							{/each}
						</div>
					{/if}
					{#if workbench.rhobReconQcDepthTrackGroup === 'nuclear' || (!rhobReconQcSummary?.hasRawDtc && !rhobReconQcSummary?.hasRawDts)}
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						>
							{#each [
								['phit', 'PHID · Core', 'Track 4: Apparent density porosity (Raw vs. Reconstructed) + Core CPORE'],
								['delta', 'ΔRHOB', 'Track 4: Zero-centered good-hole residual and badhole ΔRHOB recovery']
							] as [iKey, iLbl, iTip]}
								<button
									type="button"
									title={iTip}
									onclick={() => (workbench.rhobReconQcImpactTrack = iKey as 'phit' | 'delta')}
									class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.rhobReconQcImpactTrack ===
									iKey
										? 'bg-teal-700 font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{iLbl}
								</button>
							{/each}
						</div>
					{/if}
				{/if}
			</div>
		{/if}

		{#if effectiveMode === 'hc-corr-qc'}
			<div class="flex flex-wrap items-center gap-1">
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
				>
					{#each [
						['crossover', 'Crossover', 'Before vs. After compatible-scale NPHI–RHOB tracks highlighting gas crossover closure'],
						['tracks', 'Separate', 'Separate NPHI and RHOB raw-vs-corrected overlays with ±Δ shift ribbons'],
						['delta', 'Δ Shift', 'Zero-centered ΔNPHI, ΔRHOB, and ΔPHIT/VSH residuals against water-null & shale-guard tolerances'],
						['vectors', 'Vectors', '2D NPHI vs. RHOB crossplot showing displacement vectors from raw to corrected along the fluid angle']
					] as [mKey, mLbl, mTip]}
						<button
							type="button"
							title={mTip}
							onclick={() =>
								(workbench.hcQcViewMode = mKey as
									| 'crossover'
									| 'tracks'
									| 'delta'
									| 'vectors')}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.hcQcViewMode ===
							mKey
								? 'bg-emerald-700 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{mLbl}
						</button>
					{/each}
				</div>
				{#if workbench.hcQcViewMode !== 'vectors'}
					<div
						class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					>
						{#each [
							['phit', 'PHIT · Core', 'Show apparent PHIT before/after HC correction with core CPORE overlay'],
							['vsh', 'VSH_DN', 'Show VSH_DN before/after HC correction compared against VSH_GR']
						] as [iKey, iLbl, iTip]}
							<button
								type="button"
								title={iTip}
								onclick={() => (workbench.hcQcImpactTrack = iKey as 'phit' | 'vsh')}
								class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.hcQcImpactTrack ===
								iKey
									? 'bg-teal-700 font-semibold text-white'
									: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
							>
								{iLbl}
							</button>
						{/each}
					</div>
				{/if}
				{#if workbench.hcQcViewMode === 'crossover' || workbench.hcQcViewMode === 'tracks'}
					<button
						type="button"
						title={hcQcSummary?.hasDynamicFluid
							? 'Swap Track 2 between RT / S_hi and dynamic P-T hydrocarbon properties (ρ_hc & HI_hc)'
							: 'Swap Track 2 between RT / S_hi and active constant hydrocarbon fluid parameters (ρ_hc, HI_hc, ρ_w)'}
						onclick={() => (workbench.hcQcShowFluidProps = !workbench.hcQcShowFluidProps)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors {workbench.hcQcShowFluidProps
							? 'border-violet-600 bg-violet-50 font-semibold text-violet-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						ρ_hc · HI_hc
					</button>
				{/if}
				<div
					class="inline-flex items-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					title="Switch & show bottom QC summary table between Curve Impacts and Petrophysical Regimes"
				>
					<span class="border-r border-[var(--border-hairline)] bg-slate-50 px-1.5 text-[9.5px] font-medium text-[var(--text-muted)]">
						Table
					</span>
					{#each [
						['curves', 'Curves'],
						['regimes', 'Regimes']
					] as [tKey, tLbl]}
						<button
							type="button"
							onclick={() => {
								workbench.hcQcSummaryTab = tKey as 'curves' | 'regimes';
								workbench.rightPaneTab = 'split';
							}}
							class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors last:border-r-0 {workbench.hcQcSummaryTab ===
							tKey
								? 'bg-slate-700 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{tLbl}
						</button>
					{/each}
				</div>
			</div>
		{/if}

		{#if effectiveMode === 'temp-pressure'}
			<div class="flex flex-wrap items-center gap-1">
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
				>
					{#each [['degC', '°C'], ['degF', '°F']] as [tKey, tLbl]}
						<button
							type="button"
							onclick={() => (workbench.tempPlotUnit = tKey as 'degC' | 'degF')}
							class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {workbench.tempPlotUnit ===
							tKey
								? 'bg-blue-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{tLbl}
						</button>
					{/each}
				</div>
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
				>
					{#each [['psi', 'psi'], ['MPa', 'MPa']] as [pKey, pLbl]}
						<button
							type="button"
							onclick={() => (workbench.presPlotUnit = pKey as 'psi' | 'MPa')}
							class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {workbench.presPlotUnit ===
							pKey
								? 'bg-teal-700 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{pLbl}
						</button>
					{/each}
				</div>
			</div>
		{/if}

		{#if effectiveMode === 'enhanced-vs-raw'}
			<div class="flex items-center gap-1">
				<span class="text-[10px] text-[var(--text-muted)]">Curve:</span>
				<select
					bind:value={workbench.enhanceCompareCurve}
					class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[11px] font-medium text-[var(--text-primary)] focus:outline-none"
				>
					<option value={null}>All</option>
					{#each ENHANCED_CURVE_PAIRS as pair (pair.raw)}
						<option value={pair.raw}>{pair.raw}</option>
					{/each}
				</select>
			</div>
		{/if}

		{#if effectiveMode === 'swirr-fit'}
			<div class="flex items-center gap-1">
				{#each [['swirr-corr', 'Swirr vs. √(k/φ)'], ['pc-qc', 'Pc vs. Sw (Plug QC)'], ['scal-fit', 'J / Pc Curve Fit'], ['pore-throat', 'Pore Throat by PRT'], ['scal-drt', 'Poro-Perm (FZI / RT)'], ['relperm', 'Rel-Perm & fw']] as [tKey, tLbl]}
					<button
						type="button"
						onclick={() => {
							workbench.swirrCrossplotTab = tKey as
								| 'swirr-corr'
								| 'pc-qc'
								| 'scal-fit'
								| 'pore-throat'
								| 'scal-drt'
								| 'relperm';
							workbench.scalSubMode = tKey === 'relperm' ? 'relperm' : 'static';
						}}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {workbench.swirrCrossplotTab ===
						tKey
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{tLbl}
					</button>
				{/each}
				{#if workbench.swirrCrossplotTab === 'scal-fit'}
					{#if (projectData.scalFitResult?.model ?? projectData.shfParams.model ?? 'leverett_j') === 'leverett_j'}
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						>
							{#each [['swn', 'J vs Swn'], ['sw', 'J vs Sw']] as [sKey, sLbl]}
								<button
									type="button"
									onclick={() => projectData.setShfJSatMode(sKey as 'swn' | 'sw')}
									title={sKey === 'swn'
										? 'Plot & fit Leverett-J vs Normalized Water Saturation (Swn)'
										: 'Plot & fit Leverett-J vs Water Saturation (Sw)'}
									class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {(projectData
										.shfParams.jSatMode ?? 'swn') === sKey
										? 'bg-blue-600 font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{sLbl}
								</button>
							{/each}
						</div>
					{/if}
					<button
						type="button"
						onclick={() => (shfLogScale = !shfLogScale)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {shfLogScale
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						Log-Log
					</button>
				{:else if workbench.swirrCrossplotTab === 'relperm' && projectData.relpermFluidSystem !== 'three_phase'}
					<div class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
						{#each [['linear', 'Linear'], ['semilog', 'Semi-Log']] as [sk, sl]}
							<button
								type="button"
								onclick={() => (projectData.relpermPlotScale = sk as 'linear' | 'semilog')}
								title="Toggle linear vs semi-log Y-axis (inspect low-Kr breakthrough tails)"
								class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {projectData.relpermPlotScale === sk
									? 'bg-blue-600 font-semibold text-white'
									: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
							>
								{sl}
							</button>
						{/each}
					</div>
					<div class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
						{#each [['actual', 'Actual'], ['normalized', 'Norm']] as [spKey, spLbl]}
							<button
								type="button"
								onclick={() => (projectData.relpermPlotSpace = spKey as 'actual' | 'normalized')}
								title="Compare actual saturations vs normalized kr/kr° vs Sn space across pooled plugs"
								class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {projectData.relpermPlotSpace === spKey
									? 'bg-blue-600 font-semibold text-white'
									: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
							>
								{spLbl}
							</button>
						{/each}
					</div>
					{#if projectData.relpermFluidSystem === 'gas_oil' && projectData.relpermPlotSpace === 'actual'}
						<div class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
							{#each [['sg', 'Sg'], ['sl', 'Sl']] as [gxKey, gxLbl]}
								<button
									type="button"
									onclick={() => (projectData.relpermGasXAxis = gxKey as 'sg' | 'sl')}
									title="Switch X-axis between Gas Saturation Sg (Eclipse SGOF) and Liquid Saturation Sl (CMG *SLT)"
									class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {projectData.relpermGasXAxis === gxKey
										? 'bg-blue-600 font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{gxLbl}
								</button>
							{/each}
						</div>
					{/if}
					{#if projectData.relpermPlotSpace === 'actual' && projectData.relpermPlotScale === 'linear'}
						<button
							type="button"
							onclick={() => (projectData.relpermShowWelge = !projectData.relpermShowWelge)}
							title="Overlay Buckley-Leverett Welge shock-front tangent on fractional flow"
							class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {projectData.relpermShowWelge
								? 'border-amber-600 bg-amber-50 font-semibold text-amber-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							Welge
						</button>
					{/if}
				{:else if workbench.swirrCrossplotTab !== 'relperm'}
					<button
						type="button"
						onclick={() => (swirrLogY = !swirrLogY)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {swirrLogY
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						Log Y
					</button>
				{/if}
			</div>
		{:else if effectiveMode === 'core-qc'}
			{@const cc = wellData.coreComparison}
			{@const activePoro = cc.activePoroCurve}
			<div class="flex items-center gap-1">
				<span
					class="mono-num flex h-5 shrink-0 items-center rounded-xs border border-[var(--accent-primary)]/30 bg-blue-50/70 px-1.5 font-mono text-[10px] font-semibold whitespace-nowrap text-[var(--accent-primary)]"
					title="Core-to-log porosity parity follows the global Project SSOT Basis Contract in the Top Bar ({activePoro})"
				>
					{activePoro} · SSOT
				</span>
				{#each [['dual', 'Dual', `Side-by-side ${activePoro}×CPORE and PERM×CPERM parity crossplots`], ['poro', 'Φ + Depth', `${activePoro}×CPORE parity crossplot + Δ${activePoro} vs. Depth`], ['perm', 'K + Depth', 'PERM×CPERM parity crossplot + Δlog10(K) vs. Depth'], ['depth-error', 'Depth Err', `Δ${activePoro} and Δlog10(K) residuals vs. Depth`]] as [vKey, vLbl, vTip]}
					<button
						type="button"
						title={vTip}
						onclick={() => (workbench.coreQcView = vKey as any)}
						class="h-5 shrink-0 rounded-xs border px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors {workbench.coreQcView ===
						vKey
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{vLbl}
					</button>
				{/each}
				{#if workbench.coreQcView === 'dual' || workbench.coreQcView === 'poro'}
					<button
						type="button"
						title="Zoom porosity parity axes tightly to the core plug range (vs. full 0–0.40 scale)"
						onclick={() => (corePoroZoom = !corePoroZoom)}
						class="h-5 shrink-0 rounded-xs border px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors {corePoroZoom
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{corePoroZoom ? 'Φ Zoom' : 'Φ Full'}
					</button>
				{/if}
				<button
					type="button"
					title="Open Core Depth Shift, Stretch/Compress & Tie-Point matcher"
					onclick={() => (showCoreShiftDrawer = !showCoreShiftDrawer)}
					class="h-5 shrink-0 rounded-xs border px-1.5 text-[10px] font-semibold whitespace-nowrap transition-colors {showCoreShiftDrawer ||
					wellData.coreShiftDirty
						? 'border-amber-500 bg-amber-50 text-amber-900'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-slate-100'}"
				>
					{wellData.coreShiftDirty
						? `Shift (${wellData.coreShiftDelta >= 0 ? '+' : ''}${fmtNum(wellData.coreShiftDelta, 1)}m)`
						: 'Depth Shift'}
				</button>
			</div>
		{:else if effectiveMode === 'perm-parity'}
			<div class="flex items-center gap-1">
				<button
					type="button"
					title="Open the Φ–K crossplot with fitted transform curves (complementary check)"
					onclick={() => (workbench.crossplotTemplateOverride = 'phi-k')}
					class="h-5 rounded-xs border border-blue-200 bg-blue-50 px-1.5 text-[10px] font-semibold text-blue-700 hover:bg-blue-100"
				>
					Φ–K Fit Curves →
				</button>
			</div>
		{:else if effectiveMode === 'phi-k' && workbench.scope === 'multi-well' && workbench.multiWellStep === 'perm-transform'}
			<div class="flex items-center gap-1">
				{#if projectData.permTransformResult?.cloud_diagnostics}
					<div
						class="flex shrink-0 items-center overflow-hidden rounded-xs border border-violet-300 bg-[var(--bg-surface)]"
					>
						{#each [['phi-k', 'Φ–K Cloud'], ['cloud-qc', 'Variogram & QC']] as [pvKey, pvLbl]}
							<button
								type="button"
								onclick={() => (projectData.permTransformPlotView = pvKey as any)}
								class="h-5 px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors {projectData.permTransformPlotView ===
								pvKey
									? 'bg-violet-700 text-white'
									: 'text-[var(--text-secondary)] hover:bg-violet-50'}"
							>
								{pvLbl}
							</button>
						{/each}
					</div>
					{#if projectData.permTransformPlotView === 'phi-k'}
						<button
							type="button"
							title="Toggle translucent overlay of simulated cloud PERM_TRANS scatter on Φ–K"
							onclick={() =>
								(projectData.permTransformCloudShowSimOverlay =
									!projectData.permTransformCloudShowSimOverlay)}
							class="h-5 rounded-xs border px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors {projectData.permTransformCloudShowSimOverlay
								? 'border-violet-500 bg-violet-50 text-violet-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							Sim Cloud
						</button>
					{/if}
				{/if}
				<div
					class="flex shrink-0 items-center overflow-hidden rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					title="Select estimated log porosity curve for Calculated Logs fitting and continuous PERM_TRANS generation (PHIE default; PHIT toggleable)"
				>
					{#each [['PHIE', 'Effective porosity (default)'], ['PHIT', 'Total porosity']] as [cKey, cTip]}
						<button
							type="button"
							title={cTip}
							disabled={projectData.isComputingMultiWell}
							onclick={() => {
								if (projectData.permTransformLogPoroCurve === cKey) return;
								projectData.permTransformLogPoroCurve = cKey as 'PHIE' | 'PHIT';
								projectData.permTransformManualEdits = false;
								projectData.permTransformSavedFits = null;
								if (projectData.permTransformResult && !projectData.isComputingMultiWell) {
									void projectData.onPermTransformRecompute?.();
								}
							}}
							class="h-5 px-1.5 font-mono text-[10px] font-semibold whitespace-nowrap transition-colors disabled:opacity-50 {projectData.permTransformLogPoroCurve ===
							cKey
								? 'bg-emerald-600 text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{cKey}
						</button>
					{/each}
				</div>
				<button
					type="button"
					title="Open the primary Core Parity calibration (CPERM vs. PERM_TRANS)"
					onclick={() => (workbench.crossplotTemplateOverride = 'perm-parity')}
					class="h-5 rounded-xs border border-blue-200 bg-blue-50 px-1.5 text-[10px] font-semibold text-blue-700 hover:bg-blue-100"
				>
					Core Parity →
				</button>
			</div>
		{:else if effectiveMode === 'phi-k' && workbench.scope === 'multi-well' && (workbench.multiWellStep === 'rock-typing' || workbench.multiWellStep === 'rt-classifier')}
			<div class="flex items-center gap-1">
				{#each [['phi-k', 'Φ–K'], ['vsh-k', 'Vsh–K'], ['neuden-vsh', 'ΦN–ρb'], ['lorenz', 'Lorenz'], ['gmm', 'GMM / BIC'], ['carbonate', 'Φ_sec Vug'], ['classifier', 'ML Matrix'], ['explain', 'Explain'], ['facies', 'Facies QC']] as [rvKey, rvLbl]}
					<button
						type="button"
						onclick={() => (projectData.rockTypingPlotView = rvKey as any)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {projectData.rockTypingPlotView ===
						rvKey
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{rvLbl}
					</button>
				{/each}
				{#if projectData.rockTypingPlotView === 'phi-k'}
					<span
						class="mono-num ml-0.5 flex h-5 shrink-0 items-center rounded-xs border border-[var(--accent-primary)]/30 bg-blue-50/70 px-1.5 font-mono text-[10px] font-semibold whitespace-nowrap text-[var(--accent-primary)]"
						title="Log porosity curve follows the global Project SSOT Basis Contract in the Top Bar"
					>
						{projectData.drtLogPoroCurve} · SSOT
					</span>
				{/if}
				{#if projectData.rockTypingPlotView === 'phi-k' || projectData.rockTypingPlotView === 'neuden-vsh'}
					{@const hasFaciesShade = Boolean(
						projectData.rockTypingResult?.diagnostics?.facies_comparison?.has_facies
					)}
					<button
						type="button"
						title="Cycle point shading between Discrete Rock Types, Vshale gradient, and Geological Facies"
						onclick={() => {
							if (projectData.rockTypingColorBy === 'drt') {
								projectData.rockTypingColorBy = 'vshale';
							} else if (projectData.rockTypingColorBy === 'vshale') {
								projectData.rockTypingColorBy = hasFaciesShade ? 'facies' : 'drt';
							} else {
								projectData.rockTypingColorBy = 'drt';
							}
						}}
						class="ml-0.5 h-5 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {projectData.rockTypingColorBy ===
						'facies'
							? 'border-emerald-500 bg-emerald-50 text-emerald-900'
							: projectData.rockTypingColorBy === 'vshale'
								? 'border-amber-500 bg-amber-50 text-amber-900'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{projectData.rockTypingColorBy === 'facies'
							? 'Shade: Facies'
							: projectData.rockTypingColorBy === 'vshale'
								? 'Shade: Vsh'
								: 'Shade: DRT'}
					</button>
				{/if}
			</div>
		{:else if effectiveMode === 'phi-k' && workbench.scope === 'single-well'}
			<div class="flex items-center gap-1">
				<span
					class="mono-num flex h-5 shrink-0 items-center rounded-xs border border-[var(--accent-primary)]/30 bg-blue-50/70 px-1.5 font-mono text-[10px] font-semibold whitespace-nowrap text-[var(--accent-primary)]"
					title="Φ–K crossplot porosity follows the global Project SSOT Basis Contract in the Top Bar"
				>
					{workbench.corePoroCurve} · SSOT
				</span>
				<button
					type="button"
					onclick={() => {
						workbench.crossplotTemplateOverride = 'core-qc';
						workbench.coreQcView = 'dual';
					}}
					class="h-5 rounded-xs border border-blue-200 bg-blue-50 px-1.5 text-[10px] font-semibold text-blue-700 hover:bg-blue-100"
				>
					Core Parity &amp; Depth Error →
				</button>
			</div>
		{:else if effectiveMode === 'mw-distribution'}
			<div class="flex items-center gap-1">
				{#each [['box', 'Box'], ['violin', 'Violin'], ['histogram', 'Hist'], ['cdf', 'CDF'], ['nphi-rhob', 'ΦN–ρb']] as [pKey, pLbl]}
					<button
						type="button"
						onclick={() => (workbench.mwQaqcPlotType = pKey as any)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {workbench.mwQaqcPlotType ===
						pKey
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{pLbl}
					</button>
				{/each}
			</div>
		{:else if effectiveMode === 'vsh-qc'}
			<div class="flex items-center gap-1">
				{#each [['dual', 'Dual', 'VSH_GR × VSH_DN Parity Crossplot + Depth Overlay'], ['gr-fit', 'GR Fit', 'GR vs. VSH_DN Nonlinear Calibration Curves + Parity'], ['histogram', 'Hist / CDF', 'Good-Hole Non-Coal GR Histogram & Cumulative Frequency with Clean/Shale Baselines'], ['depth-error', 'Depth Err', 'VSH_GR vs. VSH_DN Overlay + ΔVsh Residual Track']] as [vKey, vLbl, vTip]}
					<button
						type="button"
						title={vTip}
						onclick={() => (workbench.vshQcView = vKey as any)}
						class="h-5 shrink-0 rounded-xs border px-1.5 text-[10px] font-medium whitespace-nowrap transition-colors {workbench.vshQcView ===
						vKey
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{vLbl}
					</button>
				{/each}
				<button
					type="button"
					title="Open gamma calibration drawer"
					onclick={() => (showVshCalibDrawer = !showVshCalibDrawer)}
					class="h-5 shrink-0 rounded-xs border px-1.5 text-[10px] font-semibold whitespace-nowrap transition-colors {showVshCalibDrawer
						? 'border-emerald-600 bg-emerald-50 text-emerald-900'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-slate-100'}"
				>
					Calibrate {gammaLabel(workbench.lithoParams)} ({fmtNum(
						gammaEndpoints(workbench.lithoParams).clean,
						0
					)}–{fmtNum(gammaEndpoints(workbench.lithoParams).shale, 0)})
				</button>
			</div>
		{:else if effectiveMode === 'nphi-rhob'}
			<div class="flex items-center gap-1">
				<span class="text-[10px] text-[var(--text-muted)]">Pick Endpoint:</span>
				{#each (workbench.lithoParams.model === 'carbonate'
					? [['calc', 'Calcite'], ['dolo', 'Dolomite'], ['clay', 'Clay']]
					: [['sand', 'Sand'], ['silt', 'Silt'], ['clay', 'Clay']]) as [key, lbl]}
					<button
						type="button"
						onclick={() =>
							(activeEndpointKey = activeEndpointKey === key ? null : (key as any))}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {activeEndpointKey ===
						key
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{lbl}
					</button>
				{/each}
				{#if workbench.lithoParams.model === 'carbonate'}
					<button
						type="button"
						title="Switch to RHOB vs PEF / U Crossplot"
						onclick={() => {
							workbench.crossplotTemplateOverride = 'rhob-pef';
						}}
						class="h-5 rounded-xs border border-sky-300 bg-sky-50 px-1.5 text-[10px] font-semibold text-sky-800 hover:bg-sky-100"
					>
						RHOB–PEF →
					</button>
				{/if}
				<button
					type="button"
					title="Open VSH_GR vs. VSH_DN Calibration & Error Plot"
					onclick={() => {
						workbench.crossplotTemplateOverride = 'vsh-qc';
						workbench.vshQcView = 'dual';
					}}
					class="h-5 rounded-xs border border-emerald-300 bg-emerald-50 px-1.5 text-[10px] font-semibold text-emerald-800 hover:bg-emerald-100"
				>
					Vsh Calib →
				</button>
			</div>
		{:else if effectiveMode === 'rhob-pef'}
			<div class="flex items-center gap-1">
				<span class="text-[10px] text-[var(--text-muted)]">Pick Endpoint:</span>
				{#each [['calc', 'Calcite'], ['dolo', 'Dolomite'], ['clay', 'Clay']] as [key, lbl]}
					<button
						type="button"
						onclick={() =>
							(activeEndpointKey = activeEndpointKey === key ? null : (key as any))}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {activeEndpointKey ===
						key
							? 'border-sky-700 bg-sky-700 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{lbl}
					</button>
				{/each}
				<button
					type="button"
					onclick={() => {
						workbench.lithoParams.carbonateLinearizePef = !workbench.lithoParams.carbonateLinearizePef;
					}}
					class="h-5 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {workbench.lithoParams.carbonateLinearizePef
						? 'border-purple-600 bg-purple-600 text-white'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
				>
					{workbench.lithoParams.carbonateLinearizePef ? 'Axis: U = PEF·ρb' : 'Axis: Raw PEF'}
				</button>
			</div>
		{:else if effectiveMode === 'thomas-stieber'}
			<div class="flex flex-wrap items-center gap-1">
				{#if workbench.tsParams.mode === 'by_zone' && tsXplotZones.length > 0}
					<div class="flex items-center gap-0.5 rounded-xs border border-teal-300 bg-teal-50/70 px-1 py-0.5">
						<button
							type="button"
							aria-label="Previous zone"
							onclick={() => stepTsXplotZone(-1)}
							class="h-4 w-4 rounded-xs text-[10px] font-bold text-teal-800 hover:bg-teal-100"
						>
							◀
						</button>
						<select
							aria-label="Active Thomas-Stieber zone"
							value={tsXplotActiveZone ?? ''}
							onchange={(e) =>
								(workbench.tsParams.activeZone = (e.currentTarget as HTMLSelectElement).value)}
							class="h-4 rounded-xs border-0 bg-transparent px-0.5 text-[10px] font-semibold text-teal-950 focus:outline-hidden"
						>
							{#each tsXplotZones as zName (zName)}
								<option value={zName}>{zName}</option>
							{/each}
						</select>
						<button
							type="button"
							aria-label="Next zone"
							onclick={() => stepTsXplotZone(1)}
							class="h-4 w-4 rounded-xs text-[10px] font-bold text-teal-800 hover:bg-teal-100"
						>
							▶
						</button>
					</div>
					<button
						type="button"
						onclick={() =>
							(workbench.tsParams.showContextZones = !workbench.tsParams.showContextZones)}
						title="Show other visible zones as muted background context"
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {workbench
							.tsParams.showContextZones
							? 'border-slate-400 bg-slate-100 text-slate-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						+ Context
					</button>
				{/if}

				<span class="text-[10px] text-[var(--text-muted)]">
					{tsXplotActiveZone ? `Pick (${tsXplotActiveZone}):` : 'Pick Φ:'}
				</span>
				{#each [['ts-sand', 'A · Φmax'], ['ts-shale', 'B · Φsh']] as [key, lbl]}
					<button
						type="button"
						onclick={() =>
							(activeEndpointKey = activeEndpointKey === key ? null : (key as any))}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {activeEndpointKey ===
						key
							? 'border-teal-700 bg-teal-700 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{lbl}
					</button>
				{/each}

				<div class="flex items-center gap-0.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5">
					{#each [
						['gr', 'GR'],
						['rt', 'Rt'],
						['zone', 'Zone']
					] as [cKey, cLbl]}
						<button
							type="button"
							onclick={() => (workbench.tsParams.xplotColorBy = cKey as 'gr' | 'rt' | 'zone')}
							class="h-4 rounded-xs px-1.5 text-[9.5px] font-semibold transition-colors {workbench
								.tsParams.xplotColorBy === cKey
								? 'bg-slate-800 text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{cLbl}
						</button>
					{/each}
				</div>

				<button
					type="button"
					onclick={() => (showTsStructuralGrid = !showTsStructuralGrid)}
					title="Toggle structural triangle (A-B-D) isoline grid"
					class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {showTsStructuralGrid
						? 'border-rose-300 bg-rose-50 text-rose-800 hover:bg-rose-100'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
				>
					Structural Grid: {showTsStructuralGrid ? 'On' : 'Off'}
				</button>

				{#if tsXplotLiveQc}
					<span
						class="mono-num rounded-xs border px-1.5 py-0.5 text-[9.5px] font-semibold {tsXplotLiveQc.disabled
							? 'border-slate-300 bg-slate-100 text-slate-600'
							: tsXplotLiveQc.oobPct >= 25
								? 'border-rose-300 bg-rose-50 text-rose-800'
								: tsXplotLiveQc.oobPct >= 15
									? 'border-amber-300 bg-amber-50 text-amber-800'
									: 'border-emerald-300 bg-emerald-50 text-emerald-800'}"
					>
						{tsXplotLiveQc.disabled
							? `TS Off (${tsXplotLiveQc.total} pts)`
							: `${tsXplotLiveQc.total} pts · OOB ${tsXplotLiveQc.oobPct}%`}
					</span>
				{/if}
			</div>
		{:else if effectiveMode === 'klein-anisotropy'}
			<div class="flex flex-wrap items-center gap-1">
				{#if workbench.tsParams.mode === 'by_zone' && tsXplotZones.length > 0}
					<div class="flex items-center gap-0.5 rounded-xs border border-teal-300 bg-teal-50/70 px-1 py-0.5">
						<button
							type="button"
							aria-label="Previous zone"
							onclick={() => stepTsXplotZone(-1)}
							class="h-4 w-4 rounded-xs text-[10px] font-bold text-teal-800 hover:bg-teal-100"
						>
							◀
						</button>
						<select
							aria-label="Active Klein anisotropy zone"
							value={tsXplotActiveZone ?? ''}
							onchange={(e) =>
								(workbench.tsParams.activeZone = (e.currentTarget as HTMLSelectElement).value)}
							class="h-4 rounded-xs border-0 bg-transparent px-0.5 text-[10px] font-semibold text-teal-950 focus:outline-hidden"
						>
							{#each tsXplotZones as zName (zName)}
								<option value={zName}>{zName}</option>
							{/each}
						</select>
						<button
							type="button"
							aria-label="Next zone"
							onclick={() => stepTsXplotZone(1)}
							class="h-4 w-4 rounded-xs text-[10px] font-bold text-teal-800 hover:bg-teal-100"
						>
							▶
						</button>
					</div>
				{/if}
				<span class="text-[10px] text-[var(--text-muted)]">
					Klein–Hagiwara (1995/1997) Anisotropy Grid · Shale Rh/Rv anchor
				</span>
			</div>
		{:else if effectiveMode === 'pickett'}
			{@const hasRhobCurve = (wellData.curves['RHOB']?.length ?? 0) > 0}
			{@const hasDtcCurve = (wellData.curves['DTC']?.length ?? 0) > 0}
			{@const hingleDefaults = defaultHingleEndpoints(hingleYAxis, workbench.lithoParams)}
			<div class="flex flex-wrap items-center gap-1">
				{#each [['pickett', 'Pickett (Log-Log)'], ['hingle', 'Hingle (Linear)']] as [vKey, vLbl]}
					<button
						type="button"
						onclick={() => (pickettView = vKey as 'pickett' | 'hingle')}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {pickettView ===
						vKey
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{vLbl}
					</button>
				{/each}
				{#if pickettView === 'hingle'}
					<span class="ml-1 text-[10px] text-[var(--text-muted)]">Y:</span>
					{#each [
						['PHIT', 'PHIT', true],
						['RHOB', 'RHOB', hasRhobCurve],
						['DTC', 'DTC', hasDtcCurve]
					] as [yKey, yLbl, available]}
						<button
							type="button"
							disabled={!available}
							title={available
								? `Plot ${yLbl} on Hingle Y-axis`
								: `${yLbl} curve not available in this well`}
							onclick={() => (hingleYAxis = yKey as HingleYAxis)}
							class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {!available
								? 'cursor-not-allowed border-[var(--border-hairline)] bg-slate-50 text-slate-300'
								: hingleYAxis === yKey
									? 'border-indigo-600 bg-indigo-600 text-white'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{yLbl}
						</button>
					{/each}
					{#if hingleYAxis === 'RHOB' && hasRhobCurve}
						<label class="ml-1 flex items-center gap-1 text-[10px] text-[var(--text-muted)]">
							<span>ρma</span>
							<input
								type="number"
								step="0.01"
								min="2.0"
								max="3.2"
								value={hingleRhoMaOverride ?? hingleDefaults.matrixVal}
								oninput={(e) => {
									const v = Number((e.currentTarget as HTMLInputElement).value);
									hingleRhoMaOverride = Number.isFinite(v) ? v : null;
								}}
								class="h-5 w-14 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 font-mono text-[10px] text-[var(--text-primary)]"
							/>
						</label>
						{#if hingleRhoMaOverride !== null}
							<button
								type="button"
								title="Reset ρma to lithology model default"
								onclick={() => (hingleRhoMaOverride = null)}
								class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] text-[var(--text-secondary)] hover:bg-slate-100"
							>
								↺
							</button>
						{/if}
					{:else if hingleYAxis === 'DTC' && hasDtcCurve}
						<label class="ml-1 flex items-center gap-1 text-[10px] text-[var(--text-muted)]">
							<span>Δtma</span>
							<input
								type="number"
								step="0.5"
								min="30"
								max="100"
								value={hingleDtMaOverride ?? hingleDefaults.matrixVal}
								oninput={(e) => {
									const v = Number((e.currentTarget as HTMLInputElement).value);
									hingleDtMaOverride = Number.isFinite(v) ? v : null;
								}}
								class="h-5 w-14 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 font-mono text-[10px] text-[var(--text-primary)]"
							/>
						</label>
						{#if hingleDtMaOverride !== null}
							<button
								type="button"
								title="Reset Δtma to lithology model default"
								onclick={() => (hingleDtMaOverride = null)}
								class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] text-[var(--text-secondary)] hover:bg-slate-100"
							>
								↺
							</button>
						{/if}
					{/if}
				{/if}
			</div>
		{:else if effectiveMode === 'shf'}
			{@const isPseudoJToolbar =
				(projectData.shfParams.calibrationSource ?? 'scal') === 'pseudo_j'}
			{@const isChooToolbar =
				(projectData.shfParams.calibrationSource ?? 'scal') === 'choo'}
			{@const realScalCount =
				projectData.shfResult?.has_real_scal === true
					? (projectData.shfResult?.scal_data?.pc?.length ?? 0)
					: 0}
			<div class="flex items-center gap-1">
				{#each [['scal_fit', isChooToolbar ? 'Choo J–Swb' : isPseudoJToolbar ? 'Pseudo-J Fit' : 'SCAL Curve Fit'], ['height_profile', 'Sw vs. Height'], ...(workbench.scope === 'multi-well' ? [['fwl_diag', 'FWL Diagnostics']] : [])] as [vKey, vLbl]}
					<button
						type="button"
						onclick={() => (shfView = vKey as any)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {shfView ===
						vKey
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{vLbl}
					</button>
				{/each}
				{#if shfView === 'scal_fit'}
					{#if isChooToolbar}
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						>
							{#each [['j_swb', 'J vs Sw'], ['parity', 'SW_CHOO vs SWT']] as [pKey, pLbl]}
								<button
									type="button"
									onclick={() =>
										(projectData.shfParams.chooPlotView = pKey as
											| 'j_swb'
											| 'parity')}
									class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {(projectData
										.shfParams.chooPlotView ?? 'j_swb') === pKey
										? 'bg-emerald-600 font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{pLbl}
								</button>
							{/each}
						</div>
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						>
							{#each [['well', 'Well'], ['zone', 'Zone'], ['swb', 'Swb']] as [cKey, cLbl]}
								<button
									type="button"
									onclick={() =>
										(projectData.shfParams.chooColorBy = cKey as
											| 'well'
											| 'zone'
											| 'swb')}
									class="h-5 px-1.5 text-[10px] font-medium transition-colors [&:not(:last-child)]:border-r [&:not(:last-child)]:border-[var(--border-hairline)] {(projectData
										.shfParams.chooColorBy ?? 'well') === cKey
										? 'bg-slate-700 font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{cLbl}
								</button>
							{/each}
						</div>
					{:else if isPseudoJToolbar || (projectData.shfResult?.model ?? projectData.shfParams.model ?? 'leverett_j') === 'leverett_j'}
						<div
							class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						>
							{#each [['swn', 'J vs Swn'], ['sw', 'J vs Sw']] as [sKey, sLbl]}
								<button
									type="button"
									onclick={() => projectData.setShfJSatMode(sKey as 'swn' | 'sw')}
									title={sKey === 'swn'
										? 'Plot & fit J vs Normalized Water Saturation (Swn)'
										: 'Plot & fit J vs Water Saturation (Sw)'}
									class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {(projectData
										.shfParams.jSatMode ?? (isPseudoJToolbar ? 'sw' : 'swn')) ===
									sKey
										? 'bg-blue-600 font-semibold text-white'
										: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{sLbl}
								</button>
							{/each}
						</div>
					{/if}
					{#if isPseudoJToolbar}
						<button
							type="button"
							onclick={() =>
								(projectData.shfParams.pseudoJOverlayScal =
									!projectData.shfParams.pseudoJOverlayScal)}
							title={realScalCount > 0
								? `Toggle overlay of ${realScalCount} lab SCAL points on the Pseudo-J crossplot`
								: 'Overlay lab SCAL points when available in project'}
							class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {projectData
								.shfParams.pseudoJOverlayScal
								? 'border-emerald-600 bg-emerald-50 font-semibold text-emerald-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							SCAL Overlay{realScalCount > 0 ? ` (${realScalCount})` : ''}
						</button>
					{/if}
					<button
						type="button"
						onclick={() => (shfLogScale = !shfLogScale)}
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {shfLogScale
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						Log-Log
					</button>
				{/if}
			</div>
		{/if}
	</div>

	{#if effectiveMode === 'depth-alignment-qc' && depthAlignSummary && depthAlignSummary.rows.length > 0}
		<div
			class="mono-num flex shrink-0 flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			<div class="flex flex-wrap items-center gap-x-2.5 text-slate-700">
				<span>Ref: <strong>{depthAlignSummary.referenceCurve}</strong></span>
				<span class="text-emerald-800">
					Aligned: <strong>{depthAlignSummary.alignedCount}</strong>
				</span>
				{#if depthAlignSummary.minorCount > 0}
					<span class="text-amber-700">
						Minor: <strong>{depthAlignSummary.minorCount}</strong>
					</span>
				{/if}
				{#if depthAlignSummary.offDepthCount > 0}
					<span class="font-bold text-red-700">
						Off-Depth: <strong>{depthAlignSummary.offDepthCount}</strong>
					</span>
				{/if}
				{#if depthAlignSummary.variableDriftCount > 0}
					<span class="text-indigo-700">
						Var. Stretch: <strong>{depthAlignSummary.variableDriftCount}</strong>
					</span>
				{/if}
			</div>
			<div class="flex flex-wrap items-center gap-x-2 text-[9.5px] text-slate-600">
				{#each depthAlignSummary.rows as r (r.CURVE)}
					<button
						type="button"
						onclick={() => (workbench.depthAlignFocusCurve = r.CURVE)}
						title={`${r.CURVE} vs ${r.REF_CURVE}: Shift ${r.SHIFT_DISPLAY >= 0 ? '+' : ''}${r.SHIFT_DISPLAY} ${depthDisplay.unit} (${r.SHIFT_SAMPLES >= 0 ? '+' : ''}${r.SHIFT_SAMPLES} samp), Conf ${r.CONFIDENCE.toFixed(2)}, Status ${r.STATUS}`}
						class="cursor-pointer rounded-2xs px-1 py-0.2 hover:bg-slate-200/70 {workbench.depthAlignFocusCurve ===
						r.CURVE
							? 'bg-slate-200 font-semibold'
							: ''}"
					>
						<strong>{r.CURVE}</strong>:
						<span
							class={r.STATUS === 'OFF_DEPTH'
								? 'font-bold text-red-700'
								: r.STATUS === 'MINOR'
									? 'font-semibold text-amber-700'
									: r.STATUS === 'LOW_SIGNAL'
										? 'text-slate-400'
										: 'text-emerald-700'}
						>
							{r.SHIFT_DISPLAY >= 0 ? '+' : ''}{r.SHIFT_DISPLAY}{depthDisplay.unit}
						</span>
					</button>
				{/each}
			</div>
		</div>
	{/if}

	{#if effectiveMode === 'env-corr-qc' && envQcSummary && envQcSummary.totalSamples > 0}
		<div
			class="mono-num flex shrink-0 flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			{#if workbench.envQcViewMode === 'invasion'}
				<div class="flex flex-wrap items-center gap-x-2.5 text-slate-700">
					<span>Invaded: <strong>{envQcSummary.invadedPct}%</strong></span>
					<span class="text-emerald-800">
						HC-like: <strong>{envQcSummary.invasion.hcLikePct}%</strong>
					</span>
					<span class="text-blue-800">
						Water-like: <strong>{envQcSummary.invasion.waterLikePct}%</strong>
					</span>
					<span>Tight: <strong>{envQcSummary.invasion.tightPct}%</strong></span>
					{#if envQcSummary.invasion.anomalousPct > 0}
						<span class="text-amber-800">
							Anomalous: <strong>{envQcSummary.invasion.anomalousPct}%</strong>
						</span>
					{/if}
				</div>
				<div class="flex flex-wrap items-center gap-x-2 text-[9.5px] text-slate-600">
					<span>
						Median di: <strong>{envQcSummary.invasion.medianDiIn !== null ? `${envQcSummary.invasion.medianDiIn}"` : '—'}</strong>
					</span>
					<span>
						P90 di: <strong>{envQcSummary.invasion.p90DiIn !== null ? `${envQcSummary.invasion.p90DiIn}"` : '—'}</strong>
					</span>
				</div>
			{:else}
				<div class="flex flex-wrap items-center gap-x-2 text-slate-700">
					<span>
						Washout: <strong
							class={envQcSummary.washoutPct > 10 ? 'text-amber-700' : 'text-slate-900'}
							>{envQcSummary.washoutPct}%</strong
						>
					</span>
					<span>
						|DRHO|&gt;0.15: <strong
							class={envQcSummary.drhoHighPct > 5 ? 'text-red-700' : 'text-slate-900'}
							>{envQcSummary.drhoHighPct}%</strong
						>
					</span>
					{#if envQcSummary.invadedPct > 0}
						<span>Invaded: <strong>{envQcSummary.invadedPct}%</strong></span>
					{/if}
					{#if envQcSummary.cycleSkipCount > 0}
						<span class="text-red-700">
							Cycle Skips: <strong>{envQcSummary.cycleSkipCount}</strong>
						</span>
					{/if}
				</div>
				{#if !envQcSummary.hasEnvCorr}
					<span
						class="rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 font-sans text-[9.5px] font-medium text-amber-900"
					>
						Raw preview — click Apply Env Corrections in Data &amp; QAQC for *_ENV_CORR
						&amp; ±1σ
					</span>
				{:else}
					<div class="flex flex-wrap items-center gap-x-2 text-[9.5px] text-slate-600">
						{#each envQcSummary.rows as r (r.CURVE)}
							<span
								title={`${r.CURVE}: Unchanged ${r.GOOD_PCT}%, Corrected ${r.CORRECTED_PCT}%, Unreliable ${r.UNRELIABLE_PCT}%`}
							>
								<strong>{r.CURVE}</strong>:
								<span
									class={r.UNRELIABLE_PCT > 10
										? 'font-bold text-red-700'
										: 'text-emerald-700'}
								>
									{r.MEAN_CONF !== null ? r.MEAN_CONF.toFixed(2) : '—'}
								</span>
							</span>
						{/each}
					</div>
				{/if}
			{/if}
		</div>
	{/if}

	{#if effectiveMode === 'imputation-qc' && imputationQcSummary && imputationQcSummary.curves.length > 0 && workbench.imputationQcViewMode !== 'matrix'}
		{#if workbench.imputationQcViewMode === 'depth'}
			<div
				class="mono-num flex shrink-0 flex-col gap-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
			>
				<div class="flex flex-wrap items-center gap-1.5 text-slate-700">
					<span
						class="rounded-xs border px-1.5 py-0 font-sans text-[9.5px] font-semibold {workbench.imputationPreviewActive
							? 'border-amber-300 bg-amber-50 text-amber-900'
							: 'border-cyan-200 bg-cyan-50 text-cyan-900'}"
					>
						{workbench.imputationPreviewActive ? 'Preview (Unsaved)' : 'Saved *_IMP'}
					</span>
					{#each imputationQcSummary.curves as cInfo (cInfo.curve)}
						{@const cv = cInfo.summary?.cv_metrics}
						{@const edgeStatus = cInfo.summary?.edge_qc_status ?? 'ok'}
						{@const preds = cInfo.summary?.predictors_used}
						<span
							title={preds?.length ? `Predictors for ${cInfo.curve}: ${preds.join(', ')}` : `${cInfo.curve} imputation summary`}
							class="inline-flex flex-wrap items-center gap-x-1.5 rounded-xs border border-slate-200/90 bg-white px-1.5 py-0.5 text-[9.5px] text-slate-700"
						>
							<strong class="font-sans text-slate-900">{cInfo.curve}</strong>
							<span>
								<strong class="text-sky-800">{cInfo.filledCount}</strong> pts ({cInfo.gaps.length}g)
							</span>
							{#if cv && cv.rmse != null}
								<span class="text-slate-600">RMSE <strong>{cv.rmse.toFixed(3)}</strong></span>
							{/if}
							{#if cv && cv.r2 != null}
								<span>
									R²
									<strong
										class={cv.r2 >= 0.75
											? 'text-emerald-700'
											: cv.r2 >= 0.5
												? 'text-amber-700'
												: 'text-red-700'}
									>
										{cv.r2.toFixed(2)}
									</strong>
								</span>
							{/if}
							{#if cv && cv.ccc != null}
								<span class="text-slate-600">CCC <strong>{cv.ccc.toFixed(2)}</strong></span>
							{/if}
							{#if cInfo.summary?.max_edge_step != null}
								<span>
									Δ
									<strong
										class={edgeStatus === 'fail'
											? 'text-red-700'
											: edgeStatus === 'warn'
												? 'text-amber-700'
												: 'text-emerald-700'}
									>
										{cInfo.summary.max_edge_step.toFixed(3)}
									</strong>
								</span>
							{/if}
						</span>
					{/each}
				</div>
			</div>
		{:else}
			{@const activeCurveInfo =
				imputationQcSummary.curves.find((c) => c.curve === workbench.imputationQcTargetCurve) ??
				imputationQcSummary.curves[0]}
			{@const cv = activeCurveInfo?.summary?.cv_metrics}
			{@const edgeStatus = activeCurveInfo?.summary?.edge_qc_status ?? 'ok'}
			<div
				class="mono-num flex shrink-0 flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
			>
				<div class="flex flex-wrap items-center gap-x-2.5 text-slate-700">
					<span
						class="rounded-xs border px-1.5 py-0 font-sans text-[9.5px] font-semibold {workbench.imputationPreviewActive
							? 'border-amber-300 bg-amber-50 text-amber-900'
							: 'border-cyan-200 bg-cyan-50 text-cyan-900'}"
					>
						{workbench.imputationPreviewActive ? 'Preview (Unsaved)' : 'Saved *_IMP'} · {activeCurveInfo.curve}
					</span>
					<span>
						Filled: <strong class="text-sky-800">{activeCurveInfo.filledCount}</strong> pts
						({activeCurveInfo.gaps.length} gap{activeCurveInfo.gaps.length === 1 ? '' : 's'})
					</span>
					{#if cv && cv.rmse != null}
						<span>
							Holdout RMSE: <strong>{cv.rmse.toFixed(4)}</strong>
						</span>
					{/if}
					{#if cv && cv.r2 != null}
						<span>
							R²:
							<strong
								class={cv.r2 >= 0.75
									? 'text-emerald-700'
									: cv.r2 >= 0.5
										? 'text-amber-700'
										: 'text-red-700'}
							>
								{cv.r2.toFixed(2)}
							</strong>
						</span>
					{/if}
					{#if cv && cv.ccc != null}
						<span>
							CCC: <strong>{cv.ccc.toFixed(2)}</strong>
						</span>
					{/if}
					{#if activeCurveInfo?.summary?.max_edge_step != null}
						<span>
							Max Edge Δ:
							<strong
								class={edgeStatus === 'fail'
									? 'text-red-700'
									: edgeStatus === 'warn'
										? 'text-amber-700'
										: 'text-emerald-700'}
							>
								{activeCurveInfo.summary.max_edge_step.toFixed(3)}
							</strong>
						</span>
					{/if}
				</div>
				{#if activeCurveInfo?.summary?.predictors_used?.length}
					<span class="font-sans text-[9.5px] text-slate-500">
						Predictors: {activeCurveInfo.summary.predictors_used.join(', ')}
					</span>
				{/if}
			</div>
		{/if}
	{/if}

	{#if effectiveMode === 'rhob-recon-qc' && rhobReconQcSummary && rhobReconQcSummary.totalSamples > 0}
		{@const rhobMethodLabel =
			rhobReconQcSummary.methodUsed === 'multivariate'
				? 'Ridge'
				: rhobReconQcSummary.methodUsed === 'gardner'
					? 'Gardner'
					: rhobReconQcSummary.methodUsed === 'den_correction'
						? 'NPHI + VSH_GR'
						: rhobReconQcSummary.methodUsed}
		<div
			class="mono-num flex shrink-0 flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			<div class="flex flex-wrap items-center gap-x-2.5 text-slate-700">
				<span class="rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0 font-sans text-[9.5px] font-semibold text-amber-900">
					Badhole {rhobReconQcSummary.hasNphiReconstructed || rhobReconQcSummary.hasNphiSynthetic ? 'RHOB/NPHI' : 'RHOB'} QC{#if rhobMethodLabel} · {rhobMethodLabel}{#if rhobReconQcSummary.predictorsUsed.length > 0} <span class="mono-num font-normal text-amber-800">({rhobReconQcSummary.predictorsUsed.join(', ')})</span>{/if}{/if}
				</span>
				<span>
					Reconstructed: <strong class="text-amber-800">{rhobReconQcSummary.reconstructedCount}</strong>
					({rhobReconQcSummary.reconstructedPct}%)
				</span>
				{#if rhobReconQcSummary.goodHoleRmse !== null}
					<span>
						Blind RMSE:
						<strong
							class={rhobReconQcSummary.goodHoleRmse <= 0.06
								? 'text-emerald-700'
								: rhobReconQcSummary.goodHoleRmse <= 0.12
									? 'text-amber-700'
									: 'text-red-700'}
						>
							{rhobReconQcSummary.goodHoleRmse.toFixed(3)}
						</strong> g/cc
					</span>
				{/if}
				{#if rhobReconQcSummary.goodHoleR2 !== null}
					<span
						title={`Blind 1:1 R² (Nash-Sutcliffe = 1 − SS_res/SS_tot; < 0 means synthetic error exceeds gauge-hole σ=${rhobReconQcSummary.goodHoleStd !== null ? rhobReconQcSummary.goodHoleStd.toFixed(3) : '—'} g/cc). CCC=${rhobReconQcSummary.goodHoleCcc !== null ? rhobReconQcSummary.goodHoleCcc.toFixed(2) : '—'} | Pearson r=${rhobReconQcSummary.goodHolePearsonR !== null ? rhobReconQcSummary.goodHolePearsonR.toFixed(2) : '—'}.`}
					>
						Blind R²₁:₁:
						<strong
							class={rhobReconQcSummary.goodHoleR2 >= 0.6
								? 'text-emerald-700'
								: rhobReconQcSummary.goodHoleR2 >= 0.3
									? 'text-amber-700'
									: 'text-red-700'}
						>
							{rhobReconQcSummary.goodHoleR2.toFixed(2)}
						</strong>
					</span>
				{/if}
				{#if rhobReconQcSummary.goodHoleCcc !== null}
					<span
						title={`Lin's Concordance Correlation Coefficient (CCC) in [-1, 1] between RHOB_SYN and measured RHOB in gauge hole (Pearson r=${rhobReconQcSummary.goodHolePearsonR !== null ? rhobReconQcSummary.goodHolePearsonR.toFixed(2) : '—'}).`}
					>
						CCC:
						<strong class={metricToneClass(gradeCcc(rhobReconQcSummary.goodHoleCcc))}>
							{rhobReconQcSummary.goodHoleCcc.toFixed(2)}
						</strong>
					</span>
				{/if}
				{#if rhobReconQcSummary.goodHoleBias !== null}
					<span>
						Bias:
						<strong class={Math.abs(rhobReconQcSummary.goodHoleBias) <= 0.02 ? 'text-slate-800' : 'text-amber-700'}>
							{rhobReconQcSummary.goodHoleBias >= 0 ? '+' : ''}{rhobReconQcSummary.goodHoleBias.toFixed(3)}
						</strong>
					</span>
				{/if}
				{#if rhobReconQcSummary.meanDrhob !== null}
					<span class="text-blue-800">
						Mean Δρb: <strong>{rhobReconQcSummary.meanDrhob >= 0 ? '+' : ''}{rhobReconQcSummary.meanDrhob.toFixed(3)}</strong>
					</span>
				{/if}
				{#if rhobReconQcSummary.meanDphit !== null}
					<span class="text-teal-800">
						ΔΦD: <strong>{rhobReconQcSummary.meanDphit >= 0 ? '+' : ''}{(rhobReconQcSummary.meanDphit * 100).toFixed(1)} p.u.</strong>
					</span>
				{/if}
				{#if rhobReconQcSummary.hasNphiReconstructed || rhobReconQcSummary.hasNphiSynthetic}
					<span class="text-sky-800">
						NPHI: <strong>{rhobReconQcSummary.nphiReconstructedCount}</strong> pts{#if rhobReconQcSummary.nphiGoodHoleRmse !== null} · RMSE <strong>{rhobReconQcSummary.nphiGoodHoleRmse.toFixed(3)}</strong>{/if}{#if rhobReconQcSummary.meanDnphi !== null} · ΔφN <strong>{rhobReconQcSummary.meanDnphi >= 0 ? '+' : ''}{rhobReconQcSummary.meanDnphi.toFixed(3)}</strong>{/if}
					</span>
				{/if}
				{#if rhobReconQcSummary.hasDtcReconstructed || rhobReconQcSummary.hasDtcSynthetic}
					<span class="text-purple-800">
						DTC: <strong>{rhobReconQcSummary.dtcReconstructedCount}</strong> pts{#if rhobReconQcSummary.dtcGoodHoleRmse !== null} · RMSE <strong>{rhobReconQcSummary.dtcGoodHoleRmse.toFixed(1)}</strong> {rhobReconQcSummary.dtcUnit}{/if}
					</span>
				{:else if rhobReconQcSummary.hasRawDtc}
					<span
						class="text-slate-500"
						title="DTC curve is present on this well. Enable DTC Repair in QAQC → Badhole Reconstruction to repair cycle skips / mud arrivals."
					>
						DTC: <strong>{rhobReconQcSummary.dtcScope && rhobReconQcSummary.dtcScope !== 'off' ? '0 pts (clean)' : 'off'}</strong>
					</span>
				{/if}
				{#if rhobReconQcSummary.hasDtsReconstructed || rhobReconQcSummary.hasDtsSynthetic}
					<span class="text-teal-800">
						DTS: <strong>{rhobReconQcSummary.dtsReconstructedCount}</strong> pts{#if rhobReconQcSummary.dtsGoodHoleRmse !== null} · RMSE <strong>{rhobReconQcSummary.dtsGoodHoleRmse.toFixed(1)}</strong> {rhobReconQcSummary.dtsUnit}{/if}
					</span>
				{:else if rhobReconQcSummary.hasRawDts}
					<span
						class="text-slate-500"
						title="DTS curve is present on this well. Enable DTS Repair in QAQC → Badhole Reconstruction to repair washout shear / Vp-Vs anomalies."
					>
						DTS: <strong>{rhobReconQcSummary.dtsScope && rhobReconQcSummary.dtsScope !== 'off' ? '0 pts (clean)' : 'off'}</strong>
					</span>
				{/if}
			</div>
			{#if !rhobReconQcSummary.hasReconstructed}
				<span
					class="rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 font-sans text-[9.5px] font-medium text-amber-900"
				>
					Raw preview — run Badhole RHOB Reconstruction in QAQC or Litho/Poro
				</span>
			{:else}
				<div class="flex flex-wrap items-center gap-x-2 text-[9.5px]">
					{#if rhobReconQcSummary.coreCount > 0 && rhobReconQcSummary.coreRmseRaw !== null && rhobReconQcSummary.coreRmseRecon !== null}
						<span class="text-slate-700">
							Core RMSE: <strong>{rhobReconQcSummary.coreRmseRaw.toFixed(3)}</strong> →
							<strong
								class={rhobReconQcSummary.coreRmseRecon <= rhobReconQcSummary.coreRmseRaw
									? 'text-emerald-700'
									: 'text-amber-700'}
							>
								{rhobReconQcSummary.coreRmseRecon.toFixed(3)}
							</strong>
						</span>
					{/if}
					{#if rhobReconQcSummary.assertions.length > 0}
						<button
							type="button"
							onclick={() => (showRhobReconQcChecks = !showRhobReconQcChecks)}
							title="Expand/collapse individual badhole RHOB reconstruction QC checks"
							class="cursor-pointer rounded-xs border px-1.5 py-0 font-sans font-semibold transition-colors {rhobReconQcSummary.failCount > 0
								? 'border-red-200 bg-red-50 text-red-800 hover:bg-red-100'
								: rhobReconQcSummary.warnCount > 0
									? 'border-amber-200 bg-amber-50 text-amber-900 hover:bg-amber-100'
									: 'border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'}"
						>
							QC: {rhobReconQcSummary.passCount}/{rhobReconQcSummary.assertions.length} Pass{#if rhobReconQcSummary.warnCount > 0} · {rhobReconQcSummary.warnCount} Warn{/if}{#if rhobReconQcSummary.failCount > 0} · {rhobReconQcSummary.failCount} Fail{/if} {showRhobReconQcChecks ? '▴' : '▾'}
						</button>
					{/if}
				</div>
			{/if}
		</div>
		{#if showRhobReconQcChecks && rhobReconQcSummary.assertions.length > 0}
			<div
				class="flex shrink-0 flex-wrap items-start gap-x-3 gap-y-1 border-b border-[var(--border-hairline)] bg-white px-2.5 py-1.5 text-[9.5px]"
			>
				{#each rhobReconQcSummary.assertions as chk (chk.id)}
					<div class="flex items-start gap-1 leading-snug">
						<span
							class="mt-0.5 shrink-0 rounded-xs px-1 py-0 text-[8.5px] font-bold uppercase {chk.status === 'pass'
								? 'bg-emerald-100 text-emerald-800'
								: chk.status === 'warn'
									? 'bg-amber-100 text-amber-900'
									: 'bg-red-100 text-red-800'}"
						>
							{chk.status}
						</span>
						<span class="text-slate-700">
							<strong class="text-slate-900">{chk.label}:</strong> {chk.detail}
						</span>
					</div>
				{/each}
			</div>
		{/if}
	{/if}

	{#if effectiveMode === 'bulk-vol-qc' && bulkVolQcSummary && bulkVolQcSummary.validSamples > 0}
		<div
			class="flex shrink-0 flex-col gap-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1.5 text-[10px]"
		>
			<!-- Row 1: Provenance + Volume Budget KPIs -->
			<div class="mono-num flex flex-wrap items-center justify-between gap-x-2.5 gap-y-1 text-slate-700">
				<div class="flex flex-wrap items-center gap-1.5">
					<span
						class="rounded-xs border border-slate-200 bg-white px-1.5 py-0 font-sans text-[9.5px] font-semibold text-slate-700"
					>
						{bulkVolQcSummary.scopeLabel}
					</span>
					{#if workbench.brushedDepthIndices.size > 0}
						<button
							type="button"
							onclick={() => workbench.setBrushedIndices([])}
							class="rounded-xs border border-blue-200 bg-blue-50 px-1 py-0 font-sans text-[9px] font-semibold text-blue-700 hover:bg-blue-100"
							title="Clear active depth selection"
						>
							Clear ×
						</button>
					{/if}
					{#if bulkVolQcSummary.tierCounts.rxo > 0}
						<span
							class="rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0 font-semibold text-emerald-800"
							title="Measured flushed-zone resistivity (Tier 1 Rxo + downhole Rmf)"
						>
							Rxo {bulkVolQcSummary.tierPcts.rxo}%{#if bulkVolQcSummary.rxoCurve} ({bulkVolQcSummary.rxoCurve}){/if}
						</span>
					{/if}
					{#if bulkVolQcSummary.tierCounts.poupon > 0}
						<span
							class="rounded-xs border border-slate-300 bg-slate-100 px-1.5 py-0 font-semibold text-slate-700"
							title="Empirical Poupon flushed-zone fallback (Sxo = Swe^c)"
						>
							Sw^{bulkVolQcSummary.flushExponent.toFixed(1)} {bulkVolQcSummary.tierPcts.poupon}%
						</span>
					{/if}
					{#if bulkVolQcSummary.tierCounts.sxoEst > 0}
						<span
							class="rounded-xs border border-violet-200 bg-violet-50 px-1.5 py-0 font-semibold text-violet-800"
							title="Previewing porosity SXO_EST curve — re-run Saturation for model-consistent flushed-zone Sxo"
						>
							SXO_EST* {bulkVolQcSummary.tierPcts.sxoEst}%
						</span>
					{/if}
					{#if bulkVolQcSummary.tierCounts.obm > 0}
						<span
							class="rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-0 font-semibold text-amber-900"
							title="Oil-/synthetic-based mud collapsed to Total HC"
						>
							OBM {bulkVolQcSummary.tierPcts.obm}%
						</span>
					{/if}
					{#if bulkVolQcSummary.medianRmf !== null}
						<span
							class="text-[9.5px] text-slate-600"
							title="Median downhole mud-filtrate resistivity vs formation water resistivity"
						>
							Rmf: <strong>{bulkVolQcSummary.medianRmf.toFixed(3)}</strong>{#if bulkVolQcSummary.rmfOverRw !== null} · Rmf/Rw: <strong>{bulkVolQcSummary.rmfOverRw.toFixed(1)}×</strong>{/if}
						</span>
					{/if}
				</div>
				<span
					class="text-[9.5px] font-semibold {bulkVolQcSummary.maxClosureError < 1e-4
						? 'text-emerald-700'
						: 'text-amber-700'}"
					title="Mass-balance closure check: max |CBW + BVWE + BVHC − PHIT|"
				>
					Σ = PHIT {bulkVolQcSummary.maxClosureError < 1e-4 ? '✓' : `(Δ ${bulkVolQcSummary.maxClosureError.toFixed(4)})`}
				</span>
			</div>

			<!-- Row 2: Mean Bulk Volume Budget -->
			<div class="mono-num flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[9.5px] text-slate-700">
				<span>PHIT: <strong>{bulkVolQcSummary.meanPhit?.toFixed(3) ?? '—'}</strong></span>
				<span class="text-slate-600">CBW: <strong>{bulkVolQcSummary.meanCbw?.toFixed(3) ?? '—'}</strong></span>
				<span class="text-sky-700">Eff W: <strong>{bulkVolQcSummary.meanBvwe?.toFixed(3) ?? '—'}</strong></span>
				{#if bulkVolQcSummary.isPureObm}
					<span class="text-emerald-700">
						Tot HC (OBM): <strong>{bulkVolQcSummary.meanBvhc?.toFixed(3) ?? '—'}</strong>
					</span>
				{:else}
					<span class="text-emerald-900">
						Res HC: <strong>{bulkVolQcSummary.meanBvhRes?.toFixed(3) ?? '—'}</strong>
					</span>
					<span class="text-emerald-700">
						Mov HC: <strong>{bulkVolQcSummary.meanBvhMov?.toFixed(3) ?? '—'}</strong>
					</span>
					{#if bulkVolQcSummary.movablePct !== null}
						<span class="rounded-xs bg-emerald-100 px-1 py-0 font-bold text-emerald-800">
							{bulkVolQcSummary.movablePct.toFixed(0)}% movable
						</span>
					{/if}
					{#if bulkVolQcSummary.medianPayBvw !== null}
						<span
							class="text-sky-800"
							title="Median Buckles BVW (Φ × Sw) across pay samples"
						>
							Pay BVW: <strong>{bulkVolQcSummary.medianPayBvw.toFixed(3)}</strong>{#if bulkVolQcSummary.medianPayBvwIrr !== null}
								<span class="text-amber-700"> / Irr {bulkVolQcSummary.medianPayBvwIrr.toFixed(3)}</span>{/if}
						</span>
					{/if}
				{/if}
			</div>

			<!-- Row 3: Automated QC Diagnostic Alerts (clickable to lasso flagged depths) -->
			{#if bulkVolQcSummary.alerts.length > 0}
				<div class="flex flex-wrap items-center gap-1 pt-0.5">
					{#each bulkVolQcSummary.alerts as alert}
						{#if alert.sampleIndices && alert.sampleIndices.length > 0}
							<button
								type="button"
								onclick={() => workbench.setBrushedIndices(alert.sampleIndices!)}
								title={alert.detail}
								class="inline-flex cursor-pointer items-center gap-1 rounded-xs border px-1.5 py-0 text-[9px] font-semibold transition-colors {alert.severity === 'warn'
									? 'border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100'
									: 'border-sky-200 bg-sky-50 text-sky-900 hover:bg-sky-100'}"
							>
								<span>{alert.severity === 'warn' ? '⚠' : 'ℹ'} {alert.title}</span>
								<span class="opacity-70" aria-hidden="true">⌖</span>
							</button>
						{:else}
							<span
								title={alert.detail}
								class="rounded-xs border px-1.5 py-0 text-[9px] font-semibold {alert.severity === 'warn'
									? 'border-amber-300 bg-amber-50 text-amber-900'
									: 'border-sky-200 bg-sky-50 text-sky-900'}"
							>
								{alert.severity === 'warn' ? '⚠' : 'ℹ'} {alert.title}
							</span>
						{/if}
					{/each}
				</div>
			{/if}
		</div>
	{/if}

	{#if effectiveMode === 'hc-corr-qc' && hcQcSummary && hcQcSummary.totalSamples > 0}
		<div
			class="mono-num flex shrink-0 flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			<div class="flex flex-wrap items-center gap-x-2.5 text-slate-700">
				<span
					class="rounded-xs border px-1.5 py-0 font-sans text-[9.5px] font-semibold {hcQcSummary.activeMode ===
					'den'
						? 'border-amber-200 bg-amber-50 text-amber-900'
						: 'border-emerald-200 bg-emerald-50 text-emerald-900'}"
				>
					{hcQcSummary.methodLabel}
				</span>
				<span>
					Flagged: <strong>{hcQcSummary.flaggedPct}%</strong> ({hcQcSummary.flaggedCount})
					{#if hcQcSummary.hasCorrected && hcQcSummary.flaggedCount > 0 && hcQcSummary.shiftedCount < hcQcSummary.flaggedCount}
						<span class="font-semibold text-amber-700">· {hcQcSummary.shiftedCount} shifted</span>
					{/if}
				</span>
				{#if hcQcSummary.hasCorrected && hcQcSummary.flaggedCount > 0}
					<span class="text-blue-800">
						ΔNPHI: <strong>{hcQcSummary.meanDnphiHc !== null ? `${hcQcSummary.meanDnphiHc >= 0 ? '+' : ''}${hcQcSummary.meanDnphiHc.toFixed(3)}` : '—'}</strong>
					</span>
					<span class="text-red-800">
						ΔRHOB: <strong>{hcQcSummary.meanDrhobHc !== null ? `${hcQcSummary.meanDrhobHc >= 0 ? '+' : ''}${hcQcSummary.meanDrhobHc.toFixed(3)}` : '—'}</strong>
					</span>
					<span class="text-teal-800">
						ΔPHIT: <strong>{hcQcSummary.meanDphitHc !== null ? `${hcQcSummary.meanDphitHc >= 0 ? '+' : ''}${(hcQcSummary.meanDphitHc * 100).toFixed(1)} p.u.` : '—'}</strong>
					</span>
					{#if hcQcSummary.meanEffAngleDeg !== null}
						<span>
							θ: <strong>{hcQcSummary.meanEffAngleDeg.toFixed(1)}°</strong>
						</span>
					{/if}
					{#if hcQcSummary.activeMode === 'hc' && hcQcSummary.effHiMf !== null && hcQcSummary.effHiHc !== null}
						<span
							title={hcQcSummary.effHiHc > hcQcSummary.effHiMf
								? `HI_hc (${hcQcSummary.effHiHc.toFixed(2)}) > HI_mf (${hcQcSummary.effHiMf.toFixed(2)}): replacing HC with saline filtrate lowers NPHI (θ > 90°, SW)`
								: `HI_mf (${hcQcSummary.effHiMf.toFixed(2)}) ≥ HI_hc (${hcQcSummary.effHiHc.toFixed(2)}): restoring filtrate raises NPHI (θ ≤ 90°, SE)`}
							class={hcQcSummary.effHiHc > hcQcSummary.effHiMf
								? 'text-amber-800'
								: 'text-slate-600'}
						>
							HI<sub>mf</sub>/HI<sub>hc</sub>: <strong>{hcQcSummary.effHiMf.toFixed(2)}/{hcQcSummary.effHiHc.toFixed(2)}</strong>
						</span>
					{/if}
					{#if hcQcSummary.meanShcInv !== null}
						<span class="text-emerald-800">
							S<sub>hi</sub>: <strong>{hcQcSummary.meanShcInv.toFixed(2)}</strong>
						</span>
					{/if}
					{#if hcQcSummary.activeMode === 'hc' && hcQcSummary.shcCappedCount > 0}
						<span
							title={`${hcQcSummary.shcCappedCount} of ${hcQcSummary.flaggedCount} HC-flagged samples hit the physical flushed-zone saturation cap (S_hi ≤ ${hcQcSummary.maxShc.toFixed(2)}) and stopped before reaching the target line. Check HC phase (oil vs. gas), matrix endpoints, or switch to Flushed (Sxo).`}
							class="rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-0 font-sans text-[9.5px] font-semibold text-amber-900"
						>
							Capped (S<sub>hi</sub> ≤ {hcQcSummary.maxShc.toFixed(2)}): <strong>{hcQcSummary.shcCappedCount}</strong>
						</span>
					{/if}
				{/if}
				{#if hcQcSummary.coalSkippedCount > 0 || hcQcSummary.badholeSkippedCount > 0}
					<span class="text-[9.5px] text-slate-600">
						Skipped: {#if hcQcSummary.coalSkippedCount > 0}Coal <strong>{hcQcSummary.coalSkippedCount}</strong>{/if}{#if hcQcSummary.coalSkippedCount > 0 && hcQcSummary.badholeSkippedCount > 0} · {/if}{#if hcQcSummary.badholeSkippedCount > 0}BH <strong>{hcQcSummary.badholeSkippedCount}</strong>{/if}
					</span>
				{/if}
			</div>
			{#if !hcQcSummary.hasCorrected}
				<span
					class="rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 font-sans text-[9.5px] font-medium text-amber-900"
				>
					Raw preview — enable HC or Density Correction in Lithology &amp; Porosity for NPHI_HC / RHOB_HC
				</span>
			{:else}
				<div class="flex flex-wrap items-center gap-x-2 text-[9.5px]">
					{#if hcQcSummary.coreCount > 0 && hcQcSummary.coreRmseRaw !== null && hcQcSummary.coreRmseHc !== null}
						<span
							title={`N-D Crossplot Core CPORE RMSE (n=${hcQcSummary.coreCount}${hcQcSummary.coreHcCount > 0 ? `, HC n=${hcQcSummary.coreHcCount}: ${hcQcSummary.coreHcRmseRaw?.toFixed(3)} → ${hcQcSummary.coreHcRmseHc?.toFixed(3)}` : ''})`}
							class="text-slate-700"
						>
							{hcQcSummary.porosityReroutedToPreHc ? 'Xplot' : 'Core'} RMSE: <strong>{hcQcSummary.coreRmseRaw.toFixed(3)}</strong> →
							<strong
								class={hcQcSummary.coreRmseHc <= hcQcSummary.coreRmseRaw
									? 'text-emerald-700'
									: 'text-amber-700'}
							>
								{hcQcSummary.coreRmseHc.toFixed(3)}
							</strong>
						</span>
						{#if hcQcSummary.porosityReroutedToPreHc && hcQcSummary.coreRmseActivePhit !== null}
							<span
								title="Active Density + Fluid (RHO_FL) PHIT vs. Core CPORE RMSE (uses pre-HC RHOB so HC is not double-stripped; HC Corr drives VCLAY → PHIE)"
								class="text-sky-800"
							>
								Active PHIT RMSE: <strong>{hcQcSummary.coreRmseActivePhit.toFixed(3)}</strong>{#if hcQcSummary.coreRmseActivePhie !== null} (PHIE {hcQcSummary.coreRmseActivePhie.toFixed(3)}){/if}
							</span>
						{/if}
					{/if}
					<button
						type="button"
						onclick={() => (showHcQcChecks = !showHcQcChecks)}
						title="Click to expand/collapse the individual physical QC checks"
						class="cursor-pointer rounded-xs border px-1.5 py-0 font-sans font-semibold transition-colors {hcQcSummary.failCount > 0
							? 'border-red-200 bg-red-50 text-red-800 hover:bg-red-100'
							: hcQcSummary.warnCount > 0
								? 'border-amber-200 bg-amber-50 text-amber-900 hover:bg-amber-100'
								: 'border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'}"
					>
						QC: {hcQcSummary.passCount}/{hcQcSummary.assertions.length} Pass{#if hcQcSummary.warnCount > 0} · {hcQcSummary.warnCount} Warn{/if}{#if hcQcSummary.failCount > 0} · {hcQcSummary.failCount} Fail{/if} {showHcQcChecks ? '▴' : '▾'}
					</button>
				</div>
			{/if}
		</div>
		{#if showHcQcChecks && hcQcSummary.hasCorrected && hcQcSummary.assertions.length > 0}
			<div
				class="flex shrink-0 flex-wrap items-start gap-x-3 gap-y-1 border-b border-[var(--border-hairline)] bg-white px-2.5 py-1.5 text-[9.5px]"
			>
				{#each hcQcSummary.assertions as chk (chk.id)}
					<div class="flex items-start gap-1 leading-snug">
						<span
							class="mt-0.5 shrink-0 rounded-xs px-1 py-0 text-[8.5px] font-bold uppercase {chk.status === 'pass'
								? 'bg-emerald-100 text-emerald-800'
								: chk.status === 'warn'
									? 'bg-amber-100 text-amber-900'
									: 'bg-red-100 text-red-800'}"
						>
							{chk.status}
						</span>
						<span class="text-slate-700">
							<strong class="text-slate-900">{chk.label}:</strong> {chk.detail}
						</span>
					</div>
				{/each}
			</div>
		{/if}
	{/if}

	{#if effectiveMode === 'temp-pressure' && tempPresSummary}
		<div
			class="mono-num flex shrink-0 flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			<div class="flex flex-wrap items-center gap-x-2 text-slate-700">
				<span
					title={tempPresSummary.depthBasisLabel}
					class="rounded-xs border px-1.5 py-0.5 font-sans text-[9.5px] font-semibold {tempPresSummary.hasTrueTvdss
						? 'border-emerald-200 bg-emerald-50 text-emerald-800'
						: 'border-amber-200 bg-amber-50 text-amber-900'}"
				>
					Y-Axis: {tempPresSummary.depthBasisLabel}
				</span>
				<span class="font-semibold text-slate-800">
					{tempPresSummary.offshore ? 'Offshore' : 'Onshore'}
				</span>
				<span>
					T₀: <strong>{tempPresSummary.topTempDisplay}{tempPresSummary.tempUnitLabel}</strong>
				</span>
				<span>
					Grad: <strong>{tempPresSummary.gradientCPerKm} °C/km</strong>
					<span class="text-[var(--text-muted)]">({tempPresSummary.gradientFPer100Ft} °F/100ft)</span>
				</span>
				{#if tempPresSummary.bhtDisplay !== null}
					<span class="text-red-800">
						BHT: <strong>{tempPresSummary.bhtDisplay}{tempPresSummary.tempUnitLabel}</strong>
					</span>
				{/if}
			</div>
			<div class="flex flex-wrap items-center gap-x-2.5 text-slate-700">
				<span>
					MW: <strong>{tempPresSummary.mudWeightPpg} ppg</strong>
				</span>
				{#if tempPresSummary.meanOverbalanceDisplay !== null}
					<span class={tempPresSummary.underbalancedCount > 0 ? 'font-bold text-red-700' : 'text-teal-800'}>
						ΔP_mud: <strong>{tempPresSummary.meanOverbalanceDisplay >= 0 ? '+' : ''}{tempPresSummary.meanOverbalanceDisplay} {tempPresSummary.presUnitLabel}</strong>
					</span>
				{/if}
				{#if tempPresSummary.mdtCount > 0}
					<span class="text-blue-800">
						MDT/RFT: <strong>{tempPresSummary.mdtCount} pts</strong>
					</span>
				{/if}
			</div>
		</div>
	{/if}

	{#if effectiveMode === 'bqv'}
		<div
			class="mono-num flex shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			<div class="flex flex-wrap items-center gap-x-1.5">
				<strong class="text-slate-800">Fit interval:</strong>
				<span>
					{bqvPlotSummary.selectionLabel} —
					<strong>{bqvPlotSummary.fitCount}</strong> valid of {bqvPlotSummary.visibleCount}
				</span>
				{#if bqvPlotSummary.coalCount > 0 || bqvPlotSummary.badholeCount > 0}
					<span class="text-slate-600">
						(Excl: {#if bqvPlotSummary.coalCount > 0}Coal <strong>{bqvPlotSummary.coalCount}</strong>{/if}{#if bqvPlotSummary.coalCount > 0 && bqvPlotSummary.badholeCount > 0} · {/if}{#if bqvPlotSummary.badholeCount > 0}BH <strong>{bqvPlotSummary.badholeCount}</strong>{/if})
					</span>
				{/if}
				{#if bqvPlotSummary.minDepth !== null && bqvPlotSummary.maxDepth !== null}
					<span class="text-[var(--text-muted)]">
						({fmtDepth(
							depthFromMeters(bqvPlotSummary.minDepth, depthDisplay.unit),
							depthDisplay.unit
						)}–{fmtDepth(
							depthFromMeters(bqvPlotSummary.maxDepth, depthDisplay.unit),
							depthDisplay.unit
						)})
					</span>
				{:else if bqvPlotSummary.selectionSource !== 'all'}
					<span class="text-amber-800">No valid BQv points in this interval</span>
				{/if}
				{#if bqvPlotSummary.hasSelection && (workbench.saturationParams.bqvIntervalMode ?? 'selection') === 'selection'}
					<button
						type="button"
						disabled={bqvPlotSummary.fitCount < 2}
						onclick={pinBqvSelectionFromPlot}
						class="rounded-xs border border-blue-600 bg-blue-600 px-1.5 py-0 font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-45"
						title="Lock BQv fit to these points and clear global selection"
					>
						Pin &amp; Clear Selection
					</button>
					<button
						type="button"
						onclick={() => workbench.setBrushedIndices([])}
						class="font-semibold text-blue-700 hover:underline"
					>
						Clear selection
					</button>
				{:else if bqvPlotSummary.selectionSource === 'pinned'}
					<button
						type="button"
						onclick={() => (workbench.saturationParams.bqvPinnedIndices = null)}
						class="font-semibold text-emerald-700 hover:underline"
					>
						Unpin
					</button>
				{/if}
			</div>
			<div class="flex flex-wrap items-center gap-x-2 text-slate-700">
				<span>{bqvPlotSummary.mode === 'manual' ? 'Manual' : 'Autofit'}</span>
				<span>Slope: <strong>{fmtNum(bqvPlotSummary.fit.slope, 4)}</strong></span>
				{#if bqvPlotSummary.mode === 'manual'}
					<span
						>Intercept: <strong>{fmtNum(bqvPlotSummary.fit.intercept, 4)}</strong></span
					>
				{:else}
					<span
						>Fixed 1/(a·Rw): <strong>{fmtNum(bqvPlotSummary.fit.intercept, 4)}</strong
						></span
					>
				{/if}
				<span>R²: <strong>{fmtNum(bqvPlotSummary.fit.r2, 3)}</strong></span>
				{#if bqvPlotSummary.mode === 'auto'}
					<span>Rw: <strong>{fmtNum(bqvPlotSummary.rw, 4)} Ω·m</strong></span>
				{/if}
				<span>a×slope: <strong>{fmtNum(bqvPlotSummary.effectiveBqv, 4)}</strong></span>
			</div>
		</div>
	{/if}

	{#if isScalCrossplotActive && scalQcSummary.samples.length > 0}
		<div
			class="flex shrink-0 flex-wrap items-center justify-between gap-x-2 gap-y-1 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2 py-1 text-[10px]"
		>
			<div class="flex flex-wrap items-center gap-1.5">
				<span class="font-semibold text-[var(--text-secondary)]">Sample QC:</span>
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					title="Group and color SCAL data points by Individual Sample (Plug) or by Rock Type (RT)"
				>
					{#each [['sample', 'By Sample'], ['rt', 'By RT']] as [gKey, gLbl]}
						<button
							type="button"
							onclick={() => (projectData.scalGroupMode = gKey as 'rt' | 'sample')}
							class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {projectData.scalGroupMode ===
							gKey
								? 'bg-blue-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{gLbl}
						</button>
					{/each}
				</div>

				{#if workbench.swirrCrossplotTab !== 'pore-throat' || effectiveMode !== 'swirr-fit'}
					<button
						type="button"
						onclick={() =>
							(projectData.scalConnectPlugs = !projectData.scalConnectPlugs)}
						title="Connect points belonging to the same core sample plug in ascending capillary pressure order"
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {projectData.scalConnectPlugs
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						Plug Lines
					</button>

					<button
						type="button"
						onclick={() =>
							(projectData.scalShowSampleLabels = !projectData.scalShowSampleLabels)}
						title="Show sample name labels next to points on the crossplot"
						class="h-5 rounded-xs border px-1.5 text-[10px] font-medium transition-colors {projectData.scalShowSampleLabels
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						Labels
					</button>
				{/if}

				{#if (effectiveMode === 'swirr-fit' && workbench.swirrCrossplotTab === 'pore-throat') || (((effectiveMode === 'swirr-fit' && workbench.swirrCrossplotTab === 'scal-fit') || (effectiveMode === 'shf' && shfView === 'scal_fit')) && (projectData.shfParams.jSatMode ?? 'swn') === 'swn')}
					<div
						class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
						title="Choose how Swn is normalized: per-plug Lab Terminal Sw (each sample uses its own lab min Sw) or Poro-Perm Correlation Swirr(φ,k)"
					>
						{#each [['lab_min', 'Norm: Plug Swirr'], ['poro_perm', 'Norm: Poro-Perm']] as [nKey, nLbl]}
							<button
								type="button"
								onclick={() => {
									projectData.shfManualFitOverride = false;
									projectData.setShfSwirrSource(nKey as 'lab_min' | 'poro_perm');
								}}
								class="h-5 px-1.5 text-[10px] font-medium transition-colors first:border-r first:border-[var(--border-hairline)] {(projectData
									.shfParams.swirrSource ?? 'lab_min') === nKey
									? 'bg-indigo-600 font-semibold text-white'
									: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
							>
								{nLbl}
							</button>
						{/each}
					</div>
				{/if}

				<select
					value={String(projectData.scalFilterRockType)}
					onchange={(e) => {
						const v = (e.currentTarget as HTMLSelectElement).value;
						projectData.scalFilterRockType = v === 'all' ? 'all' : Number(v);
					}}
					class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] font-medium text-[var(--text-primary)]"
					title="Filter SCAL points and samples by Rock Type"
				>
					<option value="all">All RTs ({scalQcSummary.rts.length})</option>
					{#each scalQcSummary.rts as rtVal}
						<option value={String(rtVal)}>RT {rtVal}</option>
					{/each}
				</select>

				<select
					value={projectData.focusedScalPlugId ?? ''}
					onchange={(e) => {
						const v = (e.currentTarget as HTMLSelectElement).value;
						projectData.focusedScalPlugId = v ? v : null;
					}}
					class="h-5 max-w-[205px] truncate rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] font-medium text-[var(--text-primary)]"
					title="Spotlight a specific SCAL core sample on the crossplot and table"
				>
					<option value="">All Samples ({scalQcSummary.samples.length})</option>
					{#each scalQcSummary.samples as s (s.plugId)}
						<option value={s.plugId}>
							{s.sample} · {s.well} [RT {s.rt}] ({s.pts} pts{s.zone &&
							s.zone !== 'Unknown'
								? `, ${s.zone}`
								: ''})
						</option>
					{/each}
				</select>

				{#if projectData.focusedScalPlugId}
					<button
						type="button"
						onclick={() => (projectData.focusedScalPlugId = null)}
						class="h-5 rounded-xs border border-blue-300 bg-blue-100 px-1.5 text-[9.5px] font-semibold text-blue-800 hover:bg-blue-200"
						title="Clear sample spotlight"
					>
						Clear Focus ×
					</button>
				{/if}
			</div>

			<div class="mono-num flex items-center gap-1.5 text-[9.5px] text-[var(--text-muted)]">
				<span>
					<strong>{scalQcSummary.samples.length}</strong> samples ·
					<strong>{scalQcSummary.totalPts}</strong> pts
				</span>
				{#if workbench.selectedZones.length > 0}
					<span
						class="py-0.2 rounded-xs border border-emerald-200 bg-emerald-50 px-1 font-semibold text-emerald-800"
					>
						Zones: {workbench.selectedZones.length}
					</span>
				{/if}
			</div>
		</div>
	{/if}

	{#if effectiveMode === 'swirr-fit' && workbench.swirrCrossplotTab === 'pore-throat'}
		<div
			class="shrink-0 border-b border-[var(--border-hairline)] bg-slate-50 px-2 py-1 text-[10px] text-slate-700"
		>
			Washburn: IFT {fmtNum(projectData.shfParams.ift, 1)} dyn/cm, θ {fmtNum(
				projectData.shfParams.theta,
				1
			)}° (set in J / Pc Curve Fit). Shared axes. Dotted = excluded from Swirr fit · ■ measured
			range ends · ★ R50 (Swn 0.5) · black = mean.
			<div class="mt-1 flex flex-wrap items-center gap-3 text-[10px] text-slate-700">
				<label class="inline-flex items-center gap-1">
					<input type="checkbox" bind:checked={workbench.poreThroatClipY} />
					Clip y at P98
				</label>
				<label class="inline-flex items-center gap-1">
					<input type="checkbox" bind:checked={workbench.poreThroatShowClasses} />
					Pore classes
				</label>
				{#if workbench.poreThroatShowClasses}
					<label class="inline-flex items-center gap-1">
						Micro | Meso (µm)
						<input
							type="number"
							min="0.001"
							step="0.1"
							bind:value={workbench.poreThroatMicroMesoUm}
							class="h-4 w-14 rounded-xs border border-[var(--border-hairline)] px-1 text-[10px]"
						/>
					</label>
					<label class="inline-flex items-center gap-1">
						Meso | Macro (µm)
						<input
							type="number"
							min="0.001"
							step="0.5"
							bind:value={workbench.poreThroatMesoMacroUm}
							class="h-4 w-14 rounded-xs border border-[var(--border-hairline)] px-1 text-[10px]"
						/>
					</label>
				{/if}
			</div>
		</div>
	{/if}

	{#if effectiveMode === 'swirr-fit' && (projectData.swirrResult?.plugs?.length ?? 0) > 0}
		{@const ms = projectData.swirrConfig.methods ?? []}
		{@const cs = projectData.swirrConfig.cycles ?? []}
		<div
			class="flex shrink-0 flex-wrap items-center gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[9.5px] text-[var(--text-secondary)]"
			title="Marker shape = test method (in By RT grouping and the Swirr extraction plot); colour = rock type"
		>
			<span class="font-semibold">Test:</span>
			<span>◆ MICP</span><span>● Porous plate</span><span>▲ Centrifuge</span><span>■ Other</span>
			<span class="ml-auto">
				Filter: <strong class="text-[var(--text-primary)]"
					>{ms.length ? ms.map((m) => SCAL_METHOD_LABEL[m]).join(' + ') : 'All methods'}</strong
				>
				·
				<strong class="text-[var(--text-primary)]">{cs.length ? cs.join(' + ') : 'All cycles'}</strong>
			</span>
		</div>
	{/if}

	{#if effectiveMode === 'swirr-fit' && workbench.swirrCrossplotTab === 'scal-drt'}
		<div
			class="shrink-0 border-b border-[var(--border-hairline)] bg-slate-50 px-2 py-1 text-[10px] text-slate-700"
		>
			<span class="font-semibold text-slate-900">DRT Method:</span>
			{projectData.drtMethod.toUpperCase()} |
			<span class="font-semibold text-slate-900">Cutoffs:</span> [{[
				...projectData.activeDrtCutoffs
			]
				.sort((a, b) => a - b)
				.join(', ')}] — Iso-lines partition poro-perm space into Rock Types (RT 1 to RT {projectData
				.activeDrtCutoffs.length + 1}). SCAL plugs are plotted as prominent points colored
			by RT; points below cutoff line C1 are grouped into RT {projectData.activeDrtCutoffs
				.length + 1} (Non-Reservoir).
		</div>
	{/if}

	{#if effectiveMode === 'core-qc'}
		{@const cc = wellData.coreComparison}
		{@const poroTip = buildPoroStatsTooltip(cc.poro)}
		{@const permTip = buildPermStatsTooltip(cc.perm)}
		{@const permExclTotal = cc.perm.excludedCount + cc.perm.belowFloorCount}
		<div
			class="grid shrink-0 grid-cols-2 gap-2 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			<div
				title={poroTip}
				class="flex flex-wrap items-center justify-between gap-x-2 rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-0.5"
			>
				<span class="font-semibold text-slate-800">
					{cc.activePoroCurve} × CPORE
					<span class="mono-num text-[var(--text-muted)]"
						>(n={cc.poro.count}{#if cc.poro.excludedCount > 0}·{cc.poro.excludedCount} excl{/if})</span
					>
					{#if cc.poroFallbackUsed}
						<span class="ml-1 text-[9px] font-normal text-amber-700">(fallback)</span>
					{/if}
					{#if cc.poro.narrow_range}
						<span
							class="ml-1 rounded-xs bg-amber-50 px-1 text-[9px] font-medium text-amber-800"
							title={`Core porosity spread is narrow (σ=${fmtNum(cc.poro.std_core, 4)} v/v); prioritize RMSE, Bias, ±2 p.u., and CCC over 1:1 R².`}
							>narrow σ</span
						>
					{/if}
				</span>
				<div class="mono-num flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px]">
					<span
						>RMSE: <strong class={metricToneClass(gradePoroRmse(cc.poro.rmse))}
							>{fmtNum(cc.poro.rmse, 4)}</strong
						></span
					>
					<span>MAE: <strong>{fmtNum(cc.poro.mae, 4)}</strong></span>
					<span>
						Bias: <strong class={metricToneClass(gradePoroBias(cc.poro.bias))}>
							{cc.poro.bias !== null && cc.poro.bias >= 0 ? '+' : ''}{fmtNum(
								cc.poro.bias,
								4
							)}
						</strong>
					</span>
					<span
						>±2 p.u.: <strong class={metricToneClass(gradeWithin2Pu(cc.poro.within_2pu_pct))}
							>{fmtNum(cc.poro.within_2pu_pct, 0)}%</strong
						></span
					>
					<span
						title={`Lin's Concordance Correlation Coefficient (CCC) combines correlation and bias/scale agreement in [-1, 1]. 1:1 R²=${fmtNum(cc.poro.r2, 3)}.`}
						>CCC: <strong class={metricToneClass(gradeCcc(cc.poro.ccc))}
							>{fmtNum(cc.poro.ccc, 3)}</strong
						></span
					>
					<span
						title={`Pearson linear correlation r (r²=${fmtNum(cc.poro.pearson_r2, 3)}).`}
						>r: <strong class={metricToneClass(gradePearsonR(cc.poro.pearson_r))}
							>{fmtNum(cc.poro.pearson_r, 3)}</strong
						></span
					>
				</div>
			</div>
			<div
				title={permTip}
				class="flex flex-wrap items-center justify-between gap-x-2 rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-0.5"
			>
				<span class="font-semibold text-slate-800">
					PERM × CPERM
					<span class="mono-num text-[var(--text-muted)]"
						>(n={cc.perm.count}{#if permExclTotal > 0}·{permExclTotal} excl{/if})</span
					>
					{#if cc.perm.narrow_range}
						<span
							class="ml-1 rounded-xs bg-amber-50 px-1 text-[9px] font-medium text-amber-800"
							title={`Core perm spread is narrow (σ=${fmtNum(cc.perm.std_log10_core, 3)} dec); prioritize log₁₀ RMSE, Bias, ±0.5/±1 dec, and CCC.`}
							>narrow σ</span
						>
					{/if}
				</span>
				<div class="mono-num flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px]">
					<span
						>log₁₀ RMSE: <strong class={metricToneClass(gradePermLogRmse(cc.perm.log10_rmse))}
							>{fmtNum(cc.perm.log10_rmse, 3)}</strong
						></span
					>
					<span
						title={`Mean log₁₀(PERM/CPERM) bias in decades (geometric ratio ${fmtNum(cc.perm.bias_factor, 2)}×).`}
					>
						Bias: <strong class={metricToneClass(gradePermLogBias(cc.perm.log10_bias))}>
							{cc.perm.log10_bias !== null && cc.perm.log10_bias >= 0 ? '+' : ''}{fmtNum(
								cc.perm.log10_bias,
								2
							)}
						</strong>
					</span>
					<span
						title={`Geometric mean error factor = 10^(log₁₀ MAE), where log₁₀ MAE=${fmtNum(cc.perm.log10_mae, 3)} dec.`}
						>Factor: <strong class={metricToneClass(gradePermFactor(cc.perm.factor_error))}
							>{fmtNum(cc.perm.factor_error, 2)}×</strong
						></span
					>
					<span
						title="Percent of samples within ±0.5 dec (×3.16) / ±1.0 dec (×10) of core permeability."
						>±0.5/1 dec: <strong
							class={metricToneClass(gradeWithinHalfDec(cc.perm.within_half_dec_pct))}
							>{fmtNum(cc.perm.within_half_dec_pct, 0)}%</strong
						>/<strong class={metricToneClass(gradeWithinOneDec(cc.perm.within_one_dec_pct))}
							>{fmtNum(cc.perm.within_one_dec_pct, 0)}%</strong
						></span
					>
					<span
						title={`Lin's Concordance Correlation Coefficient (CCC) in log₁₀(mD). 1:1 R²=${fmtNum(cc.perm.r2, 3)}.`}
						>CCC: <strong class={metricToneClass(gradeCcc(cc.perm.ccc))}
							>{fmtNum(cc.perm.ccc, 3)}</strong
						></span
					>
					<span
						title={`Pearson linear correlation r in log₁₀(mD) (r²=${fmtNum(cc.perm.pearson_r2, 3)}).`}
						>r: <strong class={metricToneClass(gradePearsonR(cc.perm.pearson_r))}
							>{fmtNum(cc.perm.pearson_r, 3)}</strong
						></span
					>
				</div>
			</div>
		</div>
	{/if}

	{#if effectiveMode === 'perm-parity'}
		{@const pp = permParitySummary}
		<div
			class="shrink-0 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			<div
				title={pp ? buildPermStatsTooltip(pp.stats) : ''}
				class="flex flex-wrap items-center justify-between gap-x-2 rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-0.5"
			>
				<span class="font-semibold text-slate-800">
					{pp?.permLbl ?? 'CPERM'} × {pp?.predLbl ?? 'PERM_TRANS'}
					<span class="mono-num text-[var(--text-muted)]"
						>(n={pp?.count ?? 0}{#if pp && pp.stats.belowFloorCount > 0}·{pp.stats.belowFloorCount} &lt;1e-3{/if})</span
					>
				</span>
				<div class="mono-num flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px]">
					<span
						>log₁₀ RMSE: <strong class={metricToneClass(gradePermLogRmse(pp?.rmse))}
							>{fmtNum(pp?.rmse ?? null, 3)}</strong
						></span
					>
					<span>
						Bias: <strong class={metricToneClass(gradePermLogBias(pp?.bias))}>
							{pp?.bias != null && pp.bias >= 0 ? '+' : ''}{fmtNum(pp?.bias ?? null, 2)}
						</strong>
					</span>
					<span
						>Factor: <strong class={metricToneClass(gradePermFactor(pp?.factorError))}
							>{fmtNum(pp?.factorError ?? null, 2)}×</strong
						></span
					>
					<span
						>±0.5/1 dec: <strong
							class={metricToneClass(gradeWithinHalfDec(pp?.withinHalfPct))}
							>{fmtNum(pp?.withinHalfPct ?? null, 0)}%</strong
						>/<strong class={metricToneClass(gradeWithinOneDec(pp?.withinOnePct))}
							>{fmtNum(pp?.withinOnePct ?? null, 0)}%</strong
						></span
					>
					<span
						title={`Lin's CCC in log₁₀(mD). 1:1 R²=${fmtNum(pp?.r2 ?? null, 3)}.`}
						>CCC: <strong class={metricToneClass(gradeCcc(pp?.ccc))}
							>{fmtNum(pp?.ccc ?? null, 3)}</strong
						></span
					>
					<span
						>r: <strong class={metricToneClass(gradePearsonR(pp?.pearsonR))}
							>{fmtNum(pp?.pearsonR ?? null, 3)}</strong
						></span
					>
				</div>
			</div>
		</div>
	{/if}

	{#if effectiveMode === 'core-qc' && showCoreShiftDrawer}
		<div class="shrink-0 border-b border-[var(--border-hairline)] bg-slate-50 px-2.5 py-1.5">
			<CoreDepthShiftPanel compact={true} />
		</div>
	{/if}

	{#if effectiveMode === 'vsh-qc'}
		{@const vc = wellData.vshComparison}
		<div
			class="grid shrink-0 grid-cols-2 gap-2 border-b border-[var(--border-hairline)] bg-slate-50/90 px-2.5 py-1 text-[10px]"
		>
			<div
				title={buildVshStatsTooltip(vc.active)}
				class="flex flex-wrap items-center justify-between gap-x-2 rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-0.5"
			>
				<span class="font-semibold text-slate-800">
					VSH_GR × VSH_DN <span class="mono-num text-[var(--text-muted)]"
						>(n={vc.active.count})</span
					>
					{#if vc.active.narrow_range}
						<span
							class="ml-1 rounded-xs bg-amber-50 px-1 text-[9px] font-medium text-amber-800"
							title={`VSH_DN spread is narrow (σ=${fmtNum(vc.active.std_ref, 3)} v/v); prioritize RMSE, Bias, ±0.10, and CCC over 1:1 R².`}
							>narrow σ</span
						>
					{/if}
				</span>
				<div class="mono-num flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px]">
					<span
						>RMSE: <strong class={metricToneClass(gradeVshRmse(vc.active.rmse))}
							>{fmtNum(vc.active.rmse, 3)}</strong
						></span
					>
					<span>MAE: <strong>{fmtNum(vc.active.mae, 3)}</strong></span>
					<span>
						Bias: <strong class={metricToneClass(gradeVshBias(vc.active.bias))}>
							{vc.active.bias !== null && vc.active.bias >= 0 ? '+' : ''}{fmtNum(
								vc.active.bias,
								3
							)}
						</strong>
					</span>
					<span
						>±0.10: <strong class={metricToneClass(gradeWithin10Pu(vc.active.within_10pu_pct))}
							>{fmtNum(vc.active.within_10pu_pct, 0)}%</strong
						></span
					>
					<span
						title={`Lin's CCC=${fmtNum(vc.active.ccc, 3)} | 1:1 R² (NSE)=${fmtNum(vc.active.r2, 3)}.`}
						>CCC: <strong class={metricToneClass(gradeCcc(vc.active.ccc))}
							>{fmtNum(vc.active.ccc, 3)}</strong
						></span
					>
					<span
						title={`Pearson linear correlation r (r²=${fmtNum(vc.active.pearson_r2, 3)}).`}
						>r: <strong class={metricToneClass(gradePearsonR(vc.active.pearson_r))}
							>{fmtNum(vc.active.pearson_r, 3)}</strong
						></span
					>
				</div>
			</div>
			<div
				class="flex flex-wrap items-center justify-between gap-x-2 rounded-xs border border-[var(--border-hairline)] bg-white px-2 py-0.5"
			>
				<span class="font-semibold text-slate-800"> Calibration Regimes </span>
				<div class="mono-num flex items-center gap-2.5 text-[10px]">
					<span class="text-amber-900">
						Water Sand (n={vc.sand.count}):
						<strong
							>{vc.sand.bias !== null
								? `${vc.sand.bias >= 0 ? '+' : ''}${fmtNum(vc.sand.bias, 3)}`
								: '—'}</strong
						>
					</span>
					<span class="text-emerald-900">
						Clean Shale (n={vc.shale.count}):
						<strong
							>{vc.shale.bias !== null
								? `${vc.shale.bias >= 0 ? '+' : ''}${fmtNum(vc.shale.bias, 3)}`
								: '—'}</strong
						>
					</span>
				</div>
			</div>
		</div>
	{/if}

	{#if effectiveMode === 'vsh-qc' && showVshCalibDrawer}
		<div class="shrink-0 border-b border-[var(--border-hairline)] bg-slate-50 px-2.5 py-1.5">
			<VshCalibrationPanel compact={true} />
		</div>
	{/if}

	{#if spectralNote}
		<p class="shrink-0 px-2 py-1 text-[10px] leading-snug text-[var(--text-secondary)]">
			{spectralNote}
		</p>
	{/if}
	{#if effectiveMode === 'sw-comparison' && swCompHeaderTracks.length > 0}
		<div
			class="flex shrink-0 items-center justify-between gap-2 border-b border-slate-200/80 bg-slate-50/70 px-2.5 py-0.5 text-[9.5px] text-slate-600 select-none"
		>
			<div class="flex items-center gap-1.5">
				<span class="font-semibold text-slate-700">Sw Track Basis:</span>
				<div
					class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					title="Compare saturation models on each model's native basis (SWT vs SWE) or aligned on a common Total (SWT) or Effective (SWE) basis"
				>
					{#each [['native', 'Native'], ['total', 'All SWT'], ['effective', 'All SWE']] as [bKey, bLbl]}
						<button
							type="button"
							onclick={() => (swCompBasisMode = bKey as 'native' | 'total' | 'effective')}
							class="h-4.5 cursor-pointer px-1.5 text-[9.5px] font-medium transition-colors not-last:border-r not-last:border-[var(--border-hairline)] {swCompBasisMode ===
							bKey
								? 'bg-blue-600 font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{bLbl}
						</button>
					{/each}
				</div>
			</div>
			<span class="truncate text-[9px] text-slate-500">
				{#if swCompBasisMode === 'native'}
					(t) = Total Swt · (e) = Effective Swe — switch to All SWT / All SWE for same-basis comparison
				{:else if swCompBasisMode === 'total'}
					All models aligned on Total porosity basis (PHIT · (1 − Swt))
				{:else}
					All models aligned on Effective basis (PHIE·(1−Swe)); SWT-derived models masked in non-reservoir shales (PHIE &lt; 1.5 p.u., Swb &gt; 0.75, or Vsh &gt; 0.75)
				{/if}
			</span>
		</div>
	{/if}
	{#if (effectiveMode === 'sw-comparison' || effectiveMode === 'hc-corr-qc' || effectiveMode === 'rhob-recon-qc' || effectiveMode === 'imputation-qc') && swCompHeaderTracks.length > 0}
		<div
			class="flex shrink-0 items-stretch border-b border-slate-200 bg-slate-50/90 select-none"
		>
			<div
				style="width: {SW_COMP_MARGIN_L}px;"
				class="flex shrink-0 flex-col items-center justify-center border-r border-slate-200/80 px-1 py-1 text-center"
			>
				<span class="text-[8.5px] font-bold tracking-wide text-slate-700">DEPTH</span>
				<span class="mono-num text-[8px] font-medium text-slate-500"
					>({depthDisplay.unit})</span
				>
			</div>
			<div
				class="relative min-h-[64px] flex-1"
				style="margin-right: {SW_COMP_MARGIN_R}px;"
			>
				{#each swCompHeaderTracks as track (track.key)}
					<div
						style="left: {(track.domain[0] * 100).toFixed(3)}%; width: {(
							(track.domain[1] - track.domain[0]) *
							100
						).toFixed(3)}%;"
						class="absolute inset-y-0 flex flex-col justify-between overflow-hidden border-x border-slate-200/80 bg-white/95 px-1 py-0.5"
					>
						<div
							class="truncate text-center text-[8.5px] leading-tight font-bold text-slate-800"
							title={track.title}
						>
							{track.title}
						</div>
						<div class="my-0.5 flex flex-wrap items-center justify-center gap-x-1.5 gap-y-0.5">
							{#each track.items as item (item.traceName)}
								{@const isHidden = Boolean(swCompHiddenTraces[item.traceName])}
								<button
									type="button"
									onclick={() => toggleSwCompTrace(item.traceName)}
									title="{item.title ?? item.label} (click to {isHidden ? 'show' : 'hide'})"
									class="inline-flex cursor-pointer items-center gap-0.5 rounded-2xs px-0.5 text-[8px] leading-none transition-opacity hover:bg-slate-100 {isHidden
										? 'line-through opacity-35'
										: ''} {item.emphasized
										? 'bg-slate-100/90 font-bold text-slate-900 ring-1 ring-slate-300/80'
										: 'font-medium text-slate-700'}"
								>
									{#if item.kind === 'marker'}
										<span
											class="inline-block h-1.5 w-1.5 shrink-0 rounded-full"
											style="background: {item.color};"
										></span>
									{:else if item.kind === 'diamond'}
										<span
											class="inline-block h-1.5 w-1.5 shrink-0 rotate-45"
											style="background: {item.color};"
										></span>
									{:else if item.kind === 'fill'}
										<span
											class="inline-block h-1.5 w-2 shrink-0 rounded-[1px] border"
											style="border-color: {item.color}; background: rgba(22, 163, 74, 0.22);"
										></span>
									{:else if item.kind === 'dashed'}
										<span
											class="inline-block w-2.5 shrink-0 border-t-[1.5px] border-dashed"
											style="border-color: {item.color};"
										></span>
									{:else if item.kind === 'dotted'}
										<span
											class="inline-block w-2.5 shrink-0 border-t-[1.5px] border-dotted"
											style="border-color: {item.color};"
										></span>
									{:else}
										<span
											class="inline-block w-2.5 shrink-0 {item.emphasized
												? 'h-[2px]'
												: 'h-[1.5px]'}"
											style="background: {item.color};"
										></span>
									{/if}
									<span class="whitespace-nowrap">{item.label}</span>
								</button>
							{/each}
						</div>
						<div
							class="mono-num flex items-center justify-between border-t border-slate-100 pt-0.5 text-[7.5px] leading-none font-medium text-slate-500"
						>
							<span>{track.leftLabel}</span>
							<span class="text-[6.5px] text-slate-400">{track.reversed ? '◄' : '►'}</span>
							<span>{track.rightLabel}</span>
						</div>
						{#if track.secondaryLeftLabel && track.secondaryRightLabel}
							<div
								class="mono-num flex items-center justify-between pt-0.5 text-[7.5px] leading-none font-medium"
								style="color: {track.secondaryColor ?? '#64748B'};"
							>
								<span>{track.secondaryLeftLabel}</span>
								<span class="text-[6.5px] opacity-75">{track.secondaryReversed ? '◄' : '►'}</span>
								<span>{track.secondaryRightLabel}</span>
							</div>
						{/if}
					</div>
				{/each}
			</div>
		</div>
	{/if}
	<div
		class="relative min-h-0 flex-1 overflow-hidden"
		style:display={effectiveMode === 'porosity-comparison' ||
		effectiveMode === 'permeability-comparison' ||
		effectiveMode === 'perm-buckles' ||
		effectiveMode === 'mw-core-parity' ||
		effectiveMode === 'mw-missing-matrix' ||
		effectiveMode === 'mw-conditioning-audit' ||
		(effectiveMode === 'imputation-qc' && workbench.imputationQcViewMode === 'matrix') ||
		isRtExplainView
			? 'none'
			: undefined}
	>
		<div bind:this={plotEl} class="absolute inset-0 h-full w-full"></div>
		{#if (effectiveMode === 'th-k' || effectiveMode === 'pef-k' || effectiveMode === 'pef-th-k') && spectralReferenceError}
			<div
				role="status"
				class="absolute bottom-1 left-2 rounded-xs bg-amber-50 px-2 py-1 text-[10px] text-amber-900"
			>
				Mineral references unavailable: {spectralReferenceError}
			</div>
		{/if}
		{#if effectiveMode !== null && emptyPlotMessage}
			<div
				role="status"
				class="pointer-events-none absolute inset-x-2 top-1 rounded-xs border border-amber-200 bg-amber-50/95 px-2 py-1 text-center text-[10px] text-amber-900"
			>
				{emptyPlotMessage}
			</div>
		{/if}
		{#if effectiveMode === null}
			<div
				class="absolute inset-0 flex items-center justify-center bg-[var(--bg-surface)] p-4 text-center text-xs text-[var(--text-secondary)]"
			>
				No crossplot is recommended for this step. Choose a plot from another workflow step
				or standalone module.
			</div>
		{/if}
	</div>
	{#if (effectiveMode === 'imputation-qc' && workbench.imputationQcViewMode === 'matrix') || effectiveMode === 'mw-missing-matrix'}
		<div class="min-h-0 flex-1 overflow-hidden">
			<MissingDataMatrix />
		</div>
	{/if}
	{#if effectiveMode === 'porosity-comparison'}
		<div class="min-h-0 flex-1"><PorosityComparisonCanvas /></div>
	{:else if effectiveMode === 'permeability-comparison'}
		<div class="min-h-0 flex-1"><PermeabilityComparisonCanvas /></div>
	{:else if effectiveMode === 'perm-buckles'}
		<div class="min-h-0 flex-1"><PermBucklesCanvas /></div>
	{:else if isRtExplainView}
		<div class="min-h-0 flex-1"><RtExplainabilityCanvas /></div>
	{:else if effectiveMode === 'mw-core-parity'}
		<div class="min-h-0 flex-1 overflow-hidden"><MultiWellCoreParityRightPanel /></div>
	{:else if effectiveMode === 'mw-conditioning-audit'}
		<div class="min-h-0 flex-1 overflow-hidden"><MultiWellConditioningAuditPanel /></div>
	{/if}

	{#if projectData.selectedScalPointIds.length > 0}
		<div
			class="mono-num flex min-h-6 shrink-0 flex-wrap items-center justify-between gap-1.5 border-t border-amber-300 bg-amber-50/90 px-2.5 py-0.5 text-[10px] text-amber-950"
		>
			<span>
				SCAL Selection: <strong>{projectData.selectedScalPointIds.length} pts</strong>
			</span>
			<div class="flex items-center gap-1">
				<button
					type="button"
					onclick={() => projectData.excludeSelectedScalPoints()}
					class="rounded-xs border border-rose-300 bg-rose-600 px-1.5 py-0.5 font-semibold text-white hover:bg-rose-700"
					title="Exclude selected SCAL points from J/Pc curve fitting"
				>
					Exclude Pts ({projectData.selectedScalPointIds.length})
				</button>
				<button
					type="button"
					onclick={() => projectData.includeSelectedScalPoints()}
					class="rounded-xs border border-emerald-300 bg-emerald-600 px-1.5 py-0.5 font-semibold text-white hover:bg-emerald-700"
					title="Restore selected SCAL points into J/Pc curve fitting"
				>
					Restore Pts
				</button>
				<button
					type="button"
					onclick={() => projectData.excludeSelectedScalPlugs()}
					class="rounded-xs border border-amber-400 bg-white px-1.5 py-0.5 font-semibold text-amber-900 hover:bg-amber-100"
					title="Exclude entire core plugs containing the selected points"
				>
					Exclude Plugs
				</button>
				<button
					type="button"
					onclick={() => projectData.includeSelectedScalPlugs()}
					class="rounded-xs border border-emerald-400 bg-white px-1.5 py-0.5 font-semibold text-emerald-800 hover:bg-emerald-50"
					title="Restore entire core plugs containing the selected points"
				>
					Restore Plugs
				</button>
				<button
					type="button"
					onclick={() => projectData.setSelectedScalPoints([])}
					class="px-1 font-semibold text-slate-600 hover:underline"
				>
					Clear ×
				</button>
			</div>
		</div>
	{/if}

	{#if brushedSummary && effectiveMode !== 'bqv'}
		<div
			class="mono-num flex min-h-6 shrink-0 flex-wrap items-center justify-between gap-1 border-t border-[var(--border-hairline)] bg-blue-50/70 px-2.5 py-0.5 text-[11px] text-blue-900"
		>
			<span>
				Lasso: <strong>{brushedSummary.count} pts</strong> ({fmtDepth(
					depthFromMeters(brushedSummary.min, depthDisplay.unit),
					depthDisplay.unit
				)}–{fmtDepth(
					depthFromMeters(brushedSummary.max, depthDisplay.unit),
					depthDisplay.unit
				)})
			</span>
			{#if brushSupport === 'none'}
				<span class="text-[10px] font-medium text-amber-700">
					Brushing is not shown on this view. The selection is kept.
				</span>
			{/if}
			<div class="flex items-center gap-2">
				{#if workbench.scope === 'single-well'}
					{#if workbench.singleWellStep === 'litho-poro'}
						<select
							value=""
							title="Split lassoed points into contiguous depth intervals and apply a manual lithology flag override"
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
					class="text-[10px] font-semibold text-blue-700 hover:underline"
				>
					Clear Selection ×
				</button>
			</div>
		</div>
	{/if}
</div>
