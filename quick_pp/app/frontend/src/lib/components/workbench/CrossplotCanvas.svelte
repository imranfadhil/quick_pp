<script lang="ts">
	import { dispatchCrossplotBuilder } from './crossplot';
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

		return dispatchCrossplotBuilder({
			effectiveMode,
			indices,
			deptAll,
			traces,
			shapes,
			baseLayout,
			dUnit,
			toDispDepth,
			toDispDepthOrNull,
			GD_GAMMA_FALLBACKS,
			MW_PALETTE,
			SW_COMP_DOMAINS,
			SW_COMP_MARGIN_L,
			SW_COMP_MARGIN_R,
			TS_ZONE_PALETTE,
			bqvPlotData,
			buildHcQcParams,
			buildRhobReconQcParams,
			bulkVolQcBasis,
			bulkVolQcColorBy,
			bulkVolQcViewMode,
			computePermParity,
			corePoroZoom,
			hingleDtMaOverride,
			hingleRhoMaOverride,
			hingleYAxis,
			imputationQcZoomResetRev,
			mnMudType,
			pickettView,
			plotEl,
			shfLogScale,
			shfView,
			showTsStructuralGrid,
			spectralReferences,
			swCompBasisMode,
			swCompHeaderTracks,
			swCompHiddenTraces,
			swirrLogY,
			tsXplotActiveZone,
		});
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
