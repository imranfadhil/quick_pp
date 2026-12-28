import { wellData } from '$lib/state/wellData.svelte';
import { projectData } from '$lib/state/projectData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { getCurveUnit } from '$lib/utils/petrophysicsColors';
import { findNearestLogIndex } from '$lib/utils/corePlugMerge';
import { fmtNum } from '$lib/utils/formatters';
import { nphiRhobAxisRanges } from '$lib/utils/crossplots';
import {
	buildBadholeFlagTrace,
	buildCoalFlagTrace,
	classifySampleFlag,
	resolveSampleFlags,
} from '$lib/utils/crossplotFlags';
import { spectralCrossplotPoints, spectralYAxisRange } from '$lib/utils/spectralCrossplot';
import { curveDepthSeries, enhancedVsRawSeries } from '$lib/utils/curveDepth';
import { buildEnvCorrQcPlot } from '$lib/utils/envCorrQc';
import { buildHcCorrQcPlot } from '$lib/utils/hcCorrQc';
import { buildRhobReconQcPlot } from '$lib/utils/rhobReconQc';
import {
	buildImputationQcPlot,
	summarizeImputationQc,
	type ImputationGapWindow,
} from '$lib/utils/imputationQc';
import { buildDepthAlignmentQcPlot } from '$lib/utils/depthAlignmentQc';
import { buildTempPressurePlot } from '$lib/utils/tempPressureProfile';
import { depthDisplay } from '$lib/state/depthDisplay.svelte';
import { QUANTILE_REF_STYLES } from '$lib/utils/crossplotExport';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export function buildQaqcPlot(ctx: CrossplotBuildCtx): CrossplotBuildResult | null {
	const {
		effectiveMode,
		indices,
		deptAll,
		traces,
		shapes,
		baseLayout,
		dUnit,
		toDispDepthOrNull,
		GD_GAMMA_FALLBACKS,
		MW_PALETTE,
		buildHcQcParams,
		buildRhobReconQcParams,
		imputationQcZoomResetRev,
		spectralReferences,
		swCompHeaderTracks,
		swCompHiddenTraces,
	} = ctx;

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

	return null;
}
