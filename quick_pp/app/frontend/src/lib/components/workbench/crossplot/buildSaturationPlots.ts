import { wellData } from '$lib/state/wellData.svelte';
import { projectData } from '$lib/state/projectData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { fmtNum } from '$lib/utils/formatters';
import {
	applyFluidTypingChrome,
	buildFluidTypingMethodView,
	fluidTypingNotes,
	resolveFluidTypingView,
	type FluidSampleClass,
} from '$lib/utils/fluidTypingViews';
import {
	fluidTypingDensityEndpoints,
	nphiRhobAxisRanges,
	nphiRhobCrossover,
	nphiRhobCrossoverLine,
} from '$lib/utils/crossplots';
import {
	buildBadholeFlagTrace,
	buildCoalFlagTrace,
	buildTightFlagTrace,
	classifySampleFlag,
	resolveSampleFlags,
} from '$lib/utils/crossplotFlags';
import { buildBulkVolumesQcPlot } from '$lib/utils/bulkVolumesQc';
import {
	CARBONATE_M_MODEL_IDS,
	EMPIRICAL_M_MODELS,
	SANDSTONE_M_MODEL_IDS,
	evaluateEmpiricalM,
	isEmpiricalMModel,
	type EmpiricalContinuousMModel,
} from '$lib/utils/continuousM';
import { estimateTempAndRw, resolveFluidSystemWaterAtDepth } from '$lib/utils/saturation';
import { depthDisplay } from '$lib/state/depthDisplay.svelte';
import { depthFromMeters } from '$lib/utils/depthUnits';
import { calculateWaterLegCalibration } from '$lib/utils/waterLegCalibration';
import { OKABE_ITO_CATEGORICAL } from '$lib/utils/crossplotExport';
import { satCurvesForMethod } from '$lib/utils/satBasis';
import {
	buildMudGasPlotData,
	computeHaworthGasAnalysis,
	extractCurveUnitsFromHeader,
} from '$lib/utils/mudGas';
import {
	buildHingleRtTicks,
	computeHingleXMax,
	defaultHingleEndpoints,
	hingleIsoSwRay,
	hingleX,
	type HingleYAxis,
} from '$lib/utils/hingle';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export function buildSaturationPlot(ctx: CrossplotBuildCtx): CrossplotBuildResult | null {
	const {
		effectiveMode,
		indices,
		deptAll,
		traces,
		shapes,
		baseLayout,
		dUnit,
		toDispDepth,
		toDispDepthOrNull,
		bqvPlotData,
		bulkVolQcBasis,
		bulkVolQcColorBy,
		bulkVolQcViewMode,
		hingleDtMaOverride,
		hingleRhoMaOverride,
		hingleYAxis,
		mnMudType,
		pickettView,
	} = ctx;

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
		const xs = allFit.points.map((point: any) => point.x);
		const ys = allFit.points.map((point: any) => point.y);
		const depths = allFit.points.map((point: any) => point.depth);
		const customIdx = allFit.points.map((point: any) => point.index);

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
				x: fit.points.map((point: any) => point.x),
				y: fit.points.map((point: any) => point.y),
				customdata: fit.points.map((point: any) => point.index),
				text: fit.points.map((point: any) => toDispDepth(point.depth)),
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
					x: coalPoints.map((p: any) => p.x),
					y: coalPoints.map((p: any) => p.y),
					customdata: coalPoints.map((p: any) => p.index),
					text: coalPoints.map((p: any) => toDispDepth(p.depth)),
					hovertemplate:
						`COAL (excluded from fit)<br>Depth: %{text:.2f} ${dUnit}<br>${vclKey}/${phiKey}: %{x:.4f}<br>` +
						`1/(${rtKey}·${phiKey}<sup>${m}</sup>): %{y:.4f} 1/ohm·m<extra></extra>`
				})
			);
		}

		if (badholePoints.length > 0) {
			traces.push(
				buildBadholeFlagTrace({
					x: badholePoints.map((p: any) => p.x),
					y: badholePoints.map((p: any) => p.y),
					customdata: badholePoints.map((p: any) => p.index),
					text: badholePoints.map((p: any) => toDispDepth(p.depth)),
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
			const fitXs = fit.points.map((point: any) => point.x);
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
	return null;
}
