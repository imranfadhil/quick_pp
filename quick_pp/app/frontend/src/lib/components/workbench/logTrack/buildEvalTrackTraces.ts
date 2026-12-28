import { projectData } from '$lib/state/projectData.svelte';
import { depthDisplay } from '$lib/state/depthDisplay.svelte';
import { wellData } from '$lib/state/wellData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { satCurvesForMethod } from '$lib/utils/satBasis';
import {
	PETRO_COLORS,
	ROCK_FLAG_0_COLOR,
	ZONE_BAND_COLORS,
	getRockTypeFillRgba,
} from '$lib/utils/petrophysicsColors';
import { depthAxisTicks } from '$lib/utils/depthUnits';
import { scaleLithologyForPlot, stackFluidPoreVolumes } from '$lib/utils/lithologyPlot';
import { buildMobilityTrace, PERMEABILITY_TRACK_RANGE } from '$lib/utils/mobility';
import { POROSITY_TRACK_RANGE } from '$lib/utils/trackLayout';
import { buildBulkVolumeTraces, computeBulkVolumeSeries } from '$lib/utils/bulkVolumes';
import { fpt } from '$lib/state/fpt.svelte';
import {
	buildFptContactPlotItems,
	buildFptTrackPlotItems,
	isFptContactInActiveFilter,
} from '$lib/utils/fptLogTrack';
import { buildMudGasTrackPlotItems } from '$lib/utils/mudGasLogTrack';
import type { LogTrackBuildCtx, LogTrackBuildResult, LogTrackBuildShared } from './types';

export function buildEvalTrackTraces(
	ctx: LogTrackBuildCtx,
	shared: LogTrackBuildShared
): LogTrackBuildResult {
	const {
		opts,
		activeLithoSpecs,
		activeMudGasPeaks,
		activePerforations,
		activeRockTypeInfo,
		activeSxoMnem,
		buildCoreGhostMarkerData,
		buildCoreMarkerData,
		bulkVolScaleMax,
		bulkVolTrackVisible,
		cpiUncertaintyActive,
		depthGutterWidth,
		depthIndex,
		effectiveDepthIndex,
		formatLogDepth,
		fptActiveFilterOpts,
		fptOverlayResult,
		fptOverlayScope,
		fptTrackMode,
		fptTrackVisible,
		hasFptContactsInActiveZone,
		hasObmHoleSection,
		imputedOverlayActive,
		logBlockingActive,
		mdToTvdss,
		mobilityData,
		mudGasAnalysis,
		mudGasTrackMode,
		mudGasTrackVisible,
		rockFlagTrackVisible,
		showFluidInPore,
		showFptContacts,
		showMobility,
		showSwChooCurve,
		showSwirrCurve,
		showSxo,
		showToc,
		trackLayout,
		tsOverlayActive,
		tvdssToMd,
	} = ctx;
	const {
		fluidEnc,
		currentYRange,
		indices,
		deptAll,
		plotDepthsAll,
		depth,
		pick,
		svgStride,
		sampleGrid,
		svgDepth,
		decimateSvg,
		buildZeroPinchedFill,
		buildPairPinchedFill,
		traces,
		gr,
	} = shared;
	let cporeTraceIdx = -1;
	let cpermTraceIdx = -1;

	// Track 4 (xaxis4): Evaluated Lithology (stacked mineral volumes, 0 -> 1 v/v matrix)
	const phit = pick('PHIT');
	const phitConstructed = pick('PHIT_CONSTRUCTED');
	const phie = pick('PHIE');
	const isMultiMineral = workbench.lithoParams.model === 'multi_mineral';
	const lithoToPlot = activeLithoSpecs;
	if (lithoToPlot.length > 0) {
		const rawLithArrs = lithoToPlot.map(({ arr }: any) => decimateSvg(arr));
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
				? mobilityData.points.map((p: any) => ({ ...p, depth: mdToTvdss(p.depth) }))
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

	return { traces, layout, cporeTraceIdx, cpermTraceIdx };
}
