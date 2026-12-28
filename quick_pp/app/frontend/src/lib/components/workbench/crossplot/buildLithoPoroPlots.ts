import { wellData } from '$lib/state/wellData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { getRockTypeColor, LITHOLOGY_TRACK_SPECS } from '$lib/utils/petrophysicsColors';
import { fmtNum } from '$lib/utils/formatters';
import { nphiRhobAxisRanges } from '$lib/utils/crossplots';
import {
	buildBadholeFlagTrace,
	buildCoalFlagTrace,
	buildTightFlagTrace,
	classifySampleFlag,
	resolveSampleFlags,
} from '$lib/utils/crossplotFlags';
import {
	detectTriaxialCurves,
	resolveRowZoneNames,
	resolveTsVshArray,
} from '$lib/utils/thomasStieberZones';
import { resolveBaselineCurve } from '$lib/utils/hcCorrQc';
import { computePermAxisExponents } from '$lib/utils/coreParityMetrics';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export function buildLithoPoroPlot(ctx: CrossplotBuildCtx): CrossplotBuildResult | null {
	const {
		effectiveMode,
		indices,
		traces,
		shapes,
		baseLayout,
		dUnit,
		toDispDepth,
		TS_ZONE_PALETTE,
		computePermParity,
		plotEl,
		showTsStructuralGrid,
		tsXplotActiveZone,
	} = ctx;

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
						(w: any, idx: number) =>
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

	return null;
}
