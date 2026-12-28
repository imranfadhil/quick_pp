import { krTestKey, wellData } from '$lib/state/wellData.svelte';
import {
	projectData,
	normalizeScalMethod,
	scalPlugGroupMask,
	normalizeKrMethod,
	SCAL_METHOD_LABEL,
	SCAL_METHOD_SYMBOL,
} from '$lib/state/projectData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { getRockTypeColor } from '$lib/utils/petrophysicsColors';
import { fmtNum } from '$lib/utils/formatters';
import { BADHOLE_MARKER, COAL_MARKER } from '$lib/utils/crossplotFlags';
import {
	applyVshGrTransform,
	gammaEndpoints,
	gammaLabel,
	VSH_GR_TRANSFORM_OPTIONS,
} from '$lib/utils/lithology';
import {
	buildPoreThroatInterpolator,
	meanDensityOnGrid,
	unclampedScalSwn,
	poreThroatDistribution,
	resolvePlugLabAndResPc,
} from '$lib/utils/poreThroat';
import { OKABE_ITO_EXTENDED } from '$lib/utils/crossplotExport';
import { buildScalCurveFitTraces } from './buildScalPseudoJHelpers';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export function buildVshSwirrPlot(ctx: CrossplotBuildCtx): CrossplotBuildResult | null {
	const {
		effectiveMode,
		traces,
		shapes,
		baseLayout,
		dUnit,
		toDispDepth,
		swirrLogY,
	} = ctx;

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
			return buildScalCurveFitTraces(ctx);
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
	return null;
}
