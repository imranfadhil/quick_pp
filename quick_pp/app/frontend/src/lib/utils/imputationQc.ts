/**
 * Missing Data Imputation QC plot builders (`imputation-qc` right-pane view).
 *
 * Mirrors the architecture of `rhobReconQc.ts`:
 *  - `depth`: Multi-track depth QC (depth increasing downward) showing GR/Flags +
 *             each imputed target curve (raw solid, imputed segment highlighted with
 *             1-sample shoulder anchors, gap shading, and optional OOF `*_IMP_SYN`).
 *  - `parity`: Blind contiguous-block holdout Predicted vs. Observed scatter plot
 *              with 1:1 line, RMSE, Bias, R², and Lin's CCC.
 *  - `distributions`: Before (raw observed) vs. Imputed-segment histogram + optional
 *                     NPHI–RHOB crossplot highlight when both curves are present.
 */

import type { DepthUnit } from './depthUnits';
import { depthFromMeters } from './depthUnits';
import { PETRO_COLORS, getCurveUnit } from './petrophysicsColors';
import type { ImputationQcViewMode, ImputationRunSummary } from '../state/workbench.svelte';

export interface ImputationGapWindow {
	curve: string;
	topM: number;
	bottomM: number;
	count: number;
	lengthM: number;
}

export interface ImputationCurveQcInfo {
	curve: string;
	impCurve: string;
	flagCurve: string;
	synCurve: string;
	filledCount: number;
	remainingNanCount: number;
	hasSyn: boolean;
	gaps: ImputationGapWindow[];
	summary?: ImputationRunSummary;
}

export interface ImputationQcSummary {
	totalSamples: number;
	curves: ImputationCurveQcInfo[];
	allGaps: ImputationGapWindow[];
	totalFilled: number;
}

const CURVE_DISPLAY_META: Record<
	string,
	{ color: string; range?: [number, number]; log?: boolean; unit: string }
> = {
	GR: { color: PETRO_COLORS.gr, range: [0, 200], unit: 'gAPI' },
	RHOB: { color: PETRO_COLORS.rhob, range: [1.95, 2.95], unit: 'g/cc' },
	NPHI: { color: PETRO_COLORS.nphi, range: [0.45, -0.15], unit: 'v/v' },
	DTC: { color: PETRO_COLORS.dt, range: [140, 40], unit: 'µs/ft' },
	DTS: { color: '#0284C7', range: [260, 70], unit: 'µs/ft' },
	PEF: { color: '#7C3AED', range: [0, 10], unit: 'b/e' },
	RT: { color: '#DC2626', range: [-0.7, 3.3], log: true, unit: 'Ω·m' }
};

const ELIGIBLE_ORDER = ['RHOB', 'NPHI', 'DTC', 'DTS', 'GR', 'RT', 'PEF'];

function isFin(v: unknown): v is number {
	return typeof v === 'number' && Number.isFinite(v);
}

/** Mask imputed curve to filled intervals + 1 anchor vertex on each shoulder. */
export function maskImputedWithAnchors(
	impVals: (number | null)[],
	rawVals: (number | null)[],
	flagVals: (number | null)[]
): (number | null)[] {
	const n = impVals.length;
	const isImp = flagVals.map((f) => isFin(f) && f >= 0.5);
	return impVals.map((val, k) => {
		if (isImp[k]) return val;
		const adjImp = (k > 0 && isImp[k - 1]) || (k + 1 < n && isImp[k + 1]);
		if (adjImp) {
			const r = rawVals[k];
			return isFin(r) ? r : val;
		}
		return null;
	});
}

export function summarizeImputationQc(
	curves: Record<string, number[]>,
	depthsMeters: number[],
	indices: number[],
	summaries: ImputationRunSummary[] = [],
	activeWellId?: string | null
): ImputationQcSummary {
	const found: string[] = [];
	for (const base of ELIGIBLE_ORDER) {
		if (curves[`${base}_IMP`]) found.push(base);
	}
	// Also include any other *_IMP curve present on well (for backwards compatibility)
	for (const k of Object.keys(curves)) {
		if (k.endsWith('_IMP') && !k.endsWith('_IMP_FLAG') && !k.endsWith('_IMP_SYN')) {
			const base = k.slice(0, -4);
			if (!found.includes(base)) found.push(base);
		}
	}

	const summaryByCurve = new Map<string, ImputationRunSummary>();
	for (const s of summaries) {
		if (!activeWellId || s.well_name === activeWellId) {
			summaryByCurve.set(s.curve.toUpperCase(), s);
		}
	}

	const infoList: ImputationCurveQcInfo[] = [];
	const allGaps: ImputationGapWindow[] = [];
	let totalFilled = 0;

	for (const base of found) {
		const rawArr = curves[base];
		const impArr = curves[`${base}_IMP`];
		const flagArr = curves[`${base}_IMP_FLAG`];
		const synArr = curves[`${base}_IMP_SYN`];
		if (!impArr) continue;

		let filledCount = 0;
		let remainingNanCount = 0;
		let hasSyn = false;
		const gaps: ImputationGapWindow[] = [];

		let inGap = false;
		let gTop = 0;
		let gBot = 0;
		let gCnt = 0;

		for (let k = 0; k < indices.length; k++) {
			const idx = indices[k];
			const impV = impArr[idx];
			const rawV = rawArr ? rawArr[idx] : Number.NaN;
			const fV = flagArr ? flagArr[idx] : Number.NaN;
			const isFilled = isFin(fV) ? fV >= 0.5 : !isFin(rawV) && isFin(impV);
			if (isFilled) filledCount++;
			if (!isFin(impV)) remainingNanCount++;
			if (!hasSyn && synArr && isFin(synArr[idx])) hasSyn = true;

			const dM = depthsMeters[idx];
			if (isFilled && isFin(dM)) {
				if (!inGap) {
					inGap = true;
					gTop = dM;
					gBot = dM;
					gCnt = 1;
				} else {
					gBot = dM;
					gCnt++;
				}
			} else if (inGap) {
				gaps.push({
					curve: base,
					topM: Math.min(gTop, gBot),
					bottomM: Math.max(gTop, gBot),
					count: gCnt,
					lengthM: Math.max(0.15, Math.abs(gBot - gTop))
				});
				inGap = false;
			}
		}
		if (inGap) {
			gaps.push({
				curve: base,
				topM: Math.min(gTop, gBot),
				bottomM: Math.max(gTop, gBot),
				count: gCnt,
				lengthM: Math.max(0.15, Math.abs(gBot - gTop))
			});
		}

		totalFilled += filledCount;
		allGaps.push(...gaps);
		infoList.push({
			curve: base,
			impCurve: `${base}_IMP`,
			flagCurve: `${base}_IMP_FLAG`,
			synCurve: `${base}_IMP_SYN`,
			filledCount,
			remainingNanCount,
			hasSyn,
			gaps,
			summary: summaryByCurve.get(base.toUpperCase())
		});
	}

	allGaps.sort((a, b) => a.topM - b.topM);
	return {
		totalSamples: indices.length,
		curves: infoList,
		allGaps,
		totalFilled
	};
}

function computeStats(yt: number[], yp: number[]) {
	const n = yt.length;
	if (n < 3) return null;
	let sumT = 0;
	let sumP = 0;
	for (let i = 0; i < n; i++) {
		sumT += yt[i];
		sumP += yp[i];
	}
	const muT = sumT / n;
	const muP = sumP / n;
	let sse = 0;
	let sae = 0;
	let sBias = 0;
	let sst = 0;
	let varP = 0;
	let cov = 0;
	for (let i = 0; i < n; i++) {
		const err = yp[i] - yt[i];
		sse += err * err;
		sae += Math.abs(err);
		sBias += err;
		sst += (yt[i] - muT) ** 2;
		varP += (yp[i] - muP) ** 2;
		cov += (yt[i] - muT) * (yp[i] - muP);
	}
	const rmse = Math.sqrt(sse / n);
	const mae = sae / n;
	const bias = sBias / n;
	const r2 = sst > 1e-12 ? 1 - sse / sst : null;
	const denom = sst / n + varP / n + (muT - muP) ** 2;
	const ccc = denom > 1e-12 ? (2 * (cov / n)) / denom : null;
	return { n, rmse, mae, bias, r2, ccc };
}

export interface BuildImputationQcPlotOptions {
	curves: Record<string, number[]>;
	depthsMeters: number[];
	indices: number[];
	depthUnit: DepthUnit;
	viewMode: ImputationQcViewMode;
	selectedTarget: string;
	showSyn: boolean;
	focusGap?: ImputationGapWindow | null;
	summaries?: ImputationRunSummary[];
	activeWellId?: string | null;
}

export function buildImputationQcPlot(opts: BuildImputationQcPlotOptions): {
	traces: any[];
	layout: Record<string, any>;
	headerTracks: any[];
} {
	const {
		curves,
		depthsMeters,
		indices,
		depthUnit,
		viewMode,
		selectedTarget,
		showSyn,
		focusGap,
		summaries = [],
		activeWellId
	} = opts;

	const qc = summarizeImputationQc(curves, depthsMeters, indices, summaries, activeWellId);
	const depthLabel = depthUnit === 'ft' ? 'MD (ft)' : 'MD (m)';
	const depthsDisp = indices.map((i) => {
		const d = depthsMeters[i];
		return isFin(d) ? depthFromMeters(d, depthUnit) : null;
	});

	if (qc.curves.length === 0) {
		return {
			traces: [],
			headerTracks: [],
			layout: {
				paper_bgcolor: 'transparent',
				plot_bgcolor: '#FFFFFF',
				annotations: [
					{
						text: 'Run <b>Preview &amp; QC</b> in Missing Data Imputation to inspect imputed segments vs. depth.',
						xref: 'paper',
						yref: 'paper',
						x: 0.5,
						y: 0.5,
						showarrow: false,
						font: { size: 12, color: '#64748B' }
					}
				],
				xaxis: { visible: false },
				yaxis: { visible: false }
			}
		};
	}

	const activeTargetInfo =
		qc.curves.find((c) => c.curve === selectedTarget) ??
		qc.curves.find((c) => c.filledCount > 0) ??
		qc.curves[0];

	// ------------------------------------------------------------------
	// 1. DEPTH QC VIEW (multi-track depth strip, depth increasing downward)
	// ------------------------------------------------------------------
	if (viewMode === 'depth') {
		// Show GR/Flag context track + up to 4 imputed curves (prioritizing curves with filled points)
		const targetTracks = [...qc.curves]
			.sort((a, b) => {
				if (a.curve === activeTargetInfo.curve) return -1;
				if (b.curve === activeTargetInfo.curve) return 1;
				return b.filledCount - a.filledCount;
			})
			.slice(0, 4);

		const numTracks = 1 + targetTracks.length; // Track 1 = GR + Flags
		const gapFrac = 0.025;
		const totalGap = gapFrac * (numTracks - 1);
		const ctxW = numTracks >= 4 ? 0.16 : 0.2;
		const remW = (1 - totalGap - ctxW) / targetTracks.length;

		const domains: [number, number][] = [];
		let curX = 0;
		domains.push([0, ctxW]);
		curX = ctxW + gapFrac;
		for (let t = 0; t < targetTracks.length; t++) {
			const end = t === targetTracks.length - 1 ? 1.0 : Math.min(1.0, curX + remW);
			domains.push([curX, end]);
			curX = end + gapFrac;
		}

		const traces: any[] = [];
		const shapes: any[] = [];
		const annotations: any[] = [];
		const layout: Record<string, any> = {
			paper_bgcolor: 'transparent',
			plot_bgcolor: '#FFFFFF',
			margin: { l: 58, r: 16, t: 44, b: 24 },
			showlegend: true,
			legend: {
				orientation: 'h',
				x: 0,
				y: 1.09,
				font: { size: 10 },
				bgcolor: 'rgba(255,255,255,0.85)'
			},
			hovermode: 'y unified',
			hoverlabel: { font: { size: 10 } }
		};

		// Depth range (reversed so depth increases downward!)
		const finDepths = depthsDisp.filter((d): d is number => d !== null);
		let yTop = finDepths.length ? Math.min(...finDepths) : 0;
		let yBot = finDepths.length ? Math.max(...finDepths) : 100;
		if (focusGap) {
			const padM = Math.max(8, focusGap.lengthM * 1.5);
			const fTop = depthFromMeters(focusGap.topM - padM, depthUnit);
			const fBot = depthFromMeters(focusGap.bottomM + padM, depthUnit);
			yTop = Math.max(yTop, fTop);
			yBot = Math.min(yBot, fBot);
			if (yBot <= yTop) {
				yTop = fTop;
				yBot = fBot;
			}
		}

		layout.yaxis = {
			title: { text: depthLabel, font: { size: 10 } },
			range: [yBot, yTop],
			gridcolor: '#E2E8F0',
			tickfont: { size: 9.5 },
			zeroline: false
		};

		// Track 1: GR reference + BADHOLE highlight
		const grArr = curves['GR'] ?? curves['CGR'];
		const grVals = indices.map((i) => (grArr && isFin(grArr[i]) ? grArr[i] : null));
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'GR (ref)',
			x: grVals,
			y: depthsDisp,
			xaxis: 'x',
			yaxis: 'y',
			line: { color: '#64748B', width: 1.1 },
			fill: 'tozerox',
			fillcolor: 'rgba(250, 204, 21, 0.14)',
			hovertemplate: 'GR: %{x:.1f} gAPI<extra></extra>'
		});

		// Shade BADHOLE intervals lightly on Track 1
		const bhArr = curves['BADHOLE'];
		if (bhArr) {
			let inBh = false;
			let b0 = 0;
			let b1 = 0;
			for (let k = 0; k < indices.length; k++) {
				const isBh = isFin(bhArr[indices[k]]) && bhArr[indices[k]] >= 0.5;
				const d = depthsDisp[k];
				if (isBh && d !== null) {
					if (!inBh) {
						inBh = true;
						b0 = d;
						b1 = d;
					} else {
						b1 = d;
					}
				} else if (inBh) {
					shapes.push({
						type: 'rect',
						xref: 'x domain',
						yref: 'y',
						x0: 0,
						x1: 1,
						y0: b0,
						y1: b1,
						fillcolor: 'rgba(245, 158, 11, 0.18)',
						line: { width: 0 },
						layer: 'below'
					});
					inBh = false;
				}
			}
		}

		layout.xaxis = {
			domain: domains[0],
			range: [0, 200],
			side: 'top',
			tickfont: { size: 9 },
			gridcolor: '#E2E8F0',
			title: { text: 'GR (gAPI)', font: { size: 9.5, color: '#475569' }, standoff: 4 }
		};

		// Tracks 2..N: Imputed target curves
		targetTracks.forEach((info, tIdx) => {
			const axisNum = tIdx + 2;
			const xRef = `x${axisNum}`;
			const xAxisKey = `xaxis${axisNum}`;
			const meta = CURVE_DISPLAY_META[info.curve] ?? {
				color: '#334155',
				unit: getCurveUnit(info.curve) || ''
			};

			const rawArr = curves[info.curve];
			const impArr = curves[info.impCurve];
			const flagArr = curves[info.flagCurve];
			const synArr = curves[info.synCurve];

			const rawVals = indices.map((i) => (rawArr && isFin(rawArr[i]) ? rawArr[i] : null));
			const impVals = indices.map((i) => (impArr && isFin(impArr[i]) ? impArr[i] : null));
			const flagVals = indices.map((i) => (flagArr && isFin(flagArr[i]) ? flagArr[i] : null));
			const impMasked = maskImputedWithAnchors(impVals, rawVals, flagVals);

			const unitStr = meta.unit ? ` (${meta.unit})` : '';

			// Measured raw curve
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `${info.curve} (raw)`,
				x: rawVals,
				y: depthsDisp,
				xaxis: xRef,
				yaxis: 'y',
				line: { color: meta.color, width: 1.5 },
				hovertemplate: `${info.curve} raw: %{x:.3f}${unitStr}<extra></extra>`
			});

			// Optional continuous OOF synthetic QC curve
			if (showSyn && synArr && info.hasSyn) {
				const synVals = indices.map((i) => (isFin(synArr[i]) ? synArr[i] : null));
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${info.curve}_SYN (OOF QC)`,
					x: synVals,
					y: depthsDisp,
					xaxis: xRef,
					yaxis: 'y',
					line: { color: '#0F766E', width: 1.1, dash: 'dot' },
					opacity: 0.78,
					hovertemplate: `${info.curve} OOF QC: %{x:.3f}${unitStr}<extra></extra>`
				});
			}

			// Imputed segments highlighted cleanly with shoulder anchors
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `${info.curve}_IMP (${info.filledCount} pts)`,
				x: impMasked,
				y: depthsDisp,
				xaxis: xRef,
				yaxis: 'y',
				line: { color: '#0284C7', width: 2.4, dash: 'dash' },
				hovertemplate: `${info.curve}_IMP: %{x:.3f}${unitStr}<extra></extra>`
			});

			// Shaded horizontal bands marking each imputed gap interval on this track
			for (const g of info.gaps) {
				const y0 = depthFromMeters(g.topM, depthUnit);
				const y1 = depthFromMeters(g.bottomM, depthUnit);
				shapes.push({
					type: 'rect',
					xref: `${xRef} domain`,
					yref: 'y',
					x0: 0,
					x1: 1,
					y0,
					y1,
					fillcolor: 'rgba(14, 165, 233, 0.14)',
					line: { color: 'rgba(2, 132, 199, 0.45)', width: 0.75, dash: 'dot' },
					layer: 'below'
				});
			}

			const r2Txt =
				info.summary?.cv_metrics?.r2 != null
					? ` · R²=${info.summary.cv_metrics.r2.toFixed(2)}`
					: '';
			const edgeTxt =
				info.summary?.max_edge_step != null
					? ` · Δ=${info.summary.max_edge_step.toFixed(3)}`
					: '';

			layout[xAxisKey] = {
				domain: domains[tIdx + 1],
				side: 'top',
				type: meta.log ? 'log' : 'linear',
				...(meta.range ? { range: meta.range } : {}),
				tickfont: { size: 9 },
				gridcolor: '#E2E8F0',
				title: {
					text: `${info.curve}${unitStr}${r2Txt}${edgeTxt}`,
					font: { size: 9.5, color: '#0F172A' },
					standoff: 4
				}
			};
		});

		layout.shapes = shapes;
		layout.annotations = annotations;
		return { traces, layout, headerTracks: [] };
	}

	// ------------------------------------------------------------------
	// 2. BLIND HOLDOUT PARITY VIEW (OOF Predicted vs. Observed)
	// ------------------------------------------------------------------
	if (viewMode === 'parity') {
		const rawArr = curves[activeTargetInfo.curve];
		const synArr = curves[activeTargetInfo.synCurve];
		const bhArr = curves['BADHOLE'];
		const grArr = curves['GR'];
		const meta = CURVE_DISPLAY_META[activeTargetInfo.curve] ?? {
			color: '#0284C7',
			unit: getCurveUnit(activeTargetInfo.curve) || ''
		};

		const xs: number[] = [];
		const ys: number[] = [];
		const grCol: number[] = [];
		const dHover: number[] = [];
		if (rawArr && synArr) {
			for (const idx of indices) {
				const rv = rawArr[idx];
				const sv = synArr[idx];
				const isBh = bhArr && isFin(bhArr[idx]) && bhArr[idx] >= 0.5;
				if (!isBh && isFin(rv) && isFin(sv)) {
					xs.push(rv);
					ys.push(sv);
					grCol.push(grArr && isFin(grArr[idx]) ? grArr[idx] : 50);
					dHover.push(
						isFin(depthsMeters[idx]) ? depthFromMeters(depthsMeters[idx], depthUnit) : 0
					);
				}
			}
		}

		if (xs.length < 3) {
			return {
				traces: [],
				headerTracks: [],
				layout: {
					paper_bgcolor: 'transparent',
					plot_bgcolor: '#FFFFFF',
					annotations: [
						{
							text: `No blind out-of-fold predictions available for <b>${activeTargetInfo.curve}</b>.<br>Run a multivariate preview (ExtraTrees, Iterative, or KNN) to generate contiguous-block CV parity.`,
							xref: 'paper',
							yref: 'paper',
							x: 0.5,
							y: 0.5,
							showarrow: false,
							font: { size: 11.5, color: '#64748B' }
						}
					],
					xaxis: { visible: false },
					yaxis: { visible: false }
				}
			};
		}

		const isLog = Boolean(meta.log);
		const st = computeStats(
			isLog ? xs.map((v) => Math.log10(Math.max(v, 0.05))) : xs,
			isLog ? ys.map((v) => Math.log10(Math.max(v, 0.05))) : ys
		);
		const lo = Math.min(...xs, ...ys);
		const hi = Math.max(...xs, ...ys);

		const traces: any[] = [
			{
				type: 'scattergl',
				mode: 'markers',
				name: 'Gauge-hole OOF',
				x: xs,
				y: ys,
				customdata: dHover,
				marker: {
					size: 5,
					opacity: 0.72,
					color: grCol,
					colorscale: 'Viridis',
					cmin: 0,
					cmax: 150,
					colorbar: { title: { text: 'GR', font: { size: 9 } }, thickness: 10, len: 0.7 }
				},
				hovertemplate: `Observed: %{x:.3f}<br>OOF Pred: %{y:.3f}<br>${depthLabel}: %{customdata:.2f}<extra></extra>`
			},
			{
				type: 'scatter',
				mode: 'lines',
				name: '1:1 Ideal',
				x: [lo, hi],
				y: [lo, hi],
				line: { color: '#0F172A', width: 1.5, dash: 'dash' }
			}
		];

		const statBox = st
			? `<b>Contiguous-Block Holdout CV (${st.n} pts)</b><br>` +
				`R² = ${st.r2 != null ? st.r2.toFixed(3) : '—'} · Lin CCC = ${st.ccc != null ? st.ccc.toFixed(3) : '—'}<br>` +
				`RMSE = ${st.rmse.toFixed(4)}${isLog ? ' dec' : ` ${meta.unit}`} · Bias = ${st.bias >= 0 ? '+' : ''}${st.bias.toFixed(4)}`
			: '';

		return {
			traces,
			headerTracks: [],
			layout: {
				paper_bgcolor: 'transparent',
				plot_bgcolor: '#FFFFFF',
				margin: { l: 56, r: 24, t: 36, b: 48 },
				xaxis: {
					title: { text: `Observed ${activeTargetInfo.curve} (${meta.unit})`, font: { size: 11 } },
					type: isLog ? 'log' : 'linear',
					gridcolor: '#E2E8F0'
				},
				yaxis: {
					title: {
						text: `Blind OOF Predicted ${activeTargetInfo.curve} (${meta.unit})`,
						font: { size: 11 }
					},
					type: isLog ? 'log' : 'linear',
					gridcolor: '#E2E8F0'
				},
				showlegend: false,
				annotations: statBox
					? [
							{
								xref: 'paper',
								yref: 'paper',
								x: 0.02,
								y: 0.98,
								xanchor: 'left',
								yanchor: 'top',
								align: 'left',
								text: statBox,
								showarrow: false,
								bgcolor: 'rgba(255,255,255,0.92)',
								bordercolor: '#CBD5E1',
								borderwidth: 1,
								borderpad: 6,
								font: { size: 10.5, color: '#0F172A' }
							}
						]
					: []
			}
		};
	}

	// ------------------------------------------------------------------
	// 3. DISTRIBUTIONS VIEW (Raw vs. Imputed Histogram + optional N-D overlay)
	// ------------------------------------------------------------------
	const rawArr = curves[activeTargetInfo.curve];
	const impArr = curves[activeTargetInfo.impCurve];
	const flagArr = curves[activeTargetInfo.flagCurve];
	const meta = CURVE_DISPLAY_META[activeTargetInfo.curve] ?? {
		color: '#334155',
		unit: getCurveUnit(activeTargetInfo.curve) || ''
	};

	const obsVals: number[] = [];
	const impOnlyVals: number[] = [];
	for (const idx of indices) {
		const rv = rawArr ? rawArr[idx] : Number.NaN;
		const iv = impArr ? impArr[idx] : Number.NaN;
		const fv = flagArr ? flagArr[idx] : Number.NaN;
		const isImp = isFin(fv) ? fv >= 0.5 : !isFin(rv) && isFin(iv);
		if (isFin(rv)) obsVals.push(rv);
		if (isImp && isFin(iv)) impOnlyVals.push(iv);
	}

	const hasNdOverlay =
		Boolean(curves['RHOB']) &&
		Boolean(curves['NPHI']) &&
		(Boolean(curves['RHOB_IMP']) || Boolean(curves['NPHI_IMP']));

	const traces: any[] = [
		{
			type: 'histogram',
			name: `Observed ${activeTargetInfo.curve} (${obsVals.length})`,
			x: obsVals,
			histnorm: 'probability density',
			opacity: 0.55,
			marker: { color: '#64748B' },
			xaxis: 'x',
			yaxis: 'y'
		},
		{
			type: 'histogram',
			name: `Imputed segments (${impOnlyVals.length})`,
			x: impOnlyVals,
			histnorm: 'probability density',
			opacity: 0.72,
			marker: { color: '#0284C7' },
			xaxis: 'x',
			yaxis: 'y'
		}
	];

	const layout: Record<string, any> = {
		paper_bgcolor: 'transparent',
		plot_bgcolor: '#FFFFFF',
		barmode: 'overlay',
		margin: { l: 52, r: 20, t: 38, b: 46 },
		legend: { orientation: 'h', x: 0, y: 1.09, font: { size: 10 } },
		xaxis: {
			domain: hasNdOverlay ? [0, 0.47] : [0, 1],
			title: { text: `${activeTargetInfo.curve} (${meta.unit})`, font: { size: 10.5 } },
			gridcolor: '#E2E8F0'
		},
		yaxis: {
			title: { text: 'Density', font: { size: 10.5 } },
			gridcolor: '#E2E8F0'
		}
	};

	if (hasNdOverlay) {
		const nRaw = curves['NPHI'];
		const rRaw = curves['RHOB'];
		const nImp = curves['NPHI_IMP'] ?? nRaw;
		const rImp = curves['RHOB_IMP'] ?? rRaw;
		const nFlg = curves['NPHI_IMP_FLAG'];
		const rFlg = curves['RHOB_IMP_FLAG'];
		const obsN: number[] = [];
		const obsR: number[] = [];
		const impN: number[] = [];
		const impR: number[] = [];
		for (const idx of indices) {
			const isAnyImp =
				(nFlg && isFin(nFlg[idx]) && nFlg[idx] >= 0.5) ||
				(rFlg && isFin(rFlg[idx]) && rFlg[idx] >= 0.5);
			if (isAnyImp) {
				if (isFin(nImp[idx]) && isFin(rImp[idx])) {
					impN.push(nImp[idx]);
					impR.push(rImp[idx]);
				}
			} else if (isFin(nRaw[idx]) && isFin(rRaw[idx])) {
				obsN.push(nRaw[idx]);
				obsR.push(rRaw[idx]);
			}
		}
		traces.push(
			{
				type: 'scattergl',
				mode: 'markers',
				name: `Measured N–D (${obsN.length})`,
				x: obsN,
				y: obsR,
				xaxis: 'x2',
				yaxis: 'y2',
				marker: { size: 4, color: 'rgba(100,116,139,0.45)' }
			},
			{
				type: 'scatter',
				mode: 'markers',
				name: `Imputed N–D (${impN.length})`,
				x: impN,
				y: impR,
				xaxis: 'x2',
				yaxis: 'y2',
				marker: {
					size: 7,
					symbol: 'diamond',
					color: '#0284C7',
					line: { color: '#FFFFFF', width: 0.8 }
				}
			}
		);
		layout.xaxis2 = {
			domain: [0.55, 1.0],
			range: [-0.05, 0.55],
			title: { text: 'NPHI (v/v)', font: { size: 10.5 } },
			gridcolor: '#E2E8F0'
		};
		layout.yaxis2 = {
			anchor: 'x2',
			range: [2.95, 1.85],
			title: { text: 'RHOB (g/cc)', font: { size: 10.5 } },
			gridcolor: '#E2E8F0'
		};
	}

	return { traces, layout, headerTracks: [] };
}
