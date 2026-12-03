/**
 * Center-pane well-plot Mud Gas (Haworth 1985) track builder and cursor lookup.
 *
 * Mirrors `fptLogTrack.ts`: pure, unit-testable Plotly trace/shape/axis generator
 * supporting both continuous mud-gas curves (LAS/CSV) and discrete ancillary peaks
 * (transcribed from PDF mud logs), in either MD or TVDSS depth index.
 */

import {
	HAWORTH_CLASSES,
	evaluateMudGasPeaks,
	type EvaluatedMudGasPeak,
	type HaworthClassMeta,
	type HaworthAnalysisResult,
	type MudGasPeakItem
} from './mudGas.ts';

export type MudGasTrackMode = 'flag' | 'ratios';

export interface MudGasTrackBuildInput {
	analysis: HaworthAnalysisResult | null;
	ancillaryPeaks: MudGasPeakItem[];
	mode: MudGasTrackMode;
	depthIndex: 'MD' | 'TVDSS';
	minTotalGas?: number;
	mdToTvdss: (md: number) => number;
	formatDepth: (depthM: number) => string;
}

export interface MudGasTrackBuildOutput {
	traces: any[];
	shapes: any[];
	axisConfig: Record<string, any>;
	hasContinuous: boolean;
	hasPeaks: boolean;
	presentClassCodes: number[];
}

export interface MudGasCursorReadout {
	source: 'log' | 'peak' | 'both';
	hcTypeFlag: number;
	hcMeta: HaworthClassMeta;
	wh: number | null;
	bh: number | null;
	ch: number | null;
	totalGas: number | null;
	gqr: number | null;
	gqFlag: number | null;
	peakName: string | null;
	peakRemarks: string | null;
}

function hexToRgba(hex: string, alpha: number): string {
	const clean = hex.replace('#', '');
	if (clean.length !== 6) return `rgba(148, 163, 184, ${alpha})`;
	const r = parseInt(clean.slice(0, 2), 16);
	const g = parseInt(clean.slice(2, 4), 16);
	const b = parseInt(clean.slice(4, 6), 16);
	return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/**
 * Normalize total gas concentration (ppm) onto [0.05, 0.95] on a 4-decade log scale (10 .. 100,000 ppm).
 */
export function normalizeGasAmplitudeX(totalGasPpm: number | null | undefined): number | null {
	if (totalGasPpm === null || totalGasPpm === undefined || !Number.isFinite(totalGasPpm) || totalGasPpm <= 0) {
		return null;
	}
	const logMin = 1; // 10 ppm
	const logMax = 5; // 100,000 ppm
	const frac = (Math.log10(Math.max(10, Math.min(100000, totalGasPpm))) - logMin) / (logMax - logMin);
	return 0.05 + frac * 0.9;
}

function rowTotalGas(analysis: HaworthAnalysisResult, i: number): number | null {
	const tg = analysis.tgas[i];
	if (tg !== null && Number.isFinite(tg) && tg > 0) return tg;
	const c1 = analysis.c1[i];
	const c2 = analysis.c2[i];
	const c3 = analysis.c3[i];
	if (c1 === null && c2 === null && c3 === null) return null;
	const sum = (c1 ?? 0) + (c2 ?? 0) + (c3 ?? 0) + (analysis.c4[i] ?? 0) + (analysis.c5[i] ?? 0);
	return sum > 0 ? sum : null;
}

/**
 * Build Plotly traces, shapes, and axis config for `xaxis10` (Mud Gas track) in `LogTrackCanvas`.
 */
export function buildMudGasTrackPlotItems(input: MudGasTrackBuildInput): MudGasTrackBuildOutput {
	const { analysis, ancillaryPeaks, mode, depthIndex, mdToTvdss, formatDepth } = input;
	const minTotalGas = Math.max(Number(input.minTotalGas ?? 0), 0);
	const toPlotY = (md: number) => (depthIndex === 'TVDSS' ? mdToTvdss(md) : md);

	const hasContinuous = Boolean(analysis && analysis.detection.available && analysis.validSamples > 0);
	const evaluatedPeaks = evaluateMudGasPeaks(ancillaryPeaks || [], minTotalGas).filter(
		(ep) => Number.isFinite(ep.midDepth) && ep.total !== null && ep.total > 0
	);
	const hasPeaks = evaluatedPeaks.length > 0;

	const traces: any[] = [];
	const shapes: any[] = [];
	const presentSet = new Set<number>();

	if (mode === 'flag') {
		// 1. Continuous Haworth fluid bands (run-length merged into Plotly shapes for high FPS)
		if (hasContinuous && analysis) {
			const n = analysis.depths.length;
			const plotYs = analysis.depths.map((d) => (Number.isFinite(d) ? toPlotY(d) : Number.NaN));

			// Compute median step for single-sample half-height
			const posDiffs: number[] = [];
			for (let i = 1; i < n; i++) {
				const dy = Math.abs(plotYs[i] - plotYs[i - 1]);
				if (Number.isFinite(dy) && dy > 1e-6) posDiffs.push(dy);
			}
			posDiffs.sort((a, b) => a - b);
			const halfStep = posDiffs.length > 0 ? posDiffs[Math.floor(posDiffs.length / 2)] * 0.5 : 0.08;

			let runCode = 0;
			let runBadGqr = false;
			let runStartY = Number.NaN;
			let runEndY = Number.NaN;

			const flushRun = () => {
				if (runCode <= 0 || !Number.isFinite(runStartY) || !Number.isFinite(runEndY)) return;
				const meta = HAWORTH_CLASSES[runCode] ?? HAWORTH_CLASSES[0];
				const y0 = Math.min(runStartY, runEndY) - halfStep;
				const y1 = Math.max(runStartY, runEndY) + halfStep;
				presentSet.add(runCode);
				shapes.push({
					type: 'rect',
					xref: 'x10',
					yref: 'y',
					x0: 0,
					x1: 1,
					y0,
					y1,
					fillcolor: hexToRgba(meta.color, runBadGqr ? 0.28 : 0.72),
					line: runBadGqr
						? { color: hexToRgba(meta.color, 0.75), width: 0.8, dash: 'dot' }
						: { width: 0 },
					layer: 'below'
				});
			};

			for (let i = 0; i < n; i++) {
				const y = plotYs[i];
				const code = analysis.hcTypeFlag[i] ?? 0;
				const badGqr = analysis.gqFlag[i] === 0;
				if (!Number.isFinite(y) || code <= 0) {
					flushRun();
					runCode = 0;
					continue;
				}
				const gap = Number.isFinite(runEndY) ? Math.abs(y - runEndY) : 0;
				if (code === runCode && badGqr === runBadGqr && gap <= halfStep * 6) {
					runEndY = y;
				} else {
					flushRun();
					runCode = code;
					runBadGqr = badGqr;
					runStartY = y;
					runEndY = y;
				}
			}
			flushRun();

			// 2. Normalized log-scale Total Gas / Sum(C1-C5) hairline overlay so show amplitude is always visible
			const gasX: (number | null)[] = [];
			const gasY: (number | null)[] = [];
			const hoverTxt: string[] = [];
			// Decimate hairline slightly on huge wells (>2500 rows) to match SVG trace budget
			const step = n > 2500 ? Math.ceil(n / 2500) : 1;
			for (let i = 0; i < n; i += step) {
				const y = plotYs[i];
				if (!Number.isFinite(y)) continue;
				const tgVal = rowTotalGas(analysis, i);
				const nx = normalizeGasAmplitudeX(tgVal);
				const code = analysis.hcTypeFlag[i] ?? 0;
				const meta = HAWORTH_CLASSES[code] ?? HAWORTH_CLASSES[0];
				const whVal = analysis.wh[i];
				const bhVal = analysis.bh[i];
				const chVal = analysis.ch[i];
				const gqrVal = analysis.gqr[i];
				gasX.push(nx);
				gasY.push(y);
				hoverTxt.push(
					`<b>${meta.label}</b><br>` +
						`ΣGas: ${tgVal !== null ? `${tgVal.toLocaleString(undefined, { maximumFractionDigits: 0 })} ppm` : '—'}<br>` +
						`Wh: ${whVal !== null ? `${whVal.toFixed(1)}%` : '—'} · Bh: ${bhVal !== null ? bhVal.toFixed(1) : '—'} · Ch: ${chVal !== null ? chVal.toFixed(2) : '—'}` +
						(gqrVal !== null ? `<br>GQR: ${gqrVal.toFixed(2)} ${analysis.gqFlag[i] === 1 ? '(OK)' : '(QC Warn)'}` : '')
				);
			}
			if (gasX.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'MUD_GAS_AMP',
					x: gasX,
					y: gasY,
					text: hoverTxt,
					xaxis: 'x10',
					yaxis: 'y',
					line: { color: 'rgba(15, 23, 42, 0.85)', width: 1.15 },
					hovertemplate: '%{text}<extra></extra>',
					showlegend: false
				});
			}
		}

		// 3. Discrete ancillary PDF peaks (interval bars + bold diamond markers)
		if (hasPeaks) {
			const pkX: number[] = [];
			const pkY: number[] = [];
			const pkColors: string[] = [];
			const pkHover: string[] = [];

			for (const ep of evaluatedPeaks) {
				if (ep.hcTypeFlag > 0) presentSet.add(ep.hcTypeFlag);
				const yTop = toPlotY(ep.peak.depth);
				const hasInterval =
					ep.peak.depth_bottom != null &&
					Number.isFinite(Number(ep.peak.depth_bottom)) &&
					Number(ep.peak.depth_bottom) > ep.peak.depth;
				const yBot = hasInterval ? toPlotY(Number(ep.peak.depth_bottom)) : yTop;
				const yMid = hasInterval ? (yTop + yBot) / 2 : yTop;
				const badGqr = ep.gqFlag === 0;

				if (hasInterval) {
					shapes.push({
						type: 'rect',
						xref: 'x10',
						yref: 'y',
						x0: 0.06,
						x1: 0.94,
						y0: Math.min(yTop, yBot),
						y1: Math.max(yTop, yBot),
						fillcolor: hexToRgba(ep.hcMeta.color, badGqr ? 0.35 : 0.78),
						line: { color: '#0F172A', width: 1.25, dash: badGqr ? 'dot' : 'solid' },
						layer: 'above'
					});
				}

				const ampVal =
					ep.peak.tgas != null && Number.isFinite(ep.peak.tgas) && ep.peak.tgas > 0
						? ep.peak.tgas
						: ep.total;
				const xPos = normalizeGasAmplitudeX(ampVal) ?? 0.5;
				pkX.push(xPos);
				pkY.push(yMid);
				pkColors.push(ep.hcMeta.color);
				const depthSpan = hasInterval
					? `${formatDepth(ep.peak.depth)}–${formatDepth(Number(ep.peak.depth_bottom))}`
					: formatDepth(ep.peak.depth);
				pkHover.push(
					`<b>${ep.peak.name || 'PDF Peak'}</b> (${depthSpan})<br>` +
						`Fluid: <b>${ep.hcMeta.label}</b><br>` +
						`ΣGas: ${ampVal !== null ? `${ampVal.toLocaleString(undefined, { maximumFractionDigits: 0 })} ppm` : '—'}<br>` +
						`Wh: ${ep.wh !== null ? `${ep.wh.toFixed(1)}%` : '—'} · Bh: ${ep.bh !== null ? ep.bh.toFixed(1) : '—'} · Ch: ${ep.ch !== null ? ep.ch.toFixed(2) : '—'}` +
						(ep.gqr !== null ? `<br>GQR: ${ep.gqr.toFixed(2)} ${ep.gqFlag === 1 ? '(OK)' : '(QC Warn)'}` : '') +
						(ep.peak.remarks ? `<br><i>${ep.peak.remarks}</i>` : '')
				);
			}

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'MUD_GAS_PEAKS',
				x: pkX,
				y: pkY,
				text: pkHover,
				xaxis: 'x10',
				yaxis: 'y',
				marker: {
					color: pkColors,
					size: 8.5,
					symbol: 'diamond',
					line: { color: '#0F172A', width: 1.25 }
				},
				hovertemplate: '%{text}<extra></extra>',
				showlegend: false
			});
		}

		return {
			traces,
			shapes,
			axisConfig: {
				range: [0, 1],
				showgrid: false,
				zeroline: false
			},
			hasContinuous,
			hasPeaks,
			presentClassCodes: Array.from(presentSet).sort((a, b) => a - b)
		};
	}

	// RATIOS MODE: Classic Haworth Wh (%) & Bh crossover on log scale [0.1 .. 1000]
	if (hasContinuous && analysis) {
		const n = analysis.depths.length;
		const step = n > 2500 ? Math.ceil(n / 2500) : 1;
		const ys: (number | null)[] = [];
		const whXs: (number | null)[] = [];
		const bhXs: (number | null)[] = [];
		for (let i = 0; i < n; i += step) {
			const d = analysis.depths[i];
			if (!Number.isFinite(d)) continue;
			const code = analysis.hcTypeFlag[i] ?? 0;
			if (code > 0) presentSet.add(code);
			ys.push(toPlotY(d));
			const w = analysis.wh[i];
			const b = analysis.bh[i];
			whXs.push(w !== null && Number.isFinite(w) && w > 0 ? w : null);
			bhXs.push(b !== null && Number.isFinite(b) && b > 0 ? b : null);
		}
		if (whXs.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GAS_WH',
				x: whXs,
				y: ys,
				xaxis: 'x10',
				yaxis: 'y',
				line: { color: '#DC2626', width: 1.5 },
				hovertemplate: '<b>Wh:</b> %{x:.2f}%<extra></extra>',
				showlegend: false
			});
		}
		if (bhXs.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GAS_BH',
				x: bhXs,
				y: ys,
				xaxis: 'x10',
				yaxis: 'y',
				line: { color: '#0D9488', width: 1.5 },
				hovertemplate: '<b>Bh:</b> %{x:.2f}<extra></extra>',
				showlegend: false
			});
		}
	}

	if (hasPeaks) {
		const whX: number[] = [];
		const whY: number[] = [];
		const whT: string[] = [];
		const bhX: number[] = [];
		const bhY: number[] = [];
		const bhT: string[] = [];
		for (const ep of evaluatedPeaks) {
			if (ep.hcTypeFlag > 0) presentSet.add(ep.hcTypeFlag);
			const y = toPlotY(ep.midDepth);
			if (ep.wh !== null && ep.wh > 0) {
				whX.push(ep.wh);
				whY.push(y);
				whT.push(`${ep.peak.name || 'Peak'} · Wh: ${ep.wh.toFixed(1)}% (${ep.hcMeta.shortLabel})`);
			}
			if (ep.bh !== null && ep.bh > 0) {
				bhX.push(ep.bh);
				bhY.push(y);
				bhT.push(`${ep.peak.name || 'Peak'} · Bh: ${ep.bh.toFixed(1)} (${ep.hcMeta.shortLabel})`);
			}
		}
		if (whX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'GAS_WH_PEAKS',
				x: whX,
				y: whY,
				text: whT,
				xaxis: 'x10',
				yaxis: 'y',
				marker: { color: '#DC2626', size: 7, symbol: 'diamond', line: { color: '#FFFFFF', width: 0.9 } },
				hovertemplate: '%{text}<extra></extra>',
				showlegend: false
			});
		}
		if (bhX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'GAS_BH_PEAKS',
				x: bhX,
				y: bhY,
				text: bhT,
				xaxis: 'x10',
				yaxis: 'y',
				marker: { color: '#0D9488', size: 7, symbol: 'diamond', line: { color: '#FFFFFF', width: 0.9 } },
				hovertemplate: '%{text}<extra></extra>',
				showlegend: false
			});
		}
	}

	// Haworth guide lines on log scale: 0.5, 17.5, 40, 100
	for (const guide of [
		{ x: 0.5, color: 'rgba(248, 113, 113, 0.55)' },
		{ x: 17.5, color: 'rgba(22, 163, 74, 0.55)' },
		{ x: 40, color: 'rgba(113, 63, 18, 0.5)' },
		{ x: 100, color: 'rgba(13, 148, 136, 0.5)' }
	]) {
		shapes.push({
			type: 'line',
			xref: 'x10',
			yref: 'paper',
			x0: guide.x,
			x1: guide.x,
			y0: 0,
			y1: 1,
			line: { color: guide.color, width: 0.9, dash: 'dot' },
			layer: 'below'
		});
	}

	return {
		traces,
		shapes,
		axisConfig: {
			type: 'log',
			range: [-1, 3], // 0.1 .. 1000
			dtick: 1,
			showgrid: true,
			gridcolor: '#E2E8F0',
			zeroline: false
		},
		hasContinuous,
		hasPeaks,
		presentClassCodes: Array.from(presentSet).sort((a, b) => a - b)
	};
}

/**
 * Look up Mud Gas Haworth diagnostics at the active cursor MD for the inspection hover box.
 */
export function lookupMudGasAtCursorDepth(
	cursorMd: number | null,
	analysis: HaworthAnalysisResult | null,
	ancillaryPeaks: MudGasPeakItem[],
	minTotalGas = 0,
	peakSnapToleranceM = 3.0
): MudGasCursorReadout | null {
	if (cursorMd === null || !Number.isFinite(cursorMd)) return null;

	// 1. Check discrete ancillary PDF peaks first (interval hit or nearest point peak within tolerance)
	const evaluated = evaluateMudGasPeaks(ancillaryPeaks || [], minTotalGas).filter(
		(ep) => ep.total !== null && ep.total > 0
	);
	let matchedPeak: EvaluatedMudGasPeak | null = null;
	let bestPeakDist = Infinity;
	for (const ep of evaluated) {
		const dTop = ep.peak.depth;
		const dBot =
			ep.peak.depth_bottom != null && Number.isFinite(Number(ep.peak.depth_bottom)) && Number(ep.peak.depth_bottom) > dTop
				? Number(ep.peak.depth_bottom)
				: null;
		if (dBot !== null && cursorMd >= dTop && cursorMd <= dBot) {
			matchedPeak = ep;
			bestPeakDist = 0;
			break;
		}
		const dist = Math.abs(cursorMd - ep.midDepth);
		if (dist <= peakSnapToleranceM && dist < bestPeakDist) {
			bestPeakDist = dist;
			matchedPeak = ep;
		}
	}

	// 2. Check nearest continuous mud-gas sample
	let logIdx = -1;
	if (analysis && analysis.detection.available && analysis.depths.length > 0) {
		let bestD = Infinity;
		for (let i = 0; i < analysis.depths.length; i++) {
			const d = analysis.depths[i];
			if (!Number.isFinite(d)) continue;
			const dist = Math.abs(d - cursorMd);
			if (dist < bestD) {
				bestD = dist;
				logIdx = i;
			}
		}
		if (bestD > 2.5) logIdx = -1;
	}

	if (matchedPeak) {
		const tg =
			matchedPeak.peak.tgas != null && Number.isFinite(matchedPeak.peak.tgas) && matchedPeak.peak.tgas > 0
				? matchedPeak.peak.tgas
				: matchedPeak.total;
		return {
			source: logIdx >= 0 ? 'both' : 'peak',
			hcTypeFlag: matchedPeak.hcTypeFlag,
			hcMeta: matchedPeak.hcMeta,
			wh: matchedPeak.wh,
			bh: matchedPeak.bh,
			ch: matchedPeak.ch,
			totalGas: tg,
			gqr: matchedPeak.gqr,
			gqFlag: matchedPeak.gqFlag,
			peakName: matchedPeak.peak.name || 'PDF Peak',
			peakRemarks: matchedPeak.peak.remarks || null
		};
	}

	if (logIdx >= 0 && analysis) {
		const code = analysis.hcTypeFlag[logIdx] ?? 0;
		const tg = rowTotalGas(analysis, logIdx);
		if (tg === null && analysis.wh[logIdx] === null) return null;
		return {
			source: 'log',
			hcTypeFlag: code,
			hcMeta: HAWORTH_CLASSES[code] ?? HAWORTH_CLASSES[0],
			wh: analysis.wh[logIdx],
			bh: analysis.bh[logIdx],
			ch: analysis.ch[logIdx],
			totalGas: tg,
			gqr: analysis.gqr[logIdx],
			gqFlag: analysis.gqFlag[logIdx],
			peakName: null,
			peakRemarks: null
		};
	}

	return null;
}
