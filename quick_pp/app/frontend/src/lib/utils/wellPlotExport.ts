/**
 * Helpers for exporting the center-pane single-well log (header + plot) as a static
 * PNG (optionally at a fixed depth scale such as 1:500) or a standalone interactive HTML file.
 *
 * The plot itself is exported through Plotly. The track-scale header is an HTML block in the
 * app, so it is snapshotted from the live DOM (cloned together with the page CSS) instead of
 * being re-implemented, which keeps the export identical to what the user sees on screen.
 */
import { depthAxisTicks, depthFromMeters, depthToMeters, type DepthUnit } from './depthUnits';

const XHTML_NS = 'http://www.w3.org/1999/xhtml';
const SVG_NS = 'http://www.w3.org/2000/svg';

export const CSS_DPI = 96;
export const CSS_PX_PER_MM = CSS_DPI / 25.4;
/** Width of the left depth track in single-depth mode (CSS px). */
export const SINGLE_DEPTH_WIDTH = 56;
/** Width of the left depth track in dual-depth (MD + TVDSS) mode (CSS px). */
export const DUAL_DEPTH_WIDTH = 116;
/** Width of the dedicated formation zone column placed between Depth and GR (CSS px). */
export const ZONE_COLUMN_WIDTH = 80;
/** Width of exported static images in CSS px (before the DPI multiplier). */
export const STATIC_EXPORT_WIDTH = 1280;
export const PLOT_MARGIN = { t: 6, r: 8, b: 8 } as const;
/** Rough header + title height used for the live size estimate in the export panel. */
export const HEADER_HEIGHT_ESTIMATE = 140;

// Browsers cap canvas sizes (Chrome: 32767 px per side, ~268M px area); stay well below.
export const MAX_CANVAS_DIM = 16000;
export const MAX_CANVAS_PIXELS = 190_000_000;

export type ExportFormat = 'png' | 'html';
export type ExportRangeMode = 'current' | 'full' | 'custom';

export interface ExportRequest {
	format: ExportFormat;
	rangeMode: ExportRangeMode;
	/** Custom top / bottom in the display unit (m or ft). Used when rangeMode === 'custom'. */
	customTop: number | null;
	customBottom: number | null;
	/** Depth scale denominator (e.g. 500 for 1:500). null = fit to the on-screen plot height. */
	scaleDenominator: number | null;
	dpi: number;
}

export interface StaticSize {
	cssWidth: number;
	/** Plot height in CSS px, including top and bottom margins. */
	plotCssHeight: number;
	totalCssHeight: number;
	pixelRatio: number;
	outWidth: number;
	outHeight: number;
	ok: boolean;
	reason?: string;
}

export function computeStaticSize(input: {
	/** Depth span in meters (plot units). */
	spanM: number;
	scaleDenominator: number | null;
	/** Plot-area height (without margins) used when scaleDenominator is null. */
	fitPlotHeightPx: number;
	dpi: number;
	headerHeightPx: number;
}): StaticSize {
	const { spanM, scaleDenominator, fitPlotHeightPx, dpi, headerHeightPx } = input;
	const plotAreaH =
		scaleDenominator && scaleDenominator > 0
			? ((spanM * 1000) / scaleDenominator) * CSS_PX_PER_MM
			: fitPlotHeightPx;
	const plotCssHeight = Math.max(50, plotAreaH + PLOT_MARGIN.t + PLOT_MARGIN.b);
	const totalCssHeight = plotCssHeight + headerHeightPx;
	const pixelRatio = dpi / CSS_DPI;
	const outWidth = Math.round(STATIC_EXPORT_WIDTH * pixelRatio);
	const outHeight = Math.round(totalCssHeight * pixelRatio);
	let ok = true;
	let reason: string | undefined;
	if (
		!Number.isFinite(outHeight) ||
		outHeight > MAX_CANVAS_DIM ||
		outWidth > MAX_CANVAS_DIM ||
		outWidth * outHeight > MAX_CANVAS_PIXELS
	) {
		ok = false;
		reason = `Image would be ${outWidth} × ${Number.isFinite(outHeight) ? outHeight : '?'} px, which exceeds what the browser can render. Use a smaller depth range, a smaller scale (larger ratio), or a lower DPI.`;
	}
	return { cssWidth: STATIC_EXPORT_WIDTH, plotCssHeight, totalCssHeight, pixelRatio, outWidth, outHeight, ok, reason };
}

// ---------------------------------------------------------------------------------------------
// Depth ticks
// ---------------------------------------------------------------------------------------------

export type DepthTickFn = (
	range: readonly [number, number],
	unit: DepthUnit
) => { tickvals: number[]; ticktext: string[] };

/** Round a positive number up to a 1-2-5 "nice" value. */
export function niceStep(target: number): number {
	if (!Number.isFinite(target) || target <= 0) return 1;
	const magnitude = 10 ** Math.floor(Math.log10(target));
	const normalized = target / magnitude;
	return (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10) * magnitude;
}

/** Major depth step (in display units) that gives roughly 20 mm between labels at the given scale. */
export function scaleDepthStep(scaleDenominator: number, unit: DepthUnit): number {
	const stepM = (20 * scaleDenominator) / 1000;
	return niceStep(depthFromMeters(stepM, unit));
}

/** Tick generator with a fixed step (display units) rather than a fixed tick count. */
export function makeStepTickFn(stepDisplay: number): DepthTickFn {
	return (range, unit) => {
		const low = depthFromMeters(Math.min(...range), unit);
		const high = depthFromMeters(Math.max(...range), unit);
		if (!Number.isFinite(low) || !Number.isFinite(high) || high <= low) {
			return { tickvals: [], ticktext: [] };
		}
		const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(stepDisplay))));
		const tickvals: number[] = [];
		const ticktext: string[] = [];
		const first = Math.ceil(low / stepDisplay);
		const last = Math.floor(high / stepDisplay);
		for (let i = first; i <= last && tickvals.length < 4000; i++) {
			const display = i * stepDisplay;
			tickvals.push(depthToMeters(display, unit));
			ticktext.push(display.toFixed(decimals));
		}
		return { tickvals, ticktext };
	};
}

/**
 * Depth axis for the interactive HTML export. Tick labels are drawn in the synced HTML gutter
 * (supporting single or dual depth + zone column), while Plotly draws the horizontal gridlines
 * from `tickvals` which are dynamically updated on `plotly_relayout`.
 */
export function buildHtmlDepthAxis(
	baseYAxis: Record<string, any>,
	viewRange: [number, number],
	_fullRange: [number, number],
	unit: DepthUnit
): Record<string, any> {
	const initial = depthAxisTicks(viewRange, unit);
	return {
		...baseYAxis,
		range: [Math.max(...viewRange), Math.min(...viewRange)],
		showticklabels: false,
		ticks: '',
		tickmode: 'array',
		tickvals: initial.tickvals,
		ticktext: initial.ticktext
	};
}

// ---------------------------------------------------------------------------------------------
// Dedicated formation zones column (bands, horizon lines, PAVA vertical de-collision)
// ---------------------------------------------------------------------------------------------

export interface PlotZoneItem {
	name: string;
	/** Top boundary depth in plot units (meters, in active index coordinates). */
	topM: number;
	/** Bottom boundary depth in plot units (meters, in active index coordinates). */
	botM: number;
	/** Translucent band fill color (matching ZONE_BAND_COLORS). */
	color: string;
	/** Hover tooltip text (full name + exact depth(s)). */
	tooltip: string;
}

export interface ZoneColumnBand {
	key: string;
	topPct: number;
	heightPct: number;
	color: string;
}

export interface ZoneColumnLabel {
	key: string;
	name: string;
	tooltip: string;
	/** Exact horizon top position in % from the top of the plot (0..100). */
	topPct: number;
	/** De-collided label center position in % from the top of the plot (0..100). */
	labelPct: number;
	/** True when shifted away from topPct enough to warrant a diagonal leader line. */
	shifted: boolean;
	/** True when pinned at the top of the viewport to identify an enclosing zone starting above viewMin. */
	pinned?: boolean;
}

export interface ZoneColumnLayout {
	bands: ZoneColumnBand[];
	/** Exact horizon positions in % (0..100) for all tops inside [viewMin, viewMax]. */
	lines: number[];
	labels: ZoneColumnLabel[];
}

export function truncateZoneName(name: string, maxChars = 12): string {
	const trimmed = name.trim();
	if (trimmed.length <= maxChars) return trimmed;
	return trimmed.slice(0, Math.max(1, maxChars - 1)) + '…';
}

/**
 * Compute clipped zone bands, exact horizon lines, and de-collided zone labels for a
 * vertical plot viewport of `plotHeightPx` CSS pixels.
 *
 * Uses Pool Adjacent Violators (PAVA) 1D isotonic regression to separate tight clusters
 * symmetrically around their true depths while guaranteeing minimum vertical clearance.
 */
export function computeZoneColumnLayout(
	zones: readonly PlotZoneItem[],
	range: readonly [number, number],
	plotHeightPx: number,
	opts?: { minGapPx?: number; padPx?: number }
): ZoneColumnLayout {
	const empty: ZoneColumnLayout = { bands: [], lines: [], labels: [] };
	if (!zones.length) return empty;
	const [d0, d1] = range;
	if (!Number.isFinite(d0) || !Number.isFinite(d1) || d0 === d1) return empty;
	const viewMin = Math.min(d0, d1);
	const viewMax = Math.max(d0, d1);
	const span = viewMax - viewMin;
	if (span <= 0) return empty;

	const heightPx = Math.max(40, Number.isFinite(plotHeightPx) ? plotHeightPx : 600);
	const minGapPx = opts?.minGapPx ?? 12;
	const padPx = Math.min(opts?.padPx ?? 7, heightPx * 0.2);

	const bands: ZoneColumnBand[] = [];
	const lines: number[] = [];
	const candidates: { idx: number; zone: PlotZoneItem; topPct: number; topPx: number }[] = [];
	let enclosingZone: { idx: number; zone: PlotZoneItem } | null = null;

	for (let i = 0; i < zones.length; i++) {
		const z = zones[i];
		if (!Number.isFinite(z.topM)) continue;
		const botM = Number.isFinite(z.botM) && z.botM >= z.topM ? z.botM : z.topM;

		if (botM > viewMin && z.topM < viewMax) {
			const cTop = Math.max(z.topM, viewMin);
			const cBot = Math.min(botM, viewMax);
			const topPct = ((cTop - viewMin) / span) * 100;
			const heightPct = ((cBot - cTop) / span) * 100;
			if (heightPct > 0) {
				bands.push({ key: `zband_${i}_${z.topM}`, topPct, heightPct, color: z.color });
			}
		}

		if (z.topM < viewMin && botM > viewMin) {
			enclosingZone = { idx: i, zone: z };
		}

		if (z.topM >= viewMin && z.topM <= viewMax) {
			const topPct = ((z.topM - viewMin) / span) * 100;
			lines.push(topPct);
			candidates.push({
				idx: i,
				zone: z,
				topPct,
				topPx: (topPct / 100) * heightPx
			});
		}
	}

	candidates.sort((a, b) => a.topPx - b.topPx);

	const usableH = Math.max(0, heightPx - 2 * padPx);
	const maxLabels = Math.max(1, Math.floor(usableH / minGapPx) + 1);
	let chosen = candidates;
	if (candidates.length > maxLabels) {
		const picked: typeof candidates = [];
		const used = new Set<number>();
		for (let k = 0; k < maxLabels; k++) {
			const ci =
				maxLabels === 1
					? 0
					: Math.round((k * (candidates.length - 1)) / (maxLabels - 1));
			if (!used.has(ci)) {
				used.add(ci);
				picked.push(candidates[ci]);
			}
		}
		chosen = picked;
	}

	const labels: ZoneColumnLabel[] = [];
	const placedPx: number[] = [];

	if (chosen.length > 0) {
		// Pool Adjacent Violators Algorithm (PAVA) on shifted targets z_k = topPx_k - k * minGapPx
		const blocks: { sum: number; count: number; start: number; end: number }[] = [];
		for (let k = 0; k < chosen.length; k++) {
			blocks.push({
				sum: chosen[k].topPx - k * minGapPx,
				count: 1,
				start: k,
				end: k
			});
			while (blocks.length >= 2) {
				const b = blocks[blocks.length - 1];
				const a = blocks[blocks.length - 2];
				if (a.sum / a.count > b.sum / b.count) {
					a.sum += b.sum;
					a.count += b.count;
					a.end = b.end;
					blocks.pop();
				} else {
					break;
				}
			}
		}

		for (const blk of blocks) {
			const mean = blk.sum / blk.count;
			for (let k = blk.start; k <= blk.end; k++) {
				placedPx[k] = mean + k * minGapPx;
			}
		}

		// Clamp into [padPx, heightPx - padPx] while maintaining >= minGapPx spacing
		if (placedPx[0] < padPx) placedPx[0] = padPx;
		for (let k = 1; k < placedPx.length; k++) {
			if (placedPx[k] < placedPx[k - 1] + minGapPx) {
				placedPx[k] = placedPx[k - 1] + minGapPx;
			}
		}
		const maxY = heightPx - padPx;
		if (placedPx[placedPx.length - 1] > maxY) {
			placedPx[placedPx.length - 1] = maxY;
			for (let k = placedPx.length - 2; k >= 0; k--) {
				if (placedPx[k] > placedPx[k + 1] - minGapPx) {
					placedPx[k] = placedPx[k + 1] - minGapPx;
				}
			}
		}
		for (let k = 0; k < placedPx.length; k++) {
			placedPx[k] = Math.max(padPx, Math.min(maxY, placedPx[k]));
		}

		for (let k = 0; k < chosen.length; k++) {
			const c = chosen[k];
			const yPx = placedPx[k];
			labels.push({
				key: `zlbl_${c.idx}_${c.zone.topM}`,
				name: c.zone.name,
				tooltip: c.zone.tooltip,
				topPct: c.topPct,
				labelPct: (yPx / heightPx) * 100,
				shifted: Math.abs(yPx - c.topPx) > 1.5
			});
		}
	}

	// If zoomed inside a zone (its top is above viewMin), show a subtle pinned header when space permits
	if (
		enclosingZone &&
		(placedPx.length === 0 || placedPx[0] >= padPx + minGapPx + 4)
	) {
		labels.unshift({
			key: `zpin_${enclosingZone.idx}_${enclosingZone.zone.topM}`,
			name: enclosingZone.zone.name,
			tooltip: enclosingZone.zone.tooltip,
			topPct: 0,
			labelPct: (padPx / heightPx) * 100,
			shifted: false,
			pinned: true
		});
	}

	return { bands, lines, labels };
}

/**
 * Downsample a sorted MD -> TVDSS polyline using iterative Douglas-Peucker so standalone
 * HTML exports stay tiny while keeping sub-centimeter TVDSS accuracy for deviated wells.
 */
export function simplifyDepthPairs(
	byMd: readonly { md: number; tvdss: number }[],
	toleranceM = 0.01
): [number, number][] {
	const n = byMd.length;
	if (n === 0) return [];
	if (n <= 2) {
		return byMd.map((p) => [Number(p.md.toFixed(3)), Number(p.tvdss.toFixed(3))]);
	}

	const keep = new Uint8Array(n);
	keep[0] = 1;
	keep[n - 1] = 1;
	const stack: [number, number][] = [[0, n - 1]];

	while (stack.length > 0) {
		const [start, end] = stack.pop()!;
		if (end - start <= 1) continue;
		const p0 = byMd[start];
		const p1 = byMd[end];
		const dMd = p1.md - p0.md;
		let maxErr = -1;
		let maxIdx = -1;

		for (let i = start + 1; i < end; i++) {
			const p = byMd[i];
			const interp =
				Math.abs(dMd) > 1e-6
					? p0.tvdss + ((p.md - p0.md) / dMd) * (p1.tvdss - p0.tvdss)
					: p0.tvdss;
			const err = Math.abs(p.tvdss - interp);
			if (err > maxErr) {
				maxErr = err;
				maxIdx = i;
			}
		}

		if (maxErr > toleranceM && maxIdx > start && maxIdx < end) {
			keep[maxIdx] = 1;
			stack.push([start, maxIdx], [maxIdx, end]);
		}
	}

	const result: [number, number][] = [];
	for (let i = 0; i < n; i++) {
		if (keep[i]) {
			result.push([Number(byMd[i].md.toFixed(3)), Number(byMd[i].tvdss.toFixed(3))]);
		}
	}
	return result;
}

// ---------------------------------------------------------------------------------------------
// Depth & Zones gutter (HTML overlay in the app) re-drawn as Plotly shapes / annotations for PNG
// ---------------------------------------------------------------------------------------------

export interface GutterTickLike {
	text: string;
	pct: number;
}

export interface GutterTickSet {
	primary: GutterTickLike[];
	primaryMinor: number[];
	secondary: GutterTickLike[];
}

export function buildGutterDecor(
	ticks: GutterTickSet,
	dual: boolean,
	depthTrackWidth: number,
	zoneLayout?: ZoneColumnLayout | null,
	zoneTrackWidth = 0
): { shapes: any[]; annotations: any[] } {
	const shapes: any[] = [];
	const annotations: any[] = [];
	const totalWidth = depthTrackWidth + zoneTrackWidth;
	// Right edge of the depth track in pixel coordinates relative to paper x=0 (left edge of Track 1)
	const depthRight = -zoneTrackWidth;
	const depthLeft = -totalWidth;

	// pct is measured from the top of the plot area; paper y = 1 at the top.
	const yOf = (pct: number) => 1 - pct / 100;
	const font = { family: 'JetBrains Mono, monospace', size: 9 };
	const line = (
		x0: number,
		x1: number,
		pct0: number,
		color: string,
		width = 1,
		dash: string = 'solid',
		pct1 = pct0
	) => ({
		type: 'line',
		xref: 'paper',
		yref: 'paper',
		xsizemode: 'pixel',
		xanchor: 0,
		x0,
		x1,
		y0: yOf(pct0),
		y1: yOf(pct1),
		line: { color, width, dash },
		layer: 'above'
	});

	// Gutter white backdrop covering depth + optional zones column
	shapes.push({
		type: 'rect',
		xref: 'paper',
		yref: 'paper',
		xsizemode: 'pixel',
		xanchor: 0,
		x0: depthLeft,
		x1: 0,
		y0: 0,
		y1: 1,
		fillcolor: '#FFFFFF',
		line: { width: 0 },
		layer: 'below'
	});

	// Right-hand edge of the entire gutter (border against Track 1 / GR)
	shapes.push({
		type: 'line',
		xref: 'paper',
		yref: 'paper',
		x0: 0,
		x1: 0,
		y0: 0,
		y1: 1,
		line: { color: '#CBD5E1', width: 1 },
		layer: 'above'
	});

	if (dual) {
		const half = depthTrackWidth / 2;
		const midX = depthLeft + half;
		// Subtle sky-blue tint on the secondary depth column (matching live UI)
		shapes.push({
			type: 'rect',
			xref: 'paper',
			yref: 'paper',
			xsizemode: 'pixel',
			xanchor: 0,
			x0: midX,
			x1: depthRight,
			y0: 0,
			y1: 1,
			fillcolor: 'rgba(240, 249, 255, 0.5)',
			line: { width: 0 },
			layer: 'below'
		});
		shapes.push({
			type: 'line',
			xref: 'paper',
			yref: 'paper',
			xsizemode: 'pixel',
			xanchor: 0,
			x0: midX,
			x1: midX,
			y0: 0,
			y1: 1,
			line: { color: '#E2E8F0', width: 1 },
			layer: 'above'
		});
		for (const t of ticks.primary) {
			shapes.push(line(midX - 8, midX, t.pct, '#94A3B8'));
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(t.pct),
				xanchor: 'left',
				yanchor: 'middle',
				xshift: depthLeft + 4,
				text: t.text,
				showarrow: false,
				font: { ...font, color: '#1e293b' }
			});
		}
		for (const pct of ticks.primaryMinor) shapes.push(line(midX - 4, midX, pct, '#CBD5E1'));
		for (const t of ticks.secondary) {
			shapes.push(line(midX, midX + 8, t.pct, '#38BDF8'));
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(t.pct),
				xanchor: 'right',
				yanchor: 'middle',
				xshift: depthRight - 3,
				text: t.text,
				showarrow: false,
				font: { ...font, color: '#0c4a6e' }
			});
		}
	} else {
		for (const t of ticks.primary) {
			shapes.push(line(depthRight - 9, depthRight, t.pct, '#94A3B8'));
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(t.pct),
				xanchor: 'right',
				yanchor: 'middle',
				xshift: depthRight - 11,
				text: t.text,
				showarrow: false,
				font: { ...font, color: '#1e293b' }
			});
		}
		for (const pct of ticks.primaryMinor) {
			shapes.push(line(depthRight - 5, depthRight, pct, '#CBD5E1'));
		}
	}

	// Dedicated formation zones column (between Depth and GR)
	if (zoneTrackWidth > 0 && zoneLayout) {
		// Divider between Depth and Zones
		shapes.push({
			type: 'line',
			xref: 'paper',
			yref: 'paper',
			xsizemode: 'pixel',
			xanchor: 0,
			x0: depthRight,
			x1: depthRight,
			y0: 0,
			y1: 1,
			line: { color: '#CBD5E1', width: 1 },
			layer: 'above'
		});

		// Clipped colored zone bands inside the zone column
		for (const b of zoneLayout.bands) {
			shapes.push({
				type: 'rect',
				xref: 'paper',
				yref: 'paper',
				xsizemode: 'pixel',
				xanchor: 0,
				x0: depthRight,
				x1: 0,
				y0: yOf(b.topPct + b.heightPct),
				y1: yOf(b.topPct),
				fillcolor: b.color,
				line: { width: 0 },
				layer: 'below'
			});
		}

		// Dashed blue horizon lines matching the track top lines
		for (const pct of zoneLayout.lines) {
			shapes.push(line(depthRight, 0, pct, 'rgba(37, 99, 235, 0.72)', 1, 'dash'));
		}

		// De-collided zone name labels + crisp ticks / leader lines to exact top depth
		for (const lbl of zoneLayout.labels) {
			if (!lbl.pinned) {
				if (lbl.shifted) {
					shapes.push(
						line(-9, 0, lbl.labelPct, 'rgba(37, 99, 235, 0.75)', 0.9, 'solid', lbl.topPct)
					);
				} else {
					shapes.push(line(-5, 0, lbl.topPct, 'rgba(37, 99, 235, 0.9)', 1.2));
				}
			}
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(lbl.labelPct),
				xanchor: 'left',
				yanchor: 'middle',
				xshift: depthRight + 4,
				text: truncateZoneName(lbl.name, 12),
				showarrow: false,
				font: {
					family: 'JetBrains Mono, monospace',
					size: 8.5,
					color: lbl.pinned ? '#475569' : '#1E3A8A'
				},
				bgcolor: 'rgba(255, 255, 255, 0.78)',
				borderwidth: 0,
				borderpad: 0.5
			});
		}
	}

	return { shapes, annotations };
}

// ---------------------------------------------------------------------------------------------
// Header snapshot (DOM -> image / HTML)
// ---------------------------------------------------------------------------------------------

export function collectPageCss(): string {
	let css = '';
	for (const sheet of Array.from(document.styleSheets)) {
		let rules: CSSRuleList;
		try {
			rules = sheet.cssRules;
		} catch {
			continue; // cross-origin stylesheet
		}
		for (const rule of Array.from(rules)) {
			if (rule.constructor.name === 'CSSFontFaceRule') continue;
			css += rule.cssText + '\n';
		}
	}
	return css;
}

export interface ExportTitle {
	/** Project name, shown as a small caption above the well name. */
	project?: string;
	/** Well name. */
	main: string;
	/** Labelled facts shown under the well name, e.g. Interval, Scale. */
	fields: { label: string; value: string }[];
	/** Name of the user who exported the plot. */
	exportedBy?: string;
	/** Local date/time text for the export remark. */
	exportedAt: string;
	version?: string;
	/** Small data-URL logo; omitted if it could not be loaded. */
	logoSrc?: string;
}

const TITLE_FONT = 'system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif';

function makeTitleBar(title: ExportTitle): HTMLElement {
	const bar = document.createElement('div');
	bar.style.cssText =
		'display:flex;align-items:center;justify-content:space-between;gap:16px;' +
		'padding:10px 14px 9px;background:#fff;color:#0f172a;box-sizing:border-box;' +
		`border-top:3px solid #0f172a;border-bottom:1px solid #cbd5e1;font-family:${TITLE_FONT};`;

	// Left: well name and key facts
	const left = document.createElement('div');
	left.style.cssText = 'min-width:0;';
	if (title.project) {
		const project = document.createElement('div');
		project.textContent = title.project;
		project.style.cssText =
			'font-size:9px;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;' +
			'color:#64748b;line-height:1.2;margin-bottom:2px;';
		left.appendChild(project);
	}
	const main = document.createElement('div');
	main.textContent = title.main;
	main.style.cssText = 'font-size:18px;font-weight:700;line-height:1.15;letter-spacing:-0.01em;';
	left.appendChild(main);
	const fields = document.createElement('div');
	fields.style.cssText = 'margin-top:5px;display:flex;flex-wrap:wrap;align-items:flex-start;gap:4px 18px;';
	for (const f of title.fields) {
		const item = document.createElement('div');
		const label = document.createElement('div');
		label.textContent = f.label;
		label.style.cssText =
			'font-size:8px;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;' +
			'color:#94a3b8;line-height:1.2;';
		const value = document.createElement('div');
		value.textContent = f.value;
		value.style.cssText =
			'font-size:11px;font-weight:600;color:#334155;line-height:1.3;font-variant-numeric:tabular-nums;';
		item.append(label, value);
		fields.appendChild(item);
	}
	left.appendChild(fields);

	// Right: brand, version and export remark
	const right = document.createElement('div');
	right.style.cssText = 'display:flex;align-items:center;gap:8px;flex-shrink:0;';
	if (title.logoSrc) {
		const img = document.createElement('img');
		img.src = title.logoSrc;
		img.alt = 'quick_pp';
		img.style.cssText = 'width:28px;height:28px;object-fit:contain;display:block;';
		right.appendChild(img);
	}
	const brand = document.createElement('div');
	brand.style.cssText = 'text-align:left;line-height:1.2;';
	const nameRow = document.createElement('div');
	nameRow.style.cssText = 'display:flex;align-items:center;gap:6px;';
	const name = document.createElement('span');
	name.textContent = 'quick_pp';
	name.style.cssText = 'font-size:13px;font-weight:700;letter-spacing:-0.01em;';
	nameRow.appendChild(name);
	if (title.version) {
		const chip = document.createElement('span');
		chip.textContent = `v${title.version}`;
		chip.style.cssText =
			'font-size:9px;font-weight:600;color:#475569;border:1px solid #cbd5e1;border-radius:3px;' +
			'padding:0 4px;line-height:1.5;font-variant-numeric:tabular-nums;';
		nameRow.appendChild(chip);
	}
	const remark = document.createElement('div');
	remark.textContent = title.exportedBy
		? `Exported by ${title.exportedBy} · ${title.exportedAt}`
		: `Exported ${title.exportedAt}`;
	remark.style.cssText = 'margin-top:2px;font-size:9.5px;color:#64748b;white-space:nowrap;';
	brand.append(nameRow, remark);
	right.appendChild(brand);

	bar.append(left, right);
	return bar;
}

/** Load an image URL, downscale it, and return a PNG data URL (undefined on any failure). */
export async function logoToDataUrl(src: string, maxPx = 96): Promise<string | undefined> {
	try {
		const img = new Image();
		img.decoding = 'async';
		const loaded = new Promise<void>((resolve, reject) => {
			img.onload = () => resolve();
			img.onerror = () => reject(new Error('logo load failed'));
		});
		img.src = src;
		await loaded;
		const scale = Math.min(1, maxPx / Math.max(img.naturalWidth, img.naturalHeight));
		const canvas = document.createElement('canvas');
		canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
		canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
		const ctx = canvas.getContext('2d');
		if (!ctx) return undefined;
		ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
		return canvas.toDataURL('image/png');
	} catch {
		return undefined;
	}
}

/** Clone the live header and re-pad it so it lines up with an export layout of the given margins. */
export function buildExportHeaderBlock(opts: {
	headerEl: HTMLElement;
	width: number;
	gutterWidth: number;
	rightPad: number;
	/** Optional legacy flag to drop the secondary depth column (defaults to false). */
	collapseDual?: boolean;
	title: ExportTitle;
}): HTMLElement {
	const { headerEl, width, gutterWidth, rightPad, collapseDual = false, title } = opts;
	const block = document.createElement('div');
	block.style.cssText = `width:${width}px;background:#fff;box-sizing:border-box;`;
	const clone = headerEl.cloneNode(true) as HTMLElement;
	clone.style.paddingLeft = `${gutterWidth}px`;
	clone.style.paddingRight = `${rightPad}px`;
	const gutterCell = clone.firstElementChild as HTMLElement | null;
	if (gutterCell) {
		gutterCell.style.width = `${gutterWidth}px`;
		if (collapseDual) {
			const depthContainer =
				(gutterCell.firstElementChild as HTMLElement | null)?.children.length === 2
					? (gutterCell.firstElementChild as HTMLElement)
					: gutterCell;
			if (depthContainer.children.length === 2) {
				const [first, second] = Array.from(depthContainer.children) as HTMLElement[];
				second.remove();
				first.classList.remove('w-1/2');
				first.style.width = '100%';
			}
		}
	}
	block.append(makeTitleBar(title), clone);
	return block;
}

/** Measure a block using the live page CSS. */
export function measureBlock(block: HTMLElement, width: number): number {
	const host = document.createElement('div');
	host.style.cssText = `position:fixed;left:-100000px;top:0;width:${width}px;visibility:hidden;`;
	host.appendChild(block);
	document.body.appendChild(host);
	const height = Math.ceil(block.getBoundingClientRect().height);
	host.removeChild(block);
	document.body.removeChild(host);
	return height;
}

/** Rasterizable image of an HTML block (SVG foreignObject carrying the page CSS). */
export async function blockToImage(
	block: HTMLElement,
	width: number,
	height: number,
	css: string
): Promise<HTMLImageElement> {
	const root = document.createElementNS(XHTML_NS, 'div') as HTMLElement;
	root.setAttribute('xmlns', XHTML_NS);
	root.style.cssText = `width:${width}px;height:${height}px;background:#fff;`;
	const style = document.createElementNS(XHTML_NS, 'style');
	style.textContent = css;
	root.append(style, block);
	const xml = new XMLSerializer().serializeToString(root);
	const svg =
		`<svg xmlns="${SVG_NS}" width="${width}" height="${height}">` +
		`<foreignObject x="0" y="0" width="100%" height="100%">${xml}</foreignObject></svg>`;
	const img = new Image();
	img.decoding = 'sync';
	const loaded = new Promise<void>((resolve, reject) => {
		img.onload = () => resolve();
		img.onerror = () => reject(new Error('Failed to render the plot header to an image'));
	});
	img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg);
	await loaded;
	return img;
}

function loadImage(src: string): Promise<HTMLImageElement> {
	return new Promise((resolve, reject) => {
		const img = new Image();
		img.onload = () => resolve(img);
		img.onerror = () => reject(new Error('Failed to load the rendered plot image'));
		img.src = src;
	});
}

/** Stack header image on top of the Plotly PNG and return a PNG blob. */
export async function composeStaticPng(opts: {
	headerImg: HTMLImageElement;
	headerHeight: number;
	plotDataUrl: string;
	cssWidth: number;
	plotCssHeight: number;
	pixelRatio: number;
}): Promise<Blob> {
	const { headerImg, headerHeight, plotDataUrl, cssWidth, plotCssHeight, pixelRatio } = opts;
	const canvas = document.createElement('canvas');
	canvas.width = Math.round(cssWidth * pixelRatio);
	canvas.height = Math.round((headerHeight + plotCssHeight) * pixelRatio);
	const ctx = canvas.getContext('2d');
	if (!ctx) throw new Error('Canvas 2D context unavailable');
	ctx.fillStyle = '#FFFFFF';
	ctx.fillRect(0, 0, canvas.width, canvas.height);
	ctx.drawImage(headerImg, 0, 0, canvas.width, Math.round(headerHeight * pixelRatio));
	const plotImg = await loadImage(plotDataUrl);
	ctx.drawImage(
		plotImg,
		0,
		Math.round(headerHeight * pixelRatio),
		canvas.width,
		Math.round(plotCssHeight * pixelRatio)
	);
	return await new Promise<Blob>((resolve, reject) => {
		canvas.toBlob(
			(b) => (b ? resolve(b) : reject(new Error('Failed to encode PNG'))),
			'image/png'
		);
	});
}

// ---------------------------------------------------------------------------------------------
// Interactive HTML
// ---------------------------------------------------------------------------------------------

function safeJson(value: unknown): string {
	return JSON.stringify(value)
		.replace(/</g, '\\u003c')
		.replace(/\u2028/g, '\\u2028')
		.replace(/\u2029/g, '\\u2029');
}

function escapeHtml(s: string): string {
	return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export interface InteractiveGutterConfig {
	unit: DepthUnit;
	effectiveDepthIndex: 'MD' | 'TVDSS';
	showDualDepth: boolean;
	depthTrackWidth: number;
	zoneTrackWidth: number;
	/** Simplified monotonic [md, tvdss] pairs in meters (used when showDualDepth is true). */
	mdTvdssPairs: [number, number][];
	/** Formation zones sorted by plot depth (meters, in active index coordinates). */
	zones: PlotZoneItem[];
}

export function buildInteractiveHtml(opts: {
	title: string;
	css: string;
	headerBlock: HTMLElement;
	width: number;
	height: number;
	plotlySource: string;
	data: unknown[];
	layout: Record<string, any>;
	imageFilename: string;
	gutter?: InteractiveGutterConfig;
}): string {
	const {
		title,
		css,
		headerBlock,
		width,
		height,
		plotlySource,
		data,
		layout,
		imageFilename,
		gutter
	} = opts;
	const figure = safeJson({ data, layout });
	const gutterJson = safeJson(
		gutter ?? {
			unit: 'm',
			effectiveDepthIndex: 'MD',
			showDualDepth: false,
			depthTrackWidth: SINGLE_DEPTH_WIDTH,
			zoneTrackWidth: 0,
			mdTvdssPairs: [],
			zones: []
		}
	);
	const gutterWidth = gutter
		? gutter.depthTrackWidth + gutter.zoneTrackWidth
		: SINGLE_DEPTH_WIDTH;
	const plotly = plotlySource.replace(/<\/script/gi, '<\\/script');
	return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>${css}</style>
<style>
html, body { margin: 0; background: #f1f5f9; }
#qpp-wrap { width: ${width}px; margin: 0 auto; background: #fff; box-shadow: 0 0 0 1px #cbd5e1; }
#qpp-stage { position: relative; width: ${width}px; height: ${height}px; }
#qpp-plot { width: ${width}px; height: ${height}px; }
#qpp-gutter {
  position: absolute;
  top: ${PLOT_MARGIN.t}px;
  bottom: ${PLOT_MARGIN.b}px;
  left: 0;
  width: ${gutterWidth}px;
  overflow: hidden;
  border-right: 1px solid #cbd5e1;
  background: #ffffff;
  pointer-events: none;
  user-select: none;
  box-sizing: border-box;
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
#qpp-gutter .qpp-col { position: absolute; top: 0; bottom: 0; box-sizing: border-box; }
#qpp-gutter .qpp-tick {
  position: absolute; left: 0; right: 0;
  transform: translateY(-50%);
  display: flex; align-items: center; justify-content: space-between;
  font-size: 8.5px; font-weight: 500; line-height: 1;
}
#qpp-gutter .qpp-minor {
  position: absolute; right: 0; height: 1px;
  transform: translateY(-50%);
  background: #cbd5e1;
}
#qpp-gutter .qpp-zlabel {
  position: absolute; left: 3px; right: 9px;
  transform: translateY(-50%);
  font-size: 8.5px; font-weight: 600; line-height: 1.05;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  padding: 0 2px; border-radius: 2px;
  background: rgba(255, 255, 255, 0.8);
  pointer-events: auto;
  cursor: default;
}
</style>
</head>
<body>
<div id="qpp-wrap">
${headerBlock.outerHTML}
<div id="qpp-stage">
<div id="qpp-plot"></div>
<div id="qpp-gutter"></div>
</div>
</div>
<script>${plotly}</script>
<script>
(function () {
  var fig = ${figure};
  var cfg = ${gutterJson};
  var METERS_PER_FOOT = 0.3048;

  function toDisplay(m) { return cfg.unit === 'ft' ? m / METERS_PER_FOOT : m; }
  function toMeters(v) { return cfg.unit === 'ft' ? v * METERS_PER_FOOT : v; }

  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function depthAxisTicks(r0, r1) {
    var low = toDisplay(Math.min(r0, r1));
    var high = toDisplay(Math.max(r0, r1));
    var span = high - low;
    if (!isFinite(span) || span <= 0) return { tickvals: [], ticktext: [] };
    var rawStep = span / 7;
    var mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    var norm = rawStep / mag;
    var step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
    var dec = Math.max(0, Math.min(10, -Math.floor(Math.log10(step))));
    var vals = [], txt = [];
    var first = Math.ceil(low / step);
    var last = Math.floor(high / step);
    for (var i = first; i <= last && vals.length < 20; i++) {
      var d = i * step;
      vals.push(toMeters(d));
      txt.push(d.toFixed(dec));
    }
    return { tickvals: vals, ticktext: txt };
  }

  var byMd = cfg.mdTvdssPairs || [];
  var byTvdss = byMd.slice().sort(function (a, b) { return a[1] - b[1]; });

  function interpPair(arr, xIdx, yIdx, x) {
    var n = arr.length;
    if (!isFinite(x) || n === 0) return x;
    if (n === 1) return x + (arr[0][yIdx] - arr[0][xIdx]);
    if (x <= arr[0][xIdx]) {
      var dx0 = arr[1][xIdx] - arr[0][xIdx];
      var s0 = Math.abs(dx0) > 1e-4 ? (arr[1][yIdx] - arr[0][yIdx]) / dx0 : 1;
      return arr[0][yIdx] + (x - arr[0][xIdx]) * s0;
    }
    var last = n - 1;
    if (x >= arr[last][xIdx]) {
      var dx1 = arr[last][xIdx] - arr[last - 1][xIdx];
      var s1 = Math.abs(dx1) > 1e-4 ? (arr[last][yIdx] - arr[last - 1][yIdx]) / dx1 : 1;
      return arr[last][yIdx] + (x - arr[last][xIdx]) * s1;
    }
    var lo = 0, hi = last;
    while (lo <= hi) {
      var mid = (lo + hi) >> 1;
      if (arr[mid][xIdx] < x) lo = mid + 1; else hi = mid - 1;
    }
    var i0 = Math.max(0, lo - 1);
    var i1 = Math.min(last, i0 + 1);
    var dx = arr[i1][xIdx] - arr[i0][xIdx];
    var frac = Math.abs(dx) > 1e-4 ? (x - arr[i0][xIdx]) / dx : 0;
    return arr[i0][yIdx] + frac * (arr[i1][yIdx] - arr[i0][yIdx]);
  }

  function mdToTvdss(md) { return interpPair(byMd, 0, 1, md); }
  function tvdssToMd(tv) { return interpPair(byTvdss, 1, 0, tv); }

  function computeZones(viewMin, viewMax, heightPx) {
    var zones = cfg.zones || [];
    var span = viewMax - viewMin;
    if (!zones.length || span <= 0) return { bands: [], lines: [], labels: [] };
    var h = Math.max(40, heightPx);
    var minGap = 12, pad = Math.min(7, h * 0.2);
    var bands = [], lines = [], cands = [], enc = null;
    for (var i = 0; i < zones.length; i++) {
      var z = zones[i];
      var bot = isFinite(z.botM) && z.botM >= z.topM ? z.botM : z.topM;
      if (bot > viewMin && z.topM < viewMax) {
        var cT = Math.max(z.topM, viewMin), cB = Math.min(bot, viewMax);
        var hp = ((cB - cT) / span) * 100;
        if (hp > 0) bands.push({ topPct: ((cT - viewMin) / span) * 100, heightPct: hp, color: z.color });
      }
      if (z.topM < viewMin && bot > viewMin) enc = z;
      if (z.topM >= viewMin && z.topM <= viewMax) {
        var tp = ((z.topM - viewMin) / span) * 100;
        lines.push(tp);
        cands.push({ zone: z, topPct: tp, topPx: (tp / 100) * h });
      }
    }
    cands.sort(function (a, b) { return a.topPx - b.topPx; });
    var maxL = Math.max(1, Math.floor(Math.max(0, h - 2 * pad) / minGap) + 1);
    var chosen = cands;
    if (cands.length > maxL) {
      chosen = [];
      var used = {};
      for (var k = 0; k < maxL; k++) {
        var ci = maxL === 1 ? 0 : Math.round((k * (cands.length - 1)) / (maxL - 1));
        if (!used[ci]) { used[ci] = 1; chosen.push(cands[ci]); }
      }
    }
    var labels = [], placed = [];
    if (chosen.length) {
      var blks = [];
      for (var k = 0; k < chosen.length; k++) {
        blks.push({ sum: chosen[k].topPx - k * minGap, count: 1, start: k, end: k });
        while (blks.length >= 2) {
          var b = blks[blks.length - 1], a = blks[blks.length - 2];
          if (a.sum / a.count > b.sum / b.count) {
            a.sum += b.sum; a.count += b.count; a.end = b.end; blks.pop();
          } else break;
        }
      }
      for (var bi = 0; bi < blks.length; bi++) {
        var mean = blks[bi].sum / blks[bi].count;
        for (var k = blks[bi].start; k <= blks[bi].end; k++) placed[k] = mean + k * minGap;
      }
      if (placed[0] < pad) placed[0] = pad;
      for (var k = 1; k < placed.length; k++) {
        if (placed[k] < placed[k - 1] + minGap) placed[k] = placed[k - 1] + minGap;
      }
      var maxY = h - pad;
      if (placed[placed.length - 1] > maxY) {
        placed[placed.length - 1] = maxY;
        for (var k = placed.length - 2; k >= 0; k--) {
          if (placed[k] > placed[k + 1] - minGap) placed[k] = placed[k + 1] - minGap;
        }
      }
      for (var k = 0; k < chosen.length; k++) {
        var yp = Math.max(pad, Math.min(maxY, placed[k]));
        placed[k] = yp;
        labels.push({
          name: chosen[k].zone.name,
          tooltip: chosen[k].zone.tooltip,
          topPct: chosen[k].topPct,
          labelPct: (yp / h) * 100,
          shifted: Math.abs(yp - chosen[k].topPx) > 1.5,
          pinned: false
        });
      }
    }
    if (enc && (placed.length === 0 || placed[0] >= pad + minGap + 4)) {
      labels.unshift({
        name: enc.name,
        tooltip: enc.tooltip,
        topPct: 0,
        labelPct: (pad / h) * 100,
        shifted: false,
        pinned: true
      });
    }
    return { bands: bands, lines: lines, labels: labels };
  }

  var gutterEl = document.getElementById('qpp-gutter');
  var plotEl = document.getElementById('qpp-plot');
  var syncingAxis = false;
  var rafId = 0;

  function renderGutter(range, syncGrid) {
    if (!gutterEl || !range || range.length < 2) return;
    var viewMin = Math.min(range[0], range[1]);
    var viewMax = Math.max(range[0], range[1]);
    var span = viewMax - viewMin;
    if (!isFinite(span) || span <= 0) return;

    var size = plotEl._fullLayout && plotEl._fullLayout._size;
    var plotH = (size && size.h) || (${height} - ${PLOT_MARGIN.t + PLOT_MARGIN.b});
    var primAxis = depthAxisTicks(viewMin, viewMax);

    var primHtml = '';
    for (var i = 0; i < primAxis.tickvals.length; i++) {
      var r = (primAxis.tickvals[i] - viewMin) / span;
      if (r >= -0.01 && r <= 1.01) {
        var pct = Math.max(0, Math.min(100, r * 100));
        if (cfg.showDualDepth) {
          primHtml += '<div class="qpp-tick" style="top:' + pct + '%;padding:0 2px 0 4px;color:#1e293b;">' +
            '<span>' + esc(primAxis.ticktext[i]) + '</span>' +
            '<span style="width:8px;height:1px;background:#94a3b8;flex-shrink:0;"></span></div>';
        } else {
          primHtml += '<div class="qpp-tick" style="top:' + pct + '%;padding:0 4px 0 6px;color:#1e293b;">' +
            '<span>' + esc(primAxis.ticktext[i]) + '</span>' +
            '<span style="width:9px;height:1px;background:#94a3b8;flex-shrink:0;"></span></div>';
        }
      }
    }
    if (primAxis.tickvals.length >= 2) {
      var stepM = Math.abs(primAxis.tickvals[1] - primAxis.tickvals[0]);
      var subM = stepM / 5;
      var sV = primAxis.tickvals[0] - stepM;
      var eV = primAxis.tickvals[primAxis.tickvals.length - 1] + stepM;
      for (var v = sV; v <= eV; v += subM) {
        var isMaj = false;
        for (var m = 0; m < primAxis.tickvals.length; m++) {
          if (Math.abs(primAxis.tickvals[m] - v) < subM * 0.1) { isMaj = true; break; }
        }
        if (!isMaj) {
          var mr = (v - viewMin) / span;
          if (mr >= 0 && mr <= 1) {
            primHtml += '<div class="qpp-minor" style="top:' + (mr * 100) + '%;width:' + (cfg.showDualDepth ? 4 : 5) + 'px;"></div>';
          }
        }
      }
    }

    var html = '';
    var dw = cfg.depthTrackWidth;
    if (cfg.showDualDepth) {
      var half = dw / 2;
      html += '<div class="qpp-col" style="left:0;width:' + half + 'px;border-right:1px solid #e2e8f0;">' + primHtml + '</div>';
      var secTop = cfg.effectiveDepthIndex === 'TVDSS' ? tvdssToMd(viewMin) : mdToTvdss(viewMin);
      var secBot = cfg.effectiveDepthIndex === 'TVDSS' ? tvdssToMd(viewMax) : mdToTvdss(viewMax);
      var secMin = Math.min(secTop, secBot), secMax = Math.max(secTop, secBot);
      var secHtml = '';
      if (isFinite(secMin) && isFinite(secMax) && secMax > secMin) {
        var secAxis = depthAxisTicks(secMin, secMax);
        for (var j = 0; j < secAxis.tickvals.length; j++) {
          var eq = cfg.effectiveDepthIndex === 'TVDSS' ? mdToTvdss(secAxis.tickvals[j]) : tvdssToMd(secAxis.tickvals[j]);
          var sr = (eq - viewMin) / span;
          if (sr >= -0.01 && sr <= 1.01) {
            var spct = Math.max(0, Math.min(100, sr * 100));
            secHtml += '<div class="qpp-tick" style="top:' + spct + '%;padding:0 4px 0 2px;color:#0c4a6e;">' +
              '<span style="width:8px;height:1px;background:#38bdf8;flex-shrink:0;"></span>' +
              '<span style="margin-left:auto;">' + esc(secAxis.ticktext[j]) + '</span></div>';
          }
        }
      }
      html += '<div class="qpp-col" style="left:' + half + 'px;width:' + half + 'px;background:rgba(240,249,255,0.4);">' + secHtml + '</div>';
    } else {
      html += '<div class="qpp-col" style="left:0;width:' + dw + 'px;">' + primHtml + '</div>';
    }

    if (cfg.zoneTrackWidth > 0) {
      var zw = cfg.zoneTrackWidth;
      var zl = computeZones(viewMin, viewMax, plotH);
      var zHtml = '';
      for (var bi = 0; bi < zl.bands.length; bi++) {
        var b = zl.bands[bi];
        zHtml += '<div style="position:absolute;left:0;right:0;top:' + b.topPct + '%;height:' + b.heightPct + '%;background:' + b.color + ';"></div>';
      }
      for (var li = 0; li < zl.lines.length; li++) {
        zHtml += '<div style="position:absolute;left:0;right:0;top:' + zl.lines[li] + '%;border-top:1px dashed rgba(37,99,235,0.72);"></div>';
      }
      var svgLines = '';
      for (var k = 0; k < zl.labels.length; k++) {
        var lb = zl.labels[k];
        if (!lb.pinned) {
          var y1 = (lb.labelPct / 100) * plotH;
          var y2 = (lb.topPct / 100) * plotH;
          if (lb.shifted) {
            svgLines += '<line x1="' + (zw - 9) + '" y1="' + y1.toFixed(1) + '" x2="' + zw + '" y2="' + y2.toFixed(1) + '" stroke="rgba(37,99,235,0.75)" stroke-width="0.9"/>';
          } else {
            svgLines += '<line x1="' + (zw - 5) + '" y1="' + y2.toFixed(1) + '" x2="' + zw + '" y2="' + y2.toFixed(1) + '" stroke="rgba(37,99,235,0.9)" stroke-width="1.2"/>';
          }
        }
        zHtml += '<div class="qpp-zlabel" title="' + esc(lb.tooltip) + '" style="top:' + lb.labelPct + '%;color:' + (lb.pinned ? '#475569' : '#1e3a8a') + ';">' + esc(lb.name) + '</div>';
      }
      if (svgLines) {
        zHtml += '<svg width="' + zw + '" height="' + Math.round(plotH) + '" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible;">' + svgLines + '</svg>';
      }
      html += '<div class="qpp-col" style="left:' + dw + 'px;width:' + zw + 'px;border-left:1px solid #cbd5e1;">' + zHtml + '</div>';
    }

    gutterEl.innerHTML = html;

    if (syncGrid && !syncingAxis) {
      syncingAxis = true;
      Plotly.relayout(plotEl, {
        'yaxis.tickmode': 'array',
        'yaxis.tickvals': primAxis.tickvals,
        'yaxis.ticktext': primAxis.ticktext
      }).then(function () { syncingAxis = false; }, function () { syncingAxis = false; });
    }
  }

  function currentRange() {
    var ya = (plotEl._fullLayout && plotEl._fullLayout.yaxis) || (plotEl.layout && plotEl.layout.yaxis);
    return ya && ya.range ? ya.range : fig.layout.yaxis.range;
  }

  function scheduleRender(syncGrid) {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(function () {
      rafId = 0;
      renderGutter(currentRange(), syncGrid);
    });
  }

  Plotly.newPlot('qpp-plot', fig.data, fig.layout, {
    displaylogo: false,
    scrollZoom: true,
    responsive: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
    toImageButtonOptions: { format: 'png', scale: 2, filename: ${safeJson(imageFilename)} }
  }).then(function () {
    renderGutter(currentRange(), false);
    plotEl.on('plotly_relayouting', function () { scheduleRender(false); });
    plotEl.on('plotly_relayout', function (ev) {
      if (syncingAxis) return;
      if (ev && (ev['yaxis.range[0]'] !== undefined || ev['yaxis.range'] !== undefined || ev['yaxis.autorange'] !== undefined)) {
        scheduleRender(true);
      }
    });
  });
})();
</script>
</body>
</html>
`;
}

export function downloadBlob(blob: Blob, filename: string): void {
	const url = URL.createObjectURL(blob);
	const a = document.createElement('a');
	a.href = url;
	a.download = filename;
	document.body.appendChild(a);
	a.click();
	document.body.removeChild(a);
	setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export function sanitizeFilename(name: string): string {
	return name.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^_+|_+$/g, '') || 'well_plot';
}
