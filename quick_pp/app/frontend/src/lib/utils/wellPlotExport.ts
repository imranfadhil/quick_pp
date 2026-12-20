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
/** Width of the slim dedicated perforation / DST rail placed between Zones and GR (CSS px). */
export const PERF_COLUMN_WIDTH = 44;
/** Width of exported static images in CSS px (before the DPI multiplier). */
export const STATIC_EXPORT_WIDTH = 1280;
export const PLOT_MARGIN = { t: 6, r: 8, b: 8 } as const;
/** Rough header + title height used for the live size estimate in the export panel. */
export const HEADER_HEIGHT_ESTIMATE = 140;

// Browsers cap canvas sizes (Chrome: 32767 px per side, ~268M px area); stay well below.
export const MAX_CANVAS_DIM = 16000;
export const MAX_CANVAS_PIXELS = 190_000_000;

export type ExportFormat = 'png' | 'svg' | 'html';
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
	/** Clean manuscript header: omits quick_pp logo, version chip, and Exported by/timestamp. */
	cleanHeader?: boolean;
	/** Optional display well name override (e.g. "2/05-H1" instead of "2-5-H1"). */
	wellNameOverride?: string;
	/** Hide project eyebrow (e.g. "HEATHER_GR") above the well title. */
	hideProjectName?: boolean;
	/** Target physical print width in mm (e.g. 170 = double-column, 85 = single-column, null = screen). */
	printWidthMm?: number | null;
	/** Minimum target font size in pt at printWidthMm (defaults to 7.5 pt when printWidthMm is set). */
	minPrintFontPt?: number;
	/** Use Okabe-Ito colorblind-safe and grayscale-distinguishable fills/patterns for oil, gas, and bad-hole. */
	colorblindSafe?: boolean;
}

/**
 * Compute the CSS typography multiplier needed so `baseCssFontPx` prints at least `minFontPt`
 * when a figure of `cssWidth` CSS pixels is scaled to `printWidthMm` physical millimeters.
 * Returns 1 when `printWidthMm` is unset/invalid.
 */
export function computePrintTypographyScale(
	cssWidth: number,
	printWidthMm: number | null | undefined,
	minFontPt = 7.5,
	baseCssFontPx = 8
): number {
	if (
		!printWidthMm ||
		!Number.isFinite(printWidthMm) ||
		printWidthMm <= 0 ||
		!Number.isFinite(cssWidth) ||
		cssWidth <= 0 ||
		!Number.isFinite(minFontPt) ||
		minFontPt <= 0 ||
		!Number.isFinite(baseCssFontPx) ||
		baseCssFontPx <= 0
	) {
		return 1;
	}
	const printWidthPt = (printWidthMm / 25.4) * 72;
	const ptPerCssPx = printWidthPt / cssWidth;
	const printedPt = baseCssFontPx * ptPerCssPx;
	if (printedPt >= minFontPt) return 1;
	return Math.min(2.25, Math.max(1, minFontPt / printedPt));
}

/**
 * Auto-size the dedicated formation zones column width (in CSS px) so visible zone names
 * render without premature ellipsis truncation (e.g. "Layer_...").
 */
export function computeZoneColumnWidthForLabels(
	zones: readonly { name: string }[],
	opts?: { fontScale?: number; minWidth?: number; maxWidth?: number }
): number {
	const fontScale = opts?.fontScale && opts.fontScale > 0 ? opts.fontScale : 1;
	const minWidth = opts?.minWidth ?? Math.round(ZONE_COLUMN_WIDTH * Math.min(1.5, fontScale));
	const maxWidth = opts?.maxWidth ?? Math.round(180 * Math.min(1.5, fontScale));
	let maxLen = 0;
	for (const z of zones) {
		const len = (z.name ?? '').trim().length;
		if (len > maxLen) maxLen = len;
	}
	if (maxLen === 0) return minWidth;
	// JetBrains Mono at 8.5px * fontScale is ~5.4px/char + 22px padding/leader allowance
	const charPx = 5.6 * fontScale;
	const needed = Math.ceil(maxLen * charPx + 22);
	return Math.max(minWidth, Math.min(maxWidth, needed));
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
	/** Optional CSS width override (defaults to STATIC_EXPORT_WIDTH). */
	cssWidth?: number;
}): StaticSize {
	const { spanM, scaleDenominator, fitPlotHeightPx, dpi, headerHeightPx } = input;
	const cssWidth =
		input.cssWidth && Number.isFinite(input.cssWidth) && input.cssWidth > 0
			? Math.round(input.cssWidth)
			: STATIC_EXPORT_WIDTH;
	const plotAreaH =
		scaleDenominator && scaleDenominator > 0
			? ((spanM * 1000) / scaleDenominator) * CSS_PX_PER_MM
			: fitPlotHeightPx;
	const plotCssHeight = Math.max(50, plotAreaH + PLOT_MARGIN.t + PLOT_MARGIN.b);
	const totalCssHeight = plotCssHeight + headerHeightPx;
	const pixelRatio = dpi / CSS_DPI;
	const outWidth = Math.round(cssWidth * pixelRatio);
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
	return { cssWidth, plotCssHeight, totalCssHeight, pixelRatio, outWidth, outHeight, ok, reason };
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
	const placedPx = chosen.length
		? solvePava1D(
				chosen.map((c) => c.topPx),
				heightPx,
				minGapPx,
				padPx
			)
		: [];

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

/** Shared 1D PAVA de-collision solver for sorted target pixel positions. */
function solvePava1D(
	targetsPx: readonly number[],
	heightPx: number,
	minGapPx: number,
	padPx: number
): number[] {
	const n = targetsPx.length;
	if (n === 0) return [];
	const blocks: { sum: number; count: number; start: number; end: number }[] = [];
	for (let k = 0; k < n; k++) {
		blocks.push({ sum: targetsPx[k] - k * minGapPx, count: 1, start: k, end: k });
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
	const placedPx = new Array<number>(n);
	for (const blk of blocks) {
		const mean = blk.sum / blk.count;
		for (let k = blk.start; k <= blk.end; k++) {
			placedPx[k] = mean + k * minGapPx;
		}
	}
	if (placedPx[0] < padPx) placedPx[0] = padPx;
	for (let k = 1; k < n; k++) {
		if (placedPx[k] < placedPx[k - 1] + minGapPx) {
			placedPx[k] = placedPx[k - 1] + minGapPx;
		}
	}
	const maxY = heightPx - padPx;
	if (placedPx[n - 1] > maxY) {
		placedPx[n - 1] = maxY;
		for (let k = n - 2; k >= 0; k--) {
			if (placedPx[k] > placedPx[k + 1] - minGapPx) {
				placedPx[k] = placedPx[k + 1] - minGapPx;
			}
		}
	}
	for (let k = 0; k < n; k++) {
		placedPx[k] = Math.max(padPx, Math.min(maxY, placedPx[k]));
	}
	return placedPx;
}

export interface PlotPerfItem {
	name: string;
	/** Interval top depth in plot units (meters, in active index coordinates). */
	topM: number;
	/** Interval bottom depth in plot units (meters, in active index coordinates). */
	botM: number;
	/** Hover tooltip text (name, depth interval, thickness, description). */
	tooltip: string;
}

export interface PerfColumnInterval {
	key: string;
	name: string;
	tooltip: string;
	/** Clipped interval top in % from the top of the plot (0..100). */
	topPct: number;
	/** Clipped interval height in % (0..100). */
	heightPct: number;
	/** Exact midpoint of the clipped interval in % (0..100). */
	midPct: number;
	/** De-collided label center in % (0..100). */
	labelPct: number;
	/** True when shifted vertically from midPct enough to draw a leader line. */
	shifted: boolean;
}

export function computePerfColumnLayout(
	perfs: readonly PlotPerfItem[],
	range: readonly [number, number],
	plotHeightPx: number,
	opts?: { minGapPx?: number; padPx?: number }
): PerfColumnInterval[] {
	if (!perfs.length) return [];
	const [d0, d1] = range;
	if (!Number.isFinite(d0) || !Number.isFinite(d1) || d0 === d1) return [];
	const viewMin = Math.min(d0, d1);
	const viewMax = Math.max(d0, d1);
	const span = viewMax - viewMin;
	if (span <= 0) return [];

	const heightPx = Math.max(40, Number.isFinite(plotHeightPx) ? plotHeightPx : 600);
	const minGapPx = opts?.minGapPx ?? 14;
	const padPx = Math.min(opts?.padPx ?? 8, heightPx * 0.2);

	const visible: {
		idx: number;
		perf: PlotPerfItem;
		topPct: number;
		heightPct: number;
		midPct: number;
		midPx: number;
	}[] = [];

	for (let i = 0; i < perfs.length; i++) {
		const p = perfs[i];
		if (!Number.isFinite(p.topM) || !Number.isFinite(p.botM)) continue;
		const topM = Math.min(p.topM, p.botM);
		const botM = Math.max(p.topM, p.botM);
		if (botM < viewMin || topM > viewMax) continue;
		const cTop = Math.max(topM, viewMin);
		const cBot = Math.min(botM, viewMax);
		const topPct = ((cTop - viewMin) / span) * 100;
		const rawHeightPct = ((cBot - cTop) / span) * 100;
		const minBarPct = (2 / heightPx) * 100;
		const heightPct = Math.min(100 - topPct, Math.max(rawHeightPct, minBarPct));
		const midPct = Math.max(0, Math.min(100, topPct + heightPct / 2));
		visible.push({
			idx: i,
			perf: p,
			topPct,
			heightPct,
			midPct,
			midPx: (midPct / 100) * heightPx
		});
	}

	if (!visible.length) return [];
	visible.sort((a, b) => a.midPx - b.midPx);

	const placedPx = solvePava1D(
		visible.map((v) => v.midPx),
		heightPx,
		minGapPx,
		padPx
	);

	return visible.map((v, k) => {
		const yPx = placedPx[k];
		return {
			key: `perf_${v.idx}_${v.perf.topM}`,
			name: v.perf.name,
			tooltip: v.perf.tooltip,
			topPct: v.topPct,
			heightPct: v.heightPct,
			midPct: v.midPct,
			labelPct: (yPx / heightPx) * 100,
			shifted: Math.abs(yPx - v.midPx) > 1.5
		};
	});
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
	zoneTrackWidth = 0,
	perfLayout?: readonly PerfColumnInterval[] | null,
	perfTrackWidth = 0,
	opts?: { fontScale?: number; maxZoneChars?: number }
): { shapes: any[]; annotations: any[] } {
	const shapes: any[] = [];
	const annotations: any[] = [];
	const fontScale = opts?.fontScale && opts.fontScale > 0 ? opts.fontScale : 1;
	const totalWidth = depthTrackWidth + zoneTrackWidth + perfTrackWidth;
	// Pixel coordinates relative to paper x=0 (left edge of Track 1 / GR)
	const depthLeft = -totalWidth;
	const depthRight = -(zoneTrackWidth + perfTrackWidth);
	const zoneLeft = depthRight;
	const zoneRight = -perfTrackWidth;
	const perfLeft = -perfTrackWidth;

	// pct is measured from the top of the plot area; paper y = 1 at the top.
	const yOf = (pct: number) => 1 - pct / 100;
	const font = { family: 'JetBrains Mono, monospace', size: +(9 * fontScale).toFixed(1) };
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

	// Dedicated formation zones column (between Depth and PERF/GR)
	if (zoneTrackWidth > 0 && zoneLayout) {
		// Divider between Depth and Zones
		shapes.push({
			type: 'line',
			xref: 'paper',
			yref: 'paper',
			xsizemode: 'pixel',
			xanchor: 0,
			x0: zoneLeft,
			x1: zoneLeft,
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
				x0: zoneLeft,
				x1: zoneRight,
				y0: yOf(b.topPct + b.heightPct),
				y1: yOf(b.topPct),
				fillcolor: b.color,
				line: { width: 0 },
				layer: 'below'
			});
		}

		// Dashed blue horizon lines matching the track top lines
		for (const pct of zoneLayout.lines) {
			shapes.push(line(zoneLeft, zoneRight, pct, 'rgba(37, 99, 235, 0.72)', 1, 'dash'));
			if (perfTrackWidth > 0) {
				shapes.push(line(perfLeft, 0, pct, 'rgba(37, 99, 235, 0.42)', 1, 'dash'));
			}
		}

		// De-collided zone name labels + crisp ticks / leader lines to exact top depth
		for (const lbl of zoneLayout.labels) {
			if (!lbl.pinned) {
				if (lbl.shifted) {
					shapes.push(
						line(
							zoneRight - 9,
							zoneRight,
							lbl.labelPct,
							'rgba(37, 99, 235, 0.75)',
							0.9,
							'solid',
							lbl.topPct
						)
					);
				} else {
					shapes.push(line(zoneRight - 5, zoneRight, lbl.topPct, 'rgba(37, 99, 235, 0.9)', 1.2));
				}
			}
			const zoneFontSize = +(8.5 * fontScale).toFixed(1);
			const autoMaxChars = Math.max(
				12,
				Math.floor((zoneTrackWidth - 18) / (5.5 * fontScale))
			);
			const maxZoneChars = opts?.maxZoneChars ?? autoMaxChars;
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(lbl.labelPct),
				xanchor: 'left',
				yanchor: 'middle',
				xshift: zoneLeft + 4,
				text: truncateZoneName(lbl.name, maxZoneChars),
				showarrow: false,
				font: {
					family: 'JetBrains Mono, monospace',
					size: zoneFontSize,
					color: lbl.pinned ? '#475569' : '#1E3A8A'
				},
				bgcolor: 'rgba(255, 255, 255, 0.78)',
				borderwidth: 0,
				borderpad: 0.5
			});
		}
	}

	// Dedicated slim perforation / DST rail (between Zones and GR)
	if (perfTrackWidth > 0 && perfLayout) {
		shapes.push({
			type: 'line',
			xref: 'paper',
			yref: 'paper',
			xsizemode: 'pixel',
			xanchor: 0,
			x0: perfLeft,
			x1: perfLeft,
			y0: 0,
			y1: 1,
			line: { color: '#CBD5E1', width: 1 },
			layer: 'above'
		});

		for (const p of perfLayout) {
			const botPct = Math.min(100, p.topPct + p.heightPct);
			// Soft orange tint spanning the rail width for the interval
			shapes.push({
				type: 'rect',
				xref: 'paper',
				yref: 'paper',
				xsizemode: 'pixel',
				xanchor: 0,
				x0: perfLeft,
				x1: 0,
				y0: yOf(botPct),
				y1: yOf(p.topPct),
				fillcolor: 'rgba(234, 88, 12, 0.08)',
				line: { width: 0 },
				layer: 'below'
			});
			// Crisp vertical orange perf/DST bar along right edge of rail
			shapes.push({
				type: 'rect',
				xref: 'paper',
				yref: 'paper',
				xsizemode: 'pixel',
				xanchor: 0,
				x0: -5,
				x1: 0,
				y0: yOf(botPct),
				y1: yOf(p.topPct),
				fillcolor: '#EA580C',
				line: { color: '#9A3412', width: 0.5 },
				layer: 'above'
			});
			// Top & bottom cap ticks
			shapes.push(line(-8, 0, p.topPct, '#9A3412', 0.9));
			shapes.push(line(-8, 0, botPct, '#9A3412', 0.9));
			if (p.shifted) {
				shapes.push(
					line(-9, -5, p.labelPct, 'rgba(234, 88, 12, 0.85)', 0.9, 'solid', p.midPct)
				);
			}
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(p.labelPct),
				xanchor: 'left',
				yanchor: 'middle',
				xshift: perfLeft + 3,
				text: truncateZoneName(p.name, 6),
				showarrow: false,
				font: {
					family: 'JetBrains Mono, monospace',
					size: +(8 * fontScale).toFixed(1),
					color: '#9A3412'
				},
				bgcolor: 'rgba(255, 247, 237, 0.92)',
				bordercolor: '#FDBA74',
				borderwidth: 0.75,
				borderpad: 0.75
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
	/** Omit quick_pp logo, version chip, and Exported by/timestamp for publication figures. */
	cleanHeader?: boolean;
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

	// Right: brand, version and export remark (omitted in clean publication header mode)
	if (!title.cleanHeader) {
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
	} else {
		bar.append(left);
	}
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
	/** Optional zone column width override in px when auto-sized for export. */
	zoneWidth?: number;
	/** Optional typography scale factor (> 1 in publication print mode to hit >= 7-8 pt). */
	fontScale?: number;
	/** Sync header legend swatches (BH, OIL, GAS, WATER) to the Okabe-Ito colorblind-safe palette. */
	colorblindSafe?: boolean;
	title: ExportTitle;
}): HTMLElement {
	const {
		headerEl,
		width,
		gutterWidth,
		rightPad,
		collapseDual = false,
		zoneWidth,
		fontScale = 1,
		colorblindSafe = false,
		title
	} = opts;
	const block = document.createElement('div');
	block.style.cssText = `width:${width}px;background:#fff;box-sizing:border-box;`;
	const clone = headerEl.cloneNode(true) as HTMLElement;
	clone.querySelectorAll('[data-export-hide]').forEach((el) => el.remove());
	clone.style.paddingLeft = `${gutterWidth}px`;
	clone.style.paddingRight = `${rightPad}px`;
	const gutterCell = clone.firstElementChild as HTMLElement | null;
	if (gutterCell) {
		gutterCell.style.width = `${gutterWidth}px`;
		if (zoneWidth && zoneWidth > 0 && gutterCell.children.length >= 2) {
			const zoneHeaderEl = gutterCell.children[1] as HTMLElement | undefined;
			if (zoneHeaderEl) zoneHeaderEl.style.width = `${zoneWidth}px`;
		}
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
	if (colorblindSafe) {
		const cbColors: Record<string, { bg: string; border?: string; color?: string }> = {
			badhole: { bg: '#E2E8F0', border: '#1E293B', color: '#0F172A' },
			oil: { bg: '#009E73', border: '#005F46' },
			gas: { bg: '#D55E00', border: '#9A3412' },
			water: { bg: '#56B4E9', border: '#0284C7' }
		};
		clone.querySelectorAll<HTMLElement>('[data-cb-swatch]').forEach((el) => {
			const kind = el.getAttribute('data-cb-swatch');
			const spec = kind ? cbColors[kind] : undefined;
			if (!spec) return;
			el.style.backgroundColor = spec.bg;
			if (spec.border) el.style.borderColor = spec.border;
			if (spec.color) el.style.color = spec.color;
		});
	}
	if (fontScale > 1.01) {
		// Scale cloned header container height and text sizes proportionally for print legibility,
		// adding 12% vertical breathing room so stacked 7-row track headers never crowd.
		const scaleFactor = Math.min(2.0, fontScale);
		const tracksRow = clone.children[1] as HTMLElement | undefined;
		if (tracksRow && tracksRow.style.height) {
			const baseH = parseFloat(tracksRow.style.height);
			if (Number.isFinite(baseH) && baseH > 0) {
				tracksRow.style.height = `${Math.ceil(baseH * scaleFactor * 1.12)}px`;
			}
		}
		clone.style.fontSize = `${+(9 * scaleFactor).toFixed(1)}px`;
		clone.querySelectorAll<HTMLElement>('*').forEach((el) => {
			const cls = el.className;
			if (typeof cls === 'string') {
				const m = cls.match(/text-\[(\d+(?:\.\d+)?)px\]/);
				if (m) {
					const px = parseFloat(m[1]);
					if (Number.isFinite(px)) {
						el.style.fontSize = `${+(px * scaleFactor).toFixed(1)}px`;
					}
				}
			}
		});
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

/**
 * Decode a `data:image/svg+xml,...` URI returned by `Plotly.toImage(..., { format: 'svg' })`
 * and extract its inner SVG markup (preserving `<defs>`, `<g>`, paths, and vector text).
 */
export function extractSvgInnerContent(svgDataOrText: string): string {
	let raw = svgDataOrText;
	if (raw.startsWith('data:')) {
		const commaIdx = raw.indexOf(',');
		const meta = raw.slice(0, commaIdx);
		const payload = raw.slice(commaIdx + 1);
		raw = meta.includes(';base64') ? atob(payload) : decodeURIComponent(payload);
	}
	const openEnd = raw.indexOf('>');
	const closeStart = raw.lastIndexOf('</svg>');
	if (openEnd >= 0 && closeStart > openEnd) {
		return raw.slice(openEnd + 1, closeStart);
	}
	return raw;
}

function escapeXmlAttr(s: string): string {
	return s
		.replace(/&/g, '&amp;')
		.replace(/</g, '&lt;')
		.replace(/>/g, '&gt;')
		.replace(/"/g, '&quot;');
}

function isTransparentCssColor(c: string): boolean {
	const t = c.trim().toLowerCase();
	return !t || t === 'transparent' || t === 'rgba(0, 0, 0, 0)';
}

/**
 * Convert any CSS Color 4 value (including Tailwind v4 `oklch(...)`, `oklab(...)`,
 * `color-mix(...)`, `rgba(...)`, or `#hex`) into an SVG 1.1-safe `{ hex, alpha }` pair
 * so standalone SVG renderers (`librsvg` / GNOME Image Viewer, Inkscape, Illustrator)
 * never fall back to black on unsupported color spaces.
 */
function createCssColorResolver(): (cssColor: string) => { hex: string; alpha: number } | null {
	const cache = new Map<string, { hex: string; alpha: number } | null>();
	const canvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;
	if (canvas) {
		canvas.width = 1;
		canvas.height = 1;
	}
	const ctx = canvas?.getContext('2d', { willReadFrequently: true }) ?? null;
	const toHex = (n: number) => n.toString(16).padStart(2, '0');

	return (cssColor: string) => {
		const key = cssColor.trim();
		if (cache.has(key)) return cache.get(key)!;
		if (isTransparentCssColor(key)) {
			cache.set(key, null);
			return null;
		}
		if (ctx) {
			ctx.clearRect(0, 0, 1, 1);
			// Set a sentinel first; if cssColor is unparseable, clearRect keeps alpha=0
			ctx.fillStyle = 'rgba(0, 0, 0, 0)';
			ctx.fillStyle = key;
			ctx.fillRect(0, 0, 1, 1);
			const [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data;
			if (a === 0) {
				cache.set(key, null);
				return null;
			}
			const resolved = {
				hex: `#${toHex(r)}${toHex(g)}${toHex(b)}`,
				alpha: a / 255
			};
			cache.set(key, resolved);
			return resolved;
		}
		// Fallback when canvas is unavailable
		const m = key.match(/^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([\d.]+))?\s*\)$/i);
		if (m) {
			const alpha = m[4] !== undefined ? Number(m[4]) : 1;
			if (alpha <= 0) {
				cache.set(key, null);
				return null;
			}
			const resolved = {
				hex: `#${toHex(Number(m[1]))}${toHex(Number(m[2]))}${toHex(Number(m[3]))}`,
				alpha
			};
			cache.set(key, resolved);
			return resolved;
		}
		const fallback = { hex: key, alpha: 1 };
		cache.set(key, fallback);
		return fallback;
	};
}

function borderDashArray(style: string, width: number): string | null {
	if (style === 'dashed') return `${(width * 3).toFixed(1)} ${(width * 2).toFixed(1)}`;
	if (style === 'dotted') return `${Math.max(1, width).toFixed(1)} ${(width * 1.8).toFixed(1)}`;
	return null;
}

/**
 * Serialize a rendered HTML header block into pure native SVG primitives
 * (`<rect>`, `<line>`, `<text>`, `<image>`) without `<foreignObject>`.
 *
 * Standalone SVG viewers (GNOME Image Viewer / librsvg, Inkscape, Adobe Illustrator,
 * rsvg-convert / PDF pipelines) ignore `<foreignObject>` and reject CSS Color 4
 * `oklch()`/`oklab()` colors, so emitting SVG 1.1 `#rrggbb` + opacity guarantees
 * identical header rendering everywhere with editable vector text.
 */
export function serializeBlockToSvgGroup(
	block: HTMLElement,
	width: number
): { svgGroup: string; height: number } {
	const host = document.createElement('div');
	host.style.cssText = `position:fixed;left:-100000px;top:0;width:${width}px;visibility:hidden;`;
	host.appendChild(block);
	document.body.appendChild(host);

	try {
		const rootRect = block.getBoundingClientRect();
		const height = Math.ceil(rootRect.height);
		const parts: string[] = [];
		const f = (n: number) => Number(n.toFixed(2));
		const resolveColor = createCssColorResolver();

		const walk = (node: Node, inheritedOpacity: number) => {
			if (node.nodeType === Node.ELEMENT_NODE) {
				const el = node as HTMLElement;
				if (el.hasAttribute('data-export-hide')) return;
				const cs = getComputedStyle(el);
				if (cs.display === 'none') return;
				const elOp = parseFloat(cs.opacity);
				const op = inheritedOpacity * (Number.isFinite(elOp) ? elOp : 1);
				if (op <= 0.001) return;

				const r = el.getBoundingClientRect();
				const x = r.left - rootRect.left;
				const y = r.top - rootRect.top;
				const w = r.width;
				const h = r.height;

				if (w > 0 && h > 0) {
					const bg = resolveColor(cs.backgroundColor);
					if (bg) {
						const fillOp = op * bg.alpha;
						const rx = Math.min(w / 2, h / 2, parseFloat(cs.borderTopLeftRadius) || 0);
						parts.push(
							`<rect x="${f(x)}" y="${f(y)}" width="${f(w)}" height="${f(h)}"` +
								(rx > 0.2 ? ` rx="${f(rx)}"` : '') +
								` fill="${escapeXmlAttr(bg.hex)}"` +
								(fillOp < 0.999 ? ` fill-opacity="${fillOp.toFixed(3)}"` : '') +
								'/>'
						);
					}
				}

				const emitBorder = (
					bwRaw: string,
					bStyle: string,
					bColor: string,
					x1: number,
					y1: number,
					x2: number,
					y2: number
				) => {
					const bw = parseFloat(bwRaw);
					if (!Number.isFinite(bw) || bw <= 0 || bStyle === 'none') return;
					const stroke = resolveColor(bColor);
					if (!stroke) return;
					const strokeOp = op * stroke.alpha;
					const dash = borderDashArray(bStyle, bw);
					parts.push(
						`<line x1="${f(x1)}" y1="${f(y1)}" x2="${f(x2)}" y2="${f(y2)}"` +
							` stroke="${escapeXmlAttr(stroke.hex)}" stroke-width="${f(bw)}"` +
							(dash ? ` stroke-dasharray="${dash}"` : '') +
							(strokeOp < 0.999 ? ` stroke-opacity="${strokeOp.toFixed(3)}"` : '') +
							'/>'
					);
				};

				if (w > 0 && h > 0) {
					const bt = parseFloat(cs.borderTopWidth) || 0;
					const br = parseFloat(cs.borderRightWidth) || 0;
					const bb = parseFloat(cs.borderBottomWidth) || 0;
					const bl = parseFloat(cs.borderLeftWidth) || 0;
					emitBorder(cs.borderTopWidth, cs.borderTopStyle, cs.borderTopColor, x, y + bt / 2, x + w, y + bt / 2);
					emitBorder(cs.borderBottomWidth, cs.borderBottomStyle, cs.borderBottomColor, x, y + h - bb / 2, x + w, y + h - bb / 2);
					emitBorder(cs.borderLeftWidth, cs.borderLeftStyle, cs.borderLeftColor, x + bl / 2, y, x + bl / 2, y + h);
					emitBorder(cs.borderRightWidth, cs.borderRightStyle, cs.borderRightColor, x + w - br / 2, y, x + w - br / 2, y + h);
				}

				if (el.tagName === 'IMG' && w > 0 && h > 0) {
					const src = el.getAttribute('src');
					if (src) {
						parts.push(
							`<image href="${escapeXmlAttr(src)}" x="${f(x)}" y="${f(y)}" width="${f(w)}" height="${f(h)}"` +
								` preserveAspectRatio="xMidYMid meet"` +
								(op < 0.999 ? ` opacity="${op.toFixed(3)}"` : '') +
								'/>'
						);
					}
				}

				for (const child of Array.from(el.childNodes)) {
					walk(child, op);
				}
			} else if (node.nodeType === Node.TEXT_NODE && node.parentElement) {
				const collapsed = (node.textContent ?? '').replace(/\s+/g, ' ').trim();
				if (!collapsed) return;
				const cs = getComputedStyle(node.parentElement);
				if (cs.display === 'none') return;
				const text = cs.textTransform === 'uppercase' ? collapsed.toUpperCase() : collapsed;
				const range = document.createRange();
				range.selectNodeContents(node);
				const r = range.getBoundingClientRect();
				if (r.width <= 0 || r.height <= 0) return;

				const textColor = resolveColor(cs.color) ?? { hex: '#0f172a', alpha: 1 };
				const textOp = inheritedOpacity * textColor.alpha;
				const fontSize = parseFloat(cs.fontSize) || 10;
				const tx = r.left - rootRect.left;
				// Explicit alphabetic baseline works identically in librsvg, Inkscape, Illustrator & browsers
				const ty = r.top - rootRect.top + (r.height + fontSize * 0.72) / 2;
				const fontFamily = cs.fontFamily.replace(/"/g, "'");
				const lineThrough = (cs.textDecorationLine || cs.textDecoration || '').includes('line-through');

				parts.push(
					`<text x="${f(tx)}" y="${f(ty)}" font-family="${escapeXmlAttr(fontFamily)}"` +
						` font-size="${f(fontSize)}" font-weight="${escapeXmlAttr(cs.fontWeight)}"` +
						` fill="${escapeXmlAttr(textColor.hex)}"` +
						(textOp < 0.999 ? ` fill-opacity="${textOp.toFixed(3)}"` : '') +
						(lineThrough ? ' text-decoration="line-through"' : '') +
						`>${escapeHtml(text)}</text>`
				);
			}
		};

		walk(block, 1);
		return { svgGroup: `<g class="qpp-header">${parts.join('')}</g>`, height };
	} finally {
		host.removeChild(block);
		document.body.removeChild(host);
	}
}

/**
 * Compose a standalone publication-ready vector SVG stacking a pure native SVG header `<g>`
 * directly above the editable Plotly vector `<g>` plot (no `<foreignObject>`).
 * When `printWidthMm` is provided (e.g. 170 mm double-column), the root `<svg>` carries
 * exact physical `mm` dimensions so GNOME Image Viewer, Inkscape, and Illustrator open it cleanly.
 */
export function composeStaticSvg(opts: {
	/** Pure native SVG `<g>` markup from `serializeBlockToSvgGroup(...)`. */
	headerSvgGroup: string;
	headerHeight: number;
	plotSvgDataUrl: string;
	cssWidth: number;
	plotCssHeight: number;
	printWidthMm?: number | null;
}): string {
	const {
		headerSvgGroup,
		headerHeight,
		plotSvgDataUrl,
		cssWidth,
		plotCssHeight,
		printWidthMm
	} = opts;
	const totalH = headerHeight + plotCssHeight;
	const hasPhysicalMm = Boolean(printWidthMm && Number.isFinite(printWidthMm) && printWidthMm > 0);
	const widthAttr = hasPhysicalMm ? `${printWidthMm}mm` : `${cssWidth}px`;
	const heightAttr = hasPhysicalMm
		? `${((printWidthMm! * totalH) / cssWidth).toFixed(2)}mm`
		: `${totalH}px`;

	const plotInner = extractSvgInnerContent(plotSvgDataUrl);

	return (
		`<?xml version="1.0" encoding="UTF-8"?>\n` +
		`<svg xmlns="${SVG_NS}" xmlns:xlink="http://www.w3.org/1999/xlink" ` +
		`viewBox="0 0 ${cssWidth} ${totalH}" width="${widthAttr}" height="${heightAttr}">\n` +
		`  <rect x="0" y="0" width="${cssWidth}" height="${totalH}" fill="#FFFFFF"/>\n` +
		`  ${headerSvgGroup}\n` +
		`  <g transform="translate(0, ${headerHeight})">${plotInner}</g>\n` +
		`</svg>\n`
	);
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
	perfTrackWidth?: number;
	/** Simplified monotonic [md, tvdss] pairs in meters (used when showDualDepth is true). */
	mdTvdssPairs: [number, number][];
	/** Formation zones sorted by plot depth (meters, in active index coordinates). */
	zones: PlotZoneItem[];
	/** Perforation / DST intervals sorted by plot depth (meters, in active index coordinates). */
	perfs?: PlotPerfItem[];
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
		gutter
			? {
					...gutter,
					perfTrackWidth: gutter.perfTrackWidth ?? 0,
					perfs: gutter.perfs ?? []
				}
			: {
					unit: 'm',
					effectiveDepthIndex: 'MD',
					showDualDepth: false,
					depthTrackWidth: SINGLE_DEPTH_WIDTH,
					zoneTrackWidth: 0,
					perfTrackWidth: 0,
					mdTvdssPairs: [],
					zones: [],
					perfs: []
				}
	);
	const gutterWidth = gutter
		? gutter.depthTrackWidth + gutter.zoneTrackWidth + (gutter.perfTrackWidth ?? 0)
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
#qpp-gutter .qpp-plabel {
  position: absolute; left: 2px; right: 7px;
  transform: translateY(-50%);
  font-size: 8px; font-weight: 700; line-height: 1.05;
  color: #9a3412;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  padding: 0 2px; border-radius: 2px;
  background: rgba(255, 247, 237, 0.94);
  border: 1px solid #fdba74;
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

  function solvePava(targets, h, minGap, pad) {
    var n = targets.length;
    if (!n) return [];
    var blks = [];
    for (var k = 0; k < n; k++) {
      blks.push({ sum: targets[k] - k * minGap, count: 1, start: k, end: k });
      while (blks.length >= 2) {
        var b = blks[blks.length - 1], a = blks[blks.length - 2];
        if (a.sum / a.count > b.sum / b.count) {
          a.sum += b.sum; a.count += b.count; a.end = b.end; blks.pop();
        } else break;
      }
    }
    var placed = [];
    for (var bi = 0; bi < blks.length; bi++) {
      var mean = blks[bi].sum / blks[bi].count;
      for (var k = blks[bi].start; k <= blks[bi].end; k++) placed[k] = mean + k * minGap;
    }
    if (placed[0] < pad) placed[0] = pad;
    for (var k = 1; k < n; k++) {
      if (placed[k] < placed[k - 1] + minGap) placed[k] = placed[k - 1] + minGap;
    }
    var maxY = h - pad;
    if (placed[n - 1] > maxY) {
      placed[n - 1] = maxY;
      for (var k = n - 2; k >= 0; k--) {
        if (placed[k] > placed[k + 1] - minGap) placed[k] = placed[k + 1] - minGap;
      }
    }
    for (var k = 0; k < n; k++) placed[k] = Math.max(pad, Math.min(maxY, placed[k]));
    return placed;
  }

  function computePerfs(viewMin, viewMax, heightPx) {
    var perfs = cfg.perfs || [];
    var span = viewMax - viewMin;
    if (!perfs.length || span <= 0) return [];
    var h = Math.max(40, heightPx);
    var minGap = 14, pad = Math.min(8, h * 0.2);
    var vis = [];
    for (var i = 0; i < perfs.length; i++) {
      var p = perfs[i];
      var t = Math.min(p.topM, p.botM), b = Math.max(p.topM, p.botM);
      if (b < viewMin || t > viewMax) continue;
      var cT = Math.max(t, viewMin), cB = Math.min(b, viewMax);
      var topPct = ((cT - viewMin) / span) * 100;
      var hp = Math.min(100 - topPct, Math.max(((cB - cT) / span) * 100, (2 / h) * 100));
      var midPct = Math.max(0, Math.min(100, topPct + hp / 2));
      vis.push({ perf: p, topPct: topPct, heightPct: hp, midPct: midPct, midPx: (midPct / 100) * h });
    }
    if (!vis.length) return [];
    vis.sort(function (a, b) { return a.midPx - b.midPx; });
    var placed = solvePava(vis.map(function (v) { return v.midPx; }), h, minGap, pad);
    var out = [];
    for (var k = 0; k < vis.length; k++) {
      out.push({
        name: vis[k].perf.name,
        tooltip: vis[k].perf.tooltip,
        topPct: vis[k].topPct,
        heightPct: vis[k].heightPct,
        midPct: vis[k].midPct,
        labelPct: (placed[k] / h) * 100,
        shifted: Math.abs(placed[k] - vis[k].midPx) > 1.5
      });
    }
    return out;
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

    var zw = cfg.zoneTrackWidth || 0;
    var zl = zw > 0 ? computeZones(viewMin, viewMax, plotH) : { bands: [], lines: [], labels: [] };
    if (zw > 0) {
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

    var pw = cfg.perfTrackWidth || 0;
    if (pw > 0) {
      var pl = computePerfs(viewMin, viewMax, plotH);
      var pHtml = '';
      for (var li = 0; li < zl.lines.length; li++) {
        pHtml += '<div style="position:absolute;left:0;right:0;top:' + zl.lines[li] + '%;border-top:1px dashed rgba(37,99,235,0.42);"></div>';
      }
      var pSvg = '';
      for (var pi = 0; pi < pl.length; pi++) {
        var pv = pl[pi];
        pHtml += '<div style="position:absolute;left:0;right:0;top:' + pv.topPct + '%;height:' + pv.heightPct + '%;background:rgba(234,88,12,0.08);"></div>';
        pHtml += '<div title="' + esc(pv.tooltip) + '" style="position:absolute;right:0;width:5px;top:' + pv.topPct + '%;height:' + pv.heightPct + '%;background:#ea580c;border-top:1px solid #9a3412;border-bottom:1px solid #9a3412;border-left:0.5px solid #9a3412;box-sizing:border-box;pointer-events:auto;"></div>';
        if (pv.shifted) {
          var py1 = (pv.labelPct / 100) * plotH;
          var py2 = (pv.midPct / 100) * plotH;
          pSvg += '<line x1="' + (pw - 8) + '" y1="' + py1.toFixed(1) + '" x2="' + (pw - 5) + '" y2="' + py2.toFixed(1) + '" stroke="rgba(234,88,12,0.85)" stroke-width="0.9"/>';
        }
        pHtml += '<div class="qpp-plabel" title="' + esc(pv.tooltip) + '" style="top:' + pv.labelPct + '%;">' + esc(pv.name) + '</div>';
      }
      if (pSvg) {
        pHtml += '<svg width="' + pw + '" height="' + Math.round(plotH) + '" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible;">' + pSvg + '</svg>';
      }
      html += '<div class="qpp-col" style="left:' + (dw + zw) + 'px;width:' + pw + 'px;border-left:1px solid #cbd5e1;">' + pHtml + '</div>';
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
