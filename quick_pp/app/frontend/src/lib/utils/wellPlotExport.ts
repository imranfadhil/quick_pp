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
/** Width of exported static images in CSS px (before the DPI multiplier). */
export const STATIC_EXPORT_WIDTH = 1200;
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
 * Depth axis for the interactive HTML export. Plotly draws its own tick labels so they follow
 * pan / zoom. Meters use Plotly's automatic ticks. Feet need explicit tick values (the data is
 * stored in meters), generated over the full interval at a step suited to the initial view.
 */
export function buildHtmlDepthAxis(
	baseYAxis: Record<string, any>,
	viewRange: [number, number],
	fullRange: [number, number],
	unit: DepthUnit
): Record<string, any> {
	const axis: Record<string, any> = {
		...baseYAxis,
		range: [Math.max(...viewRange), Math.min(...viewRange)],
		showticklabels: true,
		ticks: 'outside',
		ticklen: 4,
		tickfont: { size: 9, family: 'JetBrains Mono, monospace', color: '#1e293b' }
	};
	delete axis.tickvals;
	delete axis.ticktext;
	if (unit === 'ft') {
		const initial = depthAxisTicks(viewRange, unit);
		const step =
			initial.ticktext.length >= 2
				? Math.abs(parseFloat(initial.ticktext[1]) - parseFloat(initial.ticktext[0]))
				: 10;
		const ticks = makeStepTickFn(Number.isFinite(step) && step > 0 ? step : 10)(
			[Math.min(...fullRange), Math.max(...fullRange)],
			unit
		);
		axis.tickmode = 'array';
		axis.tickvals = ticks.tickvals;
		axis.ticktext = ticks.ticktext;
	} else {
		axis.tickmode = 'auto';
		axis.nticks = 12;
	}
	return axis;
}

// ---------------------------------------------------------------------------------------------
// Depth gutter (HTML overlay in the app) re-drawn as Plotly shapes / annotations for static export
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
	gutterWidth: number
): { shapes: any[]; annotations: any[] } {
	const shapes: any[] = [];
	const annotations: any[] = [];
	// pct is measured from the top of the plot area; paper y = 1 at the top.
	const yOf = (pct: number) => 1 - pct / 100;
	const font = { family: 'JetBrains Mono, monospace', size: 9 };
	const line = (x0: number, x1: number, pct: number, color: string, width = 1) => ({
		type: 'line',
		xref: 'paper',
		yref: 'paper',
		xsizemode: 'pixel',
		xanchor: 0,
		x0,
		x1,
		y0: yOf(pct),
		y1: yOf(pct),
		line: { color, width },
		layer: 'above'
	});

	// Gutter backdrop and right-hand edge
	shapes.push({
		type: 'rect',
		xref: 'paper',
		yref: 'paper',
		xsizemode: 'pixel',
		xanchor: 0,
		x0: -gutterWidth,
		x1: 0,
		y0: 0,
		y1: 1,
		fillcolor: '#FFFFFF',
		line: { width: 0 },
		layer: 'below'
	});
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
		const half = gutterWidth / 2;
		shapes.push({
			type: 'line',
			xref: 'paper',
			yref: 'paper',
			xsizemode: 'pixel',
			xanchor: 0,
			x0: -half,
			x1: -half,
			y0: 0,
			y1: 1,
			line: { color: '#E2E8F0', width: 1 },
			layer: 'above'
		});
		for (const t of ticks.primary) {
			shapes.push(line(-half - 8, -half, t.pct, '#94A3B8'));
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(t.pct),
				xanchor: 'left',
				yanchor: 'middle',
				xshift: -gutterWidth + 4,
				text: t.text,
				showarrow: false,
				font: { ...font, color: '#1e293b' }
			});
		}
		for (const pct of ticks.primaryMinor) shapes.push(line(-half - 4, -half, pct, '#CBD5E1'));
		for (const t of ticks.secondary) {
			shapes.push(line(-half, -half + 8, t.pct, '#38BDF8'));
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(t.pct),
				xanchor: 'right',
				yanchor: 'middle',
				xshift: -3,
				text: t.text,
				showarrow: false,
				font: { ...font, color: '#0c4a6e' }
			});
		}
	} else {
		for (const t of ticks.primary) {
			shapes.push(line(-9, 0, t.pct, '#94A3B8'));
			annotations.push({
				xref: 'paper',
				yref: 'paper',
				x: 0,
				y: yOf(t.pct),
				xanchor: 'right',
				yanchor: 'middle',
				xshift: -11,
				text: t.text,
				showarrow: false,
				font: { ...font, color: '#1e293b' }
			});
		}
		for (const pct of ticks.primaryMinor) shapes.push(line(-5, 0, pct, '#CBD5E1'));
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
	/** Drop the secondary depth column (interactive HTML shows a single depth axis). */
	collapseDual: boolean;
	title: ExportTitle;
}): HTMLElement {
	const { headerEl, width, gutterWidth, rightPad, collapseDual, title } = opts;
	const block = document.createElement('div');
	block.style.cssText = `width:${width}px;background:#fff;box-sizing:border-box;`;
	const clone = headerEl.cloneNode(true) as HTMLElement;
	clone.style.paddingLeft = `${gutterWidth}px`;
	clone.style.paddingRight = `${rightPad}px`;
	const gutterCell = clone.firstElementChild as HTMLElement | null;
	if (gutterCell) {
		gutterCell.style.width = `${gutterWidth}px`;
		if (collapseDual && gutterCell.children.length === 2) {
			const [first, second] = Array.from(gutterCell.children) as HTMLElement[];
			second.remove();
			first.classList.remove('w-1/2');
			first.style.width = '100%';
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
}): string {
	const { title, css, headerBlock, width, height, plotlySource, data, layout, imageFilename } = opts;
	const figure = safeJson({ data, layout });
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
#qpp-plot { width: ${width}px; height: ${height}px; }
</style>
</head>
<body>
<div id="qpp-wrap">
${headerBlock.outerHTML}
<div id="qpp-plot"></div>
</div>
<script>${plotly}</script>
<script>
(function () {
  var fig = ${figure};
  Plotly.newPlot('qpp-plot', fig.data, fig.layout, {
    displaylogo: false,
    scrollZoom: true,
    responsive: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
    toImageButtonOptions: { format: 'png', scale: 2, filename: ${safeJson(imageFilename)} }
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
