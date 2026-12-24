/**
 * Publication-grade SVG export helpers for single-panel Plotly crossplots.
 *
 * Clones the live Plotly figure specification, applies journal-ready typography,
 * physical millimetre dimensions, colorblind-safe Okabe-Ito / Tol palettes
 * (or grayscale B&W print shades + secondary visual cues), optional standard
 * petrophysical notation (φt, ρb, k log, etc.), and optional UKCS leading-zero
 * well-name formatting, then injects physical `mm` width/height onto the
 * exported `<svg>` root while preserving `viewBox` so Illustrator, Inkscape,
 * Word, and Quarto import at exact column width.
 *
 * Palette provenance:
 * - Okabe, M., & Ito, K. (2008). Color Universal Design (CUD) — How to make
 *   figures and presentations that are friendly to colorblind people.
 * - Tol, P. (2021). Colour Schemes (SRON/EPS/TN/09-002, v3.2) for high-contrast
 *   dark anchors (#332288, #882255) on white paper in place of low-contrast yellow.
 */

export type PublicationNotationStyle = 'publication' | 'las';
export type PublicationWellNameStyle = 'ukcs' | 'raw';
export type PublicationAspectRatio = 'match' | '4:3' | '1:1' | '16:10' | '16:9' | '2:1';
export type PublicationPaletteMode = 'colorblind' | 'screen' | 'grayscale';
export type PublicationExportFormat = 'svg' | 'png-300' | 'png-600';

/** Cross-platform installed sans-serif font stack so SVGs never fall back to serif. */
export const PUBLICATION_FONT_FAMILY =
	'Arial, Helvetica, DejaVu Sans, Liberation Sans, sans-serif';

export interface PublicationExportOptions {
	widthMm: number;
	aspectRatio: PublicationAspectRatio;
	notationStyle: PublicationNotationStyle;
	wellNameStyle: PublicationWellNameStyle;
	showLegend: boolean;
	/** Defaults to `'colorblind'` (Okabe-Ito + Tol anchors + secondary cues). */
	paletteMode?: PublicationPaletteMode;
	/** Live plot container aspect (`clientWidth / clientHeight`) used when `aspectRatio === 'match'`. */
	viewportAspect?: number | null;
	titleOverride?: string | null;
}

/**
 * Primary 8-color colorblind-safe qualitative palette (Okabe-Ito 2008 core +
 * Paul Tol high-contrast indigo/wine anchors for legibility on white paper).
 * Ordered so adjacent categories separate in both hue and luminance across
 * deuteranopia, protanopia, tritanopia, and grayscale reproduction.
 */
export const OKABE_ITO_CATEGORICAL: readonly string[] = [
	'#0072B2', // Blue
	'#E69F00', // Orange
	'#009E73', // Bluish green
	'#CC79A7', // Reddish purple
	'#56B4E9', // Sky blue
	'#D55E00', // Vermilion
	'#332288', // Indigo (Tol dark anchor)
	'#882255' // Wine (Tol dark anchor)
];

/**
 * Extended 16-color colorblind-safe palette: 8 primary Okabe-Ito/Tol hues
 * followed by 8 luminance-stepped darker/muted companion shades for large
 * multi-well or multi-sample panels.
 */
export const OKABE_ITO_EXTENDED: readonly string[] = [
	...OKABE_ITO_CATEGORICAL,
	'#004C78', // Deep blue
	'#A87300', // Deep ochre
	'#006B4F', // Deep bluish green
	'#8F4D73', // Deep mauve
	'#1F7FB2', // Mid sky blue
	'#963F00', // Burnt vermilion
	'#6655AA', // Soft indigo
	'#475569' // Slate
];

/** High-contrast neutral shades for black-and-white / grayscale journal print. */
export const GRAYSCALE_SHADES: readonly string[] = [
	'#111827',
	'#6B7280',
	'#374151',
	'#9CA3AF',
	'#1F2937',
	'#D1D5DB',
	'#4B5563',
	'#CBD5E1'
];

/** Distinct line dash styles paired with color for CVD and B&W print legibility. */
export const PUBLICATION_DASH_CYCLE: readonly string[] = [
	'solid',
	'dash',
	'dot',
	'dashdot',
	'longdash',
	'longdashdot'
];

/** Distinct Plotly scatter marker shapes paired with color for CVD/B&W legibility. */
export const PUBLICATION_MARKER_SYMBOLS: readonly string[] = [
	'circle',
	'square',
	'diamond',
	'triangle-up',
	'triangle-down',
	'cross',
	'x',
	'star',
	'hexagon',
	'pentagon'
];

/** Plotly fill patterns for bars/histograms in grayscale publication print. */
const GRAYSCALE_BAR_PATTERNS: readonly string[] = ['', '/', '\\', 'x', '.', '+', '-', '|'];

/** Okabe-Ito fluid-semantic colors aligned with `wellPlotExport.ts` and `bulkVolumes.ts`. */
const FLUID_COLORBLIND_MAP: ReadonlyArray<readonly [RegExp, string]> = [
	[/(?:^|[\s(/·-])(?:movable\s+|residual\s+|hc\s+)?gas(?:[\s)/·-]|$)/i, '#D55E00'],
	[/(?:^|[\s(/·-])(?:movable\s+|residual\s+|hc\s+)?oil(?:[\s)/·-]|$)/i, '#009E73'],
	[/(?:^|[\s(/·-])(?:water|brine|bvw|wet)(?:[\s)/·-]|$)/i, '#0072B2']
];

/**
 * Field P10 / P50 / P90 reference line styling shared by live multi-well
 * distribution plots and publication SVG exports (Okabe-Ito + distinct dashes).
 */
export const QUANTILE_REF_STYLES = {
	p10: { color: '#E69F00', dash: 'dot' },
	p50: { color: '#009E73', dash: 'dash' },
	p90: { color: '#D55E00', dash: 'dashdot' }
} as const;

const OKABE_ITO_SET = new Set(OKABE_ITO_EXTENDED.map((c) => c.toUpperCase()));

const NON_CVD_SAFE_COLORSCALES = new Set([
	'portland',
	'earth',
	'jet',
	'rainbow',
	'rdylgn',
	'rdbu',
	'picnic',
	'spectral',
	'hot',
	'electric',
	'bluered'
]);

const GRAYSCALE_COLORSCALE: ReadonlyArray<readonly [number, string]> = [
	[0, '#D1D5DB'],
	[0.5, '#6B7280'],
	[1, '#111827']
];

const ASPECT_HEIGHT_FACTORS: Record<Exclude<PublicationAspectRatio, 'match'>, number> = {
	'4:3': 0.75,
	'1:1': 1.0,
	'16:10': 0.625,
	'16:9': 0.5625,
	'2:1': 0.5
};

/** Plotly pixel scale multiplier for high-DPI raster publication exports (base 96 dpi). */
export function pngScaleForFormat(format: PublicationExportFormat): number {
	if (format === 'png-600') return 600 / 96;
	if (format === 'png-300') return 300 / 96;
	return 1;
}

/** Whole-word mnemonic replacements for journal publication notation. */
const NOTATION_REPLACEMENTS: ReadonlyArray<readonly [RegExp, string]> = [
	[/\bCPORE\b/g, 'φ core'],
	[/\bCPERM\b/g, 'k core'],
	[/\bPERM_TRANS\b/g, 'k log'],
	[/\bPERM_CLOUD_P50\b/g, 'k log'],
	[/\bPERM\b/g, 'k log'],
	[/\bPHIT\b/g, 'φt'],
	[/\bPHIE\b/g, 'φe'],
	[/\bRHO_MA\b/g, 'ρma'],
	[/\bRHOB\b/g, 'ρb'],
	[/\bNPHI\b/g, 'φN'],
	[/\bVSHALE\b/g, 'Vsh'],
	[/\bVSH\b/g, 'Vsh'],
	[/\bVCLAY\b/g, 'Vcl'],
	[/\bVCL\b/g, 'Vcl'],
	[/\bSWIRR\b/g, 'Swirr'],
	[/\bSWT\b/g, 'Swt'],
	[/\bSWE\b/g, 'Swe'],
	[/\bSW\b/g, 'Sw'],
	[/\bRT\b/g, 'Rt'],
	[/\bDTC\b/g, 'Δtc']
];

const UKCS_WELL_RE = /\b(\d+)-(\d{1,2})-([A-Za-z0-9]+)\b/g;

/** Convert physical millimetres to CSS/SVG pixels at 96 dpi. */
export function mmToPx(mm: number, dpi: number = 96): number {
	const safeMm = Number.isFinite(mm) ? Math.max(40, Math.min(300, mm)) : 120;
	return Math.round((safeMm / 25.4) * dpi);
}

/** Compute target height in mm from width, aspect preset, and optional live viewport ratio. */
export function heightMmForAspect(
	widthMm: number,
	aspect: PublicationAspectRatio,
	viewportAspect?: number | null
): number {
	if (aspect === 'match') {
		const ratio =
			typeof viewportAspect === 'number' && Number.isFinite(viewportAspect) && viewportAspect > 0
				? Math.max(0.65, Math.min(2.6, viewportAspect))
				: 4 / 3;
		return Number((widthMm / ratio).toFixed(1));
	}
	const factor = ASPECT_HEIGHT_FACTORS[aspect] ?? 0.75;
	return Number((widthMm * factor).toFixed(1));
}

/** Replace internal LAS mnemonics with publication-standard Unicode notation. */
export function formatPublicationLabel(
	text: string,
	notationStyle: PublicationNotationStyle
): string {
	if (!text || notationStyle === 'las') return text;
	let out = text;
	for (const [pattern, replacement] of NOTATION_REPLACEMENTS) {
		out = out.replace(pattern, replacement);
	}
	return out;
}

/** Format UKCS quadrant-block well names (e.g. `2-5-1` → `2/05-1`) when requested. */
export function formatPublicationWellName(
	text: string,
	wellNameStyle: PublicationWellNameStyle
): string {
	if (!text || wellNameStyle === 'raw') return text;
	return text.replace(UKCS_WELL_RE, (_m, q: string, b: string, suffix: string) => {
		const blockNum = Number.parseInt(b, 10);
		const blockStr = Number.isFinite(blockNum) ? String(blockNum).padStart(2, '0') : b;
		return `${q}/${blockStr}-${suffix}`;
	});
}

function deepClone<T>(value: T): T {
	try {
		return structuredClone(value);
	} catch {
		return JSON.parse(JSON.stringify(value));
	}
}

function rewriteTitleField(
	title: any,
	notationStyle: PublicationNotationStyle,
	wellNameStyle: PublicationWellNameStyle
): any {
	if (typeof title === 'string') {
		return formatPublicationWellName(
			formatPublicationLabel(title, notationStyle),
			wellNameStyle
		);
	}
	if (title && typeof title === 'object' && typeof title.text === 'string') {
		return {
			...title,
			text: formatPublicationWellName(
				formatPublicationLabel(title.text, notationStyle),
				wellNameStyle
			)
		};
	}
	return title;
}

interface ParsedColor {
	r: number;
	g: number;
	b: number;
	a: number | null;
	hex: string;
}

const NAMED_COLORS: Record<string, string> = {
	black: '#000000',
	white: '#FFFFFF',
	gray: '#808080',
	grey: '#808080',
	red: '#DC2626',
	green: '#16A34A',
	blue: '#2563EB',
	orange: '#EA580C',
	purple: '#7C3AED',
	teal: '#0D9488',
	cyan: '#0891B2',
	magenta: '#DB2777',
	yellow: '#EAB308'
};

function toHexByte(n: number): string {
	return Math.max(0, Math.min(255, Math.round(n)))
		.toString(16)
		.padStart(2, '0')
		.toUpperCase();
}

function parseCssColor(raw: unknown): ParsedColor | null {
	if (typeof raw !== 'string') return null;
	const s = raw.trim();
	if (!s) return null;
	const named = NAMED_COLORS[s.toLowerCase()];
	const norm = named ?? s;

	const hex6 = /^#([0-9a-f]{6})$/i.exec(norm);
	if (hex6) {
		const h = hex6[1].toUpperCase();
		return {
			r: Number.parseInt(h.slice(0, 2), 16),
			g: Number.parseInt(h.slice(2, 4), 16),
			b: Number.parseInt(h.slice(4, 6), 16),
			a: null,
			hex: `#${h}`
		};
	}

	const hex3 = /^#([0-9a-f]{3})$/i.exec(norm);
	if (hex3) {
		const [c0, c1, c2] = hex3[1].toUpperCase().split('');
		const h = `${c0}${c0}${c1}${c1}${c2}${c2}`;
		return {
			r: Number.parseInt(h.slice(0, 2), 16),
			g: Number.parseInt(h.slice(2, 4), 16),
			b: Number.parseInt(h.slice(4, 6), 16),
			a: null,
			hex: `#${h}`
		};
	}

	const rgba = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/i.exec(
		norm
	);
	if (rgba) {
		const r = Number.parseFloat(rgba[1]);
		const g = Number.parseFloat(rgba[2]);
		const b = Number.parseFloat(rgba[3]);
		const a = rgba[4] !== undefined ? Number.parseFloat(rgba[4]) : null;
		if (![r, g, b].every(Number.isFinite)) return null;
		return {
			r,
			g,
			b,
			a: a !== null && Number.isFinite(a) ? a : null,
			hex: `#${toHexByte(r)}${toHexByte(g)}${toHexByte(b)}`
		};
	}
	return null;
}

/**
 * Neutral structural colors (black, white, grays, and Tailwind Slate #0F172A–#E2E8F0)
 * have RGB chroma <= 45, whereas chromatic series colors have chroma >= 80.
 */
function isNeutralColor(parsed: ParsedColor): boolean {
	const chroma = Math.max(parsed.r, parsed.g, parsed.b) - Math.min(parsed.r, parsed.g, parsed.b);
	return chroma <= 45;
}

function formatHexWithAlpha(hex: string, alpha: number | null): string {
	if (alpha === null || alpha >= 0.999) return hex;
	const parsed = parseCssColor(hex);
	if (!parsed) return hex;
	return `rgba(${Math.round(parsed.r)}, ${Math.round(parsed.g)}, ${Math.round(parsed.b)}, ${Number(alpha.toFixed(3))})`;
}

function matchFluidColorblindHex(traceName: unknown): string | null {
	if (typeof traceName !== 'string' || !traceName.trim()) return null;
	for (const [pattern, hex] of FLUID_COLORBLIND_MAP) {
		if (pattern.test(traceName)) return hex;
	}
	return null;
}

function remapContinuousColorscale(colorscale: any, mode: PublicationPaletteMode): any {
	if (mode === 'grayscale') {
		return GRAYSCALE_COLORSCALE.map(([stop, hex]) => [stop, hex]);
	}
	if (mode === 'colorblind' && typeof colorscale === 'string') {
		if (NON_CVD_SAFE_COLORSCALES.has(colorscale.trim().toLowerCase())) {
			return 'Viridis';
		}
	}
	return colorscale;
}

function applyPublicationPalette(
	data: any[],
	layout: Record<string, any>,
	mode: PublicationPaletteMode
): void {
	if (mode === 'screen') return;

	const targetPalette = mode === 'grayscale' ? GRAYSCALE_SHADES : OKABE_ITO_EXTENDED;
	layout.colorway = [...targetPalette];

	const colorMap = new Map<string, string>();
	const usedTargets = new Set<string>();

	// Preserve colors that are already in the Okabe-Ito/Tol palette so live plots
	// using the shared colorblind-safe palette export with exact WYSIWYG parity.
	if (mode === 'colorblind') {
		const reserveIfOkabeIto = (raw: unknown) => {
			const parsed = parseCssColor(raw);
			if (parsed && OKABE_ITO_SET.has(parsed.hex)) {
				colorMap.set(parsed.hex, parsed.hex);
				usedTargets.add(parsed.hex);
			}
		};
		for (const trace of data) {
			if (!trace || typeof trace !== 'object') continue;
			reserveIfOkabeIto(trace.marker?.color);
			reserveIfOkabeIto(trace.line?.color);
			reserveIfOkabeIto(trace.fillcolor);
			if (Array.isArray(trace.marker?.color)) {
				for (const item of trace.marker.color) reserveIfOkabeIto(item);
			}
		}
		if (Array.isArray(layout.shapes)) {
			for (const shape of layout.shapes) {
				reserveIfOkabeIto(shape?.line?.color);
				reserveIfOkabeIto(shape?.fillcolor);
			}
		}
	}

	let nextSlot = 0;
	const allocTargetHex = (sourceHex: string, traceName?: unknown): string => {
		const existing = colorMap.get(sourceHex);
		if (existing) return existing;

		if (mode === 'colorblind') {
			const fluidHex = matchFluidColorblindHex(traceName);
			if (fluidHex) {
				colorMap.set(sourceHex, fluidHex);
				usedTargets.add(fluidHex);
				return fluidHex;
			}
		}

		// Prefer an unused target slot first; wrap deterministically when > palette length.
		let chosen = targetPalette[nextSlot % targetPalette.length];
		for (let tries = 0; tries < targetPalette.length; tries++) {
			const candidate = targetPalette[(nextSlot + tries) % targetPalette.length];
			if (!usedTargets.has(candidate)) {
				chosen = candidate;
				nextSlot = nextSlot + tries + 1;
				usedTargets.add(chosen);
				colorMap.set(sourceHex, chosen);
				return chosen;
			}
		}
		nextSlot += 1;
		colorMap.set(sourceHex, chosen);
		return chosen;
	};

	const remapColorValue = (raw: unknown, traceName?: unknown): unknown => {
		const parsed = parseCssColor(raw);
		if (!parsed || isNeutralColor(parsed)) return raw;
		const mappedHex = allocTargetHex(parsed.hex, traceName);
		return formatHexWithAlpha(mappedHex, parsed.a);
	};

	const chromaticLineTraces: any[] = [];
	const chromaticMarkerTraces: any[] = [];
	let barOrHistIdx = 0;

	for (const trace of data) {
		if (!trace || typeof trace !== 'object') continue;
		const traceType = String(trace.type || 'scatter').toLowerCase();
		const traceMode = String(trace.mode || '').toLowerCase();
		const isNumericColorArray =
			Array.isArray(trace.marker?.color) &&
			trace.marker.color.some((v: unknown) => typeof v === 'number');

		if (trace.colorscale !== undefined) {
			trace.colorscale = remapContinuousColorscale(trace.colorscale, mode);
		}
		if (trace.marker?.colorscale !== undefined) {
			trace.marker.colorscale = remapContinuousColorscale(trace.marker.colorscale, mode);
		}

		let traceHasChromaticColor = false;

		if (mode === 'grayscale' && (traceType === 'box' || traceType === 'violin')) {
			const rawBoxColor = trace.fillcolor ?? trace.line?.color ?? trace.marker?.color;
			const parsedBox = parseCssColor(rawBoxColor);
			if (parsedBox && !isNeutralColor(parsedBox)) {
				traceHasChromaticColor = true;
				const mappedFill = allocTargetHex(parsedBox.hex, trace.name);
				trace.fillcolor = formatHexWithAlpha(mappedFill, parsedBox.a ?? 0.72);
				trace.line = { ...(trace.line || {}), color: '#111827' };
				if (typeof trace.marker?.color === 'string') {
					trace.marker.color = '#111827';
				}
			}
		}

		if (typeof trace.marker?.color === 'string') {
			const parsed = parseCssColor(trace.marker.color);
			if (parsed && !isNeutralColor(parsed)) {
				traceHasChromaticColor = true;
				trace.marker.color = remapColorValue(trace.marker.color, trace.name);
			}
		} else if (Array.isArray(trace.marker?.color) && !isNumericColorArray) {
			trace.marker.color = trace.marker.color.map((item: unknown) => {
				const parsed = parseCssColor(item);
				if (parsed && !isNeutralColor(parsed)) {
					traceHasChromaticColor = true;
					return remapColorValue(item, trace.name);
				}
				return item;
			});
		}

		if (typeof trace.marker?.line?.color === 'string') {
			const parsed = parseCssColor(trace.marker.line.color);
			if (parsed && !isNeutralColor(parsed)) {
				traceHasChromaticColor = true;
				trace.marker.line.color =
					mode === 'grayscale' ? '#111827' : remapColorValue(trace.marker.line.color, trace.name);
			}
		}

		if (typeof trace.line?.color === 'string') {
			const parsed = parseCssColor(trace.line.color);
			if (parsed && !isNeutralColor(parsed)) {
				traceHasChromaticColor = true;
				trace.line.color = remapColorValue(trace.line.color, trace.name);
			}
		}

		if (typeof trace.fillcolor === 'string') {
			const parsed = parseCssColor(trace.fillcolor);
			if (parsed && !isNeutralColor(parsed)) {
				traceHasChromaticColor = true;
				trace.fillcolor = remapColorValue(trace.fillcolor, trace.name);
			}
		}

		// Secondary B&W print styling for bars/histograms
		if (mode === 'grayscale' && (traceType === 'bar' || traceType === 'histogram')) {
			trace.marker = {
				...(trace.marker || {}),
				line: { ...(trace.marker?.line || {}), color: '#111827', width: 1 }
			};
			if (!trace.marker.pattern) {
				const shape = GRAYSCALE_BAR_PATTERNS[barOrHistIdx % GRAYSCALE_BAR_PATTERNS.length];
				if (shape) {
					trace.marker.pattern = { shape, solidity: 0.45, fgcolor: '#111827' };
				}
			}
			barOrHistIdx += 1;
		}

		if (traceHasChromaticColor && (traceType === 'scatter' || traceType === 'scattergl')) {
			const hasLines = traceMode.includes('lines');
			const hasMarkers = traceMode.includes('markers') || (!traceMode && !hasLines);
			if (hasLines && !hasMarkers) {
				chromaticLineTraces.push(trace);
			}
			if (hasMarkers && !isNumericColorArray) {
				chromaticMarkerTraces.push(trace);
			}
		}
	}

	// Secondary visual cues for multi-line traces: if all chromatic line traces share
	// the same dash (e.g. all solid), assign distinct dash styles for CVD / B&W clarity.
	if (chromaticLineTraces.length >= 2) {
		const distinctDashes = new Set(
			chromaticLineTraces.map((t) => String(t.line?.dash || 'solid').toLowerCase())
		);
		if (distinctDashes.size === 1) {
			chromaticLineTraces.forEach((t, idx) => {
				t.line = {
					...(t.line || {}),
					dash: PUBLICATION_DASH_CYCLE[idx % PUBLICATION_DASH_CYCLE.length]
				};
			});
		}
	}

	// Secondary visual cues for categorical scatter traces: if all chromatic marker
	// traces share one symbol (e.g. default circle), assign distinct shapes.
	if (chromaticMarkerTraces.length >= 2) {
		const distinctSymbols = new Set(
			chromaticMarkerTraces.map((t) => String(t.marker?.symbol || 'circle').toLowerCase())
		);
		if (distinctSymbols.size === 1) {
			chromaticMarkerTraces.forEach((t, idx) => {
				t.marker = {
					...(t.marker || {}),
					symbol: PUBLICATION_MARKER_SYMBOLS[idx % PUBLICATION_MARKER_SYMBOLS.length]
				};
			});
		}
	}

	// Remap chromatic layout.shapes (e.g. P10 / P50 / P90 reference lines) and
	// ensure multiple chromatic reference lines get distinct dash patterns.
	if (Array.isArray(layout.shapes)) {
		const chromaticLineShapes: any[] = [];
		for (const shape of layout.shapes) {
			if (!shape || typeof shape !== 'object') continue;
			if (typeof shape.line?.color === 'string') {
				const parsed = parseCssColor(shape.line.color);
				if (parsed && !isNeutralColor(parsed)) {
					shape.line.color = remapColorValue(shape.line.color);
					if (shape.type === 'line') chromaticLineShapes.push(shape);
				}
			}
			if (typeof shape.fillcolor === 'string') {
				shape.fillcolor = remapColorValue(shape.fillcolor);
			}
		}
		if (chromaticLineShapes.length >= 2) {
			const distinctShapeDashes = new Set(
				chromaticLineShapes.map((s) => String(s.line?.dash || 'solid').toLowerCase())
			);
			if (distinctShapeDashes.size === 1) {
				const refDashes = ['dot', 'dash', 'dashdot', 'longdash', 'longdashdot', 'solid'];
				chromaticLineShapes.forEach((s, idx) => {
					s.line = {
						...(s.line || {}),
						dash: refDashes[idx % refDashes.length]
					};
				});
			}
		}
	}
}

function formatCategoricalWellArray(
	values: unknown,
	wellNameStyle: PublicationWellNameStyle
): unknown {
	if (wellNameStyle === 'raw' || !Array.isArray(values)) return values;
	let hasString = false;
	for (let i = 0; i < values.length; i++) {
		if (typeof values[i] === 'string') {
			hasString = true;
			break;
		}
	}
	if (!hasString) return values;
	return values.map((v) =>
		typeof v === 'string' ? formatPublicationWellName(v, wellNameStyle) : v
	);
}

/**
 * Build a clean, journal-ready Plotly `{ data, layout }` clone from a live plot
 * without mutating the source traces or layout.
 */
export function buildPublicationPlotlySpec(
	sourceData: readonly any[],
	sourceLayout: Record<string, any>,
	options: PublicationExportOptions
): { data: any[]; layout: Record<string, any>; widthPx: number; heightPx: number; heightMm: number } {
	const widthMm = Math.max(60, Math.min(260, Number(options.widthMm) || 170));
	const heightMm = heightMmForAspect(widthMm, options.aspectRatio, options.viewportAspect);
	const widthPx = mmToPx(widthMm);
	const heightPx = mmToPx(heightMm);
	const baseFontSize = widthMm <= 90 ? 8.5 : widthMm <= 130 ? 9.5 : widthMm <= 180 ? 10.5 : 11.5;
	const paletteMode: PublicationPaletteMode = options.paletteMode ?? 'colorblind';

	const data: any[] = deepClone(Array.isArray(sourceData) ? sourceData : []);
	let hasGroupedBoxOrViolin = false;
	for (const trace of data) {
		if (!trace || typeof trace !== 'object') continue;
		const traceType = String(trace.type || '').toLowerCase();
		if (traceType === 'box' || traceType === 'violin') {
			hasGroupedBoxOrViolin = true;
		}
		if (typeof trace.name === 'string') {
			trace.name = formatPublicationWellName(
				formatPublicationLabel(trace.name, options.notationStyle),
				options.wellNameStyle
			);
		}
		if (Array.isArray(trace.x)) {
			trace.x = formatCategoricalWellArray(trace.x, options.wellNameStyle);
		}
		if (Array.isArray(trace.y)) {
			trace.y = formatCategoricalWellArray(trace.y, options.wellNameStyle);
		}
		if (trace.textfont && typeof trace.textfont === 'object') {
			trace.textfont = { ...trace.textfont, family: PUBLICATION_FONT_FAMILY };
		}
		if (trace.marker?.colorbar) {
			if (trace.marker.colorbar.title) {
				const cbTitle = rewriteTitleField(
					trace.marker.colorbar.title,
					options.notationStyle,
					options.wellNameStyle
				);
				trace.marker.colorbar.title =
					typeof cbTitle === 'string'
						? { text: cbTitle, font: { family: PUBLICATION_FONT_FAMILY, size: baseFontSize } }
						: {
								...cbTitle,
								font: {
									...(cbTitle?.font || {}),
									family: PUBLICATION_FONT_FAMILY,
									size: baseFontSize
								}
							};
			}
			trace.marker.colorbar.tickfont = {
				...(trace.marker.colorbar.tickfont || {}),
				family: PUBLICATION_FONT_FAMILY,
				size: Math.max(8, baseFontSize - 1),
				color: '#1E293B'
			};
		}
	}

	const layout: Record<string, any> = deepClone(sourceLayout || {});
	delete layout.dragmode;
	delete layout.uirevision;
	delete layout.newshape;
	delete layout.updatemenus;
	delete layout.sliders;
	delete layout.autosize;

	applyPublicationPalette(data, layout, paletteMode);

	layout.width = widthPx;
	layout.height = heightPx;
	layout.paper_bgcolor = '#FFFFFF';
	layout.plot_bgcolor = '#FFFFFF';
	layout.font = {
		...(layout.font || {}),
		family: PUBLICATION_FONT_FAMILY,
		size: baseFontSize,
		color: '#0F172A'
	};
	layout.showlegend = options.showLegend;

	if (layout.legend && typeof layout.legend === 'object') {
		layout.legend = {
			...layout.legend,
			font: {
				...(layout.legend.font || {}),
				family: PUBLICATION_FONT_FAMILY,
				size: Math.max(8.5, baseFontSize - 0.5),
				color: '#1E293B'
			}
		};
	}

	if (hasGroupedBoxOrViolin) {
		if (layout.boxgap === undefined) layout.boxgap = 0.22;
		if (layout.boxgroupgap === undefined) layout.boxgroupgap = 0.1;
	}

	if (options.titleOverride !== undefined) {
		if (options.titleOverride && options.titleOverride.trim()) {
			layout.title = {
				text: options.titleOverride.trim(),
				font: {
					family: PUBLICATION_FONT_FAMILY,
					size: baseFontSize + 1.5,
					color: '#0F172A'
				},
				x: 0.02,
				xanchor: 'left'
			};
		} else {
			delete layout.title;
		}
	} else if (layout.title) {
		const nextTitle = rewriteTitleField(
			layout.title,
			options.notationStyle,
			options.wellNameStyle
		);
		layout.title =
			typeof nextTitle === 'string'
				? {
						text: nextTitle,
						font: {
							family: PUBLICATION_FONT_FAMILY,
							size: baseFontSize + 1.5,
							color: '#0F172A'
						}
					}
				: {
						...nextTitle,
						font: {
							...(nextTitle?.font || {}),
							family: PUBLICATION_FONT_FAMILY,
							size: baseFontSize + 1.5,
							color: '#0F172A'
						}
					};
	}

	// Clean publication axes styling across all xaxis*/yaxis* keys
	for (const key of Object.keys(layout)) {
		if (!/^[xy]axis\d*$/.test(key)) continue;
		const axis = layout[key];
		if (!axis || typeof axis !== 'object') continue;
		const legacyTitleFont =
			axis.titlefont && typeof axis.titlefont === 'object' ? axis.titlefont : null;
		delete axis.titlefont;
		if (axis.title) {
			const nextAxisTitle = rewriteTitleField(
				axis.title,
				options.notationStyle,
				options.wellNameStyle
			);
			const titleFont = {
				...(legacyTitleFont || {}),
				...(typeof nextAxisTitle === 'object' ? nextAxisTitle?.font || {} : {}),
				family: PUBLICATION_FONT_FAMILY,
				size: baseFontSize + 0.5,
				color: '#0F172A'
			};
			axis.title =
				typeof nextAxisTitle === 'string'
					? { text: nextAxisTitle, font: titleFont }
					: { ...nextAxisTitle, font: titleFont };
		}
		if (Array.isArray(axis.categoryarray)) {
			axis.categoryarray = formatCategoricalWellArray(axis.categoryarray, options.wellNameStyle);
		}
		axis.tickfont = {
			...(axis.tickfont || {}),
			family: PUBLICATION_FONT_FAMILY,
			size: Math.max(8, baseFontSize - 1),
			color: '#1E293B'
		};
		axis.automargin = true;
		axis.showline = true;
		axis.linecolor = '#334155';
		axis.linewidth = 1;
		axis.ticks = 'outside';
		axis.tickcolor = '#334155';
		axis.tickwidth = 0.8;
		axis.ticklen = 4;
		axis.gridcolor = '#E2E8F0';
		axis.gridwidth = 0.6;
		axis.zeroline = false;
	}

	if (Array.isArray(layout.annotations)) {
		layout.annotations = layout.annotations.map((ann: any) => {
			if (ann && typeof ann === 'object') {
				const nextAnn = {
					...ann,
					font: {
						...(ann.font || {}),
						family: PUBLICATION_FONT_FAMILY
					}
				};
				if (typeof ann.text === 'string') {
					nextAnn.text = formatPublicationWellName(
						formatPublicationLabel(ann.text, options.notationStyle),
						options.wellNameStyle
					);
				}
				return nextAnn;
			}
			return ann;
		});
	}

	const hasTopLegend =
		options.showLegend &&
		layout.legend?.orientation === 'h' &&
		Number(layout.legend?.y ?? 1) >= 1;
	const minTopMargin = layout.title && hasTopLegend ? 54 : hasTopLegend ? 38 : layout.title ? 34 : 18;
	layout.margin = {
		l: Math.max(48, Number(layout.margin?.l ?? 52)),
		r: Math.max(16, Math.min(28, Number(layout.margin?.r ?? 18))),
		t: Math.max(minTopMargin, Number(layout.margin?.t ?? minTopMargin)),
		b: Math.max(44, Number(layout.margin?.b ?? 46))
	};

	return { data, layout, widthPx, heightPx, heightMm };
}

/** Decode a `data:image/svg+xml,...` URI returned by `Plotly.toImage(..., { format: 'svg' })`. */
export function decodeSvgDataUrl(dataUrl: string): string {
	const raw = String(dataUrl || '');
	if (raw.startsWith('data:image/svg+xml;base64,')) {
		const b64 = raw.slice('data:image/svg+xml;base64,'.length);
		return typeof atob === 'function' ? atob(b64) : b64;
	}
	const commaIdx = raw.indexOf(',');
	if (raw.startsWith('data:image/svg+xml') && commaIdx >= 0) {
		return decodeURIComponent(raw.slice(commaIdx + 1));
	}
	return raw;
}

/**
 * Stamp physical `mm` width and height on the root `<svg>` tag while keeping
 * `viewBox` intact so vector editors import at exact journal column size.
 */
export function injectSvgPhysicalDimensions(
	svgText: string,
	widthMm: number,
	heightMm: number,
	widthPx: number,
	heightPx: number
): string {
	return svgText.replace(/<svg\b([^>]*)>/i, (_full, attrs: string) => {
		let next = attrs
			.replace(/\s+width="[^"]*"/gi, '')
			.replace(/\s+height="[^"]*"/gi, '');
		if (!/\bviewBox="/i.test(next)) {
			next += ` viewBox="0 0 ${widthPx} ${heightPx}"`;
		}
		return `<svg${next} width="${widthMm}mm" height="${heightMm}mm">`;
	});
}

/** Trigger a browser download for a UTF-8 SVG string. */
export function downloadSvgString(filename: string, svgText: string): void {
	const blob = new Blob([svgText], { type: 'image/svg+xml;charset=utf-8' });
	const objUrl = URL.createObjectURL(blob);
	const a = document.createElement('a');
	a.href = objUrl;
	a.download = filename.endsWith('.svg') ? filename : `${filename}.svg`;
	document.body.appendChild(a);
	a.click();
	a.remove();
	URL.revokeObjectURL(objUrl);
}

/** Trigger a browser download for a `data:` URI (e.g. high-DPI PNG from `Plotly.toImage`). */
export function downloadDataUrl(filename: string, dataUrl: string): void {
	const a = document.createElement('a');
	a.href = dataUrl;
	a.download = filename;
	document.body.appendChild(a);
	a.click();
	a.remove();
}
