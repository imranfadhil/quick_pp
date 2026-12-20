/**
 * Publication-grade SVG export helpers for single-panel Plotly crossplots.
 *
 * Clones the live Plotly figure specification, applies journal-ready typography,
 * physical millimetre dimensions, optional standard petrophysical notation
 * (φt, ρb, k log, etc.), and optional UKCS leading-zero well-name formatting,
 * then injects physical `mm` width/height onto the exported `<svg>` root while
 * preserving `viewBox` so Illustrator, Inkscape, Word, and Quarto import at
 * exact column width.
 */

export type PublicationNotationStyle = 'publication' | 'las';
export type PublicationWellNameStyle = 'ukcs' | 'raw';
export type PublicationAspectRatio = '4:3' | '1:1' | '16:10';

export interface PublicationExportOptions {
	widthMm: number;
	aspectRatio: PublicationAspectRatio;
	notationStyle: PublicationNotationStyle;
	wellNameStyle: PublicationWellNameStyle;
	showLegend: boolean;
	titleOverride?: string | null;
}

const ASPECT_HEIGHT_FACTORS: Record<PublicationAspectRatio, number> = {
	'4:3': 0.75,
	'1:1': 1.0,
	'16:10': 0.625
};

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

/** Compute target height in mm from width and aspect ratio. */
export function heightMmForAspect(widthMm: number, aspect: PublicationAspectRatio): number {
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

/**
 * Build a clean, journal-ready Plotly `{ data, layout }` clone from a live plot
 * without mutating the source traces or layout.
 */
export function buildPublicationPlotlySpec(
	sourceData: readonly any[],
	sourceLayout: Record<string, any>,
	options: PublicationExportOptions
): { data: any[]; layout: Record<string, any>; widthPx: number; heightPx: number; heightMm: number } {
	const widthMm = Math.max(60, Math.min(260, Number(options.widthMm) || 120));
	const heightMm = heightMmForAspect(widthMm, options.aspectRatio);
	const widthPx = mmToPx(widthMm);
	const heightPx = mmToPx(heightMm);
	const baseFontSize = widthMm <= 90 ? 9 : widthMm <= 130 ? 10 : 11;

	const data: any[] = deepClone(Array.isArray(sourceData) ? sourceData : []);
	for (const trace of data) {
		if (!trace || typeof trace !== 'object') continue;
		if (typeof trace.name === 'string') {
			trace.name = formatPublicationWellName(
				formatPublicationLabel(trace.name, options.notationStyle),
				options.wellNameStyle
			);
		}
		if (trace.marker?.colorbar?.title) {
			trace.marker.colorbar.title = rewriteTitleField(
				trace.marker.colorbar.title,
				options.notationStyle,
				options.wellNameStyle
			);
		}
	}

	const layout: Record<string, any> = deepClone(sourceLayout || {});
	delete layout.dragmode;
	delete layout.uirevision;
	delete layout.newshape;
	delete layout.updatemenus;
	delete layout.sliders;
	delete layout.autosize;

	layout.width = widthPx;
	layout.height = heightPx;
	layout.paper_bgcolor = '#FFFFFF';
	layout.plot_bgcolor = '#FFFFFF';
	layout.font = {
		...(layout.font || {}),
		family: 'DejaVu Sans, Arial, Helvetica, sans-serif',
		size: baseFontSize,
		color: '#0F172A'
	};
	layout.showlegend = options.showLegend;

	if (options.titleOverride !== undefined) {
		if (options.titleOverride && options.titleOverride.trim()) {
			layout.title = {
				text: options.titleOverride.trim(),
				font: { size: baseFontSize + 1.5, color: '#0F172A' },
				x: 0.02,
				xanchor: 'left'
			};
		} else {
			delete layout.title;
		}
	} else if (layout.title) {
		layout.title = rewriteTitleField(
			layout.title,
			options.notationStyle,
			options.wellNameStyle
		);
	}

	// Clean publication axes styling across all xaxis*/yaxis* keys
	for (const key of Object.keys(layout)) {
		if (!/^[xy]axis\d*$/.test(key)) continue;
		const axis = layout[key];
		if (!axis || typeof axis !== 'object') continue;
		if (axis.title) {
			axis.title = rewriteTitleField(
				axis.title,
				options.notationStyle,
				options.wellNameStyle
			);
		}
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
			if (ann && typeof ann === 'object' && typeof ann.text === 'string') {
				return {
					...ann,
					text: formatPublicationWellName(
						formatPublicationLabel(ann.text, options.notationStyle),
						options.wellNameStyle
					)
				};
			}
			return ann;
		});
	}

	layout.margin = {
		l: Math.max(48, Number(layout.margin?.l ?? 52)),
		r: Math.max(18, Number(layout.margin?.r ?? 20)),
		t: layout.title ? Math.max(32, Number(layout.margin?.t ?? 34)) : Math.max(16, Number(layout.margin?.t ?? 18)),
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
