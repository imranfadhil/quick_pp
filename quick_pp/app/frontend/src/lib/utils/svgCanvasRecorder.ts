/**
 * Lightweight Canvas2D-compatible SVG vector recorder for publication-grade
 * multi-well section exports.
 *
 * Replays the exact same drawing routine used by the live HTML5 Canvas2D
 * renderer into clean, standards-compliant SVG paths, rects, circles, clipPaths,
 * and text — with `rgba(...)` + `globalAlpha` normalized to hex + explicit
 * `fill-opacity`/`stroke-opacity` for Adobe Illustrator, Inkscape, and Office
 * compatibility.
 */

export interface Canvas2DLike {
	fillStyle: string | CanvasGradient | CanvasPattern;
	strokeStyle: string | CanvasGradient | CanvasPattern;
	lineWidth: number;
	lineJoin: CanvasLineJoin;
	lineCap: CanvasLineCap;
	globalAlpha: number;
	font: string;
	textAlign: CanvasTextAlign;
	textBaseline: CanvasTextBaseline;
	save(): void;
	restore(): void;
	setTransform(a: number, b: number, c: number, d: number, e: number, f: number): void;
	translate(x: number, y: number): void;
	scale(x: number, y: number): void;
	setLineDash(segments: number[]): void;
	clearRect(x: number, y: number, w: number, h: number): void;
	fillRect(x: number, y: number, w: number, h: number): void;
	strokeRect(x: number, y: number, w: number, h: number): void;
	beginPath(): void;
	moveTo(x: number, y: number): void;
	lineTo(x: number, y: number): void;
	rect(x: number, y: number, w: number, h: number): void;
	arc(
		x: number,
		y: number,
		radius: number,
		startAngle: number,
		endAngle: number,
		counterclockwise?: boolean
	): void;
	closePath(): void;
	clip(): void;
	fill(): void;
	stroke(): void;
	fillText(text: string, x: number, y: number): void;
}

export interface ParsedSvgColor {
	color: string;
	opacity: number;
}

export interface ParsedCssFont {
	weight?: string;
	style?: string;
	size: string;
	family: string;
}

export interface RecordedSvgFragment {
	defs: string[];
	body: string[];
}

export function escapeXml(text: string): string {
	return text
		.replace(/&/g, '&amp;')
		.replace(/</g, '&lt;')
		.replace(/>/g, '&gt;')
		.replace(/"/g, '&quot;')
		.replace(/'/g, '&#39;');
}

export function fmtCoord(n: number): string {
	if (!Number.isFinite(n)) return '0';
	const rounded = Math.round(n * 100) / 100;
	if (Object.is(rounded, -0)) return '0';
	return String(rounded);
}

function clampByte(n: number): number {
	return Math.max(0, Math.min(255, Math.round(n)));
}

function toHexByte(n: number): string {
	return clampByte(n).toString(16).padStart(2, '0').toUpperCase();
}

function fmtOpacity(op: number): string {
	const clamped = Math.max(0, Math.min(1, op));
	return String(Math.round(clamped * 1000) / 1000);
}

/**
 * Parse a CSS color string (`#RGB`, `#RRGGBB`, `#RRGGBBAA`, `rgb(...)`, `rgba(...)`,
 * or named color) and fold in `globalAlpha`, returning an Illustrator-safe color + opacity.
 */
export function parseCssColor(raw: string, globalAlpha: number = 1): ParsedSvgColor {
	const trimmed = raw.trim();
	const alphaBase = Number.isFinite(globalAlpha) ? Math.max(0, Math.min(1, globalAlpha)) : 1;

	if (!trimmed || trimmed.toLowerCase() === 'transparent' || trimmed.toLowerCase() === 'none') {
		return { color: 'none', opacity: 0 };
	}

	const rgbaMatch =
		/^rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)$/i.exec(
			trimmed
		);
	if (rgbaMatch) {
		const r = Number(rgbaMatch[1]);
		const g = Number(rgbaMatch[2]);
		const b = Number(rgbaMatch[3]);
		const a = rgbaMatch[4] !== undefined ? Number(rgbaMatch[4]) : 1;
		const hex = `#${toHexByte(r)}${toHexByte(g)}${toHexByte(b)}`;
		return {
			color: hex,
			opacity: Math.max(0, Math.min(1, a * alphaBase))
		};
	}

	const hex8Match = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(trimmed);
	if (hex8Match) {
		const a = parseInt(hex8Match[4], 16) / 255;
		return {
			color: `#${hex8Match[1]}${hex8Match[2]}${hex8Match[3]}`.toUpperCase(),
			opacity: Math.max(0, Math.min(1, a * alphaBase))
		};
	}

	const hex3Match = /^#([0-9a-f])([0-9a-f])([0-9a-f])$/i.exec(trimmed);
	if (hex3Match) {
		const hex =
			`#${hex3Match[1]}${hex3Match[1]}${hex3Match[2]}${hex3Match[2]}${hex3Match[3]}${hex3Match[3]}`.toUpperCase();
		return { color: hex, opacity: alphaBase };
	}

	return { color: trimmed, opacity: alphaBase };
}

/**
 * Parse a CSS Canvas2D shorthand font string like
 * `'700 10px ui-sans-serif, system-ui, sans-serif'`.
 */
export function parseCssFont(font: string): ParsedCssFont {
	const fallback: ParsedCssFont = {
		size: '10px',
		family: 'ui-sans-serif, system-ui, sans-serif'
	};
	const trimmed = font.trim();
	if (!trimmed) return fallback;

	const match =
		/^(?:(italic|oblique)\s+)?(?:(bold|bolder|lighter|[1-9]00)\s+)?([0-9.]+(?:px|pt|em|rem))\s+(.+)$/i.exec(
			trimmed
		);
	if (!match) return fallback;

	const out: ParsedCssFont = {
		size: match[3],
		family: match[4].trim()
	};
	if (match[1]) out.style = match[1].toLowerCase();
	if (match[2]) out.weight = match[2].toLowerCase();
	return out;
}

interface RecorderState {
	fillStyle: string;
	strokeStyle: string;
	lineWidth: number;
	lineJoin: CanvasLineJoin;
	lineCap: CanvasLineCap;
	globalAlpha: number;
	font: string;
	textAlign: CanvasTextAlign;
	textBaseline: CanvasTextBaseline;
	lineDash: number[];
	openGroups: number;
}

type PathOp =
	| { kind: 'M'; x: number; y: number }
	| { kind: 'L'; x: number; y: number }
	| { kind: 'Z' }
	| { kind: 'rect'; x: number; y: number; w: number; h: number }
	| {
			kind: 'arc';
			x: number;
			y: number;
			r: number;
			start: number;
			end: number;
			ccw: boolean;
	  };

interface PendingCoalescedPath {
	attrs: string;
	dParts: string[];
}

export class SvgCanvasRecorder implements Canvas2DLike {
	private state: RecorderState = {
		fillStyle: '#000000',
		strokeStyle: '#000000',
		lineWidth: 1,
		lineJoin: 'miter',
		lineCap: 'butt',
		globalAlpha: 1,
		font: '10px ui-sans-serif, system-ui, sans-serif',
		textAlign: 'start',
		textBaseline: 'alphabetic',
		lineDash: [],
		openGroups: 0
	};

	private readonly stack: RecorderState[] = [];
	private readonly defs: string[] = [];
	private readonly body: string[] = [];
	private readonly idPrefix: string;
	private clipCounter = 0;
	private pathOps: PathOp[] = [];
	private pendingPath: PendingCoalescedPath | null = null;

	constructor(idPrefix: string = 'qpp-svg') {
		this.idPrefix = idPrefix;
	}

	get fillStyle(): string | CanvasGradient | CanvasPattern {
		return this.state.fillStyle;
	}
	set fillStyle(val: string | CanvasGradient | CanvasPattern) {
		this.state.fillStyle = typeof val === 'string' ? val : '#000000';
	}

	get strokeStyle(): string | CanvasGradient | CanvasPattern {
		return this.state.strokeStyle;
	}
	set strokeStyle(val: string | CanvasGradient | CanvasPattern) {
		this.state.strokeStyle = typeof val === 'string' ? val : '#000000';
	}

	get lineWidth(): number {
		return this.state.lineWidth;
	}
	set lineWidth(val: number) {
		if (Number.isFinite(val) && val >= 0) this.state.lineWidth = val;
	}

	get lineJoin(): CanvasLineJoin {
		return this.state.lineJoin;
	}
	set lineJoin(val: CanvasLineJoin) {
		this.state.lineJoin = val;
	}

	get lineCap(): CanvasLineCap {
		return this.state.lineCap;
	}
	set lineCap(val: CanvasLineCap) {
		this.state.lineCap = val;
	}

	get globalAlpha(): number {
		return this.state.globalAlpha;
	}
	set globalAlpha(val: number) {
		if (Number.isFinite(val)) this.state.globalAlpha = Math.max(0, Math.min(1, val));
	}

	get font(): string {
		return this.state.font;
	}
	set font(val: string) {
		this.state.font = val;
	}

	get textAlign(): CanvasTextAlign {
		return this.state.textAlign;
	}
	set textAlign(val: CanvasTextAlign) {
		this.state.textAlign = val;
	}

	get textBaseline(): CanvasTextBaseline {
		return this.state.textBaseline;
	}
	set textBaseline(val: CanvasTextBaseline) {
		this.state.textBaseline = val;
	}

	private flushPendingPath(): void {
		if (!this.pendingPath) return;
		const d = this.pendingPath.dParts.join(' ');
		if (d) {
			this.body.push(`<path d="${d}" ${this.pendingPath.attrs}/>`);
		}
		this.pendingPath = null;
	}

	private pushElement(el: string): void {
		this.flushPendingPath();
		this.body.push(el);
	}

	private pushCoalescedPath(d: string, attrs: string): void {
		if (!d) return;
		if (this.pendingPath && this.pendingPath.attrs === attrs) {
			this.pendingPath.dParts.push(d);
		} else {
			this.flushPendingPath();
			this.pendingPath = { attrs, dParts: [d] };
		}
	}

	save(): void {
		this.flushPendingPath();
		this.stack.push({
			...this.state,
			lineDash: [...this.state.lineDash]
		});
		this.state.openGroups = 0;
	}

	restore(): void {
		this.flushPendingPath();
		for (let i = 0; i < this.state.openGroups; i++) {
			this.body.push('</g>');
		}
		const prev = this.stack.pop();
		if (prev) {
			this.state = prev;
		} else {
			this.state.openGroups = 0;
		}
	}

	setTransform(a: number, b: number, c: number, d: number, e: number, f: number): void {
		// Identity or pure DPR reset is a no-op in vector coordinates; emit transform only if non-identity.
		if (a === 1 && b === 0 && c === 0 && d === 1 && e === 0 && f === 0) return;
		if (b === 0 && c === 0 && e === 0 && f === 0 && a === d) return;
		this.pushElement(
			`<g transform="matrix(${fmtCoord(a)} ${fmtCoord(b)} ${fmtCoord(c)} ${fmtCoord(d)} ${fmtCoord(e)} ${fmtCoord(f)})">`
		);
		this.state.openGroups += 1;
	}

	translate(x: number, y: number): void {
		if (!Number.isFinite(x) || !Number.isFinite(y) || (x === 0 && y === 0)) return;
		this.pushElement(`<g transform="translate(${fmtCoord(x)}, ${fmtCoord(y)})">`);
		this.state.openGroups += 1;
	}

	scale(x: number, y: number): void {
		if (!Number.isFinite(x) || !Number.isFinite(y) || (x === 1 && y === 1)) return;
		this.pushElement(`<g transform="scale(${fmtCoord(x)}, ${fmtCoord(y)})">`);
		this.state.openGroups += 1;
	}

	setLineDash(segments: number[]): void {
		this.state.lineDash = segments.filter((n) => Number.isFinite(n) && n >= 0);
	}

	clearRect(_x: number, _y: number, _w: number, _h: number): void {
		// No-op in SVG vector recording
	}

	fillRect(x: number, y: number, w: number, h: number): void {
		if (![x, y, w, h].every(Number.isFinite) || w <= 0 || h <= 0) return;
		const parsed = parseCssColor(this.state.fillStyle, this.state.globalAlpha);
		if (parsed.color === 'none' || parsed.opacity <= 0) return;
		const opAttr = parsed.opacity < 0.999 ? ` fill-opacity="${fmtOpacity(parsed.opacity)}"` : '';
		this.pushElement(
			`<rect x="${fmtCoord(x)}" y="${fmtCoord(y)}" width="${fmtCoord(w)}" height="${fmtCoord(h)}" fill="${escapeXml(parsed.color)}"${opAttr}/>`
		);
	}

	strokeRect(x: number, y: number, w: number, h: number): void {
		if (![x, y, w, h].every(Number.isFinite) || w <= 0 || h <= 0) return;
		const parsed = parseCssColor(this.state.strokeStyle, this.state.globalAlpha);
		if (parsed.color === 'none' || parsed.opacity <= 0 || this.state.lineWidth <= 0) return;
		const attrs = this.buildStrokeAttrs(parsed);
		this.pushElement(
			`<rect x="${fmtCoord(x)}" y="${fmtCoord(y)}" width="${fmtCoord(w)}" height="${fmtCoord(h)}" fill="none" ${attrs}/>`
		);
	}

	beginPath(): void {
		this.pathOps = [];
	}

	moveTo(x: number, y: number): void {
		if (!Number.isFinite(x) || !Number.isFinite(y)) return;
		this.pathOps.push({ kind: 'M', x, y });
	}

	lineTo(x: number, y: number): void {
		if (!Number.isFinite(x) || !Number.isFinite(y)) return;
		this.pathOps.push({ kind: 'L', x, y });
	}

	rect(x: number, y: number, w: number, h: number): void {
		if (![x, y, w, h].every(Number.isFinite) || w <= 0 || h <= 0) return;
		this.pathOps.push({ kind: 'rect', x, y, w, h });
	}

	arc(
		x: number,
		y: number,
		radius: number,
		startAngle: number,
		endAngle: number,
		counterclockwise: boolean = false
	): void {
		if (![x, y, radius, startAngle, endAngle].every(Number.isFinite) || radius <= 0) return;
		this.pathOps.push({
			kind: 'arc',
			x,
			y,
			r: radius,
			start: startAngle,
			end: endAngle,
			ccw: counterclockwise
		});
	}

	closePath(): void {
		this.pathOps.push({ kind: 'Z' });
	}

	clip(): void {
		if (this.pathOps.length === 0) return;
		const clipId = `${this.idPrefix}-clip-${++this.clipCounter}`;
		const allRects = this.pathOps.every((op) => op.kind === 'rect');
		let inner = '';
		if (allRects) {
			inner = this.pathOps
				.map((op) => {
					const r = op as Extract<PathOp, { kind: 'rect' }>;
					return `<rect x="${fmtCoord(r.x)}" y="${fmtCoord(r.y)}" width="${fmtCoord(r.w)}" height="${fmtCoord(r.h)}"/>`;
				})
				.join('');
		} else {
			const d = this.buildPathData();
			if (!d) return;
			inner = `<path d="${d}"/>`;
		}
		this.defs.push(`<clipPath id="${clipId}">${inner}</clipPath>`);
		this.pushElement(`<g clip-path="url(#${clipId})">`);
		this.state.openGroups += 1;
	}

	fill(): void {
		if (this.pathOps.length === 0) return;
		const parsed = parseCssColor(this.state.fillStyle, this.state.globalAlpha);
		if (parsed.color === 'none' || parsed.opacity <= 0) return;
		const opAttr = parsed.opacity < 0.999 ? ` fill-opacity="${fmtOpacity(parsed.opacity)}"` : '';
		const fillAttrs = `fill="${escapeXml(parsed.color)}"${opAttr}`;

		const fullCircle = this.asSingleFullCircle();
		if (fullCircle) {
			this.pushElement(
				`<circle cx="${fmtCoord(fullCircle.x)}" cy="${fmtCoord(fullCircle.y)}" r="${fmtCoord(fullCircle.r)}" ${fillAttrs}/>`
			);
			return;
		}

		const d = this.buildPathData();
		if (!d) return;
		this.pushCoalescedPath(d, fillAttrs);
	}

	stroke(): void {
		if (this.pathOps.length === 0) return;
		const parsed = parseCssColor(this.state.strokeStyle, this.state.globalAlpha);
		if (parsed.color === 'none' || parsed.opacity <= 0 || this.state.lineWidth <= 0) return;
		const strokeAttrs = `fill="none" ${this.buildStrokeAttrs(parsed)}`;

		const fullCircle = this.asSingleFullCircle();
		if (fullCircle) {
			this.pushElement(
				`<circle cx="${fmtCoord(fullCircle.x)}" cy="${fmtCoord(fullCircle.y)}" r="${fmtCoord(fullCircle.r)}" ${strokeAttrs}/>`
			);
			return;
		}

		const d = this.buildPathData();
		if (!d) return;
		this.pushCoalescedPath(d, strokeAttrs);
	}

	fillText(text: string, x: number, y: number): void {
		if (!text || !Number.isFinite(x) || !Number.isFinite(y)) return;
		const parsed = parseCssColor(this.state.fillStyle, this.state.globalAlpha);
		if (parsed.color === 'none' || parsed.opacity <= 0) return;

		const fontInfo = parseCssFont(this.state.font);
		const anchor =
			this.state.textAlign === 'center'
				? 'middle'
				: this.state.textAlign === 'right' || this.state.textAlign === 'end'
					? 'end'
					: 'start';
		const baseline =
			this.state.textBaseline === 'middle'
				? 'central'
				: this.state.textBaseline === 'top' || this.state.textBaseline === 'hanging'
					? 'hanging'
					: this.state.textBaseline === 'bottom'
						? 'text-after-edge'
						: undefined;

		const attrs: string[] = [
			`x="${fmtCoord(x)}"`,
			`y="${fmtCoord(y)}"`,
			`fill="${escapeXml(parsed.color)}"`
		];
		if (parsed.opacity < 0.999) attrs.push(`fill-opacity="${fmtOpacity(parsed.opacity)}"`);
		if (anchor !== 'start') attrs.push(`text-anchor="${anchor}"`);
		if (baseline) attrs.push(`dominant-baseline="${baseline}"`);
		attrs.push(`font-size="${escapeXml(fontInfo.size)}"`);
		if (fontInfo.weight) attrs.push(`font-weight="${escapeXml(fontInfo.weight)}"`);
		if (fontInfo.style) attrs.push(`font-style="${escapeXml(fontInfo.style)}"`);
		attrs.push(`font-family="${escapeXml(fontInfo.family)}"`);

		this.pushElement(`<text ${attrs.join(' ')}>${escapeXml(text)}</text>`);
	}

	private buildStrokeAttrs(parsed: ParsedSvgColor): string {
		const attrs: string[] = [
			`stroke="${escapeXml(parsed.color)}"`,
			`stroke-width="${fmtCoord(this.state.lineWidth)}"`
		];
		if (parsed.opacity < 0.999) {
			attrs.push(`stroke-opacity="${fmtOpacity(parsed.opacity)}"`);
		}
		if (this.state.lineJoin && this.state.lineJoin !== 'miter') {
			attrs.push(`stroke-linejoin="${this.state.lineJoin}"`);
		}
		if (this.state.lineCap && this.state.lineCap !== 'butt') {
			attrs.push(`stroke-linecap="${this.state.lineCap}"`);
		}
		if (this.state.lineDash.length > 0) {
			attrs.push(`stroke-dasharray="${this.state.lineDash.map(fmtCoord).join(' ')}"`);
		}
		return attrs.join(' ');
	}

	private asSingleFullCircle(): Extract<PathOp, { kind: 'arc' }> | null {
		if (this.pathOps.length !== 1) return null;
		const op = this.pathOps[0];
		if (op.kind !== 'arc') return null;
		if (Math.abs(op.end - op.start) >= Math.PI * 2 - 1e-4) return op;
		return null;
	}

	private buildPathData(): string {
		const parts: string[] = [];
		for (const op of this.pathOps) {
			if (op.kind === 'M') {
				parts.push(`M${fmtCoord(op.x)} ${fmtCoord(op.y)}`);
			} else if (op.kind === 'L') {
				parts.push(`L${fmtCoord(op.x)} ${fmtCoord(op.y)}`);
			} else if (op.kind === 'Z') {
				parts.push('Z');
			} else if (op.kind === 'rect') {
				const x0 = fmtCoord(op.x);
				const y0 = fmtCoord(op.y);
				const x1 = fmtCoord(op.x + op.w);
				const y1 = fmtCoord(op.y + op.h);
				parts.push(`M${x0} ${y0}L${x1} ${y0}L${x1} ${y1}L${x0} ${y1}Z`);
			} else if (op.kind === 'arc') {
				const full = Math.abs(op.end - op.start) >= Math.PI * 2 - 1e-4;
				if (full) {
					const xL = fmtCoord(op.x - op.r);
					const xR = fmtCoord(op.x + op.r);
					const cy = fmtCoord(op.y);
					const r = fmtCoord(op.r);
					parts.push(`M${xL} ${cy}A${r} ${r} 0 1 0 ${xR} ${cy}A${r} ${r} 0 1 0 ${xL} ${cy}Z`);
				} else {
					const sx = op.x + op.r * Math.cos(op.start);
					const sy = op.y + op.r * Math.sin(op.start);
					const ex = op.x + op.r * Math.cos(op.end);
					const ey = op.y + op.r * Math.sin(op.end);
					const delta = op.ccw ? op.start - op.end : op.end - op.start;
					const normDelta = ((delta % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
					const largeArc = normDelta > Math.PI ? 1 : 0;
					const sweep = op.ccw ? 0 : 1;
					const r = fmtCoord(op.r);
					parts.push(
						`M${fmtCoord(sx)} ${fmtCoord(sy)}A${r} ${r} 0 ${largeArc} ${sweep} ${fmtCoord(ex)} ${fmtCoord(ey)}`
					);
				}
			}
		}
		return parts.join('');
	}

	/** Finalize any open groups / pending paths and return `{ defs, body }`. */
	finalize(): RecordedSvgFragment {
		this.flushPendingPath();
		while (this.stack.length > 0 || this.state.openGroups > 0) {
			for (let i = 0; i < this.state.openGroups; i++) {
				this.body.push('</g>');
			}
			const prev = this.stack.pop();
			if (prev) {
				this.state = prev;
			} else {
				this.state.openGroups = 0;
			}
		}
		return {
			defs: [...this.defs],
			body: [...this.body]
		};
	}
}

/**
 * Extract `<defs>` content and inner markup from a serialized `<svg>...</svg>`
 * overlay string so it can be cleanly layered inside a single composite SVG.
 */
export function splitSerializedSvgOverlay(svgMarkup: string): { defs: string; body: string } {
	const innerMatch = /<svg\b[^>]*>([\s\S]*?)<\/svg>/i.exec(svgMarkup.trim());
	const inner = innerMatch ? innerMatch[1] : svgMarkup;
	const defsChunks: string[] = [];
	const body = inner
		.replace(/<defs\b[^>]*>([\s\S]*?)<\/defs>/gi, (_full, content: string) => {
			if (content.trim()) defsChunks.push(content.trim());
			return '';
		})
		.trim();
	return {
		defs: defsChunks.join('\n'),
		body
	};
}

/**
 * Normalize `fill="rgba(r,g,b,a)"` / `stroke="rgba(r,g,b,a)"` attributes inside
 * serialized SVG overlay markup to hex + `fill-opacity`/`stroke-opacity` for
 * vector-editor compatibility, multiplying into any existing `*-opacity` attribute
 * so duplicate XML attributes are never produced.
 */
export function normalizeSvgRgbaAttributes(markup: string): string {
	return markup.replace(/<[a-zA-Z][\w:-]*\b[^>]*>/g, (tag) => {
		let next = tag;
		for (const attr of ['fill', 'stroke'] as const) {
			const rgbaRe = new RegExp(
				`\\b${attr}="rgba\\(\\s*([0-9.]+)\\s*,\\s*([0-9.]+)\\s*,\\s*([0-9.]+)\\s*,\\s*([0-9.]+)\\s*\\)"`,
				'i'
			);
			const match = rgbaRe.exec(next);
			if (!match) continue;
			const hex = `#${toHexByte(Number(match[1]))}${toHexByte(Number(match[2]))}${toHexByte(Number(match[3]))}`;
			let opacity = Math.max(0, Math.min(1, Number(match[4])));

			const opRe = new RegExp(`\\s+${attr}-opacity="([^"]*)"`, 'i');
			const existingOp = opRe.exec(next);
			if (existingOp) {
				const parsedExisting = Number(existingOp[1]);
				if (Number.isFinite(parsedExisting)) {
					opacity = Math.max(0, Math.min(1, opacity * parsedExisting));
				}
				next = next.replace(opRe, '');
			}

			const opAttr = opacity < 0.999 ? ` ${attr}-opacity="${fmtOpacity(opacity)}"` : '';
			next = next.replace(rgbaRe, `${attr}="${hex}"${opAttr}`);
		}
		return next;
	});
}

export interface ComposeWellSectionSvgOptions {
	width: number;
	headerHeight: number;
	plotHeight: number;
	headerFragment: RecordedSvgFragment;
	curvesFragment: RecordedSvgFragment;
	overlaySvgMarkup?: string;
	overlayFragment?: RecordedSvgFragment;
	titleHeight?: number;
	titleFragment?: RecordedSvgFragment;
	footerHeight?: number;
	footerFragment?: RecordedSvgFragment;
	title?: string;
}

/**
 * Compose a standalone, multi-layer publication SVG combining:
 *  - Optional publication title & index-map banner (`#well-section-title`)
 *  - Vector header strip (`#well-section-header`)
 *  - Vector log curves, fills & markers (`#well-section-curves`)
 *  - Vector correlation polygons, tops, contacts, faults & depth axis (`#well-section-overlay`)
 *  - Optional symbology legend footer (`#well-section-legend`)
 */
export function composeWellSectionSvg(opts: ComposeWellSectionSvgOptions): string {
	const width = Math.max(1, Math.floor(opts.width));
	const titleH = Math.max(0, Math.floor(opts.titleHeight ?? 0));
	const headerH = Math.max(0, Math.floor(opts.headerHeight));
	const plotH = Math.max(1, Math.floor(opts.plotHeight));
	const footerH = Math.max(0, Math.floor(opts.footerHeight ?? 0));
	const totalH = titleH + headerH + plotH + footerH;

	const headerY = titleH;
	const plotY = titleH + headerH;
	const footerY = titleH + headerH + plotH;

	let overlayDefs = '';
	let overlayLines: string[] = [];
	if (opts.overlayFragment) {
		overlayDefs = opts.overlayFragment.defs.join('\n    ');
		overlayLines = opts.overlayFragment.body.map((line) => `    ${line}`);
	} else if (opts.overlaySvgMarkup) {
		const overlayParts = splitSerializedSvgOverlay(opts.overlaySvgMarkup);
		overlayDefs = normalizeSvgRgbaAttributes(overlayParts.defs);
		const overlayBody = normalizeSvgRgbaAttributes(overlayParts.body);
		if (overlayBody) overlayLines = [`    ${overlayBody}`];
	}

	const allDefs = [
		...(opts.titleFragment?.defs ?? []),
		...opts.headerFragment.defs,
		...opts.curvesFragment.defs,
		...(overlayDefs ? [overlayDefs] : []),
		...(opts.footerFragment?.defs ?? [])
	].filter(Boolean);

	const titleTag = opts.title ? `  <title>${escapeXml(opts.title)}</title>\n` : '';
	const defsBlock =
		allDefs.length > 0 ? `  <defs>\n    ${allDefs.join('\n    ')}\n  </defs>\n` : '';

	const layers: string[] = [];
	if (titleH > 0 && opts.titleFragment) {
		layers.push(`  <g id="well-section-title">`);
		layers.push(...opts.titleFragment.body.map((line) => `    ${line}`));
		layers.push(`  </g>`);
	}
	layers.push(
		headerY > 0
			? `  <g id="well-section-header" transform="translate(0, ${headerY})">`
			: `  <g id="well-section-header">`
	);
	layers.push(...opts.headerFragment.body.map((line) => `    ${line}`));
	layers.push(`  </g>`);
	layers.push(`  <g id="well-section-curves" transform="translate(0, ${plotY})">`);
	layers.push(...opts.curvesFragment.body.map((line) => `    ${line}`));
	layers.push(`  </g>`);
	layers.push(`  <g id="well-section-overlay" transform="translate(0, ${plotY})">`);
	layers.push(...overlayLines);
	layers.push(`  </g>`);
	if (footerH > 0 && opts.footerFragment) {
		layers.push(`  <g id="well-section-legend" transform="translate(0, ${footerY})">`);
		layers.push(...opts.footerFragment.body.map((line) => `    ${line}`));
		layers.push(`  </g>`);
	}

	return [
		'<?xml version="1.0" encoding="UTF-8"?>',
		`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${totalH}" viewBox="0 0 ${width} ${totalH}" font-family="ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, sans-serif">`,
		`${titleTag}${defsBlock}  <rect x="0" y="0" width="${width}" height="${totalH}" fill="#FFFFFF"/>`,
		...layers,
		'</svg>'
	].join('\n');
}
