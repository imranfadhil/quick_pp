/**
 * Decoupled Log-Viewer Viewport State (Svelte 5 Runes).
 *
 * Isolates transient UI viewport concerns (visible depth window, cursor depth,
 * zoom/pan history, active depth index domain) from persistent curve and
 * provenance repositories in `wellData.svelte.ts`.
 */

export type ViewportDepthDomain = 'MD' | 'TVDSS';

export interface DepthWindow {
	top: number;
	bottom: number;
}

class ViewportState {
	depthDomain = $state<ViewportDepthDomain>('MD');
	wellDepthMin = $state<number | null>(null);
	wellDepthMax = $state<number | null>(null);
	depthMin = $state<number | null>(null);
	depthMax = $state<number | null>(null);
	cursorMd = $state<number | null>(null);
	cursorTvdss = $state<number | null>(null);
	trackPixelHeight = $state<number>(900);
	history = $state<DepthWindow[]>([]);

	get visibleSpan(): number | null {
		if (this.depthMin === null || this.depthMax === null) return null;
		return Math.max(0, this.depthMax - this.depthMin);
	}

	get isZoomed(): boolean {
		if (
			this.depthMin === null ||
			this.depthMax === null ||
			this.wellDepthMin === null ||
			this.wellDepthMax === null
		) {
			return false;
		}
		return (
			this.depthMin > this.wellDepthMin + 1e-6 || this.depthMax < this.wellDepthMax - 1e-6
		);
	}

	setWellBounds(top: number, bottom: number) {
		if (!Number.isFinite(top) || !Number.isFinite(bottom)) return;
		const lo = Math.min(top, bottom);
		const hi = Math.max(top, bottom);
		this.wellDepthMin = lo;
		this.wellDepthMax = hi;
		this.depthMin = lo;
		this.depthMax = hi;
		this.history = [];
	}

	setDepthWindow(top: number, bottom: number, pushHistory = true) {
		if (!Number.isFinite(top) || !Number.isFinite(bottom)) return;
		let lo = Math.min(top, bottom);
		let hi = Math.max(top, bottom);
		if (hi <= lo) return;

		if (this.wellDepthMin !== null) lo = Math.max(this.wellDepthMin, lo);
		if (this.wellDepthMax !== null) hi = Math.min(this.wellDepthMax, hi);
		if (hi <= lo) return;

		if (pushHistory && this.depthMin !== null && this.depthMax !== null) {
			this.history = [...this.history.slice(-19), { top: this.depthMin, bottom: this.depthMax }];
		}
		this.depthMin = lo;
		this.depthMax = hi;
	}

	zoomByFactor(factor: number, anchorDepth?: number) {
		if (!Number.isFinite(factor) || factor <= 0) return;
		if (this.depthMin === null || this.depthMax === null) return;
		const span = this.depthMax - this.depthMin;
		if (span <= 0) return;

		const anchor =
			anchorDepth !== undefined && Number.isFinite(anchorDepth)
				? Math.min(this.depthMax, Math.max(this.depthMin, anchorDepth))
				: this.depthMin + 0.5 * span;
		const frac = (anchor - this.depthMin) / span;
		const newSpan = Math.max(0.5, span * factor);
		this.setDepthWindow(anchor - frac * newSpan, anchor + (1 - frac) * newSpan, true);
	}

	panByDelta(deltaDepth: number) {
		if (!Number.isFinite(deltaDepth) || this.depthMin === null || this.depthMax === null) return;
		const span = this.depthMax - this.depthMin;
		let lo = this.depthMin + deltaDepth;
		let hi = this.depthMax + deltaDepth;
		if (this.wellDepthMin !== null && lo < this.wellDepthMin) {
			lo = this.wellDepthMin;
			hi = Math.min(this.wellDepthMax ?? hi, lo + span);
		}
		if (this.wellDepthMax !== null && hi > this.wellDepthMax) {
			hi = this.wellDepthMax;
			lo = Math.max(this.wellDepthMin ?? lo, hi - span);
		}
		this.depthMin = lo;
		this.depthMax = hi;
	}

	stepBackZoom(): boolean {
		if (this.history.length === 0) return false;
		const prev = this.history[this.history.length - 1];
		this.history = this.history.slice(0, -1);
		this.depthMin = prev.top;
		this.depthMax = prev.bottom;
		return true;
	}

	resetViewport() {
		if (this.wellDepthMin !== null && this.wellDepthMax !== null) {
			this.depthMin = this.wellDepthMin;
			this.depthMax = this.wellDepthMax;
		}
		this.history = [];
	}

	setCursor(md: number | null, tvdss: number | null = null) {
		this.cursorMd = md !== null && Number.isFinite(md) ? md : null;
		this.cursorTvdss = tvdss !== null && Number.isFinite(tvdss) ? tvdss : null;
	}

	setDepthDomain(domain: ViewportDepthDomain) {
		this.depthDomain = domain;
	}

	setTrackPixelHeight(px: number) {
		if (Number.isFinite(px) && px >= 100) {
			this.trackPixelHeight = Math.round(px);
		}
	}
}

export const viewportState = new ViewportState();
