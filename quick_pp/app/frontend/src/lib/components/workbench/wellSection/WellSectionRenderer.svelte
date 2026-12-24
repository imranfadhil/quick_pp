<script lang="ts">
	import { browser } from '$app/environment';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { downloadSvgString } from '$lib/utils/crossplotExport';
	import { depthAxisTicks, depthFromMeters } from '$lib/utils/depthUnits';
	import { fmtNum } from '$lib/utils/formatters';
	import { satBasisCurves } from '$lib/utils/satBasis';
	import {
		composeWellSectionSvg,
		SvgCanvasRecorder,
		type Canvas2DLike
	} from '$lib/utils/svgCanvasRecorder';
	import {
		grEarthFillColor,
		isDepthInIntervals,
		mapLinearX,
		mapLogX,
		rockTypeColor,
		zoneCorrelationColor,
		type CorrelationLink,
		type CorrelationPolygon,
		type WellDatumResolution,
		type WellSectionDatumMode,
		type WellSectionPreset,
		type WellSectionWellData,
		type WellSectionZoneDisplayMode,
		type WellZoneInterval
	} from '$lib/utils/multiWellSection';
	import type { WellColumnLayout } from './WellSectionHeader.svelte';

	interface Props {
		columns: WellColumnLayout[];
		axisWidth: number;
		totalWidth: number;
		yDomain: [number, number];
		datumMode: WellSectionDatumMode;
		flattenTopName: string;
		useTvd: boolean;
		preset: WellSectionPreset;
		qaqcCurve: string;
		zoneDisplayMode: WellSectionZoneDisplayMode;
		datumOffsets: Map<string, WellDatumResolution>;
		zoneIntervalsByWell: Map<string, WellZoneInterval[]>;
		correlationLinks: CorrelationLink[];
		correlationPolygons: CorrelationPolygon[];
		faultBreakAfterIndices: number[];
		liveShfLookup: Map<string, { depths: number[]; values: number[] }>;
		wellEffectiveFwlMap: Map<string, number | null>;
		wellEffectiveGocMap: Map<string, number | null>;
		showCorrelationLines: boolean;
		showZoneShading: boolean;
		showTops: boolean;
		showContacts: boolean;
		showPerfs: boolean;
		showMarkers: boolean;
		showPhit: boolean;
		showInspectionLine: boolean;
		isInspectionLocked: boolean;
		lockedDepth: number | null;
		cursorDepth: number | null;
		hoveredWellName: string | null;
		activePickTargetSystem: string | null;
		activePickTargetIs3Phase: boolean;
		onyrangechange: (next: [number, number]) => void;
		onresetzoom: () => void;
		onpointerdepth: (depth: number | null, wellName: string | null) => void;
		onselectwell: (wellName: string) => void;
		onexpandwell: (wellName: string) => void;
		onsetfwl: (tvdss: number) => void;
		onsetgoc: (tvdss: number) => void;
		onunlockinspection: () => void;
	}

	let {
		columns,
		axisWidth,
		totalWidth,
		yDomain,
		datumMode,
		flattenTopName,
		useTvd,
		preset,
		qaqcCurve,
		zoneDisplayMode,
		datumOffsets,
		zoneIntervalsByWell,
		correlationLinks,
		correlationPolygons,
		faultBreakAfterIndices,
		liveShfLookup,
		wellEffectiveFwlMap,
		wellEffectiveGocMap,
		showCorrelationLines,
		showZoneShading,
		showTops,
		showContacts,
		showPerfs,
		showMarkers,
		showPhit,
		showInspectionLine,
		isInspectionLocked,
		lockedDepth,
		cursorDepth,
		hoveredWellName,
		activePickTargetSystem,
		activePickTargetIs3Phase,
		onyrangechange,
		onresetzoom,
		onpointerdepth,
		onselectwell,
		onexpandwell,
		onsetfwl,
		onsetgoc,
		onunlockinspection
	}: Props = $props();

	const PAD_TOP = 10;
	const PAD_BOTTOM = 14;

	let containerEl = $state<HTMLDivElement | null>(null);
	let canvasEl = $state<HTMLCanvasElement | null>(null);
	let svgEl = $state<SVGSVGElement | null>(null);
	let viewportHeight = $state<number>(480);

	// Pan interaction state
	let isDragging = $state(false);
	let dragStartY = 0;
	let dragStartDomain: [number, number] = [0, 100];

	let basisInfo = $derived(satBasisCurves(projectData.poroSatBasis));

	let plotHeight = $derived(Math.max(120, viewportHeight - PAD_TOP - PAD_BOTTOM));

	function yToPx(d: number): number {
		const [yMin, yMax] = yDomain;
		const span = yMax - yMin;
		if (!Number.isFinite(span) || Math.abs(span) < 1e-6) return PAD_TOP;
		return PAD_TOP + ((d - yMin) / span) * plotHeight;
	}

	function pxToY(py: number): number {
		const [yMin, yMax] = yDomain;
		const frac = (py - PAD_TOP) / Math.max(1, plotHeight);
		return yMin + frac * (yMax - yMin);
	}

	// Axis ticks in current display unit
	let yTicks = $derived.by(() => {
		const [yMin, yMax] = yDomain;
		if (!Number.isFinite(yMin) || !Number.isFinite(yMax) || yMax <= yMin) return [];
		const rawTicks = depthAxisTicks([yMin, yMax], depthDisplay.unit);
		return rawTicks.tickvals
			.map((val, idx) => ({
				val,
				yPx: yToPx(val),
				label:
					rawTicks.ticktext[idx] ?? String(Math.round(depthFromMeters(val, depthDisplay.unit)))
			}))
			.filter((t) => t.yPx >= PAD_TOP - 2 && t.yPx <= PAD_TOP + plotHeight + 2);
	});

	// Measure viewport height dynamically
	$effect(() => {
		if (!browser || !containerEl) return;
		const ro = new ResizeObserver((entries) => {
			for (const entry of entries) {
				const h = Math.floor(entry.contentRect.height);
				if (h > 40) viewportHeight = h;
			}
		});
		ro.observe(containerEl);
		return () => ro.disconnect();
	});

	function findNearestDepthVal(
		sortedDepths: number[],
		values: number[],
		targetMd: number,
		maxTol: number = 2.5
	): number | undefined {
		const n = sortedDepths.length;
		if (n === 0 || !Number.isFinite(targetMd)) return undefined;
		let lo = 0;
		let hi = n - 1;
		while (lo <= hi) {
			const mid = (lo + hi) >> 1;
			const d = sortedDepths[mid];
			if (d < targetMd) lo = mid + 1;
			else if (d > targetMd) hi = mid - 1;
			else return values[mid];
		}
		let bestIdx = -1;
		let bestDiff = Infinity;
		if (lo < n) {
			const diff = Math.abs(sortedDepths[lo] - targetMd);
			if (diff < bestDiff) {
				bestDiff = diff;
				bestIdx = lo;
			}
		}
		if (hi >= 0) {
			const diff = Math.abs(sortedDepths[hi] - targetMd);
			if (diff < bestDiff) {
				bestDiff = diff;
				bestIdx = hi;
			}
		}
		return bestIdx >= 0 && bestDiff <= maxTol ? values[bestIdx] : undefined;
	}

	function qaqcScaleForCurve(curveName: string): { min: number; max: number; log: boolean } {
		const c = curveName.toUpperCase();
		if (c.includes('RHOB') || c.includes('DEN')) return { min: 1.95, max: 2.95, log: false };
		if (c.includes('NPHI') || c.includes('NEU')) return { min: -0.05, max: 0.45, log: false };
		if (c.includes('RT') || c.includes('RES') || c.includes('ILD') || c.includes('LLD'))
			return { min: 0.2, max: 2000, log: true };
		if (c.includes('DT')) return { min: 40, max: 140, log: false };
		if (c.includes('PEF')) return { min: 0, max: 10, log: false };
		return { min: 0, max: 150, log: false };
	}

	function drawPolyline(
		ctx: Canvas2DLike,
		xs: (number | null)[],
		ys: number[],
		color: string,
		lineWidth: number,
		dashed: number[] | null = null,
		gapPxThreshold: number = 22
	) {
		ctx.save();
		ctx.strokeStyle = color;
		ctx.lineWidth = lineWidth;
		ctx.lineJoin = 'round';
		ctx.lineCap = 'round';
		if (dashed) ctx.setLineDash(dashed);
		ctx.beginPath();
		let penDown = false;
		let prevY = -Infinity;
		for (let i = 0; i < ys.length; i++) {
			const x = xs[i];
			const y = ys[i];
			if (x === null || !Number.isFinite(x) || !Number.isFinite(y)) {
				penDown = false;
				continue;
			}
			if (penDown && Math.abs(y - prevY) > gapPxThreshold) {
				penDown = false;
			}
			if (!penDown) {
				ctx.moveTo(x, y);
				penDown = true;
			} else {
				ctx.lineTo(x, y);
			}
			prevY = y;
		}
		ctx.stroke();
		ctx.restore();
	}

	function drawToBaseFill(
		ctx: Canvas2DLike,
		xs: (number | null)[],
		ys: number[],
		baseX: number,
		fillStyle: string,
		gapPxThreshold: number = 22
	) {
		ctx.save();
		ctx.fillStyle = fillStyle;
		let segStart = -1;

		const flush = (endIdx: number) => {
			if (segStart < 0 || endIdx - segStart < 1) {
				segStart = -1;
				return;
			}
			ctx.beginPath();
			ctx.moveTo(baseX, ys[segStart]);
			for (let j = segStart; j <= endIdx; j++) {
				ctx.lineTo(xs[j] as number, ys[j]);
			}
			ctx.lineTo(baseX, ys[endIdx]);
			ctx.closePath();
			ctx.fill();
			segStart = -1;
		};

		let prevY = -Infinity;
		for (let i = 0; i < ys.length; i++) {
			const x = xs[i];
			const y = ys[i];
			if (x === null || !Number.isFinite(x) || !Number.isFinite(y)) {
				flush(i - 1);
				continue;
			}
			if (segStart >= 0 && Math.abs(y - prevY) > gapPxThreshold) {
				flush(i - 1);
			}
			if (segStart < 0) segStart = i;
			prevY = y;
		}
		flush(ys.length - 1);
		ctx.restore();
	}

	function drawWellCurvesInSubtracks(
		ctx: Canvas2DLike,
		col: WellColumnLayout,
		datumOffset: number,
		alpha: number
	) {
		const w = col.well;
		const axisArr = useTvd ? w.tvd : w.depths;
		const n = axisArr?.length ?? 0;
		if (n === 0) return;

		const [yMin, yMax] = yDomain;
		const yPad = (yMax - yMin) * 0.05;
		const loVis = yMin - yPad;
		const hiVis = yMax + yPad;

		// Pre-collect visible sample indices and yPx once per well
		const visIdx: number[] = [];
		const visY: number[] = [];
		for (let i = 0; i < n; i++) {
			const rawD = axisArr[i];
			if (rawD === null || rawD === undefined || !Number.isFinite(rawD)) continue;
			const effD = rawD - datumOffset;
			if (effD < loVis || effD > hiVis) continue;
			visIdx.push(i);
			visY.push(yToPx(effD));
		}
		if (visIdx.length === 0) return;

		// Compute dynamic gap threshold in px so valid downsampled intervals don't break prematurely
		let medianDy = 2;
		if (visY.length >= 3) {
			const diffs: number[] = [];
			const stepSample = Math.max(1, Math.floor(visY.length / 80));
			for (let k = stepSample; k < visY.length; k += stepSample) {
				const dy = Math.abs(visY[k] - visY[k - stepSample]);
				if (dy > 0.01) diffs.push(dy);
			}
			if (diffs.length > 0) {
				diffs.sort((a, b) => a - b);
				medianDy = diffs[Math.floor(diffs.length / 2)];
			}
		}
		const gapPx = Math.max(24, medianDy * 8);

		ctx.save();
		ctx.globalAlpha = alpha;

		const wShfMap = liveShfLookup.get(w.well_name);
		const phiArr = w.phi ?? w.phit ?? [];
		const swArr = w.sw ?? w.swt ?? [];

		for (const st of col.subtracks) {
			const sx = st.x;
			const sw = st.width;
			if (sw <= 2) continue;

			// Clip horizontally to subtrack bounds
			ctx.save();
			ctx.beginPath();
			ctx.rect(sx, PAD_TOP, sw, plotHeight);
			ctx.clip();

			if (st.id === 'gr') {
				const grArr = w.gr ?? [];
				const vclArr = w.vclay ?? [];
				const coalArr = w.vcoal ?? [];
				const bhArr = w.badhole ?? [];
				const hasGr = grArr.some((v) => v !== null && Number.isFinite(v));

				// Smooth trapezoidal earth-tone shading (eliminates stair-step blocks when zoomed in)
				for (let k = 0; k < visIdx.length; k++) {
					const idx0 = visIdx[k];
					const y0 = visY[k];
					const hasNext = k + 1 < visIdx.length;
					const idx1 = hasNext ? visIdx[k + 1] : idx0;
					const y1 = hasNext ? visY[k + 1] : y0 + 2;
					const dy = Math.abs(y1 - y0);
					const segValid = hasNext && dy <= gapPx;

					if (segValid) {
						if (hasGr) {
							const g0 = grArr[idx0];
							const g1 = grArr[idx1];
							if (
								g0 !== null &&
								g0 !== undefined &&
								Number.isFinite(g0) &&
								g1 !== null &&
								g1 !== undefined &&
								Number.isFinite(g1)
							) {
								const x0 = mapLinearX(g0, 0, 150, sx, sw);
								const x1 = mapLinearX(g1, 0, 150, sx, sw);
								ctx.fillStyle = grEarthFillColor((g0 + g1) * 0.5);
								ctx.beginPath();
								ctx.moveTo(sx, y0);
								ctx.lineTo(x0, y0);
								ctx.lineTo(x1, y1);
								ctx.lineTo(sx, y1);
								ctx.closePath();
								ctx.fill();
							}
						} else {
							const v0 = vclArr[idx0];
							const v1 = vclArr[idx1];
							if (
								v0 !== null &&
								v0 !== undefined &&
								Number.isFinite(v0) &&
								v1 !== null &&
								v1 !== undefined &&
								Number.isFinite(v1)
							) {
								const x0 = mapLinearX(v0, 0, 1, sx, sw);
								const x1 = mapLinearX(v1, 0, 1, sx, sw);
								ctx.fillStyle = 'rgba(148, 163, 184, 0.45)';
								ctx.beginPath();
								ctx.moveTo(sx, y0);
								ctx.lineTo(x0, y0);
								ctx.lineTo(x1, y1);
								ctx.lineTo(sx, y1);
								ctx.closePath();
								ctx.fill();
							}
						}
					}

					const dh = Math.min(gapPx, Math.max(1.4, dy + 0.5));
					const yTop = Math.min(y0, y1);

					// Coal seam dark charcoal fill
					const cv = coalArr[idx0];
					if (cv !== null && cv !== undefined && Number.isFinite(cv) && cv > 0.02) {
						const xC = mapLinearX(Math.min(1, cv), 0, 1, sx, sw);
						ctx.fillStyle = 'rgba(24, 24, 27, 0.85)';
						ctx.fillRect(sx, yTop, Math.max(2, xC - sx), Math.max(1.6, dh));
					}

					// Badhole warning tick on left edge (3px)
					if (bhArr[idx0] === 1) {
						ctx.fillStyle = 'rgba(220, 38, 38, 0.85)';
						ctx.fillRect(sx, yTop, 3, Math.max(1.5, dh));
					}
				}

				if (hasGr) {
					const grXs = visIdx.map((idx) => {
						const v = grArr[idx];
						return v !== null && v !== undefined && Number.isFinite(v)
							? mapLinearX(v, 0, 150, sx, sw)
							: null;
					});
					drawPolyline(ctx, grXs, visY, '#14532D', 1.25, null, gapPx);
				} else if (vclArr.length > 0) {
					const vXs = visIdx.map((idx) => {
						const v = vclArr[idx];
						return v !== null && v !== undefined && Number.isFinite(v)
							? mapLinearX(v, 0, 1, sx, sw)
							: null;
					});
					drawPolyline(ctx, vXs, visY, '#475569', 1.2, null, gapPx);
				}
			} else if (st.id === 'nphi_rhob') {
				const nphiArr = w.nphi ?? [];
				const rhobArr = w.rhob ?? [];
				// Limestone compatible scale: NPHI 0.45 (left) -> -0.15 (right); RHOB 1.95 (left) -> 2.95 (right)
				const nphiXs = visIdx.map((idx) => {
					const v = nphiArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v)
						? mapLinearX(v, 0.45, -0.15, sx, sw)
						: null;
				});
				const rhobXs = visIdx.map((idx) => {
					const v = rhobArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v)
						? mapLinearX(v, 1.95, 2.95, sx, sw)
						: null;
				});

				// Exact smooth trapezoid / bowtie crossover polygons (gas/HC crossover = gold, shale = light slate)
				const hcFill = 'rgba(250, 204, 21, 0.50)';
				const shFill = 'rgba(148, 163, 184, 0.16)';
				for (let k = 0; k < visIdx.length - 1; k++) {
					const xN0 = nphiXs[k];
					const xR0 = rhobXs[k];
					const xN1 = nphiXs[k + 1];
					const xR1 = rhobXs[k + 1];
					if (xN0 === null || xR0 === null || xN1 === null || xR1 === null) continue;
					const y0 = visY[k];
					const y1 = visY[k + 1];
					if (Math.abs(y1 - y0) > gapPx) continue;

					const d0 = xN0 - xR0; // > 0 => RHOB left of NPHI => hydrocarbon / gas crossover
					const d1 = xN1 - xR1;

					if ((d0 >= 0 && d1 >= 0) || (d0 <= 0 && d1 <= 0)) {
						ctx.fillStyle = d0 + d1 >= 0 ? hcFill : shFill;
						ctx.beginPath();
						ctx.moveTo(xR0, y0);
						ctx.lineTo(xN0, y0);
						ctx.lineTo(xN1, y1);
						ctx.lineTo(xR1, y1);
						ctx.closePath();
						ctx.fill();
					} else {
						// Exact linear intersection point where RHOB and NPHI cross
						const t = d0 / (d0 - d1);
						const yC = y0 + t * (y1 - y0);
						const xC = xR0 + t * (xR1 - xR0);

						ctx.fillStyle = d0 >= 0 ? hcFill : shFill;
						ctx.beginPath();
						ctx.moveTo(xR0, y0);
						ctx.lineTo(xN0, y0);
						ctx.lineTo(xC, yC);
						ctx.closePath();
						ctx.fill();

						ctx.fillStyle = d1 >= 0 ? hcFill : shFill;
						ctx.beginPath();
						ctx.moveTo(xC, yC);
						ctx.lineTo(xN1, y1);
						ctx.lineTo(xR1, y1);
						ctx.closePath();
						ctx.fill();
					}
				}
				drawPolyline(ctx, nphiXs, visY, '#2563EB', 1.15, [3, 2], gapPx);
				drawPolyline(ctx, rhobXs, visY, '#DC2626', 1.25, null, gapPx);
			} else if (st.id === 'badhole') {
				const bhArr = w.badhole ?? [];
				for (let k = 0; k < visIdx.length; k++) {
					const idx = visIdx[k];
					if (bhArr[idx] !== 1) continue;
					const y0 = visY[k];
					const y1 = k + 1 < visIdx.length ? visY[k + 1] : y0 + 2;
					const dh = Math.min(gapPx, Math.max(1.5, Math.abs(y1 - y0) + 0.6));
					ctx.fillStyle = 'rgba(220, 38, 38, 0.78)';
					ctx.fillRect(sx + 1, Math.min(y0, y1), Math.max(2, sw - 2), dh);
				}
			} else if (st.id === 'qaqc') {
				const rawArr = w.qaqc_raw ?? w.gr ?? [];
				const normArr = w.qaqc_norm ?? [];
				const sc = qaqcScaleForCurve(w.qaqc_curve ?? qaqcCurve);
				const mapFn = sc.log ? mapLogX : mapLinearX;
				const rawXs = visIdx.map((idx) => {
					const v = rawArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v)
						? mapFn(v, sc.min, sc.max, sx, sw)
						: null;
				});
				const normXs = visIdx.map((idx) => {
					const v = normArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v)
						? mapFn(v, sc.min, sc.max, sx, sw)
						: null;
				});
				// Smooth trapezoidal drift shading between raw and normalized
				for (let k = 0; k < visIdx.length - 1; k++) {
					const xr0 = rawXs[k];
					const xn0 = normXs[k];
					const xr1 = rawXs[k + 1];
					const xn1 = normXs[k + 1];
					if (xr0 === null || xn0 === null || xr1 === null || xn1 === null) continue;
					const y0 = visY[k];
					const y1 = visY[k + 1];
					if (Math.abs(y1 - y0) > gapPx) continue;
					ctx.fillStyle =
						xn0 + xn1 >= xr0 + xr1
							? 'rgba(37, 99, 235, 0.16)'
							: 'rgba(245, 158, 11, 0.18)';
					ctx.beginPath();
					ctx.moveTo(xr0, y0);
					ctx.lineTo(xn0, y0);
					ctx.lineTo(xn1, y1);
					ctx.lineTo(xr1, y1);
					ctx.closePath();
					ctx.fill();
				}
				drawPolyline(ctx, rawXs, visY, '#64748B', 1.15, [3, 2], gapPx);
				drawPolyline(ctx, normXs, visY, '#1D4ED8', 1.5, null, gapPx);
			} else if (st.id === 'phi_core') {
				const vclArr = w.vclay ?? [];
				const phiXs = visIdx.map((idx) => {
					const v = phiArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v)
						? mapLinearX(v, 0, 0.4, sx, sw)
						: null;
				});
				const vclXs = visIdx.map((idx) => {
					const v = vclArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v)
						? mapLinearX(v, 0, 1, sx, sw)
						: null;
				});
				if (vclArr.length > 0) {
					drawToBaseFill(ctx, vclXs, visY, sx, 'rgba(148, 163, 184, 0.22)', gapPx);
				}
				drawToBaseFill(ctx, phiXs, visY, sx, 'rgba(37, 99, 235, 0.22)', gapPx);
				drawPolyline(ctx, phiXs, visY, '#1D4ED8', 1.35, null, gapPx);

				// RCA Core Porosity dots
				if (showMarkers && w.core_samples?.length) {
					for (const cs of w.core_samples) {
						if (cs.cpore === null || !Number.isFinite(cs.cpore)) continue;
						const rawD = useTvd ? cs.tvd : cs.depth;
						if (rawD === null || !Number.isFinite(rawD)) continue;
						const py = yToPx(rawD - datumOffset);
						if (py < PAD_TOP || py > PAD_TOP + plotHeight) continue;
						const px = mapLinearX(cs.cpore, 0, 0.4, sx, sw);
						ctx.beginPath();
						ctx.arc(px, py, 2.7, 0, Math.PI * 2);
						ctx.fillStyle = '#0F172A';
						ctx.fill();
						ctx.strokeStyle = '#FFFFFF';
						ctx.lineWidth = 0.8;
						ctx.stroke();
					}
				}
			} else if (st.id === 'drt_strip') {
				const rfArr = w.rock_flag ?? [];
				const payArr = w.net_pay ?? [];
				const resArr = w.net_res ?? [];
				const hasPayStrip = payArr.some((v) => v === 1) || resArr.some((v) => v === 1);
				const rtWidth = hasPayStrip ? Math.max(4, sw - 5) : sw;

				for (let k = 0; k < visIdx.length; k++) {
					const idx = visIdx[k];
					const y0 = visY[k];
					const y1 = k + 1 < visIdx.length ? visY[k + 1] : y0 + 2;
					const dh = Math.min(gapPx, Math.max(1.4, Math.abs(y1 - y0) + 0.6));
					const yTop = Math.min(y0, y1);

					const rf = rfArr[idx];
					if (rf !== null && rf !== undefined && Number.isFinite(rf)) {
						ctx.fillStyle = rockTypeColor(rf);
						ctx.fillRect(sx + 0.5, yTop, Math.max(2, rtWidth - 1), dh);
					}
					if (hasPayStrip) {
						if (payArr[idx] === 1) {
							ctx.fillStyle = '#15803D';
							ctx.fillRect(sx + rtWidth + 0.5, yTop, 4, dh);
						} else if (resArr[idx] === 1) {
							ctx.fillStyle = '#FACC15';
							ctx.fillRect(sx + rtWidth + 0.5, yTop, 4, dh);
						}
					}
				}
			} else if (st.id === 'perm_core') {
				const permArr = w.perm ?? [];
				const permTransArr = w.perm_trans ?? [];
				const permXs = visIdx.map((idx) => {
					const v = permArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v) && v > 0
						? mapLogX(v, 0.01, 10000, sx, sw)
						: null;
				});
				const ptXs = visIdx.map((idx) => {
					const v = permTransArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v) && v > 0
						? mapLogX(v, 0.01, 10000, sx, sw)
						: null;
				});
				drawPolyline(ctx, permXs, visY, '#64748B', 1.1, [3, 2], gapPx);
				drawPolyline(ctx, ptXs, visY, '#0F766E', 1.45, null, gapPx);

				// RCA Core Permeability dots
				if (showMarkers && w.core_samples?.length) {
					for (const cs of w.core_samples) {
						if (cs.cperm === null || !Number.isFinite(cs.cperm) || cs.cperm <= 0) continue;
						const rawD = useTvd ? cs.tvd : cs.depth;
						if (rawD === null || !Number.isFinite(rawD)) continue;
						const py = yToPx(rawD - datumOffset);
						if (py < PAD_TOP || py > PAD_TOP + plotHeight) continue;
						const px = mapLogX(cs.cperm, 0.01, 10000, sx, sw);
						ctx.beginPath();
						ctx.arc(px, py, 2.7, 0, Math.PI * 2);
						ctx.fillStyle = '#0F172A';
						ctx.fill();
						ctx.strokeStyle = '#FFFFFF';
						ctx.lineWidth = 0.8;
						ctx.stroke();
					}
				}
			} else if (st.id === 'rt') {
				const rtArr = w.rt ?? [];
				const rtXs = visIdx.map((idx) => {
					const v = rtArr[idx];
					return v !== null && v !== undefined && Number.isFinite(v) && v > 0
						? mapLogX(v, 0.2, 2000, sx, sw)
						: null;
				});
				drawPolyline(ctx, rtXs, visY, '#DC2626', 1.3, null, gapPx);
			} else if (st.id === 'fluids') {
				// Fluid regime background shading (only when TVDSS is available & contacts enabled)
				if (showContacts && useTvd && w.has_tvd !== false) {
					const effFwl = wellEffectiveFwlMap.get(w.well_name) ?? null;
					const effGoc = wellEffectiveGocMap.get(w.well_name) ?? null;
					const wellTopY = yToPx((w.min_tvd ?? yMin) - datumOffset);
					const wellBotY = yToPx((w.max_tvd ?? yMax) - datumOffset);
					const clampedTop = Math.max(PAD_TOP, wellTopY);
					const clampedBot = Math.min(PAD_TOP + plotHeight, wellBotY);

					if (effFwl !== null && Number.isFinite(effFwl)) {
						const fwlY = yToPx(effFwl - datumOffset);
						const gocY =
							effGoc !== null && Number.isFinite(effGoc) ? yToPx(effGoc - datumOffset) : null;
						const hasGas = Boolean(
							w.gas_flag?.some((f) => f === 1) ||
								w.bvg?.some((v) => v !== null && Number(v) > 0.005)
						);
						const hasOil = Boolean(
							w.oil_flag?.some((f) => f === 1) ||
								w.bvo_pure?.some((v) => v !== null && Number(v) > 0.005)
						);

						if (gocY !== null && gocY < fwlY) {
							if (gocY > clampedTop) {
								ctx.fillStyle = 'rgba(239, 68, 68, 0.07)';
								ctx.fillRect(sx, clampedTop, sw, Math.min(clampedBot, gocY) - clampedTop);
							}
							const oilTop = Math.max(clampedTop, gocY);
							const oilBot = Math.min(clampedBot, fwlY);
							if (oilBot > oilTop) {
								ctx.fillStyle = 'rgba(22, 163, 74, 0.07)';
								ctx.fillRect(sx, oilTop, sw, oilBot - oilTop);
							}
						} else if (fwlY > clampedTop) {
							ctx.fillStyle =
								hasGas && !hasOil ? 'rgba(239, 68, 68, 0.07)' : 'rgba(22, 163, 74, 0.07)';
							ctx.fillRect(sx, clampedTop, sw, Math.min(clampedBot, fwlY) - clampedTop);
						}
						if (clampedBot > fwlY) {
							const wTop = Math.max(clampedTop, fwlY);
							ctx.fillStyle = 'rgba(37, 99, 235, 0.06)';
							ctx.fillRect(sx, wTop, sw, clampedBot - wTop);
						}
					}
				}

				const bvoArr = w.bvo ?? [];
				const bvgArr = w.bvg ?? [];
				const gasFlagArr = w.gas_flag ?? [];
				const shfSavedArr = w.shf ?? [];
				const bvohSavedArr = w.bvoh ?? [];

				const bvoXs: (number | null)[] = [];
				const gasXs: (number | null)[] = [];
				const oilXs: (number | null)[] = [];
				const bvohXs: (number | null)[] = [];
				const phitXs: (number | null)[] = [];

				for (let k = 0; k < visIdx.length; k++) {
					const idx = visIdx[k];
					const bvoVal = bvoArr[idx];
					const phiVal = phiArr[idx];
					const mdVal = w.depths[idx];

					let shfVal = shfSavedArr[idx] ?? null;
					if (wShfMap && mdVal !== null && Number.isFinite(mdVal)) {
						const liveV = findNearestDepthVal(wShfMap.depths, wShfMap.values, mdVal, 2.5);
						if (liveV !== undefined) shfVal = liveV;
					}
					const bvohVal =
						phiVal !== null &&
						phiVal !== undefined &&
						shfVal !== null &&
						Number.isFinite(phiVal) &&
						Number.isFinite(shfVal)
							? Math.max(0, Math.min(1, phiVal * (1 - shfVal)))
							: (bvohSavedArr[idx] ?? null);

					const isGas =
						gasFlagArr[idx] === 1 || (bvgArr[idx] !== null && Number(bvgArr[idx]) > 0.005);

					if (bvoVal !== null && bvoVal !== undefined && Number.isFinite(bvoVal)) {
						const xB = mapLinearX(Math.max(0, bvoVal), 0, 0.4, sx, sw);
						bvoXs.push(xB);
						gasXs.push(isGas ? xB : sx);
						oilXs.push(!isGas ? xB : sx);
					} else {
						bvoXs.push(null);
						gasXs.push(null);
						oilXs.push(null);
					}

					bvohXs.push(
						bvohVal !== null && bvohVal !== undefined && Number.isFinite(bvohVal)
							? mapLinearX(Math.max(0, bvohVal), 0, 0.4, sx, sw)
							: null
					);
					phitXs.push(
						phiVal !== null && phiVal !== undefined && Number.isFinite(phiVal)
							? mapLinearX(Math.max(0, phiVal), 0, 0.4, sx, sw)
							: null
					);
				}

				if (showPhit) {
					drawToBaseFill(ctx, phitXs, visY, sx, 'rgba(56, 189, 248, 0.14)', gapPx);
					drawPolyline(ctx, phitXs, visY, '#64748B', 1.0, [2, 2], gapPx);
				}
				drawToBaseFill(ctx, gasXs, visY, sx, 'rgba(239, 68, 68, 0.32)', gapPx);
				drawToBaseFill(ctx, oilXs, visY, sx, 'rgba(22, 163, 74, 0.25)', gapPx);
				drawPolyline(ctx, bvoXs, visY, '#047857', 1.4, null, gapPx);

				if (bvohXs.some((x) => x !== null)) {
					drawToBaseFill(ctx, bvohXs, visY, sx, 'rgba(185, 28, 28, 0.11)', gapPx);
					drawPolyline(ctx, bvohXs, visY, '#B91C1C', 1.55, [4, 2], gapPx);
				}

				// MDT / FPT Pressure Test Station Diamonds
				if (showMarkers && w.pressure_tests?.length) {
					for (const pt of w.pressure_tests) {
						const rawD = useTvd ? pt.tvd : pt.depth;
						if (rawD === null || !Number.isFinite(rawD)) continue;
						const py = yToPx(rawD - datumOffset);
						if (py < PAD_TOP || py > PAD_TOP + plotHeight) continue;
						const px = sx + sw - 9;
						const fl = (pt.fluid_type ?? '').toUpperCase();
						const color =
							fl === 'GAS'
								? '#DC2626'
								: fl === 'OIL'
									? '#16A34A'
									: fl === 'WATER'
										? '#2563EB'
										: '#475569';
						ctx.save();
						ctx.beginPath();
						ctx.moveTo(px, py - 3.5);
						ctx.lineTo(px + 3.5, py);
						ctx.lineTo(px, py + 3.5);
						ctx.lineTo(px - 3.5, py);
						ctx.closePath();
						ctx.fillStyle = color;
						ctx.fill();
						ctx.strokeStyle = '#FFFFFF';
						ctx.lineWidth = 0.9;
						ctx.stroke();
						ctx.restore();
					}
				}
			}

			ctx.restore();
		}

		ctx.restore();
	}

	function drawSectionScene(ctx: Canvas2DLike, wPx: number, hPx: number) {
		ctx.clearRect(0, 0, wPx, hPx);

		// Clean daylight background
		ctx.fillStyle = '#FFFFFF';
		ctx.fillRect(0, 0, wPx, hPx);

		// Left axis background strip
		ctx.fillStyle = '#F8FAFC';
		ctx.fillRect(0, 0, axisWidth, hPx);

		// Horizontal depth gridlines across entire canvas
		ctx.strokeStyle = '#EEF2F6';
		ctx.lineWidth = 1;
		for (const tk of yTicks) {
			const y = Math.round(tk.yPx) + 0.5;
			ctx.beginPath();
			ctx.moveTo(axisWidth, y);
			ctx.lineTo(wPx, y);
			ctx.stroke();
		}

		// Render each well column
		for (const col of columns) {
			const w = col.well;
			const datumRes = datumOffsets.get(w.well_name);
			const isActive = workbench.wellId === w.well_name;

			// Column container fill & vertical borders
			ctx.fillStyle = isActive ? 'rgba(239, 246, 255, 0.35)' : '#FFFFFF';
			ctx.fillRect(col.x, PAD_TOP, col.width, plotHeight);

			// Subtrack vertical gridlines
			for (const st of col.subtracks) {
				ctx.strokeStyle = '#E2E8F0';
				ctx.lineWidth = 0.8;
				ctx.beginPath();
				ctx.moveTo(Math.round(st.x) + 0.5, PAD_TOP);
				ctx.lineTo(Math.round(st.x) + 0.5, PAD_TOP + plotHeight);
				ctx.stroke();

				// Internal log or linear grid lines
				ctx.strokeStyle = '#F1F5F9';
				ctx.lineWidth = 0.7;
				if (st.id === 'rt') {
					// Decades 1, 10, 100, 1000
					for (const dec of [1, 10, 100, 1000]) {
						const gx = Math.round(mapLogX(dec, 0.2, 2000, st.x, st.width)) + 0.5;
						ctx.beginPath();
						ctx.moveTo(gx, PAD_TOP);
						ctx.lineTo(gx, PAD_TOP + plotHeight);
						ctx.stroke();
					}
				} else if (st.id === 'perm_core') {
					for (const dec of [0.1, 1, 10, 100, 1000]) {
						const gx = Math.round(mapLogX(dec, 0.01, 10000, st.x, st.width)) + 0.5;
						ctx.beginPath();
						ctx.moveTo(gx, PAD_TOP);
						ctx.lineTo(gx, PAD_TOP + plotHeight);
						ctx.stroke();
					}
				} else if (st.id !== 'drt_strip' && st.id !== 'badhole') {
					for (const frac of [0.25, 0.5, 0.75]) {
						const gx = Math.round(st.x + st.width * frac) + 0.5;
						ctx.beginPath();
						ctx.moveTo(gx, PAD_TOP);
						ctx.lineTo(gx, PAD_TOP + plotHeight);
						ctx.stroke();
					}
				}
			}

			// Handle missing datum cleanly (hatched placeholder, clipped strictly to column bounds)
			if (!datumRes || datumRes.missingDatum || datumRes.offset === null) {
				ctx.save();
				ctx.beginPath();
				ctx.rect(col.x, PAD_TOP, col.width, plotHeight);
				ctx.clip();
				ctx.fillStyle = 'rgba(254, 243, 199, 0.28)';
				ctx.fillRect(col.x, PAD_TOP, col.width, plotHeight);
				ctx.strokeStyle = 'rgba(217, 119, 6, 0.18)';
				ctx.lineWidth = 1;
				for (let yy = PAD_TOP - col.width; yy < PAD_TOP + plotHeight; yy += 14) {
					ctx.beginPath();
					ctx.moveTo(col.x, yy);
					ctx.lineTo(col.x + col.width, yy + col.width);
					ctx.stroke();
				}
				ctx.fillStyle = '#92400E';
				ctx.font = '600 10px ui-sans-serif, system-ui, sans-serif';
				ctx.textAlign = 'center';
				ctx.fillText(datumRes?.reason ?? 'No Datum', col.x + col.width / 2, PAD_TOP + 36);
				ctx.restore();
			} else {
				const intervals = zoneIntervalsByWell.get(w.well_name) ?? [];
				const hasZoneFilter =
					workbench.selectedZones.length > 0 ||
					workbench.selectedBlocks.length > 0 ||
					workbench.selectedPressureSystems.length > 0;

				if (hasZoneFilter) {
					if (zoneDisplayMode === 'context') {
						// Draw dimmed full stratigraphic context first
						drawWellCurvesInSubtracks(ctx, col, datumRes.offset, 0.2);
					}
					// Clip strictly to exact selected zone intervals and draw at full opacity
					if (intervals.length > 0) {
						ctx.save();
						ctx.beginPath();
						for (const iv of intervals) {
							const y0 = Math.max(PAD_TOP, yToPx(iv.top - datumRes.offset));
							const y1 = Math.min(PAD_TOP + plotHeight, yToPx(iv.base - datumRes.offset));
							if (y1 > y0) {
								ctx.rect(col.x, y0, col.width, y1 - y0);
							}
						}
						ctx.clip();
						// Slight crisp white backing so full-opacity curves stand out cleanly over dimmed context
						ctx.fillStyle = isActive ? 'rgba(239, 246, 255, 0.92)' : 'rgba(255, 255, 255, 0.92)';
						for (const iv of intervals) {
							const y0 = Math.max(PAD_TOP, yToPx(iv.top - datumRes.offset));
							const y1 = Math.min(PAD_TOP + plotHeight, yToPx(iv.base - datumRes.offset));
							if (y1 > y0) {
								ctx.fillRect(col.x, y0, col.width, y1 - y0);
							}
						}
						drawWellCurvesInSubtracks(ctx, col, datumRes.offset, 1.0);
						ctx.restore();
					}
				} else {
					drawWellCurvesInSubtracks(ctx, col, datumRes.offset, 1.0);
				}
			}

			// Crisp outer column border
			ctx.strokeStyle = isActive ? '#3B82F6' : '#CBD5E1';
			ctx.lineWidth = isActive ? 1.25 : 1;
			ctx.strokeRect(
				Math.round(col.x) + 0.5,
				PAD_TOP + 0.5,
				Math.round(col.width) - 1,
				plotHeight - 1
			);
		}
	}

	function renderCanvas() {
		if (!browser || !canvasEl) return;
		const dpr = Math.max(1, Math.min(2.5, window.devicePixelRatio || 1));
		const wPx = Math.max(100, Math.floor(totalWidth));
		const hPx = Math.max(120, Math.floor(viewportHeight));

		if (canvasEl.width !== Math.floor(wPx * dpr) || canvasEl.height !== Math.floor(hPx * dpr)) {
			canvasEl.width = Math.floor(wPx * dpr);
			canvasEl.height = Math.floor(hPx * dpr);
		}

		const ctx = canvasEl.getContext('2d');
		if (!ctx) return;

		ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
		drawSectionScene(ctx, wPx, hPx);
	}

	// Re-render Canvas2D reactively whenever layout, data, zoom, or overlays change
	$effect(() => {
		// Explicitly touch reactive dependencies
		void columns;
		void totalWidth;
		void viewportHeight;
		void yDomain;
		void datumMode;
		void useTvd;
		void preset;
		void qaqcCurve;
		void zoneDisplayMode;
		void datumOffsets;
		void zoneIntervalsByWell;
		void liveShfLookup;
		void wellEffectiveFwlMap;
		void wellEffectiveGocMap;
		void showContacts;
		void showMarkers;
		void showPhit;
		void workbench.wellId;
		void workbench.selectedZones;
		void workbench.selectedBlocks;
		void workbench.selectedPressureSystems;
		void depthDisplay.unit;

		const raf = requestAnimationFrame(renderCanvas);
		return () => cancelAnimationFrame(raf);
	});

	// --- Interactive Zoom, Pan, and Inspection Handlers ---
	function handleWheel(e: WheelEvent) {
		if (!containerEl) return;
		e.preventDefault();
		const rect = containerEl.getBoundingClientRect();
		const py = e.clientY - rect.top;
		const anchorY = pxToY(py);
		const [yMin, yMax] = yDomain;
		const span = yMax - yMin;
		if (!Number.isFinite(span) || span <= 0) return;

		const zoomFactor = e.deltaY > 0 ? 1.18 : 1 / 1.18;
		const nextSpan = Math.max(5, Math.min(20000, span * zoomFactor));
		const frac = Math.max(0, Math.min(1, (anchorY - yMin) / span));
		const nextMin = anchorY - frac * nextSpan;
		const nextMax = nextMin + nextSpan;
		onyrangechange([nextMin, nextMax]);
	}

	function handlePointerDown(e: PointerEvent) {
		if (e.button !== 0) return;
		const target = e.target as HTMLElement | null;
		if (target && target.closest('button')) return;
		isDragging = true;
		dragStartY = e.clientY;
		dragStartDomain = [...yDomain] as [number, number];
		(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
	}

	function handlePointerMove(e: PointerEvent) {
		if (!containerEl) return;
		const rect = containerEl.getBoundingClientRect();
		const px = e.clientX - rect.left;
		const py = e.clientY - rect.top;

		if (isDragging) {
			const dy = e.clientY - dragStartY;
			const span = dragStartDomain[1] - dragStartDomain[0];
			const deltaDepth = -(dy / Math.max(1, plotHeight)) * span;
			onyrangechange([dragStartDomain[0] + deltaDepth, dragStartDomain[1] + deltaDepth]);
			return;
		}

		// Identify hovered well & cursor depth
		let foundWell: string | null = null;
		for (const col of columns) {
			if (px >= col.x && px <= col.x + col.width) {
				foundWell = col.well.well_name;
				break;
			}
		}
		if (py >= PAD_TOP && py <= PAD_TOP + plotHeight) {
			onpointerdepth(pxToY(py), foundWell);
		} else {
			onpointerdepth(null, foundWell);
		}
	}

	function handlePointerUp(e: PointerEvent) {
		if (isDragging) {
			isDragging = false;
			try {
				(e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
			} catch {
				// ignore
			}
		}
	}

	// Inspection line Y position & per-well readouts
	let activeInspectionDepth = $derived(isInspectionLocked ? lockedDepth : cursorDepth);
	let inspectionYPx = $derived.by(() => {
		if (!showInspectionLine || activeInspectionDepth === null || !Number.isFinite(activeInspectionDepth)) {
			return null;
		}
		const py = yToPx(activeInspectionDepth);
		if (py < PAD_TOP || py > PAD_TOP + plotHeight) return null;
		return py;
	});

	let wellReadouts = $derived.by(() => {
		if (!showInspectionLine || activeInspectionDepth === null || !Number.isFinite(activeInspectionDepth)) {
			return [];
		}
		return columns.map((col) => {
			const w = col.well;
			const datumRes = datumOffsets.get(w.well_name);
			if (!datumRes || datumRes.missingDatum || datumRes.offset === null) {
				return {
					col,
					isHovered: hoveredWellName === w.well_name,
					status: datumRes?.reason ?? 'No Datum',
					data: null
				};
			}
			const targetAxisVal = activeInspectionDepth + datumRes.offset;
			const axisArr = useTvd ? w.tvd : w.depths;
			let bestIdx = -1;
			let bestDiff = Infinity;
			for (let i = 0; i < axisArr.length; i++) {
				const v = axisArr[i];
				if (v === null || v === undefined || !Number.isFinite(v)) continue;
				const diff = Math.abs(v - targetAxisVal);
				if (diff < bestDiff) {
					bestDiff = diff;
					bestIdx = i;
				}
			}
			if (bestIdx < 0 || bestDiff > 15) {
				return {
					col,
					isHovered: hoveredWellName === w.well_name,
					status: 'Outside log range',
					data: null
				};
			}

			const md = w.depths[bestIdx] ?? null;
			const tvd = w.tvd[bestIdx] ?? null;
			const phiVal = (w.phi ?? w.phit)?.[bestIdx] ?? null;
			const swVal = (w.sw ?? w.swt)?.[bestIdx] ?? null;
			const bvoVal = w.bvo?.[bestIdx] ?? null;
			const grVal = w.gr?.[bestIdx] ?? null;
			const rtVal = w.rt?.[bestIdx] ?? null;
			const permVal = w.perm_trans?.[bestIdx] ?? w.perm?.[bestIdx] ?? null;
			const drtVal = w.rock_flag?.[bestIdx] ?? null;
			const wShfMap = liveShfLookup.get(w.well_name);
			let shfVal = w.shf?.[bestIdx] ?? null;
			if (wShfMap && md !== null) {
				const lv = findNearestDepthVal(wShfMap.depths, wShfMap.values, md, 2.5);
				if (lv !== undefined) shfVal = lv;
			}
			const effFwl = wellEffectiveFwlMap.get(w.well_name) ?? null;
			const hafwl =
				useTvd && tvd !== null && effFwl !== null && Number.isFinite(effFwl)
					? effFwl - tvd
					: null;
			const isGas =
				(w.gas_flag?.[bestIdx] ?? 0) === 1 ||
				(w.bvg?.[bestIdx] !== null && Number(w.bvg?.[bestIdx]) > 0.005);

			return {
				col,
				isHovered: hoveredWellName === w.well_name,
				status: null,
				data: {
					zone: w.zones?.[bestIdx] ?? 'ALL',
					md,
					tvd,
					gr: grVal,
					rt: rtVal,
					phi: phiVal,
					sw: swVal,
					bvo: bvoVal,
					shf: shfVal,
					perm: permVal,
					drt: drtVal,
					hafwl,
					isGas
				}
			};
		});
	});

	const EXPORT_HEADER_H = 54;

	function datumAxisLabel(): string {
		if (datumMode === 'md') return 'MD';
		if (datumMode === 'flattened-top') return 'REL TOP';
		if (datumMode === 'flattened-fwl') return 'HAFWL';
		return 'TVDSS';
	}

	/** Draw crisp well/track header strip (shared by PNG and true-vector SVG export). */
	function drawSectionHeader(ctx: Canvas2DLike, outW: number, headerH: number) {
		ctx.fillStyle = '#F8FAFC';
		ctx.fillRect(0, 0, outW, headerH);

		// Bottom divider across header
		ctx.strokeStyle = '#CBD5E1';
		ctx.lineWidth = 1;
		ctx.beginPath();
		ctx.moveTo(0, headerH - 0.5);
		ctx.lineTo(outW, headerH - 0.5);
		ctx.stroke();

		// Left axis cell border & labels (datum basis + UoM + porosity/saturation basis)
		ctx.strokeStyle = '#CBD5E1';
		ctx.beginPath();
		ctx.moveTo(axisWidth - 0.5, 0);
		ctx.lineTo(axisWidth - 0.5, headerH);
		ctx.stroke();

		ctx.fillStyle = '#334155';
		ctx.font = '700 9px ui-sans-serif, system-ui, sans-serif';
		ctx.textAlign = 'center';
		ctx.fillText(datumAxisLabel(), axisWidth / 2, 16);

		ctx.fillStyle = '#475569';
		ctx.font = '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
		ctx.fillText(`(${depthDisplay.unit})`, axisWidth / 2, 30);

		ctx.fillStyle = '#64748B';
		ctx.font = '500 7.5px ui-sans-serif, system-ui, sans-serif';
		ctx.fillText(`${basisInfo.phi}/${basisInfo.sw}`, axisWidth / 2, 44);

		// Per-well header cells with subtrack names, scale limits & legend strokes
		for (const col of columns) {
			const isActive = workbench.wellId === col.well.well_name;
			ctx.fillStyle = isActive ? '#EFF6FF' : '#FFFFFF';
			ctx.fillRect(col.x, 0, col.width, headerH - 1);

			ctx.strokeStyle = isActive ? '#60A5FA' : '#CBD5E1';
			ctx.lineWidth = 1;
			ctx.strokeRect(col.x + 0.5, 0.5, col.width - 1, headerH - 1);

			ctx.fillStyle = isActive ? '#1D4ED8' : '#0F172A';
			ctx.font = '700 10.5px ui-sans-serif, system-ui, sans-serif';
			ctx.textAlign = 'center';
			ctx.fillText(col.well.well_name, col.x + col.width / 2, 15);

			// Subtrack divider line
			ctx.strokeStyle = '#E2E8F0';
			ctx.lineWidth = 0.75;
			ctx.beginPath();
			ctx.moveTo(col.x + 1, 21.5);
			ctx.lineTo(col.x + col.width - 1, 21.5);
			ctx.stroke();

			for (const st of col.subtracks) {
				if (st.width <= 4) continue;
				ctx.save();
				ctx.beginPath();
				ctx.rect(st.x, 22, st.width, headerH - 23);
				ctx.clip();

				// Vertical subtrack separator
				if (st.x > col.x + 1) {
					ctx.strokeStyle = '#E2E8F0';
					ctx.lineWidth = 0.75;
					ctx.beginPath();
					ctx.moveTo(Math.round(st.x) + 0.5, 22);
					ctx.lineTo(Math.round(st.x) + 0.5, headerH - 1);
					ctx.stroke();
				}

				// Subtrack title
				ctx.fillStyle = '#334155';
				ctx.font = '600 7.5px ui-sans-serif, system-ui, sans-serif';
				ctx.textAlign = 'center';
				ctx.fillText(st.title, st.x + st.width / 2, 32);

				// Left / right scale limits (if subtrack is wide enough)
				if (st.width >= 34 && (st.leftScale || st.rightScale)) {
					ctx.fillStyle = '#64748B';
					ctx.font = '500 7px ui-monospace, SFMono-Regular, Menlo, monospace';
					if (st.leftScale) {
						ctx.textAlign = 'left';
						ctx.fillText(st.leftScale, st.x + 2, 43);
					}
					if (st.rightScale) {
						ctx.textAlign = 'right';
						ctx.fillText(st.rightScale, st.x + st.width - 2, 43);
					}
				}

				// Colored curve legend bars along bottom of subtrack header
				const bars = st.legendBars ?? [];
				if (bars.length > 0) {
					const barY = headerH - 4.5;
					const segW = (st.width - 4) / bars.length;
					for (let bIdx = 0; bIdx < bars.length; bIdx++) {
						const bar = bars[bIdx];
						ctx.strokeStyle = bar.color;
						ctx.lineWidth = 1.8;
						ctx.setLineDash(bar.dashed ? [3, 2] : []);
						ctx.beginPath();
						ctx.moveTo(st.x + 2 + bIdx * segW, barY);
						ctx.lineTo(st.x + 2 + (bIdx + 1) * segW - (bIdx < bars.length - 1 ? 2 : 0), barY);
						ctx.stroke();
					}
					ctx.setLineDash([]);
				}
				ctx.restore();
			}
		}
	}

	/** Export crisp high-DPI PNG composite (Canvas2D + SVG correlation overlay + well headers) */
	export function exportSectionPng(filename: string = 'multi_well_section.png') {
		if (!browser || !canvasEl || !svgEl) return;
		const dpr = 2;
		const headerH = EXPORT_HEADER_H;
		const outW = Math.floor(totalWidth);
		const outH = Math.floor(viewportHeight + headerH);
		const outCanvas = document.createElement('canvas');
		outCanvas.width = outW * dpr;
		outCanvas.height = outH * dpr;
		const ctx = outCanvas.getContext('2d');
		if (!ctx) return;

		ctx.scale(dpr, dpr);
		ctx.fillStyle = '#FFFFFF';
		ctx.fillRect(0, 0, outW, outH);

		drawSectionHeader(ctx, outW, headerH);

		// Draw Canvas2D curves below header
		ctx.drawImage(canvasEl, 0, headerH, outW, viewportHeight);

		// Rasterize SVG correlation overlay on top
		const svgClone = svgEl.cloneNode(true) as SVGSVGElement;
		svgClone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
		const svgData = new XMLSerializer().serializeToString(svgClone);
		const svgBlob = new Blob([svgData], { type: 'image/svg+xml;charset=utf-8' });
		const url = URL.createObjectURL(svgBlob);
		const img = new Image();
		img.onload = () => {
			ctx.drawImage(img, 0, headerH, outW, viewportHeight);
			URL.revokeObjectURL(url);
			const link = document.createElement('a');
			link.download = filename;
			link.href = outCanvas.toDataURL('image/png');
			link.click();
		};
		img.onerror = () => {
			URL.revokeObjectURL(url);
			const link = document.createElement('a');
			link.download = filename;
			link.href = outCanvas.toDataURL('image/png');
			link.click();
		};
		img.src = url;
	}

	/** Export true-vector publication SVG (vector header + vector curves/fills + vector correlation overlay) */
	export function exportSectionSvg(filename: string = 'multi_well_section.svg') {
		if (!browser || !svgEl) return;
		const headerH = EXPORT_HEADER_H;
		const outW = Math.max(100, Math.floor(totalWidth));
		const plotH = Math.max(120, Math.floor(viewportHeight));

		const headerRec = new SvgCanvasRecorder('mw-hdr');
		drawSectionHeader(headerRec, outW, headerH);

		const curvesRec = new SvgCanvasRecorder('mw-sec');
		drawSectionScene(curvesRec, outW, plotH);

		const svgClone = svgEl.cloneNode(true) as SVGSVGElement;
		svgClone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
		const overlayMarkup = new XMLSerializer().serializeToString(svgClone);

		const title = `Multi-Well Section — ${preset} (${datumAxisLabel()}, ${depthDisplay.unit})`;
		const svgText = composeWellSectionSvg({
			width: outW,
			headerHeight: headerH,
			plotHeight: plotH,
			headerFragment: headerRec.finalize(),
			curvesFragment: curvesRec.finalize(),
			overlaySvgMarkup: overlayMarkup,
			title
		});
		downloadSvgString(filename, svgText);
	}
</script>

<div
	bind:this={containerEl}
	role="application"
	aria-label="Multi-well correlation section canvas"
	style="width: {totalWidth}px;"
	class="relative min-h-0 flex-1 overflow-hidden {isDragging ? 'cursor-grabbing' : 'cursor-crosshair'}"
	onwheel={handleWheel}
	onpointerdown={handlePointerDown}
	onpointermove={handlePointerMove}
	onpointerup={handlePointerUp}
	onpointerleave={() => {
		if (!isDragging) onpointerdepth(null, null);
	}}
	ondblclick={onresetzoom}
>
	<!-- High-DPI Canvas2D Layer: Log curves, fills, DRT strips, core & MDT markers -->
	<canvas
		bind:this={canvasEl}
		style="width: {totalWidth}px; height: {viewportHeight}px;"
		class="block"
	></canvas>

	<!-- Crisp SVG Vector Overlay: Depth Axis, Correlation Polygons/Lines, Fault Dividers, Tops, Contacts, Perfs -->
	<svg
		bind:this={svgEl}
		width={totalWidth}
		height={viewportHeight}
		viewBox="0 0 {totalWidth} {viewportHeight}"
		class="pointer-events-none absolute inset-0"
	>
		<defs>
			<clipPath id="mw-section-plot-clip">
				<rect x={axisWidth} y={PAD_TOP} width={Math.max(1, totalWidth - axisWidth)} height={plotHeight} />
			</clipPath>
		</defs>

		<!-- Left Depth Axis Ticks & Labels -->
		<line x1={axisWidth} y1={PAD_TOP} x2={axisWidth} y2={PAD_TOP + plotHeight} stroke="#CBD5E1" stroke-width="1" />
		{#each yTicks as tk (tk.val)}
			<line x1={axisWidth - 4} y1={tk.yPx} x2={axisWidth} y2={tk.yPx} stroke="#94A3B8" stroke-width="1" />
			<text
				x={axisWidth - 6}
				y={tk.yPx + 3}
				text-anchor="end"
				fill="#475569"
				font-size="9.5"
				font-family="ui-monospace, SFMono-Regular, Menlo, monospace"
			>
				{tk.label}
			</text>
		{/each}

		<g clip-path="url(#mw-section-plot-clip)">
			<!-- 1. Stratigraphic Correlation Polygon Shading between adjacent wells (faded when off-screen) -->
			{#if showCorrelationLines && showZoneShading}
				{#each correlationPolygons as poly, pIdx (`poly-${pIdx}`)}
					{@const cL = columns[poly.leftWellIdx]}
					{@const cR = columns[poly.rightWellIdx]}
					{#if cL && cR}
						{@const xL = cL.x + cL.width}
						{@const xR = cR.x}
						{@const [yMinD, yMaxD] = yDomain}
						{@const fullyInView =
							poly.topLeft >= yMinD &&
							poly.botLeft <= yMaxD &&
							poly.topRight >= yMinD &&
							poly.botRight <= yMaxD}
						<polygon
							points="{xL},{yToPx(poly.topLeft)} {xR},{yToPx(poly.topRight)} {xR},{yToPx(poly.botRight)} {xL},{yToPx(poly.botLeft)}"
							fill={poly.fillColor}
							fill-opacity={fullyInView ? 1 : 0.45}
						/>
					{/if}
				{/each}
			{/if}

			<!-- 2. Inter-Well Formation Top Correlation Lines (fade — never hide — off-screen lines so updip/downdip stays clear) -->
			{#if showCorrelationLines && showTops}
				{#each correlationLinks as link, lIdx (`link-${lIdx}`)}
					{@const cL = columns[link.leftWellIdx]}
					{@const cR = columns[link.rightWellIdx]}
					{#if cL && cR}
						{@const [yMinD, yMaxD] = yDomain}
						{@const leftIn = link.yLeft >= yMinD && link.yLeft <= yMaxD}
						{@const rightIn = link.yRight >= yMinD && link.yRight <= yMaxD}
						{@const bothIn = leftIn && rightIn}
						{@const oneIn = leftIn !== rightIn}
						<line
							x1={cL.x + cL.width}
							y1={yToPx(link.yLeft)}
							x2={cR.x}
							y2={yToPx(link.yRight)}
							stroke={link.color}
							stroke-width={bothIn ? '1.3' : oneIn ? '1.05' : '0.95'}
							stroke-opacity={bothIn ? '0.78' : oneIn ? '0.36' : '0.20'}
							stroke-dasharray={bothIn ? undefined : oneIn ? '4 3' : '3 3'}
						/>
					{/if}
				{/each}
			{/if}

			<!-- 3. Sealing Fault Block Vertical Dividers -->
			{#each faultBreakAfterIndices as idx (`fault-${idx}`)}
				{@const cL = columns[idx]}
				{@const cR = columns[idx + 1]}
				{#if cL && cR}
					{@const fx = (cL.x + cL.width + cR.x) / 2}
					<line
						x1={fx}
						y1={PAD_TOP}
						x2={fx}
						y2={PAD_TOP + plotHeight}
						stroke="#4F46E5"
						stroke-width="1.6"
						stroke-dasharray="5 3"
					/>
					<rect
						x={fx - 15}
						y={PAD_TOP + 6}
						width="30"
						height="13"
						rx="2"
						fill="#EEF2FF"
						stroke="#818CF8"
						stroke-width="0.8"
					/>
					<text
						x={fx}
						y={PAD_TOP + 15.5}
						text-anchor="middle"
						fill="#3730A3"
						font-size="7.5"
						font-weight="700"
					>
						FAULT
					</text>
				{/if}
			{/each}

			<!-- 4. Flattening Datum Line (y = 0) -->
			{#if datumMode === 'flattened-top' || datumMode === 'flattened-fwl'}
				{@const y0Px = yToPx(0)}
				{#if y0Px >= PAD_TOP && y0Px <= PAD_TOP + plotHeight}
					<line
						x1={axisWidth}
						y1={y0Px}
						x2={totalWidth}
						y2={y0Px}
						stroke="#2563EB"
						stroke-width="1.5"
						stroke-dasharray="6 3"
					/>
					<rect x={axisWidth + 4} y={y0Px - 12} width="128" height="12" rx="2" fill="#EFF6FF" stroke="#93C5FD" stroke-width="0.7" />
					<text x={axisWidth + 8} y={y0Px - 3.5} fill="#1D4ED8" font-size="8" font-weight="700">
						{datumMode === 'flattened-fwl' ? 'Datum: FWL (HAFWL = 0)' : `Datum: ${flattenTopName || 'Top'}`}
					</text>
				{/if}
			{/if}

			<!-- 5. Per-Well Formation Tops, Fluid Contacts & Perforations -->
			{#each columns as col (col.well.well_name)}
				{@const w = col.well}
				{@const datumRes = datumOffsets.get(w.well_name)}
				{#if datumRes && !datumRes.missingDatum && datumRes.offset !== null}
					{@const dOff = datumRes.offset}

					<!-- Formation Tops inside well column -->
					{#if showTops && w.tops?.length}
						{#each w.tops as top, tIdx (`${w.well_name}-top-${tIdx}`)}
							{@const rawD = useTvd ? top.tvd : top.depth}
							{#if rawD !== null && Number.isFinite(rawD)}
								{@const ty = yToPx(rawD - dOff)}
								{#if ty >= PAD_TOP && ty <= PAD_TOP + plotHeight}
									{@const tCol = zoneCorrelationColor(top.name)}
									<line
										x1={col.x}
										y1={ty}
										x2={col.x + col.width}
										y2={ty}
										stroke={tCol}
										stroke-width="1.15"
										stroke-dasharray="3 2"
									/>
									<rect
										x={col.x + 2}
										y={ty - 10}
										width={Math.min(col.width - 6, Math.max(26, top.name.length * 4.8 + 6))}
										height="10"
										rx="1.5"
										fill="rgba(255,255,255,0.86)"
									/>
									<text
										x={col.x + 4}
										y={ty - 2.5}
										fill={tCol}
										font-size="7.5"
										font-weight="700"
									>
										{top.name.slice(0, 16)}
									</text>
								{/if}
							{/if}
						{/each}
					{/if}

					<!-- Fluid Contacts (strictly TVD-based; never shown in MD mode) -->
					{#if showContacts && useTvd && w.has_tvd !== false}
						{@const effFwl = wellEffectiveFwlMap.get(w.well_name) ?? null}
						{@const effGoc = wellEffectiveGocMap.get(w.well_name) ?? null}
						{#if effFwl !== null && Number.isFinite(effFwl)}
							{@const fy = yToPx(effFwl - dOff)}
							{#if fy >= PAD_TOP && fy <= PAD_TOP + plotHeight}
								<line
									x1={col.x}
									y1={fy}
									x2={col.x + col.width}
									y2={fy}
									stroke="#1D4ED8"
									stroke-width="1.6"
									stroke-dasharray="5 2"
								/>
								<text
									x={col.x + col.width - 4}
									y={fy - 3}
									text-anchor="end"
									fill="#1D4ED8"
									font-size="7.5"
									font-weight="700"
								>
									FWL {depthFromMeters(effFwl, depthDisplay.unit).toFixed(0)}
								</text>
							{/if}
						{/if}
						{#if effGoc !== null && Number.isFinite(effGoc)}
							{@const gy = yToPx(effGoc - dOff)}
							{#if gy >= PAD_TOP && gy <= PAD_TOP + plotHeight}
								<line
									x1={col.x}
									y1={gy}
									x2={col.x + col.width}
									y2={gy}
									stroke="#DC2626"
									stroke-width="1.5"
									stroke-dasharray="4 2"
								/>
								<text
									x={col.x + col.width - 4}
									y={gy - 3}
									text-anchor="end"
									fill="#DC2626"
									font-size="7.5"
									font-weight="700"
								>
									GOC {depthFromMeters(effGoc, depthDisplay.unit).toFixed(0)}
								</text>
							{/if}
						{/if}
						{#each w.contacts ?? [] as ct, cIdx (`${w.well_name}-ct-${cIdx}`)}
							{#if ct.tvd !== null && Number.isFinite(ct.tvd) && !['FWL', 'GOC'].includes(ct.type.toUpperCase())}
								{@const cy = yToPx(ct.tvd - dOff)}
								{#if cy >= PAD_TOP && cy <= PAD_TOP + plotHeight}
									{@const cColor = ct.type.toUpperCase().includes('G') ? '#DC2626' : '#0284C7'}
									<line
										x1={col.x}
										y1={cy}
										x2={col.x + col.width}
										y2={cy}
										stroke={cColor}
										stroke-width="1.35"
										stroke-dasharray="3 2"
									/>
									<text
										x={col.x + col.width - 4}
										y={cy - 2.5}
										text-anchor="end"
										fill={cColor}
										font-size="7"
										font-weight="700"
									>
										{ct.type}
									</text>
								{/if}
							{/if}
						{/each}
					{/if}

					<!-- Perforations strip on right edge of well column -->
					{#if showPerfs && w.perforations?.length}
						{#each w.perforations as pf, pIdx (`${w.well_name}-pf-${pIdx}`)}
							{@const pTop = useTvd ? pf.top_tvd : pf.top}
							{@const pBot = useTvd ? pf.bottom_tvd : pf.bottom}
							{#if pTop !== null && pBot !== null && Number.isFinite(pTop) && Number.isFinite(pBot)}
								{@const y1 = Math.max(PAD_TOP, yToPx(pTop - dOff))}
								{@const y2 = Math.min(PAD_TOP + plotHeight, yToPx(pBot - dOff))}
								{#if y2 > y1}
									<rect
										x={col.x + col.width - 5}
										y={y1}
										width="4"
										height={Math.max(2, y2 - y1)}
										fill="#1E293B"
										stroke="#F59E0B"
										stroke-width="0.6"
									/>
								{/if}
							{/if}
						{/each}
					{/if}
				{/if}
			{/each}
		</g>
	</svg>

	<!-- Interactive Horizontal Inspection Crosshair + Per-Well Live Readout Cards -->
	{#if showInspectionLine && inspectionYPx !== null && activeInspectionDepth !== null}
		{@const placeAbove = inspectionYPx > viewportHeight * 0.42}
		<div
			style="top: {inspectionYPx}px; left: {axisWidth}px; right: 0;"
			class="pointer-events-none absolute z-20 -translate-y-1/2 border-t-[1.5px] {isInspectionLocked
				? 'border-amber-500 shadow-[0_0_8px_rgba(245,158,11,0.5)]'
				: 'border-indigo-500/95 shadow-[0_0_8px_rgba(99,102,241,0.4)]'}"
		>
			<div
				class="pointer-events-auto absolute -top-2.5 left-1 flex items-center gap-1 rounded-2xs border px-1.5 py-0.2 text-[8px] font-bold shadow-xs backdrop-blur-xs {isInspectionLocked
					? 'border-amber-400 bg-amber-50/95 text-amber-900'
					: 'border-indigo-300 bg-indigo-50/95 text-indigo-900'}"
			>
				<span>
					{isInspectionLocked ? '🔒 ' : ''}
					{datumMode === 'md'
						? 'MD:'
						: datumMode === 'flattened-top'
							? 'Rel Top:'
							: datumMode === 'flattened-fwl'
								? 'HAFWL:'
								: 'TVDSS:'}
					{depthFromMeters(activeInspectionDepth, depthDisplay.unit).toFixed(1)}{depthDisplay.unit}
				</span>
				{#if isInspectionLocked && datumMode === 'structural'}
					<button
						type="button"
						onclick={() => onsetfwl(activeInspectionDepth)}
						class="ml-1 cursor-pointer rounded-xs border border-blue-400 bg-blue-600 px-1.5 py-0 text-[7.5px] font-bold text-white hover:bg-blue-700"
						title="Snap {activePickTargetSystem ?? 'Field'} Free Water Level to this locked TVDSS depth"
					>
						Set {activePickTargetSystem ? `${activePickTargetSystem} ` : ''}FWL
					</button>
					{#if activePickTargetIs3Phase}
						<button
							type="button"
							onclick={() => onsetgoc(activeInspectionDepth)}
							class="cursor-pointer rounded-xs border border-red-400 bg-red-600 px-1.5 py-0 text-[7.5px] font-bold text-white hover:bg-red-700"
							title="Snap {activePickTargetSystem ?? 'Field'} Gas-Oil Contact to this locked TVDSS depth"
						>
							Set GOC
						</button>
					{/if}
				{/if}
				{#if isInspectionLocked}
					<button
						type="button"
						onclick={onunlockinspection}
						class="ml-0.5 cursor-pointer text-[9px] font-bold text-amber-700 hover:text-amber-950"
						title="Unlock inspection line (Space)"
					>
						×
					</button>
				{/if}
			</div>
		</div>

		<!-- Per-Well Floating Inspection Cards -->
		<div style="top: {inspectionYPx}px;" class="pointer-events-none absolute right-0 left-0 z-30">
			{#each wellReadouts as item (item.col.well.well_name)}
				<div
					style="left: {item.col.x}px; width: {item.col.width}px; {placeAbove
						? 'bottom: 18px;'
						: 'top: 18px;'}"
					class="absolute px-1"
				>
					<div
						class="rounded-xs border p-1 text-[8px] leading-tight shadow-md backdrop-blur-sm {item.isHovered
							? 'border-indigo-500 bg-white/98 text-slate-900 ring-1 ring-indigo-400'
							: 'border-slate-300/85 bg-white/92 text-slate-800'}"
					>
						<div class="mb-0.5 flex items-center justify-between border-b border-slate-200/80 pb-0.5 font-semibold">
							<button
								type="button"
								onclick={() => onselectwell(item.col.well.well_name)}
								class="pointer-events-auto cursor-pointer truncate text-[8.5px] font-bold hover:underline {item.isHovered
									? 'text-indigo-600'
									: 'text-slate-800'}"
							>
								{item.col.well.well_name}
							</button>
							<button
								type="button"
								onclick={() => onexpandwell(item.col.well.well_name)}
								class="pointer-events-auto cursor-pointer rounded-2xs px-0.5 text-[8px] text-slate-500 hover:bg-blue-50 hover:text-blue-700"
								title="Expand full single-well logs inline"
							>
								⤢
							</button>
						</div>

						{#if item.status || !item.data}
							<div class="py-0.5 text-center text-[7.5px] text-slate-400">
								{item.status ?? '—'}
							</div>
						{:else}
							{@const r = item.data}
							<div class="mono-num grid grid-cols-2 gap-x-1 gap-y-0.5 text-[7.5px]">
								{#if r.zone && r.zone !== 'ALL'}
									<div class="col-span-2 truncate font-sans text-[7px] font-semibold text-slate-600">
										Zone: {r.zone}
									</div>
								{/if}
								{#if r.gr !== null}
									<div class="flex justify-between">
										<span class="font-bold text-emerald-800">GR</span>
										<span>{fmtNum(r.gr, 1)}</span>
									</div>
								{/if}
								{#if r.rt !== null}
									<div class="flex justify-between">
										<span class="font-bold text-red-600">RT</span>
										<span>{fmtNum(r.rt, 1)}</span>
									</div>
								{/if}
								{#if r.phi !== null}
									<div class="flex justify-between">
										<span class="font-bold text-blue-700">{basisInfo.phi}</span>
										<span>{fmtNum(r.phi, 3)}</span>
									</div>
								{/if}
								{#if r.sw !== null}
									<div class="flex justify-between">
										<span class="font-bold text-slate-600">{basisInfo.sw}</span>
										<span>{fmtNum(r.sw, 3)}</span>
									</div>
								{/if}
								{#if r.bvo !== null}
									<div class="flex justify-between">
										<span class="font-bold text-emerald-700">{r.isGas ? 'BVG' : 'BVO'}</span>
										<span>{fmtNum(r.bvo, 3)}</span>
									</div>
								{/if}
								{#if r.shf !== null}
									<div class="flex justify-between">
										<span class="font-bold text-red-700">SHF</span>
										<span>{fmtNum(r.shf, 3)}</span>
									</div>
								{/if}
								{#if r.perm !== null}
									<div class="flex justify-between">
										<span class="font-bold text-teal-700">K</span>
										<span>{fmtNum(r.perm, 1)}</span>
									</div>
								{/if}
								{#if r.drt !== null}
									<div class="flex justify-between">
										<span class="font-bold text-indigo-700">DRT</span>
										<span>{r.drt}</span>
									</div>
								{/if}
								{#if r.hafwl !== null}
									<div class="col-span-2 flex justify-between border-t border-slate-100 pt-0.5">
										<span class="font-bold text-blue-700">HAFWL</span>
										<span>{fmtNum(depthFromMeters(r.hafwl, depthDisplay.unit), 1)}{depthDisplay.unit}</span>
									</div>
								{/if}
							</div>
						{/if}
					</div>
				</div>
			{/each}
		</div>
	{/if}
</div>
