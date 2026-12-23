/**
 * Formation Pressure Test (FPT) track builder for the single-well LogTrackCanvas.
 *
 * Renders FPT stations, trajectory-exact fluid gradient curves (straight in TVDSS,
 * mapped via `mdToTvdss` in MD mode), inline density callouts, full-width fluid contact
 * lines with P10–P90 uncertainty bands, log-vs-FPT fluid mismatch flags, and
 * viewport-adaptive X-axis scaling (defaulting to Excess Pressure for visual clarity).
 */
import {
	densityToGradient,
	FPT_EXCLUDED_COLOR,
	FPT_FLUID_COLORS,
	FPT_PHASES,
	type FptContact,
	type FptFluid,
	type FptPhase,
	type FptPoint,
	type FptResult
} from '$lib/state/fpt.svelte';
import { depthFromMeters, type DepthUnit } from '$lib/utils/depthUnits';
import { isNoPressurePoint } from '$lib/utils/fptPlotScale';

export type FptTrackMode = 'excess' | 'pressure';
export type FptOverlayScope = 'well' | 'field';

interface RefLine {
	gradient: number;
	datum_tvdss: number;
	datum_pressure: number;
}

export interface FptLogTrackBuildOptions {
	res: FptResult;
	mode: FptTrackMode;
	depthIndex: 'MD' | 'TVDSS';
	visibleDepthRangeM: [number, number];
	fptDomain: [number, number];
	activeWellName: string | null;
	scope: FptOverlayScope;
	showFullWidthContacts: boolean;
	showHydrostatic: boolean;
	hydrostaticDensity: number;
	mdToTvdss: (md: number) => number;
	tvdssToMd: (tvdss: number) => number;
	formatDepth: (depthM: number) => string;
	logDepths: readonly number[];
	logCurves: Record<string, (number | null)[]>;
}

export interface FptLogTrackBuildResult {
	traces: any[];
	shapes: any[];
	annotations: any[];
	xRange: [number, number];
	mismatchCount: number;
}

export interface FptCursorLookup {
	point: FptPoint;
	distM: number;
	logFluid: FptPhase | null;
	mismatch: boolean;
}

const PHASE_SHORT: Record<FptPhase, string> = { GAS: 'G', OIL: 'O', WATER: 'W' };

function niceRoundStep(span: number): number {
	if (!Number.isFinite(span) || span <= 0) return 10;
	const raw = span / 4;
	const pow = Math.pow(10, Math.floor(Math.log10(raw)));
	const frac = raw / pow;
	if (frac <= 1.5) return pow;
	if (frac <= 3.5) return 2 * pow;
	if (frac <= 7.5) return 5 * pow;
	return 10 * pow;
}

function minSpanForUnit(unit: string, mode: FptTrackMode): number {
	const base = mode === 'excess' ? 40 : 120;
	if (unit === 'bar') return base * 0.07;
	if (unit === 'kPa') return base * 7;
	return base;
}

function pointPlotDepthM(
	p: FptPoint,
	depthIndex: 'MD' | 'TVDSS',
	mdToTvdss: (md: number) => number,
	tvdssToMd: (tvdss: number) => number
): number | null {
	if (depthIndex === 'TVDSS') {
		if (p.tvdss !== null && Number.isFinite(p.tvdss)) return p.tvdss;
		if (Number.isFinite(p.md)) return mdToTvdss(p.md);
		return null;
	}
	if (Number.isFinite(p.md)) return p.md;
	if (p.tvdss !== null && Number.isFinite(p.tvdss)) return tvdssToMd(p.tvdss);
	return null;
}

function evalLineX(
	grad: number,
	intercept: number,
	tvdssM: number,
	depthUnit: DepthUnit,
	mode: FptTrackMode,
	ref: RefLine | null
): number {
	const zDisp = depthFromMeters(tvdssM, depthUnit);
	const p = grad * zDisp + intercept;
	if (mode === 'pressure' || !ref) return p;
	return p - (ref.datum_pressure + ref.gradient * (zDisp - ref.datum_tvdss));
}

function sampleTrajectoryLine(
	zLoM: number,
	zHiM: number,
	grad: number,
	intercept: number,
	depthUnit: DepthUnit,
	mode: FptTrackMode,
	ref: RefLine | null,
	depthIndex: 'MD' | 'TVDSS',
	mdToTvdss: (md: number) => number,
	tvdssToMd: (tvdss: number) => number
): { x: number[]; y: number[] } {
	if (depthIndex === 'TVDSS') {
		return {
			y: [zLoM, zHiM],
			x: [
				evalLineX(grad, intercept, zLoM, depthUnit, mode, ref),
				evalLineX(grad, intercept, zHiM, depthUnit, mode, ref)
			]
		};
	}
	const mdA = tvdssToMd(zLoM);
	const mdB = tvdssToMd(zHiM);
	const mdLo = Math.min(mdA, mdB);
	const mdHi = Math.max(mdA, mdB);
	if (!Number.isFinite(mdLo) || !Number.isFinite(mdHi)) {
		return { x: [], y: [] };
	}
	const steps = 28;
	const xs: number[] = [];
	const ys: number[] = [];
	for (let i = 0; i <= steps; i++) {
		const md = mdLo + ((mdHi - mdLo) * i) / steps;
		const zM = mdToTvdss(md);
		if (!Number.isFinite(zM)) continue;
		ys.push(md);
		xs.push(evalLineX(grad, intercept, zM, depthUnit, mode, ref));
	}
	return { x: xs, y: ys };
}

/**
 * Sample the log-classified fluid phase at the nearest depth within `maxDistM` metres.
 */
export function sampleLogFluidAtDepth(
	depthMdM: number,
	depths: readonly number[],
	curves: Record<string, (number | null)[]>,
	maxDistM = 1.5
): FptPhase | null {
	if (!Number.isFinite(depthMdM) || depths.length === 0) return null;
	let lo = 0;
	let hi = depths.length - 1;
	while (lo < hi) {
		const mid = (lo + hi) >> 1;
		if (depths[mid] < depthMdM) lo = mid + 1;
		else hi = mid;
	}
	let best = lo;
	if (lo > 0 && Math.abs(depths[lo - 1] - depthMdM) < Math.abs(depths[lo] - depthMdM)) {
		best = lo - 1;
	}
	if (Math.abs(depths[best] - depthMdM) > maxDistM) return null;

	const sw =
		curves['SWT']?.[best] ??
		curves['SWE']?.[best] ??
		curves['SW']?.[best] ??
		null;
	const isDefiniteWater = typeof sw === 'number' && Number.isFinite(sw) && sw >= 0.85;
	const gasFlag = curves['GAS_FLAG']?.[best];
	const oilFlag = curves['OIL_FLAG']?.[best];
	const vgas = curves['VGAS']?.[best];
	const voil = curves['VOIL']?.[best];
	if (
		!isDefiniteWater &&
		((typeof gasFlag === 'number' && gasFlag > 0) || (typeof vgas === 'number' && vgas > 0.005))
	) {
		return 'GAS';
	}
	if (
		!isDefiniteWater &&
		((typeof oilFlag === 'number' && oilFlag > 0) || (typeof voil === 'number' && voil > 0.005))
	) {
		return 'OIL';
	}
	const hasFlags =
		(curves['GAS_FLAG'] && curves['GAS_FLAG'][best] !== null && curves['GAS_FLAG'][best] !== undefined) ||
		(curves['OIL_FLAG'] && curves['OIL_FLAG'][best] !== null && curves['OIL_FLAG'][best] !== undefined);
	if (typeof sw === 'number' && Number.isFinite(sw) && sw >= 0.7) {
		return 'WATER';
	}
	if (hasFlags && gasFlag === 0 && oilFlag === 0 && typeof sw === 'number' && Number.isFinite(sw)) {
		return 'WATER';
	}
	return null;
}

/**
 * Compute a clean, viewport-adaptive X-axis range for the FPT log track.
 */
export function computeFptTrackXRange(
	res: FptResult,
	mode: FptTrackMode,
	visibleDepthRangeM: [number, number],
	depthIndex: 'MD' | 'TVDSS',
	mdToTvdss: (md: number) => number,
	tvdssToMd: (tvdss: number) => number,
	activeWellName: string | null = null
): [number, number] {
	const yTop = Math.min(visibleDepthRangeM[0], visibleDepthRangeM[1]);
	const yBot = Math.max(visibleDepthRangeM[0], visibleDepthRangeM[1]);
	const pu = res.units.pressure;

	const xOf = (p: FptPoint): number | null =>
		mode === 'excess' ? p.excess_pressure : p.pressure_display;

	const collect = (pts: FptPoint[], onlyVisible: boolean, onlyValid: boolean): number[] => {
		const out: number[] = [];
		for (const p of pts) {
			if (isNoPressurePoint(p)) continue;
			if (onlyValid && p.test_quality !== 'VALID') continue;
			const x = xOf(p);
			if (x === null || !Number.isFinite(x)) continue;
			const y = pointPlotDepthM(p, depthIndex, mdToTvdss, tvdssToMd);
			if (y === null || !Number.isFinite(y)) continue;
			if (onlyVisible && (y < yTop || y > yBot)) continue;
			out.push(x);
		}
		return out;
	};

	const activePts = activeWellName
		? res.points.filter((p) => p.well_name === activeWellName)
		: res.points;
	const sourcePts = activePts.length > 0 ? activePts : res.points;

	// Prefer valid visible points, then any visible points, then all valid points, then all points
	let xs = collect(sourcePts, true, true);
	if (xs.length === 0) xs = collect(sourcePts, true, false);
	if (xs.length === 0) xs = collect(res.points, true, true);
	if (xs.length === 0) xs = collect(sourcePts, false, true);
	if (xs.length === 0) xs = collect(res.points, false, false);

	if (xs.length === 0) {
		return mode === 'excess' ? [-100, 100] : [0, 5000];
	}

	let lo = Math.min(...xs);
	let hi = Math.max(...xs);
	const minSpan = minSpanForUnit(pu, mode);
	let span = hi - lo;
	if (span < minSpan) {
		const mid = 0.5 * (lo + hi);
		lo = mid - 0.5 * minSpan;
		hi = mid + 0.5 * minSpan;
		span = minSpan;
	}

	const pad = span * 0.16;
	lo -= pad;
	hi += pad;

	// In Excess mode, gently include 0 if it is near the data so the aquifer reference line stays visible
	if (mode === 'excess') {
		if (lo > 0 && lo < span * 0.6) lo = -span * 0.12;
		if (hi < 0 && -hi < span * 0.6) hi = span * 0.12;
	}

	const step = niceRoundStep(hi - lo);
	const snappedLo = Math.floor(lo / step) * step;
	const snappedHi = Math.ceil(hi / step) * step;
	return snappedHi > snappedLo ? [snappedLo, snappedHi] : [lo, hi];
}

/**
 * Build Plotly traces, full-width contact shapes/bands, and inline gradient/contact annotations
 * for the FPT track in LogTrackCanvas.
 */
export function buildFptTrackPlotItems(opts: FptLogTrackBuildOptions): FptLogTrackBuildResult {
	const {
		res,
		mode,
		depthIndex,
		visibleDepthRangeM,
		fptDomain,
		activeWellName,
		scope,
		showFullWidthContacts,
		showHydrostatic,
		hydrostaticDensity,
		mdToTvdss,
		tvdssToMd,
		formatDepth,
		logDepths,
		logCurves
	} = opts;

	const traces: any[] = [];
	const shapes: any[] = [];
	const annotations: any[] = [];

	const pu = res.units.pressure;
	const du = res.units.depth;
	const sharedRef: RefLine | null =
		res.excess_reference_mode !== 'per_group' && res.shared_reference
			? res.shared_reference
			: null;

	const xRange = computeFptTrackXRange(
		res,
		mode,
		visibleDepthRangeM,
		depthIndex,
		mdToTvdss,
		tvdssToMd,
		scope === 'well' ? activeWellName : null
	);

	const xOf = (p: FptPoint): number | null =>
		mode === 'excess' ? p.excess_pressure : p.pressure_display;

	// 1. Zero-excess reference vertical line
	if (mode === 'excess' && xRange[0] <= 0 && xRange[1] >= 0) {
		shapes.push({
			type: 'line',
			xref: 'x9',
			yref: 'paper',
			x0: 0,
			x1: 0,
			y0: 0,
			y1: 1,
			line: { color: 'rgba(71, 85, 105, 0.55)', width: 1 },
			layer: 'below'
		});
	}

	// Collect compartment entries
	const zoneEntries: Array<[string, any]> = [];
	if (res.by_zone && Object.keys(res.by_zone).length > 0) {
		for (const [zn, zr] of Object.entries(res.by_zone)) {
			zoneEntries.push([zn, zr]);
		}
	} else {
		zoneEntries.push([
			'',
			{
				gradients: res.gradients,
				contacts: res.contacts,
				plot_lines: res.plot_lines,
				reference: res.reference
			}
		]);
	}

	// 2. Normal Hydrostatic Baseline (trajectory-mapped)
	if (showHydrostatic && res.points.length > 0) {
		const zMList = res.points
			.map((p) => p.tvdss)
			.filter((z): z is number => z !== null && Number.isFinite(z));
		if (zMList.length > 0) {
			const zMin = Math.max(0, Math.min(...zMList) - 20);
			const zMax = Math.max(...zMList) + 20;
			const gradHydro = densityToGradient(hydrostaticDensity, pu, du);
			const hydroRef = sharedRef ?? res.reference;
			const sampled = sampleTrajectoryLine(
				zMin,
				zMax,
				gradHydro,
				0,
				du,
				mode,
				hydroRef,
				depthIndex,
				mdToTvdss,
				tvdssToMd
			);
			// In excess mode, only draw hydrostatic if it intersects or lies close to the visible X range
			const span = xRange[1] - xRange[0];
			const withinRange =
				mode === 'pressure' ||
				sampled.x.some((x) => x >= xRange[0] - span * 0.25 && x <= xRange[1] + span * 0.25);
			if (sampled.x.length >= 2 && withinRange) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Hydrostatic (${hydrostaticDensity.toFixed(2)} g/cc)`,
					xaxis: 'x9',
					yaxis: 'y',
					x: sampled.x,
					y: sampled.y,
					hoverinfo: 'skip',
					showlegend: false,
					line: {
						color: 'rgba(2, 132, 199, 0.55)',
						width: 1.2,
						dash: 'dash'
					}
				});
			}
		}
	}

	// 3. Unified Regional Water Line (when shared_regional_water is active across multiple compartments)
	const rw = res.regional_water;
	const rwLine = rw?.plot_line;
	const showUnifiedRegionalWater = Boolean(
		res.shared_regional_water && rw && rwLine?.length && zoneEntries.length > 1
	);

	if (showUnifiedRegionalWater && rw && rwLine && rwLine.length >= 2) {
		const rwRef = sharedRef ?? res.reference;
		const zLoM = depthFromMeters(1, du) > 1 ? rwLine[0][1] * 0.3048 : rwLine[0][1];
		const zHiM = depthFromMeters(1, du) > 1 ? rwLine[rwLine.length - 1][1] * 0.3048 : rwLine[rwLine.length - 1][1];
		const sampled = sampleTrajectoryLine(
			Math.min(zLoM, zHiM),
			Math.max(zLoM, zHiM),
			rw.gradient,
			rw.intercept,
			du,
			mode,
			rwRef,
			depthIndex,
			mdToTvdss,
			tvdssToMd
		);
		if (sampled.x.length >= 2) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `Regional Water (${rw.density_gcc.toFixed(2)} g/cc)`,
				xaxis: 'x9',
				yaxis: 'y',
				x: sampled.x,
				y: sampled.y,
				hoverinfo: 'skip',
				showlegend: false,
				line: {
					color: FPT_FLUID_COLORS.WATER,
					width: 1.8,
					dash: rw.method.includes('manual')
						? 'dash'
						: rw.method.includes('fixed_gradient')
							? 'dashdot'
							: 'solid'
				}
			});
			const midIdx = Math.floor(sampled.x.length / 2);
			annotations.push({
				xref: 'x9',
				yref: 'y',
				x: sampled.x[midIdx],
				y: sampled.y[midIdx],
				xanchor: 'left',
				yanchor: 'middle',
				xshift: 4,
				showarrow: false,
				captureevents: false,
				font: { family: 'JetBrains Mono, monospace', size: 7.5, color: '#1D4ED8' },
				bgcolor: 'rgba(255, 255, 255, 0.86)',
				bordercolor: 'rgba(59, 130, 246, 0.45)',
				borderwidth: 1,
				borderpad: 1,
				text: `W ${rw.density_gcc.toFixed(2)}`
			});
		}
	}

	// 4. Per-compartment Gradient Lines + Inline Density Callouts + Full-Width Contacts
	const toMeters = (zDisp: number) => (du === 'ft' ? zDisp * 0.3048 : zDisp);

	for (const [zName, zRes] of zoneEntries) {
		const zRef: RefLine | null = sharedRef ?? zRes.reference ?? res.reference;
		const grpPrefix = zoneEntries.length > 1 && zName ? `[${zName}] ` : '';

		for (const ph of FPT_PHASES) {
			const g = zRes.gradients?.[ph];
			const ln = zRes.plot_lines?.[ph];
			if (!g || !ln || ln.length < 2) continue;
			if (showUnifiedRegionalWater && ph === 'WATER' && g.method?.startsWith('regional')) {
				continue;
			}
			const zLoM = toMeters(Math.min(ln[0][1], ln[ln.length - 1][1]));
			const zHiM = toMeters(Math.max(ln[0][1], ln[ln.length - 1][1]));
			const sampled = sampleTrajectoryLine(
				zLoM,
				zHiM,
				g.gradient,
				g.intercept,
				du,
				mode,
				zRef,
				depthIndex,
				mdToTvdss,
				tvdssToMd
			);
			if (sampled.x.length < 2) continue;
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `${grpPrefix}${ph} (${g.density_gcc.toFixed(2)} g/cc)`,
				xaxis: 'x9',
				yaxis: 'y',
				x: sampled.x,
				y: sampled.y,
				hoverinfo: 'skip',
				showlegend: false,
				line: {
					color: FPT_FLUID_COLORS[ph],
					width: 1.7,
					dash:
						g.method === 'manual' || g.method?.includes('manual')
							? 'dash'
							: g.method === 'fixed_gradient' || g.method?.includes('fixed_gradient')
								? 'dashdot'
								: 'solid'
				}
			});

			// Compact density callout near line midpoint
			const midIdx = Math.floor(sampled.x.length / 2);
			annotations.push({
				xref: 'x9',
				yref: 'y',
				x: sampled.x[midIdx],
				y: sampled.y[midIdx],
				xanchor: ph === 'GAS' ? 'right' : 'left',
				yanchor: 'middle',
				xshift: ph === 'GAS' ? -4 : 4,
				showarrow: false,
				captureevents: false,
				font: {
					family: 'JetBrains Mono, monospace',
					size: 7.5,
					color: FPT_FLUID_COLORS[ph]
				},
				bgcolor: 'rgba(255, 255, 255, 0.85)',
				bordercolor: FPT_FLUID_COLORS[ph],
				borderwidth: 0.8,
				borderpad: 1,
				text: `${PHASE_SHORT[ph]} ${g.density_gcc.toFixed(2)}`
			});
		}
	}

	if (showFullWidthContacts) {
		const contactItems = buildFptContactPlotItems({
			res,
			depthIndex,
			labelX: fptDomain[1] - 0.002,
			tvdssToMd,
			formatDepth
		});
		shapes.push(...contactItems.shapes);
		annotations.push(...contactItems.annotations);
	}

	// 5. Pressure Stations (offset wells faded in Field mode, active well bold + mismatch halo)
	let mismatchCount = 0;

	const offsetValid: FptPoint[] = [];
	const activeValid: Array<{ p: FptPoint; y: number; x: number; logFl: FptPhase | null; mismatch: boolean }> = [];
	const activeExcluded: Array<{ p: FptPoint; y: number; x: number }> = [];
	const activeNoPressure: Array<{ p: FptPoint; y: number }> = [];

	for (const p of res.points) {
		const y = pointPlotDepthM(p, depthIndex, mdToTvdss, tvdssToMd);
		if (y === null || !Number.isFinite(y)) continue;

		const isActiveWell = !activeWellName || p.well_name === activeWellName;
		if (!isActiveWell) {
			const xOff = xOf(p);
			if (scope === 'field' && p.test_quality === 'VALID' && !isNoPressurePoint(p) && xOff !== null && Number.isFinite(xOff)) {
				offsetValid.push(p);
			}
			continue;
		}
		if (isNoPressurePoint(p)) {
			activeNoPressure.push({ p, y });
			continue;
		}
		const x = xOf(p);
		if (x === null || !Number.isFinite(x)) continue;
		if (p.test_quality !== 'VALID') {
			activeExcluded.push({ p, y, x });
			continue;
		}
		const logFl =
			Number.isFinite(p.md) && logDepths.length > 0
				? sampleLogFluidAtDepth(p.md, logDepths, logCurves)
				: null;
		const mismatch = Boolean(
			logFl && p.fluid_type !== 'UNASSIGNED' && p.fluid_type !== logFl
		);
		if (mismatch) mismatchCount++;
		activeValid.push({ p, y, x, logFl, mismatch });
	}

	if (offsetValid.length > 0) {
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: 'Offset Wells FPT',
			xaxis: 'x9',
			yaxis: 'y',
			x: offsetValid.map((p) => xOf(p)),
			y: offsetValid.map((p) => pointPlotDepthM(p, depthIndex, mdToTvdss, tvdssToMd)),
			customdata: offsetValid.map((p) => [
				p.well_name,
				p.fluid_type,
				`${p.pressure_display.toFixed(1)} ${pu}`,
				p.excess_pressure !== null ? `${p.excess_pressure.toFixed(1)} ${pu}` : '—',
				p.zone_group || p.zone || '—'
			]),
			hovertemplate:
				'<b>%{customdata[0]}</b> (Offset)<br>' +
				'P: %{customdata[2]} · Exc: %{customdata[3]}<br>' +
				'%{customdata[1]} · %{customdata[4]}<extra></extra>',
			showlegend: false,
			marker: {
				size: 5,
				symbol: 'diamond',
				opacity: 0.32,
				color: offsetValid.map((p) => FPT_FLUID_COLORS[p.fluid_type as FptFluid] ?? '#64748B'),
				line: { width: 0.5, color: '#FFFFFF' }
			}
		});
	}

	if (activeNoPressure.length > 0) {
		const xEdge = xRange[0] + (xRange[1] - xRange[0]) * 0.04;
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: 'FPT Tight / No Pressure',
			xaxis: 'x9',
			yaxis: 'y',
			x: activeNoPressure.map(() => xEdge),
			y: activeNoPressure.map((e) => e.y),
			customdata: activeNoPressure.map(({ p }) => [
				p.test_quality,
				`No pressure (${p.pressure_display.toFixed(1)} ${pu})`,
				p.mobility !== null && p.mobility !== undefined ? `${p.mobility.toFixed(2)} mD/cP` : '—',
				p.zone_group || p.zone || '—'
			]),
			hovertemplate:
				'<b>FPT (%{customdata[0]})</b><br>' +
				'%{customdata[1]}<br>' +
				'Mob: %{customdata[2]} · %{customdata[3]}<extra></extra>',
			showlegend: false,
			marker: {
				size: 6,
				symbol: 'x',
				color: '#64748B',
				line: { width: 0.6, color: '#FFFFFF' }
			}
		});
	}

	if (activeExcluded.length > 0) {
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: 'FPT Excluded / QC',
			xaxis: 'x9',
			yaxis: 'y',
			x: activeExcluded.map((e) => e.x),
			y: activeExcluded.map((e) => e.y),
			customdata: activeExcluded.map(({ p }) => [
				p.test_quality,
				`${p.pressure_display.toFixed(1)} ${pu}`,
				p.excess_pressure !== null ? `${p.excess_pressure.toFixed(1)} ${pu}` : '—',
				p.mobility !== null && p.mobility !== undefined ? `${p.mobility.toFixed(2)} mD/cP` : '—',
				p.zone_group || p.zone || '—'
			]),
			hovertemplate:
				'<b>FPT (%{customdata[0]})</b><br>' +
				'P: %{customdata[1]} · Exc: %{customdata[2]}<br>' +
				'Mob: %{customdata[3]} · %{customdata[4]}<extra></extra>',
			showlegend: false,
			marker: {
				size: 6.5,
				symbol: 'circle-open',
				color: FPT_EXCLUDED_COLOR,
				line: { width: 1.5, color: FPT_EXCLUDED_COLOR }
			}
		});
	}

	if (activeValid.length > 0) {
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: 'FPT Valid Stations',
			xaxis: 'x9',
			yaxis: 'y',
			x: activeValid.map((e) => e.x),
			y: activeValid.map((e) => e.y),
			customdata: activeValid.map(({ p, logFl, mismatch }) => [
				p.fluid_type,
				`${p.pressure_display.toFixed(1)} ${pu}`,
				p.excess_pressure !== null ? `${p.excess_pressure.toFixed(1)} ${pu}` : '—',
				p.mobility !== null && p.mobility !== undefined ? `${p.mobility.toFixed(2)} mD/cP` : '—',
				p.zone_group && p.zone_group !== 'ALL' && p.zone_group !== p.zone
					? `${p.zone || '—'} (${p.zone_group})`
					: p.zone || '—',
				p.fit_residual !== null && p.fit_residual !== undefined && Number.isFinite(p.fit_residual)
					? ` · Resid ${p.fit_residual >= 0 ? '+' : ''}${p.fit_residual.toFixed(1)} ${pu}`
					: '',
				mismatch && logFl ? `<br>⚠ Log fluid: ${logFl} (check transition / cutoffs)` : ''
			]),
			hovertemplate:
				'<b>FPT · %{customdata[0]}</b><br>' +
				'P: %{customdata[1]} · Exc: %{customdata[2]}%{customdata[5]}<br>' +
				'Mob: %{customdata[3]} · %{customdata[4]}%{customdata[6]}<extra></extra>',
			showlegend: false,
			marker: {
				size: activeValid.map((e) => (e.mismatch ? 8 : 7)),
				symbol: 'circle',
				color: activeValid.map(
					({ p }) => FPT_FLUID_COLORS[p.fluid_type as FptFluid] ?? '#64748B'
				),
				line: {
					width: activeValid.map((e) => (e.mismatch ? 2.2 : 0.8)),
					color: activeValid.map((e) => (e.mismatch ? '#F59E0B' : '#FFFFFF'))
				}
			}
		});
	}

	return { traces, shapes, annotations, xRange, mismatchCount };
}

/**
 * Find the nearest FPT station to the inspection cursor depth for the synchronized hover readout.
 */
export function lookupFptAtCursorDepth(
	cursorPlotDepthM: number | null,
	res: FptResult | null,
	depthIndex: 'MD' | 'TVDSS',
	activeWellName: string | null,
	mdToTvdss: (md: number) => number,
	tvdssToMd: (tvdss: number) => number,
	logFluid: FptPhase | null,
	toleranceM = 5.0
): FptCursorLookup | null {
	if (cursorPlotDepthM === null || !Number.isFinite(cursorPlotDepthM) || !res?.points?.length) {
		return null;
	}
	const candidates = activeWellName
		? res.points.filter((p) => p.well_name === activeWellName)
		: res.points;
	const pool = candidates.length > 0 ? candidates : res.points;

	let best: FptPoint | null = null;
	let bestDist = Infinity;
	for (const p of pool) {
		const y = pointPlotDepthM(p, depthIndex, mdToTvdss, tvdssToMd);
		if (y === null || !Number.isFinite(y)) continue;
		const d = Math.abs(y - cursorPlotDepthM);
		if (d < bestDist) {
			bestDist = d;
			best = p;
		}
	}
	if (!best || bestDist > toleranceM) return null;
	const mismatch = Boolean(
		logFluid &&
			best.test_quality === 'VALID' &&
			best.fluid_type !== 'UNASSIGNED' &&
			best.fluid_type !== logFluid
	);
	return { point: best, distM: bestDist, logFluid, mismatch };
}

export interface FptContactPlotOptions {
	res: FptResult;
	depthIndex: 'MD' | 'TVDSS';
	labelX: number;
	tvdssToMd: (tvdss: number) => number;
	formatDepth: (depthM: number) => string;
	filterContact?: (contact: FptContact) => boolean;
}

/**
 * Build full-width FPT fluid contact lines, P10–P90 uncertainty bands, and labels.
 * Used both inside `buildFptTrackPlotItems` and standalone when the FPT track itself is
 * hidden (e.g., stations live in an adjacent zone) while a projected contact crosses
 * through the active zone.
 */
export function buildFptContactPlotItems(opts: FptContactPlotOptions): {
	shapes: any[];
	annotations: any[];
} {
	const { res, depthIndex, labelX, tvdssToMd, formatDepth, filterContact } = opts;
	const shapes: any[] = [];
	const annotations: any[] = [];
	const seenContacts = new Set<string>();

	const zoneEntries: Array<[string, any]> = [];
	if (res.by_zone && Object.keys(res.by_zone).length > 0) {
		for (const [zn, zr] of Object.entries(res.by_zone)) {
			zoneEntries.push([zn, zr]);
		}
	} else {
		zoneEntries.push(['', { contacts: res.contacts, log_reconciliation: res.log_reconciliation }]);
	}

	for (const [zName, zRes] of zoneEntries) {
		const grpPrefix = zoneEntries.length > 1 && zName ? `[${zName}] ` : '';
		const recon = zRes?.log_reconciliation ?? null;
		for (const cRaw of Object.values(zRes.contacts ?? {})) {
			const c = cRaw as FptContact | undefined;
			if (!c || !Number.isFinite(c.tvdss_p50_m)) continue;
			if (filterContact && !filterContact(c)) continue;
			const dedupKey = `${c.contact_type}:${Math.round(c.tvdss_p50_m * 10)}`;
			if (seenContacts.has(dedupKey)) continue;
			seenContacts.add(dedupKey);

			const yP50 = depthIndex === 'TVDSS' ? c.tvdss_p50_m : tvdssToMd(c.tvdss_p50_m);
			const yP10 = depthIndex === 'TVDSS' ? c.tvdss_p10_m : tvdssToMd(c.tvdss_p10_m);
			const yP90 = depthIndex === 'TVDSS' ? c.tvdss_p90_m : tvdssToMd(c.tvdss_p90_m);
			if (!Number.isFinite(yP50)) continue;

			const color = FPT_FLUID_COLORS[c.lower_fluid] ?? '#3B82F6';
			const isExtrap = Boolean(c.is_extrapolated);
			if (Number.isFinite(yP10) && Number.isFinite(yP90) && Math.abs(yP90 - yP10) > 0.05) {
				shapes.push({
					type: 'rect',
					xref: 'paper',
					yref: 'y',
					x0: 0,
					x1: 1,
					y0: Math.min(yP10, yP90),
					y1: Math.max(yP10, yP90),
					fillcolor: color,
					opacity: isExtrap ? 0.06 : 0.09,
					line: { width: 0 },
					layer: 'below'
				});
			}
			shapes.push({
				type: 'line',
				xref: 'paper',
				yref: 'y',
				x0: 0,
				x1: 1,
				y0: yP50,
				y1: yP50,
				line: { color, width: isExtrap ? 1.3 : 1.5, dash: isExtrap ? 'dot' : 'dash' },
				layer: 'above'
			});

			const rawLabel =
				c.label && c.label !== 'OWC / FWL'
					? c.label
					: c.contact_type === 'OWC' || c.contact_type === 'GWC'
						? 'FWL'
						: c.contact_type;
			const isFwl = c.contact_type === 'FWL' || c.contact_type === 'OWC' || c.contact_type === 'GWC';
			const flags: string[] = [];
			if (isExtrap) flags.push('extrap.');
			if (isFwl && recon?.status === 'WATER_ABOVE_FWL') {
				const wutPart =
					typeof recon.wut_tvdss_m === 'number' && Number.isFinite(recon.wut_tvdss_m)
						? `⚠ WUT ${formatDepth(recon.wut_tvdss_m)}`
						: '⚠ WUT < FWL';
				flags.push(wutPart);
			} else if (isFwl && recon?.status === 'HC_BELOW_FWL') {
				flags.push('⚠ HC below FWL');
			} else if (isFwl && c.water_above_fwl && c.water_above_fwl > 0) {
				flags.push('⚠ W < FWL');
			}
			const flagSuffix = flags.length > 0 ? ` (${flags.join(' · ')})` : '';
			const borderColor =
				isFwl && recon?.status === 'HC_BELOW_FWL'
					? '#E11D48'
					: isFwl && recon?.status === 'WATER_ABOVE_FWL'
						? '#D97706'
						: color;

			annotations.push({
				xref: 'paper',
				yref: 'y',
				x: labelX,
				y: yP50,
				xanchor: 'right',
				yanchor: 'bottom',
				showarrow: false,
				captureevents: false,
				font: { family: 'JetBrains Mono, monospace', size: 8, color: '#0F172A' },
				bgcolor: 'rgba(255, 255, 255, 0.92)',
				bordercolor: borderColor,
				borderwidth: 1,
				borderpad: 1.5,
				text: `<b>${grpPrefix}${rawLabel}</b> ${formatDepth(c.tvdss_p50_m)}${flagSuffix}`
			});
		}
	}

	return { shapes, annotations };
}

function finiteNum(value: unknown): number | null {
	if (typeof value !== 'number' && typeof value !== 'string') return null;
	if (typeof value === 'string' && !value.trim()) return null;
	const n = Number(value);
	return Number.isFinite(n) ? n : null;
}

function tvdssInSpans(tvdss: number, spans: readonly [number, number][]): boolean {
	for (const [lo, hi] of spans) {
		if (tvdss >= lo && tvdss <= hi) return true;
	}
	return false;
}

function tvdssIntervalOverlapsSpans(
	lo: number,
	hi: number,
	spans: readonly [number, number][]
): boolean {
	const a = Math.min(lo, hi);
	const b = Math.max(lo, hi);
	for (const [sLo, sHi] of spans) {
		if (a <= sHi && b >= sLo) return true;
	}
	return false;
}

export interface ActiveZoneFptFilterOptions {
	hasActiveFilter: boolean;
	selectedZones: readonly string[];
	hasDepthFilter: boolean;
	isDepthInActiveFilter: (md: number) => boolean;
	activeTvdssSpans: readonly [number, number][];
	tvdssToMd: (tvdss: number) => number;
}

/**
 * Check whether any raw well pressure test record falls inside the active zone/depth filter.
 * Uses MD directly when present, falling back to `tvdssToMd(tvdss)` or stored zone name only
 * when depth coordinates are absent.
 */
export function hasWellPressureTestInActiveFilter(
	tests: readonly Record<string, any>[],
	opts: ActiveZoneFptFilterOptions
): boolean {
	if (!tests || tests.length === 0) return false;
	const allowedZonesUpper = new Set(
		opts.selectedZones.map((z) => String(z).trim().toUpperCase()).filter(Boolean)
	);
	for (const t of tests) {
		if (!t) continue;
		const md = finiteNum(t.depth ?? t.md ?? t.MD ?? t.DEPTH);
		const tvdss = finiteNum(t.tvdss ?? t.TVDSS);
		if (!opts.hasActiveFilter) {
			if (md !== null || tvdss !== null) return true;
			continue;
		}
		if (md !== null) {
			if (opts.isDepthInActiveFilter(md)) return true;
			continue;
		}
		if (tvdss !== null) {
			if (
				opts.activeTvdssSpans.length > 0
					? tvdssInSpans(tvdss, opts.activeTvdssSpans)
					: opts.isDepthInActiveFilter(opts.tvdssToMd(tvdss))
			) {
				return true;
			}
			continue;
		}
		if (!opts.hasDepthFilter && allowedZonesUpper.size > 0 && typeof t.zone === 'string') {
			if (allowedZonesUpper.has(t.zone.trim().toUpperCase())) return true;
		}
	}
	return false;
}

/**
 * Check whether an FPT fluid contact (P50 depth or P10–P90 uncertainty band) intersects
 * the active zone / depth filter.
 */
export function isFptContactInActiveFilter(
	contact: FptContact,
	opts: Pick<
		ActiveZoneFptFilterOptions,
		'hasActiveFilter' | 'isDepthInActiveFilter' | 'activeTvdssSpans' | 'tvdssToMd'
	>
): boolean {
	if (!contact || !Number.isFinite(contact.tvdss_p50_m)) return false;
	if (!opts.hasActiveFilter) return true;
	const p50 = contact.tvdss_p50_m;
	const hasBand = Number.isFinite(contact.tvdss_p10_m) && Number.isFinite(contact.tvdss_p90_m);
	if (opts.activeTvdssSpans.length > 0) {
		if (tvdssInSpans(p50, opts.activeTvdssSpans)) return true;
		if (hasBand && tvdssIntervalOverlapsSpans(contact.tvdss_p10_m, contact.tvdss_p90_m, opts.activeTvdssSpans)) {
			return true;
		}
		return false;
	}
	if (opts.isDepthInActiveFilter(opts.tvdssToMd(p50))) return true;
	if (hasBand) {
		const md10 = opts.tvdssToMd(contact.tvdss_p10_m);
		const md90 = opts.tvdssToMd(contact.tvdss_p90_m);
		if (opts.isDepthInActiveFilter(md10) || opts.isDepthInActiveFilter(md90)) return true;
	}
	return false;
}

/**
 * Determine whether analyzed FPT overlay data has stations and/or fluid contacts
 * in the active zone / depth filter.
 *
 * For offset wells in `field` scope, stations are matched against `activeTvdssSpans`
 * (structural TVDSS) rather than offset-well MD.
 */
export function hasFptOverlayDataInActiveFilter(
	res: FptResult | null,
	opts: ActiveZoneFptFilterOptions & {
		scope: FptOverlayScope;
		activeWellName: string | null;
	}
): { hasStations: boolean; hasContacts: boolean } {
	if (!res) return { hasStations: false, hasContacts: false };
	const allowedZonesUpper = new Set(
		opts.selectedZones.map((z) => String(z).trim().toUpperCase()).filter(Boolean)
	);

	let hasStations = false;
	for (const p of res.points ?? []) {
		const isActiveWell = !opts.activeWellName || p.well_name === opts.activeWellName;
		if (!isActiveWell && (opts.scope !== 'field' || p.test_quality !== 'VALID')) {
			continue;
		}
		const md = finiteNum(p.md);
		const tvdss = finiteNum(p.tvdss);
		if (!opts.hasActiveFilter) {
			if (md !== null || tvdss !== null) {
				hasStations = true;
				break;
			}
			continue;
		}
		if (isActiveWell) {
			if (md !== null) {
				if (opts.isDepthInActiveFilter(md)) {
					hasStations = true;
					break;
				}
			} else if (tvdss !== null) {
				const hit =
					opts.activeTvdssSpans.length > 0
						? tvdssInSpans(tvdss, opts.activeTvdssSpans)
						: opts.isDepthInActiveFilter(opts.tvdssToMd(tvdss));
				if (hit) {
					hasStations = true;
					break;
				}
			} else if (!opts.hasDepthFilter && allowedZonesUpper.size > 0 && p.zone) {
				if (allowedZonesUpper.has(p.zone.trim().toUpperCase())) {
					hasStations = true;
					break;
				}
			}
		} else {
			// Offset well in Field scope: compare in TVDSS, never offset-well MD
			if (tvdss !== null && opts.activeTvdssSpans.length > 0) {
				if (tvdssInSpans(tvdss, opts.activeTvdssSpans)) {
					hasStations = true;
					break;
				}
			} else if (
				opts.activeTvdssSpans.length === 0 &&
				!opts.hasDepthFilter &&
				allowedZonesUpper.size > 0 &&
				p.zone
			) {
				if (allowedZonesUpper.has(p.zone.trim().toUpperCase())) {
					hasStations = true;
					break;
				}
			}
		}
	}

	let hasContacts = false;
	const zoneEntries: any[] =
		res.by_zone && Object.keys(res.by_zone).length > 0
			? Object.values(res.by_zone)
			: [{ contacts: res.contacts }];
	outer: for (const zRes of zoneEntries) {
		for (const cRaw of Object.values(zRes?.contacts ?? {})) {
			const c = cRaw as FptContact | undefined;
			if (c && isFptContactInActiveFilter(c, opts)) {
				hasContacts = true;
				break outer;
			}
		}
	}

	return { hasStations, hasContacts };
}
