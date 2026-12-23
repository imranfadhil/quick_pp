/**
 * X-axis scaling, tight/no-pressure station partitioning, and off-scale QC clamping
 * helpers for Formation Pressure Test (FPT) depth plots.
 *
 * Keeps tight/dry stations (`P <= 0`, where no formation pressure was acquired) out of
 * the numeric pressure/excess axis and places them in a dedicated left-edge depth gutter
 * so stratigraphic tight zones stay visible without compressing valid gradient resolution.
 */
import type { FptPoint, FptPressureUnit } from '$lib/state/fpt.svelte';

export type FptPlotMode = 'pressure' | 'excess';
export type FptAxisScaleMode = 'valid' | 'all';

export interface PartitionedFptPoints {
	/** Valid stations with a finite positive formation pressure. */
	valid: FptPoint[];
	/** Stations with no acquired pressure (`pressure_display <= 0` or non-finite). */
	noPressure: FptPoint[];
	/** Non-VALID QC stations that still recorded a positive pressure (e.g. SUPERCHARGED, LOST_SEAL). */
	qcMeasured: FptPoint[];
}

export interface ClassifiedQcPoints {
	inRange: FptPoint[];
	offScaleLeft: FptPoint[];
	offScaleRight: FptPoint[];
}

export interface TightGutterLayout {
	mainDomain: [number, number];
	gutterDomain: [number, number] | null;
	contactLabelX: number;
}

/**
 * Return true when an FPT station did not acquire a positive formation pressure
 * (e.g. dry/tight pretest recorded as `0 psi` or missing).
 */
export function isNoPressurePoint(p: Pick<FptPoint, 'pressure_display'>): boolean {
	return (
		p.pressure_display === null ||
		p.pressure_display === undefined ||
		!Number.isFinite(p.pressure_display) ||
		p.pressure_display <= 0
	);
}

/** Return the numeric X value for a measured FPT station in the active plot mode. */
export function fptPointX(p: FptPoint, mode: FptPlotMode): number | null {
	if (isNoPressurePoint(p)) return null;
	const raw = mode === 'excess' ? p.excess_pressure : p.pressure_display;
	return raw !== null && raw !== undefined && Number.isFinite(raw) ? raw : null;
}

/**
 * Partition depth-valid FPT stations into valid measured stations, no-pressure tight
 * stations (routed to the left-edge depth gutter), and positive-pressure QC stations.
 */
export function partitionFptPlotPoints(
	points: readonly FptPoint[],
	mode: FptPlotMode
): PartitionedFptPoints {
	const valid: FptPoint[] = [];
	const noPressure: FptPoint[] = [];
	const qcMeasured: FptPoint[] = [];

	for (const p of points) {
		if (p.tvdss_display === null || !Number.isFinite(p.tvdss_display)) continue;
		if (isNoPressurePoint(p)) {
			noPressure.push(p);
			continue;
		}
		const x = fptPointX(p, mode);
		if (x === null) continue;
		if (p.test_quality === 'VALID') {
			valid.push(p);
		} else {
			qcMeasured.push(p);
		}
	}

	return { valid, noPressure, qcMeasured };
}

function niceRoundStep(span: number): number {
	if (!Number.isFinite(span) || span <= 0) return 10;
	const raw = span / 5;
	const pow = Math.pow(10, Math.floor(Math.log10(raw)));
	const frac = raw / pow;
	if (frac <= 1.5) return pow;
	if (frac <= 3.5) return 2 * pow;
	if (frac <= 7.5) return 5 * pow;
	return 10 * pow;
}

function minSpanForUnit(unit: FptPressureUnit | string, mode: FptPlotMode): number {
	const base = mode === 'excess' ? 40 : 120;
	if (unit === 'bar') return base * 0.07;
	if (unit === 'kPa') return base * 7;
	return base;
}

export interface ComputeFptPlotXRangeOptions {
	valid: readonly FptPoint[];
	qcMeasured: readonly FptPoint[];
	mode: FptPlotMode;
	scaleMode: FptAxisScaleMode;
	pressureUnit: FptPressureUnit | string;
	lineXs?: readonly number[];
	hydroXs?: readonly number[];
}

/**
 * Compute a clean X-axis range `[lo, hi]` for `FptPlotCanvas`.
 *
 * - `'valid'` mode fits tightly around `VALID` stations (+ fitted lines), falling back to
 *   positive-pressure QC stations only if no valid stations exist.
 * - `'all'` mode includes both `VALID` and positive-pressure QC stations, while still
 *   excluding `P <= 0` no-pressure tight points (which live in the left-edge gutter).
 * - Hydrostatic baseline points are included only when close enough not to crush valid
 *   reservoir gradient resolution.
 */
export function computeFptPlotXRange(opts: ComputeFptPlotXRangeOptions): [number, number] {
	const { valid, qcMeasured, mode, scaleMode, pressureUnit, lineXs = [], hydroXs = [] } = opts;

	const validXs = valid
		.map((p) => fptPointX(p, mode))
		.filter((v): v is number => v !== null && Number.isFinite(v));
	const qcXs = qcMeasured
		.map((p) => fptPointX(p, mode))
		.filter((v): v is number => v !== null && Number.isFinite(v));

	let xs: number[] =
		scaleMode === 'all'
			? [...validXs, ...qcXs]
			: validXs.length > 0
				? [...validXs]
				: [...qcXs];

	const finiteLines = lineXs.filter((v) => Number.isFinite(v));
	if (xs.length > 0) {
		const dataLo = Math.min(...xs);
		const dataHi = Math.max(...xs);
		const dataSpan = Math.max(dataHi - dataLo, minSpanForUnit(pressureUnit, mode));
		// Include fitted gradient lines only when they don't wildly distort the range
		for (const lx of finiteLines) {
			if (lx >= dataLo - dataSpan * 1.2 && lx <= dataHi + dataSpan * 1.2) {
				xs.push(lx);
			}
		}
	} else if (finiteLines.length > 0) {
		xs = [...finiteLines];
	}

	if (xs.length === 0) {
		const finiteHydro = hydroXs.filter((v) => Number.isFinite(v));
		if (finiteHydro.length > 0) {
			xs = [...finiteHydro];
		} else {
			return mode === 'excess' ? [-100, 100] : [0, 5000];
		}
	}

	let lo = Math.min(...xs);
	let hi = Math.max(...xs);
	const minSpan = minSpanForUnit(pressureUnit, mode);
	let span = hi - lo;
	if (span < minSpan) {
		const mid = 0.5 * (lo + hi);
		lo = mid - 0.5 * minSpan;
		hi = mid + 0.5 * minSpan;
		span = minSpan;
	}

	// Gently include nearby hydrostatic baseline so normal-to-mild overpressure stays contextualized
	const finiteHydro = hydroXs.filter((v) => Number.isFinite(v));
	if (finiteHydro.length > 0) {
		const hLo = Math.min(...finiteHydro);
		const hHi = Math.max(...finiteHydro);
		const reach = mode === 'pressure' ? Math.max(span * 1.6, minSpan * 2.5) : Math.max(span * 0.7, minSpan);
		if (hLo >= lo - reach && hHi <= hi + reach) {
			lo = Math.min(lo, hLo);
			hi = Math.max(hi, hHi);
			span = hi - lo;
		}
	}

	// In Excess mode, gently include 0 if it sits close to the data so the reference line is visible
	if (mode === 'excess') {
		const zeroReach = Math.max(span * 0.75, minSpan);
		if (lo > 0 && lo <= zeroReach) lo = -span * 0.1;
		if (hi < 0 && -hi <= zeroReach) hi = span * 0.1;
		span = hi - lo;
	}

	const pad = Math.max(span * 0.14, minSpan * 0.12);
	lo -= pad;
	hi += pad;

	if (mode === 'pressure' && lo < 0 && Math.min(...xs) >= 0) {
		lo = 0;
	}

	const step = niceRoundStep(hi - lo);
	let snappedLo = Math.floor(lo / step) * step;
	const snappedHi = Math.ceil(hi / step) * step;
	if (mode === 'pressure' && snappedLo < 0 && Math.min(...xs) >= 0) {
		snappedLo = 0;
	}
	return snappedHi > snappedLo ? [snappedLo, snappedHi] : [lo, hi];
}

/**
 * Split positive-pressure QC points into in-range vs off-scale left/right relative to `xRange`.
 * In `'all'` scale mode, all points stay in-range.
 */
export function classifyQcPointsByRange(
	qcMeasured: readonly FptPoint[],
	mode: FptPlotMode,
	xRange: [number, number],
	scaleMode: FptAxisScaleMode
): ClassifiedQcPoints {
	const inRange: FptPoint[] = [];
	const offScaleLeft: FptPoint[] = [];
	const offScaleRight: FptPoint[] = [];

	const [lo, hi] = xRange;
	const eps = (hi - lo) * 1e-6;

	for (const p of qcMeasured) {
		const x = fptPointX(p, mode);
		if (x === null) continue;
		if (scaleMode === 'all' || (x >= lo - eps && x <= hi + eps)) {
			inRange.push(p);
		} else if (x < lo - eps) {
			offScaleLeft.push(p);
		} else {
			offScaleRight.push(p);
		}
	}

	return { inRange, offScaleLeft, offScaleRight };
}

/** Compute horizontal Plotly domain split for the optional left-edge tight-station gutter. */
export function computeTightGutterLayout(showTightGutter: boolean): TightGutterLayout {
	if (!showTightGutter) {
		return {
			mainDomain: [0, 1],
			gutterDomain: null,
			contactLabelX: 0.01
		};
	}
	return {
		mainDomain: [0.088, 1],
		gutterDomain: [0, 0.07],
		contactLabelX: 0.098
	};
}

/**
 * Deterministic small horizontal offset inside the tight gutter (`[-0.35, 0.35]`) so
 * multi-well tight stations at nearby depths remain individually legible.
 */
export function gutterXOffset(wellIndex: number, totalWells: number): number {
	if (totalWells <= 1) return 0;
	const clamped = Math.max(0, Math.min(wellIndex, totalWells - 1));
	return -0.35 + (0.7 * clamped) / (totalWells - 1);
}
