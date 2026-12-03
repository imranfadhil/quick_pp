export type HingleYAxis = 'PHIT' | 'RHOB' | 'DTC';

export interface HingleAxisSpec {
	yAxis: HingleYAxis;
	matrixVal: number;
	fluidVal: number;
	yTitle: string;
	unit: string;
	matrixSymbol: string;
	invertY: boolean;
}

export interface HingleLithoDefaultsInput {
	model?: string;
	carbonateType?: string;
	drySandRhob?: number;
	dryCalcRhob?: number;
	dryDoloRhob?: number;
	fluidRhob?: number;
	rhoWater?: number;
	sonicFluidDt?: number;
}

export function defaultHingleEndpoints(
	yAxis: HingleYAxis,
	litho?: HingleLithoDefaultsInput
): HingleAxisSpec {
	const isCarb = litho?.model === 'carbonate';
	const isDolo = isCarb && litho?.carbonateType === 'dolostone';

	if (yAxis === 'RHOB') {
		const matrixVal = isDolo
			? (litho?.dryDoloRhob ?? 2.87)
			: isCarb
				? (litho?.dryCalcRhob ?? 2.71)
				: (litho?.drySandRhob ?? 2.65);
		const fluidVal = litho?.fluidRhob ?? litho?.rhoWater ?? 1.0;
		return {
			yAxis: 'RHOB',
			matrixVal,
			fluidVal,
			yTitle: 'Bulk Density RHOB (g/cc)',
			unit: 'g/cc',
			matrixSymbol: 'ρma',
			invertY: true
		};
	}

	if (yAxis === 'DTC') {
		const matrixVal = isDolo ? 43.5 : isCarb ? 47.6 : 55.5;
		const fluidVal = litho?.sonicFluidDt ?? 189.0;
		return {
			yAxis: 'DTC',
			matrixVal,
			fluidVal,
			yTitle: 'Compressional Slowness DTC (µs/ft)',
			unit: 'µs/ft',
			matrixSymbol: 'Δtma',
			invertY: false
		};
	}

	return {
		yAxis: 'PHIT',
		matrixVal: 0.0,
		fluidVal: 1.0,
		yTitle: 'Total Porosity Φ (v/v)',
		unit: 'v/v',
		matrixSymbol: 'Φ₀',
		invertY: false
	};
}

/**
 * Transform true resistivity Rt [ohm.m] to the linear Hingle x-coordinate Rt^(-1/m).
 */
export function hingleX(rt: number, m: number): number {
	if (!Number.isFinite(rt) || rt <= 0 || !Number.isFinite(m) || m <= 0) return Number.NaN;
	return Math.pow(rt, -1 / m);
}

/**
 * Compute straight iso-Sw ray endpoints radiating from the zero-porosity matrix intercept
 * (x = 0, y = matrixVal) on a Hingle plot.
 */
export function hingleIsoSwRay(params: {
	a: number;
	m: number;
	n: number;
	rw: number;
	sw: number;
	matrixVal: number;
	fluidVal: number;
	phiMax?: number;
}): { x: [number, number]; y: [number, number] } {
	const { a, m, n, rw, sw, matrixVal, fluidVal, phiMax = 0.45 } = params;
	if (
		!Number.isFinite(a) ||
		a <= 0 ||
		!Number.isFinite(m) ||
		m <= 0 ||
		!Number.isFinite(n) ||
		n <= 0 ||
		!Number.isFinite(rw) ||
		rw <= 0 ||
		!Number.isFinite(sw) ||
		sw <= 0
	) {
		return { x: [0, 0], y: [matrixVal, matrixVal] };
	}
	const xEnd = Math.pow(Math.pow(sw, n) / (a * rw), 1 / m) * phiMax;
	const yEnd = matrixVal + phiMax * (fluidVal - matrixVal);
	return { x: [0, xEnd], y: [matrixVal, yEnd] };
}

/**
 * Compute a robust upper bound for the Hingle x-axis (Rt^(-1/m)) so extreme low-Rt
 * outliers do not compress the reservoir cloud into the left edge of the chart.
 */
export function computeHingleXMax(xVals: number[], a: number, m: number, rw: number): number {
	const safeA = Number.isFinite(a) && a > 0 ? a : 1.0;
	const safeM = Number.isFinite(m) && m > 0 ? m : 2.0;
	const safeRw = Number.isFinite(rw) && rw > 0 ? rw : 0.08;
	const xWaterRef = Math.pow(1 / (safeA * safeRw), 1 / safeM) * 0.4;

	const valid = xVals.filter((v) => Number.isFinite(v) && v >= 0);
	if (valid.length === 0) {
		return Math.max(xWaterRef * 1.1, 1.0);
	}
	const sorted = [...valid].sort((u, v) => u - v);
	const p98Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.98));
	const p98 = sorted[p98Idx];
	return Math.max(p98 * 1.15, xWaterRef * 0.6, 0.1);
}

const HINGLE_RT_CANDIDATES = [
	Number.POSITIVE_INFINITY,
	1000,
	500,
	200,
	100,
	50,
	25,
	10,
	5,
	2,
	1,
	0.5,
	0.2,
	0.1,
	0.05,
	0.02,
	0.01
];

/**
 * Generate non-overlapping Rt tick locations and labels on a linear Rt^(-1/m) axis.
 */
export function buildHingleRtTicks(
	xMax: number,
	m: number,
	minGapFrac = 0.08
): { tickvals: number[]; ticktext: string[] } {
	const safeM = Number.isFinite(m) && m > 0 ? m : 2.0;
	const safeXMax = Number.isFinite(xMax) && xMax > 0 ? xMax : 1.0;
	const minGap = Math.max(safeXMax * minGapFrac, 1e-9);

	const tickvals: number[] = [];
	const ticktext: string[] = [];
	let lastX = Number.NEGATIVE_INFINITY;

	for (const rt of HINGLE_RT_CANDIDATES) {
		const x = !Number.isFinite(rt) ? 0 : Math.pow(rt, -1 / safeM);
		if (x > safeXMax * 1.02) continue;
		if (x - lastX < minGap) continue;
		tickvals.push(x);
		ticktext.push(!Number.isFinite(rt) ? '∞' : String(rt));
		lastX = x;
	}

	return { tickvals, ticktext };
}
