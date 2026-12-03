/**
 * Haworth et al. (1985) mud-gas composition analysis & visualization helpers.
 *
 * Mirrors `quick_pp.fluid_type.gas_composition_analysis` so the frontend can
 * inspect curve completeness, guard against 4-arm caliper C1/C2 confusion,
 * display Haworth summaries, and render a 3-track mud-gas diagnostic strip.
 */

export type MudGasCompleteness = 'full_c1_c5' | 'c1_c4' | 'c1_c3' | 'none';

export interface MudGasCurveDetection {
	available: boolean;
	completeness: MudGasCompleteness;
	c4Mode: 'split' | 'lumped' | 'none';
	c5Mode: 'split' | 'lumped' | 'none';
	hasTotalGas: boolean;
	matched: {
		tgas: string | null;
		c1: string | null;
		c2: string | null;
		c3: string | null;
		ic4: string | null;
		nc4: string | null;
		c4: string | null;
		ic5: string | null;
		nc5: string | null;
		c5: string | null;
	};
	warnings: string[];
}

export interface HaworthClassMeta {
	code: number;
	shortLabel: string;
	label: string;
	color: string;
	phase: 'GAS' | 'OIL' | 'UNCONFIRMED';
}

export const HAWORTH_CLASSES: Record<number, HaworthClassMeta> = {
	0: {
		code: 0,
		shortLabel: 'Non-Rep / Low',
		label: 'Non Representative Sample',
		color: '#94A3B8',
		phase: 'UNCONFIRMED'
	},
	1: {
		code: 1,
		shortLabel: 'Dry Gas',
		label: 'Non Productive Dry Gas',
		color: '#F87171',
		phase: 'GAS'
	},
	2: {
		code: 2,
		shortLabel: 'Prod. Gas',
		label: 'Potentially Productive Gas',
		color: '#DC2626',
		phase: 'GAS'
	},
	3: {
		code: 3,
		shortLabel: 'High-GOR Oil',
		label: 'Potentially Productive High GOR Oil',
		color: '#84CC16',
		phase: 'OIL'
	},
	4: {
		code: 4,
		shortLabel: 'Condensate',
		label: 'Potentially Productive Condensate',
		color: '#FB923C',
		phase: 'GAS'
	},
	5: {
		code: 5,
		shortLabel: 'Prod. Oil',
		label: 'Potentially Productive Oil',
		color: '#16A34A',
		phase: 'OIL'
	},
	6: {
		code: 6,
		shortLabel: 'Residual/Heavy Oil',
		label: 'Residual / Heavy Oil',
		color: '#713F12',
		phase: 'OIL'
	}
};

const GAS_ALIASES: Record<keyof MudGasCurveDetection['matched'], readonly string[]> = {
	tgas: ['TGAS', 'TG', 'TOTGAS', 'TOTAL_GAS', 'GAS_TOT'],
	c1: ['C1', 'METH', 'METHANE', 'CH4', 'GAS_C1'],
	c2: ['C2', 'ETH', 'ETHANE', 'C2H6', 'GAS_C2'],
	c3: ['C3', 'PROP', 'PROPANE', 'C3H8', 'GAS_C3'],
	ic4: ['IC4', 'IBUT', 'IBUTANE', 'I_C4', 'GAS_IC4'],
	nc4: ['NC4', 'NBUT', 'NBUTANE', 'N_C4', 'GAS_NC4'],
	c4: ['C4', 'BUT', 'BUTANE', 'GAS_C4'],
	ic5: ['IC5', 'IPEN', 'IPENTANE', 'I_C5', 'GAS_IC5'],
	nc5: ['NC5', 'NPEN', 'NPENTANE', 'N_C5', 'GAS_NC5'],
	c5: ['C5', 'PENT', 'PENTANE', 'GAS_C5']
};

const CALIPER_LENGTH_UNITS = new Set(['IN', 'IN.', 'INCH', 'INCHES', 'MM', 'CM']);

function hasPositiveFiniteValues(arr: unknown): boolean {
	if (!Array.isArray(arr) || arr.length === 0) return false;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i];
		if (typeof v === 'number' && Number.isFinite(v) && v >= 0) {
			return true;
		}
	}
	return false;
}

function hasAnyStrictlyPositiveValue(arr: unknown): boolean {
	if (!Array.isArray(arr) || arr.length === 0) return false;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i];
		if (typeof v === 'number' && Number.isFinite(v) && v > 0) {
			return true;
		}
	}
	return false;
}

/**
 * Extract curve unit lookup map from well header `curve_lineage` if available.
 */
export function extractCurveUnitsFromHeader(
	header: Record<string, any> | null | undefined
): Record<string, string> {
	const out: Record<string, string> = {};
	const lineage = header?.curve_lineage;
	if (!Array.isArray(lineage)) return out;
	for (const entry of lineage) {
		if (!entry || typeof entry !== 'object') continue;
		const stored = String(entry.stored_curve ?? '').trim().toUpperCase();
		const unit = String(entry.stored_unit ?? entry.source_unit ?? '').trim();
		if (stored && unit) out[stored] = unit;
	}
	return out;
}

/**
 * Detect available mud-gas chromatography curves and report completeness tier.
 */
export function resolveMudGasCurves(
	curves: Record<string, number[]>,
	curveUnits?: Record<string, string>
): MudGasCurveDetection {
	const keyByUpper = new Map<string, string>();
	for (const k of Object.keys(curves || {})) {
		keyByUpper.set(k.toUpperCase(), k);
	}
	const unitsUpper = new Map<string, string>();
	for (const [k, v] of Object.entries(curveUnits || {})) {
		unitsUpper.set(k.toUpperCase(), String(v || '').trim().toUpperCase());
	}

	const pick = (slot: keyof MudGasCurveDetection['matched'], requirePositive: boolean): string | null => {
		for (const alias of GAS_ALIASES[slot]) {
			const actual = keyByUpper.get(alias);
			if (!actual) continue;
			if ((alias === 'C1' || alias === 'C2') && CALIPER_LENGTH_UNITS.has(unitsUpper.get(alias) ?? '')) {
				continue;
			}
			const arr = curves[actual];
			if (requirePositive ? hasAnyStrictlyPositiveValue(arr) : hasPositiveFiniteValues(arr)) {
				return actual;
			}
		}
		return null;
	};

	const matched: MudGasCurveDetection['matched'] = {
		tgas: pick('tgas', true),
		c1: pick('c1', true),
		c2: pick('c2', false),
		c3: pick('c3', false),
		ic4: pick('ic4', false),
		nc4: pick('nc4', false),
		c4: pick('c4', false),
		ic5: pick('ic5', false),
		nc5: pick('nc5', false),
		c5: pick('c5', false)
	};

	const available = Boolean(matched.c1 && matched.c2 && matched.c3);
	const hasSplitC4 = Boolean(matched.ic4 || matched.nc4);
	const hasLumpedC4 = Boolean(matched.c4);
	const c4Mode: MudGasCurveDetection['c4Mode'] = hasSplitC4
		? 'split'
		: hasLumpedC4
			? 'lumped'
			: 'none';

	const hasSplitC5 = Boolean(matched.ic5 || matched.nc5);
	const hasLumpedC5 = Boolean(matched.c5);
	const c5Mode: MudGasCurveDetection['c5Mode'] = hasSplitC5
		? 'split'
		: hasLumpedC5
			? 'lumped'
			: 'none';

	let completeness: MudGasCompleteness = 'none';
	if (available) {
		if (c4Mode !== 'none' && c5Mode !== 'none') completeness = 'full_c1_c5';
		else if (c4Mode !== 'none') completeness = 'c1_c4';
		else completeness = 'c1_c3';
	}

	const warnings: string[] = [];
	if (available) {
		if (completeness === 'c1_c3') {
			warnings.push(
				'C1–C3 only (no C4/C5): Character Ratio (Ch) is unavailable to separate Condensate from High-GOR Oil.'
			);
		} else if (completeness === 'c1_c4') {
			warnings.push(
				'C1–C4 only (no C5): Wetness & Character ratios may slightly underestimate oil heaviness.'
			);
		}
		if (!matched.tgas) {
			warnings.push('No Total Gas (TGAS/TG) curve found; GQR QC is unavailable.');
		}
	}

	return {
		available,
		completeness,
		c4Mode,
		c5Mode,
		hasTotalGas: Boolean(matched.tgas),
		matched,
		warnings
	};
}

export interface HaworthAnalysisResult {
	detection: MudGasCurveDetection;
	depths: number[];
	tgas: (number | null)[];
	c1: (number | null)[];
	c2: (number | null)[];
	c3: (number | null)[];
	c4: (number | null)[];
	c5: (number | null)[];
	wh: (number | null)[];
	bh: (number | null)[];
	ch: (number | null)[];
	gqr: (number | null)[];
	gqFlag: (number | null)[];
	hcTypeFlag: number[];
	c1c2: (number | null)[];
	c1c3: (number | null)[];
	classCounts: Record<number, number>;
	validSamples: number;
	medianWh: number | null;
	medianBh: number | null;
	medianCh: number | null;
	gqrPassPct: number | null;
}

function cleanNonNegative(val: unknown): number | null {
	return typeof val === 'number' && Number.isFinite(val) && val >= 0 ? val : null;
}

function interpolateCoarseGas(
	depths: number[],
	values: (number | null)[],
	maxGapM = 2.5
): (number | null)[] {
	const n = values.length;
	const validIdx: number[] = [];
	for (let i = 0; i < n; i++) {
		if (values[i] !== null && Number.isFinite(depths[i])) {
			validIdx.push(i);
		}
	}
	if (validIdx.length < 2 || validIdx.length === n) return values;
	const out = values.slice();
	for (let k = 0; k < validIdx.length - 1; k++) {
		const i0 = validIdx[k];
		const i1 = validIdx[k + 1];
		if (i1 - i0 <= 1) continue;
		const d0 = depths[i0];
		const d1 = depths[i1];
		const span = Math.abs(d1 - d0);
		if (span <= 0 || span > maxGapM) continue;
		const v0 = values[i0]!;
		const v1 = values[i1]!;
		for (let j = i0 + 1; j < i1; j++) {
			const dj = depths[j];
			if (!Number.isFinite(dj)) continue;
			const frac = (dj - d0) / (d1 - d0);
			out[j] = v0 + frac * (v1 - v0);
		}
	}
	return out;
}

function medianOf(values: (number | null)[]): number | null {
	const finite = values.filter((v): v is number => v !== null && Number.isFinite(v));
	if (finite.length === 0) return null;
	finite.sort((a, b) => a - b);
	const mid = Math.floor(finite.length / 2);
	return finite.length % 2 === 1 ? finite[mid] : (finite[mid - 1] + finite[mid]) / 2;
}

/**
 * Compute Haworth (1985) mud-gas ratios and classifications over `indices`.
 */
export function computeHaworthGasAnalysis(
	curves: Record<string, number[]>,
	indices: number[],
	options: {
		minTotalGas?: number;
		curveUnits?: Record<string, string>;
	} = {}
): HaworthAnalysisResult {
	const detection = resolveMudGasCurves(curves, options.curveUnits);
	const minTotalGas = Math.max(Number(options.minTotalGas ?? 0), 0);
	const deptAll = curves['DEPTH'] ?? curves['DEPT'] ?? [];
	const m = detection.matched;

	const depths: number[] = [];
	const rawTgas: (number | null)[] = [];
	const rawC1: (number | null)[] = [];
	const rawC2: (number | null)[] = [];
	const rawC3: (number | null)[] = [];
	const rawC4: (number | null)[] = [];
	const rawC5: (number | null)[] = [];

	const readPair = (
		lumpedKey: string | null,
		isoKey: string | null,
		normKey: string | null,
		idx: number
	): number | null => {
		const iso = isoKey ? cleanNonNegative(curves[isoKey]?.[idx]) : null;
		const norm = normKey ? cleanNonNegative(curves[normKey]?.[idx]) : null;
		if (iso !== null || norm !== null) {
			return (iso ?? 0) + (norm ?? 0);
		}
		return lumpedKey ? cleanNonNegative(curves[lumpedKey]?.[idx]) : null;
	};

	for (const idx of indices) {
		const d = deptAll[idx];
		depths.push(typeof d === 'number' && Number.isFinite(d) ? d : Number.NaN);
		rawTgas.push(m.tgas ? cleanNonNegative(curves[m.tgas]?.[idx]) : null);
		rawC1.push(m.c1 ? cleanNonNegative(curves[m.c1]?.[idx]) : null);
		rawC2.push(m.c2 ? cleanNonNegative(curves[m.c2]?.[idx]) : null);
		rawC3.push(m.c3 ? cleanNonNegative(curves[m.c3]?.[idx]) : null);
		rawC4.push(readPair(m.c4, m.ic4, m.nc4, idx));
		rawC5.push(readPair(m.c5, m.ic5, m.nc5, idx));
	}

	const tgas = interpolateCoarseGas(depths, rawTgas);
	const c1 = interpolateCoarseGas(depths, rawC1);
	const c2 = interpolateCoarseGas(depths, rawC2);
	const c3 = interpolateCoarseGas(depths, rawC3);
	const c4 = interpolateCoarseGas(depths, rawC4);
	const c5 = interpolateCoarseGas(depths, rawC5);

	const hasAnyC4OrC5 = detection.c4Mode !== 'none' || detection.c5Mode !== 'none';
	const n = depths.length;
	const wh: (number | null)[] = new Array(n).fill(null);
	const bh: (number | null)[] = new Array(n).fill(null);
	const ch: (number | null)[] = new Array(n).fill(null);
	const gqr: (number | null)[] = new Array(n).fill(null);
	const gqFlag: (number | null)[] = new Array(n).fill(null);
	const hcTypeFlag: number[] = new Array(n).fill(0);
	const c1c2: (number | null)[] = new Array(n).fill(null);
	const c1c3: (number | null)[] = new Array(n).fill(null);
	const classCounts: Record<number, number> = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0 };

	let validSamples = 0;
	let gqrValid = 0;
	let gqrPassed = 0;

	for (let i = 0; i < n; i++) {
		const v1 = c1[i];
		const v2 = c2[i];
		const v3 = c3[i];
		if (v1 === null || v2 === null || v3 === null) {
			classCounts[0]++;
			continue;
		}
		const v4 = c4[i] ?? 0;
		const v5 = c5[i] ?? 0;
		const total = v1 + v2 + v3 + v4 + v5;
		if (total <= 0) {
			classCounts[0]++;
			continue;
		}
		validSamples++;

		const whVal = ((v2 + v3 + v4 + v5) / total) * 100;
		wh[i] = whVal;

		const heavy = v3 + v4 + v5;
		const bhVal = heavy > 0 ? (v1 + v2) / heavy : v1 + v2 > 0 ? Number.POSITIVE_INFINITY : Number.NaN;
		bh[i] = Number.isFinite(bhVal) ? bhVal : null;

		let chVal: number | null = null;
		if (hasAnyC4OrC5 && (c4[i] !== null || c5[i] !== null) && v3 > 0) {
			chVal = (v4 + v5) / v3;
			ch[i] = chVal;
		}

		if (v2 > 0) c1c2[i] = v1 / v2;
		if (v3 > 0) c1c3[i] = v1 / v3;

		if (tgas[i] !== null) {
			const weighted = v1 + 2 * v2 + 3 * v3 + 4 * v4 + 5 * v5;
			if (weighted > 0) {
				const gqrVal = tgas[i]! / weighted;
				gqr[i] = gqrVal;
				const pass = gqrVal >= 0.8 && gqrVal <= 1.2 ? 1 : 0;
				gqFlag[i] = pass;
				gqrValid++;
				if (pass === 1) gqrPassed++;
			}
		}

		let code = 0;
		if (total >= minTotalGas) {
			if (whVal < 0.5 || (whVal <= 17.5 && bhVal > 100)) {
				code = 1;
			} else if (whVal >= 0.5 && whVal <= 17.5 && whVal <= bhVal && bhVal <= 100) {
				code = 2;
			} else if (whVal >= 0.5 && whVal <= 17.5 && whVal > bhVal && chVal !== null) {
				code = chVal >= 0.5 ? 3 : 4;
			} else if (whVal > 17.5 && whVal <= 40 && whVal > bhVal) {
				code = 5;
			} else if (whVal > 40) {
				code = 6;
			}
		}
		hcTypeFlag[i] = code;
		classCounts[code] = (classCounts[code] ?? 0) + 1;
	}

	return {
		detection,
		depths,
		tgas,
		c1,
		c2,
		c3,
		c4,
		c5,
		wh,
		bh,
		ch,
		gqr,
		gqFlag,
		hcTypeFlag,
		c1c2,
		c1c3,
		classCounts,
		validSamples,
		medianWh: medianOf(wh),
		medianBh: medianOf(bh),
		medianCh: medianOf(ch),
		gqrPassPct: gqrValid > 0 ? (gqrPassed / gqrValid) * 100 : null
	};
}

export interface MudGasPeakItem {
	id?: string;
	peak_id?: number | null;
	name: string;
	depth: number;
	depth_bottom?: number | null;
	tgas?: number | null;
	c1?: number | null;
	c2?: number | null;
	c3?: number | null;
	ic4?: number | null;
	nc4?: number | null;
	c4?: number | null;
	ic5?: number | null;
	nc5?: number | null;
	c5?: number | null;
	remarks?: string;
}

export interface EvaluatedMudGasPeak {
	peak: MudGasPeakItem;
	midDepth: number;
	total: number | null;
	c4: number | null;
	c5: number | null;
	wh: number | null;
	bh: number | null;
	ch: number | null;
	gqr: number | null;
	gqFlag: number | null;
	hcTypeFlag: number;
	hcMeta: HaworthClassMeta;
}

/**
 * Evaluate Haworth (1985) ratios and fluid type for each discrete ancillary mud-gas peak.
 */
export function evaluateMudGasPeaks(
	peaks: MudGasPeakItem[],
	minTotalGas = 0
): EvaluatedMudGasPeak[] {
	const minTg = Math.max(Number(minTotalGas ?? 0), 0);
	return (peaks || []).map((peak) => {
		const v1 = cleanNonNegative(peak.c1);
		const v2 = cleanNonNegative(peak.c2);
		const v3 = cleanNonNegative(peak.c3);
		const ic4 = cleanNonNegative(peak.ic4);
		const nc4 = cleanNonNegative(peak.nc4);
		const c4Lump = cleanNonNegative(peak.c4);
		const c4Val = ic4 !== null || nc4 !== null ? (ic4 ?? 0) + (nc4 ?? 0) : c4Lump;

		const ic5 = cleanNonNegative(peak.ic5);
		const nc5 = cleanNonNegative(peak.nc5);
		const c5Lump = cleanNonNegative(peak.c5);
		const c5Val = ic5 !== null || nc5 !== null ? (ic5 ?? 0) + (nc5 ?? 0) : c5Lump;

		const tgVal = cleanNonNegative(peak.tgas);
		const dTop = Number(peak.depth);
		const dBot =
			peak.depth_bottom != null && Number.isFinite(Number(peak.depth_bottom)) && Number(peak.depth_bottom) > dTop
				? Number(peak.depth_bottom)
				: null;
		const midDepth = dBot !== null ? (dTop + dBot) / 2 : dTop;

		if (v1 === null || v2 === null || v3 === null) {
			return {
				peak,
				midDepth,
				total: null,
				c4: c4Val,
				c5: c5Val,
				wh: null,
				bh: null,
				ch: null,
				gqr: null,
				gqFlag: null,
				hcTypeFlag: 0,
				hcMeta: HAWORTH_CLASSES[0]
			};
		}
		const v4 = c4Val ?? 0;
		const v5 = c5Val ?? 0;
		const total = v1 + v2 + v3 + v4 + v5;
		if (total <= 0) {
			return {
				peak,
				midDepth,
				total: 0,
				c4: c4Val,
				c5: c5Val,
				wh: null,
				bh: null,
				ch: null,
				gqr: null,
				gqFlag: null,
				hcTypeFlag: 0,
				hcMeta: HAWORTH_CLASSES[0]
			};
		}

		const whVal = ((v2 + v3 + v4 + v5) / total) * 100;
		const heavy = v3 + v4 + v5;
		const bhVal = heavy > 0 ? (v1 + v2) / heavy : v1 + v2 > 0 ? Number.POSITIVE_INFINITY : Number.NaN;
		const hasC4OrC5 = c4Val !== null || c5Val !== null;
		const chVal = hasC4OrC5 && v3 > 0 ? (v4 + v5) / v3 : null;

		let gqrVal: number | null = null;
		let gqFlagVal: number | null = null;
		if (tgVal !== null) {
			const weighted = v1 + 2 * v2 + 3 * v3 + 4 * v4 + 5 * v5;
			if (weighted > 0) {
				gqrVal = tgVal / weighted;
				gqFlagVal = gqrVal >= 0.8 && gqrVal <= 1.2 ? 1 : 0;
			}
		}

		let code = 0;
		if (total >= minTg) {
			if (whVal < 0.5 || (whVal <= 17.5 && bhVal > 100)) {
				code = 1;
			} else if (whVal >= 0.5 && whVal <= 17.5 && whVal <= bhVal && bhVal <= 100) {
				code = 2;
			} else if (whVal >= 0.5 && whVal <= 17.5 && whVal > bhVal && chVal !== null) {
				code = chVal >= 0.5 ? 3 : 4;
			} else if (whVal > 17.5 && whVal <= 40 && whVal > bhVal) {
				code = 5;
			} else if (whVal > 40) {
				code = 6;
			}
		}

		return {
			peak,
			midDepth,
			total,
			c4: c4Val,
			c5: c5Val,
			wh: whVal,
			bh: Number.isFinite(bhVal) ? bhVal : null,
			ch: chVal,
			gqr: gqrVal,
			gqFlag: gqFlagVal,
			hcTypeFlag: code,
			hcMeta: HAWORTH_CLASSES[code]
		};
	});
}

/**
 * Build a 4-track Plotly figure (Chromatograph C1–C5, Haworth Wh/Bh crossover, Ch & GQR, HC Class).
 * Supports continuous log curves, discrete ancillary mud-gas peaks (e.g. from PDF mud logs), or both overlaid.
 */
export function buildMudGasPlotData(
	analysis: HaworthAnalysisResult,
	depthUnit: 'm' | 'ft',
	depthConverter: (m: number) => number,
	baseLayout: Record<string, any>,
	ancillaryPeaks: MudGasPeakItem[] = [],
	minTotalGas = 0
): { traces: any[]; layout: Record<string, any> } {
	const traces: any[] = [];
	const evaluatedPeaks = evaluateMudGasPeaks(ancillaryPeaks, minTotalGas).filter(
		(ep) => Number.isFinite(ep.midDepth) && ep.total !== null && ep.total > 0
	);
	const hasContinuous = analysis.detection.available && analysis.validSamples > 0;
	const hasPeaks = evaluatedPeaks.length > 0;

	if (!hasContinuous && !hasPeaks) {
		return { traces, layout: baseLayout };
	}

	const yDepths = hasContinuous
		? analysis.depths.map((d) => (Number.isFinite(d) ? depthConverter(d) : null))
		: [];
	const allFiniteDepths: number[] = [
		...yDepths.filter((d): d is number => d !== null),
		...evaluatedPeaks.flatMap((ep) => {
			const topC = depthConverter(ep.peak.depth);
			const botC =
				ep.peak.depth_bottom != null && Number.isFinite(Number(ep.peak.depth_bottom))
					? depthConverter(Number(ep.peak.depth_bottom))
					: topC;
			return [topC, botC];
		})
	];
	if (allFiniteDepths.length === 0) return { traces, layout: baseLayout };
	let minD = Math.min(...allFiniteDepths);
	let maxD = Math.max(...allFiniteDepths);
	if (maxD - minD < 1) {
		minD -= 5;
		maxD += 5;
	}

	const posOrNull = (arr: (number | null)[]) =>
		arr.map((v) => (v !== null && Number.isFinite(v) && v > 0 ? v : null));

	if (hasContinuous) {
		// Track 1: Mud-gas chromatograph components (ppm, log scale)
		const compSpecs: Array<{
			name: string;
			values: (number | null)[];
			color: string;
			width: number;
			dash?: string;
		}> = [
			{ name: 'TGAS', values: analysis.tgas, color: '#0F172A', width: 1.5, dash: 'dot' },
			{ name: 'C1', values: analysis.c1, color: '#DC2626', width: 1.8 },
			{ name: 'C2', values: analysis.c2, color: '#EA580C', width: 1.4 },
			{ name: 'C3', values: analysis.c3, color: '#CA8A04', width: 1.3 },
			{ name: 'C4', values: analysis.c4, color: '#16A34A', width: 1.3 },
			{ name: 'C5', values: analysis.c5, color: '#2563EB', width: 1.3 }
		];
		for (const spec of compSpecs) {
			const xs = posOrNull(spec.values);
			if (!xs.some((v) => v !== null)) continue;
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: spec.name,
				x: xs,
				y: yDepths,
				xaxis: 'x',
				yaxis: 'y',
				line: { color: spec.color, width: spec.width, dash: spec.dash ?? 'solid' },
				hovertemplate: `${spec.name}: %{x:,.1f} ppm<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}

		// Track 2: Haworth Wetness (Wh) & Balance (Bh) ratios (log scale)
		const whPos = posOrNull(analysis.wh);
		const bhPos = posOrNull(analysis.bh);
		if (whPos.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Wh (Wetness %)',
				x: whPos,
				y: yDepths,
				xaxis: 'x2',
				yaxis: 'y',
				line: { color: '#DC2626', width: 2.0 },
				hovertemplate: `Wh: %{x:.2f}%<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}
		if (bhPos.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Bh (Balance)',
				x: bhPos,
				y: yDepths,
				xaxis: 'x2',
				yaxis: 'y',
				line: { color: '#0D9488', width: 2.0 },
				hovertemplate: `Bh: %{x:.2f}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}

		// Track 3: Character Ratio (Ch) + GQR (if available)
		const chPos = posOrNull(analysis.ch);
		if (chPos.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Ch (Character)',
				x: chPos,
				y: yDepths,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: '#7C3AED', width: 1.8 },
				hovertemplate: `Ch: %{x:.3f}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}
		const gqrPos = posOrNull(analysis.gqr);
		if (gqrPos.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GQR (TG / Σn·Cn)',
				x: gqrPos,
				y: yDepths,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: '#475569', width: 1.2, dash: 'dash' },
				hovertemplate: `GQR: %{x:.2f}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}

		// Track 4: Haworth Hydrocarbon Type Flag Strip
		for (const code of [1, 2, 4, 3, 5, 6]) {
			const meta = HAWORTH_CLASSES[code];
			const xs: number[] = [];
			const ys: number[] = [];
			for (let i = 0; i < analysis.hcTypeFlag.length; i++) {
				if (analysis.hcTypeFlag[i] === code && yDepths[i] !== null) {
					xs.push(code);
					ys.push(yDepths[i]!);
				}
			}
			if (xs.length === 0) continue;
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `${meta.shortLabel} (${xs.length})`,
				x: xs,
				y: ys,
				xaxis: 'x4',
				yaxis: 'y',
				marker: { color: meta.color, size: 6, symbol: 'square' },
				hovertemplate: `${meta.label}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}
	}

	// Overlay (or standalone render) discrete ancillary mud-gas peaks
	if (hasPeaks) {
		const peakY = evaluatedPeaks.map((ep) => depthConverter(ep.midDepth));
		const peakLabels = evaluatedPeaks.map((ep) => ep.peak.name || 'Peak');
		const peakCompSpecs: Array<{
			name: string;
			pick: (ep: EvaluatedMudGasPeak) => number | null;
			color: string;
		}> = [
			{ name: 'TGAS (Peak)', pick: (ep) => cleanNonNegative(ep.peak.tgas), color: '#0F172A' },
			{ name: 'C1 (Peak)', pick: (ep) => cleanNonNegative(ep.peak.c1), color: '#DC2626' },
			{ name: 'C2 (Peak)', pick: (ep) => cleanNonNegative(ep.peak.c2), color: '#EA580C' },
			{ name: 'C3 (Peak)', pick: (ep) => cleanNonNegative(ep.peak.c3), color: '#CA8A04' },
			{ name: 'C4 (Peak)', pick: (ep) => ep.c4, color: '#16A34A' },
			{ name: 'C5 (Peak)', pick: (ep) => ep.c5, color: '#2563EB' }
		];
		for (const spec of peakCompSpecs) {
			const xs: number[] = [];
			const ys: number[] = [];
			const txt: string[] = [];
			evaluatedPeaks.forEach((ep, i) => {
				const v = spec.pick(ep);
				if (v !== null && v > 0) {
					xs.push(v);
					ys.push(peakY[i]);
					txt.push(peakLabels[i]);
				}
			});
			if (xs.length === 0) continue;
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: hasContinuous ? spec.name : spec.name.replace(' (Peak)', ''),
				x: xs,
				y: ys,
				text: txt,
				xaxis: 'x',
				yaxis: 'y',
				marker: {
					color: spec.color,
					size: 7,
					symbol: 'diamond',
					line: { color: '#FFFFFF', width: 1 }
				},
				hovertemplate: `%{text} · ${spec.name}: %{x:,.1f} ppm<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}

		// Track 2 peak markers: Wh and Bh
		const whPeakX: number[] = [];
		const whPeakY: number[] = [];
		const whPeakT: string[] = [];
		const bhPeakX: number[] = [];
		const bhPeakY: number[] = [];
		const bhPeakT: string[] = [];
		const chPeakX: number[] = [];
		const chPeakY: number[] = [];
		const chPeakT: string[] = [];
		const gqrPeakX: number[] = [];
		const gqrPeakY: number[] = [];
		const gqrPeakT: string[] = [];

		evaluatedPeaks.forEach((ep, i) => {
			if (ep.wh !== null && ep.wh > 0) {
				whPeakX.push(ep.wh);
				whPeakY.push(peakY[i]);
				whPeakT.push(peakLabels[i]);
			}
			if (ep.bh !== null && ep.bh > 0) {
				bhPeakX.push(ep.bh);
				bhPeakY.push(peakY[i]);
				bhPeakT.push(peakLabels[i]);
			}
			if (ep.ch !== null && ep.ch > 0) {
				chPeakX.push(ep.ch);
				chPeakY.push(peakY[i]);
				chPeakT.push(peakLabels[i]);
			}
			if (ep.gqr !== null && ep.gqr > 0) {
				gqrPeakX.push(ep.gqr);
				gqrPeakY.push(peakY[i]);
				gqrPeakT.push(peakLabels[i]);
			}
		});

		if (whPeakX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: hasContinuous ? 'Wh Peak' : 'Wh (Wetness %)',
				x: whPeakX,
				y: whPeakY,
				text: whPeakT,
				xaxis: 'x2',
				yaxis: 'y',
				marker: { color: '#DC2626', size: 8, symbol: 'diamond', line: { color: '#FFFFFF', width: 1 } },
				hovertemplate: `%{text}<br>Wh: %{x:.2f}%<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}
		if (bhPeakX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: hasContinuous ? 'Bh Peak' : 'Bh (Balance)',
				x: bhPeakX,
				y: bhPeakY,
				text: bhPeakT,
				xaxis: 'x2',
				yaxis: 'y',
				marker: { color: '#0D9488', size: 8, symbol: 'diamond', line: { color: '#FFFFFF', width: 1 } },
				hovertemplate: `%{text}<br>Bh: %{x:.2f}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}
		if (chPeakX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: hasContinuous ? 'Ch Peak' : 'Ch (Character)',
				x: chPeakX,
				y: chPeakY,
				text: chPeakT,
				xaxis: 'x3',
				yaxis: 'y',
				marker: { color: '#7C3AED', size: 8, symbol: 'diamond', line: { color: '#FFFFFF', width: 1 } },
				hovertemplate: `%{text}<br>Ch: %{x:.3f}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}
		if (gqrPeakX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: hasContinuous ? 'GQR Peak' : 'GQR (TG / Σn·Cn)',
				x: gqrPeakX,
				y: gqrPeakY,
				text: gqrPeakT,
				xaxis: 'x3',
				yaxis: 'y',
				marker: { color: '#475569', size: 7, symbol: 'circle-open', line: { color: '#475569', width: 1.5 } },
				hovertemplate: `%{text}<br>GQR: %{x:.2f}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
			});
		}

		// Track 4: Discrete peak fluid classes (with label)
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: `Ancillary Peaks (${evaluatedPeaks.length})`,
			x: evaluatedPeaks.map((ep) => (ep.hcTypeFlag > 0 ? ep.hcTypeFlag : 0.7)),
			y: peakY,
			text: evaluatedPeaks.map((ep) => `${ep.peak.name || 'Peak'}: ${ep.hcMeta.label}`),
			xaxis: 'x4',
			yaxis: 'y',
			marker: {
				color: evaluatedPeaks.map((ep) => ep.hcMeta.color),
				size: 9,
				symbol: 'diamond',
				line: { color: '#0F172A', width: 1 }
			},
			hovertemplate: `%{text}<br>Depth: %{y:.2f} ${depthUnit}<extra></extra>`
		});
	}

	const hasAnyGqr =
		analysis.detection.hasTotalGas || evaluatedPeaks.some((ep) => ep.gqr !== null);

	// Haworth reference lines on Track 2 (Wh = 0.5, 17.5, 40; Bh = 100) and Track 3 (Ch = 0.5)
	const shapes: any[] = [
		...[
			{ x: 0.5, color: '#F87171' },
			{ x: 17.5, color: '#16A34A' },
			{ x: 40, color: '#713F12' },
			{ x: 100, color: '#0D9488' }
		].map((g) => ({
			type: 'line',
			xref: 'x2',
			yref: 'y',
			x0: g.x,
			x1: g.x,
			y0: minD,
			y1: maxD,
			line: { color: g.color, width: 1, dash: 'dot' }
		})),
		{
			type: 'line',
			xref: 'x3',
			yref: 'y',
			x0: 0.5,
			x1: 0.5,
			y0: minD,
			y1: maxD,
			line: { color: '#EA580C', width: 1.1, dash: 'dot' }
		}
	];

	const annotations: any[] = [
		{
			text: 'Chromatograph (ppm)',
			x: 0.145,
			y: 1.03,
			xref: 'paper',
			yref: 'paper',
			showarrow: false,
			font: { size: 10, color: '#334155' }
		},
		{
			text: 'Haworth Wh & Bh (0.5 / 17.5 / 40 / 100)',
			x: 0.47,
			y: 1.03,
			xref: 'paper',
			yref: 'paper',
			showarrow: false,
			font: { size: 10, color: '#334155' }
		},
		{
			text: hasAnyGqr ? 'Ch (0.5) & GQR' : 'Character Ratio Ch (0.5)',
			x: 0.74,
			y: 1.03,
			xref: 'paper',
			yref: 'paper',
			showarrow: false,
			font: { size: 10, color: '#334155' }
		},
		{
			text: 'Haworth Fluid',
			x: 0.935,
			y: 1.03,
			xref: 'paper',
			yref: 'paper',
			showarrow: false,
			font: { size: 10, color: '#334155' }
		}
	];

	const layout = {
		...baseLayout,
		title: undefined,
		margin: { l: 58, r: 16, t: 38, b: 48 },
		showlegend: true,
		legend: {
			orientation: 'h',
			x: 0,
			y: -0.1,
			font: { size: 9.5 }
		},
		yaxis: {
			...(baseLayout.yaxis || {}),
			title: { text: `Depth (${depthUnit})`, font: { size: 10 } },
			autorange: 'reversed',
			range: [maxD, minD],
			showgrid: true,
			gridcolor: '#E2E8F0'
		},
		xaxis: {
			domain: [0.0, 0.29],
			type: 'log',
			title: { text: 'Gas (ppm)', font: { size: 9.5 } },
			showgrid: true,
			gridcolor: '#E2E8F0',
			zeroline: false
		},
		xaxis2: {
			domain: [0.32, 0.62],
			type: 'log',
			range: [-1, 3], // 0.1 to 1000
			title: { text: 'Wh (%) / Bh', font: { size: 9.5 } },
			showgrid: true,
			gridcolor: '#E2E8F0',
			zeroline: false
		},
		xaxis3: {
			domain: [0.65, 0.83],
			type: 'linear',
			range: [0, 3],
			title: { text: 'Ch / GQR', font: { size: 9.5 } },
			showgrid: true,
			gridcolor: '#E2E8F0',
			zeroline: false
		},
		xaxis4: {
			domain: [0.86, 1.0],
			type: 'linear',
			range: [0.5, 6.5],
			tickvals: [1, 2, 3, 4, 5, 6],
			ticktext: ['DG', 'G', 'HG', 'C', 'O', 'RO'],
			tickfont: { size: 8.5 },
			title: { text: 'Class', font: { size: 9.5 } },
			showgrid: true,
			gridcolor: '#F1F5F9',
			zeroline: false
		},
		shapes,
		annotations
	};

	return { traces, layout };
}
