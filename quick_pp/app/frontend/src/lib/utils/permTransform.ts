import type {
	PermTransformEquationType,
	PermTransformExtraPredictor,
	PermTransformFitEntry
} from '$lib/state/projectData.svelte';
import { fmtNum } from './formatters.ts';
import { toFiniteOrNull } from './numericGuards.ts';

export const PERM_EXTRA_PREDICTOR_ORDER: readonly PermTransformExtraPredictor[] = [
	'VSHALE',
	'SWIRR',
	'DT'
];

export const PERM_PREDICTOR_SHORT_LABEL: Record<PermTransformExtraPredictor, string> = {
	VSHALE: 'Vsh',
	SWIRR: 'Swirr',
	DT: 'DT'
};

export function getFitExtraCoeffs(
	fit: Partial<PermTransformFitEntry> | null | undefined,
	extraPredictors: readonly PermTransformExtraPredictor[]
): Record<string, number> {
	const out: Record<string, number> = {};
	if (!extraPredictors.length) return out;
	const raw = fit?.extra_coeffs ?? {};
	for (const p of extraPredictors) {
		const rawVal = p in raw ? toFiniteOrNull(raw[p]) : null;
		const cVal = p === 'VSHALE' ? toFiniteOrNull(fit?.c) : null;
		if (rawVal !== null) {
			out[p] = rawVal;
		} else if (cVal !== null) {
			out[p] = cVal;
		} else {
			out[p] = 0;
		}
	}
	return out;
}

export function hasPhysicalSignWarning(
	b: number,
	extraCoeffs?: Record<string, number> | null
): boolean {
	if (Number.isFinite(b) && b < 0) return true;
	if (!extraCoeffs) return false;
	if (Number.isFinite(extraCoeffs['VSHALE']) && extraCoeffs['VSHALE'] > 0) return true;
	if (Number.isFinite(extraCoeffs['SWIRR']) && extraCoeffs['SWIRR'] > 0) return true;
	return false;
}

/**
 * Evaluate univariate or multivariate log-linear permeability transform.
 * Returns null if phi <= 0 or if a predictor with a non-zero coefficient is missing/invalid.
 */
export function evalPermTransformEquation(
	phi: number,
	a: number,
	b: number,
	eqType: PermTransformEquationType,
	extraPredictors: readonly PermTransformExtraPredictor[] = [],
	extraCoeffs?: Record<string, number> | null,
	extraVals?: Partial<Record<PermTransformExtraPredictor, number | null | undefined>> | null
): number | null {
	if (!Number.isFinite(phi) || phi <= 0 || !Number.isFinite(a) || a <= 0 || !Number.isFinite(b)) {
		return null;
	}
	let logK = Math.log10(Math.max(a, 1e-16));
	if (eqType === 'semilog_exp') {
		logK += b * phi;
	} else {
		logK += b * Math.log10(Math.max(phi, 1e-6));
	}

	if (extraPredictors.length > 0 && extraCoeffs) {
		for (const pred of extraPredictors) {
			const cVal = Number(extraCoeffs[pred] ?? 0);
			if (!Number.isFinite(cVal) || cVal === 0) continue;
			const rawX = extraVals?.[pred];
			if (rawX === null || rawX === undefined || !Number.isFinite(rawX)) {
				return null;
			}
			if (pred === 'SWIRR') {
				if (rawX <= 0) return null;
				logK += cVal * Math.log10(Math.max(1e-3, Math.min(1.0, rawX)));
			} else if (pred === 'DT') {
				if (rawX <= 0) return null;
				logK += cVal * rawX;
			} else {
				logK += cVal * rawX;
			}
		}
	}

	const k = Math.pow(10, Math.max(-12, Math.min(12, logK)));
	return Number.isFinite(k) ? k : null;
}

export function formatPermFormulaBadge(
	kSym: string,
	pSym: string,
	eqType: PermTransformEquationType,
	extraPredictors: readonly PermTransformExtraPredictor[] = [],
	vshLabel: string = 'Vsh'
): string {
	if (eqType === 'cloud_transform') {
		return `${kSym} ~ F⁻¹(p(z) | ${pSym}) · Cloud`;
	}
	if (!extraPredictors.length) {
		return eqType === 'semilog_exp'
			? `${kSym} = a · 10^(b·${pSym})`
			: `${kSym} = a · ${pSym}^b`;
	}
	const hasVsh = extraPredictors.includes('VSHALE');
	const hasSwirr = extraPredictors.includes('SWIRR');
	const hasDt = extraPredictors.includes('DT');
	const linTerms: string[] = [];
	if (eqType === 'semilog_exp') linTerms.push(`b·${pSym}`);
	if (hasVsh) linTerms.push(`c₁·${vshLabel}`);
	if (hasDt) linTerms.push(`c_dt·DT`);

	const parts: string[] = ['a'];
	if (eqType === 'power_law') parts.push(`${pSym}^b`);
	if (hasSwirr) parts.push(`Swirr^c_sw`);
	if (linTerms.length > 0) parts.push(`10^(${linTerms.join(' + ')})`);
	return `${kSym} = ${parts.join(' · ')}`;
}

export function formatPermFitLabel(
	a: number,
	b: number,
	eqType: PermTransformEquationType,
	extraPredictors: readonly PermTransformExtraPredictor[] = [],
	extraCoeffs?: Record<string, number> | null
): string {
	const fmtA = (val: number) =>
		Math.abs(val) >= 100
			? fmtNum(val, 1)
			: Math.abs(val) >= 1
				? fmtNum(val, 3)
				: Number(val.toPrecision(3)).toString();
	if (eqType === 'cloud_transform') {
		return `Cloud P50 (slope ${fmtNum(b, 2)})`;
	}
	if (!extraPredictors.length) {
		return eqType === 'semilog_exp'
			? `${fmtA(a)}·10^(${fmtNum(b, 2)}·Φ)`
			: `${fmtA(a)}·Φ^${fmtNum(b, 2)}`;
	}
	const parts: string[] = [fmtA(a)];
	const expTerms: string[] = [];
	if (eqType === 'power_law') {
		parts.push(`Φ^${fmtNum(b, 2)}`);
	} else {
		expTerms.push(`${fmtNum(b, 2)}Φ`);
	}
	if (extraPredictors.includes('SWIRR')) {
		const cSw = Number(extraCoeffs?.['SWIRR'] ?? 0);
		parts.push(`Swirr^${fmtNum(cSw, 2)}`);
	}
	if (extraPredictors.includes('VSHALE')) {
		const cV = Number(extraCoeffs?.['VSHALE'] ?? 0);
		expTerms.push(`${cV >= 0 ? '+' : ''}${fmtNum(cV, 2)}Vsh`);
	}
	if (extraPredictors.includes('DT')) {
		const cDt = Number(extraCoeffs?.['DT'] ?? 0);
		expTerms.push(`${cDt >= 0 ? '+' : ''}${fmtNum(cDt, 3)}DT`);
	}
	if (expTerms.length > 0) {
		const expr = expTerms.join(' ').replace(/^\+/, '');
		parts.push(`10^(${expr})`);
	}
	return parts.join('·');
}
