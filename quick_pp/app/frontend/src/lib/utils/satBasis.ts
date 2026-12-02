/**
 * Saturation basis helpers.
 *
 * 'effective' pairs PHIE with SWE; 'total' pairs PHIT with SWT. Hydrocarbon pore volume is identical
 * on both bases: PHIT*(1-SWT) = PHIE*(1-SWE). The two pairs must never be mixed, so lookups here
 * return the exact curve for the basis and never fall back to the other one.
 */
export type SatBasis = 'effective' | 'total';
export type SaturationMethod =
	| 'archie'
	| 'waxman_smits'
	| 'simandoux'
	| 'indonesian'
	| 'dual_water';

export interface SatBasisCurves {
	basis: SatBasis;
	/** Porosity curve mnemonic for this basis. */
	phi: 'PHIE' | 'PHIT';
	/** Water-saturation curve mnemonic for this basis. */
	sw: 'SWE' | 'SWT';
	/** The curves of the opposite basis. */
	otherPhi: 'PHIE' | 'PHIT';
	otherSw: 'SWE' | 'SWT';
	phiLabel: string;
	swLabel: string;
	basisLabel: string;
}

export function normalizeSatBasis(value: unknown): SatBasis {
	return value === 'total' ? 'total' : 'effective';
}

/**
 * Native porosity/saturation basis of each resistivity saturation model:
 * - Simandoux & Indonesian evaluate on effective porosity (PHIE -> SWE).
 * - Archie, Waxman-Smits & Dual Water evaluate on total porosity (PHIT -> SWT).
 */
export function satBasisForMethod(method: unknown): SatBasis {
	const m = String(method ?? '')
		.trim()
		.toLowerCase();
	return m === 'simandoux' || m === 'indonesian' ? 'effective' : 'total';
}

export function satCurvesForMethod(method: unknown): SatBasisCurves {
	return satBasisCurves(satBasisForMethod(method));
}

export function satBasisCurves(value: unknown): SatBasisCurves {
	const basis = normalizeSatBasis(value);
	return basis === 'effective'
		? {
				basis,
				phi: 'PHIE',
				sw: 'SWE',
				otherPhi: 'PHIT',
				otherSw: 'SWT',
				phiLabel: 'Φe (PHIE)',
				swLabel: 'Swe (SWE)',
				basisLabel: 'Effective (PHIE / SWE)'
			}
		: {
				basis,
				phi: 'PHIT',
				sw: 'SWT',
				otherPhi: 'PHIE',
				otherSw: 'SWE',
				phiLabel: 'Φt (PHIT)',
				swLabel: 'Swt (SWT)',
				basisLabel: 'Total (PHIT / SWT)'
			};
}

/** Return the exact curve for the basis. Missing curves yield an empty array, never another curve. */
export function pickBasisCurve(curves: Record<string, number[]>, mnemonic: string): number[] {
	return curves[mnemonic] ?? [];
}
