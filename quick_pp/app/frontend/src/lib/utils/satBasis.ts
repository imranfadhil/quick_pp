/**
 * Global Porosity–Saturation Basis Contract helpers (SSOT).
 *
 * 'total' pairs PHIT with SWT (default for new projects);
 * 'effective' pairs PHIE with SWE.
 *
 * Hydrocarbon pore volume is conserved identically across both bases:
 *   PHIT * (1 - SWT) == PHIE * (1 - SWE)
 *
 * Cross-basis pairs (PHIE/SWT or PHIT/SWE) are never permitted; lookups here
 * return the exact curve for the active contract and never silently fall back
 * to the opposite basis.
 */
export type SatBasis = 'effective' | 'total';
export type PseudoJPair = 'phie_swe' | 'phit_swt';
export type SaturationMethod =
	| 'archie'
	| 'waxman_smits'
	| 'simandoux'
	| 'indonesian'
	| 'dual_water';

export const DEFAULT_SAT_BASIS: SatBasis = 'total';

export interface SatBasisCurves {
	basis: SatBasis;
	/** Porosity curve mnemonic for this basis. */
	phi: 'PHIE' | 'PHIT';
	/** Water-saturation curve mnemonic for this basis. */
	sw: 'SWE' | 'SWT';
	/** Pseudo-J pair identifier aligned to this basis. */
	pseudoJPair: PseudoJPair;
	/** The curves of the opposite basis. */
	otherPhi: 'PHIE' | 'PHIT';
	otherSw: 'SWE' | 'SWT';
	phiLabel: string;
	swLabel: string;
	shortLabel: string;
	basisLabel: string;
	coreDryingNote: string;
	scalNote: string;
}

export function normalizeSatBasis(value: unknown): SatBasis {
	const v = String(value ?? '')
		.trim()
		.toLowerCase();
	if (v === 'effective' || v === 'eff' || v === 'phie' || v === 'swe' || v === 'phie_swe') {
		return 'effective';
	}
	if (v === 'total' || v === 'tot' || v === 'phit' || v === 'swt' || v === 'phit_swt') {
		return 'total';
	}
	return DEFAULT_SAT_BASIS;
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
				pseudoJPair: 'phie_swe',
				otherPhi: 'PHIT',
				otherSw: 'SWT',
				phiLabel: 'Φe (PHIE)',
				swLabel: 'Swe (SWE)',
				shortLabel: 'PHIE / SWE',
				basisLabel: 'Effective (PHIE / SWE)',
				coreDryingNote:
					'Effective basis (PHIE) matches humidity-dried core porosity (excludes clay-bound water).',
				scalNote:
					'Effective basis (PHIE / SWE): lab Pc/Kr measurements exclude clay-bound water and align directly with SWE.'
			}
		: {
				basis,
				phi: 'PHIT',
				sw: 'SWT',
				pseudoJPair: 'phit_swt',
				otherPhi: 'PHIE',
				otherSw: 'SWE',
				phiLabel: 'Φt (PHIT)',
				swLabel: 'Swt (SWT)',
				shortLabel: 'PHIT / SWT',
				basisLabel: 'Total (PHIT / SWT)',
				coreDryingNote:
					'Total basis (PHIT) matches oven-dried / Dean-Stark helium core porosity (includes clay-bound water).',
				scalNote:
					'Total basis (PHIT / SWT): verify lab SCAL Pc/Kr saturations include clay-bound water (apply Dean-Stark CBW correction if lab data are on effective basis).'
			};
}

/** Return the exact curve for the basis. Missing curves yield an empty array, never another curve. */
export function pickBasisCurve(curves: Record<string, number[]>, mnemonic: string): number[] {
	return curves[mnemonic] ?? [];
}
