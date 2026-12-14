/**
 * Hydrocarbon hydrogen index (HI) estimate from true HC density, using the
 * Gaymard & Poupon (1968) two-regime linear simplification (oil capped at
 * 1.00 fresh-water equivalent per Schlumberger 1989 / Kleinberg & Vinegar 1996).
 * Mirrors `estimate_hc_hydrogen_index` in `quick_pp/qaqc.py`.
 *
 * - gas: HI = 2.2 * rho
 * - oil: HI = min(rho + 0.3, 1.00)
 * - auto: gas when rho <= 0.25 g/cc, else oil (both give 0.55 at 0.25 g/cc)
 */
export type HcFluidType = 'auto' | 'gas' | 'oil';

export function estimateHcHydrogenIndex(rhoHc: number, fluidType: HcFluidType = 'auto'): number {
	const gas = 2.2 * rhoHc;
	const oil = Math.min(rhoHc + 0.3, 1.0);
	if (fluidType === 'gas') return gas;
	if (fluidType === 'oil') return oil;
	return rhoHc <= 0.25 ? gas : oil;
}

/** Effective constant-mode HI: manual value when auto is off, otherwise the density-based estimate. */
export function effectiveHcHydrogenIndex(lp: {
	rhoHc: number;
	hiHc: number;
	hcHiAuto?: boolean;
	hcFluidType?: HcFluidType;
}): number {
	if (lp.hcHiAuto === false) return lp.hiHc;
	return estimateHcHydrogenIndex(lp.rhoHc, lp.hcFluidType ?? 'auto');
}
