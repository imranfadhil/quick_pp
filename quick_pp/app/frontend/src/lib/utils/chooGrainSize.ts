const GRAIN_SIZE_NAME_RE = /^(RG|R_G|GRAIN|GSIZE|GS|D50|DGRAIN|GRAIN_SIZE|GRAINSIZE)(_|$)/i;
const EXCLUDED_DEPTH_NAME_RE = /^(DEPT|DEPTH|TVD|TVDSS|TVD_SS)$/i;

/** True when a curve mnemonic matches a conventional grain-size / grain-radius name. */
export function isLikelyGrainSizeCurve(name: string): boolean {
	return GRAIN_SIZE_NAME_RE.test(String(name ?? '').trim());
}

/**
 * Curves usable as a Choo (2010) grain-size input: any non-depth curve with positive
 * finite values, with likely grain-size mnemonics (RG, GRAIN_SIZE, D50, ...) listed first.
 */
export function detectGrainSizeCurves(curves: Record<string, number[]>): string[] {
	const usable = Object.entries(curves)
		.filter(
			([name, arr]) =>
				!EXCLUDED_DEPTH_NAME_RE.test(name) &&
				Array.isArray(arr) &&
				arr.some((v) => Number.isFinite(v) && v > 0)
		)
		.map(([name]) => name);
	const likely = usable.filter((n) => isLikelyGrainSizeCurve(n)).sort();
	const others = usable.filter((n) => !isLikelyGrainSizeCurve(n)).sort();
	return [...likely, ...others];
}

/**
 * Resolve the active grain-size curve for Choo (2010) eq. 9 `rg_curve` mode.
 *
 * Keeps an explicitly selected curve when it exists on the current well, otherwise
 * auto-selects only a likely grain-size mnemonic (never an unrelated log like CALI/GR/PHIT).
 */
export function resolveChooRgCurve(
	selected: string | null | undefined,
	curves: Record<string, number[]>
): string | null {
	const available = detectGrainSizeCurves(curves);
	const trimmed = String(selected ?? '').trim();
	if (trimmed && available.includes(trimmed)) {
		return trimmed;
	}
	const likely = available.find((n) => isLikelyGrainSizeCurve(n));
	return likely ?? null;
}
