export function scaleLithologyForPlot(
	volumes: (number | null)[][],
	phit: (number | null)[],
	includePore = true
): (number | null)[][] {
	const totals = phit.map((_, i) =>
		volumes.reduce((sum, curve) => {
			const value = curve[i];
			return sum + (value !== null && Number.isFinite(value) ? Math.max(value, 0) : 0);
		}, 0)
	);
	return volumes.map((curve) =>
		curve.map((value, i) => {
			if (value === null || !Number.isFinite(value)) return null;
			const phi = phit[i];
			const matrix =
				includePore && phi !== null && Number.isFinite(phi)
					? 1 - Math.min(1, Math.max(0, phi))
					: 1;
			return totals[i] > 0 ? (Math.max(value, 0) * matrix) / totals[i] : 0;
		})
	);
}

export interface FluidPoreStack {
	/** Top of the mineral matrix (= 1 - PHIT) in track v/v units. */
	base: (number | null)[];
	/** Cumulative top of each stacked band, in the order [hydrocarbons..., water]. */
	tops: (number | null)[][];
	/** Volume drawn for each band (bulk v/v). */
	totals: (number | null)[][];
}

/**
 * Stack bulk pore fluids into the pore space left by the mineral matrix so the
 * lithology track reads as "matrix + hydrocarbon + water = 1 v/v".
 *
 * VOIL / VGAS are *bulk* v/v volumes (they already equal PHIT * (1 - Sw)), so they
 * are drawn as-is rather than rescaled to fill the whole pore space. Water is the
 * residual pore volume the hydrocarbons leave behind, i.e. PHIT * Sw, and is always
 * stacked last, so matrix, hydrocarbon and water add up to exactly 1 v/v at every
 * depth. `waterVolumes` is the expected PHIT * Sw band and is only used as a
 * cross-check / fallback when no hydrocarbon curve carries the interval.
 */
export function stackFluidPoreVolumes(
	hydrocarbonVolumes: (number | null)[][],
	phit: (number | null)[],
	waterVolumes: (number | null)[]
): FluidPoreStack {
	const series = [...hydrocarbonVolumes, waterVolumes];
	const residualIndex = series.length - 1;
	const n = phit.length;
	const base: (number | null)[] = new Array(n).fill(null);
	const tops: (number | null)[][] = series.map(() => new Array(n).fill(null));
	const totals: (number | null)[][] = series.map(() => new Array(n).fill(null));

	const read = (arr: (number | null)[], i: number): number => {
		const v = arr[i];
		return v !== null && Number.isFinite(v) && v > 0 ? v : 0;
	};

	for (let i = 0; i < n; i++) {
		const phi = phit[i];
		if (phi === null || !Number.isFinite(phi)) continue;
		const pore = Math.min(1, Math.max(0, phi));
		const matrix = 1 - pore;
		base[i] = matrix;

		let hcSum = 0;
		for (let f = 0; f < residualIndex; f++) hcSum += read(series[f], i);
		// Defensive: never let the hydrocarbons overflow the pore space.
		const hcScale = hcSum > pore && hcSum > 0 ? pore / hcSum : 1;

		let cum = matrix;
		let hcDrawn = 0;
		for (let f = 0; f < series.length; f++) {
			let vol: number;
			if (f === residualIndex) {
				// Water takes the pore volume the hydrocarbons leave behind, which equals
				// PHIT x Sw whenever the hydrocarbon curves are correct. Falling back to the
				// expected PHIT x Sw band keeps the stack closed when HC data is absent.
				const expected = read(series[f], i);
				vol = hcDrawn > 0 ? Math.max(0, pore - hcDrawn) : Math.min(expected, pore);
			} else {
				vol = read(series[f], i) * hcScale;
				hcDrawn += vol;
			}
			cum = Math.min(1, cum + vol);
			tops[f][i] = cum;
			totals[f][i] = vol;
		}
	}

	return { base, tops, totals };
}
