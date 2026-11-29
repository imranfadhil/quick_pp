export function scaleLithologyForPlot(
	volumes: (number | null)[][],
	phit: (number | null)[]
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
			const matrix = phi !== null && Number.isFinite(phi) ? 1 - Math.min(1, Math.max(0, phi)) : 1;
			return totals[i] > 0 ? Math.max(value, 0) * matrix / totals[i] : 0;
		})
	);
}

export interface FluidPoreStack {
	/** Top of the mineral matrix (= 1 - PHIT) in track v/v units. */
	base: (number | null)[];
	/** Cumulative top of each stacked fluid, in the same order as the input volumes. */
	tops: (number | null)[][];
	/** Total fluid volume actually drawn in the pore space. */
	totals: (number | null)[];
}

/**
 * Stack pore fluids (VOIL / VGAS / VWATER) into the pore space left by the
 * mineral matrix, so the lithology track reads as "matrix + fluids = 1 v/v".
 *
 * Fluid curves are normalised to the PHIT pore volume used to scale the matrix,
 * which keeps the fill geometry consistent even when the fluid volumes were
 * computed from a different porosity curve (e.g. PHIT_CONSTRUCTED).
 */
export function stackFluidPoreVolumes(
	fluidVolumes: (number | null)[][],
	phit: (number | null)[]
): FluidPoreStack {
	const n = phit.length;
	const base: (number | null)[] = new Array(n).fill(null);
	const tops: (number | null)[][] = fluidVolumes.map(() => new Array(n).fill(null));
	const totals: (number | null)[] = new Array(n).fill(null);

	for (let i = 0; i < n; i++) {
		const phi = phit[i];
		if (phi === null || !Number.isFinite(phi)) continue;
		const pore = Math.min(1, Math.max(0, phi));
		const matrix = 1 - pore;
		base[i] = matrix;
		totals[i] = 0;

		let sum = 0;
		for (const arr of fluidVolumes) {
			const v = arr[i];
			if (v !== null && Number.isFinite(v) && v > 0) sum += v;
		}
		if (sum <= 0) {
			for (const arr of tops) arr[i] = matrix;
			continue;
		}

		const scale = pore / sum;
		let cum = matrix;
		for (let f = 0; f < fluidVolumes.length; f++) {
			const v = fluidVolumes[f][i];
			const vol = v !== null && Number.isFinite(v) && v > 0 ? v * scale : 0;
			cum = Math.min(1, cum + vol);
			tops[f][i] = cum;
		}
		totals[i] = cum - matrix;
	}

	return { base, tops, totals };
}
