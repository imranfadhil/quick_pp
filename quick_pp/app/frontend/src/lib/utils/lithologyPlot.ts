export const TIGHT_CEMENT_CURVES = ['VCALC', 'VDOLO', 'VANHY', 'VANKE', 'VSIDE'] as const;

export const CLASTIC_LITHO_MODELS = new Set([
	'ssc',
	'sand_shale',
	'vsh_nd',
	'vsh_gr',
	'vsh_bulk'
]);

export const KNOWN_LITHO_MODELS = new Set([
	'ssc',
	'sand_shale',
	'vsh_nd',
	'vsh_gr',
	'vsh_bulk',
	'carbonate',
	'multi_mineral'
]);

/**
 * Return true only when two curves match across EVERY finite paired depth AND
 * share at least one positive (> minPositive) matching value.
 *
 * Comparing zeros (0 === 0 in shale or outside a depth filter) must never classify
 * two distinct mineral curves as duplicates.
 */
export function isDuplicatePositiveCurve(
	a?: readonly (number | null | undefined)[],
	b?: readonly (number | null | undefined)[],
	tol = 1e-4,
	minPositive = 1e-3
): boolean {
	if (!a || !b || a.length === 0 || a.length !== b.length) return false;
	let validPairs = 0;
	let positiveMatches = 0;
	for (let i = 0; i < a.length; i++) {
		const va = a[i];
		const vb = b[i];
		if (
			typeof va === 'number' &&
			Number.isFinite(va) &&
			typeof vb === 'number' &&
			Number.isFinite(vb)
		) {
			validPairs++;
			if (Math.abs(va - vb) > tol) return false;
			if (va > minPositive && vb > minPositive) positiveMatches++;
		}
	}
	return validPairs > 0 && positiveMatches > 0;
}

/**
 * Return true when `curve` has at least one finite value > threshold outside
 * depths flagged as tight/cement streaks (TIGHT_FLAG >= 0.5).
 */
export function hasPositiveNonTightCurve(
	curve?: readonly (number | null | undefined)[],
	tightFlag?: readonly (number | null | undefined)[],
	threshold = 1e-3
): boolean {
	if (!Array.isArray(curve) || curve.length === 0) return false;
	const hasTight = Array.isArray(tightFlag) && tightFlag.length === curve.length;
	for (let i = 0; i < curve.length; i++) {
		const v = curve[i];
		if (typeof v !== 'number' || !Number.isFinite(v) || v <= threshold) continue;
		if (hasTight) {
			const tf = tightFlag![i];
			if (typeof tf === 'number' && Number.isFinite(tf) && tf >= 0.5) continue;
		}
		return true;
	}
	return false;
}

export interface LoadedLithologySanitizeResult {
	/** Legacy duplicate curves to zero in-memory (preserving NaN on non-finite rows). */
	zeroedCurves: Record<string, number[]>;
	/** Model inferred from curves only when config does not specify an explicit clastic/known model. */
	inferredModel: 'carbonate' | 'multi_mineral' | 'ssc' | null;
	carbonateModel?: 'single' | 'double';
	carbonateType?: 'limestone' | 'dolostone';
	detectedMinerals?: string[];
}

/**
 * Inspect loaded lithology curves for legacy carbonate duplicates (VSAND==VCALC,
 * VSILT==VDOLO) and infer a fallback lithology model when well config does not
 * already record an explicit model.
 *
 * Tight-cement streaks (VCALC/VDOLO/VANHY/VANKE/VSIDE on TIGHT_FLAG >= 0.5 rows)
 * in clastic wells are explicitly excluded from carbonate/multi-mineral detection.
 */
export function sanitizeLoadedLithologyCurves(
	numericCurves: Record<string, readonly number[]>,
	configLithoModelKey?: string | null,
	currentModel?: string | null
): LoadedLithologySanitizeResult {
	const savedModel = String(configLithoModelKey ?? '')
		.trim()
		.toLowerCase();
	const hasExplicitModel = KNOWN_LITHO_MODELS.has(savedModel);
	const isSavedClastic = CLASTIC_LITHO_MODELS.has(savedModel);
	const tightFlag = numericCurves['TIGHT_FLAG'];

	const hasPositiveCurve = (col: string) =>
		Array.isArray(numericCurves[col]) &&
		numericCurves[col].some((v) => Number.isFinite(v) && v > 1e-3);

	const hasNonTight = (col: string) =>
		hasPositiveNonTightCurve(numericCurves[col], tightFlag, 1e-3);

	const hasMultiMineralCurves =
		hasNonTight('VCALC') ||
		hasNonTight('VDOLO') ||
		hasNonTight('VANHY') ||
		hasPositiveCurve('VHALI') ||
		hasPositiveCurve('VGLAUC') ||
		hasPositiveCurve('VMUSC') ||
		hasPositiveCurve('VBIOT');

	const zeroedCurves: Record<string, number[]> = {};

	if (!isSavedClastic && hasMultiMineralCurves) {
		if (
			hasNonTight('VCALC') &&
			isDuplicatePositiveCurve(numericCurves['VSAND'], numericCurves['VCALC'])
		) {
			zeroedCurves['VSAND'] = numericCurves['VSAND'].map((v) =>
				Number.isFinite(v) ? 0 : Number.NaN
			);
		}
		if (
			hasNonTight('VDOLO') &&
			isDuplicatePositiveCurve(numericCurves['VSILT'], numericCurves['VDOLO'])
		) {
			zeroedCurves['VSILT'] = numericCurves['VSILT'].map((v) =>
				Number.isFinite(v) ? 0 : Number.NaN
			);
		}

		// Respect explicit saved clastic/known model config (except completing carbonate sub-options)
		if (hasExplicitModel && savedModel !== 'carbonate') {
			return { zeroedCurves, inferredModel: null };
		}

		const effectiveHasPositive = (col: string) => {
			if (zeroedCurves[col]) return false;
			if ((TIGHT_CEMENT_CURVES as readonly string[]).includes(col)) {
				return hasNonTight(col);
			}
			return hasPositiveCurve(col);
		};

		const detectedMinerals: string[] = [];
		if (effectiveHasPositive('VSAND')) detectedMinerals.push('QUARTZ');
		if (effectiveHasPositive('VCALC')) detectedMinerals.push('CALCITE');
		if (effectiveHasPositive('VDOLO')) detectedMinerals.push('DOLOMITE');
		if (effectiveHasPositive('VCLAY') || effectiveHasPositive('VSHALE'))
			detectedMinerals.push('SHALE');
		if (effectiveHasPositive('VANHY')) detectedMinerals.push('ANHYDRITE');
		if (effectiveHasPositive('VHALI')) detectedMinerals.push('HALITE');
		if (effectiveHasPositive('VKAOL')) detectedMinerals.push('KAOLINITE');
		if (effectiveHasPositive('VFELD')) detectedMinerals.push('FELDSPAR');
		if (effectiveHasPositive('VGYPS')) detectedMinerals.push('GYPSUM');
		if (effectiveHasPositive('VPYRI')) detectedMinerals.push('PYRITE');
		if (effectiveHasPositive('VCOAL')) detectedMinerals.push('COAL');
		if (effectiveHasPositive('VILLI')) detectedMinerals.push('ILLITE');
		if (effectiveHasPositive('VSMEC')) detectedMinerals.push('SMECTITE');
		if (effectiveHasPositive('VCHLO')) detectedMinerals.push('CHLORITE');
		if (effectiveHasPositive('VGLAUC')) detectedMinerals.push('GLAUCONITE');
		if (effectiveHasPositive('VMUSC')) detectedMinerals.push('MUSCOVITE');
		if (effectiveHasPositive('VBIOT')) detectedMinerals.push('BIOTITE');
		if (effectiveHasPositive('VKFELD')) detectedMinerals.push('KFELD');
		if (effectiveHasPositive('VALBI')) detectedMinerals.push('ALBITE');
		if (effectiveHasPositive('VSIDE')) detectedMinerals.push('SIDERITE');
		if (effectiveHasPositive('VANKE')) detectedMinerals.push('ANKERITE');
		if (effectiveHasPositive('VKERO')) detectedMinerals.push('KEROGEN');

		if (detectedMinerals.length > 0) {
			const pureCarbonate = detectedMinerals.every((m) =>
				['CALCITE', 'DOLOMITE', 'SHALE', 'COAL'].includes(m)
			);
			const hasCalc = effectiveHasPositive('VCALC');
			const hasDolo = effectiveHasPositive('VDOLO');
			if (
				pureCarbonate &&
				(savedModel === 'carbonate' || !effectiveHasPositive('VSAND'))
			) {
				return {
					zeroedCurves,
					inferredModel: 'carbonate',
					carbonateModel: hasCalc && hasDolo ? 'double' : 'single',
					carbonateType: !hasCalc && hasDolo ? 'dolostone' : 'limestone'
				};
			}
			if (!hasExplicitModel) {
				return {
					zeroedCurves,
					inferredModel: 'multi_mineral',
					detectedMinerals
				};
			}
		}
	} else if (
		!hasExplicitModel &&
		(hasPositiveCurve('VSAND') || hasPositiveCurve('VSILT')) &&
		currentModel === 'multi_mineral'
	) {
		return { zeroedCurves, inferredModel: 'ssc' };
	}

	return { zeroedCurves, inferredModel: null };
}

export interface LithologyClosureQc {
	hasIssue: boolean;
	evaluatedCount: number;
	underClosedCount: number;
	overClosedCount: number;
	minSum: number | null;
	maxSum: number | null;
	meanDeficit: number;
	badgeLabel: string | null;
	tooltip: string | null;
}

/**
 * Evaluate mineral volumetric closure across visible depths.
 *
 * Accepts both matrix-basis (sum ≈ 1.0) and bulk-basis (sum ≈ 1 - PHIT) conventions
 * within `tolerance` (default 0.05 v/v). Flags severe under-closure (e.g. a missing
 * mineral curve such as VSAND) or over-closure (> 1 + tolerance) so renormalization
 * in `scaleLithologyForPlot` cannot silently mask missing lithology fractions.
 */
export function evaluateLithologyClosureQc(
	volumes: readonly (readonly (number | null)[])[],
	phit: readonly (number | null)[],
	tolerance = 0.05
): LithologyClosureQc {
	const n = volumes[0]?.length ?? 0;
	let evaluatedCount = 0;
	let underClosedCount = 0;
	let overClosedCount = 0;
	let minSum = Number.POSITIVE_INFINITY;
	let maxSum = Number.NEGATIVE_INFINITY;
	let deficitAccum = 0;

	for (let i = 0; i < n; i++) {
		let hasFinite = false;
		let sum = 0;
		for (let m = 0; m < volumes.length; m++) {
			const v = volumes[m][i];
			if (v !== null && Number.isFinite(v)) {
				hasFinite = true;
				if (v > 0) sum += v;
			}
		}
		if (!hasFinite || sum <= 1e-4) continue;
		evaluatedCount++;
		if (sum < minSum) minSum = sum;
		if (sum > maxSum) maxSum = sum;

		const phi = phit[i];
		const minExpected =
			phi !== null && Number.isFinite(phi)
				? Math.max(0, 1 - Math.min(1, Math.max(0, phi)))
				: 1.0;

		if (sum < minExpected - tolerance) {
			underClosedCount++;
			deficitAccum += minExpected - sum;
		} else if (sum > 1.0 + tolerance) {
			overClosedCount++;
		}
	}

	const issueCount = underClosedCount + overClosedCount;
	const hasIssue =
		evaluatedCount > 0 && (issueCount >= 3 || issueCount / evaluatedCount >= 0.05);
	const meanDeficit = underClosedCount > 0 ? deficitAccum / underClosedCount : 0;

	let badgeLabel: string | null = null;
	let tooltip: string | null = null;
	if (hasIssue) {
		const parts: string[] = [];
		if (underClosedCount > 0) {
			parts.push(
				`${underClosedCount}/${evaluatedCount} pts under-closed (min ΣV = ${minSum.toFixed(2)}, avg deficit ${meanDeficit.toFixed(2)} v/v)`
			);
		}
		if (overClosedCount > 0) {
			parts.push(
				`${overClosedCount}/${evaluatedCount} pts over-closed (max ΣV = ${maxSum.toFixed(2)} v/v)`
			);
		}
		badgeLabel = underClosedCount >= overClosedCount ? 'ΣV < 1' : 'ΣV > 1';
		tooltip = `Lithology volumetric closure QC: ${parts.join('; ')}. Check for missing/zeroed mineral curves or mixed bulk/matrix fractions.`;
	}

	return {
		hasIssue,
		evaluatedCount,
		underClosedCount,
		overClosedCount,
		minSum: evaluatedCount > 0 ? minSum : null,
		maxSum: evaluatedCount > 0 ? maxSum : null,
		meanDeficit,
		badgeLabel,
		tooltip
	};
}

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
