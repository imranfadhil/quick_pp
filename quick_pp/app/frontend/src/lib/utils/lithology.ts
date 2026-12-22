import type {
	LithoEndpointParams,
	SaturationModelParams,
	VshBaselineInterval,
	VshGrTransform
} from '../state/workbench.svelte';
import { gorMetricToScfStb, salinityFromRmf } from './fluidUnits.ts';

export const VSH_GR_TRANSFORM_OPTIONS: {
	value: VshGrTransform;
	label: string;
	shortLabel: string;
	formula: string;
}[] = [
	{ value: 'linear', label: 'Linear (IGR)', shortLabel: 'Linear', formula: 'Vsh = IGR' },
	{
		value: 'larionov_tertiary',
		label: 'Larionov (1969) Tertiary',
		shortLabel: 'Lar. Tert.',
		formula: '0.083 × (2^(3.7·IGR) − 1)'
	},
	{
		value: 'larionov_older',
		label: 'Larionov (1969) Older Rocks',
		shortLabel: 'Lar. Older',
		formula: '0.33 × (2^(2·IGR) − 1)'
	},
	{
		value: 'clavier',
		label: 'Clavier (1971)',
		shortLabel: 'Clavier',
		formula: '1.7 − √(3.38 − (IGR + 0.7)²)'
	},
	{
		value: 'steiber',
		label: 'Steiber (1970)',
		shortLabel: 'Steiber',
		formula: 'IGR / (3 − 2·IGR)'
	},
	{
		value: 'density_ratio',
		label: 'Density Ratio (Mass→Vol)',
		shortLabel: 'ρb/ρsh',
		formula: 'IGR × (RHOB / ρsh)'
	}
];

export function applyVshGrTransform(
	igr: number,
	transform: VshGrTransform | string = 'linear',
	rhob?: number | null,
	rhoShale = 2.65
): number {
	if (!Number.isFinite(igr)) return Number.NaN;
	const x = Math.max(0, Math.min(1, igr));
	switch (transform) {
		case 'larionov_tertiary':
			return Math.max(0, Math.min(1, 0.083 * (2 ** (3.7 * x) - 1)));
		case 'larionov_older':
			return Math.max(0, Math.min(1, 0.33 * (2 ** (2 * x) - 1)));
		case 'clavier': {
			const rad = Math.max(0, 3.38 - (x + 0.7) ** 2);
			return Math.max(0, Math.min(1, 1.7 - Math.sqrt(rad)));
		}
		case 'steiber':
			return Math.max(0, Math.min(1, x / (3 - 2 * x)));
		case 'density_ratio': {
			if (rhob != null && Number.isFinite(rhob) && rhob > 0.5 && Number.isFinite(rhoShale) && rhoShale > 0) {
				return Math.max(0, Math.min(1, x * (rhob / rhoShale)));
			}
			return x;
		}
		default:
			return x;
	}
}

export function inverseVshGrTransform(
	vsh: number,
	transform: VshGrTransform | string = 'linear',
	rhob?: number | null,
	rhoShale = 2.65
): number {
	if (!Number.isFinite(vsh)) return Number.NaN;
	const y = Math.max(0, Math.min(1, vsh));
	switch (transform) {
		case 'larionov_tertiary':
			return Math.max(0, Math.min(1, Math.log2(y / 0.083 + 1) / 3.7));
		case 'larionov_older':
			return Math.max(0, Math.min(1, Math.log2(y / 0.33 + 1) / 2));
		case 'clavier': {
			const rad = Math.max(0, 3.38 - (1.7 - y) ** 2);
			return Math.max(0, Math.min(1, Math.sqrt(rad) - 0.7));
		}
		case 'steiber':
			return Math.max(0, Math.min(1, (3 * y) / (1 + 2 * y)));
		case 'density_ratio': {
			if (
				rhob != null &&
				Number.isFinite(rhob) &&
				rhob > 0.5 &&
				Number.isFinite(rhoShale) &&
				rhoShale > 0
			) {
				return Math.max(0, Math.min(1, y * (rhoShale / rhob)));
			}
			return y;
		}
		default:
			return y;
	}
}

type GammaParams = Pick<
	LithoEndpointParams,
	| 'model'
	| 'gammaSource'
	| 'gammaCurve'
	| 'thoriumCurve'
	| 'potassiumCurve'
	| 'cgrThCoefficient'
	| 'cgrKCoefficient'
	| 'grClean'
	| 'grClay'
	| 'grCleanBottom'
	| 'grClayBottom'
	| 'gammaClean'
	| 'gammaShale'
	| 'gammaCleanBottom'
	| 'gammaShaleBottom'
	| 'gammaEndpoints'
	| 'spCurve'
	| 'spClean'
	| 'spShale'
	| 'spDetrend'
	| 'spPolarity'
	| 'vshGrTransform'
	| 'vshGrBaselineMode'
	| 'vshGrIntervals'
	| 'vshGrDepthBasis'
	| 'vshGrCompositeMode'
	| 'vshGrRhoShale'
>;

const GAMMA_CALIB_MODELS = new Set(['vsh_gr', 'ssc', 'sand_shale', 'vsh_nd', 'carbonate']);

export function gammaKey(lp: GammaParams): string {
	if (!GAMMA_CALIB_MODELS.has(lp.model) || lp.gammaSource === 'gr') return 'gr';
	if (lp.gammaSource === 'cgr') return `curve:${lp.gammaCurve.toUpperCase()}`;
	if (lp.gammaSource === 'sp') return `sp:${(lp.spCurve || 'SP').toUpperCase()}`;
	if (lp.gammaSource === 'min_gr_sp') return 'min_gr_sp';
	return 'derived_cgr';
}

export function gammaEndpoints(lp: GammaParams): { clean: number; shale: number } {
	return gammaKey(lp) === 'gr'
		? { clean: lp.grClean, shale: lp.grClay }
		: { clean: lp.gammaClean, shale: lp.gammaShale };
}

export function setGammaEndpoints(lp: GammaParams, clean: number, shale: number): void {
	const key = gammaKey(lp);
	if (key === 'gr') {
		lp.grClean = clean;
		lp.grClay = shale;
	} else {
		lp.gammaClean = clean;
		lp.gammaShale = shale;
		lp.gammaEndpoints[key] = { clean, shale };
	}
}

export function selectGamma(
	lp: GammaParams,
	selection: Partial<Pick<GammaParams, 'gammaSource' | 'gammaCurve'>>
): void {
	const oldKey = gammaKey(lp);
	if (oldKey !== 'gr') lp.gammaEndpoints[oldKey] = gammaEndpoints(lp);
	Object.assign(lp, selection);
	const key = gammaKey(lp);
	if (key !== 'gr' && key !== oldKey) {
		const endpoints = lp.gammaEndpoints[key] ?? (Object.keys(lp.gammaEndpoints).length === 0
			? { clean: lp.gammaClean, shale: lp.gammaShale }
			: { clean: 20, shale: 120 });
		lp.gammaClean = endpoints.clean;
		lp.gammaShale = endpoints.shale;
	}
}

export function selectedGamma(lp: GammaParams, curves: Record<string, number[]>): number[] {
	const key = gammaKey(lp);
	if (key === 'gr' || lp.gammaSource === 'min_gr_sp') return curves['GR'] ?? [];
	if (lp.gammaSource === 'sp') return curves[(lp.spCurve || 'SP').toUpperCase()] ?? [];
	if (lp.gammaSource === 'cgr') return curves[lp.gammaCurve.toUpperCase()] ?? [];
	const th = curves[lp.thoriumCurve.toUpperCase()] ?? [];
	const k = curves[lp.potassiumCurve.toUpperCase()] ?? [];
	if (!Number.isFinite(lp.cgrThCoefficient) || lp.cgrThCoefficient <= 0 ||
		!Number.isFinite(lp.cgrKCoefficient) || lp.cgrKCoefficient <= 0) return [];
	return th.map((value, i) =>
		Number.isFinite(value) && value >= 0 && Number.isFinite(k[i]) && k[i] >= 0
			? value * lp.cgrThCoefficient + k[i] * lp.cgrKCoefficient
			: Number.NaN
	);
}

export function gammaLabel(lp: GammaParams): string {
	if (gammaKey(lp) === 'gr') return 'GR';
	if (lp.gammaSource === 'sp') return (lp.spCurve || 'SP').toUpperCase();
	if (lp.gammaSource === 'min_gr_sp') return 'min(GR, SP)';
	return lp.gammaSource === 'cgr' ? lp.gammaCurve.toUpperCase() : 'Derived CGR';
}

export function gammaBottomEndpoints(lp: GammaParams): { clean: number; shale: number } {
	const top = gammaEndpoints(lp);
	if (gammaKey(lp) === 'gr') {
		return {
			clean: lp.grCleanBottom != null && Number.isFinite(lp.grCleanBottom) ? lp.grCleanBottom : top.clean,
			shale: lp.grClayBottom != null && Number.isFinite(lp.grClayBottom) ? lp.grClayBottom : top.shale
		};
	}
	return {
		clean: lp.gammaCleanBottom != null && Number.isFinite(lp.gammaCleanBottom) ? lp.gammaCleanBottom : top.clean,
		shale: lp.gammaShaleBottom != null && Number.isFinite(lp.gammaShaleBottom) ? lp.gammaShaleBottom : top.shale
	};
}

export function setGammaBottomEndpoints(lp: GammaParams, clean: number, shale: number): void {
	if (gammaKey(lp) === 'gr') {
		lp.grCleanBottom = clean;
		lp.grClayBottom = shale;
	} else {
		lp.gammaCleanBottom = clean;
		lp.gammaShaleBottom = shale;
	}
}

export function evaluateGammaBaselines(
	lp: GammaParams,
	depths: number[],
	tvds?: number[]
): { cleanLine: number[]; shaleLine: number[]; transforms: (VshGrTransform | null)[] } {
	const n = depths.length;
	const cleanLine = new Array<number>(n).fill(Number.NaN);
	const shaleLine = new Array<number>(n).fill(Number.NaN);
	const transforms = new Array<VshGrTransform | null>(n).fill(null);
	if (n === 0) return { cleanLine, shaleLine, transforms };

	const mode = lp.vshGrBaselineMode ?? 'constant';
	const useTvd =
		lp.vshGrDepthBasis === 'tvd' &&
		Array.isArray(tvds) &&
		tvds.length === n &&
		tvds.some((v) => Number.isFinite(v));
	const coord = useTvd ? tvds! : depths;

	const topEp = gammaEndpoints(lp);
	const botEp = gammaBottomEndpoints(lp);

	if (mode === 'intervals' && Array.isArray(lp.vshGrIntervals) && lp.vshGrIntervals.length > 0) {
		const parsed = lp.vshGrIntervals
			.filter(
				(iv) =>
					Number.isFinite(iv.top_depth) &&
					Number.isFinite(iv.bottom_depth) &&
					Number.isFinite(iv.gr_clean_top) &&
					Number.isFinite(iv.gr_shale_top)
			)
			.map((iv) => {
				const swapped = iv.bottom_depth < iv.top_depth;
				const cTop = swapped ? (iv.gr_clean_bottom ?? iv.gr_clean_top) : iv.gr_clean_top;
				const cBot = swapped ? iv.gr_clean_top : (iv.gr_clean_bottom ?? iv.gr_clean_top);
				const sTop = swapped ? (iv.gr_shale_bottom ?? iv.gr_shale_top) : iv.gr_shale_top;
				const sBot = swapped ? iv.gr_shale_top : (iv.gr_shale_bottom ?? iv.gr_shale_top);
				return {
					top: Math.min(iv.top_depth, iv.bottom_depth),
					bot: Math.max(iv.top_depth, iv.bottom_depth),
					cTop,
					cBot,
					sTop,
					sBot,
					transform: iv.transform ?? null
				};
			})
			.sort((a, b) => a.top - b.top || a.bot - b.bot);

		if (parsed.length > 0) {
			for (let k = 0; k < parsed.length; k++) {
				const iv = parsed[k];
				const indices: number[] = [];
				for (let i = 0; i < n; i++) {
					const d = depths[i];
					if (!Number.isFinite(d)) continue;
					const inside = k < parsed.length - 1 ? d >= iv.top && d < iv.bot : d >= iv.top && d <= iv.bot;
					if (inside) indices.push(i);
				}
				if (indices.length === 0) continue;
				let z0 = iv.top;
				let z1 = iv.bot;
				if (useTvd) {
					z0 = Infinity;
					z1 = -Infinity;
					for (const i of indices) {
						const tv = tvds![i];
						if (Number.isFinite(tv)) {
							if (tv < z0) z0 = tv;
							if (tv > z1) z1 = tv;
						}
					}
					if (!Number.isFinite(z0) || !Number.isFinite(z1)) {
						z0 = iv.top;
						z1 = iv.bot;
					}
				}
				const span = z1 - z0;
				for (const i of indices) {
					const z = useTvd && Number.isFinite(tvds![i]) ? tvds![i] : depths[i];
					const frac = span > 1e-9 ? Math.max(0, Math.min(1, (z - z0) / span)) : 0;
					cleanLine[i] = iv.cTop + frac * (iv.cBot - iv.cTop);
					shaleLine[i] = iv.sTop + frac * (iv.sBot - iv.sTop);
					transforms[i] = iv.transform;
				}
			}

			const first = parsed[0];
			const last = parsed[parsed.length - 1];
			for (let i = 0; i < n; i++) {
				if (Number.isFinite(cleanLine[i]) || !Number.isFinite(depths[i])) continue;
				const d = depths[i];
				if (d < first.top) {
					cleanLine[i] = first.cTop;
					shaleLine[i] = first.sTop;
					transforms[i] = first.transform;
				} else if (d > last.bot) {
					cleanLine[i] = last.cBot;
					shaleLine[i] = last.sBot;
					transforms[i] = last.transform;
				} else {
					for (let k = 0; k < parsed.length - 1; k++) {
						const left = parsed[k];
						const right = parsed[k + 1];
						if (d >= left.bot && d <= right.top) {
							const span = right.top - left.bot;
							const frac = span > 1e-9 ? Math.max(0, Math.min(1, (d - left.bot) / span)) : 0;
							cleanLine[i] = left.cBot + frac * (right.cTop - left.cBot);
							shaleLine[i] = left.sBot + frac * (right.sTop - left.sBot);
							break;
						}
					}
				}
			}
			return { cleanLine, shaleLine, transforms };
		}
	}

	if (mode === 'top_bottom') {
		let zMin = Infinity;
		let zMax = -Infinity;
		for (let i = 0; i < n; i++) {
			const z = coord[i];
			if (Number.isFinite(z)) {
				if (z < zMin) zMin = z;
				if (z > zMax) zMax = z;
			}
		}
		const span = zMax - zMin;
		for (let i = 0; i < n; i++) {
			const z = coord[i];
			const frac = Number.isFinite(z) && span > 1e-9 ? Math.max(0, Math.min(1, (z - zMin) / span)) : 0;
			cleanLine[i] = topEp.clean + frac * (botEp.clean - topEp.clean);
			shaleLine[i] = topEp.shale + frac * (botEp.shale - topEp.shale);
		}
		return { cleanLine, shaleLine, transforms };
	}

	cleanLine.fill(topEp.clean);
	shaleLine.fill(topEp.shale);
	return { cleanLine, shaleLine, transforms };
}

export interface CalibrateGammaOptions {
	/** Full good-hole gamma distribution for physical span guardrails. */
	allGoodGamma?: number[];
	/** Allow negative clean/shale endpoints (e.g., SP logs in mV). Defaults to false (GR/CGR >= 0). */
	allowNegative?: boolean;
}

function sortedPercentile(sorted: number[], p: number): number {
	if (sorted.length === 0) return Number.NaN;
	const idx = (sorted.length - 1) * Math.max(0, Math.min(1, p));
	const lo = Math.floor(idx);
	const hi = Math.ceil(idx);
	return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/**
 * Calibrate clean and shale gamma endpoints against reference `VSH_DN` using
 * weighted Huber IRLS in unclamped inverse-transform space (`GR ≈ clean + span · f⁻¹(VSH_DN)`).
 *
 * Operating in unclamped inverse-transform space avoids the clamping-saturation degeneracy
 * where `GR_shale` collapses toward `GR_clean` on shale-only or bimodal (shale + sand) subsets.
 */
export function calibrateGamma(
	groups: { points: { GR: number; VSH_DN: number; RHOB?: number | null }[]; weight: number }[],
	current: { clean: number; shale: number },
	holdClean: boolean,
	transform: VshGrTransform = 'linear',
	rhoShale = 2.65,
	options: CalibrateGammaOptions = {}
): { clean: number; shale: number } {
	const allowNegative = options.allowNegative ?? false;
	const samples: { gr: number; x: number; baseW: number }[] = [];
	for (const group of groups) {
		if (!(group.weight > 0) || group.points.length === 0) continue;
		const valid: { gr: number; x: number }[] = [];
		for (const point of group.points) {
			if (!Number.isFinite(point.GR) || !Number.isFinite(point.VSH_DN)) continue;
			const x = inverseVshGrTransform(point.VSH_DN, transform, point.RHOB, rhoShale);
			if (!Number.isFinite(x)) continue;
			valid.push({ gr: point.GR, x });
		}
		if (valid.length === 0) continue;
		const w = group.weight / valid.length;
		for (const v of valid) {
			samples.push({ gr: v.gr, x: v.x, baseW: w });
		}
	}
	if (samples.length === 0) return { ...current };

	const refGammas = (
		options.allGoodGamma && options.allGoodGamma.length >= 2
			? options.allGoodGamma.filter(Number.isFinite)
			: samples.map((s) => s.gr)
	).sort((a, b) => a - b);
	const refSpan =
		refGammas.length >= 2
			? Math.max(0.1, sortedPercentile(refGammas, 0.95) - sortedPercentile(refGammas, 0.05))
			: 0.1;
	const minSpan = Math.max(0.1, refSpan * 0.15);

	// Check identifiability of two-parameter slope+intercept fit
	let totalBaseW = 0;
	let meanX0 = 0;
	for (const s of samples) {
		totalBaseW += s.baseW;
		meanX0 += s.baseW * s.x;
	}
	if (totalBaseW <= 0) return { ...current };
	meanX0 /= totalBaseW;

	let varX0 = 0;
	for (const s of samples) {
		varX0 += s.baseW * (s.x - meanX0) ** 2;
	}
	varX0 /= totalBaseW;

	let effectiveHoldClean = holdClean;
	if (!effectiveHoldClean && varX0 < 1e-4) {
		if (meanX0 >= 0.5) {
			effectiveHoldClean = true;
		} else {
			return { ...current };
		}
	}

	const heldClean = allowNegative ? current.clean : Math.max(0, current.clean);
	let clean = heldClean;
	let span = Math.max(minSpan, current.shale - heldClean);
	const huberWeights = new Array<number>(samples.length).fill(1);

	for (let iter = 0; iter < 6; iter++) {
		let sumW = 0;
		let sumWX = 0;
		let sumWG = 0;
		for (let i = 0; i < samples.length; i++) {
			const w = samples[i].baseW * huberWeights[i];
			sumW += w;
			sumWX += w * samples[i].x;
			sumWG += w * samples[i].gr;
		}
		if (sumW <= 0) break;

		if (effectiveHoldClean) {
			clean = heldClean;
			let num = 0;
			let den = 0;
			for (let i = 0; i < samples.length; i++) {
				const w = samples[i].baseW * huberWeights[i];
				num += w * samples[i].x * (samples[i].gr - clean);
				den += w * samples[i].x * samples[i].x;
			}
			if (den < 1e-9) return { ...current };
			span = Math.max(minSpan, num / den);
		} else {
			const meanX = sumWX / sumW;
			const meanG = sumWG / sumW;
			let cov = 0;
			let varX = 0;
			for (let i = 0; i < samples.length; i++) {
				const w = samples[i].baseW * huberWeights[i];
				const dx = samples[i].x - meanX;
				cov += w * dx * (samples[i].gr - meanG);
				varX += w * dx * dx;
			}
			if (varX < 1e-9) break;
			span = cov / varX;
			clean = meanG - span * meanX;
			if (!allowNegative && clean < 0) {
				clean = 0;
				let num = 0;
				let den = 0;
				for (let i = 0; i < samples.length; i++) {
					const w = samples[i].baseW * huberWeights[i];
					num += w * samples[i].x * samples[i].gr;
					den += w * samples[i].x * samples[i].x;
				}
				span = den > 1e-9 ? num / den : minSpan;
			}
			if (span < minSpan) {
				span = minSpan;
				clean = meanG - span * meanX;
				if (!allowNegative && clean < 0) clean = 0;
			}
		}

		// Update Huber IRLS weights using MAD scale of residuals
		const absRes = samples.map((s) => Math.abs(s.gr - (clean + span * s.x))).sort((a, b) => a - b);
		const mad = sortedPercentile(absRes, 0.5);
		const scale = Math.max(1e-3, 1.4826 * mad);
		const delta = 1.345 * scale;
		for (let i = 0; i < samples.length; i++) {
			const r = Math.abs(samples[i].gr - (clean + span * samples[i].x));
			huberWeights[i] = r <= delta ? 1 : delta / r;
		}
	}

	const finalClean = Number((allowNegative ? clean : Math.max(0, clean)).toFixed(1));
	const finalShale = Math.max(
		Number((finalClean + 0.1).toFixed(1)),
		Number((finalClean + span).toFixed(1))
	);
	return { clean: finalClean, shale: finalShale };
}

export function thomasStieberAvailable(lithologyModel: string, hasThomasStieber: boolean): boolean {
	return lithologyModel !== 'vsh_bulk' && lithologyModel !== 'carbonate' && hasThomasStieber;
}

export function carbonateParameters(lp: LithoEndpointParams) {
	return {
		carbonate_model: lp.carbonateModel,
		carbonate_type: lp.carbonateType,
		carbonate_method: lp.carbonateMethod,
		carbonate_vclay_source: lp.carbonateVclaySource,
		carbonate_linearize_pef: lp.carbonateLinearizePef,
		dry_calc_point: [lp.dryCalcNphi, lp.dryCalcRhob] as [number, number],
		dry_dolo_point: [lp.dryDoloNphi, lp.dryDoloRhob] as [number, number],
		pef_calc: lp.pefCalc,
		pef_dolo: lp.pefDolo,
		pef_clay: lp.pefClay,
		pef_fluid: lp.pefFluid,
		compute_vug_porosity: lp.computeVugPorosity,
		vug_poro_model: lp.vugPoroModel,
		vug_alpha: lp.vugAlpha,
		vug_p: lp.vugP
	};
}

export function gammaParameters(lp: LithoEndpointParams) {
	const isGr = lp.gammaSource === 'gr' || lp.gammaSource === 'min_gr_sp';
	return {
		gamma_source: lp.gammaSource,
		gamma_curve: lp.gammaCurve,
		thorium_curve: lp.thoriumCurve,
		potassium_curve: lp.potassiumCurve,
		gamma_clean: isGr ? lp.grClean : lp.gammaClean,
		gamma_shale: isGr ? lp.grClay : lp.gammaShale,
		gamma_clean_bottom: isGr ? lp.grCleanBottom : lp.gammaCleanBottom,
		gamma_shale_bottom: isGr ? lp.grClayBottom : lp.gammaShaleBottom,
		cgr_th_coefficient: lp.cgrThCoefficient,
		cgr_k_coefficient: lp.cgrKCoefficient,
		sp_curve: lp.spCurve || 'SP',
		sp_clean: lp.spClean,
		sp_shale: lp.spShale,
		sp_detrend: lp.spDetrend,
		sp_polarity: lp.spPolarity,
		vsh_gr_transform: lp.vshGrTransform ?? 'linear',
		vsh_gr_baseline_mode: lp.vshGrBaselineMode ?? 'constant',
		gr_clean_bottom: lp.grCleanBottom,
		gr_shale_bottom: lp.grClayBottom,
		vsh_gr_intervals: (lp.vshGrIntervals ?? []).map((iv: VshBaselineInterval) => ({
			top_depth: iv.top_depth,
			bottom_depth: iv.bottom_depth,
			gr_clean_top: iv.gr_clean_top,
			gr_clean_bottom: iv.gr_clean_bottom,
			gr_shale_top: iv.gr_shale_top,
			gr_shale_bottom: iv.gr_shale_bottom,
			zone: iv.zone ?? null,
			transform: iv.transform ?? null
		})),
		vsh_gr_depth_basis: lp.vshGrDepthBasis ?? 'md',
		vsh_gr_composite_mode: lp.vshGrCompositeMode ?? 'none',
		vsh_gr_rho_shale: lp.vshGrRhoShale ?? 2.65
	};
}

/**
 * Build the continuous apparent fluid density (RHO_FL) engine payload.
 * Returns `undefined` for the legacy static mode so the backend keeps using
 * the scalar `fluid_point` density.
 */
export function fluidDensityParameters(
	lp: LithoEndpointParams,
	sat?: Partial<SaturationModelParams>
) {
	if (lp.fluidDensityMode === 'static') return undefined;
	const isObm = lp.fluidDensityMudType !== 'WBM';
	const usePickettRw =
		sat?.rwMode === 'pickett' && typeof sat.rwPickett === 'number' && sat.rwPickett > 0;
	const useShalyRsh =
		sat &&
		sat.method !== 'archie' &&
		typeof sat.rsh === 'number' &&
		Number.isFinite(sat.rsh) &&
		sat.rsh > 0;
	return {
		mode: lp.fluidDensityMode,
		use_hole_sections: lp.fluidDensityUseHoleSections ?? true,
		static_rho_fl: lp.fluidRhob,
		mud_type: lp.fluidDensityMudType,
		mud_salinity_ppm: isObm ? null : lp.fluidDensitySalinityPpm,
		rmf_surface: isObm ? null : lp.fluidDensityRmf > 0 ? lp.fluidDensityRmf : null,
		rmf_meas_temp_c: lp.fluidDensityRmfTempC,
		filtrate_primary: isObm ? null : (lp.fluidDensityFiltratePrimary ?? 'rmf'),
		obm_filtrate_density: lp.fluidDensityObmBase,
		rxo_curve: lp.fluidDensityRxoCurve ? lp.fluidDensityRxoCurve : null,
		rt_curve: lp.fluidDensityRtCurve || 'RT',
		flush_exponent: lp.fluidDensityFlushExponent,
		a: typeof sat?.a === 'number' && sat.a > 0 ? sat.a : 1.0,
		m: typeof sat?.m === 'number' && sat.m > 0 ? sat.m : 2.0,
		n: typeof sat?.n === 'number' && sat.n > 0 ? sat.n : 2.0,
		rw: usePickettRw ? sat!.rwPickett : null,
		rsh: useShalyRsh ? sat!.rsh : null,
		water_salinity_ppm:
			typeof sat?.waterSalinity === 'number' && Number.isFinite(sat.waterSalinity)
				? sat.waterSalinity
				: lp.fluidSalinityPpm,
		oil_api: lp.fluidOilApi,
		gas_gravity: lp.fluidGasGravity,
		gor_scf_stb: Number(gorMetricToScfStb(lp.fluidGor).toFixed(2)),
		default_shr_gas: lp.fluidDensityShrGas,
		default_shr_oil: lp.fluidDensityShrOil,
		temp_grad: lp.fluidTempGrad,
		surf_temp: lp.fluidSurfTemp,
		pres_grad: lp.fluidPresGrad,
		surf_pres: lp.fluidSurfPres
	};
}

/**
 * Synchronizes well header mud properties to the active lithology fluid density parameters.
 */
export function syncHeaderToLithoParams(hdr: Record<string, any>, lp: LithoEndpointParams): void {
	if (!hdr || typeof hdr !== 'object') return;
	// Mud Type
	if (hdr.mud_type === 'OBM' || hdr.mud_type === 'SBM') {
		lp.fluidDensityMudType = 'OBM';
	} else if (hdr.mud_type === 'WBM') {
		lp.fluidDensityMudType = 'WBM';
	}

	// Mud Filtrate Salinity
	if (
		typeof hdr.mud_filtrate_salinity === 'number' &&
		Number.isFinite(hdr.mud_filtrate_salinity) &&
		hdr.mud_filtrate_salinity >= 0
	) {
		lp.fluidDensitySalinityPpm = hdr.mud_filtrate_salinity;
	} else if (typeof hdr.rmf === 'number' && Number.isFinite(hdr.rmf) && hdr.rmf > 0) {
		const derived = salinityFromRmf(hdr.rmf, hdr.rmf_temp ?? hdr.surface_temp ?? 20);
		if (derived != null) {
			lp.fluidDensitySalinityPpm = derived;
		}
	}

	// Rmf & Temp
	if (typeof hdr.rmf === 'number' && Number.isFinite(hdr.rmf) && hdr.rmf > 0) {
		lp.fluidDensityRmf = hdr.rmf;
	}
	const rmfTemp = hdr.rmf_temp ?? hdr.surface_temp;
	if (typeof rmfTemp === 'number' && Number.isFinite(rmfTemp) && rmfTemp > 0) {
		lp.fluidDensityRmfTempC = rmfTemp;
	}

	// OBM Base Oil Density
	const obmDensity = hdr.obm_base_density ?? hdr.mud_filtrate_density;
	if (typeof obmDensity === 'number' && Number.isFinite(obmDensity) && obmDensity > 0) {
		lp.fluidDensityObmBase = obmDensity;
	}
}

