import type { LithoEndpointParams, SaturationModelParams } from '../state/workbench.svelte';
import { gorMetricToScfStb, salinityFromRmf } from './fluidUnits.ts';

type GammaParams = Pick<LithoEndpointParams,
	'model' | 'gammaSource' | 'gammaCurve' | 'thoriumCurve' | 'potassiumCurve' |
	'cgrThCoefficient' | 'cgrKCoefficient' | 'grClean' | 'grClay' |
	'gammaClean' | 'gammaShale' | 'gammaEndpoints' |
	'spCurve' | 'spClean' | 'spShale' | 'spDetrend' | 'spPolarity'>;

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

export function calibrateGamma(
	groups: { points: { GR: number; VSH_DN: number }[]; weight: number }[],
	current: { clean: number; shale: number },
	holdClean: boolean
): { clean: number; shale: number } {
	const points = groups.flatMap((group) => group.points);
	const minGamma = points.reduce((min, point) => Math.min(min, point.GR), Infinity);
	const maxGamma = points.reduce((max, point) => Math.max(max, point.GR), 0);
	const minSpan = Math.max(0.1, (maxGamma - minGamma) * 0.01);
	const maxClean = Math.max(maxGamma, 0.1);
	const maxShale = Math.max(maxGamma * 1.5 + 1, current.clean + minSpan * 2);
	const score = (clean: number, shale: number) => {
		if (shale - clean < minSpan) return Infinity;
		return groups.reduce((sum, group) => {
			const mse = group.points.reduce((acc, point) => {
				const vsh = Math.max(0, Math.min(1, (point.GR - clean) / (shale - clean)));
				return acc + (vsh - point.VSH_DN) ** 2;
			}, 0) / group.points.length;
			return sum + group.weight * mse;
		}, 0);
	};
	let best = { ...current };
	let bestScore = score(best.clean, best.shale);
	const cleanStep = maxClean / 40;
	const shaleStep = maxShale / 80;
	for (let i = 0; i <= (holdClean ? 0 : 40); i++) {
		const clean = holdClean ? current.clean : i * cleanStep;
		for (let j = 1; j <= 80; j++) {
			const shale = j * shaleStep;
			const mse = score(clean, shale);
			if (mse < bestScore) {
				best = { clean, shale };
				bestScore = mse;
			}
		}
	}
	for (let level = 1; level <= 3; level++) {
		const centre = { ...best };
		const cStep = cleanStep / 4 ** level;
		const sStep = shaleStep / 4 ** level;
		for (let i = holdClean ? 0 : -4; i <= (holdClean ? 0 : 4); i++) {
			for (let j = -4; j <= 4; j++) {
				const clean = Math.max(0, centre.clean + i * cStep);
				const shale = centre.shale + j * sStep;
				const mse = score(clean, shale);
				if (mse < bestScore) {
					best = { clean, shale };
					bestScore = mse;
				}
			}
		}
	}
	const clean = Number(best.clean.toFixed(1));
	return { clean, shale: Math.max(Number((clean + 0.1).toFixed(1)), Number(best.shale.toFixed(1))) };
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
	return {
		gamma_source: lp.gammaSource,
		gamma_curve: lp.gammaCurve,
		thorium_curve: lp.thoriumCurve,
		potassium_curve: lp.potassiumCurve,
		gamma_clean: lp.gammaSource === 'gr' || lp.gammaSource === 'min_gr_sp' ? lp.grClean : lp.gammaClean,
		gamma_shale: lp.gammaSource === 'gr' || lp.gammaSource === 'min_gr_sp' ? lp.grClay : lp.gammaShale,
		cgr_th_coefficient: lp.cgrThCoefficient,
		cgr_k_coefficient: lp.cgrKCoefficient,
		sp_curve: lp.spCurve || 'SP',
		sp_clean: lp.spClean,
		sp_shale: lp.spShale,
		sp_detrend: lp.spDetrend,
		sp_polarity: lp.spPolarity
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

