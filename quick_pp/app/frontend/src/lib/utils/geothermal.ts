/**
 * Unified Geothermal Model shared across Temperature/Pressure QC plots,
 * environmental corrections, and Rw/Sw saturation workflows.
 *
 * Anchored strictly to `quick_pp/constants.py`:
 *   - DEFAULT_SURFACE_TEMP_C = 25.0 degC (= 77.0 degF)
 *   - DEFAULT_SEABED_TEMP_C = 4.0 degC
 *   - DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM = 30.0 degC/km (= 1.64592 degF/100ft)
 */

import { toFiniteOrNull } from './numericGuards.ts';

export const M_PER_FT = 0.3048;
export const FT_PER_M = 1.0 / M_PER_FT;

export const DEFAULT_SURFACE_TEMP_C = 25.0;
export const DEFAULT_SEABED_TEMP_C = 4.0;
export const DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM = 30.0;

/** Exact Fahrenheit equivalents derived strictly from the canonical SI constants. */
export const DEFAULT_SURFACE_TEMP_F = (DEFAULT_SURFACE_TEMP_C * 9.0) / 5.0 + 32.0; // 77.0
export const DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT =
	DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM * (9.0 / 5.0) * ((100.0 * M_PER_FT) / 1000.0); // 1.64592

export const TEMP_CLAMP_MIN_C = 5.0;
export const TEMP_CLAMP_MAX_C = 250.0;

export function fToC(tempF: number): number {
	return ((tempF - 32.0) * 5.0) / 9.0;
}

export function cToF(tempC: number): number {
	return (tempC * 9.0) / 5.0 + 32.0;
}

export function gradFPer100FtToCPerKm(gradFPer100Ft: number): number {
	return gradFPer100Ft * (5.0 / 9.0) * (1000.0 / (100.0 * M_PER_FT));
}

export function gradCPerKmToFPer100Ft(gradCPerKm: number): number {
	return gradCPerKm * (9.0 / 5.0) * ((100.0 * M_PER_FT) / 1000.0);
}

export interface GeothermalModelInput {
	/** Surface temperature in degC (canonical SI override, highest priority). */
	surfaceTempC?: number | null;
	/** Surface temperature in degF (legacy/environmental input, converted to degC). */
	surfaceTempF?: number | null;
	/** Seabed temperature in degC (used for offshore wells). */
	seabedTempC?: number | null;
	/** Geothermal gradient in degC/km (canonical SI override, highest priority). */
	gradientCPerKm?: number | null;
	/** Geothermal gradient in degF/100ft (legacy/environmental input, converted to degC/km). */
	gradientFPer100Ft?: number | null;
	/** Whether the well is offshore. */
	offshore?: boolean;
	/** Water depth in meters (MSL to seabed). */
	waterDepthM?: number | null;
	/** Rig/KB air gap in meters (KB to MSL). */
	kbElevationM?: number | null;
}

export interface ResolvedGeothermalModel {
	offshore: boolean;
	waterDepthM: number;
	seabedTvdM: number;
	seabedTvdssM: number;
	surfaceTempC: number;
	seabedTempC: number;
	topTempC: number;
	gradientCPerKm: number;
	gradientFPer100Ft: number;
	tempCAtTvdM: (tvdM: number) => number;
}

/**
 * Resolve a single canonical geothermal profile from SI or imperial inputs,
 * falling back strictly to `quick_pp/constants.py` defaults.
 */
export function resolveGeothermalModel(input: GeothermalModelInput = {}): ResolvedGeothermalModel {
	const wdRaw = toFiniteOrNull(input.waterDepthM);
	const kbRaw = toFiniteOrNull(input.kbElevationM);
	const waterDepthM = input.offshore && wdRaw !== null && wdRaw > 0 ? wdRaw : 0;
	const offshore = Boolean(input.offshore && waterDepthM > 0);
	const kbM = kbRaw !== null && kbRaw > 0 ? kbRaw : 0;

	const seabedTvdM = offshore ? waterDepthM + kbM : 0;
	const seabedTvdssM = offshore ? waterDepthM : 0;

	const surfCIn = toFiniteOrNull(input.surfaceTempC);
	const surfFIn = toFiniteOrNull(input.surfaceTempF);
	const surfaceTempC =
		surfCIn !== null
			? surfCIn
			: surfFIn !== null
				? fToC(surfFIn)
				: DEFAULT_SURFACE_TEMP_C;

	const seabedIn = toFiniteOrNull(input.seabedTempC);
	const seabedTempC = seabedIn !== null ? seabedIn : DEFAULT_SEABED_TEMP_C;
	const topTempC = offshore ? seabedTempC : surfaceTempC;

	const gradCIn = toFiniteOrNull(input.gradientCPerKm);
	const gradFIn = toFiniteOrNull(input.gradientFPer100Ft);
	const gradientCPerKm =
		gradCIn !== null
			? gradCIn
			: gradFIn !== null
				? gradFPer100FtToCPerKm(gradFIn)
				: DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM;
	const gradientFPer100Ft = gradCPerKmToFPer100Ft(gradientCPerKm);

	const tempCAtTvdM = (tvdM: number): number => {
		if (!Number.isFinite(tvdM)) return Number.NaN;
		return topTempC + (gradientCPerKm * Math.max(0, tvdM - seabedTvdM)) / 1000.0;
	};

	return {
		offshore,
		waterDepthM,
		seabedTvdM,
		seabedTvdssM,
		surfaceTempC,
		seabedTempC,
		topTempC,
		gradientCPerKm,
		gradientFPer100Ft,
		tempCAtTvdM
	};
}

/**
 * Evaluate linear formation temperature (degC) matching `quick_pp.saturation.formation_temperature_c`.
 */
export function formationTemperatureC(
	tvdM: number,
	surfaceTemp: number = DEFAULT_SURFACE_TEMP_C,
	gradient: number = DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM,
	measSystem: 'metric' | 'imperial' = 'metric'
): number {
	if (!Number.isFinite(tvdM)) return Number.NaN;
	const surf = Number.isFinite(surfaceTemp) ? surfaceTemp : DEFAULT_SURFACE_TEMP_C;
	const grad = Number.isFinite(gradient) ? gradient : DEFAULT_GEOTHERMAL_GRADIENT_C_PER_KM;
	let tempC: number;
	if (measSystem === 'imperial') {
		const tempF = surf + grad * ((tvdM * FT_PER_M) / 1000.0);
		tempC = fToC(tempF);
	} else {
		tempC = surf + grad * (tvdM / 1000.0);
	}
	return Math.max(TEMP_CLAMP_MIN_C, Math.min(TEMP_CLAMP_MAX_C, tempC));
}
