import type { SaturationModelParams } from '$lib/state/workbench.svelte';
import type { DepthUnit } from '$lib/utils/depthUnits';
import {
	estimateTempAndRw,
	resolveFluidSystemWaterAtDepth,
	type FluidSystemRwInput,
	type TopPressureSystemInput
} from './saturation.ts';
import { classifySampleFlag, type ResolvedSampleFlags } from './crossplotFlags.ts';

export interface WaterLegFlaggedPoints {
	xs: number[];
	ys: number[];
	vshs: number[];
	depths: number[];
	customIdx: number[];
}

export interface WaterLegCalibrationResult {
	xs: number[]; // porosity points (unflagged, used for fit)
	ys: number[]; // inverted m points (unflagged, used for fit)
	vshs: number[];
	depths: number[];
	customIdx: number[];
	coal: WaterLegFlaggedPoints;
	badhole: WaterLegFlaggedPoints;
	meanM: number;
	medianM: number;
	slope: number;
	intercept: number;
	r2: number;
	validCount: number;
}

/**
 * Robustly normalizes depth bounds to meters matching well curve array.
 */
export function resolveDepthToMeters(
	val: number | null | undefined,
	unit: DepthUnit,
	deptAll: number[]
): number | null {
	if (val === null || val === undefined || !Number.isFinite(val)) return null;
	if (deptAll.length === 0) return val;

	const firstD = deptAll[0];
	const lastD = deptAll[deptAll.length - 1];
	const dMin = Math.min(firstD, lastD);
	const dMax = Math.max(firstD, lastD);

	// If deptAll itself is in feet (> 5000 ft)
	const isCurveInFeet = dMin > 5000;
	if (isCurveInFeet) {
		if (unit === 'm' && val < dMin * 0.6) {
			return val / 0.3048;
		}
		return val;
	}

	// Typical: deptAll is in meters (~1000 - 5000 m).
	// If val is entered in feet (e.g. 12558 ft while dMax is ~4000 m), convert to meters.
	if (val > dMax * 1.5) {
		return val * 0.3048;
	}
	if (unit === 'ft') {
		return val * 0.3048;
	}
	return val;
}

export interface FluidWaterLegContext {
	tops?: readonly TopPressureSystemInput[];
	fluidSystems?: readonly FluidSystemRwInput[];
	useFluidSystems?: boolean;
	fluidFallbackMode?: 'default' | 'nearest_salinity';
	tempCurve?: readonly number[];
}

/**
 * Computes formation water resistivity Rw at depth from geothermal gradient & salinity
 * (respecting Project Fluid Systems when provided), or returns pickett line override.
 */
export function getRwAtDepth(
	depthM: number,
	sp: SaturationModelParams,
	fluidContext?: FluidWaterLegContext,
	sampleIdx?: number
): number {
	if (sp.rwMode === 'pickett' && Number.isFinite(sp.rwPickett) && sp.rwPickett > 0) {
		return sp.rwPickett;
	}
	const overrideTempC =
		sampleIdx != null &&
		fluidContext?.tempCurve &&
		Number.isFinite(fluidContext.tempCurve[sampleIdx])
			? fluidContext.tempCurve[sampleIdx]
			: null;
	if (fluidContext && (fluidContext.useFluidSystems ?? sp.useFluidSystems ?? true)) {
		const water = resolveFluidSystemWaterAtDepth(
			depthM,
			fluidContext.tops ?? [],
			fluidContext.fluidSystems ?? [],
			sp.waterSalinity,
			true,
			fluidContext.fluidFallbackMode ?? sp.fluidFallbackMode ?? 'default'
		);
		return estimateTempAndRw(depthM, sp, {
			overrideTempC,
			overrideSalinityPpm: water.salinityPpm,
			overrideRwRef: water.rwRef,
			overrideRwRefTempC: water.rwRefTempC
		}).rw;
	}
	return estimateTempAndRw(depthM, sp, { overrideTempC }).rw;
}

export interface DualWaterCalibrationCurves {
	phie?: number[];
	phitSh?: number[];
	swb?: number[];
	rwb?: number[];
}

/**
 * Reactively inverts cementation factor m (or m0 for Dual Water) in the 100% water-bearing leg
 * and fits a linear trend m = slope * phi + intercept.
 */
export function calculateWaterLegCalibration(
	deptAll: number[],
	phitRaw: number[],
	rtRaw: number[],
	vshRaw: number[],
	rwCurve: number[],
	indices: number[],
	depthUnit: DepthUnit,
	sp: SaturationModelParams,
	resolveZoneAtDepth?: (d: number) => string,
	flags?: ResolvedSampleFlags,
	dualWaterCurves?: DualWaterCalibrationCurves,
	fluidContext?: FluidWaterLegContext
): WaterLegCalibrationResult {
	const emptyFlagged = (): WaterLegFlaggedPoints => ({
		xs: [],
		ys: [],
		vshs: [],
		depths: [],
		customIdx: []
	});
	const emptyResult: WaterLegCalibrationResult = {
		xs: [],
		ys: [],
		vshs: [],
		depths: [],
		customIdx: [],
		coal: emptyFlagged(),
		badhole: emptyFlagged(),
		meanM: 2.0,
		medianM: 2.0,
		slope: 0,
		intercept: 2.0,
		r2: 0,
		validCount: 0
	};

	if (deptAll.length === 0 || phitRaw.length === 0 || rtRaw.length === 0) {
		return emptyResult;
	}

	const poolIndices = indices && indices.length > 0 ? indices : deptAll.map((_, i) => i);
	const waterLegIndices: number[] = [];

	let topM: number | null = null;
	let botM: number | null = null;
	if (sp.waterLegIntervalMode === 'depth') {
		const rawTop = resolveDepthToMeters(sp.waterLegTopDepth, depthUnit, deptAll);
		const rawBot = resolveDepthToMeters(sp.waterLegBottomDepth, depthUnit, deptAll);
		if (rawTop !== null && rawBot !== null) {
			topM = Math.min(rawTop, rawBot);
			botM = Math.max(rawTop, rawBot);
		} else if (rawTop !== null) {
			topM = rawTop;
		} else if (rawBot !== null) {
			botM = rawBot;
		}
	}

	for (const idx of poolIndices) {
		const d = deptAll[idx];
		if (!Number.isFinite(d)) continue;

		if (sp.waterLegIntervalMode === 'zone' && sp.waterLegSelectedZone && resolveZoneAtDepth) {
			const z = resolveZoneAtDepth(d);
			if (z !== sp.waterLegSelectedZone) continue;
		} else if (sp.waterLegIntervalMode === 'depth') {
			if (topM !== null && d < topM) continue;
			if (botM !== null && d > botM) continue;
		} else if (Number.isFinite(sp.fwl) && sp.fwl > 0) {
			if (d < sp.fwl) continue;
		}
		waterLegIndices.push(idx);
	}

	const xs: number[] = [];
	const ys: number[] = [];
	const vshs: number[] = [];
	const depths: number[] = [];
	const customIdx: number[] = [];
	const coal = emptyFlagged();
	const badhole = emptyFlagged();

	const aFactor = Number.isFinite(sp.a) && sp.a > 0 ? sp.a : 1.0;
	const rsh = Math.max(1e-3, sp.rsh || 2.0);
	const vshCleanCutoff = sp.waterLegVshCutoff ?? 0.3;

	for (const idx of waterLegIndices) {
		const d = deptAll[idx];
		const phi = phitRaw[idx];
		const rt = rtRaw[idx];
		const vsh = Number.isFinite(vshRaw[idx]) ? Math.max(0, Math.min(1, vshRaw[idx])) : 0;

		// Porosity window matches quick_pp.saturation.calibrate_water_leg_m (min_phit=0.03, max_phit=0.45)
		if (!Number.isFinite(phi) || phi < 0.03 || phi > 0.45) continue;
		if (!Number.isFinite(rt) || rt <= 0) continue;

		const rw =
			Number.isFinite(rwCurve[idx]) && rwCurve[idx] > 0
				? rwCurve[idx]
				: getRwAtDepth(d, sp, fluidContext, idx);
		if (!Number.isFinite(rw) || rw <= 0) continue;

		let mVal: number | null = null;
		if (sp.waterLegMethod === 'indonesian') {
			const shTerm = Math.pow(vsh, 1 - 0.5 * vsh) / Math.sqrt(rsh);
			const diff = 1.0 / Math.sqrt(rt) - shTerm;
			if (diff > 0) {
				mVal = (2.0 / Math.log(phi)) * Math.log(Math.sqrt(aFactor * rw) * diff);
			}
		} else if (sp.waterLegMethod === 'dual_water') {
			// Dual Water intrinsic m0 inversion at Swt = 1:
			// 1 / Rt = (phi^m0 / a) * [(1 - Swb)/Rw + Swb/Rwb]
			const swbMode = sp.swbMode ?? 'phie_phit';
			const rwbMode = sp.rwbMode ?? 'shale';
			let swbVal: number | null = null;
			const savedSwb = dualWaterCurves?.swb?.[idx];
			if (swbMode === 'constant') {
				swbVal = Math.max(0, Math.min(1, sp.swb ?? 0.2));
			} else if (Number.isFinite(savedSwb)) {
				swbVal = Math.max(0, Math.min(1, savedSwb!));
			} else if (swbMode === 'vsh_phish') {
				const phish = dualWaterCurves?.phitSh?.[idx];
				const psh = Number.isFinite(phish) && phish! > 0 ? phish! : 0.15;
				swbVal = Math.max(0, Math.min(1, (vsh * psh) / phi));
			} else {
				const pe = dualWaterCurves?.phie?.[idx];
				if (Number.isFinite(pe) && pe! >= 0) {
					swbVal = Math.max(0, Math.min(1, 1 - pe! / phi));
				} else {
					const phish = dualWaterCurves?.phitSh?.[idx];
					const psh = Number.isFinite(phish) && phish! > 0 ? phish! : 0.15;
					swbVal = Math.max(0, Math.min(1, (vsh * psh) / phi));
				}
			}

			let rwbVal: number;
			const savedRwb = dualWaterCurves?.rwb?.[idx];
			if (rwbMode === 'constant') {
				rwbVal = Math.max(1e-4, sp.rwb ?? 0.1);
			} else if (Number.isFinite(savedRwb) && savedRwb! > 0) {
				rwbVal = savedRwb!;
			} else if (rwbMode === 'clavier_temp') {
				const { tempC } = estimateTempAndRw(d, sp);
				rwbVal = Math.max(1e-4, (0.146 * (25.0 + 21.5)) / (tempC + 21.5));
			} else {
				const phish = dualWaterCurves?.phitSh?.[idx];
				const psh = Number.isFinite(phish) && phish! > 1e-3 ? phish! : 0.15;
				const mRef = Number.isFinite(sp.m) && sp.m > 0.1 ? sp.m : 2.0;
				rwbVal = Math.max(1e-4, (Math.pow(psh, mRef) * rsh) / aFactor);
			}

			if (swbVal !== null && Number.isFinite(rwbVal) && rwbVal > 0) {
				const cwEff = (1 - swbVal) / rw + swbVal / rwbVal;
				if (cwEff > 0) {
					mVal = Math.log(aFactor / (rt * cwEff)) / Math.log(phi);
				}
			}
		} else {
			// Archie clean water sand
			if (vsh <= vshCleanCutoff) {
				mVal = Math.log((aFactor * rw) / rt) / Math.log(phi);
			}
		}

		if (mVal !== null && Number.isFinite(mVal) && mVal >= 1.0 && mVal <= 3.5) {
			const flag = flags ? classifySampleFlag(flags, idx) : 'normal';
			if (flag === 'coal') {
				coal.xs.push(phi);
				coal.ys.push(mVal);
				coal.vshs.push(vsh);
				coal.depths.push(d);
				coal.customIdx.push(idx);
			} else if (flag === 'badhole') {
				badhole.xs.push(phi);
				badhole.ys.push(mVal);
				badhole.vshs.push(vsh);
				badhole.depths.push(d);
				badhole.customIdx.push(idx);
			} else {
				xs.push(phi);
				ys.push(mVal);
				vshs.push(vsh);
				depths.push(d);
				customIdx.push(idx);
			}
		}
	}

	if (xs.length === 0) {
		return {
			...emptyResult,
			coal,
			badhole
		};
	}

	// Fewer than 3 valid points: return the same defaults as the Python reference
	// (m=2, slope=0), but keep the points so the crossplot can still draw them.
	if (xs.length < 3) {
		return {
			...emptyResult,
			xs,
			ys,
			vshs,
			depths,
			customIdx,
			coal,
			badhole,
			validCount: xs.length
		};
	}

	let meanM = xs.reduce((acc, _, i) => acc + ys[i], 0) / xs.length;
	const sortedYs = [...ys].sort((a, b) => a - b);
	const mid = sortedYs.length >> 1;
	// Average the two middle values for even counts (numpy.median behaviour)
	let medianM =
		sortedYs.length % 2 === 0 ? (sortedYs[mid - 1] + sortedYs[mid]) / 2 : sortedYs[mid];
	let slope = 0;
	let intercept = meanM;
	let r2 = 0;

	if (xs.length >= 3) {
		const nPts = xs.length;
		const xMean = xs.reduce((a, b) => a + b, 0) / nPts;
		const yMean = meanM;
		let num = 0;
		let den = 0;
		for (let i = 0; i < nPts; i++) {
			num += (xs[i] - xMean) * (ys[i] - yMean);
			den += (xs[i] - xMean) ** 2;
		}
		if (den > 1e-9) {
			slope = num / den;
			intercept = yMean - slope * xMean;
			let ssRes = 0;
			let ssTot = 0;
			for (let i = 0; i < nPts; i++) {
				const fit = slope * xs[i] + intercept;
				ssRes += (ys[i] - fit) ** 2;
				ssTot += (ys[i] - yMean) ** 2;
			}
			r2 = ssTot > 0 ? Math.max(0, 1 - ssRes / ssTot) : 0;
		}
	}

	return {
		xs,
		ys,
		vshs,
		depths,
		customIdx,
		coal,
		badhole,
		meanM: Number(meanM.toFixed(3)),
		medianM: Number(medianM.toFixed(3)),
		slope: Number(slope.toFixed(3)),
		intercept: Number(intercept.toFixed(3)),
		r2: Number(r2.toFixed(3)),
		validCount: xs.length
	};
}
