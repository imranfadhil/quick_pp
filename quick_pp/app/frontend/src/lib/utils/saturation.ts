import {
	classifySampleFlag,
	type ResolvedSampleFlags
} from './crossplotFlags.ts';

export interface BqvCrossplotPoint {
	index: number;
	x: number;
	y: number;
	depth: number;
}

export interface BqvCrossplotFit {
	points: BqvCrossplotPoint[];
	slope: number | null;
	intercept: number | null;
	r2: number | null;
}

export interface BqvRwSettings {
	rwMode: 'salinity_temp' | 'pickett';
	rwPickett: number;
	measSystem: 'metric' | 'imperial';
	surfaceTemp: number;
	tempGradient: number;
	waterSalinity: number;
}

export type BqvIntervalMode = 'selection' | 'zone' | 'depth';

export interface BqvIntervalResolution {
	indices: number[];
	source: 'pinned' | 'brush' | 'zone' | 'depth' | 'all';
	label: string;
}

export interface BqvCalibrationIntervalOptions {
	mode: BqvIntervalMode;
	brushedIndices: ReadonlySet<number>;
	pinnedIndices?: readonly number[] | null;
	selectedZone?: string | null;
	topDepthM?: number | null;
	bottomDepthM?: number | null;
	depths: readonly number[];
	resolveZoneAtDepth?: (depth: number) => string;
}

export function getBqvFitIndices(
	visibleIndices: number[],
	brushedIndices: ReadonlySet<number>
): number[] {
	return brushedIndices.size > 0
		? visibleIndices.filter((index) => brushedIndices.has(index))
		: visibleIndices;
}

export function resolveBqvCalibrationIndices(
	visibleIndices: number[],
	options: BqvCalibrationIntervalOptions
): BqvIntervalResolution {
	const {
		mode,
		brushedIndices,
		pinnedIndices,
		selectedZone,
		topDepthM,
		bottomDepthM,
		depths,
		resolveZoneAtDepth
	} = options;

	if (mode === 'zone') {
		if (selectedZone && resolveZoneAtDepth) {
			const indices = visibleIndices.filter((idx) => {
				const d = depths[idx];
				return Number.isFinite(d) && resolveZoneAtDepth(d) === selectedZone;
			});
			return {
				indices,
				source: 'zone',
				label: `Zone: ${selectedZone}`
			};
		}
		return {
			indices: visibleIndices,
			source: 'all',
			label: 'All visible samples'
		};
	}

	if (mode === 'depth') {
		const hasTop = topDepthM !== null && topDepthM !== undefined && Number.isFinite(topDepthM);
		const hasBot =
			bottomDepthM !== null && bottomDepthM !== undefined && Number.isFinite(bottomDepthM);
		if (hasTop || hasBot) {
			const minD = hasTop && hasBot ? Math.min(topDepthM!, bottomDepthM!) : hasTop ? topDepthM! : null;
			const maxD = hasTop && hasBot ? Math.max(topDepthM!, bottomDepthM!) : hasBot ? bottomDepthM! : null;
			const indices = visibleIndices.filter((idx) => {
				const d = depths[idx];
				if (!Number.isFinite(d)) return false;
				if (minD !== null && d < minD) return false;
				if (maxD !== null && d > maxD) return false;
				return true;
			});
			return {
				indices,
				source: 'depth',
				label: 'Depth interval'
			};
		}
		return {
			indices: visibleIndices,
			source: 'all',
			label: 'All visible samples'
		};
	}

	// Default: 'selection' mode
	// Live brush previews immediately; otherwise a pinned selection stays locked even after clearing the brush.
	if (brushedIndices.size > 0) {
		return {
			indices: visibleIndices.filter((idx) => brushedIndices.has(idx)),
			source: 'brush',
			label: 'Live selection'
		};
	}

	if (pinnedIndices && pinnedIndices.length > 0) {
		const pinnedSet = new Set(pinnedIndices);
		return {
			indices: visibleIndices.filter((idx) => pinnedSet.has(idx)),
			source: 'pinned',
			label: 'Pinned selection'
		};
	}

	return {
		indices: visibleIndices,
		source: 'all',
		label: 'All visible samples'
	};
}

export function fillMissingCurve(primary: number[] | undefined, fallback: number[]): number[] {
	if (!primary) return fallback;
	return fallback.map((value, index) =>
		Number.isFinite(primary[index]) ? primary[index] : value
	);
}

/**
 * Schlumberger Chart Gen-9 / Bateman & Konen (1977) + Arps temperature shift.
 * Mirrors quick_pp.saturation.estimate_rw_temperature_salinity.
 */
export function rwFromSalinityGen9(tempC: number, salinityPpm: number): number {
	const sal = Math.max(100, Number.isFinite(salinityPpm) ? salinityPpm : 35000);
	const tempF = Math.max(((Number.isFinite(tempC) ? tempC : 25) * 9) / 5 + 32, 40);
	const rw75 = 0.0123 + 3647.5 / Math.pow(sal, 0.955);
	return (rw75 * (75 + 6.77)) / (tempF + 6.77);
}

/**
 * Physical lower bound on aqueous NaCl brine resistivity at halite saturation (265,000 ppm) [ohm.m].
 * Mirrors quick_pp.saturation.halite_saturated_rw.
 */
export function haliteSaturatedRw(tempC: number): number {
	return rwFromSalinityGen9(tempC, 265000);
}

/**
 * Derive Waxman-Smits Qv [meq/cm3] from Dual-Water Swb (Clavier et al., 1984): Qv = Swb / (alpha * vQ_H).
 * Mirrors quick_pp.saturation.estimate_qv_from_swb.
 */
export function estimateQvFromSwb(
	swb: number,
	salinityPpm?: number | null,
	vqRef = 0.3
): number {
	if (!Number.isFinite(swb)) return Number.NaN;
	const vqH = Math.max(0.05, Number.isFinite(vqRef) ? vqRef : 0.3);
	let alpha = 1.0;
	if (salinityPpm != null && Number.isFinite(salinityPpm) && salinityPpm > 0) {
		const nw = salinityPpm / 58443;
		alpha = Math.max(1.0, Math.min(2.5, Math.sqrt(0.4 / Math.max(nw, 0.01))));
	}
	return Math.max(0, Math.min(1, swb)) / (alpha * vqH);
}

/**
 * Arps temperature shift for measured Rw from refTempC to targetTempC (degC).
 */
export function arpsShiftRw(rwRef: number, refTempC: number, targetTempC: number): number {
	const tRefF = Math.max(((Number.isFinite(refTempC) ? refTempC : 25) * 9) / 5 + 32, 40);
	const tTgtF = Math.max(((Number.isFinite(targetTempC) ? targetTempC : 25) * 9) / 5 + 32, 40);
	return (rwRef * (tRefF + 6.77)) / (tTgtF + 6.77);
}

/**
 * Exact inverse of rwFromSalinityGen9 (mirrors quick_pp.saturation.salinity_from_rw).
 */
export function salinityFromRwGen9(rw: number, tempC = 25): number {
	if (!Number.isFinite(rw) || rw <= 0) return Number.NaN;
	const tempF = Math.max(((Number.isFinite(tempC) ? tempC : 25) * 9) / 5 + 32, 40);
	const rw75 = (rw * (tempF + 6.77)) / (75 + 6.77);
	if (rw75 <= 0.0123) return 350000;
	const sal = Math.pow(3647.5 / (rw75 - 0.0123), 1 / 0.955);
	return Math.max(0, Math.min(350000, sal));
}

export interface FluidSystemRwInput {
	name: string;
	formation_water_salinity_ppm?: number | null;
	rw_ref?: number | null;
	rw_ref_temp_c?: number | null;
	salinity_source?: string | null;
}

export interface TopPressureSystemInput {
	name?: string | null;
	depth: number;
	pressure_system?: string | null;
}

import { toFiniteOrNull } from './numericGuards.ts';

/**
 * Resolve the active pressure system name at depthM (meters) from formation tops
 * (matching backend merge_asof backward lookup on depth).
 */
export function resolvePressureSystemAtDepth(
	depthM: number,
	tops: readonly TopPressureSystemInput[]
): string | null {
	if (!Number.isFinite(depthM) || !tops || tops.length === 0) return null;
	let bestDepth = -Infinity;
	let bestSystem: string | null = null;
	for (const t of tops) {
		const d = toFiniteOrNull(t.depth);
		if (d === null || d > depthM) continue;
		if (d >= bestDepth) {
			bestDepth = d;
			const ps = String(t.pressure_system ?? '').trim();
			bestSystem = ps || null;
		}
	}
	return bestSystem;
}

/**
 * Resolve effective salinity (ppm wt) and direct Rw_ref (if provided) for a given depth
 * from project Fluid Systems, falling back to fallbackSalinity (or nearest-system salinity
 * when fallbackMode === 'nearest_salinity') when untagged/blank.
 */
export function resolveFluidSystemWaterAtDepth(
	depthM: number,
	tops: readonly TopPressureSystemInput[],
	fluidSystems: readonly FluidSystemRwInput[],
	fallbackSalinity: number,
	useFluidSystems = true,
	fallbackMode: 'default' | 'nearest_salinity' = 'default'
): {
	salinityPpm: number;
	rwRef: number | null;
	rwRefTempC: number;
	systemName: string | null;
	salinitySource: string | null;
	fromFluidSystem: boolean;
	propagated: boolean;
} {
	const fallback = Math.max(100, Number.isFinite(fallbackSalinity) ? fallbackSalinity : 35000);
	const emptyFallback = (systemName: string | null = null, salinitySource: string | null = null) => ({
		salinityPpm: fallback,
		rwRef: null,
		rwRefTempC: 25,
		systemName,
		salinitySource,
		fromFluidSystem: false,
		propagated: false
	});
	if (!useFluidSystems || !fluidSystems || fluidSystems.length === 0) {
		return emptyFallback();
	}

	const extractWater = (fs: FluidSystemRwInput, propagated: boolean) => {
		const rwRef =
			fs.rw_ref != null && Number.isFinite(Number(fs.rw_ref)) && Number(fs.rw_ref) > 0
				? Number(fs.rw_ref)
				: null;
		const rwRefTempC =
			fs.rw_ref_temp_c != null && Number.isFinite(Number(fs.rw_ref_temp_c))
				? Number(fs.rw_ref_temp_c)
				: 25;
		const salRaw =
			fs.formation_water_salinity_ppm != null &&
			Number.isFinite(Number(fs.formation_water_salinity_ppm)) &&
			Number(fs.formation_water_salinity_ppm) > 0
				? Number(fs.formation_water_salinity_ppm)
				: null;
		if (rwRef !== null) {
			const derivedSal = salRaw ?? salinityFromRwGen9(rwRef, rwRefTempC);
			return {
				salinityPpm: Math.max(100, Number.isFinite(derivedSal) ? derivedSal : fallback),
				rwRef,
				rwRefTempC,
				systemName: fs.name,
				salinitySource: fs.salinity_source ?? null,
				fromFluidSystem: !propagated,
				propagated
			};
		}
		if (salRaw !== null) {
			return {
				salinityPpm: Math.max(100, salRaw),
				rwRef: null,
				rwRefTempC: 25,
				systemName: fs.name,
				salinitySource: fs.salinity_source ?? null,
				fromFluidSystem: !propagated,
				propagated
			};
		}
		return null;
	};

	const findFs = (psName: string | null) => {
		if (!psName) return null;
		const psLower = psName.toLowerCase();
		return fluidSystems.find((f) => String(f.name ?? '').trim().toLowerCase() === psLower) ?? null;
	};

	const psName = resolvePressureSystemAtDepth(depthM, tops);
	const directFs = findFs(psName);
	if (directFs) {
		const resolved = extractWater(directFs, false);
		if (resolved) return resolved;
	}

	if (fallbackMode === 'nearest_salinity' && Number.isFinite(depthM) && tops.length > 0) {
		// Mirror backend ffill-then-bfill across tops with defined water salinity/Rw_ref
		const validTops = tops
			.map((t) => {
				const d = toFiniteOrNull(t.depth);
				const ps = String(t.pressure_system ?? '').trim() || null;
				const fs = findFs(ps);
				const w = fs ? extractWater(fs, true) : null;
				return d !== null && w ? { depth: d, water: w } : null;
			})
			.filter((x): x is { depth: number; water: NonNullable<ReturnType<typeof extractWater>> } => x !== null)
			.sort((a, b) => a.depth - b.depth);
		if (validTops.length > 0) {
			// ffill: latest valid top at or above depthM
			let bestAbove: (typeof validTops)[number] | null = null;
			for (const vt of validTops) {
				if (vt.depth <= depthM) bestAbove = vt;
				else break;
			}
			if (bestAbove) return bestAbove.water;
			// bfill: shallowest valid top below depthM
			return validTops[0].water;
		}
	}

	return emptyFallback(directFs?.name ?? psName ?? null, directFs?.salinity_source ?? null);
}

/**
 * Single frontend implementation of formation temperature and Rw at depth.
 * Mirrors quick_pp.saturation.formation_temperature_c / estimate_rw_at_depth
 * (backend endpoint: POST /saturation/rw_at_depth). Keep the two in sync.
 */
export function estimateTempAndRw(
	depthM: number,
	settings: Pick<
		BqvRwSettings,
		'measSystem' | 'surfaceTemp' | 'tempGradient' | 'waterSalinity'
	>,
	options?: {
		overrideTempC?: number | null;
		overrideSalinityPpm?: number | null;
		overrideRwRef?: number | null;
		overrideRwRefTempC?: number | null;
	}
): { tempC: number; rw: number } {
	const depth = Number.isFinite(depthM) ? depthM : 0;
	const surface = Number.isFinite(settings.surfaceTemp) ? settings.surfaceTemp : 25;
	const gradient = Number.isFinite(settings.tempGradient) ? settings.tempGradient : 30;
	let tempC: number;
	if (
		options?.overrideTempC != null &&
		Number.isFinite(options.overrideTempC)
	) {
		tempC = Math.max(2, Math.min(250, options.overrideTempC));
	} else if (settings.measSystem === 'imperial') {
		const tempF = surface + gradient * ((depth * 3.28084) / 1000);
		tempC = Math.max(5, Math.min(250, ((tempF - 32) * 5) / 9));
	} else {
		tempC = Math.max(5, Math.min(250, surface + gradient * (depth / 1000)));
	}
	if (
		options?.overrideRwRef != null &&
		Number.isFinite(options.overrideRwRef) &&
		options.overrideRwRef > 0
	) {
		const refT =
			options.overrideRwRefTempC != null && Number.isFinite(options.overrideRwRefTempC)
				? options.overrideRwRefTempC
				: 25;
		return { tempC, rw: arpsShiftRw(options.overrideRwRef, refT, tempC) };
	}
	const salinity = Math.max(
		100,
		options?.overrideSalinityPpm != null && Number.isFinite(options.overrideSalinityPpm)
			? options.overrideSalinityPpm
			: Number.isFinite(settings.waterSalinity)
				? settings.waterSalinity
				: 35000
	);
	const rw = rwFromSalinityGen9(tempC, salinity);
	return { tempC, rw };
}

export function estimateBqvReferenceRw(
	settings: BqvRwSettings,
	measuredDepths: number[],
	tvdDepths: number[],
	fallbackDepths: number[],
	visibleIndices: number[],
	referenceDepth: number,
	options?: {
		tops?: readonly TopPressureSystemInput[];
		fluidSystems?: readonly FluidSystemRwInput[];
		useFluidSystems?: boolean;
		fluidFallbackMode?: 'default' | 'nearest_salinity';
		tempCurve?: readonly number[];
	}
): { rw: number; tempC: number; systemName: string | null; salinityPpm: number } {
	let closestIndex = -1;
	let closestDistance = Infinity;
	for (const index of visibleIndices) {
		const measuredDepth = measuredDepths[index];
		if (
			Number.isFinite(measuredDepth) &&
			Math.abs(measuredDepth - referenceDepth) < closestDistance
		) {
			closestIndex = index;
			closestDistance = Math.abs(measuredDepth - referenceDepth);
		}
	}

	const temperatureDepth =
		closestIndex >= 0
			? Number.isFinite(tvdDepths[closestIndex])
				? tvdDepths[closestIndex]
				: (fallbackDepths[closestIndex] ?? referenceDepth)
			: referenceDepth;
	const mdAtRef =
		closestIndex >= 0 && Number.isFinite(measuredDepths[closestIndex])
			? measuredDepths[closestIndex]
			: referenceDepth;
	const overrideTempC =
		closestIndex >= 0 &&
		options?.tempCurve &&
		Number.isFinite(options.tempCurve[closestIndex])
			? options.tempCurve[closestIndex]
			: null;
	const water = resolveFluidSystemWaterAtDepth(
		mdAtRef,
		options?.tops ?? [],
		options?.fluidSystems ?? [],
		settings.waterSalinity,
		options?.useFluidSystems ?? true,
		options?.fluidFallbackMode ?? 'default'
	);
	const est = estimateTempAndRw(temperatureDepth, settings, {
		overrideTempC,
		overrideSalinityPpm: water.salinityPpm,
		overrideRwRef: water.rwRef,
		overrideRwRefTempC: water.rwRefTempC
	});
	const rw = settings.rwMode === 'pickett' ? settings.rwPickett : est.rw;
	return {
		rw,
		tempC: est.tempC,
		systemName: water.fromFluidSystem ? water.systemName : null,
		salinityPpm: water.salinityPpm
	};
}

export function fitBqvCrossplotLine(
	points: BqvCrossplotPoint[],
	slope: number,
	intercept: number
): BqvCrossplotFit {
	if (points.length < 2 || !Number.isFinite(slope) || !Number.isFinite(intercept)) {
		return { points, slope: null, intercept: null, r2: null };
	}

	const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
	let totalVarianceY = 0;
	let residualSumSquares = 0;
	for (const point of points) {
		totalVarianceY += Math.pow(point.y - meanY, 2);
		residualSumSquares += Math.pow(point.y - (slope * point.x + intercept), 2);
	}

	return {
		points,
		slope,
		intercept,
		r2: totalVarianceY > 0 ? 1 - residualSumSquares / totalVarianceY : null
	};
}

export function fitBqvCrossplotWithFixedIntercept(
	points: BqvCrossplotPoint[],
	intercept: number
): BqvCrossplotFit {
	if (!Number.isFinite(intercept)) {
		return { points, slope: null, intercept: null, r2: null };
	}
	if (points.length < 2) {
		return { points, slope: null, intercept, r2: null };
	}

	let numerator = 0;
	let denominator = 0;
	for (const point of points) {
		numerator += point.x * (point.y - intercept);
		denominator += point.x * point.x;
	}
	if (denominator <= 0) {
		return { points, slope: null, intercept, r2: null };
	}

	const slope = numerator / denominator;
	const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
	let totalVarianceY = 0;
	let residualSumSquares = 0;
	for (const point of points) {
		totalVarianceY += Math.pow(point.y - meanY, 2);
		residualSumSquares += Math.pow(point.y - (slope * point.x + intercept), 2);
	}

	return {
		points,
		slope,
		intercept,
		r2: totalVarianceY > 0 ? 1 - residualSumSquares / totalVarianceY : null
	};
}

export function fitBqvCrossplot(
	rt: number[],
	phit: number[],
	vclay: number[],
	depths: number[],
	indices: number[],
	m: number,
	excludeFlags?: ResolvedSampleFlags
): BqvCrossplotFit {
	const points: BqvCrossplotPoint[] = [];
	for (const index of indices) {
		if (excludeFlags && classifySampleFlag(excludeFlags, index) !== 'normal') {
			continue;
		}
		const resistivity = rt[index];
		const porosity = phit[index];
		const clayVolume = vclay[index];
		const depth = depths[index];
		if (
			!Number.isFinite(resistivity) ||
			resistivity <= 0 ||
			!Number.isFinite(porosity) ||
			porosity <= 0 ||
			!Number.isFinite(clayVolume) ||
			clayVolume < 0 ||
			clayVolume > 1 ||
			!Number.isFinite(depth)
		) {
			continue;
		}

		const x = clayVolume / porosity;
		const y = 1 / (resistivity * Math.pow(porosity, m));
		if (Number.isFinite(x) && Number.isFinite(y)) {
			points.push({ index, x, y, depth });
		}
	}

	if (points.length < 2) {
		return { points, slope: null, intercept: null, r2: null };
	}

	const meanX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
	const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
	let covariance = 0;
	let varianceX = 0;
	let totalVarianceY = 0;
	let residualSumSquares = 0;
	for (const point of points) {
		covariance += (point.x - meanX) * (point.y - meanY);
		varianceX += Math.pow(point.x - meanX, 2);
		totalVarianceY += Math.pow(point.y - meanY, 2);
	}
	if (varianceX <= 0) {
		return { points, slope: null, intercept: null, r2: null };
	}

	const slope = covariance / varianceX;
	const intercept = meanY - slope * meanX;
	for (const point of points) {
		residualSumSquares += Math.pow(point.y - (slope * point.x + intercept), 2);
	}

	return {
		points,
		slope,
		intercept,
		r2: totalVarianceY > 0 ? 1 - residualSumSquares / totalVarianceY : null
	};
}
