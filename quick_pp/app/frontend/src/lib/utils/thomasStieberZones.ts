/**
 * Shared Thomas-Stieber zonal resolution, hierarchical endpoint auto-pick,
 * and shale electrical anisotropy coupling utilities.
 */

export interface ThomasStieberZoneEntry {
	enabled: boolean;
	drySandPoro: number;
	dryShalePoro: number;
	rsand: number;
	rvShale: number;
	rhShale: number;
	theta: number;
	sandInherited?: boolean;
	shaleInherited?: boolean;
	rhInherited?: boolean;
}

export interface TsAutoPickResult {
	drySandPoro: number | null;
	dryShalePoro: number | null;
	rhShale: number | null;
	rvShale: number | null;
	theta: number | null;
	sandInherited: boolean;
	shaleInherited: boolean;
	rhInherited: boolean;
	validCount: number;
	cleanSandCount: number;
	pureShaleCount: number;
}

export interface TsTopLike {
	name?: string | null;
	depth?: number | null;
}

function calcPercentile(values: number[], pct: number): number | null {
	if (values.length === 0) return null;
	const sorted = [...values].sort((a, b) => a - b);
	const pos = Math.max(0, Math.min(1, pct)) * (sorted.length - 1);
	const lo = Math.floor(pos);
	const hi = Math.ceil(pos);
	if (lo === hi) return sorted[lo];
	return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

function clampRound(val: number, lo: number, hi: number, decimals: number): number {
	return Number(Math.max(lo, Math.min(hi, val)).toFixed(decimals));
}

/**
 * Resolve per-row zone names consistently from `ZONES` curve or sorted formation tops.
 */
export function resolveRowZoneNames(
	curves: Record<string, any[]>,
	tops: TsTopLike[] | undefined | null
): string[] {
	const deptArr = (curves['DEPT'] ?? curves['DEPTH'] ?? []) as number[];
	const n = deptArr.length;
	const out = new Array<string>(n).fill('');

	const zonesCurve = curves['ZONES'];
	let hasZoneCurve = false;
	if (Array.isArray(zonesCurve) && zonesCurve.length === n) {
		for (let i = 0; i < n; i++) {
			const raw = zonesCurve[i];
			if (raw !== null && raw !== undefined) {
				const s = String(raw).trim();
				if (s && s.toLowerCase() !== 'nan' && s.toLowerCase() !== 'none') {
					out[i] = s;
					hasZoneCurve = true;
				}
			}
		}
	}

	if (!hasZoneCurve && Array.isArray(tops) && tops.length > 0 && n > 0) {
		const sortedTops = tops
			.map((t) => ({
				name: String(t?.name ?? '').trim(),
				depth: Number(t?.depth)
			}))
			.filter((t) => t.name.length > 0 && Number.isFinite(t.depth))
			.sort((a, b) => a.depth - b.depth);
		if (sortedTops.length > 0) {
			for (let i = 0; i < n; i++) {
				const d = deptArr[i];
				if (typeof d !== 'number' || !Number.isFinite(d)) continue;
				for (let k = sortedTops.length - 1; k >= 0; k--) {
					if (d >= sortedTops[k].depth) {
						out[i] = sortedTops[k].name;
						break;
					}
				}
			}
		}
	}

	return out;
}

/**
 * List unique non-empty zone names present in `indices`, ordered stratigraphically by top depth.
 */
export function listWellZonesForTs(
	curves: Record<string, any[]>,
	tops: TsTopLike[] | undefined | null,
	indices: number[]
): string[] {
	const rowZones = resolveRowZoneNames(curves, tops);
	const seen = new Set<string>();
	const ordered: string[] = [];
	for (const idx of indices) {
		const z = rowZones[idx];
		if (z && !seen.has(z)) {
			seen.add(z);
			ordered.push(z);
		}
	}
	return ordered;
}

/**
 * Enforce physical shale electrical anisotropy (Rv,sh >= Rh,sh).
 * When Rh,sh is auto-picked, scales Rv,sh to at least `ratio * Rh,sh` (default 2.0)
 * if the existing Rv,sh would otherwise be less than Rh,sh.
 */
export function coupleShaleVerticalResistivity(
	rhShale: number,
	currentRvShale: number,
	defaultRatio: number = 2.0
): number {
	const rh = Math.max(0.2, Math.min(50, rhShale));
	if (Number.isFinite(currentRvShale) && currentRvShale >= rh * 1.05 && currentRvShale <= 50) {
		return clampRound(currentRvShale, rh, 50, 2);
	}
	return clampRound(Math.max(rh, rh * defaultRatio), rh, 50, 2);
}

export type TsVshSourceOption = 'auto' | 'vsh_gr' | 'vshale' | 'vclay' | 'vclay_norm';

/**
 * Resolve the shale-volume array corresponding to `vshSource` for Thomas-Stieber
 * endpoint auto-picking and pre-run crossplot preview.
 */
export function resolveTsVshArray(
	curves: Record<string, any[]>,
	vshSource: TsVshSourceOption = 'auto',
	vclayShaleEndpoint: number | null = null
): number[] {
	const hasFinite = (arr: unknown): arr is number[] =>
		Array.isArray(arr) && arr.some((v) => typeof v === 'number' && Number.isFinite(v));

	const getVshale = (): number[] | null => {
		if (hasFinite(curves['VSHALE'])) return curves['VSHALE'] as number[];
		if (hasFinite(curves['VCLAY']) && hasFinite(curves['VSILT'])) {
			const vcl = curves['VCLAY'] as number[];
			const vsl = curves['VSILT'] as number[];
			return vcl.map((c, i) => {
				const s = vsl[i];
				if (typeof c === 'number' && Number.isFinite(c) && typeof s === 'number' && Number.isFinite(s)) {
					return Math.max(0, Math.min(1, c + s));
				}
				return Number.NaN;
			});
		}
		return null;
	};

	if (vshSource === 'vsh_gr') {
		return hasFinite(curves['VSH_GR']) ? (curves['VSH_GR'] as number[]) : [];
	}
	if (vshSource === 'vshale') {
		return getVshale() ?? [];
	}
	if (vshSource === 'vclay') {
		return hasFinite(curves['VCLAY']) ? (curves['VCLAY'] as number[]) : [];
	}
	if (vshSource === 'vclay_norm') {
		if (!hasFinite(curves['VCLAY'])) return [];
		const vcl = curves['VCLAY'] as number[];
		let ep =
			vclayShaleEndpoint !== null &&
			Number.isFinite(vclayShaleEndpoint) &&
			vclayShaleEndpoint > 0.05 &&
			vclayShaleEndpoint <= 1.0
				? vclayShaleEndpoint
				: null;
		if (ep === null) {
			const finiteVals = vcl.filter((v) => typeof v === 'number' && Number.isFinite(v));
			const p95 = calcPercentile(finiteVals, 0.95);
			ep = p95 !== null ? Math.max(0.2, Math.min(1.0, p95)) : 1.0;
		}
		return vcl.map((v) =>
			typeof v === 'number' && Number.isFinite(v) ? Math.max(0, Math.min(1, v / ep!)) : Number.NaN
		);
	}
	// 'auto': VSH_GR -> VSHALE -> VCLAY
	if (hasFinite(curves['VSH_GR'])) return curves['VSH_GR'] as number[];
	const vsh = getVshale();
	if (vsh) return vsh;
	if (hasFinite(curves['VCLAY'])) return curves['VCLAY'] as number[];
	return [];
}

/**
 * Auto-pick Thomas-Stieber porosity & Hagiwara resistivity endpoints for a given index subset,
 * with hierarchical fallback to well-level endpoints when clean sand or pure shale is sparse.
 */
export function autoPickThomasStieberForIndices(
	curves: Record<string, any[]>,
	survey: Array<Record<string, unknown>> | undefined | null,
	targetIndices: number[],
	opts: {
		excludeTightBadhole: boolean;
		currentRvShale: number;
		vshSource?: TsVshSourceOption;
		vclayShaleEndpoint?: number | null;
		fallback?: {
			drySandPoro?: number | null;
			dryShalePoro?: number | null;
			rhShale?: number | null;
			theta?: number | null;
		};
		minSamples?: number;
	}
): TsAutoPickResult {
	const minSamples = opts.minSamples ?? 5;
	const phitArr = (curves['PHIT'] ?? []) as number[];
	const vshArr = resolveTsVshArray(
		curves,
		opts.vshSource ?? 'auto',
		opts.vclayShaleEndpoint ?? null
	);
	const rtArr = (curves['RT'] ??
		curves['RD'] ??
		curves['RDEP'] ??
		curves['RDEEP'] ??
		curves['LLD'] ??
		[]) as number[];
	const deptArr = (curves['DEPT'] ?? curves['DEPTH'] ?? []) as number[];

	const coalCurves = ['COAL_FLAG', 'VCOAL']
		.map((k) => curves[k])
		.filter((a): a is number[] => Array.isArray(a));
	const tightBadholeCurves = ['BADHOLE', 'BAD_HOLE', 'BAD_HOLE_FLAG', 'TIGHT_FLAG']
		.map((k) => curves[k])
		.filter((a): a is number[] => Array.isArray(a));

	const cleanSandPhi: number[] = [];
	const relaxedSandPhi: number[] = [];
	const moderateSandPhi: number[] = [];
	const allPhi: number[] = [];
	const pureShalePhi: number[] = [];
	const relaxedShalePhi: number[] = [];
	const pureShaleRt: number[] = [];
	const relaxedShaleRt: number[] = [];
	let minDepthM = Number.POSITIVE_INFINITY;
	let maxDepthM = Number.NEGATIVE_INFINITY;
	let validCount = 0;

	for (const idx of targetIndices) {
		// Always exclude coal seams
		if (coalCurves.some((arr) => Number.isFinite(arr[idx]) && arr[idx] >= 0.5)) {
			continue;
		}
		if (
			opts.excludeTightBadhole &&
			tightBadholeCurves.some((arr) => Number.isFinite(arr[idx]) && arr[idx] >= 0.5)
		) {
			continue;
		}
		const d = deptArr[idx];
		if (typeof d === 'number' && Number.isFinite(d)) {
			if (d < minDepthM) minDepthM = d;
			if (d > maxDepthM) maxDepthM = d;
		}
		const phi = phitArr[idx];
		const vsh = vshArr[idx];
		const rt = rtArr[idx];
		if (typeof phi === 'number' && Number.isFinite(phi) && phi > 0 && phi < 0.6) {
			validCount++;
			allPhi.push(phi);
			if (typeof vsh === 'number' && Number.isFinite(vsh)) {
				if (vsh <= 0.12) cleanSandPhi.push(phi);
				if (vsh <= 0.25) relaxedSandPhi.push(phi);
				if (vsh <= 0.5) moderateSandPhi.push(phi);
				if (vsh >= 0.85) pureShalePhi.push(phi);
				if (vsh >= 0.7) relaxedShalePhi.push(phi);
			}
		}
		if (
			typeof rt === 'number' &&
			Number.isFinite(rt) &&
			rt > 0.05 &&
			typeof vsh === 'number' &&
			Number.isFinite(vsh)
		) {
			if (vsh >= 0.85) pureShaleRt.push(rt);
			if (vsh >= 0.7) relaxedShaleRt.push(rt);
		}
	}

	let sandInherited = false;
	let rawSand: number | null = null;
	if (cleanSandPhi.length >= minSamples) {
		rawSand = calcPercentile(cleanSandPhi, 0.92);
	} else if (relaxedSandPhi.length >= minSamples) {
		// Guard against a cemented low-porosity subset at Vsh<=0.25 undercutting
		// higher-porosity shaly sand in the same zone (e.g. Broom)
		const pRelax = calcPercentile(relaxedSandPhi, 0.92);
		const pMod =
			moderateSandPhi.length >= minSamples ? calcPercentile(moderateSandPhi, 0.95) : null;
		rawSand = pRelax !== null && pMod !== null ? Math.max(pRelax, pMod) : (pRelax ?? pMod);
	} else if (
		opts.fallback?.drySandPoro !== undefined &&
		opts.fallback?.drySandPoro !== null &&
		Number.isFinite(opts.fallback.drySandPoro)
	) {
		rawSand = opts.fallback.drySandPoro;
		sandInherited = true;
	} else {
		rawSand =
			calcPercentile(cleanSandPhi, 0.92) ??
			calcPercentile(relaxedSandPhi, 0.92) ??
			calcPercentile(moderateSandPhi, 0.95) ??
			calcPercentile(allPhi, 0.95);
	}

	let shaleInherited = false;
	let rawShale: number | null = null;
	if (pureShalePhi.length >= minSamples) {
		rawShale = calcPercentile(pureShalePhi, 0.5);
	} else if (relaxedShalePhi.length >= minSamples) {
		rawShale = calcPercentile(relaxedShalePhi, 0.5);
	} else if (
		opts.fallback?.dryShalePoro !== undefined &&
		opts.fallback?.dryShalePoro !== null &&
		Number.isFinite(opts.fallback.dryShalePoro)
	) {
		rawShale = opts.fallback.dryShalePoro;
		shaleInherited = true;
	} else {
		rawShale =
			calcPercentile(pureShalePhi, 0.5) ?? calcPercentile(relaxedShalePhi, 0.5);
	}

	let rhInherited = false;
	let rawRh: number | null = null;
	if (pureShaleRt.length >= minSamples) {
		rawRh = calcPercentile(pureShaleRt, 0.5);
	} else if (relaxedShaleRt.length >= minSamples) {
		rawRh = calcPercentile(relaxedShaleRt, 0.5);
	} else if (
		opts.fallback?.rhShale !== undefined &&
		opts.fallback?.rhShale !== null &&
		Number.isFinite(opts.fallback.rhShale)
	) {
		rawRh = opts.fallback.rhShale;
		rhInherited = true;
	} else {
		rawRh = calcPercentile(pureShaleRt, 0.5) ?? calcPercentile(relaxedShaleRt, 0.5);
	}

	const drySandPoro = rawSand !== null ? clampRound(rawSand, 0.12, 0.45, 3) : null;
	let dryShalePoro: number | null = null;
	if (rawShale !== null) {
		const maxSh = drySandPoro !== null ? Math.max(0.02, drySandPoro - 0.04) : 0.3;
		dryShalePoro = clampRound(rawShale, 0.02, Math.min(0.3, maxSh), 3);
	}
	const rhShale = rawRh !== null ? clampRound(rawRh, 0.2, 50, 2) : null;
	const rvShale =
		rhShale !== null
			? coupleShaleVerticalResistivity(rhShale, opts.currentRvShale)
			: null;

	let theta: number | null = null;
	if (Array.isArray(survey) && survey.length > 0 && Number.isFinite(minDepthM)) {
		const incs: number[] = [];
		for (const row of survey) {
			const md = Number(row.md ?? row.MD ?? row.depth ?? row.DEPTH);
			const inc = Number(row.inc ?? row.INC ?? row.inclination ?? row.DEVI);
			if (Number.isFinite(md) && Number.isFinite(inc) && md >= minDepthM && md <= maxDepthM) {
				incs.push(Math.abs(inc));
			}
		}
		const medInc = calcPercentile(incs, 0.5);
		if (medInc !== null) {
			theta = clampRound(medInc, 0, 85, 1);
		}
	}
	if (theta === null && opts.fallback?.theta !== undefined && opts.fallback?.theta !== null) {
		theta = opts.fallback.theta;
	}

	return {
		drySandPoro,
		dryShalePoro,
		rhShale,
		rvShale,
		theta,
		sandInherited,
		shaleInherited,
		rhInherited,
		validCount,
		cleanSandCount: cleanSandPhi.length,
		pureShaleCount: pureShalePhi.length
	};
}

/**
 * Auto-pick Thomas-Stieber endpoints for every zone in `zones`, inheriting well-level
 * fallback values when a zone lacks sufficient clean-sand or pure-shale samples.
 */
export function autoPickAllZonesThomasStieber(
	curves: Record<string, any[]>,
	tops: TsTopLike[] | undefined | null,
	survey: Array<Record<string, unknown>> | undefined | null,
	visibleIndices: number[],
	existingZoneParams: Record<string, ThomasStieberZoneEntry>,
	defaults: {
		drySandPoro: number;
		dryShalePoro: number;
		rsand: number;
		rvShale: number;
		rhShale: number;
		theta: number;
		excludeTightBadhole: boolean;
		vshSource?: TsVshSourceOption;
		vclayShaleEndpoint?: number | null;
	}
): Record<string, ThomasStieberZoneEntry> {
	const rowZones = resolveRowZoneNames(curves, tops);
	const zoneBuckets = new Map<string, number[]>();
	for (const idx of visibleIndices) {
		const z = rowZones[idx];
		if (!z) continue;
		const list = zoneBuckets.get(z);
		if (list) list.push(idx);
		else zoneBuckets.set(z, [idx]);
	}

	// Well-level baseline fallback across visibleIndices
	const globalPick = autoPickThomasStieberForIndices(curves, survey, visibleIndices, {
		excludeTightBadhole: defaults.excludeTightBadhole,
		currentRvShale: defaults.rvShale,
		vshSource: defaults.vshSource,
		vclayShaleEndpoint: defaults.vclayShaleEndpoint,
		minSamples: 3
	});
	const fallback = {
		drySandPoro: globalPick.drySandPoro ?? defaults.drySandPoro,
		dryShalePoro: globalPick.dryShalePoro ?? defaults.dryShalePoro,
		rhShale: globalPick.rhShale ?? defaults.rhShale,
		theta: globalPick.theta ?? defaults.theta
	};

	const result: Record<string, ThomasStieberZoneEntry> = {};
	for (const [zName, zIdx] of zoneBuckets.entries()) {
		const prev = existingZoneParams[zName];
		const pick = autoPickThomasStieberForIndices(curves, survey, zIdx, {
			excludeTightBadhole: defaults.excludeTightBadhole,
			currentRvShale: prev?.rvShale ?? defaults.rvShale,
			vshSource: defaults.vshSource,
			vclayShaleEndpoint: defaults.vclayShaleEndpoint,
			fallback,
			minSamples: 5
		});
		const sandP = pick.drySandPoro ?? fallback.drySandPoro;
		const shaleP = Math.min(
			pick.dryShalePoro ?? fallback.dryShalePoro,
			Math.max(0.02, Number((sandP - 0.04).toFixed(3)))
		);
		const rhSh = pick.rhShale ?? fallback.rhShale;
		const rvSh = coupleShaleVerticalResistivity(rhSh, prev?.rvShale ?? defaults.rvShale);
		result[zName] = {
			enabled: prev?.enabled ?? true,
			drySandPoro: sandP,
			dryShalePoro: shaleP,
			rsand: prev?.rsand ?? defaults.rsand,
			rvShale: rvSh,
			rhShale: rhSh,
			theta: pick.theta ?? prev?.theta ?? fallback.theta,
			sandInherited: pick.sandInherited,
			shaleInherited: pick.shaleInherited,
			rhInherited: pick.rhInherited
		};
	}

	return result;
}

const RV_ALIASES = ['RV', 'RV_1D', 'RV_2D', 'RV_INV', 'RT_V', 'RTV', 'RV90', 'RV60', 'RV30'] as const;
const RH_ALIASES = ['RH', 'RH_1D', 'RH_2D', 'RH_INV', 'RT_H', 'RTH', 'RH90', 'RH60', 'RH30'] as const;

/**
 * Detect available triaxial vertical (Rv) and horizontal (Rh) resistivity curves on a well.
 */
export function detectTriaxialCurves(curves: Record<string, any[]>): {
	rvCurve: string | null;
	rhCurve: string | null;
	hasPair: boolean;
} {
	const findFirst = (aliases: readonly string[]): string | null => {
		for (const name of aliases) {
			const arr = curves[name];
			if (
				Array.isArray(arr) &&
				arr.some((v) => typeof v === 'number' && Number.isFinite(v) && v > 0.05)
			) {
				return name;
			}
		}
		return null;
	};
	const rvCurve = findFirst(RV_ALIASES);
	const rhCurve = findFirst(RH_ALIASES);
	return { rvCurve, rhCurve, hasPair: Boolean(rvCurve && rhCurve) };
}
