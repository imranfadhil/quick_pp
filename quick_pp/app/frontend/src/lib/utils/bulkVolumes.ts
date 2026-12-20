/**
 * Pure petrophysical Bulk Volumes track helper (Bound Water, Effective Water,
 * Residual Hydrocarbon, and Movable Hydrocarbon).
 *
 * Stacking order on a left-to-right [0 -> maxScale] v/v axis ("right = better"):
 *   0 -> CBW                    : Clay-Bound Water (PHIT - PHIE, capped at BVW)
 *   CBW -> BVW                  : Effective Water (PHIE * SWE = BVW - CBW)
 *   In WBM (flushed-zone valid):
 *     BVW -> BVW + BVH_RES      : Residual Hydrocarbon (phase-colored, dark tone)
 *     BVW + BVH_RES -> PHIT     : Movable Hydrocarbon (phase-colored, vivid tone)
 *   In OBM / SBM (no water-flushed Rxo contrast):
 *     BVW -> PHIT               : Total Hydrocarbon (collapsed BVHC, phase-colored)
 *
 * Exact mass-balance invariant at every valid sample:
 *   CBW + BVWE + BVHC == PHIT
 *   and (in WBM) BVH_RES + BVH_MOV == BVHC.
 */

export const BULK_VOL_SCALE_PRESETS = [0.3, 0.5, 1.0] as const;
export type BulkVolScaleMax = (typeof BULK_VOL_SCALE_PRESETS)[number];
export const DEFAULT_BULK_VOL_SCALE: BulkVolScaleMax = 0.3;

export type BulkVolFluidPhase = 'gas' | 'oil' | 'unconfirmed' | 'water' | 'non_reservoir';
export type BulkVolProvenance = 'rxo' | 'poupon' | 'sxo_est' | 'obm' | 'mixed' | 'none';

export interface HoleSectionMudLike {
	top?: number | null;
	bottom?: number | null;
	mud_type?: string | null;
}

export interface BulkVolumeSeries {
	n: number;
	phit: (number | null)[];
	phie: (number | null)[];
	swt: (number | null)[];
	sxot: (number | null)[];
	cbw: (number | null)[];
	bvwe: (number | null)[];
	bvw: (number | null)[];
	bvhc: (number | null)[];
	bvhRes: (number | null)[];
	bvhMov: (number | null)[];
	/** Capillary-bound water boundary (CBW + PHIE * SWIRR_eff or PHIT * SWIRR), null if SWIRR absent. */
	bvwIrr: (number | null)[];
	/** Free / movable effective water above SWIRR: max(0, BVW - BVW_IRR). */
	bvwFree: (number | null)[];
	phase: BulkVolFluidPhase[];
	isObm: boolean[];
	/** 0 = OBM collapsed, 1 = Measured Rxo, 2 = Modeled Poupon Sw^c, 3 = SXO_EST fallback */
	tier: number[];
	hasValidData: boolean;
	hasObm: boolean;
	hasMeasuredRxo: boolean;
	hasModeledSxo: boolean;
	hasSxoEstFallback: boolean;
	hasSwirr: boolean;
	provenance: BulkVolProvenance;
	provenanceLabel: string;
	provenanceTitle: string;
}

export interface BulkVolumeCursorInfo {
	phit: number;
	phie: number | null;
	cbw: number;
	bvwe: number;
	bvw: number;
	bvhc: number;
	bvhRes: number | null;
	bvhMov: number | null;
	bvwIrr: number | null;
	bvwFree: number | null;
	sxot: number | null;
	/** Movable Hydrocarbon Index (Sw / Sxo); < 0.7 strongly indicates movable HC. */
	mhi: number | null;
	/** Percentage of total HC that is movable (100 * BVH_MOV / BVHC). */
	movablePct: number | null;
	phase: BulkVolFluidPhase;
	isObm: boolean;
	tier: number;
}

export const BULK_VOL_COLORS = {
	cbwFill: 'rgba(71, 85, 105, 0.56)',
	cbwHex: '#475569',
	bvweFill: 'rgba(56, 189, 248, 0.38)',
	bvweHex: '#38BDF8',
	bvwStroke: '#0284C7',
	phitStroke: '#0F172A',
	bvwXoStroke: '#334155',
	bvwIrrStroke: '#D97706',
	// Phase-colored Movable HC (vivid bright solid fill — shared by Track 8 & Bulk Volumes)
	mov: {
		gas: 'rgba(239, 68, 68, 0.78)',
		oil: 'rgba(34, 197, 94, 0.78)',
		unconfirmed: 'rgba(245, 158, 11, 0.72)'
	},
	movHex: {
		gas: '#EF4444',
		oil: '#22C55E',
		unconfirmed: '#F59E0B'
	},
	// Phase-colored Residual / Immobile HC (deep high-contrast tone paired with diagonal '/' hatch)
	res: {
		gas: 'rgba(127, 29, 29, 0.42)',
		oil: 'rgba(20, 83, 45, 0.42)',
		unconfirmed: 'rgba(120, 53, 15, 0.38)'
	},
	resHex: {
		gas: '#7F1D1D',
		oil: '#14532D',
		unconfirmed: '#78350F'
	},
	// Unified Total HC fill (used when Sxo split is toggled OFF or in OBM/SBM wells)
	obmHc: {
		gas: 'rgba(239, 68, 68, 0.68)',
		oil: 'rgba(34, 197, 94, 0.68)',
		unconfirmed: 'rgba(245, 158, 11, 0.60)'
	},
	// Non-reservoir / organic-shale / non-pay apparent BVW->PHIT gap (muted neutral slate, never shaded as pay HC)
	nonResFill: 'rgba(148, 163, 184, 0.30)',
	nonResHex: '#64748B'
} as const;

/**
 * Shared Plotly diagonal-hatch fill patterns for Residual (immobile) Hydrocarbon,
 * used identically on Track 8 (SWT · Sxo) and the Bulk Volumes track so movable (solid)
 * vs. residual (hatched) hydrocarbon is unmistakable at a glance.
 */
export const BULK_VOL_RESIDUAL_PATTERNS = {
	gas: {
		shape: '/',
		fgcolor: '#7F1D1D',
		bgcolor: 'rgba(239, 68, 68, 0.24)',
		size: 5,
		solidity: 0.42
	},
	oil: {
		shape: '/',
		fgcolor: '#14532D',
		bgcolor: 'rgba(22, 101, 52, 0.24)',
		size: 5,
		solidity: 0.42
	},
	unconfirmed: {
		shape: '/',
		fgcolor: '#78350F',
		bgcolor: 'rgba(217, 119, 6, 0.22)',
		size: 5,
		solidity: 0.42
	}
} as const;

function finite(v: unknown): number | null {
	if (typeof v !== 'number' || !Number.isFinite(v)) return null;
	return v;
}

function clamp01(v: number): number {
	return Math.max(0, Math.min(1, v));
}

function isObmMudType(mudType: string | null | undefined): boolean {
	const u = String(mudType ?? '')
		.trim()
		.toUpperCase();
	return u === 'OBM' || u === 'SBM' || u.includes('OIL') || u.includes('SYNTH');
}

function resolveObmMask(
	depths: readonly (number | null)[],
	sxoTier: readonly (number | null)[] | undefined,
	holeSections: readonly HoleSectionMudLike[],
	headerMudType?: string | null
): boolean[] {
	const n = depths.length;
	const defaultObm = isObmMudType(headerMudType);
	const out = new Array<boolean>(n).fill(defaultObm);

	const sections = (holeSections ?? [])
		.map((s) => {
			const t = finite(s.top);
			const b = finite(s.bottom);
			if (t === null || b === null) return null;
			return {
				top: Math.min(t, b),
				bottom: Math.max(t, b),
				obm: isObmMudType(s.mud_type)
			};
		})
		.filter((s): s is { top: number; bottom: number; obm: boolean } => s !== null);

	if (sections.length > 0) {
		for (let i = 0; i < n; i++) {
			const d = depths[i];
			if (d === null) continue;
			for (const sec of sections) {
				if (d >= sec.top && d <= sec.bottom) {
					out[i] = sec.obm;
				}
			}
		}
	}

	// Backend SXO_TIER === 0 is authoritative for OBM collapse when present
	if (sxoTier && sxoTier.length > 0) {
		for (let i = 0; i < n; i++) {
			const t = finite(sxoTier[i]);
			if (t === 0) out[i] = true;
		}
	}
	return out;
}

/**
 * Compute exact mass-balanced Bulk Volume series for plotting and inspection.
 *
 * Prefers backend-persisted curves (`CBW`, `BVWE`, `BVH_RES`, `BVH_MOV`, `SXOT`, `SXO_TIER`)
 * when available, and degrades cleanly to client-side calculations on older wells
 * that already have `PHIT`/`PHIE`/`SWT`/`SWE` before Saturation is re-run.
 */
export function computeBulkVolumeSeries(input: {
	depths: readonly (number | null)[];
	phit: readonly (number | null)[];
	phie?: readonly (number | null)[];
	swt?: readonly (number | null)[];
	swe?: readonly (number | null)[];
	cbw?: readonly (number | null)[];
	bvwe?: readonly (number | null)[];
	bvhRes?: readonly (number | null)[];
	bvhMov?: readonly (number | null)[];
	sxot?: readonly (number | null)[];
	sxoTier?: readonly (number | null)[];
	sxoEst?: readonly (number | null)[];
	gasFlag?: readonly (number | null)[];
	oilFlag?: readonly (number | null)[];
	uncFlag?: readonly (number | null)[];
	hcFlag?: readonly (number | null)[];
	fluidType?: readonly (string | number | null | undefined)[];
	sourceRockFlag?: readonly (number | null)[];
	coalFlag?: readonly (number | null)[];
	vgas?: readonly (number | null)[];
	voil?: readonly (number | null)[];
	vunc?: readonly (number | null)[];
	swirr?: readonly (number | null)[];
	/** Active saturation basis for interpreting SWIRR ('total' vs 'effective'). */
	swirrBasis?: 'total' | 'effective';
	holeSections?: readonly HoleSectionMudLike[];
	headerMudType?: string | null;
	flushExponent?: number;
}): BulkVolumeSeries {
	const n = input.depths.length;
	const phitOut = new Array<number | null>(n).fill(null);
	const phieOut = new Array<number | null>(n).fill(null);
	const swtOut = new Array<number | null>(n).fill(null);
	const sxotOut = new Array<number | null>(n).fill(null);
	const cbwOut = new Array<number | null>(n).fill(null);
	const bvweOut = new Array<number | null>(n).fill(null);
	const bvwOut = new Array<number | null>(n).fill(null);
	const bvhcOut = new Array<number | null>(n).fill(null);
	const bvhResOut = new Array<number | null>(n).fill(null);
	const bvhMovOut = new Array<number | null>(n).fill(null);
	const bvwIrrOut = new Array<number | null>(n).fill(null);
	const bvwFreeOut = new Array<number | null>(n).fill(null);
	const phaseOut = new Array<BulkVolFluidPhase>(n).fill('water');
	const tierOut = new Array<number>(n).fill(2);

	const isObm = resolveObmMask(
		input.depths,
		input.sxoTier,
		input.holeSections ?? [],
		input.headerMudType
	);
	const cExp = Math.max(0.05, Math.min(0.5, input.flushExponent ?? 0.2));

	let hasValidData = false;
	let hasObm = false;
	let hasMeasuredRxo = false;
	let hasModeledSxo = false;
	let hasSxoEstFallback = false;
	let hasSwirr = false;

	for (let i = 0; i < n; i++) {
		const rawPhit = finite(input.phit[i]);
		if (rawPhit === null) continue;
		const phitV = clamp01(rawPhit);

		const rawPhie = finite(input.phie?.[i]);
		const phieV = rawPhie !== null ? Math.max(0, Math.min(phitV, rawPhie)) : phitV;

		let swtV = finite(input.swt?.[i]);
		const sweRaw = finite(input.swe?.[i]);
		if (swtV === null && sweRaw !== null) {
			const sweC = clamp01(sweRaw);
			swtV = phitV > 1e-6 ? clamp01(1 - (phieV * (1 - sweC)) / phitV) : 1;
		}
		if (swtV === null) continue;
		swtV = clamp01(swtV);

		hasValidData = true;
		phitOut[i] = phitV;
		phieOut[i] = rawPhie !== null ? phieV : null;
		swtOut[i] = swtV;

		const bvwV = clamp01(phitV * swtV);
		const bvhcV = Math.max(0, phitV - bvwV);

		// Prefer backend CBW/BVWE if present & mass-consistent, else derive directly
		const backendCbw = finite(input.cbw?.[i]);
		const cbwRaw = backendCbw !== null ? Math.max(0, Math.min(phitV, backendCbw)) : Math.max(0, phitV - phieV);
		const cbwV = Math.min(cbwRaw, bvwV);
		const bvweV = Math.max(0, bvwV - cbwV);

		cbwOut[i] = cbwV;
		bvweOut[i] = bvweV;
		bvwOut[i] = bvwV;
		bvhcOut[i] = bvhcV;

		// Optional SWIRR boundary (capillary-bound vs free effective water)
		const rawSwirr = finite(input.swirr?.[i]);
		if (rawSwirr !== null) {
			hasSwirr = true;
			const swiC = clamp01(rawSwirr);
			const irrRaw =
				input.swirrBasis === 'effective' ? cbwV + phieV * swiC : phitV * swiC;
			const bvwIrrV = Math.max(cbwV, Math.min(bvwV, irrRaw));
			bvwIrrOut[i] = bvwIrrV;
			bvwFreeOut[i] = Math.max(0, bvwV - bvwIrrV);
		}

		// Fluid phase classification for phase-colored HC bands.
		// Non-reservoir shales, coal seams, source rocks, and HC_FLAG === 0 intervals must NEVER
		// be painted as bright amber "Unconfirmed HC" pay in the Bulk Volumes track.
		const gFlag = finite(input.gasFlag?.[i]);
		const oFlag = finite(input.oilFlag?.[i]);
		const uFlag = finite(input.uncFlag?.[i]);
		const hFlag = finite(input.hcFlag?.[i]);
		const srFlag = finite(input.sourceRockFlag?.[i]);
		const cFlag = finite(input.coalFlag?.[i]);
		const ftRaw = input.fluidType?.[i];
		const ftUpper = typeof ftRaw === 'string' ? ftRaw.trim().toUpperCase() : '';
		const vGas = finite(input.vgas?.[i]) ?? 0;
		const vOil = finite(input.voil?.[i]) ?? 0;
		const vUnc = finite(input.vunc?.[i]) ?? 0;

		const isExplicitNonRes =
			ftUpper === 'NON_RESERVOIR' ||
			ftUpper === 'SHALE' ||
			ftUpper === 'COAL' ||
			cFlag === 1 ||
			(srFlag === 1 && hFlag !== 1);

		if (isExplicitNonRes) {
			phaseOut[i] = bvhcV > 1e-4 ? 'non_reservoir' : 'water';
		} else if (gFlag === 1) {
			phaseOut[i] = 'gas';
		} else if (oFlag === 1) {
			phaseOut[i] = 'oil';
		} else if (uFlag === 1) {
			phaseOut[i] = 'unconfirmed';
		} else if (hFlag === 0) {
			phaseOut[i] = bvhcV > 1e-4 ? 'non_reservoir' : 'water';
		} else if (bvhcV > 1e-4) {
			if (vGas > vOil && vGas > vUnc && vGas > 1e-4) phaseOut[i] = 'gas';
			else if (vOil > vUnc && vOil > 1e-4) phaseOut[i] = 'oil';
			else phaseOut[i] = 'unconfirmed';
		} else {
			phaseOut[i] = 'water';
		}

		// OBM / SBM: collapse Residual + Movable into Total HC (BVHC)
		if (isObm[i]) {
			hasObm = true;
			tierOut[i] = 0;
			sxotOut[i] = null;
			bvhResOut[i] = null;
			bvhMovOut[i] = null;
			continue;
		}

		// WBM: prefer backend SXOT / BVH_RES / BVH_MOV, else fallback SXO_EST -> Poupon Swe^c
		const backendSxot = finite(input.sxot?.[i]);
		const backendTier = finite(input.sxoTier?.[i]);
		const backendRes = finite(input.bvhRes?.[i]);
		const backendMov = finite(input.bvhMov?.[i]);

		let sxotV: number;
		let tierV: number;
		if (backendSxot !== null) {
			sxotV = Math.max(swtV, Math.min(1, backendSxot));
			tierV = backendTier === 1 ? 1 : 2;
		} else {
			const estSxo = finite(input.sxoEst?.[i]);
			if (estSxo !== null) {
				sxotV = Math.max(swtV, Math.min(1, estSxo));
				tierV = 3;
			} else {
				const sweCalc =
					sweRaw !== null
						? clamp01(sweRaw)
						: phieV > 1e-6
							? clamp01(1 - bvhcV / phieV)
							: 1;
				const sxoePoupon = phieV > 1e-6 ? Math.max(sweCalc, Math.min(1, Math.pow(sweCalc, cExp))) : 1;
				sxotV =
					phitV > 1e-6
						? Math.max(swtV, Math.min(1, 1 - (phieV * (1 - sxoePoupon)) / phitV))
						: 1;
				tierV = 2;
			}
		}

		sxotOut[i] = sxotV;
		tierOut[i] = tierV;
		if (tierV === 1) hasMeasuredRxo = true;
		else if (tierV === 3) hasSxoEstFallback = true;
		else hasModeledSxo = true;

		if (backendRes !== null && backendMov !== null && backendSxot !== null) {
			const resC = Math.max(0, Math.min(bvhcV, backendRes));
			bvhResOut[i] = resC;
			bvhMovOut[i] = Math.max(0, bvhcV - resC);
		} else {
			const resC = Math.max(0, Math.min(bvhcV, phitV * (1 - sxotV)));
			bvhResOut[i] = resC;
			bvhMovOut[i] = Math.max(0, bvhcV - resC);
		}
	}

	// Determine concise provenance label for track header footer
	let provenance: BulkVolProvenance = 'none';
	let provenanceLabel = '—';
	let provenanceTitle = 'No bulk volume data';

	if (hasValidData) {
		const modes =
			(hasObm ? 1 : 0) +
			(hasMeasuredRxo ? 1 : 0) +
			(hasModeledSxo ? 1 : 0) +
			(hasSxoEstFallback ? 1 : 0);
		if (hasObm && modes === 1) {
			provenance = 'obm';
			provenanceLabel = 'OBM';
			provenanceTitle =
				'Oil-/synthetic-based mud detected: Residual and Movable HC are collapsed into Total HC (BVHC) because OBM filtrate miscibly displaces mobile hydrocarbons.';
		} else if (hasMeasuredRxo && modes === 1) {
			provenance = 'rxo';
			provenanceLabel = 'Rxo';
			provenanceTitle =
				'Residual vs. Movable HC derived from measured flushed-zone resistivity (Rxo + downhole Rmf) using the active saturation model.';
		} else if (hasSxoEstFallback && modes === 1) {
			provenance = 'sxo_est';
			provenanceLabel = 'Sxo*';
			provenanceTitle =
				'Preview using porosity SXO_EST curve. Re-run Saturation for model-consistent flushed-zone Sxo.';
		} else if (hasModeledSxo && modes === 1) {
			provenance = 'poupon';
			provenanceLabel = `Sw^${cExp.toFixed(1)}`;
			provenanceTitle = `Residual vs. Movable HC estimated via empirical Poupon flushed-zone fallback (Sxo = Swe^${cExp.toFixed(2)}) because Rxo/Rmf is unavailable or in badhole.`;
		} else {
			provenance = 'mixed';
			const parts: string[] = [];
			if (hasMeasuredRxo) parts.push('Rxo');
			if (hasModeledSxo) parts.push(`Sw^${cExp.toFixed(1)}`);
			if (hasSxoEstFallback) parts.push('Sxo*');
			if (hasObm) parts.push('OBM');
			provenanceLabel = parts.join('+');
			provenanceTitle = `Mixed flushed-zone provenance across intervals (${parts.join(', ')}). OBM intervals collapse to Total HC.`;
		}
	}

	return {
		n,
		phit: phitOut,
		phie: phieOut,
		swt: swtOut,
		sxot: sxotOut,
		cbw: cbwOut,
		bvwe: bvweOut,
		bvw: bvwOut,
		bvhc: bvhcOut,
		bvhRes: bvhResOut,
		bvhMov: bvhMovOut,
		bvwIrr: bvwIrrOut,
		bvwFree: bvwFreeOut,
		phase: phaseOut,
		isObm,
		tier: tierOut,
		hasValidData,
		hasObm,
		hasMeasuredRxo,
		hasModeledSxo,
		hasSxoEstFallback,
		hasSwirr,
		provenance,
		provenanceLabel,
		provenanceTitle
	};
}

/**
 * Gap-pinched pair fill series identical in contract to LogTrackCanvas's buildPairPinchedFill,
 * ensuring Plotly 'tonextx' polygons never bleed diagonally across null or masked intervals.
 */
function buildPinchedPair(
	baseArr: readonly (number | null)[],
	topArr: readonly (number | null)[],
	depths: readonly (number | null)[],
	fallbackPinch = 0
): { y: number[]; baseX: number[]; topX: number[]; hasArea: boolean } {
	const y: number[] = [];
	const baseX: number[] = [];
	const topX: number[] = [];
	let hasArea = false;
	const n = Math.min(baseArr.length, topArr.length, depths.length);
	let lastPinch = fallbackPinch;

	const isValid = (idx: number) =>
		idx >= 0 &&
		idx < n &&
		depths[idx] !== null &&
		baseArr[idx] !== null &&
		topArr[idx] !== null &&
		Number.isFinite(depths[idx]!) &&
		Number.isFinite(baseArr[idx]!) &&
		Number.isFinite(topArr[idx]!);

	for (let i = 0; i < n; i++) {
		const d = depths[i];
		if (d === null || !Number.isFinite(d)) continue;
		if (isValid(i)) {
			const b = baseArr[i]!;
			const t = topArr[i]!;
			lastPinch = b;
			if (Math.abs(t - b) > 1e-6) hasArea = true;
			if (!isValid(i - 1)) {
				y.push(d);
				baseX.push(b);
				topX.push(b);
			}
			y.push(d);
			baseX.push(b);
			topX.push(t);
			if (!isValid(i + 1)) {
				y.push(d);
				baseX.push(b);
				topX.push(b);
			}
		} else {
			y.push(d);
			baseX.push(lastPinch);
			topX.push(lastPinch);
		}
	}

	return { y, baseX, topX, hasArea };
}

function pushFillBand(
	traces: any[],
	name: string,
	baseArr: readonly (number | null)[],
	topArr: readonly (number | null)[],
	depths: readonly (number | null)[],
	fillcolor: string,
	xaxis = 'x11',
	fillpattern?: Record<string, any>
) {
	const pinched = buildPinchedPair(baseArr, topArr, depths, 0);
	if (!pinched.hasArea) return;
	traces.push({
		type: 'scatter',
		mode: 'lines',
		name: `${name}_BASE`,
		x: pinched.baseX,
		y: pinched.y,
		xaxis,
		yaxis: 'y',
		line: { width: 0, color: 'rgba(0,0,0,0)' },
		hoverinfo: 'skip',
		showlegend: false
	});
	traces.push({
		type: 'scatter',
		mode: 'lines',
		name,
		x: pinched.topX,
		y: pinched.y,
		xaxis,
		yaxis: 'y',
		fill: 'tonextx',
		fillcolor,
		...(fillpattern ? { fillpattern } : {}),
		line: { width: 0, color: 'rgba(0,0,0,0)' },
		hoverinfo: 'skip',
		showlegend: false
	});
}

/**
 * Build Plotly traces for the rightmost Bulk Volumes track (xaxis11, 0 -> scaleMax v/v).
 * When `splitMovableResidual` is false (e.g., Sxo toggle OFF), WBM hydrocarbon bands
 * collapse cleanly to unified solid Total HC matching Track 8 and OBM intervals.
 */
export type BulkVolPaletteMode = 'standard' | 'colorblind';

const BULK_VOL_COLORBLIND_COLORS = {
	bvweFill: 'rgba(86, 180, 233, 0.28)',
	mov: {
		gas: 'rgba(213, 94, 0, 0.38)',
		oil: 'rgba(0, 158, 115, 0.78)',
		unconfirmed: 'rgba(204, 121, 167, 0.56)'
	},
	res: {
		gas: 'rgba(154, 52, 18, 0.36)',
		oil: 'rgba(0, 95, 70, 0.42)',
		unconfirmed: 'rgba(131, 24, 67, 0.36)'
	},
	obmHc: {
		gas: 'rgba(213, 94, 0, 0.34)',
		oil: 'rgba(0, 158, 115, 0.68)',
		unconfirmed: 'rgba(204, 121, 167, 0.42)'
	}
} as const;

const BULK_VOL_COLORBLIND_RES_PATTERNS = {
	gas: {
		shape: 'x' as const,
		fgcolor: '#7C2D12',
		bgcolor: 'rgba(213, 94, 0, 0.24)',
		size: 5,
		solidity: 0.44
	},
	oil: {
		shape: '/' as const,
		fgcolor: '#005F46',
		bgcolor: 'rgba(0, 158, 115, 0.24)',
		size: 5,
		solidity: 0.42
	},
	unconfirmed: {
		shape: '\\' as const,
		fgcolor: '#831843',
		bgcolor: 'rgba(204, 121, 167, 0.22)',
		size: 5,
		solidity: 0.42
	}
} as const;

const BULK_VOL_COLORBLIND_HC_PATTERNS = {
	gas: {
		shape: '.' as const,
		fgcolor: '#9A3412',
		bgcolor: 'rgba(213, 94, 0, 0.32)',
		size: 5,
		solidity: 0.48
	},
	oil: undefined,
	unconfirmed: {
		shape: '+' as const,
		fgcolor: '#831843',
		bgcolor: 'rgba(204, 121, 167, 0.28)',
		size: 6,
		solidity: 0.36
	}
} as const;

export function buildBulkVolumeTraces(
	series: BulkVolumeSeries,
	depths: readonly (number | null)[],
	opts?: { xaxis?: string; splitMovableResidual?: boolean; paletteMode?: BulkVolPaletteMode }
): any[] {
	if (!series.hasValidData) return [];
	const xaxis = opts?.xaxis ?? 'x11';
	const splitHc = opts?.splitMovableResidual ?? true;
	const isColorblind = opts?.paletteMode === 'colorblind';
	const n = Math.min(series.n, depths.length);
	const traces: any[] = [];

	// 1. Bound Water: 0 -> CBW
	const zeroBase = series.cbw.map((v) => (v !== null ? 0 : null));
	pushFillBand(traces, 'BV_CBW_FILL', zeroBase, series.cbw, depths, BULK_VOL_COLORS.cbwFill, xaxis);

	// 2. Effective Water: CBW -> BVW
	pushFillBand(
		traces,
		'BV_BVWE_FILL',
		series.cbw,
		series.bvw,
		depths,
		isColorblind ? BULK_VOL_COLORBLIND_COLORS.bvweFill : BULK_VOL_COLORS.bvweFill,
		xaxis
	);

	// 3. WBM Residual HC (hatched dark phase) & Movable HC (solid vivid phase),
	//    or unified Total HC when Sxo split is OFF or in OBM intervals
	const phases: readonly ('gas' | 'oil' | 'unconfirmed')[] = ['gas', 'oil', 'unconfirmed'];
	for (const ph of phases) {
		const resBase = new Array<number | null>(n).fill(null);
		const resTop = new Array<number | null>(n).fill(null);
		const movBase = new Array<number | null>(n).fill(null);
		const movTop = new Array<number | null>(n).fill(null);
		const obmBase = new Array<number | null>(n).fill(null);
		const obmTop = new Array<number | null>(n).fill(null);

		for (let i = 0; i < n; i++) {
			if (series.phase[i] !== ph) continue;
			const bvw = series.bvw[i];
			const phit = series.phit[i];
			if (bvw === null || phit === null || phit - bvw <= 1e-6) continue;

			if (!splitHc || series.isObm[i]) {
				obmBase[i] = bvw;
				obmTop[i] = phit;
			} else {
				const resV = series.bvhRes[i] ?? 0;
				const mid = Math.min(phit, bvw + resV);
				resBase[i] = bvw;
				resTop[i] = mid;
				movBase[i] = mid;
				movTop[i] = phit;
			}
		}

		pushFillBand(
			traces,
			`BV_RES_${ph.toUpperCase()}_FILL`,
			resBase,
			resTop,
			depths,
			isColorblind ? BULK_VOL_COLORBLIND_COLORS.res[ph] : BULK_VOL_COLORS.res[ph],
			xaxis,
			isColorblind ? BULK_VOL_COLORBLIND_RES_PATTERNS[ph] : BULK_VOL_RESIDUAL_PATTERNS[ph]
		);
		pushFillBand(
			traces,
			`BV_MOV_${ph.toUpperCase()}_FILL`,
			movBase,
			movTop,
			depths,
			isColorblind ? BULK_VOL_COLORBLIND_COLORS.mov[ph] : BULK_VOL_COLORS.mov[ph],
			xaxis,
			isColorblind ? BULK_VOL_COLORBLIND_HC_PATTERNS[ph] : undefined
		);
		pushFillBand(
			traces,
			`BV_OBM_${ph.toUpperCase()}_FILL`,
			obmBase,
			obmTop,
			depths,
			isColorblind ? BULK_VOL_COLORBLIND_COLORS.obmHc[ph] : BULK_VOL_COLORS.obmHc[ph],
			xaxis,
			isColorblind ? BULK_VOL_COLORBLIND_HC_PATTERNS[ph] : undefined
		);
	}

	// 3b. Non-reservoir / organic-shale apparent gap (muted neutral slate, no Res/Mov HC split)
	const nonResBase = new Array<number | null>(n).fill(null);
	const nonResTop = new Array<number | null>(n).fill(null);
	for (let i = 0; i < n; i++) {
		if (series.phase[i] !== 'non_reservoir') continue;
		const bvw = series.bvw[i];
		const phit = series.phit[i];
		if (bvw === null || phit === null || phit - bvw <= 1e-6) continue;
		nonResBase[i] = bvw;
		nonResTop[i] = phit;
	}
	pushFillBand(traces, 'BV_NON_RES_FILL', nonResBase, nonResTop, depths, BULK_VOL_COLORS.nonResFill, xaxis);

	// 4. Crisp boundary curves with hover precision
	// 4a. Capillary-bound water boundary (when SWIRR is present)
	if (series.hasSwirr && series.bvwIrr.some((v) => v !== null)) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'BVW_IRR',
			x: series.bvwIrr,
			y: depths,
			xaxis,
			yaxis: 'y',
			line: { color: BULK_VOL_COLORS.bvwIrrStroke, width: 1.0, dash: '2px,2px' },
			hovertemplate: 'BVW_IRR (Capillary): %{x:.3f} v/v<extra></extra>'
		});
	}

	// 4b. BVW (Bound + Effective Water boundary)
	traces.push({
		type: 'scatter',
		mode: 'lines',
		name: 'BVW_BV',
		x: series.bvw,
		y: depths,
		customdata: series.cbw.map((c, i) => [c ?? 0, series.bvwe[i] ?? 0]),
		xaxis,
		yaxis: 'y',
		line: { color: BULK_VOL_COLORS.bvwStroke, width: 1.0 },
		hovertemplate:
			'BVW: %{x:.3f} v/v (CBW %{customdata[0]:.3f} + Eff W %{customdata[1]:.3f})<extra></extra>'
	});

	// 4c. BVW + BVH_RES boundary in WBM (residual/movable split; suppressed when Sxo is OFF or in non-reservoir intervals)
	if (splitHc) {
		const bvwXoBoundary = series.bvw.map((bvw, i) => {
			if (
				series.isObm[i] ||
				series.phase[i] === 'non_reservoir' ||
				bvw === null ||
				series.bvhRes[i] === null ||
				series.phit[i] === null
			) {
				return null;
			}
			if ((series.bvhc[i] ?? 0) <= 1e-5) return null;
			return Math.min(series.phit[i]!, bvw + series.bvhRes[i]!);
		});
		if (bvwXoBoundary.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'BVH_SPLIT',
				x: bvwXoBoundary,
				y: depths,
				customdata: series.bvhRes.map((r, i) => [r ?? 0, series.bvhMov[i] ?? 0]),
				xaxis,
				yaxis: 'y',
				line: { color: BULK_VOL_COLORS.bvwXoStroke, width: 0.9, dash: '2px,2px' },
				hovertemplate:
					'HC Split — Residual: %{customdata[0]:.3f}, Movable: %{customdata[1]:.3f} v/v<extra></extra>'
			});
		}
	}

	// 4d. PHIT outer envelope
	traces.push({
		type: 'scatter',
		mode: 'lines',
		name: 'PHIT_BV',
		x: series.phit,
		y: depths,
		customdata: series.bvhc.map((hc, i) => [
			hc ?? 0,
			series.isObm[i] ? 'OBM Total HC' : series.phase[i].toUpperCase()
		]),
		xaxis,
		yaxis: 'y',
		line: { color: BULK_VOL_COLORS.phitStroke, width: 1.2 },
		hovertemplate: 'PHIT: %{x:.3f} v/v · Total HC: %{customdata[0]:.3f} (%{customdata[1]})<extra></extra>'
	});

	return traces;
}

/**
 * Look up exact Bulk Volume metrics at a sample index for the cursor inspection readout.
 */
export function lookupBulkVolumeAtIndex(
	series: BulkVolumeSeries,
	idx: number
): BulkVolumeCursorInfo | null {
	if (idx < 0 || idx >= series.n) return null;
	const phit = series.phit[idx];
	const cbw = series.cbw[idx];
	const bvwe = series.bvwe[idx];
	const bvw = series.bvw[idx];
	const bvhc = series.bvhc[idx];
	if (phit === null || cbw === null || bvwe === null || bvw === null || bvhc === null) {
		return null;
	}
	const isObm = series.isObm[idx];
	const bvhRes = isObm ? null : series.bvhRes[idx];
	const bvhMov = isObm ? null : series.bvhMov[idx];
	const sxot = isObm ? null : series.sxot[idx];
	const swt = series.swt[idx];
	const mhi =
		!isObm && swt !== null && sxot !== null && sxot > 1e-4 ? Math.min(1, swt / sxot) : null;
	const movablePct =
		!isObm && bvhMov !== null && bvhc > 1e-5
			? Math.max(0, Math.min(100, (bvhMov / bvhc) * 100))
			: null;

	return {
		phit,
		phie: series.phie[idx],
		cbw,
		bvwe,
		bvw,
		bvhc,
		bvhRes,
		bvhMov,
		bvwIrr: series.bvwIrr[idx],
		bvwFree: series.bvwFree[idx],
		sxot,
		mhi,
		movablePct,
		phase: series.phase[idx],
		isObm,
		tier: series.tier[idx]
	};
}
