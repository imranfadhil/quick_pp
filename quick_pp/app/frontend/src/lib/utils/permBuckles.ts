/**
 * Pure petrophysical Buckles & Swirr analysis helper for Step 5 (Permeability).
 *
 * Evaluates BVW = phi * Sw (preferring effective PHIE * SWE in shaly sands to avoid
 * clay-bound water inflation), tests whether clean pay collapses onto an irreducible
 * Buckles hyperbola vs. a capillary transition zone / multi-facies scatter or
 * water-bearing interval, builds binned SWIRR(phi) loci when a SWIRR/SWI curve exists,
 * and summarizes lassoed clusters.
 *
 * Pure TypeScript (no Svelte runes / `$lib` aliases) so it can be unit-tested directly
 * under `node:test`.
 */

export type PermBucklesBasis = 'effective' | 'total';
export type PermBucklesQcStatus =
	| 'irreducible'
	| 'transition_or_multifacies'
	| 'water_bearing'
	| 'insufficient_data';

export interface PermBucklesPoint {
	/** Global depth-row index in wellData.curves. */
	idx: number;
	depth: number;
	phi: number;
	sw: number;
	bvw: number;
	swirr: number | null;
	vsh: number | null;
	zone: string;
	isCleanPay: boolean;
}

export interface SwirrLocusPoint {
	phi: number;
	swi: number;
	bvwIrr: number;
	count: number;
}

export interface PermBucklesAnalysis {
	basisUsed: PermBucklesBasis;
	phiCurveLabel: 'PHIE' | 'PHIT';
	swCurveLabel: 'SWE' | 'SWT';
	hasSwData: boolean;
	hasSwirrCurve: boolean;
	points: PermBucklesPoint[];
	cleanPayCount: number;
	cleanReservoirCount: number;
	swMaxUsed: number;
	depthAxisUsed: 'TVDSS' | 'TVD' | 'MD';
	p15Bvw: number | null;
	medianBvw: number | null;
	q25Bvw: number | null;
	q75Bvw: number | null;
	iqrOverMedian: number | null;
	/** Pearson correlation between vertical depth (TVDSS/TVD/MD) and BVW on clean pay (> 0.55 flags transition-zone trend). */
	depthBvwCorr: number | null;
	qcStatus: PermBucklesQcStatus;
	qcLabel: string;
	qcDetail: string;
	swirrLocus: SwirrLocusPoint[];
	medianSwirrBvw: number | null;
}

export interface PermBucklesInput {
	depths: readonly number[];
	tvdss?: readonly number[];
	tvd?: readonly number[];
	visibleIndices?: readonly number[];
	phit?: readonly number[];
	phie?: readonly number[];
	swt?: readonly number[];
	swe?: readonly number[];
	sw?: readonly number[];
	swirr?: readonly number[];
	vshale?: readonly number[];
	coalFlag?: readonly number[];
	vcoal?: readonly number[];
	badhole?: readonly number[];
	zones?: readonly (string | null | undefined)[];
	/** Preferred basis; defaults to 'effective' when PHIE & SWE exist, else 'total'. */
	basis?: PermBucklesBasis | 'auto';
	phiMin?: number;
	vshMax?: number;
	swMax?: number;
}

export interface SelectedBucklesSummary {
	count: number;
	medianBvw: number;
	p15Bvw: number;
	meanPhi: number;
	meanSw: number;
}

function isFiniteNum(v: unknown): v is number {
	return typeof v === 'number' && Number.isFinite(v);
}

function quantile(sorted: readonly number[], q: number): number {
	if (sorted.length === 0) return NaN;
	if (sorted.length === 1) return sorted[0];
	const pos = Math.max(0, Math.min(sorted.length - 1, q * (sorted.length - 1)));
	const lo = Math.floor(pos);
	const hi = Math.ceil(pos);
	return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function pearsonR(xs: readonly number[], ys: readonly number[]): number | null {
	const n = xs.length;
	if (n < 5 || ys.length !== n) return null;
	let mx = 0;
	let my = 0;
	for (let i = 0; i < n; i++) {
		mx += xs[i];
		my += ys[i];
	}
	mx /= n;
	my /= n;
	let num = 0;
	let dx2 = 0;
	let dy2 = 0;
	for (let i = 0; i < n; i++) {
		const dx = xs[i] - mx;
		const dy = ys[i] - my;
		num += dx * dy;
		dx2 += dx * dx;
		dy2 += dy * dy;
	}
	const denom = Math.sqrt(dx2 * dy2);
	if (denom <= 1e-12) return null;
	return Math.max(-1, Math.min(1, num / denom));
}

function hasPositiveFinite(arr: readonly number[] | undefined): boolean {
	return Boolean(arr && arr.some((v) => isFiniteNum(v) && v > 0));
}

export function normalizeSwirrArray(arr: readonly number[] | undefined): (number | null)[] | null {
	if (!arr || arr.length === 0) return null;
	const positives: number[] = [];
	for (const v of arr) {
		if (isFiniteNum(v) && v > 0) positives.push(v);
	}
	if (positives.length === 0) return null;
	positives.sort((a, b) => a - b);
	const p98 = quantile(positives, 0.98);
	const scale = p98 > 1.5 ? 0.01 : 1.0;
	return arr.map((v) => {
		if (!isFiniteNum(v) || v <= 0) return null;
		return Math.max(0.01, Math.min(1.0, v * scale));
	});
}

export function computePermBucklesAnalysis(input: PermBucklesInput): PermBucklesAnalysis {
	const n = input.depths.length;
	const indices =
		input.visibleIndices && input.visibleIndices.length > 0
			? input.visibleIndices
			: Array.from({ length: n }, (_, i) => i);

	const hasPhie = hasPositiveFinite(input.phie);
	const hasSwe = hasPositiveFinite(input.swe);
	const hasPhit = hasPositiveFinite(input.phit);
	const hasSwt = hasPositiveFinite(input.swt) || hasPositiveFinite(input.sw);

	let basisUsed: PermBucklesBasis;
	if (input.basis === 'effective') {
		basisUsed = hasPhie ? 'effective' : 'total';
	} else if (input.basis === 'total') {
		basisUsed = hasPhit ? 'total' : 'effective';
	} else {
		// Auto: prefer effective PHIE*SWE when both exist so clay-bound water does not inflate BVW
		basisUsed = hasPhie && (hasSwe || !hasSwt) ? 'effective' : 'total';
	}

	const phiArr = basisUsed === 'effective' ? (input.phie ?? input.phit ?? []) : (input.phit ?? input.phie ?? []);
	const swArr =
		basisUsed === 'effective'
			? (hasSwe ? input.swe! : input.swt ?? input.sw ?? [])
			: (hasSwt ? (input.swt ?? input.sw!) : input.swe ?? []);
	const phiCurveLabel: 'PHIE' | 'PHIT' = basisUsed === 'effective' && hasPhie ? 'PHIE' : 'PHIT';
	const swCurveLabel: 'SWE' | 'SWT' = basisUsed === 'effective' && hasSwe ? 'SWE' : 'SWT';

	const normSwirr = normalizeSwirrArray(input.swirr);
	const hasSwirrCurve = normSwirr !== null;

	const phiMin = input.phiMin ?? 0.05;
	const vshMax = input.vshMax ?? 0.4;
	const swMax = input.swMax ?? 0.65;

	const hasTvdss = Boolean(input.tvdss && input.tvdss.some((v) => isFiniteNum(v)));
	const hasTvd = Boolean(input.tvd && input.tvd.some((v) => isFiniteNum(v)));
	const depthAxisUsed: 'TVDSS' | 'TVD' | 'MD' = hasTvdss ? 'TVDSS' : hasTvd ? 'TVD' : 'MD';
	const verticalArr = hasTvdss ? input.tvdss! : hasTvd ? input.tvd! : input.depths;

	const points: PermBucklesPoint[] = [];
	const cleanPayBvw: number[] = [];
	const cleanPayDepths: number[] = [];
	let cleanReservoirCount = 0;
	const swirrBins = new Map<number, { phi: number[]; swi: number[] }>();
	const swirrBvwAll: number[] = [];

	for (const i of indices) {
		const d = input.depths[i];
		if (!isFiniteNum(d)) continue;
		const isCoal =
			(isFiniteNum(input.coalFlag?.[i]) && input.coalFlag![i] >= 0.5) ||
			(isFiniteNum(input.vcoal?.[i]) && input.vcoal![i] >= 0.5);
		const isBh = isFiniteNum(input.badhole?.[i]) && input.badhole![i] >= 0.5;
		if (isCoal || isBh) continue;

		const phi = phiArr[i];
		if (!isFiniteNum(phi) || phi <= 0.005 || phi >= 0.65) continue;

		const swi = normSwirr ? normSwirr[i] : null;
		if (swi !== null) {
			swirrBvwAll.push(phi * swi);
			const bKey = Math.floor(phi / 0.02);
			let bucket = swirrBins.get(bKey);
			if (!bucket) {
				bucket = { phi: [], swi: [] };
				swirrBins.set(bKey, bucket);
			}
			bucket.phi.push(phi);
			bucket.swi.push(swi);
		}

		const swRaw = swArr[i];
		if (!isFiniteNum(swRaw) || swRaw <= 0 || swRaw > 1.05) continue;
		const sw = Math.max(0.01, Math.min(1.0, swRaw));
		const vsh = isFiniteNum(input.vshale?.[i]) ? input.vshale![i] : null;
		const bvw = phi * sw;
		const isCleanRes = phi >= phiMin && (vsh === null || vsh <= vshMax);
		if (isCleanRes) cleanReservoirCount++;
		const isCleanPay = isCleanRes && sw <= swMax;
		const rawZone = input.zones?.[i];
		const zone = typeof rawZone === 'string' && rawZone.trim() ? rawZone.trim() : 'Well';

		points.push({
			idx: i,
			depth: d,
			phi,
			sw,
			bvw,
			swirr: swi,
			vsh,
			zone,
			isCleanPay
		});

		if (isCleanPay) {
			cleanPayBvw.push(bvw);
			const zVert = verticalArr[i];
			cleanPayDepths.push(isFiniteNum(zVert) ? zVert : d);
		}
	}

	const swirrLocus: SwirrLocusPoint[] = [];
	for (const b of swirrBins.values()) {
		if (b.swi.length < 2) continue;
		const pSorted = [...b.phi].sort((a, c) => a - c);
		const sSorted = [...b.swi].sort((a, c) => a - c);
		const medPhi = quantile(pSorted, 0.5);
		const medSwi = quantile(sSorted, 0.5);
		swirrLocus.push({
			phi: medPhi,
			swi: medSwi,
			bvwIrr: medPhi * medSwi,
			count: b.swi.length
		});
	}
	swirrLocus.sort((a, b) => a.phi - b.phi);

	swirrBvwAll.sort((a, b) => a - b);
	const medianSwirrBvw = swirrBvwAll.length >= 2 ? quantile(swirrBvwAll, 0.5) : null;

	const hasSwData = points.length > 0;
	const cleanPayCount = cleanPayBvw.length;

	let p15Bvw: number | null = null;
	let medianBvw: number | null = null;
	let q25Bvw: number | null = null;
	let q75Bvw: number | null = null;
	let iqrOverMedian: number | null = null;
	let depthBvwCorr: number | null = null;
	let qcStatus: PermBucklesQcStatus = 'insufficient_data';
	let qcLabel = 'No Saturation Data';
	let qcDetail =
		'Run Step 4 Saturation (SWT/SWE) to overlay log (φ, Sw) points and check Buckles irreducibility.';

	if (cleanPayCount >= 3) {
		const sorted = [...cleanPayBvw].sort((a, b) => a - b);
		p15Bvw = Number(quantile(sorted, 0.15).toFixed(4));
		q25Bvw = Number(quantile(sorted, 0.25).toFixed(4));
		medianBvw = Number(quantile(sorted, 0.5).toFixed(4));
		q75Bvw = Number(quantile(sorted, 0.75).toFixed(4));
		iqrOverMedian =
			medianBvw > 1e-5 ? Number(((q75Bvw - q25Bvw) / medianBvw).toFixed(3)) : null;
		const rDepth = pearsonR(cleanPayDepths, cleanPayBvw);
		depthBvwCorr = rDepth !== null ? Number(rDepth.toFixed(3)) : null;

		const tightSpread = iqrOverMedian !== null && iqrOverMedian <= 0.32;
		const strongTransitionTrend = depthBvwCorr !== null && depthBvwCorr >= 0.55;

		if (tightSpread && !strongTransitionTrend) {
			qcStatus = 'irreducible';
			qcLabel = 'Irreducible Hyperbola';
			qcDetail = `Clean pay (${cleanPayCount} pts, Sw ≤ ${swMax.toFixed(2)}) clusters tightly (IQR/Med = ${iqrOverMedian?.toFixed(2)}); Buckles BVW_irr ≈ ${p15Bvw.toFixed(3)}–${medianBvw.toFixed(3)} v/v is well constrained.`;
		} else {
			qcStatus = 'transition_or_multifacies';
			qcLabel = strongTransitionTrend
				? 'Transition-Zone Trend'
				: 'Multi-Facies / Transition Scatter';
			const reasons: string[] = [];
			if (!tightSpread && iqrOverMedian !== null) {
				reasons.push(`wide BVW spread (IQR/Med = ${iqrOverMedian.toFixed(2)} > 0.32)`);
			}
			if (strongTransitionTrend && depthBvwCorr !== null) {
				reasons.push(`BVW rises downward vs ${depthAxisUsed} (r = +${depthBvwCorr.toFixed(2)})`);
			}
			qcDetail = `${reasons.join('; ')}. Prefer P15 lower envelope (${p15Bvw.toFixed(3)}), lasso the clean high-column irreducible cluster, or filter by zone.`;
		}
	} else if (hasSwData && cleanReservoirCount >= 3) {
		qcStatus = 'water_bearing';
		qcLabel = 'Water-Bearing (No Pay)';
		qcDetail = `${cleanReservoirCount} clean reservoir pts exist, but only ${cleanPayCount} have Sw ≤ ${swMax.toFixed(2)}. Buckles cannot extract Swirr from wet zones — enter an analog BVW_irr, use a SCAL preset / NMR SWIRR curve, or switch to Choo.`;
	} else if (hasSwData) {
		qcStatus = 'insufficient_data';
		qcLabel = 'Few Clean Pay Samples';
		qcDetail = `Only ${cleanPayCount} clean pay point(s) meet φ ≥ ${phiMin}, Sw ≤ ${swMax.toFixed(2)}, Vsh ≤ ${vshMax}. Widen filter or lasso points manually.`;
	}

	return {
		basisUsed,
		phiCurveLabel,
		swCurveLabel,
		hasSwData,
		hasSwirrCurve,
		points,
		cleanPayCount,
		cleanReservoirCount,
		swMaxUsed: swMax,
		depthAxisUsed,
		p15Bvw,
		medianBvw,
		q25Bvw,
		q75Bvw,
		iqrOverMedian,
		depthBvwCorr,
		qcStatus,
		qcLabel,
		qcDetail,
		swirrLocus,
		medianSwirrBvw
	};
}

export function summarizeSelectedBucklesPoints(
	points: readonly PermBucklesPoint[],
	selectedIndices: readonly number[]
): SelectedBucklesSummary | null {
	const bvws: number[] = [];
	let sumPhi = 0;
	let sumSw = 0;
	for (const i of selectedIndices) {
		const pt = points[i];
		if (!pt) continue;
		bvws.push(pt.bvw);
		sumPhi += pt.phi;
		sumSw += pt.sw;
	}
	if (bvws.length === 0) return null;
	const sorted = [...bvws].sort((a, b) => a - b);
	return {
		count: bvws.length,
		medianBvw: Number(quantile(sorted, 0.5).toFixed(4)),
		p15Bvw: Number(quantile(sorted, 0.15).toFixed(4)),
		meanPhi: Number((sumPhi / bvws.length).toFixed(4)),
		meanSw: Number((sumSw / bvws.length).toFixed(4))
	};
}

export function bucklesHyperbolaCurve(
	bvw: number,
	phiMax: number = 0.45
): { sw: number[]; phi: number[] } {
	const swOut: number[] = [];
	const phiOut: number[] = [];
	if (!Number.isFinite(bvw) || bvw <= 0) return { sw: swOut, phi: phiOut };
	for (let k = 2; k <= 100; k++) {
		const sw = k / 100;
		const phi = bvw / sw;
		if (phi <= phiMax) {
			swOut.push(sw);
			phiOut.push(phi);
		}
	}
	return { sw: swOut, phi: phiOut };
}
