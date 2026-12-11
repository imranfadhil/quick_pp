import { depthFromMeters, type DepthUnit } from './depthUnits.ts';

export interface CoreTiePoint {
	coreDepth: number;
	logDepth: number;
}

export type CoreShiftMode = 'affine' | 'tie-points';
export type CoreShiftScope = 'all' | 'active-zone';
export type TieSegmentSeverity = 'ok' | 'warn' | 'bad';

export interface TieSegmentAnalysis {
	fromIdx: number;
	toIdx: number;
	coreSpan: number;
	logSpan: number;
	stretchFactor: number | null;
	stretchPct: number | null;
	inverted: boolean;
	duplicateCore: boolean;
	severity: TieSegmentSeverity;
	warning: string | null;
}

export interface CoreRunInterval {
	runIndex: number;
	label: string;
	topRawDepth: number;
	bottomRawDepth: number;
	plugCount: number;
}

export interface CoreShiftTransformParams {
	mode: CoreShiftMode;
	delta: number;
	stretch: number;
	pivot: number;
	tiePoints: CoreTiePoint[];
}

export interface LagCorrelogramPoint {
	lagM: number;
	score: number;
	rmsePoro: number | null;
	rmsePermLog: number | null;
	cccPoro: number | null;
	count: number;
}

/**
 * Filter valid finite tie-points and return them sorted ascending by `coreDepth`.
 */
export function normalizeTiePoints(tiePoints: readonly CoreTiePoint[]): CoreTiePoint[] {
	return tiePoints
		.filter((p) => Number.isFinite(p.coreDepth) && Number.isFinite(p.logDepth))
		.map((p) => ({
			coreDepth: Number(p.coreDepth.toFixed(4)),
			logDepth: Number(p.logDepth.toFixed(4))
		}))
		.sort((a, b) => a.coreDepth - b.coreDepth);
}

/**
 * Forward mapping: raw driller's core depth (m) -> shifted log depth (m).
 */
export function evaluateCoreDepthShift(
	rawDepth: number,
	params: CoreShiftTransformParams
): number {
	if (!Number.isFinite(rawDepth)) return rawDepth;
	if (params.mode === 'tie-points') {
		const pts = normalizeTiePoints(params.tiePoints);
		if (pts.length === 0) return rawDepth;
		if (pts.length === 1) {
			return rawDepth + (pts[0].logDepth - pts[0].coreDepth);
		}
		if (rawDepth <= pts[0].coreDepth) {
			return rawDepth + (pts[0].logDepth - pts[0].coreDepth);
		}
		const last = pts[pts.length - 1];
		if (rawDepth >= last.coreDepth) {
			return rawDepth + (last.logDepth - last.coreDepth);
		}
		for (let i = 0; i < pts.length - 1; i++) {
			const p0 = pts[i];
			const p1 = pts[i + 1];
			if (rawDepth >= p0.coreDepth && rawDepth <= p1.coreDepth) {
				const span = p1.coreDepth - p0.coreDepth;
				if (Math.abs(span) < 1e-9) return p0.logDepth;
				return p0.logDepth + ((rawDepth - p0.coreDepth) / span) * (p1.logDepth - p0.logDepth);
			}
		}
		return rawDepth;
	}

	const stretch = Number.isFinite(params.stretch) && params.stretch > 0 ? params.stretch : 1.0;
	const delta = Number.isFinite(params.delta) ? params.delta : 0;
	const pivot = Number.isFinite(params.pivot) ? params.pivot : 0;
	return pivot + (rawDepth - pivot) * stretch + delta;
}

/**
 * Inverse mapping: displayed (shifted) log depth (m) -> original unshifted raw core depth (m).
 * Used when a user clicks an already-shifted feature on the well plot to seed a new tie-point.
 */
export function invertCoreDepthShift(
	displayedDepth: number,
	params: CoreShiftTransformParams
): number {
	if (!Number.isFinite(displayedDepth)) return displayedDepth;
	if (params.mode === 'tie-points') {
		const pts = normalizeTiePoints(params.tiePoints);
		if (pts.length === 0) return displayedDepth;
		if (pts.length === 1) {
			return displayedDepth - (pts[0].logDepth - pts[0].coreDepth);
		}
		// Check monotonic segments first; handle outside bounds via constant endpoint shift
		if (displayedDepth <= pts[0].logDepth) {
			return displayedDepth - (pts[0].logDepth - pts[0].coreDepth);
		}
		const last = pts[pts.length - 1];
		if (displayedDepth >= last.logDepth) {
			return displayedDepth - (last.logDepth - last.coreDepth);
		}
		for (let i = 0; i < pts.length - 1; i++) {
			const p0 = pts[i];
			const p1 = pts[i + 1];
			const lo = Math.min(p0.logDepth, p1.logDepth);
			const hi = Math.max(p0.logDepth, p1.logDepth);
			if (displayedDepth >= lo && displayedDepth <= hi) {
				const logSpan = p1.logDepth - p0.logDepth;
				if (Math.abs(logSpan) < 1e-9) return p0.coreDepth;
				return (
					p0.coreDepth +
					((displayedDepth - p0.logDepth) / logSpan) * (p1.coreDepth - p0.coreDepth)
				);
			}
		}
		// Fallback if non-monotonic gap: nearest tie shift
		let bestIdx = 0;
		let bestDist = Infinity;
		for (let i = 0; i < pts.length; i++) {
			const d = Math.abs(pts[i].logDepth - displayedDepth);
			if (d < bestDist) {
				bestDist = d;
				bestIdx = i;
			}
		}
		return displayedDepth - (pts[bestIdx].logDepth - pts[bestIdx].coreDepth);
	}

	const stretch = Number.isFinite(params.stretch) && Math.abs(params.stretch) > 1e-6 ? params.stretch : 1.0;
	const delta = Number.isFinite(params.delta) ? params.delta : 0;
	const pivot = Number.isFinite(params.pivot) ? params.pivot : 0;
	return pivot + (displayedDepth - pivot - delta) / stretch;
}

/**
 * Analyze consecutive tie-point segments for local stretch/compression and depth inversions.
 * Expects tie-points in display order (assumed sorted by coreDepth, though also guards unsorted inputs).
 */
export function analyzeTiePointSegments(tiePoints: readonly CoreTiePoint[]): TieSegmentAnalysis[] {
	const out: TieSegmentAnalysis[] = [];
	if (tiePoints.length < 2) return out;

	for (let i = 0; i < tiePoints.length - 1; i++) {
		const p0 = tiePoints[i];
		const p1 = tiePoints[i + 1];
		const coreSpan = p1.coreDepth - p0.coreDepth;
		const logSpan = p1.logDepth - p0.logDepth;
		const duplicateCore = Math.abs(coreSpan) < 1e-4;
		const inverted = coreSpan < -1e-4 || logSpan <= 1e-4;

		let stretchFactor: number | null = null;
		let stretchPct: number | null = null;
		if (!duplicateCore && coreSpan > 1e-4) {
			stretchFactor = logSpan / coreSpan;
			stretchPct = (stretchFactor - 1.0) * 100;
		}

		let severity: TieSegmentSeverity = 'ok';
		let warning: string | null = null;

		if (duplicateCore) {
			severity = 'bad';
			warning = `Tie #${i + 1} and #${i + 2} have identical core depth.`;
		} else if (coreSpan < -1e-4) {
			severity = 'bad';
			warning = `Tie #${i + 2} core depth is shallower than #${i + 1} (unsorted).`;
		} else if (inverted) {
			severity = 'bad';
			warning = `Depth inversion between Tie #${i + 1} and #${i + 2} (log depth decreases).`;
		} else if (stretchPct !== null && Math.abs(stretchPct) > 12) {
			severity = 'bad';
			warning = `Extreme stretch (${stretchPct >= 0 ? '+' : ''}${stretchPct.toFixed(1)}%) between Tie #${i + 1} and #${i + 2} — check for missing core recovery or barrel break.`;
		} else if (stretchPct !== null && Math.abs(stretchPct) > 5) {
			severity = 'warn';
			warning = `Elevated stretch (${stretchPct >= 0 ? '+' : ''}${stretchPct.toFixed(1)}%) between Tie #${i + 1} and #${i + 2}.`;
		}

		out.push({
			fromIdx: i,
			toIdx: i + 1,
			coreSpan,
			logSpan,
			stretchFactor,
			stretchPct,
			inverted,
			duplicateCore,
			severity,
			warning
		});
	}
	return out;
}

/**
 * Group core plugs into contiguous core runs / barrels.
 * Prefers explicit core run metadata (`core_number` / `core_no` / `barrel` / `run`) when present on plugs,
 * otherwise splits whenever consecutive raw plug depths exceed `gapThresholdM` (default 3.0 m ≈ 10 ft).
 */
export function detectCoreRuns(
	plugs: ReadonlyArray<{ raw_depth: number; extra?: Record<string, any> }>,
	gapThresholdM: number = 3.0
): CoreRunInterval[] {
	const valid = plugs
		.filter((p) => Number.isFinite(p.raw_depth))
		.map((p) => {
			const ex = p.extra ?? {};
			const rawRun = ex.core_number ?? ex.core_no ?? ex.CORE_NO ?? ex.barrel ?? ex.core_run;
			const runKey =
				rawRun !== undefined && rawRun !== null && String(rawRun).trim() !== ''
					? String(rawRun).trim()
					: null;
			return { raw_depth: p.raw_depth, runKey };
		})
		.sort((a, b) => a.raw_depth - b.raw_depth);

	if (valid.length === 0) return [];

	const hasExplicitRuns = valid.some((v) => v.runKey !== null);
	const groups: Array<{ label: string; depths: number[] }> = [];

	if (hasExplicitRuns) {
		const byKey = new Map<string, number[]>();
		for (const item of valid) {
			const key = item.runKey ?? 'Unassigned';
			const arr = byKey.get(key) ?? [];
			arr.push(item.raw_depth);
			byKey.set(key, arr);
		}
		for (const [key, depths] of byKey.entries()) {
			depths.sort((a, b) => a - b);
			groups.push({ label: /^core/i.test(key) ? key : `Core ${key}`, depths });
		}
		groups.sort((a, b) => a.depths[0] - b.depths[0]);
	} else {
		let cur: number[] = [valid[0].raw_depth];
		for (let i = 1; i < valid.length; i++) {
			if (valid[i].raw_depth - valid[i - 1].raw_depth > gapThresholdM) {
				groups.push({ label: `Run ${groups.length + 1}`, depths: cur });
				cur = [valid[i].raw_depth];
			} else {
				cur.push(valid[i].raw_depth);
			}
		}
		groups.push({ label: `Run ${groups.length + 1}`, depths: cur });
	}

	return groups.map((g, idx) => ({
		runIndex: idx + 1,
		label: g.label,
		topRawDepth: Number(g.depths[0].toFixed(3)),
		bottomRawDepth: Number(g.depths[g.depths.length - 1].toFixed(3)),
		plugCount: g.depths.length
	}));
}

/**
 * Format a compact, unit-aware shift summary badge for InspectorScal / CoreDepthShiftPanel.
 */
export function summarizeCoreShift(opts: {
	mode: CoreShiftMode;
	deltaM: number;
	stretchFactor: number;
	tiePoints: readonly CoreTiePoint[];
	unit: DepthUnit;
}): { shortBadge: string; savedBadge: string; meanShiftM: number } {
	const { mode, deltaM, stretchFactor, tiePoints, unit } = opts;
	const fmtShift = (m: number): string => {
		const v = depthFromMeters(m, unit);
		const sign = v >= 0 ? '+' : '';
		return `${sign}${v.toFixed(Math.abs(v) >= 100 ? 1 : 2)}${unit}`;
	};

	if (mode === 'tie-points' && tiePoints.length > 0) {
		const valid = normalizeTiePoints(tiePoints);
		if (valid.length > 0) {
			const shiftsM = valid.map((p) => p.logDepth - p.coreDepth);
			const minM = Math.min(...shiftsM);
			const maxM = Math.max(...shiftsM);
			const meanM = shiftsM.reduce((a, b) => a + b, 0) / shiftsM.length;
			const rangeStr =
				Math.abs(maxM - minM) < 0.02
					? fmtShift(meanM)
					: `${fmtShift(minM)}..${fmtShift(maxM)}`;
			return {
				shortBadge: `${valid.length} TIE${valid.length === 1 ? '' : 'S'} • ${rangeStr}`,
				savedBadge: `Saved (${valid.length} ties, avg ${fmtShift(meanM)})`,
				meanShiftM: meanM
			};
		}
	}

	const stretchNote =
		Math.abs(stretchFactor - 1.0) > 1e-3 ? ` • ${stretchFactor.toFixed(3)}×` : '';
	return {
		shortBadge: `SHIFT ${fmtShift(deltaM)}${stretchNote}`,
		savedBadge: `Saved (${fmtShift(deltaM)}${stretchNote})`,
		meanShiftM: deltaM
	};
}

/**
 * Compute a 1D lag scan (depth shift vs composite error & correlation) for the sparkline
 * in Shift & Stretch mode so users can visually spot the true shift peak and cycle skips.
 */
export function computeLagCorrelogram(opts: {
	plugs: ReadonlyArray<{ raw_depth: number; porosity: number | null; permeability: number | null }>;
	dept: readonly number[];
	poroArr: readonly number[];
	permArr: readonly number[];
	target: 'poro' | 'perm' | 'combined';
	maxShiftM: number;
	stepM?: number;
	stretch?: number;
	pivot?: number;
}): LagCorrelogramPoint[] {
	const { plugs, dept, poroArr, permArr, target, maxShiftM } = opts;
	if (plugs.length === 0 || dept.length < 2 || maxShiftM <= 0) return [];
	const stepM = opts.stepM ?? Math.max(0.15, Number(((maxShiftM * 2) / 60).toFixed(3)));
	const stretch = opts.stretch ?? 1.0;
	const pivot = opts.pivot ?? plugs[0].raw_depth;

	const sampleLog = (arr: readonly number[], d: number, isLog10: boolean): number | null => {
		if (arr.length !== dept.length || d < dept[0] || d > dept[dept.length - 1]) return null;
		let lo = 0;
		let hi = dept.length - 1;
		while (lo < hi - 1) {
			const mid = (lo + hi) >> 1;
			if (dept[mid] <= d) lo = mid;
			else hi = mid;
		}
		const v0 = arr[lo];
		const v1 = arr[hi];
		if (!Number.isFinite(v0) || !Number.isFinite(v1)) return null;
		if (isLog10 && (v0 <= 0 || v1 <= 0)) return null;
		const span = dept[hi] - dept[lo];
		const t = Math.abs(span) < 1e-9 ? 0 : (d - dept[lo]) / span;
		if (isLog10) return Math.log10(v0) + t * (Math.log10(v1) - Math.log10(v0));
		return v0 + t * (v1 - v0);
	};

	const points: LagCorrelogramPoint[] = [];
	const minRequired = Math.max(1, Math.floor(plugs.length * 0.35));

	for (let lag = -maxShiftM; lag <= maxShiftM + 1e-6; lag += stepM) {
		const lagM = Number(lag.toFixed(3));
		let poroSq = 0;
		let poroN = 0;
		let sumX = 0;
		let sumY = 0;
		let sumX2 = 0;
		let sumY2 = 0;
		let sumXY = 0;
		let permSq = 0;
		let permN = 0;

		for (const p of plugs) {
			const sd = pivot + (p.raw_depth - pivot) * stretch + lagM;
			if (p.porosity !== null && poroArr.length === dept.length) {
				const lv = sampleLog(poroArr, sd, false);
				if (lv !== null) {
					const diff = lv - p.porosity;
					poroSq += diff * diff;
					poroN++;
					sumX += p.porosity;
					sumY += lv;
					sumX2 += p.porosity * p.porosity;
					sumY2 += lv * lv;
					sumXY += p.porosity * lv;
				}
			}
			if (p.permeability !== null && p.permeability > 0 && permArr.length === dept.length) {
				const lk = sampleLog(permArr, sd, true);
				if (lk !== null) {
					const diff = lk - Math.log10(p.permeability);
					permSq += diff * diff;
					permN++;
				}
			}
		}

		const rmsePoro = poroN >= minRequired ? Math.sqrt(poroSq / poroN) : null;
		const rmsePermLog = permN >= minRequired ? Math.sqrt(permSq / permN) : null;
		let cccPoro: number | null = null;
		if (poroN >= Math.max(2, minRequired)) {
			const mx = sumX / poroN;
			const my = sumY / poroN;
			const vx = Math.max(0, sumX2 / poroN - mx * mx);
			const vy = Math.max(0, sumY2 / poroN - my * my);
			const cov = sumXY / poroN - mx * my;
			const denom = vx + vy + (mx - my) * (mx - my);
			cccPoro = denom > 1e-12 ? (2 * cov) / denom : null;
		}

		let score = Number.POSITIVE_INFINITY;
		if (target === 'poro') {
			score = rmsePoro !== null ? rmsePoro / 0.05 : Number.POSITIVE_INFINITY;
		} else if (target === 'perm') {
			score = rmsePermLog !== null ? rmsePermLog / 0.5 : Number.POSITIVE_INFINITY;
		} else {
			let s = 0;
			let terms = 0;
			if (rmsePoro !== null) {
				s += rmsePoro / 0.05;
				terms++;
			}
			if (rmsePermLog !== null) {
				s += rmsePermLog / 0.5;
				terms++;
			}
			score = terms > 0 ? s / terms : Number.POSITIVE_INFINITY;
		}

		points.push({
			lagM,
			score,
			rmsePoro,
			rmsePermLog,
			cccPoro,
			count: Math.max(poroN, permN)
		});
	}

	return points;
}
