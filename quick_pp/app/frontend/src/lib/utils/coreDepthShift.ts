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

export interface CoreTieUpsertResult {
	tiePoints: CoreTiePoint[];
	index: number;
	replaced: boolean;
}

export interface TieInsertionPreview {
	index: number;
	replaced: boolean;
	prevSeg: TieSegmentAnalysis | null;
	nextSeg: TieSegmentAnalysis | null;
	worstSeverity: TieSegmentSeverity;
	summary: string | null;
}

export interface CorePlugSnapInput {
	rawDepth: number;
	displayedDepth: number;
	label: string;
	xPoroPct?: number | null;
	xPermPct?: number | null;
	hasVisibleMarker: boolean;
}

export interface CorePlugSnapMatch {
	rawDepth: number;
	displayedDepth: number;
	label: string;
	source: 'shifted' | 'ghost';
	dotXPct: number | null;
	track: 'porosity' | 'perm' | null;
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
 * Insert or update a tie-point while preventing duplicate/near-duplicate `coreDepth` anchors.
 * If an existing tie-point is within `mergeToleranceM` of `coreDepth`, it is updated in place.
 */
export function upsertCoreTiePoint(
	tiePoints: readonly CoreTiePoint[],
	coreDepth: number,
	logDepth: number,
	mergeToleranceM: number = 0.05
): CoreTieUpsertResult {
	const normalized = normalizeTiePoints(tiePoints);
	if (!Number.isFinite(coreDepth) || !Number.isFinite(logDepth)) {
		return { tiePoints: normalized, index: -1, replaced: false };
	}
	const targetCore = Number(coreDepth.toFixed(4));
	const targetLog = Number(logDepth.toFixed(4));
	const tol = Math.max(0, mergeToleranceM);

	let matchIdx = -1;
	let bestDist = Infinity;
	for (let i = 0; i < normalized.length; i++) {
		const d = Math.abs(normalized[i].coreDepth - targetCore);
		if (d <= tol && d < bestDist) {
			bestDist = d;
			matchIdx = i;
		}
	}

	const next = [...normalized];
	let replaced = false;
	if (matchIdx >= 0) {
		next[matchIdx] = { coreDepth: targetCore, logDepth: targetLog };
		replaced = true;
	} else {
		next.push({ coreDepth: targetCore, logDepth: targetLog });
	}
	const sorted = normalizeTiePoints(next);
	const index = sorted.findIndex(
		(tp) => Math.abs(tp.coreDepth - targetCore) < 1e-3 && Math.abs(tp.logDepth - targetLog) < 1e-3
	);
	return { tiePoints: sorted, index, replaced };
}

/**
 * Evaluate the local stretch / inversion QC impact of adding or updating a candidate tie-point
 * before committing it (used for live rubber-band feedback on the well plot).
 */
export function previewTiePointInsertion(
	tiePoints: readonly CoreTiePoint[],
	candidate: CoreTiePoint,
	mergeToleranceM: number = 0.05
): TieInsertionPreview {
	const { tiePoints: hypothetical, index, replaced } = upsertCoreTiePoint(
		tiePoints,
		candidate.coreDepth,
		candidate.logDepth,
		mergeToleranceM
	);
	if (index < 0 || hypothetical.length < 2) {
		return {
			index,
			replaced,
			prevSeg: null,
			nextSeg: null,
			worstSeverity: 'ok',
			summary: null
		};
	}

	const segs = analyzeTiePointSegments(hypothetical);
	const prevSeg = index > 0 ? segs[index - 1] ?? null : null;
	const nextSeg = index < segs.length ? segs[index] ?? null : null;
	const touching = [prevSeg, nextSeg].filter((s): s is TieSegmentAnalysis => s !== null);

	let worstSeverity: TieSegmentSeverity = 'ok';
	for (const s of touching) {
		if (s.severity === 'bad') {
			worstSeverity = 'bad';
			break;
		}
		if (s.severity === 'warn') worstSeverity = 'warn';
	}

	const fmtSeg = (s: TieSegmentAnalysis): string => {
		if (s.inverted) return 'INV!';
		if (s.duplicateCore) return 'DUP!';
		if (s.stretchPct !== null) {
			return `${s.stretchPct >= 0 ? '+' : ''}${s.stretchPct.toFixed(1)}%`;
		}
		return '—';
	};

	const summary =
		touching.length === 0
			? null
			: touching.some((s) => s.inverted)
				? 'Depth Inversion!'
				: `Stretch ${touching.map(fmtSeg).join(' / ')}`;

	return {
		index,
		replaced,
		prevSeg,
		nextSeg,
		worstSeverity,
		summary
	};
}

/**
 * Clamp a dragged tie-point's `logDepth` so it stays strictly monotonic relative to adjacent ties.
 */
export function clampTieLogDepthForMonotonicDrag(
	tiePoints: readonly CoreTiePoint[],
	idx: number,
	candidateLogDepth: number,
	minGapM: number = 0.05
): number {
	if (!Number.isFinite(candidateLogDepth) || idx < 0 || idx >= tiePoints.length) {
		return candidateLogDepth;
	}
	const prev = idx > 0 ? tiePoints[idx - 1] : null;
	const next = idx < tiePoints.length - 1 ? tiePoints[idx + 1] : null;
	const lo = prev && Number.isFinite(prev.logDepth) ? prev.logDepth + minGapM : -Infinity;
	const hi = next && Number.isFinite(next.logDepth) ? next.logDepth - minGapM : Infinity;
	if (lo > hi) return candidateLogDepth;
	return Math.min(hi, Math.max(lo, candidateLogDepth));
}

/**
 * Select the nearest visible core plug for interactive tie-point picking.
 *
 * By default (`allowGhostSnap = false`), only currently displayed (shifted) plugs are eligible
 * so an unshifted ghost marker from a deeper/shallower plug can never silently hijack a pick.
 * When `allowGhostSnap = true` (explicit Alt + Unshifted Ghost), snaps strictly to raw ghost positions.
 */
export function selectCorePlugSnapCandidate(opts: {
	plugs: readonly CorePlugSnapInput[];
	cursorY: number;
	cursorX?: number | null;
	plotTop: number;
	plotHeight: number;
	plotLeft?: number;
	plotWidth?: number;
	viewMin: number;
	viewMax: number;
	mdToPlotDepth?: (md: number) => number;
	maxPx?: number;
	allowGhostSnap?: boolean;
	preferTrack?: 'porosity' | 'perm' | null;
}): CorePlugSnapMatch | null {
	const {
		plugs,
		cursorY,
		cursorX = null,
		plotTop,
		plotHeight,
		plotLeft = 0,
		plotWidth = 0,
		viewMin,
		viewMax,
		mdToPlotDepth = (md: number) => md,
		maxPx = 14,
		allowGhostSnap = false,
		preferTrack = null
	} = opts;
	const span = viewMax - viewMin;
	if (!Number.isFinite(span) || span <= 0 || plotHeight <= 0) return null;

	const source: 'shifted' | 'ghost' = allowGhostSnap ? 'ghost' : 'shifted';
	let best: (CorePlugSnapMatch & { score: number }) | null = null;

	for (const p of plugs) {
		if (!p.hasVisibleMarker) continue;
		if (!Number.isFinite(p.rawDepth) || !Number.isFinite(p.displayedDepth)) continue;

		const anchorDepth = source === 'ghost' ? p.rawDepth : p.displayedDepth;
		const plotD = mdToPlotDepth(anchorDepth);
		if (!Number.isFinite(plotD) || plotD < viewMin || plotD > viewMax) continue;

		const yPx = plotTop + ((plotD - viewMin) / span) * plotHeight;
		const dy = Math.abs(cursorY - yPx);
		if (dy > maxPx) continue;

		const hasPoro = p.xPoroPct !== undefined && p.xPoroPct !== null && Number.isFinite(p.xPoroPct);
		const hasPerm = p.xPermPct !== undefined && p.xPermPct !== null && Number.isFinite(p.xPermPct);

		let track: 'porosity' | 'perm' | null = null;
		let dotXPct: number | null = null;
		if (preferTrack === 'porosity' && hasPoro) {
			track = 'porosity';
			dotXPct = p.xPoroPct!;
		} else if (preferTrack === 'perm' && hasPerm) {
			track = 'perm';
			dotXPct = p.xPermPct!;
		} else if (hasPoro) {
			track = 'porosity';
			dotXPct = p.xPoroPct!;
		} else if (hasPerm) {
			track = 'perm';
			dotXPct = p.xPermPct!;
		}

		let score = dy;
		if (preferTrack !== null) {
			const matchesTrack =
				(preferTrack === 'porosity' && hasPoro) || (preferTrack === 'perm' && hasPerm);
			if (matchesTrack && dotXPct !== null && cursorX !== null && plotWidth > 0) {
				const dotXPx = plotLeft + (dotXPct / 100) * plotWidth;
				const dx = Math.abs(cursorX - dotXPx);
				// Combine vertical + horizontal proximity so nearby dots at similar depths disambiguate cleanly
				score = Math.hypot(dy, dx * 0.45);
			} else if (!matchesTrack) {
				// Strongly prefer plugs actually plotted on the hovered track
				score = dy + maxPx * 2;
			}
		}

		if (!best || score < best.score) {
			best = {
				rawDepth: p.rawDepth,
				displayedDepth: anchorDepth,
				label: p.label,
				source,
				dotXPct,
				track,
				score
			};
		}
	}

	if (!best) return null;
	return {
		rawDepth: best.rawDepth,
		displayedDepth: best.displayedDepth,
		label: best.label,
		source: best.source,
		dotXPct: best.dotXPct,
		track: best.track
	};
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
