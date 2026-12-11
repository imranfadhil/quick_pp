/**
 * Pure Plotly builder and diagnostic auditor for the right-pane Bulk Volumes QC view:
 *   1. Provenance & mass-balance audit strip (Tier 1 Rxo vs Tier 2 Sw^c vs OBM + clamping flags)
 *   2. Buckles Plot (Porosity vs Water Saturation with constant-BVW hyperbolas & pay cutoffs)
 *   3. Flushed-Zone Mobility QC (Sxo vs Sw with 1:1, MHI = 0.7, and Poupon Sw^c benchmarks),
 *      automatically swapping to a Zonal Bulk-Volume Stacked Breakdown in pure OBM/SBM wells.
 *
 * Pure TypeScript (no Svelte runes / `$lib` aliases) so it can be unit-tested directly under `node:test`.
 */
import {
	BULK_VOL_COLORS,
	computeBulkVolumeSeries,
	type BulkVolFluidPhase,
	type HoleSectionMudLike
} from './bulkVolumes.ts';
import { getRockTypeColor } from './petrophysicsColors.ts';

export type BulkVolQcViewMode = 'dual' | 'buckles' | 'mobility';
export type BulkVolQcColorBy = 'phase' | 'tier' | 'zone' | 'drt';

export interface BackendFlushedZoneQc {
	rxo_curve: string | null;
	flush_exponent: number;
	median_rmf: number | null;
	median_rw: number | null;
	rmf_over_rw: number | null;
	tier_counts: { rxo: number; poupon: number; obm: number; badhole_degraded: number };
	clamped_floor_pct: number;
	clamped_ceil_pct: number;
}

export interface BulkVolQcAlert {
	severity: 'info' | 'warn';
	title: string;
	detail: string;
}

export interface BulkVolQcSummary {
	scopeLabel: string;
	validSamples: number;
	meanPhit: number | null;
	meanCbw: number | null;
	meanBvwe: number | null;
	meanBvw: number | null;
	meanBvhc: number | null;
	meanBvhRes: number | null;
	meanBvhMov: number | null;
	movablePct: number | null;
	maxClosureError: number;
	isPureObm: boolean;
	hasObm: boolean;
	tierCounts: {
		rxo: number;
		poupon: number;
		sxoEst: number;
		obm: number;
		badholeDegraded: number;
	};
	tierPcts: {
		rxo: number;
		poupon: number;
		sxoEst: number;
		obm: number;
	};
	clampedFloorPct: number;
	clampedCeilPct: number;
	tier1HcCount: number;
	rxoCurve: string | null;
	medianRmf: number | null;
	medianRw: number | null;
	rmfOverRw: number | null;
	flushExponent: number;
	alerts: BulkVolQcAlert[];
}

export interface BulkVolQcBuildInput {
	curves: Record<string, readonly (number | null)[] | undefined>;
	visibleIndices: readonly number[];
	brushedIndices?: ReadonlySet<number>;
	holeSections?: readonly HoleSectionMudLike[];
	headerMudType?: string | null;
	zonesColumn?: readonly (string | null)[];
	tops?: ReadonlyArray<{ name: string; depth: number }>;
	basis: 'total' | 'effective';
	viewMode?: BulkVolQcViewMode;
	colorBy?: BulkVolQcColorBy;
	flushExponent?: number;
	phitCutoff?: number;
	swPayCutoff?: number;
	backendQc?: BackendFlushedZoneQc | null;
	formatDepth?: (depthM: number) => string;
}

export interface BulkVolQcBuildResult {
	traces: any[];
	layout: Record<string, any>;
	summary: BulkVolQcSummary;
}

const BUCKLES_ISO_VALUES = [0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2] as const;
const ZONE_PALETTE = [
	'#2563EB',
	'#0D9488',
	'#D97706',
	'#9333EA',
	'#DC2626',
	'#16A34A',
	'#0284C7',
	'#EA580C'
] as const;

const PHASE_STYLES: Record<BulkVolFluidPhase, { label: string; color: string }> = {
	gas: { label: 'Gas', color: BULK_VOL_COLORS.movHex.gas },
	oil: { label: 'Oil', color: BULK_VOL_COLORS.movHex.oil },
	unconfirmed: { label: 'Unconfirmed HC', color: BULK_VOL_COLORS.movHex.unconfirmed },
	water: { label: 'Water', color: '#38BDF8' }
};

function finite(v: unknown): number | null {
	return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function resolveZoneName(
	globalIdx: number,
	depth: number | null,
	zonesColumn: readonly (string | null)[] | undefined,
	sortedTops: ReadonlyArray<{ name: string; depth: number }>
): string {
	const zCol = zonesColumn?.[globalIdx];
	if (typeof zCol === 'string' && zCol.trim()) return zCol.trim();
	if (depth !== null && sortedTops.length > 0) {
		let cur = sortedTops[0].name;
		for (const t of sortedTops) {
			if (depth >= t.depth) cur = t.name;
			else break;
		}
		return cur;
	}
	return 'Interval';
}

function buildBucklesIsoTraces(xaxis = 'x', yaxis = 'y'): { traces: any[]; annotations: any[] } {
	const traces: any[] = [];
	const annotations: any[] = [];
	const swGrid: number[] = [];
	for (let k = 2; k <= 100; k++) swGrid.push(k / 100);

	for (const bvw of BUCKLES_ISO_VALUES) {
		const xs: number[] = [];
		const ys: number[] = [];
		for (const sw of swGrid) {
			const phi = bvw / sw;
			if (phi <= 0.5) {
				xs.push(sw);
				ys.push(phi);
			}
		}
		if (xs.length < 2) continue;
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: `BVW=${bvw}`,
			x: xs,
			y: ys,
			xaxis,
			yaxis,
			line: { color: '#CBD5E1', width: 1, dash: 'dot' },
			hoverinfo: 'skip',
			showlegend: false
		});
		annotations.push({
			xref: xaxis,
			yref: yaxis,
			x: 0.99,
			y: bvw,
			text: `${bvw.toFixed(2)}`,
			xanchor: 'right',
			yanchor: 'bottom',
			showarrow: false,
			font: { size: 8.5, color: '#64748B' }
		});
	}
	return { traces, annotations };
}

function buildMobilityReferenceTraces(
	flushExponent: number,
	xaxis = 'x2',
	yaxis = 'y2'
): { traces: any[]; shapes: any[]; annotations: any[] } {
	const traces: any[] = [];
	const swLine: number[] = [];
	for (let k = 0; k <= 50; k++) swLine.push(k / 50);

	// 1:1 diagonal (Sxo = Sw, zero flushing / MHI = 1.0)
	traces.push({
		type: 'scatter',
		mode: 'lines',
		name: 'Sxo = Sw (1:1)',
		x: [0, 1],
		y: [0, 1],
		xaxis,
		yaxis,
		line: { color: '#475569', width: 1.2, dash: 'dash' },
		hoverinfo: 'skip',
		showlegend: false
	});

	// MHI = Sw / Sxo = 0.7 threshold (above = movable HC)
	traces.push({
		type: 'scatter',
		mode: 'lines',
		name: 'MHI = 0.7',
		x: [0, 0.7],
		y: [0, 1],
		xaxis,
		yaxis,
		line: { color: '#059669', width: 1.25, dash: 'dashdot' },
		hoverinfo: 'skip',
		showlegend: false
	});

	// Poupon empirical curve Sxo = Sw^c
	const pouponY = swLine.map((sw) => (sw <= 0 ? 0 : Math.min(1, Math.pow(sw, flushExponent))));
	traces.push({
		type: 'scatter',
		mode: 'lines',
		name: `Poupon Sw^${flushExponent.toFixed(2)}`,
		x: swLine,
		y: pouponY,
		xaxis,
		yaxis,
		line: { color: '#7C3AED', width: 1.3, dash: 'dot' },
		hoverinfo: 'skip',
		showlegend: false
	});

	// Shaded lower triangle (Sxo < Sw physically clamped)
	const shapes = [
		{
			type: 'path',
			xref: xaxis,
			yref: yaxis,
			path: 'M 0 0 L 1 0 L 1 1 Z',
			fillcolor: 'rgba(241, 245, 249, 0.65)',
			line: { width: 0 },
			layer: 'below'
		}
	];

	const annotations = [
		{
			xref: xaxis,
			yref: yaxis,
			x: 0.34,
			y: Math.min(0.96, Math.pow(0.34, flushExponent) + 0.03),
			text: `Sw^${flushExponent.toFixed(2)}`,
			showarrow: false,
			font: { size: 8.5, color: '#6D28D9' }
		},
		{
			xref: xaxis,
			yref: yaxis,
			x: 0.52,
			y: 0.77,
			text: 'MHI = 0.7',
			showarrow: false,
			textangle: -40,
			font: { size: 8.5, color: '#047857' }
		},
		{
			xref: xaxis,
			yref: yaxis,
			x: 0.72,
			y: 0.25,
			text: 'Sxo < Sw (clamped)',
			showarrow: false,
			font: { size: 8.5, color: '#94A3B8' }
		}
	];

	return { traces, shapes, annotations };
}

/**
 * Build the complete right-pane Bulk Volumes QC Plotly figure and structured audit summary.
 */
export function buildBulkVolumesQcPlot(input: BulkVolQcBuildInput): BulkVolQcBuildResult {
	const curves = input.curves;
	const vis = input.visibleIndices;
	const brushed = input.brushedIndices;
	const viewMode: BulkVolQcViewMode = input.viewMode ?? 'dual';
	const colorBy: BulkVolQcColorBy = input.colorBy ?? 'phase';
	const cExp = Math.max(0.05, Math.min(0.5, input.flushExponent ?? input.backendQc?.flush_exponent ?? 0.2));
	const fmtDepth = input.formatDepth ?? ((d: number) => `${d.toFixed(1)}m`);

	const pickVis = (mnem: string): (number | null)[] => {
		const arr = curves[mnem];
		if (!arr || arr.length === 0) return [];
		return vis.map((idx) => finite(arr[idx]));
	};

	const deptRaw = curves['DEPT'] ?? curves['DEPTH'] ?? [];
	const depthsVis = vis.map((idx) => finite(deptRaw[idx]));
	const badholeVis = pickVis('BADHOLE').length
		? pickVis('BADHOLE')
		: pickVis('BAD_HOLE_FLAG');
	const drtVis = pickVis('ROCK_FLAG').length
		? pickVis('ROCK_FLAG')
		: pickVis('DRT');
	const sweVis = pickVis('SWE');
	const sxoeVis = pickVis('SXOE');

	const series = computeBulkVolumeSeries({
		depths: depthsVis,
		phit: pickVis('PHIT'),
		phie: pickVis('PHIE'),
		swt: pickVis('SWT'),
		swe: sweVis,
		cbw: pickVis('CBW'),
		bvwe: pickVis('BVWE'),
		bvhRes: pickVis('BVH_RES'),
		bvhMov: pickVis('BVH_MOV'),
		sxot: pickVis('SXOT'),
		sxoTier: pickVis('SXO_TIER'),
		sxoEst: pickVis('SXO_EST'),
		gasFlag: pickVis('GAS_FLAG'),
		oilFlag: pickVis('OIL_FLAG'),
		uncFlag: pickVis('UNC_FLAG'),
		vgas: pickVis('VGAS'),
		voil: pickVis('VOIL'),
		vunc: pickVis('VUNC'),
		swirr: pickVis('SWIRR'),
		swirrBasis: input.basis,
		holeSections: input.holeSections,
		headerMudType: input.headerMudType,
		flushExponent: cExp
	});

	const sortedTops = [...(input.tops ?? [])]
		.filter((t) => Number.isFinite(t.depth))
		.sort((a, b) => a.depth - b.depth);

	// 1. Compute quantitative audit summary (over brushed selection if active, else all visible)
	const hasBrushScope = Boolean(brushed && brushed.size > 0);
	let validSamples = 0;
	let sumPhit = 0;
	let sumCbw = 0;
	let sumBvwe = 0;
	let sumBvw = 0;
	let sumBvhc = 0;
	let sumBvhRes = 0;
	let sumBvhMov = 0;
	let wbmHcSamples = 0;
	let sumBvhcWbm = 0;
	let maxClosureError = 0;

	let nRxo = 0;
	let nPoupon = 0;
	let nSxoEst = 0;
	let nObm = 0;
	let nBadholeDegraded = 0;
	let nTier1Hc = 0;
	let nFloorClamped = 0;
	let nCeilClamped = 0;

	for (let k = 0; k < series.n; k++) {
		const gIdx = vis[k];
		if (hasBrushScope && !brushed!.has(gIdx)) continue;
		const phit = series.phit[k];
		const cbw = series.cbw[k];
		const bvwe = series.bvwe[k];
		const bvw = series.bvw[k];
		const bvhc = series.bvhc[k];
		if (phit === null || cbw === null || bvwe === null || bvw === null || bvhc === null) {
			continue;
		}
		validSamples++;
		sumPhit += phit;
		sumCbw += cbw;
		sumBvwe += bvwe;
		sumBvw += bvw;
		sumBvhc += bvhc;
		maxClosureError = Math.max(maxClosureError, Math.abs(cbw + bvwe + bvhc - phit));

		const t = series.tier[k];
		if (series.isObm[k] || t === 0) {
			nObm++;
		} else if (t === 1) {
			nRxo++;
			const swt = series.swt[k];
			const sxot = series.sxot[k];
			if (swt !== null && sxot !== null && swt < 0.9) {
				nTier1Hc++;
				if (sxot <= swt + 1e-4) nFloorClamped++;
				if (sxot >= 1 - 1e-4) nCeilClamped++;
			}
		} else if (t === 3) {
			nSxoEst++;
		} else {
			nPoupon++;
			const bh = badholeVis[k];
			if (bh !== null && bh >= 0.5) nBadholeDegraded++;
		}

		if (!series.isObm[k] && series.bvhRes[k] !== null && series.bvhMov[k] !== null) {
			wbmHcSamples++;
			sumBvhRes += series.bvhRes[k]!;
			sumBvhMov += series.bvhMov[k]!;
			sumBvhcWbm += bvhc;
		}
	}

	const isPureObm = validSamples > 0 && nObm === validSamples;
	const pct = (count: number) => (validSamples > 0 ? Math.round((1000 * count) / validSamples) / 10 : 0);
	const clampedFloorPct =
		nTier1Hc > 0 ? Math.round((1000 * nFloorClamped) / nTier1Hc) / 10 : 0;
	const clampedCeilPct =
		nTier1Hc > 0 ? Math.round((1000 * nCeilClamped) / nTier1Hc) / 10 : 0;

	const alerts: BulkVolQcAlert[] = [];
	if (isPureObm) {
		alerts.push({
			severity: 'info',
			title: 'OBM / SBM — Collapsed to Total HC',
			detail:
				'Oil-based filtrate miscibly displaces mobile HC; Rxo cannot split residual vs. movable HC. Showing zonal bulk-volume breakdown instead.'
		});
	} else if (nObm > 0) {
		alerts.push({
			severity: 'info',
			title: `Mixed OBM/WBM (${pct(nObm)}% OBM)`,
			detail: 'OBM intervals are collapsed to Total HC (BVHC) and excluded from the Sxo vs. Sw scatter.'
		});
	}
	if (nTier1Hc >= 5 && clampedFloorPct >= 25) {
		alerts.push({
			severity: 'warn',
			title: `Rxo floor-clamped (${clampedFloorPct}% of pay)`,
			detail:
				'Tier-1 Sxo hit the Sxo >= Sw floor. Verify downhole Rmf / mud salinity or confirm the interval is not OBM.'
		});
	}
	if (nTier1Hc >= 5 && clampedCeilPct >= 35) {
		alerts.push({
			severity: 'warn',
			title: `Rxo ceiling-clamped (${clampedCeilPct}% of pay)`,
			detail: 'Many pay samples hit Sxo = 1.0 (complete flushing or Rmf set too high).'
		});
	}
	if (nBadholeDegraded > 0 && validSamples - nObm > 0 && nBadholeDegraded / (validSamples - nObm) >= 0.08) {
		alerts.push({
			severity: 'warn',
			title: `Badhole masked Rxo (${nBadholeDegraded} pts)`,
			detail: `Micro-resistivity pads masked in washouts; degraded to Poupon Sw^${cExp.toFixed(2)}.`
		});
	}
	if (!isPureObm && nRxo === 0 && validSamples > 0) {
		alerts.push({
			severity: 'info',
			title: nSxoEst > 0 ? 'Previewing porosity SXO_EST' : `Empirical Poupon fallback (Sw^${cExp.toFixed(2)})`,
			detail:
				nSxoEst > 0
					? 'Re-run Saturation to generate model-consistent flushed-zone Sxo & provenance.'
					: 'No valid Rxo + downhole Rmf detected; residual vs. movable HC is modeled via Poupon rather than measured.'
		});
	}

	const summary: BulkVolQcSummary = {
		scopeLabel: hasBrushScope ? `Selection (${validSamples})` : `Visible (${validSamples})`,
		validSamples,
		meanPhit: validSamples > 0 ? sumPhit / validSamples : null,
		meanCbw: validSamples > 0 ? sumCbw / validSamples : null,
		meanBvwe: validSamples > 0 ? sumBvwe / validSamples : null,
		meanBvw: validSamples > 0 ? sumBvw / validSamples : null,
		meanBvhc: validSamples > 0 ? sumBvhc / validSamples : null,
		meanBvhRes: wbmHcSamples > 0 ? sumBvhRes / wbmHcSamples : null,
		meanBvhMov: wbmHcSamples > 0 ? sumBvhMov / wbmHcSamples : null,
		movablePct: sumBvhcWbm > 1e-5 ? Math.max(0, Math.min(100, (100 * sumBvhMov) / sumBvhcWbm)) : null,
		maxClosureError,
		isPureObm,
		hasObm: nObm > 0,
		tierCounts: {
			rxo: nRxo,
			poupon: nPoupon,
			sxoEst: nSxoEst,
			obm: nObm,
			badholeDegraded: nBadholeDegraded
		},
		tierPcts: {
			rxo: pct(nRxo),
			poupon: pct(nPoupon),
			sxoEst: pct(nSxoEst),
			obm: pct(nObm)
		},
		clampedFloorPct,
		clampedCeilPct,
		tier1HcCount: nTier1Hc,
		rxoCurve: input.backendQc?.rxo_curve ?? null,
		medianRmf: input.backendQc?.median_rmf ?? null,
		medianRw: input.backendQc?.median_rw ?? null,
		rmfOverRw: input.backendQc?.rmf_over_rw ?? null,
		flushExponent: cExp,
		alerts
	};

	const traces: any[] = [];
	const shapes: any[] = [];
	const annotations: any[] = [];

	const showBuckles = viewMode === 'dual' || viewMode === 'buckles';
	const showLower = viewMode === 'dual' || viewMode === 'mobility';
	const bucklesYDomain: [number, number] = viewMode === 'dual' ? [0.56, 1.0] : [0, 1];
	const lowerYDomain: [number, number] = viewMode === 'dual' ? [0.0, 0.43] : [0, 1];
	const lowerXAxis = viewMode === 'dual' ? 'x2' : 'x';
	const lowerYAxis = viewMode === 'dual' ? 'y2' : 'y';

	// Helper to get group label + color for scatter grouping
	const zoneColorMap = new Map<string, string>();
	const getZoneColor = (zName: string): string => {
		if (!zoneColorMap.has(zName)) {
			zoneColorMap.set(zName, ZONE_PALETTE[zoneColorMap.size % ZONE_PALETTE.length]);
		}
		return zoneColorMap.get(zName)!;
	};

	const phiLabel = input.basis === 'effective' ? 'PHIE' : 'PHIT';
	const swLabel = input.basis === 'effective' ? 'SWE' : 'SWT';
	const sxoLabel = input.basis === 'effective' ? 'SXOE' : 'SXOT';

	// 2. Upper Panel: Buckles Plot (Phi vs Sw)
	if (showBuckles) {
		const iso = buildBucklesIsoTraces('x', 'y');
		traces.push(...iso.traces);
		annotations.push(...iso.annotations);

		if (input.phitCutoff !== undefined && Number.isFinite(input.phitCutoff) && input.phitCutoff > 0) {
			shapes.push({
				type: 'line',
				xref: 'x',
				yref: 'y',
				x0: 0,
				x1: 1,
				y0: input.phitCutoff,
				y1: input.phitCutoff,
				line: { color: '#16A34A', width: 1, dash: 'dash' }
			});
		}
		if (input.swPayCutoff !== undefined && Number.isFinite(input.swPayCutoff) && input.swPayCutoff > 0 && input.swPayCutoff < 1) {
			shapes.push({
				type: 'line',
				xref: 'x',
				yref: 'y',
				x0: input.swPayCutoff,
				x1: input.swPayCutoff,
				y0: 0,
				y1: 0.5,
				line: { color: '#DC2626', width: 1, dash: 'dash' }
			});
		}

		const groups = new Map<
			string,
			{ label: string; color: string; x: number[]; y: number[]; idx: number[]; text: string[] }
		>();

		for (let k = 0; k < series.n; k++) {
			const gIdx = vis[k];
			const phiVal = input.basis === 'effective' ? (series.phie[k] ?? series.phit[k]) : series.phit[k];
			const swVal =
				input.basis === 'effective'
					? (sweVis[k] ?? series.swt[k])
					: series.swt[k];
			if (phiVal === null || swVal === null) continue;

			const d = depthsVis[k];
			const zName = resolveZoneName(gIdx, d, input.zonesColumn, sortedTops);
			const ph = series.phase[k];
			const tier = series.tier[k];
			const drt = drtVis[k];

			let key: string;
			let label: string;
			let color: string;
			if (colorBy === 'tier') {
				if (series.isObm[k] || tier === 0) {
					key = 'obm';
					label = 'OBM (Total HC)';
					color = '#D97706';
				} else if (tier === 1) {
					key = 'rxo';
					label = 'Tier 1: Rxo';
					color = '#059669';
				} else if (tier === 3) {
					key = 'sxo_est';
					label = 'SXO_EST*';
					color = '#7C3AED';
				} else {
					key = 'poupon';
					label = `Tier 2: Sw^${cExp.toFixed(1)}`;
					color = '#64748B';
				}
			} else if (colorBy === 'zone') {
				key = `z_${zName}`;
				label = zName;
				color = getZoneColor(zName);
			} else if (colorBy === 'drt') {
				const rtCode = drt !== null ? Math.round(drt) : 0;
				key = `rt_${rtCode}`;
				label = rtCode > 0 ? `RT ${rtCode}` : 'Unclassified';
				color = rtCode > 0 ? getRockTypeColor(rtCode) : '#94A3B8';
			} else {
				key = ph;
				label = PHASE_STYLES[ph].label;
				color = PHASE_STYLES[ph].color;
			}

			if (!groups.has(key)) {
				groups.set(key, { label, color, x: [], y: [], idx: [], text: [] });
			}
			const grp = groups.get(key)!;
			grp.x.push(swVal);
			grp.y.push(phiVal);
			grp.idx.push(gIdx);
			const bvwVal = series.bvw[k] ?? phiVal * swVal;
			const movStr = series.isObm[k]
				? `OBM Tot HC: ${(series.bvhc[k] ?? 0).toFixed(3)}`
				: `Mov HC: ${(series.bvhMov[k] ?? 0).toFixed(3)} · Res: ${(series.bvhRes[k] ?? 0).toFixed(3)}`;
			grp.text.push(
				`<b>${d !== null ? fmtDepth(d) : '#' + gIdx}</b> (${zName})<br>` +
					`${phiLabel}: ${phiVal.toFixed(3)} | ${swLabel}: ${swVal.toFixed(3)} | BVW: ${bvwVal.toFixed(3)}<br>` +
					`CBW: ${(series.cbw[k] ?? 0).toFixed(3)} · Eff W: ${(series.bvwe[k] ?? 0).toFixed(3)}<br>${movStr}`
			);
		}

		for (const grp of groups.values()) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: grp.label,
				x: grp.x,
				y: grp.y,
				xaxis: 'x',
				yaxis: 'y',
				customdata: grp.idx,
				text: grp.text,
				hovertemplate: '%{text}<extra></extra>',
				marker: {
					color: grp.color,
					size: 5.5,
					opacity: 0.78,
					line: { color: '#FFFFFF', width: 0.4 }
				},
				legendgroup: grp.label,
				showlegend: true
			});
		}
	}

	// 3. Lower Panel: Flushed-Zone Mobility QC (Sxo vs Sw) OR OBM Zonal Bulk-Volume Breakdown
	if (showLower) {
		if (isPureObm) {
			// OBM smart swap: Horizontal stacked bar chart of CBW, Eff W, Total HC by Zone
			const byZone = new Map<
				string,
				{ cbw: number; bvwe: number; bvhc: number; gas: number; oil: number; n: number }
			>();
			for (let k = 0; k < series.n; k++) {
				const phit = series.phit[k];
				const cbw = series.cbw[k];
				const bvwe = series.bvwe[k];
				const bvhc = series.bvhc[k];
				if (phit === null || cbw === null || bvwe === null || bvhc === null) continue;
				const zName = resolveZoneName(vis[k], depthsVis[k], input.zonesColumn, sortedTops);
				if (!byZone.has(zName)) {
					byZone.set(zName, { cbw: 0, bvwe: 0, bvhc: 0, gas: 0, oil: 0, n: 0 });
				}
				const agg = byZone.get(zName)!;
				agg.cbw += cbw;
				agg.bvwe += bvwe;
				agg.bvhc += bvhc;
				if (series.phase[k] === 'gas') agg.gas += bvhc;
				else if (series.phase[k] === 'oil') agg.oil += bvhc;
				agg.n++;
			}

			const zNames = Array.from(byZone.keys()).reverse();
			const meanCbwArr = zNames.map((z) => byZone.get(z)!.cbw / byZone.get(z)!.n);
			const meanBvweArr = zNames.map((z) => byZone.get(z)!.bvwe / byZone.get(z)!.n);
			const meanHcArr = zNames.map((z) => byZone.get(z)!.bvhc / byZone.get(z)!.n);
			const hcBarColors = zNames.map((z) => {
				const agg = byZone.get(z)!;
				if (agg.gas > agg.oil && agg.gas > 1e-5) return BULK_VOL_COLORS.movHex.gas;
				if (agg.oil > 1e-5) return BULK_VOL_COLORS.movHex.oil;
				return BULK_VOL_COLORS.movHex.unconfirmed;
			});

			traces.push(
				{
					type: 'bar',
					orientation: 'h',
					name: 'Bound Water (CBW)',
					y: zNames,
					x: meanCbwArr,
					xaxis: lowerXAxis,
					yaxis: lowerYAxis,
					marker: { color: BULK_VOL_COLORS.cbwHex },
					hovertemplate: '%{y} · CBW: %{x:.3f} v/v<extra></extra>',
					showlegend: !showBuckles
				},
				{
					type: 'bar',
					orientation: 'h',
					name: 'Effective Water (BVWE)',
					y: zNames,
					x: meanBvweArr,
					xaxis: lowerXAxis,
					yaxis: lowerYAxis,
					marker: { color: BULK_VOL_COLORS.bvweHex },
					hovertemplate: '%{y} · Eff W: %{x:.3f} v/v<extra></extra>',
					showlegend: !showBuckles
				},
				{
					type: 'bar',
					orientation: 'h',
					name: 'Total HC (OBM)',
					y: zNames,
					x: meanHcArr,
					xaxis: lowerXAxis,
					yaxis: lowerYAxis,
					marker: { color: hcBarColors },
					hovertemplate: '%{y} · Total HC (OBM): %{x:.3f} v/v<extra></extra>',
					showlegend: !showBuckles
				}
			);
		} else {
			const ref = buildMobilityReferenceTraces(cExp, lowerXAxis, lowerYAxis);
			traces.push(...ref.traces);
			shapes.push(...ref.shapes);
			annotations.push(...ref.annotations);

			const mobGroups = new Map<
				string,
				{ label: string; color: string; symbol: string; x: number[]; y: number[]; idx: number[]; text: string[] }
			>();

			for (let k = 0; k < series.n; k++) {
				if (series.isObm[k]) continue;
				const gIdx = vis[k];
				const swVal =
					input.basis === 'effective' ? (sweVis[k] ?? series.swt[k]) : series.swt[k];
				const sxoVal =
					input.basis === 'effective' ? (sxoeVis[k] ?? series.sxot[k]) : series.sxot[k];
				if (swVal === null || sxoVal === null) continue;

				const tier = series.tier[k];
				const d = depthsVis[k];
				const isClampedFloor = tier === 1 && swVal < 0.9 && sxoVal <= swVal + 1e-4;
				const isBhDegraded = tier === 2 && (badholeVis[k] ?? 0) >= 0.5;
				const mhi = sxoVal > 1e-4 ? Math.min(1, swVal / sxoVal) : 1;

				let key: string;
				let label: string;
				let color: string;
				let symbol = 'circle';

				if (colorBy === 'phase') {
					const ph = series.phase[k];
					key = `m_${ph}`;
					label = PHASE_STYLES[ph].label;
					color = PHASE_STYLES[ph].color;
					if (tier === 2) symbol = 'circle-open';
				} else if (isClampedFloor) {
					key = 'm_clamped';
					label = 'Rxo clamped (Sxo=Sw)';
					color = '#D97706';
					symbol = 'triangle-up';
				} else if (tier === 1) {
					key = 'm_rxo';
					label = 'Tier 1: Measured Rxo';
					color = '#059669';
				} else if (isBhDegraded) {
					key = 'm_bh';
					label = 'Badhole → Sw^c';
					color = '#EA580C';
					symbol = 'x';
				} else if (tier === 3) {
					key = 'm_sxo_est';
					label = 'SXO_EST* fallback';
					color = '#7C3AED';
				} else {
					key = 'm_poupon';
					label = `Tier 2: Poupon Sw^${cExp.toFixed(1)}`;
					color = '#64748B';
					symbol = 'circle-open';
				}

				if (!mobGroups.has(key)) {
					mobGroups.set(key, { label, color, symbol, x: [], y: [], idx: [], text: [] });
				}
				const grp = mobGroups.get(key)!;
				grp.x.push(swVal);
				grp.y.push(sxoVal);
				grp.idx.push(gIdx);
				const tierTxt =
					tier === 1
						? 'Tier 1 (Rxo)'
						: tier === 3
							? 'SXO_EST*'
							: isBhDegraded
								? 'Badhole → Poupon'
								: `Tier 2 (Sw^${cExp.toFixed(2)})`;
				grp.text.push(
					`<b>${d !== null ? fmtDepth(d) : '#' + gIdx}</b> · ${tierTxt}<br>` +
						`${swLabel}: ${swVal.toFixed(3)} | ${sxoLabel}: ${sxoVal.toFixed(3)} | MHI: ${mhi.toFixed(2)}<br>` +
						`Mov HC: ${(series.bvhMov[k] ?? 0).toFixed(3)} | Res HC: ${(series.bvhRes[k] ?? 0).toFixed(3)} v/v`
				);
			}

			for (const grp of mobGroups.values()) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: grp.label,
					x: grp.x,
					y: grp.y,
					xaxis: lowerXAxis,
					yaxis: lowerYAxis,
					customdata: grp.idx,
					text: grp.text,
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						color: grp.color,
						symbol: grp.symbol,
						size: 5.5,
						opacity: 0.78,
						line: { color: grp.symbol.includes('open') ? grp.color : '#FFFFFF', width: grp.symbol.includes('open') ? 1.1 : 0.4 }
					},
					showlegend: !showBuckles || colorBy !== 'phase'
				});
			}
		}
	}

	// Subplot title annotations
	if (viewMode === 'dual') {
		annotations.push(
			{
				xref: 'paper',
				yref: 'paper',
				x: 0.0,
				y: 1.03,
				xanchor: 'left',
				yanchor: 'bottom',
				showarrow: false,
				text: `<b>Buckles Plot</b> (${phiLabel} vs ${swLabel} · constant-BVW hyperbolas)`,
				font: { size: 10.5, color: '#0F172A' }
			},
			{
				xref: 'paper',
				yref: 'paper',
				x: 0.0,
				y: 0.455,
				xanchor: 'left',
				yanchor: 'bottom',
				showarrow: false,
				text: isPureObm
					? '<b>Zonal Bulk-Volume Breakdown</b> (OBM collapsed to Total HC)'
					: `<b>Flushed-Zone Mobility QC</b> (${sxoLabel} vs ${swLabel} · MHI = 0.7 & Poupon)`,
				font: { size: 10.5, color: '#0F172A' }
			}
		);
	}

	const layout: Record<string, any> = {
		autosize: true,
		paper_bgcolor: '#FFFFFF',
		plot_bgcolor: '#FFFFFF',
		hovermode: 'closest',
		dragmode: 'lasso',
		barmode: isPureObm ? 'stack' : undefined,
		margin: { l: isPureObm && !showBuckles ? 78 : 52, r: 16, t: viewMode === 'dual' ? 28 : 22, b: 40 },
		legend: {
			orientation: 'h',
			x: 0,
			y: -0.11,
			font: { size: 9, color: '#334155' },
			itemsizing: 'constant'
		},
		shapes,
		annotations
	};

	if (showBuckles) {
		layout.xaxis = {
			title: { text: `${swLabel} (v/v)`, font: { size: 10, color: '#334155' }, standoff: 6 },
			range: [0, 1],
			dtick: 0.2,
			gridcolor: '#E2E8F0',
			zeroline: false,
			tickfont: { size: 9 }
		};
		layout.yaxis = {
			title: { text: `${phiLabel} (v/v)`, font: { size: 10, color: '#334155' }, standoff: 4 },
			domain: bucklesYDomain,
			range: [0, 0.5],
			dtick: 0.1,
			gridcolor: '#E2E8F0',
			zeroline: false,
			tickfont: { size: 9 }
		};
	}

	if (showLower) {
		const xKey = lowerXAxis === 'x2' ? 'xaxis2' : 'xaxis';
		const yKey = lowerYAxis === 'y2' ? 'yaxis2' : 'yaxis';
		if (isPureObm) {
			layout[xKey] = {
				title: { text: 'Mean Bulk Volume (v/v)', font: { size: 10, color: '#334155' }, standoff: 6 },
				range: [0, 0.5],
				dtick: 0.1,
				gridcolor: '#E2E8F0',
				zeroline: false,
				tickfont: { size: 9 },
				anchor: lowerYAxis
			};
			layout[yKey] = {
				domain: lowerYDomain,
				type: 'category',
				automargin: true,
				tickfont: { size: 9 },
				anchor: lowerXAxis
			};
		} else {
			layout[xKey] = {
				title: { text: `${swLabel} (v/v)`, font: { size: 10, color: '#334155' }, standoff: 6 },
				range: [0, 1],
				dtick: 0.2,
				gridcolor: '#E2E8F0',
				zeroline: false,
				tickfont: { size: 9 },
				anchor: lowerYAxis
			};
			layout[yKey] = {
				title: { text: `${sxoLabel} (v/v)`, font: { size: 10, color: '#334155' }, standoff: 4 },
				domain: lowerYDomain,
				range: [0, 1],
				dtick: 0.2,
				gridcolor: '#E2E8F0',
				zeroline: false,
				tickfont: { size: 9 },
				anchor: lowerXAxis
			};
		}
	}

	return { traces, layout, summary };
}
