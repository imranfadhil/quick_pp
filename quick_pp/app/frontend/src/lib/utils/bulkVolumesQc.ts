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
export type BulkVolQcColorBy = 'phase' | 'tier' | 'zone' | 'drt' | 'depth';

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
	/** Global log sample indices for 1-click lasso highlighting on well plot & crossplots. */
	sampleIndices?: number[];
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
	/** Median BVW (Phi * Sw) across pay samples (Sw <= swPayCutoff & Phi >= phitCutoff). */
	medianPayBvw: number | null;
	/** Median irreducible BVW (Phi * SWIRR) across pay samples when SWIRR is available. */
	medianPayBvwIrr: number | null;
	/** Percentage of pay samples with excess free water (Sw > SWIRR + 0.08). */
	freeWaterPayPct: number | null;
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
	/** Depth unit label ('m' or 'ft') for Depth colorscale bar. */
	depthUnit?: string;
	/** Convert depth from meters to display unit for Depth colorscale bar. */
	depthToDisplay?: (depthM: number) => number;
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
	water: { label: 'Water', color: '#38BDF8' },
	non_reservoir: { label: 'Non-Reservoir', color: BULK_VOL_COLORS.nonResHex }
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

function buildBucklesIsoTraces(
	yMax: number,
	xaxis = 'x',
	yaxis = 'y'
): { traces: any[]; annotations: any[] } {
	const traces: any[] = [];
	const annotations: any[] = [];
	const swGrid: number[] = [];
	for (let k = 2; k <= 100; k++) swGrid.push(k / 100);

	// Keep iso-line labels uncluttered by dropping tightly spaced 0.06 when yMax is wide
	const isoValues =
		yMax >= 0.45 ? ([0.02, 0.04, 0.08, 0.12, 0.16, 0.2] as const) : BUCKLES_ISO_VALUES;

	for (const bvw of isoValues) {
		if (bvw >= yMax) continue;
		const xs: number[] = [];
		const ys: number[] = [];
		for (const sw of swGrid) {
			const phi = bvw / sw;
			if (phi <= yMax) {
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
			x: 1.008,
			y: bvw,
			text: `${bvw.toFixed(2)}`,
			xanchor: 'left',
			yanchor: 'middle',
			showarrow: false,
			font: { size: 8, color: '#64748B' }
		});
	}
	return { traces, annotations };
}

function buildMobilityReferenceTraces(
	flushExponent: number,
	xaxis = 'x2',
	yaxis = 'y2',
	swPayCutoff?: number
): { traces: any[]; shapes: any[]; annotations: any[] } {
	const traces: any[] = [];
	// Denser sampling near Sw = 0 so the Poupon Sw^c curve renders smoothly without a kink
	const swLine: number[] = [0, 0.001, 0.003, 0.006, 0.01, 0.015, 0.02, 0.03, 0.04];
	for (let k = 3; k <= 50; k++) swLine.push(k / 50);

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

	// Semantic regime zones:
	// - Entire upper-left triangle ABOVE MHI = 0.7: emerald tint (Movable HC: Sw / Sxo < 0.7)
	// - Middle wedge between MHI = 0.7 and 1:1: amber tint (Low mobility / residual-dominated)
	// - Lower-right triangle below 1:1: slate tint (Unphysical Sxo < Sw, clamped to 1:1)
	const shapes: any[] = [
		{
			type: 'path',
			xref: xaxis,
			yref: yaxis,
			path: 'M 0 0 L 0 1 L 0.7 1 Z',
			fillcolor: 'rgba(16, 185, 129, 0.095)',
			line: { width: 0 },
			layer: 'below'
		},
		{
			type: 'path',
			xref: xaxis,
			yref: yaxis,
			path: 'M 0 0 L 0.7 1 L 1 1 Z',
			fillcolor: 'rgba(245, 158, 11, 0.085)',
			line: { width: 0 },
			layer: 'below'
		},
		{
			type: 'path',
			xref: xaxis,
			yref: yaxis,
			path: 'M 0 0 L 1 0 L 1 1 Z',
			fillcolor: 'rgba(226, 232, 240, 0.52)',
			line: { width: 0 },
			layer: 'below'
		}
	];

	const annotations: any[] = [
		{
			xref: xaxis,
			yref: yaxis,
			x: 0.03,
			y: 0.56,
			xanchor: 'left',
			yanchor: 'middle',
			text: '<b>MOVABLE HC</b><br>MHI &lt; 0.7',
			showarrow: false,
			bgcolor: 'rgba(236, 253, 245, 0.88)',
			bordercolor: 'rgba(16, 185, 129, 0.45)',
			borderwidth: 1,
			borderpad: 3,
			font: { size: 8, color: '#065F46' }
		},
		{
			xref: xaxis,
			yref: yaxis,
			x: 0.25,
			y: Math.min(0.95, Math.pow(0.25, flushExponent) + 0.045),
			text: `Poupon ref (Sw^${flushExponent.toFixed(2)})`,
			showarrow: false,
			font: { size: 8, color: '#6D28D9' }
		},
		{
			xref: xaxis,
			yref: yaxis,
			x: 0.46,
			y: 0.7,
			text: '▲ Movable · MHI = 0.7',
			showarrow: false,
			textangle: -40,
			font: { size: 8, color: '#047857' }
		},
		{
			xref: xaxis,
			yref: yaxis,
			x: 0.8,
			y: 0.9,
			text: 'Low Mobility<br>(0.7–1.0)',
			showarrow: false,
			bgcolor: 'rgba(255, 251, 235, 0.85)',
			bordercolor: 'rgba(217, 119, 6, 0.35)',
			borderwidth: 1,
			borderpad: 2,
			font: { size: 7.5, color: '#92400E' }
		},
		{
			xref: xaxis,
			yref: yaxis,
			x: 0.76,
			y: 0.22,
			text: 'Sxo &lt; Sw (clamped to 1:1)',
			showarrow: false,
			font: { size: 8.5, color: '#64748B' }
		}
	];

	if (swPayCutoff !== undefined && Number.isFinite(swPayCutoff) && swPayCutoff > 0 && swPayCutoff < 1) {
		shapes.push({
			type: 'line',
			xref: xaxis,
			yref: yaxis,
			x0: swPayCutoff,
			x1: swPayCutoff,
			y0: 0,
			y1: 1,
			line: { color: '#DC2626', width: 1.0, dash: 'dash' }
		});
		annotations.push({
			xref: xaxis,
			yref: yaxis,
			x: swPayCutoff - 0.012,
			y: 0.04,
			xanchor: 'right',
			yanchor: 'bottom',
			text: `Sw_cut ${swPayCutoff.toFixed(2)}`,
			showarrow: false,
			font: { size: 8, color: '#B91C1C' }
		});
	}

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
	const depthUnit = input.depthUnit ?? 'm';
	const depthToDisp = input.depthToDisplay ?? ((d: number) => d);
	const fmtDepth = input.formatDepth ?? ((d: number) => `${depthToDisp(d).toFixed(1)}${depthUnit}`);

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
	const swirrVis = pickVis('SWIRR');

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
	const floorClampedIndices: number[] = [];
	const ceilClampedIndices: number[] = [];
	const badholeDegradedIndices: number[] = [];
	const obmIndices: number[] = [];
	const freeWaterPayIndices: number[] = [];
	const payBvwSamples: number[] = [];
	const payBvwIrrSamples: number[] = [];
	let payWithSwirrCount = 0;
	const phiCut = input.phitCutoff ?? 0.05;
	const swCut = input.swPayCutoff ?? 0.65;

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

		const basisPhi = input.basis === 'effective' ? (series.phie[k] ?? phit) : phit;
		const basisSw = input.basis === 'effective' ? (sweVis[k] ?? series.swt[k]) : series.swt[k];
		const rawSwirr = finite(swirrVis[k]);
		if (basisSw !== null && basisPhi >= phiCut && basisSw <= swCut) {
			payBvwSamples.push(basisPhi * basisSw);
			if (rawSwirr !== null) {
				const swiC = Math.max(0, Math.min(1, rawSwirr));
				payWithSwirrCount++;
				payBvwIrrSamples.push(basisPhi * swiC);
				if (basisSw > swiC + 0.08) {
					freeWaterPayIndices.push(gIdx);
				}
			}
		}

		const t = series.tier[k];
		if (series.isObm[k] || t === 0) {
			nObm++;
			obmIndices.push(gIdx);
		} else if (t === 1 || t === 3) {
			if (t === 1) nRxo++;
			else nSxoEst++;
			const swt = series.swt[k];
			const sxot = series.sxot[k];
			if (swt !== null && sxot !== null && swt < 0.9) {
				nTier1Hc++;
				if (sxot <= swt + 1e-4) {
					nFloorClamped++;
					floorClampedIndices.push(gIdx);
				}
				if (sxot >= 1 - 1e-4) {
					nCeilClamped++;
					ceilClampedIndices.push(gIdx);
				}
			}
		} else {
			nPoupon++;
			const bh = finite(badholeVis[k]);
			if (bh !== null && bh >= 0.5) {
				nBadholeDegraded++;
				badholeDegradedIndices.push(gIdx);
			}
		}

		if (!series.isObm[k] && series.bvhRes[k] !== null && series.bvhMov[k] !== null) {
			wbmHcSamples++;
			sumBvhRes += series.bvhRes[k]!;
			sumBvhMov += series.bvhMov[k]!;
			sumBvhcWbm += bvhc;
		}
	}

	payBvwSamples.sort((a, b) => a - b);
	const medianPayBvw =
		payBvwSamples.length >= 3
			? payBvwSamples[Math.floor(payBvwSamples.length / 2)]
			: null;
	payBvwIrrSamples.sort((a, b) => a - b);
	const medianPayBvwIrr =
		payBvwIrrSamples.length >= 3
			? payBvwIrrSamples[Math.floor(payBvwIrrSamples.length / 2)]
			: null;
	const freeWaterPayPct =
		payWithSwirrCount >= 3
			? Math.round((1000 * freeWaterPayIndices.length) / payWithSwirrCount) / 10
			: null;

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
			detail:
				'OBM intervals are collapsed to Total HC (BVHC) and excluded from the Sxo vs. Sw scatter. Click to highlight OBM depths.',
			sampleIndices: obmIndices
		});
	}
	if (nTier1Hc >= 5 && clampedFloorPct >= 25) {
		alerts.push({
			severity: 'warn',
			title: `${nRxo > 0 ? 'Rxo' : 'Sxo'} floor-clamped (${clampedFloorPct}% of pay)`,
			detail:
				'Flushed-zone Sxo hit the Sxo >= Sw floor. Verify downhole Rmf / mud salinity or confirm the interval is not OBM. Click to highlight clamped depths.',
			sampleIndices: floorClampedIndices
		});
	}
	if (nTier1Hc >= 5 && clampedCeilPct >= 35) {
		alerts.push({
			severity: 'warn',
			title: `${nRxo > 0 ? 'Rxo' : 'Sxo'} ceiling-clamped (${clampedCeilPct}% of pay)`,
			detail:
				'Many pay samples hit Sxo = 1.0 (complete flushing or Rmf set too high). Click to highlight clamped depths.',
			sampleIndices: ceilClampedIndices
		});
	}
	if (nBadholeDegraded > 0 && validSamples - nObm > 0 && nBadholeDegraded / (validSamples - nObm) >= 0.08) {
		alerts.push({
			severity: 'warn',
			title: `Badhole masked Rxo (${nBadholeDegraded} pts)`,
			detail: `Micro-resistivity pads masked in washouts; degraded to Poupon Sw^${cExp.toFixed(2)}. Click to highlight badhole depths.`,
			sampleIndices: badholeDegradedIndices
		});
	}
	if (freeWaterPayPct !== null && freeWaterPayIndices.length >= 3 && freeWaterPayPct >= 20) {
		alerts.push({
			severity: 'warn',
			title: `Free water in pay (${freeWaterPayPct}% above SWIRR)`,
			detail:
				'Pay samples exceed SWIRR by > 8 s.u. — indicates transition zone or mobile water-cut risk. Click to highlight depths.',
			sampleIndices: freeWaterPayIndices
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
		medianPayBvw,
		medianPayBvwIrr,
		freeWaterPayPct,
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
	const bucklesYDomain: [number, number] = viewMode === 'dual' ? [0.57, 0.99] : [0, 0.98];
	const lowerYDomain: [number, number] = viewMode === 'dual' ? [0.0, 0.42] : [0, 0.98];
	const lowerXAxis = viewMode === 'dual' ? 'x2' : 'x';
	const lowerYAxis = viewMode === 'dual' ? 'y2' : 'y';

	// Adaptive Porosity ceiling for the Buckles plot (snaps cleanly to 0.30 / 0.40 / 0.50)
	let maxDataPhi = 0;
	for (let k = 0; k < series.n; k++) {
		const p = input.basis === 'effective' ? (series.phie[k] ?? series.phit[k]) : series.phit[k];
		if (p !== null && p > maxDataPhi) maxDataPhi = p;
	}
	const bucklesPhiMax = maxDataPhi <= 0.27 ? 0.3 : maxDataPhi <= 0.37 ? 0.4 : 0.5;
	const bucklesPhiTicks =
		bucklesPhiMax === 0.3
			? [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
			: bucklesPhiMax === 0.4
				? [0, 0.1, 0.2, 0.3, 0.4]
				: [0, 0.1, 0.2, 0.3, 0.4, 0.5];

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

	// Compute depth display range for continuous Depth colorscale (shared across both subplots)
	let minDispDepth = Infinity;
	let maxDispDepth = -Infinity;
	for (let k = 0; k < series.n; k++) {
		const d = depthsVis[k];
		if (d !== null && series.phit[k] !== null) {
			const dd = depthToDisp(d);
			if (dd < minDispDepth) minDispDepth = dd;
			if (dd > maxDispDepth) maxDispDepth = dd;
		}
	}
	const hasDepthRange = Number.isFinite(minDispDepth) && Number.isFinite(maxDispDepth) && maxDispDepth > minDispDepth;

	// 2. Upper Panel: Buckles Plot (Phi vs Sw)
	if (showBuckles) {
		const iso = buildBucklesIsoTraces(bucklesPhiMax, 'x', 'y');
		traces.push(...iso.traces);
		annotations.push(...iso.annotations);

		// Soft pay-window highlight (upper-left: Phi >= phitCutoff & Sw <= swPayCutoff)
		const hasPhiCut =
			input.phitCutoff !== undefined && Number.isFinite(input.phitCutoff) && input.phitCutoff > 0;
		const hasSwCut =
			input.swPayCutoff !== undefined &&
			Number.isFinite(input.swPayCutoff) &&
			input.swPayCutoff > 0 &&
			input.swPayCutoff < 1;

		if (hasPhiCut && hasSwCut) {
			shapes.push({
				type: 'rect',
				xref: 'x',
				yref: 'y',
				x0: 0,
				x1: input.swPayCutoff!,
				y0: input.phitCutoff!,
				y1: bucklesPhiMax,
				fillcolor: 'rgba(22, 163, 74, 0.04)',
				line: { width: 0 },
				layer: 'below'
			});
		}

		if (hasPhiCut) {
			shapes.push({
				type: 'line',
				xref: 'x',
				yref: 'y',
				x0: 0,
				x1: 1,
				y0: input.phitCutoff,
				y1: input.phitCutoff,
				line: { color: '#16A34A', width: 1.1, dash: 'dash' }
			});
			annotations.push({
				xref: 'x',
				yref: 'y',
				x: 0.015,
				y: input.phitCutoff!,
				xanchor: 'left',
				yanchor: 'bottom',
				text: `Φ_cut ${input.phitCutoff!.toFixed(2)}`,
				showarrow: false,
				font: { size: 8, color: '#15803D' }
			});
		}
		if (hasSwCut) {
			shapes.push({
				type: 'line',
				xref: 'x',
				yref: 'y',
				x0: input.swPayCutoff,
				x1: input.swPayCutoff,
				y0: 0,
				y1: bucklesPhiMax,
				line: { color: '#DC2626', width: 1.1, dash: 'dash' }
			});
			annotations.push({
				xref: 'x',
				yref: 'y',
				x: input.swPayCutoff! - 0.012,
				y: bucklesPhiMax * 0.96,
				xanchor: 'right',
				yanchor: 'top',
				text: `Sw_cut ${input.swPayCutoff!.toFixed(2)}`,
				showarrow: false,
				font: { size: 8, color: '#B91C1C' }
			});
		}

		// Median Pay BVW hyperbola (Buckles irreducible trend benchmark)
		if (medianPayBvw !== null && medianPayBvw > 0.002 && medianPayBvw < bucklesPhiMax) {
			const mXs: number[] = [];
			const mYs: number[] = [];
			for (let k = 2; k <= 100; k++) {
				const sw = k / 100;
				const phi = medianPayBvw / sw;
				if (phi <= bucklesPhiMax) {
					mXs.push(sw);
					mYs.push(phi);
				}
			}
			if (mXs.length >= 2) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Median Pay BVW (${medianPayBvw.toFixed(3)})`,
					x: mXs,
					y: mYs,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: '#0284C7', width: 1.6, dash: 'solid' },
					hovertemplate: `Median Pay BVW = ${medianPayBvw.toFixed(3)} v/v<extra></extra>`,
					showlegend: true
				});
			}
		}

		// SWIRR irreducible-water trend on Buckles plot (binned median SWIRR(Phi) locus,
		// falling back to constant median BVW_IRR hyperbola when fewer than 2 bins exist)
		if (series.hasSwirr) {
			const binWidth = 0.02;
			const bins = new Map<number, { swi: number[]; phi: number[] }>();
			for (let k = 0; k < series.n; k++) {
				const swi = finite(swirrVis[k]);
				const p = input.basis === 'effective' ? (series.phie[k] ?? series.phit[k]) : series.phit[k];
				if (swi === null || p === null || p < 0.01) continue;
				const bKey = Math.floor(p / binWidth);
				if (!bins.has(bKey)) bins.set(bKey, { swi: [], phi: [] });
				const b = bins.get(bKey)!;
				b.swi.push(Math.max(0, Math.min(1, swi)));
				b.phi.push(p);
			}
			const locusPts: Array<{ swi: number; phi: number }> = [];
			for (const b of bins.values()) {
				if (b.swi.length < 2) continue;
				const sSorted = [...b.swi].sort((a, c) => a - c);
				const pSorted = [...b.phi].sort((a, c) => a - c);
				locusPts.push({
					swi: sSorted[Math.floor(sSorted.length / 2)],
					phi: pSorted[Math.floor(pSorted.length / 2)]
				});
			}
			locusPts.sort((a, b) => a.phi - b.phi);

			if (locusPts.length >= 2) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name:
						medianPayBvwIrr !== null
							? `SWIRR Trend (BVW_IRR ${medianPayBvwIrr.toFixed(3)})`
							: 'SWIRR Irreducible Trend',
					x: locusPts.map((pt) => pt.swi),
					y: locusPts.map((pt) => pt.phi),
					xaxis: 'x',
					yaxis: 'y',
					line: { color: '#D97706', width: 1.6, dash: '3px,2px' },
					text: locusPts.map(
						(pt) =>
							`SWIRR: ${pt.swi.toFixed(3)} @ Φ ${pt.phi.toFixed(3)}<br>BVW_IRR: ${(pt.swi * pt.phi).toFixed(3)} v/v`
					),
					hovertemplate: '%{text}<extra></extra>',
					showlegend: true
				});
			} else if (medianPayBvwIrr !== null && medianPayBvwIrr > 0.002 && medianPayBvwIrr < bucklesPhiMax) {
				const iXs: number[] = [];
				const iYs: number[] = [];
				for (let k = 2; k <= 100; k++) {
					const sw = k / 100;
					const phi = medianPayBvwIrr / sw;
					if (phi <= bucklesPhiMax) {
						iXs.push(sw);
						iYs.push(phi);
					}
				}
				if (iXs.length >= 2) {
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `SWIRR (BVW_IRR ${medianPayBvwIrr.toFixed(3)})`,
						x: iXs,
						y: iYs,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#D97706', width: 1.6, dash: '3px,2px' },
						hovertemplate: `Median BVW_IRR = ${medianPayBvwIrr.toFixed(3)} v/v<extra></extra>`,
						showlegend: true
					});
				}
			}
		}

		if (colorBy === 'depth') {
			const xs: number[] = [];
			const ys: number[] = [];
			const cs: number[] = [];
			const idxs: number[] = [];
			const texts: string[] = [];
			for (let k = 0; k < series.n; k++) {
				const gIdx = vis[k];
				const phiVal = input.basis === 'effective' ? (series.phie[k] ?? series.phit[k]) : series.phit[k];
				const swVal = input.basis === 'effective' ? (sweVis[k] ?? series.swt[k]) : series.swt[k];
				const d = depthsVis[k];
				if (phiVal === null || swVal === null || d === null) continue;
				const zName = resolveZoneName(gIdx, d, input.zonesColumn, sortedTops);
				const bvwVal = series.bvw[k] ?? phiVal * swVal;
				const movStr = series.isObm[k]
					? `OBM Tot HC: ${(series.bvhc[k] ?? 0).toFixed(3)}`
					: `Mov HC: ${(series.bvhMov[k] ?? 0).toFixed(3)} · Res: ${(series.bvhRes[k] ?? 0).toFixed(3)}`;
				xs.push(swVal);
				ys.push(phiVal);
				cs.push(depthToDisp(d));
				idxs.push(gIdx);
				texts.push(
					`<b>${fmtDepth(d)}</b> (${zName})<br>` +
						`${phiLabel}: ${phiVal.toFixed(3)} | ${swLabel}: ${swVal.toFixed(3)} | BVW: ${bvwVal.toFixed(3)}<br>` +
						`CBW: ${(series.cbw[k] ?? 0).toFixed(3)} · Eff W: ${(series.bvwe[k] ?? 0).toFixed(3)}<br>${movStr}`
				);
			}
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Samples (by Depth)',
				x: xs,
				y: ys,
				xaxis: 'x',
				yaxis: 'y',
				customdata: idxs,
				text: texts,
				hovertemplate: '%{text}<extra></extra>',
				marker: {
					color: cs,
					colorscale: 'Viridis',
					reversescale: true,
					cmin: hasDepthRange ? minDispDepth : undefined,
					cmax: hasDepthRange ? maxDispDepth : undefined,
					size: 5.5,
					opacity: 0.84,
					line: { color: '#FFFFFF', width: 0.35 },
					showscale: true,
					colorbar: {
						title: { text: `Depth (${depthUnit})`, side: 'right', font: { size: 9, color: '#334155' } },
						thickness: 10,
						len: viewMode === 'dual' ? 0.56 : 0.78,
						y: viewMode === 'dual' ? 0.5 : 0.5,
						x: 1.07,
						tickfont: { size: 8.5, color: '#475569' }
					}
				},
				showlegend: false
			});
		} else {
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
				const drt = finite(drtVis[k]);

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
			const ref = buildMobilityReferenceTraces(cExp, lowerXAxis, lowerYAxis, input.swPayCutoff);
			traces.push(...ref.traces);
			shapes.push(...ref.shapes);
			annotations.push(...ref.annotations);

			if (colorBy === 'depth') {
				const xs: number[] = [];
				const ys: number[] = [];
				const cs: number[] = [];
				const idxs: number[] = [];
				const texts: string[] = [];
				for (let k = 0; k < series.n; k++) {
					if (series.isObm[k]) continue;
					const gIdx = vis[k];
					const swVal =
						input.basis === 'effective' ? (sweVis[k] ?? series.swt[k]) : series.swt[k];
					const sxoVal =
						input.basis === 'effective' ? (sxoeVis[k] ?? series.sxot[k]) : series.sxot[k];
					const d = depthsVis[k];
					if (swVal === null || sxoVal === null || d === null) continue;
					const tier = series.tier[k];
					const mhi = sxoVal > 1e-4 ? Math.min(1, swVal / sxoVal) : 1;
					const tierTxt =
						tier === 1 ? 'Tier 1 (Rxo)' : tier === 3 ? 'SXO_EST*' : `Tier 2 (Sw^${cExp.toFixed(2)})`;
					xs.push(swVal);
					ys.push(sxoVal);
					cs.push(depthToDisp(d));
					idxs.push(gIdx);
					texts.push(
						`<b>${fmtDepth(d)}</b> · ${tierTxt}<br>` +
							`${swLabel}: ${swVal.toFixed(3)} | ${sxoLabel}: ${sxoVal.toFixed(3)} | MHI: ${mhi.toFixed(2)}<br>` +
							`Mov HC: ${(series.bvhMov[k] ?? 0).toFixed(3)} | Res HC: ${(series.bvhRes[k] ?? 0).toFixed(3)} v/v`
					);
				}
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: 'Mobility (by Depth)',
					x: xs,
					y: ys,
					xaxis: lowerXAxis,
					yaxis: lowerYAxis,
					customdata: idxs,
					text: texts,
					hovertemplate: '%{text}<extra></extra>',
					marker: {
						color: cs,
						colorscale: 'Viridis',
						reversescale: true,
						cmin: hasDepthRange ? minDispDepth : undefined,
						cmax: hasDepthRange ? maxDispDepth : undefined,
						size: 5.5,
						opacity: 0.84,
						line: { color: '#FFFFFF', width: 0.35 },
						showscale: !showBuckles,
						colorbar: !showBuckles
							? {
									title: { text: `Depth (${depthUnit})`, side: 'right', font: { size: 9, color: '#334155' } },
									thickness: 10,
									len: 0.78,
									x: 1.04,
									tickfont: { size: 8.5, color: '#475569' }
								}
							: undefined
					},
					showlegend: false
				});
			} else {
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
					const isClampedFloor = (tier === 1 || tier === 3) && swVal < 0.9 && sxoVal <= swVal + 1e-4;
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
						label = 'Clamped (Sxo=Sw)';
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
	}

	// Subplot title annotations (padded inside margin.t so titles are never clipped)
	const bucklesTitle = `<b>Buckles Plot</b> (${phiLabel} vs ${swLabel} · constant-BVW hyperbolas)`;
	const lowerTitle = isPureObm
		? '<b>Zonal Bulk-Volume Breakdown</b> (OBM collapsed to Total HC)'
		: `<b>Flushed-Zone Mobility QC</b> (${sxoLabel} vs ${swLabel} · MHI = 0.7 & Poupon)`;

	if (viewMode === 'dual') {
		annotations.push(
			{
				xref: 'paper',
				yref: 'paper',
				x: 0.0,
				y: 1.015,
				xanchor: 'left',
				yanchor: 'bottom',
				showarrow: false,
				text: bucklesTitle,
				font: { size: 10.5, color: '#0F172A' }
			},
			{
				xref: 'paper',
				yref: 'paper',
				x: 0.0,
				y: 0.445,
				xanchor: 'left',
				yanchor: 'bottom',
				showarrow: false,
				text: lowerTitle,
				font: { size: 10.5, color: '#0F172A' }
			}
		);
	} else {
		annotations.push({
			xref: 'paper',
			yref: 'paper',
			x: 0.0,
			y: 1.015,
			xanchor: 'left',
			yanchor: 'bottom',
			showarrow: false,
			text: showBuckles ? bucklesTitle : lowerTitle,
			font: { size: 10.5, color: '#0F172A' }
		});
	}

	const layout: Record<string, any> = {
		autosize: true,
		paper_bgcolor: '#FFFFFF',
		plot_bgcolor: '#FFFFFF',
		hovermode: 'closest',
		dragmode: 'lasso',
		barmode: isPureObm ? 'stack' : undefined,
		margin: {
			l: isPureObm && !showBuckles ? 78 : 54,
			r: colorBy === 'depth' ? (showBuckles ? 74 : 58) : showBuckles ? 34 : 18,
			t: 38,
			b: 42
		},
		legend: {
			orientation: 'h',
			x: 0,
			y: -0.1,
			font: { size: 9, color: '#334155' },
			itemsizing: 'constant'
		},
		shapes,
		annotations
	};

	const satTicks = {
		tickmode: 'array' as const,
		tickvals: [0, 0.2, 0.4, 0.6, 0.8, 1.0],
		ticktext: ['0', '0.2', '0.4', '0.6', '0.8', '1.0']
	};

	if (showBuckles) {
		layout.xaxis = {
			title: { text: `${swLabel} (v/v)`, font: { size: 10, color: '#334155' }, standoff: 6 },
			range: [-0.03, 1.04],
			...satTicks,
			gridcolor: '#E2E8F0',
			zeroline: false,
			tickfont: { size: 9 }
		};
		layout.yaxis = {
			title: { text: `${phiLabel} (v/v)`, font: { size: 10, color: '#334155' }, standoff: 4 },
			domain: bucklesYDomain,
			range: [-bucklesPhiMax * 0.04, bucklesPhiMax * 1.06],
			tickmode: 'array',
			tickvals: bucklesPhiTicks,
			ticktext: bucklesPhiTicks.map((v) => (v === 0 ? '0' : v.toFixed(2).replace(/0$/, ''))),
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
				range: [0, bucklesPhiMax * 1.06],
				tickmode: 'array',
				tickvals: bucklesPhiTicks,
				ticktext: bucklesPhiTicks.map((v) => (v === 0 ? '0' : v.toFixed(2).replace(/0$/, ''))),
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
				range: [-0.03, 1.04],
				...satTicks,
				gridcolor: '#E2E8F0',
				zeroline: false,
				tickfont: { size: 9 },
				anchor: lowerYAxis
			};
			layout[yKey] = {
				title: { text: `${sxoLabel} (v/v)`, font: { size: 10, color: '#334155' }, standoff: 4 },
				domain: lowerYDomain,
				range: [-0.04, 1.06],
				...satTicks,
				gridcolor: '#E2E8F0',
				zeroline: false,
				tickfont: { size: 9 },
				anchor: lowerXAxis
			};
		}
	}

	return { traces, layout, summary };
}
