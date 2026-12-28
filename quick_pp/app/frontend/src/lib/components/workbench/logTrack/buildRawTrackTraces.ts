import { untrack } from 'svelte';
import { wellData } from '$lib/state/wellData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import {
	GR_EARTH_SHADE_BANDS,
	PETRO_COLORS,
	getFluidVisualEncoding,
} from '$lib/utils/petrophysicsColors';
import {
	buildCaliBsFillSeries,
	caliInToTrack1X,
	rhobToTrack3X,
} from '$lib/utils/trackLayout';
import type { LogTrackBuildCtx, LogTrackBuildShared } from './types';

export function buildRawTrackTraces(ctx: LogTrackBuildCtx): LogTrackBuildShared | null {
	const {
		opts,
		DRHO_ALIASES,
		DTC_ALIASES,
		PEF_ALIASES,
		POTA_ALIASES,
		RM_ALIASES,
		RS_ALIASES,
		RT_ALIASES,
		RXO_ALIASES,
		THOR_ALIASES,
		URAN_ALIASES,
		effectiveDepthIndex,
		enhancedOverlayActive,
		getWellTvdssArray,
		hasCgr,
		hasPota,
		hasSp,
		hasThor,
		hasTvdss,
		hasUran,
		hcCorrectionActive,
		imputedOverlayActive,
		mdToTvdss,
		rhobScale,
		showBadholeRecon,
		showDtc,
		showEnvCorrections,
		showSp,
		showSpectralGr,
		showToc,
		spCurveKey,
		spTrackRange,
		tsOverlayActive,
		yRange,
	} = ctx;

	const fluidEnc = getFluidVisualEncoding(opts?.paletteMode ?? 'standard');
	// Clone into a plain (non-Proxy) array inside untrack so Plotly never mutates or tracks Svelte's $state Proxy
	const currentYRange: [number, number] = untrack(() => [yRange[0], yRange[1]]);
	const indices = wellData.visibleIndices;
	const deptAll = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
	const tvdssAll = getWellTvdssArray();
	const plotDepthsAll: number[] =
		effectiveDepthIndex === 'TVDSS' && hasTvdss
			? deptAll.map((d, i) => {
					const tv = tvdssAll && i < tvdssAll.length ? tvdssAll[i] : null;
					if (typeof tv === 'number' && Number.isFinite(tv)) return tv;
					return mdToTvdss(d);
				})
			: deptAll;
	const depth = indices.map((i) => plotDepthsAll[i]);
	if (depth.length === 0) return null;

	const pick = (mnemonic: string): (number | null)[] => {
		const arr = wellData.curves[mnemonic];
		if (!arr) return [];
		return indices.map((i) => (Number.isFinite(arr[i]) ? arr[i] : null));
	};

	// Detect depth discontinuities (e.g. filtered-out intermediate zones or missing depth intervals)
	// so neither curve lines nor polygon fills bridge across gaps.
	let stepSum = 0;
	let stepCount = 0;
	for (let k = 1; k < indices.length && stepCount < 200; k++) {
		if (indices[k] === indices[k - 1] + 1) {
			const dd = Math.abs(plotDepthsAll[indices[k]] - plotDepthsAll[indices[k - 1]]);
			if (Number.isFinite(dd) && dd > 1e-4 && dd < 5) {
				stepSum += dd;
				stepCount++;
			}
		}
	}
	const nominalStep = stepCount > 0 ? stepSum / stepCount : 0.1524;
	const gapThreshold = Math.max(nominalStep * 3.5, 0.8);

	const segments: Array<{ start: number; end: number }> = [];
	let segStart = 0;
	for (let k = 1; k < indices.length; k++) {
		const prevRaw = indices[k - 1];
		const curRaw = indices[k];
		const dPrev = plotDepthsAll[prevRaw];
		const dCur = plotDepthsAll[curRaw];
		const isIndexJump = curRaw !== prevRaw + 1;
		const isDepthJump =
			!Number.isFinite(dPrev) ||
			!Number.isFinite(dCur) ||
			Math.abs(dCur - dPrev) > gapThreshold;
		if (isIndexJump || isDepthJump) {
			segments.push({ start: segStart, end: k - 1 });
			segStart = k;
		}
	}
	segments.push({ start: segStart, end: indices.length - 1 });

	// Decimate SVG traces on ultra-dense wells (>2500 rows) so all 7 tracks render purely in
	// crisp SVG ('scatter') without WebGL ('scattergl') buffer clear warnings or context overhead,
	// while preserving exact segment boundaries and inserting dual gap-sentinel rows at
	// [prevEndDepth, nextStartDepth] so lines break (null) and fills pinch horizontally to 0.
	const svgStride = depth.length > 2500 ? Math.ceil(depth.length / 2500) : 1;
	// Preserve badhole/infill splice transition indices and their immediate good-hole anchors
	// even when svgStride > 1 so Track 3 overlays always connect cleanly at washout shoulders.
	const pinVisIndices = new Set<number>();
	if (svgStride > 1) {
		const denFlagPin = pick('DEN_CORR_FLAG');
		const neuFlagPin = pick('NEU_CORR_FLAG');
		for (const flgArr of [denFlagPin, neuFlagPin]) {
			for (let k = 0; k < flgArr.length; k++) {
				const curOn = flgArr[k] !== null && (flgArr[k] as number) >= 0.5;
				const prevOn = k > 0 && flgArr[k - 1] !== null && (flgArr[k - 1] as number) >= 0.5;
				if (curOn !== prevOn) {
					pinVisIndices.add(k);
					if (k > 0) pinVisIndices.add(k - 1);
				}
			}
		}
	}
	const sampleGrid: Array<{ depth: number; visIdx: number; visEndIdx: number }> = [];
	for (let s = 0; s < segments.length; s++) {
		const seg = segments[s];
		if (s > 0) {
			const prevEndDepth = depth[segments[s - 1].end];
			const curStartDepth = depth[seg.start];
			sampleGrid.push({ depth: prevEndDepth, visIdx: -1, visEndIdx: -1 });
			sampleGrid.push({ depth: curStartDepth, visIdx: -1, visEndIdx: -1 });
		}
		for (let i = seg.start; i <= seg.end; i += svgStride) {
			const endIdx = Math.min(seg.end + 1, i + svgStride);
			sampleGrid.push({ depth: depth[i], visIdx: i, visEndIdx: endIdx });
			if (pinVisIndices.size > 0 && svgStride > 1) {
				for (let j = i + 1; j < endIdx; j++) {
					if (pinVisIndices.has(j)) {
						sampleGrid.push({ depth: depth[j], visIdx: j, visEndIdx: j + 1 });
					}
				}
			}
		}
		if (sampleGrid[sampleGrid.length - 1].visIdx !== seg.end) {
			sampleGrid.push({ depth: depth[seg.end], visIdx: seg.end, visEndIdx: seg.end + 1 });
		}
	}

	const svgDepth = sampleGrid.map((g) => g.depth);
	const decimateSvg = <T,>(arr: T[]): (T | null)[] =>
		sampleGrid.map((g) => (g.visIdx >= 0 ? arr[g.visIdx] : null));

	// Helper to pinch single 'tozerox' / baseline fills horizontally at the exact start and end
	// depth of every valid interval so null or filtered-out gaps never form diagonal fill ramps.
	const buildZeroPinchedFill = (
		vals: (number | null)[],
		depths: number[],
		baseline = 0
	): { x: number[]; y: number[] } => {
		const fx: number[] = [];
		const fy: number[] = [];
		const n = depths.length;
		const isValid = (idx: number) =>
			idx >= 0 &&
			idx < n &&
			vals[idx] !== null &&
			Number.isFinite(vals[idx]!) &&
			Number.isFinite(depths[idx]);
		for (let i = 0; i < n; i++) {
			const d = depths[i];
			if (!Number.isFinite(d)) continue;
			if (isValid(i)) {
				const v = vals[i]!;
				if (!isValid(i - 1)) {
					fx.push(baseline);
					fy.push(d);
				}
				fx.push(v);
				fy.push(d);
				if (!isValid(i + 1)) {
					fx.push(baseline);
					fy.push(d);
				}
			} else {
				fx.push(baseline);
				fy.push(d);
			}
		}
		return { x: fx, y: fy };
	};

	// Helper to pinch 'tonextx' pair fills (e.g. GAS_XOVER, PHIT_SAND_UPLIFT) so base === top
	// at the exact boundary depths of every valid interval, leaving empty gaps with zero area.
	const buildPairPinchedFill = (
		baseVals: (number | null)[],
		topVals: (number | null)[],
		depths: number[],
		fallbackVal = 0
	): { baseX: number[]; topX: number[]; y: number[] } => {
		const baseX: number[] = [];
		const topX: number[] = [];
		const fy: number[] = [];
		const n = depths.length;
		const isValid = (idx: number) =>
			idx >= 0 &&
			idx < n &&
			baseVals[idx] !== null &&
			Number.isFinite(baseVals[idx]!) &&
			topVals[idx] !== null &&
			Number.isFinite(topVals[idx]!) &&
			Number.isFinite(depths[idx]);
		let lastPinch = fallbackVal;
		for (let i = 0; i < n; i++) {
			if (baseVals[i] !== null && Number.isFinite(baseVals[i]!)) {
				lastPinch = baseVals[i]!;
				break;
			}
		}
		for (let i = 0; i < n; i++) {
			const d = depths[i];
			if (!Number.isFinite(d)) continue;
			if (isValid(i)) {
				const b = baseVals[i]!;
				const t = topVals[i]!;
				lastPinch = b;
				if (!isValid(i - 1)) {
					baseX.push(b);
					topX.push(b);
					fy.push(d);
				}
				baseX.push(b);
				topX.push(t);
				fy.push(d);
				if (!isValid(i + 1)) {
					baseX.push(b);
					topX.push(b);
					fy.push(d);
				}
			} else {
				baseX.push(lastPinch);
				topX.push(lastPinch);
				fy.push(d);
			}
		}
		return { baseX, topX, y: fy };
	};

	const traces: any[] = [];

	// Track 1 (xaxis): GR (0-200) with Earth-Shade bands (light low GR -> dark high GR), CALI (6-16), SP
	const gr = pick('GR');
	if (gr.length) {
		const grForFill = decimateSvg(gr);
		const grPinched = buildZeroPinchedFill(grForFill, svgDepth, 0);
		for (let b = 0; b < GR_EARTH_SHADE_BANDS.length; b++) {
			const band = GR_EARTH_SHADE_BANDS[b];
			const clampedGr = grPinched.x.map((v) => Math.max(0, Math.min(v, band.maxGr)));
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `GR_BAND_${band.maxGr}`,
				x: clampedGr,
				y: grPinched.y,
				xaxis: 'x',
				yaxis: 'y',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				fill: b === 0 ? 'tozerox' : 'tonextx',
				fillcolor: band.fillRgba,
				hoverinfo: 'skip',
				showlegend: false
			});
		}

		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'GR',
			x: grForFill,
			y: svgDepth,
			xaxis: 'x',
			yaxis: 'y',
			line: { color: PETRO_COLORS.gr, width: 1.4 },
			hovertemplate: 'GR: %{x:.1f} gAPI<extra></extra>'
		});
		const grEnvCorr = pick('GR_ENV_CORR');
		if (showEnvCorrections && grEnvCorr.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GR_ENV_CORR',
				x: decimateSvg(grEnvCorr),
				y: svgDepth,
				xaxis: 'x',
				yaxis: 'y',
				line: { color: PETRO_COLORS.gr, width: 1.7, dash: 'dash' },
				hovertemplate: 'GR_ENV_CORR: %{x:.1f} gAPI<extra></extra>'
			});
		}
		const grEnh = pick('GR_ENH');
		if (enhancedOverlayActive && grEnh.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'GR_ENH',
				x: decimateSvg(grEnh),
				y: svgDepth,
				xaxis: 'x',
				yaxis: 'y',
				line: { color: '#16A34A', width: 1.1 },
				hovertemplate: 'GR_ENH: %{x:.1f} gAPI<extra></extra>'
			});
		}
		if (imputedOverlayActive) {
			const grImp = pick('GR_IMP');
			const grImpFlag = pick('GR_IMP_FLAG');
			if (grImp.some((v) => v !== null) && grImpFlag.some((v) => v !== null && v >= 0.5)) {
				const grRawBase = pick('GR');
				const grImpMasked = grImp.map((val, k) => {
					const isF = grImpFlag[k] !== null && grImpFlag[k]! >= 0.5;
					if (isF) return val;
					const adj =
						(k > 0 && grImpFlag[k - 1] !== null && grImpFlag[k - 1]! >= 0.5) ||
						(k + 1 < grImp.length && grImpFlag[k + 1] !== null && grImpFlag[k + 1]! >= 0.5);
					return adj ? (grRawBase[k] !== null ? grRawBase[k] : val) : null;
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'GR_IMP',
					x: decimateSvg(grImpMasked),
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					connectgaps: false,
					line: { color: '#0284C7', width: 2.0, dash: '4px,2px' },
					hovertemplate: 'GR_IMP (Imputed): %{x:.1f} gAPI<extra></extra>'
				});
			}
		}
		const showVshBaselines =
			workbench.singleWellStep === 'litho-poro' ||
			workbench.crossplotTemplateOverride === 'vsh-qc';
		if (showVshBaselines) {
			const grCleanLine = pick('GR_CLEAN_LINE');
			const grShaleLine = pick('GR_SHALE_LINE');
			if (grCleanLine.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'GR_CLEAN',
					x: decimateSvg(grCleanLine),
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: '#D97706', width: 1.4, dash: 'dash' },
					hovertemplate: 'GR Clean: %{x:.1f} gAPI<extra></extra>'
				});
			}
			if (grShaleLine.some((v) => v !== null)) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'GR_SHALE',
					x: decimateSvg(grShaleLine),
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: '#059669', width: 1.4, dash: 'dash' },
					hovertemplate: 'GR Shale: %{x:.1f} gAPI<extra></extra>'
				});
			}
		}
	}

	// Track 1 Spectral GR overlay (POTA: 0-10%, THOR: 0-50 ppm, URAN: 0-20 ppm, CGR: 0-200 gAPI)
	if (showSpectralGr) {
		if (hasCgr) {
			const cgrArr = pick('CGR');
			if (cgrArr.length > 0 && cgrArr.some((v) => v !== null && v > 0)) {
				const cgrDec = decimateSvg(cgrArr);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'CGR',
					x: cgrDec,
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: PETRO_COLORS.cgr, width: 1.2, dash: 'dash' },
					hovertemplate: 'CGR: %{x:.1f} gAPI<extra></extra>'
				});
			}
		}

		if (hasPota) {
			let potaData: (number | null)[] = [];
			for (const mnem of POTA_ALIASES) {
				const p = pick(mnem);
				if (p.some((v) => v !== null && v > 0)) {
					potaData = p;
					break;
				}
			}
			if (potaData.length > 0) {
				const potaDec = decimateSvg(potaData);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'POTA',
					x: potaDec.map((v) =>
						v !== null ? Math.max(0, Math.min(200, v * 20.0)) : null
					), // 0-10% -> 0-200
					customdata: potaDec,
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: PETRO_COLORS.pota, width: 1.2 },
					hovertemplate: 'POTA: %{customdata:.2f} %<extra></extra>'
				});
			}
		}

		if (hasThor) {
			let thorData: (number | null)[] = [];
			for (const mnem of THOR_ALIASES) {
				const p = pick(mnem);
				if (p.some((v) => v !== null && v > 0)) {
					thorData = p;
					break;
				}
			}
			if (thorData.length > 0) {
				const thorDec = decimateSvg(thorData);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'THOR',
					x: thorDec.map((v) =>
						v !== null ? Math.max(0, Math.min(200, v * 4.0)) : null
					), // 0-50 ppm -> 0-200
					customdata: thorDec,
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: PETRO_COLORS.thor, width: 1.2, dash: 'dash' },
					hovertemplate: 'THOR: %{customdata:.1f} ppm<extra></extra>'
				});
			}
		}

		if (hasUran) {
			let uranData: (number | null)[] = [];
			for (const mnem of URAN_ALIASES) {
				const p = pick(mnem);
				if (p.some((v) => v !== null && v > 0)) {
					uranData = p;
					break;
				}
			}
			if (uranData.length > 0) {
				const uranDec = decimateSvg(uranData);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'URAN',
					x: uranDec.map((v) =>
						v !== null ? Math.max(0, Math.min(200, v * 10.0)) : null
					), // 0-20 ppm -> 0-200
					customdata: uranDec,
					y: svgDepth,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: PETRO_COLORS.uran, width: 1.2, dash: 'dot' },
					hovertemplate: 'URAN: %{customdata:.1f} ppm<extra></extra>'
				});
			}
		}
	}
	const cali = pick('CALI');
	const bs = pick('BS');
	const hasBsCurve = bs.some((v) => v !== null);
	const hasCaliCurve = cali.some((v) => v !== null);
	const bsDec = hasBsCurve ? decimateSvg(bs) : [];
	const caliDec = hasCaliCurve ? decimateSvg(cali) : [];

	// Right-half (x = 100..200) CALI vs BS shading:
	// rose/red for washout (CALI > BS), teal for mudcake / tight hole (CALI < BS)
	if (hasBsCurve && hasCaliCurve) {
		const caliFill = buildCaliBsFillSeries(caliDec, bsDec, svgDepth);
		if (caliFill.hasWashout) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'CALI_WASHOUT_BASE',
				x: caliFill.bsX,
				y: caliFill.y,
				xaxis: 'x',
				yaxis: 'y',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'CALI_WASHOUT',
				x: caliFill.washoutX,
				y: caliFill.y,
				xaxis: 'x',
				yaxis: 'y',
				fill: 'tonextx',
				fillcolor: 'rgba(239, 68, 68, 0.30)',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
		}
		if (caliFill.hasMudcake) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'CALI_MUDCAKE_BASE',
				x: caliFill.bsX,
				y: caliFill.y,
				xaxis: 'x',
				yaxis: 'y',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'CALI_MUDCAKE',
				x: caliFill.mudcakeX,
				y: caliFill.y,
				xaxis: 'x',
				yaxis: 'y',
				fill: 'tonextx',
				fillcolor: 'rgba(13, 148, 136, 0.28)',
				line: { width: 0, color: 'rgba(0,0,0,0)' },
				hoverinfo: 'skip',
				showlegend: false
			});
		}
	}

	if (hasBsCurve) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'BS',
			x: bsDec.map((v) => caliInToTrack1X(v)),
			customdata: bsDec,
			y: svgDepth,
			xaxis: 'x',
			yaxis: 'y',
			line: { color: '#475569', width: 1.05, dash: '4px,2px' },
			hovertemplate: 'BS: %{customdata:.2f} in<extra></extra>'
		});
	}
	if (hasCaliCurve) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'CALI',
			x: caliDec.map((v) => caliInToTrack1X(v)), // mapped onto right half 100-200 (6-16 in)
			customdata: caliDec,
			y: svgDepth,
			xaxis: 'x',
			yaxis: 'y',
			line: { color: '#1E293B', width: 1.15 },
			hovertemplate: 'CALI: %{customdata:.2f} in<extra></extra>'
		});
	}
	if (hasSp && showSp && spCurveKey) {
		const spArr = pick(spCurveKey);
		if (spArr.some((v) => v !== null)) {
			const spDec = decimateSvg(spArr);
			const { min: spLo, max: spHi } = spTrackRange;
			const spSpan = Math.max(1e-6, spHi - spLo);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: spCurveKey === 'SP_NORM' ? 'SP_NORM' : 'SP',
				x: spDec.map((v) =>
					v !== null ? Math.max(0, Math.min(200, ((v - spLo) / spSpan) * 200)) : null
				),
				customdata: spDec,
				y: svgDepth,
				xaxis: 'x',
				yaxis: 'y',
				line: { color: PETRO_COLORS.sp, width: 1.25, dash: 'dash' },
				hovertemplate: `${spCurveKey === 'SP_NORM' ? 'SP (detrended)' : 'SP'}: %{customdata:.1f} mV<extra></extra>`
			});
		}
	}
	const badholeArr =
		pick('BADHOLE').length > 0
			? pick('BADHOLE')
			: pick('BAD_HOLE').length > 0
				? pick('BAD_HOLE')
				: pick('BAD_HOLE_FLAG');
	if (badholeArr.some((v) => v !== null && v >= 0.5)) {
		// Use continuous 200 baseline and step to 186 only where BADHOLE >= 0.5
		// so Plotly 'tonextx' never bridges across unflagged (null) or gap-sentinel intervals.
		// Max-pool over svgStride so thin badhole flags are preserved without 50k+ SVG vertices.
		const bhBase = new Array(svgDepth.length).fill(200);
		const bhTop = sampleGrid.map((g) => {
			if (g.visIdx < 0) return 200;
			for (let j = g.visIdx; j < g.visEndIdx; j++) {
				const v = badholeArr[j];
				if (v !== null && v >= 0.5) return 186;
			}
			return 200;
		});
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'BADHOLE_BASE',
			x: bhBase,
			y: svgDepth,
			xaxis: 'x',
			yaxis: 'y',
			line: { width: 0, color: 'rgba(0,0,0,0)', shape: 'hv' },
			hoverinfo: 'skip',
			showlegend: false
		});
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'BADHOLE',
			x: bhTop,
			y: svgDepth,
			xaxis: 'x',
			yaxis: 'y',
			fill: 'tonextx',
			fillcolor: fluidEnc.badhole.fillcolor,
			...(fluidEnc.badhole.fillpattern ? { fillpattern: fluidEnc.badhole.fillpattern } : {}),
			line: { width: 0, color: 'rgba(0,0,0,0)', shape: 'hv' },
			hoverinfo: 'skip',
			showlegend: false
		});
	}

	// Track 2 (xaxis2): Resistivity (Log 0.2 - 2000 ohm.m)
	// Industry standard 4-curve radial array:
	// Deep (RT, solid red), Medium (RM, dashed blue), Shallow (RS, dotted teal), Flushed-Zone (RXO, dash-dot amber)
	const resistivitySpecs: Array<{
		primary: string;
		aliases: readonly string[];
		color: string;
		dash: string;
		width: number;
	}> = [
		{
			primary: 'RT',
			aliases: RT_ALIASES.slice(1),
			color: PETRO_COLORS.rt,
			dash: 'solid',
			width: 1.4
		},
		{
			primary: 'RM',
			aliases: RM_ALIASES.slice(1),
			color: PETRO_COLORS.rm,
			dash: '4px,2px',
			width: 1.3
		},
		{
			primary: 'RS',
			aliases: RS_ALIASES.slice(1),
			color: PETRO_COLORS.rs,
			dash: 'dot',
			width: 1.25
		},
		{
			primary: 'RXO',
			aliases: RXO_ALIASES.slice(1),
			color: PETRO_COLORS.rxo,
			dash: 'dashdot',
			width: 1.25
		}
	];

	const resolvedRes: Array<{
		spec: (typeof resistivitySpecs)[number];
		activeMnem: string;
		arr: Array<number | null>;
	}> = [];
	for (const spec of resistivitySpecs) {
		let activeMnem = spec.primary;
		let arr = pick(spec.primary);
		if (!arr.some((v) => v !== null && v > 0)) {
			for (const alias of spec.aliases) {
				const altArr = pick(alias);
				if (altArr.some((v) => v !== null && v > 0)) {
					activeMnem = alias;
					arr = altArr;
					break;
				}
			}
		}
		if (arr.some((v) => v !== null && v > 0)) {
			resolvedRes.push({ spec, activeMnem, arr });
		}
	}

	// Deduplicate legacy alias copies where RS was cloned identically from RXO
	const rxoEntry = resolvedRes.find((r) => r.spec.primary === 'RXO');
	for (const item of resolvedRes) {
		if (item.spec.primary === 'RS' && rxoEntry) {
			let same = true;
			let compared = 0;
			for (let k = 0; k < item.arr.length; k++) {
				const a = item.arr[k];
				const b = rxoEntry.arr[k];
				if (a !== null && b !== null) {
					compared++;
					if (Math.abs(a - b) > 1e-6 * Math.max(1, Math.abs(a))) {
						same = false;
						break;
					}
				} else if (a !== b) {
					same = false;
					break;
				}
			}
			if (same && compared > 0) continue;
		}
		const dimForTs = tsOverlayActive && item.spec.primary !== 'RT';
		const arrDec = decimateSvg(item.arr);
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: item.activeMnem,
			x: arrDec.map((v) => (v !== null && v > 0 ? v : null)),
			y: svgDepth,
			xaxis: 'x2',
			yaxis: 'y',
			opacity: dimForTs ? 0.22 : 1.0,
			line: { color: item.spec.color, width: item.spec.width, dash: item.spec.dash },
			hovertemplate: `${item.activeMnem}: %{x:.2f} ohm.m<extra></extra>`
		});
	}

	const rtEnvCorr = pick('RT_ENV_CORR');
	if (showEnvCorrections && rtEnvCorr.some((v) => v !== null && v > 0)) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'RT_ENV_CORR',
			x: decimateSvg(rtEnvCorr).map((v) => (v !== null && v > 0 ? v : null)),
			y: svgDepth,
			xaxis: 'x2',
			yaxis: 'y',
			line: { color: PETRO_COLORS.rt, width: 1.7, dash: 'dash' },
			hovertemplate: 'RT_ENV_CORR: %{x:.2f} ohm.m<extra></extra>'
		});
	}

	const rxoEst = pick('RXO_EST');
	if (showEnvCorrections && rxoEst.some((v) => v !== null && v > 0)) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'RXO_EST',
			x: decimateSvg(rxoEst).map((v) => (v !== null && v > 0 ? v : null)),
			y: svgDepth,
			xaxis: 'x2',
			yaxis: 'y',
			opacity: tsOverlayActive ? 0.22 : 0.9,
			line: { color: PETRO_COLORS.rxoEst, width: 1.35, dash: '3px,2px' },
			hovertemplate: 'RXO_EST: %{x:.2f} ohm.m<extra></extra>'
		});
	}

	if (imputedOverlayActive) {
		const rtImp = pick('RT_IMP');
		const rtImpFlag = pick('RT_IMP_FLAG');
		if (
			rtImp.some((v) => v !== null && v > 0) &&
			rtImpFlag.some((v) => v !== null && v >= 0.5)
		) {
			const rtBase = pick('RT');
			const rtImpMasked = rtImp.map((val, k) => {
				const isF = rtImpFlag[k] !== null && rtImpFlag[k]! >= 0.5;
				if (isF) return val !== null && val > 0 ? val : null;
				const adj =
					(k > 0 && rtImpFlag[k - 1] !== null && rtImpFlag[k - 1]! >= 0.5) ||
					(k + 1 < rtImp.length && rtImpFlag[k + 1] !== null && rtImpFlag[k + 1]! >= 0.5);
				const b = rtBase[k];
				return adj ? (b !== null && b > 0 ? b : val !== null && val > 0 ? val : null) : null;
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RT_IMP',
				x: decimateSvg(rtImpMasked),
				y: svgDepth,
				xaxis: 'x2',
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#0284C7', width: 2.0, dash: '4px,2px' },
				hovertemplate: 'RT_IMP (Imputed): %{x:.2f} ohm.m<extra></extra>'
			});
		}
	}

	if (tsOverlayActive) {
		const rtMod = pick('RT_MOD');
		if (rtMod.some((v) => v !== null && v > 0)) {
			const rtModDec = decimateSvg(rtMod);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RT_MOD',
				x: rtModDec.map((v) => (v !== null && v > 0 ? v : null)),
				y: svgDepth,
				xaxis: 'x2',
				yaxis: 'y',
				connectgaps: false,
				line: { color: PETRO_COLORS.rtMod, width: 1.65, dash: '4px,2px' },
				hovertemplate: 'RT_MOD (Hagiwara TS): %{x:.2f} ohm.m<extra></extra>'
			});
		}
		const rsandTs = pick('RSAND_TS');
		if (rsandTs.some((v) => v !== null && v > 0)) {
			const rsandDec = decimateSvg(rsandTs);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RSAND_TS',
				x: rsandDec.map((v) => (v !== null && v > 0 ? v : null)),
				y: svgDepth,
				xaxis: 'x2',
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#0D9488', width: 1.6, dash: '2px,2px' },
				hovertemplate: 'RSAND_TS (Sand Lamina): %{x:.2f} ohm.m<extra></extra>'
			});
		}
	}

	// Passey Porosity-Equivalent Resistivity Overlay on Track 2 (when in TOC step or DELTA_LOG_R present)
	const dlogr = pick('DELTA_LOG_R');
	if (showToc && dlogr.some((v) => v !== null)) {
		let rtVals = pick('RT');
		if (!rtVals.some((v) => v !== null && v > 0)) {
			for (const mnem of [
				'RD',
				'RDEP',
				'RDEEP',
				'LLD',
				'AHT90',
				'AT90',
				'ILD',
				'RES_DEEP'
			]) {
				const alt = pick(mnem);
				if (alt.some((v) => v !== null && v > 0)) {
					rtVals = alt;
					break;
				}
			}
		}
		if (rtVals.some((v) => v !== null && v > 0)) {
			const rPoro = rtVals.map((r, i) => {
				const dlr = dlogr[i];
				if (r !== null && r > 0 && dlr !== null && Number.isFinite(dlr)) {
					const val = r / Math.pow(10, dlr);
					return Number.isFinite(val) && val > 0 ? val : null;
				}
				return null;
			});
			if (rPoro.some((v) => v !== null)) {
				const rPoroDec = decimateSvg(rPoro);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'R_poro (Passey)',
					x: rPoroDec.map((v) => (v !== null && v > 0 ? v : null)),
					y: svgDepth,
					xaxis: 'x2',
					yaxis: 'y',
					line: { color: '#0284c7', width: 1.6, dash: '4px,2px' },
					hovertemplate: 'R_poro (Passey Overlay): %{x:.2f} ohm.m<extra></extra>'
				});
			}
		}
	}

	// Track 3 (xaxis3): NPHI (0.45 -> -0.15, right-to-left), RHOB (1.95 -> 2.95, left-to-right),
	// DTC (140 -> 40 us/ft, right-to-left), PEF (0 -> 10 b/e, left-to-right), and DRHO (-0.25 -> 0.25 g/cc, left-to-right)
	// Normalize onto NPHI scale [0.45 -> -0.15]: x_eq = 0.45 - ((val - min) / (max - min)) * 0.6
	const nphi = pick('NPHI');
	const rhob = pick('RHOB');
	const nphiEnvCorr = pick('NPHI_ENV_CORR');
	const rhobEnvCorr = pick('RHOB_ENV_CORR');
	let activeDtcMnem = 'DTC';
	let dtc = pick('DTC');
	if (!dtc.some((v) => v !== null && v > 0)) {
		for (const alias of DTC_ALIASES) {
			const alt = pick(alias);
			if (alt.some((v) => v !== null && v > 0)) {
				activeDtcMnem = alias;
				dtc = alt;
				break;
			}
		}
	}
	let pef = pick('PEF');
	if (!pef.some((v) => v !== null && v >= 0)) {
		for (const alias of PEF_ALIASES.slice(1)) {
			const alt = pick(alias);
			if (alt.some((v) => v !== null && v >= 0)) {
				pef = alt;
				break;
			}
		}
	}
	let drho = pick('DRHO');
	if (!drho.some((v) => v !== null)) {
		for (const alias of DRHO_ALIASES.slice(1)) {
			const alt = pick(alias);
			if (alt.some((v) => v !== null)) {
				drho = alt;
				break;
			}
		}
	}
	const rhobAsNphi = rhob.map((r) => rhobToTrack3X(r, rhobScale));
	const dtcAsNphi = dtc.map((v) =>
		v !== null && v > 0 ? 0.45 - ((140 - v) / (140 - 40)) * 0.6 : null
	);
	const pefAsNphi = pef.map((p) => (p !== null && p >= 0 ? 0.45 - (p / 10.0) * 0.6 : null));
	const drhoAsNphi = drho.map((d) =>
		d !== null ? 0.45 - ((d - -0.25) / (0.25 - -0.25)) * 0.6 : null
	);

	if (nphi.length && rhob.length) {
		// Gas Crossover Shading: fill yellow ONLY where NPHI crosses to the right of RHOB (nphi < rhobAsNphi).
		// Pinch base === top at the exact start and end depths of every valid interval so null/gap intervals show nothing.
		const nphiFill = decimateSvg(nphi);
		const rhobEqFill = decimateSvg(rhobAsNphi);
		const gasTopRaw = svgDepth.map((_, i) => {
			const n = nphiFill[i];
			const rEq = rhobEqFill[i];
			return n !== null && Number.isFinite(n) && rEq !== null && Number.isFinite(rEq)
				? n < rEq
					? rEq
					: n
				: null;
		});
		const gasPinched = buildPairPinchedFill(nphiFill, gasTopRaw, svgDepth, 0.45);
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'GAS_XOVER_BASE',
			x: gasPinched.baseX,
			y: gasPinched.y,
			xaxis: 'x3',
			yaxis: 'y',
			line: { width: 0, color: 'rgba(0,0,0,0)' },
			hoverinfo: 'skip',
			showlegend: false
		});
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'GAS_XOVER',
			x: gasPinched.topX,
			y: gasPinched.y,
			xaxis: 'x3',
			yaxis: 'y',
			fill: 'tonextx',
			fillcolor: fluidEnc.gasXover.fillcolor,
			...(fluidEnc.gasXover.fillpattern ? { fillpattern: fluidEnc.gasXover.fillpattern } : {}),
			line: { width: 0, color: 'rgba(0,0,0,0)' },
			hoverinfo: 'skip',
			showlegend: false
		});
	}

	// Light fill from DRHO = 0 (which maps to 0.15 on Track 3's [0.45 -> -0.15] scale) to DRHO curve
	if (drho.some((v) => v !== null)) {
		const drhoZeroEq = 0.15;
		const drhoPinched = buildZeroPinchedFill(decimateSvg(drhoAsNphi), svgDepth, drhoZeroEq);
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'DRHO_ZERO_BASE',
			x: drhoPinched.y.map(() => drhoZeroEq),
			y: drhoPinched.y,
			xaxis: 'x3',
			yaxis: 'y',
			line: { width: 0, color: 'rgba(0,0,0,0)' },
			hoverinfo: 'skip',
			showlegend: false
		});
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'DRHO_FILL',
			x: drhoPinched.x,
			y: drhoPinched.y,
			xaxis: 'x3',
			yaxis: 'y',
			fill: 'tonextx',
			fillcolor: 'rgba(245, 158, 11, 0.16)',
			line: { width: 0, color: 'rgba(0,0,0,0)' },
			hoverinfo: 'skip',
			showlegend: false
		});
	}

	if (pef.some((v) => v !== null && v >= 0)) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'PEF',
			x: decimateSvg(pefAsNphi),
			customdata: decimateSvg(pef),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: 'rgba(168, 85, 247, 0.55)', width: 1.0, dash: 'dot' },
			hovertemplate: 'PEF: %{customdata:.2f} b/e<extra></extra>'
		});
	}
	if (drho.some((v) => v !== null)) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'DRHO',
			x: decimateSvg(drhoAsNphi),
			customdata: decimateSvg(drho),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: 'rgba(217, 119, 6, 0.6)', width: 1.0, dash: 'dot' },
			hovertemplate: 'DRHO: %{customdata:.3f} g/cc<extra></extra>'
		});
	}
	if (nphi.length) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'NPHI',
			x: decimateSvg(nphi),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: PETRO_COLORS.nphi, width: 1.45, dash: '4px,2px' },
			hovertemplate: 'NPHI: %{x:.3f} v/v<extra></extra>'
		});
	}
	if (showEnvCorrections && nphiEnvCorr.some((v) => v !== null)) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'NPHI_ENV_CORR',
			x: decimateSvg(nphiEnvCorr),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: PETRO_COLORS.nphi, width: 1.7, dash: 'dash' },
			hovertemplate: 'NPHI_ENV_CORR: %{x:.3f} v/v<extra></extra>'
		});
	}
	const nphiEnh = pick('NPHI_ENH');
	if (enhancedOverlayActive && nphiEnh.some((v) => v !== null)) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'NPHI_ENH',
			x: decimateSvg(nphiEnh),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: '#2563EB', width: 1.1 },
			hovertemplate: 'NPHI_ENH: %{x:.3f} v/v<extra></extra>'
		});
	}
	if (rhob.length) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'RHOB',
			x: decimateSvg(rhobAsNphi),
			customdata: decimateSvg(rhob),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: PETRO_COLORS.rhob, width: 1.45 },
			hovertemplate: 'RHOB: %{customdata:.3f} g/cc<extra></extra>'
		});
	}
	if (showEnvCorrections && rhobEnvCorr.some((v) => v !== null)) {
		const rhobEnvAsNphi = rhobEnvCorr.map((r) => rhobToTrack3X(r, rhobScale));
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'RHOB_ENV_CORR',
			x: decimateSvg(rhobEnvAsNphi),
			customdata: decimateSvg(rhobEnvCorr),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: PETRO_COLORS.rhob, width: 1.7, dash: 'dash' },
			hovertemplate: 'RHOB_ENV_CORR: %{customdata:.3f} g/cc<extra></extra>'
		});
	}
	const rhobEnh = pick('RHOB_ENH');
	if (enhancedOverlayActive && rhobEnh.some((v) => v !== null)) {
		const rhobEnhDec = decimateSvg(rhobEnh);
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'RHOB_ENH',
			x: rhobEnhDec.map((r) => rhobToTrack3X(r, rhobScale)),
			customdata: rhobEnhDec,
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: '#DC2626', width: 1.1 },
			hovertemplate: 'RHOB_ENH: %{customdata:.3f} g/cc<extra></extra>'
		});
	}
	if (showDtc && dtc.some((v) => v !== null && v > 0)) {
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: activeDtcMnem,
			x: decimateSvg(dtcAsNphi),
			customdata: decimateSvg(dtc),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: PETRO_COLORS.dt, width: 1.35, dash: '5px,2px,1.5px,2px' },
			hovertemplate: `${activeDtcMnem}: %{customdata:.1f} µs/ft<extra></extra>`
		});
	}
	if (hcCorrectionActive) {
		const nphiHc = pick('NPHI_HC');
		const rhobHc = pick('RHOB_HC');
		if (nphiHc.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI_HC',
				x: decimateSvg(nphiHc),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: '#1D4ED8', width: 1.1, dash: 'dot' },
				hovertemplate: 'NPHI_HC: %{x:.3f}<extra></extra>'
			});
		}
		if (rhobHc.some((v) => v !== null)) {
			const rhobHcDec = decimateSvg(rhobHc);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB_HC',
				x: rhobHcDec.map((r) => rhobToTrack3X(r, rhobScale)),
				customdata: rhobHcDec,
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: '#B91C1C', width: 1.1, dash: 'dot' },
				hovertemplate: 'RHOB_HC: %{customdata:.3f} g/cc<extra></extra>'
			});
		}
	}
	// Helper: mask reconstructed curve strictly to repaired intervals + 1 anchor vertex on each
	// shoulder so Track 3 stays uncluttered in good hole while connecting cleanly at boundaries.
	const maskReconWithAnchors = (
		corrVals: (number | null)[],
		baseVals: (number | null)[],
		flagVals: (number | null)[]
	): (number | null)[] => {
		const nV = corrVals.length;
		const isRep = flagVals.map((f) => f !== null && f >= 0.5);
		return corrVals.map((val, k) => {
			if (isRep[k]) return val;
			const adjRep = (k > 0 && isRep[k - 1]) || (k + 1 < nV && isRep[k + 1]);
			if (adjRep) return baseVals[k] !== null ? baseVals[k] : val;
			return null;
		});
	};
	// Overlay badhole-reconstructed RHOB_DEN_CORR and continuous RHOB_SYN QC curve on Track 3 when present
	const rhobDenCorr = pick('RHOB_DEN_CORR');
	const denCorrFlag = pick('DEN_CORR_FLAG');
	if (
		showBadholeRecon &&
		rhobDenCorr.some((v) => v !== null) &&
		denCorrFlag.some((v) => v !== null && v >= 0.5)
	) {
		const rhobSyn = pick('RHOB_SYN');
		if (rhobSyn.some((v) => v !== null)) {
			const rhobSynDec = decimateSvg(rhobSyn);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB_SYN',
				x: rhobSynDec.map((r) => rhobToTrack3X(r, rhobScale)),
				customdata: rhobSynDec,
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: 'rgba(217, 119, 6, 0.45)', width: 1.0, dash: 'dot' },
				hovertemplate: 'RHOB_SYN (QC): %{customdata:.3f} g/cc<extra></extra>'
			});
		}
		const rhobAnchorSrc = hcCorrectionActive && pick('RHOB_HC').some((v) => v !== null) ? pick('RHOB_HC') : rhob;
		const rhobDenAnchored = maskReconWithAnchors(rhobDenCorr, rhobAnchorSrc, denCorrFlag);
		const rhobDenDec = decimateSvg(rhobDenAnchored);
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'RHOB_DEN_CORR',
			x: rhobDenDec.map((r) => rhobToTrack3X(r, rhobScale)),
			customdata: rhobDenDec,
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			connectgaps: false,
			line: { color: '#D97706', width: 1.5, dash: '4px,2px' },
			hovertemplate: 'RHOB_DEN_CORR: %{customdata:.3f} g/cc<extra></extra>'
		});
	}
	// Overlay badhole-reconstructed NPHI_NEU_CORR and continuous NPHI_SYN QC curve on Track 3 when present
	const nphiNeuCorr = pick('NPHI_NEU_CORR');
	const neuCorrFlag = pick('NEU_CORR_FLAG');
	if (
		showBadholeRecon &&
		nphiNeuCorr.some((v) => v !== null) &&
		neuCorrFlag.some((v) => v !== null && v >= 0.5)
	) {
		const nphiSyn = pick('NPHI_SYN');
		if (nphiSyn.some((v) => v !== null)) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI_SYN',
				x: decimateSvg(nphiSyn),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				line: { color: 'rgba(2, 132, 199, 0.45)', width: 1.0, dash: 'dot' },
				hovertemplate: 'NPHI_SYN (QC): %{x:.3f} v/v<extra></extra>'
			});
		}
		const nphiAnchorSrc = hcCorrectionActive && pick('NPHI_HC').some((v) => v !== null) ? pick('NPHI_HC') : nphi;
		const nphiNeuAnchored = maskReconWithAnchors(nphiNeuCorr, nphiAnchorSrc, neuCorrFlag);
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'NPHI_NEU_CORR',
			x: decimateSvg(nphiNeuAnchored),
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			connectgaps: false,
			line: { color: '#0284C7', width: 1.5, dash: '4px,2px' },
			hovertemplate: 'NPHI_NEU_CORR: %{x:.3f} v/v<extra></extra>'
		});
	}
	// Overlay QA/QC Missing-Data Imputed segments (*_IMP masked to *_IMP_FLAG == 1) on Track 3
	if (imputedOverlayActive) {
		const rhobImp = pick('RHOB_IMP');
		const rhobImpFlag = pick('RHOB_IMP_FLAG');
		if (
			rhobImp.some((v) => v !== null) &&
			rhobImpFlag.some((v) => v !== null && v >= 0.5)
		) {
			const rhobImpAnchored = maskReconWithAnchors(rhobImp, rhob, rhobImpFlag);
			const rhobImpDec = decimateSvg(rhobImpAnchored);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'RHOB_IMP',
				x: rhobImpDec.map((r) => rhobToTrack3X(r, rhobScale)),
				customdata: rhobImpDec,
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#E11D48', width: 2.0, dash: '4px,2px' },
				hovertemplate: 'RHOB_IMP (Imputed): %{customdata:.3f} g/cc<extra></extra>'
			});
		}
		const nphiImp = pick('NPHI_IMP');
		const nphiImpFlag = pick('NPHI_IMP_FLAG');
		if (
			nphiImp.some((v) => v !== null) &&
			nphiImpFlag.some((v) => v !== null && v >= 0.5)
		) {
			const nphiImpAnchored = maskReconWithAnchors(nphiImp, nphi, nphiImpFlag);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'NPHI_IMP',
				x: decimateSvg(nphiImpAnchored),
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#0891B2', width: 2.0, dash: '4px,2px' },
				hovertemplate: 'NPHI_IMP (Imputed): %{x:.3f} v/v<extra></extra>'
			});
		}
		const dtcImp = pick('DTC_IMP');
		const dtcImpFlag = pick('DTC_IMP_FLAG');
		if (
			showDtc &&
			dtcImp.some((v) => v !== null && v > 0) &&
			dtcImpFlag.some((v) => v !== null && v >= 0.5)
		) {
			const dtcImpAnchored = maskReconWithAnchors(dtcImp, dtc, dtcImpFlag);
			const dtcImpDec = decimateSvg(dtcImpAnchored);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'DTC_IMP',
				x: dtcImpDec.map((d) =>
					d !== null && d > 0 ? 0.45 - ((140 - d) / (140 - 40)) * 0.6 : null
				),
				customdata: dtcImpDec,
				y: svgDepth,
				xaxis: 'x3',
				yaxis: 'y',
				connectgaps: false,
				line: { color: '#059669', width: 2.0, dash: '4px,2px' },
				hovertemplate: 'DTC_IMP (Imputed): %{customdata:.1f} µs/ft<extra></extra>'
			});
		}
	}
	// Overlay badhole-reconstructed DTC_CORR on Track 3 when DTC is shown and repaired
	const dtcCorr = pick('DTC_CORR');
	const dtcCorrFlag = pick('DTC_CORR_FLAG');
	if (
		showDtc &&
		dtcCorr.some((v) => v !== null) &&
		dtcCorrFlag.some((v) => v !== null && v >= 0.5)
	) {
		const dtcCorrDec = decimateSvg(dtcCorr);
		const dtcCorrPos = dtcCorrDec.filter((v): v is number => v !== null && v > 0);
		const dtcCorrIsMetric =
			dtcCorrPos.length > 0 &&
			dtcCorrPos.slice().sort((a, b) => a - b)[Math.floor(dtcCorrPos.length / 2)] > 220;
		const dtcCorrScale = dtcCorrIsMetric ? 3.28084 : 1.0;
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: 'DTC_CORR',
			x: dtcCorrDec.map((v) =>
				v !== null && v > 0 ? 0.45 - ((140 - v / dtcCorrScale) / (140 - 40)) * 0.6 : null
			),
			customdata: dtcCorrDec,
			y: svgDepth,
			xaxis: 'x3',
			yaxis: 'y',
			line: { color: '#9333EA', width: 1.35, dash: '4px,2px' },
			hovertemplate: `DTC_CORR: %{customdata:.1f} ${dtcCorrIsMetric ? 'µs/m' : 'µs/ft'}<extra></extra>`
		});
	}

	return {
		fluidEnc,
		currentYRange,
		indices,
		deptAll,
		plotDepthsAll,
		depth,
		pick,
		svgStride,
		sampleGrid,
		svgDepth,
		decimateSvg,
		buildZeroPinchedFill,
		buildPairPinchedFill,
		traces,
		gr,
	};
}
