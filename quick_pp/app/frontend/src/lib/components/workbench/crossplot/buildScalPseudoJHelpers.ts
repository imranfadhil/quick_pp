import {
	projectData,
	normalizeScalMethod,
	SCAL_METHOD_LABEL,
	SCAL_METHOD_ORDER,
	SCAL_METHOD_SYMBOL,
	type ScalMethod,
} from '$lib/state/projectData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { getRockTypeColor } from '$lib/utils/petrophysicsColors';
import { fmtNum } from '$lib/utils/formatters';
import { OKABE_ITO_EXTENDED } from '$lib/utils/crossplotExport';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export function buildScalCurveFitTraces(ctx: CrossplotBuildCtx): CrossplotBuildResult {
	const {
		effectiveMode,
		traces,
		baseLayout,
		dUnit,
		toDispDepth,
		shfLogScale,
	} = ctx;

	const sp = projectData.shfParams;
	const sr =
		effectiveMode === 'swirr-fit'
			? (projectData.scalFitResult ??
				(projectData.shfResult?.calibration_source !== 'pseudo_j'
					? projectData.shfResult
					: null))
			: (projectData.shfResult ?? projectData.scalFitResult);
	const activeModel = sr?.model ?? sp.model ?? 'leverett_j';
	const scal = sr?.scal_data;

	if (!scal || !Array.isArray(scal.pc) || scal.pc.length === 0) {
		baseLayout.dragmode = 'zoom';
		baseLayout.xaxis.title = {
			text: 'No SCAL curve points loaded — click "Auto-Fit SCAL Swirr" in the left panel'
		};
		baseLayout.yaxis.title = { text: 'Leverett-J / Capillary Pressure Pc' };
		return { traces, layout: baseLayout };
	}

	const SAMPLE_PALETTE = OKABE_ITO_EXTENDED;
	const SAMPLE_SYMBOLS = [
		'circle',
		'diamond',
		'square',
		'triangle-up',
		'pentagon',
		'hexagon',
		'star',
		'triangle-down'
	];

	const excludedSet = new Set(projectData.swirrConfig.excludedScalPointIds || []);
	const selectedSet = new Set(projectData.selectedScalPointIds || []);
	const groupMode = projectData.scalGroupMode;
	const connectPlugs = projectData.scalConnectPlugs;
	const showSampleLabels = projectData.scalShowSampleLabels;
	const focusedPlugId = projectData.focusedScalPlugId
		? projectData.normalizeScalPlugId(projectData.focusedScalPlugId)
		: null;
	const rtFilter = projectData.scalFilterRockType;

	// Map plug metadata from swirrResult.plugs for depth/zone fallback and test method
	const plugMetaMap = new Map<string, { depth: number; zone: string; method: ScalMethod }>();
	for (const p of projectData.swirrResult?.plugs ?? []) {
		const pid = projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample);
		const zn = projectData.resolveScalSampleZone(p.well, p.depth, p.zone);
		plugMetaMap.set(pid, {
			depth: p.depth ?? 0,
			zone: zn,
			method: p.method ?? normalizeScalMethod(p.experiment_type)
		});
	}
	const methodOf = (plugId: string): ScalMethod => plugMetaMap.get(plugId)?.method ?? 'other';

	type ScalPointItem = {
		idx: number;
		rf: number;
		well: string;
		sample: string;
		plugId: string;
		rawPtId: string;
		cdata: string;
		depth: number;
		zone: string;
		pc: number;
		sw: number;
		swn: number;
		swirrCalc: number | null;
		j: number;
		h: number;
		bvw: number;
		phit: number;
		perm: number;
		isExcl: boolean;
	};

	const byPlug = new Map<string, ScalPointItem[]>();
	const exclPts = {
		swn: [] as number[],
		sw: [] as number[],
		j: [] as number[],
		pc: [] as number[],
		bvw: [] as number[],
		labels: [] as string[],
		ptIds: [] as string[]
	};
	const selPts = {
		swn: [] as number[],
		sw: [] as number[],
		j: [] as number[],
		pc: [] as number[],
		bvw: [] as number[],
		labels: [] as string[],
		ptIds: [] as string[]
	};

	for (let i = 0; i < scal.pc.length; i++) {
		const rf = scal.rock_flags?.[i] ?? 1;
		if (rtFilter !== 'all' && rf !== rtFilter) continue;
		const wn = scal.well_names?.[i] ?? 'Well';
		const sname = scal.samples?.[i] ?? 'Sample';
		const plugId = projectData.normalizeScalPlugId(scal.plug_ids?.[i], wn, sname);
		const meta = plugMetaMap.get(plugId);
		const depthVal = scal.depths?.[i] ?? meta?.depth ?? 0;
		const zoneVal = projectData.resolveScalSampleZone(
			wn,
			depthVal,
			scal.zones?.[i] ?? meta?.zone
		);
		if (!projectData.isScalItemInActiveFilter(wn, depthVal, zoneVal)) continue;

		const rawPtId = scal.point_ids?.[i] || `${plugId}::${i}`;
		const isExcl = Boolean(scal.excluded?.[i]) || excludedSet.has(rawPtId);
		const cdata = `scal_pt::${rawPtId}`;
		const phitVal = scal.phit?.[i] ?? 0;
		const permVal = scal.perm?.[i] ?? 0;
		const swirrCalcVal =
			typeof scal.swirr_calc?.[i] === 'number' && Number.isFinite(scal.swirr_calc[i])
				? scal.swirr_calc[i]
				: null;
		const lbl =
			`<b>${wn} · Sample ${sname}</b> [RT ${rf}]<br>` +
			`Depth: ${depthVal > 0 ? fmtNum(toDispDepth(depthVal), 2) + ' ' + dUnit : '—'} | Zone: ${zoneVal}<br>` +
			`CPORE: ${fmtNum(phitVal, 3)} v/v | CPERM: ${fmtNum(permVal, 2)} mD<br>` +
			`Pc=${fmtNum(scal.pc[i], 2)} psi | Sw=${fmtNum(scal.sw[i], 3)}, Swirr=${swirrCalcVal !== null ? fmtNum(swirrCalcVal, 3) : '—'}, Swn=${fmtNum(scal.swn[i], 3)}`;

		if (selectedSet.has(rawPtId)) {
			selPts.swn.push(scal.swn[i]);
			selPts.sw.push(scal.sw[i]);
			selPts.j.push(scal.j[i]);
			selPts.pc.push(scal.pc[i]);
			selPts.bvw.push(scal.bvw[i]);
			selPts.labels.push(lbl);
			selPts.ptIds.push(cdata);
		}

		if (isExcl) {
			exclPts.swn.push(scal.swn[i]);
			exclPts.sw.push(scal.sw[i]);
			exclPts.j.push(scal.j[i]);
			exclPts.pc.push(scal.pc[i]);
			exclPts.bvw.push(scal.bvw[i]);
			exclPts.labels.push(lbl);
			exclPts.ptIds.push(cdata);
			continue;
		}

		if (!byPlug.has(plugId)) byPlug.set(plugId, []);
		byPlug.get(plugId)!.push({
			idx: i,
			rf,
			well: wn,
			sample: sname,
			plugId,
			rawPtId,
			cdata,
			depth: depthVal,
			zone: zoneVal,
			pc: scal.pc[i],
			sw: scal.sw[i],
			swn: scal.swn[i],
			swirrCalc: swirrCalcVal,
			j: scal.j[i],
			h: scal.h[i],
			bvw: scal.bvw[i],
			phit: phitVal,
			perm: permVal,
			isExcl
		});
	}

	// Sort points within each plug in ascending Pc order so connected lines trace drainage monotonically
	for (const [, pts] of byPlug.entries()) {
		pts.sort((a, b) => a.pc - b.pc);
	}

	const allActivePts = Array.from(byPlug.values()).flat();
	const maxJ = Math.max(2.0, ...allActivePts.map((p) => p.j).filter(Number.isFinite));
	const maxPc = Math.max(15.0, ...allActivePts.map((p) => p.pc).filter(Number.isFinite));
	const maxH = Math.max(30.0, ...allActivePts.map((p) => p.h).filter(Number.isFinite));
	const maxBvw = Math.max(
		0.25,
		...allActivePts.map((p) => p.bvw).filter(Number.isFinite)
	);
	const conv = (sp.unit ?? 'metric') === 'metric' ? 0.433 * 3.28084 : 0.433;
	const gradPsi = Math.max((sp.gw - sp.ghc) * conv, 1e-4);
	const useRawSw = (sp.jSatMode ?? 'swn') === 'sw';
	const satSym = useRawSw ? 'Sw' : 'Swn';

	const getPointX = (p: ScalPointItem) =>
		activeModel === 'leverett_j'
			? useRawSw
				? p.sw
				: p.swn
			: activeModel === 'skelt_harrison'
				? p.sw
				: p.bvw;
	const getPointY = (p: ScalPointItem) => (activeModel === 'leverett_j' ? p.j : p.pc);
	const formatPointHover = (p: ScalPointItem, stepIdx: number, totalSteps: number) =>
		`<b>${p.well} · Sample ${p.sample}</b> (Step ${stepIdx + 1}/${totalSteps}) · RT ${p.rf} · ${SCAL_METHOD_LABEL[methodOf(p.plugId)]}<br>` +
		`Depth: ${p.depth > 0 ? fmtNum(toDispDepth(p.depth), 2) + ' ' + dUnit : '—'} | Zone: ${p.zone}<br>` +
		`CPORE: ${fmtNum(p.phit, 3)} v/v | CPERM: ${fmtNum(p.perm, 2)} mD<br>` +
		`Pc: ${fmtNum(p.pc, 2)} psi | Sw: ${fmtNum(p.sw, 3)} | Swirr: ${p.swirrCalc !== null ? fmtNum(p.swirrCalc, 3) : '—'} | Swn: ${fmtNum(p.swn, 3)} | J: ${fmtNum(p.j, 3)}<br>` +
		`<i>Click to exclude ${projectData.scalClickFilterTarget === 'plug' ? 'sample' : 'point'} (Shift+Click for sample)</i>`;

	if (groupMode === 'sample') {
		const sortedPlugs = Array.from(byPlug.entries()).sort(([, a], [, b]) => {
			const pa = a[0];
			const pb = b[0];
			if (pa.rf !== pb.rf) return pa.rf - pb.rf;
			if (pa.well !== pb.well) return pa.well.localeCompare(pb.well);
			return pa.sample.localeCompare(pb.sample, undefined, { numeric: true });
		});

		sortedPlugs.forEach(([plugId, pts], pIdx) => {
			if (pts.length === 0) return;
			const p0 = pts[0];
			const isFocused = focusedPlugId === plugId;
			const isDimmed = Boolean(focusedPlugId && !isFocused);
			const col = SAMPLE_PALETTE[pIdx % SAMPLE_PALETTE.length];
			const sym =
				SAMPLE_SYMBOLS[
					Math.floor(pIdx / SAMPLE_PALETTE.length) % SAMPLE_SYMBOLS.length
				];
			const showTxt = showSampleLabels || isFocused;
			const modeStr = connectPlugs
				? showTxt
					? 'lines+markers+text'
					: 'lines+markers'
				: showTxt
					? 'markers+text'
					: 'markers';

			traces.push({
				type: 'scatter',
				mode: modeStr,
				name: `${p0.sample} (${p0.well}) [RT${p0.rf} · ${SCAL_METHOD_LABEL[methodOf(plugId)]}]`,
				x: pts.map(getPointX),
				y: pts.map(getPointY),
				customdata: pts.map((p) => p.cdata),
				text: pts.map((p, idx) =>
					isFocused
						? `${p.sample}#${idx + 1}`
						: idx === pts.length - 1 || !connectPlugs
							? p.sample
							: ''
				),
				textposition: 'top center',
				textfont: {
					family: 'JetBrains Mono',
					size: isFocused ? 9.5 : 8.5,
					color: col
				},
				hovertext: pts.map((p, idx) => formatPointHover(p, idx, pts.length)),
				hovertemplate: `%{hovertext}<extra>${p0.well} · ${p0.sample} (RT ${p0.rf})</extra>`,
				line: connectPlugs
					? {
							color: col,
							width: isFocused ? 2.6 : 1.35,
							dash: 'solid'
						}
					: undefined,
				marker: {
					size: isFocused ? 9 : 7,
					symbol: sym,
					color: col,
					opacity: isDimmed ? 0.2 : 0.92,
					line: {
						width: isFocused ? 1.5 : 0.7,
						color: isFocused ? '#0F172A' : '#FFFFFF'
					}
				},
				opacity: isDimmed ? 0.22 : 1.0
			});
		});
	} else {
		// Group by Rock Type (with optional per-plug line connections and focused sample spotlight)
		const plugsByRt = new Map<number, Array<[string, ScalPointItem[]]>>();
		for (const [plugId, pts] of byPlug.entries()) {
			if (pts.length === 0) continue;
			const rf = pts[0].rf;
			if (!plugsByRt.has(rf)) plugsByRt.set(rf, []);
			plugsByRt.get(rf)!.push([plugId, pts]);
		}
		const sortedRts = [...plugsByRt.keys()].sort((a, b) => a - b);
		// When several test methods are on the plot, split each RT trace by method and
		// encode the method as the marker symbol (colour stays = RT).
		const methodsPresent = new Set([...byPlug.keys()].map(methodOf));
		const splitByMethod = methodsPresent.size > 1;
		const rtMethodGroups: Array<{
			rf: number;
			method: ScalMethod | null;
			entries: Array<[string, ScalPointItem[]]>;
		}> = [];
		for (const rf of sortedRts) {
			const entries = plugsByRt.get(rf)!;
			if (!splitByMethod) {
				rtMethodGroups.push({ rf, method: null, entries });
				continue;
			}
			for (const m of SCAL_METHOD_ORDER) {
				const sub = entries.filter(([pid]) => methodOf(pid) === m);
				if (sub.length > 0) rtMethodGroups.push({ rf, method: m, entries: sub });
			}
		}

		for (const { rf, method: grpMethod, entries: plugEntries } of rtMethodGroups) {
			const color = getRockTypeColor(rf);
			const xVals: (number | null)[] = [];
			const yVals: (number | null)[] = [];
			const cdataVals: (string | null)[] = [];
			const hoverVals: (string | null)[] = [];
			const txtVals: string[] = [];
			let ptCount = 0;

			for (const [, pts] of plugEntries) {
				pts.forEach((p, idx) => {
					xVals.push(getPointX(p));
					yVals.push(getPointY(p));
					cdataVals.push(p.cdata);
					hoverVals.push(formatPointHover(p, idx, pts.length));
					txtVals.push(
						showSampleLabels && (idx === pts.length - 1 || !connectPlugs)
							? p.sample
							: ''
					);
					ptCount++;
				});
				if (connectPlugs) {
					xVals.push(null);
					yVals.push(null);
					cdataVals.push(null);
					hoverVals.push(null);
					txtVals.push('');
				}
			}

			const isDimmed = Boolean(focusedPlugId);
			const modeStr = connectPlugs
				? showSampleLabels
					? 'lines+markers+text'
					: 'lines+markers'
				: showSampleLabels
					? 'markers+text'
					: 'markers';

			traces.push({
				type: 'scatter',
				mode: modeStr,
				name: grpMethod
					? `SCAL RT ${rf} · ${SCAL_METHOD_LABEL[grpMethod]} (${ptCount})`
					: `SCAL RT ${rf} (${ptCount})`,
				x: xVals,
				y: yVals,
				customdata: cdataVals,
				text: txtVals,
				textposition: 'top center',
				textfont: { family: 'JetBrains Mono', size: 8.5, color },
				hovertext: hoverVals,
				hovertemplate: `%{hovertext}<extra>RT ${rf}${grpMethod ? ' · ' + SCAL_METHOD_LABEL[grpMethod] : ''}</extra>`,
				connectgaps: false,
				line: connectPlugs
					? {
							color,
							width: 1.1,
							dash: 'dot'
						}
					: undefined,
				marker: {
					size: 6.5,
					color,
					symbol: grpMethod ? SCAL_METHOD_SYMBOL[grpMethod] : 'circle',
					opacity: isDimmed ? 0.25 : 0.88,
					line: { width: 0.5, color: '#fff' }
				},
				opacity: isDimmed ? 0.28 : 1.0
			});
		}

		if (focusedPlugId && byPlug.has(focusedPlugId)) {
			const fPts = byPlug.get(focusedPlugId)!;
			if (fPts.length > 0) {
				const p0 = fPts[0];
				const rtCol = getRockTypeColor(p0.rf);
				traces.push({
					type: 'scatter',
					mode: 'lines+markers+text',
					name: `★ ${p0.sample} (${p0.well}) [RT ${p0.rf}]`,
					x: fPts.map(getPointX),
					y: fPts.map(getPointY),
					customdata: fPts.map((p) => p.cdata),
					text: fPts.map((p, idx) => `${p.sample}#${idx + 1}`),
					textposition: 'top center',
					textfont: { family: 'JetBrains Mono', size: 9.5, color: '#0F172A' },
					hovertext: fPts.map((p, idx) => formatPointHover(p, idx, fPts.length)),
					hovertemplate: `%{hovertext}<extra>FOCUSED · ${p0.well} · ${p0.sample}</extra>`,
					line: { color: rtCol, width: 2.6, dash: 'solid' },
					marker: {
						size: 9.5,
						symbol: 'diamond',
						color: rtCol,
						line: { width: 1.8, color: '#0F172A' }
					}
				});
			}
		}
	}

	// Render Excluded SCAL Points trace (grey 'x' markers)
	if (exclPts.ptIds.length > 0) {
		const exclX =
			activeModel === 'leverett_j'
				? useRawSw
					? exclPts.sw
					: exclPts.swn
				: activeModel === 'skelt_harrison'
					? exclPts.sw
					: exclPts.bvw;
		const exclY = activeModel === 'leverett_j' ? exclPts.j : exclPts.pc;
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: `Excluded Pts (${exclPts.ptIds.length})`,
			x: exclX,
			y: exclY,
			customdata: exclPts.ptIds,
			text: exclPts.labels,
			hovertemplate:
				'%{text}<br>Val=%{y:.3f}<br><i>Excluded — click to restore point</i><extra>EXCLUDED</extra>',
			marker: {
				size: 7.5,
				symbol: 'x',
				color: '#94A3B8',
				opacity: 0.75,
				line: { width: 1, color: '#64748B' }
			}
		});
	}

	// Render Box/Lasso Selected SCAL Points highlight trace
	if (selPts.ptIds.length > 0) {
		const selX =
			activeModel === 'leverett_j'
				? useRawSw
					? selPts.sw
					: selPts.swn
				: activeModel === 'skelt_harrison'
					? selPts.sw
					: selPts.bvw;
		const selY = activeModel === 'leverett_j' ? selPts.j : selPts.pc;
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: `Selected (${selPts.ptIds.length})`,
			x: selX,
			y: selY,
			customdata: selPts.ptIds,
			text: selPts.labels,
			hoverinfo: 'skip',
			marker: {
				size: 10.5,
				symbol: 'circle-open',
				color: '#F59E0B',
				line: { width: 2.2, color: '#D97706' }
			}
		});
	}

	// Overlay fitted curves (single shared curve in Global scope, or per Rock Type)
	const isGlobalFitScope =
		(sp.fitScope ?? sr?.fit_scope ?? 'per_rt') === 'global';
	const activeFits =
		activeModel === 'leverett_j'
			? useRawSw
				? sr?.fits_sw && Object.keys(sr.fits_sw).length > 0
					? sr.fits_sw
					: sr?.fits
				: sr?.fits_swn && Object.keys(sr.fits_swn).length > 0
					? sr.fits_swn
					: sr?.fits
			: sr?.fits;
	// Leverett-J curves on the active axis:
	//  - Swn view: the Swn fit J = a*Swn^-b (solid) with its plug-bootstrap band.
	//  - Sw view: the Sw-domain fit J = a*((Sw-Swr)/(1-Swr))^-b with its fitted Swr (solid,
	//    drawn in the loop below), plus the Swn fit mapped onto Sw with the RT median lab /
	//    poro-perm Swirr (dashed) so the two Swirr estimates can be compared.
	if (activeModel === 'leverett_j' && sr?.fits_swn) {
		const swnFits = Object.entries(sr.fits_swn).sort(
			([k1], [k2]) => Number(k1) - Number(k2)
		);
		const swnToPlot = isGlobalFitScope ? swnFits.slice(0, 1) : swnFits;
		// Backend supplies per-RT median Swirr; fall back to the same median from the plotted points.
		const swirrMap: Record<string, number> = { ...(sr.swirr_by_rt ?? {}) };
		if (Object.keys(swirrMap).length === 0 && sr.scal_data?.swirr_calc?.length) {
			const byRt = new Map<string, number[]>();
			const allVals: number[] = [];
			sr.scal_data.swirr_calc.forEach((v: number, i: number) => {
				if (!Number.isFinite(v) || sr.scal_data?.excluded?.[i]) return;
				const k = String(sr.scal_data?.rock_flags?.[i] ?? 1);
				if (!byRt.has(k)) byRt.set(k, []);
				byRt.get(k)!.push(v);
				allVals.push(v);
			});
			const med = (arr: number[]) => {
				const s = [...arr].sort((p, q) => p - q);
				const m = Math.floor(s.length / 2);
				return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
			};
			for (const [k, arr] of byRt) swirrMap[k] = med(arr);
			if (allVals.length) swirrMap['_global'] = med(allVals);
		}
		const bandFill = (hex: string) =>
			/^#[0-9a-fA-F]{6}$/.test(hex)
				? `${hex}26`
				: 'rgba(100,116,139,0.15)';
		for (const [rfKey, fit] of swnToPlot) {
			const a = Number(fit.a);
			const b = Math.abs(Number(fit.b));
			if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0 || b <= 0) continue;
			const swirrRaw = isGlobalFitScope
				? (swirrMap['_global'] ?? swirrMap[rfKey])
				: (swirrMap[rfKey] ?? swirrMap['_global']);
			const swirr = useRawSw ? Number(swirrRaw) : 0;
			if (useRawSw && !Number.isFinite(swirr)) continue;
			const toAxis = (swn: number) => (useRawSw ? swirr + (1 - swirr) * swn : swn);
			const color = isGlobalFitScope ? '#0F172A' : getRockTypeColor(Number(rfKey));
			const qc = sr.fit_qc?.[rfKey];
			const prefix = isGlobalFitScope ? 'Global' : `RT ${rfKey}`;

			// Bootstrap (plug-clustered) 5-95% envelope of the Swn fit (Swn view only)
			if (!useRawSw && qc?.band && qc.band.grid.length > 1) {
				const bx = qc.band.grid.map(toAxis);
				const showBand = (ys: number[]) => ys.map((y) => (y <= maxJ * 1.35 ? y : maxJ * 1.35));
				traces.push({
					type: 'scatter',
					mode: 'lines',
					x: bx,
					y: showBand(qc.band.hi),
					line: { width: 0, color },
					hoverinfo: 'skip',
					showlegend: false
				});
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${prefix} 90% band`,
					x: bx,
					y: showBand(qc.band.lo),
					line: { width: 0, color },
					fill: 'tonexty',
					fillcolor: bandFill(color),
					hoverinfo: 'skip',
					showlegend: false
				});
			}

			if (useRawSw) {
				const xs: number[] = [];
				const ys: number[] = [];
				for (let k = 0; k <= 80; k++) {
					const swn = 0.02 * Math.pow(1.0 / 0.02, k / 80);
					const jVal = a * Math.pow(swn, -b);
					if (jVal <= maxJ * 1.35) {
						xs.push(toAxis(swn));
						ys.push(jVal);
					}
				}
				const hoverBits = [
					`Swirr=${swirr.toFixed(3)}`,
					qc ? `plugs=${qc.n_plugs}, pts=${qc.count}` : '',
					qc?.pd_extrapolated != null
						? `Pd*≈${qc.pd_extrapolated.toFixed(2)} psi`
						: ''
				]
					.filter(Boolean)
					.join(' · ');
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${prefix} Swn-fit ref: ${a < 0.01 ? a.toFixed(3) : a.toFixed(2)}·Swn^-${b.toFixed(2)} (lab Swirr ${swirr.toFixed(2)})`,
					x: xs,
					y: ys,
					text: xs.map(() => hoverBits),
					hovertemplate: `Sw=%{x:.3f}<br>J=%{y:.3f}<br>%{text}<extra>${prefix} Swn-fit (reference)</extra>`,
					line: { color, width: 1.3, dash: 'dash' }
				});
			}
		}
	}

	if (activeFits) {
		const sortedFitEntries = Object.entries(activeFits).sort(
			([k1], [k2]) => Number(k1) - Number(k2)
		);
		const entriesToPlot = isGlobalFitScope
			? sortedFitEntries.slice(0, 1)
			: sortedFitEntries;
		for (const [rfKey, fit] of entriesToPlot) {
			const rfNum = Number(rfKey);
			const color = isGlobalFitScope ? '#0F172A' : getRockTypeColor(rfNum);
			const lineWidth = isGlobalFitScope ? 2.6 : 2.2;
			const fitPrefix = isGlobalFitScope ? 'Global Fit' : `Fit RT ${rfKey}`;
			const a = Number(fit.a ?? 0.2);
			const b = Math.abs(Number(fit.b ?? 0.3));
			if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0 || b <= 0) continue;

			if (activeModel === 'leverett_j') {
				// Sw view: J = a*((Sw - Swr)/(1 - Swr))^-b; legacy fits without swr use Swr = 0.
				const swrRaw = useRawSw ? Number((fit as { swr?: number }).swr ?? 0) : 0;
				const swr = Number.isFinite(swrRaw) ? Math.min(Math.max(swrRaw, 0), 0.95) : 0;
				const xs: number[] = [];
				const ys: number[] = [];
				for (let k = 0; k <= 80; k++) {
					const swnVal = 0.02 * Math.pow(1.0 / 0.02, k / 80);
					const jVal = a * Math.pow(swnVal, -b);
					if (jVal <= maxJ * 1.35) {
						xs.push(swr + (1 - swr) * swnVal);
						ys.push(jVal);
					}
				}
				const aStr = a < 0.01 ? a.toFixed(3) : a.toFixed(2);
				const f = fit as {
					swr?: number;
					swr_lo?: number;
					swr_hi?: number;
					swr_resolved?: boolean;
					swr_fixed?: boolean;
				};
				let swrNote = '';
				if (useRawSw) {
					const range =
						Number.isFinite(f.swr_lo) && Number.isFinite(f.swr_hi) && !f.swr_fixed
							? ` [${Number(f.swr_lo).toFixed(2)}–${Number(f.swr_hi).toFixed(2)}]`
							: '';
					const flag = f.swr_fixed
						? ', fixed'
						: f.swr_resolved === false
							? ', poorly constrained'
							: '';
					swrNote = ` Swr ${swr.toFixed(2)}${range}${flag}`;
				}
				const eqStr = useRawSw
					? `${aStr}·((Sw−${swr.toFixed(2)})/(1−${swr.toFixed(2)}))^-${b.toFixed(2)}`
					: `${aStr}·${satSym}^-${b.toFixed(2)}`;
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${fitPrefix} (${eqStr})${swrNote ? ' ·' + swrNote : ''}`,
					x: xs,
					y: ys,
					line: {
						color,
						width: lineWidth,
						dash: useRawSw && f.swr_resolved === false && !f.swr_fixed ? 'dot' : 'solid'
					}
				});
			} else if (activeModel === 'skelt_harrison') {
				const c = Number(fit.c ?? 1.5);
				const d = Number(fit.d ?? 1.5);
				const xs: number[] = [];
				const ys: number[] = [];
				for (let k = 0; k <= 75; k++) {
					const hVal = 0.05 * Math.pow((maxH * 1.25) / 0.05, k / 75);
					const pcVal = hVal * gradPsi;
					const swVal =
						1.0 -
						a *
							Math.exp(
								-Math.pow(Math.max(b, 1e-4) / Math.max(hVal + d, 1e-4), c)
							);
					if (swVal >= 0 && swVal <= 1.0 && pcVal <= maxPc * 1.25) {
						xs.push(swVal);
						ys.push(pcVal);
					}
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${fitPrefix} (a=${a.toFixed(2)}, b=${b.toFixed(1)})`,
					x: xs,
					y: ys,
					line: { color, width: lineWidth }
				});
			} else {
				const xs: number[] = [];
				const ys: number[] = [];
				for (let k = 0; k <= 60; k++) {
					const pcVal = 0.1 * Math.pow((maxPc * 1.25) / 0.1, k / 60);
					const bvwVal = a * Math.pow(pcVal, -b);
					if (bvwVal > 0 && bvwVal <= Math.max(maxBvw * 1.35, 0.45)) {
						xs.push(bvwVal);
						ys.push(pcVal);
					}
				}
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `${fitPrefix} (${a.toFixed(3)}·Pc^-${b.toFixed(2)})`,
					x: xs,
					y: ys,
					line: { color, width: 2.2 }
				});
			}
		}
	}

	baseLayout.dragmode = 'zoom';
	if (activeModel === 'leverett_j') {
		baseLayout.xaxis.title = {
			text: useRawSw
				? 'Water Saturation Sw (v/v)'
				: 'Normalized Water Saturation Swn (v/v)'
		};
		baseLayout.yaxis.title = { text: 'Leverett J-Function (unitless)' };
		if (shfLogScale) {
			baseLayout.xaxis.type = 'log';
			baseLayout.yaxis.type = 'log';
		} else {
			baseLayout.xaxis.range = [0, 1.02];
			baseLayout.yaxis.range = [0, Number((maxJ * 1.15).toFixed(2))];
		}
	} else if (activeModel === 'skelt_harrison') {
		baseLayout.xaxis.title = { text: 'Water Saturation Sw (v/v)' };
		baseLayout.yaxis.title = { text: 'Capillary Pressure Pc (psi)' };
		if (shfLogScale) {
			baseLayout.xaxis.type = 'log';
			baseLayout.yaxis.type = 'log';
		} else {
			baseLayout.xaxis.range = [0, 1.02];
			baseLayout.yaxis.range = [0, Number((maxPc * 1.15).toFixed(2))];
		}
	} else {
		baseLayout.xaxis.title = { text: 'Bulk Volume Water BVW = Φ·Sw (v/v)' };
		baseLayout.yaxis.title = { text: 'Capillary Pressure Pc (psi)' };
		if (shfLogScale) {
			baseLayout.xaxis.type = 'log';
			baseLayout.yaxis.type = 'log';
		} else {
			baseLayout.xaxis.range = [0, Number((maxBvw * 1.2).toFixed(3))];
			baseLayout.yaxis.range = [0, Number((maxPc * 1.15).toFixed(2))];
		}
	}
	return { traces, layout: baseLayout };
}

export function buildPseudoJTraces(ctx: CrossplotBuildCtx): CrossplotBuildResult {
	const {
		effectiveMode,
		traces,
		baseLayout,
		dUnit,
		toDispDepth,
		shfLogScale,
	} = ctx;

	const sp = projectData.shfParams;
	const sr = projectData.shfResult;
	const pj = sr?.pseudo_j_data;
	const form = pj?.formulation ?? sp.pseudoJForm ?? 'leverett_pc';
	const pair = pj?.pair ?? sp.pseudoJPair ?? 'phie_swe';
	const poroLbl = pj?.poro_col ?? (pair === 'phit_swt' ? 'PHIT' : 'PHIE');
	const swLbl = pj?.sw_col ?? (pair === 'phit_swt' ? 'SWT' : 'SWE');
	const useRawSw = (sp.jSatMode ?? sr?.j_sat_mode ?? 'sw') === 'sw';
	const satSym = useRawSw ? swLbl : 'Swn';
	const isHeightForm = form === 'height';
	const depthUnitLbl = (sp.unit ?? 'metric') === 'imperial' ? 'ft' : 'm';

	if (!pj || !Array.isArray(pj.j) || pj.j.length === 0) {
		baseLayout.dragmode = 'zoom';
		baseLayout.xaxis.title = {
			text: `No Pseudo-J points computed yet — click "Compute SHF" (${poroLbl}–${swLbl}, PERM_TRANS)`
		};
		baseLayout.yaxis.title = {
			text: isHeightForm
				? `Pseudo-J = h·√(k/φ) (${depthUnitLbl}·√mD)`
				: 'Pseudo-J = 0.217·(Pc/σcosθ)·√(k/φ)'
		};
		return { traces, layout: baseLayout };
	}

	const allowedWells =
		projectData.wells.length > 0 &&
		projectData.selectedWellNames.length < projectData.wells.length
			? new Set(projectData.selectedWellNames)
			: null;
	const allowedZones =
		workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
	const minD = workbench.depthFilter?.min ?? -Infinity;
	const maxD = workbench.depthFilter?.max ?? Infinity;

	const satArr = useRawSw ? pj.sw : pj.swn;
	const byRf = new Map<
		number,
		{ x: number[]; y: number[]; hover: string[] }
	>();
	let maxJ = 0.01;
	let minJ = Infinity;

	for (let i = 0; i < pj.j.length; i++) {
		const wn = pj.well_names?.[i] ?? '';
		if (allowedWells && wn && !allowedWells.has(wn)) continue;
		const zn = pj.zones?.[i] ?? '';
		if (allowedZones && zn && !allowedZones.has(zn)) continue;
		const d = pj.depths?.[i];
		if (typeof d === 'number' && (d < minD || d > maxD)) continue;

		const sVal = satArr?.[i];
		const jVal = pj.j[i];
		if (
			typeof sVal !== 'number' ||
			typeof jVal !== 'number' ||
			!Number.isFinite(sVal) ||
			!Number.isFinite(jVal) ||
			sVal <= 0 ||
			jVal <= 0
		) {
			continue;
		}
		const rf = pj.rock_flags?.[i] ?? 1;
		if (!byRf.has(rf)) byRf.set(rf, { x: [], y: [], hover: [] });
		const grp = byRf.get(rf)!;
		grp.x.push(sVal);
		grp.y.push(jVal);
		const hVal = pj.h?.[i];
		const pcVal = pj.pc?.[i];
		const phiVal = pj.poro?.[i];
		const kVal = pj.perm?.[i];
		grp.hover.push(
			`<b>${wn}</b> @ ${Number.isFinite(d) ? d.toFixed(1) : '—'} ${depthUnitLbl} (${zn || '—'})<br>` +
				`RT ${rf} · HAFWL=${Number.isFinite(hVal) ? hVal.toFixed(1) : '—'} ${depthUnitLbl} · Pc=${Number.isFinite(pcVal) ? pcVal.toFixed(1) : '—'} psi<br>` +
				`${poroLbl}=${Number.isFinite(phiVal) ? phiVal.toFixed(3) : '—'} · PERM_TRANS=${Number.isFinite(kVal) ? kVal.toFixed(2) : '—'} mD<br>` +
				`${satSym}=${sVal.toFixed(3)} · J_pseudo=${jVal.toFixed(3)}`
		);
		if (jVal > maxJ) maxJ = jVal;
		if (jVal < minJ) minJ = jVal;
	}

	// 1. Raw log cloud per Rock Type
	for (const [rf, g] of [...byRf.entries()].sort((a, b) => a[0] - b[0])) {
		const color = getRockTypeColor(rf);
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: `Logs RT ${rf} (${g.x.length})`,
			x: g.x,
			y: g.y,
			hovertext: g.hover,
			hovertemplate: `%{hovertext}<extra>Pseudo-J · RT ${rf}</extra>`,
			marker: {
				size: 4.5,
				color,
				opacity: 0.36
			}
		});
	}

	// 2. Quantile-binned centroids per Rock Type (if binning enabled)
	const binnedList = useRawSw ? (pj.binned_sw ?? []) : (pj.binned_swn ?? []);
	if (binnedList.length > 0) {
		const binByRf = new Map<
			number,
			{ x: number[]; y: number[]; hover: string[] }
		>();
		for (const bp of binnedList) {
			if (
				!Number.isFinite(bp.sw) ||
				!Number.isFinite(bp.j) ||
				bp.sw <= 0 ||
				bp.j <= 0
			) {
				continue;
			}
			const rf = bp.rock_flag ?? 1;
			if (!binByRf.has(rf)) binByRf.set(rf, { x: [], y: [], hover: [] });
			const g = binByRf.get(rf)!;
			g.x.push(bp.sw);
			g.y.push(bp.j);
			g.hover.push(
				`<b>Bin Median (RT ${rf})</b><br>${satSym}=${bp.sw.toFixed(3)} · J_pseudo=${bp.j.toFixed(3)}<br>Samples in bin: ${bp.count}`
			);
			if (bp.j > maxJ) maxJ = bp.j;
			if (bp.j < minJ) minJ = bp.j;
		}
		for (const [rf, g] of [...binByRf.entries()].sort((a, b) => a[0] - b[0])) {
			const color = getRockTypeColor(rf);
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Binned RT ${rf}`,
				x: g.x,
				y: g.y,
				hovertext: g.hover,
				hovertemplate: `%{hovertext}<extra>Bin Median</extra>`,
				marker: {
					size: 7.5,
					symbol: 'circle',
					color,
					opacity: 0.95,
					line: { width: 1.2, color: '#FFFFFF' }
				}
			});
		}
	}

	// 3. Optional Lab SCAL Overlay (real core Pc J-points in the matching formulation)
	const scal = sr?.scal_data;
	const canOverlayScal =
		Boolean(sp.pseudoJOverlayScal) &&
		sr?.has_real_scal !== false &&
		scal &&
		Array.isArray(scal.pc) &&
		scal.pc.length > 0;
	if (canOverlayScal && scal) {
		const scalByRf = new Map<
			number,
			{ x: number[]; y: number[]; hover: string[] }
		>();
		const scalSatArr = useRawSw ? scal.sw : scal.swn;
		for (let i = 0; i < scal.pc.length; i++) {
			if (scal.excluded?.[i]) continue;
			const sVal = scalSatArr?.[i];
			let jScal = isHeightForm ? scal.j_height?.[i] : scal.j?.[i];
			if (
				isHeightForm &&
				(jScal === undefined || !Number.isFinite(jScal)) &&
				Number.isFinite(scal.h?.[i]) &&
				Number.isFinite(scal.perm?.[i]) &&
				Number.isFinite(scal.phit?.[i]) &&
				scal.phit[i] > 0
			) {
				jScal = scal.h[i] * Math.sqrt(Math.max(0, scal.perm[i]) / scal.phit[i]);
			}
			if (
				typeof sVal !== 'number' ||
				typeof jScal !== 'number' ||
				!Number.isFinite(sVal) ||
				!Number.isFinite(jScal) ||
				sVal <= 0 ||
				jScal <= 0
			) {
				continue;
			}
			const rf = scal.rock_flags?.[i] ?? 1;
			if (!scalByRf.has(rf)) scalByRf.set(rf, { x: [], y: [], hover: [] });
			const g = scalByRf.get(rf)!;
			g.x.push(sVal);
			g.y.push(jScal);
			g.hover.push(
				`<b>Lab SCAL · ${scal.samples?.[i] ?? 'Plug'}</b> (${scal.well_names?.[i] ?? '—'})<br>` +
					`RT ${rf} · Pc_res=${Number.isFinite(scal.pc?.[i]) ? scal.pc[i].toFixed(2) : '—'} psi<br>` +
					`CPORE=${Number.isFinite(scal.phit?.[i]) ? scal.phit[i].toFixed(3) : '—'} · CPERM=${Number.isFinite(scal.perm?.[i]) ? scal.perm[i].toFixed(2) : '—'} mD<br>` +
					`${useRawSw ? 'Sw' : 'Swn'}=${sVal.toFixed(3)} · J_SCAL=${jScal.toFixed(3)}`
			);
			if (jScal > maxJ) maxJ = jScal;
			if (jScal < minJ) minJ = jScal;
		}
		for (const [rf, g] of [...scalByRf.entries()].sort((a, b) => a[0] - b[0])) {
			const color = getRockTypeColor(rf);
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Lab SCAL RT ${rf} (${g.x.length})`,
				x: g.x,
				y: g.y,
				hovertext: g.hover,
				hovertemplate: `%{hovertext}<extra>Lab SCAL Overlay</extra>`,
				marker: {
					size: 8,
					symbol: 'diamond',
					color,
					opacity: 0.92,
					line: { width: 1.5, color: '#0F172A' }
				}
			});
		}
	}

	// 4. Fitted Pseudo-J Power-Law Curves (Global or Per-RT)
	const isGlobalFitScope =
		(sp.fitScope ?? sr?.fit_scope ?? 'per_rt') === 'global';
	const activeFits = useRawSw
		? sr?.fits_sw && Object.keys(sr.fits_sw).length > 0
			? sr.fits_sw
			: sr?.fits
		: sr?.fits_swn && Object.keys(sr.fits_swn).length > 0
			? sr.fits_swn
			: sr?.fits;
	if (activeFits) {
		const sortedEntries = Object.entries(activeFits).sort(
			([k1], [k2]) => Number(k1) - Number(k2)
		);
		const entriesToPlot = isGlobalFitScope
			? sortedEntries.slice(0, 1)
			: sortedEntries;
		for (const [rfKey, fit] of entriesToPlot) {
			const rfNum = Number(rfKey);
			const color = isGlobalFitScope ? '#0F172A' : getRockTypeColor(rfNum);
			const fitPrefix = isGlobalFitScope ? 'Global Fit' : `Fit RT ${rfKey}`;
			const a = Number(fit.a ?? 0.2);
			const b = Math.abs(Number(fit.b ?? 0.3));
			if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0 || b <= 0) continue;
			const xs: number[] = [];
			const ys: number[] = [];
			for (let k = 0; k <= 65; k++) {
				const satVal = 0.03 * Math.pow(1.0 / 0.03, k / 65);
				const jVal = a * Math.pow(satVal, -b);
				if (Number.isFinite(jVal) && jVal > 0 && jVal <= maxJ * 1.6) {
					xs.push(satVal);
					ys.push(jVal);
				}
			}
			const aStr = a >= 10 ? a.toFixed(1) : a < 0.01 ? a.toFixed(3) : a.toFixed(2);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: `${fitPrefix} (${aStr}·${satSym}^-${b.toFixed(2)})`,
				x: xs,
				y: ys,
				line: { color, width: isGlobalFitScope ? 2.6 : 2.3 }
			});
		}
	}

	baseLayout.dragmode = 'zoom';
	baseLayout.xaxis.title = {
		text: useRawSw
			? `Log Water Saturation ${swLbl} (v/v) [${poroLbl}–${swLbl}, PERM_TRANS]`
			: `Normalized Water Saturation Swn (v/v) [${poroLbl}–${swLbl}, PERM_TRANS]`
	};
	baseLayout.yaxis.title = {
		text: isHeightForm
			? `Pseudo-J = h·√(k/φ) (${depthUnitLbl}·√mD)`
			: 'Pseudo-J = 0.217·(Pc/σcosθ)·√(k/φ) (unitless)'
	};
	if (shfLogScale) {
		baseLayout.xaxis.type = 'log';
		baseLayout.yaxis.type = 'log';
	} else {
		baseLayout.xaxis.range = [0, 1.02];
		baseLayout.yaxis.range = [0, Number((maxJ * 1.15).toFixed(2))];
	}
	return { traces, layout: baseLayout };
}

// SHF mode: SCAL Curve Fit / Pseudo-J Fit or Sw vs Height Above FWL
export function buildChooTraces(ctx: CrossplotBuildCtx): CrossplotBuildResult {
	const {
		traces,
		baseLayout,
		dUnit,
		toDispDepth,
		shfLogScale,
		shfView,
	} = ctx;
	const sp = projectData.shfParams;
	const sr = projectData.shfResult;
	const cd = sr?.choo_data;
	const plotView = sp.chooPlotView ?? 'j_swb';
	const colorBy = sp.chooColorBy ?? 'well';

	if (!cd || !Array.isArray(cd.sw_choo) || cd.sw_choo.length === 0) {
		baseLayout.dragmode = 'zoom';
		baseLayout.xaxis.title = {
			text:
				plotView === 'parity'
					? 'Log Total Water Saturation SWT (v/v)'
					: 'Total Water Saturation Sw (v/v) — Click "Compute SHF" to evaluate Choo (2010)'
		};
		baseLayout.yaxis.title = {
			text:
				plotView === 'parity'
					? 'Choo Capillary Water Saturation SW_CHOO (v/v)'
					: 'Leverett J (dimless)'
		};
		return { traces, layout: baseLayout };
	}

	const allowedWells =
		projectData.wells.length > 0 &&
		projectData.selectedWellNames.length < projectData.wells.length
			? new Set(projectData.selectedWellNames)
			: null;
	const allowedZones =
		workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
	const minD = workbench.depthFilter?.min ?? -Infinity;
	const maxD = workbench.depthFilter?.max ?? Infinity;

	const activeSys =
		projectData.shfOptParams.solvePerZone &&
		sp.activeSystem &&
		sp.activeSystem !== 'ALL'
			? sp.activeSystem
			: null;
	const activeSysMembers = activeSys
		? new Set(projectData.shfMemberZonesOf(activeSys).map((z) => z.toUpperCase()))
		: null;

	const idxList: number[] = [];
	for (let i = 0; i < cd.sw_choo.length; i++) {
		const wn = cd.well_names?.[i];
		if (allowedWells && wn && !allowedWells.has(wn)) continue;
		const zn = cd.zones?.[i];
		if (allowedZones && zn && !allowedZones.has(zn)) continue;
		if (activeSysMembers && (!zn || !activeSysMembers.has(zn.toUpperCase()))) continue;
		const d = cd.depths?.[i];
		if (typeof d === 'number' && (d < minD || d > maxD)) continue;
		idxList.push(i);
	}

	const PALETTE = [
		'#2563eb',
		'#16a34a',
		'#d97706',
		'#dc2626',
		'#9333ea',
		'#0891b2',
		'#db2777',
		'#4f46e5',
		'#0d9488',
		'#ea580c'
	];

	if (plotView === 'parity') {
		const addGroupScatter = (
			name: string,
			xs: number[],
			ys: number[],
			texts: string[],
			color: string
		) => {
			if (xs.length === 0) return;
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name,
				x: xs,
				y: ys,
				text: texts,
				hovertemplate: '%{text}<extra></extra>',
				marker: { size: 5.5, color, opacity: 0.78 }
			});
		};

		if (colorBy === 'swb') {
			const xs: number[] = [];
			const ys: number[] = [];
			const cs: number[] = [];
			const texts: string[] = [];
			for (const i of idxList) {
				const obs = cd.swt?.[i];
				const pred = cd.sw_choo[i];
				const swb = cd.swb[i];
				if (obs !== null && obs !== undefined && Number.isFinite(obs) && Number.isFinite(pred)) {
					xs.push(obs);
					ys.push(pred);
					cs.push(Number.isFinite(swb) ? swb : 0);
					texts.push(
						`${cd.well_names[i]} | ${cd.zones[i]}<br>SWT=${obs.toFixed(3)}, SW_CHOO=${pred.toFixed(3)}, Swb=${(swb ?? 0).toFixed(2)}`
					);
				}
			}
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'SW_CHOO vs SWT',
				x: xs,
				y: ys,
				text: texts,
				hovertemplate: '%{text}<extra></extra>',
				marker: {
					size: 5.5,
					color: cs,
					colorscale: 'Viridis',
					cmin: 0,
					cmax: 0.6,
					opacity: 0.82,
					colorbar: { title: { text: 'Swb (v/v)', font: { size: 10 } }, thickness: 11 }
				}
			});
		} else {
			const groups = new Map<string, { xs: number[]; ys: number[]; texts: string[] }>();
			for (const i of idxList) {
				const obs = cd.swt?.[i];
				const pred = cd.sw_choo[i];
				if (obs === null || obs === undefined || !Number.isFinite(obs) || !Number.isFinite(pred)) continue;
				const gk = colorBy === 'zone' ? (cd.zones[i] || 'Unknown') : (cd.well_names[i] || 'Well');
				if (!groups.has(gk)) groups.set(gk, { xs: [], ys: [], texts: [] });
				const g = groups.get(gk)!;
				g.xs.push(obs);
				g.ys.push(pred);
				g.texts.push(
					`${cd.well_names[i]} | ${cd.zones[i]}<br>SWT=${obs.toFixed(3)}, SW_CHOO=${pred.toFixed(3)}, Swb=${(cd.swb[i] ?? 0).toFixed(2)}`
				);
			}
			let ci = 0;
			for (const [gk, g] of groups.entries()) {
				addGroupScatter(gk, g.xs, g.ys, g.texts, PALETTE[ci % PALETTE.length]);
				ci++;
			}
		}

		// 1:1 line and ±0.10 v/v error bands
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: '1:1 Parity',
			x: [0, 1],
			y: [0, 1],
			line: { color: '#0f172a', width: 1.5, dash: 'solid' },
			hoverinfo: 'skip'
		});
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: '±0.10 v/v',
			x: [0, 0.9, null, 0.1, 1],
			y: [0.1, 1, null, 0, 0.9],
			line: { color: '#64748b', width: 1.1, dash: 'dot' },
			hoverinfo: 'skip'
		});

		const pm = cd.parity_overall;
		const statsSuffix =
			pm && pm.rmse !== null
				? ` — RMSE=${pm.rmse.toFixed(3)}, Bias=${(pm.bias ?? 0) >= 0 ? '+' : ''}${(pm.bias ?? 0).toFixed(3)}, R²=${pm.r2 !== null ? pm.r2.toFixed(2) : '—'}`
				: '';
		baseLayout.dragmode = 'zoom';
		baseLayout.xaxis.title = { text: `Log Total Water Saturation SWT (v/v)${statsSuffix}` };
		baseLayout.yaxis.title = { text: 'Choo Capillary Water Saturation SW_CHOO (v/v)' };
		baseLayout.xaxis.range = [0, 1];
		baseLayout.yaxis.range = [0, 1];
		return { traces, layout: baseLayout };
	}

	// Default Choo view: J vs Sw with Python SSOT iso-Swb reference curves
	const useSwt = idxList.some((i) => cd.swt?.[i] !== null && cd.swt?.[i] !== undefined);
	if (colorBy === 'swb') {
		const xs: number[] = [];
		const ys: number[] = [];
		const cs: number[] = [];
		const texts: string[] = [];
		for (const i of idxList) {
			const xVal = useSwt && cd.swt?.[i] !== null && cd.swt?.[i] !== undefined ? cd.swt[i]! : cd.sw_choo[i];
			const jVal = cd.j[i];
			if (Number.isFinite(xVal) && Number.isFinite(jVal) && jVal > 0) {
				xs.push(xVal);
				ys.push(jVal);
				cs.push(Number.isFinite(cd.swb[i]) ? cd.swb[i] : 0);
				texts.push(
					`${cd.well_names[i]} | ${cd.zones[i]}<br>${useSwt ? 'SWT' : 'SW_CHOO'}=${xVal.toFixed(3)}, J=${jVal.toFixed(3)}, Swb=${(cd.swb[i] ?? 0).toFixed(2)}`
				);
			}
		}
		traces.push({
			type: 'scatter',
			mode: 'markers',
			name: useSwt ? 'Log SWT vs J' : 'SW_CHOO vs J',
			x: xs,
			y: ys,
			text: texts,
			hovertemplate: '%{text}<extra></extra>',
			marker: {
				size: 5.5,
				color: cs,
				colorscale: 'Viridis',
				cmin: 0,
				cmax: 0.6,
				opacity: 0.8,
				colorbar: { title: { text: 'Swb (v/v)', font: { size: 10 } }, thickness: 11 }
			}
		});
	} else {
		const groups = new Map<string, { xs: number[]; ys: number[]; texts: string[] }>();
		for (const i of idxList) {
			const xVal = useSwt && cd.swt?.[i] !== null && cd.swt?.[i] !== undefined ? cd.swt[i]! : cd.sw_choo[i];
			const jVal = cd.j[i];
			if (!Number.isFinite(xVal) || !Number.isFinite(jVal) || jVal <= 0) continue;
			const gk = colorBy === 'zone' ? (cd.zones[i] || 'Unknown') : (cd.well_names[i] || 'Well');
			if (!groups.has(gk)) groups.set(gk, { xs: [], ys: [], texts: [] });
			const g = groups.get(gk)!;
			g.xs.push(xVal);
			g.ys.push(jVal);
			g.texts.push(
				`${cd.well_names[i]} | ${cd.zones[i]}<br>${useSwt ? 'SWT' : 'SW_CHOO'}=${xVal.toFixed(3)}, J=${jVal.toFixed(3)}, Swb=${(cd.swb[i] ?? 0).toFixed(2)}`
			);
		}
		let ci = 0;
		for (const [gk, g] of groups.entries()) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: gk,
				x: g.xs,
				y: g.ys,
				text: g.texts,
				hovertemplate: '%{text}<extra></extra>',
				marker: { size: 5, color: PALETTE[ci % PALETTE.length], opacity: 0.7 }
			});
			ci++;
		}
	}

	// Overlay Python SSOT iso-Swb reference curves with distinct line styles
	const isoDashes = ['solid', 'dash', 'dot', 'dashdot'];
	const isoColors = ['#0f766e', '#0369a1', '#b45309', '#991b1b'];
	(cd.iso_swb_curves ?? []).forEach((curve, idx) => {
		if (!curve?.sw?.length || !curve?.j?.length) return;
		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: `Choo Swb=${curve.swb.toFixed(2)} (b0=${cd.b0.toFixed(2)})`,
			x: curve.sw,
			y: curve.j,
			line: {
				color: isoColors[idx % isoColors.length],
				width: 2,
				dash: isoDashes[idx % isoDashes.length]
			},
			hovertemplate: `Iso-Swb=${curve.swb.toFixed(2)}: Sw=%{x:.3f}, J=%{y:.3f}<extra></extra>`
		});
	});

	baseLayout.dragmode = 'zoom';
	baseLayout.xaxis.title = {
		text: useSwt
			? `Log Total Water Saturation SWT (v/v) vs Choo iso-Swb (b0=${cd.b0.toFixed(2)})`
			: `Choo Capillary Water Saturation SW_CHOO (v/v) (b0=${cd.b0.toFixed(2)})`
	};
	baseLayout.xaxis.range = [0, 1];
	baseLayout.yaxis.title = { text: 'Leverett J = 0.2166·(Pc/σcosθ)·√(k/φt) (dimless)' };
	if (shfLogScale) {
		baseLayout.yaxis.type = 'log';
	}
	return { traces, layout: baseLayout };
}

