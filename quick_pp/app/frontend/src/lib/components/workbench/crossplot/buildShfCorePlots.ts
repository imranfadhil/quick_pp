import { wellData } from '$lib/state/wellData.svelte';
import { projectData } from '$lib/state/projectData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { getRockTypeColor, PETRO_COLORS } from '$lib/utils/petrophysicsColors';
import { fmtNum } from '$lib/utils/formatters';
import { classifySampleFlag, resolveSampleFlags } from '$lib/utils/crossplotFlags';
import { computePermAxisExponents, computePoroAxisRange } from '$lib/utils/coreParityMetrics';
import { satCurvesForMethod } from '$lib/utils/satBasis';
import { buildChooTraces, buildScalCurveFitTraces, buildPseudoJTraces } from './buildScalPseudoJHelpers';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export function buildShfCorePlot(ctx: CrossplotBuildCtx): CrossplotBuildResult | null {
	const {
		effectiveMode,
		indices,
		deptAll,
		traces,
		shapes,
		baseLayout,
		dUnit,
		toDispDepth,
		corePoroZoom,
		shfView,
	} = ctx;

	if (effectiveMode === 'shf') {
		const sp = projectData.shfParams;
		const fwl = sp.fwl;
		const sr = projectData.shfResult;
		const scal = sr?.scal_data;
		const isPseudoJMode = (sp.calibrationSource ?? 'scal') === 'pseudo_j';
		const isChooMode = (sp.calibrationSource ?? 'scal') === 'choo';

		if (workbench.scope === 'multi-well' && shfView === 'fwl_diag') {
			const opt = projectData.shfOptResult;
			if (!opt) {
				baseLayout.xaxis.title = { text: `Candidate FWL (${dUnit} TVDSS)` };
				baseLayout.yaxis.title = { text: 'Objective Loss' };
				return { traces: [], layout: baseLayout };
			}

			const activeSys =
				projectData.shfOptParams.solvePerZone &&
				sp.activeSystem &&
				sp.activeSystem !== 'ALL'
					? sp.activeSystem
					: null;

			// Resolve system-specific or global grid profile & well metrics
			const sysProfiles = opt.system_grid_profiles ?? {};
			const sysWellMap = opt.system_well_metrics ?? {};
			const matchedSysKey = activeSys
				? Object.keys(sysProfiles).find(
						(k) => k.trim().toUpperCase() === activeSys.trim().toUpperCase()
					)
				: undefined;

			const gridProfile: Array<{ fwl: number; objective_loss: number }> =
				matchedSysKey && Array.isArray(sysProfiles[matchedSysKey]) && sysProfiles[matchedSysKey].length > 0
					? sysProfiles[matchedSysKey]
					: Array.isArray(opt.grid_profile)
						? opt.grid_profile
						: [];

			const sysMetricRow = matchedSysKey
				? (opt.zone_metrics ?? []).find(
						(r: any) =>
							String(r?.zone || '').trim().toUpperCase() ===
							matchedSysKey.trim().toUpperCase()
					)
				: null;

			const refFwlM: number =
				typeof sysMetricRow?.fwl === 'number'
					? sysMetricRow.fwl
					: typeof opt.fwl === 'number'
						? opt.fwl
						: sp.fwl;
			const refOwcM: number | null =
				typeof sysMetricRow?.owc === 'number'
					? sysMetricRow.owc
					: typeof opt.owc === 'number'
						? opt.owc
						: null;
			const refContactType: string =
				sysMetricRow?.contact_type ?? (sp.fluidSystem === 'gas' ? 'GWC' : 'OWC');
			const sysPriorObj = matchedSysKey
				? projectData.getShfSystemMdtPrior(matchedSysKey)
				: null;
			const mdtFwlM: number | null =
				typeof sysMetricRow?.mdt_fwl === 'number' && Number.isFinite(sysMetricRow.mdt_fwl)
					? sysMetricRow.mdt_fwl
					: sysPriorObj
						? sysPriorObj.fwl
						: typeof opt.mdt_fwl === 'number' && Number.isFinite(opt.mdt_fwl)
							? opt.mdt_fwl
							: null;
			const mdtTolM: number | null =
				typeof sysMetricRow?.mdt_tolerance === 'number' &&
				Number.isFinite(sysMetricRow.mdt_tolerance) &&
				sysMetricRow.mdt_tolerance > 0
					? sysMetricRow.mdt_tolerance
					: sysPriorObj?.tolerance && sysPriorObj.tolerance > 0
						? sysPriorObj.tolerance
						: projectData.shfOptParams.mdtTolerance &&
							  projectData.shfOptParams.mdtTolerance > 0
							? projectData.shfOptParams.mdtTolerance
							: null;

			const wellRowsRaw: any[] =
				matchedSysKey && Array.isArray(sysWellMap[matchedSysKey]) && sysWellMap[matchedSysKey].length > 0
					? sysWellMap[matchedSysKey]
					: Array.isArray(opt.well_metrics)
						? opt.well_metrics
						: [];

			const hasWellBars = wellRowsRaw.length > 0;
			const diagTraces: any[] = [];
			const diagShapes: any[] = [];
			const diagAnnotations: any[] = [];

			if (gridProfile.length > 0) {
				const xs = gridProfile.map((p) => toDispDepth(Number(p.fwl)));
				const ys = gridProfile.map((p) => Number(p.objective_loss));
				const yMin = Math.min(...ys);
				const yMax = Math.max(...ys);

				diagTraces.push({
					type: 'scatter',
					mode: 'lines',
					name: matchedSysKey ? `${matchedSysKey} Loss` : 'Field Loss',
					x: xs,
					y: ys,
					xaxis: 'x',
					yaxis: 'y',
					line: { color: '#2563EB', width: 2 },
					fill: 'tozeroy',
					fillcolor: 'rgba(37, 99, 235, 0.08)',
					hovertemplate: `FWL: %{x:.1f} ${dUnit}<br>Loss: %{y:.4f}<extra></extra>`
				});

				const fwlDisp = toDispDepth(refFwlM);
				diagShapes.push({
					type: 'line',
					xref: 'x',
					yref: 'y',
					x0: fwlDisp,
					x1: fwlDisp,
					y0: yMin,
					y1: yMax,
					line: { color: '#1D4ED8', width: 2, dash: 'dash' }
				});
				diagAnnotations.push({
					xref: 'x',
					yref: 'y',
					x: fwlDisp,
					y: yMax,
					xanchor: 'left',
					yanchor: 'top',
					showarrow: false,
					text: ` FWL ${fwlDisp.toFixed(1)}${dUnit}`,
					font: { family: 'JetBrains Mono', size: 9, color: '#1D4ED8' },
					bgcolor: 'rgba(239, 246, 255, 0.9)'
				});

				if (refOwcM !== null && Number.isFinite(refOwcM)) {
					const owcDisp = toDispDepth(refOwcM);
					const owcCol = refContactType === 'GWC' ? '#DC2626' : '#15803D';
					diagShapes.push({
						type: 'line',
						xref: 'x',
						yref: 'y',
						x0: owcDisp,
						x1: owcDisp,
						y0: yMin,
						y1: yMax,
						line: { color: owcCol, width: 1.5, dash: 'dot' }
					});
					diagAnnotations.push({
						xref: 'x',
						yref: 'y',
						x: owcDisp,
						y: yMin + (yMax - yMin) * 0.82,
						xanchor: 'right',
						yanchor: 'top',
						showarrow: false,
						text: `${refContactType} ${owcDisp.toFixed(1)}${dUnit} `,
						font: { family: 'JetBrains Mono', size: 8.5, color: owcCol },
						bgcolor: 'rgba(255, 255, 255, 0.85)'
					});
				}

				if (mdtFwlM !== null) {
					const mdtDisp = toDispDepth(mdtFwlM);
					if (mdtTolM !== null && mdtTolM > 0) {
						const loDisp = toDispDepth(mdtFwlM - mdtTolM);
						const hiDisp = toDispDepth(mdtFwlM + mdtTolM);
						diagShapes.push({
							type: 'rect',
							xref: 'x',
							yref: 'y',
							x0: loDisp,
							x1: hiDisp,
							y0: yMin,
							y1: yMax,
							fillcolor: 'rgba(124, 58, 237, 0.12)',
							line: { width: 0 },
							layer: 'below'
						});
					}
					diagShapes.push({
						type: 'line',
						xref: 'x',
						yref: 'y',
						x0: mdtDisp,
						x1: mdtDisp,
						y0: yMin,
						y1: yMax,
						line: { color: '#7C3AED', width: 1.6, dash: 'dashdot' }
					});
					diagAnnotations.push({
						xref: 'x',
						yref: 'y',
						x: mdtDisp,
						y: yMin + (yMax - yMin) * 0.65,
						xanchor: 'left',
						yanchor: 'top',
						showarrow: false,
						text:
							mdtTolM !== null && mdtTolM > 0
								? ` MDT ${mdtDisp.toFixed(1)} ±${toDispDepth(mdtTolM).toFixed(1)}${dUnit}`
								: ` MDT ${mdtDisp.toFixed(1)}${dUnit}`,
						font: { family: 'JetBrains Mono', size: 8.5, color: '#7C3AED' },
						bgcolor: 'rgba(245, 243, 255, 0.9)'
					});
				}
			}

			if (hasWellBars) {
				const sortedW = [...wellRowsRaw].sort((a, b) => {
					const oa = Number(
						a.fwl_offset_from_system ?? a.fwl_offset_from_global ?? 0
					);
					const ob = Number(
						b.fwl_offset_from_system ?? b.fwl_offset_from_global ?? 0
					);
					return oa - ob;
				});
				const wellLabels = sortedW.map((r) => String(r.well_name ?? r.WELL_NAME ?? 'Well'));
				const offsetsM = sortedW.map((r) =>
					Number(r.fwl_offset_from_system ?? r.fwl_offset_from_global ?? 0)
				);
				const offsetsDisp = offsetsM.map((m) => toDispDepth(m));
				const barColors = offsetsM.map((m) =>
					Math.abs(m) <= 3.0 ? '#16A34A' : Math.abs(m) <= 8.0 ? '#D97706' : '#DC2626'
				);
				const hoverText = sortedW.map((r, idx) => {
					const fw = Number(r.fwl_well ?? refFwlM);
					const nS = Number(r.n_samples ?? 0);
					const sign = offsetsDisp[idx] >= 0 ? '+' : '';
					return (
						`<b>${wellLabels[idx]}</b><br>` +
						`Well FWL: ${toDispDepth(fw).toFixed(1)} ${dUnit}<br>` +
						`Offset: ${sign}${offsetsDisp[idx].toFixed(1)} ${dUnit}<br>` +
						`Samples: ${nS}`
					);
				});

				diagTraces.push({
					type: 'bar',
					orientation: 'h',
					name: 'Well ΔFWL',
					x: offsetsDisp,
					y: wellLabels,
					xaxis: 'x2',
					yaxis: 'y2',
					marker: { color: barColors, opacity: 0.85 },
					text: hoverText,
					hovertemplate: '%{text}<extra></extra>',
					showlegend: false
				});

				diagShapes.push({
					type: 'line',
					xref: 'x2',
					yref: 'y2',
					x0: 0,
					x1: 0,
					y0: -0.5,
					y1: wellLabels.length - 0.5,
					line: { color: '#334155', width: 1.2 }
				});
			}

			const scopeTitle = matchedSysKey
				? `FWL Sensitivity — ${matchedSysKey}`
				: 'FWL Sensitivity — Field-Wide';
			const layoutDiag: any = {
				autosize: true,
				paper_bgcolor: '#FFFFFF',
				plot_bgcolor: '#F8FAFC',
				margin: { l: hasWellBars ? 72 : 52, r: 16, t: 28, b: 36 },
				showlegend: false,
				dragmode: 'pan',
				hovermode: 'closest',
				title: {
					text: scopeTitle,
					font: { family: 'Inter', size: 11, color: '#0F172A' },
					x: 0.02,
					xanchor: 'left'
				},
				xaxis: {
					domain: [0, 1],
					anchor: 'y',
					title: {
						text: `Candidate FWL (${dUnit} TVDSS)`,
						font: { family: 'Inter', size: 9.5, color: '#475569' }
					},
					showgrid: true,
					gridcolor: '#E2E8F0',
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#475569' }
				},
				yaxis: {
					domain: hasWellBars ? [0.54, 0.96] : [0.08, 0.96],
					anchor: 'x',
					title: {
						text: `Loss (${String(projectData.shfOptParams.optLoss ?? 'bvw').toUpperCase()})`,
						font: { family: 'Inter', size: 9.5, color: '#475569' }
					},
					showgrid: true,
					gridcolor: '#E2E8F0',
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#475569' }
				},
				shapes: diagShapes,
				annotations: diagAnnotations
			};

			if (hasWellBars) {
				layoutDiag.xaxis2 = {
					domain: [0, 1],
					anchor: 'y2',
					title: {
						text: `Per-Well FWL Offset ΔFWL (${dUnit}: green ≤ ${toDispDepth(3).toFixed(0)}, amber ≤ ${toDispDepth(8).toFixed(0)}, red > ${toDispDepth(8).toFixed(0)})`,
						font: { family: 'Inter', size: 9, color: '#475569' }
					},
					showgrid: true,
					gridcolor: '#E2E8F0',
					zeroline: true,
					zerolinecolor: '#475569',
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#475569' }
				};
				layoutDiag.yaxis2 = {
					domain: [0.06, 0.38],
					anchor: 'x2',
					automargin: true,
					tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#334155' }
				};
			}

			return { traces: diagTraces, layout: layoutDiag };
		}

		if (workbench.scope === 'multi-well' && shfView === 'scal_fit') {
			if (isChooMode) {
				return buildChooTraces(ctx);
			}
			if (isPseudoJMode) {
				return buildPseudoJTraces(ctx);
			}
			if (scal && Array.isArray(scal.pc) && scal.pc.length > 0) {
				return buildScalCurveFitTraces(ctx);
			}
		}

		if (workbench.scope === 'multi-well' && sr) {
			const allowedWells =
				projectData.wells.length > 0 &&
				projectData.selectedWellNames.length < projectData.wells.length
					? new Set(projectData.selectedWellNames)
					: null;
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
			const allowedZones =
				workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
			const fwlLookup = new Map<string, number>();
			if (projectData.shfOptParams.solvePerZone) {
				const rawMap = sp.fwlByZone ?? sr.fwl_by_zone ?? {};
				for (const [k, v] of Object.entries(rawMap)) {
					if (k && typeof v === 'number' && Number.isFinite(v)) {
						fwlLookup.set(k.trim().toUpperCase(), v);
					}
				}
				for (const grp of sp.zoneGroups ?? []) {
					const gf = fwlLookup.get(grp.name.trim().toUpperCase());
					if (gf !== undefined) {
						for (const mz of grp.zones) fwlLookup.set(mz.trim().toUpperCase(), gf);
					}
				}
			}
			const grouped = new Map<number, { sw: number[]; hafwl: number[] }>();
			sr.depths.forEach((d, i) => {
				const wn = sr.well_names?.[i];
				if (allowedWells && wn && !allowedWells.has(wn)) return;
				const zn = sr.zones?.[i];
				if (allowedZones && zn && !allowedZones.has(zn)) return;
				if (activeSysMembers && (!zn || !activeSysMembers.has(zn.toUpperCase()))) return;
				if (typeof d === 'number' && (d < minD || d > maxD)) return;
				const s = sr.shf[i];
				const rf = sr.rock_flags[i] ?? 1;
				const effFwl =
					projectData.shfOptParams.solvePerZone && zn
						? (fwlLookup.get(zn.trim().toUpperCase()) ?? fwl)
						: fwl;
				const tvdssVal = sr.tvd?.[i] ?? d;
				const h = typeof tvdssVal === 'number' ? effFwl - tvdssVal : NaN;
				if (Number.isFinite(s) && Number.isFinite(h) && h >= 0) {
					if (!grouped.has(rf)) grouped.set(rf, { sw: [], hafwl: [] });
					grouped.get(rf)!.sw.push(s as number);
					grouped.get(rf)!.hafwl.push(h);
				}
			});
			for (const [rf, g] of grouped.entries()) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `RT ${rf}`,
					x: g.sw,
					y: g.hafwl.map(toDispDepth),
					marker: { size: 5.5, color: getRockTypeColor(rf), opacity: 0.85 }
				});
			}
		} else {
			const swArr =
				wellData.curves['SHF'] ??
				wellData.curves[satCurvesForMethod(workbench.saturationParams.method).sw] ??
				[];
			const tvdssArr = wellData.curves['TVDSS'] ?? wellData.curves['TVD'] ?? deptAll;
			const xs: number[] = [];
			const ys: number[] = [];
			for (const idx of indices) {
				const sw = swArr[idx];
				const dSub = tvdssArr[idx] ?? deptAll[idx];
				const h = fwl - dSub;
				if (Number.isFinite(sw) && Number.isFinite(h)) {
					xs.push(sw);
					ys.push(toDispDepth(h));
				}
			}
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Sw vs HAFWL (TVDSS)',
				x: xs,
				y: ys,
				marker: { size: 5.5, color: PETRO_COLORS.water }
			});
		}

		baseLayout.dragmode = 'pan';
		baseLayout.xaxis.title = { text: 'Water Saturation Sw (v/v)' };
		baseLayout.xaxis.range = [0, 1];
		baseLayout.xaxis.fixedrange = true;
		baseLayout.yaxis.fixedrange = false;
		baseLayout.yaxis.title = { text: `Height Above FWL — HAFWL (${dUnit} TVDSS)` };
		return { traces, layout: baseLayout };
	}

	if (effectiveMode === 'core-qc') {
		const cc = wellData.coreComparison;
		const subView = workbench.coreQcView;
		const activePoro = cc.activePoroCurve;
		const getPhi = (r: (typeof cc.rows)[number]) => (activePoro === 'PHIE' ? r.PHIE : r.PHIT);
		const getErrPhi = (r: (typeof cc.rows)[number]) =>
			activePoro === 'PHIE' ? r.ERR_PHIE : r.ERR_PHIT;
		const getAbsErrPhi = (r: (typeof cc.rows)[number]) =>
			activePoro === 'PHIE' ? r.ABS_ERR_PHIE : r.ABS_ERR_PHIT;
		const getRelErrPhi = (r: (typeof cc.rows)[number]) =>
			activePoro === 'PHIE' ? r.REL_ERR_PHIE : r.REL_ERR_PHIT;

		const poroRows = cc.rows.filter(
			(r) => r.CPORE !== null && getPhi(r) !== null && getErrPhi(r) !== null
		);
		const permRows = cc.rows.filter(
			(r) => r.CPERM !== null && r.PERM !== null && r.LOG10_ERR_PERM !== null
		);
		const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);
		const coreFlagSuffix = (logIndex: number) => {
			const f = classifySampleFlag(sampleFlags, logIndex);
			return f === 'badhole'
				? ' · ⚠ BADHOLE log depth'
				: f === 'coal'
					? ' · COAL log depth'
					: f === 'tight'
						? ' · TIGHT / CEMENT log depth'
						: '';
		};
		let coreBhLegendShown = false;
		let coreCoalLegendShown = false;
		const pushCoreFlagHalos = (
			rows: typeof poroRows,
			getX: (r: (typeof poroRows)[number]) => number,
			getY: (r: (typeof poroRows)[number]) => number,
			xAxis: string,
			yAxis: string
		) => {
			const bhRows = rows.filter((r) => classifySampleFlag(sampleFlags, r.logIndex) === 'badhole');
			const coalRows = rows.filter((r) => classifySampleFlag(sampleFlags, r.logIndex) === 'coal');
			if (bhRows.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Badhole Log Depth (${bhRows.length})`,
					legendgroup: 'core-badhole',
					showlegend: !coreBhLegendShown,
					x: bhRows.map(getX),
					y: bhRows.map(getY),
					xaxis: xAxis,
					yaxis: yAxis,
					hoverinfo: 'skip',
					marker: {
						size: 11.5,
						color: 'rgba(220, 38, 38, 0.12)',
						symbol: 'circle-open',
						line: { color: '#DC2626', width: 2 }
					}
				});
				coreBhLegendShown = true;
			}
			if (coalRows.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'markers',
					name: `Coal Log Depth (${coalRows.length})`,
					legendgroup: 'core-coal',
					showlegend: !coreCoalLegendShown,
					x: coalRows.map(getX),
					y: coalRows.map(getY),
					xaxis: xAxis,
					yaxis: yAxis,
					hoverinfo: 'skip',
					marker: {
						size: 11.5,
						color: 'rgba(30, 41, 59, 0.12)',
						symbol: 'square-open',
						line: { color: '#0F172A', width: 2 }
					}
				});
				coreCoalLegendShown = true;
			}
		};

		const buildPoroParityTraces = (xAxis: string, yAxis: string) => {
			const [minP, maxP] = computePoroAxisRange(
				poroRows.map((r) => r.CPORE!),
				poroRows.map((r) => getPhi(r)!),
				corePoroZoom
			);

			const stemX: (number | null)[] = [];
			const stemY: (number | null)[] = [];
			for (const r of poroRows) {
				stemX.push(r.CPORE!, r.CPORE!, null);
				stemY.push(r.CPORE!, getPhi(r)!, null);
			}
			if (stemX.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Φ Residual',
					x: stemX,
					y: stemY,
					xaxis: xAxis,
					yaxis: yAxis,
					showlegend: false,
					hoverinfo: 'skip',
					line: { color: 'rgba(100, 116, 139, 0.45)', width: 1.2 }
				});
			}

			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: '1:1 Parity',
				x: [minP, maxP],
				y: [minP, maxP],
				xaxis: xAxis,
				yaxis: yAxis,
				line: { color: '#0F172A', width: 1.6 }
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: '±0.02 v/v (±2 p.u.)',
				x: [minP, maxP, null, minP, maxP],
				y: [minP + 0.02, maxP + 0.02, null, minP - 0.02, maxP - 0.02],
				xaxis: xAxis,
				yaxis: yAxis,
				line: { color: '#94A3B8', width: 1.1, dash: 'dash' },
				hoverinfo: 'skip'
			});

			if (cc.poro.count > 1) {
				const fitY0 = cc.poro.slope * minP + cc.poro.intercept;
				const fitY1 = cc.poro.slope * maxP + cc.poro.intercept;
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `Φ Fit (${cc.poro.slope.toFixed(2)}x${cc.poro.intercept >= 0 ? '+' : ''}${cc.poro.intercept.toFixed(3)})`,
					x: [minP, maxP],
					y: [fitY0, fitY1],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#2563EB', width: 1.8, dash: 'dot' }
				});
			}

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `${activePoro} vs CPORE`,
				x: poroRows.map((r) => r.CPORE!),
				y: poroRows.map((r) => getPhi(r)!),
				xaxis: xAxis,
				yaxis: yAxis,
				customdata: poroRows.map((r) => r.logIndex),
				text: poroRows.map((r) => {
					const phi = getPhi(r);
					const err = getErrPhi(r)!;
					const rel = getRelErrPhi(r);
					return (
						`${r.SAMPLE} @ ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})${coreFlagSuffix(r.logIndex)}<br>` +
						`CPORE: ${fmtNum(r.CPORE, 4)} v/v | ${activePoro}: ${fmtNum(phi, 4)} v/v<br>` +
						`Error (${activePoro}−CPORE): ${err >= 0 ? '+' : ''}${fmtNum(err, 4)} v/v (${fmtNum(rel, 1)}%)`
					);
				}),
				hovertemplate: '%{text}<extra></extra>',
				marker: {
					size: 7,
					color: poroRows.map((r) => {
						const ae = getAbsErrPhi(r) ?? 0;
						return ae <= 0.02 ? '#16A34A' : ae <= 0.04 ? '#D97706' : '#DC2626';
					}),
					line: { color: '#0F172A', width: 0.8 }
				}
			});

			pushCoreFlagHalos(
				poroRows,
				(r) => r.CPORE!,
				(r) => getPhi(r)!,
				xAxis,
				yAxis
			);

			return [minP, maxP] as const;
		};

		const buildPermParityTraces = (xAxis: string, yAxis: string) => {
			const [minExp, maxExp] = computePermAxisExponents(
				permRows.map((r) => r.CPERM!),
				permRows.map((r) => r.PERM!)
			);
			const minVal = Math.pow(10, minExp);
			const maxVal = Math.pow(10, maxExp);

			const stemX: (number | null)[] = [];
			const stemY: (number | null)[] = [];
			for (const r of permRows) {
				stemX.push(r.CPERM!, r.CPERM!, null);
				stemY.push(r.CPERM!, r.PERM!, null);
			}
			if (stemX.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'K Residual',
					x: stemX,
					y: stemY,
					xaxis: xAxis,
					yaxis: yAxis,
					showlegend: false,
					hoverinfo: 'skip',
					line: { color: 'rgba(100, 116, 139, 0.45)', width: 1.2 }
				});
			}

			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: xAxis === 'x' ? '1:1 Parity' : '1:1 K Parity',
				showlegend: xAxis === 'x',
				x: [minVal, maxVal],
				y: [minVal, maxVal],
				xaxis: xAxis,
				yaxis: yAxis,
				line: { color: '#0F172A', width: 1.6 }
			});
			const halfDecFactor = Math.pow(10, 0.5);
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: '±0.5 dec (×3.16)',
				x: [minVal, maxVal, null, minVal, maxVal],
				y: [
					minVal * halfDecFactor,
					maxVal * halfDecFactor,
					null,
					minVal / halfDecFactor,
					maxVal / halfDecFactor
				],
				xaxis: xAxis,
				yaxis: yAxis,
				line: { color: '#94A3B8', width: 1.1, dash: 'dash' },
				hoverinfo: 'skip'
			});
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: '±1.0 dec (×10)',
				x: [minVal, maxVal, null, minVal, maxVal],
				y: [minVal * 10, maxVal * 10, null, minVal / 10, maxVal / 10],
				xaxis: xAxis,
				yaxis: yAxis,
				line: { color: '#CBD5E1', width: 1.0, dash: 'dot' },
				hoverinfo: 'skip'
			});

			if (cc.perm.count > 1) {
				const y0 = Math.pow(10, cc.perm.slope * minExp + cc.perm.intercept);
				const y1 = Math.pow(10, cc.perm.slope * maxExp + cc.perm.intercept);
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: `K Fit (slope=${cc.perm.slope.toFixed(2)})`,
					x: [minVal, maxVal],
					y: [y0, y1],
					xaxis: xAxis,
					yaxis: yAxis,
					line: { color: '#7C3AED', width: 1.8, dash: 'dot' }
				});
			}

			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'PERM vs CPERM',
				x: permRows.map((r) => r.CPERM!),
				y: permRows.map((r) => r.PERM!),
				xaxis: xAxis,
				yaxis: yAxis,
				customdata: permRows.map((r) => r.logIndex),
				text: permRows.map(
					(r) =>
						`${r.SAMPLE} @ ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})${coreFlagSuffix(r.logIndex)}<br>` +
						`CPERM: ${fmtNum(r.CPERM, 2)} mD | PERM: ${fmtNum(r.PERM, 2)} mD<br>` +
						`log10 Error: ${r.LOG10_ERR_PERM! >= 0 ? '+' : ''}${fmtNum(r.LOG10_ERR_PERM, 3)} dec (${fmtNum(r.FACTOR_PERM, 2)}×)`
				),
				hovertemplate: '%{text}<extra></extra>',
				marker: {
					size: 7,
					symbol: 'diamond',
					color: permRows.map((r) => {
						const ae = r.ABS_LOG10_ERR_PERM ?? 0;
						return ae <= 0.5 ? '#16A34A' : ae <= 1.0 ? '#D97706' : '#DC2626';
					}),
					line: { color: '#0F172A', width: 0.8 }
				}
			});

			pushCoreFlagHalos(
				permRows,
				(r) => r.CPERM!,
				(r) => r.PERM!,
				xAxis,
				yAxis
			);

			return [minExp, maxExp] as const;
		};

		const buildPoroDepthErrorTraces = (xAxis: string, yAxis: string) => {
			const stemX: (number | null)[] = [];
			const stemY: (number | null)[] = [];
			for (const r of poroRows) {
				const rd = toDispDepth(r.DEPTH);
				stemX.push(0, getErrPhi(r)!, null);
				stemY.push(rd, rd, null);
			}
			if (stemX.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'ΔΦ Stem',
					x: stemX,
					y: stemY,
					xaxis: xAxis,
					yaxis: yAxis,
					showlegend: false,
					hoverinfo: 'skip',
					line: { color: 'rgba(37, 99, 235, 0.45)', width: 1.4 }
				});
			}
			if (poroRows.length > 0) {
				const minD = toDispDepth(Math.min(...poroRows.map((r) => r.DEPTH)));
				const maxD = toDispDepth(Math.max(...poroRows.map((r) => r.DEPTH)));
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Zero Error',
					showlegend: false,
					x: [0, 0],
					y: [minD, maxD],
					xaxis: xAxis,
					yaxis: yAxis,
					hoverinfo: 'skip',
					line: { color: '#0F172A', width: 1.3 }
				});
				if (cc.poro.rmse !== null) {
					const rm = cc.poro.rmse;
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `±RMSE (±${fmtNum(rm, 3)})`,
						x: [rm, rm, null, -rm, -rm],
						y: [minD, maxD, null, minD, maxD],
						xaxis: xAxis,
						yaxis: yAxis,
						hoverinfo: 'skip',
						line: { color: '#DC2626', width: 1.1, dash: 'dash' }
					});
				}
			}
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: `Δ${activePoro} (${activePoro}−CPORE)`,
				x: poroRows.map((r) => getErrPhi(r)!),
				y: poroRows.map((r) => toDispDepth(r.DEPTH)),
				xaxis: xAxis,
				yaxis: yAxis,
				customdata: poroRows.map((r) => r.logIndex),
				text: poroRows.map((r) => {
					const phi = getPhi(r);
					const err = getErrPhi(r)!;
					const rel = getRelErrPhi(r);
					return (
						`${r.SAMPLE} @ ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})<br>` +
						`${activePoro}: ${fmtNum(phi, 4)} | CPORE: ${fmtNum(r.CPORE, 4)} v/v<br>` +
						`Δ${activePoro}: ${err >= 0 ? '+' : ''}${fmtNum(err, 4)} v/v (${fmtNum(rel, 1)}%)`
					);
				}),
				hovertemplate: '%{text}<extra></extra>',
				marker: {
					size: 6.5,
					color: poroRows.map((r) => {
						const ae = getAbsErrPhi(r) ?? 0;
						return ae <= 0.02 ? '#16A34A' : ae <= 0.04 ? '#D97706' : '#DC2626';
					}),
					line: { color: '#0F172A', width: 0.7 }
				}
			});
		};

		const buildPermDepthErrorTraces = (xAxis: string, yAxis: string) => {
			const stemX: (number | null)[] = [];
			const stemY: (number | null)[] = [];
			for (const r of permRows) {
				const rd = toDispDepth(r.DEPTH);
				stemX.push(0, r.LOG10_ERR_PERM!, null);
				stemY.push(rd, rd, null);
			}
			if (stemX.length > 0) {
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'ΔlogK Stem',
					x: stemX,
					y: stemY,
					xaxis: xAxis,
					yaxis: yAxis,
					showlegend: false,
					hoverinfo: 'skip',
					line: { color: 'rgba(124, 58, 237, 0.45)', width: 1.4 }
				});
			}
			if (permRows.length > 0) {
				const minD = toDispDepth(Math.min(...permRows.map((r) => r.DEPTH)));
				const maxD = toDispDepth(Math.max(...permRows.map((r) => r.DEPTH)));
				traces.push({
					type: 'scatter',
					mode: 'lines',
					name: 'Zero Error',
					showlegend: false,
					x: [0, 0],
					y: [minD, maxD],
					xaxis: xAxis,
					yaxis: yAxis,
					hoverinfo: 'skip',
					line: { color: '#0F172A', width: 1.3 }
				});
				if (cc.perm.log10_rmse !== null) {
					const rm = cc.perm.log10_rmse;
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `±log10 RMSE (±${fmtNum(rm, 2)})`,
						x: [rm, rm, null, -rm, -rm],
						y: [minD, maxD, null, minD, maxD],
						xaxis: xAxis,
						yaxis: yAxis,
						hoverinfo: 'skip',
						line: { color: '#DC2626', width: 1.1, dash: 'dash' }
					});
				}
			}
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Δlog10(PERM/CPERM)',
				x: permRows.map((r) => r.LOG10_ERR_PERM!),
				y: permRows.map((r) => toDispDepth(r.DEPTH)),
				xaxis: xAxis,
				yaxis: yAxis,
				customdata: permRows.map((r) => r.logIndex),
				text: permRows.map(
					(r) =>
						`${r.SAMPLE} @ ${fmtNum(toDispDepth(r.DEPTH), 2)}${dUnit} (${r.ZONE})<br>` +
						`PERM: ${fmtNum(r.PERM, 2)} | CPERM: ${fmtNum(r.CPERM, 2)} mD<br>` +
						`Δlog10(K): ${r.LOG10_ERR_PERM! >= 0 ? '+' : ''}${fmtNum(r.LOG10_ERR_PERM, 3)} dec (${fmtNum(r.FACTOR_PERM, 2)}×)`
				),
				hovertemplate: '%{text}<extra></extra>',
				marker: {
					size: 6.5,
					symbol: 'diamond',
					color: permRows.map((r) => {
						const ae = r.ABS_LOG10_ERR_PERM ?? 0;
						return ae <= 0.5 ? '#16A34A' : ae <= 1.0 ? '#D97706' : '#DC2626';
					}),
					line: { color: '#0F172A', width: 0.7 }
				}
			});
		};

		if (subView === 'dual') {
			const [poroMin, poroMax] = buildPoroParityTraces('x', 'y');
			const [minExp, maxExp] = buildPermParityTraces('x2', 'y2');

			baseLayout.xaxis.domain = [0, 0.45];
			baseLayout.xaxis.title = { text: 'Core Porosity CPORE (v/v)' };
			baseLayout.xaxis.range = [poroMin, poroMax];
			baseLayout.yaxis.title = { text: `Estimated ${activePoro} (v/v)` };
			baseLayout.yaxis.range = [poroMin, poroMax];

			baseLayout.xaxis2 = {
				...baseLayout.xaxis,
				domain: [0.55, 1.0],
				anchor: 'y2',
				type: 'log',
				range: [minExp, maxExp],
				title: { text: 'Core Perm CPERM (mD)' }
			};
			baseLayout.yaxis2 = {
				...baseLayout.yaxis,
				anchor: 'x2',
				type: 'log',
				range: [minExp, maxExp],
				title: { text: 'Estimated PERM (mD)' }
			};
		} else if (subView === 'poro') {
			const [poroMin, poroMax] = buildPoroParityTraces('x', 'y');
			buildPoroDepthErrorTraces('x2', 'y2');

			baseLayout.dragmode = 'pan';
			baseLayout.xaxis.domain = [0, 0.48];
			baseLayout.xaxis.title = { text: 'Core Porosity CPORE (v/v)' };
			baseLayout.xaxis.range = [poroMin, poroMax];
			baseLayout.yaxis.title = { text: `Estimated ${activePoro} (v/v)` };
			baseLayout.yaxis.range = [poroMin, poroMax];

			baseLayout.xaxis2 = {
				...baseLayout.xaxis,
				domain: [0.58, 1.0],
				anchor: 'y2',
				fixedrange: true,
				zeroline: true,
				zerolinecolor: '#0F172A',
				title: { text: `Δ${activePoro} = ${activePoro} − CPORE (v/v)` }
			};
			baseLayout.yaxis2 = {
				...baseLayout.yaxis,
				anchor: 'x2',
				fixedrange: false,
				autorange: 'reversed',
				title: { text: `Depth (${dUnit})` }
			};
		} else if (subView === 'perm') {
			const [minExp, maxExp] = buildPermParityTraces('x', 'y');
			buildPermDepthErrorTraces('x2', 'y2');

			baseLayout.dragmode = 'pan';
			baseLayout.xaxis.domain = [0, 0.48];
			baseLayout.xaxis.type = 'log';
			baseLayout.xaxis.range = [minExp, maxExp];
			baseLayout.xaxis.title = { text: 'Core Perm CPERM (mD)' };
			baseLayout.yaxis.type = 'log';
			baseLayout.yaxis.range = [minExp, maxExp];
			baseLayout.yaxis.title = { text: 'Estimated PERM (mD)' };

			baseLayout.xaxis2 = {
				...baseLayout.xaxis,
				domain: [0.58, 1.0],
				anchor: 'y2',
				type: 'linear',
				range: undefined,
				fixedrange: true,
				zeroline: true,
				zerolinecolor: '#0F172A',
				title: { text: 'Δlog10(K) = log10(PERM/CPERM) (dec)' }
			};
			baseLayout.yaxis2 = {
				...baseLayout.yaxis,
				anchor: 'x2',
				type: 'linear',
				range: undefined,
				fixedrange: false,
				autorange: 'reversed',
				title: { text: `Depth (${dUnit})` }
			};
		} else {
			buildPoroDepthErrorTraces('x', 'y');
			buildPermDepthErrorTraces('x2', 'y2');

			baseLayout.dragmode = 'pan';
			baseLayout.xaxis.domain = [0, 0.45];
			baseLayout.xaxis.fixedrange = true;
			baseLayout.xaxis.zeroline = true;
			baseLayout.xaxis.zerolinecolor = '#0F172A';
			baseLayout.xaxis.title = { text: `Δ${activePoro} = ${activePoro} − CPORE (v/v)` };
			baseLayout.yaxis.fixedrange = false;
			baseLayout.yaxis.autorange = 'reversed';
			baseLayout.yaxis.title = { text: `Depth (${dUnit})` };

			baseLayout.xaxis2 = {
				...baseLayout.xaxis,
				domain: [0.55, 1.0],
				anchor: 'y2',
				fixedrange: true,
				zeroline: true,
				zerolinecolor: '#0F172A',
				title: { text: 'Δlog10(K) = log10(PERM/CPERM) (dec)' }
			};
			baseLayout.yaxis2 = {
				...baseLayout.yaxis,
				anchor: 'x2',
				matches: 'y',
				fixedrange: false,
				autorange: 'reversed',
				title: { text: `Depth (${dUnit})` }
			};
		}

		// Keep legend cleanly below subplots so it never overlaps Plotly's top-right modebar
		baseLayout.margin = { l: 54, r: 16, t: 24, b: 82 };
		baseLayout.legend = {
			orientation: 'h',
			x: 0,
			y: -0.2,
			xanchor: 'left',
			yanchor: 'top',
			font: { family: 'Inter', size: 10, color: '#334155' }
		};

		return { traces, layout: baseLayout };
	}

	return null;
}
