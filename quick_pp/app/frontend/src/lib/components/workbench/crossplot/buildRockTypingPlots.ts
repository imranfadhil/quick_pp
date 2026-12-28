import { wellData } from '$lib/state/wellData.svelte';
import { projectData } from '$lib/state/projectData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { getRockTypeColor } from '$lib/utils/petrophysicsColors';
import { fmtNum } from '$lib/utils/formatters';
import { nphiRhobAxisRanges } from '$lib/utils/crossplots';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export function buildRockTypingPlot(ctx: CrossplotBuildCtx): CrossplotBuildResult | null {
	const {
		effectiveMode,
		indices,
		deptAll,
		traces,
		shapes,
		baseLayout,
	} = ctx;

	if (effectiveMode === 'phi-k') {
			if (
				workbench.scope === 'multi-well' &&
				workbench.multiWellStep === 'perm-transform' &&
				projectData.permTransformPlotView === 'cloud-qc' &&
				projectData.permTransformResult?.cloud_diagnostics
			) {
				const cDiag = projectData.permTransformResult.cloud_diagnostics;
				const vDiag = cDiag.variogram;
				const qc = cDiag.qc;
				const hist = qc?.histogram;
				const qcTraces: any[] = [];
				const qcShapes: any[] = [];
				const qcAnnotations: any[] = [];

				const effRange = Number(vDiag?.active_range ?? cDiag.vertical_range);
				const effNugget = Number(vDiag?.active_nugget ?? cDiag.nugget);
				const rawModel = String(vDiag?.model ?? cDiag.variogram_model ?? 'exponential');
				const modelLabel = rawModel.charAt(0).toUpperCase() + rawModel.slice(1);

				const expLags = vDiag?.lags ?? [];
				const expGamma = vDiag?.semivariance ?? [];
				const modLags = vDiag?.model_lags ?? [];
				const modGamma = vDiag?.model_gamma ?? [];

				const maxLagPlot = Math.max(
					modLags.length ? Math.max(...modLags) : 0,
					expLags.length ? Math.max(...expLags) : 0,
					Number.isFinite(effRange) && effRange > 0 ? effRange * 2.5 : 10,
					1
				);
				const maxGammaObs = Math.max(
					1.0,
					expGamma.length ? Math.max(...expGamma) : 0,
					modGamma.length ? Math.max(...modGamma) : 0
				);
				const yMaxVar = Math.max(1.25, maxGammaObs * 1.15);

				// Left panel (x / y): 1D Vertical Experimental & Fitted Semivariogram
				if (expLags.length) {
					const counts = vDiag?.lag_counts ?? [];
					const maxCnt = counts.length ? Math.max(...counts, 1) : 1;
					const markerSizes = expLags.map((_, idx) => {
						const cnt = counts[idx];
						if (!Number.isFinite(cnt) || maxCnt <= 1) return 7.5;
						return 6.5 + 4.5 * Math.sqrt(Math.max(0, cnt) / maxCnt);
					});
					qcTraces.push({
						type: 'scatter',
						mode: 'markers',
						name: 'Experimental γ(h)',
						x: expLags,
						y: expGamma,
						xaxis: 'x',
						yaxis: 'y',
						text: expLags.map(
							(lag, idx) =>
								`<b>Experimental Lag</b><br>Lag h: ${fmtNum(lag, 2)}<br>Semivariance γ(h): ${fmtNum(expGamma[idx], 3)}<br>Pairs: ${counts[idx] != null ? counts[idx].toLocaleString() : '—'}`
						),
						hovertemplate: '%{text}<extra></extra>',
						marker: {
							size: markerSizes,
							color: '#7C3AED',
							opacity: 0.9,
							line: { color: '#FFFFFF', width: 1.2 }
						}
					});
				}
				if (modLags.length) {
					qcTraces.push({
						type: 'scatter',
						mode: 'lines',
						name: `${modelLabel} Fit`,
						x: modLags,
						y: modGamma,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#0F172A', width: 2.2 },
						hovertemplate: `<b>${modelLabel} Model</b><br>Lag h: %{x:.2f}<br>γ(h): %{y:.3f}<extra></extra>`
					});
				}

				// Unit Sill reference line (γ = 1.0) & Active Range indicator (h = a)
				qcShapes.push({
					type: 'line',
					xref: 'x',
					yref: 'y',
					x0: 0,
					x1: maxLagPlot,
					y0: 1.0,
					y1: 1.0,
					line: { color: '#94A3B8', width: 1.2, dash: 'dash' }
				});
				qcAnnotations.push({
					text: 'Sill = 1.0',
					x: maxLagPlot * 0.99,
					y: 1.0,
					xref: 'x',
					yref: 'y',
					xanchor: 'right',
					yanchor: 'bottom',
					yshift: 2,
					showarrow: false,
					font: { family: 'JetBrains Mono', size: 9, color: '#64748B' }
				});
				if (Number.isFinite(effRange) && effRange > 0 && effRange <= maxLagPlot * 0.98) {
					const placeLeft = effRange > maxLagPlot * 0.72;
					qcShapes.push({
						type: 'line',
						xref: 'x',
						yref: 'y',
						x0: effRange,
						x1: effRange,
						y0: 0,
						y1: 1.0,
						line: { color: '#0D9488', width: 1.2, dash: 'dot' }
					});
					qcAnnotations.push({
						text: `a=${fmtNum(effRange, 2)}`,
						x: effRange,
						y: 0.04,
						xref: 'x',
						yref: 'y',
						xanchor: placeLeft ? 'right' : 'left',
						xshift: placeLeft ? -4 : 4,
						yanchor: 'bottom',
						showarrow: false,
						bgcolor: 'rgba(255,255,255,0.85)',
						borderpad: 1,
						font: { family: 'JetBrains Mono', size: 9, color: '#0F766E' }
					});
				}
				if (vDiag?.warning) {
					qcAnnotations.push({
						text: `⚠ ${vDiag.warning.length > 52 ? vDiag.warning.slice(0, 50) + '…' : vDiag.warning}`,
						x: 0.215,
						y: 0.98,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'center',
						yanchor: 'top',
						showarrow: false,
						bgcolor: 'rgba(254, 243, 199, 0.92)',
						bordercolor: '#F59E0B',
						borderwidth: 0.8,
						borderpad: 3,
						font: { family: 'Inter', size: 9, color: '#92400E' }
					});
				}

				// Right panel (x2 / y2 + y3): Reference vs Simulated log10(K) PDF & Empirical CDF
				let maxDensity = 0.5;
				if (hist?.log_k_centers?.length) {
					const kMdLabels = hist.log_k_centers.map((lk) => {
						const kVal = Math.pow(10, lk);
						if (!Number.isFinite(kVal)) return '—';
						if (kVal < 0.01) return kVal.toExponential(1);
						if (kVal < 10) return fmtNum(kVal, 2);
						return fmtNum(kVal, 1);
					});
					maxDensity = Math.max(
						...(hist.core_density ?? [0]),
						...(hist.sim_density ?? [0]),
						0.1
					);
					qcTraces.push({
						type: 'bar',
						name: 'Ref PDF',
						x: hist.log_k_centers,
						y: hist.core_density,
						customdata: kMdLabels,
						xaxis: 'x2',
						yaxis: 'y2',
						marker: {
							color: 'rgba(13, 148, 136, 0.30)',
							line: { color: 'rgba(15, 118, 110, 0.78)', width: 0.9 }
						},
						hovertemplate:
							'log₁₀(K): %{x:.2f} (%{customdata} mD)<br>Ref PDF: %{y:.3f}<extra></extra>'
					});
					qcTraces.push({
						type: 'bar',
						name: 'Sim Cloud PDF',
						x: hist.log_k_centers,
						y: hist.sim_density,
						customdata: kMdLabels,
						xaxis: 'x2',
						yaxis: 'y2',
						marker: {
							color: 'rgba(124, 58, 237, 0.28)',
							line: { color: 'rgba(109, 40, 217, 0.78)', width: 0.9 }
						},
						hovertemplate:
							'log₁₀(K): %{x:.2f} (%{customdata} mD)<br>Sim Cloud PDF: %{y:.3f}<extra></extra>'
					});
					qcTraces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Ref CDF',
						x: hist.log_k_centers,
						y: hist.core_cdf,
						customdata: kMdLabels,
						xaxis: 'x2',
						yaxis: 'y3',
						line: { color: '#0F766E', width: 2.3 },
						hovertemplate:
							'log₁₀(K): %{x:.2f} (%{customdata} mD)<br>Ref CDF: %{y:.1%}<extra></extra>'
					});
					qcTraces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Sim Cloud CDF',
						x: hist.log_k_centers,
						y: hist.sim_cdf,
						customdata: kMdLabels,
						xaxis: 'x2',
						yaxis: 'y3',
						line: { color: '#7C3AED', width: 2.3, dash: 'dash' },
						hovertemplate:
							'log₁₀(K): %{x:.2f} (%{customdata} mD)<br>Sim Cloud CDF: %{y:.1%}<extra></extra>'
					});

					// P50 (CDF = 0.5) horizontal guide across Panel 2
					qcShapes.push({
						type: 'line',
						xref: 'paper',
						yref: 'y3',
						x0: 0.55,
						x1: 1.0,
						y0: 0.5,
						y1: 0.5,
						line: { color: '#CBD5E1', width: 1, dash: 'dot' }
					});
					qcAnnotations.push({
						text: 'P50',
						x: 0.555,
						y: 0.5,
						xref: 'paper',
						yref: 'y3',
						xanchor: 'left',
						yanchor: 'bottom',
						yshift: 1,
						showarrow: false,
						font: { family: 'JetBrains Mono', size: 8.5, color: '#94A3B8' }
					});
				} else {
					qcAnnotations.push({
						text: 'No distribution samples available',
						x: 0.775,
						y: 0.5,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'center',
						yanchor: 'middle',
						showarrow: false,
						font: { family: 'Inter', size: 11, color: '#94A3B8' }
					});
				}

				const varRatioStr =
					qc?.variance_ratio != null ? fmtNum(qc.variance_ratio, 2) : '—';
				const ksDisplay =
					qc?.ks_pvalue != null
						? qc.ks_pvalue < 0.001
							? '<0.001'
							: `=${fmtNum(qc.ks_pvalue, 3)}`
						: '=—';
				const lcStr =
					qc?.lorenz_core != null && qc?.lorenz_sim != null
						? `Lc ${fmtNum(qc.lorenz_core, 2)} vs ${fmtNum(qc.lorenz_sim, 2)}`
						: '';
				const pairsSuffix =
					vDiag?.pair_count != null && vDiag.pair_count > 0
						? ` · n=${vDiag.pair_count.toLocaleString()}`
						: '';

				qcAnnotations.push(
					{
						text: `<b>1D Vertical Variogram</b><br><span style="font-size:9.5px;color:#64748B">${modelLabel} · a=${fmtNum(effRange, 2)} · C₀=${fmtNum(effNugget, 2)}${pairsSuffix}</span>`,
						x: 0.215,
						y: 1.03,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'center',
						yanchor: 'bottom',
						align: 'center',
						showarrow: false,
						font: { family: 'Inter', size: 11, color: '#0F172A' }
					},
					{
						text: `<b>Distribution Parity</b><br><span style="font-size:9.5px;color:#64748B">σ² ratio=${varRatioStr} · KS p${ksDisplay}${lcStr ? ` · ${lcStr}` : ''}</span>`,
						x: 0.775,
						y: 1.03,
						xref: 'paper',
						yref: 'paper',
						xanchor: 'center',
						yanchor: 'bottom',
						align: 'center',
						showarrow: false,
						font: { family: 'Inter', size: 11, color: '#0F172A' }
					}
				);

				const cloudQcLayout: any = {
					...baseLayout,
					dragmode: 'zoom',
					barmode: 'overlay',
					bargap: 0.08,
					margin: { l: 54, r: 54, t: 56, b: 84 },
					legend: {
						orientation: 'h',
						x: 0.5,
						y: -0.22,
						xanchor: 'center',
						yanchor: 'top',
						bgcolor: 'rgba(255,255,255,0.9)',
						tracegroupgap: 10,
						font: { family: 'Inter', size: 10, color: '#334155' }
					},
					xaxis: {
						...baseLayout.xaxis,
						domain: [0, 0.43],
						range: [-maxLagPlot * 0.02, maxLagPlot * 1.04],
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'Vertical Lag h (depth units)',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 8
						}
					},
					yaxis: {
						...baseLayout.yaxis,
						domain: [0, 1],
						range: [-0.04, yMaxVar],
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'Semivariance γ(h)',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 6
						}
					},
					xaxis2: {
						...baseLayout.xaxis,
						domain: [0.55, 1.0],
						anchor: 'y2',
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'log₁₀(Permeability, mD)',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 8
						}
					},
					yaxis2: {
						...baseLayout.yaxis,
						domain: [0, 1],
						anchor: 'x2',
						range: [0, maxDensity * 1.15],
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'PDF Density',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 6
						}
					},
					yaxis3: {
						...baseLayout.yaxis,
						anchor: 'x2',
						overlaying: 'y2',
						side: 'right',
						range: [0, 1.05],
						tickvals: [0, 0.2, 0.4, 0.6, 0.8, 1.0],
						showgrid: false,
						showline: true,
						linecolor: '#CBD5E1',
						linewidth: 1,
						title: {
							text: 'CDF',
							font: { family: 'Inter', size: 10.5, color: '#0F172A' },
							standoff: 6
						}
					},
					shapes: qcShapes,
					annotations: qcAnnotations
				};
				return { traces: qcTraces, layout: cloudQcLayout };
			}

			// Check if multi-well rock typing specialized sub-views are active
			if (
				workbench.scope === 'multi-well' &&
				(workbench.multiWellStep === 'rock-typing' ||
					workbench.multiWellStep === 'rt-classifier') &&
				(projectData.rockTypingResult ||
					projectData.rockTypingPlotView === 'vsh-k' ||
					projectData.rockTypingPlotView === 'neuden-vsh' ||
					projectData.rockTypingPlotView === 'facies') &&
				(projectData.rockTypingPlotView !== 'phi-k' ||
					workbench.multiWellStep === 'rt-classifier')
			) {
				const rt = projectData.rockTypingResult;
				const diag = rt?.diagnostics ?? {};
				const methodLbl =
					projectData.drtMethod === 'winland'
						? 'R35'
						: projectData.drtMethod === 'lucia'
							? 'RFN'
							: projectData.drtMethod === 'vshale'
								? (rt?.vsh_label ?? 'Vshale')
								: 'FZI';

				if (projectData.rockTypingPlotView === 'vsh-k') {
					const allowedWellsVk =
						projectData.wells.length > 0 &&
						projectData.selectedWellNames.length < projectData.wells.length
							? new Set(projectData.selectedWellNames)
							: null;
					const allowedZonesVk =
						workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
					const minDVk = workbench.depthFilter?.min ?? -Infinity;
					const maxDVk = workbench.depthFilter?.max ?? Infinity;
					const vshLbl = rt?.vsh_label ?? 'VSHALE';
					const mwIsCoreVk = (rt?.data_source ?? projectData.drtDataSource) !== 'log';
					const poroLblVk =
						rt?.poro_label ?? (mwIsCoreVk ? 'CPORE' : projectData.drtLogPoroCurve);
					const permLblVk = rt?.perm_label ?? (mwIsCoreVk ? 'CPERM' : 'PERM');

					const groupedVk = new Map<
						number,
						{ vsh: number[]; perm: number[]; phit: number[]; wells: string[] }
					>();

					const activeWellVshByDepth = new Map<number, number>();
					const prefVshKey =
						projectData.drtVshCurve !== 'auto'
							? projectData.drtVshCurve
							: (rt?.vsh_label ?? 'VSHALE');
					const localVshCurve =
						wellData.curves[prefVshKey] ??
						wellData.curves['VSHALE'] ??
						wellData.curves['VCLAY'] ??
						wellData.curves['VSH_GR'] ??
						wellData.curves['VSH_DN'] ??
						wellData.curves['VSH'] ??
						[];
					for (let wi = 0; wi < deptAll.length; wi++) {
						const wd = deptAll[wi];
						const wv = localVshCurve[wi];
						if (Number.isFinite(wd) && Number.isFinite(wv)) {
							activeWellVshByDepth.set(Math.round(wd * 100), wv);
						}
					}

					const hasRtVsh = Boolean(
						rt &&
						Array.isArray(rt.vsh) &&
						rt.vsh.some((v) => v !== null && v !== undefined && Number.isFinite(v))
					);

					if (rt && Array.isArray(rt.phit) && rt.phit.length > 0 && hasRtVsh) {
						const rtZonesVk = (rt as any).zones as (string | null)[] | undefined;
						for (let i = 0; i < rt.phit.length; i++) {
							const wn = rt.well_names?.[i] ?? '';
							if (allowedWellsVk && !allowedWellsVk.has(wn)) continue;
							const d = rt.depths?.[i];
							if (typeof d === 'number' && (d < minDVk || d > maxDVk)) continue;
							if (
								allowedZonesVk &&
								rtZonesVk &&
								(!rtZonesVk[i] || !allowedZonesVk.has(String(rtZonesVk[i])))
							)
								continue;
							let vshV = rt.vsh?.[i];
							if (
								(vshV === null || vshV === undefined || !Number.isFinite(vshV)) &&
								wn === workbench.wellId &&
								typeof d === 'number'
							) {
								vshV = activeWellVshByDepth.get(Math.round(d * 100)) ?? null;
							}
							const pV = rt.phit?.[i];
							const kV = rt.perm?.[i];
							if (
								vshV === null ||
								vshV === undefined ||
								!Number.isFinite(vshV) ||
								!Number.isFinite(pV)
							)
								continue;
							const rf =
								rt.method === projectData.drtMethod &&
								rt.rock_flags?.[i] !== null &&
								rt.rock_flags?.[i] !== undefined &&
								Number.isFinite(Number(rt.rock_flags[i]))
									? Number(rt.rock_flags[i])
									: (projectData.classifyRockType(pV, kV, vshV) ?? 1);
							if (!groupedVk.has(rf))
								groupedVk.set(rf, { vsh: [], perm: [], phit: [], wells: [] });
							const g = groupedVk.get(rf)!;
							g.vsh.push(Number(vshV));
							g.perm.push(Number.isFinite(kV) && (kV as number) > 0 ? Number(kV) : NaN);
							g.phit.push(Number(pV));
							g.wells.push(wn);
						}
					}

					if (groupedVk.size === 0) {
						const pArr =
							(mwIsCoreVk ? wellData.curves['CPORE'] : wellData.curves['PHIT']) ??
							wellData.curves['PHIT'] ??
							wellData.curves['CPORE'] ??
							[];
						const kArr =
							(mwIsCoreVk ? wellData.curves['CPERM'] : wellData.curves['PERM']) ??
							wellData.curves['PERM'] ??
							wellData.curves['CPERM'] ??
							[];
						for (const idx of indices) {
							const vv = localVshCurve[idx];
							const pv = pArr[idx];
							const kv = kArr[idx];
							if (!Number.isFinite(vv) || !Number.isFinite(pv)) continue;
							const rf = projectData.classifyRockType(pv, kv, vv) ?? 1;
							if (!groupedVk.has(rf))
								groupedVk.set(rf, { vsh: [], perm: [], phit: [], wells: [] });
							const g = groupedVk.get(rf)!;
							g.vsh.push(vv);
							g.perm.push(Number.isFinite(kv) && kv > 0 ? kv : NaN);
							g.phit.push(pv);
							g.wells.push(workbench.wellId ?? '');
						}
					}

					const sortedVk = [...groupedVk.entries()].sort(([a], [b]) => {
						if (a === 0 && b !== 0) return 1;
						if (b === 0 && a !== 0) return -1;
						return a - b;
					});

					let minKSeen = 1e-2;
					let maxKSeen = 1e4;
					let maxPhiSeen = 0.38;
					for (const [rf, g] of sortedVk) {
						const kValidIdx: number[] = [];
						for (let j = 0; j < g.vsh.length; j++) {
							if (Number.isFinite(g.perm[j]) && g.perm[j] > 0) {
								kValidIdx.push(j);
								minKSeen = Math.min(minKSeen, g.perm[j]);
								maxKSeen = Math.max(maxKSeen, g.perm[j]);
							}
							if (Number.isFinite(g.phit[j])) {
								maxPhiSeen = Math.max(maxPhiSeen, g.phit[j]);
							}
						}
						const nameLbl = Number(rf) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${rf}`;
						if (kValidIdx.length > 0) {
							traces.push({
								type: 'scatter',
								mode: 'markers',
								name: nameLbl,
								legendgroup: `drt_${rf}`,
								x: kValidIdx.map((j) => g.vsh[j]),
								y: kValidIdx.map((j) => g.perm[j]),
								text: kValidIdx.map((j) => g.wells[j]),
								xaxis: 'x',
								yaxis: 'y',
								marker: { size: 6, color: getRockTypeColor(rf), opacity: 0.82 },
								hovertemplate: `Well: %{text}<br>${vshLbl}: %{x:.3f}<br>${permLblVk}: %{y:.2f} mD<extra>${nameLbl}</extra>`
							});
						}
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `${nameLbl} (${poroLblVk})`,
							legendgroup: `drt_${rf}`,
							showlegend: kValidIdx.length === 0,
							x: g.vsh,
							y: g.phit,
							text: g.wells,
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { size: 5.5, color: getRockTypeColor(rf), opacity: 0.78 },
							hovertemplate: `Well: %{text}<br>${vshLbl}: %{x:.3f}<br>${poroLblVk}: %{y:.3f}<extra>${nameLbl}</extra>`
						});
					}

					const vshCutoffsToDraw =
						projectData.drtMethod === 'vshale'
							? [...projectData.vshaleCutoffs]
									.filter((c) => Number.isFinite(c) && c > 0 && c < 1)
									.sort((a, b) => a - b)
							: [];
					const yLogLow = Math.pow(10, Math.floor(Math.log10(Math.max(1e-3, minKSeen))));
					const yLogHigh = Math.pow(10, Math.ceil(Math.log10(Math.max(10, maxKSeen))));
					for (let ci = 0; ci < vshCutoffsToDraw.length; ci++) {
						const cVal = vshCutoffsToDraw[ci];
						if (!Number.isFinite(cVal)) continue;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Vsh Cutoff ${ci + 1} (${cVal})`,
							x: [cVal, cVal],
							y: [yLogLow, yLogHigh],
							xaxis: 'x',
							yaxis: 'y',
							line: { color: '#DC2626', width: 1.5, dash: 'dash' }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Vsh Cutoff ${ci + 1}`,
							showlegend: false,
							x: [cVal, cVal],
							y: [0, Math.min(0.5, maxPhiSeen * 1.1)],
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#DC2626', width: 1.5, dash: 'dash' }
						});
					}

					if (projectData.drtIncludeNonReservoir) {
						const nrVsh = projectData.drtNonResVshCutoff;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Non-Res Vsh (${nrVsh})`,
							x: [nrVsh, nrVsh],
							y: [yLogLow, yLogHigh],
							xaxis: 'x',
							yaxis: 'y',
							line: { color: '#475569', width: 1.4, dash: 'dot' }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'Non-Res Vsh',
							showlegend: false,
							x: [nrVsh, nrVsh],
							y: [0, Math.min(0.5, maxPhiSeen * 1.1)],
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#475569', width: 1.4, dash: 'dot' }
						});
					}

					const vshKLayout: Record<string, any> = {
						...baseLayout,
						xaxis: {
							...baseLayout.xaxis,
							domain: [0, 0.46],
							title: { text: `${vshLbl} (v/v)` },
							range: [-0.02, 1.02]
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: `${permLblVk} (mD)` },
							type: 'log'
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.56, 1.0],
							anchor: 'y2',
							title: { text: `${vshLbl} (v/v)` },
							range: [-0.02, 1.02]
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							title: { text: `${poroLblVk} (v/v)` },
							range: [0, Math.min(0.5, Math.max(0.35, maxPhiSeen * 1.1))]
						}
					};
					return { traces, layout: vshKLayout };
				}

				if (projectData.rockTypingPlotView === 'neuden-vsh') {
					const allowedWellsNd =
						projectData.wells.length > 0 &&
						projectData.selectedWellNames.length < projectData.wells.length
							? new Set(projectData.selectedWellNames)
							: null;
					const allowedZonesNd =
						workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
					const minDNd = workbench.depthFilter?.min ?? -Infinity;
					const maxDNd = workbench.depthFilter?.max ?? Infinity;
					const vshLblNd = rt?.vsh_label ?? 'VSHALE';
					const colorByVshNd = projectData.rockTypingColorBy === 'vshale';
					const colorByFaciesNd = projectData.rockTypingColorBy === 'facies';

					const ptsNphi: number[] = [];
					const ptsRhob: number[] = [];
					const ptsVsh: number[] = [];
					const ptsRf: number[] = [];
					const ptsWell: string[] = [];
					const ptsFacies: (string | null)[] = [];
					const ptsFaciesCode: (number | null)[] = [];

					if (rt && Array.isArray(rt.nphi) && Array.isArray(rt.rhob) && rt.nphi.length > 0) {
						const rtZonesNd = (rt as any).zones as (string | null)[] | undefined;
						const rtFaciesNd = (rt as any).facies as (string | null)[] | undefined;
						const rtFaciesCodeNd = (rt as any).facies_codes as (number | null)[] | undefined;
						for (let i = 0; i < rt.nphi.length; i++) {
							const wn = rt.well_names?.[i] ?? '';
							if (allowedWellsNd && !allowedWellsNd.has(wn)) continue;
							const d = rt.depths?.[i];
							if (typeof d === 'number' && (d < minDNd || d > maxDNd)) continue;
							if (
								allowedZonesNd &&
								rtZonesNd &&
								(!rtZonesNd[i] || !allowedZonesNd.has(String(rtZonesNd[i])))
							)
								continue;
							const nv = rt.nphi[i];
							const rv = rt.rhob[i];
							if (
								nv === null ||
								nv === undefined ||
								rv === null ||
								rv === undefined ||
								!Number.isFinite(nv) ||
								!Number.isFinite(rv)
							)
								continue;
							const vv = rt.vsh?.[i];
							const rfVal =
								rt.method === projectData.drtMethod &&
								rt.rock_flags?.[i] !== null &&
								rt.rock_flags?.[i] !== undefined &&
								Number.isFinite(Number(rt.rock_flags[i]))
									? Number(rt.rock_flags[i])
									: (projectData.classifyRockType(rt.phit?.[i], rt.perm?.[i], vv) ??
										1);
							ptsNphi.push(Number(nv));
							ptsRhob.push(Number(rv));
							ptsVsh.push(
								vv !== null && vv !== undefined && Number.isFinite(vv) ? Number(vv) : NaN
							);
							ptsRf.push(rfVal);
							ptsWell.push(wn);
							ptsFacies.push(rtFaciesNd?.[i] ?? null);
							ptsFaciesCode.push(rtFaciesCodeNd?.[i] ?? null);
						}
					} else {
						const baseNArr =
							wellData.curves['NPHI_HC'] ??
							wellData.curves['NPHI'] ??
							wellData.curves['TNPH'] ??
							[];
						const baseRArr =
							wellData.curves['RHOB_HC'] ??
							wellData.curves['RHOB'] ??
							wellData.curves['RHOZ'] ??
							[];
						const nNeuCorrRt = wellData.curves['NPHI_NEU_CORR'];
						const nNeuFlagRt = wellData.curves['NEU_CORR_FLAG'];
						const rDenCorrRt = wellData.curves['RHOB_DEN_CORR'];
						const rDenFlagRt = wellData.curves['DEN_CORR_FLAG'];
						const nArr =
							nNeuCorrRt && nNeuFlagRt
								? baseNArr.map((v, i) =>
										Number.isFinite(nNeuFlagRt[i]) &&
										nNeuFlagRt[i] >= 0.5 &&
										Number.isFinite(nNeuCorrRt[i])
											? nNeuCorrRt[i]
											: v
									)
								: baseNArr;
						const rArr =
							rDenCorrRt && rDenFlagRt
								? baseRArr.map((v, i) =>
										Number.isFinite(rDenFlagRt[i]) &&
										rDenFlagRt[i] >= 0.5 &&
										Number.isFinite(rDenCorrRt[i])
											? rDenCorrRt[i]
											: v
									)
								: baseRArr;
						const prefNdVsh =
							projectData.drtVshCurve !== 'auto' ? projectData.drtVshCurve : 'VSHALE';
						const vArr =
							wellData.curves[prefNdVsh] ??
							wellData.curves['VSHALE'] ??
							wellData.curves['VCLAY'] ??
							wellData.curves['VSH_GR'] ??
							[];
						const rfArr = wellData.curves['ROCK_FLAG'] ?? [];
						const pArrNd = wellData.curves['PHIT'] ?? wellData.curves['CPORE'] ?? [];
						const kArrNd = wellData.curves['PERM'] ?? wellData.curves['CPERM'] ?? [];
						for (const idx of indices) {
							const nv = nArr[idx];
							const rv = rArr[idx];
							if (!Number.isFinite(nv) || !Number.isFinite(rv)) continue;
							const vv = Number.isFinite(vArr[idx]) ? vArr[idx] : NaN;
							ptsNphi.push(nv);
							ptsRhob.push(rv);
							ptsVsh.push(vv);
							const fallbackRf =
								projectData.drtMethod === 'vshale'
									? (projectData.classifyRockType(pArrNd[idx], kArrNd[idx], vv) ?? 1)
									: Number.isFinite(rfArr[idx])
										? Math.round(rfArr[idx])
										: 1;
							ptsRf.push(fallbackRf);
							ptsWell.push(workbench.wellId ?? '');
						}
					}

					const hasNdVsh = ptsVsh.some((v) => Number.isFinite(v));
					const hasNdFacies = ptsFacies.some((v) => Boolean(v));
					if (colorByFaciesNd && hasNdFacies) {
						const byFacNd = new Map<
							string,
							{ rank: number; label: string; x: number[]; y: number[]; txt: string[] }
						>();
						for (let i = 0; i < ptsNphi.length; i++) {
							const fName = ptsFacies[i];
							const fRank = ptsFaciesCode[i] ?? 9999;
							const key = fName ? `${fRank}__${fName}` : '__unlabelled';
							const label = fName ? `${fRank}: ${fName}` : 'Unlabelled';
							if (!byFacNd.has(key)) {
								byFacNd.set(key, { rank: fRank, label, x: [], y: [], txt: [] });
							}
							const b = byFacNd.get(key)!;
							b.x.push(ptsNphi[i]);
							b.y.push(ptsRhob[i]);
							b.txt.push(
								`${ptsWell[i]} · Facies: ${label} · DRT ${ptsRf[i]}${Number.isFinite(ptsVsh[i]) ? ` · ${vshLblNd}=${ptsVsh[i].toFixed(3)}` : ''}`
							);
						}
						const sortedFacNd = [...byFacNd.entries()].sort(([, a], [, b]) => {
							if (a.rank !== b.rank) return a.rank - b.rank;
							return a.label.localeCompare(b.label);
						});
						for (const [k, b] of sortedFacNd) {
							traces.push({
								type: 'scatter',
								mode: 'markers',
								name: b.label,
								x: b.x,
								y: b.y,
								text: b.txt,
								marker: {
									size: 5.5,
									color: k === '__unlabelled' ? '#CBD5E1' : getRockTypeColor(b.rank),
									opacity: k === '__unlabelled' ? 0.45 : 0.86
								},
								hovertemplate:
									'%{text}<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f} g/cc<extra></extra>'
							});
						}
					} else if (colorByVshNd && hasNdVsh) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `${vshLblNd} Shading`,
							showlegend: false,
							x: ptsNphi,
							y: ptsRhob,
							text: ptsWell.map(
								(w, idx) =>
									`${w} · DRT ${ptsRf[idx]} · ${vshLblNd}=${Number.isFinite(ptsVsh[idx]) ? ptsVsh[idx].toFixed(3) : '—'}`
							),
							marker: {
								size: 5.5,
								color: ptsVsh.map((v) => (Number.isFinite(v) ? v : 0.5)),
								cmin: 0,
								cmax: 1,
								colorscale: [
									[0.0, '#F59E0B'],
									[0.25, '#10B981'],
									[0.5, '#0EA5E9'],
									[0.75, '#6366F1'],
									[1.0, '#334155']
								],
								showscale: true,
								colorbar: {
									title: {
										text: 'Vsh',
										side: 'top',
										font: { family: 'Inter', size: 9.5, color: '#475569' }
									},
									thickness: 8,
									len: 0.52,
									x: 1.015,
									xanchor: 'left',
									y: 0.38,
									yanchor: 'middle',
									nticks: 5,
									outlinewidth: 0,
									tickfont: { family: 'JetBrains Mono', size: 8.5, color: '#64748B' }
								},
								opacity: 0.85
							},
							hovertemplate:
								'%{text}<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f} g/cc<extra></extra>'
						});
					} else {
						const byRfNd = new Map<
							number,
							{ x: number[]; y: number[]; txt: string[] }
						>();
						for (let i = 0; i < ptsNphi.length; i++) {
							const rf = ptsRf[i];
							if (!byRfNd.has(rf)) byRfNd.set(rf, { x: [], y: [], txt: [] });
							const b = byRfNd.get(rf)!;
							b.x.push(ptsNphi[i]);
							b.y.push(ptsRhob[i]);
							b.txt.push(
								`${ptsWell[i]}${Number.isFinite(ptsVsh[i]) ? ` · ${vshLblNd}=${ptsVsh[i].toFixed(3)}` : ''}`
							);
						}
						const sortedNd = [...byRfNd.entries()].sort(([a], [b]) => {
							if (a === 0 && b !== 0) return 1;
							if (b === 0 && a !== 0) return -1;
							return a - b;
						});
						for (const [rf, b] of sortedNd) {
							traces.push({
								type: 'scatter',
								mode: 'markers',
								name: Number(rf) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${rf}`,
								x: b.x,
								y: b.y,
								text: b.txt,
								marker: { size: 6, color: getRockTypeColor(rf), opacity: 0.82 },
								hovertemplate:
									'Well: %{text}<br>NPHI: %{x:.3f}<br>RHOB: %{y:.3f} g/cc<extra></extra>'
							});
						}
					}

					// Sand–Shale visual reference triangle (Dry Sand, Dry Shale/Clay, Fluid) — purely visual; DRT k & cutoffs come from the 1D Vshale curve
					const lp = workbench.lithoParams;
					const savedEp = rt?.litho_endpoints ?? null;
					const sandPt: [number, number] = [
						Number.isFinite(Number(savedEp?.dry_sand_point?.[0]))
							? Number(savedEp!.dry_sand_point[0])
							: lp.drySandNphi,
						Number.isFinite(Number(savedEp?.dry_sand_point?.[1]))
							? Number(savedEp!.dry_sand_point[1])
							: lp.drySandRhob
					];
					const clayPt: [number, number] = [
						Number.isFinite(Number(savedEp?.dry_clay_point?.[0]))
							? Number(savedEp!.dry_clay_point[0])
							: lp.dryClayNphi,
						Number.isFinite(Number(savedEp?.dry_clay_point?.[1]))
							? Number(savedEp!.dry_clay_point[1])
							: lp.dryClayRhob
					];
					const fluidPt: [number, number] = [
						Number.isFinite(Number(savedEp?.fluid_point?.[0]))
							? Number(savedEp!.fluid_point[0])
							: lp.fluidNphi,
						Number.isFinite(Number(savedEp?.fluid_point?.[1]))
							? Number(savedEp!.fluid_point[1])
							: lp.fluidRhob
					];

					traces.push({
						type: 'scatter',
						mode: 'lines+markers+text',
						name: 'Sand–Shale Line',
						x: [sandPt[0], clayPt[0], fluidPt[0], sandPt[0]],
						y: [sandPt[1], clayPt[1], fluidPt[1], sandPt[1]],
						text: ['Sand', 'Shale', 'Fluid', ''],
						textposition: 'top center',
						textfont: { family: 'Inter', size: 10, color: '#0F172A' },
						line: { color: '#2563EB', width: 1.5, dash: 'dot' },
						marker: {
							size: 9,
							color: ['#CA8A04', '#475569', '#2563EB', '#CA8A04'],
							symbol: 'diamond',
							line: { color: '#FFFFFF', width: 1.5 }
						},
						hovertemplate:
							'<b>%{text}</b><br>NPHI: %{x:.3f} · RHOB: %{y:.3f} g/cc<extra>Visual Reference</extra>'
					});

					const activeVshCutoffsNd =
						projectData.drtMethod === 'vshale'
							? [...projectData.vshaleCutoffs]
									.filter((c) => Number.isFinite(c) && c > 0 && c < 1)
									.sort((a, b) => a - b)
							: [0.25, 0.5, 0.75];

					// Data-calibrated cutoff rays: each point is projected from Fluid onto the Sand–Shale
					// baseline (apparent fraction fSS). For every optimal Vsh cutoff c, the ray position is the
					// fSS split that best separates samples with Vsh ≤ c from Vsh > c, so the rays line up with
					// the actual DRT clusters regardless of the Vshale model (SSC, GR, HC-corrected logs, ...).
					const ssDx = clayPt[0] - sandPt[0];
					const ssDy = clayPt[1] - sandPt[1];
					const fssVals: number[] = [];
					const fssVsh: number[] = [];
					for (let i = 0; i < ptsNphi.length; i++) {
						const vv = ptsVsh[i];
						if (!Number.isFinite(vv)) continue;
						const dX = ptsNphi[i] - fluidPt[0];
						const dY = ptsRhob[i] - fluidPt[1];
						const den = dX * ssDy - dY * ssDx;
						if (Math.abs(den) < 1e-9) continue;
						const tSS = (dX * (fluidPt[1] - sandPt[1]) - dY * (fluidPt[0] - sandPt[0])) / den;
						if (!Number.isFinite(tSS) || tSS < -0.5 || tSS > 1.5) continue;
						fssVals.push(tSS);
						fssVsh.push(vv);
					}
					const orderFss = fssVals.map((_, i) => i).sort((a, b) => fssVals[a] - fssVals[b]);
					const calibrateFss = (cut: number): number | null => {
						const n = orderFss.length;
						if (n < 10) return null;
						const totalAbove = orderFss.reduce((acc, i) => acc + (fssVsh[i] > cut ? 1 : 0), 0);
						if (totalAbove === 0 || totalAbove === n) return null;
						// errors(split k) = (#above among first k) + (#below among remaining)
						let aboveLeft = 0;
						let bestErr = n - totalAbove; // k = 0: all predicted "above"
						let bestK = 0;
						for (let k = 1; k <= n; k++) {
							if (fssVsh[orderFss[k - 1]] > cut) aboveLeft++;
							const belowRight = n - k - (totalAbove - aboveLeft);
							const err = aboveLeft + belowRight;
							if (err < bestErr) {
								bestErr = err;
								bestK = k;
							}
						}
						if (bestK <= 0 || bestK >= n) return null;
						return 0.5 * (fssVals[orderFss[bestK - 1]] + fssVals[orderFss[bestK]]);
					};

					let prevFss = -Infinity;
					for (const vFrac of activeVshCutoffsNd) {
						const isCutoffLine = projectData.drtMethod === 'vshale';
						const calFss = isCutoffLine ? calibrateFss(vFrac) : null;
						let fPos = calFss ?? vFrac;
						if (fPos <= prevFss) fPos = prevFss + 0.01;
						prevFss = fPos;
						const nx0 = sandPt[0] + ssDx * fPos;
						const ry0 = sandPt[1] + ssDy * fPos;
						const lineName = isCutoffLine
							? `Vsh Cutoff ${vFrac.toFixed(3)}`
							: `Vsh ${(vFrac * 100).toFixed(0)}%`;
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: lineName,
							x: [nx0, fluidPt[0]],
							y: [ry0, fluidPt[1]],
							line: {
								color: isCutoffLine ? '#DC2626' : '#64748B',
								width: isCutoffLine ? 1.5 : 1.1,
								dash: 'dash'
							},
							hovertemplate: `${lineName}<extra>Visual Sand–Shale Reference</extra>`
						});
					}

					let minRhobNd = 1.85;
					for (const rv of ptsRhob) {
						if (rv < minRhobNd && rv > 0.8) minRhobNd = rv;
					}
					const yMaxNd = Math.max(2.95, sandPt[1] + 0.2, clayPt[1] + 0.2);
					const { xRange: xRangeNd, yRange: yRangeNd } = nphiRhobAxisRanges({
						fluidNphi: fluidPt[0],
						fluidRhob: fluidPt[1],
						minRhob: minRhobNd,
						maxRhob: yMaxNd,
						extraMaxNphi: clayPt[0] + 0.14
					});

					const ndLayout: Record<string, any> = {
						...baseLayout,
						margin: {
							...baseLayout.margin,
							t: 44,
							r: colorByVshNd && hasNdVsh ? 52 : baseLayout.margin.r
						},
						xaxis: {
							...baseLayout.xaxis,
							title: { text: 'Neutron Porosity NPHI (v/v)' },
							range: xRangeNd
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: 'Bulk Density RHOB (g/cc)' },
							range: yRangeNd
						}
					};
					return { traces, layout: ndLayout };
				}

				if (
					projectData.rockTypingPlotView === 'lorenz' &&
					diag.lorenz?.lorenz_curve?.storage_cdf
				) {
					const lc = diag.lorenz.lorenz_curve;
					const infPts = (diag.lorenz.inflection_points ?? []) as Array<
						Record<string, any>
					>;
					const lorenzCoeff = diag.lorenz.lorenz_coeff ?? 0;

					// 1:1 Homogeneous line
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Homogeneous (Lc=0)',
						x: [0, 1],
						y: [0, 1],
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#94A3B8', width: 1.2, dash: 'dash' }
					});

					// Modified Lorenz curve
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Lorenz Curve (Lc=${fmtNum(lorenzCoeff, 2)})`,
						x: lc.storage_cdf,
						y: lc.flow_cdf,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#2563EB', width: 2.5 }
					});

					// Piecewise linear flow unit segments
					const segX = [0, ...infPts.map((p) => Number(p.storage_cdf)), 1];
					const segY = [0, ...infPts.map((p) => Number(p.flow_cdf)), 1];
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Flow Unit Segments',
						x: segX,
						y: segY,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#F59E0B', width: 1.6, dash: 'dot' }
					});

					if (infPts.length > 0) {
						const fmtCut = (v: unknown) => {
							const n = Number(v);
							return Number.isFinite(n) ? (Math.abs(n) >= 10 ? n.toFixed(1) : n.toFixed(3)) : String(v);
						};
						traces.push({
							type: 'scatter',
							mode: 'markers+text',
							name: 'Inflection Cutoffs',
							x: infPts.map((p) => Number(p.storage_cdf)),
							y: infPts.map((p) => Number(p.flow_cdf)),
							text: infPts.map((p) => `${methodLbl}=${fmtCut(p.cutoff)}`),
							// Points close to the top/right edge get their label placed inside the plot area
							textposition: infPts.map((p) =>
								Number(p.flow_cdf) > 0.82
									? Number(p.storage_cdf) > 0.55
										? 'bottom left'
										: 'bottom right'
									: 'middle right'
							),
							textfont: { family: 'Inter', size: 10, color: '#0F172A' },
							cliponaxis: false,
							xaxis: 'x',
							yaxis: 'y',
							marker: {
								size: 9,
								color: '#DC2626',
								symbol: 'diamond',
								line: { color: '#FFFFFF', width: 1.5 }
							}
						});
					}

					// Right subplot: Cumulative Probability vs log10(Indicator) (or linear Indicator for Vshale)
					const isLogIndLorenz = lc.indicator_is_log !== false;
					const indAxisTitle = isLogIndLorenz ? `log₁₀(${methodLbl})` : `${methodLbl} (v/v)`;
					if (Array.isArray(lc.log_indicator) && Array.isArray(lc.cum_prob)) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `Cum. Prob ${indAxisTitle}`,
							x: lc.log_indicator,
							y: lc.cum_prob,
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { size: 5, color: '#0F172A', opacity: 0.75 }
						});
						for (const p of infPts) {
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `Cutoff ${p.cutoff}`,
								x: [Number(p.log_indicator), Number(p.log_indicator)],
								y: [0, 1],
								xaxis: 'x2',
								yaxis: 'y2',
								showlegend: false,
								line: { color: '#DC2626', width: 1.3, dash: 'dash' }
							});
						}
					}

					const dualLayout: Record<string, any> = {
						...baseLayout,
						margin: { ...baseLayout.margin, t: Math.max(64, Number(baseLayout.margin?.t ?? 0)) },
						xaxis: {
							...baseLayout.xaxis,
							domain: [0, 0.45],
							title: { text: 'Cum. Storage Capacity (ΣΦh)' },
							range: [-0.02, 1.04]
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: 'Cum. Flow Capacity (ΣKh)' },
							range: [-0.02, 1.06]
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.55, 1.0],
							anchor: 'y2',
							title: { text: indAxisTitle }
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							title: { text: 'Cumulative Probability' },
							range: [-0.02, 1.06]
						}
					};
					return { traces, layout: dualLayout };
				}

				if (projectData.rockTypingPlotView === 'gmm' && diag.gmm?.distribution?.x_grid) {
					const dist = diag.gmm.distribution;
					const kScores = (diag.gmm.k_scores ?? []) as Array<Record<string, any>>;
					const cutLogs = (diag.gmm.cutoffs_log ?? []) as number[];
					const isLog = diag.gmm.log_scale !== false;

					traces.push({
						type: 'bar',
						name: `${isLog ? `log₁₀(${methodLbl})` : methodLbl} Hist`,
						x: dist.bin_centers,
						y: dist.hist_density,
						xaxis: 'x',
						yaxis: 'y',
						marker: { color: '#CBD5E1', opacity: 0.65 }
					});

					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'GMM Total PDF',
						x: dist.x_grid,
						y: dist.total_pdf,
						xaxis: 'x',
						yaxis: 'y',
						line: { color: '#0F172A', width: 2.2 }
					});

					if (Array.isArray(dist.component_pdfs)) {
						dist.component_pdfs.forEach((pdfArr: number[], idx: number) => {
							const compNum = idx + 1;
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `Gaussian ${compNum}`,
								x: dist.x_grid,
								y: pdfArr,
								xaxis: 'x',
								yaxis: 'y',
								line: { color: getRockTypeColor(compNum), width: 1.8, dash: 'dot' }
							});
						});
					}

					const maxPdf = Math.max(...(dist.total_pdf ?? [1]), 1);
					for (const cVal of cutLogs) {
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'GMM Cutoff',
							x: [cVal, cVal],
							y: [0, maxPdf * 1.05],
							xaxis: 'x',
							yaxis: 'y',
							showlegend: false,
							line: { color: '#DC2626', width: 1.5, dash: 'dash' }
						});
					}

					if (kScores.length > 0) {
						const ks = kScores.map((s) => Number(s.k));
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: 'Silhouette Score',
							x: ks,
							y: kScores.map((s) => Number(s.silhouette)),
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#2563EB', width: 2 },
							marker: { size: 6 }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: 'Norm. BIC Score',
							x: ks,
							y: kScores.map((s) => Number(s.bic_norm ?? 0)),
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#10B981', width: 2, dash: 'dot' },
							marker: { size: 6 }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: 'Combined Score',
							x: ks,
							y: kScores.map((s) => Number(s.combined_score)),
							xaxis: 'x2',
							yaxis: 'y2',
							line: { color: '#D97706', width: 2.4 },
							marker: { size: 7, symbol: 'diamond' }
						});
					}

					const gmmLayout: Record<string, any> = {
						...baseLayout,
						barmode: 'overlay',
						xaxis: {
							...baseLayout.xaxis,
							domain: [0, 0.46],
							title: { text: isLog ? `log₁₀(${methodLbl})` : methodLbl }
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: 'Probability Density' }
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.56, 1.0],
							anchor: 'y2',
							dtick: 1,
							title: { text: 'Number of Rock Types (k)' }
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							title: { text: 'Silhouette / Normalized BIC Score' }
						}
					};
					return { traces, layout: gmmLayout };
				}

				if (projectData.rockTypingPlotView === 'carbonate' && rt) {
					const phitArr = rt.phit ?? [];
					const permArr = rt.perm ?? [];
					const phiIpArr = rt.phi_ip ?? rt.phit ?? [];
					const phisArr = rt.phis ?? [];
					const vugFlags = rt.vuggy_flags ?? [];
					const rfs = rt.rock_flags ?? [];
					const carbZones = (rt as any).zones as (string | null)[] | undefined;
					const carbWells =
						projectData.wells.length > 0 &&
						projectData.selectedWellNames.length < projectData.wells.length
							? new Set(projectData.selectedWellNames)
							: null;
					const carbAllowedZones =
						workbench.selectedZones.length > 0
							? new Set(workbench.selectedZones)
							: null;
					const carbMinD = workbench.depthFilter?.min ?? -Infinity;
					const carbMaxD = workbench.depthFilter?.max ?? Infinity;

					const vugX: number[] = [];
					const vugY: number[] = [];
					const matX: number[] = [];
					const matY: number[] = [];
					const phitVsPhisX: number[] = [];
					const phitVsPhisY: number[] = [];
					const phitVsPhisColor: string[] = [];

					for (let i = 0; i < phitArr.length; i++) {
						const wn = rt.well_names?.[i] ?? '';
						if (carbWells && !carbWells.has(wn)) continue;
						const d = rt.depths?.[i];
						if (d != null && (d < carbMinD || d > carbMaxD)) continue;
						if (carbAllowedZones && carbZones && carbZones.length > i) {
							const z = carbZones[i] || 'Unknown';
							if (!carbAllowedZones.has(z)) continue;
						}
						const pt = phitArr[i];
						const k = permArr[i];
						const pip = phiIpArr[i] ?? pt;
						const ps = phisArr[i];
						const isVug = vugFlags[i] === 1;
						const rf = rfs[i] ?? 1;
						if (Number.isFinite(pt) && Number.isFinite(k) && (k as number) > 0) {
							if (isVug) {
								vugX.push(pip as number);
								vugY.push(k as number);
							} else {
								matX.push(pip as number);
								matY.push(k as number);
							}
						}
						if (
							Number.isFinite(pt) &&
							ps !== null &&
							ps !== undefined &&
							Number.isFinite(ps)
						) {
							phitVsPhisX.push(pt as number);
							phitVsPhisY.push(ps as number);
							phitVsPhisColor.push(isVug ? '#DC2626' : getRockTypeColor(rf));
						}
					}

					if (matX.length > 0) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: 'Interparticle Φ_ip vs K',
							x: matX,
							y: matY,
							xaxis: 'x',
							yaxis: 'y',
							marker: { size: 5.5, color: '#2563EB', opacity: 0.65 }
						});
					}
					if (vugX.length > 0) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: `Vuggy (Φ_sec ≥ ${projectData.phiSecCutoff})`,
							x: vugX,
							y: vugY,
							xaxis: 'x',
							yaxis: 'y',
							marker: { size: 7, color: '#DC2626', symbol: 'diamond', opacity: 0.9 }
						});
					}

					// Lucia RFN reference lines on left subplot
					const luciaGrid = Array.from({ length: 33 }, (_, i) => 0.04 + i * 0.01);
					for (const rfnVal of [0.5, 1.5, 2.5, 3.5]) {
						const logRfn = Math.log10(rfnVal);
						const kCurve = luciaGrid.map((phi) =>
							Math.pow(
								10,
								9.7892 -
									12.0838 * logRfn +
									(8.6711 - 8.2965 * logRfn) * Math.log10(phi)
							)
						);
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `RFN=${rfnVal}`,
							x: luciaGrid,
							y: kCurve,
							xaxis: 'x',
							yaxis: 'y',
							line: { color: '#64748B', width: 1.2, dash: 'dash' }
						});
					}

					// Right subplot: Total Porosity (PHIT) vs Sonic Porosity (PHIS)
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: 'Φ_T = Φ_sonic (Φ_sec=0)',
						x: [0, 0.4],
						y: [0, 0.4],
						xaxis: 'x2',
						yaxis: 'y2',
						line: { color: '#64748B', width: 1.2, dash: 'dash' }
					});
					const cSec = projectData.phiSecCutoff;
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `Vuggy Threshold (Φ_sec=${cSec})`,
						x: [cSec, 0.4],
						y: [0, 0.4 - cSec],
						xaxis: 'x2',
						yaxis: 'y2',
						line: { color: '#DC2626', width: 1.4, dash: 'dot' }
					});
					if (phitVsPhisX.length > 0) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: 'Φ_T vs Φ_sonic',
							x: phitVsPhisX,
							y: phitVsPhisY,
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { size: 5.5, color: phitVsPhisColor, opacity: 0.8 }
						});
					}

					const carbLayout: Record<string, any> = {
						...baseLayout,
						xaxis: {
							...baseLayout.xaxis,
							domain: [0, 0.46],
							title: { text: 'Interparticle Porosity Φ_ip (v/v)' },
							range: [0, 0.38]
						},
						yaxis: {
							...baseLayout.yaxis,
							title: { text: 'Permeability (mD)' },
							type: 'log',
							range: [-2, 4.5]
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.56, 1.0],
							anchor: 'y2',
							title: { text: 'Total Porosity Φ_T (v/v)' },
							range: [0, 0.38]
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							title: { text: 'Sonic Porosity Φ_sonic (v/v)' },
							range: [0, 0.38]
						}
					};
					return { traces, layout: carbLayout };
				}

				if (
					(projectData.rockTypingPlotView === 'classifier' ||
						(workbench.multiWellStep === 'rt-classifier' &&
							projectData.rockTypingPlotView !== 'phi-k' &&
							projectData.rockTypingPlotView !== 'explain')) &&
					diag.classifier?.contingency_table
				) {
					const ct = diag.classifier.contingency_table;
					const labels: number[] = ct.labels ?? [];
					const counts: number[][] = ct.counts ?? [];
					const normRecall: number[][] = ct.norm_recall ?? [];
					const featImps: Array<{ feature: string; importance: number }> =
						diag.classifier.feature_importances ?? [];
					const compRows: Array<Record<string, any>> =
						diag.classifier.comparison?.per_drt ?? [];
					const strLabels = labels.map((l) =>
						Number(l) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${l}`
					);

					const textGrid = counts.map((row, rIdx) =>
						row.map(
							(val, cIdx) =>
								`${val} (${((normRecall[rIdx]?.[cIdx] ?? 0) * 100).toFixed(0)}%)`
						)
					);

					traces.push({
						type: 'heatmap',
						name: 'Contingency Matrix',
						x: strLabels,
						y: strLabels,
						z: normRecall,
						text: textGrid,
						texttemplate: '%{text}',
						colorscale: 'Blues',
						zmin: 0,
						zmax: 1,
						showscale: false,
						xaxis: 'x',
						yaxis: 'y',
						hovertemplate:
							'True: %{y}<br>Predicted: %{x}<br>Recall: %{z:.2%}<br>Count: %{text}<extra></extra>'
					});

					if (compRows.length > 0) {
						const compLabels = compRows.map((r) =>
							Number(r.drt) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${r.drt}`
						);
						traces.push({
							type: 'bar',
							name: 'Pure Cutoffs (ROCK_FLAG_CUTOFF)',
							x: compLabels,
							y: compRows.map((r) => Number(r.cutoff_count ?? 0)),
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { color: '#475569' }
						});
						traces.push({
							type: 'bar',
							name: 'ML Predicted (ROCK_FLAG_ML)',
							x: compLabels,
							y: compRows.map((r) => Number(r.ml_count ?? 0)),
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { color: '#059669' }
						});
						traces.push({
							type: 'bar',
							name: 'Cutoffs + ML Fill',
							x: compLabels,
							y: compRows.map((r) => Number(r.hybrid_count ?? 0)),
							xaxis: 'x2',
							yaxis: 'y2',
							marker: { color: '#2563EB' }
						});
					}

					if (featImps.length > 0) {
						const revFeats = [...featImps].reverse();
						traces.push({
							type: 'bar',
							orientation: 'h',
							name: 'Feature Importance',
							x: revFeats.map((f) => Number(f.importance)),
							y: revFeats.map((f) => f.feature),
							xaxis: compRows.length > 0 ? 'x3' : 'x2',
							yaxis: compRows.length > 0 ? 'y3' : 'y2',
							marker: { color: '#2563EB' },
							showlegend: false,
							hovertemplate: '%{y}: %{x:.1%}<extra></extra>'
						});
					}

					const clfLayout: Record<string, any> =
						compRows.length > 0
							? {
									...baseLayout,
									barmode: 'group',
									xaxis: {
										...baseLayout.xaxis,
										domain: [0, 0.45],
										title: { text: 'Predicted ML Rock Type' }
									},
									yaxis: {
										...baseLayout.yaxis,
										autorange: 'reversed',
										title: { text: 'True Cutoff-Binned Rock Type' }
									},
									xaxis2: {
										...baseLayout.xaxis,
										domain: [0.56, 1.0],
										anchor: 'y2',
										title: { text: 'Cutoff vs. ML DRT Distribution' }
									},
									yaxis2: {
										...baseLayout.yaxis,
										domain: [0.55, 1.0],
										anchor: 'x2',
										title: { text: 'Samples (n)' }
									},
									xaxis3: {
										...baseLayout.xaxis,
										domain: [0.56, 1.0],
										anchor: 'y3',
										title: { text: 'Feature Importance (MDI)' }
									},
									yaxis3: {
										...baseLayout.yaxis,
										domain: [0.0, 0.38],
										anchor: 'x3',
										title: { text: 'Feature' }
									}
								}
							: {
									...baseLayout,
									xaxis: {
										...baseLayout.xaxis,
										domain: [0, 0.48],
										title: { text: 'Predicted ML Rock Type' }
									},
									yaxis: {
										...baseLayout.yaxis,
										autorange: 'reversed',
										title: { text: 'True Cutoff-Binned Rock Type' }
									},
									xaxis2: {
										...baseLayout.xaxis,
										domain: [0.6, 1.0],
										anchor: 'y2',
										title: { text: 'Feature Importance (MDI)' }
									},
									yaxis2: {
										...baseLayout.yaxis,
										anchor: 'x2',
										title: { text: 'Input Feature' }
									}
								};
					return { traces, layout: clfLayout };
				}

				if (projectData.rockTypingPlotView === 'facies') {
					const fc = diag.facies_comparison;
					if (!fc?.has_facies) {
						const emptyFacLayout: Record<string, any> = {
							...baseLayout,
							xaxis: { visible: false },
							yaxis: { visible: false },
							annotations: [
								{
									text: 'No geological Facies labels found on RCA plugs in the selected wells/zones.<br>Import or enter Facies in Well & Ancillary → RCA, then compute rock typing.',
									xref: 'paper',
									yref: 'paper',
									x: 0.5,
									y: 0.5,
									showarrow: false,
									font: { family: 'Inter', size: 12, color: '#64748B' }
								}
							]
						};
						return { traces, layout: emptyFacLayout };
					}

					const ct = fc.contingency ?? {};
					const facLabels: string[] = ct.facies_labels ?? [];
					const facNames: string[] = ct.facies_names ?? [];
					const facRanks: number[] = ct.facies_ranks ?? [];
					const drtLabelsNum: number[] = ct.drt_labels ?? [];
					const counts: number[][] = ct.counts ?? [];
					const normRow: number[][] = ct.norm_row ?? [];
					const drtStrLabels = drtLabelsNum.map((d) =>
						Number(d) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${d}`
					);

					const textGrid = counts.map((row, rIdx) =>
						row.map(
							(val, cIdx) =>
								`${val} (${((normRow[rIdx]?.[cIdx] ?? 0) * 100).toFixed(0)}%)`
						)
					);

					traces.push({
						type: 'heatmap',
						name: 'Facies vs DRT',
						x: drtStrLabels,
						y: facLabels,
						z: normRow,
						text: textGrid,
						texttemplate: '%{text}',
						colorscale: 'Blues',
						zmin: 0,
						zmax: 1,
						showscale: false,
						xaxis: 'x',
						yaxis: 'y',
						hovertemplate:
							'Geologist Facies: %{y}<br>Estimated: %{x}<br>Row Share: %{z:.1%}<br>Plugs: %{text}<extra></extra>'
					});

					// Right panel: Active indicator distribution per ordered facies with DRT cutoff lines
					const rtFacArr = (rt as any)?.facies as (string | null)[] | undefined;
					const rtIndArr = ((rt as any)?.drt_value ??
						(projectData.drtMethod === 'winland'
							? rt?.r35
							: projectData.drtMethod === 'lucia'
								? rt?.rfn
								: projectData.drtMethod === 'vshale'
									? rt?.vsh
									: rt?.fzi)) as (number | null)[] | undefined;
					const isLogInd =
						projectData.drtMethod === 'fzi' || projectData.drtMethod === 'winland';

					if (Array.isArray(rtFacArr) && Array.isArray(rtIndArr)) {
						for (let fi = 0; fi < facNames.length; fi++) {
							const fName = facNames[fi];
							const fLabel = facLabels[fi] ?? fName;
							const fRank = facRanks[fi] ?? fi + 1;
							const yVals: number[] = [];
							const hoverTxt: string[] = [];
							for (let i = 0; i < rtFacArr.length; i++) {
								if (rtFacArr[i] !== fName) continue;
								const iv = rtIndArr[i];
								if (iv === null || iv === undefined || !Number.isFinite(Number(iv)))
									continue;
								const numIv = Number(iv);
								if (isLogInd && numIv <= 0) continue;
								yVals.push(numIv);
								const wn = rt?.well_names?.[i] ?? '';
								const dVal = rt?.depths?.[i];
								const rfVal = rt?.rock_flags?.[i];
								hoverTxt.push(
									`${wn}${typeof dVal === 'number' ? ` @ ${dVal.toFixed(2)}m` : ''}${rfVal != null ? ` · DRT ${rfVal}` : ''}`
								);
							}
							if (yVals.length > 0) {
								traces.push({
									type: 'box',
									name: fLabel,
									y: yVals,
									text: hoverTxt,
									boxpoints: yVals.length <= 200 ? 'all' : 'outliers',
									jitter: 0.35,
									pointpos: 0,
									marker: {
										color: getRockTypeColor(fRank),
										size: 4.5,
										opacity: 0.72
									},
									line: { color: getRockTypeColor(fRank), width: 1.5 },
									xaxis: 'x2',
									yaxis: 'y2',
									showlegend: false,
									hovertemplate: `${fLabel}<br>%{text}<br>${methodLbl}: %{y:.3f}<extra></extra>`
								});
							}
						}
					}

					const sortedCuts = [...projectData.activeDrtCutoffs]
						.filter((c) => Number.isFinite(c) && (!isLogInd || c > 0))
						.sort((a, b) => a - b);
					const cutoffShapes = sortedCuts.map((cVal) => ({
						type: 'line',
						xref: 'x2 domain',
						yref: 'y2',
						x0: 0,
						x1: 1,
						y0: cVal,
						y1: cVal,
						line: { color: '#DC2626', width: 1.2, dash: 'dash' }
					}));

					const fm = fc.metrics ?? {};
					const titleStats = [
						fm.spearman_rho != null ? `ρ=${Number(fm.spearman_rho).toFixed(2)}` : null,
						fm.weighted_kappa != null ? `κ=${Number(fm.weighted_kappa).toFixed(2)}` : null,
						fm.within_one_agreement_pct != null
							? `±1=${fm.within_one_agreement_pct}%`
							: null
					]
						.filter(Boolean)
						.join(' · ');

					const facLayout: Record<string, any> = {
						...baseLayout,
						margin: { l: 96, r: 22, t: 38, b: 56 },
						title: {
							text: `Geologist Facies (1..N) vs. Estimated ${methodLbl} DRT${titleStats ? ` (${titleStats})` : ''}`,
							font: { family: 'Inter', size: 11.5, color: '#0F172A' },
							x: 0.5
						},
						xaxis: {
							...baseLayout.xaxis,
							domain: [0.0, 0.45],
							title: { text: `Estimated Rock Type (${methodLbl})` }
						},
						yaxis: {
							...baseLayout.yaxis,
							autorange: 'reversed',
							title: { text: 'Geologist Facies (Ordinal 1..N)' }
						},
						xaxis2: {
							...baseLayout.xaxis,
							domain: [0.55, 1.0],
							anchor: 'y2',
							title: { text: 'Geologist Facies (1 = Best)' }
						},
						yaxis2: {
							...baseLayout.yaxis,
							anchor: 'x2',
							type: isLogInd ? 'log' : 'linear',
							title: { text: `${methodLbl} Distribution & DRT Cutoffs` }
						},
						shapes: cutoffShapes
					};
					return { traces, layout: facLayout };
				}
			}
	}
	return null;
}
