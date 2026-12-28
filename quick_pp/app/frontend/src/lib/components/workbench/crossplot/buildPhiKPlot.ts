import { wellData } from '$lib/state/wellData.svelte';
import { projectData } from '$lib/state/projectData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { getRockTypeColor, PETRO_COLORS } from '$lib/utils/petrophysicsColors';
import { fmtNum } from '$lib/utils/formatters';
import {
	evalPermTransformEquation,
	formatPermFitLabel,
	getFitExtraCoeffs,
	PERM_PREDICTOR_SHORT_LABEL,
} from '$lib/utils/permTransform';
import {
	buildBadholeFlagTrace,
	buildCoalFlagTrace,
	classifySampleFlag,
	resolveSampleFlags,
} from '$lib/utils/crossplotFlags';
import type { CrossplotBuildCtx, CrossplotBuildResult } from './types';

export function buildPhiKPlot(ctx: CrossplotBuildCtx): CrossplotBuildResult | null {
	const {
		effectiveMode,
		indices,
		deptAll,
		traces,
		baseLayout,
	} = ctx;

	if (effectiveMode === 'phi-k') {
			const mwSource =
				workbench.scope === 'multi-well'
					? workbench.multiWellStep === 'perm-transform' &&
						projectData.permTransformResult
						? projectData.permTransformResult
						: (projectData.rockTypingResult ?? projectData.permTransformResult)
					: null;
			let fallbackLogPoroLbl: 'PHIE' | 'PHIT' =
				workbench.scope === 'multi-well'
					? workbench.multiWellStep === 'perm-transform'
						? projectData.permTransformLogPoroCurve
						: projectData.drtLogPoroCurve
					: workbench.corePoroCurve;
			if (workbench.scope === 'multi-well' && mwSource) {
				const rt = mwSource;
				const allowedWells =
					projectData.wells.length > 0 &&
					projectData.selectedWellNames.length < projectData.wells.length
						? new Set(projectData.selectedWellNames)
						: null;
				const allowedZones =
					workbench.selectedZones.length > 0 ? new Set(workbench.selectedZones) : null;
				const minD = workbench.depthFilter?.min ?? -Infinity;
				const maxD = workbench.depthFilter?.max ?? Infinity;
				const rtZones = (rt as any).zones as (string | null)[] | undefined;
				const rtVshArr = (rt as any).vsh as (number | null)[] | undefined;
				const rtFaciesArr = (rt as any).facies as (string | null)[] | undefined;
				const rtFaciesCodeArr = (rt as any).facies_codes as (number | null)[] | undefined;
				const vshColLbl = (rt as any).vsh_label ?? 'VSHALE';
				const wellVshFallback = new Map<number, number>();
				if (
					workbench.multiWellStep === 'rock-typing' &&
					projectData.rockTypingColorBy === 'vshale'
				) {
					const wVshCurve =
						wellData.curves['VSHALE'] ??
						wellData.curves['VCLAY'] ??
						wellData.curves['VSH_GR'] ??
						wellData.curves['VSH_DN'] ??
						wellData.curves['VSH'] ??
						[];
					for (let wi = 0; wi < deptAll.length; wi++) {
						const wd = deptAll[wi];
						const wv = wVshCurve[wi];
						if (Number.isFinite(wd) && Number.isFinite(wv)) {
							wellVshFallback.set(Math.round(wd * 100), wv);
						}
					}
				}
				const shadeByFacies =
					workbench.multiWellStep === 'rock-typing' &&
					projectData.rockTypingColorBy === 'facies' &&
					Array.isArray(rtFaciesArr) &&
					rtFaciesArr.some((v) => Boolean(v));
				const shadeByVshale =
					workbench.multiWellStep === 'rock-typing' &&
					projectData.rockTypingColorBy === 'vshale' &&
					((Array.isArray(rtVshArr) &&
						rtVshArr.some((v) => v !== null && v !== undefined && Number.isFinite(v))) ||
						wellVshFallback.size > 0);

				const grouped = new Map<
					number,
					{
						x: number[];
						y: number[];
						wells: string[];
						vsh: (number | null)[];
						facies: (string | null)[];
					}
				>();
				const groupedByFacies = new Map<
					string,
					{ rank: number; label: string; x: number[]; y: number[]; txt: string[] }
				>();
				const vshShadeX: number[] = [];
				const vshShadeY: number[] = [];
				const vshShadeC: number[] = [];
				const vshShadeMeta: string[] = [];

				rt.phit.forEach((p, i) => {
					const wn = rt.well_names[i];
					if (allowedWells && !allowedWells.has(wn)) return;
					const d = rt.depths?.[i];
					if (typeof d === 'number' && (d < minD || d > maxD)) return;
					if (
						allowedZones &&
						rtZones &&
						(!rtZones[i] || !allowedZones.has(String(rtZones[i])))
					)
						return;
					const k = rt.perm[i];
					let vv = rtVshArr?.[i] ?? null;
					if (
						(vv === null || !Number.isFinite(vv)) &&
						wn === workbench.wellId &&
						typeof d === 'number'
					) {
						vv = wellVshFallback.get(Math.round(d * 100)) ?? null;
					}
					if (p === null || k === null || !Number.isFinite(p) || !Number.isFinite(k) || k <= 0)
						return;
					const rfRaw =
						(rt as any).method &&
						workbench.multiWellStep === 'rock-typing' &&
						(rt as any).method !== projectData.drtMethod
							? projectData.classifyRockType(p, k, vv)
							: rt.rock_flags[i];
					if (rfRaw === null || rfRaw === undefined || !Number.isFinite(Number(rfRaw)))
						return;
					const rf = Number(rfRaw);
					const fName = rtFaciesArr?.[i] ?? null;
					const fRank = rtFaciesCodeArr?.[i] ?? null;
					{
						if (!grouped.has(rf))
							grouped.set(rf, { x: [], y: [], wells: [], vsh: [], facies: [] });
						const g = grouped.get(rf)!;
						g.x.push(p);
						g.y.push(k);
						g.wells.push(wn);
						g.vsh.push(vv);
						g.facies.push(fName ? `${fRank ?? '?'}: ${fName}` : null);
						if (shadeByFacies) {
							const fk = fName ? `${fRank ?? 9999}__${fName}` : '__unlabelled';
							const fl = fName ? `${fRank ?? '?'}: ${fName}` : 'Unlabelled';
							if (!groupedByFacies.has(fk)) {
								groupedByFacies.set(fk, {
									rank: fRank ?? 9999,
									label: fl,
									x: [],
									y: [],
									txt: []
								});
							}
							const fg = groupedByFacies.get(fk)!;
							fg.x.push(p);
							fg.y.push(k);
							fg.txt.push(`${wn} · Facies: ${fl} · DRT ${rf}`);
						}
						if (shadeByVshale && vv !== null && Number.isFinite(vv)) {
							vshShadeX.push(p);
							vshShadeY.push(k);
							vshShadeC.push(Number(vv));
							vshShadeMeta.push(
								`${wn} · DRT ${rf}${fName ? ` · Facies: ${fName}` : ''} · ${vshColLbl}: ${Number(vv).toFixed(3)}`
							);
						}
					}
				});

				const hasPermFits = Boolean(projectData.permTransformResult?.fits);
				const activeMwLogPoro =
					workbench.multiWellStep === 'perm-transform'
						? projectData.permTransformLogPoroCurve
						: projectData.drtLogPoroCurve;
				const mwIsCore =
					((mwSource as any)?.data_source ??
						(workbench.multiWellStep === 'perm-transform'
							? projectData.permTransformDataSource
							: projectData.drtDataSource)) !== 'log';
				const poroLbl = (mwSource as any)?.poro_label ?? (mwIsCore ? 'CPORE' : activeMwLogPoro);
				const permLbl = (mwSource as any)?.perm_label ?? (mwIsCore ? 'CPERM' : 'PERM');

				if (shadeByFacies && groupedByFacies.size > 0) {
					const sortedFac = [...groupedByFacies.entries()].sort(([, a], [, b]) => {
						if (a.rank !== b.rank) return a.rank - b.rank;
						return a.label.localeCompare(b.label);
					});
					for (const [fk, fg] of sortedFac) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name: fg.label,
							x: fg.x,
							y: fg.y,
							text: fg.txt,
							marker: {
								size: hasPermFits ? 5 : 6,
								color: fk === '__unlabelled' ? '#CBD5E1' : getRockTypeColor(fg.rank),
								opacity: fk === '__unlabelled' ? 0.45 : hasPermFits ? 0.65 : 0.88
							},
							hovertemplate: `%{text}<br>${poroLbl}: %{x:.3f}<br>${permLbl}: %{y:.2f} mD<extra></extra>`
						});
					}
				} else if (shadeByVshale && vshShadeX.length > 0) {
					baseLayout.margin = { ...baseLayout.margin, t: 42, r: 52 };
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `${poroLbl}–${permLbl} (${vshColLbl})`,
						showlegend: false,
						x: vshShadeX,
						y: vshShadeY,
						text: vshShadeMeta,
						marker: {
							size: hasPermFits ? 5 : 6,
							color: vshShadeC,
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
							opacity: hasPermFits ? 0.55 : 0.86
						},
						hovertemplate: `%{text}<br>${poroLbl}: %{x:.3f}<br>${permLbl}: %{y:.2f} mD<extra></extra>`
					});
				} else {
					const sortedGrouped = [...grouped.entries()].sort(([a], [b]) => {
						if (a === 0 && b !== 0) return 1;
						if (b === 0 && a !== 0) return -1;
						return a - b;
					});
					for (const [rf, g] of sortedGrouped) {
						traces.push({
							type: 'scatter',
							mode: 'markers',
							name:
								Number(rf) === 0
									? `DRT 0 Non-Res (${poroLbl}/${permLbl})`
									: `DRT ${rf} (${poroLbl}/${permLbl})`,
							x: g.x,
							y: g.y,
							text: g.wells.map((w, idx) => {
								const parts = [w];
								if (g.facies[idx]) parts.push(`Facies=${g.facies[idx]}`);
								if (g.vsh[idx] !== null && Number.isFinite(g.vsh[idx])) {
									parts.push(`${vshColLbl}=${Number(g.vsh[idx]).toFixed(2)}`);
								}
								return parts.join(' · ');
							}),
							marker: {
								size: hasPermFits ? 5 : 6,
								color: getRockTypeColor(rf),
								opacity: hasPermFits ? 0.38 : 0.82
							},
							hovertemplate: `Well: %{text}<br>${poroLbl}: %{x:.3f}<br>${permLbl}: %{y:.2f} mD<extra></extra>`
						});
					}
				}
			} else {
				const phieArr = wellData.curves['PHIE'] ?? [];
				const phitArr = wellData.curves['PHIT'] ?? [];
				const hasFiniteVal = (arr: number[]) =>
					arr.some((v) => typeof v === 'number' && Number.isFinite(v) && v > 0);
				if (fallbackLogPoroLbl === 'PHIE' && !hasFiniteVal(phieArr) && hasFiniteVal(phitArr)) {
					fallbackLogPoroLbl = 'PHIT';
				} else if (
					fallbackLogPoroLbl === 'PHIT' &&
					!hasFiniteVal(phitArr) &&
					hasFiniteVal(phieArr)
				) {
					fallbackLogPoroLbl = 'PHIE';
				}
				const logPhiArr = fallbackLogPoroLbl === 'PHIE' ? phieArr : phitArr;
				const permArr = wellData.curves['PERM'] ?? [];
				const cporeArr = wellData.curves['CPORE'] ?? [];
				const cpermArr = wellData.curves['CPERM'] ?? [];
				const sampleFlags = resolveSampleFlags(wellData.curves, workbench.lithoParams);

				const lx: number[] = [];
				const ly: number[] = [];
				const lIdx: number[] = [];
				const coalLx: number[] = [];
				const coalLy: number[] = [];
				const coalLIdx: number[] = [];
				const bhLx: number[] = [];
				const bhLy: number[] = [];
				const bhLIdx: number[] = [];
				const cx: number[] = [];
				const cy: number[] = [];
				const cIdx: number[] = [];

				for (const idx of indices) {
					const p = logPhiArr[idx];
					const k = permArr[idx];
					if (Number.isFinite(p) && Number.isFinite(k) && k > 0) {
						const flag = classifySampleFlag(sampleFlags, idx);
						if (flag === 'coal') {
							coalLx.push(p);
							coalLy.push(k);
							coalLIdx.push(idx);
						} else if (flag === 'badhole') {
							bhLx.push(p);
							bhLy.push(k);
							bhLIdx.push(idx);
						} else {
							lx.push(p);
							ly.push(k);
							lIdx.push(idx);
						}
					}
					const cp = cporeArr[idx];
					const ck = cpermArr[idx];
					if (Number.isFinite(cp) && Number.isFinite(ck) && ck > 0) {
						cx.push(cp);
						cy.push(ck);
						cIdx.push(idx);
					}
				}

				const mwPrecomputeSource =
					workbench.scope === 'multi-well'
						? workbench.multiWellStep === 'perm-transform'
							? projectData.permTransformDataSource
							: projectData.drtDataSource
						: null;

				if (lx.length > 0 && mwPrecomputeSource !== 'core') {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: `Log Poro-Perm (${fallbackLogPoroLbl})`,
						x: lx,
						y: ly,
						customdata: lIdx,
						marker: { size: 5, color: PETRO_COLORS.perm, opacity: 0.7 }
					});
				}
				if (coalLx.length > 0 && mwPrecomputeSource !== 'core') {
					traces.push(
						buildCoalFlagTrace({
							x: coalLx,
							y: coalLy,
							customdata: coalLIdx,
							hovertemplate: `COAL<br>${fallbackLogPoroLbl}: %{x:.3f} v/v<br>PERM: %{y:.2f} mD<extra></extra>`
						})
					);
				}
				if (bhLx.length > 0 && mwPrecomputeSource !== 'core') {
					traces.push(
						buildBadholeFlagTrace({
							x: bhLx,
							y: bhLy,
							customdata: bhLIdx,
							hovertemplate: `BADHOLE<br>${fallbackLogPoroLbl}: %{x:.3f} v/v<br>PERM: %{y:.2f} mD<extra></extra>`
						})
					);
				}
				if (cx.length > 0 && mwPrecomputeSource !== 'log') {
					traces.push({
						type: 'scatter',
						mode: 'markers',
						name: 'Core Plugs',
						x: cx,
						y: cy,
						customdata: cIdx,
						marker: { size: 7, color: PETRO_COLORS.core, symbol: 'diamond' }
					});
				}
			}

			// Iso-cutoff reference curves for active DRT method (FZI, Winland R35, or Lucia RFN)
			const phiGrid = Array.from({ length: 35 }, (_, i) => 0.02 + i * 0.01);
			const activeDrtMethod =
				workbench.scope === 'multi-well' ? projectData.drtMethod : 'fzi';
			const activeCutoffs =
				workbench.scope === 'multi-well'
					? projectData.activeDrtCutoffs
					: projectData.fziCutoffs;

			if (activeDrtMethod === 'winland') {
				for (const r35Val of activeCutoffs) {
					if (!Number.isFinite(r35Val) || r35Val <= 0) continue;
					const kCurve = phiGrid.map((phi) =>
						Math.pow(
							10,
							(Math.log10(r35Val) - 0.732 + 0.864 * Math.log10(phi * 100)) / 0.588
						)
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `R35=${r35Val} μm`,
						x: phiGrid,
						y: kCurve,
						line: { color: '#94A3B8', width: 1, dash: 'dash' },
						hoverinfo: 'skip'
					});
				}
			} else if (activeDrtMethod === 'lucia') {
				const luciaPhiGrid = phiGrid.filter((p) => p >= 0.035);
				for (const rfnVal of activeCutoffs) {
					if (!Number.isFinite(rfnVal) || rfnVal <= 0) continue;
					const logRfn = Math.log10(rfnVal);
					const kCurve = luciaPhiGrid.map((phi) =>
						Math.pow(
							10,
							9.7892 - 12.0838 * logRfn + (8.6711 - 8.2965 * logRfn) * Math.log10(phi)
						)
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `RFN=${rfnVal}`,
						x: luciaPhiGrid,
						y: kCurve,
						line: { color: '#94A3B8', width: 1, dash: 'dash' },
						hoverinfo: 'skip'
					});
				}
			} else if (activeDrtMethod === 'vshale') {
				const sepRows = (projectData.rockTypingResult?.diagnostics?.phi_k_separation
					?.per_drt ?? []) as Array<Record<string, any>>;
				if (!projectData.permTransformResult?.fits && sepRows.length > 0) {
					for (const row of sepRows) {
						const drtNum = Number(row.drt);
						const slp = Number(row.slope);
						const icp = Number(row.intercept);
						if (!Number.isFinite(drtNum) || !Number.isFinite(slp) || !Number.isFinite(icp))
							continue;
						const p0 = Math.max(0.02, Number(row.phi_min ?? 0.04));
						const p1 = Math.min(0.42, Number(row.phi_max ?? 0.32));
						if (p1 <= p0) continue;
						const subGrid = Array.from({ length: 12 }, (_, gi) => p0 + ((p1 - p0) * gi) / 11);
						const kTrend = subGrid.map((p) =>
							Math.pow(10, Math.max(-4, Math.min(6, slp * p + icp)))
						);
						const trendLbl = `DRT ${drtNum} Trend${row.r2 != null ? ` (R²=${Number(row.r2).toFixed(2)})` : ''}`;
						// White halo underneath so the trend stays readable over same-coloured or Vsh-shaded points
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${trendLbl} halo`,
							legendgroup: `drt_trend_${drtNum}`,
							showlegend: false,
							x: subGrid,
							y: kTrend,
							line: { color: '#FFFFFF', width: 6.5 },
							hoverinfo: 'skip'
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: trendLbl,
							legendgroup: `drt_trend_${drtNum}`,
							x: subGrid,
							y: kTrend,
							line: { color: '#0F172A', width: 4.2 },
							showlegend: false,
							hoverinfo: 'skip'
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: trendLbl,
							legendgroup: `drt_trend_${drtNum}`,
							x: subGrid,
							y: kTrend,
							line: { color: getRockTypeColor(drtNum), width: 2.6 },
							hovertemplate: `${trendLbl}<br>log₁₀K = ${slp.toFixed(2)}·Φ ${icp >= 0 ? '+' : '−'} ${Math.abs(icp).toFixed(2)}<br>Φ=%{x:.3f} · K=%{y:.2f} mD<extra></extra>`
						});
					}
				}
			} else {
				for (const fziVal of activeCutoffs) {
					if (!Number.isFinite(fziVal) || fziVal <= 0) continue;
					const kCurve = phiGrid.map(
						(phi) =>
							1014 * Math.pow(fziVal, 2) * (Math.pow(phi, 3) / Math.pow(1 - phi, 2))
					);
					traces.push({
						type: 'scatter',
						mode: 'lines',
						name: `FZI=${fziVal}`,
						x: phiGrid,
						y: kCurve,
						line: { color: '#94A3B8', width: 1, dash: 'dash' },
						hoverinfo: 'skip'
					});
				}
			}

			// Fitted Perm Transform curve(s): Global Fit (1 shared curve + iso-Vsh contours if multivariate) or per Rock Type
			if (workbench.scope === 'multi-well' && projectData.permTransformResult) {
				const ptRes = projectData.permTransformResult;
				const ptEq =
					ptRes.equation_type ?? projectData.permTransformEquationType ?? 'power_law';
				const ptExtraPreds = ptRes.extra_predictors ?? [];
				const isMultiPt = ptExtraPreds.length > 0;
				const isGlobalPt =
					(ptRes.fit_scope ?? projectData.permTransformFitScope ?? 'per_rt') === 'global';
				const buildRefExtra = (
					fitObj: { predictor_medians?: Record<string, number> },
					vshOverride?: number
				) => {
					const ref: Record<string, number> = {
						VSHALE: vshOverride ?? fitObj.predictor_medians?.['VSHALE'] ?? 0.15,
						SWIRR: fitObj.predictor_medians?.['SWIRR'] ?? 0.25,
						DT: fitObj.predictor_medians?.['DT'] ?? 70.0
					};
					return ref;
				};
				const fmtRefSuffix = (fitObj: { predictor_medians?: Record<string, number> }) => {
					if (!isMultiPt) return '';
					const parts = ptExtraPreds
						.map((p) => {
							const v = fitObj.predictor_medians?.[p];
							if (v === undefined || !Number.isFinite(v)) return null;
							return `${PERM_PREDICTOR_SHORT_LABEL[p]}=${fmtNum(v, p === 'DT' ? 1 : 2)}`;
						})
						.filter(Boolean);
					return parts.length > 0 ? ` @ med ${parts.join(', ')}` : '';
				};

				if (ptEq === 'cloud_transform' && ptRes.cloud_diagnostics) {
					const cDiag = ptRes.cloud_diagnostics;
					// Optional translucent overlay of simulated cloud points (log_phit vs PERM_TRANS)
					if (projectData.permTransformCloudShowSimOverlay) {
						const simPhiRaw = ptRes.log_phit ?? ptRes.phit ?? [];
						const simKRaw = ptRes.perm_pred ?? [];
						const simX: number[] = [];
						const simY: number[] = [];
						const allowedWSim =
							projectData.wells.length > 0 &&
							projectData.selectedWellNames.length < projectData.wells.length
								? new Set(projectData.selectedWellNames)
								: null;
						const allowedZSim =
							workbench.selectedZones.length > 0
								? new Set(workbench.selectedZones)
								: null;
						const minDSim = workbench.depthFilter?.min ?? -Infinity;
						const maxDSim = workbench.depthFilter?.max ?? Infinity;
						for (let i = 0; i < simPhiRaw.length; i++) {
							const wn = ptRes.well_names[i];
							if (allowedWSim && !allowedWSim.has(wn)) continue;
							const d = ptRes.depths?.[i];
							if (typeof d === 'number' && (d < minDSim || d > maxDSim)) continue;
							if (
								allowedZSim &&
								ptRes.zones &&
								(!ptRes.zones[i] || !allowedZSim.has(String(ptRes.zones[i])))
							)
								continue;
							const p = simPhiRaw[i];
							const k = simKRaw[i];
							if (
								p !== null &&
								p !== undefined &&
								Number.isFinite(p) &&
								p > 0 &&
								k !== null &&
								k !== undefined &&
								Number.isFinite(k) &&
								k > 0
							) {
								simX.push(p);
								simY.push(k);
							}
						}
						if (simX.length > 0) {
							const maxPts = 1500;
							const stride = simX.length > maxPts ? Math.ceil(simX.length / maxPts) : 1;
							const subX = stride > 1 ? simX.filter((_, idx) => idx % stride === 0) : simX;
							const subY = stride > 1 ? simY.filter((_, idx) => idx % stride === 0) : simY;
							traces.unshift({
								type: 'scattergl',
								mode: 'markers',
								name:
									cDiag.realization_index === -1
										? 'Simulated Cloud (P50)'
										: `Simulated Cloud (Real #${cDiag.realization_index + 1})`,
								x: subX,
								y: subY,
								marker: {
									size: 4,
									color: 'rgba(124, 58, 237, 0.28)',
									symbol: 'circle'
								},
								hovertemplate: 'Simulated Cloud<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>'
							});
						}
					}

					const pushCloudEnvelope = (
						env: { phi: number[]; p10: number[]; p25: number[]; p50: number[]; p75: number[]; p90: number[] },
						labelPrefix: string,
						lineColor: string,
						fillOuter: string,
						fillInner: string,
						showBands: boolean
					) => {
						if (!env?.phi?.length) return;
						if (showBands) {
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `${labelPrefix} P90`,
								x: env.phi,
								y: env.p90,
								line: { color: lineColor, width: 1, dash: 'dot' },
								showlegend: false,
								hovertemplate: `${labelPrefix} P90<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
							});
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `${labelPrefix} P10–P90`,
								x: env.phi,
								y: env.p10,
								fill: 'tonexty',
								fillcolor: fillOuter,
								line: { color: lineColor, width: 1, dash: 'dot' },
								hovertemplate: `${labelPrefix} P10<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
							});
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `${labelPrefix} P75`,
								x: env.phi,
								y: env.p75,
								line: { width: 0 },
								showlegend: false,
								hoverinfo: 'skip'
							});
							traces.push({
								type: 'scatter',
								mode: 'lines',
								name: `${labelPrefix} P25–P75`,
								x: env.phi,
								y: env.p25,
								fill: 'tonexty',
								fillcolor: fillInner,
								line: { width: 0 },
								hoverinfo: 'skip'
							});
						}
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${labelPrefix} P50 halo`,
							x: env.phi,
							y: env.p50,
							showlegend: false,
							hoverinfo: 'skip',
							line: { color: '#FFFFFF', width: 4.5 }
						});
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `${labelPrefix} P50`,
							x: env.phi,
							y: env.p50,
							line: { color: lineColor, width: 2.6 },
							hovertemplate: `${labelPrefix} P50<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
						});
					};

					if (isGlobalPt || !cDiag.envelopes || Object.keys(cDiag.envelopes).length === 0) {
						pushCloudEnvelope(
							cDiag.global_envelope,
							'Cloud',
							'#6D28D9',
							'rgba(124, 58, 237, 0.11)',
							'rgba(124, 58, 237, 0.19)',
							true
						);
					} else {
						const rtKeys = Object.keys(cDiag.envelopes).sort((a, b) => Number(a) - Number(b));
						for (const rfKey of rtKeys) {
							const rtCol = getRockTypeColor(rfKey);
							pushCloudEnvelope(
								cDiag.envelopes[rfKey],
								`RT ${rfKey} Cloud`,
								rtCol,
								'rgba(124, 58, 237, 0.06)',
								'rgba(124, 58, 237, 0.12)',
								rtKeys.length <= 4
							);
						}
					}
				} else if (isGlobalPt) {
					const gFit =
						ptRes.global_fit ??
						Object.entries(ptRes.fits || {}).find(([k]) => Number(k) >= 1)?.[1];
					if (gFit && Number.isFinite(gFit.a) && Number.isFinite(gFit.b)) {
						const gExtra = getFitExtraCoeffs(gFit, ptExtraPreds);
						const gRef = buildRefExtra(gFit);
						const kFit = phiGrid.map(
							(phi) =>
								evalPermTransformEquation(
									phi,
									gFit.a,
									gFit.b,
									ptEq,
									ptExtraPreds,
									gExtra,
									gRef
								) ?? NaN
						);
						const gLbl = formatPermFitLabel(gFit.a, gFit.b, ptEq, ptExtraPreds, gExtra);
						const gRefNote = fmtRefSuffix(gFit);

						// For Global multivariate fits with VSHALE, render iso-Vsh contours (0.0 clean & 0.40 shaly)
						if (isMultiPt && ptExtraPreds.includes('VSHALE') && (gExtra['VSHALE'] ?? 0) !== 0) {
							for (const [isoVsh, isoName, isoColor] of [
								[0.0, 'Iso Vsh=0.00 (clean)', '#16A34A'],
								[0.4, 'Iso Vsh=0.40 (shaly)', '#D97706']
							] as const) {
								const isoRef = buildRefExtra(gFit, isoVsh);
								const kIso = phiGrid.map(
									(phi) =>
										evalPermTransformEquation(
											phi,
											gFit.a,
											gFit.b,
											ptEq,
											ptExtraPreds,
											gExtra,
											isoRef
										) ?? NaN
								);
								traces.push({
									type: 'scatter',
									mode: 'lines',
									name: isoName,
									x: phiGrid,
									y: kIso,
									line: { color: isoColor, width: 1.5, dash: 'dash' },
									hovertemplate: `${isoName} (${gLbl})<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
								});
							}
						}

						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: 'Global Fit halo',
							x: phiGrid,
							y: kFit,
							showlegend: false,
							hoverinfo: 'skip',
							line: {
								color: '#FFFFFF',
								width: 5.5,
								dash: 'solid'
							}
						});
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: `Global Fit (${gLbl}${gRefNote})`,
							x: phiGrid,
							y: kFit,
							line: {
								color: '#0F172A',
								width: 2.8,
								dash: 'solid'
							},
							marker: {
								size: phiGrid.map((_, idx) => (idx % 6 === 0 ? 5.5 : 0)),
								color: '#FFFFFF',
								line: { color: '#0F172A', width: 1.8 }
							},
							hovertemplate: `Global Fit (${gLbl}${gRefNote}, R²=${fmtNum(gFit.r2, 3)})<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
						});
					}
				} else if (ptRes.fits) {
					for (const [rf, fit] of Object.entries(ptRes.fits)) {
						if (
							!fit ||
							!(Number(rf) >= 1) ||
							!Number.isFinite(fit.a) ||
							!Number.isFinite(fit.b)
						)
							continue;
						const fExtra = getFitExtraCoeffs(fit, ptExtraPreds);
						const fRef = buildRefExtra(fit);
						const kFit = phiGrid.map(
							(phi) =>
								evalPermTransformEquation(
									phi,
									fit.a,
									fit.b,
									ptEq,
									ptExtraPreds,
									fExtra,
									fRef
								) ?? NaN
						);
						const fLbl = formatPermFitLabel(fit.a, fit.b, ptEq, ptExtraPreds, fExtra);
						const fRefNote = fmtRefSuffix(fit);
						const rtCol = getRockTypeColor(rf);
						// High-contrast dark casing halo behind the fitted line so it stands out over same-color points
						traces.push({
							type: 'scatter',
							mode: 'lines',
							name: `Fit RT ${rf} halo`,
							x: phiGrid,
							y: kFit,
							showlegend: false,
							hoverinfo: 'skip',
							line: {
								color: '#0F172A',
								width: 5.5,
								dash: 'solid'
							}
						});
						traces.push({
							type: 'scatter',
							mode: 'lines+markers',
							name: `Fit RT ${rf}${fRefNote}`,
							x: phiGrid,
							y: kFit,
							line: {
								color: rtCol,
								width: 2.8,
								dash: 'solid'
							},
							marker: {
								size: phiGrid.map((_, idx) => (idx % 6 === 0 ? 5.5 : 0)),
								color: '#FFFFFF',
								line: { color: rtCol, width: 1.8 }
							},
							hovertemplate: `RT ${rf} Fit (${fLbl}${fRefNote}, R²=${fmtNum(fit.r2, 3)})<br>Φ: %{x:.3f}<br>K: %{y:.2f} mD<extra></extra>`
						});
					}
				}
			}

			const isMwPhiK = workbench.scope === 'multi-well';
			const isCoreAxis =
				isMwPhiK &&
				((mwSource as any)?.data_source ??
					(workbench.multiWellStep === 'perm-transform'
						? projectData.permTransformDataSource
						: projectData.drtDataSource)) !== 'log';
			const isCoreMultiAxis =
				isCoreAxis &&
				workbench.multiWellStep === 'perm-transform' &&
				(((projectData.permTransformResult?.extra_predictors?.length ?? 0) > 0) ||
					projectData.permTransformExtraPredictors.length > 0);
			const mwLogPoroAxisLbl =
				(mwSource as any)?.poro_label ??
				(workbench.multiWellStep === 'perm-transform'
					? projectData.permTransformLogPoroCurve
					: projectData.drtLogPoroCurve);
			baseLayout.xaxis.title = {
				text: isMwPhiK
					? isCoreAxis
						? isCoreMultiAxis
							? `Log Porosity at Core Depths — ${mwLogPoroAxisLbl} (v/v)`
							: 'Core Porosity — CPORE (v/v)'
						: `Calculated Log Porosity — ${mwLogPoroAxisLbl} (v/v)`
					: `Porosity — ${fallbackLogPoroLbl} (v/v)`
			};
			baseLayout.xaxis.range = [0, 0.38];
			baseLayout.yaxis.title = {
				text: isMwPhiK
					? isCoreAxis
						? 'Core Permeability — CPERM (mD)'
						: 'Calculated Log Permeability — PERM (mD)'
					: 'Permeability (mD)'
			};
			baseLayout.yaxis.type = 'log';
			baseLayout.yaxis.range = [-2, 4.5];
			return { traces, layout: baseLayout };
	}
	return null;
}
