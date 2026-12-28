import { wellData } from '$lib/state/wellData.svelte';
import { projectData } from '$lib/state/projectData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { PETRO_COLORS } from '$lib/utils/petrophysicsColors';
import { POROSITY_TRACK_RANGE } from '$lib/utils/trackLayout';
import { findNearestLogIndex } from '$lib/utils/corePlugMerge';
import {
	EMPIRICAL_M_MODELS,
	evaluateEmpiricalM,
	isEmpiricalMModel,
	isUnitAContinuousMModel,
} from '$lib/utils/continuousM';
import {
	estimateQvFromSwb,
	estimateTempAndRw,
	resolveFluidSystemWaterAtDepth,
} from '$lib/utils/saturation';
import { exponentAxisRange } from '$lib/utils/electricalZones';
import type { CrossplotBuildCtx, CrossplotBuildResult, SwCompHeaderTrack } from './types';

export function buildSwComparisonPlot(ctx: CrossplotBuildCtx): CrossplotBuildResult | null {
	const {
		effectiveMode,
		indices,
		deptAll,
		traces,
		shapes,
		baseLayout,
		dUnit,
		toDispDepth,
		SW_COMP_DOMAINS,
		SW_COMP_MARGIN_L,
		SW_COMP_MARGIN_R,
		swCompBasisMode,
		swCompHeaderTracks,
		swCompHiddenTraces,
	} = ctx;

	if (effectiveMode === 'sw-comparison') {
		const vshKey = 'VSHALE';
		const vclay = wellData.curves['VCLAY'] ?? [];
		const vsilt = wellData.curves['VSILT'] ?? [];
		const savedVshale = wellData.curves['VSHALE'] ?? [];
		const isSscModel = workbench.lithoParams.model === 'ssc';
		const getVshale = (index: number) => {
			const saved = savedVshale[index];
			if (Number.isFinite(saved) && saved >= 0 && saved <= 1) return saved;
			const clay = vclay[index];
			const silt = vsilt[index];
			if (isSscModel && Number.isFinite(clay) && Number.isFinite(silt)) {
				return clay + silt;
			}
			if (!isSscModel && Number.isFinite(clay)) {
				return clay;
			}
			return savedVshale[index];
		};

		const sp = workbench.saturationParams;
		const tempCurveForSat =
			(workbench.envCorrParams.useEnvCorrected ? wellData.curves['ENV_TEMP_C'] : undefined) ??
			wellData.curves['TEMP_C'] ??
			wellData.curves['TEMP'];
		const getRwAtDepth = (depthM: number, sampleIdx?: number) => {
			if (sp.rwMode === 'pickett' && Number.isFinite(sp.rwPickett) && sp.rwPickett > 0) {
				return sp.rwPickett;
			}
			const water = resolveFluidSystemWaterAtDepth(
				depthM,
				wellData.tops,
				projectData.fluidSystems,
				sp.waterSalinity,
				sp.useFluidSystems ?? true
			);
			const tOv =
				sampleIdx != null && tempCurveForSat && Number.isFinite(tempCurveForSat[sampleIdx])
					? tempCurveForSat[sampleIdx]
					: null;
			return estimateTempAndRw(depthM, sp, {
				overrideTempC: tOv,
				overrideSalinityPpm: water.salinityPpm,
				overrideRwRef: water.rwRef,
				overrideRwRefTempC: water.rwRefTempC
			}).rw;
		};

		const percentile = (arr: number[], p: number): number => {
			if (arr.length === 0) return NaN;
			const sorted = [...arr].sort((a, b) => a - b);
			const pos = Math.max(0, Math.min(sorted.length - 1, (sorted.length - 1) * p));
			const lo = Math.floor(pos);
			const hi = Math.ceil(pos);
			return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
		};
		const finiteNums = (arr: (number | null)[]): number[] =>
			arr.filter((v): v is number => v !== null && Number.isFinite(v));

		// Exclude coal intervals from all saturation comparison tracks so coal seams
		// leave clean breaks instead of distorting curves and dynamic axis scales.
		const coalFlagCurve = wellData.curves['COAL_FLAG'] ?? [];
		const vcoalCurve = wellData.curves['VCOAL'] ?? [];
		const isCoalIdx = (idx: number): boolean => {
			const cf = coalFlagCurve[idx];
			if (Number.isFinite(cf) && cf >= 0.5) return true;
			const vc = vcoalCurve[idx];
			if (Number.isFinite(vc) && vc >= 0.5) return true;
			return false;
		};

		// Shared m / a / porosity / shale-porosity curves used across Tracks 1–6
		const mStarCurve = wellData.curves['M_STAR'] ?? [];
		const mCalcCurve = wellData.curves['M_CALC'] ?? wellData.curves['M_CONTINUOUS'] ?? [];
		const phitRaw = wellData.curves['PHIT'] ?? [];
		const phieRaw = wellData.curves['PHIE'] ?? [];
		const qvCurve = wellData.curves['QV'] ?? wellData.curves['QVN'] ?? [];
		const isQvnMode = sp.qvMethod === 'qvn';
		const isEmpiricalActive = isEmpiricalMModel(sp.continuousMModel);
		const isContinuousM =
			sp.applyContinuousM &&
			(isEmpiricalActive ||
				(Number.isFinite(sp.waterLegFitSlope) &&
					Number.isFinite(sp.waterLegFitIntercept)) ||
				mCalcCurve.length > 0);
		const mArchie = Number.isFinite(sp.m) && sp.m > 0 ? sp.m : 2.0;
		const aEff =
			isContinuousM && isUnitAContinuousMModel(sp.continuousMModel)
				? 1.0
				: Number.isFinite(sp.a) && sp.a > 0
					? sp.a
					: 1.0;

		// Resolve log-derived PHIT_SH up front so Track 3 (Porosity) and Track 4 (Qvn fallback)
		// share the exact same smooth shale-porosity values.
		const phitShCurve = wellData.curves['PHIT_SH'] ?? [];
		const phidCurve = wellData.curves['PHID'] ?? [];
		const hasFiniteSwCurve = (arr?: Array<number | null>) =>
			Boolean(arr && arr.some((v) => v !== null && Number.isFinite(v)));
		const useEnhSw = workbench.enhanceParams.useEnhancedLogs;
		const useHcSw =
			workbench.lithoParams.logCorrectionMode === 'hc' &&
			(workbench.lithoParams.enableHcCorrection || workbench.lithoParams.useHcCorrected);
		const rhobSwCurve =
			useEnhSw && hasFiniteSwCurve(wellData.curves['RHOB_ENH'])
				? wellData.curves['RHOB_ENH']!
				: useHcSw && hasFiniteSwCurve(wellData.curves['RHOB_HC'])
					? wellData.curves['RHOB_HC']!
					: (wellData.curves['RHOB'] ?? []);
		const shalePoroCandidates: number[] = [];
		for (const idx of indices) {
			if (isCoalIdx(idx)) continue;
			const vsh = getVshale(idx);
			if (!Number.isFinite(vsh) || vsh < 0.65) continue;
			const phiCand = Number.isFinite(phidCurve[idx])
				? phidCurve[idx]
				: Number.isFinite(phitRaw[idx])
					? phitRaw[idx]
					: Number.isFinite(rhobSwCurve[idx])
						? (2.65 - rhobSwCurve[idx]) / 1.65
						: NaN;
			if (Number.isFinite(phiCand) && phiCand > 0 && phiCand <= 0.6) {
				shalePoroCandidates.push(Math.max(0.02, Math.min(0.5, phiCand)));
			}
		}
		const fallbackShalePoro =
			shalePoroCandidates.length >= 3 ? percentile(shalePoroCandidates, 0.5) : 0.15;
		const phiShByIdx = new Map<number, number>();
		for (const idx of indices) {
			if (isCoalIdx(idx)) continue;
			const savedPhiSh = phitShCurve[idx];
			const phiSh =
				Number.isFinite(savedPhiSh) && savedPhiSh >= 0 && savedPhiSh <= 1.0
					? savedPhiSh
					: fallbackShalePoro;
			if (Number.isFinite(phiSh) && phiSh >= 0 && phiSh <= 1.0) {
				phiShByIdx.set(idx, phiSh);
			}
		}

		const getMVal = (idx: number, phi: number): number | null => {
			if (isCoalIdx(idx)) return null;
			if (!isContinuousM) return Number.isFinite(phi) && phi > 0 ? mArchie : null;
			if (!(Number.isFinite(phi) && phi > 0)) return null;
			if (Number.isFinite(mCalcCurve[idx]) && mCalcCurve[idx] > 0) {
				return mCalcCurve[idx];
			}
			if (isEmpiricalMModel(sp.continuousMModel)) {
				return evaluateEmpiricalM(sp.continuousMModel, phi, sp.waterSalinity);
			}
			if (
				Number.isFinite(sp.waterLegFitSlope) &&
				Number.isFinite(sp.waterLegFitIntercept)
			) {
				return Math.max(
					1.0,
					Math.min(3.5, sp.waterLegFitSlope! * phi + sp.waterLegFitIntercept!)
				);
			}
			return mArchie;
		};

		// --- TRACK 1: Rw, Rt & Ro (log) ---
		// X-Axis: 'x' (xaxis)
		const rtRaw =
			wellData.curves['RT'] ??
			wellData.curves['RD'] ??
			wellData.curves['RDEP'] ??
			wellData.curves['LLD'] ??
			[];
		const rwCurve = wellData.curves['RW'] ?? [];
		const rwbCurve = wellData.curves['RWB'] ?? [];
		const rtX: (number | null)[] = [];
		const rtY: number[] = [];
		const rwX: (number | null)[] = [];
		const rwY: number[] = [];
		const rwbX: (number | null)[] = [];
		const rwbY: number[] = [];
		const roX: (number | null)[] = [];
		const roY: number[] = [];

		const getTempCAtDepth = (depthM: number): number => {
			const sTemp = Number.isFinite(sp.surfaceTemp) ? sp.surfaceTemp : 25.0;
			const tGrad = Number.isFinite(sp.tempGradient) ? sp.tempGradient : 30.0;
			if (sp.measSystem === 'imperial') {
				const tvdKft = (depthM * 3.28084) / 1000.0;
				const tempF = sTemp + tGrad * tvdKft;
				return Math.max(5, Math.min(250, ((tempF - 32.0) * 5.0) / 9.0));
			}
			return Math.max(5, Math.min(250, sTemp + tGrad * (depthM / 1000.0)));
		};

		for (const idx of indices) {
			const d = deptAll[idx];
			if (!Number.isFinite(d)) continue;
			const coal = isCoalIdx(idx);
			const rtVal = rtRaw[idx];
			rtX.push(!coal && Number.isFinite(rtVal) && rtVal > 0 ? rtVal : null);
			rtY.push(d);

			const rwVal =
				Number.isFinite(rwCurve[idx]) && rwCurve[idx] > 0
					? rwCurve[idx]
					: getRwAtDepth(d, idx);
			rwX.push(!coal && Number.isFinite(rwVal) && rwVal > 0 ? rwVal : null);
			rwY.push(d);

			let rwbVal: number | null = null;
			if (!coal) {
				if (Number.isFinite(rwbCurve[idx]) && rwbCurve[idx] > 0) {
					rwbVal = rwbCurve[idx];
				} else if ((sp.rwbMode ?? 'shale') === 'constant') {
					rwbVal = Math.max(1e-4, sp.rwb || 0.1);
				} else if (sp.rwbMode === 'clavier_temp') {
					const tC = getTempCAtDepth(d);
					rwbVal = Math.max(1e-4, (0.146 * (25.0 + 21.5)) / (tC + 21.5));
				} else {
					const phiSh = phiShByIdx.get(idx) ?? fallbackShalePoro;
					const mValForRwb = getMVal(idx, phitRaw[idx]) ?? mArchie;
					const rshVal = Number.isFinite(sp.rsh) && sp.rsh > 0 ? sp.rsh : 2.0;
					rwbVal = Math.max(1e-4, (Math.pow(Math.max(1e-3, phiSh), mValForRwb) * rshVal) / aEff);
				}
			}
			rwbX.push(rwbVal !== null && Number.isFinite(rwbVal) && rwbVal > 0 ? rwbVal : null);
			rwbY.push(d);

			let roVal: number | null = null;
			if (!coal && Number.isFinite(rwVal) && rwVal > 0) {
				const phi = phitRaw[idx];
				const mVal = getMVal(idx, phi);
				if (mVal !== null && Number.isFinite(phi) && phi > 0.01 && phi <= 0.6) {
					const cand = (aEff * rwVal) / Math.pow(phi, mVal);
					if (Number.isFinite(cand) && cand > 0 && cand <= 1e5) {
						roVal = cand;
					}
				}
			}
			roX.push(roVal);
			roY.push(d);
		}

		const rtFinite = finiteNums(rtX);
		const roFinite = finiteNums(roX);
		const rwFinite = finiteNums(rwX);
		const rwbFinite = finiteNums(rwbX);

		if (rtFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Rt',
				x: rtX,
				y: rtY.map(toDispDepth),
				xaxis: 'x',
				line: { color: '#DC2626', width: 1.5 },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Rt: %{x:.2f} ohm·m<extra></extra>`
			});
		}
		if (roFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Ro',
				x: roX,
				y: roY.map(toDispDepth),
				xaxis: 'x',
				line: { color: '#0891B2', width: 1.3, dash: 'dot' },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Ro (100% Sw): %{x:.2f} ohm·m<extra></extra>`
			});
		}
		if (rwFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Rw',
				x: rwX,
				y: rwY.map(toDispDepth),
				xaxis: 'x',
				line: { color: '#2563EB', width: 1.5, dash: 'dash' },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Rw: %{x:.4f} ohm·m<extra></extra>`
			});
		}
		if (rwbFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Rwb',
				x: rwbX,
				y: rwbY.map(toDispDepth),
				xaxis: 'x',
				line: { color: '#7C3AED', width: 1.2, dash: 'dashdot' },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Rwb (DW bound): %{x:.4f} ohm·m<extra></extra>`
			});
		}

		// --- TRACK 2: m & m* (linear, data-driven scale) ---
		// X-Axis: 'x3' (xaxis3)
		const mX: (number | null)[] = [];
		const mY: number[] = [];
		const mStarX: (number | null)[] = [];
		const mStarY: number[] = [];

		for (const idx of indices) {
			const d = deptAll[idx];
			if (!Number.isFinite(d)) continue;
			const coal = isCoalIdx(idx);
			const phi = phitRaw[idx];
			const mVal = getMVal(idx, phi);
			mX.push(mVal);
			mY.push(d);

			let mStarVal: number | null = null;
			if (!coal && mVal !== null && Number.isFinite(phi) && phi > 0) {
				if (Number.isFinite(mStarCurve[idx]) && mStarCurve[idx] > 0) {
					mStarVal = mStarCurve[idx];
				} else if (phi > 0.01 && phi < 0.6) {
					// Clean-rock cementation exponent m is used directly as intrinsic m*
					// so Waxman-Smits applies clay conductivity rather than cancelling it.
					mStarVal = mVal;
				}
			}
			mStarX.push(
				mStarVal !== null &&
					Number.isFinite(mStarVal) &&
					mStarVal >= 1.0 &&
					mStarVal <= 4.0
					? mStarVal
					: null
			);
			mStarY.push(d);
		}

		const mFinite = finiteNums(mX);
		const mStarFinite = finiteNums(mStarX);

		if (mFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: isContinuousM
					? isEmpiricalMModel(sp.continuousMModel)
						? `m (${EMPIRICAL_M_MODELS[sp.continuousMModel].shortLabel} continuous)`
						: 'm (Calibrated continuous)'
					: 'm (Archie)',
				x: mX,
				y: mY.map(toDispDepth),
				xaxis: 'x3',
				line: {
					color: isContinuousM ? '#0284C7' : '#64748B',
					width: isContinuousM ? 1.6 : 1.2,
					dash: isContinuousM ? 'solid' : 'dot'
				},
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>m: %{x:.2f}<extra></extra>`
			});
		}
		if (mStarFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'm* (WS)',
				x: mStarX,
				y: mStarY.map(toDispDepth),
				xaxis: 'x3',
				line: { color: '#7C3AED', width: 1.6 },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>m*: %{x:.2f}<extra></extra>`
			});
		}

		// --- TRACK 3: Porosity — PHIT, PHIE, log-derived PHIT_SH & CPORE (linear 0 -> 0.5, matching center pane) ---
		// X-Axis: 'x4' (xaxis4)
		const phitX: (number | null)[] = [];
		const phitY: number[] = [];
		const phieX: (number | null)[] = [];
		const phieY: number[] = [];
		const phitShX: (number | null)[] = [];
		const phitShY: number[] = [];
		for (const idx of indices) {
			const d = deptAll[idx];
			if (!Number.isFinite(d)) continue;
			const coal = isCoalIdx(idx);
			const phi = phitRaw[idx];
			phitX.push(!coal && Number.isFinite(phi) && phi >= 0 && phi <= 0.6 ? phi : null);
			phitY.push(d);

			const pe = phieRaw[idx];
			phieX.push(!coal && Number.isFinite(pe) && pe >= 0 && pe <= 0.6 ? pe : null);
			phieY.push(d);

			const phiSh = phiShByIdx.get(idx) ?? null;
			phitShX.push(!coal && phiSh !== null ? phiSh : null);
			phitShY.push(d);
		}
		const phitFinite = finiteNums(phitX);
		const phieFinite = finiteNums(phieX);
		const phitShFinite = finiteNums(phitShX);

		if (phitFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIT',
				x: phitX,
				y: phitY.map(toDispDepth),
				xaxis: 'x4',
				line: { color: '#0284C7', width: 1.5 },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>PHIT: %{x:.3f} v/v<extra></extra>`
			});
		}
		if (phieFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIE',
				x: phieX,
				y: phieY.map(toDispDepth),
				xaxis: 'x4',
				line: { color: PETRO_COLORS.phie, width: 1.3, dash: 'dot' },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>PHIE: %{x:.3f} v/v<extra></extra>`
			});
		}
		if (phitShFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'PHIT_SH',
				x: phitShX,
				y: phitShY.map(toDispDepth),
				xaxis: 'x4',
				line: { color: PETRO_COLORS.shaleStroke, width: 1.4, dash: 'dash' },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>PHIT_SH: %{x:.3f} v/v<extra></extra>`
			});
		}

		const isSampleInActiveFilter = (s: any, depth: number) => {
			if (!Number.isFinite(depth)) return false;
			if (!wellData.hasActiveFilter) return true;
			const sampleZone = s?.zone ?? s?.formation ?? s?.name;
			if (
				workbench.selectedZones.length > 0 &&
				typeof sampleZone === 'string' &&
				sampleZone.trim()
			) {
				const allowed = new Set(workbench.selectedZones.map((z) => z.trim()));
				if (!allowed.has(sampleZone.trim())) return false;
			}
			return wellData.isDepthInActiveFilter(depth);
		};

		// Discrete CPORE core samples + uncovered LAS-imported CPORE curve plugs
		const cporeX: number[] = [];
		const cporeY: number[] = [];
		const cporeLabels: string[] = [];
		const coveredCporeIdx = new Set<number>();
		if (wellData.coreSamples && wellData.coreSamples.length > 0) {
			const seenPoro = new Set<string>();
			let sampleSeq = 1;
			wellData.coreSamples.forEach((s, idx) => {
				const origS = wellData.originalCoreSamples?.[idx];
				const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
				const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
				const sd = Number.isFinite(dCur) ? dCur : dRaw;
				if (!isSampleInActiveFilter(s, sd)) return;
				const pRaw = Number(s.porosity ?? s.CPORE ?? s.poro);
				const pVal =
					Number.isFinite(pRaw) && pRaw > 0
						? pRaw > 1.0
							? pRaw / 100.0
							: pRaw
						: null;
				if (pVal !== null && pVal >= 0 && pVal <= 0.6) {
					const { idx: nearIdx } = findNearestLogIndex(deptAll, sd, 0.5);
					if (nearIdx >= 0) coveredCporeIdx.add(nearIdx);
					const key = `${sd.toFixed(3)}_${pVal.toFixed(5)}`;
					if (!seenPoro.has(key)) {
						seenPoro.add(key);
						cporeX.push(pVal);
						cporeY.push(sd);
						const sName = String(
							s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`
						).trim();
						cporeLabels.push(sName);
					}
				}
			});
		}

		// Always union any uncovered LAS CPORE curve points so partial SCAL/RCA rows never hide LAS core
		const cporeRaw = wellData.curves['CPORE'] ?? wellData.curves['CORE_PORO'];
		if (cporeRaw && cporeRaw.length === deptAll.length) {
			for (const idx of indices) {
				if (coveredCporeIdx.has(idx)) continue;
				const d = deptAll[idx];
				const pRaw = Number(cporeRaw[idx]);
				const pVal =
					Number.isFinite(pRaw) && pRaw > 0
						? pRaw > 1.0
							? pRaw / 100.0
							: pRaw
						: null;
				if (Number.isFinite(d) && pVal !== null && pVal >= 0 && pVal <= 0.6) {
					cporeX.push(pVal);
					cporeY.push(d);
					cporeLabels.push('');
				}
			}
		}

		if (cporeX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CPORE',
				x: cporeX,
				y: cporeY.map(toDispDepth),
				xaxis: 'x4',
				text: cporeLabels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
				marker: {
					symbol: 'circle',
					color: '#0F172A',
					size: 6,
					line: { color: '#FFFFFF', width: 0.5 }
				},
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>CPORE: %{x:.3f} v/v%{text}<extra></extra>`
			});
		}

		// --- TRACK 4: Qv / Qvn & Qv core (linear, dynamic scale) ---
		// X-Axis: 'x5' (xaxis5)
		const isDwQvMode = (sp.qvMethod ?? 'cec') === 'dual_water';
		const qvLabel = isQvnMode ? 'Qvn' : isDwQvMode ? 'Qv (DW)' : 'Qv';
		const qvUnit = isQvnMode ? 'v/v' : 'meq/mL';
		const swbCurveForQv = wellData.curves['SWB'] ?? [];
		const salCurveForQv = wellData.curves['RW_SAL'] ?? [];
		const qvLogX: (number | null)[] = [];
		const qvLogY: number[] = [];
		for (const idx of indices) {
			const d = deptAll[idx];
			if (!Number.isFinite(d)) continue;
			const coal = isCoalIdx(idx);
			let qVal: number | null = null;
			if (!coal) {
				const rawQ = qvCurve[idx];
				if (Number.isFinite(rawQ)) {
					qVal = rawQ;
				} else if (isDwQvMode) {
					const pt = phitRaw[idx];
					const pe = phieRaw[idx];
					const swbVal = Number.isFinite(swbCurveForQv[idx])
						? swbCurveForQv[idx]
						: Number.isFinite(pt) && pt > 1e-4 && Number.isFinite(pe)
							? Math.max(0, Math.min(1, 1 - pe / pt))
							: Number.NaN;
					if (Number.isFinite(swbVal)) {
						const salVal = Number.isFinite(salCurveForQv[idx])
							? salCurveForQv[idx]
							: sp.waterSalinity;
						qVal = estimateQvFromSwb(swbVal, salVal);
					}
				} else {
					const phi = phitRaw[idx];
					const rawClay = Number.isFinite(vclay[idx]) ? vclay[idx] : getVshale(idx);
					if (Number.isFinite(phi) && phi > 0.02 && Number.isFinite(rawClay) && rawClay >= 0) {
						const vclayBulk = Math.max(0, Math.min(1, rawClay * Math.max(0, 1 - phi)));
						const phiSh = phiShByIdx.get(idx) ?? 0.15;
						const vclayWet = Math.min(1, vclayBulk / Math.max(0.2, 1 - Math.min(0.8, phiSh)));
						const rhoClay = Number.isFinite(sp.rhoDryClay) && sp.rhoDryClay > 0 ? sp.rhoDryClay : 2.71;
						const cecClay = Number.isFinite(sp.cecClay) && sp.cecClay >= 0 ? sp.cecClay : 0.1;
						qVal = isQvnMode
							? Math.min(1.0, (vclayWet * phiSh) / phi)
							: (vclayBulk * rhoClay * cecClay) / phi;
					}
				}
			}
			qvLogX.push(qVal !== null && Number.isFinite(qVal) && qVal >= 0 && qVal <= 5.0 ? qVal : null);
			qvLogY.push(d);
		}
		const qvLogFinite = finiteNums(qvLogX);
		if (qvLogFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: qvLabel,
				x: qvLogX,
				y: qvLogY.map(toDispDepth),
				xaxis: 'x5',
				line: { color: '#D97706', width: 1.5 },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>${qvLabel}: %{x:.3f} ${qvUnit}<extra></extra>`
			});
		}

		// Discrete Qv Core samples
		const qvCoreX: number[] = [];
		const qvCoreY: number[] = [];
		const qvCoreLabels: string[] = [];
		const coveredQvIdx = new Set<number>();
		if (wellData.coreSamples && wellData.coreSamples.length > 0) {
			const seenQv = new Set<string>();
			let sampleSeq = 1;
			wellData.coreSamples.forEach((s, idx) => {
				const origS = wellData.originalCoreSamples?.[idx];
				const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
				const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
				const sd = Number.isFinite(dCur) ? dCur : dRaw;
				if (!isSampleInActiveFilter(s, sd)) return;
				const qvRaw = Number(s.qv ?? s.QV ?? s.qv_core ?? s.QV_CORE);
				if (Number.isFinite(sd) && Number.isFinite(qvRaw) && qvRaw >= 0) {
					const { idx: nearIdx } = findNearestLogIndex(deptAll, sd, 0.5);
					if (nearIdx >= 0) coveredQvIdx.add(nearIdx);
					const key = `${sd.toFixed(3)}_${qvRaw.toFixed(4)}`;
					if (!seenQv.has(key)) {
						seenQv.add(key);
						qvCoreX.push(qvRaw);
						qvCoreY.push(sd);
						const sName = String(
							s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`
						).trim();
						qvCoreLabels.push(sName);
					}
				}
			});
		}

		const qvCoreRaw = wellData.curves['QV_CORE'];
		if (qvCoreRaw && qvCoreRaw.length === deptAll.length) {
			for (const idx of indices) {
				if (coveredQvIdx.has(idx)) continue;
				const d = deptAll[idx];
				const qvRaw = Number(qvCoreRaw[idx]);
				if (Number.isFinite(d) && Number.isFinite(qvRaw) && qvRaw >= 0) {
					qvCoreX.push(qvRaw);
					qvCoreY.push(d);
					qvCoreLabels.push('');
				}
			}
		}

		if (qvCoreX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'Qv Core',
				x: qvCoreX,
				y: qvCoreY.map(toDispDepth),
				xaxis: 'x5',
				text: qvCoreLabels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
				marker: {
					symbol: 'diamond',
					color: '#B45309',
					size: 6,
					line: { color: '#FFFFFF', width: 0.6 }
				},
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Qv Core: %{x:.3f} meq/mL%{text}<extra></extra>`
			});
		}

		// Discrete core m / n (cementation / saturation exponent) calibration points
		const collectCoreExponent = (
			keys: string[],
			lo: number,
			hi: number
		): { x: number[]; y: number[]; labels: string[] } => {
			const out = { x: [] as number[], y: [] as number[], labels: [] as string[] };
			if (!wellData.coreSamples || wellData.coreSamples.length === 0) return out;
			const seen = new Set<string>();
			let sampleSeq = 1;
			wellData.coreSamples.forEach((s: any, idx: number) => {
				const origS = wellData.originalCoreSamples?.[idx];
				const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
				const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
				const sd = Number.isFinite(dCur) ? dCur : dRaw;
				if (!isSampleInActiveFilter(s, sd)) return;
				let raw = NaN;
				for (const k of keys) {
					const v = s[k];
					if (v !== null && v !== undefined && String(v).trim() !== '') {
						raw = Number(v);
						break;
					}
				}
				if (!Number.isFinite(sd) || !Number.isFinite(raw) || raw < lo || raw > hi) return;
				const key = `${sd.toFixed(3)}_${raw.toFixed(4)}`;
				if (seen.has(key)) return;
				seen.add(key);
				out.x.push(raw);
				out.y.push(sd);
				out.labels.push(String(s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`).trim());
			});
			return out;
		};
		const mCore = collectCoreExponent(
			[
				'm',
				'M',
				'm_core',
				'M_CORE',
				'core_m',
				'CORE_M',
				'cementation',
				'cementation_factor',
				'cementation_exponent',
				'cement_exp',
				'm_exp',
				'm_exponent'
			],
			0.5,
			6
		);
		const nCore = collectCoreExponent(
			[
				'n',
				'N',
				'n_core',
				'N_CORE',
				'core_n',
				'CORE_N',
				'saturation_exponent',
				'sat_exponent',
				'sat_exp',
				'n_exp',
				'n_exponent'
			],
			0.5,
			8
		);

		if (mCore.x.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'm Core',
				x: mCore.x,
				y: mCore.y.map(toDispDepth),
				xaxis: 'x3',
				text: mCore.labels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
				marker: {
					symbol: 'diamond',
					color: '#0369A1',
					size: 7,
					line: { color: '#FFFFFF', width: 0.6 }
				},
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>m Core: %{x:.2f}%{text}<extra></extra>`
			});
		}

		// --- n track: Archie / per-zone saturation exponent (N_CALC or scalar) & core n ---
		// X-Axis: 'x7' (xaxis7)
		const nCalcCurve = wellData.curves['N_CALC'] ?? [];
		const nArchie = Number.isFinite(sp.n) && sp.n > 0 ? sp.n : 2.0;
		const nLogX: (number | null)[] = [];
		const nLogY: number[] = [];
		let nHasCurve = false;
		for (const idx of indices) {
			const d = deptAll[idx];
			if (!Number.isFinite(d)) continue;
			const nCurveVal = nCalcCurve[idx];
			if (Number.isFinite(nCurveVal) && nCurveVal > 0) {
				nHasCurve = true;
				nLogX.push(isCoalIdx(idx) ? null : nCurveVal);
			} else {
				nLogX.push(isCoalIdx(idx) ? null : nArchie);
			}
			nLogY.push(d);
		}
		const nLogFinite = finiteNums(nLogX);
		if (nLogFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: nHasCurve ? 'n (Zone / Calc)' : 'n (Archie)',
				x: nLogX,
				y: nLogY.map(toDispDepth),
				xaxis: 'x7',
				line: { color: nHasCurve ? '#7C3AED' : '#64748B', width: nHasCurve ? 1.5 : 1.2, dash: nHasCurve ? 'solid' : 'dot' },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>n: %{x:.2f}<extra></extra>`
			});
		}
		if (nCore.x.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'n Core',
				x: nCore.x,
				y: nCore.y.map(toDispDepth),
				xaxis: 'x7',
				text: nCore.labels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
				marker: {
					symbol: 'diamond',
					color: '#BE123C',
					size: 7,
					line: { color: '#FFFFFF', width: 0.6 }
				},
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>n Core: %{x:.2f}%{text}<extra></extra>`
			});
		}

		// --- TRACK 5: VSHALE ---
		// X-Axis: 'x6' (xaxis6)
		const vshX: (number | null)[] = [];
		const vshY: number[] = [];
		const vshIndices: number[] = [];
		for (const idx of indices) {
			const depth = deptAll[idx];
			if (!Number.isFinite(depth)) continue;
			const coal = isCoalIdx(idx);
			const vsh = getVshale(idx);
			vshX.push(!coal && Number.isFinite(vsh) && vsh >= 0 && vsh <= 1 ? vsh : null);
			vshY.push(toDispDepth(depth));
			vshIndices.push(idx);
		}

		traces.push({
			type: 'scatter',
			mode: 'lines',
			name: vshKey,
			x: vshX,
			y: vshY,
			xaxis: 'x6',
			customdata: vshIndices,
			line: { color: '#16A34A', width: 1.5 },
			fill: 'tozerox',
			fillcolor: 'rgba(22, 163, 74, 0.16)',
			hovertemplate: `${vshKey}: %{x:.3f} v/v<br>Depth: %{y:.2f} ${dUnit}<extra></extra>`
		});

		// --- TRACK 6: Sw Comparison ---
		// X-Axis: 'x2' (xaxis2)
		// Supports comparing models on their native basis, or aligned on a common Total (SWT)
		// or Effective (SWE) basis so models are directly comparable without Swb offset.
		const basisMode = swCompBasisMode;
		const models =
			basisMode === 'total'
				? ([
						{ key: 'SWT_ARCHIE', label: 'Archie (SWT)', short: 'Archie', color: '#64748B', method: 'archie', derivedFromSwt: false },
						{ key: 'SWT_WAXMAN', label: 'Waxman-Smits (SWT)', short: 'WS', color: '#2563EB', method: 'waxman_smits', derivedFromSwt: false },
						{ key: 'SWT_SIMANDOUX', label: 'Simandoux (SWT)', short: 'Sim', color: '#D97706', method: 'simandoux', derivedFromSwt: false },
						{ key: 'SWT_INDONESIAN', label: 'Indonesian (SWT)', short: 'Indon', color: '#059669', method: 'indonesian', derivedFromSwt: false },
						{ key: 'SWT_DUAL_WATER', label: 'Dual Water (SWT)', short: 'DW', color: '#7C3AED', method: 'dual_water', derivedFromSwt: false }
					] as const)
				: basisMode === 'effective'
					? ([
							{ key: 'SWE_ARCHIE', label: 'Archie (SWE)', short: 'Archie', color: '#64748B', method: 'archie', derivedFromSwt: true },
							{ key: 'SWE_WAXMAN', label: 'Waxman-Smits (SWE)', short: 'WS', color: '#2563EB', method: 'waxman_smits', derivedFromSwt: true },
							{ key: 'SWE_SIMANDOUX', label: 'Simandoux (SWE)', short: 'Sim', color: '#D97706', method: 'simandoux', derivedFromSwt: false },
							{ key: 'SWE_INDONESIAN', label: 'Indonesian (SWE)', short: 'Indon', color: '#059669', method: 'indonesian', derivedFromSwt: false },
							{ key: 'SWE_DUAL_WATER', label: 'Dual Water (SWE)', short: 'DW', color: '#7C3AED', method: 'dual_water', derivedFromSwt: true }
						] as const)
					: ([
							{ key: 'SWT_ARCHIE', label: 'Archie (SWT)', short: 'Archie(t)', color: '#64748B', method: 'archie', derivedFromSwt: false },
							{ key: 'SWT_WAXMAN', label: 'Waxman-Smits (SWT)', short: 'WS(t)', color: '#2563EB', method: 'waxman_smits', derivedFromSwt: false },
							{ key: 'SWE_SIMANDOUX', label: 'Simandoux (SWE)', short: 'Sim(e)', color: '#D97706', method: 'simandoux', derivedFromSwt: false },
							{ key: 'SWE_INDONESIAN', label: 'Indonesian (SWE)', short: 'Indon(e)', color: '#059669', method: 'indonesian', derivedFromSwt: false },
							{ key: 'SWT_DUAL_WATER', label: 'Dual Water (SWT)', short: 'DW(t)', color: '#7C3AED', method: 'dual_water', derivedFromSwt: false }
						] as const);

		// Clay-bound water floor Swb (prefer backend SWB curve, fallback to 1 - PHIE / PHIT)
		const swbCurve = wellData.curves['SWB'] ?? [];
		const swbX: (number | null)[] = [];
		const swbY: number[] = [];
		if (basisMode !== 'effective') {
			for (const idx of indices) {
				const d = deptAll[idx];
				if (!Number.isFinite(d)) continue;
				const coal = isCoalIdx(idx);
				const savedSwb = swbCurve[idx];
				const pt = phitRaw[idx];
				const pe = phieRaw[idx];
				if (!coal && Number.isFinite(savedSwb) && savedSwb >= 0 && savedSwb <= 1) {
					swbX.push(savedSwb);
				} else if (
					!coal &&
					Number.isFinite(pt) &&
					pt > 1e-4 &&
					Number.isFinite(pe) &&
					pe >= 0
				) {
					swbX.push(Math.max(0, Math.min(1, 1 - pe / pt)));
				} else {
					swbX.push(null);
				}
				swbY.push(toDispDepth(d));
			}
		}
		const swbFinite = finiteNums(swbX);
		if (swbFinite.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: 'Swb',
				x: swbX,
				y: swbY,
				xaxis: 'x2',
				line: { color: '#94A3B8', width: 1.1, dash: 'dot' },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>Swb (bound): %{x:.3f} v/v<extra></extra>`
			});
		}

		for (const model of models) {
			const modelSw = wellData.curves[model.key] ?? [];
			const xs: (number | null)[] = [];
			const ys: number[] = [];
			const customIdx: number[] = [];
			const vshAtDepth: (number | null)[] = [];
			for (const idx of indices) {
				const depth = deptAll[idx];
				if (!Number.isFinite(depth)) continue;
				const coal = isCoalIdx(idx);
				const vsh = getVshale(idx);
				const modelValue = modelSw[idx];
				// In All SWE mode, SWT->SWE conversion SWE = (SWT - Swb)/(1 - Swb) has
				// error gain PHIT/PHIE = 1/(1 - Swb) and becomes singular in non-reservoir
				// shales (low PHIE, high Swb, or high Vsh), causing rail-to-rail 0<->1 spikes.
				let singularSwe = false;
				if (basisMode === 'effective' && model.derivedFromSwt) {
					const pt = phitRaw[idx];
					const pe = phieRaw[idx];
					const swbLocal =
						Number.isFinite(pt) && pt > 1e-4 && Number.isFinite(pe) && pe >= 0
							? Math.max(0, Math.min(1, 1 - pe / pt))
							: Number.isFinite(swbCurve[idx])
								? swbCurve[idx]
								: 0;
					if (
						(Number.isFinite(pe) && pe < 0.015) ||
						swbLocal > 0.75 ||
						(Number.isFinite(vsh) && vsh > 0.75)
					) {
						singularSwe = true;
					}
				}
				xs.push(
					!coal &&
						!singularSwe &&
						Number.isFinite(modelValue) &&
						modelValue >= 0 &&
						modelValue <= 1
						? modelValue
						: null
				);
				ys.push(toDispDepth(depth));
				customIdx.push(idx);
				vshAtDepth.push(!coal && Number.isFinite(vsh) && vsh >= 0 && vsh <= 1 ? vsh : null);
			}
			const isSelected = workbench.saturationParams.method === model.method;
			traces.push({
				type: 'scatter',
				mode: 'lines',
				name: model.label,
				x: xs,
				y: ys,
				xaxis: 'x2',
				customdata: customIdx,
				text: vshAtDepth,
				opacity: isSelected ? 1.0 : 0.72,
				line: { color: model.color, width: isSelected ? 2.2 : 1.2 },
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>${model.label}: %{x:.3f}<br>${vshKey}: %{text:.3f}<extra></extra>`
			});
		}

		// Core water saturation (CSW / Dean-Stark) markers if available
		const cswX: number[] = [];
		const cswY: number[] = [];
		const cswLabels: string[] = [];
		const coveredCswIdx = new Set<number>();
		if (wellData.coreSamples && wellData.coreSamples.length > 0) {
			const seenCsw = new Set<string>();
			let sampleSeq = 1;
			wellData.coreSamples.forEach((s, idx) => {
				const origS = wellData.originalCoreSamples?.[idx];
				const dCur = Number(s.depth ?? s.DEPTH ?? origS?.depth);
				const dRaw = Number(s.raw_depth ?? origS?.raw_depth ?? dCur);
				const sd = Number.isFinite(dCur) ? dCur : dRaw;
				if (!isSampleInActiveFilter(s, sd)) return;
				const swRaw = Number(s.sw ?? s.SW ?? s.csw ?? s.CSW ?? s.sw_core ?? s.SW_CORE);
				const swVal =
					Number.isFinite(swRaw) && swRaw >= 0
						? swRaw > 1.0
							? swRaw / 100.0
							: swRaw
						: null;
				if (swVal !== null && swVal >= 0 && swVal <= 1.0) {
					const { idx: nearIdx } = findNearestLogIndex(deptAll, sd, 0.5);
					if (nearIdx >= 0) coveredCswIdx.add(nearIdx);
					const key = `${sd.toFixed(3)}_${swVal.toFixed(4)}`;
					if (!seenCsw.has(key)) {
						seenCsw.add(key);
						cswX.push(swVal);
						cswY.push(sd);
						const sName = String(
							s.sample_name ?? s.SAMPLE ?? `Plug #${sampleSeq++}`
						).trim();
						cswLabels.push(sName);
					}
				}
			});
		}
		const cswRaw = wellData.curves['CSW'] ?? wellData.curves['SW_CORE'];
		if (cswRaw && cswRaw.length === deptAll.length) {
			for (const idx of indices) {
				if (coveredCswIdx.has(idx)) continue;
				const d = deptAll[idx];
				const swRaw = Number(cswRaw[idx]);
				const swVal =
					Number.isFinite(swRaw) && swRaw >= 0
						? swRaw > 1.0
							? swRaw / 100.0
							: swRaw
						: null;
				if (Number.isFinite(d) && swVal !== null && swVal >= 0 && swVal <= 1.0) {
					cswX.push(swVal);
					cswY.push(d);
					cswLabels.push('');
				}
			}
		}
		if (cswX.length > 0) {
			traces.push({
				type: 'scatter',
				mode: 'markers',
				name: 'CSW (Core)',
				x: cswX,
				y: cswY.map(toDispDepth),
				xaxis: 'x2',
				text: cswLabels.map((lbl) => (lbl ? `<br>${lbl}` : '')),
				marker: {
					symbol: 'circle',
					color: '#0F172A',
					size: 6,
					line: { color: '#FFFFFF', width: 0.6 }
				},
				hovertemplate: `Depth: %{y:.2f} ${dUnit}<br>CSW: %{x:.3f} v/v%{text}<extra></extra>`
			});
		}

		baseLayout.dragmode = 'pan';
		const baseX = { ...baseLayout.xaxis };
		// Track 1: Rw, Rwb, Rt & Ro (decade-snapped dynamic log scale with minor gridlines)
		const minRwVal = rwFinite.length > 0 ? Math.min(...rwFinite) : 0.05;
		const minRwbVal = rwbFinite.length > 0 ? Math.min(...rwbFinite) : minRwVal;
		const minRtVal = rtFinite.length > 0 ? Math.min(...rtFinite) : 0.2;
		const minResVal = Math.min(minRwVal, minRwbVal, minRtVal, 0.02);
		const xMinLog = Math.min(-2, Math.floor(Math.log10(Math.max(1e-4, minResVal))));
		const p98Rt =
			rtFinite.length >= 20
				? percentile(rtFinite, 0.98)
				: rtFinite.length > 0
					? Math.max(...rtFinite)
					: 10;
		const maxRwVal = rwFinite.length > 0 ? Math.max(...rwFinite) : 0.1;
		const refMaxRes = Math.max(p98Rt, maxRwVal, 10);
		const xMaxLog =
			refMaxRes > 1000
				? Math.log10(2000)
				: Math.max(1, Math.min(3, Math.ceil(Math.log10(refMaxRes))));
		const formatLogTick = (logExp: number): string => {
			const v = Math.pow(10, logExp);
			if (v >= 1000) return String(Math.round(v));
			if (v >= 1) return String(Number(v.toFixed(1)));
			return String(Number(v.toFixed(4)));
		};

		baseLayout.xaxis = {
			...baseX,
			domain: SW_COMP_DOMAINS.res,
			title: undefined,
			automargin: false,
			type: 'log',
			range: [xMinLog, xMaxLog],
			dtick: 1,
			minor: {
				dtick: 'D1',
				showgrid: true,
				gridcolor: '#F1F5F9',
				gridwidth: 1
			},
			anchor: 'y',
			fixedrange: true
		};

		// Track 2: m & m* (dynamic data-driven linear scale)
		const allMVals = [...mFinite, ...mStarFinite, ...mCore.x];
		const [mRangeMin, mRangeMax] = exponentAxisRange(allMVals, [1.5, 2.5]);
		baseLayout.xaxis3 = {
			...baseX,
			domain: SW_COMP_DOMAINS.m,
			title: undefined,
			automargin: false,
			type: 'linear',
			range: [mRangeMin, mRangeMax],
			anchor: 'y',
			fixedrange: true
		};
		// Track n: saturation exponent (Archie scalar & core n), dynamic linear scale
		const allNVals = [...nLogFinite, ...nCore.x];
		const [nRangeMin, nRangeMax] = exponentAxisRange(allNVals, [1.5, 2.5]);
		baseLayout.xaxis7 = {
			...baseX,
			domain: SW_COMP_DOMAINS.n,
			title: undefined,
			automargin: false,
			type: 'linear',
			range: [nRangeMin, nRangeMax],
			anchor: 'y',
			fixedrange: true
		};
		// Track 3: Porosity — PHIT, PHIE, PHIT_SH & CPORE (linear 0 -> 0.5 matching center pane)
		baseLayout.xaxis4 = {
			...baseX,
			domain: SW_COMP_DOMAINS.poro,
			title: undefined,
			automargin: false,
			type: 'linear',
			range: [POROSITY_TRACK_RANGE[0], POROSITY_TRACK_RANGE[1]],
			anchor: 'y',
			fixedrange: true
		};
		// Track 4: Qv / Qvn & Qv Core (dynamic linear scale)
		const allQvVals = [...qvLogFinite, ...qvCoreX].filter((v) => Number.isFinite(v));
		const qvP98 =
			allQvVals.length >= 20
				? percentile(allQvVals, 0.98)
				: allQvVals.length > 0
					? Math.max(...allQvVals)
					: 1.0;
		const qvCap = isQvnMode ? 2.0 : 3.0;
		const qvStep = qvP98 <= 0.6 ? 0.1 : 0.25;
		const qvUpper = Math.max(
			0.5,
			Math.min(qvCap, Math.ceil((qvP98 * 1.15) / qvStep) * qvStep)
		);
		baseLayout.xaxis5 = {
			...baseX,
			domain: SW_COMP_DOMAINS.qv,
			title: undefined,
			automargin: false,
			type: 'linear',
			range: [0, qvUpper],
			anchor: 'y',
			fixedrange: true
		};
		// Track 5: VSHALE (linear)
		baseLayout.xaxis6 = {
			...baseX,
			domain: SW_COMP_DOMAINS.vsh,
			title: undefined,
			automargin: false,
			type: 'linear',
			range: [0, 1],
			anchor: 'y',
			fixedrange: true
		};
		// Track 6: Sw comparison (linear reversed)
		baseLayout.xaxis2 = {
			...baseX,
			domain: SW_COMP_DOMAINS.sw,
			title: undefined,
			automargin: false,
			type: 'linear',
			range: [1, 0],
			anchor: 'y',
			fixedrange: true
		};

		// Reference lines: Rsh (for Simandoux/Indonesian) & Sw pay cutoff
		const swShapes: any[] = [];
		const swAnnotations: any[] = [];
		if (
			(sp.method === 'simandoux' || sp.method === 'indonesian') &&
			Number.isFinite(sp.rsh) &&
			sp.rsh > 0 &&
			sp.rsh >= Math.pow(10, xMinLog) &&
			sp.rsh <= Math.pow(10, xMaxLog)
		) {
			swShapes.push({
				type: 'line',
				xref: 'x',
				yref: 'paper',
				x0: sp.rsh,
				x1: sp.rsh,
				y0: 0,
				y1: 1,
				line: { color: '#64748B', width: 1, dash: 'dashdot' }
			});
			swAnnotations.push({
				xref: 'x',
				yref: 'paper',
				x: Math.log10(sp.rsh),
				y: 0.995,
				text: `Rsh=${sp.rsh.toFixed(1)}`,
				showarrow: false,
				xanchor: Math.log10(sp.rsh) > 0.5 * (xMinLog + xMaxLog) ? 'right' : 'left',
				yanchor: 'top',
				font: { family: 'Inter', size: 8.5, color: '#475569' },
				bgcolor: 'rgba(255,255,255,0.8)'
			});
		}
		if (Number.isFinite(sp.swPayCutoff) && sp.swPayCutoff > 0 && sp.swPayCutoff < 1) {
			swShapes.push({
				type: 'line',
				xref: 'x2',
				yref: 'paper',
				x0: sp.swPayCutoff,
				x1: sp.swPayCutoff,
				y0: 0,
				y1: 1,
				line: { color: '#DC2626', width: 1, dash: 'dot' }
			});
			swAnnotations.push({
				xref: 'x2',
				yref: 'paper',
				x: sp.swPayCutoff,
				y: 0.995,
				text: `Sw=${sp.swPayCutoff.toFixed(2)}`,
				showarrow: false,
				// Track 6 is reversed [1, 0], so values >= 0.5 sit on the left half -> anchor left to keep text inside Track 6
				xanchor: sp.swPayCutoff >= 0.5 ? 'left' : 'right',
				yanchor: 'top',
				font: { family: 'Inter', size: 8.5, color: '#B91C1C' },
				bgcolor: 'rgba(255,255,255,0.8)'
			});
		}
		if (swShapes.length > 0) baseLayout.shapes = swShapes;
		if (swAnnotations.length > 0) baseLayout.annotations = swAnnotations;

		// Build per-track header metadata aligned to the 6 domains
		const mTraceName = isContinuousM
			? isEmpiricalMModel(sp.continuousMModel)
				? `m (${EMPIRICAL_M_MODELS[sp.continuousMModel].shortLabel} continuous)`
				: 'm (Calibrated continuous)'
			: 'm (Archie)';
		const mShortLabel = isContinuousM
			? isEmpiricalMModel(sp.continuousMModel)
				? `m (${EMPIRICAL_M_MODELS[sp.continuousMModel].shortLabel})`
				: 'm (Cal)'
			: 'm';
		const headerTracks: SwCompHeaderTrack[] = [
			{
				key: 'res',
				title: 'Resistivity (Ω·m)',
				leftLabel: formatLogTick(xMinLog),
				rightLabel: formatLogTick(xMaxLog),
				domain: SW_COMP_DOMAINS.res,
				items: [
					...(rtFinite.length > 0
						? [{ traceName: 'Rt', label: 'Rt', title: 'True formation resistivity (Rt)', color: '#DC2626', kind: 'solid' as const }]
						: []),
					...(roFinite.length > 0
						? [{ traceName: 'Ro', label: 'Ro', title: '100% water-bearing resistivity (a·Rw / Φ^m)', color: '#0891B2', kind: 'dotted' as const }]
						: []),
					...(rwFinite.length > 0
						? [{ traceName: 'Rw', label: 'Rw', title: 'Formation water resistivity (Rw)', color: '#2563EB', kind: 'dashed' as const }]
						: []),
					...(rwbFinite.length > 0
						? [{ traceName: 'Rwb', label: 'Rwb', title: 'Dual Water clay-bound water resistivity (Rwb)', color: '#7C3AED', kind: 'dashed' as const }]
						: [])
				]
			},
			{
				key: 'm',
				title: 'm & m*',
				leftLabel: String(mRangeMin),
				rightLabel: String(mRangeMax),
				domain: SW_COMP_DOMAINS.m,
				items: [
					...(mFinite.length > 0
						? [{
								traceName: mTraceName,
								label: mShortLabel,
								title: mTraceName,
								color: isContinuousM ? '#0284C7' : '#64748B',
								kind: isContinuousM ? ('solid' as const) : ('dotted' as const)
							}]
						: []),
					...(mStarFinite.length > 0
						? [{ traceName: 'm* (WS)', label: 'm*', title: 'Waxman-Smits intrinsic cementation exponent (m*)', color: '#7C3AED', kind: 'solid' as const }]
						: []),
					...(mCore.x.length > 0
						? [{ traceName: 'm Core', label: 'Core', title: 'Core cementation exponent m measurements', color: '#0369A1', kind: 'diamond' as const }]
						: [])
				]
			},
			{
				key: 'n',
				title: 'n',
				leftLabel: String(nRangeMin),
				rightLabel: String(nRangeMax),
				domain: SW_COMP_DOMAINS.n,
				items: [
					...(nLogFinite.length > 0
						? [{ traceName: 'n (Archie)', label: 'n', title: 'Saturation exponent n (from saturation parameters)', color: '#64748B', kind: 'dotted' as const }]
						: []),
					...(nCore.x.length > 0
						? [{ traceName: 'n Core', label: 'Core', title: 'Core saturation exponent n measurements', color: '#BE123C', kind: 'diamond' as const }]
						: [])
				]
			},
			{
				key: 'poro',
				title: 'Porosity (v/v)',
				leftLabel: String(POROSITY_TRACK_RANGE[0]),
				rightLabel: String(POROSITY_TRACK_RANGE[1]),
				domain: SW_COMP_DOMAINS.poro,
				items: [
					...(phitFinite.length > 0
						? [{ traceName: 'PHIT', label: 'PHIT', title: 'Total porosity (PHIT)', color: '#0284C7', kind: 'solid' as const }]
						: []),
					...(phieFinite.length > 0
						? [{ traceName: 'PHIE', label: 'PHIE', title: 'Effective porosity (PHIE)', color: PETRO_COLORS.phie, kind: 'dotted' as const }]
						: []),
					...(phitShFinite.length > 0
						? [{ traceName: 'PHIT_SH', label: 'PHIT_SH', title: 'Log-derived shale porosity (PHIT_SH)', color: PETRO_COLORS.shaleStroke, kind: 'dashed' as const }]
						: []),
					...(cporeX.length > 0
						? [{ traceName: 'CPORE', label: 'CPORE', title: 'Core porosity plugs (CPORE)', color: '#0F172A', kind: 'marker' as const }]
						: [])
				]
			},
			{
				key: 'qv',
				title: `${qvLabel} (${qvUnit})`,
				leftLabel: '0',
				rightLabel: String(Number(qvUpper.toFixed(2))),
				domain: SW_COMP_DOMAINS.qv,
				items: [
					...(qvLogFinite.length > 0
						? [{ traceName: qvLabel, label: qvLabel, title: isQvnMode ? 'Normalized clay counterion concentration (Qvn)' : 'Cation exchange capacity per unit pore volume (Qv)', color: '#D97706', kind: 'solid' as const }]
						: []),
					...(qvCoreX.length > 0
						? [{ traceName: 'Qv Core', label: 'Core', title: 'Core Qv measurements', color: '#B45309', kind: 'diamond' as const }]
						: [])
				]
			},
			{
				key: 'vsh',
				title: `${vshKey} (v/v)`,
				leftLabel: '0',
				rightLabel: '1',
				domain: SW_COMP_DOMAINS.vsh,
				items: [
					{ traceName: vshKey, label: vshKey, title: 'Shale volume (v/v)', color: '#16A34A', kind: 'fill' as const }
				]
			},
			{
				key: 'sw',
				title:
					basisMode === 'total'
						? 'Swt (v/v)'
						: basisMode === 'effective'
							? 'Swe (v/v)'
							: 'Sw (v/v)',
				leftLabel: '1',
				rightLabel: '0',
				reversed: true,
				domain: SW_COMP_DOMAINS.sw,
				items: [
					...models.map((m) => ({
						traceName: m.label,
						label: m.short,
						title: `${m.label}${workbench.saturationParams.method === m.method ? ' (Active)' : ''}`,
						color: m.color,
						kind: 'solid' as const,
						emphasized: workbench.saturationParams.method === m.method
					})),
					...(swbFinite.length > 0
						? [{ traceName: 'Swb', label: 'Swb', title: 'Clay-bound water saturation floor (1 − PHIE/PHIT)', color: '#94A3B8', kind: 'dotted' as const }]
						: []),
					...(cswX.length > 0
						? [{ traceName: 'CSW (Core)', label: 'CSW', title: 'Core water saturation (CSW)', color: '#0F172A', kind: 'marker' as const }]
						: [])
				]
			}
		];

		// Apply any user-toggled curve visibility from the per-track headers
		for (const t of traces) {
			if (t?.name && swCompHiddenTraces[t.name]) {
				t.visible = 'legendonly';
			}
		}

		// Native Plotly legend disabled — per-track HTML headers sit directly above each track
		baseLayout.showlegend = false;
		baseLayout.margin = { l: SW_COMP_MARGIN_L, r: SW_COMP_MARGIN_R, t: 6, b: 24 };
		baseLayout.yaxis.autorange = 'reversed';
		baseLayout.yaxis.automargin = false;
		baseLayout.yaxis.title = { text: `Depth (${dUnit})`, standoff: 6 };
		baseLayout.yaxis.fixedrange = false;
		baseLayout.uirevision = `sw-comp-${workbench.projectId}-${workbench.wellId}-${dUnit}-${workbench.selectedZones.join(',')}-${workbench.depthFilter?.min ?? ''}_${workbench.depthFilter?.max ?? ''}`;
		return { traces, layout: baseLayout, swCompHeaderTracks: headerTracks };
	}

	return null;
}
