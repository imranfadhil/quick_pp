<script lang="ts">
	import { onMount } from 'svelte';
	import { api } from '$lib/api/client';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import {
		projectData,
		type CloudCoVariable,
		type CloudEstimatorType,
		type CloudVariogramModel,
		type DrtVshCurve,
		type LogPoroCurve,
		type PermTransformEquationType,
		type PermTransformExtraPredictor,
		type PermTransformFitEntry,
		type PermTransformFitScope,
		type PermTransformPlotView,
		type PermTransformSavedFit,
		type PhiKDataSource
	} from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { fmtNum } from '$lib/utils/formatters';
	import {
		computeAgreementStats,
		gradeR2Parity,
		metricCardToneClass,
		metricToneClass
	} from '$lib/utils/coreParityMetrics';
	import {
		evalPermTransformEquation,
		formatPermFormulaBadge,
		getFitExtraCoeffs,
		hasPhysicalSignWarning,
		PERM_EXTRA_PREDICTOR_ORDER,
		PERM_PREDICTOR_SHORT_LABEL
	} from '$lib/utils/permTransform';
	import { getRockTypeColor } from '$lib/utils/petrophysicsColors';

	// Manual-edit flag lives in shared project state so it is saved/restored with project parameters

	function formatInputCoeffA(a: number, eqType: PermTransformEquationType): number {
		if (!Number.isFinite(a)) return eqType === 'semilog_exp' ? 0.05 : 100;
		if (Math.abs(a) >= 100) return Number(a.toFixed(1));
		if (Math.abs(a) >= 1) return Number(a.toFixed(3));
		return Number(a.toPrecision(4));
	}

	function coeffAStep(a: number, eqType: PermTransformEquationType): number {
		if (eqType === 'semilog_exp') {
			if (Math.abs(a) >= 1) return 0.05;
			if (Math.abs(a) >= 0.01) return 0.001;
			return 0.0001;
		}
		if (Math.abs(a) >= 1000) return 100;
		if (Math.abs(a) >= 10) return 1;
		return 0.05;
	}

	function computeLogMetrics(
		phitVals: number[],
		permVals: number[],
		aVal: number,
		bVal: number,
		eqType: PermTransformEquationType,
		extraPreds: readonly PermTransformExtraPredictor[] = [],
		extraCoeffs: Record<string, number> = {},
		extraSeries: Partial<Record<PermTransformExtraPredictor, (number | null)[]>> = {}
	): {
		r2: number | null;
		r2_adj: number | null;
		ccc: number | null;
		rmse: number | null;
		count: number;
	} {
		const logTrue: number[] = [];
		const logPred: number[] = [];
		for (let i = 0; i < phitVals.length; i++) {
			const p = phitVals[i];
			const k = permVals[i];
			if (!Number.isFinite(p) || p <= 0 || !Number.isFinite(k) || k <= 0) continue;
			const rowExtra: Partial<Record<PermTransformExtraPredictor, number | null>> = {};
			let extraOk = true;
			for (const ep of extraPreds) {
				const v = extraSeries[ep]?.[i] ?? null;
				if (v === null || v === undefined || !Number.isFinite(v)) {
					extraOk = false;
					break;
				}
				if ((ep === 'SWIRR' || ep === 'DT') && v <= 0) {
					extraOk = false;
					break;
				}
				rowExtra[ep] = v;
			}
			if (!extraOk) continue;
			const predRaw = evalPermTransformEquation(
				p,
				aVal,
				bVal,
				eqType,
				extraPreds,
				extraCoeffs,
				rowExtra
			);
			if (predRaw === null || !Number.isFinite(predRaw)) continue;
			const pred = Math.max(1e-6, predRaw);
			logTrue.push(Math.log10(Math.max(1e-6, k)));
			logPred.push(Math.log10(pred));
		}
		const count = logTrue.length;
		if (count < 2) {
			return { r2: null, r2_adj: null, ccc: null, rmse: null, count };
		}
		const meanTrue = logTrue.reduce((acc, v) => acc + v, 0) / count;
		let ssRes = 0;
		let ssTot = 0;
		for (let i = 0; i < count; i++) {
			ssRes += Math.pow(logTrue[i] - logPred[i], 2);
			ssTot += Math.pow(logTrue[i] - meanTrue, 2);
		}
		const r2Raw = ssTot > 1e-12 ? 1.0 - ssRes / ssTot : 0.0;
		const r2 = Number(r2Raw.toFixed(4));
		const nPred = 1 + extraPreds.length;
		const r2_adj =
			count > nPred + 1 && ssTot > 1e-12
				? Number((1.0 - (1.0 - r2Raw) * ((count - 1) / (count - nPred - 1))).toFixed(4))
				: r2;
		const ag = computeAgreementStats(logTrue, logPred);
		const rmse = Number(Math.sqrt(ssRes / count).toFixed(4));
		return { r2, r2_adj, ccc: ag.ccc, rmse, count };
	}

	function syncActiveWellPermCurves(
		wnArr: string[],
		dArr: number[],
		ptArr: (number | null)[],
		p10Arr?: (number | null)[] | null,
		p50Arr?: (number | null)[] | null,
		p90Arr?: (number | null)[] | null
	) {
		const activeWell = workbench.wellId;
		if (!activeWell) return;
		const isWellRequested =
			projectData.selectedWellNames.length === 0 ||
			projectData.selectedWellNames.length >= projectData.wells.length ||
			projectData.selectedWellNames.includes(activeWell);

		const idxByDepthKey = new Map<number, number>();
		const wDepths: number[] = [];
		const wPt: (number | null)[] = [];
		const wP10: (number | null)[] = [];
		const wP50: (number | null)[] = [];
		const wP90: (number | null)[] = [];
		const hasCloud = Boolean(p10Arr && p50Arr && p90Arr);

		for (let i = 0; i < wnArr.length; i++) {
			if (wnArr[i] !== activeWell) continue;
			const dVal = Number(dArr[i]);
			if (Number.isFinite(dVal)) {
				idxByDepthKey.set(Math.round(dVal * 10000), i);
			}
			wDepths.push(dArr[i]);
			wPt.push(ptArr[i] ?? null);
			if (hasCloud) {
				wP10.push(p10Arr?.[i] ?? null);
				wP50.push(p50Arr?.[i] ?? null);
				wP90.push(p90Arr?.[i] ?? null);
			}
		}

		if (!isWellRequested && wDepths.length === 0) return;

		const baseDept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		if (baseDept.length > 0) {
			const fullDepths: (number | null)[] = [];
			const fullPt: (number | null)[] = [];
			const fullP10: (number | null)[] = [];
			const fullP50: (number | null)[] = [];
			const fullP90: (number | null)[] = [];
			for (let i = 0; i < baseDept.length; i++) {
				const d = baseDept[i];
				fullDepths.push(Number.isFinite(d) ? d : null);
				const hitIdx = Number.isFinite(d)
					? idxByDepthKey.get(Math.round(Number(d) * 10000))
					: undefined;
				fullPt.push(hitIdx !== undefined ? (ptArr[hitIdx] ?? null) : null);
				if (hasCloud) {
					fullP10.push(hitIdx !== undefined ? (p10Arr?.[hitIdx] ?? null) : null);
					fullP50.push(hitIdx !== undefined ? (p50Arr?.[hitIdx] ?? null) : null);
					fullP90.push(hitIdx !== undefined ? (p90Arr?.[hitIdx] ?? null) : null);
				}
			}
			const merged: Record<string, (number | null)[]> = {
				DEPTH: fullDepths,
				PERM_TRANS: fullPt
			};
			if (hasCloud) {
				merged.PERM_CLOUD_P10 = fullP10;
				merged.PERM_CLOUD_P50 = fullP50;
				merged.PERM_CLOUD_P90 = fullP90;
			}
			wellData.mergeComputedCurves(merged);
			return;
		}

		if (wDepths.length > 0) {
			const merged: Record<string, (number | null)[]> = {
				DEPTH: wDepths,
				PERM_TRANS: wPt
			};
			if (hasCloud && wP50.length === wDepths.length) {
				merged.PERM_CLOUD_P10 = wP10;
				merged.PERM_CLOUD_P50 = wP50;
				merged.PERM_CLOUD_P90 = wP90;
			}
			wellData.mergeComputedCurves(merged);
		}
	}

	function recomputeR2AndActiveWellPreview(
		targetKey: string,
		aVal: number,
		bVal: number,
		extraCoeffsInput?: Record<string, number>
	) {
		const res = projectData.permTransformResult;
		if (!res) return;

		const eqType: PermTransformEquationType =
			res.equation_type ?? projectData.permTransformEquationType ?? 'power_law';
		const fitScope: PermTransformFitScope =
			res.fit_scope ?? projectData.permTransformFitScope ?? 'per_rt';
		const activeExtraPreds: PermTransformExtraPredictor[] =
			res.extra_predictors ?? projectData.permTransformExtraPredictors ?? [];
		const isMultivariate = activeExtraPreds.length > 0;
		const isGlobalEdit = targetKey === 'global' || fitScope === 'global';

		const baseTargetFit = isGlobalEdit
			? (res.global_fit ?? Object.values(res.fits)[0])
			: res.fits[targetKey];
		const nextExtraCoeffs: Record<string, number> = isMultivariate
			? {
					...getFitExtraCoeffs(baseTargetFit, activeExtraPreds),
					...(extraCoeffsInput ?? {})
				}
			: {};
		const physWarn = hasPhysicalSignWarning(bVal, nextExtraCoeffs);

		let nextGlobalFit: PermTransformFitEntry | null = res.global_fit ?? null;
		let nextFits: Record<string, PermTransformFitEntry> = { ...res.fits };

		const scatterVsh = res.vsh ?? res.log_vsh ?? [];
		const scatterSwirr = res.swirr ?? res.log_swirr ?? [];
		const scatterDt = res.dt ?? res.log_dt ?? [];

		if (isGlobalEdit) {
			const gPhit: number[] = [];
			const gPerm: number[] = [];
			const gVsh: (number | null)[] = [];
			const gSwirr: (number | null)[] = [];
			const gDt: (number | null)[] = [];
			const hasPositiveRf = res.rock_flags.some(
				(r) => typeof r === 'number' && Number.isFinite(r) && r >= 1
			);
			for (let i = 0; i < res.phit.length; i++) {
				const r = res.rock_flags[i];
				const p = res.phit[i];
				const k = res.perm[i];
				const inRes = hasPositiveRf ? r !== null && r >= 1 : r !== 0;
				if (
					inRes &&
					p !== null &&
					Number.isFinite(p) &&
					p > 0 &&
					k !== null &&
					Number.isFinite(k) &&
					k > 0
				) {
					gPhit.push(p);
					gPerm.push(k);
					gVsh.push(scatterVsh[i] ?? null);
					gSwirr.push(scatterSwirr[i] ?? null);
					gDt.push(scatterDt[i] ?? null);
				}
			}
			const stats = computeLogMetrics(
				gPhit,
				gPerm,
				aVal,
				bVal,
				eqType,
				activeExtraPreds,
				nextExtraCoeffs,
				{ VSHALE: gVsh, SWIRR: gSwirr, DT: gDt }
			);
			const updatedGlobal: PermTransformFitEntry = {
				...(res.global_fit ?? {}),
				a: aVal,
				b: bVal,
				c: isMultivariate && 'VSHALE' in nextExtraCoeffs ? nextExtraCoeffs['VSHALE'] : undefined,
				extra_coeffs: isMultivariate ? { ...nextExtraCoeffs } : undefined,
				r2: stats.r2 ?? res.global_fit?.r2 ?? null,
				r2_adj: stats.r2_adj ?? res.global_fit?.r2_adj ?? null,
				ccc: stats.ccc ?? res.global_fit?.ccc ?? null,
				rmse: stats.rmse ?? res.global_fit?.rmse ?? null,
				count: stats.count || (res.global_fit?.count ?? 0),
				physical_warning: physWarn
			};
			nextGlobalFit = updatedGlobal;
			const rfKeys = Object.keys(nextFits).filter((k) => Number(k) >= 1);
			if (rfKeys.length === 0) {
				nextFits['1'] = { ...updatedGlobal };
			} else {
				nextFits = Object.fromEntries(rfKeys.map((k) => [k, { ...updatedGlobal }]));
			}
		} else {
			const rfNum = Number(targetKey);
			const rfPhit: number[] = [];
			const rfPerm: number[] = [];
			const rfVsh: (number | null)[] = [];
			const rfSwirr: (number | null)[] = [];
			const rfDt: (number | null)[] = [];
			for (let i = 0; i < res.phit.length; i++) {
				const r = res.rock_flags[i];
				const p = res.phit[i];
				const k = res.perm[i];
				if (
					r === rfNum &&
					p !== null &&
					Number.isFinite(p) &&
					p > 0 &&
					k !== null &&
					Number.isFinite(k) &&
					k > 0
				) {
					rfPhit.push(p);
					rfPerm.push(k);
					rfVsh.push(scatterVsh[i] ?? null);
					rfSwirr.push(scatterSwirr[i] ?? null);
					rfDt.push(scatterDt[i] ?? null);
				}
			}
			const stats = computeLogMetrics(
				rfPhit,
				rfPerm,
				aVal,
				bVal,
				eqType,
				activeExtraPreds,
				nextExtraCoeffs,
				{ VSHALE: rfVsh, SWIRR: rfSwirr, DT: rfDt }
			);
			nextFits = {
				...nextFits,
				[targetKey]: {
					...nextFits[targetKey],
					a: aVal,
					b: bVal,
					c:
						isMultivariate && 'VSHALE' in nextExtraCoeffs
							? nextExtraCoeffs['VSHALE']
							: undefined,
					extra_coeffs: isMultivariate ? { ...nextExtraCoeffs } : undefined,
					r2: stats.r2 ?? nextFits[targetKey]?.r2 ?? null,
					r2_adj: stats.r2_adj ?? nextFits[targetKey]?.r2_adj ?? null,
					ccc: stats.ccc ?? nextFits[targetKey]?.ccc ?? null,
					rmse: stats.rmse ?? nextFits[targetKey]?.rmse ?? null,
					count: stats.count || (nextFits[targetKey]?.count ?? 0),
					physical_warning: physWarn
				}
			};
		}

		const logPhitArr = res.log_phit ?? res.phit;
		const logVshArr = res.log_vsh ?? res.vsh ?? [];
		const logSwirrArr = res.log_swirr ?? res.swirr ?? [];
		const logDtArr = res.log_dt ?? res.dt ?? [];

		const nextPermPred = logPhitArr.map((p, idx) => {
			const r = res.rock_flags[idx];
			if (r === 0) return null;
			if (p === null || p === undefined || !Number.isFinite(p) || p <= 0) return null;
			const vshVal = logVshArr[idx] ?? null;
			if (
				projectData.drtIncludeNonReservoir &&
				(p < projectData.drtNonResPhitCutoff ||
					(typeof vshVal === 'number' &&
						Number.isFinite(vshVal) &&
						vshVal > projectData.drtNonResVshCutoff))
			) {
				return null;
			}
			const rowExtra = isMultivariate
				? {
						VSHALE: vshVal,
						SWIRR: logSwirrArr[idx] ?? null,
						DT: logDtArr[idx] ?? null
					}
				: null;
			if (fitScope === 'global') {
				if (
					projectData.drtIncludeNonReservoir &&
					(r === null || r === undefined) &&
					p <= projectData.drtNonResPhitCutoff
				) {
					return null;
				}
				const gf = nextGlobalFit ?? Object.values(nextFits)[0];
				if (!gf) return null;
				const kPred = evalPermTransformEquation(
					p,
					gf.a,
					gf.b,
					eqType,
					activeExtraPreds,
					getFitExtraCoeffs(gf, activeExtraPreds),
					rowExtra
				);
				return kPred !== null && Number.isFinite(kPred) ? Number(kPred.toFixed(6)) : null;
			}
			const f = r !== null && r !== undefined && r >= 1 ? nextFits[String(r)] : undefined;
			if (f) {
				const kPred = evalPermTransformEquation(
					p,
					f.a,
					f.b,
					eqType,
					activeExtraPreds,
					getFitExtraCoeffs(f, activeExtraPreds),
					rowExtra
				);
				return kPred !== null && Number.isFinite(kPred) ? Number(kPred.toFixed(6)) : null;
			}
			return null;
		});

		projectData.permTransformResult = {
			...res,
			fit_scope: fitScope,
			equation_type: eqType,
			global_fit: nextGlobalFit,
			fits: nextFits,
			perm_pred: nextPermPred
		};
		projectData.markMultiWellComputed('perm-transform');

		// Also update active well PERM_TRANS curve on Track 6 in real time across the full depth grid
		if (res.well_names) {
			syncActiveWellPermCurves(res.well_names, res.depths, nextPermPred);
		}
	}

	function handleFitParamInput(
		targetKey: string,
		field: 'a' | 'b' | PermTransformExtraPredictor,
		rawValue: string
	) {
		const res = projectData.permTransformResult;
		if (!res) return;
		const parsed = parseFloat(rawValue);
		if (!Number.isFinite(parsed)) return;
		const baseFit =
			targetKey === 'global'
				? (res.global_fit ?? Object.values(res.fits)[0])
				: res.fits[targetKey];
		if (!baseFit) return;
		projectData.permTransformManualEdits = true;
		const activeExtraPreds = res.extra_predictors ?? projectData.permTransformExtraPredictors ?? [];
		const baseExtra = getFitExtraCoeffs(baseFit, activeExtraPreds);
		if (field === 'a' || field === 'b') {
			const nextA = field === 'a' ? Math.max(1e-12, parsed) : baseFit.a;
			const nextB = field === 'b' ? parsed : baseFit.b;
			recomputeR2AndActiveWellPreview(targetKey, nextA, nextB, baseExtra);
		} else {
			recomputeR2AndActiveWellPreview(targetKey, baseFit.a, baseFit.b, {
				...baseExtra,
				[field]: parsed
			});
		}
	}

	function copyPermFitParams(targetRf: string, sourceKey: string) {
		const res = projectData.permTransformResult;
		if (!res) return;
		const src = sourceKey === 'global' ? res.global_fit : res.fits[sourceKey];
		if (!src) return;
		projectData.permTransformManualEdits = true;
		const activeExtraPreds = res.extra_predictors ?? projectData.permTransformExtraPredictors ?? [];
		recomputeR2AndActiveWellPreview(
			targetRf,
			src.a,
			src.b,
			getFitExtraCoeffs(src, activeExtraPreds)
		);
	}

	function selectEquationType(eq: PermTransformEquationType) {
		if (
			projectData.permTransformEquationType === eq &&
			(!projectData.permTransformResult ||
				projectData.permTransformResult.equation_type === eq)
		) {
			return;
		}
		projectData.permTransformEquationType = eq;
		if (eq !== 'cloud_transform') {
			projectData.permTransformPlotView = 'phi-k';
		}
		projectData.permTransformManualEdits = false;
		projectData.permTransformSavedFits = null;
		if (projectData.permTransformResult) {
			void executePermTransform(false);
		}
	}

	function setPermPlotView(view: PermTransformPlotView) {
		workbench.crossplotTemplateOverride = 'phi-k';
		projectData.permTransformPlotView = view;
	}

	function rerollCloudSeed() {
		projectData.permTransformCloudSeed = Math.floor(Math.random() * 90000) + 1000;
		if (projectData.permTransformResult && !projectData.isComputingMultiWell) {
			void executePermTransform(false);
		}
	}

	function selectPredictorMode(mode: 'univariate' | 'multivariate') {
		const currentlyMulti = projectData.permTransformExtraPredictors.length > 0;
		if ((mode === 'multivariate') === currentlyMulti) return;
		projectData.permTransformExtraPredictors = mode === 'multivariate' ? ['VSHALE'] : [];
		projectData.permTransformManualEdits = false;
		projectData.permTransformSavedFits = null;
		if (projectData.permTransformResult && !projectData.isComputingMultiWell) {
			void executePermTransform(false);
		}
	}

	function toggleExtraPredictor(pred: PermTransformExtraPredictor) {
		const current = new Set(projectData.permTransformExtraPredictors);
		if (current.has(pred)) {
			current.delete(pred);
		} else {
			current.add(pred);
		}
		projectData.permTransformExtraPredictors = PERM_EXTRA_PREDICTOR_ORDER.filter((p) =>
			current.has(p)
		);
		projectData.permTransformManualEdits = false;
		projectData.permTransformSavedFits = null;
		if (projectData.permTransformResult && !projectData.isComputingMultiWell) {
			void executePermTransform(false);
		}
	}

	function selectVshCurve(curve: DrtVshCurve) {
		if (projectData.permTransformVshCurve === curve) return;
		projectData.permTransformVshCurve = curve;
		projectData.permTransformManualEdits = false;
		projectData.permTransformSavedFits = null;
		if (projectData.permTransformResult && !projectData.isComputingMultiWell) {
			void executePermTransform(false);
		}
	}

	function toggleConstrainPhysical() {
		projectData.permTransformConstrainPhysical = !projectData.permTransformConstrainPhysical;
		projectData.permTransformManualEdits = false;
		projectData.permTransformSavedFits = null;
		if (projectData.permTransformResult && !projectData.isComputingMultiWell) {
			void executePermTransform(false);
		}
	}

	function selectFitScope(scope: PermTransformFitScope) {
		if (
			projectData.permTransformFitScope === scope &&
			(!projectData.permTransformResult || projectData.permTransformResult.fit_scope === scope)
		) {
			return;
		}
		projectData.permTransformFitScope = scope;
		projectData.permTransformManualEdits = false;
		projectData.permTransformSavedFits = null;
		if (projectData.permTransformResult) {
			void executePermTransform(false);
		}
	}

	function selectPermLogPoroCurve(curve: LogPoroCurve) {
		if (projectData.permTransformLogPoroCurve === curve) return;
		projectData.permTransformLogPoroCurve = curve;
		projectData.permTransformManualEdits = false;
		projectData.permTransformSavedFits = null;
		if (projectData.permTransformResult && !projectData.isComputingMultiWell) {
			void executePermTransform(false);
		}
	}

	let permLogCurveWellsCount = $derived(
		projectData.permTransformLogPoroCurve === 'PHIE'
			? projectData.wellsWithPhiePhiK.length
			: projectData.wellsWithPhitPhiK.length
	);

	let isCloudSelected = $derived(projectData.permTransformEquationType === 'cloud_transform');
	let isMultivariateSelected = $derived(
		!isCloudSelected && projectData.permTransformExtraPredictors.length > 0
	);

	onMount(() => {
		const recompute = () => executePermTransform(false);
		projectData.onPermTransformRecompute = recompute;
		return () => {
			if (projectData.onPermTransformRecompute === recompute) {
				projectData.onPermTransformRecompute = null;
			}
		};
	});

	async function executePermTransform(useCurrentFits: boolean = false) {
		if (!workbench.projectId) return;
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		const requestedScope = projectData.permTransformFitScope;
		const requestedEq = projectData.permTransformEquationType;
		const requestedExtraPreds: PermTransformExtraPredictor[] = [
			...projectData.permTransformExtraPredictors
		];
		const requestedVshCurve = projectData.permTransformVshCurve;
		const requestedConstrain = projectData.permTransformConstrainPhysical;
		try {
			// Restored manually-edited fits (from saved project params) are used once on the next run
			const restoredFits =
				!useCurrentFits && projectData.permTransformSavedFits
					? projectData.permTransformSavedFits
					: null;
			projectData.permTransformSavedFits = null;

			const packFitEntry = (v: PermTransformFitEntry): PermTransformSavedFit => {
				const out: PermTransformSavedFit = { a: Number(v.a), b: Number(v.b) };
				if (requestedExtraPreds.length > 0) {
					const ec = getFitExtraCoeffs(v, requestedExtraPreds);
					out.extra_coeffs = ec;
					if ('VSHALE' in ec) out.c = ec['VSHALE'];
				}
				return out;
			};

			let customFits: Record<string, PermTransformSavedFit> | null = null;
			if (requestedEq !== 'cloud_transform') {
				if (useCurrentFits && projectData.permTransformResult) {
					const entries: Array<[string, PermTransformSavedFit]> = [];
					if (projectData.permTransformResult.global_fit) {
						entries.push(['global', packFitEntry(projectData.permTransformResult.global_fit)]);
					}
					for (const [k, v] of Object.entries(projectData.permTransformResult.fits || {})) {
						if (Number(k) >= 1 && v) {
							entries.push([k, packFitEntry(v)]);
						}
					}
					customFits = entries.length > 0 ? Object.fromEntries(entries) : null;
				} else if (restoredFits) {
					const entries = Object.entries(restoredFits).filter(
						([k, v]) => (k === 'global' || Number(k) >= 1) && v != null
					);
					customFits = entries.length > 0 ? Object.fromEntries(entries) : null;
				}
			}

			const { data, error } = await api.POST(
				'/quick_pp/workspace/projects/{project_id}/perm_transform/compute',
				{
					params: { path: { project_id: workbench.projectId } },
					body: {
						well_names:
							projectData.selectedWellNames.length > 0 &&
							projectData.selectedWellNames.length < projectData.wells.length
								? projectData.selectedWellNames
								: null,
						method: projectData.drtMethod,
						data_source: projectData.permTransformDataSource,
						log_poro_curve: projectData.permTransformLogPoroCurve,
						fit_scope: requestedScope,
						equation_type: requestedEq,
						extra_predictors: requestedEq === 'cloud_transform' ? [] : requestedExtraPreds,
						vsh_curve: requestedVshCurve,
						constrain_physical: requestedConstrain,
						cloud_estimator: projectData.permTransformCloudEstimator,
						cloud_n_bins: projectData.permTransformCloudNBins,
						cloud_bandwidth:
							projectData.permTransformCloudBandwidth > 0
								? projectData.permTransformCloudBandwidth
								: null,
						cloud_variogram_model: projectData.permTransformCloudVariogramModel,
						cloud_auto_variogram: projectData.permTransformCloudAutoVariogram,
						cloud_vertical_range: projectData.permTransformCloudVerticalRange,
						cloud_nugget: projectData.permTransformCloudNugget,
						cloud_n_realizations: projectData.permTransformCloudNRealizations,
						cloud_realization_index: projectData.permTransformCloudRealizationIndex,
						cloud_seed: projectData.permTransformCloudSeed,
						cloud_condition_to_core: projectData.permTransformCloudConditionToCore,
						cloud_variance_scale: projectData.permTransformCloudVarianceScale,
						cloud_co_variable: projectData.permTransformCloudCoVariable,
						cutoffs: [...projectData.activeDrtCutoffs].sort((a, b) => a - b),
						include_non_reservoir: projectData.drtIncludeNonReservoir,
						non_res_phit_cutoff: projectData.drtNonResPhitCutoff,
						non_res_vsh_cutoff: projectData.drtNonResVshCutoff,
						non_res_perm_cutoff: projectData.drtNonResPermCutoff,
						rock_flag_source: projectData.drtClassifierPropagated
							? projectData.drtPropagationMode
							: 'cutoff_only',
						zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
						min_depth: workbench.depthFilter?.min ?? null,
						max_depth: workbench.depthFilter?.max ?? null,
						fits: customFits,
						save: false
					} as any
				}
			);
			if (error || !data) {
				throw new Error(String((error as any)?.detail ?? 'Perm transform failed'));
			}
			if ((data as any).provenance) {
				projectData.setModuleProvenance('perm_transform', (data as any).provenance);
			}
			if (!useCurrentFits && !restoredFits) {
				projectData.permTransformManualEdits = false;
			}
			const activeScope: PermTransformFitScope =
				((data as any).fit_scope as PermTransformFitScope) ?? requestedScope;
			const activeEq: PermTransformEquationType =
				((data as any).equation_type as PermTransformEquationType) ?? requestedEq;
			const activeExtraPreds: PermTransformExtraPredictor[] =
				(((data as any).extra_predictors as PermTransformExtraPredictor[] | undefined) ??
					requestedExtraPreds);
			const rawFits = (data.fits ?? {}) as Record<string, PermTransformFitEntry>;
			const fitsMap = Object.fromEntries(
				Object.entries(rawFits).filter(([k]) => Number(k) >= 1)
			);
			const globalFit: PermTransformFitEntry | null =
				((data as any).global_fit as PermTransformFitEntry | undefined) ??
				(activeScope === 'global' ? (Object.values(fitsMap)[0] ?? null) : null);

			const wnArr = [...(data.data?.well_names ?? [])];
			const dArr = [...(data.data?.depths ?? [])];
			const phitArr = [...(data.data?.phit ?? [])];
			const permArr = [...(data.data?.perm ?? [])];
			const logPhitArr: (number | null)[] = [...((data.data as any)?.log_phit ?? phitArr)];
			const vshArr: (number | null)[] = [...((data.data as any)?.vsh ?? [])];
			const logVshArr: (number | null)[] = [...((data.data as any)?.log_vsh ?? vshArr)];
			const swirrArr: (number | null)[] = [...((data.data as any)?.swirr ?? [])];
			const logSwirrArr: (number | null)[] = [...((data.data as any)?.log_swirr ?? swirrArr)];
			const dtArr: (number | null)[] = [...((data.data as any)?.dt ?? [])];
			const logDtArr: (number | null)[] = [...((data.data as any)?.log_dt ?? dtArr)];
			const rfArr: (number | null)[] = [...(data.data?.rock_flags ?? [])];
			let ptArr: (number | null)[] = [
				...((data.data as any)?.perm_pred ?? (data.data as any)?.perm_trans ?? [])
			];
			const p10Arr: (number | null)[] | null = Array.isArray((data.data as any)?.perm_p10)
				? [...((data.data as any).perm_p10 as (number | null)[])]
				: null;
			const p50Arr: (number | null)[] | null = Array.isArray((data.data as any)?.perm_p50)
				? [...((data.data as any).perm_p50 as (number | null)[])]
				: null;
			const p90Arr: (number | null)[] | null = Array.isArray((data.data as any)?.perm_p90)
				? [...((data.data as any).perm_p90 as (number | null)[])]
				: null;
			const cloudDiag =
				(data as any).cloud_diagnostics ?? (data.data as any)?.cloud_diagnostics ?? null;

			if (
				activeEq === 'cloud_transform' &&
				cloudDiag?.auto_variogram &&
				cloudDiag?.variogram?.auto_fitted
			) {
				if (Number.isFinite(Number(cloudDiag.vertical_range))) {
					projectData.permTransformCloudVerticalRange = Number(
						Number(cloudDiag.vertical_range).toFixed(2)
					);
				}
				if (Number.isFinite(Number(cloudDiag.nugget))) {
					projectData.permTransformCloudNugget = Number(Number(cloudDiag.nugget).toFixed(2));
				}
			}

			// Ensure any in-memory active rock flags from Rock Typing tab are applied according to selected source
			const rtRes = projectData.rockTypingResult;
			if (rtRes && activeEq !== 'cloud_transform') {
				const useCutoffOnly =
					!projectData.drtClassifierPropagated ||
					projectData.drtPropagationMode === 'cutoff_only';
				const rtLookup = new Map<string, number>();
				if (Array.isArray(rtRes.well_names)) {
					for (let i = 0; i < rtRes.well_names.length; i++) {
						const rfV = useCutoffOnly
							? (rtRes.rock_flags_binned?.[i] ?? rtRes.rock_flags?.[i])
							: projectData.drtPropagationMode === 'full_ml'
								? (rtRes.rock_flags_ml?.[i] ?? rtRes.rock_flags?.[i])
								: (rtRes.rock_flags?.[i] ?? rtRes.rock_flags_ml?.[i]);
						if (typeof rfV === 'number' && Number.isFinite(rfV) && rfV >= 0) {
							rtLookup.set(
								`${rtRes.well_names[i]}__${Math.round(Number(rtRes.depths[i]) * 10000)}`,
								Math.round(rfV)
							);
						}
					}
				}
				if (Array.isArray(rtRes.log_well_names) && Array.isArray(rtRes.log_depths)) {
					for (let i = 0; i < rtRes.log_well_names.length; i++) {
						const rfV = useCutoffOnly
							? (rtRes.log_rock_flags_cutoff?.[i] ?? rtRes.log_rock_flags?.[i])
							: projectData.drtPropagationMode === 'full_ml'
								? (rtRes.log_rock_flags_ml?.[i] ?? rtRes.log_rock_flags?.[i])
								: (rtRes.log_rock_flags?.[i] ?? rtRes.log_rock_flags_ml?.[i]);
						if (typeof rfV === 'number' && Number.isFinite(rfV) && rfV >= 0) {
							rtLookup.set(
								`${rtRes.log_well_names[i]}__${Math.round(Number(rtRes.log_depths[i]) * 10000)}`,
								Math.round(rfV)
							);
						}
					}
				}
				if (rtLookup.size > 0) {
					for (let i = 0; i < wnArr.length; i++) {
						const prevRf = rfArr[i];
						const hit = rtLookup.get(
							`${wnArr[i]}__${Math.round(Number(dArr[i]) * 10000)}`
						);
						// Never let stale in-memory rockTypingResult undo a backend non-reservoir (DRT 0) gate
						if (hit !== undefined) {
							if (hit === 0) {
								rfArr[i] = 0;
							} else if (!(projectData.drtIncludeNonReservoir && prevRf === 0)) {
								rfArr[i] = hit;
							}
						}
						const r = rfArr[i];
						if (r === 0) {
							ptArr[i] = null;
							continue;
						}
						// Only recompute prediction if the in-memory rock flag actually changed this row's class
						if (r === prevRf) {
							continue;
						}
						const p = logPhitArr[i];
						const vshVal = logVshArr[i] ?? null;
						if (
							projectData.drtIncludeNonReservoir &&
							typeof p === 'number' &&
							Number.isFinite(p) &&
							(p < projectData.drtNonResPhitCutoff ||
								(typeof vshVal === 'number' &&
									Number.isFinite(vshVal) &&
									vshVal > projectData.drtNonResVshCutoff))
						) {
							rfArr[i] = 0;
							ptArr[i] = null;
							continue;
						}
						const f =
							activeScope === 'global'
								? (globalFit ?? Object.values(fitsMap)[0])
								: r !== null && r !== undefined && r >= 1
									? fitsMap[String(r)]
									: undefined;
						if (f && typeof p === 'number' && Number.isFinite(p) && p > 0) {
							if (
								activeScope === 'global' &&
								projectData.drtIncludeNonReservoir &&
								(r === null || r === undefined) &&
								p <= projectData.drtNonResPhitCutoff
							) {
								ptArr[i] = null;
							} else {
								const rowExtra =
									activeExtraPreds.length > 0
										? {
												VSHALE: vshVal,
												SWIRR: logSwirrArr[i] ?? null,
												DT: logDtArr[i] ?? null
											}
										: null;
								const kPred = evalPermTransformEquation(
									p,
									f.a,
									f.b,
									activeEq,
									activeExtraPreds,
									getFitExtraCoeffs(f, activeExtraPreds),
									rowExtra
								);
								ptArr[i] =
									kPred !== null && Number.isFinite(kPred)
										? Number(kPred.toFixed(6))
										: null;
							}
						} else {
							ptArr[i] = null;
						}
					}
				}
			}

			const activeSrc: PhiKDataSource =
				(data as any).data_source ?? projectData.permTransformDataSource;
			const activeLogPoro: LogPoroCurve =
				((data as any).log_poro_curve as LogPoroCurve | undefined) ??
				projectData.permTransformLogPoroCurve;
			projectData.permTransformResult = {
				data_source: activeSrc,
				log_poro_curve: activeLogPoro,
				fit_scope: activeScope,
				equation_type: activeEq,
				extra_predictors: activeExtraPreds,
				vsh_curve: (data as any).vsh_curve ?? requestedVshCurve,
				vsh_label: (data as any).vsh_label ?? 'VSHALE',
				constrain_physical:
					typeof (data as any).constrain_physical === 'boolean'
						? (data as any).constrain_physical
						: requestedConstrain,
				predictor_labels: (data as any).predictor_labels ?? undefined,
				poro_label:
					(data as any).poro_label ??
					(activeExtraPreds.length > 0 || activeSrc === 'log' ? activeLogPoro : 'CPORE'),
				perm_label: (data as any).perm_label ?? (activeSrc === 'log' ? 'PERM' : 'CPERM'),
				global_fit: globalFit,
				fits: fitsMap,
				...(data.data as any),
				well_names: wnArr,
				depths: dArr,
				phit: phitArr,
				perm: permArr,
				log_phit: logPhitArr,
				vsh: vshArr,
				log_vsh: logVshArr,
				swirr: swirrArr,
				log_swirr: logSwirrArr,
				dt: dtArr,
				log_dt: logDtArr,
				phit_core: [...(((data.data as any)?.phit_core ?? []) as (number | null)[])],
				perm_core: [...(((data.data as any)?.perm_core ?? []) as (number | null)[])],
				rock_flags: rfArr,
				perm_pred: ptArr,
				perm_p10: p10Arr,
				perm_p50: p50Arr,
				perm_p90: p90Arr,
				cloud_diagnostics: cloudDiag
			};
			projectData.markMultiWellComputed('perm-transform');

			syncActiveWellPermCurves(wnArr, dArr, ptArr, p10Arr, p50Arr, p90Arr);
		} catch (e: any) {
			projectData.error = e?.message || 'Perm transform error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	let permTransformDraftParams = $derived.by(() => ({
		equation_type: projectData.permTransformEquationType,
		data_source: projectData.permTransformDataSource,
		fit_scope: projectData.permTransformFitScope,
		constrain_physical: Boolean(projectData.permTransformConstrainPhysical)
	}));

	let permTransformProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const backendEnv = projectData.getModuleProvenance('perm_transform');
		if (backendEnv) return backendEnv;
		const res = projectData.permTransformResult as any;
		const eq = projectData.permTransformEquationType;
		const anchors = ['mw-step-4-perm-transform', 'method-perm-transform-models'];
		if (eq === 'cloud_transform') anchors.push('method-cloud-transform');
		return {
			module: 'perm_transform',
			method: eq,
			basis: projectData.poroSatBasis ?? 'total',
			ssot_anchor: anchors[0],
			ssot_anchors: anchors,
			triggered_by: 'ui',
			saved: null,
			params_used: {
				equation_type: { value: eq, origin: 'user' },
				data_source: { value: projectData.permTransformDataSource, origin: 'user' },
				fit_scope: { value: projectData.permTransformFitScope, origin: 'user' },
				constrain_physical: { value: Boolean(projectData.permTransformConstrainPhysical), origin: 'user' },
				...(eq === 'cloud_transform'
					? {
							cloud_seed: { value: projectData.permTransformCloudSeed, origin: 'user' },
							cloud_estimator: { value: projectData.permTransformCloudEstimator, origin: 'user' }
						}
					: {})
			},
			units: { PERM_TRANS: 'mD' },
			core_parity: res?.global_fit?.count
				? {
						curve: res.perm_label ?? 'CPERM',
						n: res.global_fit.count,
						r2: res.global_fit.r2,
						rmse: res.global_fit.rmse,
						basis: projectData.permTransformDataSource === 'core' ? 'log10(mD)' : 'log'
					}
				: null
		};
	});

	async function savePermTransform() {
		await projectData.saveMultiWellComputed('perm-transform');
	}

	let activeEqFormula = $derived.by(() => {
		const isCore = projectData.permTransformDataSource === 'core';
		const kSym = isCore ? 'CPERM' : 'PERM';
		const pSym =
			isCore && !isMultivariateSelected ? 'CPORE' : projectData.permTransformLogPoroCurve;
		const vshLbl =
			projectData.permTransformVshCurve === 'auto'
				? (projectData.permTransformResult?.vsh_label ?? 'Vsh')
				: projectData.permTransformVshCurve;
		return formatPermFormulaBadge(
			kSym,
			pSym,
			projectData.permTransformEquationType,
			projectData.permTransformExtraPredictors,
			vshLbl
		);
	});
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['perm-transform']} />
		<ParameterSection
			title="Porosity–Permeability Regression"
			badge={activeEqFormula}
			defaultOpen={true}
		>
			<div class="space-y-2">
				<!-- Transform Method Selector (Power-Law vs Semi-Log Exponential vs Geostatistical Cloud Transform) -->
				<div>
					<span
						class="mb-1 block text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Transform Method
					</span>
					<div class="grid grid-cols-3 gap-1">
						{#each [['power_law', isMultivariateSelected ? 'Power-Log' : 'Power-Law'], ['semilog_exp', isMultivariateSelected ? 'Semi-Log' : 'Semi-Log Exp'], ['cloud_transform', 'Cloud (Geostat)']] as [eqKey, eqLbl]}
							<button
								type="button"
								onclick={() => selectEquationType(eqKey as PermTransformEquationType)}
								class="h-6 rounded-sm border px-1 text-[10px] font-medium transition-colors {projectData.permTransformEquationType ===
								eqKey
									? eqKey === 'cloud_transform'
										? 'border-violet-600 bg-violet-50 font-semibold text-violet-700'
										: 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{eqLbl}
							</button>
						{/each}
					</div>
				</div>

				{#if !isCloudSelected}
				<!-- Predictor Mode (Porosity Only vs Multivariate Log-Linear) -->
				<div>
					<span
						class="mb-1 block text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Predictor Mode
					</span>
					<div class="grid grid-cols-2 gap-1">
						<button
							type="button"
							onclick={() => selectPredictorMode('univariate')}
							class="h-6 rounded-sm border px-1.5 text-[10px] font-medium transition-colors {!isMultivariateSelected
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
						>
							Porosity Only (Φ)
						</button>
						<button
							type="button"
							onclick={() => selectPredictorMode('multivariate')}
							class="h-6 rounded-sm border px-1.5 text-[10px] font-medium transition-colors {isMultivariateSelected
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
						>
							Multivariate (+ Vsh / Swirr / DT)
						</button>
					</div>

					{#if isMultivariateSelected}
						<div
							class="mt-1.5 space-y-1.5 rounded-xs border border-blue-200/80 bg-blue-50/35 p-1.5"
						>
							<div class="flex items-center justify-between text-[9px]">
								<span class="font-semibold text-[var(--text-primary)]">
									Auxiliary Log Predictors:
								</span>
								<span class="mono-num text-[var(--text-muted)]">
									log₁₀(K) linear terms
								</span>
							</div>
							<div class="grid grid-cols-3 gap-1">
								{#each [
									{
										key: 'VSHALE' as PermTransformExtraPredictor,
										label: 'Vshale',
										term: '10^(c·Vsh)',
										wells: projectData.wellsWithVsh.length
									},
									{
										key: 'SWIRR' as PermTransformExtraPredictor,
										label: 'Swirr',
										term: 'Swirr^c',
										wells: projectData.wellsWithSwirr.length
									},
									{
										key: 'DT' as PermTransformExtraPredictor,
										label: 'Sonic DT',
										term: '10^(c·DT)',
										wells: projectData.wellsWithDt.length
									}
								] as pOpt (pOpt.key)}
									{@const isChecked = projectData.permTransformExtraPredictors.includes(pOpt.key)}
									<button
										type="button"
										onclick={() => toggleExtraPredictor(pOpt.key)}
										class="flex flex-col items-start rounded-xs border px-1.5 py-1 text-left transition-colors {isChecked
											? 'border-[var(--accent-primary)] bg-white font-semibold text-[var(--accent-primary)] shadow-2xs'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)]/80 text-[var(--text-secondary)] hover:bg-white'}"
									>
										<div class="flex w-full items-center justify-between text-[9.5px]">
											<span>{isChecked ? '✓ ' : ''}{pOpt.label}</span>
										</div>
										<span class="mono-num text-[8px] opacity-75">
											{pOpt.term} · {pOpt.wells}/{projectData.activeWells.length}w
										</span>
									</button>
								{/each}
							</div>

							<div class="flex flex-wrap items-center justify-between gap-1.5 pt-0.5 text-[9.5px]">
								{#if projectData.permTransformExtraPredictors.includes('VSHALE')}
									<label class="flex items-center gap-1 text-[var(--text-secondary)]">
										<span>Vsh Curve:</span>
										<select
											value={projectData.permTransformVshCurve}
											onchange={(e) =>
												selectVshCurve(e.currentTarget.value as DrtVshCurve)}
											class="mono-num h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[9.5px] font-medium text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none"
										>
											<option value="auto">Auto</option>
											<option value="VSHALE">VSHALE</option>
											<option value="VCLAY">VCLAY</option>
											<option value="VSH_GR">VSH_GR</option>
											<option value="VSH_DN">VSH_DN</option>
										</select>
									</label>
								{/if}
								<label
									class="flex cursor-pointer items-center gap-1 text-[9.5px] text-[var(--text-secondary)] select-none"
									title="Constrain porosity slope b ≥ 0, Vshale slope c ≤ 0, and Swirr exponent c ≤ 0 so regression respects rock physics"
								>
									<input
										type="checkbox"
										checked={projectData.permTransformConstrainPhysical}
										onchange={toggleConstrainPhysical}
										class="h-3 w-3 accent-[var(--accent-primary)]"
									/>
									<span>Physical bounds (b≥0, c_Vsh≤0, c_Sw≤0)</span>
								</label>
							</div>
						</div>
					{/if}
				</div>
				{/if}

				{#if isCloudSelected}
					<!-- Geostatistical Cloud Transform & p-Field Simulation Settings -->
					<div
						class="space-y-2 rounded-xs border border-violet-200/90 bg-violet-50/35 p-2 text-[10px]"
					>
						<div class="flex items-center justify-between gap-1">
							<span class="font-semibold text-violet-900">
								Geostatistical Cloud Transform (p-Field)
							</span>
							<span class="mono-num rounded-xs bg-violet-100 px-1 py-0.5 text-[8.5px] font-semibold text-violet-800">
								Bashore (1994)
							</span>
						</div>
						<p class="text-[9.5px] leading-snug text-[var(--text-secondary)]">
							Preserves full Φ–K scatter &amp; vertical continuity by sampling conditional
							CDFs <code>F(log₁₀K | Φ)</code> with a 1D variogram-correlated probability field
							(outputs <code>PERM_TRANS</code> + <code>P10/P50/P90</code>).
						</p>

						<!-- Conditional CDF Estimator -->
						<div>
							<span class="mb-1 block text-[9.5px] font-semibold text-[var(--text-primary)]">
								Conditional Cloud Model
							</span>
							<div class="grid grid-cols-3 gap-1">
								{#each [['power_law', 'Power-Law Cloud', 'Smooth K = a·Φ^b backbone + heteroscedastic residual cloud'], ['kernel', 'Kernel CCDF', 'Data-driven locally weighted smooth monotonic CCDF'], ['binned', 'Quantile Bins', 'Classic equal-frequency porosity quantile bins']] as [estKey, estLbl, estTip]}
									<button
										type="button"
										title={estTip}
										onclick={() => {
											projectData.permTransformCloudEstimator =
												estKey as CloudEstimatorType;
											if (
												projectData.permTransformResult &&
												!projectData.isComputingMultiWell
											) {
												void executePermTransform(false);
											}
										}}
										class="h-6 rounded-xs border px-1 text-[9.5px] font-medium transition-colors {projectData.permTransformCloudEstimator ===
										estKey
											? 'border-violet-600 bg-white font-semibold text-violet-700 shadow-2xs'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)]/80 text-[var(--text-secondary)] hover:bg-white'}"
									>
										{estLbl}
									</button>
								{/each}
							</div>
							{#if projectData.permTransformCloudEstimator === 'binned'}
								<div class="mt-1">
									<NumericScrubber
										label="Porosity Quantile Bins"
										bind:value={projectData.permTransformCloudNBins}
										unit="bins"
										min={3}
										max={20}
										step={1}
									/>
								</div>
							{:else if projectData.permTransformCloudEstimator === 'kernel'}
								<div class="mt-1">
									<NumericScrubber
										label="Kernel Smoothness (0 = Auto)"
										bind:value={projectData.permTransformCloudBandwidth}
										unit="v/v"
										min={0.0}
										max={0.18}
										step={0.01}
									/>
								</div>
							{/if}
							<label
								class="mt-1 flex cursor-pointer items-center justify-between gap-2 text-[9.5px] font-medium text-[var(--text-primary)]"
								title="Enforce non-decreasing P10–P90 permeability quantiles with increasing porosity (isotonic smoothing)"
							>
								<span>Monotonic Envelopes in Φ (No Backward Dips)</span>
								<input
									type="checkbox"
									bind:checked={projectData.permTransformConstrainPhysical}
									class="h-3.5 w-3.5 accent-violet-600"
								/>
							</label>
						</div>

						<!-- 1D Vertical Variogram -->
						<div class="space-y-1 border-t border-violet-200/70 pt-1.5">
							<div class="flex items-center justify-between gap-2">
								<span class="text-[9.5px] font-semibold text-[var(--text-primary)]">
									1D Vertical Variogram
								</span>
								<select
									bind:value={projectData.permTransformCloudVariogramModel}
									class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-medium text-[var(--text-primary)] focus:border-violet-600 focus:outline-none"
								>
									<option value="exponential">Exponential (AR1)</option>
									<option value="spherical">Spherical (FFT-MA)</option>
									<option value="gaussian">Gaussian (FFT-MA)</option>
								</select>
							</div>
							<label
								class="flex cursor-pointer items-center justify-between gap-2 text-[9.5px] font-medium text-[var(--text-primary)]"
							>
								<span>Auto-Fit Range &amp; Nugget from Residuals</span>
								<input
									type="checkbox"
									bind:checked={projectData.permTransformCloudAutoVariogram}
									class="h-3.5 w-3.5 accent-violet-600"
								/>
							</label>
							<NumericScrubber
								label="Vertical Correlation Range"
								bind:value={projectData.permTransformCloudVerticalRange}
								unit="m/ft"
								min={0.2}
								max={50.0}
								step={0.2}
							/>
							<NumericScrubber
								label="Nugget Ratio (C₀)"
								bind:value={projectData.permTransformCloudNugget}
								unit="frac"
								min={0.0}
								max={0.85}
								step={0.02}
							/>
						</div>

						<!-- Stochastic Realization & Conditioning Controls -->
						<div class="space-y-1 border-t border-violet-200/70 pt-1.5">
							<span class="block text-[9.5px] font-semibold text-[var(--text-primary)]">
								Simulation &amp; Conditioning
							</span>
							<NumericScrubber
								label="Monte Carlo Realizations"
								bind:value={projectData.permTransformCloudNRealizations}
								unit="runs"
								min={5}
								max={100}
								step={5}
							/>
							<NumericScrubber
								label="Support-Volume Variance Scale"
								bind:value={projectData.permTransformCloudVarianceScale}
								unit="×σ"
								min={0.25}
								max={1.25}
								step={0.05}
							/>
							<div class="grid grid-cols-2 gap-1.5 pt-0.5">
								<label class="flex flex-col gap-0.5 text-[9px] text-[var(--text-secondary)]">
									<span>Active Output</span>
									<select
										value={projectData.permTransformCloudRealizationIndex}
										onchange={(e) => {
											projectData.permTransformCloudRealizationIndex = Number(
												e.currentTarget.value
											);
											if (projectData.permTransformResult && !projectData.isComputingMultiWell) {
												void executePermTransform(false);
											}
										}}
										class="h-5.5 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[9.5px] font-medium text-[var(--text-primary)] focus:border-violet-600 focus:outline-none"
									>
										<option value={-1}>P50 Median Curve</option>
										{#each Array.from({ length: Math.min(projectData.permTransformCloudNRealizations, 25) }, (_, idx) => idx) as rIdx}
											<option value={rIdx}>Realization #{rIdx + 1}</option>
										{/each}
									</select>
								</label>
								<label class="flex flex-col gap-0.5 text-[9px] text-[var(--text-secondary)]">
									<span>Random Seed</span>
									<div class="flex items-center gap-1">
										<input
											type="number"
											bind:value={projectData.permTransformCloudSeed}
											min={1}
											max={999999}
											class="mono-num h-5.5 w-full rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[9.5px] font-medium focus:border-violet-600 focus:outline-none"
										/>
										<button
											type="button"
											title="Generate a new reproducible random seed & re-simulate"
											onclick={rerollCloudSeed}
											class="h-5.5 shrink-0 rounded-xs border border-violet-300 bg-white px-1.5 text-[9px] font-semibold text-violet-700 hover:bg-violet-50"
										>
											↻
										</button>
									</div>
								</label>
							</div>
							<div class="flex items-center justify-between gap-2 pt-0.5">
								<span class="text-[9.5px] text-[var(--text-secondary)]">
									Co-Simulation Guide Log:
								</span>
								<select
									bind:value={projectData.permTransformCloudCoVariable}
									class="h-5 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 text-[9.5px] font-medium text-[var(--text-primary)] focus:border-violet-600 focus:outline-none"
								>
									<option value="none">None (Pure Φ–K Cloud)</option>
									<option value="VSHALE">Vshale / Vclay (Collocated)</option>
									<option value="SWIRR">Swirr (Collocated)</option>
									<option value="DT">Sonic DT (Collocated)</option>
								</select>
							</div>
							<label
								class="flex cursor-pointer items-center justify-between gap-2 pt-0.5 text-[9.5px] font-medium text-[var(--text-primary)]"
								title="Condition 1D p-field to measured core CPERM via Simple Kriging so cored depths honor core plugs"
							>
								<span>Condition to Core Plugs (Simple Kriging)</span>
								<input
									type="checkbox"
									bind:checked={projectData.permTransformCloudConditionToCore}
									class="h-3.5 w-3.5 accent-violet-600"
								/>
							</label>
						</div>
					</div>
				{/if}

				<!-- Fit Scope Selector (Global Fit vs Per Rock Type, emulating SCAL Pc Fit) -->
				<div>
					<span
						class="mb-1 block text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Fit Scope
					</span>
					<div class="grid grid-cols-2 gap-1">
						{#each [['global', 'Global Fit (1 Shared Curve)'], ['per_rt', 'Per Rock Type (RT 1..N)']] as [sKey, sLbl]}
							<button
								type="button"
								onclick={() => selectFitScope(sKey as PermTransformFitScope)}
								class="h-6 rounded-sm border px-1.5 text-[10px] font-medium transition-colors {projectData.permTransformFitScope ===
								sKey
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{sLbl}
							</button>
						{/each}
					</div>
				</div>

				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
				>
					<div class="mb-1 flex items-center justify-between text-[9.5px]">
						<span class="font-semibold text-[var(--text-primary)]">
							Regression Target &amp; Input Source:
						</span>
						<span class="mono-num text-[9px] text-[var(--text-muted)]">
							{#if projectData.permTransformResult?.data_source}
								Fitted on:
								<strong class="text-[var(--text-primary)]">
									{#if (projectData.permTransformResult.extra_predictors?.length ?? 0) > 0}
										{projectData.permTransformResult.data_source === 'log'
											? `Log PERM vs ${projectData.permTransformResult.poro_label ?? projectData.permTransformLogPoroCurve}+${(projectData.permTransformResult.extra_predictors ?? []).map((p) => PERM_PREDICTOR_SHORT_LABEL[p]).join('+')}`
											: `Core CPERM vs Log ${projectData.permTransformResult.poro_label ?? projectData.permTransformLogPoroCurve}+${(projectData.permTransformResult.extra_predictors ?? []).map((p) => PERM_PREDICTOR_SHORT_LABEL[p]).join('+')}`}
									{:else}
										{projectData.permTransformResult.data_source === 'log'
											? `Log (${projectData.permTransformResult.poro_label ?? projectData.permTransformLogPoroCurve} & PERM)`
											: 'Core (CPORE & CPERM)'}
									{/if}
								</strong>
							{:else}
								Select source
							{/if}
						</span>
					</div>
					<div class="grid grid-cols-2 gap-1">
						<button
							type="button"
							onclick={() => {
								if (projectData.permTransformDataSource === 'core') return;
								projectData.permTransformDataSource = 'core';
								projectData.permTransformManualEdits = false;
								if (projectData.permTransformResult) void executePermTransform(false);
							}}
							class="flex flex-col items-start rounded-xs border px-2 py-1 text-left transition-colors {projectData.permTransformDataSource ===
							'core'
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
						>
							<div class="flex w-full items-center justify-between gap-1 text-[10px]">
								<span>Core Data</span>
								<span
									class="mono-num py-0.2 rounded-xs bg-amber-100/80 px-1 text-[8.5px] font-semibold text-amber-800"
								>
									{isMultivariateSelected ? 'CPERM vs Log' : 'CPORE & CPERM'}
								</span>
							</div>
							<span class="mono-num mt-0.5 text-[8.5px] opacity-80">
								{projectData.wellsWithCorePhiK.length}/{projectData.activeWells
									.length} wells · {projectData.totalCorePlugCount} RCA plugs
							</span>
						</button>
						<button
							type="button"
							onclick={() => {
								if (projectData.permTransformDataSource === 'log') return;
								projectData.permTransformDataSource = 'log';
								projectData.permTransformManualEdits = false;
								if (projectData.permTransformResult) void executePermTransform(false);
							}}
							class="flex flex-col items-start rounded-xs border px-2 py-1 text-left transition-colors {projectData.permTransformDataSource ===
							'log'
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
						>
							<div class="flex w-full items-center justify-between gap-1 text-[10px]">
								<span>Calculated Logs</span>
								<span
									class="mono-num py-0.2 rounded-xs bg-indigo-100/80 px-1 text-[8.5px] font-semibold text-indigo-800"
								>
									{projectData.permTransformLogPoroCurve} &amp; PERM
								</span>
							</div>
							<span class="mono-num mt-0.5 text-[8.5px] opacity-80">
								{permLogCurveWellsCount}/{projectData.activeWells.length} wells with
								{projectData.permTransformLogPoroCurve} &amp; PERM
							</span>
						</button>
					</div>
					<div class="mt-1.5 flex items-center justify-between gap-2 text-[9.5px]">
						<span class="text-[var(--text-secondary)]">
							Estimated Log Porosity Curve (Project SSOT):
						</span>
						<span
							class="mono-num rounded-xs border border-[var(--accent-primary)]/30 bg-blue-50/70 px-1.5 py-0.5 font-semibold text-[var(--accent-primary)]"
							title="Controlled globally from the Top Bar Basis Contract toggle"
						>
							{projectData.permTransformLogPoroCurve} ({projectData.permTransformLogPoroCurve === 'PHIT'
								? `${projectData.wellsWithPhitPhiK.length} wells`
								: `${projectData.wellsWithPhiePhiK.length} wells`})
						</span>
					</div>
					<div class="mt-1 text-[9px] leading-snug text-[var(--text-secondary)]">
						{#if isCloudSelected}
							Builds empirical conditional CDFs
							<span class="mono-num font-semibold">F(log₁₀K | Φ)</span>
							{#if projectData.permTransformFitScope === 'global'}
								globally across all reservoir samples
							{:else}
								per <span class="mono-num font-semibold">ROCK_FLAG</span>
							{/if}
							from
							<strong class="mono-num text-[var(--text-primary)]">
								{projectData.permTransformDataSource === 'core'
									? 'Core Plugs (CPORE & CPERM)'
									: `Calculated Logs (${projectData.permTransformLogPoroCurve} & PERM)`}
							</strong>, then runs 1D variogram p-field simulation on continuous
							<span class="mono-num font-semibold">{projectData.permTransformLogPoroCurve}</span>
							to generate stochastic <span class="mono-num font-semibold">PERM_TRANS</span> +
							<span class="mono-num font-semibold">P10/P50/P90</span>.
						{:else}
							Fits
							<span class="mono-num font-semibold">{activeEqFormula}</span>
							{#if projectData.permTransformFitScope === 'global'}
								globally across all reservoir samples
							{:else}
								per <span class="mono-num font-semibold">ROCK_FLAG</span>
							{/if}
							using
							<strong class="mono-num text-[var(--text-primary)]">
								{#if isMultivariateSelected}
									{projectData.permTransformDataSource === 'core'
										? `Core CPERM against log ${projectData.permTransformLogPoroCurve} + ${projectData.permTransformExtraPredictors.join(' + ')} at core depths`
										: `Calculated Logs (${projectData.permTransformLogPoroCurve} + ${projectData.permTransformExtraPredictors.join(' + ')} → PERM)`}
								{:else}
									{projectData.permTransformDataSource === 'core'
										? 'Core Plugs (CPORE & CPERM)'
										: `Calculated Logs (${projectData.permTransformLogPoroCurve} & PERM)`}
								{/if}
							</strong>, then applies the fitted equation{projectData.permTransformFitScope ===
							'global'
								? ''
								: 's'} to continuous
							<span class="mono-num font-semibold">
								{projectData.permTransformLogPoroCurve}{#if isMultivariateSelected} + {projectData.permTransformExtraPredictors.join(' + ')}{/if}
							</span>
							to generate <span class="mono-num font-semibold">PERM_TRANS</span>.
						{/if}
					</div>
				</div>

				{#if !isCloudSelected}
					<p class="text-[10.5px] text-[var(--text-secondary)]">
						Edit <code>a</code>, <code>b</code>{#if isMultivariateSelected}, or auxiliary slopes{/if}
						below to adjust the regression curve{projectData.permTransformFitScope === 'global'
							? ''
							: 's'} on the crossplot and update <code>PERM_TRANS</code> in real time.
					</p>
				{/if}
			</div>
		</ParameterSection>

		{#if projectData.permTransformResult}
			{@const ptRes = projectData.permTransformResult}
			{@const isGlobalFit =
				(ptRes.fit_scope ?? projectData.permTransformFitScope ?? 'per_rt') === 'global'}
			{@const activeEq =
				ptRes.equation_type ?? projectData.permTransformEquationType ?? 'power_law'}
			{@const activeExtraPreds = ptRes.extra_predictors ?? []}
			{@const isMultiRes = activeExtraPreds.length > 0}
			{@const sortedRtEntries = Object.entries(ptRes.fits)
				.filter(([rf]) => Number(rf) >= 1)
				.sort(([a], [b]) => Number(a) - Number(b))}
			{@const globalEntry =
				ptRes.global_fit ??
				(sortedRtEntries.length > 0 ? sortedRtEntries[0][1] : null)}
			{@const displayedEntries = isGlobalFit
				? globalEntry
					? ([['global', globalEntry]] as Array<[string, PermTransformFitEntry]>)
					: sortedRtEntries.slice(0, 1)
				: sortedRtEntries}
			{@const totalResPts = globalEntry?.count ?? sortedRtEntries.reduce((acc, [, f]) => acc + (f.count ?? 0), 0)}
			{@const isCloudRes = activeEq === 'cloud_transform' && Boolean(ptRes.cloud_diagnostics)}
			{@const cloudDiagRes = ptRes.cloud_diagnostics}
			{@const cloudQc = cloudDiagRes?.qc ?? null}
			{@const cloudVar = cloudDiagRes?.variogram ?? null}
			<ParameterSection
				title={isCloudRes
					? isGlobalFit
						? 'Global Cloud Transform & Geostat QC'
						: 'Per-RT Cloud Transform & Geostat QC'
					: isGlobalFit
						? isMultiRes
							? 'Global Multivariate Perm Fit'
							: 'Global Porosity–Permeability Fit'
						: isMultiRes
							? 'Multivariate Equations by Rock Type'
							: 'Fitted Equations by Rock Type'}
				badge="{(ptRes.data_source ?? projectData.permTransformDataSource) === 'log'
					? `Log (${ptRes.poro_label ?? projectData.permTransformLogPoroCurve})`
					: isMultiRes
						? `CPERM vs ${ptRes.poro_label ?? projectData.permTransformLogPoroCurve}`
						: `Core → ${ptRes.log_poro_curve ?? projectData.permTransformLogPoroCurve}`}{isMultiRes
					? ` + ${activeExtraPreds.map((p) => PERM_PREDICTOR_SHORT_LABEL[p]).join('+')}`
					: ''} · {isGlobalFit ? 'Global' : 'Per RT'} · {isCloudRes
					? cloudDiagRes?.realization_index === -1
						? 'P50 Median'
						: `Real #${(cloudDiagRes?.realization_index ?? 0) + 1}`
					: projectData.permTransformManualEdits
						? 'Custom Edited'
						: 'Auto-Fitted'}"
			>
				{#if isCloudRes && cloudDiagRes}
					<!-- Geostatistical Distribution & Heterogeneity QC Panel -->
					<div class="mb-2 space-y-1.5 text-[10px]">
						<div class="flex flex-wrap items-center justify-between gap-1">
							<div class="flex items-center gap-1">
								<button
									type="button"
									onclick={() => setPermPlotView('phi-k')}
									class="h-5 rounded-xs border px-1.5 text-[9.5px] font-medium transition-colors {projectData.permTransformPlotView ===
									'phi-k'
										? 'border-violet-700 bg-violet-700 text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
								>
									Φ–K Cloud
								</button>
								<button
									type="button"
									onclick={() => setPermPlotView('cloud-qc')}
									class="h-5 rounded-xs border px-1.5 text-[9.5px] font-medium transition-colors {projectData.permTransformPlotView ===
									'cloud-qc'
										? 'border-violet-700 bg-violet-700 text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
								>
									Variogram &amp; QC
								</button>
							</div>
							<label
								class="flex cursor-pointer items-center gap-1 text-[9.5px] text-[var(--text-secondary)]"
							>
								<input
									type="checkbox"
									bind:checked={projectData.permTransformCloudShowSimOverlay}
									class="h-3 w-3 accent-violet-600"
								/>
								<span>Sim Overlay</span>
							</label>
						</div>

						{#if cloudQc}
							<div class="grid grid-cols-2 gap-1">
								<div
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
									title="Ratio of simulated vs reference log10(K) variance (target ≈ 1.0; deterministic regression is typically 0.3–0.6)"
								>
									<div class="text-[8.5px] text-[var(--text-muted)]">
										Variance Ratio (σ²_sim/σ²_ref)
									</div>
									<div
										class="mono-num text-[11px] font-bold {cloudQc.variance_ratio != null &&
										cloudQc.variance_ratio >= 0.7 &&
										cloudQc.variance_ratio <= 1.3
											? 'text-emerald-700'
											: 'text-amber-700'}"
									>
										{cloudQc.variance_ratio != null
											? fmtNum(cloudQc.variance_ratio, 2)
											: '—'}
										{#if cloudQc.sim_log_std != null && cloudQc.core_log_std != null}
											<span class="ml-1 text-[8.5px] font-normal text-[var(--text-muted)]">
												({fmtNum(cloudQc.sim_log_std, 2)}/{fmtNum(cloudQc.core_log_std, 2)})
											</span>
										{/if}
									</div>
								</div>
								<div
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
									title="2-sample Kolmogorov-Smirnov test comparing simulated vs reference log10(K) marginal distribution (p > 0.05 indicates strong parity)"
								>
									<div class="text-[8.5px] text-[var(--text-muted)]">
										KS Distribution Test
									</div>
									<div
										class="mono-num text-[11px] font-bold {cloudQc.ks_pvalue != null &&
										cloudQc.ks_pvalue >= 0.05
											? 'text-emerald-700'
											: 'text-slate-700'}"
									>
										p={cloudQc.ks_pvalue != null ? fmtNum(cloudQc.ks_pvalue, 3) : '—'}
										{#if cloudQc.ks_stat != null}
											<span class="ml-1 text-[8.5px] font-normal text-[var(--text-muted)]">
												(D={fmtNum(cloudQc.ks_stat, 2)})
											</span>
										{/if}
									</div>
								</div>
								<div
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
									title="Lorenz heterogeneity coefficient Lc: measures flow vs storage heterogeneity match"
								>
									<div class="text-[8.5px] text-[var(--text-muted)]">
										Lorenz Heterogeneity (Lc)
									</div>
									<div class="mono-num text-[10.5px] font-semibold text-[var(--text-primary)]">
										Ref {cloudQc.lorenz_core != null ? fmtNum(cloudQc.lorenz_core, 2) : '—'}
										· Sim {cloudQc.lorenz_sim != null ? fmtNum(cloudQc.lorenz_sim, 2) : '—'}
									</div>
								</div>
								<div
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1"
									title="Fraction of reference plugs falling inside the simulated P10–P90 envelope (ideal ≈ 80%)"
								>
									<div class="text-[8.5px] text-[var(--text-muted)]">
										P10–P90 Calibration
									</div>
									<div
										class="mono-num text-[10.5px] font-semibold {cloudQc.p10_p90_coverage != null &&
										cloudQc.p10_p90_coverage >= 0.65 &&
										cloudQc.p10_p90_coverage <= 0.95
											? 'text-emerald-700'
											: 'text-amber-700'}"
									>
										{cloudQc.p10_p90_coverage != null
											? `${fmtNum(cloudQc.p10_p90_coverage * 100, 1)}%`
											: '—'}
										{#if cloudQc.r2_p50 != null}
											<span
												class="ml-1 text-[8.5px] font-normal {metricToneClass(gradeR2Parity(cloudQc.r2_p50))}"
												title="P50 median 1:1 R² (Nash-Sutcliffe = 1 − SS_res/SS_tot in log₁₀(K); can be < 0 on skewed or narrow-variance rock types)."
											>
												· P50 R²₁:₁ {fmtNum(cloudQc.r2_p50, 2)}
											</span>
										{/if}
									</div>
								</div>
							</div>
						{/if}

						{#if cloudVar}
							<div
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[9.5px] text-[var(--text-secondary)]"
							>
								<div class="flex items-center justify-between gap-1">
									<span>
										Variogram (<strong class="text-[var(--text-primary)]">{cloudVar.model}</strong>):
										Range=<strong class="mono-num text-[var(--text-primary)]"
											>{fmtNum(cloudDiagRes.vertical_range, 2)}</strong
										>, Nugget=<strong class="mono-num text-[var(--text-primary)]"
											>{fmtNum(cloudDiagRes.nugget, 2)}</strong
										>
									</span>
									<span class="mono-num text-[8.5px] text-[var(--text-muted)]">
										{cloudVar.pair_count} pairs
									</span>
								</div>
								{#if cloudDiagRes.co_variable && cloudDiagRes.co_variable !== 'none'}
									<div class="mt-0.5 text-[9px]">
										Co-Sim Guide: <strong class="mono-num">{cloudDiagRes.co_variable}</strong>
										(ρ = <strong class="mono-num">{fmtNum(cloudDiagRes.aux_rho, 2)}</strong>)
									</div>
								{/if}
								{#if cloudVar.warning}
									<div class="mt-0.5 text-[9px] text-amber-700">
										⚠ {cloudVar.warning}
									</div>
								{/if}
							</div>
						{/if}
					</div>

					<!-- Read-only Cloud Model Summary Table -->
					<div class="overflow-x-auto border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-[10.5px]">
							<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
								<tr class="h-6 border-b border-[var(--border-hairline)]">
									<th class="px-1.5 font-semibold">{isGlobalFit ? 'Scope' : 'DRT'}</th>
									<th class="px-1 text-right font-semibold">
										{cloudDiagRes.estimator === 'binned'
											? 'Bins'
											: cloudDiagRes.estimator === 'power_law'
												? 'Exp b'
												: 'BW'}
									</th>
									<th class="px-1 text-right font-semibold" title="Residual std dev in log10(K)">
										σ_logK
									</th>
									<th class="px-1 text-right font-semibold" title="P50 median RMSE in log10(K)">
										P50 RMSE
									</th>
									<th
										class="px-1 text-right font-semibold"
										title="P50 median 1:1 R² (Nash-Sutcliffe = 1 − SS_res/SS_tot in log₁₀(K); can be < 0 on skewed or narrow-variance rock types)"
									>
										P50 R²₁:₁
									</th>
									<th class="px-1 text-right font-semibold">N</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each displayedEntries as [rf, fit] (rf)}
									{@const isGlobalRow = rf === 'global' || isGlobalFit}
									{@const rtColor = isGlobalRow
										? '#6D28D9'
										: getRockTypeColor(Number(rf))}
									<tr class="h-6.5 hover:bg-[var(--bg-subtle)]/40">
										<td class="px-1.5 font-semibold whitespace-nowrap">
											<span
												style="background-color: {rtColor}"
												class="mr-1 inline-block h-2 w-2 rounded-full"
											></span>{isGlobalRow ? 'Global' : `RT ${rf}`}
											{#if fit.fallback_to_global}
												<span
													class="py-0.2 ml-1 rounded-xs bg-amber-100 px-1 text-[8px] font-medium text-amber-800"
													title="Fewer than 5 samples in this RT — fell back to Global Cloud CCDF"
												>
													global
												</span>
											{/if}
										</td>
										<td class="mono-num px-1 text-right text-[10px]">
											{cloudDiagRes.estimator === 'binned'
												? (fit.cloud_bins ?? cloudDiagRes.n_bins)
												: cloudDiagRes.estimator === 'power_law'
													? fmtNum(fit.b, 2)
													: fmtNum(fit.cloud_bandwidth ?? cloudDiagRes.bandwidth, 3)}
										</td>
										<td class="mono-num px-1 text-right text-[10px]">
											{fit.cloud_resid_std != null ? fmtNum(fit.cloud_resid_std, 2) : '—'}
										</td>
										<td class="mono-num px-1 text-right text-[10px]">
											{fit.rmse != null ? fmtNum(fit.rmse, 3) : '—'}
										</td>
										<td
											class="mono-num px-1 text-right text-[10px] font-semibold {metricCardToneClass(gradeR2Parity(fit.r2))}"
											title="P50 median 1:1 R² (Nash-Sutcliffe = 1 − SS_res/SS_tot in log₁₀(K); < 0 means median residual variance exceeds sample variance)."
										>
											{fit.r2 != null ? fmtNum(fit.r2, 3) : '—'}
										</td>
										<td class="mono-num px-1 text-right text-[10px]">
											{fit.count ?? '-'}
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{:else}
				<div
					class="mb-1.5 flex items-center justify-between text-[10px] text-[var(--text-secondary)]"
				>
					<span>
						Reservoir samples:
						<strong class="mono-num text-[var(--text-primary)]">{totalResPts}</strong>
					</span>
					<button
						type="button"
						disabled={projectData.isComputingMultiWell}
						onclick={() => executePermTransform(false)}
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-primary)] hover:bg-blue-50 hover:text-[var(--accent-primary)] disabled:opacity-50"
					>
						Reset Auto-Fit
					</button>
				</div>

				<div class="overflow-x-auto border border-[var(--border-hairline)]">
					<table class="w-full border-collapse text-left text-[11px]">
						<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
							<tr class="h-6 border-b border-[var(--border-hairline)]">
								<th class="px-1.5 font-semibold">{isGlobalFit ? 'Scope' : 'DRT'}</th>
								<th class="px-1 text-right font-semibold">Coeff a</th>
								<th class="px-1 text-right font-semibold">
									{activeEq === 'semilog_exp' ? 'Slope b' : 'Exp b'}
								</th>
								<th
									class="px-1 text-right font-semibold"
									title="Root Mean Squared Error in log10(K) decades"
								>
									RMSE
								</th>
								<th
									class="px-1 text-right font-semibold"
									title={isMultiRes
										? '1 − SS_res/SS_tot in log₁₀(K): OLS R² for auto-fits, or Nash-Sutcliffe Efficiency when manually edited/copied (< 0 if offset exceeds sample variance). Hover value for Adjusted R².'
										: '1 − SS_res/SS_tot in log₁₀(K): OLS R² for auto-fits, or Nash-Sutcliffe Efficiency when manually edited/copied (< 0 if offset exceeds sample variance).'}
								>
									{projectData.permTransformManualEdits ? 'R²₁:₁' : 'R²'}
								</th>
								<th class="px-1 text-right font-semibold">N</th>
								{#if !isGlobalFit}
									<th
										class="px-1 text-center font-semibold"
										title="Copy fit parameters from Global or another Rock Type"
									>
										Copy
									</th>
								{/if}
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#each displayedEntries as [rf, fit] (rf)}
								{@const isGlobalRow = rf === 'global' || isGlobalFit}
								{@const rtColor = isGlobalRow
									? '#0F172A'
									: getRockTypeColor(Number(rf))}
								{@const isNoSample = !fit.count || fit.count === 0}
								{@const fitExtra = getFitExtraCoeffs(fit, activeExtraPreds)}
								{@const colSpanCount = isGlobalFit ? 6 : 7}
								<tr
									class="h-7 {isNoSample
										? 'bg-amber-50/30'
										: 'hover:bg-[var(--bg-subtle)]/40'}"
								>
									<td class="px-1.5 font-semibold whitespace-nowrap">
										<span
											style="background-color: {rtColor}"
											class="mr-1 inline-block h-2 w-2 rounded-full"
										></span>{isGlobalRow ? 'Global' : `RT ${rf}`}
										{#if isGlobalRow}
											<span
												class="py-0.2 ml-1 rounded-xs bg-blue-100 px-1 text-[8.5px] font-medium text-blue-800"
												title="Single shared regression curve across all reservoir Rock Types"
											>
												All RTs
											</span>
										{/if}
										{#if isNoSample}
											<span
												class="py-0.2 ml-1 rounded-xs bg-amber-100 px-1 text-[8.5px] font-medium text-amber-800"
												title="No samples in this Rock Type"
											>
												n=0
											</span>
										{/if}
										{#if fit.physical_warning}
											<span
												class="py-0.2 ml-1 rounded-xs bg-amber-100 px-1 text-[8.5px] font-semibold text-amber-800"
												title="Physical sign warning: b < 0 or Vshale/Swirr coefficient > 0"
											>
												⚠
											</span>
										{/if}
									</td>
									<td class="px-1 py-0.5 text-right">
										<input
											type="number"
											step={coeffAStep(fit.a, activeEq)}
											value={formatInputCoeffA(fit.a, activeEq)}
											oninput={(e) =>
												handleFitParamInput(
													isGlobalRow ? 'global' : rf,
													'a',
													(e.currentTarget as HTMLInputElement).value
												)}
											class="mono-num h-5.5 w-20 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10.5px] font-medium focus:border-[var(--accent-primary)] focus:outline-none"
										/>
									</td>
									<td class="px-1 py-0.5 text-right">
										<input
											type="number"
											step={activeEq === 'semilog_exp' ? '0.1' : '0.05'}
											value={Number(fit.b.toFixed(3))}
											oninput={(e) =>
												handleFitParamInput(
													isGlobalRow ? 'global' : rf,
													'b',
													(e.currentTarget as HTMLInputElement).value
												)}
											class="mono-num h-5.5 w-15 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10.5px] font-medium focus:border-[var(--accent-primary)] focus:outline-none"
										/>
									</td>
									<td class="mono-num px-1 text-right text-[10px]">
										{fit.rmse != null && fit.count && fit.count > 0
											? fmtNum(fit.rmse, 3)
											: '—'}
									</td>
									<td
										class="mono-num px-1 text-right text-[10.5px] font-semibold {fit.count && fit.count > 0 ? metricCardToneClass(gradeR2Parity(fit.r2)) : 'text-[var(--text-muted)]'}"
										title={fit.r2_adj != null
											? `R² = ${fmtNum(fit.r2, 4)} · Adjusted R² = ${fmtNum(fit.r2_adj, 4)}${fit.ccc != null ? ` · CCC = ${fmtNum(fit.ccc, 3)}` : ''}${projectData.permTransformManualEdits ? ' (manual edit: Nash-Sutcliffe 1 − SS_res/SS_tot; < 0 means worse than sample mean)' : ''}`
											: projectData.permTransformManualEdits
												? `Manual edit 1:1 R² (NSE) = ${fmtNum(fit.r2, 4)}${fit.ccc != null ? ` · CCC = ${fmtNum(fit.ccc, 3)}` : ''} (< 0 means worse than predicting the sample mean)`
												: undefined}
									>
										{fit.r2 != null && fit.count && fit.count > 0
											? fmtNum(fit.r2, 3)
											: '—'}
									</td>
									<td class="mono-num px-1 text-right text-[10px]">
										{fit.count ?? '-'}
									</td>
									{#if !isGlobalFit}
										<td class="px-1 text-center">
											<select
												class="h-4.5 rounded-xs border border-dashed border-slate-300 bg-white px-0.5 text-[9px] text-slate-700 hover:border-blue-400 focus:outline-none"
												title="Copy fitted parameters from Global or another Rock Type"
												onchange={(e) => {
													const src = e.currentTarget.value;
													if (src) copyPermFitParams(rf, src);
													e.currentTarget.value = '';
												}}
											>
												<option value="">Copy...</option>
												{#if ptRes.global_fit}
													<option value="global">From Global</option>
												{/if}
												{#each sortedRtEntries as [otherRf] (otherRf)}
													{#if otherRf !== rf}
														<option value={otherRf}>From RT {otherRf}</option>
													{/if}
												{/each}
											</select>
										</td>
									{/if}
								</tr>
								{#if isMultiRes}
									<tr class="bg-slate-50/75">
										<td colspan={colSpanCount} class="px-1.5 py-1">
											<div class="flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
												<div class="flex flex-wrap items-center gap-2">
													{#each activeExtraPreds as predKey (predKey)}
														{@const cVal = fitExtra[predKey] ?? 0}
														{@const predLbl =
															predKey === 'VSHALE'
																? (ptRes.vsh_label ?? 'Vsh')
																: PERM_PREDICTOR_SHORT_LABEL[predKey]}
														{@const medVal = fit.predictor_medians?.[predKey]}
														<label
															class="flex items-center gap-1 text-[9.5px] text-[var(--text-secondary)]"
															title={medVal !== undefined
																? `${predLbl} coefficient (subset median = ${fmtNum(medVal, predKey === 'DT' ? 1 : 3)})`
																: `${predLbl} coefficient`}
														>
															<span class="font-mono font-semibold text-[var(--text-primary)]">
																c_{predLbl}:
															</span>
															<input
																type="number"
																step={predKey === 'DT' ? '0.002' : '0.05'}
																value={Number(cVal.toFixed(predKey === 'DT' ? 4 : 3))}
																oninput={(e) =>
																	handleFitParamInput(
																		isGlobalRow ? 'global' : rf,
																		predKey,
																		(e.currentTarget as HTMLInputElement).value
																	)}
																class="mono-num h-5 w-16 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-right text-[10px] font-medium focus:border-[var(--accent-primary)] focus:outline-none"
															/>
														</label>
													{/each}
												</div>
												{#if fit.r2_adj != null && fit.count && fit.count > 0}
													<span class="mono-num text-[9px] text-[var(--text-muted)]">
														Adj R² {fmtNum(fit.r2_adj, 3)}
													</span>
												{/if}
											</div>
										</td>
									</tr>
								{/if}
							{/each}
						</tbody>
					</table>
				</div>
				{/if}
			</ParameterSection>
		{/if}

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={permTransformProvenanceEnvelope}
				title="Permeability Transform Equation & Provenance"
				scopeLevel="project"
				draftParams={permTransformDraftParams}
				runHistory={projectData.getModuleRunHistory(['perm_transform', 'perm-transform'])}
				onRerun={() => void executePermTransform(false)}
			/>
		</div>

		{#if projectData.error}
			<div
				class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]"
			>
				{projectData.error}
			</div>
		{/if}
	</div>

	<div
		class="flex items-center justify-between gap-1.5 border-t border-[var(--border-hairline)] bg-[var(--bg-app)] p-2"
	>
		{#if isCloudSelected}
			<button
				type="button"
				disabled={projectData.isComputingMultiWell || projectData.isSavingMultiWell}
				onclick={() => executePermTransform(false)}
				class="h-7 flex-1 rounded-sm bg-violet-700 px-3 text-xs font-semibold text-white hover:bg-violet-800 disabled:opacity-50"
			>
				{projectData.isComputingMultiWell
					? 'Simulating Cloud...'
					: projectData.permTransformResult?.equation_type === 'cloud_transform'
						? 'Re-Simulate Cloud (⌘+Enter)'
						: 'Simulate Cloud (⌘+Enter)'}
			</button>
			<button
				type="button"
				disabled={projectData.isComputingMultiWell || projectData.isSavingMultiWell}
				onclick={rerollCloudSeed}
				title="Generate a new reproducible seed and re-simulate realizations"
				class="h-7 rounded-sm border border-violet-300 bg-violet-50 px-2 text-xs font-medium text-violet-800 hover:bg-violet-100 disabled:opacity-50"
			>
				New Seed
			</button>
		{:else if !projectData.permTransformResult}
			<button
				type="button"
				disabled={projectData.isComputingMultiWell || projectData.isSavingMultiWell}
				onclick={() => executePermTransform(false)}
				class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
			>
				{projectData.isComputingMultiWell ? 'Fitting...' : 'Fit Transforms (⌘+Enter)'}
			</button>
		{:else}
			<button
				type="button"
				disabled={projectData.isComputingMultiWell || projectData.isSavingMultiWell}
				onclick={() => executePermTransform(true)}
				title="Recompute PERM_TRANS logs using current transform equations"
				class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-2.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
			>
				{projectData.isComputingMultiWell ? 'Applying...' : 'Apply Fits'}
			</button>
			<button
				type="button"
				disabled={projectData.isComputingMultiWell || projectData.isSavingMultiWell}
				onclick={() => executePermTransform(false)}
				title="Re-run automatic regression"
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
			>
				Auto-Fit
			</button>
		{/if}
		<button
			type="button"
			disabled={projectData.isComputingMultiWell ||
				projectData.isSavingMultiWell ||
				!projectData.hasPendingMultiWell('perm-transform')}
			onclick={savePermTransform}
			title={projectData.hasPendingMultiWell('perm-transform')
				? 'Save computed PERM_TRANS curves across all project wells'
				: 'Fit or edit permeability transforms first to enable saving'}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
		>
			{projectData.isSavingMultiWell ? 'Saving...' : 'Save All Wells'}
		</button>
		<button
			type="button"
			onclick={() => {
				workbench.mwKhParityPermCurve = 'PERM_TRANS';
				workbench.mwQaqcMode = 'kh-parity';
				workbench.multiWellStep = 'qaqc';
			}}
			title="Validate PERM_TRANS against well-test DST/PTA kh in Multi-Well QA/QC"
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
		>
			kh Parity
		</button>
	</div>
</div>
