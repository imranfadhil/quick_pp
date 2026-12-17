<script lang="ts">
	import { onMount } from 'svelte';
	import { API_BASE, api, authHeaders } from '$lib/api/client';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import ZoneFilterPicker from '$lib/components/ZoneFilterPicker.svelte';
	import { appStatus } from '$lib/state/status.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { depthFromMeters } from '$lib/utils/depthUnits';
	import { zoneSelectionLabel } from '$lib/state/projectParams.svelte';
	import {
		projectData,
		type DrtCutoffMethod,
		type DrtFeatureKey,
		type DrtMethod,
		type DrtPropagationMode,
		type DrtVshCurve,
		type LogPoroCurve,
		type PhiKDataSource,
		type RockTypingColorBy,
		type RockTypingPlotView
	} from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { getRockTypeColor } from '$lib/utils/petrophysicsColors';

	const ALL_RT_FEATURES: Array<{
		key: DrtFeatureKey;
		label: string;
		short: string;
		title: string;
	}> = [
		{ key: 'GR', label: 'GR', short: 'GR', title: 'Gamma Ray (API)' },
		{ key: 'NPHI', label: 'NPHI', short: 'NPHI', title: 'Neutron Porosity (v/v)' },
		{ key: 'RHOB', label: 'RHOB', short: 'RHOB', title: 'Bulk Density (g/cc)' },
		{
			key: 'LOG_RT',
			label: 'log₁₀(RT)',
			short: 'log(RT)',
			title: 'Log10 Deep Resistivity (ohm.m)'
		},
		{ key: 'PEF', label: 'PEF', short: 'PEF', title: 'Photoelectric Factor (b/e)' },
		{ key: 'VDL', label: 'VDL', short: 'VDL', title: 'Velocity Deviation Log (Φ_T − Φ_sonic)' },
		{ key: 'PHIT', label: 'PHIT', short: 'PHIT', title: 'Total Porosity (v/v)' },
		{ key: 'VSAND', label: 'VSAND', short: 'VSAND', title: 'Sand Volume Fraction (v/v)' },
		{ key: 'VSHALE', label: 'VSHALE', short: 'VSHALE', title: 'Shale Volume Fraction (v/v)' },
		{ key: 'VSILT', label: 'VSILT', short: 'VSILT', title: 'Silt Volume Fraction (v/v)' },
		{ key: 'VCLAY', label: 'VCLAY', short: 'VCLAY', title: 'Clay Volume Fraction (v/v)' }
	];

	let customModelName = $state<string>('');
	let isSavingModel = $state<boolean>(false);
	let previewedSavedModel = $state<Record<string, any> | null>(null);

	const DRT_METHOD_META: Record<
		DrtMethod,
		{
			label: string;
			shortName: string;
			badge: string;
			cutoffTitle: string;
			cutoffLabel: string;
			addLabel: string;
			computeLabel: string;
			unit: string;
			min: number;
			max: number;
			step: number;
			formula: string;
			description: string;
			higherIsBetter: boolean;
		}
	> = {
		fzi: {
			label: 'FZI / RQI',
			shortName: 'FZI',
			badge: 'Amaefule (1993)',
			cutoffTitle: 'FZI / RQI Boundary Cutoffs',
			cutoffLabel: 'FZI Cutoff',
			addLabel: '+ Add FZI Boundary',
			computeLabel: 'Compute FZI (⌘+Enter)',
			unit: '',
			min: 0.01,
			max: 50.0,
			step: 0.05,
			formula: 'FZI = 0.0314·√(K/Φ) / [Φ/(1−Φ)]',
			description:
				'Kozeny-Carman Hydraulic Flow Units (HFU). Higher FZI indicates larger hydraulic radius and better reservoir quality (DRT 1 = highest FZI).',
			higherIsBetter: true
		},
		winland: {
			label: 'Winland R35',
			shortName: 'R35',
			badge: 'Winland (1972)',
			cutoffTitle: 'Winland R35 Boundary Cutoffs',
			cutoffLabel: 'R35 Cutoff',
			addLabel: '+ Add R35 Boundary',
			computeLabel: 'Compute Winland R35 (⌘+Enter)',
			unit: 'μm',
			min: 0.02,
			max: 100.0,
			step: 0.1,
			formula: 'log₁₀(R35) = 0.732 + 0.588·log₁₀(K) − 0.864·log₁₀(100·Φ)',
			description:
				'Pore throat radius R35 (μm) at 35% mercury saturation. Classifies pore throats from nanoporous (<0.5 μm) to megaporous (>10 μm) (DRT 1 = largest R35).',
			higherIsBetter: true
		},
		lucia: {
			label: 'Lucia RFN',
			shortName: 'RFN',
			badge: 'Jennings-Lucia (2003)',
			cutoffTitle: 'Lucia RFN Boundary Cutoffs',
			cutoffLabel: 'RFN Cutoff',
			addLabel: '+ Add RFN Boundary',
			computeLabel: 'Compute Lucia RFN (⌘+Enter)',
			unit: 'RFN',
			min: 0.5,
			max: 4.0,
			step: 0.1,
			formula: 'log₁₀(K) = (9.789−12.084·log RFN) + (8.671−8.297·log RFN)·log₁₀(Φᵢₚ)',
			description:
				'Carbonate Rock Fabric Number (RFN 0.5–4.0): Class 1 Grainstone (0.5–1.5), Class 2 Packstone (1.5–2.5), Class 3 Mud-Dominated (2.5–4.0) (DRT 1 = lowest RFN).',
			higherIsBetter: false
		},
		vshale: {
			label: 'Vshale DRT',
			shortName: 'Vsh',
			badge: 'Clastic Sand–Shale',
			cutoffTitle: 'Vshale / Vclay Boundary Cutoffs',
			cutoffLabel: 'Vsh Cutoff',
			addLabel: '+ Add Vshale Boundary',
			computeLabel: 'Compute Vshale DRT (⌘+Enter)',
			unit: 'v/v',
			min: 0.01,
			max: 0.95,
			step: 0.01,
			formula: 'DRT 1 (Clean Sand): Vsh < c₁  ···  DRT k: Vsh ≥ cₖ₋₁',
			description:
				'Clastic shale/clay volume rock typing (clean sand → silty sand → shaly sand). Lower Vshale indicates better reservoir quality (DRT 1 = lowest Vshale). Supports GMM & Modified Lorenz cutoff detection.',
			higherIsBetter: false
		}
	};

	let activeMeta = $derived(DRT_METHOD_META[projectData.drtMethod]);
	let diagnostics = $derived(projectData.rockTypingResult?.diagnostics ?? null);
	let carbonateDiag = $derived(diagnostics?.carbonate ?? null);
	let lorenzDiag = $derived(diagnostics?.lorenz ?? null);
	let gmmDiag = $derived(diagnostics?.gmm ?? null);
	let phiKSepDiag = $derived(diagnostics?.phi_k_separation ?? null);
	let classifierDiag = $derived(diagnostics?.classifier ?? null);
	let activeWellPropSummary = $derived.by(() => {
		const rt = projectData.rockTypingResult;
		const wid = workbench.wellId;
		if (!rt || !wid || !Array.isArray(rt.log_well_names) || !Array.isArray(rt.log_rock_flags)) {
			return null;
		}
		let total = 0;
		let resCount = 0;
		let nonResCount = 0;
		let resMinM: number | null = null;
		let resMaxM: number | null = null;
		const depths = rt.log_depths ?? [];
		for (let i = 0; i < rt.log_well_names.length; i++) {
			if (rt.log_well_names[i] !== wid) continue;
			const rf = rt.log_rock_flags[i];
			if (rf === null || rf === undefined || !Number.isFinite(rf)) continue;
			total++;
			const rInt = Math.round(rf);
			if (rInt >= 1) {
				resCount++;
				const d = depths[i];
				if (typeof d === 'number' && Number.isFinite(d)) {
					if (resMinM === null || d < resMinM) resMinM = d;
					if (resMaxM === null || d > resMaxM) resMaxM = d;
				}
			} else if (rInt === 0) {
				nonResCount++;
			}
		}
		if (total === 0) return null;
		return {
			wellId: wid,
			total,
			resCount,
			nonResCount,
			resPct: Number(((resCount / total) * 100).toFixed(1)),
			nonResPct: Number(((nonResCount / total) * 100).toFixed(1)),
			resMinM,
			resMaxM
		};
	});
	let faciesDiag = $derived(diagnostics?.facies_comparison ?? null);
	let hasFaciesData = $derived(Boolean(faciesDiag?.has_facies));
	let activeKScores = $derived<Array<Record<string, any>>>(
		projectData.drtCutoffMethod === 'lorenz'
			? (lorenzDiag?.k_scores ?? diagnostics?.k_scores ?? [])
			: (gmmDiag?.k_scores ?? diagnostics?.k_scores ?? [])
	);

	let hasSonicCurvesInProject = $derived(
		Boolean(
			carbonateDiag?.has_sonic_data ||
			projectData.allCurves.some((c) =>
				[
					'DT',
					'DTC',
					'AC',
					'DTCO',
					'PHIS',
					'PHI_SONIC',
					'PHI_SEC',
					'PHIS_SEC',
					'SPI'
				].includes(c.toUpperCase())
			)
		)
	);

	function selectDrtMethod(m: DrtMethod) {
		if (m === 'vshale') {
			const cleanVsh = projectData.vshaleCutoffs.filter(
				(c) => Number.isFinite(c) && c >= 0.02 && c <= 0.98
			);
			if (cleanVsh.length === 0 || cleanVsh.length !== projectData.vshaleCutoffs.length) {
				projectData.vshaleCutoffs =
					cleanVsh.length > 0 ? cleanVsh : [0.12, 0.25, 0.4];
			}
		}
		if (projectData.drtMethod === m && projectData.rockTypingResult?.method === m) return;
		const methodChanged = projectData.drtMethod !== m;
		projectData.drtMethod = m;
		projectData.drtClassifierPropagated = false;
		if (methodChanged) {
			projectData.drtPropagationMode = 'cutoff_only';
			const selModel = savedModelsList.find(
				(sm) => sm.model_key === projectData.drtSelectedSavedModelKey
			);
			if (selModel?.drt_method && selModel.drt_method !== m) {
				projectData.drtSelectedSavedModelKey = '';
			}
		}
		if (projectData.rockTypingResult && !projectData.isComputingMultiWell) {
			void executeRockTyping(false, false, false, null);
		}
	}

	function selectDrtDataSource(src: PhiKDataSource) {
		if (projectData.drtDataSource === src) return;
		projectData.drtDataSource = src;
		projectData.drtClassifierPropagated = false;
	}

	function selectDrtLogPoroCurve(curve: LogPoroCurve) {
		if (projectData.drtLogPoroCurve === curve) return;
		projectData.drtLogPoroCurve = curve;
		projectData.drtClassifierPropagated = false;
		if (
			projectData.drtDataSource === 'log' &&
			projectData.rockTypingResult &&
			!projectData.isComputingMultiWell
		) {
			void executeRockTyping(false, false, false, null);
		}
	}

	let drtLogCurveWellsCount = $derived(
		projectData.drtLogPoroCurve === 'PHIE'
			? projectData.wellsWithPhiePhiK.length
			: projectData.wellsWithPhitPhiK.length
	);

	function selectCutoffMethod(cm: DrtCutoffMethod) {
		projectData.drtCutoffMethod = cm;
		if (cm === 'lorenz' && projectData.rockTypingPlotView === 'gmm') {
			projectData.rockTypingPlotView = 'lorenz';
		} else if (cm === 'gmm' && projectData.rockTypingPlotView === 'lorenz') {
			projectData.rockTypingPlotView = 'gmm';
		}
	}

	function selectCandidateK(k: number) {
		if (!Number.isFinite(k) || k < 2) return;
		projectData.drtAutoK = false;
		const targetCutoffsCount = k - 1;
		const cur = [...projectData.activeDrtCutoffs];
		while (cur.length < targetCutoffsCount) {
			const last = cur[cur.length - 1] ?? (projectData.drtMethod === 'vshale' ? 0.15 : 1.0);
			const nextStep =
				projectData.drtMethod === 'vshale'
					? Math.min(0.95, Number((last + 0.12).toFixed(2)))
					: projectData.drtMethod === 'lucia'
						? Math.min(4.0, Number((last + 0.5).toFixed(2)))
						: Number((last * 1.5).toFixed(2));
			cur.push(nextStep);
		}
		if (cur.length > targetCutoffsCount) {
			cur.length = targetCutoffsCount;
		}
		projectData.activeDrtCutoffs = cur;
	}

	function addCutoff() {
		const cur = projectData.activeDrtCutoffs;
		const last = cur[cur.length - 1] ?? (projectData.drtMethod === 'vshale' ? 0.15 : 1.0);
		const nextVal =
			projectData.drtMethod === 'vshale'
				? Math.min(0.95, Number((last + 0.12).toFixed(2)))
				: projectData.drtMethod === 'lucia'
					? Math.min(4.0, Number((last + 0.5).toFixed(2)))
					: Number((last * 1.8).toFixed(2));
		projectData.activeDrtCutoffs = [...cur, nextVal];
	}

	function removeCutoff(idx: number) {
		const cur = projectData.activeDrtCutoffs;
		if (cur.length <= 1) return;
		projectData.activeDrtCutoffs = cur.filter((_, i) => i !== idx);
	}

	function formatDrtRange(drtStr: string): string {
		const drtNum = Number(drtStr);
		const sorted = [...projectData.activeDrtCutoffs].sort((a, b) => a - b);
		const n = sorted.length;
		const meta = activeMeta;
		const u = meta.unit ? ` ${meta.unit}` : '';
		if (drtNum === 0) {
			const lowestStr =
				n > 0
					? meta.higherIsBetter
						? `${meta.shortName} < ${sorted[0]}${u}, `
						: `${meta.shortName} ≥ ${sorted[n - 1]}${u}, `
					: '';
			return `${lowestStr}Φ≤${projectData.drtNonResPhitCutoff}, Vsh>${projectData.drtNonResVshCutoff}, K≤${projectData.drtNonResPermCutoff}`;
		}
		if (!Number.isFinite(drtNum) || n === 0) return '';
		if (meta.higherIsBetter) {
			const upperIdx = n - (drtNum - 1);
			const lowerIdx = n - drtNum;
			if (drtNum === 1) return `${meta.shortName} ≥ ${sorted[n - 1]}${u}`;
			if (drtNum === n + 1) return `${meta.shortName} < ${sorted[0]}${u}`;
			if (lowerIdx >= 0 && upperIdx < n) {
				return `${sorted[lowerIdx]}–${sorted[upperIdx]}${u}`;
			}
		} else {
			if (drtNum === 1) return `${meta.shortName} < ${sorted[0]}`;
			if (drtNum === n + 1) return `${meta.shortName} ≥ ${sorted[n - 1]}`;
			if (drtNum - 2 >= 0 && drtNum - 1 < n) {
				return `${sorted[drtNum - 2]}–${sorted[drtNum - 1]}`;
			}
		}
		return '';
	}

	let savedModelsList = $derived<Array<Record<string, any>>>(
		projectData.rtSavedModelsStatus?.models ?? diagnostics?.models_status?.models ?? []
	);
	let activeDisplayedClassifier = $derived<Record<string, any> | null>(
		previewedSavedModel ?? classifierDiag
	);

	function toggleFeature(feat: DrtFeatureKey) {
		const cur = projectData.drtSelectedFeatures;
		if (cur.includes(feat)) {
			if (cur.length <= 1) return;
			projectData.drtSelectedFeatures = cur.filter((f) => f !== feat);
		} else {
			projectData.drtSelectedFeatures = [...cur, feat];
		}
		projectData.drtIncludePef = projectData.drtSelectedFeatures.includes('PEF');
		projectData.drtIncludeVdl = projectData.drtSelectedFeatures.includes('VDL');
	}

	function setFeaturePreset(features: DrtFeatureKey[]) {
		if (!features.length) return;
		projectData.drtSelectedFeatures = [...features];
		projectData.drtIncludePef = features.includes('PEF');
		projectData.drtIncludeVdl = features.includes('VDL');
	}

	async function loadSavedClassifierModels() {
		if (!workbench.projectId) return;
		try {
			const res = await fetch(
				`${API_BASE}/quick_pp/workspace/projects/${workbench.projectId}/rock_typing/models`,
				{ headers: authHeaders() }
			);
			if (res.ok) {
				const payload = await res.json();
				projectData.rtSavedModelsStatus = payload;
			}
		} catch {
			// Ignore background status check errors
		}
	}

	onMount(() => {
		loadSavedClassifierModels();
		const recompute = () => executeRockTyping(false, false, false, null);
		projectData.onRockTypingRecompute = recompute;
		return () => {
			if (projectData.onRockTypingRecompute === recompute) {
				projectData.onRockTypingRecompute = null;
			}
		};
	});

	async function saveTrainedClassifierModel() {
		if (!workbench.projectId || !classifierDiag) return;
		isSavingModel = true;
		projectData.error = null;
		try {
			const accPct =
				classifierDiag.metrics?.accuracy !== undefined
					? `${(Number(classifierDiag.metrics.accuracy) * 100).toFixed(0)}%`
					: '';
			const algoShort =
				classifierDiag.model_type === 'extra_trees'
					? 'ET'
					: classifierDiag.model_type === 'gradient_boosting'
						? 'GB'
						: 'RF';
			const defaultName =
				`${algoShort} (${(classifierDiag.features_used ?? []).join('+')}) ${activeMeta.shortName} ${accPct}`.trim();
			const nameToUse = customModelName.trim() || defaultName;
			const keySlug = nameToUse
				.toLowerCase()
				.replace(/[^a-z0-9]+/g, '_')
				.replace(/^_+|_+$/g, '')
				.slice(0, 48);

			const res = await fetch(
				`${API_BASE}/quick_pp/workspace/projects/${workbench.projectId}/rock_typing/models/save`,
				{
					method: 'POST',
					headers: authHeaders({ 'Content-Type': 'application/json' }),
					body: JSON.stringify({
						model_key: keySlug || `rt_${Date.now()}`,
						model_name: nameToUse,
						drt_method: projectData.drtMethod,
						data_source: projectData.drtDataSource,
						cutoffs: [...projectData.activeDrtCutoffs].sort((a, b) => a - b)
					})
				}
			);
			if (!res.ok) {
				const errBody = await res.json().catch(() => ({}));
				throw new Error(String(errBody?.detail ?? 'Failed to save classifier model'));
			}
			const savedPayload = await res.json();
			if (savedPayload.models_status) {
				projectData.rtSavedModelsStatus = savedPayload.models_status;
			} else {
				await loadSavedClassifierModels();
			}
			if (savedPayload.model_key) {
				projectData.drtSelectedSavedModelKey = savedPayload.model_key;
			}
			customModelName = '';
			// Persist classifier settings keyed by the active zone selection
			await projectData.persistProjectParams([], ['rt-classifier']);
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to save classifier model';
		} finally {
			isSavingModel = false;
		}
	}

	async function deleteSavedClassifierModel(modelKey: string) {
		if (!workbench.projectId || !modelKey) return;
		try {
			const res = await fetch(
				`${API_BASE}/quick_pp/workspace/projects/${workbench.projectId}/rock_typing/models/${encodeURIComponent(modelKey)}`,
				{
					method: 'DELETE',
					headers: authHeaders()
				}
			);
			if (res.ok) {
				const payload = await res.json();
				projectData.rtSavedModelsStatus = payload;
				if (projectData.drtSelectedSavedModelKey === modelKey) {
					projectData.drtSelectedSavedModelKey = '';
				}
				if (previewedSavedModel?.model_key === modelKey) {
					previewedSavedModel = null;
				}
			}
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to delete saved classifier model';
		}
	}

	function inspectSavedClassifierModel(model: Record<string, any>) {
		previewedSavedModel = model;
		projectData.drtSelectedSavedModelKey = model.model_key;
		if (projectData.rockTypingResult) {
			projectData.rockTypingResult = {
				...projectData.rockTypingResult,
				diagnostics: {
					...(projectData.rockTypingResult.diagnostics ?? {}),
					classifier: {
						...(projectData.rockTypingResult.diagnostics?.classifier ?? {}),
						trained: true,
						model_type: model.model_type,
						saved_model_key: model.model_key,
						saved_model_name: model.model_name,
						features_used: model.features_used,
						labels: model.labels,
						contingency_table: model.contingency_table,
						metrics: model.metrics,
						class_metrics: model.class_metrics,
						feature_importances: model.feature_importances
					}
				}
			};
		}
		setPlotView('classifier');
	}

	async function applySavedClassifierModel(modelKey: string) {
		if (!modelKey) return;
		previewedSavedModel = null;
		projectData.drtSelectedSavedModelKey = modelKey;
		if (projectData.drtPropagationMode === 'cutoff_only') {
			projectData.drtPropagationMode = 'fill_missing';
		}
		await executeRockTyping(false, false, true, modelKey);
	}

	async function selectRockFlagSourceForWorkflow(mode: DrtPropagationMode) {
		projectData.drtPropagationMode = mode;
		const rt = projectData.rockTypingResult;
		if (rt) {
			const nextCoreRf = (rt.rock_flags_binned ?? rt.rock_flags ?? []).map((cb, idx) => {
				const ml = rt.rock_flags_ml?.[idx] ?? null;
				if (mode === 'cutoff_only') return cb ?? null;
				if (mode === 'full_ml') return ml ?? cb ?? null;
				return cb ?? ml ?? null;
			});
			const nextLogRf = (rt.log_rock_flags_cutoff ?? rt.log_rock_flags ?? []).map(
				(cb, idx) => {
					const ml = rt.log_rock_flags_ml?.[idx] ?? null;
					if (mode === 'cutoff_only') return cb ?? null;
					if (mode === 'full_ml') return ml ?? cb ?? null;
					return cb ?? ml ?? null;
				}
			);
			const nextCounts: Record<string, number> = {};
			const countSource = nextLogRf.length > 0 ? nextLogRf : nextCoreRf;
			for (const v of countSource) {
				if (v !== null && v !== undefined && Number.isFinite(v)) {
					const k = String(Math.round(v));
					nextCounts[k] = (nextCounts[k] ?? 0) + 1;
				}
			}
			projectData.drtClassifierPropagated = mode !== 'cutoff_only';
			projectData.rockTypingResult = {
				...rt,
				rock_flags: nextCoreRf,
				log_rock_flags: nextLogRf,
				rock_type_counts: nextCounts,
				diagnostics: rt.diagnostics
					? {
							...rt.diagnostics,
							classifier: rt.diagnostics.classifier
								? {
										...rt.diagnostics.classifier,
										propagated: mode !== 'cutoff_only',
										propagation_mode: mode
									}
								: null
						}
					: undefined
			};
			projectData.markMultiWellComputed('rock-typing');
			if (projectData.swirrResult?.plugs?.length) {
				projectData.recomputeSwirrClientSide(!projectData.swirrManualRuleOverride);
			}
			// Auto-persist cutoffs and parameters for active zone selection
			void projectData.persistProjectParams([], ['rock-typing']);

			if (
				workbench.wellId &&
				Array.isArray(rt.log_well_names) &&
				Array.isArray(rt.log_depths)
			) {
				const lDepths: number[] = [];
				const lRf: (number | null)[] = [];
				for (let i = 0; i < rt.log_well_names.length; i++) {
					if (rt.log_well_names[i] === workbench.wellId) {
						lDepths.push(rt.log_depths[i]);
						lRf.push(nextLogRf[i] ?? null);
					}
				}
				if (lDepths.length > 0) {
					wellData.mergeComputedCurves({
						DEPTH: lDepths,
						ROCK_FLAG: lRf
					});
				}
			}
		}
	}

	async function executeRockTyping(
		autoFindCutoffs: boolean = false,
		trainClassifier: boolean = false,
		applyPropagation: boolean = false,
		savedModelKey: string | null = null
	) {
		if (!workbench.projectId) return;
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		previewedSavedModel = null;
		try {
			const method = projectData.drtMethod;
			const meta = DRT_METHOD_META[method];
			if (method === 'vshale') {
				const validVshCuts = projectData.vshaleCutoffs.filter(
					(c) => Number.isFinite(c) && c > 0 && c < 1
				);
				if (
					validVshCuts.length === 0 ||
					validVshCuts.length !== projectData.vshaleCutoffs.length
				) {
					projectData.vshaleCutoffs =
						validVshCuts.length > 0 ? validVshCuts : [0.12, 0.25, 0.4];
				}
			}
			const sortedCutoffs = [...projectData.activeDrtCutoffs].sort((a, b) => a - b);
			const activeMinDepth =
				workbench.depthFilter?.min != null ? workbench.depthFilter.min : null;
			const activeMaxDepth =
				workbench.depthFilter?.max != null ? workbench.depthFilter.max : null;
			const activeZones = workbench.selectedZones.length > 0 ? workbench.selectedZones : null;

			const { data, error } = await api.POST(
				'/quick_pp/workspace/projects/{project_id}/rock_typing/compute',
				{
					params: { path: { project_id: workbench.projectId } },
					body: {
						well_names:
							projectData.selectedWellNames.length > 0 &&
							projectData.selectedWellNames.length < projectData.wells.length
								? projectData.selectedWellNames
								: null,
						method,
						vsh_curve: projectData.drtVshCurve,
						propagate_vsh_cutoff_to_logs:
							method === 'vshale' && projectData.drtPropagateVshToLogs,
						data_source: projectData.drtDataSource,
						log_poro_curve: projectData.drtLogPoroCurve,
						cutoffs: sortedCutoffs,
						higher_is_better: meta.higherIsBetter,
						auto_find_cutoffs: autoFindCutoffs,
						cutoff_method: projectData.drtCutoffMethod,
						auto_k: projectData.drtAutoK,
						gmm_criterion: projectData.drtGmmCriterion,
						max_clusters: projectData.drtMaxClusters,
						no_of_cutoffs: sortedCutoffs.length,
						use_interparticle_porosity: projectData.useInterparticlePorosity,
						lucia_vuggy_override: projectData.luciaVuggyOverride,
						phi_sec_cutoff: projectData.phiSecCutoff,
						lucia_cutoffs: [...projectData.luciaCutoffs].sort((a, b) => a - b),
						dt_matrix: projectData.dtMatrix,
						dt_fluid: projectData.dtFluid,
						train_classifier: trainClassifier,
						apply_classifier_propagation: applyPropagation,
						propagation_mode: projectData.drtPropagationMode,
						propagate_focused_only: projectData.drtPropagateFocusedOnly,
						zones: activeZones,
						min_depth: activeMinDepth,
						max_depth: activeMaxDepth,
						classifier_model: projectData.drtClassifierModel,
						selected_features: projectData.drtSelectedFeatures,
						include_pef: projectData.drtSelectedFeatures.includes('PEF'),
						include_vdl: projectData.drtSelectedFeatures.includes('VDL'),
						test_size: projectData.drtClassifierTestSize,
						saved_model_key: savedModelKey,
						include_non_reservoir: projectData.drtIncludeNonReservoir,
						non_res_phit_cutoff: projectData.drtNonResPhitCutoff,
						non_res_vsh_cutoff: projectData.drtNonResVshCutoff,
						non_res_perm_cutoff: projectData.drtNonResPermCutoff,
						facies_rank_map:
							Object.keys(projectData.faciesRankMap).length > 0
								? projectData.faciesRankMap
								: null,
						facies_auto_rank_by: projectData.faciesAutoRankBy,
						save_core_facies_code: projectData.saveCoreFaciesCode,
						save: false
					} as any
				}
			);
			if (error || !data) {
				throw new Error(String((error as any)?.detail ?? 'Rock typing calculation failed'));
			}
			if (
				Array.isArray(data.cutoffs) &&
				data.cutoffs.length > 0 &&
				(autoFindCutoffs || method === 'vshale')
			) {
				projectData.activeDrtCutoffs = data.cutoffs.map((c: number) =>
					Number(Number(c).toFixed(3))
				);
			}
			if ((data as any).provenance) {
				projectData.setModuleProvenance('rock_typing', (data as any).provenance);
			}
			if ((data as any).diagnostics?.models_status) {
				projectData.rtSavedModelsStatus = (data as any).diagnostics.models_status;
			}
			const fcDiagRes = (data as any).diagnostics?.facies_comparison;
			if (fcDiagRes?.has_facies && fcDiagRes?.rank_map) {
				projectData.faciesRankMap = { ...fcDiagRes.rank_map };
			}
			projectData.drtClassifierPropagated = Boolean(
				(data as any).diagnostics?.classifier?.propagated
			);
			const counts = (data as any).rock_type_counts ?? (data as any).flag_counts ?? {};
			const resLogPoroCurve: LogPoroCurve =
				((data as any).log_poro_curve as LogPoroCurve | undefined) ??
				projectData.drtLogPoroCurve;
			projectData.rockTypingResult = {
				method: (data as any).method ?? method,
				data_source: (data as any).data_source ?? projectData.drtDataSource,
				log_poro_curve: resLogPoroCurve,
				poro_label:
					(data as any).poro_label ??
					((data as any).data_source === 'log' || projectData.drtDataSource === 'log'
						? resLogPoroCurve
						: 'CPORE'),
				perm_label:
					(data as any).perm_label ??
					((data as any).data_source === 'log' || projectData.drtDataSource === 'log'
						? 'PERM'
						: 'CPERM'),
				vsh_label: (data as any).vsh_label ?? 'VSHALE',
				optimal_k: (data as any).optimal_k,
				selected_k: (data as any).selected_k,
				cutoff_method: (data as any).cutoff_method ?? projectData.drtCutoffMethod,
				diagnostics: (data as any).diagnostics ?? null,
				...(data.data as any),
				rock_type_counts: counts
			};
			projectData.markMultiWellComputed('rock-typing');
			if (projectData.swirrResult?.plugs?.length) {
				projectData.recomputeSwirrClientSide(!projectData.swirrManualRuleOverride);
			}

			if ((trainClassifier || savedModelKey) && !applyPropagation) {
				setPlotView('classifier');
			}

			// Update active well's ROCK_FLAG & indicator curves in wellData so LogTrackCanvas updates in real time
			if (workbench.wellId && data.data?.well_names) {
				const wnArr = data.data.well_names;
				const dArr = data.data.depths;
				const rfArr = data.data.rock_flags;
				const rfCutArr =
					(data.data as any).rock_flags_cutoff ?? (data.data as any).rock_flags_binned;
				const rfMlArr = (data.data as any).rock_flags_ml;
				const vdlArr = (data.data as any).vdl;
				const fziArr = data.data.fzi;
				const r35Arr = (data.data as any).r35;
				const rfnArr = (data.data as any).rfn;
				const phiSecArr = (data.data as any).phi_sec;
				const faciesCodeArr = (data.data as any).facies_codes;
				const wDepths: number[] = [];
				const wRf: (number | null)[] = [];
				const wRfCut: (number | null)[] = [];
				const wRfMl: (number | null)[] = [];
				const wVdl: (number | null)[] = [];
				const wFzi: (number | null)[] = [];
				const wR35: (number | null)[] = [];
				const wRfn: (number | null)[] = [];
				const wPhiSec: (number | null)[] = [];
				const wFaciesCode: (number | null)[] = [];
				for (let i = 0; i < wnArr.length; i++) {
					if (wnArr[i] === workbench.wellId) {
						wDepths.push(dArr[i]);
						wRf.push(rfArr[i]);
						wRfCut.push(rfCutArr?.[i] ?? null);
						wRfMl.push(rfMlArr?.[i] ?? null);
						wVdl.push(vdlArr?.[i] ?? null);
						wFzi.push(fziArr?.[i] ?? null);
						wR35.push(r35Arr?.[i] ?? null);
						wRfn.push(rfnArr?.[i] ?? null);
						wPhiSec.push(phiSecArr?.[i] ?? null);
						wFaciesCode.push(faciesCodeArr?.[i] ?? null);
					}
				}
				if (wDepths.length > 0) {
					const mergedPayload: Record<string, (number | null)[]> = {
						DEPTH: wDepths,
						ROCK_FLAG: wRf,
						ROCK_FLAG_CUTOFF: wRfCut,
						FZI: wFzi,
						R35: wR35,
						RFN: wRfn
					};
					if (wPhiSec.some((v) => v !== null)) {
						mergedPayload.PHI_SEC = wPhiSec;
					}
					if (wRfMl.some((v) => v !== null)) {
						mergedPayload.ROCK_FLAG_ML = wRfMl;
					}
					if (wVdl.some((v) => v !== null)) {
						mergedPayload.VDL = wVdl;
					}
					if (wFaciesCode.some((v) => v !== null)) {
						mergedPayload.CORE_FACIES_CODE = wFaciesCode;
					}
					wellData.mergeComputedCurves(mergedPayload);
				}
				const logWnArr = (data.data as any).log_well_names as string[] | undefined;
				const logDArr = (data.data as any).log_depths as number[] | undefined;
				const logRfArr = (data.data as any).log_rock_flags as (number | null)[] | undefined;
				const logRfCutArr = (data.data as any).log_rock_flags_cutoff as
					| (number | null)[]
					| undefined;
				const logRfMlArr = (data.data as any).log_rock_flags_ml as
					| (number | null)[]
					| undefined;
				const logVdlArr = (data.data as any).log_vdl as (number | null)[] | undefined;
				if (Array.isArray(logWnArr) && Array.isArray(logDArr) && logWnArr.length > 0) {
					const lDepths: number[] = [];
					const lRf: (number | null)[] = [];
					const lRfCut: (number | null)[] = [];
					const lRfMl: (number | null)[] = [];
					const lVdl: (number | null)[] = [];
					for (let i = 0; i < logWnArr.length; i++) {
						if (logWnArr[i] === workbench.wellId) {
							lDepths.push(logDArr[i]);
							lRf.push(logRfArr?.[i] ?? null);
							lRfCut.push(logRfCutArr?.[i] ?? null);
							lRfMl.push(logRfMlArr?.[i] ?? null);
							lVdl.push(logVdlArr?.[i] ?? null);
						}
					}
					if (lDepths.length > 0) {
						const logPayload: Record<string, (number | null)[]> = {
							DEPTH: lDepths,
							ROCK_FLAG: lRf
						};
						if (lRfCut.some((v) => v !== null)) {
							logPayload.ROCK_FLAG_CUTOFF = lRfCut;
						}
						if (lRfMl.some((v) => v !== null)) {
							logPayload.ROCK_FLAG_ML = lRfMl;
						}
						if (lVdl.some((v) => v !== null)) {
							logPayload.VDL = lVdl;
						}
						wellData.mergeComputedCurves(logPayload);
					}
				}
			}
		} catch (e: any) {
			projectData.error = e?.message || 'Rock typing error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	function setPlotView(view: RockTypingPlotView) {
		workbench.crossplotTemplateOverride = 'phi-k';
		projectData.rockTypingPlotView = view;
	}

	function recomputeWithActiveState() {
		if (!projectData.rockTypingResult || projectData.isComputingMultiWell) return;
		const activeSm = savedModelsList.find(
			(sm) => sm.model_key === projectData.drtSelectedSavedModelKey
		);
		const canUseSaved =
			projectData.drtClassifierPropagated &&
			projectData.drtSelectedSavedModelKey &&
			(!activeSm?.drt_method || activeSm.drt_method === projectData.drtMethod);
		void executeRockTyping(
			false,
			Boolean(projectData.drtClassifierPropagated && classifierDiag?.trained && !canUseSaved),
			Boolean(canUseSaved || (projectData.drtClassifierPropagated && classifierDiag?.trained)),
			canUseSaved ? projectData.drtSelectedSavedModelKey : null
		);
	}

	function handleFaciesRankInput(faciesName: string, rawVal: string) {
		const parsed = Math.max(1, Math.round(Number(rawVal)));
		if (!Number.isFinite(parsed)) return;
		projectData.faciesRankMap = {
			...projectData.faciesRankMap,
			[faciesName]: parsed
		};
		recomputeWithActiveState();
	}

	function shiftFaciesRank(faciesName: string, delta: -1 | 1) {
		const cur = Number(projectData.faciesRankMap[faciesName] ?? 1);
		const next = Math.max(1, cur + delta);
		if (next === cur) return;
		projectData.faciesRankMap = {
			...projectData.faciesRankMap,
			[faciesName]: next
		};
		recomputeWithActiveState();
	}

	function autoRankFaciesBy(metric: 'fzi' | 'perm') {
		projectData.faciesAutoRankBy = metric;
		projectData.faciesRankMap = {};
		recomputeWithActiveState();
	}

	let rockTypingDraftParams = $derived.by(() => ({
		method: projectData.drtMethod,
		data_source: projectData.drtDataSource,
		non_reservoir_gate: Boolean(projectData.drtIncludeNonReservoir)
	}));

	let rockTypingProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const backendEnv = projectData.getModuleProvenance('rock_typing');
		if (backendEnv) return backendEnv;
		const res = projectData.rockTypingResult as any;
		const diag = res?.diagnostics;
		const fc = diag?.facies_comparison;
		return {
			module: 'rock_typing',
			method: projectData.drtMethod,
			basis: projectData.poroSatBasis ?? 'total',
			ssot_anchor: 'mw-step-3-rock-typing',
			ssot_anchors: [
				'mw-step-3-rock-typing',
				'method-rock-typing-methods',
				'method-rock-typing-cutoffs'
			],
			triggered_by: 'ui',
			saved: null,
			params_used: {
				method: { value: projectData.drtMethod, origin: 'user' },
				data_source: { value: projectData.drtDataSource, origin: 'user' },
				cutoff_method: { value: projectData.drtCutoffMethod, origin: 'user' },
				cutoffs: { value: projectData.activeDrtCutoffs, origin: 'user' },
				non_reservoir_gate: { value: Boolean(projectData.drtIncludeNonReservoir), origin: 'user' },
				...(fc?.spearman_rho != null
					? { facies_spearman_rho: { value: fc.spearman_rho, origin: 'calibrated' } }
					: {})
			},
			qc: res?.data?.rock_flags
				? {
						n_total: res.data.rock_flags.length,
						n_valid: res.data.rock_flags.filter((v: any) => v != null).length,
						n_nan: res.data.rock_flags.filter((v: any) => v == null).length,
						n_clipped: 0
					}
				: undefined
		};
	});

	async function saveRockTyping() {
		await projectData.saveMultiWellComputed('rock-typing');
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['rock-typing', 'rt-classifier']} />
		<ParameterSection
			title="Rock Typing Method (DRT)"
			badge="{projectData.drtDataSource === 'core'
				? 'Core (CPORE & CPERM)'
				: `Log (${projectData.drtLogPoroCurve} & PERM)`} · {activeMeta.badge}"
			defaultOpen={false}
		>
			<!-- Input Data Source Selector (Core CPORE/CPERM vs Calculated Log PHIE/PHIT & PERM) -->
			<div
				class="mb-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<div class="mb-1 flex items-center justify-between text-[9.5px]">
					<span class="font-semibold text-[var(--text-primary)]">
						Input Porosity &amp; Permeability Source (Φ &amp; K):
					</span>
					<span class="mono-num text-[9px] text-[var(--text-muted)]">
						{#if projectData.rockTypingResult?.data_source}
							Computed on:
							<strong class="text-[var(--text-primary)]">
								{projectData.rockTypingResult.data_source === 'log'
									? `Log (${projectData.rockTypingResult.poro_label ?? projectData.drtLogPoroCurve} & PERM)`
									: 'Core (CPORE & CPERM)'}
							</strong>
						{:else}
							Select source
						{/if}
					</span>
				</div>
				<div class="grid grid-cols-2 gap-1">
					<button
						type="button"
						onclick={() => selectDrtDataSource('core')}
						class="flex flex-col items-start rounded-xs border px-2 py-1 text-left transition-colors {projectData.drtDataSource ===
						'core'
							? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
					>
						<div class="flex w-full items-center justify-between gap-1 text-[10px]">
							<span>Core Data</span>
							<span
								class="mono-num py-0.2 rounded-xs bg-amber-100/80 px-1 text-[8.5px] font-semibold text-amber-800"
							>
								CPORE &amp; CPERM
							</span>
						</div>
						<span class="mono-num mt-0.5 text-[8.5px] opacity-80">
							{projectData.wellsWithCorePhiK.length}/{projectData.activeWells.length} wells
							· {projectData.totalCorePlugCount} RCA plugs
						</span>
					</button>
					<button
						type="button"
						onclick={() => selectDrtDataSource('log')}
						class="flex flex-col items-start rounded-xs border px-2 py-1 text-left transition-colors {projectData.drtDataSource ===
						'log'
							? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
					>
						<div class="flex w-full items-center justify-between gap-1 text-[10px]">
							<span>Calculated Logs</span>
							<span
								class="mono-num py-0.2 rounded-xs bg-indigo-100/80 px-1 text-[8.5px] font-semibold text-indigo-800"
							>
								{projectData.drtLogPoroCurve} &amp; PERM
							</span>
						</div>
						<span class="mono-num mt-0.5 text-[8.5px] opacity-80">
							{drtLogCurveWellsCount}/{projectData.activeWells.length} wells with
							{projectData.drtLogPoroCurve} &amp; PERM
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
						{projectData.drtLogPoroCurve} ({projectData.drtLogPoroCurve === 'PHIT'
							? `${projectData.wellsWithPhitPhiK.length} wells`
							: `${projectData.wellsWithPhiePhiK.length} wells`})
					</span>
				</div>
				<div class="mt-1 text-[9px] leading-snug text-[var(--text-secondary)]">
					{#if projectData.drtDataSource === 'core'}
						Modelling <span class="mono-num font-semibold">{activeMeta.shortName}</span>
						and cutoff DRT labels strictly from
						<strong class="mono-num text-[var(--text-primary)]"
							>Core Plugs (CPORE &amp; CPERM)</strong
						>.
						{#if projectData.wellsWithCorePhiK.length === 0}
							<span class="font-semibold text-amber-700">
								No selected wells have RCA core data — switch to Calculated Logs
								({projectData.drtLogPoroCurve} &amp; PERM).
							</span>
						{/if}
					{:else}
						Modelling <span class="mono-num font-semibold">{activeMeta.shortName}</span>
						and cutoff DRT labels strictly from
						<strong class="mono-num text-[var(--text-primary)]"
							>Calculated Logs ({projectData.drtLogPoroCurve} &amp; PERM)</strong
						>.
						{#if drtLogCurveWellsCount === 0 && projectData.wellsWithLogPhiK.length > 0}
							<span class="font-semibold text-amber-700">
								No selected wells have {projectData.drtLogPoroCurve} — will fall back
								to {projectData.drtLogPoroCurve === 'PHIE' ? 'PHIT' : 'PHIE'} or toggle
								above.
							</span>
						{:else if projectData.wellsWithLogPhiK.length === 0}
							<span class="font-semibold text-amber-700">
								No selected wells have both {projectData.drtLogPoroCurve} and PERM
								curves — switch to Core Data (CPORE &amp; CPERM).
							</span>
						{/if}
					{/if}
				</div>
			</div>

			<div class="grid grid-cols-4 gap-1">
				{#each [['fzi', 'FZI / RQI'], ['winland', 'Winland R35'], ['lucia', 'Lucia RFN'], ['vshale', 'Vshale']] as [m, lbl]}
					<button
						type="button"
						onclick={() => selectDrtMethod(m as DrtMethod)}
						class="h-6 rounded-sm border text-[10px] font-medium transition-colors {projectData.drtMethod ===
						m
							? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
					>
						{lbl}
					</button>
				{/each}
			</div>

			<div
				class="mt-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]"
			>
				<div class="mono-num font-semibold text-[var(--text-primary)]">
					{activeMeta.formula}
				</div>
				<p class="mt-0.5 leading-snug text-[var(--text-secondary)]">
					{activeMeta.description}
				</p>
			</div>

			{#if projectData.drtMethod === 'vshale'}
				<div
					class="mt-1.5 space-y-1.5 rounded-xs border border-blue-200/80 bg-blue-50/40 p-1.5 text-[10px]"
				>
					<div class="flex items-center justify-between gap-2">
						<span class="font-semibold text-[var(--text-primary)]">
							Shale / Clay Curve Input:
						</span>
						<select
							bind:value={projectData.drtVshCurve}
							class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10px] font-medium text-[var(--text-primary)]"
						>
							<option value="auto">Auto (VSHALE → VCLAY)</option>
							<option value="VSHALE">VSHALE (Total Shale)</option>
							<option value="VCLAY">VCLAY (Clay Volume)</option>
							<option value="VSH_GR">VSH_GR (Gamma Ray Vsh)</option>
							<option value="VSH_DN">VSH_DN (Neu-Den Vsh)</option>
						</select>
					</div>
					<label
						class="flex cursor-pointer items-center justify-between gap-2 text-[10px] font-medium text-[var(--text-primary)]"
					>
						<span>Apply Vshale Cutoffs Directly Across Full Well Logs</span>
						<input
							type="checkbox"
							bind:checked={projectData.drtPropagateVshToLogs}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
						/>
					</label>
					<div class="text-[9px] leading-snug text-[var(--text-secondary)]">
						{#if projectData.drtPropagateVshToLogs}
							Deterministically populates <span class="mono-num font-semibold"
								>ROCK_FLAG_CUTOFF</span
							> across all wells' continuous Vshale logs without requiring ML.
						{:else}
							Classifies strictly at the selected <span class="mono-num font-semibold"
								>{projectData.drtDataSource === 'core'
									? 'Core (CPORE & CPERM)'
									: `Log (${projectData.drtLogPoroCurve} & PERM)`}</span
							> depths (toggle above to apply directly across all log depths).
						{/if}
					</div>
				</div>
			{/if}

			<!-- Quick Crossplot View Switcher & Shading Mode -->
			<div class="mt-1.5 space-y-1">
				<div class="grid grid-cols-4 gap-0.5">
					{#each [['phi-k', 'Φ–K'], ['vsh-k', 'Vsh–K'], ['neuden-vsh', 'ΦN–ρb'], ['lorenz', 'Lorenz'], ['gmm', 'GMM'], ['carbonate', 'Φ_sec'], ['classifier', 'ML'], ['explain', 'Explain'], ['facies', 'Facies QC']] as [vKey, vLbl]}
						<button
							type="button"
							onclick={() => setPlotView(vKey as RockTypingPlotView)}
							class="h-5 rounded-xs border text-[9px] font-medium transition-colors {projectData.rockTypingPlotView ===
							vKey
								? 'border-slate-800 bg-slate-800 text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
						>
							{vLbl}
						</button>
					{/each}
				</div>
				{#if projectData.rockTypingPlotView === 'phi-k' || projectData.rockTypingPlotView === 'neuden-vsh'}
					<div class="flex items-center justify-between gap-1.5 pt-0.5 text-[9.5px]">
						<span class="font-medium text-[var(--text-secondary)]">Point Shading:</span>
						<div class="grid grid-cols-3 gap-1">
							{#each [['drt', 'DRT'], ['vshale', 'Vshale'], ['facies', 'Facies']] as [cKey, cLbl]}
								<button
									type="button"
									disabled={cKey === 'facies' && !hasFaciesData}
									title={cKey === 'facies' && !hasFaciesData
										? 'Import or enter geological Facies in Well & Ancillary → RCA first'
										: `Shade points by ${cLbl}`}
									onclick={() =>
										(projectData.rockTypingColorBy = cKey as RockTypingColorBy)}
									class="h-5 rounded-xs border px-2 text-[9px] font-medium transition-colors disabled:opacity-40 {projectData.rockTypingColorBy ===
									cKey
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									{cLbl}
								</button>
							{/each}
						</div>
					</div>
				{/if}
				{#if projectData.rockTypingPlotView === 'neuden-vsh'}
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[9px] leading-snug text-[var(--text-secondary)]">
						Sand–Shale line &amp; cutoff rays are for visual reference only — optimal groups (<span class="mono-num font-semibold">k</span>) and cutoffs are computed directly from the selected Vshale curve.
					</div>
				{/if}
			</div>
		</ParameterSection>

		<ParameterSection
			title="Automated Optimal Group & Cutoff Selection"
			badge={diagnostics?.optimal_k ? `Optimal k=${diagnostics.optimal_k}` : 'GMM / Lorenz'}
		>
			<div class="space-y-1.5">
				<div class="grid grid-cols-3 gap-1">
					{#each [['gmm', 'GMM (BIC/Sil)'], ['lorenz', 'Lorenz Inflect'], ['kmeans', 'k-Means']] as [cm, cmLbl]}
						<button
							type="button"
							onclick={() => selectCutoffMethod(cm as DrtCutoffMethod)}
							class="h-6 rounded-sm border text-[10px] font-medium transition-colors {projectData.drtCutoffMethod ===
							cm
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
						>
							{cmLbl}
						</button>
					{/each}
				</div>

				<div class="flex items-center justify-between gap-2">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							bind:checked={projectData.drtAutoK}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
						/>
						<span>Auto-Find Optimal Group Count (k)</span>
					</label>
					{#if projectData.drtCutoffMethod === 'gmm'}
						<select
							bind:value={projectData.drtGmmCriterion}
							title="GMM Optimal k Scoring Criterion"
							class="h-5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[10px] font-medium text-[var(--text-primary)]"
						>
							<option value="combined">BIC + Silhouette</option>
							<option value="bic">BIC Criterion</option>
							<option value="silhouette">Silhouette Only</option>
						</select>
					{/if}
				</div>

				{#if projectData.drtAutoK}
					<NumericScrubber
						label="Max Rock Type Groups (k_max)"
						bind:value={projectData.drtMaxClusters}
						unit="DRTs"
						min={3}
						max={8}
						step={1}
					/>
				{/if}

				<button
					type="button"
					disabled={projectData.isComputingMultiWell}
					onclick={() => executeRockTyping(true, Boolean(classifierDiag?.trained), false)}
					class="h-7 w-full rounded-sm border border-[var(--accent-primary)] bg-blue-50/80 text-[11px] font-semibold text-[var(--accent-primary)] transition-colors hover:bg-blue-100 disabled:opacity-50"
				>
					{projectData.drtCutoffMethod === 'lorenz'
						? `Auto-Detect Cutoffs via Lorenz Inflection${projectData.drtAutoK ? ' (Optimal k)' : ''}`
						: projectData.drtCutoffMethod === 'gmm'
							? `Auto-Detect Cutoffs via GMM (${projectData.drtGmmCriterion.toUpperCase()})`
							: `Auto-Detect Cutoffs via k-Means`}
				</button>

				{#if activeKScores.length > 0}
					<div
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
					>
						<div class="mb-1 flex items-center justify-between">
							<span class="font-semibold text-[var(--text-primary)]">
								{projectData.drtCutoffMethod === 'lorenz'
									? `Lorenz Inflection Scores (Lc = ${lorenzDiag?.lorenz_coeff ?? '—'})`
									: 'GMM Silhouette & BIC Scores by Group Count (k)'}
							</span>
							<span class="mono-num text-[9.5px] text-[var(--text-muted)]"
								>Click k to apply</span
							>
						</div>
						<div class="grid grid-cols-6 gap-1">
							{#each activeKScores as row}
								{@const isOptimal = row.k === diagnostics?.optimal_k}
								{@const isSelected =
									row.k === projectData.activeDrtCutoffs.length + 1}
								<button
									type="button"
									onclick={() => selectCandidateK(row.k)}
									title={`k=${row.k} DRTs | Silhouette=${row.silhouette} | BIC=${row.bic}${row.r2 !== undefined ? ` | R²=${row.r2}` : ''} | Score=${row.combined_score}`}
									class="flex flex-col items-center rounded-xs border px-1 py-0.5 transition-colors {isSelected
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: isOptimal
											? 'border-emerald-500 bg-emerald-50/70 text-emerald-800'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									<span class="mono-num text-[10px] font-bold">
										k={row.k}{isOptimal ? '★' : ''}
									</span>
									<span class="mono-num text-[9px] opacity-85">
										S:{Number(row.silhouette).toFixed(2)}
									</span>
								</button>
							{/each}
						</div>
					</div>
				{/if}
			</div>
		</ParameterSection>

		{#if projectData.drtMethod !== 'vshale'}
			<ParameterSection
				title="Carbonate Interparticle vs. Vuggy (Lucia RFN)"
				badge={hasSonicCurvesInProject ? 'Φ_sec = Φ_T − Φ_sonic' : 'Optional Sonic'}
			>
			<div class="space-y-1.5">
				<div
					class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px] text-[var(--text-secondary)]"
				>
					When sonic porosity (<span class="mono-num font-semibold">Φ_sonic</span> or
					<span class="mono-num font-semibold">DT/DTC</span>) is available, secondary
					vuggy porosity <span class="mono-num font-semibold">Φ_sec = Φ_T − Φ_sonic</span>
					is separated from matrix interparticle porosity
					<span class="mono-num font-semibold">Φ_ip = Φ_T − Φ_sec</span> for Lucia
					<span class="mono-num font-semibold">RFN</span> rock typing.
				</div>

				<label
					class="flex cursor-pointer items-center justify-between gap-2 text-[10.5px] font-medium text-[var(--text-primary)]"
				>
					<span>Use Interparticle Φ_ip (Φ_T − Φ_sonic) for RFN</span>
					<input
						type="checkbox"
						bind:checked={projectData.useInterparticlePorosity}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
					/>
				</label>

				{#if projectData.drtMethod !== 'lucia'}
					<label
						class="flex cursor-pointer items-center justify-between gap-2 text-[10.5px] font-medium text-[var(--text-primary)]"
					>
						<span>Override Vuggy Zones (Φ_sec ≥ Cutoff) with Lucia RFN</span>
						<input
							type="checkbox"
							bind:checked={projectData.luciaVuggyOverride}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
						/>
					</label>
				{/if}

				<NumericScrubber
					label="Vuggy Φ_sec Override Cutoff"
					bind:value={projectData.phiSecCutoff}
					unit="v/v"
					min={0.005}
					max={0.15}
					step={0.005}
				/>

				<NumericScrubber
					label="Carbonate Matrix Δt_ma (Wyllie)"
					bind:value={projectData.dtMatrix}
					unit="μs/ft"
					min={40.0}
					max={65.0}
					step={0.5}
				/>

				{#if carbonateDiag}
					<div
						class="flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]"
					>
						<span class="text-[var(--text-secondary)]">
							{#if carbonateDiag.has_sonic_data}
								Vuggy pts (<span class="mono-num"
									>Φ_sec ≥ {projectData.phiSecCutoff}</span
								>):
								<strong class="mono-num text-[var(--text-primary)]"
									>{carbonateDiag.vuggy_count}</strong
								>
								{#if projectData.luciaVuggyOverride && projectData.drtMethod !== 'lucia'}
									· Overridden:
									<strong class="mono-num text-amber-700"
										>{carbonateDiag.override_count}</strong
									>
								{/if}
							{:else}
								No DT/PHIS/PHI_SEC curves found in active wells
							{/if}
						</span>
						{#if carbonateDiag.mean_phi_sec !== null && carbonateDiag.mean_phi_sec !== undefined}
							<button
								type="button"
								onclick={() => setPlotView('carbonate')}
								class="mono-num font-semibold text-[var(--accent-primary)] hover:underline"
							>
								Mean Φ_sec: {Number(carbonateDiag.mean_phi_sec).toFixed(3)} →
							</button>
						{/if}
					</div>
				{/if}
			</div>
		</ParameterSection>
		{/if}

		<ParameterSection
			title={activeMeta.cutoffTitle}
			badge={`${projectData.activeDrtCutoffs.length + 1} DRTs`}
		>
			<div class="space-y-1">
				{#each projectData.activeDrtCutoffs as _, i}
					<div class="flex items-center gap-1">
						<div class="flex-1">
							{#if projectData.drtMethod === 'winland'}
								<NumericScrubber
									label={`${activeMeta.cutoffLabel} ${i + 1}`}
									bind:value={projectData.winlandCutoffs[i]}
									unit={activeMeta.unit}
									min={activeMeta.min}
									max={activeMeta.max}
									step={activeMeta.step}
								/>
							{:else if projectData.drtMethod === 'lucia'}
								<NumericScrubber
									label={`${activeMeta.cutoffLabel} ${i + 1}`}
									bind:value={projectData.luciaCutoffs[i]}
									unit={activeMeta.unit}
									min={activeMeta.min}
									max={activeMeta.max}
									step={activeMeta.step}
								/>
							{:else if projectData.drtMethod === 'vshale'}
								<NumericScrubber
									label={`${activeMeta.cutoffLabel} ${i + 1}`}
									bind:value={projectData.vshaleCutoffs[i]}
									unit={activeMeta.unit}
									min={activeMeta.min}
									max={activeMeta.max}
									step={activeMeta.step}
								/>
							{:else}
								<NumericScrubber
									label={`${activeMeta.cutoffLabel} ${i + 1}`}
									bind:value={projectData.fziCutoffs[i]}
									unit={activeMeta.unit}
									min={activeMeta.min}
									max={activeMeta.max}
									step={activeMeta.step}
								/>
							{/if}
						</div>
						<button
							type="button"
							title="Remove cutoff"
							onclick={() => removeCutoff(i)}
							class="flex h-7 w-6 shrink-0 items-center justify-center rounded-sm border border-[var(--border-hairline)] text-xs text-[var(--text-muted)] hover:bg-red-50 hover:text-red-600"
						>
							×
						</button>
					</div>
				{/each}
			</div>

			<div class="mt-1.5 flex items-center gap-1.5">
				<button
					type="button"
					onclick={addCutoff}
					class="h-6 flex-1 rounded-sm border border-dashed border-[var(--border-hairline)] bg-[var(--bg-app)] text-[10.5px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
				>
					{activeMeta.addLabel}
				</button>
				<button
					type="button"
					onclick={async () => {
						await projectData.persistProjectParams([], ['rock-typing']);
						appStatus.success(
							`Saved ${activeMeta.shortName} cutoffs for ${zoneSelectionLabel(workbench.selectedZones)} ✓`
						);
					}}
					class="h-6 rounded-sm border border-emerald-600 bg-emerald-50 px-2 text-[10px] font-medium text-emerald-800 hover:bg-emerald-100"
					title="Save cutoffs and settings for the active zone selection"
				>
					Save Cutoffs
				</button>
			</div>

			<!-- Non-Reservoir Gate (ROCK_FLAG = 0 / DRT 0) -->
			<div
				class="mt-2 space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
			>
				<label
					class="flex cursor-pointer items-center justify-between gap-2 font-semibold text-[var(--text-primary)]"
				>
					<span class="flex items-center gap-1.5">
						<span
							style="background-color: {getRockTypeColor(0)}"
							class="inline-block h-2.5 w-2.5 rounded-full"
						></span>
						<span>Include Non-Reservoir Flag (DRT 0 / ROCK_FLAG = 0)</span>
					</span>
					<input
						type="checkbox"
						bind:checked={projectData.drtIncludeNonReservoir}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
					/>
				</label>
				<div class="text-[9.5px] text-[var(--text-secondary)]">
					Separates tight/shale/coal intervals into <strong>DRT 0 (Non-Reservoir)</strong>
					so
					<strong>DRT 1..{projectData.activeDrtCutoffs.length + 1}</strong> remain strictly
					reservoir flow units and non-reservoir intervals are excluded from Perm Transform
					&amp; SHF regressions.
				</div>
				{#if projectData.drtIncludeNonReservoir}
					<div class="space-y-1 pt-0.5">
						<NumericScrubber
							label={`Min Reservoir Porosity (${projectData.drtLogPoroCurve} Cutoff)`}
							bind:value={projectData.drtNonResPhitCutoff}
							unit="v/v"
							min={0.0}
							max={0.2}
							step={0.005}
						/>
						<NumericScrubber
							label="Max Reservoir Vshale / Vclay Cutoff"
							bind:value={projectData.drtNonResVshCutoff}
							unit="v/v"
							min={0.1}
							max={1.0}
							step={0.05}
						/>
						<NumericScrubber
							label="Min Reservoir Permeability (PERM Cutoff)"
							bind:value={projectData.drtNonResPermCutoff}
							unit="mD"
							min={0.0}
							max={10.0}
							step={0.01}
						/>
					</div>
				{/if}
			</div>
		</ParameterSection>

		<ParameterSection
			title="ML Model Selection &amp; Propagation"
			badge={classifierDiag?.propagated
				? `Propagated (${projectData.drtPropagationMode === 'full_ml' ? 'Full ML' : 'ML Fill'}) ✓`
				: savedModelsList.length > 0
					? `${savedModelsList.length} Saved`
					: 'Select Model'}
		>
			<div class="space-y-2">
				<!-- 1) Select Saved Classifier Model or Jump to Standalone RT Classifier Trainer -->
				<div
					class="space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
				>
					<div class="flex items-center justify-between gap-1">
						<span class="font-semibold text-[var(--text-primary)]">
							1. Select Classifier Model ({savedModelsList.length} Saved)
						</span>
					</div>

					{#if savedModelsList.length > 0}
						<div class="max-h-40 space-y-1 overflow-y-auto">
							{#each savedModelsList as sm}
								{@const isActiveModel =
									projectData.drtSelectedSavedModelKey === sm.model_key ||
									classifierDiag?.saved_model_key === sm.model_key}
								{@const smAcc =
									sm.metrics?.accuracy !== undefined
										? `${(Number(sm.metrics.accuracy) * 100).toFixed(1)}%`
										: '—'}
								{@const smF1 =
									sm.metrics?.f1_weighted !== undefined
										? Number(sm.metrics.f1_weighted).toFixed(2)
										: '—'}
								{@const smKappa =
									sm.metrics?.cohen_kappa !== undefined
										? Number(sm.metrics.cohen_kappa).toFixed(2)
										: '—'}
								<div
									class="rounded-xs border p-1 transition-colors {isActiveModel
										? 'border-[var(--accent-primary)] bg-blue-50/60'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)]'}"
								>
									<div class="flex items-center justify-between gap-1">
										<span
											class="truncate font-semibold text-[var(--text-primary)]"
											title={sm.model_name}
										>
											{sm.model_name}
										</span>
										<div class="flex shrink-0 items-center gap-1">
											<button
												type="button"
												onclick={() => inspectSavedClassifierModel(sm)}
												class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 py-0.5 text-[9px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
												title="Plot saved Contingency Matrix on crossplot"
											>
												CM
											</button>
											<button
												type="button"
												disabled={projectData.isComputingMultiWell}
												onclick={() =>
													applySavedClassifierModel(sm.model_key)}
												class="rounded-xs border border-emerald-600 bg-emerald-600 px-1.5 py-0.5 text-[9px] font-semibold text-white hover:opacity-95 disabled:opacity-50"
												title="Propagate DRTs using this saved classifier"
											>
												{isActiveModel && classifierDiag?.propagated
													? 'Active ✓'
													: 'Propagate'}
											</button>
										</div>
									</div>
									<div
										class="mt-0.5 flex flex-wrap items-center justify-between gap-1 text-[9px] text-[var(--text-secondary)]"
									>
										<span class="mono-num flex items-center gap-1">
											<span
												class="py-0.2 rounded-xs px-1 text-[8px] font-semibold {sm.data_source ===
												'log'
													? 'bg-indigo-100/80 text-indigo-800'
													: 'bg-amber-100/80 text-amber-800'}"
											>
												{sm.data_source === 'log'
													? 'Log: PHIT/PERM'
													: 'Core: CPORE/CPERM'}
											</span>
											<span>{(sm.features_used ?? []).join('·')}</span>
										</span>
										<span
											class="mono-num font-medium text-[var(--text-primary)]"
										>
											Acc:{smAcc} · F1:{smF1} · κ:{smKappa}
										</span>
									</div>
								</div>
							{/each}
						</div>
					{:else if classifierDiag?.trained}
						<div
							class="flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[9.5px]"
						>
							<span>
								In-memory model ({(classifierDiag.features_used ?? []).join('+')}) ·
								Acc:
								<strong class="mono-num"
									>{(Number(classifierDiag.metrics?.accuracy ?? 0) * 100).toFixed(
										1
									)}%</strong
								>
							</span>
							<button
								type="button"
								disabled={projectData.isComputingMultiWell}
								onclick={() => executeRockTyping(false, true, true)}
								class="rounded-xs border border-emerald-600 bg-emerald-600 px-1.5 py-0.5 text-[9px] font-semibold text-white hover:opacity-95 disabled:opacity-50"
							>
								Propagate
							</button>
						</div>
					{:else}
						<div
							class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-[9.5px] text-[var(--text-secondary)]"
						>
							No saved Rock Type classifier models yet. Use the <strong
								>[DRT] RT Classifier</strong
							> standalone module to train, validate with a Contingency Matrix, and save
							a model.
						</div>
					{/if}
				</div>

				<!-- 2) Focused / Filtered Interval Propagation Scope -->
				<div
					class="space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
				>
					<label
						class="flex cursor-pointer items-center justify-between gap-2 font-semibold text-[var(--text-primary)]"
					>
						<span>2. Propagate at Focused / Filtered Intervals Only</span>
						<input
							type="checkbox"
							bind:checked={projectData.drtPropagateFocusedOnly}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] accent-[var(--accent-primary)]"
						/>
					</label>
					<div class="text-[9.5px] text-[var(--text-secondary)]">
						Restricts ML DRT propagation to active zone filters, depth filter bounds,
						and evaluated reservoir intervals.
					</div>
					{#if projectData.orderedZones.length > 0}
						<div class="pt-0.5">
							<ZoneFilterPicker
								zones={projectData.orderedZones}
								selected={workbench.selectedZones}
								onchange={(next) => workbench.setZoneNames(next)}
								variant="chips"
								compact
								showAllZonesChip
								depthUnit={depthDisplay.unit}
								title="Zones:"
							/>
						</div>
					{/if}
					{#if classifierDiag?.focused_interval}
						{@const fi = classifierDiag.focused_interval}
						<div
							class="flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9px] text-[var(--text-secondary)]"
						>
							<span>
								Focused samples:
								<strong class="mono-num text-[var(--text-primary)]"
									>{fi.focused_samples} / {fi.total_well_samples}</strong
								>
								{#if fi.excluded_samples > 0}
									<span class="text-[var(--text-muted)]"
										>({fi.excluded_samples} excluded)</span
									>
								{/if}
							</span>
							{#if fi.min_depth !== null && fi.max_depth !== null}
								<span class="mono-num font-medium text-[var(--text-primary)]">
									{depthFromMeters(fi.min_depth, depthDisplay.unit).toFixed(1)}–{depthFromMeters(
										fi.max_depth,
										depthDisplay.unit
									).toFixed(1)}
									{depthDisplay.unit}
								</span>
							{/if}
						</div>
					{/if}
				</div>

				<!-- 3) Comparison of Cutoff ROCK_FLAG vs ML Predicted ROCK_FLAG & Workflow Selection -->
				{#if classifierDiag?.comparison}
					{@const comp = classifierDiag.comparison}
					<div
						class="space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
					>
						<div class="flex items-center justify-between">
							<span class="font-semibold text-[var(--text-primary)]">
								3. Cutoff vs. ML ROCK_FLAG Comparison
							</span>
							<span class="mono-num text-[9px] font-semibold text-emerald-700">
								Agree: {(Number(comp.exact_agreement ?? 0) * 100).toFixed(1)}% (±1: {(
									Number(comp.within_one_agreement ?? 0) * 100
								).toFixed(1)}%)
							</span>
						</div>

						<div class="grid grid-cols-3 gap-1 text-center text-[9px]">
							<div
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0.5"
							>
								<div class="text-[8.5px] text-[var(--text-muted)]">
									Pure Cutoffs
								</div>
								<div class="mono-num font-bold text-[var(--text-primary)]">
									{comp.cutoff_total} pts
								</div>
							</div>
							<div
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0.5"
							>
								<div class="text-[8.5px] text-[var(--text-muted)]">ML Focused</div>
								<div class="mono-num font-bold text-[var(--text-primary)]">
									{comp.ml_total} pts
								</div>
							</div>
							<div
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0.5"
							>
								<div class="text-[8.5px] text-[var(--text-muted)]">
									Uncored Filled
								</div>
								<div class="mono-num font-bold text-emerald-700">
									+{comp.uncored_filled_count} pts
								</div>
							</div>
						</div>

						{#if activeWellPropSummary}
							<div
								class="rounded-xs border border-slate-200 bg-[var(--bg-surface)] px-1.5 py-1 text-[9px] text-[var(--text-secondary)]"
							>
								<div class="flex items-center justify-between gap-1">
									<span class="font-semibold text-[var(--text-primary)]">
										Active well ({activeWellPropSummary.wellId}):
									</span>
									<span class="mono-num font-semibold text-[var(--text-primary)]">
										{activeWellPropSummary.total.toLocaleString()} pts
									</span>
								</div>
								<div class="mt-0.5 flex flex-wrap items-center justify-between gap-1">
									<span class="mono-num">
										<strong class="text-emerald-700"
											>{activeWellPropSummary.resCount.toLocaleString()}</strong
										>
										Res ({activeWellPropSummary.resPct}%) ·
										<strong class="text-slate-600"
											>{activeWellPropSummary.nonResCount.toLocaleString()}</strong
										>
										DRT 0 ({activeWellPropSummary.nonResPct}%)
									</span>
									{#if activeWellPropSummary.resMinM !== null && activeWellPropSummary.resMaxM !== null}
										<span
											class="mono-num text-[8.5px] text-[var(--text-muted)]"
											title="Depth range where DRT 1+ reservoir rock types occur in this well"
										>
											Res: {depthFromMeters(
												activeWellPropSummary.resMinM,
												depthDisplay.unit
											).toFixed(0)}–{depthFromMeters(
												activeWellPropSummary.resMaxM,
												depthDisplay.unit
											).toFixed(0)}
											{depthDisplay.unit}
										</span>
									{/if}
								</div>
							</div>
						{/if}

						{#if Array.isArray(classifierDiag?.unevaluated_wells) && classifierDiag.unevaluated_wells.length > 0 && Number(classifierDiag.unevaluated_ml_total ?? 0) > 0}
							<div
								class="rounded-xs border border-amber-200 bg-amber-50/80 px-1.5 py-1 text-[8.5px] leading-snug text-amber-900"
								title={classifierDiag.unevaluated_wells.join(', ')}
							>
								<strong>{classifierDiag.unevaluated_wells.length} unevaluated well{classifierDiag.unevaluated_wells.length === 1 ? '' : 's'}</strong>
								lack PHIT/VSHALE (non-res gate skipped &amp; missing features imputed):
								<span class="mono-num font-semibold"
									>{Number(classifierDiag.unevaluated_ml_res_count ?? 0).toLocaleString()}</span
								>
								Res /
								<span class="mono-num"
									>{Number(classifierDiag.unevaluated_ml_total ?? 0).toLocaleString()}</span
								>
								total pts in the field summary.
							</div>
						{/if}

						{#if comp.per_drt?.length}
							<div class="overflow-x-auto">
								<table class="w-full border-collapse text-center text-[9px]">
									<thead>
										<tr
											class="border-b border-[var(--border-hairline)] text-[var(--text-muted)]"
										>
											<th class="px-1 py-0.5 text-left font-medium">Group</th>
											<th class="px-1 py-0.5 font-medium">Cutoffs</th>
											<th class="px-1 py-0.5 font-medium">ML Pred</th>
											<th class="px-1 py-0.5 font-medium">Cut+ML</th>
											<th class="px-1 py-0.5 font-medium">Δ(ML−Cut)</th>
										</tr>
									</thead>
									<tbody>
										{#each comp.per_drt as row}
											<tr
												class="border-b border-[var(--border-hairline)] last:border-b-0"
											>
												<td
													class="mono-num px-1 py-0.5 text-left font-semibold"
												>
													<span
														style="background-color: {getRockTypeColor(
															row.drt
														)}"
														class="mr-1 inline-block h-2 w-2 rounded-full"
													></span>{Number(row.drt) === 0
														? 'DRT 0 (Non-Res)'
														: `DRT ${row.drt}`}
												</td>
												<td class="mono-num px-1 py-0.5">
													{row.cutoff_count}
													<span
														class="text-[8.5px] text-[var(--text-muted)]"
														>({row.cutoff_pct}%)</span
													>
												</td>
												<td class="mono-num px-1 py-0.5">
													{row.ml_count}
													<span
														class="text-[8.5px] text-[var(--text-muted)]"
														>({row.ml_pct}%)</span
													>
												</td>
												<td class="mono-num px-1 py-0.5 font-medium">
													{row.hybrid_count}
												</td>
												<td
													class="mono-num px-1 py-0.5 font-semibold {row.delta_count >
													0
														? 'text-emerald-700'
														: row.delta_count < 0
															? 'text-amber-700'
															: 'text-[var(--text-muted)]'}"
												>
													{row.delta_count > 0
														? `+${row.delta_count}`
														: row.delta_count}
												</td>
											</tr>
										{/each}
									</tbody>
								</table>
							</div>
						{/if}

						<!-- Active ROCK_FLAG Selector for Next Workflow -->
						<div class="space-y-1 pt-0.5">
							<div class="text-[9.5px] font-semibold text-[var(--text-primary)]">
								4. Select Active ROCK_FLAG for Next Workflow (Perm Transform &amp;
								SHF):
							</div>
							<div class="grid grid-cols-3 gap-1">
								<button
									type="button"
									disabled={projectData.isComputingMultiWell}
									onclick={() => selectRockFlagSourceForWorkflow('cutoff_only')}
									class="flex flex-col items-center rounded-xs border px-1 py-1 text-center transition-colors {projectData.drtPropagationMode ===
										'cutoff_only' || !projectData.drtClassifierPropagated
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
									title="Use purely cutoff-binned ROCK_FLAG_CUTOFF for downstream Perm Transform and SHF"
								>
									<span class="text-[9.5px]">Pure Cutoffs</span>
									<span class="mono-num text-[8.5px] opacity-80"
										>{comp.cutoff_total} pts</span
									>
								</button>
								<button
									type="button"
									disabled={projectData.isComputingMultiWell}
									onclick={() => selectRockFlagSourceForWorkflow('fill_missing')}
									class="flex flex-col items-center rounded-xs border px-1 py-1 text-center transition-colors {projectData.drtClassifierPropagated &&
									projectData.drtPropagationMode === 'fill_missing'
										? 'border-emerald-600 bg-emerald-50 font-semibold text-emerald-800'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
									title="Keep cutoff DRTs where available and fill uncored focused intervals with ML predictions"
								>
									<span class="text-[9.5px]">Cutoffs + ML Fill</span>
									<span class="mono-num text-[8.5px] opacity-80">
										{comp.cutoff_total + comp.uncored_filled_count} pts
									</span>
								</button>
								<button
									type="button"
									disabled={projectData.isComputingMultiWell}
									onclick={() => selectRockFlagSourceForWorkflow('full_ml')}
									class="flex flex-col items-center rounded-xs border px-1 py-1 text-center transition-colors {projectData.drtClassifierPropagated &&
									projectData.drtPropagationMode === 'full_ml'
										? 'border-emerald-600 bg-emerald-50 font-semibold text-emerald-800'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
									title="Use ML predicted ROCK_FLAG_ML across the entire focused interval"
								>
									<span class="text-[9.5px]">Full ML Pred</span>
									<span class="mono-num text-[8.5px] opacity-80"
										>{comp.ml_total} pts</span
									>
								</button>
							</div>
						</div>
					</div>
				{:else}
					<!-- Active ROCK_FLAG Selector even before ML propagation -->
					<div
						class="space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]"
					>
						<div class="text-[9.5px] font-semibold text-[var(--text-primary)]">
							3. Active ROCK_FLAG for Next Workflow (Perm Transform &amp; SHF):
						</div>
						<div class="grid grid-cols-3 gap-1">
							<button
								type="button"
								disabled={projectData.isComputingMultiWell}
								onclick={() => selectRockFlagSourceForWorkflow('cutoff_only')}
								class="flex flex-col items-center rounded-xs border px-1 py-1 text-center transition-colors {projectData.drtPropagationMode ===
									'cutoff_only' || !projectData.drtClassifierPropagated
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
							>
								<span class="text-[9.5px]">Pure Cutoffs</span>
								<span class="text-[8.5px] opacity-80">Active</span>
							</button>
							<button
								type="button"
								disabled={projectData.isComputingMultiWell ||
									(!projectData.drtSelectedSavedModelKey &&
										!savedModelsList[0]?.model_key &&
										!classifierDiag?.trained)}
								onclick={() => {
									const keyToUse =
										projectData.drtSelectedSavedModelKey ||
										savedModelsList[0]?.model_key ||
										'';
									if (keyToUse) {
										projectData.drtPropagationMode = 'fill_missing';
										void applySavedClassifierModel(keyToUse);
									} else {
										void selectRockFlagSourceForWorkflow('fill_missing');
									}
								}}
								class="flex flex-col items-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-1 text-center text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
							>
								<span class="text-[9.5px]">Cutoffs + ML Fill</span>
								<span class="text-[8.5px] opacity-80">Propagate</span>
							</button>
							<button
								type="button"
								disabled={projectData.isComputingMultiWell ||
									(!projectData.drtSelectedSavedModelKey &&
										!savedModelsList[0]?.model_key &&
										!classifierDiag?.trained)}
								onclick={() => {
									const keyToUse =
										projectData.drtSelectedSavedModelKey ||
										savedModelsList[0]?.model_key ||
										'';
									if (keyToUse) {
										projectData.drtPropagationMode = 'full_ml';
										void applySavedClassifierModel(keyToUse);
									} else {
										void selectRockFlagSourceForWorkflow('full_ml');
									}
								}}
								class="flex flex-col items-center rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-1 text-center text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
							>
								<span class="text-[9.5px]">Full ML Pred</span>
								<span class="text-[8.5px] opacity-80">Propagate</span>
							</button>
						</div>
					</div>
				{/if}
			</div>
		</ParameterSection>

		{#if projectData.rockTypingResult}
			<ParameterSection
				title="Geological Facies Comparison (1..N)"
				badge={hasFaciesData
					? `${faciesDiag.n_unique_facies} facies · ${faciesDiag.n_overlap} plugs${
							faciesDiag.metrics?.spearman_rho != null
								? ` · ρ=${Number(faciesDiag.metrics.spearman_rho).toFixed(2)}`
								: ''
						}`
					: 'No Core Facies'}
				defaultOpen={hasFaciesData}
			>
				{#if hasFaciesData}
					<div class="space-y-1.5 text-[10px]">
						<div class="flex flex-wrap items-center justify-between gap-1">
							<span class="text-[9.5px] text-[var(--text-secondary)]">
								Ordinal rank <strong class="text-[var(--text-primary)]">1..N</strong> (lower = better quality; ties group sub-facies)
							</span>
							<div class="flex items-center gap-1">
								<button
									type="button"
									disabled={projectData.isComputingMultiWell}
									onclick={() => autoRankFaciesBy('fzi')}
									title="Auto-rank string facies 1..N descending by median FZI"
									class="h-5 rounded-xs border px-1.5 text-[9px] font-medium transition-colors disabled:opacity-45 {projectData.faciesAutoRankBy ===
									'fzi'
										? 'border-[var(--accent-primary)] bg-blue-50 text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									Auto: FZI
								</button>
								<button
									type="button"
									disabled={projectData.isComputingMultiWell}
									onclick={() => autoRankFaciesBy('perm')}
									title="Auto-rank string facies 1..N descending by geometric-mean permeability"
									class="h-5 rounded-xs border px-1.5 text-[9px] font-medium transition-colors disabled:opacity-45 {projectData.faciesAutoRankBy ===
									'perm'
										? 'border-[var(--accent-primary)] bg-blue-50 text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
								>
									Auto: K
								</button>
								<button
									type="button"
									onclick={() => setPlotView('facies')}
									class="h-5 rounded-xs border border-blue-200 bg-blue-50 px-1.5 text-[9px] font-semibold text-blue-700 hover:bg-blue-100"
								>
									Facies QC →
								</button>
							</div>
						</div>

						<!-- Ordinal Agreement Metrics -->
						{#if faciesDiag.metrics}
							{@const fm = faciesDiag.metrics}
							<div
								class="grid grid-cols-3 gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[9.5px]"
							>
								<div
									class="flex flex-col"
									title="Spearman rank correlation between ordinal Facies rank (1..N) and estimated DRT (higher positive = stronger monotonic alignment)"
								>
									<span class="text-[8.5px] text-[var(--text-muted)]">Spearman ρ</span>
									<span class="mono-num font-semibold text-[var(--text-primary)]">
										{fm.spearman_rho != null ? Number(fm.spearman_rho).toFixed(3) : '—'}
									</span>
								</div>
								<div
									class="flex flex-col"
									title="Kendall rank correlation τb between ordinal Facies rank and estimated DRT"
								>
									<span class="text-[8.5px] text-[var(--text-muted)]">Kendall τb</span>
									<span class="mono-num font-semibold text-[var(--text-primary)]">
										{fm.kendall_tau != null ? Number(fm.kendall_tau).toFixed(3) : '—'}
									</span>
								</div>
								<div
									class="flex flex-col"
									title="Quadratic weighted Cohen's κ penalizing large ordinal rank discrepancies"
								>
									<span class="text-[8.5px] text-[var(--text-muted)]">Weighted κ</span>
									<span class="mono-num font-semibold text-[var(--text-primary)]">
										{fm.weighted_kappa != null ? Number(fm.weighted_kappa).toFixed(3) : '—'}
									</span>
								</div>
								<div
									class="flex flex-col"
									title="Exact rank-to-DRT match percentage"
								>
									<span class="text-[8.5px] text-[var(--text-muted)]">Exact Match</span>
									<span class="mono-num font-semibold text-[var(--text-primary)]">
										{fm.exact_agreement_pct != null ? `${fm.exact_agreement_pct}%` : '—'}
									</span>
								</div>
								<div
									class="flex flex-col"
									title="Percentage of plugs within ±1 ordinal class of estimated DRT"
								>
									<span class="text-[8.5px] text-[var(--text-muted)]">Within ±1</span>
									<span class="mono-num font-semibold text-emerald-700">
										{fm.within_one_agreement_pct != null
											? `${fm.within_one_agreement_pct}%`
											: '—'}
									</span>
								</div>
								<div
									class="flex flex-col"
									title="Normalized Mutual Information (0..1) and Cramér's V measuring scale-free facies-to-DRT association"
								>
									<span class="text-[8.5px] text-[var(--text-muted)]">NMI / V</span>
									<span class="mono-num font-semibold text-[var(--text-primary)]">
										{fm.nmi != null ? Number(fm.nmi).toFixed(2) : '—'} / {fm.cramers_v != null
											? Number(fm.cramers_v).toFixed(2)
											: '—'}
									</span>
								</div>
							</div>
						{/if}

						<!-- Editable Ordinal Mapping Table -->
						<div class="overflow-x-auto rounded-xs border border-[var(--border-hairline)]">
							<table class="w-full border-collapse text-left text-[9.5px]">
								<thead class="bg-[var(--bg-subtle)] text-[8.5px] text-[var(--text-secondary)]">
									<tr>
										<th class="px-1.5 py-1">Rank</th>
										<th class="px-1.5 py-1">Facies</th>
										<th class="px-1 py-1 text-right">n</th>
										<th class="px-1 py-1 text-right">FZI</th>
										<th class="px-1 py-1 text-right">K (mD)</th>
										<th class="px-1.5 py-1 text-right">Dom. DRT</th>
									</tr>
								</thead>
								<tbody class="divide-y divide-[var(--border-hairline)] bg-[var(--bg-surface)]">
									{#each faciesDiag.per_facies ?? [] as row (row.facies)}
										<tr class="hover:bg-slate-50/70">
											<td class="px-1 py-0.5 whitespace-nowrap">
												<div class="inline-flex items-center gap-0.5">
													<input
														type="number"
														min="1"
														step="1"
														value={projectData.faciesRankMap[row.facies] ?? row.rank}
														onchange={(e) =>
															handleFaciesRankInput(row.facies, e.currentTarget.value)}
														class="mono-num h-5 w-9 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-center text-[9.5px] font-semibold"
													/>
													<button
														type="button"
														title="Move better (lower rank)"
														disabled={(projectData.faciesRankMap[row.facies] ?? row.rank) <= 1}
														onclick={() => shiftFaciesRank(row.facies, -1)}
														class="h-5 w-4 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] text-[8.5px] leading-none hover:bg-slate-200 disabled:opacity-35"
													>
														↑
													</button>
													<button
														type="button"
														title="Move poorer (higher rank)"
														onclick={() => shiftFaciesRank(row.facies, 1)}
														class="h-5 w-4 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] text-[8.5px] leading-none hover:bg-slate-200"
													>
														↓
													</button>
												</div>
											</td>
											<td class="max-w-[90px] truncate px-1.5 py-0.5 font-medium text-[var(--text-primary)]" title={row.facies}>
												<span class="inline-flex items-center gap-1">
													<span
														style="background-color: {getRockTypeColor(row.rank)}"
														class="inline-block h-2 w-2 shrink-0 rounded-full"
													></span>
													<span class="truncate">{row.facies}</span>
												</span>
											</td>
											<td class="mono-num px-1 py-0.5 text-right text-[var(--text-secondary)]">
												{row.count}
											</td>
											<td class="mono-num px-1 py-0.5 text-right text-[var(--text-secondary)]">
												{row.median_fzi != null ? Number(row.median_fzi).toFixed(2) : '—'}
											</td>
											<td class="mono-num px-1 py-0.5 text-right text-[var(--text-secondary)]">
												{row.geom_mean_perm != null
													? Number(row.geom_mean_perm) >= 10
														? Number(row.geom_mean_perm).toFixed(1)
														: Number(row.geom_mean_perm).toFixed(2)
													: '—'}
											</td>
											<td class="mono-num px-1.5 py-0.5 text-right whitespace-nowrap">
												{#if row.dominant_drt != null}
													<span class="font-semibold text-[var(--text-primary)]">
														{Number(row.dominant_drt) === 0
															? 'DRT 0'
															: `DRT ${row.dominant_drt}`}
													</span>
													{#if row.purity_pct != null}
														<span class="text-[8.5px] text-[var(--text-muted)]">
															({row.purity_pct}%)
														</span>
													{/if}
												{:else}
													—
												{/if}
											</td>
										</tr>
									{/each}
								</tbody>
							</table>
						</div>

						<!-- Optional CORE_FACIES_CODE curve persistence -->
						<label
							class="flex cursor-pointer items-center gap-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[9.5px] text-[var(--text-secondary)]"
							title="When clicking Save All Wells, also write the ordinal CORE_FACIES_CODE (1..N) curve alongside ROCK_FLAG"
						>
							<input
								type="checkbox"
								bind:checked={projectData.saveCoreFaciesCode}
								class="h-3 w-3 rounded-xs accent-[var(--accent-primary)]"
							/>
							<span>
								Also save <span class="mono-num font-semibold text-[var(--text-primary)]">CORE_FACIES_CODE</span> curve on Save All Wells
							</span>
						</label>
					</div>
				{:else}
					<div class="text-[9.5px] leading-snug text-[var(--text-muted)]">
						No geological <span class="mono-num font-semibold">Facies</span> labels found on RCA plugs in the selected wells/zones. Import or edit Facies in <strong>Well &amp; Ancillary → RCA</strong> to compare against estimated DRTs.
					</div>
				{/if}
			</ParameterSection>
		{/if}

		{#if projectData.rockTypingResult?.rock_type_counts}
			<ParameterSection
				title="Active Discrete Rock Type (DRT) Counts"
				badge="{(projectData.rockTypingResult.data_source ?? projectData.drtDataSource) ===
				'log'
					? `Log: ${projectData.rockTypingResult.poro_label ?? projectData.drtLogPoroCurve} & PERM`
					: 'Core: CPORE & CPERM'} · {projectData.drtClassifierPropagated
					? projectData.drtPropagationMode === 'full_ml'
						? 'Full ML Predicted'
						: `${activeMeta.shortName} + ML Fill`
					: projectData.luciaVuggyOverride && projectData.drtMethod !== 'lucia'
						? `${activeMeta.shortName} + RFN Override`
						: diagnostics?.direct_vsh_log_propagated
							? `${activeMeta.shortName} Direct Log Cutoffs`
							: `${activeMeta.shortName} Cutoffs Only`}"
			>
				{#if phiKSepDiag && phiKSepDiag.grouped_r2 !== null && phiKSepDiag.grouped_r2 !== undefined}
					<div
						class="mb-1.5 flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]"
					>
						<span class="text-[var(--text-secondary)]">Φ–log₁₀(K) Separation R²:</span>
						<span class="mono-num font-semibold text-[var(--text-primary)]">
							Global {Number(phiKSepDiag.global_r2 ?? 0).toFixed(2)} → Grouped
							<strong class="text-emerald-700"
								>{Number(phiKSepDiag.grouped_r2).toFixed(2)}</strong
							>
							{#if Number(phiKSepDiag.r2_gain ?? 0) > 0}
								<span class="text-[9.5px] text-emerald-700">
									(+{Number(phiKSepDiag.r2_gain).toFixed(2)})
								</span>
							{/if}
						</span>
					</div>
				{/if}
				<div class="space-y-1">
					{#each Object.entries(projectData.rockTypingResult.rock_type_counts) as [drt, count]}
						{@const rangeLbl = formatDrtRange(drt)}
						<div
							class="flex h-6 items-center justify-between rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 text-xs"
						>
							<span class="flex items-center gap-1.5 font-medium">
								<span
									style="background-color: {getRockTypeColor(drt)}"
									class="inline-block h-2.5 w-2.5 rounded-full"
								></span>
								<span>{Number(drt) === 0 ? 'DRT 0 (Non-Res)' : `DRT ${drt}`}</span>
								{#if rangeLbl}
									<span
										class="mono-num text-[10px] font-normal text-[var(--text-muted)]"
									>
										({rangeLbl})
									</span>
								{/if}
							</span>
							<span class="mono-num font-semibold text-[var(--text-primary)]"
								>{count} pts</span
							>
						</div>
					{/each}
				</div>
			</ParameterSection>
		{/if}

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={rockTypingProvenanceEnvelope}
				title="Rock Typing (DRT) Equation & Provenance"
				scopeLevel="project"
				draftParams={rockTypingDraftParams}
				runHistory={projectData.getModuleRunHistory(['rock_typing', 'rock-typing'])}
				onRerun={() => void executeRockTyping(false)}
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
		class="grid grid-cols-2 gap-1.5 border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2"
	>
		<button
			type="button"
			disabled={projectData.isComputingMultiWell || projectData.isSavingMultiWell}
			onclick={() => {
				const activeSm = savedModelsList.find(
					(sm) => sm.model_key === projectData.drtSelectedSavedModelKey
				);
				const canUseSaved =
					projectData.drtClassifierPropagated &&
					projectData.drtSelectedSavedModelKey &&
					(!activeSm?.drt_method || activeSm.drt_method === projectData.drtMethod);
				void executeRockTyping(
					false,
					Boolean(
						projectData.drtClassifierPropagated &&
						classifierDiag?.trained &&
						!canUseSaved
					),
					Boolean(canUseSaved || (projectData.drtClassifierPropagated && classifierDiag?.trained)),
					canUseSaved ? projectData.drtSelectedSavedModelKey : null
				);
			}}
			class="h-7 w-full rounded-sm bg-[var(--accent-primary)] text-xs font-medium text-white transition-opacity hover:opacity-95 disabled:opacity-50"
		>
			{projectData.isComputingMultiWell ? 'Computing...' : activeMeta.computeLabel}
		</button>
		<button
			type="button"
			disabled={projectData.isComputingMultiWell ||
				projectData.isSavingMultiWell ||
				!projectData.hasPendingMultiWell('rock-typing')}
			onclick={saveRockTyping}
			title="Save ROCK_FLAG curves across all wells"
			class="h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-40"
		>
			{projectData.isSavingMultiWell ? 'Saving...' : 'Save All Wells'}
		</button>
	</div>
</div>
