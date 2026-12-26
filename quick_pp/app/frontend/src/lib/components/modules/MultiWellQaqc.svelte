<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import { postJson } from '$lib/api/client';
	import ImputationControls from '$lib/components/modules/ImputationControls.svelte';
	import InputConditioningBar from '$lib/components/workbench/InputConditioningBar.svelte';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { extractBatchShiftCandidates } from '$lib/utils/coreParityTriage';
	import { fmtNum } from '$lib/utils/formatters';
	import { getCurveUnit } from '$lib/utils/petrophysicsColors';
	import { satBasisCurves } from '$lib/utils/satBasis';

	const STANDARD_RAW_CURVES = ['GR', 'RT', 'NPHI', 'RHOB', 'DTC', 'CALI', 'PEF'];

	let availableCurves = $derived.by(() => {
		const fromRes = projectData.multiWellQaqcResult?.available_curves ?? [];
		const fromProj = projectData.allCurves ?? [];
		return Array.from(new Set([...STANDARD_RAW_CURVES, ...fromProj, ...fromRes]));
	});

	// Keep selectedQaqcCurve valid and auto-toggle log scale for resistivity/permeability
	$effect(() => {
		const c = workbench.selectedQaqcCurve;
		if (
			c === 'RT' ||
			c === 'RM' ||
			c === 'RS' ||
			c === 'RXO' ||
			c === 'RMED' ||
			c === 'RSHAL' ||
			c === 'MSFL' ||
			c === 'RXOZ' ||
			c === 'RXO_EST' ||
			c === 'PERM' ||
			c === 'CPERM' ||
			c === 'RT_ENV_CORR'
		) {
			workbench.mwQaqcLogScale = true;
		} else if (c === 'GR' || c === 'NPHI' || c === 'RHOB' || c === 'DTC' || c === 'CALI') {
			workbench.mwQaqcLogScale = false;
		}
	});

	// --- Stratigraphic Normalization State ---
	// Normalization, conditioning, batch badhole & env-correction parameters live in shared project state
	// so they persist across module switches and are restored per zone selection from the project config.
	const qp = projectData.mwQaqcParams;
	const cp = projectData.mwCoreParityParams;

	// --- Batch Core Depth Shift Selection State ---
	let batchShiftSelected = $state<Record<string, boolean>>({});
	let batchShiftOverrides = $state<Record<string, number>>({});
	let applyingBatchShift = $state<boolean>(false);

	let effectiveParityPoroCurve = $derived<'PHIT' | 'PHIE'>(
		cp.poroCurve === 'AUTO' ? satBasisCurves(projectData.poroSatBasis).phi : cp.poroCurve
	);

	let shiftCandidates = $derived(
		extractBatchShiftCandidates(projectData.multiWellCoreParityResult?.cells ?? [])
	);

	let parityAttentionCount = $derived.by(() => {
		const sc = projectData.multiWellCoreParityResult?.field_summary?.status_counts;
		if (!sc) return 0;
		return (sc.MISALIGNED ?? 0) + (sc.REVIEW ?? 0);
	});

	let coreParityAbortCtrl: AbortController | null = null;
	let khParityAbortCtrl: AbortController | null = null;
	let distAbortCtrl: AbortController | null = null;

	export async function loadCoreParity() {
		if (!workbench.projectId || projectData.wells.length === 0) return;
		coreParityAbortCtrl?.abort();
		const ctrl = new AbortController();
		coreParityAbortCtrl = ctrl;
		projectData.isComputingCoreParity = true;
		projectData.error = null;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/multi_well_qaqc/core_parity`,
				{
					well_names: activeWellSubset(),
					zones: activeZoneSubset(),
					fault_blocks:
						workbench.selectedBlocks.length > 0 ? workbench.selectedBlocks : null,
					pressure_systems:
						workbench.selectedPressureSystems.length > 0
							? workbench.selectedPressureSystems
							: null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					poro_curve: effectiveParityPoroCurve,
					perm_curve: cp.permCurve,
					exclude_badhole: cp.excludeBadhole,
					exclude_coal: cp.excludeCoal,
					exclude_shoulder_beds: cp.excludeShoulderBeds,
					smooth_core_window_m: cp.smoothCoreWindowM,
					run_lag_scan: cp.runLagScan,
					max_shift_m: cp.maxShiftM,
					lag_step_m: 0.1,
					bias_warn: cp.biasWarn,
					rmse_warn: cp.rmseWarn,
					rmse_bad: cp.rmseBad,
					ccc_warn: cp.cccWarn,
					min_samples: cp.minSamples
				},
				{ signal: ctrl.signal }
			);
			if (ctrl.signal.aborted) return;
			projectData.multiWellCoreParityResult = res;
			// Initialize batch shift selection defaults for high/medium single-run candidates
			const nextSel: Record<string, boolean> = {};
			const nextOv: Record<string, number> = {};
			for (const cand of extractBatchShiftCandidates(res?.cells ?? [])) {
				const k = `${cand.well_name}::${cand.zone}`;
				nextSel[k] = cand.confidence === 'high' && !cand.multi_run_warning;
				nextOv[k] = cand.delta_m;
			}
			batchShiftSelected = nextSel;
			batchShiftOverrides = nextOv;
		} catch (e: any) {
			if (e?.name === 'AbortError' || ctrl.signal.aborted) return;
			projectData.error = e?.message || 'Failed to compute field core parity QC';
		} finally {
			if (coreParityAbortCtrl === ctrl) {
				projectData.isComputingCoreParity = false;
			}
		}
	}

	async function applySelectedBatchShifts() {
		if (!workbench.projectId) return;
		const items = shiftCandidates
			.filter((c) => batchShiftSelected[`${c.well_name}::${c.zone}`])
			.map((c) => {
				const k = `${c.well_name}::${c.zone}`;
				return {
					well_name: c.well_name,
					zone: c.zone === 'ALL' ? null : c.zone,
					delta_m: Number(batchShiftOverrides[k] ?? c.delta_m)
				};
			})
			.filter((it) => Number.isFinite(it.delta_m) && Math.abs(it.delta_m) >= 1e-3);
		if (items.length === 0) return;

		applyingBatchShift = true;
		projectData.error = null;
		statusBanner = null;
		try {
			const res = await postJson<{
				updated_wells: number;
				results: Array<{
					well_name: string;
					zone: string;
					delta_m: number;
					before_rmse: number | null;
					after_rmse: number | null;
				}>;
			}>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/multi_well_qaqc/batch_core_shift`,
				{
					shifts: items,
					poro_curve: effectiveParityPoroCurve,
					incremental: true,
					save: true
				}
			);
			statusBanner = `Shifted core depth on ${res.updated_wells} well-zone(s) (CPORE_UNSHIFTED preserved) ✓`;
			wellData.lastSavedMessage = statusBanner;
			await loadCoreParity();
			await refreshActiveWellIfPresent();
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to apply batch core depth shifts';
		} finally {
			applyingBatchShift = false;
		}
	}

	// --- Multi-Well kh Test Parity State ---
	let khUseNet = $state<boolean>(true);
	let khUseTvd = $state<boolean>(true);
	let khPhieMin = $state<number>(0.05);
	let khVshMax = $state<number>(0.5);
	let khUseSw = $state<boolean>(false);
	let khSwMax = $state<number>(0.5);
	let khApplyKr = $state<boolean>(false);
	let khExcludeLowConf = $state<boolean>(true);

	export async function loadKhParity() {
		if (!workbench.projectId || projectData.wells.length === 0) return;
		khParityAbortCtrl?.abort();
		const ctrl = new AbortController();
		khParityAbortCtrl = ctrl;
		projectData.isComputingKhParity = true;
		projectData.khParityError = null;
		try {
			const res = await postJson<any>(
				`/api/v1/qaqc/projects/${encodeURIComponent(workbench.projectId)}/kh-parity`,
				{
					wells: activeWellSubset(),
					perm_curve: workbench.mwKhParityPermCurve,
					use_net: khUseNet,
					use_tvd: khUseTvd,
					phie_min: khUseNet ? khPhieMin : null,
					vsh_max: khUseNet ? khVshMax : null,
					sw_max: khUseNet && khUseSw ? khSwMax : null,
					apply_kr: khApplyKr,
					exclude_low_confidence_from_summary: khExcludeLowConf
				},
				{ signal: ctrl.signal }
			);
			if (ctrl.signal.aborted) return;
			projectData.multiWellKhParityResult = res;
			if (
				res?.tests?.length &&
				(!workbench.mwKhParitySelectedTestKey ||
					!res.tests.some((t: any) => t.test_key === workbench.mwKhParitySelectedTestKey))
			) {
				workbench.mwKhParitySelectedTestKey = res.tests[0].test_key;
			}
		} catch (e: any) {
			if (e?.name === 'AbortError' || ctrl.signal.aborted) return;
			projectData.khParityError = e?.message || 'Failed to evaluate multi-well kh parity';
		} finally {
			if (khParityAbortCtrl === ctrl) {
				projectData.isComputingKhParity = false;
			}
		}
	}

	onMount(() => {
		const coreHandler = () => {
			void loadCoreParity();
		};
		const khHandler = () => {
			void loadKhParity();
		};
		window.addEventListener('quickpp:refresh-core-parity', coreHandler);
		window.addEventListener('quickpp:refresh-kh-parity', khHandler);
		return () => {
			window.removeEventListener('quickpp:refresh-core-parity', coreHandler);
			window.removeEventListener('quickpp:refresh-kh-parity', khHandler);
		};
	});

	// --- Alias Harmonizer & Batch Conditioning State ---
	let condTab = $state<'anomalies' | 'aliases' | 'limits' | 'scale'>('anomalies');
	let aliasSourceCurve = $state<string>('');
	let aliasTargetCurve = $state<string>('RT');
	let aliasOverwriteExisting = $state<boolean>(false);
	let batchTargetWells = $state<string>(''); // empty = all selected wells

	// --- Batch Environmental Corrections State ---
	let envSummaryRows = $state<Record<string, any>[]>([]);

	let statusBanner = $state<string | null>(null);

	function activeWellSubset(): string[] | null {
		if (
			projectData.wells.length > 0 &&
			projectData.selectedWellNames.length > 0 &&
			projectData.selectedWellNames.length < projectData.wells.length
		) {
			return projectData.selectedWellNames;
		}
		return null;
	}

	function activeZoneSubset(): string[] | null {
		return workbench.selectedZones.length > 0 ? workbench.selectedZones : null;
	}

	export async function loadDistributions() {
		if (!workbench.projectId || projectData.wells.length === 0) return;
		distAbortCtrl?.abort();
		const ctrl = new AbortController();
		distAbortCtrl = ctrl;
		projectData.error = null;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/multi_well_qaqc/distributions`,
				{
					well_names: activeWellSubset(),
					zones: activeZoneSubset(),
					fault_blocks:
						workbench.selectedBlocks.length > 0 ? workbench.selectedBlocks : null,
					pressure_systems:
						workbench.selectedPressureSystems.length > 0
							? workbench.selectedPressureSystems
							: null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					active_curve: workbench.selectedQaqcCurve || 'GR',
					curves: STANDARD_RAW_CURVES,
					group_by: workbench.mwQaqcGroupBy,
					exclude_badhole: workbench.mwQaqcExcludeBadhole,
					max_points_per_well: 800
				},
				{ signal: ctrl.signal }
			);
			if (ctrl.signal.aborted) return;
			projectData.multiWellQaqcResult = res;
		} catch (e: any) {
			if (e?.name === 'AbortError' || ctrl.signal.aborted) return;
			projectData.error = e?.message || 'Failed to compute multi-well distributions';
		}
	}

	// Auto-refresh distributions when key parameters or conditioning state change (debounced + abortable)
	$effect(() => {
		const pid = workbench.projectId;
		const wellCount = projectData.wells.length;
		void workbench.selectedQaqcCurve;
		void workbench.mwQaqcGroupBy;
		void workbench.mwQaqcExcludeBadhole;
		void workbench.conditioningRevision;
		void projectData.selectedWellNames;
		void workbench.selectedZones;
		void workbench.selectedBlocks;
		void workbench.selectedPressureSystems;
		void workbench.depthFilter;

		if (pid && wellCount > 0 && workbench.mwQaqcMode === 'raw-logs') {
			const timer = setTimeout(() => {
				void loadDistributions();
			}, 300);
			return () => {
				clearTimeout(timer);
				distAbortCtrl?.abort();
			};
		}
	});

	// Auto-refresh Core-to-Log Parity QC when in Core Parity mode (debounced + abortable)
	$effect(() => {
		const pid = workbench.projectId;
		const wellCount = projectData.wells.length;
		const mode = workbench.mwQaqcMode;
		void effectiveParityPoroCurve;
		void cp.permCurve;
		void cp.excludeBadhole;
		void cp.excludeCoal;
		void cp.excludeShoulderBeds;
		void cp.smoothCoreWindowM;
		void cp.runLagScan;
		void cp.maxShiftM;
		void cp.biasWarn;
		void cp.rmseWarn;
		void cp.rmseBad;
		void cp.cccWarn;
		void cp.minSamples;
		void projectData.selectedWellNames;
		void workbench.selectedZones;
		void workbench.selectedBlocks;
		void workbench.selectedPressureSystems;
		void workbench.depthFilter;

		if (pid && wellCount > 0 && mode === 'core-parity') {
			const timer = setTimeout(() => {
				void loadCoreParity();
			}, 350);
			return () => {
				clearTimeout(timer);
				coreParityAbortCtrl?.abort();
			};
		}
	});

	// Auto-refresh Multi-Well kh Test Parity when in kh-parity mode (debounced + abortable)
	$effect(() => {
		const pid = workbench.projectId;
		const wellCount = projectData.wells.length;
		const mode = workbench.mwQaqcMode;
		void workbench.mwKhParityPermCurve;
		void khUseNet;
		void khUseTvd;
		void khPhieMin;
		void khVshMax;
		void khUseSw;
		void khSwMax;
		void khApplyKr;
		void khExcludeLowConf;
		void projectData.selectedWellNames;

		if (pid && wellCount > 0 && mode === 'kh-parity') {
			const timer = setTimeout(() => {
				void loadKhParity();
			}, 350);
			return () => {
				clearTimeout(timer);
				khParityAbortCtrl?.abort();
			};
		}
	});

	function toggleNormLog(mnem: string) {
		if (qp.normLogs.includes(mnem)) {
			if (qp.normLogs.length > 1) qp.normLogs = qp.normLogs.filter((c) => c !== mnem);
		} else {
			qp.normLogs = [...qp.normLogs, mnem];
		}
	}

	async function refreshActiveWellIfPresent() {
		if (workbench.projectId && workbench.wellId) {
			await wellData.loadWellBundle(workbench.projectId, workbench.wellId);
		}
	}

	async function runStratNormalization(persist: boolean = false) {
		if (!workbench.projectId) return;
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		statusBanner = null;
		try {
			const qLow = Math.min(qp.normLowQ, qp.normHighQ - 0.01);
			const qHigh = Math.max(qp.normHighQ, qLow + 0.01);
			const res = await postJson<{
				report: Record<string, any>[];
				saved_wells: number;
				normalized_columns: string[];
			}>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/stratigraphic_normalization`,
				{
					well_names: activeWellSubset(),
					zones: activeZoneSubset(),
					fault_blocks:
						workbench.selectedBlocks.length > 0 ? workbench.selectedBlocks : null,
					pressure_systems:
						workbench.selectedPressureSystems.length > 0
							? workbench.selectedPressureSystems
							: null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					logs: qp.normLogs,
					key_well: qp.normKeyWell || null,
					method: qp.normMethod,
					quantiles: [qLow, qHigh],
					by_zone: qp.normByZone,
					exclude_badhole: qp.normExcludeBadhole,
					use_imputed_logs: Boolean(workbench.lithoParams.useImputedLogs),
					use_env_corrected: Boolean(workbench.envCorrParams.useEnvCorrected),
					save: persist
				}
			);
			projectData.stratNormReport = res.report || [];
			workbench.mwQaqcCompareMode = 'norm';
			workbench.sectionQaqcLens = 'norm';
			projectData.notifyConditioningChanged({ refreshSummary: persist, reloadActiveWell: false });
			await loadDistributions();
			await refreshActiveWellIfPresent();
			statusBanner = persist
				? `Saved ${res.normalized_columns.join(', ')} across ${res.saved_wells} wells ✓`
				: `Previewed ${res.normalized_columns.join(', ')} (${res.report?.length ?? 0} zone-well fits)`;
			if (persist) {
				wellData.lastSavedMessage = statusBanner;
				void projectData.persistProjectParams([], ['mw-qaqc']);
			}
		} catch (e: any) {
			projectData.error = e?.message || 'Stratigraphic normalization error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	async function runConditioningAction(
		action: 'harmonize_aliases' | 'outer_limits' | 'unit_scale',
		persist: boolean = false,
		overrides: Record<string, any> = {}
	) {
		if (!workbench.projectId) return;
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		statusBanner = null;
		try {
			const res = await postJson<{
				action: string;
				saved: boolean;
				updated_wells: number;
				changes: Record<string, any>[];
			}>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/multi_well_qaqc/conditioning`,
				{
					action,
					well_names:
						overrides.well_names ??
						(batchTargetWells ? [batchTargetWells] : activeWellSubset()),
					zones: activeZoneSubset(),
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					fill: overrides.fill ?? qp.outerLimitFill,
					source_curve:
						overrides.source_curve ??
						(aliasSourceCurve.trim() || workbench.selectedQaqcCurve),
					target_curve:
						overrides.target_curve ??
						(action === 'harmonize_aliases'
							? aliasSourceCurve.trim()
								? aliasTargetCurve
								: null
							: workbench.selectedQaqcCurve),
					scale: overrides.scale ?? qp.batchScaleFactor,
					offset: overrides.offset ?? qp.batchOffset,
					overwrite_existing:
						overrides.overwrite_existing ??
						(action === 'harmonize_aliases' && Boolean(aliasSourceCurve.trim())
							? aliasOverwriteExisting
							: false),
					save: persist
				}
			);
			projectData.mwConditioningChanges = res.changes || [];
			projectData.notifyConditioningChanged({ refreshSummary: persist, reloadActiveWell: false });
			await loadDistributions();
			await refreshActiveWellIfPresent();
			statusBanner = `${persist ? 'Saved' : 'Applied'} ${action.replace('_', ' ')} (${res.changes?.length ?? 0} curve updates across ${res.updated_wells} wells) ✓`;
			if (persist) {
				wellData.lastSavedMessage = statusBanner;
				void projectData.persistProjectParams([], ['mw-qaqc']);
			}
		} catch (e: any) {
			projectData.error = e?.message || 'Batch conditioning error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	async function fixSingleAnomaly(anom: {
		well_name: string;
		curve: string;
		type: 'alias' | 'unit_scale' | 'outer_limits';
		source_curve?: string;
		target_curve?: string;
		scale?: number;
	}) {
		if (anom.type === 'alias') {
			await runConditioningAction('harmonize_aliases', true, {
				well_names: [anom.well_name],
				source_curve: anom.source_curve,
				target_curve: anom.target_curve ?? anom.curve
			});
		} else if (anom.type === 'unit_scale') {
			await runConditioningAction('unit_scale', true, {
				well_names: [anom.well_name],
				source_curve: anom.curve,
				target_curve: anom.curve,
				scale: anom.scale ?? 0.01,
				offset: 0.0
			});
		} else if (anom.type === 'outer_limits') {
			await runConditioningAction('outer_limits', true, {
				well_names: [anom.well_name],
				fill: false
			});
		}
	}

	async function fixAllAnomalies() {
		const list = projectData.multiWellQaqcResult?.anomalies ?? [];
		if (list.length === 0) return;
		const hasAliases = list.some((a) => a.type === 'alias');
		const unitWells = list.filter((a) => a.type === 'unit_scale').map((a) => a.well_name);
		const hasLimits = list.some((a) => a.type === 'outer_limits');

		if (hasAliases) {
			await runConditioningAction('harmonize_aliases', true, {
				source_curve: null,
				target_curve: null
			});
		}
		if (unitWells.length > 0) {
			await runConditioningAction('unit_scale', true, {
				well_names: unitWells,
				source_curve: 'NPHI',
				target_curve: 'NPHI',
				scale: 0.01,
				offset: 0.0
			});
		}
		if (hasLimits) {
			await runConditioningAction('outer_limits', true, { fill: false });
		}
	}

	async function runBatchBadholeFlagging(persist: boolean = false) {
		if (!workbench.projectId) return;
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		statusBanner = null;
		const bp = qp.badhole;
		try {
			const res = await postJson<{
				saved: boolean;
				saved_wells: number;
				total_samples: number;
				total_flagged: number;
				total_flagged_pct: number;
				well_summaries: Record<string, any>[];
			}>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/multi_well_qaqc/badhole_flagging`,
				{
					well_names: activeWellSubset(),
					zones: activeZoneSubset(),
					fault_blocks:
						workbench.selectedBlocks.length > 0 ? workbench.selectedBlocks : null,
					pressure_systems:
						workbench.selectedPressureSystems.length > 0
							? workbench.selectedPressureSystems
							: null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					use_cali: bp.useCali,
					cali_threshold: bp.caliThreshold,
					auto_bitsize: bp.autoBitsize,
					bitsize_default: bp.bitsizeDefault,
					use_drho: bp.useDrho,
					drho_threshold: bp.drhoThreshold,
					use_rhob_nphi: bp.useRhobNphi,
					rhob_min: bp.rhobMin,
					rhob_max: bp.rhobMax,
					nphi_max: bp.nphiMax,
					exclude_coal: bp.excludeCoal,
					use_rugosity: bp.useRugosity,
					rugosity_window: Math.round(bp.rugosityWindow),
					rhob_trend_factor: bp.rhobTrendFactor,
					cali_spike_threshold: bp.caliSpikeThreshold,
					cali_deriv_threshold: bp.caliDerivThreshold > 0 ? bp.caliDerivThreshold : 0,
					save: persist
				}
			);
			projectData.mwBadholeSummaries = res.well_summaries || [];
			workbench.sectionQaqcLens = 'badhole_causes';
			projectData.notifyConditioningChanged({ refreshSummary: persist, reloadActiveWell: false });
			await loadDistributions();
			await refreshActiveWellIfPresent();
			statusBanner = `${persist ? 'Saved' : 'Flagged'} BADHOLE: ${res.total_flagged.toLocaleString()} / ${res.total_samples.toLocaleString()} pts (${fmtNum(res.total_flagged_pct, 1)}%) across ${res.well_summaries.length} wells ✓`;
			if (persist) {
				wellData.lastSavedMessage = statusBanner;
				void projectData.persistProjectParams([], ['mw-qaqc']);
			}
		} catch (e: any) {
			projectData.error = e?.message || 'Batch badhole flagging failed';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	const MW_ENV_SKIPPABLE = ['GR', 'NPHI', 'RHOB', 'PEF', 'RT', 'DT'] as const;
	function toggleMwEnvSkip(curve: string) {
		const cur = Array.isArray(qp.envSkipCurves) ? qp.envSkipCurves : [];
		qp.envSkipCurves = cur.includes(curve) ? cur.filter((c) => c !== curve) : [...cur, curve];
	}

	async function runBatchEnvCorrections(persist: boolean = false) {
		if (!workbench.projectId) return;
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		statusBanner = null;
		try {
			const override = Boolean(qp.envOverrideHeaders);
			const res = await postJson<{
				saved: boolean;
				saved_wells: number;
				corrected_curves: string[];
				well_summaries: Record<string, any>[];
			}>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/multi_well_qaqc/environmental_corrections`,
				{
					well_names: activeWellSubset(),
					zones: activeZoneSubset(),
					fault_blocks:
						workbench.selectedBlocks.length > 0 ? workbench.selectedBlocks : null,
					pressure_systems:
						workbench.selectedPressureSystems.length > 0
							? workbench.selectedPressureSystems
							: null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					use_hole_sections: qp.envUseHoleSections,
					tool_type: qp.envToolType,
					res_tool: qp.envResTool === 'auto' ? null : qp.envResTool,
					bitsize_default: qp.envBitsize,
					mud_type: override ? qp.envMudType : null,
					mud_weight: override ? qp.envMudWeight : null,
					surface_temp: override ? qp.envSurfaceTemp : null,
					temp_grad: override ? qp.envTempGrad : null,
					salinity_ppm: override ? (qp.envMudType === 'WBM' ? qp.envSalinity : 0) : null,
					kcl_pct:
						override && qp.envMudType === 'WBM' && qp.envKclPct > 0 ? qp.envKclPct : null,
					barite: override && qp.envBarite ? true : null,
					skip_curves: qp.envSkipCurves.length > 0 ? qp.envSkipCurves : null,
					rho_mudcake: qp.envRhoMudcake,
					use_imputed_logs: Boolean(workbench.lithoParams.useImputedLogs),
					save: persist
				}
			);
			envSummaryRows = res.well_summaries || [];
			workbench.mwQaqcCompareMode = 'corr';
			workbench.sectionQaqcLens = 'env_corr';
			projectData.notifyConditioningChanged({ refreshSummary: persist, reloadActiveWell: false });
			await loadDistributions();
			await refreshActiveWellIfPresent();
			statusBanner = `${persist ? 'Saved' : 'Applied'} ${res.corrected_curves.join(', ')} across ${res.well_summaries.length} wells ✓`;
			if (persist) {
				wellData.lastSavedMessage = statusBanner;
				void projectData.persistProjectParams([], ['mw-qaqc']);
			}
		} catch (e: any) {
			projectData.error = e?.message || 'Batch environmental corrections failed';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	let activeFieldStat = $derived(
		projectData.multiWellQaqcResult?.field_stats?.[workbench.selectedQaqcCurve] ?? null
	);
	let anomalies = $derived(projectData.multiWellQaqcResult?.anomalies ?? []);

	let hasNormCurves = $derived(
		availableCurves.some((c) => c.toUpperCase().endsWith('_NORM')) ||
			projectData.stratNormReport.length > 0
	);
	let hasOriBackups = $derived(
		availableCurves.some(
			(c) =>
				c.toUpperCase().endsWith('_ORI') &&
				c.toUpperCase() !== 'CPORE_ORI' &&
				c.toUpperCase() !== 'CPERM_ORI'
		) || projectData.mwConditioningChanges.length > 0
	);
	let hasBatchBadhole = $derived(
		availableCurves.some((c) => ['BADHOLE', 'BAD_HOLE', 'BAD_HOLE_FLAG'].includes(c.toUpperCase())) ||
			projectData.mwBadholeSummaries.length > 0
	);
	let hasBatchEnvCorr = $derived(
		availableCurves.some((c) => c.toUpperCase().endsWith('_ENV_CORR')) ||
			envSummaryRows.length > 0
	);

	async function resetStratNormalization() {
		const res = await projectData.resetProjectQaqc({
			action: 'clear_curves',
			wellNames: activeWellSubset(),
			suffixes: ['_NORM'],
			save: true
		});
		if (res) {
			projectData.stratNormReport = [];
			workbench.lithoParams.useNormalizedLogs = false;
			if (workbench.mwQaqcCompareMode === 'norm') workbench.mwQaqcCompareMode = 'none';
			await loadDistributions();
			statusBanner = `Cleared ${res.cleared_curves.join(', ') || '*_NORM'} across ${res.wells_count} wells ✓`;
		}
	}

	async function revertBatchConditioning() {
		const res = await projectData.resetProjectQaqc({
			action: 'restore_ori',
			wellNames: activeWellSubset(),
			dropOri: true,
			save: true
		});
		if (res) {
			projectData.mwConditioningChanges = [];
			await loadDistributions();
			statusBanner = `Restored ${res.restored_curves.join(', ') || 'raw curves'} from *_ORI across ${res.wells_count} wells ✓`;
		}
	}

	async function resetBatchBadhole() {
		const res = await projectData.resetProjectQaqc({
			action: 'clear_curves',
			wellNames: activeWellSubset(),
			curves: [
				'BADHOLE',
				'BADHOLE_BASE',
				'BAD_HOLE',
				'BAD_HOLE_FLAG',
				'BS',
				'DCALI',
				'CALI_FLAG',
				'DRHO_FLAG',
				'RUGOSITY_FLAG'
			],
			save: true
		});
		if (res) {
			projectData.mwBadholeSummaries = [];
			await loadDistributions();
			statusBanner = `Cleared BADHOLE flags across ${res.wells_count} wells ✓`;
		}
	}

	async function resetBatchEnvCorrections() {
		const res = await projectData.resetProjectQaqc({
			action: 'clear_curves',
			wellNames: activeWellSubset(),
			curves: [
				'INVASION_FLAG',
				'INVASION_PROFILE',
				'RXO_EST',
				'DI_EST',
				'ENV_QC_REASON',
				'HOLE_SEVERITY',
				'ENV_TEMP_C',
				'ENV_BS',
				'ENV_RM',
				'ENV_RMF',
				'ENV_RW'
			],
			suffixes: ['_ENV_CORR', '_QC_CONF', '_QC_STATUS', '_SIGMA', '_CORR_DELTA'],
			save: true
		});
		if (res) {
			envSummaryRows = [];
			if (workbench.mwQaqcCompareMode === 'corr') workbench.mwQaqcCompareMode = 'none';
			await loadDistributions();
			statusBanner = `Cleared environmental correction curves across ${res.wells_count} wells ✓`;
		}
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<!-- Step 2 Sub-Mode Switcher: Raw Log QAQC vs Core Parity vs kh Test Parity -->
	<div
		class="grid shrink-0 grid-cols-3 gap-1 border-b border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[11px]"
	>
		<button
			type="button"
			onclick={() => {
				workbench.mwQaqcMode = 'raw-logs';
				if (
					workbench.crossplotTemplateOverride === 'mw-core-parity' ||
					workbench.crossplotTemplateOverride === 'mw-kh-parity'
				) {
					workbench.crossplotTemplateOverride = 'auto';
				}
			}}
			class="h-7 rounded-sm border font-semibold transition-colors {workbench.mwQaqcMode === 'raw-logs'
				? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white shadow-2xs'
				: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
		>
			Raw Logs
		</button>
		<button
			type="button"
			onclick={() => {
				workbench.mwQaqcMode = 'core-parity';
				workbench.crossplotTemplateOverride = 'mw-core-parity';
				workbench.rightPaneTab = 'crossplot';
				if (typeof window !== 'undefined') {
					window.dispatchEvent(new CustomEvent('quickpp:open-right-crossplot'));
				}
			}}
			class="flex h-7 items-center justify-center gap-1 rounded-sm border font-semibold transition-colors {workbench.mwQaqcMode ===
			'core-parity'
				? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white shadow-2xs'
				: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
		>
			<span>Core Parity</span>
			{#if parityAttentionCount > 0}
				<span
					class="mono-num rounded-full px-1.5 py-0.2 text-[9.5px] font-bold {workbench.mwQaqcMode ===
					'core-parity'
						? 'bg-white/20 text-white'
						: 'bg-amber-100 text-amber-800'}"
				>
					{parityAttentionCount}
				</span>
			{/if}
		</button>
		<button
			type="button"
			onclick={() => {
				workbench.mwQaqcMode = 'kh-parity';
				workbench.crossplotTemplateOverride = 'mw-kh-parity';
				workbench.rightPaneTab = 'crossplot';
				if (typeof window !== 'undefined') {
					window.dispatchEvent(new CustomEvent('quickpp:open-right-crossplot'));
				}
			}}
			class="flex h-7 items-center justify-center gap-1 rounded-sm border font-semibold transition-colors {workbench.mwQaqcMode ===
			'kh-parity'
				? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white shadow-2xs'
				: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
		>
			<span>kh Parity</span>
		</button>
	</div>

	<div class="flex-1 overflow-y-auto">
		{#if workbench.mwQaqcMode === 'kh-parity'}
			{@const khRes = projectData.multiWellKhParityResult}
			<ParameterSection
				title="Multi-Well kh Basis & Coupling"
				badge={khApplyKr ? 'Effective kr(Sw)' : 'Absolute k_abs'}
			>
				<div class="space-y-2 text-[11px]">
					<div>
						<label for="kh-perm-curve" class="block text-[10px] text-[var(--text-secondary)]">
							Permeability Curve
						</label>
						<select
							id="kh-perm-curve"
							bind:value={workbench.mwKhParityPermCurve}
							class="mt-0.5 h-6.5 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[11px] font-medium"
						>
							<option value="AUTO">AUTO (PERM_TRANS &gt; PERM)</option>
							<option value="PERM_TRANS">PERM_TRANS (Perm Transform)</option>
							<option value="PERM">PERM (Empirical Log)</option>
							<option value="PERM_DST">PERM_DST (DST-Calibrated)</option>
						</select>
					</div>

					<label class="flex items-center justify-between gap-2">
						<span>Couple Relative Perm kr(Sw)</span>
						<input type="checkbox" bind:checked={khApplyKr} class="h-3.5 w-3.5 accent-[var(--accent-primary)]" />
					</label>
					<p class="text-[10px] leading-snug text-[var(--text-secondary)]">
						{#if khApplyKr}
							Computes effective <code>k_abs · kr(Sw) · h</code> using saved KRO/KRG/KRW curves or Corey SCAL endpoints.
						{:else}
							Compares absolute log <code>k_abs · h</code> against effective DST <code>kh</code> (expect ratio &lt; 1× in transition zones).
						{/if}
					</p>

					<label class="flex items-center justify-between gap-2">
						<span>Use TVD Thickness (when available)</span>
						<input type="checkbox" bind:checked={khUseTvd} class="h-3.5 w-3.5 accent-[var(--accent-primary)]" />
					</label>

					<label class="flex items-center justify-between gap-2">
						<span>Exclude LOW-Confidence from Multipliers</span>
						<input
							type="checkbox"
							bind:checked={khExcludeLowConf}
							class="h-3.5 w-3.5 accent-[var(--accent-primary)]"
						/>
					</label>
				</div>
			</ParameterSection>

			<ParameterSection
				title="Net Pay Cutoffs for kh_Log"
				badge={khUseNet ? 'NET' : 'GROSS'}
			>
				<div class="space-y-2 text-[11px]">
					<label class="flex items-center justify-between gap-2">
						<span>Integrate Net Intervals Only</span>
						<input type="checkbox" bind:checked={khUseNet} class="h-3.5 w-3.5 accent-[var(--accent-primary)]" />
					</label>

					{#if khUseNet}
						<div class="grid grid-cols-2 gap-2">
							<div>
								<label for="kh-phie-min" class="block text-[10px] text-[var(--text-secondary)]">
									Min Φ (v/v)
								</label>
								<input
									id="kh-phie-min"
									type="number"
									step="0.01"
									min="0"
									max="0.5"
									bind:value={khPhieMin}
									class="mono-num mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[11px]"
								/>
							</div>
							<div>
								<label for="kh-vsh-max" class="block text-[10px] text-[var(--text-secondary)]">
									Max Vsh (v/v)
								</label>
								<input
									id="kh-vsh-max"
									type="number"
									step="0.05"
									min="0"
									max="1"
									bind:value={khVshMax}
									class="mono-num mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[11px]"
								/>
							</div>
						</div>

						<label class="flex items-center justify-between gap-2">
							<span>Apply Sw Cutoff</span>
							<input type="checkbox" bind:checked={khUseSw} class="h-3.5 w-3.5 accent-[var(--accent-primary)]" />
						</label>
						{#if khUseSw}
							<div>
								<label for="kh-sw-max" class="block text-[10px] text-[var(--text-secondary)]">
									Max Sw (v/v)
								</label>
								<input
									id="kh-sw-max"
									type="number"
									step="0.05"
									min="0"
									max="1"
									bind:value={khSwMax}
									class="mono-num mt-0.5 h-6 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[11px]"
								/>
							</div>
						{/if}
					{/if}
				</div>
			</ParameterSection>

			{#if khRes}
				<ParameterSection
					title="Evaluation Coverage"
					badge="{khRes.tests.length} test(s)"
				>
					<div class="space-y-1 text-[10.5px] text-[var(--text-secondary)]">
						<div class="flex justify-between">
							<span>Wells with DST data:</span>
							<strong class="mono-num text-[var(--text-primary)]">
								{khRes.wells_with_tests.length} / {khRes.wells_evaluated.length}
							</strong>
						</div>
						<div class="flex justify-between">
							<span>HIGH / MEDIUM tests:</span>
							<strong class="mono-num text-[var(--text-primary)]">
								{khRes.field_summary.n_tests_high_med}
							</strong>
						</div>
						<div class="flex justify-between">
							<span>Excluded tests:</span>
							<strong class="mono-num text-[var(--text-primary)]">
								{khRes.field_summary.n_tests_excluded}
							</strong>
						</div>
					</div>
				</ParameterSection>
			{/if}
		{:else if workbench.mwQaqcMode === 'core-parity'}
			{@const pRes = projectData.multiWellCoreParityResult}
			{@const fs = pRes?.field_summary}

			<!-- 1. Core Property & Curve Basis -->
			<ParameterSection
				title="Field Core-to-Log Parity"
				badge={pRes ? `${pRes.poro_curve} × CPORE` : effectiveParityPoroCurve}
			>
				<div class="grid grid-cols-3 gap-1">
					{#each [['poro', 'Porosity'], ['perm', 'Perm (K)'], ['cgd', 'Grain ρ']] as [pKey, pLbl]}
						<button
							type="button"
							onclick={() => (workbench.mwCoreParityProperty = pKey as any)}
							class="h-6 rounded-sm border text-[10.5px] font-medium transition-colors {workbench.mwCoreParityProperty ===
							pKey
								? 'border-blue-600 bg-blue-600 font-semibold text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
						>
							{pLbl}
						</button>
					{/each}
				</div>

				<div class="mt-1.5 grid grid-cols-2 gap-1.5 text-[10.5px]">
					<label class="flex flex-col gap-0.5 text-[var(--text-secondary)]">
						<span>Porosity Curve</span>
						<select
							bind:value={cp.poroCurve}
							class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs font-semibold"
						>
							<option value="AUTO">Auto ({satBasisCurves(projectData.poroSatBasis).phi})</option>
							<option value="PHIT">PHIT (Total)</option>
							<option value="PHIE">PHIE (Effective)</option>
						</select>
					</label>
					<label class="flex flex-col gap-0.5 text-[var(--text-secondary)]">
						<span>Perm Curve</span>
						<select
							bind:value={cp.permCurve}
							class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs font-semibold"
						>
							<option value="AUTO">Auto (PERM_TRANS)</option>
							<option value="PERM_TRANS">PERM_TRANS</option>
							<option value="PERM">PERM</option>
							<option value="PERM_CLOUD_P50">PERM_CLOUD_P50</option>
						</select>
					</label>
				</div>

				<!-- Conditioning & Resolution Controls -->
				<div
					class="mt-1.5 space-y-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px]"
				>
					<div class="grid grid-cols-2 gap-1">
						<label class="flex cursor-pointer items-center gap-1 text-[var(--text-secondary)]">
							<input
								type="checkbox"
								bind:checked={cp.excludeBadhole}
								class="h-3 w-3 accent-blue-600"
							/>
							<span>Exclude BADHOLE</span>
						</label>
						<label class="flex cursor-pointer items-center gap-1 text-[var(--text-secondary)]">
							<input
								type="checkbox"
								bind:checked={cp.excludeCoal}
								class="h-3 w-3 accent-blue-600"
							/>
							<span>Exclude COAL</span>
						</label>
					</div>
					<label
						class="flex cursor-pointer items-center gap-1 text-[var(--text-secondary)]"
						title="Exclude plugs sitting on steep log gradients (|dΦ/dz| ≥ 0.08/m or |dRHOB/dz| ≥ 0.25 g/cc/m)"
					>
						<input
							type="checkbox"
							bind:checked={cp.excludeShoulderBeds}
							class="h-3 w-3 accent-amber-600"
						/>
						<span>Exclude Shoulder-Bed Boundaries</span>
					</label>
					<div class="flex items-center justify-between gap-2 pt-0.5">
						<span class="text-[10px] text-[var(--text-secondary)]">Core Resolution Smooth:</span>
						<select
							bind:value={cp.smoothCoreWindowM}
							class="mono-num h-5.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] font-medium"
						>
							<option value={0}>Off (Raw Plugs)</option>
							<option value={0.3}>0.30 m (1 ft)</option>
							<option value={0.45}>0.45 m (1.5 ft)</option>
							<option value={0.6}>0.60 m (2 ft)</option>
						</select>
					</div>
				</div>

				<!-- Field-Wide KPI Summary Strip -->
				{#if fs}
					<div class="mt-1.5 grid grid-cols-4 gap-1 text-center text-[10px]">
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
							<div class="text-[9px] text-[var(--text-muted)]">Bias</div>
							<div class="mono-num font-bold text-[var(--text-primary)]">
								{#if workbench.mwCoreParityProperty === 'perm'}
									{fs.perm.log10_bias != null ? `${fs.perm.log10_bias >= 0 ? '+' : ''}${fs.perm.log10_bias.toFixed(2)}` : '—'}
								{:else if workbench.mwCoreParityProperty === 'cgd'}
									{fs.cgd.bias_gcc != null ? `${fs.cgd.bias_gcc >= 0 ? '+' : ''}${fs.cgd.bias_gcc.toFixed(3)}` : '—'}
								{:else}
									{fs.poro.bias != null ? `${fs.poro.bias >= 0 ? '+' : ''}${(fs.poro.bias * 100).toFixed(1)}pu` : '—'}
								{/if}
							</div>
						</div>
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
							<div class="text-[9px] text-[var(--text-muted)]">RMSE</div>
							<div class="mono-num font-bold text-[var(--text-primary)]">
								{#if workbench.mwCoreParityProperty === 'perm'}
									{fmtNum(fs.perm.log10_rmse, 2)}
								{:else if workbench.mwCoreParityProperty === 'cgd'}
									{fmtNum(fs.cgd.rmse_gcc, 3)}
								{:else}
									{fs.poro.rmse != null ? `${(fs.poro.rmse * 100).toFixed(1)}pu` : '—'}
								{/if}
							</div>
						</div>
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
							<div class="text-[9px] text-[var(--text-muted)]">CCC</div>
							<div class="mono-num font-bold text-[var(--text-primary)]">
								{#if workbench.mwCoreParityProperty === 'perm'}
									{fmtNum(fs.perm.ccc, 2)}
								{:else if workbench.mwCoreParityProperty === 'cgd'}
									{fs.cgd.implied_phi_bias_pu != null ? `${fs.cgd.implied_phi_bias_pu >= 0 ? '+' : ''}${fs.cgd.implied_phi_bias_pu.toFixed(1)}pu` : '—'}
								{:else}
									{fmtNum(fs.poro.ccc, 2)}
								{/if}
							</div>
						</div>
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
							<div class="text-[9px] text-[var(--text-muted)]">
								{workbench.mwCoreParityProperty === 'perm' ? '±0.5 dec' : '±2 p.u.'}
							</div>
							<div class="mono-num font-bold text-emerald-700">
								{#if workbench.mwCoreParityProperty === 'perm'}
									{fs.perm.within_half_dec_pct != null ? `${fs.perm.within_half_dec_pct.toFixed(0)}%` : '—'}
								{:else}
									{fs.poro.within_2pu_pct != null ? `${fs.poro.within_2pu_pct.toFixed(0)}%` : '—'}
								{/if}
							</div>
						</div>
					</div>

					<!-- Status Breakdown Pills -->
					<div class="mt-1.5 flex items-center justify-between gap-1 text-[9.5px] font-semibold">
						<span class="rounded-xs border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-emerald-800">
							✓ {fs.status_counts.ALIGNED ?? 0} Aligned
						</span>
						<span class="rounded-xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-amber-800">
							Review: {fs.status_counts.REVIEW ?? 0}
						</span>
						<span class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-red-800">
							Alert: {fs.status_counts.MISALIGNED ?? 0}
						</span>
					</div>
				{/if}

				<!-- Quick Triage Filter Pills -->
				<div class="mt-2">
					<div class="mb-0.5 text-[9.5px] font-semibold text-[var(--text-muted)] uppercase">
						Triage Filter
					</div>
					<div class="grid grid-cols-3 gap-1">
						{#each [['all', 'All'], ['attention', 'Attention'], ['depth_shift', '↕ Shift'], ['bias', '↑↓ Bias'], ['badhole', '⚠ Badhole'], ['aligned', '✓ Aligned']] as [fKey, fLbl]}
							<button
								type="button"
								onclick={() => (workbench.mwCoreParityFilter = fKey as any)}
								class="h-6 rounded-xs border text-[10px] font-medium transition-colors {workbench.mwCoreParityFilter ===
								fKey
									? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
							>
								{fLbl}
							</button>
						{/each}
					</div>
				</div>
			</ParameterSection>

			<!-- 2. Reviewed Batch Affine Core Depth-Shift Remediation -->
			<ParameterSection
				title="Assisted Batch Core Shift"
				badge={shiftCandidates.length > 0 ? `${shiftCandidates.length} detected` : 'None'}
			>
				{#if shiftCandidates.length === 0}
					<div
						class="rounded-sm border border-emerald-200 bg-emerald-50/60 p-2 text-[10.5px] text-emerald-800"
					>
						✓ No high/medium-confidence core depth mismatches detected across active wells &amp; zones.
					</div>
				{:else}
					<div class="mb-1 text-[10px] text-[var(--text-secondary)]">
						Review auto-detected affine shifts (+Down / −Up). Original curves are preserved as
						<span class="mono-num">CPORE_UNSHIFTED</span>.
					</div>
					<div class="max-h-48 space-y-1 overflow-y-auto pr-0.5">
						{#each shiftCandidates as cand (`${cand.well_name}::${cand.zone}`)}
							{@const cKey = `${cand.well_name}::${cand.zone}`}
							<div
								class="rounded-xs border border-violet-200 bg-violet-50/60 p-1.5 text-[10px]"
							>
								<div class="flex items-center justify-between gap-1">
									<label class="flex cursor-pointer items-center gap-1.5 min-w-0">
										<input
											type="checkbox"
											bind:checked={batchShiftSelected[cKey]}
											class="h-3.5 w-3.5 accent-violet-700"
										/>
										<span class="mono-num font-bold text-violet-950 truncate">
											{cand.well_name} · {cand.zone}
										</span>
									</label>
									<span
										class="shrink-0 rounded-2xs px-1 py-0.2 text-[9px] font-semibold uppercase {cand.confidence ===
										'high'
											? 'bg-violet-200 text-violet-900'
											: 'bg-amber-100 text-amber-800'}"
									>
										{cand.confidence}
									</span>
								</div>
								<div class="mt-1 flex items-center justify-between gap-2">
									<span class="mono-num text-[9.5px] text-violet-900">
										uRMSE −{cand.rmse_reduction_pct.toFixed(0)}% (n={cand.overlap_count})
									</span>
									<label class="flex items-center gap-1">
										<span class="text-[9.5px] text-[var(--text-muted)]">Δz:</span>
										<input
											type="number"
											step="0.05"
											min="-20"
											max="20"
											bind:value={batchShiftOverrides[cKey]}
											class="mono-num h-5 w-16 rounded-xs border border-violet-300 bg-white px-1 text-right text-[10px] font-semibold"
										/>
										<span class="text-[9.5px] text-[var(--text-muted)]">m</span>
									</label>
								</div>
								{#if cand.multi_run_warning}
									<div class="mt-1 text-[9.5px] font-medium text-amber-800">
										⚠ Differential shifts across core barrels — tie-points in Single-Well recommended.
									</div>
								{/if}
							</div>
						{/each}
					</div>
					<button
						type="button"
						disabled={applyingBatchShift ||
							!shiftCandidates.some((c) => batchShiftSelected[`${c.well_name}::${c.zone}`])}
						onclick={applySelectedBatchShifts}
						class="mt-1.5 h-7 w-full rounded-sm bg-violet-700 px-2 text-xs font-semibold text-white hover:bg-violet-800 disabled:opacity-50"
					>
						{applyingBatchShift ? 'Applying Core Shifts…' : 'Apply Selected Shifts & Save'}
					</button>
				{/if}
			</ParameterSection>

			<!-- 3. Lag Scan & Triage Tolerances -->
			<ParameterSection title="Lag Scan & Grading Tolerances" defaultOpen={false}>
				<label class="mb-1 flex cursor-pointer items-center gap-1.5 text-[10.5px] font-medium">
					<input
						type="checkbox"
						bind:checked={cp.runLagScan}
						class="h-3.5 w-3.5 accent-violet-700"
					/>
					<span>Auto-run 1D Lag Correlogram per Well × Zone</span>
				</label>
				<div class="grid grid-cols-2 gap-x-2">
					<NumericScrubber
						label="Max Lag Scan"
						bind:value={cp.maxShiftM}
						unit="m"
						min={0.5}
						max={15}
						step={0.5}
						decimals={1}
					/>
					<NumericScrubber
						label="Min Plugs (n)"
						bind:value={cp.minSamples}
						min={2}
						max={20}
						step={1}
						decimals={0}
					/>
					<NumericScrubber
						label="Bias Warn"
						bind:value={cp.biasWarn}
						unit="v/v"
						min={0.005}
						max={0.08}
						step={0.005}
						decimals={3}
					/>
					<NumericScrubber
						label="CCC Warn"
						bind:value={cp.cccWarn}
						min={0.3}
						max={0.95}
						step={0.05}
						decimals={2}
					/>
					<NumericScrubber
						label="RMSE Warn"
						bind:value={cp.rmseWarn}
						unit="v/v"
						min={0.01}
						max={0.08}
						step={0.005}
						decimals={3}
					/>
					<NumericScrubber
						label="RMSE Alert"
						bind:value={cp.rmseBad}
						unit="v/v"
						min={0.015}
						max={0.12}
						step={0.005}
						decimals={3}
					/>
				</div>
			</ParameterSection>
		{:else}
		<SavedParamsIndicator modules={['mw-qaqc']} />
		<InputConditioningBar scope="multi-well" />
		<!-- 1. Multi-Well Curve Distributions & Grouping -->
		<ParameterSection
			title="Multi-Well Curve Distributions"
			badge={`${workbench.selectedQaqcCurve} · ${workbench.mwQaqcGroupBy.toUpperCase()}`}
		>
			<!-- Standard Raw Curve Quick Pills -->
			<div class="flex flex-wrap gap-1">
				{#each STANDARD_RAW_CURVES as mnem}
					{@const present = availableCurves.includes(mnem)}
					<button
						type="button"
						onclick={() => (workbench.selectedQaqcCurve = mnem)}
						class="mono-num rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold transition-colors {workbench.selectedQaqcCurve ===
						mnem
							? 'border-blue-600 bg-blue-600 text-white'
							: present
								? 'border-emerald-300 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'
								: 'border-slate-200 bg-slate-100 text-slate-500'}"
					>
						{mnem}
					</button>
				{/each}
			</div>

			<!-- Full Curve Dropdown -->
			<div class="mt-1.5 flex items-center justify-between gap-2 text-[11px]">
				<span class="shrink-0 text-[var(--text-secondary)]">Inspect Curve:</span>
				<select
					bind:value={workbench.selectedQaqcCurve}
					class="mono-num h-6 min-w-0 flex-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-semibold text-[var(--text-primary)]"
				>
					{#each availableCurves as c (c)}
						<option value={c}>
							{c}
							{getCurveUnit(c) ? `(${getCurveUnit(c)})` : ''}
						</option>
					{/each}
				</select>
			</div>

			<!-- Grouping Mode: By Well vs By Zone vs Well x Zone -->
			<div class="mt-1.5">
				<div class="mb-0.5 text-[10px] font-semibold text-[var(--text-muted)] uppercase">
					Group Distributions By
				</div>
				<div class="grid grid-cols-3 gap-1">
					{#each [
						['well', 'By Well'],
						['zone', 'By Zone'],
						['well_zone', 'Well × Zone'],
						...(projectData.allBlocks.length > 0 ? [['fault_block', 'By Block']] : []),
						...(projectData.allPressureSystems.length > 0 ? [['pressure_system', 'By P-Sys']] : [])
					] as [gKey, gLbl]}
						<button
							type="button"
							onclick={() => (workbench.mwQaqcGroupBy = gKey as any)}
							class="h-6 rounded-sm border text-[11px] font-medium transition-colors {workbench.mwQaqcGroupBy ===
							gKey
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
						>
							{gLbl}
						</button>
					{/each}
				</div>
			</div>

			<!-- Plot Type Switcher -->
			<div class="mt-1.5">
				<div class="mb-0.5 text-[10px] font-semibold text-[var(--text-muted)] uppercase">
					Distribution Plot Mode
				</div>
				<div class="grid grid-cols-5 gap-1">
					{#each [['box', 'Boxplot'], ['violin', 'Violin'], ['histogram', 'Hist'], ['cdf', 'CDF'], ['nphi-rhob', 'ΦN–ρb']] as [pKey, pLbl]}
						<button
							type="button"
							onclick={() => {
								workbench.mwQaqcPlotType = pKey as any;
								workbench.crossplotTemplateOverride = 'auto';
							}}
							class="h-6 rounded-sm border text-[10.5px] font-medium transition-colors {workbench.mwQaqcPlotType ===
							pKey
								? 'border-[var(--accent-primary)] bg-blue-600 font-semibold text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
						>
							{pLbl}
						</button>
					{/each}
				</div>
			</div>

			<!-- Overlay & Filter Toggles -->
			<div
				class="mt-1.5 flex flex-wrap items-center justify-between gap-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10.5px]"
			>
				<label class="flex cursor-pointer items-center gap-1 text-[var(--text-secondary)]">
					<input
						type="checkbox"
						bind:checked={workbench.mwQaqcExcludeBadhole}
						class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Exclude BADHOLE</span>
				</label>
				<label class="flex cursor-pointer items-center gap-1 text-[var(--text-secondary)]">
					<input
						type="checkbox"
						bind:checked={workbench.mwQaqcLogScale}
						class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Log₁₀ Scale</span>
				</label>
				<div class="flex flex-wrap items-center gap-1">
					<span class="text-[10px] text-[var(--text-muted)]">Overlay:</span>
					{#each [
						['none', 'Off'],
						['norm', '*_NORM'],
						['corr', '*_ENV_CORR'],
						['imp', '*_IMP'],
						['bh_recon', 'BH Recon']
					] as [mKey, mLbl]}
						<button
							type="button"
							onclick={() => (workbench.mwQaqcCompareMode = mKey as any)}
							class="mono-num py-0.2 rounded-xs border px-1 text-[9.5px] font-medium {workbench.mwQaqcCompareMode ===
							mKey
								? 'border-blue-600 bg-blue-50 font-semibold text-blue-700'
								: 'border-[var(--border-hairline)] bg-white text-[var(--text-muted)]'}"
						>
							{mLbl}
						</button>
					{/each}
				</div>
			</div>

			<!-- Field Reference Quantile Summary Strip -->
			{#if activeFieldStat && activeFieldStat.count > 0}
				<div
					class="mt-1.5 grid grid-cols-4 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-center text-[10px]"
				>
					<div>
						<div class="text-[var(--text-muted)]">Samples</div>
						<div class="mono-num font-semibold text-[var(--text-primary)]">
							{activeFieldStat.count.toLocaleString()}
						</div>
					</div>
					<div>
						<div class="text-amber-700">Field P10</div>
						<div class="mono-num font-bold text-amber-700">
							{fmtNum(activeFieldStat.p10, 2)}
						</div>
					</div>
					<div>
						<div class="text-emerald-700">Field P50</div>
						<div class="mono-num font-bold text-emerald-700">
							{fmtNum(activeFieldStat.p50, 2)}
						</div>
					</div>
					<div>
						<div class="text-red-700">Field P90</div>
						<div class="mono-num font-bold text-red-700">
							{fmtNum(activeFieldStat.p90, 2)}
						</div>
					</div>
				</div>
			{/if}
		</ParameterSection>

		<!-- 2. Multi-Well Stratigraphic Normalization -->
		<ParameterSection
			title="Multi-Well Stratigraphic Normalization"
			badge={projectData.stratNormReport.length
				? `${projectData.stratNormReport.length} fits`
				: qp.normByZone
					? 'Zone-Aware'
					: 'Global'}
		>
			<div class="grid grid-cols-2 gap-1">
				{#each [['quantile', 'Quantile (Linear)'], ['histogram', 'Histogram CDF']] as [m, lbl]}
					<button
						type="button"
						onclick={() => (qp.normMethod = m as any)}
						class="h-6 rounded-sm border text-[11px] font-medium {qp.normMethod === m
							? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
					>
						{lbl}
					</button>
				{/each}
			</div>

			<div class="mt-1.5 flex items-center justify-between text-[11px]">
				<span class="text-[var(--text-secondary)]">Normalization Scope:</span>
				<div class="flex items-center gap-1">
					<button
						type="button"
						onclick={() => (qp.normByZone = true)}
						class="rounded-xs border px-2 py-0.5 text-[10px] font-medium {qp.normByZone
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
					>
						By Zone (ZONES)
					</button>
					<button
						type="button"
						onclick={() => (qp.normByZone = false)}
						class="rounded-xs border px-2 py-0.5 text-[10px] font-medium {!qp.normByZone
							? 'border-blue-600 bg-blue-50 font-semibold text-blue-800'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
					>
						Full Well
					</button>
				</div>
			</div>

			<div class="mt-1.5 flex items-center justify-between text-[11px]">
				<span class="text-[var(--text-secondary)]">Reference Key Well:</span>
				<select
					bind:value={qp.normKeyWell}
					class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-0 pr-6 pl-1.5 text-[11px] font-medium"
				>
					<option value="">Pooled Field Median</option>
					{#each projectData.wells as w (w.name)}
						<option value={w.name}>{w.name}</option>
					{/each}
				</select>
			</div>

			<div class="mt-1 grid grid-cols-2 gap-x-2">
				<NumericScrubber
					label="Low Quantile"
					bind:value={qp.normLowQ}
					min={0.01}
					max={0.35}
					step={0.01}
					decimals={2}
				/>
				<NumericScrubber
					label="High Quantile"
					bind:value={qp.normHighQ}
					min={0.65}
					max={0.99}
					step={0.01}
					decimals={2}
				/>
			</div>

			<div class="mt-1 flex flex-wrap items-center justify-between gap-1">
				<div class="flex items-center gap-1">
					<span class="text-[11px] text-[var(--text-secondary)]">Logs:</span>
					{#each ['GR', 'NPHI', 'RHOB', 'DTC', 'RT'] as mnem}
						<button
							type="button"
							onclick={() => toggleNormLog(mnem)}
							class="mono-num h-5 rounded-xs border px-1.5 text-[10px] font-semibold {qp.normLogs.includes(
								mnem
							)
								? 'border-blue-600 bg-blue-600 text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
						>
							{mnem}
						</button>
					{/each}
				</div>
				<label
					class="flex cursor-pointer items-center gap-1 text-[10.5px] text-[var(--text-secondary)]"
				>
					<input
						type="checkbox"
						bind:checked={qp.normExcludeBadhole}
						class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Ignore Badhole in Fit</span>
				</label>
			</div>

			<div class="mt-1.5 flex gap-1.5">
				<button
					type="button"
					disabled={projectData.isComputingMultiWell || projectData.wells.length === 0}
					onclick={() => runStratNormalization(false)}
					class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					Preview Normalization
				</button>
				<button
					type="button"
					disabled={projectData.isComputingMultiWell || projectData.wells.length === 0}
					onclick={() => runStratNormalization(true)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
				>
					Save *_NORM
				</button>
				{#if hasNormCurves}
					<button
						type="button"
						disabled={projectData.isComputingMultiWell}
						onclick={resetStratNormalization}
						title="Delete *_NORM curves across selected wells"
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
			</div>

			<label
				class="mt-1.5 flex cursor-pointer items-start gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5"
			>
				<input
					type="checkbox"
					bind:checked={workbench.lithoParams.useNormalizedLogs}
					class="mt-0.5 h-3.5 w-3.5 shrink-0 accent-purple-700"
				/>
				<span class="text-[10px] leading-snug text-[var(--text-secondary)]">
					<span class="font-semibold text-[var(--text-primary)]">
						Use normalized logs (*_NORM) downstream
					</span>
					— feed <span class="mono-num">*_NORM</span> into single-well and batch evaluations when present.
				</span>
			</label>

			{#if projectData.stratNormReport.length > 0}
				<div class="mt-1.5 max-h-44 overflow-y-auto border border-[var(--border-hairline)]">
					<table class="w-full border-collapse text-left text-[10px]">
						<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
							<tr class="h-5 border-b border-[var(--border-hairline)]">
								<th class="px-1 font-semibold">Well</th>
								<th class="px-1 font-semibold">Zone</th>
								<th class="px-1 font-semibold">Log</th>
								<th class="px-1 text-right font-semibold">P_low→Ref</th>
								<th class="px-1 text-right font-semibold">Shift</th>
								<th class="px-1 text-right font-semibold">Scale</th>
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#each projectData.stratNormReport as r}
								<tr
									onclick={() => {
										if (r.LOG) workbench.selectedQaqcCurve = r.LOG;
									}}
									class="h-5 cursor-pointer hover:bg-[var(--bg-subtle)]"
								>
									<td class="mono-num px-1 font-medium">{r.WELL_NAME}</td>
									<td class="px-1 text-[var(--text-secondary)]">{r.ZONE}</td>
									<td
										class="mono-num px-1 font-semibold text-[var(--accent-primary)]"
										>{r.LOG}</td
									>
									<td class="mono-num px-1 text-right text-[var(--text-muted)]">
										{fmtNum(r.P_LOW_ORIG, 2)}→{fmtNum(r.P_LOW_REF, 2)}
									</td>
									<td class="mono-num px-1 text-right"
										>{fmtNum(r.SHIFT ?? r.DRIFT_SHIFT, 2)}</td
									>
									<td class="mono-num px-1 text-right"
										>{fmtNum(r.SCALE ?? r.SCALE_FACTOR, 3)}</td
									>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
		</ParameterSection>

		<!-- 3. Outlier / Unit Detector, Curve Alias Harmonizer & Outer Limits -->
		<ParameterSection
			title="Alias Harmonizer & Outlier Conditioning"
			badge={anomalies.length > 0 ? `${anomalies.length} alerts` : 'Clean'}
		>
			<div
				class="grid grid-cols-4 gap-0.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 text-[10.5px]"
			>
				{#each [['anomalies', `Alerts (${anomalies.length})`], ['aliases', 'Aliases'], ['limits', 'Limits'], ['scale', 'Scale']] as [tabKey, tabLbl]}
					<button
						type="button"
						onclick={() => (condTab = tabKey as any)}
						class="h-6 rounded-xs font-medium transition-colors {condTab === tabKey
							? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
							: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
					>
						{tabLbl}
					</button>
				{/each}
			</div>

			{#if condTab === 'anomalies'}
				<div class="mt-1.5 space-y-1">
					{#if anomalies.length === 0}
						<div
							class="rounded-sm border border-emerald-200 bg-emerald-50/60 p-2 text-[11px] text-emerald-800"
						>
							✓ No unit mismatches, unmapped standard aliases, or outer-limit spikes
							detected across selected wells.
						</div>
					{:else}
						<div class="max-h-40 space-y-1 overflow-y-auto pr-0.5">
							{#each anomalies as anom}
								<div
									class="flex items-center justify-between gap-1.5 rounded-xs border border-amber-200 bg-amber-50/70 px-2 py-1 text-[10.5px]"
								>
									<span class="truncate text-amber-950" title={anom.message}>
										{anom.message}
									</span>
									<button
										type="button"
										disabled={projectData.isComputingMultiWell}
										onclick={() => fixSingleAnomaly(anom)}
										class="shrink-0 rounded-xs bg-amber-600 px-1.5 py-0.5 text-[9.5px] font-semibold text-white hover:bg-amber-700"
									>
										Fix
									</button>
								</div>
							{/each}
						</div>
						<button
							type="button"
							disabled={projectData.isComputingMultiWell}
							onclick={fixAllAnomalies}
							class="mt-1 h-6 w-full rounded-sm bg-amber-600 px-2 text-[11px] font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
						>
							Auto-Fix All {anomalies.length} Detected Issues & Save
						</button>
					{/if}
				</div>
			{:else if condTab === 'aliases'}
				<div class="mt-1.5 space-y-1.5 text-[11px]">
					<div
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px] text-[var(--text-secondary)]"
					>
						Automatically maps common vendor mnemonics (e.g., <span class="mono-num"
							>ILD/LLD/RDEP → RT</span
						>, <span class="mono-num">TNPH/CNC → NPHI</span>,
						<span class="mono-num">RHOZ/ZDEN → RHOB</span>,
						<span class="mono-num">DT/AC → DTC</span>) across all wells missing standard
						curves.
					</div>
					<div class="grid grid-cols-2 gap-1.5">
						<label class="block">
							<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]"
								>Custom Source Alias</span
							>
							<input
								type="text"
								placeholder="Optional (e.g. RDEP)"
								bind:value={aliasSourceCurve}
								class="mono-num h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs uppercase"
							/>
						</label>
						<label class="block">
							<span class="mb-0.5 block text-[10px] text-[var(--text-muted)]"
								>Standard Target</span
							>
							<select
								bind:value={aliasTargetCurve}
								class="mono-num h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-semibold"
							>
								{#each [...STANDARD_RAW_CURVES, 'RM', 'RS', 'RXO'] as std}
									<option value={std}>{std}</option>
								{/each}
							</select>
						</label>
					</div>
					{#if aliasSourceCurve.trim()}
						<label
							class="flex cursor-pointer items-center gap-1.5 rounded-xs border border-amber-200 bg-amber-50/70 px-1.5 py-1 text-[10px] text-amber-950"
						>
							<input
								type="checkbox"
								bind:checked={aliasOverwriteExisting}
								class="h-3 w-3 accent-amber-600"
							/>
							<span>
								Overwrite existing <span class="mono-num font-semibold">{aliasTargetCurve}</span>
								with <span class="mono-num font-semibold">{aliasSourceCurve.trim().toUpperCase()}</span>
								(preserves <span class="mono-num">{aliasTargetCurve}_ORI</span>)
							</span>
						</label>
					{/if}
					<div class="flex gap-1.5">
						<button
							type="button"
							disabled={projectData.isComputingMultiWell}
							onclick={() => runConditioningAction('harmonize_aliases', false)}
							class="h-6 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
						>
							Harmonize (Preview)
						</button>
						<button
							type="button"
							disabled={projectData.isComputingMultiWell}
							onclick={() => runConditioningAction('harmonize_aliases', true)}
							class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-[11px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
						>
							Save Mapped
						</button>
					</div>
				</div>
			{:else if condTab === 'limits'}
				<div class="mt-1.5 space-y-1.5 text-[11px]">
					<div
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px] text-[var(--text-secondary)]"
					>
						Applies physical petrophysical range limits (<span class="mono-num"
							>Config.VARS</span
						>) across selected wells to strip dead-sensor spikes and un-nulled
						<span class="mono-num">-999.25</span> values.
					</div>
					<div class="grid grid-cols-2 gap-1">
						<button
							type="button"
							onclick={() => (qp.outerLimitFill = false)}
							class="h-6 rounded-sm border text-[10.5px] font-medium {!qp.outerLimitFill
								? 'border-blue-600 bg-blue-50 font-semibold text-blue-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
						>
							Replace with NaN
						</button>
						<button
							type="button"
							onclick={() => (qp.outerLimitFill = true)}
							class="h-6 rounded-sm border text-[10.5px] font-medium {qp.outerLimitFill
								? 'border-blue-600 bg-blue-50 font-semibold text-blue-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
						>
							Clamp to [Min, Max]
						</button>
					</div>
					{#if aliasSourceCurve.trim()}
						<label
							class="flex cursor-pointer items-center gap-1.5 rounded-xs border border-amber-200 bg-amber-50/70 px-1.5 py-1 text-[10px] text-amber-950"
						>
							<input
								type="checkbox"
								bind:checked={aliasOverwriteExisting}
								class="h-3 w-3 accent-amber-600"
							/>
							<span>
								Overwrite existing <span class="mono-num font-semibold">{aliasTargetCurve}</span>
								with <span class="mono-num font-semibold">{aliasSourceCurve.trim().toUpperCase()}</span>
								(preserves <span class="mono-num">{aliasTargetCurve}_ORI</span>)
							</span>
						</label>
					{/if}
					<div class="flex gap-1.5">
						<button
							type="button"
							disabled={projectData.isComputingMultiWell}
							onclick={() => runConditioningAction('outer_limits', false)}
							class="h-6 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
						>
							Apply Outer Limits
						</button>
						<button
							type="button"
							disabled={projectData.isComputingMultiWell}
							onclick={() => runConditioningAction('outer_limits', true)}
							class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-[11px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
						>
							Save Cleaned
						</button>
					</div>
				</div>
			{:else if condTab === 'scale'}
				<div class="mt-1.5 space-y-1.5 text-[11px]">
					<div class="flex items-center justify-between">
						<span class="text-[var(--text-secondary)]">Target Well(s):</span>
						<select
							bind:value={batchTargetWells}
							class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[11px] font-medium"
						>
							<option value="">All Selected Wells</option>
							{#each projectData.wells as w (w.name)}
								<option value={w.name}>{w.name}</option>
							{/each}
						</select>
					</div>
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber
							label={`Scale ${workbench.selectedQaqcCurve} (×)`}
							bind:value={qp.batchScaleFactor}
							min={-1000}
							max={1000}
							step={0.01}
							decimals={4}
						/>
						<NumericScrubber
							label="Offset (+)"
							bind:value={qp.batchOffset}
							min={-500}
							max={500}
							step={0.5}
							decimals={2}
						/>
					</div>
					<div class="flex flex-wrap items-center gap-1">
						<span class="text-[10px] text-[var(--text-muted)]">Presets:</span>
						{#each [[0.01, '÷100 (%→v/v)'], [100, '×100 (v/v→%)'], [0.3048, '×0.3048 (ft→m)']] as [sc, lbl]}
							<button
								type="button"
								onclick={() => {
									qp.batchScaleFactor = Number(sc);
									qp.batchOffset = 0;
								}}
								class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:bg-blue-50"
							>
								{lbl}
							</button>
						{/each}
					</div>
					{#if aliasSourceCurve.trim()}
						<label
							class="flex cursor-pointer items-center gap-1.5 rounded-xs border border-amber-200 bg-amber-50/70 px-1.5 py-1 text-[10px] text-amber-950"
						>
							<input
								type="checkbox"
								bind:checked={aliasOverwriteExisting}
								class="h-3 w-3 accent-amber-600"
							/>
							<span>
								Overwrite existing <span class="mono-num font-semibold">{aliasTargetCurve}</span>
								with <span class="mono-num font-semibold">{aliasSourceCurve.trim().toUpperCase()}</span>
								(preserves <span class="mono-num">{aliasTargetCurve}_ORI</span>)
							</span>
						</label>
					{/if}
					<div class="flex gap-1.5">
						<button
							type="button"
							disabled={projectData.isComputingMultiWell}
							onclick={() => runConditioningAction('unit_scale', false)}
							class="h-6 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
						>
							Preview Scale
						</button>
						<button
							type="button"
							disabled={projectData.isComputingMultiWell}
							onclick={() => runConditioningAction('unit_scale', true)}
							class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-[11px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
						>
							Save Scaled
						</button>
					</div>
				</div>
			{/if}

			{#if hasOriBackups}
				<div class="mt-2 flex items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-1.5 text-[10px]">
					<span class="text-[var(--text-secondary)]">
						Original curves backed up as <strong class="mono-num">*_ORI</strong>
					</span>
					<button
						type="button"
						disabled={projectData.isComputingMultiWell}
						onclick={revertBatchConditioning}
						title="Restore overwritten curves across selected wells from *_ORI backups"
						class="h-6 rounded-xs border border-amber-300 bg-amber-50 px-2 text-[10px] font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-50"
					>
						↺ Revert Edited (*_ORI)
					</button>
				</div>
			{/if}
		</ParameterSection>

		<!-- 4. Batch Badhole Flagging Across Wells -->
		<ParameterSection
			title="Batch Badhole Flagging"
			badge={projectData.mwBadholeSummaries.length
				? `${projectData.mwBadholeSummaries.length} wells`
				: 'CALI / DRHO / RHOB'}
			defaultOpen={false}
		>
			<div class="space-y-1 text-[11px]">
				<label
					class="flex cursor-pointer items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
				>
					<span class="flex items-center gap-1.5 font-medium">
						<input
							type="checkbox"
							bind:checked={qp.badhole.useCali}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>1. Differential Caliper (|CALI − BS|)</span>
					</span>
					<span class="mono-num text-[10px] text-[var(--text-muted)]">
						≥ {qp.badhole.caliThreshold}"
					</span>
				</label>
				{#if qp.badhole.useCali}
					<div class="grid grid-cols-2 gap-x-2 px-1">
						<NumericScrubber
							label="Washout ΔCALI"
							bind:value={qp.badhole.caliThreshold}
							unit="in"
							min={0.5}
							max={8.0}
							step={0.25}
							decimals={2}
						/>
						<NumericScrubber
							label="Fallback BS"
							bind:value={qp.badhole.bitsizeDefault}
							unit="in"
							min={4.5}
							max={26.0}
							step={0.25}
							decimals={2}
						/>
					</div>
				{/if}

				<label
					class="flex cursor-pointer items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
				>
					<span class="flex items-center gap-1.5 font-medium">
						<input
							type="checkbox"
							bind:checked={qp.badhole.useDrho}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>2. Density Correction (|DRHO|)</span>
					</span>
					<span class="mono-num text-[10px] text-[var(--text-muted)]">
						&gt; {qp.badhole.drhoThreshold} g/cc
					</span>
				</label>
				{#if qp.badhole.useDrho}
					<div class="px-1">
						<NumericScrubber
							label="Max |DRHO|"
							bind:value={qp.badhole.drhoThreshold}
							unit="g/cc"
							min={0.05}
							max={0.5}
							step={0.01}
							decimals={2}
						/>
					</div>
				{/if}

				<label
					class="flex cursor-pointer items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1"
				>
					<span class="flex items-center gap-1.5 font-medium">
						<input
							type="checkbox"
							bind:checked={qp.badhole.useRhobNphi}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>3. RHOB / NPHI Standoff Cutoffs</span>
					</span>
				</label>

				<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1">
					<label class="flex cursor-pointer items-center justify-between">
						<span class="flex items-center gap-1.5 font-medium">
							<input
								type="checkbox"
								bind:checked={qp.badhole.useRugosity}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>4. Rolling Rugosity &amp; RHOB Drop</span>
						</span>
					</label>
					{#if qp.badhole.useRugosity}
						<div class="mt-1 grid grid-cols-2 gap-x-2">
							<NumericScrubber
								label="CALI Spike"
								bind:value={qp.badhole.caliSpikeThreshold}
								unit="in"
								min={0.2}
								max={4.0}
								step={0.1}
								decimals={2}
							/>
							<NumericScrubber
								label="|dCALI/dz| (0=off)"
								bind:value={qp.badhole.caliDerivThreshold}
								unit="in/m"
								min={0.0}
								max={10.0}
								step={0.25}
								decimals={2}
							/>
						</div>
					{/if}
				</div>
			</div>

			<div class="mt-1.5 flex gap-1.5">
				<button
					type="button"
					disabled={projectData.isComputingMultiWell || projectData.wells.length === 0}
					onclick={() => runBatchBadholeFlagging(false)}
					class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					Flag All Wells
				</button>
				<button
					type="button"
					disabled={projectData.isComputingMultiWell || projectData.wells.length === 0}
					onclick={() => runBatchBadholeFlagging(true)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
				>
					Save BADHOLE
				</button>
				{#if hasBatchBadhole}
					<button
						type="button"
						disabled={projectData.isComputingMultiWell}
						onclick={resetBatchBadhole}
						title="Clear BADHOLE, BS, and DCALI curves across selected wells"
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
			</div>

			{#if projectData.mwBadholeSummaries.length > 0}
				<div class="mt-1.5 max-h-36 overflow-y-auto border border-[var(--border-hairline)]">
					<table class="w-full border-collapse text-left text-[10px]">
						<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
							<tr class="h-5 border-b border-[var(--border-hairline)]">
								<th class="px-1 font-semibold">Well</th>
								<th class="px-1 text-right font-semibold">Flagged</th>
								<th class="px-1 text-right font-semibold">% Bad</th>
								<th class="px-1 text-right font-semibold">CALI</th>
								<th class="px-1 text-right font-semibold">DRHO</th>
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#each projectData.mwBadholeSummaries as b}
								<tr class="h-5">
									<td class="mono-num px-1 font-medium">{b.WELL_NAME}</td>
									<td class="mono-num px-1 text-right font-semibold text-red-700">
										{b.FLAGGED} / {b.TOTAL}
									</td>
									<td class="mono-num px-1 text-right"
										>{fmtNum(b.FLAGGED_PCT, 1)}%</td
									>
									<td class="mono-num px-1 text-right">{b.CALI}</td>
									<td class="mono-num px-1 text-right">{b.DRHO}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
		</ParameterSection>

		<ImputationControls />

		<!-- 5. Batch Borehole Environmental Corrections -->
		<ParameterSection
			title="Batch Environmental Corrections"
			badge="GR / NPHI / RHOB / PEF / RT / DT"
			defaultOpen={false}
		>
			<div class="mb-1.5 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10.5px]">
				<label class="flex cursor-pointer items-center gap-1.5 font-medium text-[var(--text-primary)]">
					<input
						type="checkbox"
						bind:checked={qp.envUseHoleSections}
						class="h-3.5 w-3.5 accent-blue-600"
					/>
					<span>Use each well's Hole Sections &amp; BHT records</span>
				</label>
				<label
					class="flex cursor-pointer items-center gap-1.5 font-medium text-[var(--text-primary)]"
					title="When unchecked, each well keeps its own LAS header mud weight, salinity, and geothermal gradient"
				>
					<input
						type="checkbox"
						bind:checked={qp.envOverrideHeaders}
						class="h-3.5 w-3.5 accent-amber-600"
					/>
					<span>Override per-well LAS headers with batch scalars</span>
				</label>
			</div>

			<div class="mb-1 grid grid-cols-2 gap-x-2 text-[10.5px]">
				<label class="flex flex-col gap-0.5 text-[var(--text-secondary)]">
					<span>Tool Conveyance</span>
					<select
						bind:value={qp.envToolType}
						class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-xs text-[var(--text-primary)]"
					>
						<option value="WL">Wireline</option>
						<option value="LWD">LWD</option>
					</select>
				</label>
				<label class="flex flex-col gap-0.5 text-[var(--text-secondary)]">
					<span>Resistivity Tool</span>
					<select
						bind:value={qp.envResTool}
						class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-xs text-[var(--text-primary)]"
					>
						<option value="auto">Auto</option>
						<option value="induction">Induction</option>
						<option value="laterolog">Laterolog</option>
						<option value="propagation">Propagation (LWD)</option>
					</select>
				</label>
			</div>

			<div class="grid grid-cols-2 gap-x-2">
				<NumericScrubber
					label="Fallback Bit Size"
					bind:value={qp.envBitsize}
					unit="in"
					min={4.5}
					max={17.5}
					step={0.25}
				/>
				<NumericScrubber
					label="Mudcake Density"
					bind:value={qp.envRhoMudcake}
					unit="g/cc"
					min={1.0}
					max={2.6}
					step={0.05}
				/>
			</div>

			{#if qp.envOverrideHeaders}
				<div class="mt-1 rounded-xs border border-amber-200 bg-amber-50/50 p-1.5">
					<div class="mb-1 flex items-center justify-between gap-2 text-[10.5px]">
						<select
							bind:value={qp.envMudType}
							class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-xs text-[var(--text-primary)]"
						>
							<option value="WBM">WBM</option>
							<option value="OBM">OBM</option>
							<option value="SBM">SBM</option>
						</select>
						<label class="flex cursor-pointer items-center gap-1 text-[10.5px] font-medium text-[var(--text-primary)]">
							<input
								type="checkbox"
								bind:checked={qp.envBarite}
								class="h-3.5 w-3.5 accent-amber-600"
							/>
							<span>Barite mud</span>
						</label>
					</div>
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber
							label="Mud Weight"
							bind:value={qp.envMudWeight}
							unit="ppg"
							min={8.0}
							max={18.0}
							step={0.2}
						/>
						<NumericScrubber
							label="Surface Temp"
							bind:value={qp.envSurfaceTemp}
							unit="°F"
							min={40}
							max={120}
							step={2}
						/>
						<NumericScrubber
							label="Temp Gradient"
							bind:value={qp.envTempGrad}
							unit="°F/100ft"
							min={0.5}
							max={3.5}
							step={0.1}
						/>
						{#if qp.envMudType === 'WBM'}
							<NumericScrubber
								label="KCl Conc."
								bind:value={qp.envKclPct}
								unit="%"
								min={0}
								max={30}
								step={0.5}
								decimals={1}
							/>
						{/if}
					</div>
					{#if qp.envMudType === 'WBM'}
						<NumericScrubber
							label="Mud Filtrate Salinity"
							bind:value={qp.envSalinity}
							unit="ppm"
							min={0}
							max={250000}
							step={2000}
						/>
					{/if}
				</div>
			{/if}

			<div class="mt-1">
				<div class="mb-0.5 text-[9.5px] font-medium text-[var(--text-secondary)]">
					Skip Curves (bypass vendor-corrected):
				</div>
				<div class="flex flex-wrap gap-1">
					{#each MW_ENV_SKIPPABLE as curve (curve)}
						{@const skipped = qp.envSkipCurves.includes(curve)}
						<button
							type="button"
							onclick={() => toggleMwEnvSkip(curve)}
							class="mono-num rounded-xs border px-1.5 py-0.5 text-[9.5px] font-semibold {skipped
								? 'border-amber-400 bg-amber-100 text-amber-900'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							{skipped ? '✕ ' : ''}{curve}
						</button>
					{/each}
				</div>
			</div>

			<div class="mt-1.5 flex gap-1.5">
				<button
					type="button"
					disabled={projectData.isComputingMultiWell || projectData.wells.length === 0}
					onclick={() => runBatchEnvCorrections(false)}
					class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					Preview *_CORR
				</button>
				<button
					type="button"
					disabled={projectData.isComputingMultiWell || projectData.wells.length === 0}
					onclick={() => runBatchEnvCorrections(true)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
				>
					Save *_CORR
				</button>
				{#if hasBatchEnvCorr}
					<button
						type="button"
						disabled={projectData.isComputingMultiWell}
						onclick={resetBatchEnvCorrections}
						title="Delete *_ENV_CORR, *_QC_CONF, and *_SIGMA curves across selected wells"
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
			</div>

			<div class="mt-1.5 flex flex-col gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5 text-[10px]">
				<label class="flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]">
					<input
						type="checkbox"
						bind:checked={workbench.envCorrParams.useEnvCorrected}
						class="h-3.5 w-3.5 shrink-0 accent-emerald-700"
					/>
					<span class="font-medium text-[var(--text-primary)]">Use *_ENV_CORR logs downstream</span>
				</label>
				<label class="flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]">
					<input
						type="checkbox"
						bind:checked={workbench.envCorrParams.confidenceWeighting}
						class="h-3.5 w-3.5 shrink-0 accent-teal-700"
					/>
					<span class="font-medium text-[var(--text-primary)]">Weight washouts by *_QC_CONF</span>
				</label>
			</div>

			{#if envSummaryRows.length > 0}
				<div class="mt-1.5 space-y-1">
					<div
						class="flex items-center justify-between rounded-xs border border-emerald-200 bg-emerald-50 px-2 py-1 text-[10px] text-emerald-800"
					>
						<span>
							Updated environmental corrections across <strong>{envSummaryRows.length}</strong> wells.
						</span>
						<div class="flex items-center gap-1">
							<button
								type="button"
								onclick={() => {
									workbench.sectionPreset = 'qaqc';
									workbench.sectionQaqcLens = 'env_corr';
								}}
								class="rounded-xs border border-emerald-300 bg-white px-1.5 py-0.5 text-[9.5px] font-semibold text-emerald-800 hover:bg-emerald-100"
							>
								Section
							</button>
							<button
								type="button"
								onclick={() => {
									workbench.crossplotTemplateOverride = 'mw-conditioning-audit';
									if (workbench.rightPaneTab === 'grid') {
										workbench.rightPaneTab = 'split';
									}
								}}
								class="rounded-xs border border-teal-400 bg-teal-600 px-1.5 py-0.5 text-[9.5px] font-semibold text-white hover:bg-teal-700"
							>
								Audit Matrix →
							</button>
						</div>
					</div>
					<div class="max-h-40 overflow-y-auto border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-[9.5px]">
							<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
								<tr class="h-5 border-b border-[var(--border-hairline)]">
									<th class="px-1 font-semibold">Well</th>
									<th class="px-1 text-right font-semibold" title="Max % corrected or unreliable across curves">Corr %</th>
									<th class="px-1 text-right font-semibold" title="Max % unreliable across curves">Unrel %</th>
									<th class="px-1 font-semibold">Dominant Cause</th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each envSummaryRows as r (r.WELL_NAME)}
									{@const unrel = Number(r.UNRELIABLE_PCT_MAX ?? 0)}
									{@const corrPct = Number(r.CORRECTED_PCT_MAX ?? 0)}
									{@const assumptionsText = Array.isArray(r.ASSUMPTIONS_LIST)
										? r.ASSUMPTIONS_LIST.join(' • ')
										: ''}
									<tr
										class="h-5 hover:bg-[var(--bg-subtle)]"
										title={assumptionsText || `Washout: ${fmtNum(r.WASHOUT_PCT, 1)}%, High DRHO: ${fmtNum(r.DRHO_HIGH_PCT, 1)}%, Invaded: ${fmtNum(r.INVADED_PCT, 1)}%`}
									>
										<td class="mono-num px-1 font-medium text-[var(--text-primary)]">
											{r.WELL_NAME}
											{#if Array.isArray(r.VENDOR_DETECTED) && r.VENDOR_DETECTED.length > 0}
												<span
													class="ml-0.5 text-amber-600"
													title={`Probable vendor-corrected source(s): ${r.VENDOR_DETECTED.join(', ')}`}
												>
													⚠
												</span>
											{/if}
										</td>
										<td class="mono-num px-1 text-right font-semibold text-blue-700">
											{fmtNum(corrPct, 1)}%
										</td>
										<td
											class="mono-num px-1 text-right font-semibold {unrel > 5
												? 'text-red-700'
												: unrel > 0
													? 'text-amber-700'
													: 'text-[var(--text-muted)]'}"
										>
											{fmtNum(unrel, 1)}%
										</td>
										<td class="max-w-[92px] truncate px-1 text-[var(--text-secondary)]">
											{r.DOMINANT_REASON ?? 'Clean'}
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				</div>
			{/if}
		</ParameterSection>

		{/if}

		{#if statusBanner}
			<div
				class="mono-num m-2 rounded-sm border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 text-[11px] font-medium text-emerald-800"
			>
				{statusBanner}
			</div>
		{/if}

		{#if projectData.error}
			<div
				class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]"
			>
				{projectData.error}
			</div>
		{/if}
	</div>

	<div
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		{#if workbench.mwQaqcMode === 'kh-parity'}
			<span class="text-[11px] text-[var(--text-muted)]">
				Basis: <strong class="text-[var(--text-primary)]"
					>{khApplyKr ? 'Effective kr(Sw)' : 'Absolute k_abs'}</strong
				>
			</span>
			<button
				type="button"
				disabled={projectData.isComputingKhParity}
				onclick={() => loadKhParity()}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
			>
				{projectData.isComputingKhParity ? 'Evaluating…' : 'Refresh kh Parity'}
			</button>
		{:else if workbench.mwQaqcMode === 'core-parity'}
			<span class="text-[11px] text-[var(--text-muted)]">
				Parity: <strong class="mono-num text-[var(--text-primary)]"
					>{effectiveParityPoroCurve} × CPORE</strong
				>
			</span>
			<button
				type="button"
				disabled={projectData.isComputingCoreParity}
				onclick={() => loadCoreParity()}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
			>
				{projectData.isComputingCoreParity ? 'Scanning…' : 'Refresh Parity'}
			</button>
		{:else}
			<span class="text-[11px] text-[var(--text-muted)]">
				Curve: <strong class="mono-num text-[var(--text-primary)]"
					>{workbench.selectedQaqcCurve}</strong
				>
				· Group:
				<strong class="text-[var(--text-primary)] uppercase">{workbench.mwQaqcGroupBy}</strong>
			</span>
			<button
				type="button"
				disabled={projectData.isComputingMultiWell}
				onclick={() => loadDistributions()}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
			>
				Refresh QAQC
			</button>
		{/if}
	</div>
</div>
