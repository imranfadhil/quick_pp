<script lang="ts" module>
	// Well-load generation for which env-correction defaults were last seeded from the header.
	// Module-level so remounting the inspector does not overwrite restored / edited parameters.
	let lastEnvHeaderSyncGen = -1;
</script>

<script lang="ts">
	import { untrack } from 'svelte';
	import { postJson } from '$lib/api/client';
	import ImputationControls from '$lib/components/modules/ImputationControls.svelte';
	import InputConditioningBar from '$lib/components/workbench/InputConditioningBar.svelte';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import {
		computeClippingQc,
		splitStalenessForOutputs
	} from '$lib/utils/provenanceHelpers';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import { moduleParams } from '$lib/state/moduleParams.svelte';
	import {
		ALL_CALCULATED_CURVE_MNEMONICS,
		CALCULATED_CURVE_GROUPS,
		wellData,
		type CalculatedCurveGroupKey,
		type CurveEditOperation,
		type CurveSpliceOverlapMode
	} from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { getCurveUnit } from '$lib/utils/petrophysicsColors';
	import { fmtDepth, fmtNum } from '$lib/utils/formatters';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { depthFromMeters, depthToMeters, roundDepthForInput } from '$lib/utils/depthUnits';
	import { selectSpliceInterval, type SpliceInterval } from '$lib/utils/spliceIntervals';
	import { salinityFromRmf } from '$lib/utils/fluidUnits';
	import { parseHeaderWaterDepthMeters, syncHeaderToEnvParams } from '$lib/utils/envCorrQc';
	import {
		buildDefaultToolstringLinks,
		computeDepthAlignmentQcSummary,
		seedInterLogTiePoints,
		type DepthAlignShiftMode
	} from '$lib/utils/depthAlignmentQc';
	import { analyzeTiePointSegments } from '$lib/utils/coreDepthShift';
	import DepthIntervalTrimPanel, {
		type TrimSeedRequest
	} from '$lib/components/modules/DepthIntervalTrimPanel.svelte';
	import {
		computeCurveCoverageSegments,
		detectStrayDepthIslandsClient,
		type CurveCoverageSegment,
		type StrayDepthIsland
	} from '$lib/utils/depthIntervalUtils';
	import { toFiniteOrNull } from '$lib/utils/numericGuards';

	const REQUIRED_STANDARD = ['GR', 'RT', 'NPHI', 'RHOB', 'CALI', 'DTC', 'PEF'];
	const EVALUATED_CURVES = ALL_CALCULATED_CURVE_MNEMONICS;

	let curveList = $derived(wellData.availableCurves);

	// Raw = as-loaded logs & raw core (incl. *_ORI / *_UNSHIFTED / *_AMB / *_AIR backups);
	// Edited = renamed, spliced, edited logs & shifted/corrected core;
	// Computed = derived petrophysical calculations, multi-mineral, flags, fluid properties & upscaling.
	let curveGroups = $derived.by(() => {
		const raw: string[] = [];
		const edited: string[] = [];
		const computed: string[] = [];
		for (const c of curveList) {
			const cat = wellData.classifyCurveCategory(c);
			if (cat === 'computed') {
				computed.push(c);
			} else if (cat === 'edited') {
				edited.push(c);
			} else {
				raw.push(c);
			}
		}
		return { raw, edited, computed };
	});
	let statGroups = $derived([
		{
			key: 'raw',
			label: 'Raw',
			hint: 'Original logs and raw core measurements as loaded (including _ORI, _UNSHIFTED, _AMB, _AIR backups)',
			curves: curveGroups.raw
		},
		{
			key: 'edited',
			label: 'Edited / Corrected',
			hint: 'Renamed, spliced, edited logs and depth-shifted or stress/Klinkenberg-corrected core curves',
			curves: curveGroups.edited
		},
		{
			key: 'computed',
			label: 'Computed',
			hint: 'Derived petrophysical calculations, multi-mineral outputs, flags, fluid properties, and upscaling',
			curves: curveGroups.computed
		}
	]);

	// Keep selectedQaqcCurve valid when well changes
	$effect(() => {
		if (curveList.length > 0 && !curveList.includes(workbench.selectedQaqcCurve)) {
			workbench.selectedQaqcCurve = curveList.includes('GR') ? 'GR' : curveList[0];
		}
	});

	// --- Curve Editor & Management State ---
	let editorMode = $state<'math' | 'splice' | 'trim' | 'manage'>('math');
	let editOp = $state<CurveEditOperation>('add');
	let editScope = $state<'full' | 'filtered' | 'brushed' | 'interval'>('full');
	let editIntervalTop = $state<number | string | null>(null);
	let editIntervalBottom = $state<number | string | null>(null);
	let enableBatchCurves = $state<boolean>(false);
	let batchEditCurves = $state<string[]>([]);
	let editValue = $state<number>(0);
	let scaleFactor = $state<number>(1.0);
	let linearOffset = $state<number>(0.0);
	let clipMin = $state<number>(0.0);
	let clipMax = $state<number>(150.0);
	let smoothWindow = $state<number>(5);
	let outputCurveName = $state<string>('');

	// Disconnected Log Segment QC detection & Trim/Null seeding
	let curveEditorSectionEl = $state<HTMLDivElement | null>(null);
	let trimSeedRequest = $state<TrimSeedRequest | null>(null);
	let trimSeedSeq = $state<number>(0);
	let dismissedStrayBannerWellGen = $state<number>(-1);
	let detectedDisconnectedSegments = $derived.by(() =>
		detectStrayDepthIslandsClient(wellData.deptCurve, wellData.curves)
	);
	let curveCoverageByName = $derived.by(() => {
		const dept = wellData.deptCurve;
		const dr = wellData.depthRange;
		const map: Record<string, CurveCoverageSegment[]> = {};
		if (dept.length === 0 || dr.max <= dr.min) return map;
		for (const c of curveList) {
			map[c] = computeCurveCoverageSegments(dept, wellData.curves[c], dr.min, dr.max);
		}
		return map;
	});

	// Reset well-scoped editor draft state & status messages when switching wells
	// (Option A: preserves current editorMode tab so multi-well cleaning stays seamless)
	let lastEditorWellKey = $state<string>('');
	$effect(() => {
		const key = `${workbench.projectId ?? ''}:${workbench.wellId ?? ''}`;
		if (key !== lastEditorWellKey) {
			const hadPrior = lastEditorWellKey !== '';
			lastEditorWellKey = key;
			if (hadPrior) {
				editStatusMsg = null;
				trimSeedRequest = null;
				editIntervalTop = null;
				editIntervalBottom = null;
				batchEditCurves = [];
				enableBatchCurves = false;
			}
		}
	});

	function openTrimForDisconnectedSegment(segment: StrayDepthIsland) {
		editorMode = 'trim';
		trimSeedSeq += 1;
		trimSeedRequest = {
			mode: 'trim_well',
			condition: segment.suggestedCondition,
			topM: segment.suggestedCondition === 'below' ? segment.suggestedCutoffM : null,
			bottomM: segment.suggestedCondition === 'above' ? segment.suggestedCutoffM : null,
			curves: segment.curves,
			wellKey: `${workbench.projectId ?? ''}:${workbench.wellId ?? ''}`,
			seq: trimSeedSeq
		};
		// Expand Curve Editor & Management (works in both Show One and Show All modes)
		workbench.triggerSectionFocus('Curve Editor & Management');
		// Pan the log track to the disconnected segment so the red-hatched preview is immediately visible
		workbench.panToDepth(segment.topM, { index: 'MD', label: 'Disconnected segment' });
		if (typeof requestAnimationFrame === 'function') {
			requestAnimationFrame(() => {
				curveEditorSectionEl?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
			});
		}
	}

	function toggleBatchCurve(c: string) {
		if (batchEditCurves.includes(c)) {
			batchEditCurves = batchEditCurves.filter((x) => x !== c);
		} else {
			batchEditCurves = [...batchEditCurves, c];
		}
	}

	// Curve Splicing (Merge Multiple Log Runs) state
	let spliceRuns = $state<string[]>(['', '']);
	let spliceIntervals = $state<Record<string, SpliceInterval>>({});
	let spliceOverlapMode = $state<CurveSpliceOverlapMode>('blend');
	let spliceDepth = $state<number>(1500);
	let spliceAutoLevel = $state<boolean>(false);
	let spliceInterpGaps = $state<boolean>(false);
	let spliceMaxGapM = $state<number>(2.0);
	let spliceTargetName = $state<string>('');

	$effect(() => {
		wellData.wellLoadGeneration;
		spliceIntervals = {};
	});

	$effect(() => {
		workbench.qaqcEditorMode = editorMode;
		workbench.qaqcSpliceRuns = [...spliceRuns];
	});

	// Curve Management (Duplicate / Rename / Delete) state
	let duplicateTargetName = $state<string>('');
	let duplicatePreserveOri = $state<boolean>(true);
	let confirmDuplicateOverwrite = $state<boolean>(false);
	let renameTargetName = $state<string>('');
	let renamePreserveOri = $state<boolean>(true);
	let confirmRenameOverwrite = $state<boolean>(false);
	let confirmDeleteCurve = $state<boolean>(false);
	let editStatusMsg = $state<string | null>(null);

	let activeCurveEditInfo = $derived(wellData.isCurveEdited(workbench.selectedQaqcCurve));
	let duplicateTargetUp = $derived(duplicateTargetName.trim().toUpperCase().replace(/\s+/g, '_'));
	let duplicateWillOverwrite = $derived(
		Boolean(
			duplicateTargetUp &&
				duplicateTargetUp !== workbench.selectedQaqcCurve &&
				wellData.curves[duplicateTargetUp]
		)
	);
	let duplicateTargetHasOri = $derived(
		Boolean(duplicateTargetUp && wellData.curves[`${duplicateTargetUp}_ORI`])
	);
	let renameTargetUp = $derived(renameTargetName.trim().toUpperCase().replace(/\s+/g, '_'));
	let renameWillOverwrite = $derived(
		Boolean(
			renameTargetUp &&
				renameTargetUp !== workbench.selectedQaqcCurve &&
				wellData.curves[renameTargetUp]
		)
	);
	let renameTargetHasOri = $derived(
		Boolean(renameTargetUp && wellData.curves[`${renameTargetUp}_ORI`])
	);

	$effect(() => {
		duplicateTargetUp;
		confirmDuplicateOverwrite = false;
	});
	$effect(() => {
		renameTargetUp;
		confirmRenameOverwrite = false;
	});

	// --- Resolution Enhancement (1D constrained deconvolution) State ---
	let enhSummary = $state<{
		target_fwhm_m: number;
		depth_step_m: number;
		depth_uom: string;
		enhanced_curves: string[];
		diagnostics: Record<
			string,
			{
				intrinsic_fwhm_m: number;
				effective_fwhm_m: number;
				estimated_noise_std: number;
				lambda_reg: number;
				weighted_recon_rmse: number;
				relative_volume_bias_pct: number;
				converged: boolean;
				iterations: number;
			}
		>;
		alignment_lags_samples: Record<string, number>;
		warnings: string[];
	} | null>(null);

	async function runResolutionEnhancement(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		const ep = workbench.enhanceParams;

		// Deconvolution needs a contiguous depth-ordered window. When the user has an
		// active lasso selection and "Apply to selection" is enabled, constrain the run
		// to the selected depth interval instead of the whole (depth-filtered) well.
		let minDepth = workbench.depthFilter?.min ?? null;
		let maxDepth = workbench.depthFilter?.max ?? null;
		let zones: string[] | null =
			workbench.selectedZones.length > 0 ? workbench.selectedZones : null;
		const brushed = workbench.brushedDepthIndices;
		if (workbench.useBrushedCalculationFilter && brushed.size > 0) {
			const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
			const selDepths = Array.from(brushed)
				.map((i) => dept[i])
				.filter((d) => Number.isFinite(d)) as number[];
			if (selDepths.length > 0) {
				minDepth = Math.min(...selDepths);
				maxDepth = Math.max(...selDepths);
				// Zones would further subset the selection; the lasso interval is explicit.
				zones = null;
			}
		}

		wellData.isCalculating = true;
		wellData.lastError = null;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/resolution_enhancement`,
				{
					mode: ep.mode,
					method: ep.method,
					target_fwhm_m: ep.targetFwhm,
					nyquist_factor: ep.nyquistFactor,
					lambda_vol: ep.lambdaVol,
					morozov_tau: ep.morozovTau,
					huber_delta_mult: ep.huberDeltaMult,
					volume_window_m: ep.volumeWindow,
					noise_cap_mult: ep.noiseCapMult > 0 ? ep.noiseCapMult : null,
					...workbench.qcInputFlags,
					min_depth: minDepth,
					max_depth: maxDepth,
					zones,
					save: persist
				}
			);
			if (res.data) {
				const mergeIndices =
					workbench.useBrushedCalculationFilter && brushed.size > 0
						? wellData.getBrushedCalculationIndices()
						: null;
				wellData.mergeComputedCurves(res.data, res.stats, mergeIndices);
				wellData.markModuleComputed('qaqc-enhance', res.data);
			}
			if (res.provenance) {
				wellData.setModuleProvenance('qaqc-enhance', res.provenance);
			}
			enhSummary = {
				target_fwhm_m: res.target_fwhm_m,
				depth_step_m: res.depth_step_m,
				depth_uom: res.depth_uom,
				enhanced_curves: res.enhanced_curves ?? [],
				diagnostics: res.diagnostics ?? {},
				alignment_lags_samples: res.alignment_lags_samples ?? {},
				warnings: res.warnings ?? []
			};
			if (persist) {
				await wellData.saveModuleComputed('qaqc-enhance', 'Resolution Enhancement Saved ✓');
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Resolution enhancement failed';
		} finally {
			wellData.isCalculating = false;
		}
	}

	/** Curves written by the resolution-enhancement run (raw curves are never touched). */
	const ENHANCEMENT_CURVES = [
		'GR_ENH',
		'NPHI_ENH',
		'RHOB_ENH',
		'GR_RECON',
		'NPHI_RECON',
		'RHOB_RECON',
		'DECONV_WEIGHT'
	];

	async function revertResolutionEnhancement() {
		// Stop feeding enhanced logs downstream first so dependent modules fall back
		// to the raw curves before the enhanced columns disappear.
		workbench.enhanceParams.useEnhancedLogs = false;

		const present = ENHANCEMENT_CURVES.filter((c) => Boolean(wellData.curves[c]));
		if (present.length > 0) {
			wellData.isCalculating = true;
			wellData.lastError = null;
			try {
				// Persist only when the enhancement was already saved to the DB; otherwise
				// just drop the in-memory columns from the pending run.
				const persist = !wellData.hasPendingComputed('qaqc-enhance');
				await wellData.clearCalculatedCurves({
					scope: 'full',
					curves: present,
					persist
				});
			} catch (e: any) {
				wellData.lastError = e?.message || 'Failed to clear enhanced curves';
			} finally {
				wellData.isCalculating = false;
			}
		}

		enhSummary = null;
		wellData.clearModuleProvenance('qaqc-enhance');
	}

	// Clear All Calculated Curves state (Full Well or By Formation)
	let showClearCalcPanel = $state<boolean>(false);
	let clearCalcScope = $state<'full' | 'formation' | 'filtered'>('full');
	let clearCalcFormations = $state<string[]>([]);
	let clearCalcGroups = $state<CalculatedCurveGroupKey[]>([
		'qaqc',
		'litho_poro',
		'perm',
		'saturation',
		'ressum'
	]);
	let isClearingCalc = $state<boolean>(false);
	let confirmClearCalc = $state<boolean>(false);

	function toggleClearCalcFormation(zone: string) {
		if (clearCalcFormations.includes(zone)) {
			clearCalcFormations = clearCalcFormations.filter((z) => z !== zone);
		} else {
			clearCalcFormations = [...clearCalcFormations, zone];
		}
		confirmClearCalc = false;
	}

	function toggleClearCalcGroup(group: CalculatedCurveGroupKey) {
		if (clearCalcGroups.includes(group)) {
			if (clearCalcGroups.length > 1) {
				clearCalcGroups = clearCalcGroups.filter((g) => g !== group);
			}
		} else {
			clearCalcGroups = [...clearCalcGroups, group];
		}
		confirmClearCalc = false;
	}

	async function handleClearCalculatedCurves() {
		if (clearCalcScope === 'formation' && clearCalcFormations.length === 0) return;
		isClearingCalc = true;
		wellData.lastError = null;
		editStatusMsg = null;
		try {
			const res = await wellData.clearCalculatedCurves({
				scope: clearCalcScope,
				zones: clearCalcScope === 'formation' ? clearCalcFormations : undefined,
				groups: clearCalcGroups,
				persist: true
			});
			confirmClearCalc = false;
			if (res.clearedCurves.length > 0) {
				const scopeLabel =
					clearCalcScope === 'full'
						? 'Top-to-Bottom'
						: clearCalcScope === 'formation'
							? `in ${clearCalcFormations.join(', ')}`
							: 'in Active Filter';
				editStatusMsg = `Cleared ${res.clearedCurves.length} calculated curve(s) (${scopeLabel}) ✓`;
			} else {
				editStatusMsg = 'No matching calculated curves to clear.';
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to clear calculated curves';
		} finally {
			isClearingCalc = false;
		}
	}

	function pickDefaultSecondRun(primary: string, available: string[]): string {
		if (available.length <= 1) return primary;
		const basePrefix = primary.replace(/[_-]?(RUN\d+|\d+|A|B|C|RAW|ORI|SHALLOW|DEEP)$/i, '');
		const sibling = available.find(
			(c) =>
				c !== primary &&
				!c.endsWith('_ORI') &&
				basePrefix.length >= 2 &&
				c.startsWith(basePrefix)
		);
		if (sibling) return sibling;
		return available.find((c) => c !== primary && !c.endsWith('_ORI')) ?? available[0];
	}

	// Keep spliceRuns populated with valid curve names when well or curveList changes
	$effect(() => {
		if (curveList.length === 0) return;
		const active = workbench.selectedQaqcCurve || curveList[0];
		const valid0 = spliceRuns[0] && curveList.includes(spliceRuns[0]) ? spliceRuns[0] : active;
		const valid1 =
			spliceRuns[1] && curveList.includes(spliceRuns[1]) && spliceRuns[1] !== valid0
				? spliceRuns[1]
				: pickDefaultSecondRun(valid0, curveList);
		if (spliceRuns.length < 2 || spliceRuns[0] !== valid0 || spliceRuns[1] !== valid1) {
			const extra = spliceRuns.slice(2).filter((c) => curveList.includes(c));
			spliceRuns = [valid0, valid1, ...extra];
		}
	});

	let spliceDiagnostics = $derived.by(() => {
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const validCols = spliceRuns.filter(
			(c, idx, self) => Boolean(c) && Boolean(wellData.curves[c]) && self.indexOf(c) === idx
		);
		if (validCols.length < 2 || dept.length === 0) {
			return {
				validCols,
				hasOverlap: false,
				overlapTop: null as number | null,
				overlapBottom: null as number | null,
				overlapCount: 0,
				overlapDeltaMean: null as number | null,
				gapTop: null as number | null,
				gapBottom: null as number | null,
				gapSpan: null as number | null,
				combinedTop: null as number | null,
				combinedBottom: null as number | null,
				suggestedSpliceDepth: Number(
					((wellData.depthRange.min + wellData.depthRange.max) / 2).toFixed(1)
				)
			};
		}

		const target = (spliceTargetName.trim() || validCols[0]).toUpperCase().replace(/\s+/g, '_');
		const selectedRuns = validCols.map((c) => {
			const values =
				c === target
					? ((!c.endsWith('_ORI') ? wellData.curves[`${c}_ORI`] : undefined) ??
						wellData.originalCurves[c] ??
						wellData.curves[c])
					: wellData.curves[c];
			const selected = selectSpliceInterval(dept, values ?? [], spliceIntervals[c]);
			let top = Infinity;
			let bottom = -Infinity;
			for (let i = 0; i < dept.length; i++) {
				if (Number.isFinite(selected[i])) {
					top = Math.min(top, dept[i]);
					bottom = Math.max(bottom, dept[i]);
				}
			}
			return { values: selected, top, bottom };
		});
		const arrA = selectedRuns[0].values;
		const arrB = selectedRuns[1].values;
		let ovTop = Infinity;
		let ovBot = -Infinity;
		let ovCount = 0;
		let diffSum = 0;

		for (let i = 0; i < dept.length; i++) {
			const d = dept[i];
			const va = arrA[i];
			const vb = arrB[i];
			if (Number.isFinite(d) && Number.isFinite(va) && Number.isFinite(vb)) {
				ovCount++;
				diffSum += va - vb;
				if (d < ovTop) ovTop = d;
				if (d > ovBot) ovBot = d;
			}
		}

		let combTop = Infinity;
		let combBot = -Infinity;
		for (const run of selectedRuns) {
			if (run.top < combTop) combTop = run.top;
			if (run.bottom > combBot) combBot = run.bottom;
		}

		const stA = selectedRuns[0];
		const stB = selectedRuns[1];
		let gapTop: number | null = null;
		let gapBottom: number | null = null;
		let gapSpan: number | null = null;

		if (
			ovCount === 0 &&
			Number.isFinite(stA.top) &&
			Number.isFinite(stA.bottom) &&
			Number.isFinite(stB.top) &&
			Number.isFinite(stB.bottom)
		) {
			const shallowBot = Math.min(stA.bottom, stB.bottom);
			const deepTop = Math.max(stA.top, stB.top);
			if (deepTop > shallowBot) {
				gapTop = Number(shallowBot.toFixed(2));
				gapBottom = Number(deepTop.toFixed(2));
				gapSpan = Number((deepTop - shallowBot).toFixed(2));
			}
		}

		const suggested =
			ovCount > 0
				? Number(((ovTop + ovBot) / 2).toFixed(1))
				: gapTop !== null && gapBottom !== null
					? Number(((gapTop + gapBottom) / 2).toFixed(1))
					: Number.isFinite(combTop) && Number.isFinite(combBot)
						? Number(((combTop + combBot) / 2).toFixed(1))
						: Number(
								((wellData.depthRange.min + wellData.depthRange.max) / 2).toFixed(1)
							);

		return {
			validCols,
			hasOverlap: ovCount > 0,
			overlapTop: ovCount > 0 ? Number(ovTop.toFixed(2)) : null,
			overlapBottom: ovCount > 0 ? Number(ovBot.toFixed(2)) : null,
			overlapCount: ovCount,
			overlapDeltaMean: ovCount > 0 ? Number((diffSum / ovCount).toFixed(4)) : null,
			gapTop,
			gapBottom,
			gapSpan,
			combinedTop: Number.isFinite(combTop) ? Number(combTop.toFixed(2)) : null,
			combinedBottom: Number.isFinite(combBot) ? Number(combBot.toFixed(2)) : null,
			suggestedSpliceDepth: suggested
		};
	});

	// Sync spliceDepth to suggested midpoint when selected runs change
	let lastSplicePairKey = '';
	$effect(() => {
		const key = spliceDiagnostics.validCols.slice(0, 2).join(':');
		if (key && key !== lastSplicePairKey) {
			lastSplicePairKey = key;
			spliceDepth = spliceDiagnostics.suggestedSpliceDepth;
		}
	});

	function updateSpliceRunAt(idx: number, val: string) {
		const next = [...spliceRuns];
		next[idx] = val;
		spliceRuns = next;
	}

	function updateSpliceInterval(curve: string, bound: 'top' | 'bottom', input: HTMLInputElement) {
		const rawVal = input.value === '' ? null : input.valueAsNumber;
		const valM =
			rawVal !== null && Number.isFinite(rawVal)
				? Number(depthToMeters(rawVal, depthDisplay.unit).toFixed(4))
				: null;
		spliceIntervals = {
			...spliceIntervals,
			[curve]: {
				top: spliceIntervals[curve]?.top ?? null,
				bottom: spliceIntervals[curve]?.bottom ?? null,
				[bound]: valM
			}
		};
	}

	const spliceDepthBinding = {
		get: () => Number(depthFromMeters(spliceDepth, depthDisplay.unit).toFixed(1)),
		set: (val: number) => {
			if (Number.isFinite(val)) {
				spliceDepth = Number(depthToMeters(val, depthDisplay.unit).toFixed(2));
			}
		}
	};

	const spliceMaxGapBinding = {
		get: () => Number(depthFromMeters(spliceMaxGapM, depthDisplay.unit).toFixed(1)),
		set: (val: number) => {
			if (Number.isFinite(val)) {
				spliceMaxGapM = Number(depthToMeters(val, depthDisplay.unit).toFixed(2));
			}
		}
	};

	const depthShiftEditBinding = {
		get: () => Number(depthFromMeters(editValue, depthDisplay.unit).toFixed(2)),
		set: (val: number) => {
			if (Number.isFinite(val)) {
				editValue = Number(depthToMeters(val, depthDisplay.unit).toFixed(4));
			}
		}
	};

	function addSpliceRun(curveName?: string) {
		const used = new Set(spliceRuns);
		const candidate =
			curveName && curveList.includes(curveName)
				? curveName
				: (curveList.find((c) => !used.has(c) && !c.endsWith('_ORI')) ??
					curveList[0] ??
					'');
		if (!candidate) return;
		if (curveName && spliceRuns.includes(curveName)) return;
		spliceRuns = [...spliceRuns, candidate];
	}

	function removeSpliceRun(idx: number) {
		if (spliceRuns.length <= 2) return;
		spliceRuns = spliceRuns.filter((_, i) => i !== idx);
	}

	function swapSpliceRuns(idxA: number, idxB: number) {
		if (idxA < 0 || idxB < 0 || idxA >= spliceRuns.length || idxB >= spliceRuns.length) return;
		const next = [...spliceRuns];
		const tmp = next[idxA];
		next[idxA] = next[idxB];
		next[idxB] = tmp;
		spliceRuns = next;
	}

	function sortSpliceRunsByDepth() {
		const next = [...spliceRuns].sort((a, b) => {
			const topA = wellData.stats[a]?.top ?? Infinity;
			const topB = wellData.stats[b]?.top ?? Infinity;
			return topA - topB;
		});
		spliceRuns = next;
	}

	async function applyCurveSplice(persist: boolean = false) {
		wellData.lastError = null;
		editStatusMsg = null;
		const validCols = spliceDiagnostics.validCols;
		if (validCols.length < 2) {
			wellData.lastError = 'Please select at least 2 distinct curves to splice.';
			return;
		}
		const target = (spliceTargetName.trim() || validCols[0]).toUpperCase().replace(/\s+/g, '_');
		try {
			await wellData.spliceCurves({
				sourceCurves: validCols,
				sourceIntervals: spliceIntervals,
				targetCurve: target,
				overlapMode: spliceOverlapMode,
				spliceDepth: spliceOverlapMode === 'splice_depth' ? spliceDepth : null,
				autoLevelOverlap: spliceAutoLevel,
				interpolateGaps: spliceInterpGaps,
				maxGapMeters: spliceMaxGapM,
				persist
			});
			workbench.qaqcEditComparison = {
				projectId: workbench.projectId,
				wellId: workbench.wellId,
				wellLoadGeneration: wellData.wellLoadGeneration,
				target,
				sources: [...validCols],
				kind: 'splice'
			};
			const st = wellData.stats[target];
			const topDisp =
				st?.top != null ? fmtNum(depthFromMeters(st.top, depthDisplay.unit), 1) : '—';
			const botDisp =
				st?.bottom != null ? fmtNum(depthFromMeters(st.bottom, depthDisplay.unit), 1) : '—';
			editStatusMsg = persist
				? `Saved spliced curve ${target} (${topDisp}–${botDisp} ${depthDisplay.unit}) ✓`
				: `Spliced ${validCols.join(' + ')} → ${target} (${topDisp}–${botDisp} ${depthDisplay.unit})`;
		} catch (e: any) {
			wellData.lastError = e?.message || 'Curve splice failed';
		}
	}

	// Update default clip bounds and management names when active curve changes
	$effect(() => {
		const active = workbench.selectedQaqcCurve;
		const st = wellData.stats[active];
		if (
			st &&
			st.min !== null &&
			st.min !== undefined &&
			st.max !== null &&
			st.max !== undefined
		) {
			clipMin = Number(st.min.toFixed(4));
			clipMax = Number(st.max.toFixed(4));
		}
		duplicateTargetName = active ? `${active}_COPY` : '';
		renameTargetName = active || '';
		confirmDuplicateOverwrite = false;
		confirmRenameOverwrite = false;
		confirmDeleteCurve = false;
	});

	// Set sensible default editValue when switching operation type and commit current curve state as base
	function handleOpChange(newOp: CurveEditOperation) {
		if (workbench.selectedQaqcCurve && newOp !== editOp) {
			wellData.commitCurveEditBase(workbench.selectedQaqcCurve);
		}
		editOp = newOp;
		if (newOp === 'add' || newOp === 'subtract' || newOp === 'depth_shift') {
			editValue = 0;
		} else if (newOp === 'multiply' || newOp === 'divide') {
			editValue = 1;
		}
	}

	let missingStandardCurves = $derived(REQUIRED_STANDARD.filter((m) => !curveList.includes(m)));

	let customOrExtraCurves = $derived(
		curveList.filter((c) => !REQUIRED_STANDARD.includes(c) && !EVALUATED_CURVES.includes(c))
	);

	let activeOriCurveName = $derived.by(() => {
		const c = workbench.selectedQaqcCurve;
		if (!c || c.endsWith('_ORI')) return null;
		return wellData.curves[`${c}_ORI`] ? `${c}_ORI` : null;
	});

	let canRevertActiveCurve = $derived.by(() => {
		const c = workbench.selectedQaqcCurve;
		const orig =
			(c && !c.endsWith('_ORI') ? wellData.curves[`${c}_ORI`] : undefined) ??
			wellData.originalCurves[c];
		const cur = wellData.curves[c];
		if (!orig || !cur || orig.length !== cur.length) return false;
		for (let i = 0; i < orig.length; i += Math.max(1, Math.floor(orig.length / 50))) {
			if (
				Number.isFinite(orig[i]) &&
				Number.isFinite(cur[i]) &&
				Math.abs(orig[i] - cur[i]) > 1e-7
			) {
				return true;
			}
			if (Number.isFinite(orig[i]) !== Number.isFinite(cur[i])) {
				return true;
			}
		}
		return false;
	});

	async function applyCurveTransform(persist: boolean = false, overrideValue?: number) {
		const src = workbench.selectedQaqcCurve;
		const batchTargets =
			enableBatchCurves && batchEditCurves.length > 0 ? [...batchEditCurves] : src ? [src] : [];
		if (batchTargets.length === 0) return;
		wellData.lastError = null;
		editStatusMsg = null;
		const valToUse = overrideValue !== undefined ? overrideValue : editValue;
		const topNum = toFiniteOrNull(editIntervalTop);
		const botNum = toFiniteOrNull(editIntervalBottom);
		const minDepthM =
			editScope === 'interval' && topNum !== null
				? depthToMeters(topNum, depthDisplay.unit)
				: null;
		const maxDepthM =
			editScope === 'interval' && botNum !== null
				? depthToMeters(botNum, depthDisplay.unit)
				: null;

		try {
			const isSingle = batchTargets.length === 1;
			for (const curveName of batchTargets) {
				const target = isSingle ? outputCurveName.trim().toUpperCase() || curveName : curveName;
				await wellData.transformCurve({
					sourceCurve: curveName,
					targetCurve: target,
					operation: editOp,
					value: valToUse,
					scale: scaleFactor,
					offset: linearOffset,
					minVal: clipMin,
					maxVal: clipMax,
					window: smoothWindow,
					scope: editScope,
					minDepthM,
					maxDepthM,
					persist
				});
			}
			const primarySrc = batchTargets[0];
			const primaryTarget = isSingle
				? outputCurveName.trim().toUpperCase() || primarySrc
				: primarySrc;
			workbench.qaqcEditComparison = {
				projectId: workbench.projectId,
				wellId: workbench.wellId,
				wellLoadGeneration: wellData.wellLoadGeneration,
				target: primaryTarget,
				sources: [...batchTargets],
				kind: 'math'
			};
			if (!isSingle) {
				editStatusMsg = persist
					? `Saved ${editOp} across ${batchTargets.length} curves (${batchTargets.join(', ')}) ✓`
					: `Previewed ${editOp} across ${batchTargets.length} curves (${batchTargets.join(', ')})`;
			} else {
				const hasOri = primaryTarget === primarySrc && !primarySrc.endsWith('_ORI');
				editStatusMsg = persist
					? hasOri
						? `Saved ${primaryTarget} (original kept as ${primarySrc}_ORI) ✓`
						: `Saved ${primaryTarget} to well ✓`
					: hasOri
						? `Previewed ${editOp} on ${primaryTarget} (${primarySrc}_ORI preserved)`
						: `Applied ${editOp} to ${primaryTarget} (preview)`;
				if (outputCurveName.trim()) {
					outputCurveName = '';
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Curve transform failed';
		}
	}

	async function saveCurveEdit() {
		const pendingCols = wellData.pendingModuleCurves['qaqc-edit'] ?? [];
		const label =
			pendingCols.length > 0
				? `Saved ${pendingCols.join(', ')} ✓`
				: `Saved ${workbench.selectedQaqcCurve} ✓`;
		const ok = await wellData.saveModuleComputed('qaqc-edit', label);
		if (ok) {
			editStatusMsg = label;
		}
	}

	async function applyQuickPreset(op: CurveEditOperation, val: number, persist: boolean = false) {
		if (op !== editOp && workbench.selectedQaqcCurve) {
			wellData.commitCurveEditBase(workbench.selectedQaqcCurve);
			editOp = op;
			editValue = val;
		} else if (op === 'add') {
			editValue = Number(((Number(editValue) || 0) + val).toFixed(4));
		} else {
			editValue = val;
		}
		await applyCurveTransform(persist, editValue);
	}

	async function handleDuplicateCurve(forceOverwrite: boolean = false) {
		const src = workbench.selectedQaqcCurve;
		if (!src || !duplicateTargetUp) return;
		if (duplicateWillOverwrite && !forceOverwrite && !confirmDuplicateOverwrite) {
			confirmDuplicateOverwrite = true;
			return;
		}
		wellData.lastError = null;
		editStatusMsg = null;
		try {
			const dst = duplicateTargetUp;
			const shouldBackup = duplicateWillOverwrite && duplicatePreserveOri && !duplicateTargetHasOri;
			await wellData.duplicateCurve(src, dst, true, shouldBackup);
			confirmDuplicateOverwrite = false;
			editStatusMsg = shouldBackup
				? `Duplicated ${src} → ${dst} (kept ${dst}_ORI) ✓`
				: `Duplicated ${src} → ${dst} ✓`;
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to duplicate curve';
		}
	}

	async function handleRenameCurve(forceOverwrite: boolean = false) {
		const src = workbench.selectedQaqcCurve;
		if (!src || !renameTargetUp) return;
		if (renameWillOverwrite && !forceOverwrite && !confirmRenameOverwrite) {
			confirmRenameOverwrite = true;
			return;
		}
		wellData.lastError = null;
		editStatusMsg = null;
		try {
			const dst = renameTargetUp;
			const shouldBackup = renameWillOverwrite && renamePreserveOri && !renameTargetHasOri;
			await wellData.renameCurve(src, dst, true, shouldBackup);
			confirmRenameOverwrite = false;
			editStatusMsg = shouldBackup
				? `Renamed ${src} → ${dst} (kept ${dst}_ORI) ✓`
				: `Renamed ${src} → ${dst} ✓`;
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to rename curve';
		}
	}

	async function handleDeleteCurve() {
		const src = workbench.selectedQaqcCurve;
		if (!src) return;
		wellData.lastError = null;
		editStatusMsg = null;
		try {
			await wellData.deleteCurve(src, true);
			confirmDeleteCurve = false;
			editStatusMsg = `Deleted ${src} ✓`;
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to delete curve';
		}
	}

	async function handleRestoreCurve() {
		const src = workbench.selectedQaqcCurve;
		if (!src) return;
		try {
			await wellData.restoreCurveSnapshot(src, true, true);
			if (editOp === 'add' || editOp === 'subtract' || editOp === 'depth_shift') {
				editValue = 0;
			} else if (editOp === 'multiply' || editOp === 'divide') {
				editValue = 1;
			}
			editStatusMsg = `Restored ${src} to raw baseline ✓`;
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to restore curve';
		}
	}

	async function handleRestoreAllEditedCurves() {
		try {
			const restored = await wellData.restoreMultipleCurvesFromOri(undefined, true, true);
			if (restored.length > 0) {
				workbench.lithoParams.useEditedLogs = true;
				editStatusMsg = `Restored ${restored.join(', ')} to raw baseline ✓`;
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to restore edited curves';
		}
	}

	// --- Persistent Per-Well Working Top & Bottom Depth Interval ---
	let workingTopDepth = $state<number>(0);
	let workingBottomDepth = $state<number>(1000);
	let hasCustomWorkingInterval = $derived(workbench.depthFilter !== null);

	// Keep workingTopDepth & workingBottomDepth synchronized when well or depthFilter changes
	$effect(() => {
		const dr = wellData.depthRange;
		const df = workbench.depthFilter;
		workingTopDepth = roundDepthForInput(df ? df.min : dr.min, depthDisplay.unit, 2);
		workingBottomDepth = roundDepthForInput(df ? df.max : dr.max, depthDisplay.unit, 2);
	});

	async function applyWorkingDepthInterval(persist: boolean = true) {
		await wellData.saveWellFocusDepth(
			depthToMeters(workingTopDepth, depthDisplay.unit),
			depthToMeters(workingBottomDepth, depthDisplay.unit),
			persist
		);
	}

	async function resetWorkingDepthInterval() {
		const dr = wellData.depthRange;
		workingTopDepth = roundDepthForInput(dr.min, depthDisplay.unit, 2);
		workingBottomDepth = roundDepthForInput(dr.max, depthDisplay.unit, 2);
		await wellData.saveWellFocusDepth(null, null, true);
	}

	async function selectZoneDepthInterval(topIdx: number) {
		const sorted = [...wellData.tops].sort((a, b) => a.depth - b.depth);
		const topD = sorted[topIdx]?.depth;
		if (topD === undefined) return;
		const botD =
			topIdx + 1 < sorted.length ? sorted[topIdx + 1].depth : wellData.depthRange.max;
		workingTopDepth = roundDepthForInput(topD, depthDisplay.unit, 2);
		workingBottomDepth = roundDepthForInput(botD, depthDisplay.unit, 2);
		await wellData.saveWellFocusDepth(topD, botD, true);
	}

	// Borehole Environmental Correction parameters
	// Environmental correction parameters live in shared workbench state so they persist across module
	// switches and are restored per zone / depth interval from saved well config.
	const ep = workbench.envCorrParams;

	let headerWaterDepthM = $derived(parseHeaderWaterDepthMeters(wellData.header));
	let waterDepthMatchesHeader = $derived(
		headerWaterDepthM !== null &&
			headerWaterDepthM > 0 &&
			ep.offshore &&
			Math.abs((ep.waterDepth || 0) - headerWaterDepthM) <= 0.1
	);
	const waterDepthBinding = {
		get: () => Number(depthFromMeters(ep.waterDepth || 0, depthDisplay.unit).toFixed(1)),
		set: (val: number) => {
			if (val !== waterDepthBinding.get()) {
				const clamped = Math.max(0, val);
				ep.waterDepth = Number(depthToMeters(clamped, depthDisplay.unit).toFixed(2));
			}
		}
	};

	function seedManualFromHoleSections() {
		const sections = wellData.holeSections;
		if (!sections || sections.length === 0) return;
		const deepest = [...sections].sort((a, b) => b.bottom - a.bottom)[0];
		if (!deepest) return;
		if (deepest.bit_size != null && Number.isFinite(deepest.bit_size) && deepest.bit_size > 0) {
			ep.bitsizeDefault = deepest.bit_size;
			workbench.badholeParams.bitsizeDefault = deepest.bit_size;
		}
		if (
			deepest.mud_type === 'WBM' ||
			deepest.mud_type === 'OBM' ||
			deepest.mud_type === 'SBM'
		) {
			ep.mudType = deepest.mud_type;
		}
		if (
			deepest.mud_weight != null &&
			Number.isFinite(deepest.mud_weight) &&
			deepest.mud_weight > 0
		) {
			ep.mudWeight = deepest.mud_weight;
		}
		if (
			deepest.mud_salinity != null &&
			Number.isFinite(deepest.mud_salinity) &&
			deepest.mud_salinity >= 0
		) {
			ep.salinityPpm = deepest.mud_salinity;
		}
		if (deepest.rmf != null && Number.isFinite(deepest.rmf) && deepest.rmf > 0) {
			ep.rmf = deepest.rmf;
		}
		if (deepest.rmf_temp != null && Number.isFinite(deepest.rmf_temp) && deepest.rmf_temp > 0) {
			ep.rmfTempC = deepest.rmf_temp;
		}
		if (deepest.rm != null && Number.isFinite(deepest.rm) && deepest.rm > 0) {
			ep.rm = deepest.rm;
		}
		if (deepest.rm_temp != null && Number.isFinite(deepest.rm_temp) && deepest.rm_temp > 0) {
			ep.rmTempC = deepest.rm_temp;
		}
		if (deepest.kcl_pct != null && Number.isFinite(deepest.kcl_pct) && deepest.kcl_pct >= 0) {
			ep.kclPct = deepest.kcl_pct;
		}
		if (typeof deepest.barite === 'boolean') {
			ep.barite = deepest.barite;
		}
	}

	function jumpToHoleSections() {
		workbench.ancillarySubTab = 'hole_sections';
		workbench.singleWellStep = 'ancillary';
	}

	$effect(() => {
		const gen = wellData.wellLoadGeneration;
		const hdr = wellData.header || {};
		// Seed env-correction defaults from the well header / hole sections once per well load, unless saved
		// parameters were restored for the active zone / depth selection.
		if (gen !== lastEnvHeaderSyncGen && (Object.keys(hdr).length > 0 || wellData.holeSections.length > 0)) {
			lastEnvHeaderSyncGen = gen;
			if (untrack(() => moduleParams.status['qaqc-env']?.matched)) return;
			if (
				typeof hdr.bit_size === 'number' &&
				Number.isFinite(hdr.bit_size) &&
				hdr.bit_size > 0
			) {
				ep.bitsizeDefault = hdr.bit_size;
				workbench.badholeParams.bitsizeDefault = hdr.bit_size;
			}
			if (
				typeof hdr.mud_density === 'number' &&
				Number.isFinite(hdr.mud_density) &&
				hdr.mud_density > 0
			) {
				ep.mudWeight =
					hdr.mud_density <= 3.0
						? Number((hdr.mud_density * 8.3454).toFixed(2))
						: hdr.mud_density;
			}
			if (typeof hdr.kcl_pct === 'number' && Number.isFinite(hdr.kcl_pct) && hdr.kcl_pct >= 0) {
				ep.kclPct = hdr.kcl_pct;
			}
			if (typeof hdr.barite === 'boolean') {
				ep.barite = hdr.barite;
			}
			if (
				typeof hdr.surface_temp === 'number' &&
				Number.isFinite(hdr.surface_temp) &&
				hdr.surface_temp > 0
			) {
				ep.surfaceTemp = hdr.surface_temp <= 60 ? Number(((hdr.surface_temp * 9) / 5 + 32).toFixed(1)) : hdr.surface_temp;
			}
			if (
				typeof hdr.seabed_temp_c === 'number' &&
				Number.isFinite(hdr.seabed_temp_c)
			) {
				ep.seabedTempC = hdr.seabed_temp_c;
			}
			syncHeaderToEnvParams(hdr, ep);
			if (wellData.holeSections.length > 0) {
				seedManualFromHoleSections();
			}
		}
	});

	// Environmental correction QC outputs (per-curve reliability, assumed inputs, resolved environment)
	type EnvQcCurveSummary = {
		samples: number;
		good_pct: number;
		corrected_pct: number;
		unreliable_pct: number;
		mean_conf: number | null;
		mean_abs_delta: number | null;
		p95_abs_delta: number | null;
	};
	type EnvQcAssertion = {
		id: string;
		label: string;
		status: 'pass' | 'warn' | 'fail';
		detail: string;
	};
	let envQcSummary = $state<Record<string, EnvQcCurveSummary> | null>(null);
	let envQcAssertions = $state<EnvQcAssertion[]>([]);
	let envVendorDetected = $state<Record<string, string[]>>({});
	let envAssumptions = $state<string[]>([]);
	const ENV_SKIPPABLE_CURVES = ['GR', 'NPHI', 'RHOB', 'PEF', 'RT', 'DT'] as const;
	function toggleEnvSkipCurve(curve: string) {
		const current = Array.isArray(ep.skipCurves) ? ep.skipCurves : [];
		ep.skipCurves = current.includes(curve)
			? current.filter((c) => c !== curve)
			: [...current, curve];
	}
	let envInfo = $state<{
		tool_type: string;
		depth_unit: string;
		offshore: boolean;
		top_temp_c: number;
		gradient_c_per_km: number;
		mud_type: string;
		mud_weight_ppg: number;
	} | null>(null);
	const ENV_DELTA_UNITS: Record<string, string> = {
		GR: 'API',
		NPHI: 'v/v',
		RHOB: 'g/cc',
		PEF: 'b/e⁻',
		RT: 'dec',
		DT: 'us/ft'
	};

	// Badhole Flagging diagnostics summary
	let badholeSummary = $state<{
		total_samples: number;
		flagged_count: number;
		flagged_pct: number;
		mild_count?: number;
		severe_count?: number;
		cali_flagged: number;
		drho_flagged: number;
		rhob_nphi_flagged: number;
		rugosity_flagged: number;
		rhob_dtc_flagged?: number;
		ovality_flagged?: number;
		corroborated_flagged?: number;
		rhob_dtc_meta?: {
			evaluated?: boolean;
			sonic_col?: string | null;
			calibrated?: boolean;
			used_gr?: boolean;
			train_count?: number;
			cycle_skip_count?: number;
			gas_protected?: number;
			salt_protected?: number;
		};
		warnings?: string[];
	} | null>(null);

	const DUAL_CALIPER_PAIRS: [string, string][] = [
		['CAL1', 'CAL2'],
		['C1', 'C2'],
		['CALX', 'CALY'],
		['C13', 'C24'],
		['CALI1', 'CALI2'],
		['HCAL1', 'HCAL2']
	];

	let dualCaliperPair = $derived.by(() => {
		for (const pair of DUAL_CALIPER_PAIRS) {
			if (curveList.includes(pair[0]) && curveList.includes(pair[1])) {
				return pair;
			}
		}
		return null;
	});

	let hasSonicForBadhole = $derived(
		['DTC', 'DT', 'DTCO', 'AC'].some((c) => curveList.includes(c))
	);

	let activeBadholeStats = $derived.by(() => {
		const bh =
			wellData.curves['BADHOLE'] ??
			wellData.curves['BAD_HOLE'] ??
			wellData.curves['BAD_HOLE_FLAG'];
		const sev = wellData.curves['BADHOLE_SEV'];
		const base = wellData.curves['BADHOLE_BASE'];
		const indices = wellData.visibleIndices;
		if (!bh || indices.length === 0) {
			return {
				present: false,
				count: 0,
				mild: 0,
				severe: 0,
				manualDiffs: 0,
				total: indices.length,
				pct: 0
			};
		}
		let count = 0;
		let mild = 0;
		let severe = 0;
		let manualDiffs = 0;
		for (const idx of indices) {
			const isBh = Number.isFinite(bh[idx]) && bh[idx] >= 0.5;
			if (isBh) {
				count++;
				if (sev && Number.isFinite(sev[idx]) && sev[idx] >= 1.5) severe++;
				else mild++;
			}
			if (base && Number.isFinite(base[idx])) {
				const isBase = base[idx] >= 0.5;
				if (isBh !== isBase) manualDiffs++;
			}
		}
		return {
			present: true,
			count,
			mild,
			severe,
			manualDiffs,
			total: indices.length,
			pct: indices.length > 0 ? (count / indices.length) * 100 : 0
		};
	});

	async function runBadholeFlagging(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		const selectionMode = selectionIndices !== null;
		wellData.isCalculating = true;
		wellData.lastError = null;
		const bp = workbench.badholeParams;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/badhole_flagging`,
				{
					use_cali: bp.useCali,
					cali_threshold: bp.caliThreshold,
					undergauge_thold: bp.undergaugeThold > 0 ? bp.undergaugeThold : 0,
					use_hole_sections: bp.useHoleSections && wellData.holeSections.length > 0,
					auto_bitsize: bp.autoBitsize,
					bitsize_default: bp.bitsizeDefault,
					use_drho: bp.useDrho,
					drho_threshold: bp.drhoThreshold,
					drho_neg_threshold: bp.drhoNegThreshold > 0 ? bp.drhoNegThreshold : bp.drhoThreshold,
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
					use_rhob_dtc: bp.useRhobDtc,
					rhob_dtc_threshold: bp.rhobDtcThreshold,
					rhob_dtc_gas_guard: bp.rhobDtcGasGuard,
					rhob_dtc_salt_guard: bp.rhobDtcSaltGuard,
					rhob_dtc_min_run: Math.round(bp.rhobDtcMinRun ?? 2),
					use_ovality: bp.useOvality && Boolean(dualCaliperPair),
					ovality_threshold: bp.ovalityThreshold,
					use_corroborated: bp.useCorroborated,
					depth_unit: 'm',
					buffer_pts: Math.round(bp.bufferPts ?? 0),
					bridge_gap: Math.round(bp.bridgeGap ?? 0),
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					save: persist && !selectionMode
				}
			);
			if (res.data) {
				wellData.mergeComputedCurves(res.data, res.stats, selectionIndices);
				wellData.markModuleComputed('qaqc-badhole', res.data);
			}
			if (res.badhole_summary) {
				badholeSummary = res.badhole_summary;
			}
			if (res.provenance) {
				wellData.setModuleProvenance('qaqc-badhole', res.provenance);
			}
			if (persist) {
				if (selectionMode) {
					await wellData.saveModuleComputed('qaqc-badhole', 'Badhole Flags Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Badhole Flags Saved ✓';
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Badhole flagging error';
		} finally {
			wellData.isCalculating = false;
		}
	}

	async function applyBadholeBrushOverride(action: 'mark' | 'clear' | 'reset_to_base') {
		if (!workbench.projectId || !workbench.wellId) return;
		const dept = wellData.curves['DEPTH'] ?? wellData.curves['DEPT'] ?? [];
		const depths: number[] = [];
		if (action !== 'reset_to_base') {
			for (const idx of workbench.brushedDepthIndices) {
				const d = dept[idx];
				if (Number.isFinite(d)) depths.push(d);
			}
			if (depths.length === 0) {
				wellData.lastError = 'Brush an interval on the log track or crossplot first.';
				return;
			}
		}
		wellData.isCalculating = true;
		wellData.lastError = null;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/badhole_brush`,
				{
					action,
					depths,
					save: false
				}
			);
			if (res.data) {
				wellData.mergeComputedCurves(res.data, res.stats);
				wellData.markModuleComputed('qaqc-badhole', res.data);
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Failed to update badhole override';
		} finally {
			wellData.isCalculating = false;
		}
	}

	async function saveBadholeFlagging() {
		await wellData.saveModuleComputed('qaqc-badhole', 'Badhole Flags Saved ✓');
	}

	const BADHOLE_CURVES = [
		'BADHOLE',
		'BADHOLE_BASE',
		'BADHOLE_SEV',
		'BADHOLE_REASON',
		'BAD_HOLE',
		'BAD_HOLE_FLAG',
		'BS',
		'DCALI',
		'CALI_OVALITY',
		'RHOB_DTC_PRED',
		'RHOB_DTC_RESID',
		'CALI_FLAG',
		'DRHO_FLAG',
		'BOUNDS_FLAG',
		'RUGOSITY_FLAG',
		'RHOB_DTC_FLAG',
		'OVALITY_FLAG'
	];

	async function revertBadholeFlagging() {
		const present = BADHOLE_CURVES.filter((c) => Boolean(wellData.curves[c]));
		if (present.length > 0) {
			const persist = !wellData.hasPendingComputed('qaqc-badhole');
			await wellData.clearCalculatedCurves({
				scope: 'full',
				curves: present,
				persist
			});
		}
		badholeSummary = null;
	}

	function selectFlaggedBadholeInLasso() {
		const bh =
			wellData.curves['BADHOLE'] ??
			wellData.curves['BAD_HOLE'] ??
			wellData.curves['BAD_HOLE_FLAG'];
		if (!bh) return;
		const flaggedIndices: number[] = [];
		for (const idx of wellData.visibleIndices) {
			if (Number.isFinite(bh[idx]) && bh[idx] >= 0.5) {
				flaggedIndices.push(idx);
			}
		}
		workbench.setBrushedIndices(flaggedIndices);
	}

	// Badhole RHOB & NPHI Reconstruction diagnostics summaries
	let rhobReconSummary = $state<{
		method_requested: string;
		method_used: string;
		joint_multivariate?: boolean;
		predictors_used: string[];
		reconstructed_count: number;
		badhole_count: number;
		valid_count: number;
		reconstructed_pct: number;
		good_hole_count: number;
		good_hole_rmse: number | null;
		good_hole_mae: number | null;
		good_hole_r2: number | null;
		good_hole_bias: number | null;
		mean_drhob: number;
		mean_abs_drhob: number;
		hc_risk_count: number;
		nphi_washout_risk_count: number;
		warnings: string[];
		gardner_a?: number;
		gardner_b?: number;
		gardner_calibrated?: boolean;
	} | null>(null);

	let nphiReconSummary = $state<{
		enabled: boolean;
		scope: string;
		method_requested: string;
		method_used: string;
		predictors_used: string[];
		reconstructed_count: number;
		severe_badhole_count: number;
		mild_badhole_count: number;
		mild_env_corr_count: number;
		good_hole_rmse: number | null;
		good_hole_r2: number | null;
		mean_dnphi: number;
		warnings: string[];
	} | null>(null);

	let jointReconSummary = $state<{
		joint_multivariate: boolean;
		vsh_dn_vs_gr_median_abs: number | null;
		warnings: string[];
	} | null>(null);

	let dtcReconSummary = $state<{
		enabled: boolean;
		scope: string;
		method_requested: string;
		method_used: string;
		predictors_used: string[];
		reconstructed_count: number;
		badhole_count: number;
		cycle_skip_count: number;
		good_hole_rmse: number | null;
		good_hole_r2: number | null;
		good_hole_ccc?: number | null;
		mean_ddtc: number;
		unit: string;
		warnings: string[];
	} | null>(null);

	let dtsReconSummary = $state<{
		enabled: boolean;
		scope: string;
		method_requested: string;
		method_used: string;
		predictors_used: string[];
		reconstructed_count: number;
		badhole_count: number;
		vp_vs_fixed_count: number;
		good_hole_rmse: number | null;
		good_hole_r2: number | null;
		good_hole_ccc?: number | null;
		mean_ddts: number;
		unit: string;
		castagna_a?: number;
		castagna_b?: number;
		castagna_calibrated?: boolean;
		warnings: string[];
	} | null>(null);

	let activeRhobReconStats = $derived.by(() => {
		const flag = wellData.curves['DEN_CORR_FLAG'];
		const corr = wellData.curves['RHOB_DEN_CORR'];
		const indices = wellData.visibleIndices;
		if (!flag || !corr || indices.length === 0) {
			return { present: false, count: 0, total: indices.length, pct: 0 };
		}
		let count = 0;
		for (const idx of indices) {
			if (Number.isFinite(flag[idx]) && flag[idx] >= 0.5) count++;
		}
		return {
			present: true,
			count,
			total: indices.length,
			pct: indices.length > 0 ? (count / indices.length) * 100 : 0
		};
	});

	let hasSonicForRecon = $derived(
		['DTC', 'DT', 'DTCO', 'AC'].some((c) => Boolean(wellData.curves[c]))
	);
	let hasDtsForRecon = $derived(
		['DTS', 'DTSM', 'DT4S', 'DTSH'].some((c) => Boolean(wellData.curves[c]))
	);
	let hasRtForRecon = $derived(
		['RT', 'RD', 'RDEP', 'LLD', 'ILD', 'RESD', 'AT90'].some((c) => Boolean(wellData.curves[c]))
	);
	let activeReconTargetsLabel = $derived(
		[
			'RHOB',
			...(workbench.badholeRhobParams.nphiScope !== 'rhob_only' ? ['NPHI'] : []),
			...(hasSonicForRecon && workbench.badholeRhobParams.dtcScope !== 'off' ? ['DTC'] : []),
			...(hasDtsForRecon && workbench.badholeRhobParams.dtsScope !== 'off' ? ['DTS'] : [])
		].join(' + ')
	);

	async function runBadholeRhobReconstruct(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		wellData.isCalculating = true;
		wellData.lastError = null;
		try {
			const rp = workbench.badholeRhobParams;
			const lp = workbench.lithoParams;
			const activeOverrides = lp.bypassManualOverrides
				? []
				: (lp.manualOverrides ?? []).filter((o) => o.enabled !== false);
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/badhole_rhob_reconstruct`,
				{
					method: rp.method,
					include_nphi: rp.nphiScope === 'rhob_only' ? rp.includeNphi : false,
					ridge_alpha: rp.ridgeAlpha,
					nphi_scope: rp.nphiScope,
					nphi_method: rp.nphiMethod,
					nphi_dcali_threshold: rp.nphiDcaliThreshold,
					nphi_max_threshold: rp.nphiMaxThreshold,
					use_env_corr_in_mild: rp.useEnvCorrInMild,
					dtc_scope: hasSonicForRecon ? rp.dtcScope : 'off',
					dtc_method: rp.dtcMethod,
					dtc_dcali_threshold: rp.dtcDcaliThreshold,
					dts_scope: hasDtsForRecon ? rp.dtsScope : 'off',
					dts_method: rp.dtsMethod,
					dts_dcali_threshold: rp.dtsDcaliThreshold,
					feather_pts: Math.round(rp.featherPts ?? 0),
					splice_mode: rp.spliceMode ?? 'anchored_taper',
					taper_depth_ft: Number(rp.taperDepthFt ?? 3.0),
					infill_missing_nd: Boolean(rp.infillMissingNd ?? true),
					nphi_coupling: rp.nphiCoupling ?? 'physics_prior',
					exclude_hc_from_calibration: Boolean(rp.excludeHcFromCalibration),
					exclude_rt_in_hc: rp.excludeRtInHc ?? 'auto',
					fit_by_zone: Boolean(rp.fitByZone),
					use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
					dry_sand_point: [lp.drySandNphi, lp.drySandRhob],
					dry_clay_point: [lp.dryClayNphi, lp.dryClayRhob],
					rho_water: rp.syncEndpoints ? lp.fluidRhob : rp.rhoWater,
					sync_endpoints: rp.syncEndpoints,
					rho_ma: rp.rhoMa,
					phin_sh: rp.phinSh,
					phid_sh: rp.phidSh,
					gr_clean: lp.gammaSource === 'gr' ? lp.grClean : lp.gammaClean,
					gr_clay: lp.gammaSource === 'gr' ? lp.grClay : lp.gammaShale,
					gamma_source: lp.gammaSource,
					gamma_curve: lp.gammaCurve,
					thorium_curve: lp.thoriumCurve,
					potassium_curve: lp.potassiumCurve,
					gamma_clean: lp.gammaClean,
					gamma_shale: lp.gammaShale,
					cgr_th_coefficient: lp.cgrThCoefficient,
					cgr_k_coefficient: lp.cgrKCoefficient,
					enable_coal_flagging: rp.excludeCoal,
					coal_rhob_max: lp.coalRhobMax,
					coal_nphi_min: lp.coalNphiMin,
					coal_window_size: Math.round(lp.coalWindowSize),
					coal_trend_factor: lp.coalTrendFactor,
					coal_buffer_pts: Math.round(lp.coalBufferPts ?? 1),
					coal_bridge_gap: Math.round(lp.coalBridgeGap ?? 2),
					coal_adaptive_shoulder: lp.coalAdaptiveShoulder ?? true,
					coal_exclude_washout: lp.coalExcludeWashout ?? true,
					coal_washout_dcali: lp.coalWashoutDcali ?? 1.5,
					coal_drho_max: lp.coalExcludeWashout ? (lp.coalDrhoMax ?? 0.15) : null,
					coal_gr_max: lp.coalUseGrGuard ? lp.coalGrMax : null,
					coal_rt_min: lp.coalUseRtGuard ? (lp.coalRtMin ?? 5.0) : null,
					coal_rt_contrast_min: lp.coalUseRtGuard ? (lp.coalRtContrastMin ?? 1.5) : 0.0,
					coal_dtc_min: lp.coalDtcMin ?? 105,
					manual_overrides: activeOverrides.length > 0 ? activeOverrides : undefined,
					...workbench.qcInputFlags,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					save: persist
				}
			);
			if (res?.data) {
				wellData.mergeComputedCurves(res.data, res.stats);
				wellData.markModuleComputed('qaqc-rhob-recon', res.data);
			}
			if (res?.reconstruct_summary) {
				rhobReconSummary = res.reconstruct_summary;
				nphiReconSummary = res.nphi_reconstruct_summary ?? null;
				dtcReconSummary = res.dtc_reconstruct_summary ?? null;
				dtsReconSummary = res.dts_reconstruct_summary ?? null;
				jointReconSummary = res.joint_summary ?? null;
				workbench.badholeRhobLastMeta = {
					wellId: workbench.wellId,
					methodUsed: res.reconstruct_summary.method_used ?? rp.method,
					predictorsUsed: Array.isArray(res.reconstruct_summary.predictors_used)
						? res.reconstruct_summary.predictors_used
						: [],
					source: 'qaqc',
					nphiMethodUsed: res.nphi_reconstruct_summary?.method_used,
					nphiPredictorsUsed: Array.isArray(res.nphi_reconstruct_summary?.predictors_used)
						? res.nphi_reconstruct_summary.predictors_used
						: [],
					nphiScope: rp.nphiScope,
					dtcMethodUsed: res.dtc_reconstruct_summary?.method_used,
					dtcPredictorsUsed: Array.isArray(res.dtc_reconstruct_summary?.predictors_used)
						? res.dtc_reconstruct_summary.predictors_used
						: [],
					dtcScope: rp.dtcScope,
					dtsMethodUsed: res.dts_reconstruct_summary?.method_used,
					dtsPredictorsUsed: Array.isArray(res.dts_reconstruct_summary?.predictors_used)
						? res.dts_reconstruct_summary.predictors_used
						: [],
					dtsScope: rp.dtsScope,
					jointMultivariate: Boolean(res.joint_summary?.joint_multivariate)
				};
			}
			if (res.provenance) {
				wellData.setModuleProvenance('qaqc-rhob-recon', res.provenance);
			}
			if (persist) {
				if (wellData.hasPendingComputed('qaqc-rhob-recon')) {
					await wellData.saveModuleComputed('qaqc-rhob-recon', 'Reconstructed Badhole Logs Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Reconstructed Badhole Logs Saved ✓';
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Badhole reconstruction error';
		} finally {
			wellData.isCalculating = false;
		}
	}

	async function saveBadholeRhobReconstruct() {
		await wellData.saveModuleComputed('qaqc-rhob-recon', 'Reconstructed Badhole Logs Saved ✓');
	}

	const RHOB_RECON_CURVES = [
		'RHOB_DEN_CORR',
		'RHOB_SYN',
		'DEN_CORR_FLAG',
		'NPHI_NEU_CORR',
		'NPHI_SYN',
		'NEU_CORR_FLAG',
		'DTC_CORR',
		'DTC_SYN',
		'DTC_CORR_FLAG',
		'DTS_CORR',
		'DTS_SYN',
		'DTS_CORR_FLAG'
	];

	async function revertBadholeRhobReconstruct() {
		const present = RHOB_RECON_CURVES.filter((c) => Boolean(wellData.curves[c]));
		if (present.length > 0) {
			const persist = !wellData.hasPendingComputed('qaqc-rhob-recon');
			await wellData.clearCalculatedCurves({
				scope: 'full',
				curves: present,
				persist
			});
		}
		rhobReconSummary = null;
		nphiReconSummary = null;
		dtcReconSummary = null;
		dtsReconSummary = null;
		jointReconSummary = null;
		if (workbench.badholeRhobLastMeta?.wellId === workbench.wellId) {
			workbench.badholeRhobLastMeta = null;
		}
		wellData.clearModuleProvenance('qaqc-rhob-recon');
	}

	async function runEnvCorrections(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		const selectionMode = selectionIndices !== null;
		wellData.isCalculating = true;
		wellData.lastError = null;
		try {
			const usingHoleSections = ep.useHoleSections && wellData.holeSections.length > 0;
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/environmental_corrections`,
				{
					use_hole_sections: usingHoleSections,
					bitsize_default: ep.bitsizeDefault,
					mud_weight: usingHoleSections ? null : ep.mudWeight,
					surface_temp: !ep.offshore && ep.overrideTemp ? ep.surfaceTemp : null,
					temp_grad: ep.overrideTemp ? ep.tempGrad : null,
					salinity_ppm: usingHoleSections
						? null
						: ep.mudType === 'WBM'
							? ep.salinityPpm
							: 0,
					rho_mudcake: ep.rhoMudcake,
					tool_type: ep.toolType,
					mud_type: usingHoleSections ? null : ep.mudType,
					res_tool: ep.resTool === 'auto' ? null : ep.resTool,
					depth_unit: ep.depthUnit === 'auto' ? null : ep.depthUnit,
					water_depth: ep.offshore && ep.waterDepth > 0 ? ep.waterDepth : 0,
					water_depth_unit: 'm',
					seabed_temp_c: ep.offshore ? ep.seabedTempC : null,
					rm: usingHoleSections ? null : ep.mudType === 'WBM' && ep.rm > 0 ? ep.rm : null,
					rm_temp_c:
						usingHoleSections ? null : ep.mudType === 'WBM' && ep.rm > 0 ? ep.rmTempC : null,
					rmf: usingHoleSections ? null : ep.mudType === 'WBM' && ep.rmf > 0 ? ep.rmf : null,
					rmf_temp_c:
						usingHoleSections ? null : ep.mudType === 'WBM' && ep.rmf > 0 ? ep.rmfTempC : null,
					kcl_pct:
						usingHoleSections ? null : ep.mudType === 'WBM' && ep.kclPct > 0 ? ep.kclPct : null,
					barite: usingHoleSections ? null : ep.barite ? true : null,
					drho_limit: ep.drhoLimit,
					standoff_in: ep.standoffIn,
					gr_ref_hole_in: ep.grRefHoleIn > 0 ? ep.grRefHoleIn : null,
					nphi_matrix_from: ep.nphiMatrixFrom === 'none' ? null : ep.nphiMatrixFrom,
					nphi_matrix_to: ep.nphiMatrixTo === 'none' ? null : ep.nphiMatrixTo,
					skip_curves: ep.skipCurves.length > 0 ? ep.skipCurves : null,
					formation_salinity_ppm: ep.formationSalinityPpm,
					use_fluid_systems: ep.useFluidSystems ?? true,
					washout_thold: ep.washoutThold,
					use_imputed_logs: Boolean(workbench.lithoParams.useImputedLogs),
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					save: persist && !selectionMode
				}
			);
			if (res.data) {
				wellData.mergeComputedCurves(res.data, res.stats, selectionIndices);
				wellData.markModuleComputed('qaqc-env', res.data);
			}
			envQcSummary = res.qc_summary ?? null;
			envQcAssertions = Array.isArray(res.qc_assertions) ? res.qc_assertions : [];
			envVendorDetected =
				res.vendor_corrected_detected && typeof res.vendor_corrected_detected === 'object'
					? res.vendor_corrected_detected
					: {};
			envAssumptions = Array.isArray(res.assumptions) ? res.assumptions : [];
			envInfo = res.environment ?? null;
			if (res.provenance) {
				wellData.setModuleProvenance('qaqc-env', res.provenance);
			}
			if (persist) {
				if (selectionMode) {
					await wellData.saveModuleComputed('qaqc-env', 'Env Corrections Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Env Corrections Saved ✓';
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Environmental corrections error';
		} finally {
			wellData.isCalculating = false;
		}
	}

	async function saveEnvCorrections() {
		await wellData.saveModuleComputed('qaqc-env', 'Env Corrections Saved ✓');
	}

	const ENV_CORRECTION_CURVES = [
		'GR_ENV_CORR',
		'NPHI_ENV_CORR',
		'RHOB_ENV_CORR',
		'PEF_ENV_CORR',
		'RT_ENV_CORR',
		'CALI_ENV_CORR',
		'DT_ENV_CORR',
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
		'ENV_RW',
		...['GR', 'NPHI', 'RHOB', 'PEF', 'RT', 'DT'].flatMap((l) => [
			`${l}_QC_CONF`,
			`${l}_QC_STATUS`,
			`${l}_SIGMA`,
			`${l}_CORR_DELTA`
		])
	];

	let hasEnvCorrCurves = $derived(
		ENV_CORRECTION_CURVES.some((c) => Boolean(wellData.curves[c]))
	);

	async function revertEnvCorrections() {
		// Stop feeding *_ENV_CORR logs downstream first so dependent modules fall back
		// cleanly to the raw/baseline curves before the corrected columns are dropped.
		ep.useEnvCorrected = false;

		const present = ENV_CORRECTION_CURVES.filter((c) => Boolean(wellData.curves[c]));
		if (present.length > 0) {
			const persist = !wellData.hasPendingComputed('qaqc-env');
			await wellData.clearCalculatedCurves({
				scope: 'full',
				curves: present,
				persist
			});
		}
		envQcSummary = null;
		envQcAssertions = [];
		envVendorDetected = {};
		envAssumptions = [];
		envInfo = null;
		wellData.clearModuleProvenance('qaqc-env');
	}

	// --- Inter-Log Depth Alignment QC & Conditioning ---
	const dap = workbench.depthAlignParams;
	let selectedAlignCurves = $state<Record<string, boolean>>({});
	let alignStatusMsg = $state<string | null>(null);

	const maxShiftBinding = {
		get: () => Number(depthFromMeters(dap.maxShiftM || 3.0, depthDisplay.unit).toFixed(1)),
		set: (val: number) => {
			if (val !== maxShiftBinding.get()) {
				const clamped = Math.max(0.3, val);
				dap.maxShiftM = Number(depthToMeters(clamped, depthDisplay.unit).toFixed(2));
			}
		}
	};

	let liveDepthAlign = $derived.by(() =>
		computeDepthAlignmentQcSummary({
			curves: wellData.curves,
			depthsMeters: wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [],
			indices: wellData.visibleIndices,
			depthUnit: depthDisplay.unit,
			referenceCurve: dap.referenceCurve,
			maxShiftM: dap.maxShiftM,
			windowSizeM: dap.windowSizeM,
			excludeBadhole: dap.excludeBadhole
		})
	);

	// Auto-select OFF_DEPTH / MINOR curves (or curves with manual overrides / tie-points)
	function isAlignCurveSelected(curve: string, status: string, conf: number): boolean {
		if (curve in selectedAlignCurves) return selectedAlignCurves[curve];
		if (curve in dap.manualShiftsM) return true;
		if ((dap.manualTiePoints[curve]?.length ?? 0) > 0) return true;
		return (status === 'OFF_DEPTH' || status === 'MINOR') && conf >= 0.35;
	}

	function toggleAlignCurve(curve: string, currentChecked: boolean) {
		selectedAlignCurves = { ...selectedAlignCurves, [curve]: !currentChecked };
	}

	let activeAlignTargetList = $derived(
		liveDepthAlign.rows
			.filter((r) => isAlignCurveSelected(r.CURVE, r.STATUS, r.CONFIDENCE))
			.map((r) => r.CURVE)
	);

	let defaultToolstringLinks = $derived(
		buildDefaultToolstringLinks(
			liveDepthAlign.rows.map((r) => r.CURVE),
			dap.referenceCurve
		)
	);
	let hasActiveToolstringLinks = $derived(Object.keys(dap.linkedGroups).length > 0);

	function toggleToolstringLinks() {
		if (hasActiveToolstringLinks) {
			dap.linkedGroups = {};
		} else {
			dap.linkedGroups = { ...defaultToolstringLinks };
		}
	}

	function effectiveCurveMode(curve: string): DepthAlignShiftMode {
		return dap.perCurveModes[curve] ?? dap.shiftMode;
	}

	function cycleCurveMode(curve: string) {
		const order: DepthAlignShiftMode[] = ['auto', 'bulk', 'dynamic', 'tie_points'];
		const cur = effectiveCurveMode(curve);
		const next = order[(order.indexOf(cur) + 1) % order.length];
		const nextMap = { ...dap.perCurveModes };
		if (next === dap.shiftMode) {
			delete nextMap[curve];
		} else {
			nextMap[curve] = next;
		}
		dap.perCurveModes = nextMap;
		if (next === 'tie_points') {
			workbench.depthAlignFocusCurve = curve;
			showManualTiePanel = true;
		}
	}

	function setManualShiftDisplay(curve: string, rawVal: string) {
		const trimmed = rawVal.trim();
		const next = { ...dap.manualShiftsM };
		if (!trimmed) {
			delete next[curve];
			dap.manualShiftsM = next;
			return;
		}
		const parsed = Number(trimmed);
		if (!Number.isFinite(parsed)) return;
		next[curve] = depthDisplay.unit === 'ft' ? depthToMeters(parsed, 'ft') : parsed;
		dap.manualShiftsM = next;
	}

	let showManualTiePanel = $state(false);
	let activeTieCurve = $derived.by(() => {
		const focus = workbench.depthAlignFocusCurve;
		if (focus && liveDepthAlign.rows.some((r) => r.CURVE === focus)) return focus;
		return liveDepthAlign.rows[0]?.CURVE ?? null;
	});
	let activeTiePoints = $derived(
		activeTieCurve ? (dap.manualTiePoints[activeTieCurve] ?? []) : []
	);
	let activeTieSegments = $derived(
		analyzeTiePointSegments(
			activeTiePoints.map((p) => ({ coreDepth: p.sourceDepthM, logDepth: p.refDepthM }))
		)
	);
	let activeTieWarnings = $derived(activeTieSegments.filter((s) => s.severity !== 'ok'));
	let hasAnyTieInversion = $derived.by(() => {
		for (const curve of activeAlignTargetList) {
			const effM = effectiveCurveMode(curve);
			const pts = dap.manualTiePoints[curve];
			if (effM === 'tie_points' && pts && pts.length >= 2) {
				const segs = analyzeTiePointSegments(
					pts.map((p) => ({ coreDepth: p.sourceDepthM, logDepth: p.refDepthM }))
				);
				if (segs.some((s) => s.inverted || s.duplicateCore)) return true;
			}
		}
		return false;
	});

	function seedTiePointsForActiveCurve() {
		if (!activeTieCurve) return;
		const row = liveDepthAlign.rows.find((r) => r.CURVE === activeTieCurve);
		if (!row) return;
		const seeded = seedInterLogTiePoints(row, 5, 0.35);
		if (seeded.length === 0) {
			alignStatusMsg = `No reliable windows found to seed tie-points for ${activeTieCurve}`;
			return;
		}
		dap.manualTiePoints = { ...dap.manualTiePoints, [activeTieCurve]: seeded };
		dap.perCurveModes = { ...dap.perCurveModes, [activeTieCurve]: 'tie_points' };
		showManualTiePanel = true;
		alignStatusMsg = `Seeded ${seeded.length} editable tie-points for ${activeTieCurve} from auto drift profile`;
	}

	function addBlankTiePoint() {
		if (!activeTieCurve) return;
		const row = liveDepthAlign.rows.find((r) => r.CURVE === activeTieCurve);
		const existing = dap.manualTiePoints[activeTieCurve] ?? [];
		const depths = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const vis = wellData.visibleIndices;
		const dTop = vis.length > 0 ? Number(depths[vis[0]] ?? 2000) : 2000;
		const dBot = vis.length > 0 ? Number(depths[vis[vis.length - 1]] ?? dTop + 50) : dTop + 50;
		const defaultRef =
			existing.length === 0
				? dTop + 0.25 * (dBot - dTop)
				: Math.min(dBot, existing[existing.length - 1].refDepthM + 0.2 * (dBot - dTop));
		const shiftM = row?.SHIFT_M ?? 0;
		workbench.addLogAlignTiePoint(activeTieCurve, defaultRef - shiftM, defaultRef);
	}

	function updateTiePointDisplay(
		idx: number,
		field: 'sourceDepthM' | 'refDepthM',
		rawVal: string
	) {
		if (!activeTieCurve) return;
		const parsed = Number(rawVal);
		if (!Number.isFinite(parsed)) return;
		const meters = depthDisplay.unit === 'ft' ? depthToMeters(parsed, 'ft') : parsed;
		const pts = [...(dap.manualTiePoints[activeTieCurve] ?? [])];
		if (!pts[idx]) return;
		pts[idx] = { ...pts[idx], [field]: Number(meters.toFixed(3)) };
		dap.manualTiePoints = { ...dap.manualTiePoints, [activeTieCurve]: pts };
	}

	function removeTiePoint(idx: number) {
		if (!activeTieCurve) return;
		const pts = (dap.manualTiePoints[activeTieCurve] ?? []).filter((_, i) => i !== idx);
		const nextMap = { ...dap.manualTiePoints };
		if (pts.length === 0) {
			delete nextMap[activeTieCurve];
		} else {
			nextMap[activeTieCurve] = pts;
		}
		dap.manualTiePoints = nextMap;
	}

	function clearTiePointsForActiveCurve() {
		if (!activeTieCurve) return;
		const nextMap = { ...dap.manualTiePoints };
		delete nextMap[activeTieCurve];
		dap.manualTiePoints = nextMap;
		if (dap.perCurveModes[activeTieCurve] === 'tie_points') {
			const nextModes = { ...dap.perCurveModes };
			delete nextModes[activeTieCurve];
			dap.perCurveModes = nextModes;
		}
		if (workbench.logAlignTiePick.active && workbench.logAlignTiePick.targetCurve === activeTieCurve) {
			workbench.cancelLogAlignTiePick();
		}
	}

	$effect(() => {
		wellData.wellLoadGeneration;
		selectedAlignCurves = {};
		alignStatusMsg = null;
		dap.perCurveModes = {};
		dap.manualShiftsM = {};
		dap.manualTiePoints = {};
		dap.linkedGroups = {};
		workbench.cancelLogAlignTiePick();
	});

	async function runDepthAlignment(applyShifts: boolean = false, persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		if (applyShifts && activeAlignTargetList.length === 0) {
			wellData.lastError = 'Select at least one misaligned curve to depth-shift.';
			return;
		}
		if (applyShifts && hasAnyTieInversion) {
			wellData.lastError =
				'Fix depth inversions or duplicate depths in manual tie-points before applying.';
			return;
		}
		wellData.isCalculating = true;
		wellData.lastError = null;
		alignStatusMsg = null;
		try {
			const manualShiftsPayload =
				Object.keys(dap.manualShiftsM).length > 0 ? dap.manualShiftsM : null;
			const perCurveModesPayload =
				Object.keys(dap.perCurveModes).length > 0 ? dap.perCurveModes : null;
			const manualTiePayload: Record<string, Array<[number, number]>> = {};
			for (const [k, pts] of Object.entries(dap.manualTiePoints)) {
				if (pts.length > 0) {
					manualTiePayload[k] = pts.map((p) => [p.sourceDepthM, p.refDepthM]);
				}
			}
			const linkedGroupsPayload =
				Object.keys(dap.linkedGroups).length > 0 ? dap.linkedGroups : null;

			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/depth_alignment`,
				{
					reference_curve: dap.referenceCurve,
					max_shift: dap.maxShiftM,
					shift_unit: 'm',
					window_size: dap.windowSizeM,
					window_step: Math.max(5.0, Number((dap.windowSizeM / 4).toFixed(1))),
					exclude_badhole: dap.excludeBadhole,
					apply: applyShifts,
					shift_mode: dap.shiftMode,
					per_curve_modes: perCurveModesPayload,
					manual_shifts: manualShiftsPayload,
					manual_tie_points:
						Object.keys(manualTiePayload).length > 0 ? manualTiePayload : null,
					linked_groups: linkedGroupsPayload,
					max_strain_pct: dap.maxStrainPct,
					use_ori_source: true,
					curves_to_shift: applyShifts ? activeAlignTargetList : null,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					save: applyShifts && persist
				}
			);
			if (applyShifts && res.data) {
				wellData.mergeComputedCurves(res.data, res.stats, null);
				wellData.markModuleComputed('qaqc-align', res.data);
				if (res.provenance) {
					wellData.setModuleProvenance('qaqc-align', res.provenance);
				}
				selectedAlignCurves = {};
				const shiftedNames = Object.keys(res.applied_shifts ?? {});
				const oriNote =
					Array.isArray(res.ori_curves) && res.ori_curves.length > 0
						? ` (originals kept as ${res.ori_curves.join(', ')})`
						: '';
				alignStatusMsg = persist
					? `Saved depth shift for ${shiftedNames.join(', ')}${oriNote} ✓`
					: `Previewed ${dap.shiftMode} shift on ${shiftedNames.join(', ')}${oriNote}`;
				if (persist) {
					wellData.lastSavedMessage = 'Depth Alignment Saved ✓';
				}
			} else if (!applyShifts) {
				const offCnt = res.alignment?.summary?.off_depth_count ?? liveDepthAlign.offDepthCount;
				const minCnt = res.alignment?.summary?.minor_count ?? liveDepthAlign.minorCount;
				alignStatusMsg =
					offCnt > 0 || minCnt > 0
						? `Scan complete: ${offCnt} off-depth, ${minCnt} minor drift vs ${res.alignment?.reference_curve ?? dap.referenceCurve}`
						: `All evaluated curves aligned with ${res.alignment?.reference_curve ?? dap.referenceCurve} ✓`;
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Depth alignment QC failed';
		} finally {
			wellData.isCalculating = false;
		}
	}

	async function saveDepthAlignment() {
		const ok = await wellData.saveModuleComputed('qaqc-align', 'Depth Alignment Saved ✓');
		if (ok) {
			alignStatusMsg = 'Saved aligned curves to well ✓';
		}
	}

	let alignedOriCurves = $derived(
		liveDepthAlign.rows
			.map((r) => r.CURVE)
			.filter((c) => Boolean(wellData.curves[`${c}_ORI`]))
	);

	async function revertDepthAlignment() {
		// Always include every backed-up raw curve (not just those visible in the current
		// depth/zone filter or reference-curve table) so filtered-out shifted curves cannot linger.
		const targets = Array.from(
			new Set([...alignedOriCurves, ...wellData.oriBackedUpCurves])
		);
		if (targets.length === 0) return;
		const persist = !wellData.hasPendingComputed('qaqc-align');
		const restored = await wellData.restoreMultipleCurvesFromOri(targets, persist, true);
		selectedAlignCurves = {};
		dap.perCurveModes = {};
		dap.manualShiftsM = {};
		dap.manualTiePoints = {};
		dap.linkedGroups = {};
		workbench.cancelLogAlignTiePick();
		wellData.clearModuleProvenance('qaqc-align');
		if (restored.length > 0) {
			const downstreamConditioned = [
				...ENV_CORRECTION_CURVES,
				...RHOB_RECON_CURVES,
				...ENHANCEMENT_CURVES
			].filter((c) => Boolean(wellData.curves[c]));
			alignStatusMsg =
				downstreamConditioned.length > 0
					? `Restored ${restored.join(', ')} to unaligned raw depth ✓ (${downstreamConditioned.length} conditioned curve(s) marked stale — re-run or reset them)`
					: `Restored ${restored.join(', ')} to unaligned raw depth ✓`;
		}
	}
	let qaqcProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const { staleUpstream, staleDownstream } = splitStalenessForOutputs(
			['BADHOLE', 'RHOB_RECON', 'NPHI_RECON', 'GR_ENV_CORR', 'RHOB_ENV_CORR', 'NPHI_ENV_CORR', 'RT_ENV_CORR'],
			wellData.staleCurvesMeta,
			wellData.staleCurveNames
		);
		const latestBackend =
			wellData.getModuleProvenance('qaqc-env') ??
			wellData.getModuleProvenance('qaqc-enhance') ??
			wellData.getModuleProvenance('qaqc-align') ??
			wellData.getModuleProvenance('qaqc-rhob-recon') ??
			wellData.getModuleProvenance('qaqc-badhole');
		if (latestBackend) {
			return {
				...latestBackend,
				ssot_anchors: Array.from(
					new Set([
						...(latestBackend.ssot_anchors ?? []),
						'sw-step-2-qaqc',
						'method-env-corrections',
						'method-badhole-flagging',
						'method-badhole-reconstruction'
					])
				),
				stale_upstream: staleUpstream,
				stale_downstream:
					latestBackend.stale_downstream && latestBackend.stale_downstream.length > 0
						? latestBackend.stale_downstream
						: staleDownstream
			};
		}
		const bhArr = wellData.curves['BADHOLE'] ?? [];
		const activeChain: string[] = [];
		if (wellData.curves['GR_ENV_CORR'] || wellData.curves['RHOB_ENV_CORR']) activeChain.push('env_corr');
		if (wellData.curves['BADHOLE']) activeChain.push('badhole_flag');
		if (wellData.curves['RHOB_RECON'] || wellData.curves['NPHI_RECON']) activeChain.push('badhole_recon');
		if (workbench.enhanceParams.useEnhancedLogs) activeChain.push('resolution_enh');
		return {
			module: 'qaqc',
			method: activeChain.length > 0 ? activeChain.join(' → ') : 'raw_inventory',
			ssot_anchor: 'sw-step-2-qaqc',
			ssot_anchors: [
				'sw-step-2-qaqc',
				'method-env-corrections',
				'method-badhole-flagging',
				'method-badhole-reconstruction',
				'method-depth-alignment'
			],
			triggered_by: 'ui',
			saved: null,
			params_used: {
				cali_threshold: { value: workbench.badholeParams.caliThreshold, origin: 'user' },
				drho_threshold: { value: workbench.badholeParams.drhoThreshold, origin: 'user' },
				recon_method: { value: workbench.badholeRhobParams.method, origin: 'user' },
				use_enhanced_logs: { value: Boolean(workbench.enhanceParams.useEnhancedLogs), origin: 'user' }
			},
			units: { cali_threshold: 'in', drho_threshold: 'g/cm3' },
			qc: computeClippingQc(bhArr),
			warnings: envAssumptions.slice(0, 4),
			stale_upstream: staleUpstream,
			stale_downstream: staleDownstream
		};
	});
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['qaqc-badhole', 'qaqc-imputation', 'qaqc-rhob-recon', 'qaqc-env', 'qaqc-enhance']} />
		<InputConditioningBar />
		{#if detectedDisconnectedSegments.length > 0 && dismissedStrayBannerWellGen !== wellData.wellLoadGeneration}
			<div
				class="mx-2 mt-1.5 space-y-1.5 rounded-sm border border-amber-300 bg-amber-50/90 px-2.5 py-2 text-[10.5px] text-amber-950"
			>
				<div class="flex items-start justify-between gap-2">
					<div class="font-semibold text-amber-950">
						⚠ Disconnected log segment{detectedDisconnectedSegments.length > 1 ? 's' : ''} detected ({detectedDisconnectedSegments.length})
					</div>
					<button
						type="button"
						onclick={() => (dismissedStrayBannerWellGen = wellData.wellLoadGeneration)}
						aria-label="Dismiss disconnected log segment notice"
						class="shrink-0 px-1 font-bold text-amber-800 hover:text-amber-950"
					>
						×
					</button>
				</div>
				{#each detectedDisconnectedSegments.slice(0, 3) as seg, segIdx (segIdx)}
					<div
						class="space-y-1 {segIdx > 0 ? 'border-t border-amber-200/80 pt-1.5' : ''}"
					>
						<div class="leading-snug text-amber-900">
							<span class="font-semibold">
								{seg.position === 'below_main'
									? 'Below main interval:'
									: 'Above main interval:'}
							</span>
							<span class="mono-num font-semibold">
								{fmtDepth(depthFromMeters(seg.topM, depthDisplay.unit), depthDisplay.unit)} – {fmtDepth(
									depthFromMeters(seg.bottomM, depthDisplay.unit),
									depthDisplay.unit
								)} MD
							</span>
							in <span class="mono-num font-semibold">{seg.curves.slice(0, 6).join(', ')}{seg.curves.length > 6 ? ` +${seg.curves.length - 6}` : ''}</span>
							({fmtDepth(depthFromMeters(seg.gapM, depthDisplay.unit), depthDisplay.unit)} unlogged gap · {seg.sampleCount.toLocaleString()} pts)
						</div>
						<button
							type="button"
							onclick={() => openTrimForDisconnectedSegment(seg)}
							class="h-6 rounded-sm bg-amber-700 px-2 text-[10.5px] font-semibold text-white hover:bg-amber-800"
						>
							Inspect &amp; Trim Segment →
						</button>
					</div>
				{/each}
				{#if detectedDisconnectedSegments.length > 3}
					<div class="text-[9.5px] text-amber-800">
						+{detectedDisconnectedSegments.length - 3} additional disconnected segment{detectedDisconnectedSegments.length > 4
							? 's'
							: ''}
					</div>
				{/if}
			</div>
		{/if}
		<ParameterSection
			title="Working Depth Interval (Well Focus)"
			badge={`${wellData.visibleIndices.length} / ${wellData.totalDepthRows} rows`}
		>
			<div
				class="mb-1.5 flex items-center justify-between text-[10.5px] text-[var(--text-muted)]"
			>
				<span>
					Full Log Range:
					<strong class="mono-num text-[var(--text-secondary)]">
						{fmtDepth(
							depthFromMeters(wellData.depthRange.min, depthDisplay.unit),
							depthDisplay.unit
						)} – {fmtDepth(
							depthFromMeters(wellData.depthRange.max, depthDisplay.unit),
							depthDisplay.unit
						)}
					</strong>
				</span>
				{#if hasCustomWorkingInterval}
					<span
						class="py-0.2 rounded-xs bg-blue-50 px-1.5 text-[9.5px] font-semibold text-blue-700"
					>
						Saved for {workbench.wellId}
					</span>
				{/if}
			</div>

			<div class="grid grid-cols-2 gap-2">
				<label
					class="block rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
				>
					<span class="mb-0.5 block text-[10px] font-medium text-[var(--text-muted)]">
						Top Depth ({depthDisplay.unit})
					</span>
					<input
						type="number"
						step="any"
						min={Math.floor(depthFromMeters(wellData.depthRange.min, depthDisplay.unit) * 100) / 100}
						max={Math.ceil(depthFromMeters(wellData.depthRange.max, depthDisplay.unit) * 100) / 100}
						bind:value={workingTopDepth}
						class="mono-num h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs font-semibold text-[var(--text-primary)]"
					/>
				</label>
				<label
					class="block rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
				>
					<span class="mb-0.5 block text-[10px] font-medium text-[var(--text-muted)]">
						Bottom Depth ({depthDisplay.unit})
					</span>
					<input
						type="number"
						step="any"
						min={Math.floor(depthFromMeters(wellData.depthRange.min, depthDisplay.unit) * 100) / 100}
						max={Math.ceil(depthFromMeters(wellData.depthRange.max, depthDisplay.unit) * 100) / 100}
						bind:value={workingBottomDepth}
						class="mono-num h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs font-semibold text-[var(--text-primary)]"
					/>
				</label>
			</div>

			{#if wellData.tops.length > 0}
				<div class="mt-1.5 flex flex-wrap items-center gap-1">
					<span class="text-[9.5px] text-[var(--text-muted)]">Quick Zone Focus:</span>
					{#each [...wellData.tops].sort((a, b) => a.depth - b.depth) as t, idx (t.id)}
						<button
							type="button"
							onclick={() => selectZoneDepthInterval(idx)}
							class="mono-num py-0.2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:bg-blue-50 hover:text-blue-800"
							title="Set working Top & Bottom depth to {t.name}"
						>
							{t.name}
						</button>
					{/each}
				</div>
			{/if}

			<div class="mt-1.5 flex gap-1.5">
				<button
					type="button"
					onclick={() => applyWorkingDepthInterval(true)}
					class="h-6 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-[11px] font-semibold text-white hover:bg-blue-700"
				>
					Save Working Interval
				</button>
				{#if hasCustomWorkingInterval}
					<button
						type="button"
						onclick={resetWorkingDepthInterval}
						class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
					>
						Full Well
					</button>
				{/if}
			</div>
		</ParameterSection>

		<ParameterSection title="Required Log Inventory" badge={`${curveList.length} curves`}>
			<div class="flex flex-wrap gap-1">
				{#each REQUIRED_STANDARD as mnem}
					{@const present = curveList.includes(mnem)}
					<button
						type="button"
						onclick={() => {
							if (present) workbench.selectedQaqcCurve = mnem;
						}}
						class="mono-num rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold transition-colors {present
							? workbench.selectedQaqcCurve === mnem
								? 'border-blue-600 bg-blue-600 text-white'
								: 'border-emerald-300 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'
							: 'cursor-not-allowed border-slate-200 bg-slate-100 text-slate-400'}"
					>
						{present ? '✓' : '✕'}
						{mnem}
					</button>
				{/each}
			</div>

			<div class="mt-1.5 flex items-center justify-between">
				<span class="text-[10px] font-semibold text-[var(--text-muted)] uppercase">
					Computed & Custom Curves
				</span>
				{#if wellData.calculatedCurvesPresent.length > 0}
					<button
						type="button"
						onclick={() => {
							showClearCalcPanel = !showClearCalcPanel;
							confirmClearCalc = false;
							if (
								showClearCalcPanel &&
								clearCalcFormations.length === 0 &&
								workbench.selectedZones.length > 0
							) {
								clearCalcFormations = [...workbench.selectedZones];
							}
						}}
						class="rounded-sm border border-red-200 bg-red-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-red-700 hover:bg-red-100"
						title="Clear calculated curves top-to-bottom or by formation"
					>
						{showClearCalcPanel
							? 'Close Clear ✕'
							: `Clear Calc (${wellData.calculatedCurvesPresent.length})`}
					</button>
				{/if}
			</div>
			{#if showClearCalcPanel && wellData.calculatedCurvesPresent.length > 0}
				<div
					class="my-1.5 flex flex-col gap-1.5 rounded-sm border border-red-200 bg-red-50/40 p-2"
				>
					<div class="flex items-center justify-between">
						<span class="text-[10px] font-bold tracking-wider text-red-900 uppercase">
							Clear Calculated Curves
						</span>
						<span class="mono-num text-[9.5px] text-red-700">
							{wellData.calculatedCurvesPresent.length} curve(s)
						</span>
					</div>

					<!-- Scope selector -->
					<div class="grid grid-cols-3 gap-1">
						<button
							type="button"
							onclick={() => {
								clearCalcScope = 'full';
								confirmClearCalc = false;
							}}
							class="h-6 rounded-xs border text-[10px] font-semibold transition-colors {clearCalcScope ===
							'full'
								? 'border-red-600 bg-red-600 text-white'
								: 'border-red-200 bg-white text-red-800 hover:bg-red-50'}"
						>
							Top–Bottom
						</button>
						<button
							type="button"
							disabled={wellData.availableZones.length === 0}
							onclick={() => {
								clearCalcScope = 'formation';
								confirmClearCalc = false;
								if (
									clearCalcFormations.length === 0 &&
									workbench.selectedZones.length > 0
								) {
									clearCalcFormations = [...workbench.selectedZones];
								} else if (
									clearCalcFormations.length === 0 &&
									wellData.availableZones.length > 0
								) {
									clearCalcFormations = [wellData.availableZones[0]];
								}
							}}
							class="h-6 rounded-xs border text-[10px] font-semibold transition-colors disabled:opacity-40 {clearCalcScope ===
							'formation'
								? 'border-red-600 bg-red-600 text-white'
								: 'border-red-200 bg-white text-red-800 hover:bg-red-50'}"
						>
							By Formation
						</button>
						<button
							type="button"
							disabled={workbench.selectedZones.length === 0 &&
								workbench.depthFilter === null}
							onclick={() => {
								clearCalcScope = 'filtered';
								confirmClearCalc = false;
							}}
							class="h-6 rounded-xs border text-[10px] font-semibold transition-colors disabled:opacity-40 {clearCalcScope ===
							'filtered'
								? 'border-red-600 bg-red-600 text-white'
								: 'border-red-200 bg-white text-red-800 hover:bg-red-50'}"
						>
							Active Filter
						</button>
					</div>

					{#if clearCalcScope === 'formation'}
						<div class="flex flex-col gap-1">
							<div class="flex items-center justify-between">
								<span class="text-[9.5px] font-semibold text-red-900">
									Select Formations ({clearCalcFormations.length}/{wellData
										.availableZones.length})
								</span>
								<div class="flex items-center gap-1.5 text-[9.5px]">
									<button
										type="button"
										onclick={() => {
											clearCalcFormations = [...wellData.availableZones];
											confirmClearCalc = false;
										}}
										class="font-semibold text-blue-600 hover:underline"
									>
										All
									</button>
									<button
										type="button"
										onclick={() => {
											clearCalcFormations = [];
											confirmClearCalc = false;
										}}
										class="font-semibold text-slate-500 hover:underline"
									>
										None
									</button>
								</div>
							</div>
							<div
								class="flex max-h-24 flex-wrap gap-1 overflow-y-auto rounded-xs border border-red-200 bg-white p-1"
							>
								{#each wellData.availableZones as zone (zone)}
									{@const active = clearCalcFormations.includes(zone)}
									<button
										type="button"
										onclick={() => toggleClearCalcFormation(zone)}
										class="mono-num rounded-xs border px-1.5 py-0.5 text-[9.5px] font-medium transition-colors {active
											? 'border-red-600 bg-red-600 text-white'
											: 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'}"
									>
										{zone}
									</button>
								{/each}
							</div>
						</div>
					{/if}

					<!-- Module group pills -->
					<div class="flex flex-wrap gap-1">
						{#each Object.entries(CALCULATED_CURVE_GROUPS) as [gKey, grp] (gKey)}
							{@const key = gKey as CalculatedCurveGroupKey}
							{@const active = clearCalcGroups.includes(key)}
							<button
								type="button"
								onclick={() => toggleClearCalcGroup(key)}
								class="rounded-xs border px-1.5 py-0.5 text-[9.5px] font-medium transition-colors {active
									? 'border-blue-600 bg-blue-50 text-blue-800'
									: 'border-slate-200 bg-white text-slate-400'}"
							>
								{active ? '✓' : ''}
								{grp.label}
							</button>
						{/each}
					</div>

					<!-- Confirm / Execute -->
					{#if !confirmClearCalc}
						<button
							type="button"
							disabled={isClearingCalc ||
								(clearCalcScope === 'formation' &&
									clearCalcFormations.length === 0)}
							onclick={() => (confirmClearCalc = true)}
							class="h-6 w-full rounded-xs bg-red-600 text-[10.5px] font-semibold text-white hover:bg-red-700 disabled:opacity-40"
						>
							{clearCalcScope === 'full'
								? 'Clear Calculated Curves (Full Well)...'
								: clearCalcScope === 'formation'
									? `Clear in ${clearCalcFormations.length} Formation(s)...`
									: 'Clear in Active Filter...'}
						</button>
					{:else}
						<div class="flex items-center gap-1">
							<button
								type="button"
								onclick={() => (confirmClearCalc = false)}
								class="h-6 flex-1 rounded-xs border border-[var(--border-hairline)] bg-white text-[10px] font-medium text-[var(--text-secondary)]"
							>
								Cancel
							</button>
							<button
								type="button"
								disabled={isClearingCalc}
								onclick={handleClearCalculatedCurves}
								class="h-6 flex-1 rounded-xs bg-red-700 text-[10px] font-bold text-white hover:bg-red-800 disabled:opacity-50"
							>
								{isClearingCalc ? 'Clearing...' : 'Confirm Clear'}
							</button>
						</div>
					{/if}
				</div>
			{/if}
			<div class="flex flex-wrap gap-1">
				{#each [...EVALUATED_CURVES.filter( (m) => curveList.includes(m) ), ...customOrExtraCurves] as mnem (mnem)}
					<button
						type="button"
						onclick={() => (workbench.selectedQaqcCurve = mnem)}
						class="mono-num rounded-sm border px-1.5 py-0.5 text-[10px] font-medium transition-colors {workbench.selectedQaqcCurve ===
						mnem
							? 'border-blue-600 bg-blue-600 text-white'
							: 'border-blue-200 bg-blue-50 text-blue-700 hover:bg-blue-100'}"
					>
						{mnem}
					</button>
				{/each}
			</div>
		</ParameterSection>

		<!-- NEW: Curve Data Editing & Curve Management Section -->
		<div bind:this={curveEditorSectionEl}>
		<ParameterSection
			title="Curve Editor & Management"
			badge={workbench.selectedQaqcCurve || 'Select Curve'}
		>
			<button
				type="button"
				onclick={() => {
					workbench.crossplotTemplateOverride = 'curve-depth';
					if (workbench.rightPaneTab === 'grid') workbench.rightPaneTab = 'split';
				}}
				class="h-6 w-full rounded-sm border border-blue-200 bg-blue-50 text-[10px] font-semibold text-blue-700 hover:bg-blue-100"
			>
				View log vs depth in right pane
			</button>
			<!-- Target Curve Picker + Revert Button -->
			<div class="flex items-center gap-1.5">
				<span class="shrink-0 text-[11px] font-medium text-[var(--text-secondary)]"
					>Curve:</span
				>
				<select
					bind:value={workbench.selectedQaqcCurve}
					class="mono-num h-7 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0 text-xs font-semibold text-[var(--text-primary)]"
				>
					{#each curveList as c (c)}
						<option value={c}>
							{c}
							{getCurveUnit(c) ? `(${getCurveUnit(c)})` : ''}
						</option>
					{/each}
				</select>
				{#if canRevertActiveCurve}
					<button
						type="button"
						onclick={handleRestoreCurve}
						title={activeOriCurveName
							? `Restore ${workbench.selectedQaqcCurve} from ${activeOriCurveName}${activeCurveEditInfo.backupSource && activeCurveEditInfo.backupSource !== workbench.selectedQaqcCurve ? ` (originally from ${activeCurveEditInfo.backupSource})` : ''}`
							: 'Restore curve to original baseline'}
						class="h-7 shrink-0 rounded-sm border border-amber-300 bg-amber-50 px-2 text-[10px] font-semibold text-amber-800 hover:bg-amber-100"
					>
						↺ Revert
					</button>
				{/if}
				{#if wellData.oriBackedUpCurves.length > 1}
					<button
						type="button"
						onclick={handleRestoreAllEditedCurves}
						title="Restore all edited curves ({wellData.oriBackedUpCurves.join(', ')}) from *_ORI backups"
						class="h-7 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
					>
						↺ All ({wellData.oriBackedUpCurves.length})
					</button>
				{/if}
			</div>
			{#if activeOriCurveName}
				<div
					class="mt-1 flex items-center justify-between rounded-xs border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] text-slate-600"
				>
					<span>
						Backup: <strong class="mono-num text-slate-800">{activeOriCurveName}</strong>
						{#if activeCurveEditInfo.backupSource && activeCurveEditInfo.backupSource !== workbench.selectedQaqcCurve}
							<span class="text-slate-500">
								(from <span class="mono-num">{activeCurveEditInfo.backupSource}</span>)
							</span>
						{/if}
					</span>
					<button
						type="button"
						onclick={() => {
							if (activeOriCurveName)
								workbench.selectedQaqcCurve = activeOriCurveName;
						}}
						class="font-semibold text-blue-700 hover:underline"
					>
						View {activeOriCurveName}
					</button>
				</div>
			{/if}
			{#if wellData.lastUnitWarning}
				<div
					class="mt-1 flex items-start justify-between gap-1.5 rounded-xs border border-amber-300 bg-amber-50 px-2 py-1 text-[10px] leading-snug text-amber-900"
				>
					<span>⚠ {wellData.lastUnitWarning}</span>
					<button
						type="button"
						onclick={() => (wellData.lastUnitWarning = null)}
						aria-label="Dismiss unit warning"
						class="shrink-0 font-bold text-amber-800 hover:text-amber-950"
					>
						×
					</button>
				</div>
			{/if}

			<!-- Mode Switcher: Math / Conditioning vs. Splice Runs vs. Trim / Null vs. Manage -->
			<div
				class="mt-1.5 grid grid-cols-4 gap-0.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5"
			>
				<button
					type="button"
					onclick={() => (editorMode = 'math')}
					class="h-6 rounded-xs text-[10px] font-medium transition-colors {editorMode ===
					'math'
						? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Shift / Scale
				</button>
				<button
					type="button"
					onclick={() => (editorMode = 'splice')}
					class="h-6 rounded-xs text-[10px] font-medium transition-colors {editorMode ===
					'splice'
						? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Splice Runs
				</button>
				<button
					type="button"
					onclick={() => (editorMode = 'trim')}
					class="h-6 rounded-xs text-[10px] font-medium transition-colors {editorMode ===
					'trim'
						? 'bg-[var(--bg-surface)] font-semibold text-red-700 shadow-2xs'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Trim / Null
				</button>
				<button
					type="button"
					onclick={() => (editorMode = 'manage')}
					class="h-6 rounded-xs text-[10px] font-medium transition-colors {editorMode ===
					'manage'
						? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
						: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
				>
					Manage
				</button>
			</div>

			{#if editorMode === 'math'}
				<!-- Scope Selection (Full Well vs Filtered vs Interval vs Brushed) -->
				<div class="mt-1.5 flex flex-wrap items-center justify-between gap-1 text-[11px]">
					<span class="text-[var(--text-secondary)]">Target Scope:</span>
					<div class="flex flex-wrap items-center gap-1">
						<button
							type="button"
							onclick={() => (editScope = 'full')}
							class="rounded-xs border px-1.5 py-0.5 text-[10px] font-medium {editScope ===
							'full'
								? 'border-blue-600 bg-blue-50 font-semibold text-blue-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
						>
							Full ({wellData.totalDepthRows})
						</button>
						<button
							type="button"
							onclick={() => (editScope = 'filtered')}
							class="rounded-xs border px-1.5 py-0.5 text-[10px] font-medium {editScope ===
							'filtered'
								? 'border-blue-600 bg-blue-50 font-semibold text-blue-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
						>
							Filtered ({wellData.visibleIndices.length})
						</button>
						<button
							type="button"
							onclick={() => (editScope = 'interval')}
							class="rounded-xs border px-1.5 py-0.5 text-[10px] font-medium {editScope ===
							'interval'
								? 'border-blue-600 bg-blue-50 font-semibold text-blue-800'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
						>
							Interval
						</button>
						{#if workbench.brushedDepthIndices.size > 0}
							<button
								type="button"
								onclick={() => (editScope = 'brushed')}
								class="rounded-xs border px-1.5 py-0.5 text-[10px] font-medium {editScope ===
								'brushed'
									? 'border-blue-600 bg-blue-50 font-semibold text-blue-800'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
							>
								Lasso ({workbench.brushedDepthIndices.size})
							</button>
						{/if}
					</div>
				</div>

				{#if editScope === 'interval'}
					<div class="mt-1 grid grid-cols-2 gap-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
						<label class="block">
							<span class="block text-[9.5px] text-[var(--text-muted)]">From ({depthDisplay.unit} MD)</span>
							<input
								type="number"
								step="any"
								placeholder="Start"
								bind:value={editIntervalTop}
								class="mono-num h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
							/>
						</label>
						<label class="block">
							<span class="block text-[9.5px] text-[var(--text-muted)]">To ({depthDisplay.unit} MD)</span>
							<input
								type="number"
								step="any"
								placeholder="End"
								bind:value={editIntervalBottom}
								class="mono-num h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[11px]"
							/>
						</label>
					</div>
				{/if}

				<!-- Optional Multi-Curve Batch Mode -->
				<div class="mt-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1">
					<label class="flex cursor-pointer items-center justify-between text-[10px] text-[var(--text-secondary)]">
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={enableBatchCurves}
								onchange={() => {
									if (enableBatchCurves && batchEditCurves.length === 0 && workbench.selectedQaqcCurve) {
										batchEditCurves = [workbench.selectedQaqcCurve];
									}
								}}
								class="h-3 w-3 rounded-xs accent-blue-600"
							/>
							<span>Apply to multiple curves (toolstring batch)</span>
						</span>
						{#if enableBatchCurves}
							<span class="mono-num font-semibold text-blue-700">{batchEditCurves.length} selected</span>
						{/if}
					</label>
					{#if enableBatchCurves}
						<div class="mt-1 flex max-h-16 flex-wrap gap-1 overflow-y-auto">
							{#each curveList.filter((c) => !c.endsWith('_ORI')) as c (c)}
								{@const picked = batchEditCurves.includes(c)}
								<button
									type="button"
									onclick={() => toggleBatchCurve(c)}
									aria-pressed={picked}
									class="mono-num rounded-xs border px-1.5 py-0.5 text-[9.5px] {picked
										? 'border-blue-600 bg-blue-600 font-semibold text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'}"
								>
									{c}
								</button>
							{/each}
						</div>
					{/if}
				</div>

				<!-- Operation Type Selector -->
				<div class="mt-1.5 grid grid-cols-[1fr_145px] items-center gap-x-2">
					<span class="text-xs font-medium text-[var(--text-primary)]">Operation</span>
					<select
						value={editOp}
						onchange={(e) =>
							handleOpChange(
								(e.currentTarget as HTMLSelectElement).value as CurveEditOperation
							)}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="add">Bulk Shift (+ / −)</option>
						<option value="multiply">Multiply (× Factor)</option>
						<option value="divide">Divide (÷ Factor)</option>
						<option value="linear">Linear (a·X + b)</option>
						<option value="clip">Clamp Range [Min, Max]</option>
						<option value="null_outside">Nullify Outliers (NaN)</option>
						<option value="nullify">Nullify Selection (Set NaN)</option>
						<option value="depth_shift">Depth Shift (ΔDepth {depthDisplay.unit})</option>
						<option value="smooth">Moving Average Smooth</option>
					</select>
				</div>

				<!-- Dynamic Controls per Operation -->
				{#if editOp === 'add' || editOp === 'subtract'}
					<NumericScrubber
						label="Bulk Shift Offset (Δ)"
						bind:value={editValue}
						unit={getCurveUnit(workbench.selectedQaqcCurve)}
						min={-500}
						max={500}
						step={0.5}
						decimals={3}
					/>
					<div class="mt-1 flex flex-wrap items-center gap-1">
						<span class="text-[10px] text-[var(--text-muted)]">Quick Nudge:</span>
						{#each [-10, -1, -0.1, -0.01, +0.01, +0.1, +1, +10] as delta}
							<button
								type="button"
								onclick={() => applyQuickPreset('add', delta, false)}
								class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:bg-blue-50 hover:text-blue-800"
							>
								{delta > 0 ? `+${delta}` : delta}
							</button>
						{/each}
					</div>
				{:else if editOp === 'multiply' || editOp === 'divide'}
					<NumericScrubber
						label={editOp === 'multiply' ? 'Multiply Factor (×)' : 'Divide Factor (÷)'}
						bind:value={editValue}
						min={-1000}
						max={1000}
						step={0.1}
						decimals={4}
					/>
					<div class="mt-1 flex flex-wrap items-center gap-1">
						<span class="text-[10px] text-[var(--text-muted)]">Unit Presets:</span>
						<button
							type="button"
							onclick={() => applyQuickPreset('divide', 100, false)}
							class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:bg-blue-50 hover:text-blue-800"
							title="Convert percent (0–100) to decimal fraction (0–1)"
						>
							÷100 (%→v/v)
						</button>
						<button
							type="button"
							onclick={() => applyQuickPreset('multiply', 100, false)}
							class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:bg-blue-50 hover:text-blue-800"
							title="Convert decimal fraction (0–1) to percent (0–100)"
						>
							×100 (v/v→%)
						</button>
						<button
							type="button"
							onclick={() => applyQuickPreset('multiply', 0.3048, false)}
							class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:bg-blue-50 hover:text-blue-800"
						>
							×0.3048 (ft→m)
						</button>
						<button
							type="button"
							onclick={() => applyQuickPreset('multiply', 1000, false)}
							class="mono-num rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:border-blue-400 hover:bg-blue-50 hover:text-blue-800"
						>
							×1000
						</button>
					</div>
				{:else if editOp === 'linear'}
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber
							label="Multiplier (a)"
							bind:value={scaleFactor}
							min={-100}
							max={100}
							step={0.05}
							decimals={3}
						/>
						<NumericScrubber
							label="Offset (b)"
							bind:value={linearOffset}
							min={-500}
							max={500}
							step={0.5}
							decimals={3}
						/>
					</div>
				{:else if editOp === 'clip' || editOp === 'null_outside'}
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber
							label="Min Valid"
							bind:value={clipMin}
							min={-1000}
							max={10000}
							step={0.5}
							decimals={3}
						/>
						<NumericScrubber
							label="Max Valid"
							bind:value={clipMax}
							min={-1000}
							max={100000}
							step={0.5}
							decimals={3}
						/>
					</div>
					<div class="text-[10px] text-[var(--text-muted)]">
						{editOp === 'clip'
							? 'Values outside [Min, Max] will be clamped to the boundary.'
							: 'Spikes outside [Min, Max] will be replaced with NaN (null).'}
					</div>
				{:else if editOp === 'nullify'}
					<div class="rounded-xs border border-amber-200 bg-amber-50/70 px-2 py-1 text-[10px] text-amber-900">
						All samples in the chosen Target Scope ({editScope === 'brushed'
							? `${workbench.brushedDepthIndices.size} lasso pts`
							: editScope === 'interval'
								? 'explicit depth interval'
								: editScope}) will be set to <strong>NaN</strong> (null). For permanent whole-well depth trimming, use the <strong>Trim / Null</strong> tab.
					</div>
				{:else if editOp === 'depth_shift'}
					<NumericScrubber
						label="Depth Shift (+Down / −Up)"
						bind:value={depthShiftEditBinding.get, depthShiftEditBinding.set}
						unit={depthDisplay.unit}
						min={depthDisplay.unit === 'ft' ? -160 : -50}
						max={depthDisplay.unit === 'ft' ? 160 : 50}
						step={depthDisplay.unit === 'ft' ? 0.5 : 0.1}
						decimals={2}
					/>
				{:else if editOp === 'smooth'}
					<NumericScrubber
						label="Window Size (Samples)"
						bind:value={smoothWindow}
						unit="pts"
						min={3}
						max={25}
						step={2}
						decimals={0}
					/>
				{/if}

				<!-- Optional Save-As Output Curve Name -->
				<div class="mt-1.5 flex items-center gap-1.5">
					<span class="shrink-0 text-[10px] text-[var(--text-muted)]">Output Curve:</span>
					<input
						type="text"
						placeholder={`Overwrite ${workbench.selectedQaqcCurve} (or type new name)`}
						bind:value={outputCurveName}
						class="mono-num h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 text-[11px] uppercase placeholder:normal-case"
					/>
				</div>

				<!-- Apply Edit vs Save Buttons -->
				<div class="mt-1.5 flex gap-1.5">
					<button
						type="button"
						disabled={wellData.isCalculating || !workbench.selectedQaqcCurve}
						onclick={() => applyCurveTransform(false)}
						class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
					>
						Apply Edit
					</button>
					<button
						type="button"
						disabled={wellData.isCalculating ||
							!wellData.hasPendingComputed('qaqc-edit')}
						onclick={saveCurveEdit}
						title={wellData.hasPendingComputed('qaqc-edit')
							? 'Save edited curve directly to the well without re-applying transform'
							: 'Click Apply Edit first to preview changes before saving'}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
					>
						Save
					</button>
				</div>
			{:else if editorMode === 'splice'}
				<!-- Curve Splicing Mode: Merge Multiple Log Runs Across Depth Intervals -->
				<div class="mt-1.5 space-y-2">
					<div
						class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2"
					>
						<div class="mb-1.5 flex items-center justify-between">
							<span
								class="text-[10px] font-semibold text-[var(--text-muted)] uppercase"
							>
								Log Runs to Splice ({spliceRuns.length})
							</span>
							<div class="flex items-center gap-1">
								<button
									type="button"
									onclick={sortSpliceRunsByDepth}
									title="Order selected curves from shallowest Top depth to deepest Bottom depth"
									class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 hover:text-[var(--text-primary)]"
								>
									↕ Sort by Top
								</button>
								<button
									type="button"
									onclick={() => addSpliceRun()}
									title="Add another log run to splice"
									class="rounded-xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
								>
									+ Add Run
								</button>
							</div>
						</div>

						<div class="space-y-1.5">
							<p class="text-[9.5px] text-[var(--text-muted)]">
								Set inclusive depth limits in {depthDisplay.unit === 'ft'
									? 'feet'
									: 'metres'} for each run. Leave blank for the full interval.
							</p>
							{#each spliceRuns as runCol, idx (idx)}
								{@const runSt = wellData.stats[runCol]}
								<div class="flex items-center gap-1">
									<span
										class="mono-num flex h-5 w-11 shrink-0 items-center justify-center rounded-xs bg-slate-200/70 text-[9.5px] font-semibold text-slate-700"
									>
										Run {idx + 1}
									</span>
									<select
										value={runCol}
										onchange={(e) =>
											updateSpliceRunAt(
												idx,
												(e.currentTarget as HTMLSelectElement).value
											)}
										class="mono-num h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[11px] font-semibold text-[var(--text-primary)]"
									>
										{#each curveList as c (c)}
											{@const cst = wellData.stats[c]}
											<option value={c}>
												{c} [{cst?.top != null
													? fmtNum(
															depthFromMeters(
																cst.top,
																depthDisplay.unit
															),
															1
														)
													: '—'}–{cst?.bottom != null
													? fmtNum(
															depthFromMeters(
																cst.bottom,
																depthDisplay.unit
															),
															1
														)
													: '—'}{depthDisplay.unit}]
											</option>
										{/each}
									</select>
									{#if idx > 0}
										<button
											type="button"
											onclick={() => swapSpliceRuns(idx - 1, idx)}
											title="Move run up"
											class="h-6 w-5 shrink-0 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[10px] text-[var(--text-secondary)] hover:bg-slate-100"
										>
											↑
										</button>
									{/if}
									{#if spliceRuns.length > 2}
										<button
											type="button"
											onclick={() => removeSpliceRun(idx)}
											title="Remove run from splice list"
											class="h-6 w-5 shrink-0 rounded-xs border border-red-200 bg-red-50 text-[10px] font-bold text-red-600 hover:bg-red-100"
										>
											×
										</button>
									{/if}
								</div>
								{#if runSt}
									<div
										class="flex items-center justify-between pl-12 text-[9.5px] text-[var(--text-muted)]"
									>
										<span>
											Interval: <strong
												class="mono-num text-[var(--text-secondary)]"
												>{runSt.top != null
													? fmtNum(
															depthFromMeters(
																runSt.top,
																depthDisplay.unit
															),
															1
														)
													: '—'} – {runSt.bottom != null
													? fmtNum(
															depthFromMeters(
																runSt.bottom,
																depthDisplay.unit
															),
															1
														)
													: '—'} {depthDisplay.unit}</strong
											>
											({runSt.count} pts)
										</span>
										<span class="mono-num">
											μ={fmtNum(runSt.mean, 2)} | σ={fmtNum(runSt.std, 2)}
										</span>
									</div>
								{/if}
								<div class="grid grid-cols-2 gap-2 pl-12">
									<label
										class="flex items-center gap-1 text-[9.5px] text-[var(--text-muted)]"
									>
										Top
										<input
											type="number"
											step="any"
											aria-label={`Run ${idx + 1} top depth (${depthDisplay.unit})`}
											placeholder="Full"
											value={spliceIntervals[runCol]?.top != null
												? Number(
														depthFromMeters(
															spliceIntervals[runCol].top!,
															depthDisplay.unit
														).toFixed(2)
													)
												: ''}
											oninput={(e) =>
												updateSpliceInterval(
													runCol,
													'top',
													e.currentTarget
												)}
											class="mono-num h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px]"
										/>
									</label>
									<label
										class="flex items-center gap-1 text-[9.5px] text-[var(--text-muted)]"
									>
										Bottom
										<input
											type="number"
											step="any"
											aria-label={`Run ${idx + 1} bottom depth (${depthDisplay.unit})`}
											placeholder="Full"
											value={spliceIntervals[runCol]?.bottom != null
												? Number(
														depthFromMeters(
															spliceIntervals[runCol].bottom!,
															depthDisplay.unit
														).toFixed(2)
													)
												: ''}
											oninput={(e) =>
												updateSpliceInterval(
													runCol,
													'bottom',
													e.currentTarget
												)}
											class="mono-num h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px]"
										/>
									</label>
								</div>
							{/each}
						</div>

						<!-- Overlap / Gap Diagnostics Banner -->
						<p class="mt-1 text-[9.5px] text-[var(--text-muted)]">
							Diagnostics compare the selected intervals of the first two runs.
						</p>
						<div
							class="mt-2 rounded-xs border border-slate-200 bg-[var(--bg-surface)] px-2 py-1 text-[10px]"
						>
							{#if spliceDiagnostics.hasOverlap}
								<div class="flex items-center justify-between text-blue-800">
									<span>
										Overlap: <strong class="mono-num"
											>{spliceDiagnostics.overlapTop != null
												? fmtNum(
														depthFromMeters(
															spliceDiagnostics.overlapTop,
															depthDisplay.unit
														),
														1
													)
												: '—'} – {spliceDiagnostics.overlapBottom != null
												? fmtNum(
														depthFromMeters(
															spliceDiagnostics.overlapBottom,
															depthDisplay.unit
														),
														1
													)
												: '—'} {depthDisplay.unit}</strong
										>
										({spliceDiagnostics.overlapCount} pts)
									</span>
									<span class="mono-num font-semibold">
										ΔMean: {spliceDiagnostics.overlapDeltaMean !== null &&
										spliceDiagnostics.overlapDeltaMean >= 0
											? '+'
											: ''}{fmtNum(spliceDiagnostics.overlapDeltaMean, 3)}
									</span>
								</div>
							{:else if spliceDiagnostics.gapSpan !== null}
								<div class="flex items-center justify-between text-amber-800">
									<span>
										Unlogged Gap: <strong class="mono-num"
											>{spliceDiagnostics.gapTop != null
												? fmtNum(
														depthFromMeters(
															spliceDiagnostics.gapTop,
															depthDisplay.unit
														),
														1
													)
												: '—'} – {spliceDiagnostics.gapBottom != null
												? fmtNum(
														depthFromMeters(
															spliceDiagnostics.gapBottom,
															depthDisplay.unit
														),
														1
													)
												: '—'} {depthDisplay.unit}</strong
										>
									</span>
									<span class="mono-num font-semibold">
										{fmtNum(
											depthFromMeters(
												spliceDiagnostics.gapSpan,
												depthDisplay.unit
											),
											1
										)} {depthDisplay.unit} gap
									</span>
								</div>
							{:else}
								<div class="text-[var(--text-muted)]">
									Combined Interval: <strong
										class="mono-num text-[var(--text-secondary)]"
										>{spliceDiagnostics.combinedTop != null
											? fmtNum(
													depthFromMeters(
														spliceDiagnostics.combinedTop,
														depthDisplay.unit
													),
													1
												)
											: '—'} – {spliceDiagnostics.combinedBottom != null
											? fmtNum(
													depthFromMeters(
														spliceDiagnostics.combinedBottom,
														depthDisplay.unit
													),
													1
												)
											: '—'} {depthDisplay.unit}</strong
									>
								</div>
							{/if}
						</div>
					</div>

					<!-- Overlap Resolution Mode -->
					<div class="grid grid-cols-[1fr_155px] items-center gap-x-2">
						<span class="text-xs font-medium text-[var(--text-primary)]"
							>Overlap Mode</span
						>
						<select
							bind:value={spliceOverlapMode}
							class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
						>
							<option value="blend">Linear Feather Blend</option>
							<option value="splice_depth">Splice Depth Cutoff</option>
							<option value="keep_first">Keep Upper / Run 1</option>
							<option value="keep_last">Keep Lower / Run 2</option>
							<option value="mean">Average (Mean)</option>
						</select>
					</div>

					{#if spliceOverlapMode === 'splice_depth'}
						<div class="space-y-1">
							<NumericScrubber
								label="Splice Tie-In Depth"
								bind:value={spliceDepthBinding.get, spliceDepthBinding.set}
								unit={depthDisplay.unit}
								min={roundDepthForInput(wellData.depthRange.min, depthDisplay.unit, 1)}
								max={roundDepthForInput(wellData.depthRange.max, depthDisplay.unit, 1)}
								step={depthDisplay.unit === 'ft' ? 1 : 0.5}
								decimals={1}
							/>
							{#if spliceDiagnostics.hasOverlap}
								<div
									class="flex items-center justify-between text-[9.5px] text-[var(--text-muted)]"
								>
									<span
										>Uses shallow run ≤ {fmtNum(
											depthFromMeters(spliceDepth, depthDisplay.unit),
											1
										)}{depthDisplay.unit}, deep run &gt; {fmtNum(
											depthFromMeters(spliceDepth, depthDisplay.unit),
											1
										)}{depthDisplay.unit}</span
									>
									<button
										type="button"
										onclick={() =>
											(spliceDepth = spliceDiagnostics.suggestedSpliceDepth)}
										class="mono-num font-semibold text-blue-700 hover:underline"
									>
										Midpoint ({fmtNum(
											depthFromMeters(
												spliceDiagnostics.suggestedSpliceDepth,
												depthDisplay.unit
											),
											1
										)}{depthDisplay.unit})
									</button>
								</div>
							{/if}
						</div>
					{/if}

					<!-- Conditioning Options During Splice -->
					<div
						class="space-y-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[11px]"
					>
						<label
							class="flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]"
						>
							<input
								type="checkbox"
								bind:checked={spliceAutoLevel}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Auto-level secondary run to match mean in overlap</span>
						</label>
						<label
							class="flex cursor-pointer items-center gap-1.5 text-[var(--text-secondary)]"
						>
							<input
								type="checkbox"
								bind:checked={spliceInterpGaps}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span
								>Interpolate small gaps between runs (≤ {fmtNum(
									depthFromMeters(spliceMaxGapM, depthDisplay.unit),
									1
								)} {depthDisplay.unit})</span
							>
						</label>
						{#if spliceInterpGaps}
							<div class="pt-0.5 pl-5">
								<NumericScrubber
									label="Max Gap to Bridge"
									bind:value={spliceMaxGapBinding.get, spliceMaxGapBinding.set}
									unit={depthDisplay.unit}
									min={depthDisplay.unit === 'ft' ? 1 : 0.5}
									max={depthDisplay.unit === 'ft' ? 80 : 25.0}
									step={depthDisplay.unit === 'ft' ? 1 : 0.5}
									decimals={1}
								/>
							</div>
						{/if}
					</div>

					<!-- Target Output Curve Name -->
					<div class="space-y-1">
						<div class="flex items-center gap-1.5">
							<span class="shrink-0 text-[10px] text-[var(--text-muted)]"
								>Output Curve:</span
							>
							<input
								type="text"
								placeholder={`Overwrite ${spliceRuns[0] || workbench.selectedQaqcCurve} (or type new name)`}
								bind:value={spliceTargetName}
								class="mono-num h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 text-[11px] uppercase placeholder:normal-case"
							/>
						</div>
						<div class="flex flex-wrap items-center gap-1">
							<span class="text-[9.5px] text-[var(--text-muted)]"
								>Standard Target:</span
							>
							{#each REQUIRED_STANDARD as stdMnem}
								<button
									type="button"
									onclick={() => (spliceTargetName = stdMnem)}
									class="mono-num py-0.2 rounded-xs border px-1.5 text-[9.5px] font-semibold {spliceTargetName
										.trim()
										.toUpperCase() === stdMnem
										? 'border-blue-600 bg-blue-600 text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700'}"
								>
									{stdMnem}
								</button>
							{/each}
						</div>
					</div>

					<!-- Apply Splice & Save Buttons -->
					<div class="flex gap-1.5">
						<button
							type="button"
							disabled={wellData.isCalculating ||
								spliceDiagnostics.validCols.length < 2}
							onclick={() => applyCurveSplice(false)}
							class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
						>
							Apply Splice
						</button>
						<button
							type="button"
							disabled={wellData.isCalculating ||
								!wellData.hasPendingComputed('qaqc-edit')}
							onclick={saveCurveEdit}
							title={wellData.hasPendingComputed('qaqc-edit')
								? 'Save spliced curve directly to the well'
								: 'Click Apply Splice first to preview spliced curve before saving'}
							class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
						>
							Save
						</button>
					</div>
				</div>
			{:else if editorMode === 'trim'}
				<DepthIntervalTrimPanel
					{curveList}
					activeCurve={workbench.selectedQaqcCurve}
					seedRequest={trimSeedRequest}
					onStatusMessage={(msg) => (editStatusMsg = msg)}
				/>
			{:else}
				<!-- Curve Management Mode: Duplicate, Rename, Delete -->
				<div class="mt-1.5 space-y-2">
					<!-- Duplicate Curve (Non-Destructive Copy / Standard Remap) -->
					<div
						class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2"
					>
						<div
							class="mb-1 text-[10px] font-semibold text-[var(--text-muted)] uppercase"
						>
							Duplicate / Assign <span class="mono-num text-[var(--text-primary)]"
								>{workbench.selectedQaqcCurve}</span
							> As
						</div>
						<div class="flex items-center gap-1.5">
							<input
								type="text"
								placeholder="New or standard mnemonic (e.g. RT)"
								bind:value={duplicateTargetName}
								class="mono-num h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs uppercase"
							/>
							<button
								type="button"
								disabled={wellData.isCalculating || !duplicateTargetUp}
								onclick={() => handleDuplicateCurve(false)}
								class="h-6 shrink-0 rounded-sm bg-[var(--accent-primary)] px-2.5 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
							>
								{duplicateWillOverwrite ? 'Replace...' : 'Duplicate'}
							</button>
						</div>
						<div class="mt-1.5 flex flex-wrap items-center gap-1">
							<span class="text-[9.5px] text-[var(--text-muted)]">Standard Target:</span>
							{#each REQUIRED_STANDARD as stdMnem}
								<button
									type="button"
									onclick={() => (duplicateTargetName = stdMnem)}
									class="mono-num py-0.2 rounded-xs border px-1.5 text-[9.5px] font-semibold {duplicateTargetUp ===
									stdMnem
										? 'border-blue-600 bg-blue-600 text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700'}"
								>
									{stdMnem}
								</button>
							{/each}
						</div>
						{#if duplicateWillOverwrite}
							<div
								class="mt-1.5 space-y-1 rounded-xs border border-amber-300 bg-amber-50/90 p-1.5 text-[10px] text-amber-950"
							>
								<div>
									Target <strong class="mono-num">{duplicateTargetUp}</strong> already exists
									{#if wellData.isCurveEdited(duplicateTargetUp).label}
										<span class="text-amber-800">
											({wellData.isCurveEdited(duplicateTargetUp).label})
										</span>
									{/if}
									and will be replaced with <strong class="mono-num">{workbench.selectedQaqcCurve}</strong>.
								</div>
								{#if duplicateTargetHasOri}
									<div class="text-[9.5px] text-amber-800">
										Existing <span class="mono-num font-semibold">{duplicateTargetUp}_ORI</span> backup will be kept untouched.
									</div>
								{:else}
									<label class="flex cursor-pointer items-center gap-1.5 text-[10px]">
										<input
											type="checkbox"
											bind:checked={duplicatePreserveOri}
											class="h-3 w-3 accent-amber-600"
										/>
										<span>
											Backup overwritten <span class="mono-num font-semibold">{duplicateTargetUp}</span> as
											<span class="mono-num font-semibold">{duplicateTargetUp}_ORI</span>
										</span>
									</label>
								{/if}
								{#if confirmDuplicateOverwrite}
									<div class="flex items-center justify-end gap-1.5 pt-0.5">
										<button
											type="button"
											onclick={() => (confirmDuplicateOverwrite = false)}
											class="h-5 rounded-xs border border-amber-300 bg-white px-2 text-[10px] text-amber-900 hover:bg-amber-100"
										>
											Cancel
										</button>
										<button
											type="button"
											disabled={wellData.isCalculating}
											onclick={() => handleDuplicateCurve(true)}
											class="h-5 rounded-xs bg-amber-700 px-2 text-[10px] font-semibold text-white hover:bg-amber-800 disabled:opacity-50"
										>
											Confirm Replace {duplicateTargetUp}
										</button>
									</div>
								{/if}
							</div>
						{/if}
					</div>

					<!-- Rename Curve -->
					<div
						class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2"
					>
						<div
							class="mb-1 text-[10px] font-semibold text-[var(--text-muted)] uppercase"
						>
							Rename <span class="mono-num text-[var(--text-primary)]"
								>{workbench.selectedQaqcCurve}</span
							> To
						</div>
						<div class="flex items-center gap-1.5">
							<input
								type="text"
								placeholder="Target mnemonic (e.g. RT)"
								bind:value={renameTargetName}
								class="mono-num h-6 min-w-0 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs uppercase"
							/>
							<button
								type="button"
								disabled={wellData.isCalculating ||
									!renameTargetUp ||
									renameTargetUp === workbench.selectedQaqcCurve}
								onclick={() => handleRenameCurve(false)}
								class="h-6 shrink-0 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-[11px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
							>
								{renameWillOverwrite ? 'Replace...' : 'Rename'}
							</button>
						</div>
						{#if renameWillOverwrite}
							<div
								class="mt-1.5 space-y-1 rounded-xs border border-amber-300 bg-amber-50/90 p-1.5 text-[10px] text-amber-950"
							>
								<div>
									Target <strong class="mono-num">{renameTargetUp}</strong> already exists and will be overwritten (and <strong class="mono-num">{workbench.selectedQaqcCurve}</strong> removed).
								</div>
								{#if renameTargetHasOri}
									<div class="text-[9.5px] text-amber-800">
										Existing <span class="mono-num font-semibold">{renameTargetUp}_ORI</span> backup will be kept untouched.
									</div>
								{:else}
									<label class="flex cursor-pointer items-center gap-1.5 text-[10px]">
										<input
											type="checkbox"
											bind:checked={renamePreserveOri}
											class="h-3 w-3 accent-amber-600"
										/>
										<span>
											Backup overwritten <span class="mono-num font-semibold">{renameTargetUp}</span> as
											<span class="mono-num font-semibold">{renameTargetUp}_ORI</span>
										</span>
									</label>
								{/if}
								{#if confirmRenameOverwrite}
									<div class="flex items-center justify-end gap-1.5 pt-0.5">
										<button
											type="button"
											onclick={() => (confirmRenameOverwrite = false)}
											class="h-5 rounded-xs border border-amber-300 bg-white px-2 text-[10px] text-amber-900 hover:bg-amber-100"
										>
											Cancel
										</button>
										<button
											type="button"
											disabled={wellData.isCalculating}
											onclick={() => handleRenameCurve(true)}
											class="h-5 rounded-xs bg-amber-700 px-2 text-[10px] font-semibold text-white hover:bg-amber-800 disabled:opacity-50"
										>
											Confirm Rename → {renameTargetUp}
										</button>
									</div>
								{/if}
							</div>
						{/if}
						{#if missingStandardCurves.length > 0}
							<div class="mt-1.5 flex flex-wrap items-center gap-1">
								<span class="text-[9.5px] text-[var(--text-muted)]"
									>Map to missing standard:</span
								>
								{#each missingStandardCurves as stdMnem}
									<button
										type="button"
										onclick={() => (renameTargetName = stdMnem)}
										class="mono-num py-0.2 rounded-xs border border-blue-200 bg-blue-50 px-1.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
									>
										→ {stdMnem}
									</button>
								{/each}
							</div>
						{/if}
					</div>

					<!-- Delete Curve -->
					<div
						class="flex items-center justify-between rounded-sm border border-red-200 bg-red-50/50 px-2 py-1.5"
					>
						<span class="text-[11px] font-medium text-red-900">
							Delete <strong class="mono-num">{workbench.selectedQaqcCurve}</strong>
						</span>
						{#if !confirmDeleteCurve}
							<button
								type="button"
								disabled={curveList.length <= 1}
								onclick={() => (confirmDeleteCurve = true)}
								class="h-6 rounded-sm border border-red-300 bg-white px-2 text-[11px] font-semibold text-red-600 hover:bg-red-50 disabled:opacity-40"
							>
								Delete Curve...
							</button>
						{:else}
							<div class="flex items-center gap-1">
								<button
									type="button"
									onclick={() => (confirmDeleteCurve = false)}
									class="h-6 rounded-sm border border-[var(--border-hairline)] bg-white px-2 text-[10px] text-[var(--text-secondary)]"
								>
									Cancel
								</button>
								<button
									type="button"
									onclick={handleDeleteCurve}
									class="h-6 rounded-sm bg-red-600 px-2 text-[10px] font-semibold text-white hover:bg-red-700"
								>
									Confirm Delete
								</button>
							</div>
						{/if}
					</div>

					<!-- Clear All Calculated Curves (Top-to-Bottom or By Formation) -->
					{#if wellData.calculatedCurvesPresent.length > 0}
						<div
							class="flex items-center justify-between rounded-sm border border-red-200 bg-red-50/40 px-2 py-1.5"
						>
							<span class="text-[11px] font-medium text-red-900">
								Clear Calculated Curves ({wellData.calculatedCurvesPresent.length})
							</span>
							<button
								type="button"
								onclick={() => {
									showClearCalcPanel = !showClearCalcPanel;
									confirmClearCalc = false;
								}}
								class="h-6 rounded-sm border border-red-300 bg-white px-2 text-[11px] font-semibold text-red-600 hover:bg-red-50"
							>
								{showClearCalcPanel ? 'Hide Options' : 'Configure Clear...'}
							</button>
						</div>
					{/if}
				</div>
			{/if}

			{#if editStatusMsg}
				<div
					class="mono-num mt-1 rounded-xs bg-emerald-50 px-2 py-1 text-[10.5px] font-medium text-emerald-800"
				>
					{editStatusMsg}
				</div>
			{/if}

			{#if wellData.oriBackedUpCurves.length > 0}
				<label
					class="mt-2 flex cursor-pointer items-start gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2"
				>
					<input
						type="checkbox"
						bind:checked={workbench.lithoParams.useEditedLogs}
						class="mt-0.5 h-3.5 w-3.5 shrink-0 accent-blue-600"
					/>
					<span class="text-[10px] leading-snug text-[var(--text-secondary)]">
						<span class="font-semibold text-[var(--text-primary)]">
							Use edited / aligned curves downstream
						</span>
						<br />
						Uncheck to non-destructively bypass in-place edits and evaluate Lithology, Porosity,
						and Saturation on raw <span class="mono-num">*_ORI</span> backups ({wellData.oriBackedUpCurves.join(
							', '
						)}).
					</span>
				</label>
			{/if}
		</ParameterSection>
		</div>

		<ParameterSection
			title="Curve Statistical Distributions (Click to Select)"
			badge={`${curveGroups.raw.length} raw · ${curveGroups.edited.length} edited · ${curveGroups.computed.length} computed`}
		>
			<div class="overflow-x-auto border border-[var(--border-hairline)]">
				<table class="w-full border-collapse text-left text-[11px]">
					<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
						<tr class="h-6 border-b border-[var(--border-hairline)]">
							<th class="px-1.5 font-semibold">Curve</th>
							<th
								class="px-1.5 text-right font-semibold"
								title="Shallowest valid depth ({depthDisplay.unit})"
								>Top ({depthDisplay.unit})</th
							>
							<th
								class="px-1.5 text-right font-semibold"
								title="Deepest valid depth ({depthDisplay.unit})"
								>Bottom ({depthDisplay.unit})</th
							>
							<th
								class="px-1.5 text-center font-semibold"
								title="Depth coverage sparkbar across full well MD range (gaps highlight stray segments)"
								>Span</th
							>
							<th class="px-1.5 text-right font-semibold">Min</th>
							<th class="px-1.5 text-right font-semibold">Max</th>
							<th class="px-1.5 text-right font-semibold">Mean</th>
							<th class="px-1.5 text-right font-semibold" title="Standard Deviation"
								>Std</th
							>
						</tr>
					</thead>
					{#each statGroups as grp (grp.key)}
						{#if grp.curves.length > 0}
							<tbody class="divide-y divide-[var(--border-hairline)]">
								<tr class="h-5 bg-[var(--bg-subtle)]">
									<td
										colspan="8"
										class="px-1.5 text-[10px] font-bold tracking-wide text-[var(--text-secondary)] uppercase"
										title={grp.hint}
									>
										{grp.label} ({grp.curves.length})
									</td>
								</tr>
								{#each grp.curves as c (c)}
									{@const st = wellData.activeStats[c] ?? wellData.stats[c]}
									{@const isSelected = workbench.selectedQaqcCurve === c}
									{@const inSplice =
										editorMode === 'splice' && spliceRuns.includes(c)}
									{@const segs = curveCoverageByName[c] ?? []}
									<tr
										onclick={() => (workbench.selectedQaqcCurve = c)}
										title={`${c}: ${st?.top != null ? fmtNum(depthFromMeters(st.top, depthDisplay.unit), 1) : '—'}–${st?.bottom != null ? fmtNum(depthFromMeters(st.bottom, depthDisplay.unit), 1) : '—'} ${depthDisplay.unit} (${st?.count ?? 0} valid samples)`}
										class="h-6 cursor-pointer transition-colors hover:bg-[var(--bg-subtle)] {isSelected
											? 'bg-blue-50/90 font-semibold'
											: inSplice
												? 'bg-indigo-50/50'
												: ''}"
									>
										<td
											class="mono-num px-1.5 font-semibold whitespace-nowrap text-[var(--text-primary)]"
										>
											<div class="flex items-center justify-between gap-1">
												<span>
													{c}
													{#if getCurveUnit(c)}
														<span
															class="text-[9px] font-normal text-[var(--text-muted)]"
														>
															({getCurveUnit(c)})
														</span>
													{/if}
													{#if grp.key === 'edited'}
														{@const editInfo =
															wellData.isCurveEdited(c)}
														{#if editInfo.label}
															<span
																class="py-0.2 ml-1 rounded-xs border px-1 text-[8.5px] font-medium {editInfo.tone ===
																'import'
																	? 'border-sky-300 bg-sky-50 text-sky-800'
																	: editInfo.tone === 'pending'
																		? 'border-dashed border-amber-400 bg-amber-50/80 text-amber-900'
																		: 'border-amber-300 bg-amber-50 text-amber-800'}"
																title={editInfo.tooltip || editInfo.reason || editInfo.label}
															>
																{editInfo.label}{editInfo.tone === 'pending'
																	? '*'
																	: ''}{editInfo.unitWarning ? ' ⚠' : ''}
															</span>
														{/if}
													{/if}
												</span>
												{#if editorMode === 'splice'}
													{#if inSplice}
														<span
															class="rounded-xs bg-blue-100 px-1 text-[8.5px] font-bold text-blue-800"
														>
															R{spliceRuns.indexOf(c) + 1}
														</span>
													{:else}
														<button
															type="button"
															onclick={(e) => {
																e.stopPropagation();
																addSpliceRun(c);
															}}
															title="Add {c} to splice runs"
															class="rounded-xs border border-blue-200 bg-blue-50 px-1 text-[8.5px] font-semibold text-blue-700 hover:bg-blue-100"
														>
															+Splice
														</button>
													{/if}
												{/if}
											</div>
										</td>
										<td
											class="mono-num px-1.5 text-right text-[var(--text-secondary)]"
										>
											{st?.top != null
												? fmtNum(
														depthFromMeters(st.top, depthDisplay.unit),
														1
													)
												: '—'}
										</td>
										<td
											class="mono-num px-1.5 text-right text-[var(--text-secondary)]"
										>
											{st?.bottom != null
												? fmtNum(
														depthFromMeters(
															st.bottom,
															depthDisplay.unit
														),
														1
													)
												: '—'}
										</td>
										<td class="px-1.5">
											<div
												class="relative h-2 w-14 overflow-hidden rounded-full bg-slate-200/80"
												title={segs.length > 1
													? `${segs.length} disconnected segments (${segs.map((s) => `${fmtNum(depthFromMeters(s.topM, depthDisplay.unit), 0)}–${fmtNum(depthFromMeters(s.bottomM, depthDisplay.unit), 0)} ${depthDisplay.unit}`).join(', ')})`
													: segs.length === 1
														? `Continuous: ${fmtNum(depthFromMeters(segs[0].topM, depthDisplay.unit), 1)}–${fmtNum(depthFromMeters(segs[0].bottomM, depthDisplay.unit), 1)} ${depthDisplay.unit}`
														: 'No valid samples'}
											>
												{#each segs as seg, sIdx (sIdx)}
													<div
														style="left: {seg.leftPct}%; width: {seg.widthPct}%;"
														class="absolute top-0 bottom-0 rounded-xs {segs.length > 1
															? 'bg-amber-500'
															: 'bg-blue-500'}"
													></div>
												{/each}
											</div>
										</td>
										<td class="mono-num px-1.5 text-right"
											>{fmtNum(st?.min, 2)}</td
										>
										<td class="mono-num px-1.5 text-right"
											>{fmtNum(st?.max, 2)}</td
										>
										<td class="mono-num px-1.5 text-right"
											>{fmtNum(st?.mean, 2)}</td
										>
										<td class="mono-num px-1.5 text-right"
											>{fmtNum(st?.std, 2)}</td
										>
									</tr>
								{/each}
							</tbody>
						{/if}
					{/each}
				</table>
			</div>
		</ParameterSection>

		<ParameterSection
			title="Badhole Flagging"
			badge={activeBadholeStats.present
				? `${activeBadholeStats.count} pts (${fmtNum(activeBadholeStats.pct, 1)}%)`
				: 'CALI / DRHO / DTC'}
		>
			<!-- Status Banner & Quick Actions -->
			<div
				class="mb-2 space-y-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5 text-[10.5px]"
			>
				<div class="flex items-center justify-between gap-1.5">
					<div class="flex flex-wrap items-center gap-1.5">
						<span
							class="inline-block h-2 w-2 rounded-full {activeBadholeStats.count > 0
								? 'bg-red-600'
								: activeBadholeStats.present
									? 'bg-emerald-500'
									: 'bg-slate-300'}"
						></span>
						{#if activeBadholeStats.present}
							<span class="font-medium text-[var(--text-primary)]">
								Flagged: <strong class="mono-num text-red-700"
									>{activeBadholeStats.count}</strong
								>
								/ {activeBadholeStats.total} ({fmtNum(activeBadholeStats.pct, 1)}%)
							</span>
							{#if activeBadholeStats.count > 0 && wellData.curves['BADHOLE_SEV']}
								<span class="mono-num rounded-xs bg-amber-50 px-1 py-0.2 text-[9px] font-semibold text-amber-800 border border-amber-200">
									{activeBadholeStats.mild} mild
								</span>
								<span class="mono-num rounded-xs bg-red-50 px-1 py-0.2 text-[9px] font-semibold text-red-800 border border-red-200">
									{activeBadholeStats.severe} severe
								</span>
							{/if}
							{#if activeBadholeStats.manualDiffs > 0}
								<span class="mono-num rounded-xs bg-indigo-50 px-1 py-0.2 text-[9px] font-semibold text-indigo-800 border border-indigo-200">
									{activeBadholeStats.manualDiffs} manual
								</span>
							{/if}
						{:else}
							<span class="text-[var(--text-muted)]">No BADHOLE curve computed yet</span>
						{/if}
					</div>
					{#if activeBadholeStats.count > 0}
						<button
							type="button"
							onclick={selectFlaggedBadholeInLasso}
							class="shrink-0 rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-red-800 hover:bg-red-100"
							title="Highlight all flagged badhole depths across log tracks and crossplot"
						>
							Brush Flagged ({activeBadholeStats.count})
						</button>
					{/if}
				</div>

				<!-- Manual Brush Override Controls -->
				{#if workbench.brushedDepthIndices.size > 0 || activeBadholeStats.manualDiffs > 0}
					<div class="flex flex-wrap items-center gap-1 border-t border-[var(--border-hairline)] pt-1 text-[9.5px]">
						<span class="font-semibold text-[var(--text-secondary)]">Manual Brush:</span>
						{#if workbench.brushedDepthIndices.size > 0}
							<button
								type="button"
								disabled={wellData.isCalculating || wellData.isSaving}
								onclick={() => applyBadholeBrushOverride('mark')}
								title="Manually mark brushed depths as BADHOLE=1 (preserves BADHOLE_BASE)"
								class="rounded-xs border border-red-300 bg-red-50 px-1.5 py-0.5 font-semibold text-red-800 hover:bg-red-100 disabled:opacity-50"
							>
								+ Mark ({workbench.brushedDepthIndices.size})
							</button>
							<button
								type="button"
								disabled={wellData.isCalculating || wellData.isSaving}
								onclick={() => applyBadholeBrushOverride('clear')}
								title="Manually clear brushed depths to BADHOLE=0 (preserves BADHOLE_BASE)"
								class="rounded-xs border border-emerald-300 bg-emerald-50 px-1.5 py-0.5 font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-50"
							>
								− Clear ({workbench.brushedDepthIndices.size})
							</button>
						{/if}
						{#if activeBadholeStats.manualDiffs > 0}
							<button
								type="button"
								disabled={wellData.isCalculating || wellData.isSaving}
								onclick={() => applyBadholeBrushOverride('reset_to_base')}
								title="Restore BADHOLE back to auto-computed BADHOLE_BASE"
								class="rounded-xs border border-slate-300 bg-white px-1.5 py-0.5 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
							>
								↺ Reset to Auto
							</button>
						{/if}
					</div>
				{/if}
			</div>

			<!-- 1. Differential Caliper Criterion (Asymmetric + Ovality) -->
			<div
				class="mb-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<div class="flex items-center justify-between">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							bind:checked={workbench.badholeParams.useCali}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>1. Differential Caliper (CALI − BS)</span>
					</label>
					<span
						class="mono-num text-[9.5px] {curveList.includes('CALI') || dualCaliperPair
							? 'font-semibold text-emerald-700'
							: 'text-slate-400'}"
					>
						{dualCaliperPair
							? `${dualCaliperPair[0]}/${dualCaliperPair[1]} ✓`
							: curveList.includes('CALI')
								? 'CALI ✓'
								: 'No CALI'}
					</span>
				</div>

				{#if workbench.badholeParams.useCali}
					<div class="mt-1.5 space-y-1.5 pl-1">
						<div class="flex items-center justify-between gap-1.5 text-[10px]">
							<span class="font-semibold text-[var(--text-secondary)]">Bit Size Source:</span>
							<button
								type="button"
								onclick={jumpToHoleSections}
								class="font-semibold text-blue-700 hover:underline"
							>
								Edit Hole Sections ({wellData.holeSections.length}) →
							</button>
						</div>
						{#if wellData.holeSections.length > 0}
							<div
								class="grid grid-cols-2 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 text-[10px]"
							>
								<button
									type="button"
									onclick={() => (workbench.badholeParams.useHoleSections = true)}
									class="h-5.5 rounded-xs font-medium transition-colors {workbench.badholeParams.useHoleSections
										? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
										: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
								>
									Hole Sections ({wellData.holeSections.length})
								</button>
								<button
									type="button"
									onclick={() => {
										seedManualFromHoleSections();
										workbench.badholeParams.useHoleSections = false;
									}}
									class="h-5.5 rounded-xs font-medium transition-colors {!workbench.badholeParams.useHoleSections
										? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
										: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
								>
									Manual / Auto BS
								</button>
							</div>
						{/if}

						{#if wellData.holeSections.length > 0 && workbench.badholeParams.useHoleSections}
							<div
								class="rounded-xs border border-blue-200 bg-blue-50/60 px-2 py-1 text-[10px] text-blue-950"
							>
								Using bit sizes from <strong>Hole Sections</strong> ({wellData.holeSections
									.map((s) => (s.bit_size != null ? `${s.bit_size}"` : s.name))
									.join(' → ')}). Switch to <strong>Manual / Auto BS</strong> above to test custom numbers.
							</div>
							<div class="grid grid-cols-2 gap-x-2">
								<NumericScrubber
									label="Washout (+ΔCALI)"
									bind:value={workbench.badholeParams.caliThreshold}
									unit="in"
									min={0.5}
									max={8.0}
									step={0.25}
									decimals={2}
									onrun={() => runBadholeFlagging(false)}
								/>
								<NumericScrubber
									label="Undergauge (0=off)"
									bind:value={workbench.badholeParams.undergaugeThold}
									unit="in"
									min={0.0}
									max={4.0}
									step={0.25}
									decimals={2}
									onrun={() => runBadholeFlagging(false)}
								/>
							</div>
							<NumericScrubber
								label="Uncovered BS"
								bind:value={workbench.badholeParams.bitsizeDefault}
								unit="in"
								min={4.5}
								max={26.0}
								step={0.25}
								decimals={2}
								onrun={() => runBadholeFlagging(false)}
							/>
						{:else}
							<label
								class="flex cursor-pointer items-center gap-1.5 text-[11px] text-[var(--text-secondary)]"
							>
								<input
									type="checkbox"
									bind:checked={workbench.badholeParams.autoBitsize}
									class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
								/>
								<span>Auto-Detect Casing Sections &amp; Bit Size (BS)</span>
							</label>
							<div class="grid grid-cols-2 gap-x-2">
								<NumericScrubber
									label="Washout (+ΔCALI)"
									bind:value={workbench.badholeParams.caliThreshold}
									unit="in"
									min={0.5}
									max={8.0}
									step={0.25}
									decimals={2}
									onrun={() => runBadholeFlagging(false)}
								/>
								<NumericScrubber
									label="Undergauge (0=off)"
									bind:value={workbench.badholeParams.undergaugeThold}
									unit="in"
									min={0.0}
									max={4.0}
									step={0.25}
									decimals={2}
									onrun={() => runBadholeFlagging(false)}
								/>
							</div>
							<NumericScrubber
								label={workbench.badholeParams.autoBitsize
									? 'Fallback BS'
									: 'Bit Size (BS)'}
								bind:value={workbench.badholeParams.bitsizeDefault}
								unit="in"
								min={4.5}
								max={26.0}
								step={0.25}
								decimals={2}
								onrun={() => runBadholeFlagging(false)}
							/>
						{/if}

						{#if dualCaliperPair}
							<div class="border-t border-[var(--border-hairline)] pt-1 space-y-1">
								<label class="flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-[var(--text-primary)]">
									<input
										type="checkbox"
										bind:checked={workbench.badholeParams.useOvality}
										class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
									/>
									<span>Dual-Caliper Breakout (|{dualCaliperPair[0]} − {dualCaliperPair[1]}|)</span>
								</label>
								{#if workbench.badholeParams.useOvality}
									<NumericScrubber
										label="Ovality Cutoff"
										bind:value={workbench.badholeParams.ovalityThreshold}
										unit="in"
										min={0.5}
										max={6.0}
										step={0.25}
										decimals={2}
										onrun={() => runBadholeFlagging(false)}
									/>
								{/if}
							</div>
						{/if}
					</div>
				{/if}
			</div>

			<!-- 2. Density Correction (DRHO) Criterion (Asymmetric) -->
			<div
				class="mb-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<div class="flex items-center justify-between">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							bind:checked={workbench.badholeParams.useDrho}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>2. Density Correction (DRHO)</span>
					</label>
					<span
						class="mono-num text-[9.5px] {curveList.includes('DRHO') ||
						curveList.includes('HDRA') ||
						curveList.includes('DCOR')
							? 'font-semibold text-emerald-700'
							: 'text-slate-400'}"
					>
						{curveList.includes('DRHO') ||
						curveList.includes('HDRA') ||
						curveList.includes('DCOR')
							? 'DRHO ✓'
							: 'No DRHO'}
					</span>
				</div>

				{#if workbench.badholeParams.useDrho}
					<div class="mt-1 grid grid-cols-2 gap-x-2 pl-1">
						<NumericScrubber
							label="+DRHO Max"
							bind:value={workbench.badholeParams.drhoThreshold}
							unit="g/cc"
							min={0.05}
							max={0.5}
							step={0.01}
							decimals={2}
							onrun={() => runBadholeFlagging(false)}
						/>
						<NumericScrubber
							label="−DRHO Max"
							bind:value={workbench.badholeParams.drhoNegThreshold}
							unit="g/cc"
							min={0.03}
							max={0.5}
							step={0.01}
							decimals={2}
							onrun={() => runBadholeFlagging(false)}
						/>
					</div>
				{/if}
			</div>

			<!-- 3. RHOB / NPHI Pad Standoff Cutoffs -->
			<div
				class="mb-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<div class="flex items-center justify-between">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							bind:checked={workbench.badholeParams.useRhobNphi}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>3. RHOB / NPHI Standoff Cutoffs</span>
					</label>
					<span class="mono-num text-[9.5px] text-[var(--text-muted)]">Pad Standoff</span>
				</div>

				{#if workbench.badholeParams.useRhobNphi}
					<div class="mt-1 grid grid-cols-3 gap-x-1.5 pl-1">
						<NumericScrubber
							label="Min RHOB"
							bind:value={workbench.badholeParams.rhobMin}
							unit="g/cc"
							min={1.2}
							max={2.4}
							step={0.05}
							decimals={2}
							onrun={() => runBadholeFlagging(false)}
						/>
						<NumericScrubber
							label="Max RHOB"
							bind:value={workbench.badholeParams.rhobMax}
							unit="g/cc"
							min={2.6}
							max={3.2}
							step={0.05}
							decimals={2}
							onrun={() => runBadholeFlagging(false)}
						/>
						<NumericScrubber
							label="Max NPHI"
							bind:value={workbench.badholeParams.nphiMax}
							unit="v/v"
							min={0.3}
							max={0.8}
							step={0.02}
							decimals={2}
							onrun={() => runBadholeFlagging(false)}
						/>
					</div>
				{/if}
			</div>

			<!-- 4. Rolling Trend & Rugosity Spike Detection -->
			<div
				class="mb-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<div class="flex items-center justify-between">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							bind:checked={workbench.badholeParams.useRugosity}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>4. Rolling Rugosity &amp; RHOB Drop</span>
					</label>
					<span class="mono-num text-[9.5px] text-[var(--text-muted)]">Spike Filter</span>
				</div>

				{#if workbench.badholeParams.useRugosity}
					<div class="mt-1 grid grid-cols-2 gap-x-1.5 pl-1">
						<NumericScrubber
							label="RHOB Drop"
							bind:value={workbench.badholeParams.rhobTrendFactor}
							min={0.02}
							max={0.25}
							step={0.01}
							decimals={2}
							onrun={() => runBadholeFlagging(false)}
						/>
						<NumericScrubber
							label="CALI Spike"
							bind:value={workbench.badholeParams.caliSpikeThreshold}
							unit="in"
							min={0.2}
							max={4.0}
							step={0.1}
							decimals={2}
							onrun={() => runBadholeFlagging(false)}
						/>
						<NumericScrubber
							label="Window"
							bind:value={workbench.badholeParams.rugosityWindow}
							unit="pts"
							min={5}
							max={61}
							step={2}
							decimals={0}
							onrun={() => runBadholeFlagging(false)}
						/>
						<NumericScrubber
							label="|dCALI/dz| (0=off)"
							bind:value={workbench.badholeParams.caliDerivThreshold}
							unit="in/m"
							min={0.0}
							max={10.0}
							step={0.25}
							decimals={2}
							onrun={() => runBadholeFlagging(false)}
						/>
					</div>
				{/if}
			</div>

			<!-- 5. Sonic–Density Consistency (RHOB vs DTC) -->
			<div
				class="mb-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5"
			>
				<div class="flex items-center justify-between">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							disabled={!hasSonicForBadhole}
							bind:checked={workbench.badholeParams.useRhobDtc}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)] disabled:opacity-40"
						/>
						<span>5. Sonic–Density Trend (RHOB vs DTC)</span>
					</label>
					<span
						class="mono-num text-[9.5px] {hasSonicForBadhole
							? 'font-semibold text-emerald-700'
							: 'text-slate-400'}"
					>
						{hasSonicForBadhole ? 'DTC ✓' : 'No DTC'}
					</span>
				</div>

				{#if workbench.badholeParams.useRhobDtc && hasSonicForBadhole}
					<div class="mt-1 space-y-1 pl-1">
						<div class="grid grid-cols-2 gap-x-2">
							<NumericScrubber
								label="Min Δρb Drop"
								bind:value={workbench.badholeParams.rhobDtcThreshold}
								unit="g/cc"
								min={0.05}
								max={0.40}
								step={0.01}
								decimals={2}
								onrun={() => runBadholeFlagging(false)}
							/>
							<NumericScrubber
								label="Min Run"
								bind:value={workbench.badholeParams.rhobDtcMinRun}
								unit="pts"
								min={1}
								max={6}
								step={1}
								decimals={0}
								onrun={() => runBadholeFlagging(false)}
							/>
						</div>
						<div class="flex flex-wrap gap-x-3 gap-y-0.5 text-[10.5px] text-[var(--text-secondary)]">
							<label class="flex cursor-pointer items-center gap-1">
								<input
									type="checkbox"
									bind:checked={workbench.badholeParams.rhobDtcGasGuard}
									class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
								/>
								<span>Gas-Crossover Guard</span>
							</label>
							<label class="flex cursor-pointer items-center gap-1">
								<input
									type="checkbox"
									bind:checked={workbench.badholeParams.rhobDtcSaltGuard}
									class="h-3 w-3 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
								/>
								<span>Halite/Salt Guard</span>
							</label>
						</div>
						{#if badholeSummary?.rhob_dtc_meta?.evaluated}
							<div class="text-[9.5px] text-[var(--text-muted)] mono-num">
								{badholeSummary.rhob_dtc_meta.calibrated
									? `Local Huber fit (${badholeSummary.rhob_dtc_meta.used_gr ? 'DTC+GR' : 'DTC'}, n=${badholeSummary.rhob_dtc_meta.train_count})`
									: 'Default Gardner fallback'}
								{#if (badholeSummary.rhob_dtc_meta.gas_protected ?? 0) > 0}
									· {badholeSummary.rhob_dtc_meta.gas_protected} gas protected
								{/if}
								{#if (badholeSummary.rhob_dtc_meta.salt_protected ?? 0) > 0}
									· {badholeSummary.rhob_dtc_meta.salt_protected} salt protected
								{/if}
							</div>
						{/if}
					</div>
				{/if}
			</div>

			<!-- Global Guards, Corroboration & Morphology -->
			<div class="mb-1.5 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5 text-[10.5px]">
				<label class="flex cursor-pointer items-center gap-1.5 font-medium text-[var(--text-primary)]">
					<input
						type="checkbox"
						bind:checked={workbench.badholeParams.excludeCoal}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Protect Coal Beds from Low-RHOB / Trend Flags</span>
				</label>
				<label
					class="flex cursor-pointer items-center gap-1.5 font-medium text-[var(--text-secondary)]"
					title="Also flag intervals where >= 2 mild washout indicators agree (0.5× DCALI, 0.65× DRHO, 0.6× RHOB-DTC, or CALI rugosity)"
				>
					<input
						type="checkbox"
						bind:checked={workbench.badholeParams.useCorroborated}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Corroborated 2-of-N Soft Rule (mild multi-sensor)</span>
				</label>
			</div>

			<details class="mb-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]">
				<summary class="cursor-pointer font-medium text-[var(--text-secondary)] select-none">
					Edge Dilation &amp; Gap Bridging (Buf {workbench.badholeParams.bufferPts} · Gap {workbench.badholeParams.bridgeGap} pts)
				</summary>
				<div class="mt-1 space-y-1">
					<NumericScrubber
						label="Shoulder Buffer"
						bind:value={workbench.badholeParams.bufferPts}
						unit="pts"
						min={0}
						max={6}
						step={1}
						decimals={0}
						onrun={() => runBadholeFlagging(false)}
					/>
					<NumericScrubber
						label="Bridge Gap"
						bind:value={workbench.badholeParams.bridgeGap}
						unit="pts"
						min={0}
						max={6}
						step={1}
						decimals={0}
						onrun={() => runBadholeFlagging(false)}
					/>
				</div>
			</details>

			{#if badholeSummary}
				<div class="mb-1.5 space-y-1 rounded-sm border border-red-200/80 bg-red-50/40 p-1 text-center text-[9.5px]">
					<div class="grid grid-cols-5 gap-1">
						<div>
							<div class="text-[var(--text-muted)]">CALI</div>
							<div class="mono-num font-bold text-slate-800">{badholeSummary.cali_flagged}</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">DRHO</div>
							<div class="mono-num font-bold text-slate-800">{badholeSummary.drho_flagged}</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">Bounds</div>
							<div class="mono-num font-bold text-slate-800">{badholeSummary.rhob_nphi_flagged}</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">Rugos.</div>
							<div class="mono-num font-bold text-slate-800">{badholeSummary.rugosity_flagged}</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">ρb–DTC</div>
							<div class="mono-num font-bold text-slate-800">{badholeSummary.rhob_dtc_flagged ?? 0}</div>
						</div>
					</div>
					{#if (badholeSummary.ovality_flagged ?? 0) > 0 || (badholeSummary.corroborated_flagged ?? 0) > 0}
						<div class="flex justify-center gap-3 border-t border-red-200/60 pt-0.5 text-[9px] text-[var(--text-secondary)] mono-num">
							{#if (badholeSummary.ovality_flagged ?? 0) > 0}
								<span>Ovality: <strong>{badholeSummary.ovality_flagged}</strong></span>
							{/if}
							{#if (badholeSummary.corroborated_flagged ?? 0) > 0}
								<span>2-of-N Soft: <strong>{badholeSummary.corroborated_flagged}</strong></span>
							{/if}
						</div>
					{/if}
					{#if badholeSummary.warnings && badholeSummary.warnings.length > 0}
						<div class="space-y-0.5 text-left">
							{#each badholeSummary.warnings as warn}
								<div class="rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-0.5 text-[9.5px] leading-snug text-amber-950">
									⚠️ {warn}
								</div>
							{/each}
						</div>
					{/if}
				</div>
			{/if}

			<div class="mt-1 flex gap-1.5">
				<button
					type="button"
					disabled={wellData.isCalculating || wellData.isSaving}
					onclick={() => runBadholeFlagging(false)}
					class="h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					{wellData.isCalculating ? 'Flagging...' : 'Flag Badhole'}
				</button>
				<button
					type="button"
					disabled={wellData.isCalculating ||
						wellData.isSaving ||
						!wellData.hasPendingComputed('qaqc-badhole')}
					onclick={saveBadholeFlagging}
					title={wellData.hasPendingComputed('qaqc-badhole')
						? wellData.getPendingSaveTooltip(
								'qaqc-badhole',
								'Save BADHOLE, severity, reason bitmask, BS, and DCALI curves to the well'
							)
						: 'Click Flag Badhole first to preview flags before saving'}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
				>
					{wellData.isSaving ? 'Saving...' : 'Save'}
				</button>
				{#if activeBadholeStats.present || wellData.hasPendingComputed('qaqc-badhole')}
					<button
						type="button"
						disabled={wellData.isCalculating || wellData.isSaving}
						onclick={revertBadholeFlagging}
						title="Clear BADHOLE, diagnostic flags, BS, and DCALI curves from this well"
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
			</div>
		</ParameterSection>

		<ImputationControls />

		<ParameterSection
			title="Badhole Log Reconstruction"
			badge={activeRhobReconStats.present && activeRhobReconStats.count > 0
				? `${activeRhobReconStats.count} pts (${fmtNum(activeRhobReconStats.pct, 1)}%)`
				: rhobReconSummary
					? `${rhobReconSummary.method_used} · ${rhobReconSummary.reconstructed_count} pts`
					: 'Log Repair'}
			defaultOpen={workbench.focusedSectionTitle === 'Badhole Log Reconstruction'}
		>
			<div
				class="mb-1.5 rounded-xs bg-[var(--bg-subtle)] px-2 py-1 text-[10px] leading-snug text-[var(--text-secondary)]"
			>
				Reconstructs washout-corrupted <span class="mono-num font-semibold">RHOB</span> (and
				<span class="mono-num font-semibold">NPHI</span> in severe washouts) inside flagged
				<span class="mono-num font-semibold">BADHOLE</span> (excluding coal) into
				<span class="mono-num font-semibold">RHOB_DEN_CORR</span> /
				<span class="mono-num font-semibold">NPHI_NEU_CORR</span> + continuous synthetic QC curves.
				Leaves <span class="mono-num font-semibold">RHOB_HC</span> /
				<span class="mono-num font-semibold">NPHI_HC</span> untouched.
			</div>

			<div
				class="mb-1.5 flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]"
			>
				<div class="flex items-center gap-1.5">
					<span
						class="inline-block h-2 w-2 rounded-full {activeRhobReconStats.count > 0
							? 'bg-amber-600'
							: activeBadholeStats.count > 0
								? 'bg-red-500'
								: 'bg-slate-300'}"
					></span>
					{#if activeRhobReconStats.present}
						<span>
							Reconstructed: <strong class="mono-num text-amber-800">{activeRhobReconStats.count}</strong>
							/ {activeBadholeStats.count} badhole pts
						</span>
					{:else if activeBadholeStats.count > 0}
						<span>
							<strong class="mono-num text-red-700">{activeBadholeStats.count}</strong> badhole pts ready
						</span>
					{:else}
						<span class="text-[var(--text-muted)]">Flag BADHOLE above first (or auto-detect)</span>
					{/if}
				</div>
				<button
					type="button"
					onclick={() => (workbench.singleWellStep = 'litho-poro')}
					class="text-[10px] font-semibold text-blue-700 hover:underline"
				>
					Litho/Poro →
				</button>
			</div>

			<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Target Curves</span>
				<select
					bind:value={workbench.badholeRhobParams.nphiScope}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="severe_only">RHOB + NPHI (Severe)</option>
					<option value="all_badhole">RHOB + NPHI (All BH)</option>
					<option value="rhob_only">RHOB Only</option>
				</select>
			</div>

			{#if hasSonicForRecon}
				<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">DTC Repair</span>
					<select
						bind:value={workbench.badholeRhobParams.dtcScope}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="off">Off (Keep Raw DTC)</option>
						<option value="sonic_qc">Sonic QC (Skips/Severe)</option>
						<option value="all_badhole">All Badhole</option>
					</select>
				</div>
			{/if}

			{#if hasDtsForRecon}
				<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">DTS Repair</span>
					<select
						bind:value={workbench.badholeRhobParams.dtsScope}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="off">Off (Keep Raw DTS)</option>
						<option value="sonic_qc">Sonic QC (Vp/Vs · Washout)</option>
						<option value="all_badhole">All Badhole</option>
					</select>
				</div>
			{/if}

			<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Method</span>
				<select
					bind:value={workbench.badholeRhobParams.method}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="auto">Auto (Joint Ridge → Sonic → Xplot)</option>
					<option value="multivariate">Good-Hole Ridge (Multivariate)</option>
					<option value="gardner" disabled={!hasSonicForRecon}>
						Sonic (Gardner + Wyllie-Vsh{hasSonicForRecon ? '' : ' — No DTC'})
					</option>
					<option value="den_correction">Crossplot Physics (N-GR)</option>
				</select>
			</div>

			{#if workbench.badholeRhobParams.nphiScope === 'severe_only'}
				<details class="my-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]">
					<summary class="cursor-pointer font-medium text-[var(--text-secondary)] select-none">
						Severe NPHI Triggers (DCALI ≥ {fmtNum(workbench.badholeRhobParams.nphiDcaliThreshold, 1)} in · NPHI &gt; {fmtNum(workbench.badholeRhobParams.nphiMaxThreshold, 2)})
					</summary>
					<div class="mt-1 space-y-1">
						<NumericScrubber
							label="Severe DCALI ≥"
							bind:value={workbench.badholeRhobParams.nphiDcaliThreshold}
							unit="in"
							min={1.0}
							max={10.0}
							step={0.25}
							decimals={2}
						/>
						<NumericScrubber
							label="Severe NPHI >"
							bind:value={workbench.badholeRhobParams.nphiMaxThreshold}
							unit="v/v"
							min={0.30}
							max={0.65}
							step={0.01}
							decimals={2}
						/>
						<label class="flex items-center gap-2 py-0.5 text-[10.5px] font-medium cursor-pointer">
							<input
								type="checkbox"
								bind:checked={workbench.badholeRhobParams.useEnvCorrInMild}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Use NPHI_ENV_CORR on mild badhole intervals</span>
						</label>
					</div>
				</details>
			{/if}

			{#if workbench.badholeRhobParams.method === 'auto' || workbench.badholeRhobParams.method === 'multivariate'}
				<div class="my-1 flex flex-wrap items-center gap-1 text-[9.5px] text-[var(--text-secondary)]">
					<span>Available washout-tolerant inputs:</span>
					<span
						class="rounded-xs px-1 py-0.5 mono-num font-semibold {hasSonicForRecon
							? 'bg-emerald-50 text-emerald-800 border border-emerald-200'
							: 'bg-slate-100 text-slate-500'}"
					>
						DTC {hasSonicForRecon ? '✓' : '—'}
					</span>
					<span
						class="rounded-xs px-1 py-0.5 mono-num font-semibold {hasRtForRecon
							? 'bg-emerald-50 text-emerald-800 border border-emerald-200'
							: 'bg-slate-100 text-slate-500'}"
					>
						RT {hasRtForRecon ? '✓' : '—'}
					</span>
				</div>
				{#if workbench.badholeRhobParams.nphiScope === 'rhob_only'}
					<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
						<input
							type="checkbox"
							bind:checked={workbench.badholeRhobParams.includeNphi}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Include NPHI in Ridge predictors (off avoids washout NPHI bias)</span>
					</label>
				{/if}
				<NumericScrubber
					label="Ridge regularization (α)"
					bind:value={workbench.badholeRhobParams.ridgeAlpha}
					min={0.05}
					max={50.0}
					step={0.1}
					decimals={2}
				/>
			{/if}

			{#if workbench.badholeRhobParams.method === 'den_correction'}
				<div
					class="my-1 rounded-xs border border-amber-200 bg-amber-50/75 px-2 py-1 text-[10px] leading-snug text-amber-950"
				>
					Assumes water-filled <span class="mono-num">NPHI</span>. Avoid in washed-out gas/light-oil
					sands or severe washouts where <span class="mono-num">NPHI</span> is borehole-inflated.
					{#if workbench.badholeRhobParams.nphiScope !== 'rhob_only'}
						<span class="mt-0.5 block font-semibold">
							Anti-circularity active: NPHI will pivot to washout-tolerant Ridge/Sonic (or skip) instead of inverting RHOB back to raw NPHI.
						</span>
					{/if}
				</div>
				<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
					<input
						type="checkbox"
						bind:checked={workbench.badholeRhobParams.syncEndpoints}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Sync ρma, ΦN,sh &amp; ΦD,sh with Litho Endpoints</span>
				</label>
				{#if !workbench.badholeRhobParams.syncEndpoints}
					<NumericScrubber
						label="Matrix Density (ρma)"
						bind:value={workbench.badholeRhobParams.rhoMa}
						unit="g/cc"
						min={2.55}
						max={2.90}
						step={0.01}
					/>
					<NumericScrubber
						label="Shale Neutron (ΦN,sh)"
						bind:value={workbench.badholeRhobParams.phinSh}
						unit="v/v"
						min={0.15}
						max={0.55}
						step={0.01}
					/>
					<NumericScrubber
						label="Shale Density Poro (ΦD,sh)"
						bind:value={workbench.badholeRhobParams.phidSh}
						unit="v/v"
						min={-0.05}
						max={0.25}
						step={0.005}
						decimals={3}
					/>
					<NumericScrubber
						label="Water Density (ρw)"
						bind:value={workbench.badholeRhobParams.rhoWater}
						unit="g/cc"
						min={0.90}
						max={1.25}
						step={0.01}
					/>
				{/if}
			{/if}

			<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
				<input
					type="checkbox"
					bind:checked={workbench.badholeRhobParams.excludeCoal}
					class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
				/>
				<span>Protect coal seams from washout overwrite</span>
			</label>

			{#if (hasSonicForRecon && workbench.badholeRhobParams.dtcScope !== 'off') || (hasDtsForRecon && workbench.badholeRhobParams.dtsScope !== 'off')}
				<details open class="my-1 rounded-xs border border-purple-200/80 bg-purple-50/35 px-2 py-1 text-[10px]">
					<summary class="cursor-pointer font-medium text-purple-950 select-none">
						Sonic Repair Settings (Cascade: DTC → RHOB/NPHI → DTS)
					</summary>
					<div class="mt-1 space-y-1.5">
						{#if hasSonicForRecon && workbench.badholeRhobParams.dtcScope !== 'off'}
							<div class="grid grid-cols-[1fr_132px] items-center gap-x-2">
								<span class="text-[11px] font-medium text-[var(--text-primary)]">DTC Method</span>
								<select
									bind:value={workbench.badholeRhobParams.dtcMethod}
									class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[11px] font-medium text-[var(--text-primary)]"
								>
									<option value="auto">Auto (Ridge → Faust → Despike)</option>
									<option value="multivariate">Good-Hole Ridge</option>
									<option value="faust" disabled={!hasRtForRecon}>Calibrated Faust (RT+Depth)</option>
									<option value="despike">Local Despike</option>
								</select>
							</div>
							{#if workbench.badholeRhobParams.dtcScope === 'sonic_qc'}
								<NumericScrubber
									label="DTC Severe DCALI ≥"
									bind:value={workbench.badholeRhobParams.dtcDcaliThreshold}
									unit="in"
									min={1.5}
									max={10.0}
									step={0.25}
									decimals={2}
								/>
							{/if}
						{/if}
						{#if hasDtsForRecon && workbench.badholeRhobParams.dtsScope !== 'off'}
							<div class="grid grid-cols-[1fr_132px] items-center gap-x-2 {hasSonicForRecon && workbench.badholeRhobParams.dtcScope !== 'off' ? 'border-t border-purple-200/60 pt-1' : ''}">
								<span class="text-[11px] font-medium text-[var(--text-primary)]">DTS Method</span>
								<select
									bind:value={workbench.badholeRhobParams.dtsMethod}
									class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[11px] font-medium text-[var(--text-primary)]"
								>
									<option value="auto">Auto (Ridge → Castagna)</option>
									<option value="multivariate">Good-Hole Ridge (DTC+RHOB+GR)</option>
									<option value="castagna" disabled={!hasSonicForRecon}>Calibrated Castagna / G-C</option>
								</select>
							</div>
							{#if workbench.badholeRhobParams.dtsScope === 'sonic_qc'}
								<NumericScrubber
									label="DTS Washout DCALI ≥"
									bind:value={workbench.badholeRhobParams.dtsDcaliThreshold}
									unit="in"
									min={1.0}
									max={10.0}
									step={0.25}
									decimals={2}
								/>
							{/if}
						{/if}
					</div>
				</details>
			{/if}

			<details class="my-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]">
				<summary class="cursor-pointer font-medium text-[var(--text-secondary)] select-none">
					Splice &amp; Calibration Guardrails ({workbench.badholeRhobParams.spliceMode === 'hard_splice' ? 'Hard Splice' : `Tie-in ${fmtNum(workbench.badholeRhobParams.taperDepthFt, 1)} ft`}{workbench.badholeRhobParams.infillMissingNd ? ' · Infill NaN' : ''}{workbench.badholeRhobParams.fitByZone ? ' · Per-Zone' : ''}{workbench.badholeRhobParams.excludeHcFromCalibration ? ' · Wet Fit' : ''}{workbench.badholeRhobParams.excludeRtInHc === true ? ' · No RT' : workbench.badholeRhobParams.excludeRtInHc === 'auto' ? ' · Auto RT' : ''})
				</summary>
				<div class="mt-1 space-y-1.5">
					<div class="grid grid-cols-[1fr_132px] items-center gap-x-2">
						<span class="text-[10.5px] font-medium text-[var(--text-primary)]">Boundary Splice</span>
						<select
							bind:value={workbench.badholeRhobParams.spliceMode}
							class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10.5px] font-medium text-[var(--text-primary)]"
						>
							<option value="anchored_taper">Anchored Tie-In</option>
							<option value="hard_splice">Hard Splice (Audit)</option>
						</select>
					</div>
					{#if workbench.badholeRhobParams.spliceMode === 'anchored_taper'}
						<NumericScrubber
							label="Tie-in Taper Length"
							bind:value={workbench.badholeRhobParams.taperDepthFt}
							unit="ft"
							min={0.5}
							max={12.0}
							step={0.5}
							decimals={1}
						/>
					{:else}
						<NumericScrubber
							label="Legacy Edge Feather"
							bind:value={workbench.badholeRhobParams.featherPts}
							unit="pts"
							min={0}
							max={3}
							step={1}
							decimals={0}
						/>
					{/if}
					<label class="flex items-center gap-2 py-0.5 text-[10.5px] font-medium cursor-pointer">
						<input
							type="checkbox"
							bind:checked={workbench.badholeRhobParams.infillMissingNd}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Infill missing (NaN) RHOB/NPHI gaps when DTC/GR exist</span>
					</label>
					<div class="grid grid-cols-[1fr_132px] items-center gap-x-2">
						<span class="text-[10.5px] font-medium text-[var(--text-primary)]">RT in HC Guard</span>
						<select
							value={String(workbench.badholeRhobParams.excludeRtInHc)}
							onchange={(e) => {
								const v = (e.currentTarget as HTMLSelectElement).value;
								workbench.badholeRhobParams.excludeRtInHc =
									v === 'auto' ? 'auto' : v === 'true';
							}}
							class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10.5px] font-medium text-[var(--text-primary)]"
						>
							<option value="auto">Auto (drop if HC &gt;15%)</option>
							<option value="true">Always Drop RT</option>
							<option value="false">Always Keep RT</option>
						</select>
					</div>
					<label class="flex items-center gap-2 py-0.5 text-[10.5px] font-medium cursor-pointer">
						<input
							type="checkbox"
							bind:checked={workbench.badholeRhobParams.fitByZone}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Calibrate per formation zone (ZONES) when coverage allows</span>
					</label>
					<label class="flex items-center gap-2 py-0.5 text-[10.5px] font-medium cursor-pointer">
						<input
							type="checkbox"
							bind:checked={workbench.badholeRhobParams.excludeHcFromCalibration}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Exclude HC_FLAG pay from good-hole calibration</span>
					</label>
				</div>
			</details>

			{#if rhobReconSummary}
				{@const rmseVal = rhobReconSummary.good_hole_rmse}
				{@const r2Val = rhobReconSummary.good_hole_r2}
				<div class="mt-1.5 space-y-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5 text-[10px]">
					<div class="flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]">
						<span>
							Used: <strong class="text-[var(--text-primary)]">{rhobReconSummary.method_used}</strong>
							({rhobReconSummary.predictors_used.join(', ')})
						</span>
						<span class="mono-num text-[var(--text-muted)]">
							{rhobReconSummary.good_hole_count} good-hole pts
						</span>
					</div>
					<div class="grid grid-cols-4 gap-1 text-center">
						<div class="rounded-xs bg-[var(--bg-app)] p-1">
							<div class="text-[9px] text-[var(--text-muted)]">Blind RMSE</div>
							<div
								class="mono-num font-bold {rmseVal === null
									? 'text-slate-500'
									: rmseVal <= 0.06
										? 'text-emerald-700'
										: rmseVal <= 0.12
											? 'text-amber-700'
											: 'text-red-700'}"
							>
								{rmseVal !== null ? `${fmtNum(rmseVal, 3)}` : '—'}
							</div>
						</div>
						<div
							class="rounded-xs bg-[var(--bg-app)] p-1"
							title={`Blind gauge-hole 1:1 R² (Nash-Sutcliffe = 1 − SS_res/SS_tot; < 0 means synthetic error exceeds gauge-hole variance).${(rhobReconSummary as any).good_hole_ccc != null ? ` CCC=${fmtNum((rhobReconSummary as any).good_hole_ccc, 2)} | r=${fmtNum((rhobReconSummary as any).good_hole_pearson_r, 2)}.` : ''}`}
						>
							<div class="text-[9px] text-[var(--text-muted)]">Blind R²₁:₁</div>
							<div
								class="mono-num font-bold {r2Val === null
									? 'text-slate-500'
									: r2Val >= 0.6
										? 'text-emerald-700'
										: r2Val >= 0.3
											? 'text-amber-700'
											: 'text-red-700'}"
							>
								{r2Val !== null ? fmtNum(r2Val, 2) : '—'}
							</div>
						</div>
						<div class="rounded-xs bg-[var(--bg-app)] p-1">
							<div class="text-[9px] text-[var(--text-muted)]">Reconstructed</div>
							<div class="mono-num font-bold text-amber-800">
								{rhobReconSummary.reconstructed_count}
							</div>
						</div>
						<div class="rounded-xs bg-[var(--bg-app)] p-1">
							<div class="text-[9px] text-[var(--text-muted)]">Mean Δρb</div>
							<div class="mono-num font-bold text-blue-800">
								{rhobReconSummary.mean_drhob >= 0 ? '+' : ''}{fmtNum(rhobReconSummary.mean_drhob, 2)}
							</div>
						</div>
					</div>
					{#if rhobReconSummary.gardner_a != null && rhobReconSummary.gardner_b != null}
						<div class="text-[9.5px] text-[var(--text-secondary)] mono-num">
							Gardner ({rhobReconSummary.gardner_calibrated ? 'local fit' : 'default'}): ρb = {fmtNum(rhobReconSummary.gardner_a, 4)} · Vp^{fmtNum(rhobReconSummary.gardner_b, 3)}
						</div>
					{/if}
					{#if nphiReconSummary?.enabled}
						{@const nRmse = nphiReconSummary.good_hole_rmse}
						{@const nR2 = nphiReconSummary.good_hole_r2}
						<div class="border-t border-[var(--border-hairline)] pt-1">
							<div class="mb-0.5 flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]">
								<span>
									<strong class="text-sky-800">NPHI</strong> ({nphiReconSummary.method_used}{#if nphiReconSummary.mild_env_corr_count > 0} · {nphiReconSummary.mild_env_corr_count} mild env{/if})
								</span>
								<span class="mono-num text-sky-800 font-semibold">
									{nphiReconSummary.reconstructed_count} / {nphiReconSummary.severe_badhole_count} severe pts
								</span>
							</div>
							<div class="grid grid-cols-4 gap-1 text-center">
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">NPHI RMSE</div>
									<div class="mono-num font-bold {nRmse === null ? 'text-slate-500' : nRmse <= 0.03 ? 'text-emerald-700' : nRmse <= 0.06 ? 'text-amber-700' : 'text-red-700'}">
										{nRmse !== null ? fmtNum(nRmse, 3) : '—'}
									</div>
								</div>
								<div
									class="rounded-xs bg-[var(--bg-app)] p-1"
									title={`Blind gauge-hole 1:1 R² (Nash-Sutcliffe = 1 − SS_res/SS_tot; < 0 means synthetic error exceeds gauge-hole variance).${(nphiReconSummary as any).good_hole_ccc != null ? ` CCC=${fmtNum((nphiReconSummary as any).good_hole_ccc, 2)} | r=${fmtNum((nphiReconSummary as any).good_hole_pearson_r, 2)}.` : ''}`}
								>
									<div class="text-[9px] text-[var(--text-muted)]">NPHI R²₁:₁</div>
									<div class="mono-num font-bold {nR2 === null ? 'text-slate-500' : nR2 >= 0.5 ? 'text-emerald-700' : nR2 >= 0.25 ? 'text-amber-700' : 'text-red-700'}">
										{nR2 !== null ? fmtNum(nR2, 2) : '—'}
									</div>
								</div>
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">Mean ΔφN</div>
									<div class="mono-num font-bold text-sky-800">
										{nphiReconSummary.mean_dnphi >= 0 ? '+' : ''}{fmtNum(nphiReconSummary.mean_dnphi, 3)}
									</div>
								</div>
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">Med |ΔVsh|</div>
									<div class="mono-num font-bold {jointReconSummary?.vsh_dn_vs_gr_median_abs == null ? 'text-slate-500' : jointReconSummary.vsh_dn_vs_gr_median_abs <= 0.12 ? 'text-emerald-700' : jointReconSummary.vsh_dn_vs_gr_median_abs <= 0.2 ? 'text-amber-700' : 'text-red-700'}">
										{jointReconSummary?.vsh_dn_vs_gr_median_abs != null ? fmtNum(jointReconSummary.vsh_dn_vs_gr_median_abs, 2) : '—'}
									</div>
								</div>
							</div>
						</div>
					{/if}
					{#if dtcReconSummary?.enabled}
						{@const cRmse = dtcReconSummary.good_hole_rmse}
						{@const cR2 = dtcReconSummary.good_hole_r2}
						<div class="border-t border-[var(--border-hairline)] pt-1">
							<div class="mb-0.5 flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]">
								<span>
									<strong class="text-purple-800">DTC</strong> ({dtcReconSummary.method_used}{#if dtcReconSummary.cycle_skip_count > 0} · {dtcReconSummary.cycle_skip_count} skip{/if})
								</span>
								<span class="mono-num text-purple-800 font-semibold">
									{dtcReconSummary.reconstructed_count} / {dtcReconSummary.badhole_count} pts
								</span>
							</div>
							<div class="grid grid-cols-3 gap-1 text-center">
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">DTC RMSE ({dtcReconSummary.unit})</div>
									<div class="mono-num font-bold text-slate-800">
										{cRmse !== null ? fmtNum(cRmse, 1) : '—'}
									</div>
								</div>
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">DTC R²₁:₁</div>
									<div class="mono-num font-bold {cR2 === null ? 'text-slate-500' : cR2 >= 0.5 ? 'text-emerald-700' : cR2 >= 0.25 ? 'text-amber-700' : 'text-red-700'}">
										{cR2 !== null ? fmtNum(cR2, 2) : '—'}
									</div>
								</div>
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">Mean ΔDTC</div>
									<div class="mono-num font-bold text-purple-800">
										{dtcReconSummary.mean_ddtc >= 0 ? '+' : ''}{fmtNum(dtcReconSummary.mean_ddtc, 1)}
									</div>
								</div>
							</div>
						</div>
					{/if}
					{#if dtsReconSummary?.enabled}
						{@const sRmse = dtsReconSummary.good_hole_rmse}
						{@const sR2 = dtsReconSummary.good_hole_r2}
						<div class="border-t border-[var(--border-hairline)] pt-1">
							<div class="mb-0.5 flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]">
								<span>
									<strong class="text-teal-800">DTS</strong> ({dtsReconSummary.method_used}{#if dtsReconSummary.vp_vs_fixed_count > 0} · {dtsReconSummary.vp_vs_fixed_count} Vp/Vs{/if})
								</span>
								<span class="mono-num text-teal-800 font-semibold">
									{dtsReconSummary.reconstructed_count} / {dtsReconSummary.badhole_count} pts
								</span>
							</div>
							<div class="grid grid-cols-3 gap-1 text-center">
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">DTS RMSE ({dtsReconSummary.unit})</div>
									<div class="mono-num font-bold text-slate-800">
										{sRmse !== null ? fmtNum(sRmse, 1) : '—'}
									</div>
								</div>
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">DTS R²₁:₁</div>
									<div class="mono-num font-bold {sR2 === null ? 'text-slate-500' : sR2 >= 0.5 ? 'text-emerald-700' : sR2 >= 0.3 ? 'text-amber-700' : 'text-red-700'}">
										{sR2 !== null ? fmtNum(sR2, 2) : '—'}
									</div>
								</div>
								<div class="rounded-xs bg-[var(--bg-app)] p-1">
									<div class="text-[9px] text-[var(--text-muted)]">Mean ΔDTS</div>
									<div class="mono-num font-bold text-teal-800">
										{dtsReconSummary.mean_ddts >= 0 ? '+' : ''}{fmtNum(dtsReconSummary.mean_ddts, 1)}
									</div>
								</div>
							</div>
						</div>
					{/if}
					{#if (jointReconSummary?.warnings?.length ?? rhobReconSummary.warnings?.length ?? 0) > 0}
						<div class="space-y-1">
							{#each (jointReconSummary?.warnings?.length ? jointReconSummary.warnings : rhobReconSummary.warnings) as warn}
								<div class="rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-0.5 text-[9.5px] leading-snug text-amber-950">
									⚠️ {warn}
								</div>
							{/each}
						</div>
					{/if}
				</div>
			{/if}

			<div class="mt-1.5 flex gap-1.5">
				<button
					type="button"
					disabled={wellData.isCalculating || wellData.isSaving}
					onclick={() => runBadholeRhobReconstruct(false)}
					class="h-7 flex-1 rounded-sm bg-amber-600 px-2 text-xs font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
				>
					{wellData.isCalculating ? 'Reconstructing...' : `Reconstruct ${activeReconTargetsLabel}`}
				</button>
				<button
					type="button"
					disabled={wellData.isCalculating ||
						wellData.isSaving ||
						!wellData.hasPendingComputed('qaqc-rhob-recon')}
					onclick={saveBadholeRhobReconstruct}
					title={wellData.hasPendingComputed('qaqc-rhob-recon')
						? wellData.getPendingSaveTooltip(
								'qaqc-rhob-recon',
								'Save reconstructed RHOB / NPHI curves and flags to the well'
							)
						: 'Click Reconstruct first to preview before saving'}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
				>
					{wellData.isSaving ? 'Saving...' : 'Save'}
				</button>
				{#if activeRhobReconStats.present || wellData.hasPendingComputed('qaqc-rhob-recon')}
					<button
						type="button"
						disabled={wellData.isCalculating || wellData.isSaving}
						onclick={revertBadholeRhobReconstruct}
						title="Clear RHOB_DEN_CORR, NPHI_NEU_CORR, synthetic QC curves, and flags from this well"
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
			</div>
			<button
				type="button"
				onclick={() => {
					workbench.crossplotTemplateOverride = 'rhob-recon-qc';
					if (workbench.rightPaneTab === 'grid') {
						workbench.rightPaneTab = 'split';
					}
				}}
				title="Open the Badhole RHOB / NPHI Reconstruction QC plot (Depth QC, Good-Hole Parity, Residuals, NPHI–RHOB Recovery) in the right pane"
				class="mt-1.5 h-6 w-full rounded-xs border border-amber-200 bg-amber-50/80 px-2 text-[10.5px] font-semibold text-amber-900 hover:bg-amber-100"
			>
				Open Badhole RHOB / NPHI QC Plot →
			</button>
		</ParameterSection>

		<ParameterSection
			title="Inter-Log Depth Alignment QC"
			badge={liveDepthAlign.rows.length === 0
				? 'Run Tie-In'
				: liveDepthAlign.offDepthCount > 0
					? `${liveDepthAlign.offDepthCount} Off-Depth`
					: liveDepthAlign.minorCount > 0
						? `${liveDepthAlign.minorCount} Minor`
						: 'Aligned'}
			defaultOpen={false}
		>
			<div
				class="mb-1.5 rounded-xs bg-[var(--bg-subtle)] px-2 py-1 text-[10px] leading-snug text-[var(--text-secondary)]"
			>
				Two-stage bulk + residual dynamic bed-boundary (<span class="mono-num">|∂f/∂z|</span>)
				alignment with optional toolstring linking and manual tie-points. Resampling preserves
				unlogged gaps and backs up originals to <span class="mono-num">*_ORI</span>.
			</div>

			<div class="grid grid-cols-[1fr_132px] items-center gap-x-2 py-0.5">
				<label for="da-ref-curve" class="text-xs font-medium text-[var(--text-primary)]">
					Reference Curve
				</label>
				<select
					id="da-ref-curve"
					bind:value={dap.referenceCurve}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					{#each ['GR', 'RHOB', 'NPHI', 'RT', 'DTC', 'DT'].filter((c) => curveList.includes(c) || c === 'GR') as refOpt (refOpt)}
						<option value={refOpt}>{refOpt}</option>
					{/each}
				</select>
			</div>

			<div class="grid grid-cols-2 gap-x-2">
				<NumericScrubber
					label="Max Search Δz"
					bind:value={maxShiftBinding.get, maxShiftBinding.set}
					unit={depthDisplay.unit}
					min={depthDisplay.unit === 'ft' ? 2 : 0.5}
					max={depthDisplay.unit === 'ft' ? 35 : 10}
					step={depthDisplay.unit === 'ft' ? 1 : 0.5}
					decimals={1}
				/>
				<div class="flex flex-col justify-center gap-1">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
					>
						<input
							type="checkbox"
							bind:checked={dap.excludeBadhole}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Mask BADHOLE</span>
					</label>
					{#if Object.keys(defaultToolstringLinks).length > 0}
						<label
							class="flex cursor-pointer items-center gap-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
							title="Link co-recorded toolstring curves (NPHI/PEF → RHOB, RM/RXO → RT, DTS → DTC) so they share one identical shift profile"
						>
							<input
								type="checkbox"
								checked={hasActiveToolstringLinks}
								onchange={toggleToolstringLinks}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Link Toolstrings</span>
						</label>
					{/if}
				</div>
			</div>

			{#if liveDepthAlign.rows.length > 0}
				<table class="mt-1.5 w-full border-collapse text-[9.5px]">
					<thead>
						<tr class="text-[var(--text-muted)]">
							<th class="w-4 py-0.5 text-left font-medium" title="Select curve for shift">✓</th>
							<th class="py-0.5 text-left font-medium">Curve</th>
							<th
								class="py-0.5 text-right font-medium"
								title="Suggested or manual override Δz (+Down / −Up) to align with {liveDepthAlign.referenceCurve}"
							>
								Δz ({depthDisplay.unit})
							</th>
							<th
								class="py-0.5 text-right font-medium"
								title="95th percentile local sliding-window drift"
							>
								P95
							</th>
							<th
								class="py-0.5 text-center font-medium"
								title="Per-curve shift mode (click badge to cycle Auto / Bulk / Dyn / Tie-Pts)"
							>
								Mode
							</th>
							<th class="py-0.5 text-right font-medium">Status</th>
						</tr>
					</thead>
					<tbody>
						{#each liveDepthAlign.rows as r (r.CURVE)}
							{@const checked = isAlignCurveSelected(r.CURVE, r.STATUS, r.CONFIDENCE)}
							{@const cMode = effectiveCurveMode(r.CURVE)}
							{@const linkedMaster = dap.linkedGroups[r.CURVE]}
							{@const manualValM = dap.manualShiftsM[r.CURVE]}
							{@const tieCount = dap.manualTiePoints[r.CURVE]?.length ?? 0}
							<tr
								class="cursor-pointer border-t border-[var(--border-hairline)] hover:bg-[var(--bg-subtle)] {workbench.depthAlignFocusCurve ===
								r.CURVE
									? 'bg-blue-50/50'
									: ''}"
								onclick={() => {
									workbench.depthAlignFocusCurve = r.CURVE;
									workbench.crossplotTemplateOverride = 'depth-alignment-qc';
									if (workbench.rightPaneTab === 'grid') {
										workbench.rightPaneTab = 'split';
									}
								}}
							>
								<td class="py-0.5" onclick={(e) => e.stopPropagation()}>
									<input
										type="checkbox"
										aria-label="Select {r.CURVE} for depth alignment"
										{checked}
										onchange={() => toggleAlignCurve(r.CURVE, checked)}
										class="h-3 w-3 rounded-2xs border-[var(--border-hairline)]"
									/>
								</td>
								<td class="mono-num py-0.5 font-semibold text-[var(--text-primary)]">
									{r.CURVE}
									{#if wellData.curves[`${r.CURVE}_ORI`]}
										<span
											class="ml-0.5 rounded-2xs bg-slate-100 px-1 text-[8px] font-normal text-slate-600"
											title="Original curve preserved in {r.CURVE}_ORI"
										>
											ORI
										</span>
									{/if}
								</td>
								<td class="py-0.5 text-right" onclick={(e) => e.stopPropagation()}>
									<input
										type="number"
										step="0.05"
										aria-label="Manual depth shift override for {r.CURVE} ({depthDisplay.unit})"
										value={manualValM !== undefined
											? Number(
													(depthDisplay.unit === 'ft'
														? depthFromMeters(manualValM, 'ft')
														: manualValM
													).toFixed(2)
												)
											: ''}
										placeholder={`${r.SHIFT_DISPLAY >= 0 ? '+' : ''}${r.SHIFT_DISPLAY}`}
										onchange={(e) =>
											setManualShiftDisplay(r.CURVE, (e.currentTarget as HTMLInputElement).value)}
										title={manualValM !== undefined
											? 'Manual constant Δz override active (clear to revert to auto)'
											: `Auto-detected Δz (${r.SHIFT_DISPLAY >= 0 ? '+' : ''}${r.SHIFT_DISPLAY} ${depthDisplay.unit}). Type a value to override.`}
										class="mono-num h-4.5 w-13 rounded-2xs border px-1 text-right text-[9.5px] {manualValM !==
										undefined
											? 'border-blue-400 bg-blue-50 font-semibold text-blue-800'
											: r.STATUS === 'OFF_DEPTH'
												? 'border-transparent bg-transparent font-bold text-red-700 hover:border-[var(--border-hairline)]'
												: r.STATUS === 'MINOR'
													? 'border-transparent bg-transparent font-semibold text-amber-700 hover:border-[var(--border-hairline)]'
													: 'border-transparent bg-transparent text-[var(--text-primary)] hover:border-[var(--border-hairline)]'}"
									/>
								</td>
								<td class="mono-num py-0.5 text-right text-[var(--text-secondary)]">
									{r.P95_DRIFT_DISPLAY}{r.VARIABLE_DRIFT ? ' ↕' : ''}
								</td>
								<td class="py-0.5 text-center" onclick={(e) => e.stopPropagation()}>
									{#if linkedMaster}
										<span
											class="rounded-2xs bg-indigo-50 px-1 py-0.2 text-[8px] font-semibold text-indigo-700"
											title="Linked to {linkedMaster} (shares identical shift vector)"
										>
											→{linkedMaster}
										</span>
									{:else}
										<button
											type="button"
											onclick={() => cycleCurveMode(r.CURVE)}
											title="Click to cycle per-curve mode (Auto → Bulk → Dynamic → Tie-Points)"
											class="rounded-2xs border px-1 py-0.2 text-[8px] font-semibold {cMode ===
											'tie_points'
												? 'border-purple-300 bg-purple-50 text-purple-800'
												: cMode === 'dynamic'
													? 'border-blue-300 bg-blue-50 text-blue-800'
													: cMode === 'bulk'
														? 'border-slate-300 bg-slate-50 text-slate-700'
														: 'border-emerald-200 bg-emerald-50/70 text-emerald-800'}"
										>
											{#if cMode === 'tie_points'}
												Tie{tieCount > 0 ? `(${tieCount})` : ''}
											{:else if cMode === 'dynamic'}
												Dyn
											{:else if cMode === 'bulk'}
												Bulk
											{:else}
												Auto{r.RECOMMENDED_MODE === 'dynamic' ? '·D' : '·B'}
											{/if}
										</button>
									{/if}
								</td>
								<td class="py-0.5 text-right">
									<span
										class="rounded-2xs px-1 py-0.2 text-[8.5px] font-semibold {r.STATUS ===
										'OFF_DEPTH'
											? 'bg-red-50 text-red-700'
											: r.STATUS === 'MINOR'
												? 'bg-amber-50 text-amber-800'
												: r.STATUS === 'LOW_SIGNAL'
													? 'bg-slate-100 text-slate-500'
													: 'bg-emerald-50 text-emerald-700'}"
									>
										{r.STATUS === 'OFF_DEPTH'
											? 'Off-Depth'
											: r.STATUS === 'MINOR'
												? 'Minor'
												: r.STATUS === 'LOW_SIGNAL'
													? 'Low Sig'
													: 'Aligned'}
									</span>
								</td>
							</tr>
						{/each}
					</tbody>
				</table>

				<div class="mt-1.5 flex items-center justify-between gap-1.5 text-[10px]">
					<span class="font-medium text-[var(--text-secondary)]">Default Mode:</span>
					<div
						class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
					>
						{#each [['auto', 'Auto', 'Per-curve hybrid: Bulk only when constant, Bulk + Residual Dynamic when variable cable stretch is detected'], ['bulk', 'Bulk', 'Apply constant bulk shift Δz to each selected curve'], ['dynamic', 'Bulk+Dyn', 'Apply two-stage bulk + strain-bounded residual dynamic profile Δz(z)'], ['tie_points', 'Tie-Pts', 'Apply manual piecewise-linear (source depth → ref depth) tie-points']] as [sKey, sLbl, sTip]}
							<button
								type="button"
								title={sTip}
								onclick={() => {
									dap.shiftMode = sKey as DepthAlignShiftMode;
									if (sKey === 'tie_points') showManualTiePanel = true;
								}}
								class="h-5 border-r border-[var(--border-hairline)] px-1.5 text-[9.5px] font-medium transition-colors last:border-r-0 {dap.shiftMode ===
								sKey
									? 'bg-blue-600 font-semibold text-white'
									: 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]'}"
							>
								{sLbl}
							</button>
						{/each}
					</div>
				</div>

				{#if dap.shiftMode === 'auto' || dap.shiftMode === 'dynamic'}
					<div class="mt-1 flex items-center justify-between gap-2 text-[10px]">
						<label for="da-max-strain" class="text-[var(--text-secondary)]">
							Dynamic Max Strain Guardrail
						</label>
						<div class="flex items-center gap-1">
							<input
								id="da-max-strain"
								type="number"
								min="1"
								max="25"
								step="1"
								bind:value={dap.maxStrainPct}
								class="mono-num h-5 w-12 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px]"
							/>
							<span class="text-[var(--text-muted)]">%</span>
						</div>
					</div>
				{/if}

				<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5">
					<div class="flex items-center justify-between">
						<button
							type="button"
							onclick={() => (showManualTiePanel = !showManualTiePanel)}
							class="text-[10px] font-semibold text-[var(--accent-primary)] hover:underline"
						>
							{showManualTiePanel ? '▾' : '▸'} Manual Tie-Points ({activeTieCurve ?? '—'}{#if activeTiePoints.length > 0}: {activeTiePoints.length}{/if})
						</button>
						{#if activeTieCurve}
							<button
								type="button"
								onclick={seedTiePointsForActiveCurve}
								title="Seed editable tie-point knots from the auto-detected drift profile for {activeTieCurve}"
								class="rounded-2xs border border-purple-200 bg-purple-50 px-1.5 py-0.5 text-[9px] font-semibold text-purple-800 hover:bg-purple-100"
							>
								Seed from Auto
							</button>
						{/if}
					</div>

					{#if showManualTiePanel && activeTieCurve}
						<div class="mt-1.5 space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 p-1.5">
							<div class="flex items-center justify-between gap-1.5">
								<select
									aria-label="Target curve for manual inter-log tie-points"
									value={activeTieCurve}
									onchange={(e) => {
										workbench.depthAlignFocusCurve = (e.currentTarget as HTMLSelectElement).value;
									}}
									class="h-5.5 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10px] font-semibold text-[var(--text-primary)]"
								>
									{#each liveDepthAlign.rows as r (r.CURVE)}
										<option value={r.CURVE}>{r.CURVE}</option>
									{/each}
								</select>

								<div class="flex items-center gap-1">
									<button
										type="button"
										onclick={() => {
											if (
												workbench.logAlignTiePick.active &&
												workbench.logAlignTiePick.targetCurve === activeTieCurve
											) {
												workbench.cancelLogAlignTiePick();
											} else {
												workbench.startLogAlignTiePick(activeTieCurve);
											}
										}}
										class="h-5.5 rounded-2xs border px-1.5 text-[9.5px] font-semibold {workbench.logAlignTiePick
											.active && workbench.logAlignTiePick.targetCurve === activeTieCurve
											? 'border-purple-600 bg-purple-600 text-white'
											: 'border-purple-300 bg-white text-purple-800 hover:bg-purple-50'}"
									>
										{workbench.logAlignTiePick.active &&
										workbench.logAlignTiePick.targetCurve === activeTieCurve
											? 'Stop Pick'
											: 'Pick on Track'}
									</button>
									<button
										type="button"
										onclick={addBlankTiePoint}
										class="h-5.5 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[9.5px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
									>
										+ Row
									</button>
									{#if activeTiePoints.length > 0}
										<button
											type="button"
											onclick={clearTiePointsForActiveCurve}
											class="h-5.5 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[9.5px] text-[var(--text-muted)] hover:text-red-700"
										>
											Clear
										</button>
									{/if}
								</div>
							</div>

							{#if workbench.logAlignTiePick.active && workbench.logAlignTiePick.targetCurve === activeTieCurve}
								<div class="rounded-2xs border border-purple-300 bg-purple-50 px-1.5 py-1 text-[9.5px] text-purple-900">
									{#if workbench.logAlignTiePick.step === 'pick_ref' && workbench.logAlignTiePick.pendingSourceDepthM !== null}
										Step 2/2: Source {activeTieCurve} picked at
										<span class="mono-num font-semibold">
											{fmtDepth(
												depthFromMeters(workbench.logAlignTiePick.pendingSourceDepthM, depthDisplay.unit),
												depthDisplay.unit
											)}
										</span>
										— now click matching bed on <span class="font-semibold">{dap.referenceCurve}</span>.
									{:else}
										Step 1/2: Click a bed boundary on <span class="font-semibold">{activeTieCurve}</span>
										in the log track, then click the matching depth on <span class="font-semibold">{dap.referenceCurve}</span>.
									{/if}
								</div>
							{/if}

							{#if activeTiePoints.length > 0}
								<table class="w-full border-collapse text-[9.5px]">
									<thead>
										<tr class="text-[var(--text-muted)]">
											<th class="py-0.5 text-left font-medium">{activeTieCurve} ({depthDisplay.unit})</th>
											<th class="py-0.5 text-left font-medium">{dap.referenceCurve} ({depthDisplay.unit})</th>
											<th class="py-0.5 text-right font-medium">Δz</th>
											<th class="w-5 py-0.5"></th>
										</tr>
									</thead>
									<tbody>
										{#each activeTiePoints as tp, tpIdx (tpIdx)}
											{@const srcDisp =
												depthDisplay.unit === 'ft'
													? depthFromMeters(tp.sourceDepthM, 'ft')
													: tp.sourceDepthM}
											{@const refDisp =
												depthDisplay.unit === 'ft'
													? depthFromMeters(tp.refDepthM, 'ft')
													: tp.refDepthM}
											{@const deltaDisp = refDisp - srcDisp}
											<tr class="border-t border-[var(--border-hairline)]">
												<td class="py-0.5 pr-1">
													<input
														type="number"
														step="0.1"
														aria-label="Tie point {tpIdx + 1} source depth ({depthDisplay.unit})"
														value={Number(srcDisp.toFixed(2))}
														onchange={(e) =>
															updateTiePointDisplay(
																tpIdx,
																'sourceDepthM',
																(e.currentTarget as HTMLInputElement).value
															)}
														class="mono-num h-5 w-full rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[9.5px]"
													/>
												</td>
												<td class="py-0.5 pr-1">
													<input
														type="number"
														step="0.1"
														aria-label="Tie point {tpIdx + 1} reference depth ({depthDisplay.unit})"
														value={Number(refDisp.toFixed(2))}
														onchange={(e) =>
															updateTiePointDisplay(
																tpIdx,
																'refDepthM',
																(e.currentTarget as HTMLInputElement).value
															)}
														class="mono-num h-5 w-full rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[9.5px]"
													/>
												</td>
												<td class="mono-num py-0.5 text-right text-[var(--text-secondary)]">
													{deltaDisp >= 0 ? '+' : ''}{deltaDisp.toFixed(2)}
												</td>
												<td class="py-0.5 text-right">
													<button
														type="button"
														aria-label="Remove tie point {tpIdx + 1}"
														onclick={() => removeTiePoint(tpIdx)}
														class="px-1 text-[10px] font-bold text-[var(--text-muted)] hover:text-red-700"
													>
														×
													</button>
												</td>
											</tr>
										{/each}
									</tbody>
								</table>
							{:else}
								<div class="text-[9.5px] text-[var(--text-muted)]">
									No tie-points yet. Click <strong>Seed from Auto</strong>, <strong>Pick on Track</strong>, or <strong>+ Row</strong>.
								</div>
							{/if}

							{#if activeTieWarnings.length > 0}
								<div class="space-y-0.5 rounded-2xs border border-amber-300 bg-amber-50 px-1.5 py-1 text-[9px] text-amber-900">
									{#each activeTieWarnings as w, wIdx (wIdx)}
										<div class={w.severity === 'bad' ? 'font-semibold text-red-700' : ''}>
											⚠ {w.warning}
										</div>
									{/each}
								</div>
							{/if}
						</div>
					{/if}
				</div>
			{/if}

			<div class="mt-1.5 flex gap-1.5">
				<button
					type="button"
					disabled={wellData.isCalculating ||
						wellData.isSaving ||
						activeAlignTargetList.length === 0}
					onclick={() => runDepthAlignment(true, false)}
					title={activeAlignTargetList.length > 0
						? `Apply ${dap.shiftMode} depth shift to ${activeAlignTargetList.join(', ')} (preserves *_ORI)`
						: 'Select one or more curves in the table above to apply depth shift'}
					class="h-6 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					Apply Shift{activeAlignTargetList.length > 0
						? ` (${activeAlignTargetList.length})`
						: ''}
				</button>
				<button
					type="button"
					disabled={wellData.isCalculating ||
						wellData.isSaving ||
						!wellData.hasPendingComputed('qaqc-align')}
					onclick={saveDepthAlignment}
					title={wellData.hasPendingComputed('qaqc-align')
						? wellData.getPendingSaveTooltip(
								'qaqc-align',
								'Save depth-aligned curves and *_ORI backups to the well'
							)
						: 'Apply Shift first to enable saving'}
					class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
				>
					{wellData.isSaving ? 'Saving...' : 'Save'}
				</button>
				{#if alignedOriCurves.length > 0 || wellData.hasPendingComputed('qaqc-align')}
					<button
						type="button"
						disabled={wellData.isCalculating || wellData.isSaving}
						onclick={revertDepthAlignment}
						title="Restore depth-shifted curves ({alignedOriCurves.join(', ')}) from *_ORI backups"
						class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
				<button
					type="button"
					onclick={() => {
						workbench.crossplotTemplateOverride = 'depth-alignment-qc';
						if (workbench.rightPaneTab === 'grid') {
							workbench.rightPaneTab = 'split';
						}
					}}
					title="Open the 3-track Inter-Log Depth Alignment & Correlogram QC plot in the right pane"
					class="h-6 rounded-sm border border-blue-200 bg-blue-50 px-2 text-[11px] font-semibold text-blue-700 hover:bg-blue-100"
				>
					QC Plot →
				</button>
			</div>

			{#if alignStatusMsg}
				<div
					class="mt-1.5 rounded-xs border border-emerald-200 bg-emerald-50/70 px-2 py-1 text-[10px] text-emerald-900"
				>
					{alignStatusMsg}
				</div>
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Borehole Environmental Corrections"
			badge={hasEnvCorrCurves || envQcSummary
				? ep.useEnvCorrected
					? 'Corrected · In Use'
					: 'Corrected · Off'
				: 'GR / NPHI / RHOB / RT / DT'}
			defaultOpen={false}
		>
			<div
				class="mb-1.5 rounded-xs bg-[var(--bg-subtle)] px-2 py-1 text-[10px] leading-snug text-[var(--text-secondary)]"
			>
				Generic (tool-agnostic) corrections. Each curve gets <span class="mono-num"
					>*_ENV_CORR</span
				>, <span class="mono-num">*_SIGMA</span>, <span class="mono-num">*_QC_CONF</span>
				and <span class="mono-num">*_QC_STATUS</span>. Lithology, porosity and saturation
				use the corrected curves, weighted by confidence.
			</div>

			<!-- Mud & Bit Source Selector (Hole Sections vs Manual Override) -->
			<div class="mb-2 space-y-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
				<div class="flex items-center justify-between text-[10px]">
					<span class="font-semibold text-[var(--text-primary)]">Mud &amp; Bit Program Source</span>
					<button
						type="button"
						onclick={jumpToHoleSections}
						class="font-semibold text-blue-700 hover:underline"
					>
						{wellData.holeSections.length > 0
							? `Edit Hole Sections (${wellData.holeSections.length}) →`
							: '+ Add Hole Sections →'}
					</button>
				</div>
				{#if wellData.holeSections.length > 0}
					<div
						class="grid grid-cols-2 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 text-[10.5px]"
					>
						<button
							type="button"
							onclick={() => (ep.useHoleSections = true)}
							class="h-6 rounded-xs font-medium transition-colors {ep.useHoleSections
								? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							Hole Sections ({wellData.holeSections.length})
						</button>
						<button
							type="button"
							onclick={() => {
								seedManualFromHoleSections();
								ep.useHoleSections = false;
							}}
							class="h-6 rounded-xs font-medium transition-colors {!ep.useHoleSections
								? 'bg-[var(--bg-surface)] font-semibold text-[var(--accent-primary)] shadow-2xs'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							Manual Override
						</button>
					</div>
					{#if ep.useHoleSections}
						<div class="max-h-28 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
							<table class="w-full border-collapse text-left text-[9.5px]">
								<thead class="bg-[var(--bg-subtle)] text-[var(--text-muted)]">
									<tr>
										<th class="px-1.5 py-0.5 font-medium">Section</th>
										<th class="px-1 py-0.5 text-right font-medium">MD ({depthDisplay.unit})</th>
										<th class="px-1 py-0.5 text-right font-medium">BS</th>
										<th class="px-1 py-0.5 font-medium">Mud</th>
										<th class="px-1 py-0.5 text-right font-medium">MW</th>
										<th class="px-1 py-0.5 text-right font-medium" title="KCl % / Barite / Rmf or ρmf">Chem</th>
									</tr>
								</thead>
								<tbody class="divide-y divide-[var(--border-hairline)]">
									{#each wellData.holeSections as hs (hs.id)}
										<tr>
											<td class="truncate px-1.5 py-0.5 font-semibold text-[var(--text-primary)]">{hs.name}</td>
											<td class="mono-num px-1 py-0.5 text-right text-[var(--text-secondary)]">
												{fmtNum(depthFromMeters(hs.top, depthDisplay.unit), 0)}–{fmtNum(depthFromMeters(hs.bottom, depthDisplay.unit), 0)}
											</td>
											<td class="mono-num px-1 py-0.5 text-right">{hs.bit_size != null ? `${hs.bit_size}"` : '—'}</td>
											<td class="px-1 py-0.5">{hs.mud_type || '—'}</td>
											<td class="mono-num px-1 py-0.5 text-right">{hs.mud_weight != null ? `${hs.mud_weight}` : '—'}</td>
											<td class="mono-num px-1 py-0.5 text-right text-[8.5px] text-[var(--text-secondary)]">
												{[
													hs.kcl_pct != null && hs.kcl_pct > 0 ? `KCl ${hs.kcl_pct}%` : null,
													hs.barite ? 'Ba' : null,
													hs.rmf != null && hs.rmf > 0 ? `Rmf ${hs.rmf}` : null,
													hs.filtrate_density != null && hs.filtrate_density > 0 ? `ρmf ${hs.filtrate_density}` : null
												]
													.filter(Boolean)
													.join(' · ') || '—'}
											</td>
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					{:else}
						<div class="flex items-center justify-between text-[9.5px] text-amber-800">
							<span>Manual override active (Hole Sections bypassed for quick testing).</span>
							<button
								type="button"
								onclick={seedManualFromHoleSections}
								class="shrink-0 font-semibold text-blue-700 hover:underline"
							>
								↺ Reset from Hole
							</button>
						</div>
					{/if}
				{:else}
					<div class="text-[10px] text-[var(--text-muted)]">
						No Hole Sections defined yet — using manual mud &amp; bit parameters below.
					</div>
				{/if}
			</div>

			{#each [{ label: 'Tool Conveyance', key: 'toolType', options: [['WL', 'Wireline'], ['LWD', 'LWD']] }, ...(wellData.holeSections.length > 0 && ep.useHoleSections ? [] : [{ label: 'Mud Type', key: 'mudType', options: [['WBM', 'Water-based (WBM)'], ['OBM', 'Oil-based (OBM)'], ['SBM', 'Synthetic (SBM)']] }]), { label: 'Resistivity Tool', key: 'resTool', options: [['auto', 'Auto (from conveyance)'], ['induction', 'Induction'], ['laterolog', 'Laterolog'], ['propagation', 'Propagation (LWD)']] }, { label: 'Depth Unit', key: 'depthUnit', options: [['auto', 'Well header'], ['m', 'm'], ['ft', 'ft']] }] as sel (sel.key)}
				<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">{sel.label}</span>
					<select
						value={(ep as any)[sel.key]}
						onchange={(e) =>
							((ep as any)[sel.key] = (e.currentTarget as HTMLSelectElement).value)}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						{#each sel.options as [val, text] (val)}
							<option value={val}>{text}</option>
						{/each}
					</select>
				</div>
			{/each}
			{#if ep.mudType !== 'WBM' && ep.resTool === 'laterolog'}
				<div
					class="mb-1 rounded-xs border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] text-amber-800"
				>
					Laterolog does not read in non-conductive mud. RT is flagged unreliable.
				</div>
			{/if}

			<div class="mt-1 flex items-center justify-between gap-1">
				<label
					class="flex cursor-pointer items-center gap-1.5 text-[11px] font-semibold text-[var(--text-primary)]"
				>
					<input
						type="checkbox"
						bind:checked={ep.offshore}
						onchange={() => {
							if (
								ep.offshore &&
								(!ep.waterDepth || ep.waterDepth <= 0) &&
								headerWaterDepthM !== null &&
								headerWaterDepthM > 0
							) {
								ep.waterDepth = Number(headerWaterDepthM.toFixed(2));
							}
						}}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Offshore well (temperature from seabed)</span>
				</label>
				{#if headerWaterDepthM !== null && headerWaterDepthM > 0}
					{#if waterDepthMatchesHeader}
						<span
							class="mono-num shrink-0 rounded-xs bg-blue-50 px-1 py-0.5 text-[9px] font-semibold text-blue-700"
							title="Synced from Well Header water depth"
						>
							Header
						</span>
					{:else}
						<button
							type="button"
							onclick={() => {
								ep.offshore = true;
								ep.waterDepth = Number(headerWaterDepthM!.toFixed(2));
							}}
							class="mono-num shrink-0 cursor-pointer text-[9.5px] font-semibold text-blue-700 hover:underline"
							title="Apply Water Depth from Well Header"
						>
							↺ Header ({fmtNum(depthFromMeters(headerWaterDepthM, depthDisplay.unit), 1)} {depthDisplay.unit})
						</button>
					{/if}
				{/if}
			</div>
			{#if ep.offshore}
				<div class="grid grid-cols-2 gap-x-2">
					<NumericScrubber
						label="Water Depth"
						bind:value={waterDepthBinding.get, waterDepthBinding.set}
						unit={depthDisplay.unit}
						min={0}
						max={depthDisplay.unit === 'ft' ? 13000 : 4000}
						step={depthDisplay.unit === 'ft' ? 10 : 5}
						decimals={1}
						onrun={() => runEnvCorrections(false)}
					/>
					<NumericScrubber
						label="Seabed Temp"
						bind:value={ep.seabedTempC}
						unit="°C"
						min={-2}
						max={30}
						step={0.5}
						onrun={() => runEnvCorrections(false)}
					/>
				</div>
			{/if}

			<div class="mt-1 flex items-center justify-between">
				<label
					class="flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-[var(--text-primary)]"
					title="Leave unchecked to auto-calibrate temperature gradient from Hole Sections / LAS BHT records"
				>
					<input
						type="checkbox"
						bind:checked={ep.overrideTemp}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
					/>
					<span>Override T₀ / Temp Gradient (bypass BHT auto-fit)</span>
				</label>
			</div>

			<div class="grid grid-cols-2 gap-x-2">
				{#if !(wellData.holeSections.length > 0 && ep.useHoleSections)}
					<NumericScrubber
						label="Bit Size"
						bind:value={ep.bitsizeDefault}
						unit="in"
						min={3.5}
						max={26.0}
						step={0.125}
						onrun={() => runEnvCorrections(false)}
					/>
					<NumericScrubber
						label="Mud Weight"
						bind:value={ep.mudWeight}
						unit="ppg"
						min={8.0}
						max={18.0}
						step={0.2}
						onrun={() => runEnvCorrections(false)}
					/>
				{/if}
				{#if ep.overrideTemp}
					{#if !ep.offshore}
						<NumericScrubber
							label="Surface Temp"
							bind:value={ep.surfaceTemp}
							unit="°F"
							min={-20}
							max={120}
							step={2}
							onrun={() => runEnvCorrections(false)}
						/>
					{/if}
					<NumericScrubber
						label="Temp Gradient"
						bind:value={ep.tempGrad}
						unit="°F/100ft"
						min={0.5}
						max={3.5}
						step={0.1}
						onrun={() => runEnvCorrections(false)}
					/>
				{/if}
				<NumericScrubber
					label="Washout ΔCALI"
					bind:value={ep.washoutThold}
					unit="in"
					min={0.5}
					max={6.0}
					step={0.25}
					onrun={() => runEnvCorrections(false)}
				/>
				<NumericScrubber
					label="Mudcake Density"
					bind:value={ep.rhoMudcake}
					unit="g/cc"
					min={1.0}
					max={2.6}
					step={0.05}
					onrun={() => runEnvCorrections(false)}
				/>
				<NumericScrubber
					label={ep.useFluidSystems ? 'Fallback Form. Sal.' : 'Formation Water Sal.'}
					bind:value={ep.formationSalinityPpm}
					unit="ppm"
					min={100}
					max={315000}
					step={5000}
					decimals={0}
					onrun={() => runEnvCorrections(false)}
				/>
			</div>
			<label
				class="mt-1 flex cursor-pointer items-center gap-1.5 text-[10.5px] font-medium text-[var(--text-primary)]"
				title="Use project Fluids salinity per pressure system for neutron formation-salinity and Rw; the input above acts as fallback"
			>
				<input
					type="checkbox"
					bind:checked={ep.useFluidSystems}
					onchange={() => runEnvCorrections(false)}
					class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
				/>
				<span>Use Project Fluid Systems (per pressure system)</span>
			</label>
			{#if !(wellData.holeSections.length > 0 && ep.useHoleSections)}
				<div class="mt-0.5 flex items-center justify-between gap-2">
					<label
						class="flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-[var(--text-primary)]"
						title="Barite-weighted mud invalidates PEF (>10 b/e⁻) and auto-excludes PEF from multi-mineral solver"
					>
						<input
							type="checkbox"
							bind:checked={ep.barite}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] accent-amber-600"
						/>
						<span>Barite-weighted mud (masks PEF)</span>
					</label>
				</div>
				{#if ep.mudType === 'WBM'}
					<div class="grid grid-cols-3 gap-x-1.5">
						<NumericScrubber
							label="Mud Salinity"
							bind:value={ep.salinityPpm}
							unit="ppm"
							min={0}
							max={250000}
							step={2000}
							decimals={0}
							onrun={() => runEnvCorrections(false)}
						/>
						<NumericScrubber
							label="KCl Conc."
							bind:value={ep.kclPct}
							unit="%"
							min={0}
							max={30}
							step={0.5}
							decimals={1}
							onrun={() => runEnvCorrections(false)}
						/>
						<NumericScrubber
							label="Rmf (0 = est.)"
							bind:value={ep.rmf}
							unit="Ω·m"
							min={0}
							max={20}
							step={0.01}
							decimals={3}
							onrun={() => runEnvCorrections(false)}
						/>
						<NumericScrubber
							label="Rmf Temp"
							bind:value={ep.rmfTempC}
							unit="°C"
							min={0}
							max={80}
							step={1}
							onrun={() => runEnvCorrections(false)}
						/>
						<NumericScrubber
							label="Rm (0 = est.)"
							bind:value={ep.rm}
							unit="Ω·m"
							min={0}
							max={20}
							step={0.01}
							decimals={3}
							onrun={() => runEnvCorrections(false)}
						/>
						<NumericScrubber
							label="Rm Temp"
							bind:value={ep.rmTempC}
							unit="°C"
							min={0}
							max={80}
							step={1}
							onrun={() => runEnvCorrections(false)}
						/>
					</div>
				{/if}
			{:else if wellData.holeSections.length > 0 && ep.useHoleSections}
				<details class="mt-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]">
					<summary class="cursor-pointer font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
						Fallback bit size for depths outside Hole Sections
					</summary>
					<div class="mt-1 grid grid-cols-2 gap-x-2">
						<NumericScrubber
							label="Fallback BS"
							bind:value={ep.bitsizeDefault}
							unit="in"
							min={3.5}
							max={26.0}
							step={0.125}
							onrun={() => runEnvCorrections(false)}
						/>
					</div>
				</details>
			{/if}

			<details class="mt-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10px]">
				<summary class="cursor-pointer font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
					Advanced Tool, Matrix &amp; Skip Curves
					{#if ep.skipCurves.length > 0}
						<span class="ml-1 rounded-xs bg-amber-100 px-1 py-0.5 text-[9px] text-amber-800">
							{ep.skipCurves.length} skipped
						</span>
					{/if}
					{#if Object.keys(envVendorDetected).length > 0}
						<span class="ml-1 rounded-xs bg-blue-100 px-1 py-0.5 text-[9px] text-blue-800">
							Vendor detected
						</span>
					{/if}
				</summary>
				<div class="mt-1.5 space-y-1.5">
					<div class="grid grid-cols-3 gap-x-1.5">
						<NumericScrubber
							label="DRHO Limit"
							bind:value={ep.drhoLimit}
							unit="g/cc"
							min={0.05}
							max={0.5}
							step={0.01}
							decimals={2}
							onrun={() => runEnvCorrections(false)}
						/>
						<NumericScrubber
							label="NPHI Standoff"
							bind:value={ep.standoffIn}
							unit="in"
							min={0}
							max={3.0}
							step={0.1}
							decimals={2}
							onrun={() => runEnvCorrections(false)}
						/>
						<NumericScrubber
							label="GR Ref Hole"
							bind:value={ep.grRefHoleIn}
							unit="in"
							min={0}
							max={20}
							step={0.25}
							decimals={2}
							onrun={() => runEnvCorrections(false)}
						/>
					</div>
					<div class="grid grid-cols-2 gap-x-2">
						<label class="flex flex-col gap-0.5 text-[10px] text-[var(--text-secondary)]">
							<span>NPHI Matrix From</span>
							<select
								bind:value={ep.nphiMatrixFrom}
								class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10.5px] text-[var(--text-primary)]"
							>
								<option value="none">No conversion</option>
								<option value="limestone">Limestone</option>
								<option value="sandstone">Sandstone</option>
								<option value="dolomite">Dolomite</option>
							</select>
						</label>
						<label class="flex flex-col gap-0.5 text-[10px] text-[var(--text-secondary)]">
							<span>NPHI Matrix To</span>
							<select
								bind:value={ep.nphiMatrixTo}
								class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-[10.5px] text-[var(--text-primary)]"
							>
								<option value="none">No conversion</option>
								<option value="limestone">Limestone</option>
								<option value="sandstone">Sandstone</option>
								<option value="dolomite">Dolomite</option>
							</select>
						</label>
					</div>
					<div>
						<div class="mb-0.5 text-[9.5px] font-medium text-[var(--text-secondary)]">
							Skip Curves (bypass already vendor-corrected logs):
						</div>
						<div class="flex flex-wrap gap-1">
							{#each ENV_SKIPPABLE_CURVES as curve (curve)}
								{@const isSkipped = ep.skipCurves.includes(curve)}
								{@const vendorHits = envVendorDetected[curve]}
								<button
									type="button"
									onclick={() => toggleEnvSkipCurve(curve)}
									title={vendorHits
										? `Vendor-corrected mnemonic(s) detected: ${vendorHits.join(', ')}`
										: `Toggle borehole correction bypass for ${curve}`}
									class="mono-num flex items-center gap-1 rounded-xs border px-1.5 py-0.5 text-[9.5px] font-semibold transition-colors {isSkipped
										? 'border-amber-400 bg-amber-100 text-amber-900'
										: vendorHits
											? 'border-blue-300 bg-blue-50 text-blue-800 hover:bg-blue-100'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
								>
									<span>{isSkipped ? '✕ ' : ''}{curve}</span>
									{#if vendorHits}
										<span class="rounded-xs bg-blue-200/80 px-1 text-[8px] font-bold text-blue-900"
											>V</span
										>
									{/if}
								</button>
							{/each}
						</div>
					</div>
				</div>
			</details>
			<div class="mt-1 flex gap-1.5">
				<button
					type="button"
					disabled={wellData.isCalculating || wellData.isSaving}
					onclick={() => runEnvCorrections(false)}
					class="h-6 flex-1 rounded-sm bg-[var(--accent-primary)] px-2 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
				>
					Apply Env Corrections
				</button>
				<button
					type="button"
					disabled={wellData.isCalculating ||
						wellData.isSaving ||
						!wellData.hasPendingComputed('qaqc-env')}
					onclick={saveEnvCorrections}
					title={wellData.hasPendingComputed('qaqc-env')
						? wellData.getPendingSaveTooltip(
								'qaqc-env',
								'Save corrected environmental curves directly to the well'
							)
						: 'Apply Env Corrections first to enable saving'}
					class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
				>
					{wellData.isSaving ? 'Saving...' : 'Save'}
				</button>
				{#if hasEnvCorrCurves || envQcSummary || wellData.hasPendingComputed('qaqc-env')}
					<button
						type="button"
						disabled={wellData.isCalculating || wellData.isSaving}
						onclick={revertEnvCorrections}
						title="Remove *_ENV_CORR, *_QC_CONF, and *_SIGMA curves and revert downstream modules to raw logs"
						class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[11px] font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
				<button
					type="button"
					onclick={() => {
						workbench.crossplotTemplateOverride = 'env-corr-qc';
						if (workbench.rightPaneTab === 'grid') {
							workbench.rightPaneTab = 'split';
						}
					}}
					title="Open the Borehole Env Correction & Invasion QC plot in the right pane"
					class="h-6 rounded-sm border border-blue-200 bg-blue-50 px-2 text-[11px] font-semibold text-blue-700 hover:bg-blue-100"
				>
					QC Plot →
				</button>
				<button
					type="button"
					onclick={() => {
						workbench.crossplotTemplateOverride = 'temp-pressure';
						if (workbench.rightPaneTab === 'grid') {
							workbench.rightPaneTab = 'split';
						}
					}}
					title="Open the 2-track Temperature & Pressure Modelling Profile in the right pane"
					class="h-6 rounded-sm border border-teal-200 bg-teal-50 px-1.5 text-[11px] font-semibold text-teal-800 hover:bg-teal-100"
				>
					T–P →
				</button>
			</div>

			{#if envInfo}
				<div class="mt-1.5 flex flex-wrap gap-1 text-[9.5px]">
					<span class="rounded-xs bg-slate-100 px-1.5 py-0.5 font-semibold text-slate-700"
						>{envInfo.tool_type}</span
					>
					<span class="rounded-xs bg-slate-100 px-1.5 py-0.5 font-semibold text-slate-700"
						>{envInfo.mud_type} · {envInfo.mud_weight_ppg} ppg</span
					>
					<span class="rounded-xs bg-slate-100 px-1.5 py-0.5 font-semibold text-slate-700"
						>{envInfo.offshore ? 'Offshore' : 'Onshore'}</span
					>
					<span class="mono-num rounded-xs bg-slate-100 px-1.5 py-0.5 text-slate-700"
						>T₀ {envInfo.top_temp_c} °C · {envInfo.gradient_c_per_km} °C/km</span
					>
					<span class="mono-num rounded-xs bg-slate-100 px-1.5 py-0.5 text-slate-700"
						>depth {envInfo.depth_unit}</span
					>
				</div>
			{/if}

			{#if envQcSummary && Object.keys(envQcSummary).length > 0}
				<table class="mt-1.5 w-full border-collapse text-[9.5px]">
					<thead>
						<tr class="text-[var(--text-muted)]">
							<th class="py-0.5 text-left font-medium">Curve</th>
							<th
								class="py-0.5 text-right font-medium"
								title="Gauge hole, negligible correction">Unchanged</th
							>
							<th
								class="py-0.5 text-right font-medium"
								title="Corrected, still reliable">Corr.</th
							>
							<th
								class="py-0.5 text-right font-medium"
								title="Confidence below threshold: candidate for reconstruction"
								>Unrel.</th
							>
							<th class="py-0.5 text-right font-medium">Conf</th>
							<th
								class="py-0.5 text-right font-medium"
								title="95th percentile |corrected − raw|">P95 |Δ|</th
							>
						</tr>
					</thead>
					<tbody>
						{#each Object.entries(envQcSummary) as [log, s] (log)}
							<tr class="border-t border-[var(--border-hairline)]">
								<td class="mono-num py-0.5 font-semibold text-[var(--text-primary)]"
									>{log}</td
								>
								<td class="mono-num py-0.5 text-right text-emerald-700"
									>{s.good_pct}%</td
								>
								<td class="mono-num py-0.5 text-right text-blue-700"
									>{s.corrected_pct}%</td
								>
								<td
									class="mono-num py-0.5 text-right {s.unreliable_pct > 10
										? 'font-bold text-red-700'
										: 'text-red-600'}">{s.unreliable_pct}%</td
								>
								<td class="mono-num py-0.5 text-right text-[var(--text-primary)]"
									>{s.mean_conf ?? '—'}</td
								>
								<td class="mono-num py-0.5 text-right text-[var(--text-secondary)]">
									{s.p95_abs_delta != null
										? `${s.p95_abs_delta} ${ENV_DELTA_UNITS[log] ?? ''}`
										: '—'}
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}

			{#if envQcAssertions.length > 0}
				<div class="mt-1.5 space-y-0.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[9.5px]">
					<div class="font-semibold text-[var(--text-primary)]">Automated QC Checks</div>
					{#each envQcAssertions as chk (chk.id)}
						<div class="flex items-start gap-1.5 leading-snug" title={chk.detail}>
							<span
								class="mt-0.5 shrink-0 rounded-xs px-1 py-0 text-[8.5px] font-bold uppercase {chk.status === 'pass'
									? 'bg-emerald-100 text-emerald-800'
									: chk.status === 'warn'
										? 'bg-amber-100 text-amber-900'
										: 'bg-red-100 text-red-800'}"
							>
								{chk.status}
							</span>
							<div class="min-w-0">
								<span class="font-medium text-[var(--text-primary)]">{chk.label}</span>
								<div class="text-[9px] text-[var(--text-secondary)]">{chk.detail}</div>
							</div>
						</div>
					{/each}
				</div>
			{/if}

			{#if envAssumptions.length > 0}
				<div
					class="mt-1.5 rounded-xs border border-amber-200 bg-amber-50/60 px-2 py-1 text-[10px] leading-snug text-amber-900"
				>
					<div class="mb-0.5 font-semibold">
						Assumed inputs ({envAssumptions.length}). These widen *_SIGMA:
					</div>
					<ul class="list-disc pl-3.5">
						{#each envAssumptions as a, i (i)}
							<li>{a}</li>
						{/each}
					</ul>
				</div>
			{/if}

			<div class="mt-2 space-y-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2">
				<label class="flex cursor-pointer items-start gap-2">
					<input
						type="checkbox"
						bind:checked={ep.useEnvCorrected}
						class="mt-0.5 h-3.5 w-3.5 shrink-0 accent-emerald-700"
					/>
					<span class="text-[10px] leading-snug text-[var(--text-secondary)]">
						<span class="font-semibold text-[var(--text-primary)]">
							Use environmental-corrected logs downstream
						</span>
						<br />
						Feed <span class="mono-num">*_ENV_CORR</span> into lithology, porosity, and saturation
						when present. Uncheck to turn off environmental corrections without deleting curves.
					</span>
				</label>
				<label class="flex cursor-pointer items-start gap-2 border-t border-[var(--border-hairline)] pt-1.5">
					<input
						type="checkbox"
						bind:checked={ep.confidenceWeighting}
						class="mt-0.5 h-3.5 w-3.5 shrink-0 accent-teal-700"
					/>
					<span class="text-[10px] leading-snug text-[var(--text-secondary)]">
						<span class="font-semibold text-[var(--text-primary)]">
							Weight washouts by QC confidence
						</span>
						<br />
						Blend low-confidence intervals toward local clean trends via
						<span class="mono-num">*_QC_CONF</span>.
					</span>
				</label>
			</div>
		</ParameterSection>

		<ParameterSection
			title="Raw Log Resolution Enhancement"
			badge={enhSummary
				? workbench.enhanceParams.useEnhancedLogs
					? 'Enhanced · In Use'
					: 'Enhanced'
				: 'Not Run'}
			defaultOpen={false}
		>
			<div
				class="mb-1.5 rounded-xs bg-[var(--bg-subtle)] px-2 py-1 text-[10px] leading-snug text-[var(--text-secondary)]"
			>
				1D constrained deconvolution harmonizes <span class="mono-num">GR</span>,
				<span class="mono-num">NPHI</span>, and <span class="mono-num">RHOB</span> onto a
				common vertical footprint before any non-linear transform. Raw curves are never
				modified; results are written as <span class="mono-num">*_ENH</span>,
				<span class="mono-num">*_RECON</span>, and
				<span class="mono-num">DECONV_WEIGHT</span>.
			</div>

			<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Target Resolution</span
				>
				<select
					bind:value={workbench.enhanceParams.mode}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="enhance_all">Enhance All (Nyquist)</option>
					<option value="match_finest">Match Finest Tool</option>
				</select>
			</div>
			<div class="mb-1 text-[10px] leading-snug text-[var(--text-muted)]">
				Target FWHM. <span class="mono-num">Enhance All</span> = Nyquist floor (Factor ×
				Δz). <span class="mono-num">Match Finest</span> = sharpest tool FWHM. Curves already at
				target pass through.
			</div>

			<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Solver</span>
				<select
					bind:value={workbench.enhanceParams.method}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="constrained_huber">Constrained Huber</option>
					<option value="wiener">Wiener (preview)</option>
				</select>
			</div>
			<div class="mb-1 text-[10px] leading-snug text-[var(--text-muted)]">
				<span class="mono-num">Constrained Huber</span> = production, edge-preserving.
				<span class="mono-num">Wiener</span> = fast preview, smoother, ignores Huber and Morozov.
			</div>

			<NumericScrubber
				label="Nyquist Factor"
				bind:value={workbench.enhanceParams.nyquistFactor}
				unit="×Δz"
				min={1.0}
				max={6.0}
				step={0.1}
				decimals={1}
				hint="Target FWHM as a multiple of Δz. Lower sharpens more but amplifies noise; below 2 is finer than sampling resolves."
			/>
			<NumericScrubber
				label="Volume Tether Weight"
				bind:value={workbench.enhanceParams.lambdaVol}
				unit="λv"
				min={0}
				max={1}
				step={0.01}
				decimals={2}
				hint="Penalizes drift of the rolling mean from the raw curve. Higher keeps bulk volume unbiased but limits sharpening; 0 removes the tether."
			/>
			<NumericScrubber
				label="Morozov Target"
				bind:value={workbench.enhanceParams.morozovTau}
				unit="τ"
				min={0.5}
				max={3.0}
				step={0.05}
				decimals={2}
				hint="Stops regularization when the residual reaches τ × noise. Higher sharpens harder and fits noise; lower stays smoother."
			/>
			<NumericScrubber
				label="Huber Threshold"
				bind:value={workbench.enhanceParams.huberDeltaMult}
				unit="×σ"
				min={0.5}
				max={6.0}
				step={0.1}
				decimals={1}
				hint="Change per sample where the prior stops penalizing quadratically. Higher smooths and softens beds; lower keeps edges crisp but admits noise."
			/>
			<NumericScrubber
				label="Volume Window"
				bind:value={workbench.enhanceParams.volumeWindow}
				unit="m"
				min={0.5}
				max={20}
				step={0.5}
				decimals={1}
				hint="Averaging length of the volume tether; span several beds (≈4× tool FWHM). Larger preserves only long-wavelength volume."
			/>
			<NumericScrubber
				label="Noise Cap"
				bind:value={workbench.enhanceParams.noiseCapMult}
				unit="×floor"
				min={0}
				max={10}
				step={0.1}
				decimals={1}
				hint="Caps the MAD noise estimate at this multiple of the tool floor. Lower assumes cleaner data and sharpens harder; 0 disables the cap."
			/>

			<div class="mt-1.5 flex items-center gap-1.5">
				<button
					type="button"
					disabled={wellData.isCalculating}
					onclick={() => runResolutionEnhancement(false)}
					class="h-7 flex-1 rounded-sm border border-indigo-700 bg-indigo-700 px-2 text-xs font-semibold text-white hover:bg-indigo-800 disabled:opacity-50"
				>
					{wellData.isCalculating ? 'Enhancing...' : 'Enhance Resolution'}
				</button>
				<button
					type="button"
					disabled={wellData.isCalculating ||
						!wellData.hasPendingComputed('qaqc-enhance')}
					onclick={() => runResolutionEnhancement(true)}
					title={wellData.hasPendingComputed('qaqc-enhance')
						? 'Persist the enhanced curves to the database'
						: 'Run enhancement before saving'}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
				>
					Save
				</button>
				{#if enhSummary}
					<button
						type="button"
						disabled={wellData.isCalculating}
						onclick={revertResolutionEnhancement}
						title="Remove the enhanced (*_ENH, *_RECON, DECONV_WEIGHT) curves and revert downstream modules to the raw logs"
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
			</div>

			{#if enhSummary}
				<div
					class="mt-1.5 rounded-sm border border-indigo-200 bg-indigo-50/50 p-1.5 text-[10px]"
				>
					<div class="mb-1 flex items-center justify-between">
						<span class="font-semibold text-indigo-950">
							Target FWHM {fmtNum(enhSummary.target_fwhm_m, 3)}
							{enhSummary.depth_uom}
						</span>
						<span class="text-[var(--text-muted)]"
							>Δz {fmtNum(enhSummary.depth_step_m, 4)}</span
						>
					</div>
					<table class="w-full text-left">
						<thead class="text-[var(--text-muted)]">
							<tr>
								<th class="font-medium">Curve</th>
								<th class="text-right font-medium">FWHM</th>
								<th class="text-right font-medium">σ̂</th>
								<th class="text-right font-medium">Bias</th>
							</tr>
						</thead>
						<tbody>
							{#each Object.entries(enhSummary.diagnostics) as [name, d] (name)}
								<tr>
									<td class="mono-num font-semibold text-slate-800">{name}</td>
									<td class="mono-num text-right"
										>{fmtNum(d.effective_fwhm_m, 3)}</td
									>
									<td class="mono-num text-right"
										>{fmtNum(d.estimated_noise_std, 4)}</td
									>
									<td
										class="mono-num text-right"
										class:text-red-700={Math.abs(d.relative_volume_bias_pct) >=
											0.5}
									>
										{fmtNum(d.relative_volume_bias_pct, 2)}%
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
					{#if Object.values(enhSummary.alignment_lags_samples).some((v) => v !== 0)}
						<div class="mt-1 font-medium text-amber-800">
							Depth misalignment detected:
							{Object.entries(enhSummary.alignment_lags_samples)
								.filter(([, v]) => v !== 0)
								.map(([k, v]) => `${k} ${v > 0 ? '+' : ''}${v}`)
								.join(', ')}
							samples
						</div>
					{/if}
					{#each enhSummary.warnings as w (w)}
						<div class="mt-1 text-amber-800">{w}</div>
					{/each}
				</div>
			{/if}

			<label
				class="mt-2 flex cursor-pointer items-start gap-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2"
			>
				<input
					type="checkbox"
					bind:checked={workbench.enhanceParams.useEnhancedLogs}
					class="mt-0.5 h-3.5 w-3.5 shrink-0 accent-indigo-700"
				/>
				<span class="text-[10px] leading-snug text-[var(--text-secondary)]">
					<span class="font-semibold text-[var(--text-primary)]">
						Use enhanced logs downstream
					</span>
					<br />
					Feed <span class="mono-num">GR_ENH</span>/<span class="mono-num">NPHI_ENH</span
					>/<span class="mono-num">RHOB_ENH</span>
					into lithology, porosity, Thomas-Stieber, and saturation instead of the raw curves.
					Permeability follows automatically because it consumes the
					<span class="mono-num">PHIT</span> and <span class="mono-num">VCLAY</span> those modules
					produce.
				</span>
			</label>
		</ParameterSection>

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={qaqcProvenanceEnvelope}
				title="QA/QC & Conditioning Provenance"
				runHistory={wellData.getModuleRunHistory([
					'qaqc',
					'qaqc-env',
					'qaqc-badhole',
					'qaqc-rhob-recon',
					'qaqc-align',
					'qaqc-enhance'
				])}
			/>
		</div>

		{#if wellData.lastError}
			<div
				class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]"
			>
				{wellData.lastError}
			</div>
		{/if}
	</div>

	<div
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<span class="text-[11px] text-[var(--text-muted)]">
			Active Curve: <strong class="mono-num text-[var(--text-primary)]"
				>{workbench.selectedQaqcCurve}</strong
			>
		</span>
		<button
			type="button"
			onclick={() => {
				if (workbench.projectId && workbench.wellId) {
					wellData.loadWellBundle(workbench.projectId, workbench.wellId);
				}
			}}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
		>
			Reload Well
		</button>
	</div>
</div>
