<script lang="ts">
	import { onDestroy, untrack } from 'svelte';
	import { PaneGroup, Pane, PaneResizer } from 'paneforge';
	import { deleteJson, getJson, postJson } from '$lib/api/client';
	import BatchEvaluationPlot from './BatchEvaluationPlot.svelte';
	import InputConditioningBar from '$lib/components/workbench/InputConditioningBar.svelte';
	import CompactDataGrid, {
		type GridColumn
	} from '$lib/components/workbench/CompactDataGrid.svelte';
	import { snapshotModuleParams } from '$lib/state/moduleParams.svelte';
	import { projectData } from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { isMeterZonalSummaryColumn } from '$lib/utils/depthUnits';
	import { effectiveHcHydrogenIndex } from '$lib/utils/hcFluid';
	import { carbonateParameters } from '$lib/utils/lithology';

	type Curve = 'VCLAY' | 'PHIT' | 'PERM' | 'SWT';
	type Metric = {
		valid: number;
		paired: number;
		before: number | null;
		after: number | null;
		after_all: number | null;
		delta: number | null;
		ratio: number | null;
	};
	type Point = { DEPTH: number; before: number | null; after: number | null };
	type PoroParityEntry = {
		count: number;
		before: { rmse: number | null; bias: number | null; ccc: number | null; within_2pu_pct: number | null };
		after: { rmse: number | null; bias: number | null; ccc: number | null; within_2pu_pct: number | null };
		rmse_delta: number | null;
		bias_delta: number | null;
	};
	type Result = {
		well_name: string;
		zone: string;
		status: 'ready' | 'error' | 'saved';
		error?: string;
		rows?: number;
		fingerprint?: string;
		metrics?: Record<Curve, Metric>;
		core_parity?: {
			phit?: PoroParityEntry;
			phie?: PoroParityEntry;
		} | null;
	};
	type Request = {
		well_names: string[];
		zones: string[];
		lithology: Record<string, unknown>;
		porosity: Record<string, unknown>;
		permeability: Record<string, unknown>;
		saturation: Record<string, unknown>;
		hc_correction: Record<string, unknown> | null;
		den_correction: Record<string, unknown> | null;
		thomas_stieber: Record<string, unknown> | null;
		parameter_snapshots: Record<string, Record<string, unknown>>;
	};

	const curves: Curve[] = ['VCLAY', 'PHIT', 'PERM', 'SWT'];
	let wells = $state<string[]>([]);
	let zones = $state<string[]>([]);
	let project = $state<string | null>(null);
	let initializedProject = $state<string | null>(null);
	let results = $state<Result[]>([]);
	let selected = $state<string[]>([]);
	let previewRequest = $state<Request | null>(null);
	let previewId = $state<string | null>(null);
	let detailProfiles = $state<(Record<Curve, Point[]> & { PHIE?: Point[]; SWE?: Point[]; CPORE?: Array<{ DEPTH: number; value: number }> }) | null>(null);
	let detailLoading = $state(false);
	let detailError = $state<string | null>(null);
	let detailGeneration = 0;
	let destroyed = false;
	let busy = $state(false);
	let error = $state<string | null>(null);
	let message = $state<string | null>(null);
	let detailKey = $state<string | null>(null);
	let gridTab = $state<'changes' | 'summary'>('changes');

	$effect(() => {
		const id = workbench.projectId;
		const available = projectData.wells.map((w) => w.name);
		const summaryId = projectData.summary?.project_id;
		if (id !== project) {
			untrack(() => {
				releasePreview();
				project = id;
				initializedProject = null;
				wells = [];
				zones = [];
				results = [];
				selected = [];
				previewRequest = null;
				detailKey = null;
			});
		}
		if (id && String(summaryId) === id && initializedProject !== id) {
			untrack(() => {
				wells = [...available];
				initializedProject = id;
			});
		}
	});

	const key = (well: string, zone: string) => JSON.stringify([well, zone]);
	const format = (v: number | null | undefined) =>
		v == null || !Number.isFinite(v) ? '—' : Number(v.toPrecision(4)).toString();
	let detail = $derived(results.find((r) => key(r.well_name, r.zone) === detailKey));
	let summaryAvailable = $derived(
		wellData.zonalSummarySource?.projectId === workbench.projectId &&
			wellData.zonalSummarySource?.wellId === workbench.wellId
	);
	let summaryColumns = $derived.by((): GridColumn[] => {
		const sample = wellData.zonalSummary[0];
		if (!sample) return [];
		return Object.keys(sample).map((key) => {
			const isDepthOrThick = isMeterZonalSummaryColumn(key);
			return {
				key,
				label: key,
				unit: isDepthOrThick ? 'm' : undefined,
				numeric: typeof sample[key] === 'number',
				decimals: isDepthOrThick ? 1 : 3
			};
		});
	});

	function toggle(list: string[], value: string): string[] {
		return list.includes(value) ? list.filter((v) => v !== value) : [...list, value];
	}

	function clearPreview() {
		releasePreview();
		results = [];
		selected = [];
		previewRequest = null;
		detailKey = null;
		message = null;
		error = null;
	}

	function releasePreview() {
		detailGeneration++;
		detailProfiles = null;
		detailError = null;
		detailLoading = false;
		const id = previewId;
		const projectId = project;
		previewId = null;
		if (id && projectId) {
			void deleteJson(
				`/quick_pp/workspace/projects/${encodeURIComponent(projectId)}/batch_evaluation/${encodeURIComponent(id)}`
			).catch((err) => console.warn('Could not release batch preview:', err));
		}
	}

	onDestroy(() => {
		destroyed = true;
		releasePreview();
	});

	async function selectDetail(result: Result) {
		if (!project || !previewId || !result.metrics) return;
		const generation = ++detailGeneration;
		const projectId = project;
		const id = previewId;
		detailKey = key(result.well_name, result.zone);
		detailProfiles = null;
		detailError = null;
		detailLoading = true;
		try {
			const query = new URLSearchParams({ well_name: result.well_name, zone: result.zone });
			const response = await getJson<{ profiles: Record<Curve, Point[]> }>(
				`/quick_pp/workspace/projects/${encodeURIComponent(projectId)}/batch_evaluation/${encodeURIComponent(id)}/profile?${query}`
			);
			if (generation === detailGeneration && !destroyed) detailProfiles = response.profiles;
		} catch (e) {
			if (generation === detailGeneration && !destroyed)
				detailError = e instanceof Error ? e.message : String(e);
		} finally {
			if (generation === detailGeneration && !destroyed) detailLoading = false;
		}
	}

	function makeRequest(): Request {
		const lp = workbench.lithoParams;
		const ts = workbench.tsParams;
		const pp = workbench.permParams;
		const sp = workbench.saturationParams;
		if (lp.model === 'vsh_bulk') {
			throw new Error('Bulk-shale evaluation is currently supported only in the single-well workflow.');
		}
		if (!['den', 'neu_den'].includes(lp.porosityMethod)) {
			throw new Error('Sonic and averaging porosity methods are currently supported only in the single-well workflow.');
		}
		if (lp.logCorrectionMode === 'hc' && lp.hcCorrectionMethod === 'invaded_zone_standard') {
			throw new Error(
				'Invaded-zone correction requires per-well mud-filtrate metadata and is not supported in batch evaluation.'
			);
		}
		if (sp.qvMethod === 'crossplot') {
			throw new Error(
				'Crossplot Qv calibration must be validated per well and is not supported in batch evaluation.'
			);
		}
		const corrected = lp.logCorrectionMode === 'hc';
		const common = {
			dry_sand_point: [lp.drySandNphi, lp.drySandRhob],
			dry_silt_point: [lp.drySiltNphi, lp.drySiltRhob],
			dry_clay_point: [lp.dryClayNphi, lp.dryClayRhob],
			fluid_point: [lp.fluidNphi, lp.fluidRhob],
			silt_line_angle: lp.siltLineAngle,
			gr_clean: lp.grClean,
			gr_clay: lp.grClay,
			enable_coal_flagging: lp.enableCoalFlagging,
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
			badhole_treatment: lp.badholeTreatment,
			badhole_rhob_method: lp.badholeRhobMethod,
			badhole_rhob_include_nphi: lp.badholeRhobIncludeNphi,
			badhole_nphi_scope: lp.badholeNphiScope ?? 'severe_only',
			badhole_nphi_method: lp.badholeNphiMethod ?? null,
			badhole_nphi_dcali_threshold: lp.badholeNphiDcaliThreshold ?? 3.5,
			badhole_nphi_max_threshold: lp.badholeNphiMaxThreshold ?? 0.45,
			badhole_use_env_corr_in_mild: lp.badholeUseEnvCorrInMild ?? true,
			use_qaqc_rhob_recon: false,
			use_hc_corrected: corrected,
			use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
			...carbonateParameters(lp),
			...workbench.qcInputFlags
		};
		return {
			well_names: [...wells],
			zones: [...zones],
			lithology: {
				...common,
				gamma_source: lp.gammaSource,
				gamma_curve: lp.gammaCurve,
				thorium_curve: lp.thoriumCurve,
				potassium_curve: lp.potassiumCurve,
				gamma_clean: lp.gammaClean,
				gamma_shale: lp.gammaShale,
				cgr_th_coefficient: lp.cgrThCoefficient,
				cgr_k_coefficient: lp.cgrKCoefficient,
				model: lp.model,
				minerals: [...lp.minerals],
				input_logs: lp.model === 'multi_mineral' ? [...lp.inputLogs] : undefined,
				porosity_method: lp.porosityMethod === 'den' ? 'density' : 'neutron_density'
			},
			porosity: { ...common, method: lp.porosityMethod, lithology_model: lp.model },
			permeability: {
				method: pp.method,
				lithology_model: lp.model,
				sat_basis: projectData.poroSatBasis,
				m: pp.m,
				A: pp.A,
				B: pp.autoB ? null : pp.B,
				C: pp.C,
				auto_B: pp.autoB,
				use_continuous_m: pp.useContinuousM,
				c_clay: pp.cClay,
				c_silt: pp.cSilt,
				s: pp.s,
				timur_a: pp.timurA,
				timur_b: pp.timurB,
				timur_c: pp.timurC,
				coates_a: pp.coatesA,
				coates_b: pp.coatesB,
				coates_c: pp.coatesC,
				tixier_c: pp.tixierC,
				mb_fluid: pp.mbFluid,
				mb_c: pp.mbC,
				mbm_c: pp.mbmC,
				swirr: pp.swirr,
				swirr_mode: pp.swirrMode,
				swirr_curve: pp.swirrMode === 'curve' ? (pp.swirrCurve || null) : null,
				swirr_fallback: pp.swirrFallback,
				swirr_basis: pp.swirrBasis,
				bvw_irr: pp.bvwIrr,
				enforce_swb_floor: pp.enforceSwbFloor,
				save_swirr_curve: pp.saveSwirrCurve,
				use_matrix_porosity: pp.useMatrixPorosity,
				perm_min: pp.clampPerm ? pp.permMin : null,
				perm_max: pp.clampPerm ? pp.permMax : null,
				use_thomas_stieber: ts.enabled && ts.useInPerm
			},
			saturation: {
				method: sp.method,
				rw_mode: sp.rwMode,
				meas_system: sp.measSystem,
				water_salinity: sp.waterSalinity,
				use_fluid_systems: sp.useFluidSystems ?? true,
				fluid_fallback_mode: sp.fluidFallbackMode ?? 'default',
				use_fpt_temp: sp.useFptTemp ?? true,
				rw: sp.rwPickett,
				a: sp.a,
				m: sp.m,
				n: sp.n,
				temp_gradient: sp.tempGradient,
				surface_temp: sp.surfaceTemp,
				b_method: sp.bMethod,
				qv_method: sp.qvMethod,
				cec_clay: sp.cecClay,
				rho_dry_clay: sp.rhoDryClay,
				rsh: sp.rsh,
				swb_mode: sp.swbMode,
				swb: sp.swb,
				rwb_mode: sp.rwbMode,
				rwb: sp.rwb,
				use_thomas_stieber: ts.enabled && ts.useInSaturation,
				use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
				...workbench.qcInputFlags
			},
			hc_correction:
				lp.logCorrectionMode === 'hc'
					? {
							...common,
							model: lp.model,
							water_point: [lp.fluidNphi, lp.fluidRhob],
							rho_water: lp.rhoWater,
							rho_hc: lp.rhoHc,
							hi_hc_override: lp.hcHiAuto === false ? lp.hiHc : null,
							hc_fluid_type: lp.hcFluidType ?? 'auto',
							mode: lp.hcFluidMode,
							use_apparent_elec_density: lp.hcUseApparentDensity,
							allow_md_as_tvd: lp.hcAssumeVerticalMd ?? true,
							use_fluid_systems: lp.hcUseFluidSystems ?? true,
							correction_method: lp.hcCorrectionMethod,
							shale_cutoff: lp.hcShaleCutoff ?? 0.5,
							lithology_coeff: lp.hcLithologyCoeff,
							temp_grad: lp.fluidTempGrad,
							surf_temp: lp.fluidSurfTemp,
							pres_grad: lp.fluidPresGrad,
							surf_pres: lp.fluidSurfPres,
							gas_gravity: lp.fluidGasGravity,
							oil_api: lp.fluidOilApi,
							gor: lp.fluidGor,
							salinity_ppm: lp.fluidSalinityPpm,
							buffer: lp.hcBuffer,
							flag_mode: lp.hcFlagMode,
							target_mode: 'bulk',
							vsh_tol: lp.hcVshTol
						}
					: null,
			den_correction: null,
			thomas_stieber: ts.enabled
				? {
						...common,
						use_existing_phit_vsh: true,
						dry_sand_poro: ts.drySandPoro,
						dry_shale_poro: ts.dryShalePoro,
						rsand: ts.rsand,
						rv_shale: ts.rvShale,
						rh_shale: ts.rhShale,
						theta: ts.theta
					}
				: null,
			parameter_snapshots: {
				'litho-poro': snapshotModuleParams('litho-poro').params,
				perm: snapshotModuleParams('perm').params,
				saturation: (() => {
					const p = { ...snapshotModuleParams('saturation').params };
					delete p.manualOverrides;
					return p;
				})()
			}
		};
	}

	async function preview() {
		if (!project || !wells.length || !zones.length) return;
		const projectId = project;
		releasePreview();
		const generation = detailGeneration;
		busy = true;
		error = null;
		message = null;
		results = [];
		selected = [];
		previewRequest = null;
		try {
			const request = makeRequest();
			const response = await postJson<{ preview_id: string; results: Result[] }>(
				`/quick_pp/workspace/projects/${encodeURIComponent(projectId)}/batch_evaluation/preview`,
				request
			);
			if (project !== projectId || destroyed || generation !== detailGeneration) {
				void deleteJson(
					`/quick_pp/workspace/projects/${encodeURIComponent(projectId)}/batch_evaluation/${encodeURIComponent(response.preview_id)}`
				).catch((err) => console.warn('Could not release batch preview:', err));
				return;
			}
			previewRequest = request;
			previewId = response.preview_id;
			results = response.results;
			selected = results
				.filter((r) => r.status === 'ready')
				.map((r) => key(r.well_name, r.zone));
			const first = results.find((r) => r.status === 'ready');
			if (first) void selectDetail(first);
		} catch (e) {
			if (project === projectId) error = e instanceof Error ? e.message : String(e);
		} finally {
			busy = false;
		}
	}

	async function apply() {
		if (!project || !previewRequest || !previewId || !selected.length) return;
		const projectId = project;
		busy = true;
		error = null;
		message = null;
		try {
			const fingerprints: Record<string, Record<string, string>> = {};
			for (const r of results) {
				if (
					r.status !== 'ready' ||
					!r.fingerprint ||
					!selected.includes(key(r.well_name, r.zone))
				)
					continue;
				fingerprints[r.well_name] ??= {};
				fingerprints[r.well_name][r.zone] = r.fingerprint;
			}
			const response = await postJson<{ results: Result[] }>(
				`/quick_pp/workspace/projects/${encodeURIComponent(projectId)}/batch_evaluation/apply`,
				{ preview_id: previewId, fingerprints }
			);
			if (
				response.results.some(
					(item) =>
						item.status === 'saved' ||
						item.error?.includes('Curves were saved') ||
						item.error?.includes('check saved data')
				)
			) {
				workbench.batchEvaluationAffectedProjects = [
					...new Set([...workbench.batchEvaluationAffectedProjects, projectId])
				];
			}
			if (project !== projectId) return;
			for (const item of response.results) {
				const idx = results.findIndex(
					(r) => r.well_name === item.well_name && r.zone === item.zone
				);
				if (idx >= 0) results[idx] = { ...results[idx], ...item };
			}
			selected = [];
			message =
				'Apply finished. Review each status. Existing reservoir summaries, field results and the active well view may be stale; reload or recompute them.';
			await projectData.refreshSummary(projectId);
		} catch (e) {
			if (project === projectId) error = e instanceof Error ? e.message : String(e);
		} finally {
			busy = false;
		}
	}
</script>

<PaneGroup
	direction="horizontal"
	autoSaveId="quick-pp-batch-evaluation-layout-v2"
	class="min-h-0 w-full flex-1"
>
	<Pane defaultSize={18} minSize={14} maxSize={40} class="h-full overflow-hidden">
		<div
			class="h-full overflow-auto bg-[var(--bg-surface)] p-3 text-xs text-[var(--text-primary)]"
		>
			<h2 class="text-base font-semibold">Multi-Well Evaluation</h2>
			<p class="mt-1 text-[var(--text-secondary)]">
				Repeat the current single-well lithology, porosity, permeability and saturation
				settings independently per well and zone. This is not a pooled calibration. Depth
				filters and brushed selections are not applied.
			</p>
			<div class="-mx-2 mt-2">
				<InputConditioningBar scope="multi-well" onchange={clearPreview} />
			</div>
			<div class="mt-3 grid gap-3">
				<fieldset class="rounded border border-[var(--border-hairline)] p-2">
					<legend class="font-semibold">Wells ({wells.length})</legend>
					<div class="mb-1 flex gap-2">
						<button
							type="button"
							class="underline"
							disabled={busy}
							onclick={() => {
								wells = projectData.wells.map((w) => w.name);
								clearPreview();
							}}>All</button
						>
						<button
							type="button"
							class="underline"
							disabled={busy}
							onclick={() => {
								wells = [];
								clearPreview();
							}}>None</button
						>
					</div>
					<div class="max-h-28 overflow-auto">
						{#each projectData.wells as well}
							<label class="mr-3 inline-flex gap-1"
								><input
									type="checkbox"
									disabled={busy}
									checked={wells.includes(well.name)}
									onchange={() => {
										wells = toggle(wells, well.name);
										clearPreview();
									}}
								/>{well.name}</label
							>
						{/each}
					</div>
				</fieldset>
				<fieldset class="rounded border border-[var(--border-hairline)] p-2">
					<legend class="font-semibold">Zones ({zones.length})</legend>
					<div class="max-h-28 overflow-auto">
						{#each projectData.allZones as zone}
							<label class="mr-3 inline-flex gap-1"
								><input
									type="checkbox"
									disabled={busy}
									checked={zones.includes(zone)}
									onchange={() => {
										zones = toggle(zones, zone);
										clearPreview();
									}}
								/>{zone}</label
							>
						{:else}
							<span>No zones available. Add formation tops or zone data first.</span>
						{/each}
					</div>
				</fieldset>
			</div>
			<div class="mt-3 rounded border border-[var(--border-hairline)] p-2">
				<strong>Parameter template{previewRequest ? ' (captured)' : ' (current)'}</strong>
				<p class="mt-1 text-[var(--text-secondary)]">
					Lithology: {String(
						previewRequest?.lithology.model ?? workbench.lithoParams.model
					)} · Porosity: {String(
						previewRequest?.porosity.method ?? workbench.lithoParams.porosityMethod
					)} · Saturation: {String(
						previewRequest?.saturation.method ?? workbench.saturationParams.method
					)} · Permeability: {String(
						previewRequest?.permeability.method ?? workbench.permParams.method
					)}
				</p>
				{#if (previewRequest?.permeability.swirr_mode ?? workbench.permParams.swirrMode) === 'buckles' && ['timur', 'tixier', 'coates', 'morris_biggs', 'morris_biggs_modified'].includes(String(previewRequest?.permeability.method ?? workbench.permParams.method))}
					<p class="mt-1 rounded bg-amber-50 px-2 py-1 text-[11px] text-amber-900">
						Note: Buckles Swirr applies a single shared BVW_irr ({Number(
							previewRequest?.permeability.bvw_irr ?? workbench.permParams.bvwIrr
						).toFixed(3)} v/v) across all selected wells — appropriate for a consistent rock quality/zone. For heterogeneous multi-facies fields, run per zone or use Multi-Well Rock Typing + PERM_TRANS.
					</p>
				{/if}
			</div>
			<details class="mt-2 rounded border border-[var(--border-hairline)] p-2">
				<summary class="cursor-pointer font-semibold">Full parameter snapshot</summary>
				<p class="my-1 text-[var(--text-secondary)]">
					Edit these settings in the single-well modules before previewing. The preview
					captures a fixed snapshot.
				</p>
				<pre class="max-h-44 overflow-auto">{JSON.stringify(
						previewRequest?.parameter_snapshots ?? {
							lithology: workbench.lithoParams,
							thomas_stieber: workbench.tsParams,
							permeability: workbench.permParams,
							saturation: workbench.saturationParams
						},
						null,
						2
					)}</pre>
			</details>
			<div class="mt-3 flex flex-wrap items-center gap-2">
				<button
					type="button"
					class="rounded bg-blue-600 px-3 py-1.5 font-semibold text-white disabled:opacity-40"
					disabled={busy ||
						projectData.isLoading ||
						wellData.isLoading ||
						!project ||
						!wells.length ||
						!zones.length}
					onclick={preview}
				>
					{busy ? 'Working…' : 'Preview evaluation'}
				</button>
				<button
					type="button"
					class="rounded border border-emerald-600 px-3 py-1.5 font-semibold text-emerald-700 disabled:opacity-40"
					disabled={busy || selected.length === 0}
					onclick={apply}
				>
					Apply selected ({selected.length})
				</button>
				<span class="text-[var(--text-secondary)]"
					>Apply saves checked previewed results without recalculation. Previews expire
					after 30 minutes.</span
				>
			</div>
			{#if error}<p role="alert" class="mt-2 text-red-700">{error}</p>{/if}
			{#if message}<p role="status" class="mt-2 text-amber-700">{message}</p>{/if}
		</div>
	</Pane>
	<PaneResizer
		class="w-[3px] cursor-col-resize bg-[var(--border-hairline)] hover:bg-[var(--accent-primary)]"
	/>
	<Pane defaultSize={52} minSize={25} class="h-full overflow-hidden">
		{#if detailProfiles && detail?.metrics && detail.rows}
			<BatchEvaluationPlot
				profiles={detailProfiles}
				cporePoints={detailProfiles.CPORE ?? []}
				metrics={detail.metrics}
				rows={detail.rows}
				well={detail.well_name}
				zone={detail.zone}
			/>
		{:else if detailLoading}
			<div class="p-4 text-xs" role="status">Loading full-resolution zone profile…</div>
		{:else if detailError}
			<div class="p-4 text-xs text-red-700" role="alert">
				{detailError}
				<button
					type="button"
					class="underline"
					onclick={() => detail && selectDetail(detail)}>Retry</button
				>
			</div>
		{:else}
			<div
				class="flex h-full items-center justify-center bg-[var(--bg-surface)] p-6 text-center text-xs text-[var(--text-secondary)]"
			>
				Preview an evaluation, then select a successful well / zone in the results grid to
				view its depth tracks.
			</div>
		{/if}
	</Pane>
	<PaneResizer
		class="w-[3px] cursor-col-resize bg-[var(--border-hairline)] hover:bg-[var(--accent-primary)]"
	/>
	<Pane defaultSize={30} minSize={16} class="h-full overflow-hidden">
		<div
			class="flex h-full min-h-0 flex-col bg-[var(--bg-surface)] text-xs text-[var(--text-primary)]"
		>
			<div class="flex shrink-0 gap-2 border-b border-[var(--border-hairline)] p-2">
				<button
					type="button"
					class:font-bold={gridTab === 'changes'}
					aria-pressed={gridTab === 'changes'}
					onclick={() => (gridTab = 'changes')}>Evaluation changes</button
				>
				<button
					type="button"
					class:font-bold={gridTab === 'summary'}
					aria-pressed={gridTab === 'summary'}
					onclick={() => (gridTab = 'summary')}>Reservoir summary</button
				>
			</div>
			{#if gridTab === 'changes'}
				<p class="shrink-0 p-2 text-[var(--text-secondary)]">
					Paired valid samples: median differences (Δ), or median after/before ratio (PERM
					×). Select a successful row to view tracks; check rows to apply. Hover a cell
					for coverage.
				</p>
				{#if results.length}
					<div class="min-h-0 flex-1 overflow-auto">
						<table class="w-full border-collapse text-left">
							<thead
								><tr class="border-b border-[var(--border-hairline)]">
									<th class="p-1">Apply</th><th class="p-1">Well / zone</th><th
										class="p-1">Status</th
									>
									{#each curves as curve}<th class="p-1"
											>{curve} {curve === 'PERM' ? '×' : 'Δ'}</th
										>{/each}
									<th class="p-1" title="Core Porosity (CPORE) RMSE Before → After">CPORE RMSE</th>
								</tr></thead
							>
							<tbody>
								{#each results as r}
									{@const basisKey = projectData.poroSatBasis === 'effective' ? 'phie' : 'phit'}
									{@const cp = r.core_parity?.[basisKey] ?? r.core_parity?.phit ?? r.core_parity?.phie}
									<tr
										class="border-b border-[var(--border-hairline)] {detailKey ===
										key(r.well_name, r.zone)
											? 'bg-blue-50'
											: ''}"
									>
										<td class="p-1"
											><input
												aria-label={`Apply ${r.well_name} ${r.zone}`}
												type="checkbox"
												disabled={r.status !== 'ready' || busy}
												checked={selected.includes(
													key(r.well_name, r.zone)
												)}
												onchange={() =>
													(selected = toggle(
														selected,
														key(r.well_name, r.zone)
													))}
											/></td
										>
										<td class="p-1"
											><button
												type="button"
												class="underline"
												disabled={!r.metrics}
												aria-pressed={detailKey ===
													key(r.well_name, r.zone)}
												onclick={() => selectDetail(r)}
												>{r.well_name} / {r.zone}</button
											></td
										>
										<td class="p-1">
											{#if r.error}
												<details>
													<summary class="cursor-pointer text-red-700"
														>{r.status}</summary
													>
													<span class="block min-w-36">{r.error}</span>
												</details>
											{:else}
												{r.status}
											{/if}
										</td>
										{#each curves as curve}
											{@const metric = r.metrics?.[curve]}
											{@const value =
												curve === 'PERM' ? metric?.ratio : metric?.delta}
											<td
												class="p-1 {value == null
													? ''
													: (curve === 'PERM' ? value >= 1 : value >= 0)
														? 'bg-blue-50 text-blue-800'
														: 'bg-amber-50 text-amber-800'}"
												title={`Paired: ${metric?.paired ?? 0}; preview valid: ${metric?.valid ?? 0}; zone rows: ${r.rows ?? 0}; paired median: ${format(metric?.before)} → ${format(metric?.after)}; all-valid preview median: ${format(metric?.after_all)}`}
											>
												{format(value)}
											</td>
										{/each}
										<td
											class="mono-num p-1 whitespace-nowrap {cp?.rmse_delta == null
												? 'text-[var(--text-muted)]'
												: cp.rmse_delta <= -0.002
													? 'bg-emerald-50 font-semibold text-emerald-800'
													: cp.rmse_delta >= 0.002
														? 'bg-red-50 font-semibold text-red-800'
														: 'text-[var(--text-primary)]'}"
											title={cp
												? `CPORE parity (n=${cp.count}): RMSE ${format(cp.before?.rmse)} → ${format(cp.after?.rmse)} | Bias ${format(cp.before?.bias)} → ${format(cp.after?.bias)} | CCC ${format(cp.before?.ccc)} → ${format(cp.after?.ccc)}`
												: 'No overlapping CPORE plugs in this zone'}
										>
											{#if cp?.after?.rmse != null}
												{cp.after.rmse.toFixed(3)}{#if cp.rmse_delta != null} ({cp.rmse_delta >= 0 ? '+' : ''}{cp.rmse_delta.toFixed(3)}){/if}
											{:else}
												—
											{/if}
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{:else}
					<p class="p-2 text-[var(--text-secondary)]">No preview results yet.</p>
				{/if}
			{:else}
				<p class="shrink-0 p-2 text-[var(--text-secondary)]">
					In-session summary for active well {workbench.wellId ?? '—'}, calculated in the
					single-well Reservoir Summary module. It is not a batch preview and may be stale
					after curve changes.
				</p>
				{#if summaryAvailable && wellData.zonalSummary.length}
					<div class="min-h-0 flex-1">
						<CompactDataGrid
							columns={summaryColumns}
							rows={wellData.zonalSummary}
							navigationMode="none"
						/>
					</div>
				{:else}
					<p class="p-2 text-[var(--text-secondary)]">
						No in-session summary for this well. Run Reservoir Summary in the
						single-well workspace.
					</p>
				{/if}
			{/if}
		</div>
	</Pane>
</PaneGroup>
