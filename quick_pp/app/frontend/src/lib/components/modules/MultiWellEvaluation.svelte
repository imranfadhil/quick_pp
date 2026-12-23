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
	import type {
		LithoEndpointParams,
		PermModelParams,
		SaturationModelParams,
		SingleWellStep
	} from '$lib/state/workbench.svelte';

	const LITHO_MODELS: Array<{
		value: LithoEndpointParams['model'];
		label: string;
		supported: boolean;
	}> = [
		{ value: 'vsh_gr', label: 'Vsh (Gamma Ray)', supported: true },
		{ value: 'vsh_nd', label: 'Vsh (Neutron-Density)', supported: true },
		{ value: 'sand_shale', label: 'Sand-Shale', supported: true },
		{ value: 'ssc', label: 'Sand-Silt-Clay (SSC)', supported: true },
		{ value: 'carbonate', label: 'Carbonate', supported: true },
		{ value: 'multi_mineral', label: 'Multi-Mineral', supported: true },
		{ value: 'vsh_bulk', label: 'Bulk Shale (single-well only)', supported: false }
	];

	const POROSITY_METHODS: Array<{
		value: LithoEndpointParams['porosityMethod'];
		label: string;
		supported: boolean;
	}> = [
		{ value: 'den', label: 'Density (den)', supported: true },
		{ value: 'neu_den', label: 'Neutron-Density (neu_den)', supported: true },
		{ value: 'sonic_wyllie', label: 'Sonic Wyllie (single-well only)', supported: false },
		{
			value: 'sonic_hunt_raymer',
			label: 'Sonic Hunt-Raymer (single-well only)',
			supported: false
		},
		{ value: 'avg_weighted', label: 'Weighted Avg (single-well only)', supported: false },
		{ value: 'avg_arithmetic', label: 'Arithmetic Avg (single-well only)', supported: false },
		{ value: 'avg_gaymard', label: 'Gaymard Avg (single-well only)', supported: false }
	];

	const SATURATION_METHODS: Array<{
		value: SaturationModelParams['method'];
		label: string;
	}> = [
		{ value: 'dual_water', label: 'Dual Water' },
		{ value: 'waxman_smits', label: 'Waxman-Smits' },
		{ value: 'archie', label: 'Archie' },
		{ value: 'simandoux', label: 'Simandoux' },
		{ value: 'indonesian', label: 'Indonesian' }
	];

	const PERM_METHODS: Array<{ value: PermModelParams['method']; label: string }> = [
		{ value: 'choo', label: 'Choo' },
		{ value: 'timur', label: 'Timur' },
		{ value: 'tixier', label: 'Tixier' },
		{ value: 'coates', label: 'Coates' },
		{ value: 'morris_biggs', label: 'Morris-Biggs' },
		{ value: 'morris_biggs_modified', label: 'Morris-Biggs (Modified)' },
		{ value: 'kozeny_carman', label: 'Kozeny-Carman' }
	];

	function openSingleWellModule(step: SingleWellStep) {
		workbench.scope = 'single-well';
		workbench.singleWellStep = step;
	}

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
	type PermParityEntry = {
		count: number;
		before: { log10_rmse?: number | null; bias?: number | null; factor_error?: number | null };
		after: { log10_rmse?: number | null; bias?: number | null; factor_error?: number | null };
	};
	type PhysicsQc = {
		status: 'pass' | 'warn' | 'fail';
		issues: string[];
		curves: Record<string, { valid_pct: number; oob_pct: number; clamped_pct: number }>;
		phie_gt_phit: number;
		swe_lt_swt: number;
		flags: { coal_rows: number; badhole_rows: number; tight_rows: number };
	};
	type ProfileFlags = {
		coal?: number[];
		badhole?: number[];
		tight?: number[];
	};
	type StageFlags = {
		litho_poro: boolean;
		saturation: boolean;
		permeability: boolean;
	};
	type ZoneOverrideDraft = {
		gr_clean?: string;
		gr_clay?: string;
		rw?: string;
		a?: string;
		m?: string;
		n?: string;
		bvw_irr?: string;
	};
	type SavedTemplate = {
		param_set_id: number;
		name: string;
		version: number;
		comment?: string | null;
		ts_utc?: string | null;
		payload: {
			stages?: StageFlags;
			litho?: { model?: string; porosityMethod?: string; grClean?: number; grClay?: number; logCorrectionMode?: string };
			saturation?: { method?: string; a?: number; m?: number; n?: number; rwMode?: string; rwPickett?: number; qvMethod?: string };
			permeability?: { method?: string; swirrMode?: string; bvwIrr?: number };
			thomasStieberEnabled?: boolean;
			zoneOverrides?: Record<string, ZoneOverrideDraft>;
		};
	};
	type AvailabilityCell = { available: boolean; rows: number; has_core: boolean };
	type JobResponse = {
		preview_id: string;
		status: 'running' | 'completed' | 'cancelled' | 'failed';
		total: number;
		completed: number;
		current_well?: string | null;
		current_zone?: string | null;
		cancel_requested?: boolean;
		error?: string | null;
		results: Result[];
		warnings?: string[];
	};
	type TsAutoPicked = {
		dry_sand_poro?: number | null;
		dry_shale_poro?: number | null;
		rh_shale?: number | null;
		rv_shale?: number | null;
		theta?: number | null;
		sand_inherited?: boolean;
		shale_inherited?: boolean;
		rh_inherited?: boolean;
	};
	type Result = {
		well_name: string;
		zone: string;
		status: 'ready' | 'error' | 'saved';
		error?: string;
		warning?: string;
		rows?: number;
		fingerprint?: string;
		has_zone_override?: boolean;
		ts_auto_picked?: TsAutoPicked | null;
		qc?: PhysicsQc | null;
		metrics?: Partial<Record<Curve, Metric>>;
		core_parity?: {
			phit?: PoroParityEntry;
			phie?: PoroParityEntry;
			perm?: PermParityEntry;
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
		stages: StageFlags;
		zone_overrides: Record<string, Record<string, Record<string, unknown>>>;
		template_name: string | null;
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
	let detailProfiles = $state<(Record<Curve, Point[]> & { PHIE?: Point[]; SWE?: Point[]; CPORE?: Array<{ DEPTH: number; value: number }>; CPERM?: Array<{ DEPTH: number; value: number }> }) | null>(null);
	let detailFlags = $state<ProfileFlags | null>(null);
	let detailLoading = $state(false);
	let detailError = $state<string | null>(null);
	let detailGeneration = 0;
	let destroyed = false;
	let busy = $state(false);
	let error = $state<string | null>(null);
	let message = $state<string | null>(null);
	let detailKey = $state<string | null>(null);
	let gridTab = $state<'changes' | 'summary'>('changes');
	let evalViewMode = $state<'summary_qc' | 'delta' | 'core'>('delta');
	let resultFilter = $state<'all' | 'pass' | 'warn' | 'fail' | 'error' | 'cored'>('all');
	let stages = $state<StageFlags>({ litho_poro: true, saturation: true, permeability: true });
	let tsAutoPickZonal = $state(true);
	let zoneOverrideDrafts = $state<Record<string, ZoneOverrideDraft>>({});
	let templates = $state<SavedTemplate[]>([]);
	let selectedTemplateName = $state<string>('');
	let newTemplateName = $state<string>('');
	let templateBusy = $state(false);
	let availabilityMatrix = $state<Record<string, Record<string, AvailabilityCell>>>({});
	let availabilityLoading = $state(false);
	let jobStatus = $state<'idle' | 'running' | 'completed' | 'cancelled' | 'failed'>('idle');
	let jobCompleted = $state(0);
	let jobTotal = $state(0);
	let jobCurrent = $state<string | null>(null);
	let jobWarnings = $state<string[]>([]);
	let pollTimer: ReturnType<typeof setTimeout> | null = null;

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
				templates = [];
				selectedTemplateName = '';
				availabilityMatrix = {};
				zoneOverrideDrafts = {};
				jobStatus = 'idle';
				jobWarnings = [];
			});
		}
		if (id && String(summaryId) === id && initializedProject !== id) {
			untrack(() => {
				wells = [...available];
				initializedProject = id;
				void loadTemplates(id);
			});
		}
	});

	const key = (well: string, zone: string) => JSON.stringify([well, zone]);
	const format = (v: number | null | undefined) =>
		v == null || !Number.isFinite(v) ? '—' : Number(v.toPrecision(4)).toString();
	let detail = $derived(results.find((r) => key(r.well_name, r.zone) === detailKey));
	let batchBlockers = $derived.by((): Array<{ message: string; step: SingleWellStep; label: string }> => {
		const list: Array<{ message: string; step: SingleWellStep; label: string }> = [];
		const lp = workbench.lithoParams;
		const sp = workbench.saturationParams;
		if (!stages.litho_poro && !stages.saturation && !stages.permeability) {
			list.push({
				message: 'Enable at least one evaluation stage (Litho & Poro, Saturation, or Permeability).',
				step: 'litho-poro',
				label: 'Litho & Poro'
			});
		}
		if (stages.litho_poro && lp.model === 'vsh_bulk') {
			list.push({
				message: 'Bulk-shale evaluation (vsh_bulk) is currently single-well only.',
				step: 'litho-poro',
				label: 'Litho & Poro'
			});
		}
		if (stages.litho_poro && !['den', 'neu_den'].includes(lp.porosityMethod)) {
			list.push({
				message: `Porosity method "${lp.porosityMethod}" is currently single-well only. Select den or neu_den.`,
				step: 'litho-poro',
				label: 'Litho & Poro'
			});
		}
		if (stages.litho_poro && lp.logCorrectionMode === 'hc' && lp.hcCorrectionMethod === 'invaded_zone_standard') {
			list.push({
				message:
					'Invaded-zone HC correction requires per-well mud-filtrate metadata and is not supported in batch evaluation.',
				step: 'litho-poro',
				label: 'Litho & Poro'
			});
		}
		if (stages.saturation && sp.qvMethod === 'crossplot') {
			list.push({
				message:
					'Crossplot Qv calibration must be validated per well and is not supported in batch evaluation.',
				step: 'saturation',
				label: 'Saturation'
			});
		}
		return list;
	});

	let activeOverrideCount = $derived(Object.keys(buildZoneOverridesPayload()).length);

	function parseOptionalNumber(raw: string | undefined): number | undefined {
		if (raw == null) return undefined;
		const trimmed = String(raw).trim();
		if (!trimmed) return undefined;
		const num = Number(trimmed);
		return Number.isFinite(num) ? num : undefined;
	}

	function buildZoneOverridesPayload(): Record<string, Record<string, Record<string, unknown>>> {
		const out: Record<string, Record<string, Record<string, unknown>>> = {};
		for (const zone of zones) {
			const draft = zoneOverrideDrafts[zone];
			if (!draft) continue;
			const zoneEntry: Record<string, Record<string, unknown>> = {};
			const grClean = parseOptionalNumber(draft.gr_clean);
			const grClay = parseOptionalNumber(draft.gr_clay);
			if (grClean !== undefined || grClay !== undefined) {
				zoneEntry.lithology = {};
				zoneEntry.porosity = {};
				if (grClean !== undefined) {
					zoneEntry.lithology.gr_clean = grClean;
					zoneEntry.porosity.gr_clean = grClean;
				}
				if (grClay !== undefined) {
					zoneEntry.lithology.gr_clay = grClay;
					zoneEntry.porosity.gr_clay = grClay;
				}
			}
			const rw = parseOptionalNumber(draft.rw);
			const a = parseOptionalNumber(draft.a);
			const m = parseOptionalNumber(draft.m);
			const n = parseOptionalNumber(draft.n);
			if (rw !== undefined || a !== undefined || m !== undefined || n !== undefined) {
				zoneEntry.saturation = {};
				if (rw !== undefined) zoneEntry.saturation.rw = rw;
				if (a !== undefined) zoneEntry.saturation.a = a;
				if (m !== undefined) zoneEntry.saturation.m = m;
				if (n !== undefined) zoneEntry.saturation.n = n;
			}
			const bvwIrr = parseOptionalNumber(draft.bvw_irr);
			if (bvwIrr !== undefined) {
				zoneEntry.permeability = { bvw_irr: bvwIrr, swirr_mode: 'buckles' };
			}
			if (Object.keys(zoneEntry).length > 0) {
				out[zone] = zoneEntry;
			}
		}
		return out;
	}

	function updateZoneOverride(zone: string, field: keyof ZoneOverrideDraft, value: string) {
		zoneOverrideDrafts[zone] = { ...(zoneOverrideDrafts[zone] ?? {}), [field]: value };
		clearPreview();
	}

	function clearZoneOverride(zone: string) {
		const next = { ...zoneOverrideDrafts };
		delete next[zone];
		zoneOverrideDrafts = next;
		clearPreview();
	}

	async function loadTemplates(projectId: string) {
		try {
			const res = await getJson<{ templates: SavedTemplate[] }>(
				`/api/v1/projects/${encodeURIComponent(projectId)}/batch-evaluation/templates`
			);
			if (project === projectId) templates = res.templates ?? [];
		} catch (err) {
			console.warn('Could not load batch templates:', err);
		}
	}

	function applyTemplateByName(name: string) {
		selectedTemplateName = name;
		const tpl = templates.find((t) => t.name === name);
		if (!tpl?.payload) return;
		const p = tpl.payload;
		if (p.stages) stages = { ...p.stages };
		if (p.litho?.model) {
			workbench.lithoParams.model = p.litho.model as LithoEndpointParams['model'];
		}
		if (p.litho?.porosityMethod) {
			workbench.lithoParams.porosityMethod = p.litho
				.porosityMethod as LithoEndpointParams['porosityMethod'];
		}
		if (typeof p.litho?.grClean === 'number') workbench.lithoParams.grClean = p.litho.grClean;
		if (typeof p.litho?.grClay === 'number') workbench.lithoParams.grClay = p.litho.grClay;
		if (p.litho?.logCorrectionMode === 'hc' || p.litho?.logCorrectionMode === 'none') {
			workbench.lithoParams.logCorrectionMode = p.litho.logCorrectionMode;
		}
		if (p.saturation?.method) {
			workbench.saturationParams.method = p.saturation
				.method as SaturationModelParams['method'];
		}
		if (typeof p.saturation?.a === 'number') workbench.saturationParams.a = p.saturation.a;
		if (typeof p.saturation?.m === 'number') workbench.saturationParams.m = p.saturation.m;
		if (typeof p.saturation?.n === 'number') workbench.saturationParams.n = p.saturation.n;
		if (typeof p.saturation?.rwPickett === 'number') {
			workbench.saturationParams.rwPickett = p.saturation.rwPickett;
		}
		if (p.permeability?.method) {
			workbench.permParams.method = p.permeability.method as PermModelParams['method'];
		}
		if (typeof p.permeability?.bvwIrr === 'number') {
			workbench.permParams.bvwIrr = p.permeability.bvwIrr;
		}
		if (typeof p.thomasStieberEnabled === 'boolean') {
			workbench.tsParams.enabled = p.thomasStieberEnabled;
		}
		if (p.zoneOverrides && typeof p.zoneOverrides === 'object') {
			zoneOverrideDrafts = { ...p.zoneOverrides };
		}
		clearPreview();
		message = `Loaded template "${tpl.name}" (v${tpl.version}).`;
	}

	async function saveCurrentTemplate() {
		if (!project) return;
		const name = newTemplateName.trim();
		if (!name) return;
		templateBusy = true;
		error = null;
		try {
			await postJson<{ template: SavedTemplate }>(
				`/api/v1/projects/${encodeURIComponent(project)}/batch-evaluation/templates`,
				{
					name,
					comment: `Saved from Multi-Well Evaluation`,
					payload: {
						stages: { ...stages },
						litho: {
							model: workbench.lithoParams.model,
							porosityMethod: workbench.lithoParams.porosityMethod,
							grClean: workbench.lithoParams.grClean,
							grClay: workbench.lithoParams.grClay,
							logCorrectionMode: workbench.lithoParams.logCorrectionMode
						},
						saturation: {
							method: workbench.saturationParams.method,
							a: workbench.saturationParams.a,
							m: workbench.saturationParams.m,
							n: workbench.saturationParams.n,
							rwMode: workbench.saturationParams.rwMode,
							rwPickett: workbench.saturationParams.rwPickett,
							qvMethod: workbench.saturationParams.qvMethod
						},
						permeability: {
							method: workbench.permParams.method,
							swirrMode: workbench.permParams.swirrMode,
							bvwIrr: workbench.permParams.bvwIrr
						},
						thomasStieberEnabled: workbench.tsParams.enabled,
						zoneOverrides: { ...zoneOverrideDrafts }
					}
				}
			);
			selectedTemplateName = name;
			newTemplateName = '';
			await loadTemplates(project);
			message = `Saved template "${name}".`;
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			templateBusy = false;
		}
	}

	async function refreshAvailability() {
		if (!project || !wells.length || !zones.length) {
			availabilityMatrix = {};
			return;
		}
		availabilityLoading = true;
		try {
			const params = new URLSearchParams();
			for (const w of wells) params.append('well_names', w);
			for (const z of zones) params.append('zones', z);
			const res = await getJson<{
				matrix: Record<string, Record<string, AvailabilityCell>>;
			}>(
				`/api/v1/projects/${encodeURIComponent(project)}/batch-evaluation/availability?${params}`
			);
			availabilityMatrix = res.matrix ?? {};
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			availabilityLoading = false;
		}
	}

	function exportResultsCsv() {
		if (!results.length) return;
		const headers = [
			'well_name',
			'zone',
			'status',
			'qc_status',
			'qc_issues',
			'rows',
			'has_zone_override',
			'VCLAY_med',
			'PHIT_med',
			'PERM_med',
			'SWT_med',
			'VCLAY_delta',
			'PHIT_delta',
			'PERM_ratio',
			'SWT_delta',
			'CPORE_rmse_before',
			'CPORE_rmse_after',
			'CPORE_rmse_delta',
			'CPERM_log10_rmse_after',
			'warning',
			'error'
		];
		const esc = (v: unknown) => {
			const s = v == null ? '' : String(v);
			return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
		};
		const basisKey = projectData.poroSatBasis === 'effective' ? 'phie' : 'phit';
		const lines = [headers.join(',')];
		for (const r of results) {
			const cp = r.core_parity?.[basisKey] ?? r.core_parity?.phit ?? r.core_parity?.phie;
			const ck = r.core_parity?.perm;
			lines.push(
				[
					r.well_name,
					r.zone,
					r.status,
					r.qc?.status ?? '',
					(r.qc?.issues ?? []).join('; '),
					r.rows ?? '',
					r.has_zone_override ? 'true' : 'false',
					r.metrics?.VCLAY?.after_all ?? '',
					r.metrics?.PHIT?.after_all ?? '',
					r.metrics?.PERM?.after_all ?? '',
					r.metrics?.SWT?.after_all ?? '',
					r.metrics?.VCLAY?.delta ?? '',
					r.metrics?.PHIT?.delta ?? '',
					r.metrics?.PERM?.ratio ?? '',
					r.metrics?.SWT?.delta ?? '',
					cp?.before?.rmse ?? '',
					cp?.after?.rmse ?? '',
					cp?.rmse_delta ?? '',
					ck?.after?.log10_rmse ?? '',
					r.warning ?? '',
					r.error ?? ''
				]
					.map(esc)
					.join(',')
			);
		}
		const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		a.download = `batch_evaluation_${project ?? 'project'}.csv`;
		a.click();
		URL.revokeObjectURL(url);
	}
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

	function stopPolling() {
		if (pollTimer != null) {
			clearTimeout(pollTimer);
			pollTimer = null;
		}
	}

	let kpiCounts = $derived.by(() => {
		let ready = 0;
		let saved = 0;
		let errors = 0;
		let pass = 0;
		let warn = 0;
		let fail = 0;
		let cored = 0;
		let anyPaired = false;
		for (const r of results) {
			if (r.status === 'ready') ready++;
			else if (r.status === 'saved') saved++;
			else if (r.status === 'error') errors++;
			if (r.qc?.status === 'pass') pass++;
			else if (r.qc?.status === 'warn') warn++;
			else if (r.qc?.status === 'fail') fail++;
			if (r.core_parity?.phit || r.core_parity?.phie || r.core_parity?.perm) cored++;
			if (r.metrics && Object.values(r.metrics).some((m) => (m?.paired ?? 0) > 0)) {
				anyPaired = true;
			}
		}
		return { ready, saved, errors, pass, warn, fail, cored, anyPaired };
	});

	let groupedErrors = $derived.by(() => {
		const map = new Map<string, number>();
		for (const r of results) {
			if (r.status !== 'error') continue;
			const msg = (r.error ?? 'Unknown error').split('\n')[0].trim();
			map.set(msg, (map.get(msg) ?? 0) + 1);
		}
		return [...map.entries()].sort((a, b) => b[1] - a[1]);
	});

	let filteredResults = $derived.by(() => {
		return results.filter((r) => {
			if (resultFilter === 'all') return true;
			if (resultFilter === 'error') return r.status === 'error';
			if (resultFilter === 'cored') {
				return Boolean(r.core_parity?.phit || r.core_parity?.phie || r.core_parity?.perm);
			}
			return r.qc?.status === resultFilter;
		});
	});

	function selectSafeReadyRows() {
		selected = results
			.filter((r) => r.status === 'ready' && r.qc?.status !== 'fail')
			.map((r) => key(r.well_name, r.zone));
	}

	function releasePreview() {
		stopPolling();
		detailGeneration++;
		detailProfiles = null;
		detailFlags = null;
		detailError = null;
		detailLoading = false;
		jobStatus = 'idle';
		jobCompleted = 0;
		jobTotal = 0;
		jobCurrent = null;
		jobWarnings = [];
		const id = previewId;
		const projectId = project;
		previewId = null;
		if (id && projectId) {
			void deleteJson(
				`/api/v1/projects/${encodeURIComponent(projectId)}/batch-evaluation/jobs/${encodeURIComponent(id)}`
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
		detailFlags = null;
		detailError = null;
		detailLoading = true;
		try {
			const query = new URLSearchParams({ well_name: result.well_name, zone: result.zone });
			const response = await getJson<{ profiles: Record<Curve, Point[]>; flags?: ProfileFlags }>(
				`/api/v1/projects/${encodeURIComponent(projectId)}/batch-evaluation/jobs/${encodeURIComponent(id)}/profile?${query}`
			);
			if (generation === detailGeneration && !destroyed) {
				detailProfiles = response.profiles;
				detailFlags = response.flags ?? null;
			}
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
						auto_pick_zonal: tsAutoPickZonal,
						dry_sand_poro: ts.drySandPoro,
						dry_shale_poro: ts.dryShalePoro,
						rsand: ts.rsand,
						rv_shale: ts.rvShale,
						rh_shale: ts.rhShale,
						theta: ts.theta
					}
				: null,
			stages: { ...stages },
			zone_overrides: buildZoneOverridesPayload(),
			template_name: selectedTemplateName || null,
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

	async function pollJob(projectId: string, id: string, generation: number, attempt: number = 0) {
		if (destroyed || project !== projectId || previewId !== id || generation !== detailGeneration) {
			return;
		}
		try {
			const job = await getJson<JobResponse>(
				`/api/v1/projects/${encodeURIComponent(projectId)}/batch-evaluation/jobs/${encodeURIComponent(id)}`
			);
			if (destroyed || project !== projectId || previewId !== id || generation !== detailGeneration) {
				return;
			}
			jobStatus = job.status;
			jobCompleted = job.completed;
			jobTotal = job.total;
			jobCurrent =
				job.current_well && job.current_zone
					? `${job.current_well} / ${job.current_zone}`
					: null;
			jobWarnings = job.warnings ?? [];
			results = job.results;
			if (job.status === 'running') {
				const baseDelay = Math.min(4000, Math.round(800 * Math.pow(1.35, Math.min(attempt, 8))));
				const nextDelay =
					typeof document !== 'undefined' && document.visibilityState === 'hidden'
						? Math.max(baseDelay, 5000)
						: baseDelay;
				pollTimer = setTimeout(() => void pollJob(projectId, id, generation, attempt + 1), nextDelay);
				return;
			}
			busy = false;
			selectSafeReadyRows();
			const hasPaired = results.some(
				(r) => r.metrics && Object.values(r.metrics).some((m) => (m?.paired ?? 0) > 0)
			);
			evalViewMode = hasPaired ? 'delta' : 'summary_qc';
			const first = results.find((r) => r.status === 'ready');
			if (first && !detailKey) void selectDetail(first);
			if (job.status === 'cancelled') {
				message = `Preview cancelled (${job.completed} / ${job.total} completed).`;
			} else if (job.status === 'failed') {
				error = job.error ?? 'Batch preview job failed.';
			}
		} catch (e) {
			busy = false;
			if (project === projectId) error = e instanceof Error ? e.message : String(e);
		}
	}

	async function cancelPreview() {
		if (!project || !previewId || jobStatus !== 'running') return;
		try {
			await postJson<JobResponse>(
				`/api/v1/projects/${encodeURIComponent(project)}/batch-evaluation/jobs/${encodeURIComponent(previewId)}/cancel`,
				{}
			);
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		}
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
		jobStatus = 'running';
		jobCompleted = 0;
		jobTotal = wells.length * zones.length;
		jobCurrent = null;
		jobWarnings = [];
		try {
			const request = makeRequest();
			const response = await postJson<JobResponse>(
				`/api/v1/projects/${encodeURIComponent(projectId)}/batch-evaluation/preview`,
				request
			);
			if (project !== projectId || destroyed || generation !== detailGeneration) {
				void deleteJson(
					`/api/v1/projects/${encodeURIComponent(projectId)}/batch-evaluation/jobs/${encodeURIComponent(response.preview_id)}`
				).catch((err) => console.warn('Could not release batch preview:', err));
				return;
			}
			previewRequest = request;
			previewId = response.preview_id;
			results = response.results ?? [];
			jobStatus = response.status;
			jobCompleted = response.completed;
			jobTotal = response.total;
			jobWarnings = response.warnings ?? [];
			if (response.status === 'running') {
				void pollJob(projectId, response.preview_id, generation);
				return;
			}
			busy = false;
			selected = results
				.filter((r) => r.status === 'ready')
				.map((r) => key(r.well_name, r.zone));
			const first = results.find((r) => r.status === 'ready');
			if (first) void selectDetail(first);
		} catch (e) {
			busy = false;
			jobStatus = 'failed';
			if (project === projectId) error = e instanceof Error ? e.message : String(e);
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
			const response = await postJson<{ results: Result[]; calc_run_id?: string | null }>(
				`/api/v1/projects/${encodeURIComponent(projectId)}/batch-evaluation/apply`,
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
			message = response.calc_run_id
				? `Apply finished (CalcRun ${response.calc_run_id.slice(0, 8)}). Existing reservoir summaries and the active well view may be stale; reload or recompute them.`
				: 'Apply finished. Review each status. Existing reservoir summaries, field results and the active well view may be stale; reload or recompute them.';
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
			<h2 class="text-base font-semibold">Batch Interpretation &amp; QC</h2>
			<p class="mt-1 text-[var(--text-secondary)]">
				Run consistent single-well models across selected wells and zones. Physics QC runs
				on every result; comparison against prior curves or core plugs is shown when
				available.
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
					{#if projectData.allZones.length > 0}
						<div class="mb-1 flex gap-2">
							<button
								type="button"
								class="underline"
								disabled={busy}
								onclick={() => {
									zones = [...projectData.allZones];
									clearPreview();
								}}>All</button
							>
							<button
								type="button"
								class="underline"
								disabled={busy}
								onclick={() => {
									zones = [];
									clearPreview();
								}}>None</button
							>
						</div>
					{/if}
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
			<fieldset class="mt-3 rounded border border-[var(--border-hairline)] p-2">
				<legend class="font-semibold">
					Parameter templates
				</legend>
				<div class="grid gap-1.5">
					<div class="flex items-center gap-1.5">
						<label for="mw-template-select" class="sr-only">Load saved template</label>
						<select
							id="mw-template-select"
							disabled={busy || templateBusy || templates.length === 0}
							class="min-w-0 flex-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
							value={selectedTemplateName}
							onchange={(e) => applyTemplateByName(e.currentTarget.value)}
						>
							<option value="">
								{templates.length ? 'Load saved template…' : 'No saved templates yet'}
							</option>
							{#each templates as tpl}
								<option value={tpl.name}>{tpl.name} (v{tpl.version})</option>
							{/each}
						</select>
					</div>
					<div class="flex items-center gap-1.5">
						<label for="mw-template-name" class="sr-only">Template name</label>
						<input
							id="mw-template-name"
							type="text"
							placeholder="Save current as…"
							disabled={busy || templateBusy || !project}
							bind:value={newTemplateName}
							class="min-w-0 flex-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
						/>
						<button
							type="button"
							disabled={busy || templateBusy || !project || !newTemplateName.trim()}
							onclick={saveCurrentTemplate}
							class="shrink-0 rounded border border-[var(--border-hairline)] px-2 py-1 text-[11px] font-medium hover:bg-black/5 disabled:opacity-40"
						>
							{templateBusy ? 'Saving…' : 'Save'}
						</button>
					</div>
				</div>
			</fieldset>
			<fieldset class="mt-3 rounded border border-[var(--border-hairline)] p-2">
				<legend class="font-semibold">
					Model configuration{previewRequest ? ' (preview captured)' : ''}
				</legend>
				<p class="mb-2 text-[11px] text-[var(--text-secondary)]">
					Synced with the single-well template. Changing a model or stage clears any active preview.
				</p>
				<div class="mb-2 border-b border-[var(--border-hairline)] pb-2">
					<span class="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
						Stages to evaluate
					</span>
					<div class="flex flex-wrap gap-x-3 gap-y-1">
						<label class="inline-flex items-center gap-1">
							<input
								type="checkbox"
								disabled={busy}
								bind:checked={stages.litho_poro}
								onchange={clearPreview}
							/>
							Litho &amp; Poro
						</label>
						<label class="inline-flex items-center gap-1">
							<input
								type="checkbox"
								disabled={busy}
								bind:checked={stages.saturation}
								onchange={clearPreview}
							/>
							Saturation
						</label>
						<label class="inline-flex items-center gap-1">
							<input
								type="checkbox"
								disabled={busy}
								bind:checked={stages.permeability}
								onchange={clearPreview}
							/>
							Permeability
						</label>
					</div>
				</div>
				<div class="grid gap-2">
					<div class="grid gap-1">
						<div class="flex items-center justify-between gap-2">
							<label for="mw-litho-model" class="font-medium">Lithology model</label>
							<button
								type="button"
								class="text-[11px] text-blue-700 underline hover:text-blue-900"
								onclick={() => openSingleWellModule('litho-poro')}
							>
								Edit in Litho &amp; Poro →
							</button>
						</div>
						<select
							id="mw-litho-model"
							disabled={busy}
							class="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
							bind:value={workbench.lithoParams.model}
							onchange={clearPreview}
						>
							{#each LITHO_MODELS as opt}
								<option
									value={opt.value}
									disabled={!opt.supported && workbench.lithoParams.model !== opt.value}
								>
									{opt.label}
								</option>
							{/each}
						</select>
					</div>

					<div class="grid gap-1">
						<label for="mw-poro-method" class="font-medium">Porosity method</label>
						<select
							id="mw-poro-method"
							disabled={busy}
							class="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
							bind:value={workbench.lithoParams.porosityMethod}
							onchange={clearPreview}
						>
							{#each POROSITY_METHODS as opt}
								<option
									value={opt.value}
									disabled={!opt.supported && workbench.lithoParams.porosityMethod !== opt.value}
								>
									{opt.label}
								</option>
							{/each}
						</select>
					</div>

					<div class="grid gap-1">
						<div class="flex items-center justify-between gap-2">
							<label for="mw-sat-method" class="font-medium">Saturation model</label>
							<button
								type="button"
								class="text-[11px] text-blue-700 underline hover:text-blue-900"
								onclick={() => openSingleWellModule('saturation')}
							>
								Edit in Saturation →
							</button>
						</div>
						<select
							id="mw-sat-method"
							disabled={busy}
							class="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
							bind:value={workbench.saturationParams.method}
							onchange={clearPreview}
						>
							{#each SATURATION_METHODS as opt}
								<option value={opt.value}>{opt.label}</option>
							{/each}
						</select>
					</div>

					<div class="grid gap-1">
						<div class="flex items-center justify-between gap-2">
							<label for="mw-perm-method" class="font-medium">Permeability model</label>
							<button
								type="button"
								class="text-[11px] text-blue-700 underline hover:text-blue-900"
								onclick={() => openSingleWellModule('perm')}
							>
								Edit in Permeability →
							</button>
						</div>
						<select
							id="mw-perm-method"
							disabled={busy}
							class="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
							bind:value={workbench.permParams.method}
							onchange={clearPreview}
						>
							{#each PERM_METHODS as opt}
								<option value={opt.value}>{opt.label}</option>
							{/each}
						</select>
					</div>

					<div class="flex flex-wrap gap-x-3 gap-y-1 border-t border-[var(--border-hairline)] pt-2">
						<label class="inline-flex items-center gap-1">
							<input
								type="checkbox"
								disabled={busy}
								bind:checked={workbench.tsParams.enabled}
								onchange={clearPreview}
							/>
							Thomas-Stieber
						</label>
						<label class="inline-flex items-center gap-1">
							<input
								type="checkbox"
								disabled={busy}
								checked={workbench.lithoParams.logCorrectionMode === 'hc'}
								onchange={(e) => {
									workbench.lithoParams.logCorrectionMode = e.currentTarget.checked ? 'hc' : 'none';
									clearPreview();
								}}
							/>
							HC correction
						</label>
						{#if workbench.tsParams.enabled}
							<label
								class="inline-flex items-center gap-1 text-[11px] text-indigo-800"
								title="Auto-pick clean sand, pure shale, Rh/Rv shale resistivity, and wellbore inclination per zone with well-level fallback"
							>
								<input
									type="checkbox"
									disabled={busy}
									bind:checked={tsAutoPickZonal}
									onchange={clearPreview}
								/>
								TS zonal auto-pick
							</label>
						{/if}
					</div>
				</div>

				<dl class="mt-2 grid grid-cols-2 gap-x-2 gap-y-1 border-t border-[var(--border-hairline)] pt-2 text-[11px]">
					<dt class="text-[var(--text-secondary)]">GR clean / clay (API)</dt>
					<dd class="text-right font-mono">{workbench.lithoParams.grClean} / {workbench.lithoParams.grClay}</dd>
					<dt class="text-[var(--text-secondary)]">Badhole treatment</dt>
					<dd class="text-right font-mono">{workbench.lithoParams.badholeTreatment}</dd>
					<dt class="text-[var(--text-secondary)]">a / m / n</dt>
					<dd class="text-right font-mono">{workbench.saturationParams.a} / {workbench.saturationParams.m} / {workbench.saturationParams.n}</dd>
					<dt class="text-[var(--text-secondary)]">Rw mode / Qv</dt>
					<dd class="text-right font-mono">{workbench.saturationParams.rwMode} / {workbench.saturationParams.qvMethod}</dd>
					<dt class="text-[var(--text-secondary)]">Swirr mode</dt>
					<dd class="text-right font-mono">
						{workbench.permParams.swirrMode}{#if workbench.permParams.swirrMode === 'buckles'} ({workbench.permParams.bvwIrr.toFixed(3)} v/v){/if}
					</dd>
					<dt class="text-[var(--text-secondary)]">Perm clamp (mD)</dt>
					<dd class="text-right font-mono">
						{workbench.permParams.clampPerm
							? `${workbench.permParams.permMin}–${workbench.permParams.permMax}`
							: 'Off'}
					</dd>
				</dl>

				{#if (previewRequest?.permeability.swirr_mode ?? workbench.permParams.swirrMode) === 'buckles' && ['timur', 'tixier', 'coates', 'morris_biggs', 'morris_biggs_modified'].includes(String(previewRequest?.permeability.method ?? workbench.permParams.method))}
					<p class="mt-2 rounded bg-amber-50 px-2 py-1 text-[11px] text-amber-900">
						Note: Buckles Swirr applies a single shared BVW_irr ({Number(
							previewRequest?.permeability.bvw_irr ?? workbench.permParams.bvwIrr
						).toFixed(3)} v/v) across all selected wells — appropriate for a consistent rock quality/zone. For heterogeneous multi-facies fields, run per zone or use Multi-Well Rock Typing + PERM_TRANS.
					</p>
				{/if}

				{#if batchBlockers.length > 0}
					<div role="alert" class="mt-2 space-y-1 rounded border border-red-200 bg-red-50 px-2 py-1.5 text-[11px] text-red-900">
						{#each batchBlockers as blocker}
							<p>
								{blocker.message}
								<button
									type="button"
									class="ml-1 font-medium underline"
									onclick={() => openSingleWellModule(blocker.step)}
								>
									Open {blocker.label}
								</button>
							</p>
						{/each}
					</div>
				{/if}
			</fieldset>
			<details class="mt-2 rounded border border-[var(--border-hairline)] p-2">
				<summary class="cursor-pointer font-semibold">
					Per-zone overrides{activeOverrideCount ? ` (${activeOverrideCount})` : ''}
				</summary>
				<p class="my-1 text-[11px] text-[var(--text-secondary)]">
					Leave blank to inherit the base template. Overrides apply only to the specified zone.
				</p>
				{#if zones.length === 0}
					<p class="text-[11px] text-[var(--text-secondary)]">Select one or more zones above.</p>
				{:else}
					<div class="max-h-56 space-y-2 overflow-auto">
						{#each zones as zone}
							{@const draft = zoneOverrideDrafts[zone] ?? {}}
							{@const zoneHasDraft = Object.values(draft).some((v) => String(v ?? '').trim() !== '')}
							<div class="rounded border border-[var(--border-hairline)] p-1.5">
								<div class="mb-1 flex items-center justify-between">
									<strong class="text-[11px]">{zone}</strong>
									{#if zoneHasDraft}
										<button
											type="button"
											class="text-[10px] text-blue-700 underline"
											onclick={() => clearZoneOverride(zone)}>Clear</button
										>
									{/if}
								</div>
								<div class="grid grid-cols-2 gap-1 text-[10px]">
									<label class="flex flex-col gap-0.5">
										<span class="text-[var(--text-secondary)]">GR clean (API)</span>
										<input
											type="number"
											step="any"
											disabled={busy}
											value={draft.gr_clean ?? ''}
											oninput={(e) => updateZoneOverride(zone, 'gr_clean', e.currentTarget.value)}
											class="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5"
										/>
									</label>
									<label class="flex flex-col gap-0.5">
										<span class="text-[var(--text-secondary)]">GR clay (API)</span>
										<input
											type="number"
											step="any"
											disabled={busy}
											value={draft.gr_clay ?? ''}
											oninput={(e) => updateZoneOverride(zone, 'gr_clay', e.currentTarget.value)}
											class="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5"
										/>
									</label>
									<label class="flex flex-col gap-0.5">
										<span class="text-[var(--text-secondary)]">Rw (ohm·m)</span>
										<input
											type="number"
											step="any"
											disabled={busy}
											value={draft.rw ?? ''}
											oninput={(e) => updateZoneOverride(zone, 'rw', e.currentTarget.value)}
											class="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5"
										/>
									</label>
									<label class="flex flex-col gap-0.5">
										<span class="text-[var(--text-secondary)]">BVW_irr (v/v)</span>
										<input
											type="number"
											step="any"
											disabled={busy}
											value={draft.bvw_irr ?? ''}
											oninput={(e) => updateZoneOverride(zone, 'bvw_irr', e.currentTarget.value)}
											class="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5"
										/>
									</label>
									<label class="flex flex-col gap-0.5">
										<span class="text-[var(--text-secondary)]">a</span>
										<input
											type="number"
											step="any"
											disabled={busy}
											value={draft.a ?? ''}
											oninput={(e) => updateZoneOverride(zone, 'a', e.currentTarget.value)}
											class="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5"
										/>
									</label>
									<label class="flex flex-col gap-0.5">
										<span class="text-[var(--text-secondary)]">m / n</span>
										<div class="grid grid-cols-2 gap-1">
											<input
												aria-label={`${zone} cementation exponent m`}
												type="number"
												step="any"
												placeholder="m"
												disabled={busy}
												value={draft.m ?? ''}
												oninput={(e) => updateZoneOverride(zone, 'm', e.currentTarget.value)}
												class="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5"
											/>
											<input
												aria-label={`${zone} saturation exponent n`}
												type="number"
												step="any"
												placeholder="n"
												disabled={busy}
												value={draft.n ?? ''}
												oninput={(e) => updateZoneOverride(zone, 'n', e.currentTarget.value)}
												class="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0.5"
											/>
										</div>
									</label>
								</div>
							</div>
						{/each}
					</div>
				{/if}
			</details>
			<details
				class="mt-2 rounded border border-[var(--border-hairline)] p-2"
				ontoggle={(e) => {
					if (e.currentTarget.open && Object.keys(availabilityMatrix).length === 0) {
						void refreshAvailability();
					}
				}}
			>
				<summary class="cursor-pointer font-semibold">Well × Zone availability</summary>
				<div class="my-1 flex items-center justify-between gap-2">
					<span class="text-[11px] text-[var(--text-secondary)]">Row counts (◆ = core plugs)</span>
					<button
						type="button"
						class="text-[11px] text-blue-700 underline disabled:opacity-40"
						disabled={availabilityLoading || !wells.length || !zones.length}
						onclick={refreshAvailability}
					>
						{availabilityLoading ? 'Checking…' : 'Refresh'}
					</button>
				</div>
				{#if wells.length && zones.length && Object.keys(availabilityMatrix).length > 0}
					<div class="max-h-40 overflow-auto">
						<table class="w-full border-collapse text-[10px]">
							<thead>
								<tr class="border-b border-[var(--border-hairline)]">
									<th class="p-1 text-left">Well</th>
									{#each zones as z}
										<th class="p-1 text-right">{z}</th>
									{/each}
								</tr>
							</thead>
							<tbody>
								{#each wells as w}
									<tr class="border-b border-[var(--border-hairline)]">
										<td class="p-1 font-medium">{w}</td>
										{#each zones as z}
											{@const cell = availabilityMatrix[w]?.[z]}
											<td
												class="p-1 text-right font-mono {cell?.available
													? 'text-[var(--text-primary)]'
													: 'text-[var(--text-muted)]'}"
												title={cell?.available
													? `${cell.rows} samples${cell.has_core ? ' (core plugs present)' : ''}`
													: 'Zone not present in this well'}
											>
												{#if cell?.available}
													{cell.rows}{#if cell.has_core}◆{/if}
												{:else}
													—
												{/if}
											</td>
										{/each}
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{:else if !availabilityLoading}
					<p class="text-[11px] text-[var(--text-secondary)]">
						Click Refresh to inspect sample coverage across selected wells and zones.
					</p>
				{/if}
			</details>
			<details class="mt-2 rounded border border-[var(--border-hairline)] p-2">
				<summary class="cursor-pointer font-semibold">Full parameter snapshot (JSON)</summary>
				<p class="my-1 text-[var(--text-secondary)]">
					Advanced parameters are edited in the single-well modules above before previewing.
					The preview captures a fixed snapshot.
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
			<div class="sticky bottom-0 -mx-3 mt-3 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
				<div class="flex flex-wrap items-center gap-2">
					<button
						type="button"
						class="rounded bg-blue-600 px-3 py-1.5 font-semibold text-white disabled:opacity-40"
						disabled={busy ||
							projectData.isLoading ||
							wellData.isLoading ||
							!project ||
							!wells.length ||
							!zones.length ||
							batchBlockers.length > 0}
						onclick={preview}
					>
						{jobStatus === 'running'
							? `Running ${jobCompleted}/${jobTotal}…`
							: busy
								? 'Working…'
								: 'Run preview'}
					</button>
					{#if jobStatus === 'running'}
						<button
							type="button"
							class="rounded border border-red-500 px-2.5 py-1.5 font-semibold text-red-700 hover:bg-red-50"
							onclick={cancelPreview}
						>
							Cancel
						</button>
					{/if}
					<button
						type="button"
						class="rounded border border-emerald-600 px-3 py-1.5 font-semibold text-emerald-700 disabled:opacity-40"
						disabled={busy || selected.length === 0}
						onclick={apply}
					>
						Apply selected ({selected.length})
					</button>
				</div>
				{#if jobStatus === 'running' && jobTotal > 0}
					<div class="mt-2 w-full" role="status" aria-live="polite">
						<div class="mb-0.5 flex justify-between text-[11px] text-[var(--text-secondary)]">
							<span>{jobCurrent ? `Interpreting ${jobCurrent}` : 'Starting job…'}</span>
							<span>{jobCompleted} / {jobTotal}</span>
						</div>
						<div class="h-1.5 w-full overflow-hidden rounded bg-slate-200">
							<div
								class="h-full bg-blue-600 transition-all"
								style={`width: ${Math.min(100, Math.round((jobCompleted / jobTotal) * 100))}%`}
							></div>
						</div>
					</div>
				{/if}
				<p class="mt-1 text-[10px] text-[var(--text-secondary)]">
					QC-failing rows are left unchecked by default. Previews persist durably for 30 min.
				</p>
			</div>
			{#if jobWarnings.length > 0}
				<details class="mt-2 rounded border border-amber-200 bg-amber-50 p-2 text-[11px] text-amber-900">
					<summary class="cursor-pointer font-semibold">
						Evaluation warnings ({jobWarnings.length})
					</summary>
					<ul class="mt-1 list-disc space-y-0.5 pl-4">
						{#each jobWarnings as w}
							<li>{w}</li>
						{/each}
					</ul>
				</details>
			{/if}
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
				cpermPoints={detailProfiles.CPERM ?? []}
				flags={detailFlags}
				metrics={detail.metrics}
				rows={detail.rows}
				well={detail.well_name}
				zone={detail.zone}
				tsAutoPicked={detail.ts_auto_picked ?? null}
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
			<div class="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] p-2">
				<div class="flex gap-2">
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
				{#if gridTab === 'changes' && results.length > 0}
					<button
						type="button"
						class="rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] hover:bg-black/5"
						onclick={exportResultsCsv}
					>
						Export CSV
					</button>
				{/if}
			</div>
			{#if gridTab === 'changes'}
				{#if results.length}
					<div class="shrink-0 space-y-1.5 border-b border-[var(--border-hairline)] p-2">
						<div class="flex flex-wrap items-center justify-between gap-2">
							<div class="inline-flex rounded border border-[var(--border-hairline)] text-[11px]">
								<button
									type="button"
									class="px-2 py-0.5 {evalViewMode === 'summary_qc' ? 'bg-slate-800 font-semibold text-white' : 'hover:bg-black/5'}"
									aria-pressed={evalViewMode === 'summary_qc'}
									onclick={() => (evalViewMode = 'summary_qc')}
								>Summary &amp; QC</button>
								<button
									type="button"
									class="border-l border-[var(--border-hairline)] px-2 py-0.5 {evalViewMode === 'delta' ? 'bg-slate-800 font-semibold text-white' : 'hover:bg-black/5'}"
									aria-pressed={evalViewMode === 'delta'}
									onclick={() => (evalViewMode = 'delta')}
								>Δ vs Existing</button>
								<button
									type="button"
									class="border-l border-[var(--border-hairline)] px-2 py-0.5 {evalViewMode === 'core' ? 'bg-slate-800 font-semibold text-white' : 'hover:bg-black/5'}"
									aria-pressed={evalViewMode === 'core'}
									onclick={() => (evalViewMode = 'core')}
								>Core Parity</button>
							</div>
							<button
								type="button"
								class="text-[11px] text-blue-700 underline hover:text-blue-900"
								onclick={selectSafeReadyRows}
							>Select QC-safe</button>
						</div>
						<div class="flex flex-wrap items-center gap-1 text-[10px]">
							<button
								type="button"
								class="rounded px-1.5 py-0.5 {resultFilter === 'all' ? 'bg-slate-700 text-white' : 'bg-slate-100 text-slate-700'}"
								onclick={() => (resultFilter = 'all')}
							>All ({results.length})</button>
							<button
								type="button"
								class="rounded px-1.5 py-0.5 {resultFilter === 'pass' ? 'bg-emerald-700 text-white' : 'bg-emerald-50 text-emerald-800'}"
								onclick={() => (resultFilter = 'pass')}
							>Pass ({kpiCounts.pass})</button>
							<button
								type="button"
								class="rounded px-1.5 py-0.5 {resultFilter === 'warn' ? 'bg-amber-700 text-white' : 'bg-amber-50 text-amber-800'}"
								onclick={() => (resultFilter = 'warn')}
							>Warn ({kpiCounts.warn})</button>
							<button
								type="button"
								class="rounded px-1.5 py-0.5 {resultFilter === 'fail' ? 'bg-red-700 text-white' : 'bg-red-50 text-red-800'}"
								onclick={() => (resultFilter = 'fail')}
							>Fail ({kpiCounts.fail})</button>
							{#if kpiCounts.errors > 0}
								<button
									type="button"
									class="rounded px-1.5 py-0.5 {resultFilter === 'error' ? 'bg-rose-800 text-white' : 'bg-rose-50 text-rose-800'}"
									onclick={() => (resultFilter = 'error')}
								>Errors ({kpiCounts.errors})</button>
							{/if}
							{#if kpiCounts.cored > 0}
								<button
									type="button"
									class="rounded px-1.5 py-0.5 {resultFilter === 'cored' ? 'bg-indigo-700 text-white' : 'bg-indigo-50 text-indigo-800'}"
									onclick={() => (resultFilter = 'cored')}
								>Cored ({kpiCounts.cored})</button>
							{/if}
							{#if kpiCounts.saved > 0}
								<span class="ml-auto font-medium text-emerald-700">Saved: {kpiCounts.saved}</span>
							{/if}
						</div>
						{#if groupedErrors.length > 0}
							<details class="rounded border border-red-200 bg-red-50 px-2 py-1 text-[10px] text-red-900">
								<summary class="cursor-pointer font-semibold">
									{kpiCounts.errors} failed well/zone{kpiCounts.errors === 1 ? '' : 's'} ({groupedErrors.length} unique reason{groupedErrors.length === 1 ? '' : 's'})
								</summary>
								<ul class="mt-1 list-disc space-y-0.5 pl-4">
									{#each groupedErrors as [msg, count]}
										<li><strong>{count}×</strong> {msg}</li>
									{/each}
								</ul>
							</details>
						{/if}
					</div>
					<div class="min-h-0 flex-1 overflow-auto">
						<table class="w-full border-collapse text-left">
							<thead>
								<tr class="border-b border-[var(--border-hairline)]">
									<th class="p-1">Apply</th>
									<th class="p-1">Well / zone</th>
									<th class="p-1">QC</th>
									{#if evalViewMode === 'summary_qc'}
										{#each curves as curve}
											<th class="p-1">{curve}{curve === 'PERM' ? ' (mD)' : ''}</th>
										{/each}
										<th class="p-1">Flags</th>
									{:else if evalViewMode === 'delta'}
										{#each curves as curve}
											<th class="p-1">{curve} {curve === 'PERM' ? '×' : 'Δ'}</th>
										{/each}
										<th class="p-1" title="Core Porosity (CPORE) RMSE Before → After">CPORE RMSE</th>
									{:else}
										<th class="p-1">CPORE n</th>
										<th class="p-1">RMSE (Δ)</th>
										<th class="p-1">CCC</th>
										<th class="p-1">CPERM n</th>
										<th class="p-1">log10 RMSE</th>
									{/if}
								</tr>
							</thead>
							<tbody>
								{#each filteredResults as r}
									{@const basisKey = projectData.poroSatBasis === 'effective' ? 'phie' : 'phit'}
									{@const cp = r.core_parity?.[basisKey] ?? r.core_parity?.phit ?? r.core_parity?.phie}
									{@const ck = r.core_parity?.perm}
									{@const qcStatus = r.qc?.status}
									<tr
										class="border-b border-[var(--border-hairline)] {detailKey === key(r.well_name, r.zone) ? 'bg-blue-50' : ''}"
									>
										<td class="p-1">
											<input
												aria-label={`Apply ${r.well_name} ${r.zone}`}
												type="checkbox"
												disabled={r.status !== 'ready' || busy}
												checked={selected.includes(key(r.well_name, r.zone))}
												onchange={() => (selected = toggle(selected, key(r.well_name, r.zone)))}
											/>
										</td>
										<td class="p-1">
											<button
												type="button"
												class="underline"
												disabled={!r.metrics}
												aria-pressed={detailKey === key(r.well_name, r.zone)}
												onclick={() => selectDetail(r)}
											>{r.well_name} / {r.zone}{#if r.has_zone_override} <span title="Per-zone override applied" class="text-[10px] font-semibold text-blue-700">[ovr]</span>{/if}</button>
										</td>
										<td class="p-1 whitespace-nowrap">
											{#if r.error}
												<details>
													<summary class="cursor-pointer font-semibold text-red-700">error</summary>
													<span class="block min-w-36">{r.error}</span>
												</details>
											{:else if r.status === 'saved'}
												<span class="rounded bg-emerald-100 px-1 py-0.5 text-[10px] font-semibold text-emerald-800">saved</span>
											{:else if qcStatus === 'pass'}
												<span
													class="rounded bg-emerald-50 px-1 py-0.5 text-[10px] font-semibold text-emerald-800"
													title="All Tier 1 physics & domain QC checks passed"
												>pass</span>
											{:else if qcStatus === 'warn'}
												<span
													class="cursor-help rounded bg-amber-50 px-1 py-0.5 text-[10px] font-semibold text-amber-800"
													title={(r.qc?.issues ?? []).join('\n')}
												>warn ({r.qc?.issues.length ?? 0})</span>
											{:else if qcStatus === 'fail'}
												<span
													class="cursor-help rounded bg-red-100 px-1 py-0.5 text-[10px] font-semibold text-red-800"
													title={(r.qc?.issues ?? []).join('\n')}
												>fail ({r.qc?.issues.length ?? 0})</span>
											{:else}
												{r.status}
											{/if}
										</td>

										{#if evalViewMode === 'summary_qc'}
											{#each curves as curve}
												{@const metric = r.metrics?.[curve]}
												{@const cqc = r.qc?.curves?.[curve]}
												<td
													class="mono-num p-1 whitespace-nowrap {(cqc?.oob_pct ?? 0) >= 10
														? 'bg-red-50 text-red-800'
														: (cqc?.oob_pct ?? 0) > 0 || (curve === 'PERM' && (cqc?.clamped_pct ?? 0) >= 15)
															? 'bg-amber-50 text-amber-800'
															: ''}"
													title={`Median: ${format(metric?.after_all)} | Valid: ${cqc?.valid_pct ?? 0}% | OOB: ${cqc?.oob_pct ?? 0}% | Clamped: ${cqc?.clamped_pct ?? 0}%`}
												>
													{format(metric?.after_all)}
												</td>
											{/each}
											<td class="p-1 text-[10px] whitespace-nowrap text-[var(--text-secondary)]">
												{#if r.qc?.flags}
													{@const fl = r.qc.flags}
													{@const parts = [
														fl.coal_rows ? `C:${fl.coal_rows}` : '',
														fl.badhole_rows ? `B:${fl.badhole_rows}` : '',
														fl.tight_rows ? `T:${fl.tight_rows}` : ''
													].filter(Boolean)}
													{parts.length ? parts.join(' ') : '—'}
												{:else}
													—
												{/if}
											</td>
										{:else if evalViewMode === 'delta'}
											{#each curves as curve}
												{@const metric = r.metrics?.[curve]}
												{@const isUnpaired = (metric?.paired ?? 0) === 0 && metric?.after_all != null}
												{@const value = curve === 'PERM' ? metric?.ratio : metric?.delta}
												<td
													class="mono-num p-1 whitespace-nowrap {isUnpaired
														? 'bg-sky-50 text-sky-800'
														: value == null
															? ''
															: (curve === 'PERM' ? value >= 1 : value >= 0)
																? 'bg-blue-50 text-blue-800'
																: 'bg-amber-50 text-amber-800'}"
													title={isUnpaired
														? `New curve (no prior baseline). Median: ${format(metric?.after_all)} (${metric?.valid ?? 0} valid)`
														: `Paired: ${metric?.paired ?? 0}; preview valid: ${metric?.valid ?? 0}; zone rows: ${r.rows ?? 0}; paired median: ${format(metric?.before)} → ${format(metric?.after)}; all-valid preview median: ${format(metric?.after_all)}`}
												>
													{#if isUnpaired}
														{format(metric?.after_all)} <span class="text-[9px] font-semibold">new</span>
													{:else}
														{format(value)}
													{/if}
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
										{:else}
											<td class="mono-num p-1">{cp?.count ?? '—'}</td>
											<td
												class="mono-num p-1 whitespace-nowrap {cp?.rmse_delta == null
													? ''
													: cp.rmse_delta <= -0.002
														? 'bg-emerald-50 text-emerald-800'
														: cp.rmse_delta >= 0.002
															? 'bg-red-50 text-red-800'
															: ''}"
											>
												{#if cp?.after?.rmse != null}
													{cp.after.rmse.toFixed(3)}{#if cp.rmse_delta != null} ({cp.rmse_delta >= 0 ? '+' : ''}{cp.rmse_delta.toFixed(3)}){/if}
												{:else}
													—
												{/if}
											</td>
											<td class="mono-num p-1">{cp?.after?.ccc != null ? cp.after.ccc.toFixed(2) : '—'}</td>
											<td class="mono-num p-1">{ck?.count ?? '—'}</td>
											<td class="mono-num p-1">
												{ck?.after?.log10_rmse != null ? ck.after.log10_rmse.toFixed(2) : '—'}
											</td>
										{/if}
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{:else}
					<p class="p-2 text-[var(--text-secondary)]">
						No interpretation results yet. Run a preview to compute curves and Tier 1 physics QC.
					</p>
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
