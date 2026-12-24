<script lang="ts">
	import { untrack } from 'svelte';
	import { postJson } from '$lib/api/client';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import {
		projectData,
		type RelpermFluidSystem,
		type RelpermRtSet,
		type RelpermViewSystem,
		type SwirrApplyResult,
		type SwirrEquationType,
		type SwirrExtractionMode,
		type SwirrFitResult,
		type SwirrFitScope,
		type SwirrPlugRow,
		type ScalMethod,
		type ScalQcFlag,
		SCAL_METHOD_OPTIONS,
		SCAL_CYCLE_OPTIONS,
		SCAL_QC_FLAG_LABELS,
		normalizeScalMethod,
		scalPlugGroupMask,
		KR_METHOD_LABEL,
		normalizeKrMethod,
		type KrMethod
	} from '$lib/state/projectData.svelte';
	import { krTestKey, wellData, type KrTestQc } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { fmtNum, roundInputNum } from '$lib/utils/formatters';
	import { gradeR2Parity, metricCardToneClass } from '$lib/utils/coreParityMetrics';
	import { getRockTypeColor } from '$lib/utils/petrophysicsColors';
	import { SCAL_FLUID_SYSTEM_OPTIONS, SCAL_FLUID_DEFAULT_PARAMS, type ScalFluidSystem } from '$lib/utils/poreThroat';

	let isApplying = $state(false);
	let copiedSwof = $state(false);
	let relpermPendingSave = $state(false);

	// Load SCAL plugs whenever a project becomes available (a hard refresh mounts this module before
	// the project id is restored, so a one-shot onMount load could silently do nothing). Refresh once
	// per project per mount; later param restores only recompute client-side (see projectData).
	let swirrLoadedForPid: string | null = null;
	$effect(() => {
		const pid = workbench.projectId;
		if (!pid || swirrLoadedForPid === String(pid)) return;
		swirrLoadedForPid = String(pid);
		untrack(() => {
			void projectData.ensureSwirrDataLoaded(true);
			// Measured lab Kr points for the rel-perm overlay and fitting
			void wellData.loadProjectScalKr(pid);
		});
	});

	// ---- Measured lab Kr: multi-fluid, per-rock-type fit, test exclusion and saved sets ----
	let krFitMsg = $state<string | null>(null);
	let krFitWarnings = $state<string[]>([]);
	let isFittingKr = $state(false);
	let showKrTests = $state(false);
	let showSwcrSplit = $state(false);
	let isComputingExtra = $state(false);

	interface KrTest {
		key: string;
		well: string;
		sample: string;
		depth: number;
		fluidSystem: RelpermFluidSystem;
		process: string;
		method: KrMethod;
		rt: number;
		rows: Record<string, any>[];
		flags: KrTestQc['flags'];
		conditions: Record<string, any> | null;
		included: boolean;
	}

	const OW_SHAPE_KEYS = ['nw', 'no', 'lam', 'lw', 'ew', 'tw', 'lo', 'eo', 'to'] as const;
	const OG_SHAPE_KEYS = ['ng', 'nog', 'lam', 'lg', 'eg', 'tg', 'log', 'eog', 'tog'] as const;
	const GW_SHAPE_KEYS = ['nw', 'ng', 'lam', 'lw', 'ew', 'tw', 'lg', 'eg', 'tg'] as const;

	const krNumOrNull = (v: any): number | null =>
		v === null || v === undefined || v === '' || !Number.isFinite(Number(v)) ? null : Number(v);

	function normFluidSystem(v: any): RelpermFluidSystem {
		const s = String(v || 'water_oil').toLowerCase();
		if (s === 'gas_oil') return 'gas_oil';
		if (s === 'gas_water') return 'gas_water';
		return 'water_oil';
	}

	/** All measured tests (one plug, fluid system, process) across project wells. */
	const allKrTests = $derived.by(() => {
		const qcByKey = new Map(
			wellData.projectScalKrQc.map((q) => [
				krTestKey(q.well_name, q.sample_name, q.depth, q.process, q.fluid_system),
				q
			])
		);
		const condByKey = new Map<string, Record<string, any>>();
		for (const c of wellData.projectScalKrConditions) {
			const d = Number(c.depth);
			const fs = normFluidSystem(c.fluid_system);
			const ck = `${c.well_name ?? ''}|${String(c.sample_name ?? '').trim()}|${Number.isFinite(d) ? d.toFixed(2) : ''}|${fs}`;
			condByKey.set(ck, c);
		}
		const excluded = new Set(projectData.relpermExcludedTests);
		const groups = new Map<string, KrTest>();
		for (const r of wellData.projectScalKr) {
			const fs = normFluidSystem(r.fluid_system);
			const key = krTestKey(r.well_name, r.sample_name, r.depth, r.process, fs);
			let t = groups.get(key);
			if (!t) {
				const d = Number(r.depth);
				const ck = `${r.well_name ?? ''}|${String(r.sample_name ?? '').trim()}|${Number.isFinite(d) ? d.toFixed(2) : ''}|${fs}`;
				const ckFallback = `${r.well_name ?? ''}|${String(r.sample_name ?? '').trim()}|${Number.isFinite(d) ? d.toFixed(2) : ''}|water_oil`;
				t = {
					key,
					well: String(r.well_name ?? ''),
					sample: String(r.sample_name ?? ''),
					depth: d,
					fluidSystem: fs,
					process: String(r.process || 'drainage').toLowerCase(),
					method: normalizeKrMethod(r.method),
					rt: Number(projectData.classifyRockType(r.porosity, r.permeability)) || 1,
					rows: [],
					flags: qcByKey.get(key)?.flags ?? [],
					conditions: condByKey.get(ck) ?? condByKey.get(ckFallback) ?? null,
					included: !excluded.has(key)
				};
				groups.set(key, t);
			}
			t.rows.push(r);
		}
		return [...groups.values()].sort(
			(a, b) => a.rt - b.rt || a.well.localeCompare(b.well) || a.depth - b.depth
		);
	});

	const krCountsBySystem = $derived.by(() => {
		const c: Record<RelpermFluidSystem, number> = { water_oil: 0, gas_oil: 0, gas_water: 0 };
		for (const t of allKrTests) c[t.fluidSystem]++;
		return c;
	});

	const activeTwoPhaseSystem = $derived<RelpermFluidSystem>(
		projectData.relpermFluidSystem === 'three_phase'
			? 'water_oil'
			: projectData.relpermFluidSystem
	);

	/** Measured tests for the active fluid system. */
	const krTests = $derived(allKrTests.filter((t) => t.fluidSystem === activeTwoPhaseSystem));
	const krImbCount = $derived(krTests.filter((t) => t.process === 'imbibition').length);
	const krDrnCount = $derived(krTests.length - krImbCount);
	/** Tests for the active process, before the Kr method filter (for chip counts). */
	const krTestsForProcessAllMethods = $derived(
		krTests.filter(
			(t) => (projectData.relpermProcess === 'imbibition') === (t.process === 'imbibition')
		)
	);
	const krMethodCounts = $derived.by(() => {
		const m = new Map<KrMethod, number>();
		for (const t of krTestsForProcessAllMethods) m.set(t.method, (m.get(t.method) ?? 0) + 1);
		return m;
	});
	const krTestsForProcess = $derived(
		projectData.relpermMethods.length === 0
			? krTestsForProcessAllMethods
			: krTestsForProcessAllMethods.filter((t) => projectData.relpermMethods.includes(t.method))
	);

	const krBasePermTypes = $derived.by(() => {
		const s = new Set<string>();
		for (const t of krTestsForProcess) {
			const bt = String(t.conditions?.base_perm_type || '').trim();
			if (bt) s.add(bt);
		}
		return [...s];
	});

	const activeRtSetsMap = $derived.by(() => {
		if (activeTwoPhaseSystem === 'gas_oil') return projectData.relpermGasOilRtSets;
		if (activeTwoPhaseSystem === 'gas_water') return projectData.relpermGasWaterRtSets;
		return projectData.relpermRtSets;
	});

	function setActiveRtSetsMap(next: Record<string, RelpermRtSet>) {
		if (activeTwoPhaseSystem === 'gas_oil') {
			projectData.relpermGasOilRtSets = next;
		} else if (activeTwoPhaseSystem === 'gas_water') {
			projectData.relpermGasWaterRtSets = next;
		} else {
			projectData.relpermRtSets = next;
		}
	}

	function toggleKrMethod(m: KrMethod | 'all') {
		const cur = projectData.relpermMethods;
		projectData.relpermMethods =
			m === 'all'
				? []
				: cur.length === 0
					? [m]
					: cur.includes(m)
						? cur.filter((x) => x !== m)
						: [...cur, m];
		relpermPendingSave = true;
	}
	const relpermSetKeys = $derived(
		Object.keys(activeRtSetsMap).sort((a, b) =>
			a === 'all' ? -1 : b === 'all' ? 1 : Number(a) - Number(b)
		)
	);

	// Only one process present for active system: auto-select it rather than showing an empty fit/plot
	$effect(() => {
		if (krTests.length === 0) return;
		if (projectData.relpermProcess === 'imbibition' && krImbCount === 0) {
			projectData.relpermProcess = 'drainage';
		} else if (projectData.relpermProcess === 'drainage' && krDrnCount === 0) {
			projectData.relpermProcess = 'imbibition';
		}
	});

	// PHY-02: keep krog_max synced to kro_max whenever endpoint lock is active
	$effect(() => {
		if (projectData.relpermSyncKroEndpoint) {
			workbench.scalParams.krog_max = workbench.scalParams.kro_max;
		}
	});

	function switchFluidSystem(fs: RelpermViewSystem) {
		if (projectData.relpermFluidSystem === fs) return;
		projectData.relpermFluidSystem = fs;
		krFitMsg = null;
		krFitWarnings = [];
		if (fs === 'gas_oil') {
			projectData.relpermProcess = krDrnCount > 0 || krImbCount === 0 ? 'drainage' : 'imbibition';
			void computeScal();
		} else if (fs === 'three_phase') {
			void computeThreePhase();
		} else {
			void computeScal();
		}
	}

	function toggleKrTest(key: string) {
		const s = new Set(projectData.relpermExcludedTests);
		if (s.has(key)) s.delete(key);
		else s.add(key);
		projectData.relpermExcludedTests = [...s];
		relpermPendingSave = true;
	}

	function setRelpermProcess(p: 'imbibition' | 'drainage') {
		if (projectData.relpermProcess === p) return;
		projectData.relpermProcess = p;
		relpermPendingSave = true;
	}

	/** Load a saved set into the editable model parameters and recompute the curves. */
	async function selectRelpermSet(key: string) {
		workbench.relpermActiveRt = key;
		const s = activeRtSetsMap[key];
		if (s) {
			const p = workbench.scalParams as Record<string, any>;
			p.model = s.model;
			if (activeTwoPhaseSystem === 'gas_oil') {
				if (typeof s.swirr === 'number' && Number.isFinite(s.swirr)) p.swirr = s.swirr;
				if (typeof s.sgc === 'number' && Number.isFinite(s.sgc)) p.sgc = s.sgc;
				if (typeof s.sorg === 'number' && Number.isFinite(s.sorg)) p.sorg = s.sorg;
				if (typeof s.krg_max === 'number' && Number.isFinite(s.krg_max)) p.krg_max = s.krg_max;
				if (typeof s.krog_max === 'number' && Number.isFinite(s.krog_max) && !projectData.relpermSyncKroEndpoint) {
					p.krog_max = s.krog_max;
				}
				for (const k of OG_SHAPE_KEYS) {
					const v = (s as Record<string, any>)[k];
					if (typeof v === 'number' && Number.isFinite(v)) p[k] = v;
				}
			} else if (activeTwoPhaseSystem === 'gas_water') {
				p.swirr = s.swirr;
				if (s.swcr != null && Number.isFinite(s.swcr)) p.swcr = s.swcr;
				if (typeof s.sgr === 'number' && Number.isFinite(s.sgr)) p.sgr = s.sgr;
				p.krw_max = s.krw_max;
				if (typeof s.krg_max === 'number' && Number.isFinite(s.krg_max)) p.krg_max = s.krg_max;
				for (const k of GW_SHAPE_KEYS) {
					const v = (s as Record<string, any>)[k];
					if (typeof v === 'number' && Number.isFinite(v)) p[k] = v;
				}
			} else {
				p.swirr = s.swirr;
				p.swcr = s.swcr ?? null;
				p.sor = s.sor;
				p.krw_max = s.krw_max;
				p.kro_max = s.kro_max;
				for (const k of OW_SHAPE_KEYS) {
					const v = (s as Record<string, any>)[k];
					if (typeof v === 'number' && Number.isFinite(v)) p[k] = v;
				}
			}
		}
		await computeScal();
	}

	async function fitKrByRockType() {
		krFitMsg = null;
		krFitWarnings = [];
		const fs = activeTwoPhaseSystem;
		const tests = krTestsForProcess.filter((t) => t.included);
		if (tests.length === 0) {
			krFitMsg = `No included ${projectData.relpermProcess} ${fs.replace('_', '–')} tests to fit.`;
			return;
		}
		const samples: Array<Record<string, any>> = [];
		for (const t of tests) {
			const satKey = fs === 'gas_oil' ? 'sg' : 'sw';
			const rows = [...t.rows].sort(
				(a, b) => Number(a[satKey] ?? a.sw) - Number(b[satKey] ?? b.sw)
			);
			const cond = t.conditions ?? {};
			const base: Record<string, any> = {
				label: t.key,
				swc_test: krNumOrNull(cond.swc_test) ?? (fs === 'gas_oil' ? workbench.scalParams.swirr : null),
				base_perm_md: krNumOrNull(cond.base_perm_md),
				k_abs_md: krNumOrNull(rows[0]?.permeability),
				base_perm_type: cond.base_perm_type ?? null,
				method: t.method,
				mu_w_cp: krNumOrNull(cond.mu_w_cp),
				mu_o_cp: krNumOrNull(cond.mu_o_cp),
				net_stress_psi: krNumOrNull(cond.net_stress_psi)
			};
			if (fs === 'gas_oil') {
				base.sg = rows.map((r) => Number(r.sg ?? r.sw));
				base.krg = rows.map((r) => krNumOrNull(r.krg));
				base.krog = rows.map((r) => krNumOrNull(r.krog ?? r.kro));
			} else if (fs === 'gas_water') {
				base.sw = rows.map((r) => Number(r.sw));
				base.krw = rows.map((r) => krNumOrNull(r.krw));
				base.krg = rows.map((r) => krNumOrNull(r.krg ?? r.kro));
			} else {
				base.sw = rows.map((r) => Number(r.sw));
				base.krw = rows.map((r) => krNumOrNull(r.krw));
				base.kro = rows.map((r) => krNumOrNull(r.kro));
			}
			samples.push({ ...base, rt: String(t.rt) }, { ...base, rt: 'all' });
		}
		const sp = workbench.scalParams;
		const model = sp.model;
		isFittingKr = true;
		try {
			const res = await postJson<{
				fits: Record<string, Record<string, any>>;
				samples: Array<{ label: string; rt: string; used: boolean; excluded_reason?: string }>;
			}>('/quick_pp/scal/fit_relperm_by_rt', {
				fluid_system: fs,
				model,
				objective: projectData.relpermFitObjective,
				endpoint_stat: projectData.relpermEndpointStat,
				rebase_to_kabs: projectData.relpermRebaseKabs,
				samples
			});
			const sets: Record<string, RelpermRtSet> = {};
			const notes: string[] = [];
			const warns = new Set<string>();
			const shapeKeys =
				fs === 'gas_oil' ? OG_SHAPE_KEYS : fs === 'gas_water' ? GW_SHAPE_KEYS : OW_SHAPE_KEYS;
			for (const [rt, f] of Object.entries(res.fits ?? {})) {
				const fellBack =
					model === 'let' &&
					(f.model_water === 'corey' || f.model_oil === 'corey' || f.model_gas === 'corey');
				for (const w of f.warnings ?? []) warns.add(String(w));
				const set: RelpermRtSet = {
					fluid_system: fs,
					model: fellBack ? 'corey' : model,
					objective: projectData.relpermFitObjective,
					swirr: krNumOrNull(f.swirr) ?? sp.swirr,
					swcr: krNumOrNull(f.swcr),
					sor: krNumOrNull(f.sor) ?? sp.sor,
					sgc: krNumOrNull(f.sgc) ?? sp.sgc,
					sorg: krNumOrNull(f.sorg) ?? sp.sorg,
					sgr: krNumOrNull(f.sgr) ?? sp.sgr,
					krw_max: krNumOrNull(f.krw_max) ?? sp.krw_max,
					kro_max: krNumOrNull(f.kro_max) ?? sp.kro_max,
					krg_max: krNumOrNull(f.krg_max) ?? sp.krg_max,
					krog_max:
						fs === 'gas_oil' && projectData.relpermSyncKroEndpoint
							? sp.kro_max
							: (krNumOrNull(f.krog_max) ?? sp.krog_max),
					n_samples: f.n_samples,
					n_points_krw: f.n_points_krw,
					n_points_kro: f.n_points_kro,
					n_points_krg: f.n_points_krg,
					n_points_krog: f.n_points_krog,
					rmse_krw_norm: f.rmse_krw_norm,
					rmse_kro_norm: f.rmse_kro_norm,
					rmse_krg_norm: f.rmse_krg_norm,
					rmse_krog_norm: f.rmse_krog_norm,
					log_rmse_krw_norm: f.log_rmse_krw_norm,
					log_rmse_kro_norm: f.log_rmse_kro_norm,
					log_rmse_krg_norm: f.log_rmse_krg_norm,
					log_rmse_krog_norm: f.log_rmse_krog_norm,
					warnings: f.warnings ?? [],
					samples: f.samples,
					process: projectData.relpermProcess,
					source: 'lab_fit',
					saved_at: new Date().toISOString()
				};
				for (const k of shapeKeys) {
					const v = krNumOrNull(f[k]);
					(set as Record<string, any>)[k] = v ?? (sp as Record<string, any>)[k];
				}
				if (fellBack) {
					notes.push(`${rt === 'all' ? 'Field' : `RT ${rt}`}: too few points for LET, used Corey`);
				}
				sets[rt] = set;
			}
			if (Object.keys(sets).length === 0) {
				krFitMsg = 'No test had enough points (3) and a mobile range above 0.05 to fit.';
				return;
			}
			setActiveRtSetsMap(sets);
			krFitWarnings = [...warns];
			const unused = (res.samples ?? []).filter((s) => !s.used && s.rt !== 'all');
			const nRt = Object.keys(sets).filter((k) => k !== 'all').length;
			krFitMsg =
				`Fitted ${model.toUpperCase()} (${projectData.relpermFitObjective}) for ${nRt} RT(s) + Field from ${tests.length} ${projectData.relpermProcess} test(s).` +
				(unused.length ? ` ${unused.length} test(s) excluded.` : '') +
				(notes.length ? ` ${notes.join('; ')}.` : '');
			const nextKey = sets[workbench.relpermActiveRt] ? workbench.relpermActiveRt : 'all';
			await selectRelpermSet(nextKey);
			await projectData.persistProjectParams([], ['relperm']);
		} catch (e: any) {
			krFitMsg = e?.message || 'Rel-perm fit failed';
		} finally {
			isFittingKr = false;
		}
	}
	// Manual override flags live in shared project state so they are saved/restored with project params

	function switchScalSubMode(mode: 'static' | 'relperm') {
		workbench.scalSubMode = mode;
		if (mode === 'relperm') {
			workbench.swirrCrossplotTab = 'relperm';
		} else if (workbench.swirrCrossplotTab === 'relperm') {
			workbench.swirrCrossplotTab = 'swirr-corr';
		}
	}

	// ---- SCAL test-method / cycle grouping ----
	const METHOD_BADGE_CLASS: Record<ScalMethod, string> = {
		micp: 'bg-violet-100 text-violet-800',
		porous_plate: 'bg-teal-100 text-teal-800',
		centrifuge: 'bg-orange-100 text-orange-800',
		other: 'bg-slate-100 text-slate-700'
	};
	const METHOD_SHORT: Record<ScalMethod, string> = {
		micp: 'MICP',
		porous_plate: 'PP',
		centrifuge: 'CF',
		other: 'Oth'
	};

	function plugMethod(p: SwirrPlugRow): ScalMethod {
		return p.method ?? normalizeScalMethod(p.experiment_type);
	}

	/** Backend QC flags, with the fluid-mismatch flag recomputed against the current fluid override. */
	function plugQcFlags(p: SwirrPlugRow): ScalQcFlag[] {
		const flags: ScalQcFlag[] = (p.qc_flags ?? []).filter((f) => f !== 'fluid_mismatch');
		const m = plugMethod(p);
		const fs = p.fluid_system ?? 'air_brine';
		if (m !== 'other' && fs !== 'reservoir' && (m === 'micp') !== (fs === 'micp')) {
			flags.unshift('fluid_mismatch');
		}
		return flags;
	}

	const activeMethods = $derived(projectData.swirrConfig.methods ?? []);
	const activeCycles = $derived(projectData.swirrConfig.cycles ?? []);
	/** Plugs inside the active well / zone / depth filter, regardless of the method/cycle group. */
	const scopePlugs = $derived(
		(projectData.swirrResult?.plugs ?? []).filter((p) =>
			projectData.isScalItemInActiveFilter(p.well, p.depth, p.zone)
		)
	);

	/** Per-method and per-cycle plug counts from the full loaded dataset (never filtered). */
	const groupCounts = $derived.by(() => {
		const methods: Partial<Record<ScalMethod, number>> = {};
		const cycles: Partial<Record<'drainage' | 'imbibition', number>> = {};
		for (const p of scopePlugs) {
			const m = plugMethod(p);
			methods[m] = (methods[m] ?? 0) + 1;
			const cyc = new Set(
				p.cycle_curve?.length
					? p.cycle_curve
					: [p.cycle === 'imbibition' ? 'imbibition' : 'drainage']
			);
			for (const c of cyc) {
				if (c === 'drainage' || c === 'imbibition') cycles[c] = (cycles[c] ?? 0) + 1;
			}
		}
		return { methods, cycles };
	});

	/** Diagnostics for the selected group: empty group, or no plug reaching the reference Pc. */
	const groupDiag = $derived.by(() => {
		const inGroup = scopePlugs.filter((p) => p.in_group !== false);
		const reaching = inGroup.filter((p) => p.valid_pc);
		const maxPc = inGroup.length ? Math.max(...inGroup.map((p) => p.max_pc || 0)) : 0;
		return { n: inGroup.length, nValid: reaching.length, maxPc };
	});

	/** Methods present among plugs that feed the Swirr fit (used for the pooling warning). */
	const pooledMethods = $derived.by(() => {
		const set = new Set<ScalMethod>();
		for (const p of projectData.swirrResult?.plugs ?? []) {
			if (p.included) set.add(plugMethod(p));
		}
		return [...set];
	});

	let showMethodCompare = $state(false);

	const qcFlagSummary = $derived.by(() => {
		const counts = new Map<ScalQcFlag, number>();
		const mismatchIds: Array<{ id: string; method: ScalMethod }> = [];
		for (const p of scopePlugs) {
			if (p.in_group === false) continue;
			const flags = plugQcFlags(p);
			for (const f of flags) counts.set(f, (counts.get(f) ?? 0) + 1);
			if (flags.includes('fluid_mismatch')) {
				mismatchIds.push({
					id: projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample),
					method: plugMethod(p)
				});
			}
		}
		return { counts: [...counts.entries()], mismatchIds };
	});

	/** Set the lab fluid pair that matches each mismatched plug's test method. */
	function fixFluidMismatches() {
		const next = { ...(projectData.swirrConfig.plugFluidOverrides ?? {}) };
		for (const { id, method } of qcFlagSummary.mismatchIds) {
			next[id] = method === 'micp' ? 'micp' : 'air_brine';
		}
		projectData.swirrConfig.plugFluidOverrides = next;
		projectData.swirrManualRuleOverride = false;
		projectData.shfManualFitOverride = false;
		projectData.recomputeSwirrClientSide(true);
		void projectData.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	/** Method x RT summary of included plugs, to compare Swirr between test methods. */
	const methodComparison = $derived.by(() => {
		type Row = { rt: number; method: ScalMethod; n: number; mean: number; min: number; max: number; maxPc: number };
		const acc = new Map<string, { rt: number; method: ScalMethod; sw: number[]; pc: number[] }>();
		for (const p of projectData.swirrResult?.plugs ?? []) {
			if (!p.included || !Number.isFinite(p.extracted_swirr)) continue;
			const m = plugMethod(p);
			const rt = p.rt ?? 1;
			const key = `${rt}|${m}`;
			if (!acc.has(key)) acc.set(key, { rt, method: m, sw: [], pc: [] });
			const g = acc.get(key)!;
			g.sw.push(p.extracted_swirr);
			if (Number.isFinite(p.max_pc)) g.pc.push(p.max_pc);
		}
		const rows: Row[] = [...acc.values()].map((g) => ({
			rt: g.rt,
			method: g.method,
			n: g.sw.length,
			mean: g.sw.reduce((a, b) => a + b, 0) / g.sw.length,
			min: Math.min(...g.sw),
			max: Math.max(...g.sw),
			maxPc: g.pc.length ? g.pc.reduce((a, b) => a + b, 0) / g.pc.length : NaN
		}));
		const order: ScalMethod[] = ['micp', 'porous_plate', 'centrifuge', 'other'];
		rows.sort((a, b) => a.rt - b.rt || order.indexOf(a.method) - order.indexOf(b.method));
		// Spread of mean Swirr between methods within each RT
		const spreadByRt = new Map<number, number>();
		for (const r of rows) {
			const same = rows.filter((x) => x.rt === r.rt);
			if (same.length > 1) {
				const means = same.map((x) => x.mean);
				spreadByRt.set(r.rt, Math.max(...means) - Math.min(...means));
			}
		}
		return { rows, spreadByRt };
	});

	// Per-RT & Global mean Swirr presets from SCAL plugs for quick Rel-Perm / SWOF initialization
	const scalSwirrPresets = $derived.by(() => {
		const plugs = (projectData.swirrResult?.plugs ?? []).filter(
			(p) => p.included && p.extracted_swirr !== null && Number.isFinite(p.extracted_swirr)
		);
		if (plugs.length === 0)
			return [] as Array<{ key: string; label: string; value: number; rt?: number }>;
		const items: Array<{ key: string; label: string; value: number; rt?: number }> = [];
		const meanAll =
			plugs.reduce((acc, p) => acc + (p.extracted_swirr as number), 0) / plugs.length;
		items.push({
			key: 'global',
			label: `Field Mean (${fmtNum(meanAll, 3)})`,
			value: Number(meanAll.toFixed(3))
		});
		const byRt = new Map<number, number[]>();
		for (const p of plugs) {
			const rt = p.rt ?? 1;
			if (!byRt.has(rt)) byRt.set(rt, []);
			byRt.get(rt)!.push(p.extracted_swirr as number);
		}
		for (const [rt, vals] of [...byRt.entries()].sort((a, b) => a[0] - b[0])) {
			const m = vals.reduce((a, b) => a + b, 0) / vals.length;
			items.push({
				key: `rt-${rt}`,
				label: `RT ${rt} (${fmtNum(m, 3)})`,
				value: Number(m.toFixed(3)),
				rt
			});
		}
		return items;
	});

	async function computeScal() {
		if (projectData.relpermFluidSystem === 'three_phase') {
			await computeThreePhase();
			return;
		}
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		const sp = workbench.scalParams;
		const fs = activeTwoPhaseSystem;
		try {
			const amottVals = krTestsForProcess
				.map((t) => krNumOrNull(t.conditions?.amott_index))
				.filter((v): v is number => v !== null);
			const meanAmott = amottVals.length
				? amottVals.reduce((a, b) => a + b, 0) / amottVals.length
				: null;

			const relpermPayload: Record<string, any> = {
				fluid_system: fs,
				model: sp.model,
				swirr: sp.swirr,
				swcr: showSwcrSplit ? sp.swcr : null,
				sor: sp.sor,
				sgc: sp.sgc,
				sorg: sp.sorg,
				sgr: sp.sgr,
				krw_max: sp.krw_max,
				kro_max: sp.kro_max,
				krg_max: sp.krg_max,
				krog_max: projectData.relpermSyncKroEndpoint ? sp.kro_max : sp.krog_max,
				nw: sp.nw,
				no: sp.no,
				ng: sp.ng,
				nog: sp.nog,
				lam: sp.lam,
				lw: sp.lw,
				ew: sp.ew,
				tw: sp.tw,
				lo: sp.lo,
				eo: sp.eo,
				to: sp.to,
				lg: sp.lg,
				eg: sp.eg,
				tg: sp.tg,
				log: sp.log,
				eog: sp.eog,
				tog: sp.tog,
				mu_w: sp.mu_w,
				mu_o: sp.mu_o,
				mu_g: sp.mu_g,
				amott_index: meanAmott
			};

			const deckPromise =
				fs === 'gas_oil'
					? postJson<{
							table: Array<{ SG: number; KRG: number; KROG: number; PCOG: number }>;
							sgof_keyword: string;
						}>('/quick_pp/scal/sgof', {
							model: sp.model,
							swirr: sp.swirr,
							sgc: sp.sgc,
							sorg: sp.sorg,
							krg_max: sp.krg_max,
							krog_max: projectData.relpermSyncKroEndpoint ? sp.kro_max : sp.krog_max,
							ng: sp.ng,
							nog: sp.nog,
							lam: sp.lam,
							lg: sp.lg,
							eg: sp.eg,
							tg: sp.tg,
							log: sp.log,
							eog: sp.eog,
							tog: sp.tog,
							pcog_entry: sp.pcog_entry,
							pcog_exponent: sp.pcog_exponent,
							pcog_max: sp.pcog_max,
							n_points: sp.n_points
						})
					: fs === 'gas_water'
						? postJson<{ swgf_keyword: string }>('/quick_pp/scal/swgf', {
								model: sp.model,
								swirr: sp.swirr,
								swcr: showSwcrSplit ? sp.swcr : null,
								sgr: sp.sgr,
								krw_max: sp.krw_max,
								krg_max: sp.krg_max,
								nw: sp.nw,
								ng: sp.ng,
								lam: sp.lam,
								lw: sp.lw,
								ew: sp.ew,
								tw: sp.tw,
								lg: sp.lg,
								eg: sp.eg,
								tg: sp.tg,
								pc_entry: sp.pc_entry,
								pc_exponent: sp.pc_exponent,
								pc_max: sp.pc_max,
								n_points: sp.n_points
							})
						: postJson<{
								table: Array<{ SW: number; KRW: number; KROW: number; PCOW: number }>;
								swof_keyword: string;
							}>('/quick_pp/scal/swof', {
								model: sp.model,
								swirr: sp.swirr,
								swcr: showSwcrSplit ? sp.swcr : null,
								sor: sp.sor,
								krw_max: sp.krw_max,
								kro_max: sp.kro_max,
								nw: sp.nw,
								no: sp.no,
								lam: sp.lam,
								lw: sp.lw,
								ew: sp.ew,
								tw: sp.tw,
								lo: sp.lo,
								eo: sp.eo,
								to: sp.to,
								pc_entry: sp.pc_entry,
								pc_exponent: sp.pc_exponent,
								pc_max: sp.pc_max,
								allow_negative_pc: sp.allow_negative_pc,
								skjaeveland_params: sp.allow_negative_pc
									? { cw: sp.skj_cw, aw: sp.skj_aw, co: sp.skj_co, ao: sp.skj_ao }
									: null,
								n_points: sp.n_points
							});

			const [relpermRes, deckRes] = await Promise.all([
				postJson<{
					fluid_system: RelpermFluidSystem;
					model: string;
					data: Array<Record<string, number>>;
					welge?: any;
					craig?: any;
				}>('/quick_pp/scal/relperm', relpermPayload),
				deckPromise
			]);

			const rows = relpermRes.data || [];
			const prev = workbench.scalResult;
			if (fs === 'gas_oil') {
				workbench.scalResult = {
					...(prev ?? { sw: [], se: [], krw: [], kro: [], fw: [], swofTable: [], swofKeyword: '' }),
					fluid_system: 'gas_oil',
					sg: rows.map((r) => r.sg),
					sl: rows.map((r) => r.sl),
					sgn: rows.map((r) => r.sgn),
					krg: rows.map((r) => r.krg),
					krog: rows.map((r) => r.krog),
					fg: rows.map((r) => r.fg),
					welge: relpermRes.welge ?? null,
					craig: null,
					sgofTable: (deckRes as any).table ?? [],
					sgofKeyword: (deckRes as any).sgof_keyword ?? ''
				};
			} else if (fs === 'gas_water') {
				workbench.scalResult = {
					...(prev ?? { sw: [], se: [], krw: [], kro: [], fw: [], swofTable: [], swofKeyword: '' }),
					fluid_system: 'gas_water',
					sw: rows.map((r) => r.sw),
					sg: rows.map((r) => r.sg),
					se: rows.map((r) => r.swn),
					krw: rows.map((r) => r.krw),
					krg: rows.map((r) => r.krg),
					fw: rows.map((r) => r.fw),
					fg: rows.map((r) => r.fg),
					welge: relpermRes.welge ?? null,
					craig: null,
					swgfKeyword: (deckRes as any).swgf_keyword ?? ''
				};
			} else {
				workbench.scalResult = {
					...(prev ?? { sw: [], se: [], krw: [], kro: [], fw: [], swofTable: [], swofKeyword: '' }),
					fluid_system: 'water_oil',
					sw: rows.map((r) => r.sw),
					se: rows.map((r) => r.swn),
					krw: rows.map((r) => r.krw),
					kro: rows.map((r) => r.kro),
					fw: rows.map((r) => r.fw),
					welge: relpermRes.welge ?? null,
					craig: relpermRes.craig ?? null,
					swofTable: (deckRes as any).table ?? [],
					swofKeyword: (deckRes as any).swof_keyword ?? ''
				};
			}
			relpermPendingSave = true;
		} catch (e: any) {
			projectData.error = e?.message || 'SCAL Rel-Perm calculation error';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	async function computeThreePhase() {
		isComputingExtra = true;
		projectData.error = null;
		const sp = workbench.scalParams;
		try {
			const tpRes = await postJson<any>('/quick_pp/scal/three_phase', {
				model: projectData.relpermThreePhaseModel,
				n_grid: 21,
				swof: {
					model: sp.model,
					swirr: sp.swirr,
					swcr: showSwcrSplit ? sp.swcr : null,
					sor: sp.sor,
					krw_max: sp.krw_max,
					kro_max: sp.kro_max,
					nw: sp.nw,
					no: sp.no,
					lam: sp.lam,
					lw: sp.lw,
					ew: sp.ew,
					tw: sp.tw,
					lo: sp.lo,
					eo: sp.eo,
					to: sp.to
				},
				sgof: {
					model: sp.model,
					swirr: sp.swirr,
					sgc: sp.sgc,
					sorg: sp.sorg,
					krg_max: sp.krg_max,
					krog_max: projectData.relpermSyncKroEndpoint ? sp.kro_max : sp.krog_max,
					ng: sp.ng,
					nog: sp.nog,
					lam: sp.lam,
					lg: sp.lg,
					eg: sp.eg,
					tg: sp.tg,
					log: sp.log,
					eog: sp.eog,
					tog: sp.tog
				}
			});
			workbench.scalResult = {
				...(workbench.scalResult ?? {
					sw: [],
					se: [],
					krw: [],
					kro: [],
					fw: [],
					swofTable: [],
					swofKeyword: ''
				}),
				threePhase: tpRes
			};
		} catch (e: any) {
			projectData.error = e?.message || '3-Phase Rel-Perm calculation error';
		} finally {
			isComputingExtra = false;
		}
	}

	async function computeUncertaintyEnvelope() {
		isComputingExtra = true;
		projectData.error = null;
		const sp = workbench.scalParams;
		const fs = activeTwoPhaseSystem;
		try {
			const sampleEps = wellData.projectScalKrQc
				.filter((q) => normFluidSystem(q.fluid_system) === fs)
				.map((q) => q.endpoints);
			const uncRes = await postJson<any>('/quick_pp/scal/uncertainty', {
				fluid_system: fs,
				rt_fit: { ...sp, krog_max: projectData.relpermSyncKroEndpoint ? sp.kro_max : sp.krog_max },
				sample_endpoints: sampleEps.length > 0 ? sampleEps : null
			});
			workbench.scalResult = {
				...(workbench.scalResult ?? {
					sw: [],
					se: [],
					krw: [],
					kro: [],
					fw: [],
					swofTable: [],
					swofKeyword: ''
				}),
				uncertainty: uncRes
			};
			projectData.relpermShowUncertainty = true;
		} catch (e: any) {
			projectData.error = e?.message || 'Uncertainty envelope error';
		} finally {
			isComputingExtra = false;
		}
	}

	async function computeHysteresisPreview() {
		isComputingExtra = true;
		projectData.error = null;
		const sp = workbench.scalParams;
		try {
			const hRes = await postJson<any>('/quick_pp/scal/hysteresis', {
				land_c: projectData.relpermHysteresisLandC,
				model: projectData.relpermHysteresisModel,
				s_rev: Math.min(0.65, Math.max(0.25, 1.0 - sp.swirr - sp.sorg - 0.05)),
				s_min: sp.sgc,
				s_max: Math.max(0.3, 1.0 - sp.swirr),
				kr_drain_max: sp.krg_max,
				kr_imb_max: Math.max(0.2, sp.krg_max * 0.85),
				n_drain: sp.ng,
				n_imb: sp.ng + 0.5
			});
			workbench.scalResult = {
				...(workbench.scalResult ?? {
					sw: [],
					se: [],
					krw: [],
					kro: [],
					fw: [],
					swofTable: [],
					swofKeyword: ''
				}),
				hysteresis: hRes
			};
			projectData.relpermShowHysteresis = true;
			relpermPendingSave = true;
		} catch (e: any) {
			projectData.error = e?.message || 'Hysteresis preview error';
		} finally {
			isComputingExtra = false;
		}
	}

	/** Copy the current model parameters into the active rock-type set (marked as edited if changed). */
	function storeActiveRelpermSet() {
		const key = workbench.relpermActiveRt || 'all';
		const fs = activeTwoPhaseSystem;
		const sp = workbench.scalParams as Record<string, any>;
		const prev = activeRtSetsMap[key];
		const shapeKeys =
			fs === 'gas_oil' ? OG_SHAPE_KEYS : fs === 'gas_water' ? GW_SHAPE_KEYS : OW_SHAPE_KEYS;
		const next: RelpermRtSet = {
			...(prev ?? {}),
			fluid_system: fs,
			model: sp.model,
			objective: projectData.relpermFitObjective,
			swirr: sp.swirr,
			swcr: showSwcrSplit ? sp.swcr : null,
			sor: sp.sor,
			sgc: sp.sgc,
			sorg: sp.sorg,
			sgr: sp.sgr,
			krw_max: sp.krw_max,
			kro_max: sp.kro_max,
			krg_max: sp.krg_max,
			krog_max: projectData.relpermSyncKroEndpoint ? sp.kro_max : sp.krog_max,
			source: prev?.source ?? 'edited',
			saved_at: new Date().toISOString()
		};
		for (const k of shapeKeys) (next as Record<string, any>)[k] = sp[k];
		const compareKeys =
			fs === 'gas_oil'
				? ['model', 'swirr', 'sgc', 'sorg', 'krg_max', 'krog_max', ...OG_SHAPE_KEYS]
				: fs === 'gas_water'
					? ['model', 'swirr', 'sgr', 'krw_max', 'krg_max', ...GW_SHAPE_KEYS]
					: ['model', 'swirr', 'swcr', 'sor', 'krw_max', 'kro_max', ...OW_SHAPE_KEYS];
		const changed =
			!prev ||
			compareKeys.some(
				(k) => (prev as Record<string, any>)[k] !== (next as Record<string, any>)[k]
			);
		if (changed) next.source = 'edited';
		setActiveRtSetsMap({ ...activeRtSetsMap, [key]: next });
	}

	async function saveRelpermParams() {
		const pid = workbench.projectId;
		const wid = workbench.wellId;
		if (!pid) {
			relpermPendingSave = false;
			return;
		}
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		try {
			storeActiveRelpermSet();
			await projectData.persistProjectParams([], ['relperm']);
			if (wid) {
				const extraConfig: Record<string, any> = {
					scal_params: { ...workbench.scalParams }
				};
				const cfgRes = await postJson<any>(
					`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/wells/${encodeURIComponent(wid)}/config`,
					{ extra: extraConfig }
				);
				if (cfgRes?.config) {
					wellData.config = { ...wellData.config, ...cfgRes.config };
				} else {
					wellData.config = { ...wellData.config, ...extraConfig };
				}
			}
			relpermPendingSave = false;
			const sysLbl =
				activeTwoPhaseSystem === 'gas_oil'
					? 'Gas–Oil'
					: activeTwoPhaseSystem === 'gas_water'
						? 'Gas–Water'
						: 'Water–Oil';
			const label =
				workbench.relpermActiveRt === 'all' ? 'field set' : `RT ${workbench.relpermActiveRt}`;
			wellData.lastSavedMessage = `Saved ${sysLbl} Rel-Perm parameters (${label}) ✓`;
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to save Rel-Perm parameters';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	const activeDeckKeyword = $derived(
		activeTwoPhaseSystem === 'gas_oil'
			? (workbench.scalResult?.sgofKeyword ?? '')
			: activeTwoPhaseSystem === 'gas_water'
				? (workbench.scalResult?.swgfKeyword ?? '')
				: (workbench.scalResult?.swofKeyword ?? '')
	);
	const activeDeckName = $derived(
		activeTwoPhaseSystem === 'gas_oil'
			? 'SGOF'
			: activeTwoPhaseSystem === 'gas_water'
				? 'SWGF'
				: 'SWOF'
	);

	async function copySwofKeyword() {
		if (!activeDeckKeyword) return;
		await navigator.clipboard.writeText(activeDeckKeyword);
		copiedSwof = true;
		setTimeout(() => (copiedSwof = false), 2000);
	}

	function downloadSwofInc() {
		if (!activeDeckKeyword) return;
		const blob = new Blob([activeDeckKeyword], { type: 'text/plain;charset=utf-8;' });
		const url = URL.createObjectURL(blob);
		const a = document.createElement('a');
		a.href = url;
		a.download = `${workbench.projectId || 'FIELD_SCAL'}_${activeDeckName}.INC`;
		a.click();
		URL.revokeObjectURL(url);
	}

	const SHF_MODEL_META: Record<
		'leverett_j' | 'skelt_harrison' | 'cuddy',
		{ label: string; fitTitle: string; formula: string }
	> = {
		leverett_j: {
			label: 'Leverett-J',
			fitTitle: 'SCAL Leverett-J Curve Fit',
			formula: 'J = a · Swn^(-b)'
		},
		skelt_harrison: {
			label: 'Skelt-Harrison',
			fitTitle: 'SCAL Skelt-Harrison Pc Fit',
			formula: 'Sw = 1 - a·exp(-(b/(h+d))^c)'
		},
		cuddy: {
			label: 'Cuddy Bvw',
			fitTitle: 'SCAL Cuddy BVW Fit',
			formula: 'BVW = φ·Sw = a · Pc^(-b)'
		}
	};

	function applyActiveWellSwirrCurve(res: SwirrApplyResult | null) {
		const activeWell = workbench.wellId;
		if (!activeWell || !res?.data?.well_names?.length) return;
		const deptArr = wellData.curves['DEPT'] || wellData.curves['DEPTH'] || [];
		if (deptArr.length === 0) return;

		const mapByDepth = new Map<number, number | null>();
		const wNames = res.data.well_names;
		const dArr = res.data.depths;
		const swArr = res.data.swirr;
		for (let i = 0; i < wNames.length; i++) {
			if (wNames[i] === activeWell && dArr[i] !== null && dArr[i] !== undefined) {
				mapByDepth.set(Math.round(Number(dArr[i]) * 10000), swArr[i] ?? null);
			}
		}
		if (mapByDepth.size === 0) return;
		const newCurve = deptArr.map((d) => {
			const hit = mapByDepth.get(Math.round(d * 10000));
			return hit !== undefined && hit !== null ? hit : Number.NaN;
		});
		wellData.curves = {
			...wellData.curves,
			SWIRR: newCurve
		};
	}

	async function runAutoFit(autoFit: boolean = true) {
		if (!workbench.projectId) return;
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		try {
			if (autoFit) {
				projectData.swirrManualRuleOverride = false;
			}
			const pid = workbench.projectId;
			const token = projectData.beginSwirrRequest();
			const res = await postJson<SwirrFitResult>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/swirr/fit`,
				projectData.buildSwirrFitPayload(autoFit)
			);
			if (!projectData.isLatestSwirrRequest(token)) return; // superseded
			if (res.rules) projectData.swirrConfig.rules = res.rules;
			if ((res as any).provenance) {
				projectData.setModuleProvenance('swirr_corr', (res as any).provenance);
			}
			projectData.applySwirrFitResponse(res, pid, autoFit);
			void projectData.persistProjectParams([], ['swirr-corr', 'shf']);
		} catch (e: any) {
			projectData.error = e?.message || 'Swirr correlation fit failed';
		} finally {
			projectData.isComputingMultiWell = false;
		}
	}

	async function computeSwirrAndPc() {
		if (!workbench.projectId) return;
		isApplying = true;
		projectData.isComputingMultiWell = true;
		projectData.error = null;
		try {
			const pid = workbench.projectId;
			const autoFit = !projectData.swirrManualRuleOverride;
			const token = projectData.beginSwirrRequest();
			const fitRes = await postJson<SwirrFitResult>(
				`/quick_pp/workspace/projects/${encodeURIComponent(pid)}/swirr/fit`,
				projectData.buildSwirrFitPayload(autoFit)
			);
			if (!projectData.isLatestSwirrRequest(token)) return; // superseded
			if (fitRes.rules) projectData.swirrConfig.rules = fitRes.rules;
			// Client pipeline applies the method/cycle group, so the rules sent to /swirr/apply
			// below are fitted on the selected group only.
			projectData.applySwirrFitResponse(fitRes, pid, autoFit);

			const applyRes = await postJson<SwirrApplyResult>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/swirr/apply`,
				{
					well_names:
						projectData.selectedWellNames.length > 0
							? projectData.selectedWellNames
							: null,
					config: projectData.swirrConfig,
					phie_col: projectData.swirrInputCols.phieCol,
					perm_col: projectData.swirrInputCols.permCol,
					rt_col: projectData.swirrInputCols.rtCol,
					drt_method: projectData.drtMethod,
					cutoffs: projectData.activeDrtCutoffs,
					save: false
				}
			);
			projectData.swirrApplyResult = applyRes;
			if ((applyRes as any).provenance) {
				projectData.setModuleProvenance('swirr_corr', (applyRes as any).provenance);
			}
			projectData.markMultiWellComputed('swirr-corr');
			void projectData.persistProjectParams([], ['swirr-corr', 'shf']);
			applyActiveWellSwirrCurve(applyRes);
		} catch (e: any) {
			projectData.error = e?.message || 'Failed to compute Swirr & Pc fit';
		} finally {
			isApplying = false;
			projectData.isComputingMultiWell = false;
		}
	}

	let scalRelpermProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const isDynamic = workbench.scalSubMode !== 'static';
		const backendEnv = projectData.getModuleProvenance('swirr_corr');
		if (!isDynamic && backendEnv) return backendEnv;
		const cfg = projectData.swirrConfig;
		const relModel = workbench.scalParams.model ?? 'corey';
		return {
			module: 'swirr_corr',
			method: isDynamic ? `relperm_${relModel}` : `swirr_${cfg.equationType}`,
			basis: projectData.poroSatBasis ?? 'total',
			ssot_anchor: 'mw-standalone-scal-relperm',
			ssot_anchors: [
				'mw-standalone-scal-relperm',
				'method-scal-pc-swirr',
				'method-relperm-and-swof'
			],
			triggered_by: 'ui',
			saved: null,
			params_used: isDynamic
				? {
						relperm_model: { value: relModel, origin: 'user' },
						swirr_endpoint: { value: workbench.scalParams.swirr, origin: 'user' },
						sor_endpoint: { value: workbench.scalParams.sor, origin: 'user' },
						deck_validation: { value: 'GATE-11 ASCII monotonic check', origin: 'default' }
					}
				: {
						equation_type: { value: cfg.equationType, origin: 'user' },
						extraction_mode: { value: cfg.extractionMode, origin: 'user' },
						pc_domain: { value: cfg.pcDomain ?? 'lab', origin: 'user' },
						reference_pc_psi: { value: cfg.referencePcPsi, origin: 'user' },
						fit_scope: { value: cfg.fitScope, origin: 'user' }
					},
			units: { reference_pc_psi: 'psi', SWIRR: 'v/v' }
		};
	});

	async function saveAllWells() {
		if (!workbench.projectId || !projectData.hasPendingMultiWell('swirr-corr')) return;
		await projectData.saveMultiWellComputed('swirr-corr');
		await projectData.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	function setPcDomain(domain: 'lab' | 'reservoir') {
		if ((projectData.swirrConfig.pcDomain ?? 'lab') === domain) return;
		projectData.swirrConfig.pcDomain = domain;
		projectData.swirrManualRuleOverride = false;
		void projectData.ensureSwirrDataLoaded(true);
	}

	function setExtractionMode(mode: SwirrExtractionMode) {
		if (projectData.swirrConfig.extractionMode === mode) return;
		projectData.swirrConfig.extractionMode = mode;
		projectData.swirrManualRuleOverride = false;
	}

	function setEquationType(eq: SwirrEquationType) {
		if (projectData.swirrConfig.equationType === eq) return;
		projectData.swirrConfig.equationType = eq;
		projectData.swirrManualRuleOverride = false;
		workbench.swirrCrossplotTab = 'swirr-corr';
	}

	function setFitScope(scope: SwirrFitScope) {
		if (projectData.swirrConfig.fitScope === scope) return;
		projectData.swirrConfig.fitScope = scope;
		workbench.swirrCrossplotTab = 'swirr-corr';
	}

	function updateRuleCoeff(scopeKey: string, field: 'a' | 'b' | 'c', rawVal: string) {
		const num = parseFloat(rawVal);
		if (!Number.isFinite(num)) return;
		const existing = projectData.swirrConfig.rules[scopeKey];
		if (!existing) return;
		projectData.swirrManualRuleOverride = true;
		projectData.swirrConfig.rules = {
			...projectData.swirrConfig.rules,
			[scopeKey]: {
				...existing,
				[field]: num
			}
		};
		workbench.swirrCrossplotTab = 'swirr-corr';
		projectData.recomputeSwirrClientSide(false);
	}

	function copyRuleParams(targetScope: string, sourceScope: string) {
		const rules = projectData.swirrConfig.rules || {};
		const src = rules[sourceScope];
		if (!src) return;
		projectData.swirrManualRuleOverride = true;
		const curTarget = rules[targetScope] || { scope: targetScope, a: 0.28, b: 0.35, count: 0 };
		projectData.swirrConfig.rules = {
			...rules,
			[targetScope]: {
				...curTarget,
				a: src.a,
				b: src.b,
				c: src.c ?? null,
				scope: targetScope,
				count: curTarget.count ?? 0
			}
		};
		workbench.swirrCrossplotTab = 'swirr-corr';
		projectData.recomputeSwirrClientSide(false);
	}

	const activeScalFit = $derived(
		projectData.scalFitResult ??
			(projectData.shfResult?.calibration_source !== 'pseudo_j'
				? projectData.shfResult
				: null)
	);

	function copyShfFitParams(targetRf: string, sourceRf: string) {
		const scalRes = activeScalFit;
		const fits = scalRes?.fits || {};
		const src = fits[sourceRf];
		if (!src || !scalRes) return;
		projectData.shfManualFitOverride = true;
		const curTarget = fits[targetRf] || { a: 0.1, b: 1.5, count: 0 };
		const nextFits = {
			...fits,
			[targetRf]: {
				...curTarget,
				a: src.a,
				b: src.b,
				c: src.c,
				d: src.d,
				...(src.swr !== undefined
					? {
							swr: src.swr,
							swr_lo: src.swr_lo,
							swr_hi: src.swr_hi,
							swr_prior: src.swr_prior,
							swr_resolved: src.swr_resolved,
							swr_fixed: src.swr_fixed
						}
					: {}),
				count: curTarget.count ?? 0
			}
		};
		const isSwMode = (projectData.shfParams.jSatMode ?? 'swn') === 'sw';
		const scalModel =
			scalRes.model === 'choo' ? projectData.shfParams.model : scalRes.model;
		projectData.scalFitResult = {
			...scalRes,
			model: scalModel,
			fits: nextFits,
			fits_swn: isSwMode ? scalRes.fits_swn : nextFits,
			fits_sw: isSwMode ? nextFits : scalRes.fits_sw
		};
		if ((projectData.shfParams.calibrationSource ?? 'scal') === 'scal' && projectData.shfResult) {
			projectData.shfResult = {
				...projectData.shfResult,
				fits: nextFits,
				fits_swn: isSwMode ? projectData.shfResult.fits_swn : nextFits,
				fits_sw: isSwMode ? nextFits : projectData.shfResult.fits_sw
			};
			projectData.shfSavedFits = {
				model: projectData.shfParams.model,
				calibration_source: 'scal',
				fit_scope: projectData.shfParams.fitScope ?? 'per_rt',
				j_sat_mode: projectData.shfParams.jSatMode ?? 'swn',
				fits: { ...nextFits }
			};
		}
		workbench.swirrCrossplotTab = 'scal-fit';
		void projectData.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	function selectShfModel(m: 'leverett_j' | 'skelt_harrison' | 'cuddy') {
		projectData.shfParams.model = m;
		projectData.shfManualFitOverride = false;
		workbench.swirrCrossplotTab = 'scal-fit';
		projectData.recomputeScalFitsFromPlugs(true);
	}

	function updateShfFitParam(
		rf: string,
		paramKey: 'a' | 'b' | 'c' | 'd' | 'swr',
		rawVal: string
	) {
		const parsed = Number(rawVal);
		const scalRes = activeScalFit;
		const existingFits = scalRes?.fits;
		if (!Number.isFinite(parsed) || !existingFits || !scalRes) return;
		const num = paramKey === 'swr' ? Math.min(0.95, Math.max(0, parsed)) : parsed;
		const isGlobalScope = (projectData.shfParams.fitScope ?? 'per_rt') === 'global';
		const baseEntry =
			existingFits[rf] ?? existingFits['1'] ?? Object.values(existingFits)[0];
		if (!baseEntry) return;
		projectData.shfManualFitOverride = true;
		let nextFits: Record<string, any>;
		if (isGlobalScope) {
			nextFits = Object.fromEntries(
				Object.entries(existingFits).map(([k, entry]) => [
					k,
					{ ...entry, [paramKey]: num }
				])
			);
		} else {
			nextFits = {
				...existingFits,
				[rf]: {
					...baseEntry,
					[paramKey]: num
				}
			};
		}
		const isSwMode = (projectData.shfParams.jSatMode ?? 'swn') === 'sw';
		const scalModel =
			scalRes.model === 'choo' ? projectData.shfParams.model : scalRes.model;
		projectData.scalFitResult = {
			...scalRes,
			model: scalModel,
			fit_scope: projectData.shfParams.fitScope ?? 'per_rt',
			fits: nextFits,
			fits_swn: isSwMode ? scalRes.fits_swn : nextFits,
			fits_sw: isSwMode ? nextFits : scalRes.fits_sw
		};
		if ((projectData.shfParams.calibrationSource ?? 'scal') === 'scal' && projectData.shfResult) {
			projectData.shfResult = {
				...projectData.shfResult,
				fit_scope: projectData.shfParams.fitScope ?? 'per_rt',
				fits: nextFits,
				fits_swn: isSwMode ? projectData.shfResult.fits_swn : nextFits,
				fits_sw: isSwMode ? nextFits : projectData.shfResult.fits_sw
			};
			projectData.shfSavedFits = {
				model: projectData.shfParams.model,
				calibration_source: 'scal',
				fit_scope: projectData.shfParams.fitScope ?? 'per_rt',
				j_sat_mode: projectData.shfParams.jSatMode ?? 'swn',
				fits: { ...nextFits }
			};
		}
		workbench.swirrCrossplotTab = 'scal-fit';
		void projectData.persistProjectParams([], ['swirr-corr', 'shf']);
	}

	let availableRtNumbers = $derived.by(() => {
		const nCut = (projectData.activeDrtCutoffs || []).length;
		const baseRts = Array.from({ length: Math.max(3, nCut + 1) }, (_, i) => i + 1);
		const plugRts = (projectData.swirrResult?.plugs ?? [])
			.map((p) => p.rt)
			.filter((r): r is number => typeof r === 'number' && Number.isFinite(r) && r >= 1);
		return Array.from(new Set([...baseRts, ...plugRts])).sort((a, b) => a - b);
	});

	function clearExcludedPlugs() {
		projectData.swirrConfig.excludedPlugIds = [];
		projectData.swirrManualRuleOverride = false;
		projectData.shfManualFitOverride = false;
		projectData.recomputeSwirrClientSide(true);
	}

	let displayedRules = $derived.by(() => {
		const rules = projectData.swirrConfig.rules || {};
		if (projectData.swirrConfig.fitScope === 'global') {
			return rules['global'] ? [['global', rules['global']] as const] : [];
		}
		const rtEntries = Object.entries(rules)
			.filter(([k]) => k !== 'global')
			.sort(([a], [b]) => Number(a) - Number(b));
		if (rtEntries.length > 0) return rtEntries;
		return rules['global'] ? [['global', rules['global']] as const] : [];
	});

	let availablePoroCurves = $derived.by(() => {
		const all = projectData.allCurves || [];
		const cands = ['PHIT', 'PHIE', 'POROSITY', 'POR', 'CPORE'].filter((c) => all.includes(c));
		return cands.length > 0 ? cands : ['PHIT', 'PHIE'];
	});

	let availablePermCurves = $derived.by(() => {
		const all = projectData.allCurves || [];
		const cands = ['PERM_TRANS', 'PERM', 'KLOGH', 'CPERM'].filter((c) => all.includes(c));
		return cands.length > 0 ? cands : ['PERM_TRANS', 'PERM'];
	});

	let availableRtCurves = $derived.by(() => {
		const all = projectData.allCurves || [];
		const cands = ['ROCK_FLAG', 'ROCK_FLAG_ML', 'ROCK_FLAG_CUTOFF', 'DRT'].filter((c) =>
			all.includes(c)
		);
		return cands.length > 0 ? cands : ['ROCK_FLAG', 'ROCK_FLAG_ML'];
	});
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<!-- Top Mode Switcher: Static SCAL (Swirr & Pc) vs Dynamic SCAL (Rel-Perm & SWOF) -->
	<div
		class="shrink-0 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5"
	>
		<div
			class="grid grid-cols-2 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5"
		>
			{#each [['static', '1. Swirr & Pc Fit (Static)'], ['relperm', '2. Rel-Perm & Decks (Dynamic)']] as [mKey, mLbl]}
				<button
					type="button"
					onclick={() => switchScalSubMode(mKey as 'static' | 'relperm')}
					class="h-6 rounded-xs px-2 text-[10.5px] font-semibold transition-colors {workbench.scalSubMode ===
					mKey
						? 'bg-[var(--accent-primary)] text-white shadow-2xs'
						: 'text-[var(--text-secondary)] hover:bg-slate-100 hover:text-[var(--text-primary)]'}"
				>
					{mLbl}
				</button>
			{/each}
		</div>
	</div>

	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator
			modules={workbench.scalSubMode === 'relperm' ? ['relperm'] : ['swirr-corr']}
		/>
		{#if workbench.scalSubMode === 'static'}
			<!-- Section 1: SCAL Reference Swirr Extraction -->
			<ParameterSection
				title="1. SCAL Reference Swirr Extraction"
				badge="{projectData.swirrConfig.referencePcPsi} psi"
				defaultOpen={false}
			>
				<p class="mb-2 text-[10.5px] leading-relaxed text-[var(--text-muted)]">
					Extract plug-level irreducible water saturation (<span
						class="mono-num font-semibold text-[var(--text-primary)]">Swirr</span
					>) from SCAL drainage curves at a reference capillary pressure.
				</p>

				<div class="mb-2">
					<span
						class="mb-1 block text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Capillary Pressure Domain
					</span>
					<div class="grid grid-cols-2 gap-1">
						{#each [['lab', 'Lab Pc (Measured)'], ['reservoir', 'Reservoir Pc (Converted)']] as [dKey, dLbl]}
							<button
								type="button"
								onclick={() => setPcDomain(dKey as 'lab' | 'reservoir')}
								class="h-6 rounded-sm border text-[10px] font-medium transition-colors {(projectData
									.swirrConfig.pcDomain ?? 'lab') === dKey
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{dLbl}
							</button>
						{/each}
					</div>
				</div>

				<div class="mb-2">
					<span
						class="mb-1 block text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Extraction Method
					</span>
					<div class="grid grid-cols-2 gap-1">
						{#each [['cutoff_pc', 'Max Pc Cutoff'], ['interp_pc', 'Interpolate @ Ref Pc']] as [mKey, mLbl]}
							<button
								type="button"
								onclick={() => setExtractionMode(mKey as SwirrExtractionMode)}
								class="h-6 rounded-sm border text-[10px] font-medium transition-colors {projectData
									.swirrConfig.extractionMode === mKey
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{mLbl}
							</button>
						{/each}
					</div>
				</div>

				<NumericScrubber
					label="Reference / Cutoff Pc"
					unit="psi"
					min={5}
					max={5000}
					step={5}
					decimals={1}
					bind:value={projectData.swirrConfig.referencePcPsi}
					onchange={() => {
						projectData.swirrManualRuleOverride = false;
					}}
				/>

				{#if projectData.swirrResult}
					<div
						class="mt-2 flex items-center justify-between rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[10px]"
					>
						<div class="flex items-center gap-1.5">
							<span class="text-[var(--text-secondary)]">Valid Plugs:</span>
							<span class="mono-num font-bold text-[var(--accent-primary)]">
								{projectData.swirrResult.valid_plug_count} / {projectData
									.swirrResult.total_plug_count}
							</span>
						</div>
						<div class="flex items-center gap-1.5">
							{#if projectData.swirrConfig.excludedPlugIds.length > 0}
								<span
									class="rounded-xs bg-amber-100 px-1 py-0.5 font-mono text-[9px] font-semibold text-amber-800"
								>
									{projectData.swirrConfig.excludedPlugIds.length} excl
								</span>
								<button
									type="button"
									class="text-[9.5px] font-medium text-blue-700 hover:underline"
									onclick={clearExcludedPlugs}
								>
									Reset
								</button>
							{:else}
								<button
									type="button"
									onclick={() => (workbench.swirrCrossplotTab = 'pc-qc')}
									class="text-[9.5px] font-medium text-blue-700 hover:underline"
								>
									Inspect Pc vs Sw →
								</button>
							{/if}
						</div>
					</div>
				{/if}
			</ParameterSection>

			<!-- Section 2: Swirr Correlation Model & Fit -->
			<ParameterSection
				title="2. Swirr Correlation Fit"
				badge={projectData.swirrConfig.equationType === 'rqi_power'
					? 'a·√(k/φ)^(-b)'
					: projectData.swirrConfig.equationType === 'semilog_k'
						? 'a - b·log10(k)'
						: 'a·φ^b / k^c'}
				defaultOpen={false}
			>
				<div
					class="mb-2 rounded-xs border border-blue-200 bg-blue-50/70 p-1.5 text-[10px] text-blue-950"
				>
					<div class="flex items-center justify-between font-semibold">
						<span>DRT Method: {projectData.drtMethod.toUpperCase()}</span>
						<button
							type="button"
							onclick={() => (workbench.swirrCrossplotTab = 'scal-drt')}
							class="text-[9.5px] font-bold text-blue-700 underline hover:text-blue-900"
							title="View SCAL plugs on Porosity vs. Permeability crossplot with DRT cutoff lines"
						>
							Poro-Perm Crossplot →
						</button>
					</div>
					<div class="mt-0.5 text-[9.5px] text-blue-800">
						{#if projectData.activeDrtCutoffs.length > 0}
							{@const sortedCutoffs = [...projectData.activeDrtCutoffs].sort(
								(a, b) => a - b
							)}
							Cutoffs: [{sortedCutoffs.join(', ')}]
							{#if projectData.drtMethod === 'lucia' || projectData.drtMethod === 'vshale'}
								· RT 1: &lt;{sortedCutoffs[0]} | RT {sortedCutoffs.length + 1} (Non-Res):
								≥{sortedCutoffs[sortedCutoffs.length - 1]}
							{:else}
								· RT 1: ≥{sortedCutoffs[sortedCutoffs.length - 1]} | RT {sortedCutoffs.length +
									1} (Non-Res): &lt;{sortedCutoffs[0]}
							{/if}
						{:else}
							Cutoffs: []
						{/if}
					</div>
				</div>

				<div class="mb-2">
					<label
						for="swirr-eq-select"
						class="mb-1 block text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Correlation Equation
					</label>
					<select
						id="swirr-eq-select"
						class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 font-mono text-[10.5px] text-[var(--text-primary)] focus:border-[var(--accent-primary)] focus:outline-none"
						value={projectData.swirrConfig.equationType}
						onchange={(e) =>
							setEquationType(e.currentTarget.value as SwirrEquationType)}
					>
						<option value="rqi_power">RQI Power-Law: a · √(k/φ)^(-b)</option>
						<option value="semilog_k">Semi-Log Perm: a - b · log10(k)</option>
						<option value="timur">Timur: a · (φ^b / k^c)</option>
					</select>
				</div>

				<div class="mb-2">
					<span
						class="mb-1 block text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
					>
						Fit Scope
					</span>
					<div class="grid grid-cols-2 gap-1">
						{#each [['global', 'Global Fit (All RTs)'], ['per_rt', 'Per Rock Type (RT 1..N)']] as [sKey, sLbl]}
							<button
								type="button"
								onclick={() => setFitScope(sKey as SwirrFitScope)}
								class="h-6 rounded-sm border text-[10px] font-medium transition-colors {projectData
									.swirrConfig.fitScope === sKey
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{sLbl}
							</button>
						{/each}
					</div>
				</div>

				<div class="grid grid-cols-2 gap-2">
					<NumericScrubber
						label="Swirr Min"
						unit="v/v"
						min={0.005}
						max={0.4}
						step={0.005}
						decimals={3}
						bind:value={projectData.swirrConfig.swirrMin}
					/>
					<NumericScrubber
						label="Swirr Max"
						unit="v/v"
						min={0.3}
						max={0.99}
						step={0.01}
						decimals={2}
						bind:value={projectData.swirrConfig.swirrMax}
					/>
				</div>

				<div
					class="mt-2 mb-1 flex items-center justify-between text-[10px] text-[var(--text-secondary)]"
				>
					<span class="font-semibold text-[var(--text-primary)]"
						>Swirr Fit Coefficients</span
					>
					<button
						type="button"
						disabled={projectData.isComputingMultiWell}
						onclick={() => {
							workbench.swirrCrossplotTab = 'swirr-corr';
							void runAutoFit(true);
						}}
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-primary)] hover:bg-blue-50 hover:text-[var(--accent-primary)] disabled:opacity-50"
					>
						{projectData.isComputingMultiWell ? 'Fitting...' : 'Reset Auto-Fit'}
					</button>
				</div>

				{#if displayedRules.length > 0}
					<div class="overflow-x-auto border border-[var(--border-hairline)]">
						<table class="w-full border-collapse text-left text-[11px]">
							<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
								<tr class="h-6 border-b border-[var(--border-hairline)]">
									<th class="px-1.5 font-semibold">Scope</th>
									<th class="px-1 text-right font-semibold">a</th>
									<th class="px-1 text-right font-semibold">b</th>
									{#if projectData.swirrConfig.equationType === 'timur'}
										<th class="px-1 text-right font-semibold">c</th>
									{/if}
									<th class="px-1 text-right font-semibold">RMSE</th>
									<th
										class="px-1 text-right font-semibold"
										title="Fit R² = max(0, 1 − SS_res/SS_tot) on extracted Swirr (floored at 0 for nonlinear/clamped/edited curves; check RMSE for misfit)."
									>
										R²
									</th>
									<th
										class="px-1 text-center font-semibold"
										title="Copy parameters from another RT or Global">Copy</th
									>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each displayedRules as [scopeKey, rule] (scopeKey)}
									{@const isGlobal = scopeKey === 'global'}
									{@const rtColor = isGlobal
										? '#0F172A'
										: getRockTypeColor(Number(scopeKey))}
									{@const isNoSample =
										!isGlobal && (!rule.count || rule.count === 0)}
									{@const isNonRes =
										!isGlobal &&
										Number(scopeKey) > projectData.activeDrtCutoffs.length}
									<tr class="h-6 {isNoSample ? 'bg-amber-50/30' : ''}">
										<td class="px-1.5 font-semibold whitespace-nowrap">
											<span
												class="mr-1 inline-block h-2 w-2 rounded-full"
												style="background:{rtColor}"
											></span>{isGlobal ? 'Global' : `RT ${scopeKey}`}
											{#if isNoSample}
												<span
													class="py-0.2 ml-1 rounded-xs bg-amber-100 px-1 text-[8.5px] font-medium text-amber-800"
													title="No SCAL samples in this RT. You can manually adjust parameters or copy from another RT."
													>n=0</span
												>
											{/if}
											{#if isNonRes}
												<span
													class="ml-0.5 text-[8px] font-medium text-slate-400"
													title="Sub-cutoff Non-Reservoir Rock Type"
													>Non-Res</span
												>
											{/if}
										</td>
										<td class="px-1 text-right">
											<input
												type="number"
												step="0.01"
												value={roundInputNum(rule.a, 4)}
												onchange={(e) =>
													updateRuleCoeff(
														scopeKey,
														'a',
														e.currentTarget.value
													)}
												class="mono-num h-5 w-14 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
											/>
										</td>
										<td class="px-1 text-right">
											<input
												type="number"
												step="0.01"
												value={roundInputNum(rule.b, 4)}
												onchange={(e) =>
													updateRuleCoeff(
														scopeKey,
														'b',
														e.currentTarget.value
													)}
												class="mono-num h-5 w-14 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
											/>
										</td>
										{#if projectData.swirrConfig.equationType === 'timur'}
											<td class="px-1 text-right">
												<input
													type="number"
													step="0.01"
													value={roundInputNum(rule.c ?? 0.5, 4)}
													onchange={(e) =>
														updateRuleCoeff(
															scopeKey,
															'c',
															e.currentTarget.value
														)}
													class="mono-num h-5 w-12 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
												/>
											</td>
										{/if}
										<td class="mono-num px-1 text-right text-[10px]">
											{rule.rmse != null && rule.count && rule.count > 0
												? fmtNum(rule.rmse, 3)
												: '—'}
										</td>
										<td
											class="mono-num px-1 text-right text-[10px] font-medium {rule.r2 != null && rule.count && rule.count > 0 ? metricCardToneClass(gradeR2Parity(rule.r2)) : ''}"
											title="Fit R² = max(0, 1 − SS_res/SS_tot) floored at 0; check RMSE for absolute Swirr misfit."
										>
											{rule.r2 != null && rule.count && rule.count > 0
												? fmtNum(rule.r2, 3)
												: '—'}
										</td>
										<td class="px-1 text-center">
											<select
												class="h-4.5 rounded-xs border border-dashed border-slate-300 bg-white px-0.5 text-[9px] text-slate-700 hover:border-blue-400 focus:outline-none"
												title="Copy fitted parameters from another Rock Type or Global"
												onchange={(e) => {
													const src = e.currentTarget.value;
													if (src) copyRuleParams(scopeKey, src);
													e.currentTarget.value = '';
												}}
											>
												<option value="">Copy...</option>
												{#if !isGlobal}
													<option value="global">From Global</option>
												{/if}
												{#each displayedRules as [otherKey] (otherKey)}
													{#if otherKey !== scopeKey}
														<option value={otherKey}
															>From {otherKey === 'global'
																? 'Global'
																: `RT ${otherKey}`}</option
														>
													{/if}
												{/each}
											</select>
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				{/if}
			</ParameterSection>

			<!-- Section 3: SCAL J / Pc Curve Fit -->
			{#if true}
				{@const activeShfModel = projectData.shfParams.model}
				{@const isSwMode = (projectData.shfParams.jSatMode ?? 'swn') === 'sw'}
				{@const activeShfFormula =
					activeShfModel === 'leverett_j'
						? isSwMode
							? 'J = a · ((Sw − Swr)/(1 − Swr))^(-b)'
							: 'J = a · Swn^(-b)'
						: SHF_MODEL_META[activeShfModel].formula}
				<ParameterSection
					title="3. SCAL J / Pc Curve Fit"
					badge={activeShfFormula}
					defaultOpen={false}
				>
					<div class="grid grid-cols-3 gap-1">
						{#each [['leverett_j', 'Leverett-J'], ['skelt_harrison', 'Skelt-Harrison'], ['cuddy', 'Cuddy Bvw']] as [m, lbl]}
							<button
								type="button"
								onclick={() => selectShfModel(m as any)}
								class="h-6 rounded-sm border text-[10px] font-medium {projectData
									.shfParams.model === m
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{lbl}
							</button>
						{/each}
					</div>

					<div class="mt-2">
						<span
							class="mb-1 block text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
						>
							Fit Scope
						</span>
						<div class="grid grid-cols-2 gap-1">
							{#each [['global', 'Global Fit (1 Shared Curve)'], ['per_rt', 'Per Rock Type (RT 1..N)']] as [sKey, sLbl]}
								<button
									type="button"
									onclick={() => {
										workbench.swirrCrossplotTab = 'scal-fit';
										projectData.setShfFitScope(sKey as 'global' | 'per_rt');
									}}
									class="h-6 rounded-sm border text-[10px] font-medium transition-colors {(projectData
										.shfParams.fitScope ?? 'per_rt') === sKey
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
								>
									{sLbl}
								</button>
							{/each}
						</div>
					</div>

										<!--– Per-fluid-system IFT / θ table –-->
					{@const detectedSystems = [
						...new Set(
							(projectData.swirrResult?.plugs ?? []).map((p) => p.fluid_system ?? 'air_brine')
						)
					] as ScalFluidSystem[]}
					{@const shownSystems = [
						...detectedSystems.filter((s) => s !== 'reservoir'),
						'reservoir' as ScalFluidSystem
					]}
					{@const fluidOverridesMap = projectData.scalFluidLabOverrides ?? {}}
					<div class="mt-2 overflow-hidden rounded-sm border border-[var(--border-hairline)]">
						<div class="bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[9.5px] font-semibold text-[var(--text-primary)] flex items-center justify-between">
							<span>IFT / Contact Angle (per Fluid System)</span>
							{#if Object.keys(fluidOverridesMap).length > 0}
								<button
									type="button"
									onclick={() => {
										projectData.scalFluidLabOverrides = {};
										projectData.shfManualFitOverride = false;
										projectData.recomputeSwirrClientSide(
											!projectData.swirrManualRuleOverride,
											true
										);
									}}
									class="text-[9px] font-medium text-blue-600 hover:underline"
									title="Reset all fluid system overrides to defaults"
								>Reset All</button>
							{/if}
						</div>
						<table class="w-full border-collapse text-left text-[9px]">
							<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
								<tr class="border-b border-[var(--border-hairline)]">
									<th class="px-1 py-0.5 font-semibold">System</th>
									<th class="px-1 py-0.5 text-right font-semibold" title="Lab interfacial tension (dyn/cm)">σ (dyn/cm)</th>
									<th class="px-1 py-0.5 text-right font-semibold" title="Lab contact angle (degrees)">θ (°)</th>
									<th class="px-1 py-0.5 text-right font-semibold" title="σ·|cosθ| (dyn/cm)">σ·cosθ</th>
									<th class="w-5 px-0.5 py-0.5 text-center font-semibold" title="N plugs with this fluid system">N</th>
									<th class="w-5 px-0.5"></th>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each shownSystems as sys (sys)}
									{@const isRes = sys === 'reservoir'}
									{@const defaults = isRes
										? { iftLab: projectData.shfParams.ift, thetaLab: projectData.shfParams.theta }
										: SCAL_FLUID_DEFAULT_PARAMS[sys]}
									{@const override = isRes ? null : fluidOverridesMap[sys]}
									{@const iftVal = override?.iftLab ?? defaults.iftLab}
									{@const thetaVal = override?.thetaLab ?? defaults.thetaLab}
									{@const iftCos = Math.max(1e-4, iftVal * Math.abs(Math.cos((thetaVal * Math.PI) / 180)))}
									{@const nPlugs = isRes ? 0 : (projectData.swirrResult?.plugs ?? []).filter((p) => (p.fluid_system ?? 'air_brine') === sys).length}
									{@const hasOverride = !isRes && override != null}
									{@const sysLabel = isRes ? 'σ_res / θ_res (Reservoir)' : (SCAL_FLUID_SYSTEM_OPTIONS.find((o) => o.key === sys)?.shortLabel ?? sys)}
									<tr class="h-6 {isRes ? 'bg-blue-50/60' : ''}">
										<td class="px-1 py-0 text-[9px] {isRes ? 'font-semibold text-blue-800' : 'text-[var(--text-primary)]'}">
											{sysLabel}
										</td>
										<td class="px-0.5 py-0 text-right">
											{#if isRes}
												<input
													type="number"
													value={projectData.shfParams.ift}
													min="1"
													max="80"
													step="0.5"
													onchange={(e) => {
														const v = parseFloat(e.currentTarget.value);
														if (Number.isFinite(v) && v > 0) {
															projectData.shfParams.ift = v;
															projectData.shfManualFitOverride = false;
															projectData.recomputeSwirrClientSide(
																!projectData.swirrManualRuleOverride,
																true
															);
														}
													}}
													class="mono-num h-5 w-14 rounded-xs border border-blue-300 bg-blue-50 px-0.5 text-right text-[9px] font-semibold text-blue-900 focus:outline-none"
												/>
											{:else}
												<input
													type="number"
													value={iftVal}
													min="1"
													max="600"
													step="0.5"
													onchange={(e) => {
														const v = parseFloat(e.currentTarget.value);
														if (Number.isFinite(v) && v > 0) {
															projectData.scalFluidLabOverrides = {
																...projectData.scalFluidLabOverrides,
																[sys]: { iftLab: v, thetaLab: fluidOverridesMap[sys]?.thetaLab ?? defaults.thetaLab }
															};
															projectData.shfManualFitOverride = false;
															projectData.recomputeSwirrClientSide(
																!projectData.swirrManualRuleOverride,
																true
															);
														}
													}}
													class="mono-num h-5 w-14 rounded-xs border px-0.5 text-right text-[9px] focus:outline-none {hasOverride ? 'border-amber-400 bg-amber-50 font-semibold text-amber-900' : 'border-transparent bg-transparent text-[var(--text-primary)] hover:border-slate-300'}"
												/>
											{/if}
										</td>
										<td class="px-0.5 py-0 text-right">
											{#if isRes}
												<input
													type="number"
													value={projectData.shfParams.theta}
													min="0"
													max="90"
													step="1"
													onchange={(e) => {
														const v = parseFloat(e.currentTarget.value);
														if (Number.isFinite(v)) {
															projectData.shfParams.theta = v;
															projectData.shfManualFitOverride = false;
															projectData.recomputeSwirrClientSide(
																!projectData.swirrManualRuleOverride,
																true
															);
														}
													}}
													class="mono-num h-5 w-12 rounded-xs border border-blue-300 bg-blue-50 px-0.5 text-right text-[9px] font-semibold text-blue-900 focus:outline-none"
												/>
											{:else}
												<input
													type="number"
													value={thetaVal}
													min="0"
													max="180"
													step="1"
													onchange={(e) => {
														const v = parseFloat(e.currentTarget.value);
														if (Number.isFinite(v)) {
															projectData.scalFluidLabOverrides = {
																...projectData.scalFluidLabOverrides,
																[sys]: { iftLab: fluidOverridesMap[sys]?.iftLab ?? defaults.iftLab, thetaLab: v }
															};
															projectData.shfManualFitOverride = false;
															projectData.recomputeSwirrClientSide(
																!projectData.swirrManualRuleOverride,
																true
															);
														}
													}}
													class="mono-num h-5 w-12 rounded-xs border px-0.5 text-right text-[9px] focus:outline-none {hasOverride ? 'border-amber-400 bg-amber-50 font-semibold text-amber-900' : 'border-transparent bg-transparent text-[var(--text-primary)] hover:border-slate-300'}"
												/>
											{/if}
										</td>
										<td class="mono-num px-1 py-0 text-right text-[8.5px] text-[var(--text-muted)]">{iftCos.toFixed(1)}</td>
										<td class="mono-num px-0.5 py-0 text-center text-[8.5px] text-[var(--text-muted)]">{isRes ? '–' : nPlugs}</td>
										<td class="px-0.5 py-0 text-center">
											{#if hasOverride}
												<button
													type="button"
													onclick={() => {
														const { [sys]: _, ...rest } = projectData.scalFluidLabOverrides;
														projectData.scalFluidLabOverrides = rest;
														projectData.shfManualFitOverride = false;
														projectData.recomputeSwirrClientSide(
															!projectData.swirrManualRuleOverride,
															true
														);
													}}
													title="Reset {sys} to default"
													class="text-[10px] text-amber-600 hover:text-amber-800"
												>↺</button>
											{/if}
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
					<p class="mt-0.5 text-[9.5px] leading-snug text-[var(--text-muted)]">
						{#if activeShfModel === 'leverett_j'}
							Each sample uses its own lab fluid pair (MICP / Air–Brine / Lab Oil) to
							compute dimensionless <span class="mono-num font-semibold">J</span>;
							<span class="mono-num">σ_res, θ_res</span> apply to Reservoir-fluid samples
							and downstream SHF height conversion.
						{:else}
							Each sample's lab Pc is scaled to <span class="mono-num font-semibold"
								>Pc_res</span
							> using its lab fluid pair and <span class="mono-num">σ_res, θ_res</span>.
						{/if}
					</p>

					{#if activeShfModel === 'leverett_j'}
						{#if !isSwMode}
							<div class="mt-1.5">
								<div class="mb-1 flex items-center justify-between text-[10px]">
									<span class="font-semibold text-[var(--text-primary)]">
										Swn Swirr Normalization
									</span>
									<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
										{(projectData.shfParams.swirrSource ?? 'lab_min') ===
										'poro_perm'
											? 'Modeled Swirr(k, φ)'
											: 'Per-Plug Lab min(Sw)'}
									</span>
								</div>
								<div class="grid grid-cols-2 gap-1">
									{#each [['lab_min', 'Lab Terminal Sw (Per-Plug)'], ['poro_perm', 'Poro-Perm Correlation']] as [srcKey, srcLabel]}
										<button
											type="button"
											onclick={() => {
												workbench.swirrCrossplotTab = 'scal-fit';
												projectData.shfManualFitOverride = false;
												projectData.setShfSwirrSource(
													srcKey as 'lab_min' | 'poro_perm'
												);
											}}
											class="h-6 rounded-sm border px-1.5 text-[10px] font-medium {(projectData
												.shfParams.swirrSource ?? 'lab_min') === srcKey
												? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
												: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
										>
											{srcLabel}
										</button>
									{/each}
								</div>
							</div>
						{/if}
					{/if}

					{#if projectData.shfParams.calibrationSource === 'pseudo_j'}
						<div
							class="mt-1.5 flex items-center justify-between gap-2 rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-1 text-[9.5px] text-amber-900"
						>
							<span>
								SHF step is set to <strong>Pseudo-J</strong>. SCAL curve fits below stay live
								independently.
							</span>
							<button
								type="button"
								onclick={() => {
									projectData.shfParams.calibrationSource = 'scal';
									projectData.recomputeScalFitsFromPlugs(!projectData.shfManualFitOverride);
									void projectData.persistProjectParams([], ['shf']);
								}}
								class="shrink-0 rounded-xs border border-amber-400 bg-white px-1.5 py-0.5 text-[9px] font-semibold text-amber-900 hover:bg-amber-100"
							>
								Use SCAL in SHF
							</button>
						</div>
					{/if}

					{@const totalScalPts = activeScalFit?.scal_data?.pc?.length ?? 0}
					{@const excludedScalIds = projectData.swirrConfig.excludedScalPointIds ?? []}
					{@const excludedScalCount = Array.isArray(activeScalFit?.scal_data?.excluded)
						? activeScalFit.scal_data.excluded.filter(Boolean).length
						: 0}
					{@const activeScalPts = Math.max(0, totalScalPts - excludedScalCount)}
					<div
						class="mt-2 mb-1.5 flex items-center justify-between text-[10px] text-[var(--text-secondary)]"
					>
						<span class="flex items-center gap-1">
							SCAL points:
							<strong class="mono-num text-[var(--text-primary)]">
								{activeScalPts} / {totalScalPts}
							</strong>
							{#if excludedScalCount > 0}
								<span
									class="rounded-xs bg-amber-100 px-1 py-0.5 font-mono text-[9px] font-semibold text-amber-800"
								>
									{excludedScalCount} excl
								</span>
							{/if}
						</span>
						<div class="flex items-center gap-1">
							{#if activeShfModel === 'leverett_j'}
								<div
									class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
								>
									{#each [['swn', 'J vs Swn'], ['sw', 'J vs Sw']] as [sKey, sLbl]}
										<button
											type="button"
											onclick={() => {
												workbench.swirrCrossplotTab = 'scal-fit';
												projectData.setShfJSatMode(sKey as 'swn' | 'sw');
												projectData.shfManualFitOverride = false;
											}}
											class="px-1.5 py-0.5 text-[10px] font-medium first:border-r first:border-[var(--border-hairline)] {(projectData
												.shfParams.jSatMode ?? 'swn') === sKey
												? 'bg-blue-600 font-semibold text-white'
												: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
										>
											{sLbl}
										</button>
									{/each}
								</div>
								{#if (projectData.shfParams.jSatMode ?? 'swn') === 'swn'}
									<label
										class="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-secondary)]"
										title="Force per-RT J vs Swn curves not to cross. Off by default: J already divides Pc by sqrt(k/phi), so rock types are expected to overlap in J space. Sw-domain fits are ordered by their fitted Swr and never use this constraint."
									>
										<input
											type="checkbox"
											checked={!!projectData.shfParams.jNonCrossing}
											onchange={(e) => {
												projectData.shfParams.jNonCrossing = (
													e.currentTarget as HTMLInputElement
												).checked;
												workbench.swirrCrossplotTab = 'scal-fit';
												projectData.shfManualFitOverride = false;
												projectData.recomputeScalFitsFromPlugs(true);
											}}
											class="h-3 w-3"
										/>
										<span>Non-crossing</span>
									</label>
								{/if}
							{/if}
							<button
								type="button"
								onclick={() => {
									workbench.swirrCrossplotTab = 'scal-fit';
									projectData.shfManualFitOverride = false;
									projectData.recomputeScalFitsFromPlugs(true);
								}}
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-primary)] hover:bg-blue-50 hover:text-[var(--accent-primary)]"
							>
								Reset Auto-Fit
							</button>
						</div>
					</div>

					<!-- SCAL Data Point & Core Sample QC & Outlier Filtering Controls -->
					{@const rawPlugs = projectData.swirrResult?.plugs ?? []}
					{@const allPlugs = rawPlugs.filter(
						(p) =>
							p.in_group !== false &&
							projectData.isScalItemInActiveFilter(p.well, p.depth, p.zone) &&
							(projectData.scalFilterRockType === 'all' ||
								(p.rt ?? 1) === projectData.scalFilterRockType)
					)}
					{@const excludedPlugIds = projectData.swirrConfig.excludedPlugIds ?? []}
					{@const activePlugCount = allPlugs.filter(
						(p) =>
							!p.excluded &&
							!excludedPlugIds.includes(
								projectData.normalizeScalPlugId(p.plug_id, p.well, p.sample)
							) &&
							!excludedPlugIds.includes(p.plug_id)
					).length}
					<div
						class="mb-2 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5 text-[10px]"
					>
						<div class="mb-1.5 flex flex-wrap items-center justify-between gap-1">
							<span class="font-semibold text-[var(--text-primary)]">
								SCAL Sample &amp; Point QC
							</span>
							<div class="flex items-center gap-1">
								<div
									class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
									title="Color and group crossplot SCAL points by Rock Type or by Individual Core Sample"
								>
									{#each [['sample', 'By Sample'], ['rt', 'By RT']] as [gKey, gLbl]}
										<button
											type="button"
											onclick={() => {
												projectData.scalGroupMode = gKey as 'rt' | 'sample';
											}}
											class="px-1.5 py-0.5 text-[9px] font-medium first:border-r first:border-[var(--border-hairline)] {projectData.scalGroupMode ===
											gKey
												? 'bg-[var(--accent-primary)] font-semibold text-white'
												: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
										>
											{gLbl}
										</button>
									{/each}
								</div>
								<div
									class="inline-flex rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
									title="Choose whether clicking a point on the SCAL crossplot toggles that individual point or its entire core sample (or hold Shift+Click for core sample)"
								>
									{#each [['point', 'Click: Pt'], ['plug', 'Click: Sample']] as [tKey, tLbl]}
										<button
											type="button"
											onclick={() => {
												projectData.scalClickFilterTarget = tKey as
													| 'point'
													| 'plug';
											}}
											class="px-1.5 py-0.5 text-[9px] font-medium first:border-r first:border-[var(--border-hairline)] {projectData.scalClickFilterTarget ===
											tKey
												? 'bg-slate-800 font-semibold text-white'
												: 'text-[var(--text-secondary)] hover:bg-slate-100'}"
										>
											{tLbl}
										</button>
									{/each}
								</div>
							</div>
						</div>
						{#if projectData.swirrLoadError}
							<div
								class="mb-1.5 flex items-center justify-between gap-2 rounded-xs bg-red-50 px-1.5 py-1 text-[9.5px] text-red-800"
							>
								<span>SCAL plug data failed to load: {projectData.swirrLoadError}</span>
								<button
									type="button"
									class="shrink-0 font-semibold text-blue-700 hover:underline"
									onclick={() => void projectData.ensureSwirrDataLoaded(true)}
								>
									Retry
								</button>
							</div>
						{:else if projectData.swirrLoading && rawPlugs.length === 0}
							<div class="mb-1.5 rounded-xs bg-slate-50 px-1.5 py-1 text-[9.5px] text-[var(--text-secondary)]">
								Loading SCAL plugs from all project wells…
							</div>
						{/if}
						<!-- Test method & cycle group filter. All plugs are loaded; the group is applied
						     client-side to extraction, correlation fit and SHF points (instant, no refetch). -->
						<div class="mb-1.5 flex flex-col gap-1 border-b border-[var(--border-hairline)] pb-1.5">
							<div class="flex flex-wrap items-center gap-1">
								<span
									class="w-12 shrink-0 text-[9px] font-semibold text-[var(--text-secondary)]"
									title="Restrict Swirr extraction, correlation fit and SHF calibration to these test methods"
									>Method</span
								>
								<button
									type="button"
									onclick={() => projectData.setScalGroupFilter({ methods: [] })}
									disabled={projectData.isComputingMultiWell}
									class="rounded-xs border px-1.5 py-0.5 text-[9px] font-medium {activeMethods.length === 0
										? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									All
								</button>
								{#each SCAL_METHOD_OPTIONS as opt (opt.key)}
									{@const n = groupCounts.methods?.[opt.key] ?? 0}
									{@const on = activeMethods.includes(opt.key)}
									{#if n > 0 || on}
										<button
											type="button"
											onclick={() => projectData.toggleScalMethod(opt.key)}
											disabled={projectData.isComputingMultiWell}
											title={on
												? `Remove ${opt.label} from the analysis`
												: activeMethods.length === 0
													? `Analyse ${opt.label} plugs only`
													: `Add ${opt.label} plugs to the analysis`}
											class="rounded-xs border px-1.5 py-0.5 text-[9px] font-medium {on
												? 'border-blue-500 bg-blue-50 font-semibold text-blue-900'
												: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
										>
											{opt.label} <span class="mono-num text-[8.5px] opacity-70">({n})</span>
										</button>
									{/if}
								{/each}
							</div>
							<div class="flex flex-wrap items-center gap-1">
								<span
									class="w-12 shrink-0 text-[9px] font-semibold text-[var(--text-secondary)]"
									title="Restrict Pc points to drainage and/or imbibition cycles. Unlabelled points count as drainage."
									>Cycle</span
								>
								<button
									type="button"
									onclick={() => projectData.setScalGroupFilter({ cycles: [] })}
									disabled={projectData.isComputingMultiWell}
									class="rounded-xs border px-1.5 py-0.5 text-[9px] font-medium {activeCycles.length === 0
										? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									All
								</button>
								{#each SCAL_CYCLE_OPTIONS as opt (opt.key)}
									{@const n = groupCounts.cycles?.[opt.key] ?? 0}
									{@const on = activeCycles.includes(opt.key)}
									<button
										type="button"
										onclick={() => projectData.toggleScalCycle(opt.key)}
										disabled={projectData.isComputingMultiWell || (n === 0 && !on)}
										class="rounded-xs border px-1.5 py-0.5 text-[9px] font-medium disabled:opacity-40 {on
											? 'border-blue-500 bg-blue-50 font-semibold text-blue-900'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
									>
										{opt.label} <span class="mono-num text-[8.5px] opacity-70">({n})</span>
									</button>
								{/each}
							</div>
							{#if (activeMethods.length > 0 || activeCycles.length > 0) && groupDiag.n === 0 && scopePlugs.length > 0}
								<div class="rounded-xs bg-red-50 px-1.5 py-0.5 text-[9px] text-red-800">
									No plugs match this method/cycle selection ({scopePlugs.length} plugs loaded). Pick another group or click All.
								</div>
							{:else if groupDiag.n > 0 && groupDiag.nValid === 0}
								<div class="rounded-xs bg-amber-50 px-1.5 py-0.5 text-[9px] text-amber-800">
									None of the {groupDiag.n} selected plugs reaches the reference Pc of {projectData.swirrConfig.referencePcPsi} psi
									(highest max Pc {fmtNum(groupDiag.maxPc, 1)} psi). Swirr is taken from the lowest Sw of each curve. Lower the
									reference Pc or use "Interpolate @ Ref Pc" in section 1 for a like-for-like value.
								</div>
							{/if}
							{#if activeCycles.length === 0 && (groupCounts.cycles?.imbibition ?? 0) > 0}
								<div class="rounded-xs bg-amber-50 px-1.5 py-0.5 text-[9px] text-amber-800">
									Drainage and imbibition points are pooled. Select Drainage for an initial-water (Swirr / SHF) fit.
								</div>
							{/if}
							{#if pooledMethods.length > 1}
								<div class="rounded-xs bg-amber-50 px-1.5 py-0.5 text-[9px] text-amber-800">
									The fit pools {pooledMethods.length} test methods ({pooledMethods
										.map((m) => METHOD_SHORT[m])
										.join(', ')}). Their max Pc and end-point Swirr can differ; compare them below or filter by method.
								</div>
							{/if}
							{#if qcFlagSummary.counts.length > 0}
								<div class="flex flex-wrap items-center gap-1 text-[9px]">
									<span class="font-semibold text-[var(--text-secondary)]">QC:</span>
									{#each qcFlagSummary.counts as [flag, n] (flag)}
										<span
											class="rounded-xs px-1 {flag === 'fluid_mismatch'
												? 'bg-red-50 text-red-700'
												: 'bg-amber-50 text-amber-800'}"
											title={SCAL_QC_FLAG_LABELS[flag]}
										>
											{flag.replaceAll('_', ' ')} ({n})
										</span>
									{/each}
									{#if qcFlagSummary.mismatchIds.length > 0}
										<button
											type="button"
											onclick={fixFluidMismatches}
											disabled={projectData.isComputingMultiWell}
											class="font-semibold text-blue-700 hover:underline"
											title="Set MICP plugs to Hg–air and porous-plate / centrifuge plugs to air–brine"
										>
											Match fluid to method
										</button>
									{/if}
								</div>
							{/if}
							{#if methodComparison.rows.length > 0}
								<div>
									<button
										type="button"
										onclick={() => (showMethodCompare = !showMethodCompare)}
										class="text-[9px] font-medium text-blue-700 hover:underline"
									>
										{showMethodCompare ? '▾' : '▸'} Method comparison (Swirr by RT × method)
									</button>
									{#if showMethodCompare}
										<table class="mt-0.5 w-full border-collapse text-left text-[9px]">
											<thead class="bg-[var(--bg-surface)] text-[var(--text-secondary)]">
												<tr class="border-b border-[var(--border-hairline)]">
													<th class="px-1 font-semibold">RT</th>
													<th class="px-1 font-semibold">Method</th>
													<th class="px-1 text-right font-semibold">n</th>
													<th class="px-1 text-right font-semibold" title="Mean extracted Swirr (v/v)">Swirr</th>
													<th class="px-1 text-right font-semibold">Range</th>
													<th class="px-1 text-right font-semibold" title="Mean max Pc in the active Pc domain (psi)">Max Pc</th>
													<th class="px-1 text-right font-semibold" title="Spread of mean Swirr between methods within the RT">ΔSwirr</th>
												</tr>
											</thead>
											<tbody>
												{#each methodComparison.rows as r (`${r.rt}|${r.method}`)}
													{@const spread = methodComparison.spreadByRt.get(r.rt)}
													<tr class="border-b border-[var(--border-hairline)]">
														<td class="px-1">
															<span class="mr-0.5 inline-block h-1.5 w-1.5 rounded-full" style="background:{getRockTypeColor(r.rt)}"></span>{r.rt}
														</td>
														<td class="px-1">
															<span class="rounded-xs px-1 text-[8.5px] font-semibold {METHOD_BADGE_CLASS[r.method]}">{METHOD_SHORT[r.method]}</span>
														</td>
														<td class="mono-num px-1 text-right">{r.n}</td>
														<td class="mono-num px-1 text-right font-semibold">{fmtNum(r.mean, 3)}</td>
														<td class="mono-num px-1 text-right">{fmtNum(r.min, 3)}–{fmtNum(r.max, 3)}</td>
														<td class="mono-num px-1 text-right">{fmtNum(r.maxPc, 0)}</td>
														<td class="mono-num px-1 text-right {spread != null && spread > 0.05 ? 'font-semibold text-amber-700' : ''}">
															{spread != null ? fmtNum(spread, 3) : '—'}
														</td>
													</tr>
												{/each}
											</tbody>
										</table>
										<div class="mt-0.5 text-[8.5px] text-[var(--text-muted)]">
											Included plugs only. ΔSwirr &gt; 0.05 is highlighted. Lower max Pc usually means a higher apparent Swirr.
										</div>
									{/if}
								</div>
							{/if}
						</div>
						<div class="flex flex-wrap items-center gap-1">
							<button
								type="button"
								onclick={() => {
									workbench.swirrCrossplotTab = 'scal-fit';
									projectData.shfManualFitOverride = false;
									projectData.autoFilterCorruptedScalPoints('all');
								}}
								class="rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-amber-900 hover:bg-amber-100"
								title="Automatically detect and exclude non-monotonic Pc steps, high log-J outliers, and boundary asymptotes"
							>
								Auto-Filter Corrupted / Outliers
							</button>
							<button
								type="button"
								onclick={() => {
									workbench.swirrCrossplotTab = 'scal-fit';
									projectData.shfManualFitOverride = false;
									projectData.autoFilterCorruptedScalPoints('asymptotes');
								}}
								class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
								title="Exclude extreme saturation asymptote pile-ups (Swn ≤ 0.035 or Swn ≥ 0.94)"
							>
								Trim Asymptotes
							</button>
							{#if excludedScalIds.length > 0}
								<button
									type="button"
									onclick={() => {
										projectData.shfManualFitOverride = false;
										projectData.clearExcludedScalPoints();
									}}
									class="ml-auto text-[9.5px] font-semibold text-blue-700 hover:underline"
								>
									Restore Pts ({excludedScalIds.length})
								</button>
							{/if}
							{#if excludedPlugIds.length > 0}
								<button
									type="button"
									onclick={clearExcludedPlugs}
									class="text-[9.5px] font-semibold text-blue-700 hover:underline"
								>
									Restore Samples ({excludedPlugIds.length})
								</button>
							{/if}
						</div>

						{#if projectData.selectedScalPointIds.length > 0}
							<div
								class="mt-1.5 flex flex-wrap items-center justify-between gap-1 rounded-xs border border-amber-300 bg-amber-100/70 px-1.5 py-1 text-[9.5px] text-amber-950"
							>
								<span class="font-semibold">
									{projectData.selectedScalPointIds.length} pts selected
								</span>
								<div class="flex flex-wrap items-center gap-1">
									<select
										class="h-5 rounded-xs border border-blue-400 bg-white px-1 text-[9px] font-semibold text-blue-900 focus:outline-none"
										title="Reassign the Core Sample(s) of the selected points to another Rock Type"
										onchange={(e) => {
											const val = Number(e.currentTarget.value);
											if (Number.isFinite(val) && val >= 1) {
												projectData.assignSelectedScalToRt(val, 'plug');
											}
											e.currentTarget.value = '';
										}}
									>
										<option value="">Sample → RT...</option>
										{#each availableRtNumbers as rtOpt (rtOpt)}
											<option value={rtOpt}>Sample → RT {rtOpt}</option>
										{/each}
									</select>
									<select
										class="h-5 rounded-xs border border-indigo-400 bg-white px-1 text-[9px] font-semibold text-indigo-900 focus:outline-none"
										title="Reassign only the selected individual datapoints to another Rock Type"
										onchange={(e) => {
											const val = Number(e.currentTarget.value);
											if (Number.isFinite(val) && val >= 1) {
												projectData.assignSelectedScalToRt(val, 'point');
											}
											e.currentTarget.value = '';
										}}
									>
										<option value="">Pts → RT...</option>
										{#each availableRtNumbers as rtOpt (rtOpt)}
											<option value={rtOpt}>Pts → RT {rtOpt}</option>
										{/each}
									</select>
									<button
										type="button"
										onclick={() => {
											projectData.shfManualFitOverride = false;
											projectData.excludeSelectedScalPoints();
										}}
										class="rounded-xs bg-rose-600 px-1.5 py-0.5 font-semibold text-white hover:bg-rose-700"
									>
										Exclude Pts
									</button>
									<button
										type="button"
										onclick={() => {
											projectData.shfManualFitOverride = false;
											projectData.excludeSelectedScalPlugs();
										}}
										class="rounded-xs border border-amber-400 bg-white px-1.5 py-0.5 font-semibold text-amber-900 hover:bg-amber-50"
									>
										Exclude Samples
									</button>
									<button
										type="button"
										onclick={() => projectData.setSelectedScalPoints([])}
										class="px-1 text-slate-600 hover:underline"
									>
										×
									</button>
								</div>
							</div>
						{/if}

						{#if allPlugs.length > 0 || rawPlugs.length > 0}
							{@const plugRtOvMap = projectData.swirrConfig.plugRtOverrides ?? {}}
							{@const ptRtOvMap = projectData.swirrConfig.pointRtOverrides ?? {}}
							{@const plugFlOvMap = projectData.swirrConfig.plugFluidOverrides ?? {}}
							{@const rtOverrideCount =
								Object.keys(plugRtOvMap).length + Object.keys(ptRtOvMap).length}
							<details
								class="mt-1.5 border-t border-[var(--border-hairline)] pt-1"
								open
							>
								<summary
									class="flex cursor-pointer items-center justify-between text-[9.5px] font-medium text-[var(--text-secondary)] select-none hover:text-[var(--text-primary)]"
								>
									<span>
										Core Samples in Filter (<strong
											class="mono-num text-[var(--text-primary)]"
											>{activePlugCount} / {allPlugs.length}</strong
										>
										active{#if allPlugs.length < rawPlugs.length}
											<span class="text-[8.5px] text-slate-400"
												>of {rawPlugs.length} total</span
											>
										{/if})
									</span>
									<div class="flex items-center gap-1">
										{#if rtOverrideCount > 0}
											<button
												type="button"
												onclick={(e) => {
													e.preventDefault();
													e.stopPropagation();
													projectData.clearAllRtOverrides();
												}}
												class="py-0.2 rounded-xs bg-indigo-100 px-1 font-mono text-[8.5px] font-semibold text-indigo-800 hover:bg-indigo-200"
												title="Reset all manual sample and datapoint Rock Type reassignments back to auto DRT"
											>
												Reset RT ({rtOverrideCount}) ×
											</button>
										{/if}
										{#if projectData.focusedScalPlugId}
											<button
												type="button"
												onclick={(e) => {
													e.preventDefault();
													e.stopPropagation();
													projectData.focusedScalPlugId = null;
												}}
												class="py-0.2 rounded-xs bg-blue-100 px-1 font-mono text-[8.5px] font-semibold text-blue-800 hover:bg-blue-200"
												title="Clear focused sample highlight"
											>
												Focused: {projectData.focusedScalPlugId.split(
													'::'
												)[1] ?? projectData.focusedScalPlugId} ×
											</button>
										{/if}
										{#if excludedPlugIds.length > 0}
											<span
												class="py-0.2 rounded-xs bg-amber-100 px-1 font-mono text-[8.5px] font-semibold text-amber-800"
											>
												{excludedPlugIds.length} excl
											</span>
										{/if}
									</div>
								</summary>
								<div
									class="mt-1 max-h-48 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
								>
									<table class="w-full border-collapse text-left text-[9.5px]">
										<thead
											class="sticky top-0 bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
										>
											<tr
												class="h-5 border-b border-[var(--border-hairline)]"
											>
												<th
													class="w-5 px-1 text-center font-semibold"
													title="Include/Exclude sample from fit">Use</th
												>
												<th
													class="w-5 px-0.5 text-center font-semibold"
													title="Spotlight sample on crossplot">QC</th
												>
												<th class="px-1 font-semibold">Sample</th>
												<th class="px-1 font-semibold">Well</th>
												<th
													class="px-1 font-semibold"
													title="Test method · cycle · max Pc reached (psi). ⚠ marks method-specific QC flags."
													>Test</th
												>
												<th
													class="px-1 font-semibold"
													title="Laboratory fluid system used for Leverett-J and Reservoir Pc scaling"
													>Fluid</th
												>
												<th
													class="px-1 text-center font-semibold"
													title="Rock Type assignment (click dropdown to reassign sample to another RT)"
													>RT</th
												>
												<th class="px-1 text-right font-semibold">φ</th>
												<th class="px-1 text-right font-semibold">k</th>
												<th class="px-1 text-right font-semibold">Pts</th>
												<th class="px-1 text-right font-semibold" title="Lab interfacial tension (dyn/cm)">σ</th>
												<th class="px-1 text-right font-semibold" title="Lab contact angle (deg)">θ</th>
												<th class="px-1 text-right font-semibold" title="σ·|cosθ| (dyn/cm)">σcosθ</th>
												<th class="px-1 text-right font-semibold" title="Pc_lab to Pc_res scale factor = (σcosθ)_res / (σcosθ)_lab">Scale×</th>
											</tr>
										</thead>
										<tbody class="divide-y divide-[var(--border-hairline)]">
											{#each allPlugs as plug (plug.plug_id)}
												{@const normPid = projectData.normalizeScalPlugId(
													plug.plug_id,
													plug.well,
													plug.sample
												)}
												{@const isExcl =
													Boolean(plug.excluded) ||
													excludedPlugIds.includes(normPid) ||
													excludedPlugIds.includes(plug.plug_id)}
												{@const isFocused =
													projectData.focusedScalPlugId === normPid}
												{@const plugZone =
													projectData.resolveScalSampleZone(
														plug.well,
														plug.depth,
														plug.zone
													)}
												{@const autoRt = plug.auto_rt ?? plug.rt ?? 1}
												{@const activeRt = plug.rt ?? 1}
												{@const hasRtOverride = plugRtOvMap[normPid] != null}
												{@const activeFluid =
													(plugFlOvMap[normPid] ?? 'auto') as ScalFluidSystem | 'auto'}
												{@const detectedFluidLabel =
													SCAL_FLUID_SYSTEM_OPTIONS.find(
														(o) => o.key === (plug.fluid_system ?? 'air_brine')
													)?.shortLabel ?? 'Air–Brine'}
												{@const rtColor = getRockTypeColor(activeRt)}
												{@const pMethod = plugMethod(plug)}
												{@const pFlags = plugQcFlags(plug)}
												<tr
													class="h-5 cursor-pointer transition-colors {isFocused
														? 'bg-blue-50/90 font-semibold text-blue-950'
														: isExcl
															? 'bg-slate-50/70 text-slate-400 line-through hover:bg-slate-50'
															: 'hover:bg-slate-50'}"
													onclick={() => {
														projectData.toggleFocusedScalPlug(normPid);
													}}
													title="{plug.well} · {plug.sample} ({plugZone}, {fmtNum(plug.depth, 1)}m) — click row to spotlight on crossplot"
												>
													<td
														class="px-1 text-center"
														onclick={(e) => e.stopPropagation()}
													>
														<input
															type="checkbox"
															checked={!isExcl}
															onchange={() => {
																projectData.swirrManualRuleOverride = false;
																projectData.shfManualFitOverride = false;
																projectData.toggleSwirrPlugExclusion(
																	normPid
																);
															}}
															class="h-3 w-3 accent-blue-600"
														/>
													</td>
													<td class="px-0.5 text-center">
														<span
															class="inline-block text-[10px] {isFocused
																? 'font-bold text-blue-600'
																: 'text-slate-300'}"
														>
															{isFocused ? '●' : '◎'}
														</span>
													</td>
													<td class="mono-num px-1 font-semibold"
														>{plug.sample}</td
													>
													<td
														class="max-w-[56px] truncate px-1"
														title="{plug.well} · {plugZone} @ {fmtNum(plug.depth, 1)}m"
														>{plug.well}</td
													>
													<td
														class="px-1 whitespace-nowrap"
														title={[
															`${SCAL_METHOD_OPTIONS.find((o) => o.key === pMethod)?.label ?? pMethod} · ${plug.cycle ?? 'drainage'} · max Pc ${fmtNum(plug.max_pc, 1)} psi · Sw@maxPc ${fmtNum(plug.sw_at_max_pc, 3)}`,
															...pFlags.map((f) => `⚠ ${SCAL_QC_FLAG_LABELS[f]}`)
														].join('\n')}
													>
														<span
															class="rounded-xs px-0.5 text-[8px] font-semibold {METHOD_BADGE_CLASS[pMethod]}"
															>{METHOD_SHORT[pMethod]}</span
														>{#if plug.cycle && plug.cycle !== 'drainage'}<span
																class="ml-0.5 text-[8px] font-semibold text-rose-700"
																>{plug.cycle === 'imbibition' ? 'Imb' : 'Mix'}</span
															>{/if}<span class="mono-num ml-0.5 text-[8.5px] text-[var(--text-muted)]"
															>{fmtNum(plug.max_pc, 0)}</span
														>{#if pFlags.length > 0}<span
																class="ml-0.5 font-bold {pFlags.includes('fluid_mismatch')
																	? 'text-red-600'
																	: 'text-amber-600'}">⚠{pFlags.length > 1 ? pFlags.length : ''}</span
															>{/if}
													</td>
													<td
														class="px-0.5"
														onclick={(e) => e.stopPropagation()}
													>
														<select
															class="h-4.5 max-w-[68px] rounded-xs border px-0.5 text-[8.5px] focus:outline-none {activeFluid !==
															'auto'
																? 'border-blue-400 bg-blue-50 font-semibold text-blue-900'
																: 'border-transparent bg-transparent text-[var(--text-secondary)] hover:border-slate-300'}"
															value={activeFluid}
															title="Lab fluid pair for {plug.sample} (detected: {plug.experiment_type || 'porous_plate'})"
															onchange={(e) => {
																const v = e.currentTarget.value as
																	| ScalFluidSystem
																	| 'auto';
																projectData.setPlugFluidOverride(
																	normPid,
																	v
																);
															}}
														>
															<option value="auto"
																>{detectedFluidLabel}</option
															>
															{#each SCAL_FLUID_SYSTEM_OPTIONS as opt (opt.key)}
																<option value={opt.key}
																	>{opt.label}</option
																>
															{/each}
														</select>
													</td>
													<td
														class="px-0.5 text-center whitespace-nowrap"
														onclick={(e) => e.stopPropagation()}
													>
														<span
															class="mr-0.5 inline-block h-1.5 w-1.5 rounded-full"
															style="background:{rtColor}"
														></span><select
															class="mono-num h-4.5 rounded-xs border px-0.5 text-[9px] focus:outline-none {hasRtOverride
																? 'border-indigo-400 bg-indigo-50 font-bold text-indigo-900'
																: 'border-transparent bg-transparent font-medium text-[var(--text-primary)] hover:border-slate-300'}"
															value={hasRtOverride
																? String(activeRt)
																: 'auto'}
															title={hasRtOverride
																? `Manually reassigned to RT ${activeRt} (Auto DRT = RT ${autoRt})`
																: `Auto DRT = RT ${autoRt} — select to reassign sample`}
															onchange={(e) => {
																const raw = e.currentTarget.value;
																projectData.setPlugRtOverride(
																	normPid,
																	raw === 'auto'
																		? 'auto'
																		: Number(raw)
																);
															}}
														>
															<option value="auto"
																>RT {autoRt}{hasRtOverride
																	? ' (Auto)'
																	: ''}</option
															>
															{#each availableRtNumbers as rtOpt (rtOpt)}
																<option value={String(rtOpt)}
																	>RT {rtOpt}</option
																>
															{/each}
														</select>
													</td>
													<td class="mono-num px-1 text-right"
														>{fmtNum(plug.cpore, 3)}</td
													>
													<td class="mono-num px-1 text-right"
														>{fmtNum(plug.cperm, 1)}</td
													>
													<td class="mono-num px-1 text-right"
														>{scalPlugGroupMask(
															plug,
															activeMethods,
															activeCycles
														).ptMask.filter(Boolean).length}</td
													>
												<td class="mono-num px-1 text-right text-[8.5px] text-[var(--text-muted)]">{(plug.ift_lab ?? 72).toFixed(0)}</td>
												<td class="mono-num px-1 text-right text-[8.5px] text-[var(--text-muted)]">{(plug.theta_lab ?? 0).toFixed(0)}°</td>
												<td class="mono-num px-1 text-right text-[8.5px] text-[var(--text-muted)]">{Math.max(1e-4, (plug.ift_lab ?? 72) * Math.abs(Math.cos(((plug.theta_lab ?? 0) * Math.PI) / 180))).toFixed(1)}</td>
												<td class="mono-num px-1 text-right text-[8.5px] text-[var(--text-muted)]" title="Pc_lab → Pc_res factor">×{(plug.scale_factor ?? (Math.max(1e-4, (projectData.shfParams.ift ?? 30) * Math.abs(Math.cos(((projectData.shfParams.theta ?? 30) * Math.PI) / 180))) / Math.max(1e-4, (plug.ift_lab ?? 72) * Math.abs(Math.cos(((plug.theta_lab ?? 0) * Math.PI) / 180))))).toFixed(3)}</td>
												</tr>
											{/each}
										</tbody>
									</table>
								</div>
							</details>

							{#if Object.keys(ptRtOvMap).length > 0}
								<details class="mt-1">
									<summary
										class="cursor-pointer text-[9.5px] font-medium text-indigo-800 select-none hover:underline"
									>
										Reassigned Individual Points ({Object.keys(ptRtOvMap)
											.length}) — click chip to reset
									</summary>
									<div
										class="mt-1 flex max-h-24 flex-wrap gap-1 overflow-y-auto pt-0.5"
									>
										{#each Object.entries(ptRtOvMap) as [ptId, rtVal] (ptId)}
											{@const parts = ptId.split('::')}
											{@const shortLabel =
												parts.length >= 3
													? `${parts[1]}#${Number(parts[2]) + 1}→RT${rtVal}`
													: `${ptId}→RT${rtVal}`}
											<button
												type="button"
												onclick={() =>
													projectData.clearPointRtOverride(ptId)}
												class="inline-flex items-center gap-0.5 rounded-xs border border-indigo-300 bg-indigo-50 px-1 py-0.5 font-mono text-[9px] text-indigo-900 hover:bg-indigo-100"
												title="Reset {ptId} back to its sample Rock Type"
											>
												<span>{shortLabel}</span>
												<span class="text-indigo-500">×</span>
											</button>
										{/each}
									</div>
								</details>
							{/if}
						{/if}

						{#if excludedScalIds.length > 0}
							<details class="mt-1">
								<summary
									class="cursor-pointer text-[9.5px] font-medium text-[var(--text-secondary)] select-none hover:text-[var(--text-primary)]"
								>
									Excluded Individual Points ({excludedScalIds.length}) — click
									chip to restore
								</summary>
								<div
									class="mt-1 flex max-h-24 flex-wrap gap-1 overflow-y-auto pt-0.5"
								>
									{#each excludedScalIds as ptId (ptId)}
										{@const parts = ptId.split('::')}
										{@const shortLabel =
											parts.length >= 3
												? `${parts[1]}#${Number(parts[2]) + 1}`
												: ptId}
										<button
											type="button"
											onclick={() => {
												projectData.shfManualFitOverride = false;
												projectData.toggleScalPointExclusion(ptId);
											}}
											class="inline-flex items-center gap-0.5 rounded-xs border border-slate-300 bg-white px-1 py-0.5 font-mono text-[9px] text-slate-700 hover:border-blue-400 hover:bg-blue-50 hover:text-blue-800"
											title={`Restore ${ptId}`}
										>
											<span>{shortLabel}</span>
											<span class="text-slate-400">×</span>
										</button>
									{/each}
								</div>
							</details>
						{/if}
					</div>

					{#if activeScalFit?.fits && Object.keys(activeScalFit.fits).length > 0}
						{@const isGlobalShfFit =
							(projectData.shfParams.fitScope ?? 'per_rt') === 'global'}
						{@const sortedShfEntries = Object.entries(activeScalFit.fits).sort(
							([a], [b]) => Number(a) - Number(b)
						)}
						{@const displayedShfEntries = isGlobalShfFit
							? sortedShfEntries.slice(0, 1)
							: sortedShfEntries}
						<div class="overflow-x-auto border border-[var(--border-hairline)]">
							<table class="w-full border-collapse text-left text-[11px]">
								<thead class="bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
									<tr class="h-6 border-b border-[var(--border-hairline)]">
										<th class="px-1.5 font-semibold"
											>{isGlobalShfFit ? 'Scope' : 'RT'}</th
										>
										<th class="px-1 text-right font-semibold">a</th>
										<th class="px-1 text-right font-semibold">b</th>
										{#if activeShfModel === 'leverett_j' && isSwMode}
											<th
												class="px-1 text-right font-semibold"
												title="Fitted residual water saturation Swr in J = a · ((Sw − Swr)/(1 − Swr))^(-b)"
											>
												Swr
											</th>
										{/if}
										{#if activeShfModel === 'skelt_harrison'}
											<th class="px-1 text-right font-semibold">c</th>
											<th class="px-1 text-right font-semibold">d</th>
										{/if}
										<th class="px-1 text-right font-semibold">RMSE</th>
										{#if activeShfModel !== 'skelt_harrison'}
											<th
												class="px-1 text-right font-semibold"
												title="Fit R² = max(0, 1 − SS_res/SS_tot) for J/Pc fit (floored at 0 when monotonic-constrained or manually edited; check RMSE for misfit)."
											>
												R²
											</th>
										{/if}
										{#if !isGlobalShfFit}
											<th
												class="px-1 text-center font-semibold"
												title="Copy fit parameters from another Rock Type"
												>Copy</th
											>
										{/if}
									</tr>
								</thead>
								<tbody class="divide-y divide-[var(--border-hairline)]">
									{#each displayedShfEntries as [rf, fit]}
										{@const rtColor = isGlobalShfFit
											? '#0F172A'
											: getRockTypeColor(Number(rf))}
										{@const isNoSample = !fit.count || fit.count === 0}
										{@const isNonRes =
											!isGlobalShfFit &&
											Number(rf) > projectData.activeDrtCutoffs.length}
										<tr class="h-6 {isNoSample ? 'bg-amber-50/30' : ''}">
											<td class="px-1.5 font-semibold whitespace-nowrap">
												<span
													class="mr-1 inline-block h-2 w-2 rounded-full"
													style="background:{rtColor}"
												></span
												>{isGlobalShfFit
													? 'Global'
													: `RT ${rf}`}
												{#if isGlobalShfFit}
													<span
														class="py-0.2 ml-1 rounded-xs bg-blue-100 px-1 text-[8.5px] font-medium text-blue-800"
														title="Aggregated fit shared across all Rock Types (RT 1..{sortedShfEntries.length})"
														>All RTs</span
													>
												{/if}
												{#if isNoSample}
													<span
														class="py-0.2 ml-1 rounded-xs bg-amber-100 px-1 text-[8.5px] font-medium text-amber-800"
														title="No SCAL samples in this RT. You can manually adjust parameters or copy from another RT."
														>n=0</span
													>
												{/if}
												{#if isNonRes}
													<span
														class="ml-0.5 text-[8px] font-medium text-slate-400"
														title="Sub-cutoff Non-Reservoir Rock Type"
														>Non-Res</span
													>
												{/if}
											</td>
											<td class="px-1 text-right">
												<input
													type="number"
													step="0.005"
													value={roundInputNum(fit.a, 4)}
													onchange={(e) =>
														updateShfFitParam(
															rf,
															'a',
															(e.currentTarget as HTMLInputElement)
																.value
														)}
													class="mono-num h-5 w-14 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
												/>
											</td>
											<td class="px-1 text-right">
												<input
													type="number"
													step="0.01"
													value={roundInputNum(fit.b, 3)}
													onchange={(e) =>
														updateShfFitParam(
															rf,
															'b',
															(e.currentTarget as HTMLInputElement)
																.value
														)}
													class="mono-num h-5 w-14 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
												/>
											</td>
											{#if activeShfModel === 'leverett_j' && isSwMode}
												<td class="px-1 text-right">
													<input
														type="number"
														min="0"
														max="0.95"
														step="0.01"
														value={roundInputNum(fit.swr ?? 0, 3)}
														title={fit.swr_fixed
															? `Swr fixed at prior (${fmtNum(fit.swr ?? 0, 3)}) due to limited plugs/points`
															: Number.isFinite(fit.swr_lo) && Number.isFinite(fit.swr_hi)
																? `Fitted Swr 95% range: ${fmtNum(fit.swr_lo, 3)}–${fmtNum(fit.swr_hi, 3)}${fit.swr_resolved === false ? ' (poorly constrained)' : ''}`
																: 'Residual water saturation Swr'}
														onchange={(e) =>
															updateShfFitParam(
																rf,
																'swr',
																(
																	e.currentTarget as HTMLInputElement
																).value
															)}
														class="mono-num h-5 w-14 rounded-xs border px-1 text-right text-[10px] {fit.swr_resolved === false && !fit.swr_fixed
															? 'border-amber-400 bg-amber-50'
															: 'border-[var(--border-hairline)]'}"
													/>
												</td>
											{/if}
											{#if activeShfModel === 'skelt_harrison'}
												<td class="px-1 text-right">
													<input
														type="number"
														step="0.05"
														value={roundInputNum(fit.c ?? 1.5, 3)}
														onchange={(e) =>
															updateShfFitParam(
																rf,
																'c',
																(
																	e.currentTarget as HTMLInputElement
																).value
															)}
														class="mono-num h-5 w-12 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
													/>
												</td>
												<td class="px-1 text-right">
													<input
														type="number"
														step="0.1"
														value={roundInputNum(fit.d ?? 0.5, 3)}
														onchange={(e) =>
															updateShfFitParam(
																rf,
																'd',
																(
																	e.currentTarget as HTMLInputElement
																).value
															)}
														class="mono-num h-5 w-12 rounded-xs border border-[var(--border-hairline)] px-1 text-right text-[10px]"
													/>
												</td>
											{/if}
											<td class="mono-num px-1 text-right text-[10px]">
												{fit.rmse != null && fit.count && fit.count > 0
													? fmtNum(fit.rmse, 3)
													: '—'}
											</td>
											{#if activeShfModel !== 'skelt_harrison'}
												<td
													class="mono-num px-1 text-right text-[10px] font-medium {fit.r2 != null && fit.count && fit.count > 0 ? metricCardToneClass(gradeR2Parity(fit.r2)) : ''}"
													title="Fit R² = max(0, 1 − SS_res/SS_tot) floored at 0; check RMSE for misfit."
												>
													{fit.r2 != null && fit.count && fit.count > 0
														? fmtNum(fit.r2, 3)
														: '—'}
												</td>
											{/if}
											{#if !isGlobalShfFit}
												<td class="px-1 text-center">
													<select
														class="h-4.5 rounded-xs border border-dashed border-slate-300 bg-white px-0.5 text-[9px] text-slate-700 hover:border-blue-400 focus:outline-none"
														title="Copy J/Pc fit parameters from another Rock Type"
														onchange={(e) => {
															const src = e.currentTarget.value;
															if (src) copyShfFitParams(rf, src);
															e.currentTarget.value = '';
														}}
													>
														<option value="">Copy...</option>
														{#each Object.keys(activeScalFit.fits) as otherRf (otherRf)}
															{#if otherRf !== rf}
																<option value={otherRf}
																	>From RT {otherRf}</option
																>
															{/if}
														{/each}
													</select>
												</td>
											{/if}
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					{/if}
				</ParameterSection>
			{/if}

			<!-- Section 4: Apply & Propagate SWIRR to Logs -->
			<ParameterSection
				title="4. Apply & Propagate SWIRR to Logs"
				badge="Track 7 SWIRR"
				defaultOpen={false}
			>
				<div class="space-y-2">
					<div class="grid grid-cols-3 gap-1.5">
						<div>
							<span
								class="mb-0.5 block text-[9px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
							>
								Porosity (SSOT)
							</span>
							<div
								id="swirr-phie-col"
								title="Controlled globally from the Top Bar Basis Contract toggle"
								class="mono-num flex h-6 w-full items-center rounded-xs border border-[var(--accent-primary)]/30 bg-blue-50/70 px-1.5 font-mono text-[10px] font-semibold text-[var(--accent-primary)]"
							>
								{projectData.swirrInputCols.phieCol}
							</div>
						</div>
						<div>
							<label
								for="swirr-perm-col"
								class="mb-0.5 block text-[9px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
							>
								Permeability
							</label>
							<select
								id="swirr-perm-col"
								bind:value={projectData.swirrInputCols.permCol}
								class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 font-mono text-[10px] text-[var(--text-primary)]"
							>
								{#each availablePermCurves as c (c)}
									<option value={c}>{c}</option>
								{/each}
							</select>
						</div>
						<div>
							<label
								for="swirr-rt-col"
								class="mb-0.5 block text-[9px] font-semibold tracking-wider text-[var(--text-muted)] uppercase"
							>
								Rock Type
							</label>
							<select
								id="swirr-rt-col"
								bind:value={projectData.swirrInputCols.rtCol}
								class="h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 font-mono text-[10px] text-[var(--text-primary)]"
							>
								{#each availableRtCurves as c (c)}
									<option value={c}>{c}</option>
								{/each}
							</select>
						</div>
					</div>

					{#if projectData.swirrApplyResult}
						<div
							class="rounded-sm border border-emerald-300 bg-emerald-50/80 px-2 py-1.5 text-[10px] text-emerald-950"
						>
							<div class="flex items-center justify-between font-semibold">
								<span
									>SWIRR Applied ({projectData.swirrApplyResult.well_summaries
										.length} wells)</span
								>
								<span class="mono-num">
									Mean: {projectData.swirrApplyResult.mean_swirr?.toFixed(3) ??
										'—'}
								</span>
							</div>
							<div
								class="mt-0.5 flex items-center justify-between text-[9.5px] text-emerald-800"
							>
								<span class="mono-num">
									Range: {projectData.swirrApplyResult.min_swirr?.toFixed(3) ??
										'—'} – {projectData.swirrApplyResult.max_swirr?.toFixed(
										3
									) ?? '—'}
								</span>
							</div>
						</div>
					{/if}
				</div>
			</ParameterSection>
		{:else}
			<!-- Mode 2: Multi-Fluid Rel-Perm & Dynamic Decks -->
			<div class="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1.5">
				<div class="grid grid-cols-4 gap-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5">
					{#each [
						['water_oil', `W–O (${krCountsBySystem.water_oil})`, 'Water–Oil relative permeability & SWOF'],
						['gas_oil', `G–O (${krCountsBySystem.gas_oil})`, 'Gas–Oil relative permeability & SGOF'],
						['gas_water', `G–W (${krCountsBySystem.gas_water})`, 'Dry-gas Water–Gas (SWFN / SGFN)'],
						['three_phase', '3-Phase', 'Stone I / Stone II / Baker 3-phase oil kr preview']
					] as [fsKey, fsLbl, fsTitle]}
						<button
							type="button"
							title={fsTitle}
							onclick={() => switchFluidSystem(fsKey as RelpermViewSystem)}
							class="h-5.5 rounded-xs px-1 text-[9.5px] font-semibold transition-colors {projectData.relpermFluidSystem === fsKey
								? 'bg-[var(--accent-primary)] text-white shadow-2xs'
								: 'text-[var(--text-secondary)] hover:bg-slate-100 hover:text-[var(--text-primary)]'}"
						>
							{fsLbl}
						</button>
					{/each}
				</div>
			</div>

			{#if projectData.relpermFluidSystem === 'three_phase'}
				<ParameterSection
					title="1. Three-Phase Oil Rel-Perm (SOF3)"
					badge={projectData.relpermThreePhaseModel.toUpperCase()}
					defaultOpen={true}
				>
					<div class="grid grid-cols-3 gap-1">
						{#each [['stone1', 'Stone I'], ['stone2', 'Stone II'], ['baker', 'Baker Linear']] as [mKey, mLbl]}
							<button
								type="button"
								onclick={() => {
									projectData.relpermThreePhaseModel = mKey as any;
									void computeThreePhase();
								}}
								class="h-6 rounded-sm border text-[10px] font-medium {projectData.relpermThreePhaseModel === mKey
									? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
							>
								{mLbl}
							</button>
						{/each}
					</div>

					{@const tp = workbench.scalResult?.threePhase}
					{@const epDelta = Math.abs(workbench.scalParams.kro_max - (projectData.relpermSyncKroEndpoint ? workbench.scalParams.kro_max : workbench.scalParams.krog_max))}
					<div class="mt-2 rounded-xs border p-1.5 text-[9.5px] {epDelta <= 1e-3 ? 'border-emerald-300 bg-emerald-50/70 text-emerald-950' : 'border-amber-300 bg-amber-50 text-amber-950'}">
						<div class="flex items-center justify-between font-semibold">
							<span>PHY-02 Endpoint Identity</span>
							<span class="mono-num">{epDelta <= 1e-3 ? 'MATCHED ✓' : `Δ = ${fmtNum(epDelta, 4)} ⚠`}</span>
						</div>
						<div class="mt-0.5 text-[9px] opacity-85">
							KROW(Swc) = {fmtNum(workbench.scalParams.kro_max, 3)} · KROG(Sg=0) = {fmtNum(projectData.relpermSyncKroEndpoint ? workbench.scalParams.kro_max : workbench.scalParams.krog_max, 3)}
						</div>
						{#if epDelta > 1e-3}
							<button
								type="button"
								onclick={() => {
									projectData.relpermSyncKroEndpoint = true;
									workbench.scalParams.krog_max = workbench.scalParams.kro_max;
									void computeThreePhase();
								}}
								class="mt-1 rounded-xs bg-amber-600 px-1.5 py-0.5 text-[9px] font-semibold text-white hover:bg-amber-700"
							>
								Sync krog,max = krow(Swc)
							</button>
						{/if}
					</div>

					{#if tp && tp.negative_intermediate_count > 0}
						<div class="mt-1.5 rounded-xs border border-amber-300 bg-amber-50 p-1.5 text-[9.5px] text-amber-900">
							⚠ Stone II produced {tp.negative_intermediate_count} negative intermediate point(s) (clipped to 0). Consider Stone I or Baker.
						</div>
					{/if}

					<button
						type="button"
						disabled={isComputingExtra}
						onclick={computeThreePhase}
						class="mt-2 h-6 w-full rounded-xs border border-[var(--accent-primary)] bg-blue-50 text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-blue-100 disabled:opacity-40"
					>
						{isComputingExtra ? 'Computing 3-Phase…' : 'Refresh 3-Phase Contour Grid'}
					</button>
				</ParameterSection>
			{:else}
			<ParameterSection
				title="1. Relative Permeability Model"
				badge="{activeTwoPhaseSystem === 'gas_oil' ? 'G–O' : activeTwoPhaseSystem === 'gas_water' ? 'G–W' : 'W–O'} · {workbench.scalParams.model.toUpperCase()}"
				defaultOpen={true}
			>
				<div class="grid grid-cols-3 gap-1">
					{#each [['let', 'LET (3-Param)'], ['corey', 'Corey'], ['brooks_corey', 'Brooks-Corey']] as [m, lbl]}
						<button
							type="button"
							onclick={() => {
								workbench.scalParams.model = m as any;
							}}
							class="h-6 rounded-sm border text-[10.5px] font-medium {workbench
								.scalParams.model === m
								? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
						>
							{lbl}
						</button>
					{/each}
				</div>

				<div
					class="mt-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5"
				>
					<div
						class="mb-1 flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]"
					>
						<span class="font-semibold">Measured Lab Kr ({activeTwoPhaseSystem.replace('_', '–').toUpperCase()})</span>
						<span class="mono-num text-[9px] text-[var(--text-muted)]"
							>{krTests.length} tests</span
						>
					</div>
					{#if krTests.length === 0}
						<p class="text-[9.5px] leading-snug text-[var(--text-muted)]">
							No measured {activeTwoPhaseSystem.replace('_', '–')} Kr in this project. Add it in
							Ancillary &gt; Kr or import via SCAL (Kr) with {activeTwoPhaseSystem === 'gas_oil' ? 'Sg/Sl, Krg, Krog' : activeTwoPhaseSystem === 'gas_water' ? 'Sw, Krw, Krg' : 'Sw, Krw, Kro'}.
						</p>
					{:else}
						<div class="mb-1 grid grid-cols-2 gap-1">
							{#each [['imbibition', `Imbibition (${krImbCount})`], ['drainage', `Drainage (${krDrnCount})`]] as [pKey, pLbl]}
								<button
									type="button"
									onclick={() => setRelpermProcess(pKey as 'imbibition' | 'drainage')}
									class="h-5 rounded-xs border text-[9.5px] font-medium {projectData.relpermProcess ===
									pKey
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-50'}"
									title="Displacement process used for the fit and plot. Waterflood SWOF uses imbibition; gas-cap/gas-flood SGOF normally uses drainage."
								>
									{pLbl}
								</button>
							{/each}
						</div>
						{#if krMethodCounts.size > 1 || projectData.relpermMethods.length > 0}
							<div class="mb-1 flex flex-wrap items-center gap-1 text-[9px]">
								<span
									class="font-semibold text-[var(--text-secondary)]"
									title="Kr test method used for the rock-type fit."
									>Method</span
								>
								<button
									type="button"
									onclick={() => toggleKrMethod('all')}
									class="rounded-xs border px-1.5 py-0.5 font-medium {projectData.relpermMethods.length === 0
										? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									All
								</button>
								{#each [...krMethodCounts.entries()] as [m, n] (m)}
									<button
										type="button"
										onclick={() => toggleKrMethod(m)}
										class="rounded-xs border px-1.5 py-0.5 font-medium {projectData.relpermMethods.includes(m)
											? 'border-blue-500 bg-blue-50 font-semibold text-blue-900'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
									>
										{KR_METHOD_LABEL[m]} <span class="mono-num opacity-70">({n})</span>
									</button>
								{/each}
							</div>
						{/if}
						<div class="mb-1 grid grid-cols-2 gap-1">
							<select
								bind:value={projectData.relpermEndpointStat}
								onchange={() => (relpermPendingSave = true)}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[9.5px]"
								title="How each rock type's endpoints are combined across its tests"
							>
								<option value="mean">Mean endpoints</option>
								<option value="median">Median endpoints</option>
							</select>
							<select
								bind:value={projectData.relpermFitObjective}
								onchange={() => (relpermPendingSave = true)}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-white px-1 text-[9.5px]"
								title="Residual weighting: Hybrid balances high-Kr peak and low-Kr log-tail accuracy"
							>
								<option value="hybrid">Fit: Hybrid (Lin+Log)</option>
								<option value="linear">Fit: Linear</option>
								<option value="log">Fit: Log-Space</option>
							</select>
						</div>

						{#if krBasePermTypes.length > 0}
							<label
								class="mb-1 flex cursor-pointer items-center justify-between rounded-xs border px-1.5 py-0.5 text-[9px] {krBasePermTypes.length > 1 && !projectData.relpermRebaseKabs ? 'border-amber-300 bg-amber-50 text-amber-900' : 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)]'}"
								title="Rebase lab kr normalized to ko@Swc or k_air onto Klinkenberg k_abs (PHY-04)"
							>
								<span class="flex items-center gap-1">
									<input
										type="checkbox"
										bind:checked={projectData.relpermRebaseKabs}
										onchange={() => (relpermPendingSave = true)}
									/>
									<span>Rebase Kr to k_abs</span>
								</span>
								<span class="mono-num text-[8.5px] opacity-80">{krBasePermTypes.join(', ')}</span>
							</label>
						{/if}

						<button
							type="button"
							disabled={isFittingKr || projectData.isComputingMultiWell}
							onclick={fitKrByRockType}
							title="Normalise each test by its own end points, pool per rock type, fit the {workbench.scalParams.model.toUpperCase()} shape, and average the end points"
							class="h-6 w-full rounded-xs border border-[var(--accent-primary)] bg-blue-50 px-2 text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-blue-100 disabled:opacity-40"
						>
							{isFittingKr ? 'Fitting…' : `Fit ${workbench.scalParams.model.toUpperCase()} (${projectData.relpermFitObjective}) by Rock Type`}
						</button>
						{#if krFitMsg}
							<p class="mt-1 text-[9.5px] leading-snug text-[var(--text-secondary)]">
								{krFitMsg}
							</p>
						{/if}
						{#if krFitWarnings.length > 0}
							<div class="mt-1 rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-1 text-[9px] text-amber-900">
								{#each krFitWarnings as w}
									<div>⚠ {w}</div>
								{/each}
							</div>
						{/if}

						<button
							type="button"
							onclick={() => (showKrTests = !showKrTests)}
							class="mt-1 flex w-full items-center justify-between text-[9.5px] font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
						>
							<span>
								Tests used ({krTestsForProcess.filter((t) => t.included).length}/{krTestsForProcess.length})
							</span>
							<span>{showKrTests ? '▾' : '▸'}</span>
						</button>
						{#if showKrTests}
							<div
								class="mt-0.5 max-h-40 overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
							>
								{#each krTestsForProcess as t (t.key)}
									{@const issues = t.flags.filter((f) => f.severity !== 'info')}
									{@const condTxt = [
										t.conditions?.base_perm_type ? `base:${t.conditions.base_perm_type}` : '',
										t.conditions?.amott_index != null ? `I_AH:${fmtNum(t.conditions.amott_index, 2)}` : '',
										t.conditions?.wettability ? t.conditions.wettability : ''
									].filter(Boolean).join(' · ')}
									<label
										class="flex cursor-pointer items-start gap-1 border-b border-[var(--border-hairline)] px-1 py-0.5 text-[9.5px] last:border-b-0 hover:bg-slate-50"
										title={[condTxt, ...t.flags.map((f) => `${f.severity}: ${f.message}`)].filter(Boolean).join('\n') || 'No QC flags'}
									>
										<input
											type="checkbox"
											checked={t.included}
											onchange={() => toggleKrTest(t.key)}
											class="mt-0.5"
										/>
										<span
											class="mt-1 inline-block h-1.5 w-1.5 shrink-0 rounded-full"
											style="background:{getRockTypeColor(t.rt)}"
										></span>
										<span class="min-w-0 flex-1 truncate">
											RT {t.rt} · {t.well} · {t.sample}
											<span class="mono-num text-[var(--text-muted)]">@{fmtNum(t.depth, 1)}</span>
											{#if t.conditions?.amott_index != null}
												<span class="ml-0.5 rounded-xs bg-slate-100 px-0.5 text-[8px] text-slate-600">I={fmtNum(t.conditions.amott_index, 2)}</span>
											{/if}
										</span>
										<span
											class="shrink-0 {issues.length
												? 'text-amber-600'
												: 'text-[var(--text-muted)]'}"
										>
											{issues.length ? `⚠ ${issues.length}` : t.flags.length ? 'ⓘ' : 'OK'}
										</span>
									</label>
								{/each}
							</div>
						{/if}
					{/if}
				</div>

				{#if relpermSetKeys.length > 0}
					<div
						class="mt-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5"
					>
						<div
							class="mb-1 flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]"
						>
							<span class="font-semibold">Saved sets (edit one, then Save Params)</span>
							<span class="text-[9px] text-[var(--text-muted)]">* edited</span>
						</div>
						<div class="flex flex-wrap gap-1">
							{#each relpermSetKeys as key (key)}
								{@const s = activeRtSetsMap[key]}
								<button
									type="button"
									onclick={() => selectRelpermSet(key)}
									title={activeTwoPhaseSystem === 'gas_oil'
										? `${s.model.toUpperCase()} · Sgc ${fmtNum(s.sgc, 3)} · Sorg ${fmtNum(s.sorg, 3)} · krg° ${fmtNum(s.krg_max, 3)} · krog° ${fmtNum(s.krog_max, 3)}`
										: `${s.model.toUpperCase()} · Swc ${fmtNum(s.swirr, 3)} · ${activeTwoPhaseSystem === 'gas_water' ? 'Sgr' : 'Sor'} ${fmtNum(activeTwoPhaseSystem === 'gas_water' ? s.sgr : s.sor, 3)}`}
									class="mono-num inline-flex h-5 items-center gap-1 rounded-xs border px-1.5 text-[9.5px] font-medium {workbench.relpermActiveRt ===
									key
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{#if key !== 'all'}
										<span
											class="inline-block h-1.5 w-1.5 rounded-full"
											style="background:{getRockTypeColor(Number(key))}"
										></span>
									{/if}
									{key === 'all' ? 'Field' : `RT ${key}`}{s.source === 'edited' ? '*' : ''}
								</button>
							{/each}
						</div>
						<button
							type="button"
							onclick={() => workbench.openDeliverablesExport('dynamic_model')}
							class="mt-1.5 h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-blue-50"
							title="Deliverables writes SWOF & SGOF tables per SATNUM from the saved sets"
						>
							Export {activeDeckName} by SATNUM (Deliverables)…
						</button>
					</div>
				{/if}

				{#if scalSwirrPresets.length > 0}
					<div
						class="mt-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5"
					>
						<div
							class="mb-1 flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]"
						>
							<span class="font-semibold">Sync Sw,irr from SCAL Plugs:</span>
							<span class="mono-num text-[9px] text-[var(--text-muted)]">Click to apply</span>
						</div>
						<div class="flex flex-wrap gap-1">
							{#each scalSwirrPresets as preset (preset.key)}
								<button
									type="button"
									onclick={() => {
										workbench.scalParams.swirr = preset.value;
									}}
									class="mono-num inline-flex h-5 items-center gap-1 rounded-xs border px-1.5 text-[9.5px] font-medium transition-colors {Math.abs(
										workbench.scalParams.swirr - preset.value
									) < 0.001
										? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{#if preset.rt !== undefined}
										<span
											class="inline-block h-1.5 w-1.5 rounded-full"
											style="background:{getRockTypeColor(preset.rt)}"
										></span>
									{/if}
									{preset.label}
								</button>
							{/each}
						</div>
					</div>
				{/if}

				{#if activeTwoPhaseSystem === 'gas_oil'}
					<NumericScrubber
						label="Connate Water (Swc)"
						bind:value={workbench.scalParams.swirr}
						unit="v/v"
						min={0.01}
						max={0.55}
						step={0.01}
					/>
					<NumericScrubber
						label="Critical Gas (Sgc)"
						bind:value={workbench.scalParams.sgc}
						unit="v/v"
						min={0.0}
						max={0.3}
						step={0.01}
					/>
					<NumericScrubber
						label="Residual Oil to Gas (Sorg)"
						bind:value={workbench.scalParams.sorg}
						unit="v/v"
						min={0.02}
						max={0.45}
						step={0.01}
					/>
					<NumericScrubber
						label="Max Gas Rel-Perm (krg,max)"
						bind:value={workbench.scalParams.krg_max}
						unit="frac"
						min={0.05}
						max={1.0}
						step={0.02}
					/>
					<label
						class="mt-1 flex cursor-pointer items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[9.5px] text-[var(--text-secondary)]"
						title="Eclipse / Intersect 3-phase requirement: KROG(Sg=0) must equal KROW(Swc)"
					>
						<span class="flex items-center gap-1">
							<input
								type="checkbox"
								bind:checked={projectData.relpermSyncKroEndpoint}
								onchange={() => (relpermPendingSave = true)}
							/>
							<span>Lock krog,max = krow(Swc)</span>
						</span>
						<span class="mono-num font-semibold text-[var(--text-primary)]">{fmtNum(workbench.scalParams.kro_max, 3)}</span>
					</label>
					{#if !projectData.relpermSyncKroEndpoint}
						<NumericScrubber
							label="Max Oil-in-Gas Rel-Perm (krog,max)"
							bind:value={workbench.scalParams.krog_max}
							unit="frac"
							min={0.1}
							max={1.0}
							step={0.02}
						/>
					{/if}
					{#if workbench.scalParams.model === 'corey'}
						<NumericScrubber label="Gas Corey Exponent (ng)" bind:value={workbench.scalParams.ng} min={1.0} max={8.0} step={0.1} />
						<NumericScrubber label="Oil-in-Gas Exponent (nog)" bind:value={workbench.scalParams.nog} min={1.0} max={8.0} step={0.1} />
					{:else if workbench.scalParams.model === 'brooks_corey'}
						<NumericScrubber label="Pore-Size Distribution (λ)" bind:value={workbench.scalParams.lam} min={0.3} max={6.0} step={0.1} />
					{:else}
						<div class="grid grid-cols-2 gap-x-2">
							<NumericScrubber label="Gas L (Lg)" bind:value={workbench.scalParams.lg} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Oil-Gas L (Log)" bind:value={workbench.scalParams.log} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Gas E (Eg)" bind:value={workbench.scalParams.eg} min={0.1} max={10.0} step={0.2} />
							<NumericScrubber label="Oil-Gas E (Eog)" bind:value={workbench.scalParams.eog} min={0.1} max={10.0} step={0.2} />
							<NumericScrubber label="Gas T (Tg)" bind:value={workbench.scalParams.tg} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Oil-Gas T (Tog)" bind:value={workbench.scalParams.tog} min={0.5} max={6.0} step={0.1} />
						</div>
					{/if}
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber label="Gas Viscosity (μg)" bind:value={workbench.scalParams.mu_g} unit="cP" min={0.005} max={0.2} step={0.005} decimals={3} />
						<NumericScrubber label="Oil Viscosity (μo)" bind:value={workbench.scalParams.mu_o} unit="cP" min={0.1} max={50.0} step={0.2} />
					</div>
				{:else if activeTwoPhaseSystem === 'gas_water'}
					<NumericScrubber label="Connate Water (Sw,irr)" bind:value={workbench.scalParams.swirr} unit="v/v" min={0.01} max={0.55} step={0.01} />
					<NumericScrubber label="Trapped Gas (Sgr)" bind:value={workbench.scalParams.sgr} unit="v/v" min={0.02} max={0.5} step={0.01} />
					<NumericScrubber label="Max Water Rel-Perm (krw,max)" bind:value={workbench.scalParams.krw_max} unit="frac" min={0.05} max={1.0} step={0.02} />
					<NumericScrubber label="Max Gas Rel-Perm (krg,max)" bind:value={workbench.scalParams.krg_max} unit="frac" min={0.1} max={1.0} step={0.02} />
					{#if workbench.scalParams.model === 'corey'}
						<NumericScrubber label="Water Corey Exponent (nw)" bind:value={workbench.scalParams.nw} min={1.0} max={8.0} step={0.1} />
						<NumericScrubber label="Gas Corey Exponent (ng)" bind:value={workbench.scalParams.ng} min={1.0} max={8.0} step={0.1} />
					{:else if workbench.scalParams.model === 'brooks_corey'}
						<NumericScrubber label="Pore-Size Distribution (λ)" bind:value={workbench.scalParams.lam} min={0.3} max={6.0} step={0.1} />
					{:else}
						<div class="grid grid-cols-2 gap-x-2">
							<NumericScrubber label="Water L (Lw)" bind:value={workbench.scalParams.lw} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Gas L (Lg)" bind:value={workbench.scalParams.lg} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Water E (Ew)" bind:value={workbench.scalParams.ew} min={0.1} max={10.0} step={0.2} />
							<NumericScrubber label="Gas E (Eg)" bind:value={workbench.scalParams.eg} min={0.1} max={10.0} step={0.2} />
							<NumericScrubber label="Water T (Tw)" bind:value={workbench.scalParams.tw} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Gas T (Tg)" bind:value={workbench.scalParams.tg} min={0.5} max={6.0} step={0.1} />
						</div>
					{/if}
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber label="Water Viscosity (μw)" bind:value={workbench.scalParams.mu_w} unit="cP" min={0.1} max={5.0} step={0.1} />
						<NumericScrubber label="Gas Viscosity (μg)" bind:value={workbench.scalParams.mu_g} unit="cP" min={0.005} max={0.2} step={0.005} decimals={3} />
					</div>
				{:else}
					<NumericScrubber
						label="Connate Water (Sw,irr)"
						bind:value={workbench.scalParams.swirr}
						unit="v/v"
						min={0.01}
						max={0.5}
						step={0.01}
					/>
					<label class="mt-0.5 flex cursor-pointer items-center gap-1.5 text-[9.5px] text-[var(--text-secondary)]">
						<input
							type="checkbox"
							bind:checked={showSwcrSplit}
							onchange={() => {
								if (showSwcrSplit && (workbench.scalParams.swcr == null || workbench.scalParams.swcr < workbench.scalParams.swirr)) {
									workbench.scalParams.swcr = Number(Math.min(0.6, workbench.scalParams.swirr + 0.03).toFixed(3));
								}
							}}
						/>
						<span>Separate Critical Water (Sw,cr &gt; Sw,l)</span>
					</label>
					{#if showSwcrSplit && workbench.scalParams.swcr !== null}
						<NumericScrubber
							label="Critical Water (Sw,cr)"
							bind:value={workbench.scalParams.swcr}
							unit="v/v"
							min={workbench.scalParams.swirr}
							max={Math.max(workbench.scalParams.swirr + 0.05, 0.9 - workbench.scalParams.sor)}
							step={0.01}
						/>
					{/if}
					<NumericScrubber
						label="Residual Oil (Sor)"
						bind:value={workbench.scalParams.sor}
						unit="v/v"
						min={0.01}
						max={0.5}
						step={0.01}
					/>
					<NumericScrubber
						label="Max Water Rel-Perm (krw,max)"
						bind:value={workbench.scalParams.krw_max}
						unit="frac"
						min={0.05}
						max={1.0}
						step={0.02}
					/>
					<NumericScrubber
						label="Max Oil Rel-Perm (kro,max)"
						bind:value={workbench.scalParams.kro_max}
						unit="frac"
						min={0.1}
						max={1.0}
						step={0.02}
					/>

					{#if workbench.scalParams.model === 'corey'}
						<NumericScrubber
							label="Water Corey Exponent (nw)"
							bind:value={workbench.scalParams.nw}
							min={1.0}
							max={8.0}
							step={0.1}
						/>
						<NumericScrubber
							label="Oil Corey Exponent (no)"
							bind:value={workbench.scalParams.no}
							min={1.0}
							max={8.0}
							step={0.1}
						/>
					{:else if workbench.scalParams.model === 'brooks_corey'}
						<NumericScrubber
							label="Pore-Size Distribution (λ)"
							bind:value={workbench.scalParams.lam}
							min={0.3}
							max={6.0}
							step={0.1}
						/>
					{:else}
						<div class="grid grid-cols-2 gap-x-2">
							<NumericScrubber label="Water L (Lw)" bind:value={workbench.scalParams.lw} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Oil L (Lo)" bind:value={workbench.scalParams.lo} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Water E (Ew)" bind:value={workbench.scalParams.ew} min={0.1} max={10.0} step={0.2} />
							<NumericScrubber label="Oil E (Eo)" bind:value={workbench.scalParams.eo} min={0.1} max={10.0} step={0.2} />
							<NumericScrubber label="Water T (Tw)" bind:value={workbench.scalParams.tw} min={0.5} max={6.0} step={0.1} />
							<NumericScrubber label="Oil T (To)" bind:value={workbench.scalParams.to} min={0.5} max={6.0} step={0.1} />
						</div>
					{/if}

					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber label="Water Viscosity (μw)" bind:value={workbench.scalParams.mu_w} unit="cP" min={0.1} max={5.0} step={0.1} />
						<NumericScrubber label="Oil Viscosity (μo)" bind:value={workbench.scalParams.mu_o} unit="cP" min={0.1} max={50.0} step={0.2} />
					</div>
				{/if}

				{#if workbench.scalResult?.welge}
					{@const w = workbench.scalResult.welge}
					{@const cr = workbench.scalResult.craig}
					<div class="mt-2 grid grid-cols-2 gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5 text-[9px]">
						<div>
							<span class="text-[var(--text-muted)]">Mobility M:</span>
							<span class="mono-num ml-0.5 font-semibold text-[var(--text-primary)]">{w.mobility_ratio != null ? fmtNum(w.mobility_ratio, 2) : '—'}</span>
						</div>
						<div>
							<span class="text-[var(--text-muted)]">Crossover:</span>
							<span class="mono-num ml-0.5 font-semibold text-[var(--text-primary)]">{w.sat_crossover != null ? fmtNum(w.sat_crossover, 3) : '—'}</span>
						</div>
						<div>
							<span class="text-[var(--text-muted)]">Shock / BT:</span>
							<span class="mono-num ml-0.5 font-semibold text-[var(--text-primary)]">{w.sw_f != null ? `${fmtNum(w.sw_f, 2)} / ${fmtNum(w.sw_avg_bt, 2)}` : '—'}</span>
						</div>
						<div>
							<span class="text-[var(--text-muted)]">{cr ? 'Craig:' : 'Ed @ BT:'}</span>
							<span class="ml-0.5 font-semibold {cr?.wettability_mismatch ? 'text-amber-700' : 'text-[var(--text-primary)]'}">
								{cr ? `${cr.craig_class}${cr.wettability_mismatch ? ' ⚠' : ''}` : (w.ed_bt != null ? `${fmtNum(w.ed_bt * 100, 1)}%` : '—')}
							</span>
						</div>
					</div>
				{/if}
			</ParameterSection>

			<ParameterSection
				title="2. Eclipse {activeDeckName} Simulation Deck"
				badge="{activeTwoPhaseSystem === 'gas_oil' ? (workbench.scalResult?.sgofTable?.length ?? 0) : (workbench.scalResult?.swofTable?.length ?? 0)} rows"
				defaultOpen={false}
			>
				{#if activeTwoPhaseSystem === 'gas_oil'}
					<NumericScrubber label="Entry Pcog (Pd)" bind:value={workbench.scalParams.pcog_entry} unit="psi" min={0.05} max={15.0} step={0.1} />
					<NumericScrubber label="Capillary Exponent" bind:value={workbench.scalParams.pcog_exponent} min={0.5} max={6.0} step={0.1} />
					<NumericScrubber label="Max Pcog" bind:value={workbench.scalParams.pcog_max} unit="psi" min={5.0} max={150.0} step={5.0} />
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber label="Res σ_og" bind:value={workbench.scalParams.ift_og} unit="dyn/cm" min={1.0} max={50.0} step={1.0} />
						<NumericScrubber label="Res θ_og" bind:value={workbench.scalParams.theta_og} unit="deg" min={0.0} max={89.0} step={1.0} />
					</div>
				{:else}
					<NumericScrubber label="Entry Capillary Pressure (Pd)" bind:value={workbench.scalParams.pc_entry} unit="psi" min={0.1} max={25.0} step={0.2} />
					<NumericScrubber label="Capillary Exponent (1/λ)" bind:value={workbench.scalParams.pc_exponent} min={0.5} max={6.0} step={0.1} />
					<NumericScrubber label="Max Capillary Pressure" bind:value={workbench.scalParams.pc_max} unit="psi" min={5.0} max={200.0} step={5.0} />
					{#if activeTwoPhaseSystem === 'water_oil'}
						<label class="mt-1 flex cursor-pointer items-center gap-1.5 text-[9.5px] text-[var(--text-secondary)]">
							<input type="checkbox" bind:checked={workbench.scalParams.allow_negative_pc} />
							<span>Imbibition Negative Pc (Skjaeveland mixed/oil-wet)</span>
						</label>
						{#if workbench.scalParams.allow_negative_pc}
							<div class="mt-1 grid grid-cols-2 gap-x-2">
								<NumericScrubber label="cw (spont)" bind:value={workbench.scalParams.skj_cw} min={0.0} max={20.0} step={0.2} />
								<NumericScrubber label="aw" bind:value={workbench.scalParams.skj_aw} min={0.1} max={3.0} step={0.1} />
								<NumericScrubber label="co (forced)" bind:value={workbench.scalParams.skj_co} min={-20.0} max={0.0} step={0.2} />
								<NumericScrubber label="ao" bind:value={workbench.scalParams.skj_ao} min={0.1} max={3.0} step={0.1} />
							</div>
						{/if}
					{/if}
				{/if}

				<div class="mt-1.5 flex gap-1.5">
					<button
						type="button"
						disabled={!activeDeckKeyword}
						onclick={copySwofKeyword}
						class="h-7 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 text-xs font-semibold text-[var(--text-primary)] hover:bg-slate-200 disabled:opacity-40"
					>
						{copiedSwof ? `Copied ${activeDeckName} ✓` : `Copy ${activeDeckName} Keyword`}
					</button>
					<button
						type="button"
						disabled={!activeDeckKeyword}
						onclick={downloadSwofInc}
						class="h-7 flex-1 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-semibold text-[var(--accent-primary)] hover:bg-blue-50 disabled:opacity-40"
					>
						Download {activeDeckName}.INC
					</button>
				</div>
			</ParameterSection>

			<ParameterSection
				title="3. Uncertainty (P10/P90) & Hysteresis"
				badge="Land C={fmtNum(projectData.relpermHysteresisLandC, 2)}"
				defaultOpen={false}
			>
				<div class="space-y-2">
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5">
						<div class="mb-1 flex items-center justify-between text-[9.5px] font-semibold text-[var(--text-secondary)]">
							<span>Low / Base / High SCAL Envelopes</span>
							{#if workbench.scalResult?.uncertainty}
								<span class="mono-num text-[8.5px] text-blue-700">{workbench.scalResult.uncertainty.provenance}</span>
							{/if}
						</div>
						<div class="flex items-center gap-1.5">
							<button
								type="button"
								disabled={isComputingExtra}
								onclick={computeUncertaintyEnvelope}
								class="h-6 flex-1 rounded-xs border border-[var(--accent-primary)] bg-blue-50 px-2 text-[9.5px] font-semibold text-[var(--accent-primary)] hover:bg-blue-100 disabled:opacity-40"
							>
								Compute P10 / P90 Band
							</button>
							<label class="flex cursor-pointer items-center gap-1 text-[9.5px] text-[var(--text-secondary)]">
								<input type="checkbox" bind:checked={projectData.relpermShowUncertainty} />
								<span>Show</span>
							</label>
						</div>
					</div>

					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1.5">
						<div class="mb-1 flex items-center justify-between text-[9.5px] font-semibold text-[var(--text-secondary)]">
							<span>Trapping Hysteresis (EHYSTR)</span>
							<div class="flex gap-1">
								{#each [['killough', 'Killough'], ['carlson', 'Carlson']] as [hm, hl]}
									<button
										type="button"
										onclick={() => {
											projectData.relpermHysteresisModel = hm as any;
											relpermPendingSave = true;
										}}
										class="rounded-xs border px-1 py-0.2 text-[8.5px] {projectData.relpermHysteresisModel === hm ? 'border-[var(--accent-primary)] bg-blue-50 font-semibold text-[var(--accent-primary)]' : 'border-[var(--border-hairline)] bg-white text-[var(--text-secondary)]'}"
									>
										{hl}
									</button>
								{/each}
							</div>
						</div>
						<NumericScrubber
							label="Land Trapping Constant (C)"
							bind:value={projectData.relpermHysteresisLandC}
							min={0.2}
							max={10.0}
							step={0.1}
							onchange={() => (relpermPendingSave = true)}
						/>
						<div class="mt-1 flex items-center gap-1.5">
							<button
								type="button"
								disabled={isComputingExtra}
								onclick={computeHysteresisPreview}
								class="h-6 flex-1 rounded-xs border border-[var(--border-hairline)] bg-white px-2 text-[9.5px] font-semibold text-[var(--text-primary)] hover:bg-slate-100 disabled:opacity-40"
							>
								Preview Scanning Curve
							</button>
							<label class="flex cursor-pointer items-center gap-1 text-[9.5px] text-[var(--text-secondary)]">
								<input type="checkbox" bind:checked={projectData.relpermShowHysteresis} />
								<span>Overlay</span>
							</label>
						</div>
					</div>
				</div>
			</ParameterSection>
			{/if}
		{/if}

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={scalRelpermProvenanceEnvelope}
				title="SCAL & Rel-Perm Equation & Provenance"
				scopeLevel="project"
				runHistory={projectData.getModuleRunHistory(['swirr_corr', 'swirr-corr'])}
				onRerun={() =>
					workbench.scalSubMode === 'static' ? void computeSwirrAndPc() : void computeScal()
				}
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
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		{#if workbench.scalSubMode === 'static'}
			<button
				type="button"
				disabled={projectData.isComputingMultiWell ||
					projectData.isSavingMultiWell ||
					isApplying}
				onclick={computeSwirrAndPc}
				class="mr-1.5 h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
			>
				{isApplying ? 'Computing...' : 'Compute Swirr & Pc'}
			</button>
			<button
				type="button"
				disabled={projectData.isComputingMultiWell ||
					projectData.isSavingMultiWell ||
					!projectData.hasPendingMultiWell('swirr-corr')}
				onclick={saveAllWells}
				title={projectData.hasPendingMultiWell('swirr-corr')
					? 'Save computed SWIRR curve across all project wells'
					: 'Compute Swirr correlation first to enable saving'}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
			>
				{projectData.isSavingMultiWell ? 'Saving...' : 'Save All Wells'}
			</button>
		{:else}
			<button
				type="button"
				disabled={projectData.isComputingMultiWell || projectData.isSavingMultiWell}
				onclick={computeScal}
				class="mr-1.5 h-7 flex-1 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
			>
				{projectData.isComputingMultiWell ? 'Computing...' : 'Compute Rel-Perm'}
			</button>
			<button
				type="button"
				disabled={projectData.isComputingMultiWell ||
					projectData.isSavingMultiWell ||
					!relpermPendingSave}
				onclick={saveRelpermParams}
				class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
			>
				Save Params
			</button>
		{/if}
	</div>
</div>
