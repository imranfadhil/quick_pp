<script lang="ts">
	import { api, postJson } from '$lib/api/client';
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
	import { projectData } from '$lib/state/projectData.svelte';
	import { wellData } from '$lib/state/wellData.svelte';
	import { workbench } from '$lib/state/workbench.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import {
		depthFromMeters,
		depthToMeters,
		formatDepthInput,
		khFromMdMeters,
		khUnitLabel
	} from '$lib/utils/depthUnits';
	import {
		CHOO_SHF_FLUID_PRESETS,
		deriveChooShfGroups,
		seedChooShfFwlM,
		type ChooShfFluidPresetKey
	} from '$lib/utils/chooShf';
	import { toFiniteOrNull } from '$lib/utils/numericGuards';
	import { fmtNum } from '$lib/utils/formatters';
	import { thomasStieberAvailable } from '$lib/utils/lithology';
	import {
		buildPermRequestPayload,
		calculateMethodComparison,
		detectGrainSizeCurves,
		detectSwirrCurves,
		isLikelyGrainSizeCurve,
		resolveChooRgCurve,
		type PermSwirrInfo
	} from '$lib/utils/methodComparison';
	import { computePermBucklesAnalysis } from '$lib/utils/permBuckles';
	import { satBasisCurves } from '$lib/utils/satBasis';
	import {
		buildPermStatsTooltip,
		gradeCcc,
		gradePermFactor,
		gradePermLogBias,
		gradePermLogRmse,
		gradeR2Parity,
		metricCardToneClass
	} from '$lib/utils/coreParityMetrics';

	// Model parameters live in shared workbench state so they survive module switches and can be
	// restored per zone / depth interval from saved well config.
	const pp = workbench.permParams;
	let basisContract = $derived(satBasisCurves(projectData.poroSatBasis));

	const isSwirrMethod = $derived(
		pp.method === 'timur' ||
			pp.method === 'tixier' ||
			pp.method === 'coates' ||
			pp.method === 'morris_biggs' ||
			pp.method === 'morris_biggs_modified'
	);

	let isCarbonateModel = $derived(workbench.lithoParams.model === 'carbonate');
	let hasPhiVugCurve = $derived(
		Boolean(wellData.curves['PHI_VUG']?.some((v) => Number.isFinite(v) && v > 0))
	);
	let isCoreCorrected = $derived(
		Boolean(workbench.scalParams.core_corrected || (wellData.config as any)?.core_corrected)
	);

	let hasTsAvailable = $derived.by(() => {
		const ps = wellData.curves['PHIT_SAND'];
		return thomasStieberAvailable(
			workbench.lithoParams.model,
			Boolean(workbench.tsParams.enabled && ps && ps.some((v) => Number.isFinite(v)))
		);
	});

	let availableSwirrCurves = $derived(detectSwirrCurves(wellData.curves));
	let hasSwirrCurve = $derived(availableSwirrCurves.length > 0);

	// Keep selected swirrCurve valid when switching wells
	$effect(() => {
		if (availableSwirrCurves.length > 0 && !availableSwirrCurves.includes(pp.swirrCurve)) {
			pp.swirrCurve = availableSwirrCurves[0];
		}
	});

	// Choo (2010) eq. 9 grain-radius prefactor: candidate grain-size curves on this well
	let availableGrainCurves = $derived(detectGrainSizeCurves(wellData.curves));
	let likelyGrainCurves = $derived(availableGrainCurves.filter(isLikelyGrainSizeCurve));
	$effect(() => {
		if (pp.chooPrefactorSource !== 'rg_curve') return;
		if (pp.rgCurve && !availableGrainCurves.includes(pp.rgCurve)) {
			pp.rgCurve = likelyGrainCurves[0] ?? '';
		} else if (!pp.rgCurve && likelyGrainCurves.length > 0) {
			pp.rgCurve = likelyGrainCurves[0];
		}
	});

	function handleChooPrefactorSourceChange() {
		if (pp.chooPrefactorSource === 'rg_curve') {
			if (!pp.rgCurve || !availableGrainCurves.includes(pp.rgCurve)) {
				pp.rgCurve = likelyGrainCurves[0] ?? '';
			}
			if (!pp.rgCurve) {
				lastChooRgInfo = null;
				return;
			}
		}
		void executePerm(false);
	}

	function handleChooRgSubControlChange() {
		if (pp.chooPrefactorSource === 'rg_curve' && !resolveChooRgCurve(pp.rgCurve, wellData.curves)) {
			return;
		}
		void executePerm(false);
	}

	type ChooRgInfo = {
		source: 'rg_constant' | 'rg_curve';
		curve?: string;
		unit?: string;
		unit_origin?: 'stored' | 'declared';
		is_diameter?: boolean;
		coverage_pct?: number;
		rg_um_p10?: number | null;
		rg_um_p50?: number | null;
		rg_um_p90?: number | null;
		a_md_p50?: number | null;
	};
	let lastChooRgInfo = $state<ChooRgInfo | null>(null);

	// Continuous cementation exponent M_CALC availability & stats (from Step 4 Saturation)
	let mCalcStats = $derived.by(() => {
		const mArr = wellData.curves['M_CALC'];
		if (!Array.isArray(mArr) || mArr.length === 0) return null;
		const indices =
			wellData.visibleIndices.length > 0
				? wellData.visibleIndices
				: mArr.map((_, i) => i);
		const vals: number[] = [];
		for (const idx of indices) {
			const v = mArr[idx];
			if (Number.isFinite(v) && v > 0.5 && v <= 5.0) {
				vals.push(v);
			}
		}
		if (vals.length === 0) return null;
		vals.sort((a, b) => a - b);
		const pct = (p: number) => {
			const pos = (vals.length - 1) * p;
			const lo = Math.floor(pos);
			const hi = Math.ceil(pos);
			return lo === hi ? vals[lo] : vals[lo] + (vals[hi] - vals[lo]) * (pos - lo);
		};
		const min = vals[0];
		const max = vals[vals.length - 1];
		return {
			count: vals.length,
			total: indices.length,
			coveragePct: (vals.length / Math.max(indices.length, 1)) * 100,
			min,
			p10: pct(0.1),
			p50: pct(0.5),
			p90: pct(0.9),
			max,
			isVarying: max - min > 1e-3
		};
	});

	let hasMCalcCurve = $derived(mCalcStats !== null);
	let chooContinuousMActive = $derived(pp.autoB && pp.useContinuousM && hasMCalcCurve);

	// Petrophysical guardrail when coupling Step 4 M_CALC into Choo B = m*(2/C + 1) + 2
	let chooContinuousMCaution = $derived.by((): { tone: 'amber' | 'neutral'; text: string } | null => {
		if (!chooContinuousMActive) return null;
		const sp = workbench.saturationParams;
		if (!sp.applyContinuousM) return null;
		const model = sp.continuousMModel;
		if (model === 'byrnes_cluff') {
			return {
				tone: 'amber',
				text: 'Byrnes-Cluff lowers electrical m at low φ (surface conductance / slot pores), which lowers B and can inflate Choo permeability in tight sands.'
			};
		}
		if (model === 'borai') {
			return {
				tone: 'amber',
				text: 'Borai lowers electrical m at low φ (carbonate vugs/fractures), which lowers B and can inflate Choo permeability in tight rock.'
			};
		}
		if (model === 'shell_lucia') {
			return {
				tone: 'amber',
				text: 'Shell tight-carbonate m spikes at low φ (high B), and Choo is formulated for clastic Sand-Silt-Clay.'
			};
		}
		if (model === 'calibrated') {
			if (Math.abs((sp.a ?? 1.0) - 1.0) > 0.02) {
				return {
					tone: 'amber',
					text: `Choo assumes unit tortuosity (a = 1.0), whereas Step 4 water-leg m was paired with a = ${fmtNum(sp.a, 2)}.`
				};
			}
			return {
				tone: 'neutral',
				text: 'Ensure water-leg M_CALC reflects clean-sand tortuosity; shaly apparent m can double-count Choo clay attenuation.'
			};
		}
		return null;
	});

	// Derived effective Choo porosity exponent B (scalar or P50/P10-P90 from M_CALC)
	let chooDerivedB = $derived(
		pp.C > 0 ? pp.m * (2.0 / pp.C + 1.0) + 2.0 : pp.B
	);
	let chooDerivedBStats = $derived.by(() => {
		if (!chooContinuousMActive || !mCalcStats || pp.C <= 0) return null;
		const factor = 2.0 / pp.C + 1.0;
		return {
			p50: mCalcStats.p50 * factor + 2.0,
			p10: mCalcStats.p10 * factor + 2.0,
			p90: mCalcStats.p90 * factor + 2.0,
			isVarying: mCalcStats.isVarying
		};
	});

	// SCAL Swirr quick-fill presets (from project-level MultiWellSwirr fit, if available)
	const scalSwirrPresets = $derived.by(() => {
		const plugs = (projectData.swirrResult?.plugs ?? []).filter(
			(p) => p.included && p.extracted_swirr !== null && Number.isFinite(p.extracted_swirr)
		);
		if (plugs.length === 0) return [] as Array<{ key: string; label: string; value: number }>;
		const items: Array<{ key: string; label: string; value: number }> = [];
		const meanAll =
			plugs.reduce((acc, p) => acc + (p.extracted_swirr as number), 0) / plugs.length;
		items.push({
			key: 'global',
			label: `SCAL Mean (${fmtNum(meanAll, 3)})`,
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
				value: Number(m.toFixed(3))
			});
		}
		return items;
	});

	// Live Buckles & Swirr irreducibility QC (auto-updates once Step 4 Saturation is present)
	let liveBucklesQc = $derived.by(() => {
		const curves = wellData.curves;
		return computePermBucklesAnalysis({
			depths: curves['DEPT'] ?? curves['DEPTH'] ?? [],
			tvdss: curves['TVDSS'] ?? curves['TVD_SS'],
			tvd: curves['TVD'],
			visibleIndices: wellData.visibleIndices,
			phit: curves['PHIT'],
			phie: curves['PHIE'],
			swt: curves['SWT'],
			swe: curves['SWE'],
			sw: curves['SW'],
			vshale: curves['VSHALE'] ?? curves['VCLAY'],
			coalFlag: curves['COAL_FLAG'],
			vcoal: curves['VCOAL'],
			badhole: curves['BADHOLE'] ?? curves['BAD_HOLE'] ?? curves['BAD_HOLE_FLAG'],
			zones: wellData.zonesColumn,
			basis: pp.swirrBasis === 'effective' || pp.swirrBasis === 'total' ? pp.swirrBasis : 'auto',
			swMax: workbench.saturationParams.swPayCutoff ?? 0.65
		});
	});

	let canEstimateBuckles = $derived(liveBucklesQc.p15Bvw !== null && liveBucklesQc.cleanPayCount >= 3);

	let bucklesQcHint = $state<string | null>(null);

	function estimateBucklesFromPay() {
		const res = liveBucklesQc;
		if (res.p15Bvw === null || res.cleanPayCount < 3) {
			wellData.lastError =
				res.qcStatus === 'water_bearing'
					? res.qcDetail
					: `No clean pay samples (φ ≥ 0.05, Sw ≤ ${res.swMaxUsed.toFixed(2)}, Vsh ≤ 0.4) to estimate Buckles BVW.`;
			return;
		}
		pp.bvwIrr = Number(Math.max(0.005, Math.min(0.25, res.p15Bvw)).toFixed(4));
		pp.swirrBasis = res.basisUsed;
		bucklesQcHint = `Applied ${res.phiCurveLabel}×${res.swCurveLabel} P15=${res.p15Bvw.toFixed(3)} (${res.qcLabel})`;
		void executePerm(false);
	}

	let lastSwirrInfo = $state<PermSwirrInfo | null>(null);
	let lastMbFluidSummary = $state<string | null>(null);
	let showAdvancedCoeffs = $state(false);
	let showPhysicalBounds = $state(false);

	// Core calibration state
	let calFitExponents = $state(false);
	let isCalibrating = $state(false);
	let calMessage = $state<string | null>(null);
	let calError = $state<string | null>(null);

	$effect(() => {
		void workbench.projectId;
		void workbench.wellId;
		lastSwirrInfo = null;
		lastMbFluidSummary = null;
		lastChooRgInfo = null;
		calMessage = null;
		calError = null;
	});

	function resetMethodConstants() {
		if (pp.method === 'choo') {
			pp.m = 2.0;
			pp.A = 1.65e7;
			pp.B = 3.0;
			pp.C = 1.78;
			pp.autoB = true;
			pp.useContinuousM = false;
			pp.chooPrefactorSource = 'A';
			pp.rgUm = 200.0;
			pp.rgCurveUnit = 'um';
			pp.rgCurveIsDiameter = false;
			pp.rgFallback = 'constant';
			pp.cClay = 6.0;
			pp.cSilt = 3.0;
		} else if (pp.method === 'kozeny_carman') {
			pp.s = 0.01;
		} else if (pp.method === 'timur') {
			pp.timurA = 0.136;
			pp.timurB = 4.4;
			pp.timurC = 2.0;
		} else if (pp.method === 'coates') {
			pp.coatesA = 1.0;
			pp.coatesB = 2.0;
			pp.coatesC = 2.0;
		} else if (pp.method === 'tixier') {
			pp.tixierC = 250.0;
		} else if (pp.method === 'morris_biggs') {
			pp.mbFluid = 'oil';
			pp.mbC = 250.0;
		} else if (pp.method === 'morris_biggs_modified') {
			pp.mbmC = 100.0;
		}
		void executePerm(false);
	}

	async function calibrateToCore() {
		if (!workbench.projectId || !workbench.wellId) return;
		isCalibrating = true;
		calError = null;
		calMessage = null;
		try {
			const payload = {
				...buildPermRequestPayload({ save: false }),
				fit_exponents: calFitExponents
			};
			const res = await postJson<{
				method: string;
				count: number;
				calibrated_params: Record<string, any>;
				before: { log10_rmse: number | null; log10_bias: number | null; factor_error: number | null };
				after: { log10_rmse: number | null; log10_bias: number | null; factor_error: number | null };
				notes?: string[];
				swirr_info?: PermSwirrInfo | null;
			}>(
				`/quick_pp/workspace/projects/${encodeURIComponent(String(workbench.projectId))}/wells/${encodeURIComponent(workbench.wellId)}/permeability/calibrate`,
				payload
			);
			const cp = res.calibrated_params ?? {};
			if (pp.method === 'choo' && pp.chooPrefactorSource === 'rg_constant') {
				// Backend expresses calibrated A as an apparent grain radius (Choo 2010 eq. 9)
				if (typeof cp.rg_um === 'number') pp.rgUm = cp.rg_um;
			} else if (typeof cp.A === 'number') {
				pp.A = cp.A;
			}
			if (typeof cp.B === 'number') pp.B = cp.B;
			if (typeof cp.auto_B === 'boolean') pp.autoB = cp.auto_B;
			if (typeof cp.s === 'number') pp.s = cp.s;
			if (typeof cp.timur_a === 'number') pp.timurA = cp.timur_a;
			if (typeof cp.timur_b === 'number') pp.timurB = cp.timur_b;
			if (typeof cp.timur_c === 'number') pp.timurC = cp.timur_c;
			if (typeof cp.coates_a === 'number') pp.coatesA = cp.coates_a;
			if (typeof cp.coates_b === 'number') pp.coatesB = cp.coates_b;
			if (typeof cp.coates_c === 'number') pp.coatesC = cp.coates_c;
			if (typeof cp.tixier_c === 'number') pp.tixierC = cp.tixier_c;
			if (typeof cp.mb_c === 'number') pp.mbC = cp.mb_c;
			if (typeof cp.mbm_c === 'number') pp.mbmC = cp.mbm_c;
			if (typeof cp.mb_fluid === 'string') pp.mbFluid = cp.mb_fluid as any;

			const beforeRmse = fmtNum(res.before?.log10_rmse, 3);
			const afterRmse = fmtNum(res.after?.log10_rmse, 3);
			const noteStr = res.notes?.length ? ` (${res.notes.join(' ')})` : '';
			calMessage = `Calibrated on n=${res.count} plugs: log₁₀ RMSE ${beforeRmse} → ${afterRmse}${noteStr}`;
			await executePerm(false);
		} catch (e: unknown) {
			calError = e instanceof Error ? e.message : String(e);
		} finally {
			isCalibrating = false;
		}
	}

	async function executePerm(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		if (
			pp.method === 'choo' &&
			pp.chooPrefactorSource === 'rg_curve' &&
			!resolveChooRgCurve(pp.rgCurve, wellData.curves)
		) {
			wellData.lastError = 'Select a grain-size curve before computing Choo permeability.';
			return;
		}
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		const selectionMode = selectionIndices !== null;
		const wellGeneration = wellData.wellLoadGeneration;
		wellData.permeabilityComparison = null;
		wellData.permeabilityComparisonError = null;
		wellData.isCalculating = true;
		wellData.lastError = null;
		try {
			const body = buildPermRequestPayload({ save: persist && !selectionMode });
			const { data, error } = await api.POST(
				'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/permeability',
				{
					params: {
						path: { project_id: workbench.projectId, well_name: workbench.wellId }
					},
					body: body as any
				}
			);
			if (error || !data) {
				throw new Error(String((error as any)?.detail ?? 'Permeability calculation failed'));
			}
			const anyData = data as any;
			lastSwirrInfo = anyData.swirr_info ?? null;
			lastMbFluidSummary = anyData.mb_fluid_summary ?? null;
			lastChooRgInfo = (anyData.choo_rg_info as ChooRgInfo | null) ?? null;
			if (anyData.provenance) {
				wellData.setModuleProvenance('permeability', anyData.provenance);
			}
			wellData.mergeComputedCurves(data.data, data.stats, selectionIndices);
			const permOwnedCols = Object.keys(data.data || {}).filter(
				(c) => !['DEPTH', 'DEPT', 'PHIT', 'VCLAY', 'VSILT'].includes(c.toUpperCase())
			);
			wellData.markModuleComputed('perm', permOwnedCols);
			wellData.permCoreMetrics = data.core_metrics;
			if (!selectionMode) {
				try {
					const comparison = await calculateMethodComparison('permeability');
					if (wellGeneration !== wellData.wellLoadGeneration) return;
					wellData.permeabilityComparison = comparison.data;
					wellData.permeabilityComparisonKey = comparison.key;
				} catch (e: unknown) {
					if (wellGeneration !== wellData.wellLoadGeneration) return;
					wellData.permeabilityComparisonError = `Permeability comparison failed: ${e instanceof Error ? e.message : String(e)}`;
					wellData.lastError = wellData.permeabilityComparisonError;
				}
			}
			if (persist) {
				if (selectionMode) {
					await wellData.saveModuleComputed('perm', 'Permeability Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Permeability Saved ✓';
					void wellData.refreshStaleCurves();
					void wellData.refreshCalcRunHistory();
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Permeability error';
		} finally {
			wellData.isCalculating = false;
		}
	}

	let permDraftParams = $derived.by(() => {
		const pp = workbench.permParams;
		return {
			method: pp.method,
			matrix_porosity_only: Boolean(pp.useMatrixPorosity),
			use_thomas_stieber: Boolean(hasTsAvailable && workbench.tsParams.useInPerm)
		};
	});

	let permProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const pp = workbench.permParams;
		const permArr = wellData.curves['PERM'] ?? [];
		const { staleUpstream, staleDownstream } = splitStalenessForOutputs(
			['PERM', 'PERM_DST'],
			wellData.staleCurvesMeta,
			wellData.staleCurveNames
		);
		const backendEnv = wellData.getModuleProvenance('permeability');
		if (backendEnv) {
			return {
				...backendEnv,
				stale_upstream: staleUpstream,
				stale_downstream:
					backendEnv.stale_downstream && backendEnv.stale_downstream.length > 0
						? backendEnv.stale_downstream
						: staleDownstream
			};
		}
		const basis = projectData.poroSatBasis ?? 'total';
		const basisInfo = satBasisCurves(basis);
		return {
			module: 'permeability',
			method: pp.method,
			basis,
			ssot_anchor: 'sw-step-5-perm',
			ssot_anchors: ['sw-step-5-perm', 'method-perm-empirical-models', 'method-perm-swirr-sources'],
			triggered_by: 'ui',
			saved: null,
			params_used: {
				method: { value: pp.method, origin: 'user' },
				porosity_curve: { value: pp.useMatrixPorosity ? 'PHI_MATRIX' : basisInfo.phi, origin: 'user' },
				matrix_porosity_only: { value: Boolean(pp.useMatrixPorosity), origin: 'user' },
				use_thomas_stieber: { value: Boolean(workbench.tsParams.useInPerm), origin: 'user' },
				...(lastSwirrInfo?.mode_used
					? { swirr_source: { value: lastSwirrInfo.mode_used, origin: 'calibrated' } }
					: {})
			},
			units: { PERM: 'mD', porosity_curve: 'v/v' },
			qc: computeClippingQc(permArr, 1e-4, 1e5),
			core_parity: wellData.permCoreMetrics?.count
				? {
						curve: 'CPERM',
						n: wellData.permCoreMetrics.count,
						r2: wellData.permCoreMetrics.r2,
						rmse: wellData.permCoreMetrics.rmse,
						basis: 'log10(mD)'
					}
				: null,
			stale_upstream: staleUpstream,
			stale_downstream: staleDownstream
		};
	});

	async function savePerm() {
		await wellData.saveModuleComputed('perm', 'Permeability Saved ✓');
	}

	// --- DST / well-test kh comparison (read-only unless a PERM_DST curve is saved) ---
	interface DstSubInterval {
		top: number;
		bottom: number;
		gross_thickness: number;
		gross_thickness_md?: number;
		net_thickness: number | null;
		kh_log: number | null;
		kh_log_gross: number | null;
		kh_log_net: number | null;
		kh_share: number | null;
	}

	interface DstKhRow {
		name: string;
		top: number;
		bottom: number;
		interval_count?: number;
		is_commingled?: boolean;
		envelope_thickness?: number;
		thickness_basis?: 'TVD' | 'MD';
		tvd_md_ratio?: number | null;
		intervals?: DstSubInterval[];
		kh_dst: number | null;
		kh_source: 'REPORTED' | 'K_X_H' | 'ESTIMATED' | null;
		kh_log: number | null;
		basis: 'NET' | 'GROSS';
		gross_thickness: number;
		gross_thickness_md?: number;
		net_thickness: number | null;
		ntg: number | null;
		ratio: number | null;
		log10_residual: number | null;
		multiplier: number | null;
		usable: boolean;
		warnings: string[];
	}

	let dstUseNet = $state(true);
	let dstUseTvd = $state(true);
	let dstPhieMin = $state(0.05);
	let dstVshMax = $state(0.5);
	let dstUseSw = $state(false);
	let dstSwMax = $state(0.5);
	let dstRows = $state<DstKhRow[]>([]);
	let dstBasis = $state<string>('');
	let dstThicknessBasis = $state<string>('');
	let dstLoading = $state(false);
	let dstError = $state<string | null>(null);
	let dstSelected = $state<Record<string, boolean>>({});
	let dstExpanded = $state<Record<string, boolean>>({});
	let dstMessage = $state<string | null>(null);

	let hasSwCurve = $derived.by(() => {
		const swCurves = [wellData.curves['SWT'], wellData.curves['SWE'], wellData.curves['SW']];
		return swCurves.some((arr) => Array.isArray(arr) && arr.some((v) => Number.isFinite(v)));
	});

	let hasDstData = $derived(
		wellData.perforations.some((p) =>
			[p.kh_reported, p.k_reported, p.q_oil, p.q_gas, p.q_water, p.pwf, p.p_avg].some(
				(v) => v !== null && v !== undefined
			)
		)
	);

	const KH_SOURCE_LABEL: Record<string, string> = {
		REPORTED: 'Reported',
		K_X_H: 'k × h',
		ESTIMATED: 'Estimated'
	};

	async function runDstComparison(save: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		dstLoading = true;
		dstError = null;
		dstMessage = null;
		try {
			const apply = save ? Object.keys(dstSelected).filter((n) => dstSelected[n]) : [];
			const permCurve = wellData.curves['PERM'];
			const permDepths = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'];
			const unsavedPerm =
				wellData.pendingModuleCurves['perm']?.includes('PERM') && permCurve && permDepths
					? {
							perm_values: permCurve.map((value) =>
								Number.isFinite(value) ? value : null
							),
							perm_depths: permDepths.map((value) =>
								Number.isFinite(value) ? value : null
							)
						}
					: {};
			const res = await postJson<{
				basis: string;
				thickness_basis?: string;
				results: DstKhRow[];
				applied: string[];
				saved_rows: number;
				data?: Record<string, Array<number | null>> | null;
			}>(
				`/quick_pp/workspace/projects/${encodeURIComponent(String(workbench.projectId))}/wells/${encodeURIComponent(workbench.wellId)}/dst_kh_comparison`,
				{
					use_net: dstUseNet,
					use_tvd: dstUseTvd,
					phie_min: dstPhieMin,
					vsh_max: dstVshMax,
					sw_max: dstUseNet && dstUseSw && hasSwCurve ? dstSwMax : null,
					sat_basis: projectData.poroSatBasis,
					perforations: wellData.perforations,
					...unsavedPerm,
					apply_names: apply,
					save
				}
			);
			dstRows = res.results ?? [];
			dstBasis = res.basis ?? '';
			dstThicknessBasis = res.thickness_basis ?? '';
			if (save) {
				if (res.data) {
					wellData.mergeComputedCurves(res.data);
				}
				dstMessage = res.applied.length
					? `PERM_DST saved (${res.applied.join(', ')}); PERM unchanged`
					: 'No usable test selected; nothing saved';
			}
		} catch (e: unknown) {
			dstError = e instanceof Error ? e.message : String(e);
		} finally {
			dstLoading = false;
		}
	}

	function fmtKh(v: number | null | undefined): string {
		return v === null || v === undefined || !Number.isFinite(v)
			? '–'
			: fmtNum(khFromMdMeters(v, depthDisplay.unit), 1);
	}

	function fmtDepth(v: number | null | undefined): string {
		return v === null || v === undefined || !Number.isFinite(v)
			? '–'
			: fmtNum(depthFromMeters(v, depthDisplay.unit), 1);
	}

	function dstRowKey(row: DstKhRow): string {
		return `${row.name}::${row.top}`;
	}

	function toggleDstExpand(row: DstKhRow) {
		const k = dstRowKey(row);
		dstExpanded[k] = !dstExpanded[k];
	}

	// --- Choo (2010) SHF Cross-Check (SW_CHOO vs SWT; independent of SCAL curve fitting) ---
	interface ChooShfGroupResult {
		group: string;
		zones: string[];
		fwl_m: number | null;
		contact_fwl_m: number | null;
		delta_fwl_m: number | null;
		estimated: boolean;
		n_fit: number;
		n_transition: number | null;
		poorly_constrained: boolean;
		rmse: number | null;
		mae: number | null;
		bias: number | null;
		warnings: string[];
	}

	interface ChooShfResponse {
		well_name: string;
		tvdss_source: string;
		group_mode: 'single' | 'pressure_system' | 'zone';
		fwl_used_m: number | null;
		fwl_by_group_m: Record<string, number | null>;
		group_results: ChooShfGroupResult[];
		metrics: {
			count: number;
			rmse: number | null;
			mae: number | null;
			bias: number | null;
			r2: number | null;
			within_10su_pct: number | null;
			basis: string;
			sw_curve: string;
		};
		warnings: string[];
		saved: boolean;
		saved_rows: number;
		stats?: Record<string, any>;
		data?: Record<string, (number | null)[]>;
	}

	let chooShfFluidPreset = $state<ChooShfFluidPresetKey>('oil');
	let chooShfB0 = $state(0.4);
	let chooShfGw = $state(CHOO_SHF_FLUID_PRESETS.oil.gw);
	let chooShfGhc = $state(CHOO_SHF_FLUID_PRESETS.oil.ghc);
	let chooShfIft = $state(CHOO_SHF_FLUID_PRESETS.oil.ift);
	let chooShfTheta = $state(CHOO_SHF_FLUID_PRESETS.oil.theta);
	let chooShfGroupByZone = $state(false);
	let chooShfFwlInput = $state('');
	let chooShfFwlByGroupInput = $state<Record<string, string>>({});
	let chooShfLoading = $state(false);
	let chooShfError = $state<string | null>(null);
	let chooShfMessage = $state<string | null>(null);
	let chooShfResult = $state<ChooShfResponse | null>(null);

	let hasTvdssAvailable = $derived.by(() => {
		const c = wellData.curves;
		for (const k of ['TVDSS', 'TVD_SS', 'DEPT_TVDSS', 'DEPTH_TVDSS', 'TVD']) {
			if (Array.isArray(c[k]) && c[k].some((v) => Number.isFinite(v))) return true;
		}
		return (wellData.survey?.length ?? 0) >= 2;
	});
	let hasPermForShf = $derived(
		Boolean(wellData.curves['PERM']?.some((v) => Number.isFinite(v) && v > 0))
	);
	let hasSwtForShf = $derived(
		Boolean(wellData.curves['SWT']?.some((v) => Number.isFinite(v)))
	);
	let chooShfCompartments = $derived(
		deriveChooShfGroups(wellData.tops ?? [], workbench.selectedZones ?? [])
	);
	let hasMultiCompartments = $derived(chooShfCompartments.groups.length > 1);

	let chooShfSeededKey = '';
	$effect(() => {
		const unit = depthDisplay.unit;
		const key = `${workbench.projectId ?? ''}:${workbench.wellId ?? ''}:${unit}:${chooShfCompartments.groups.map((g) => g.name).join(',')}`;
		if (key === chooShfSeededKey) return;
		chooShfSeededKey = key;
		seedChooShfInputsFromContext();
		chooShfResult = null;
		chooShfError = null;
		chooShfMessage = null;
	});

	function applyChooShfFluidPreset(preset: 'oil' | 'gas') {
		chooShfFluidPreset = preset;
		const p = CHOO_SHF_FLUID_PRESETS[preset];
		chooShfGw = p.gw;
		chooShfGhc = p.ghc;
		chooShfIft = p.ift;
		chooShfTheta = p.theta;
	}

	function seedChooShfInputsFromContext() {
		const unit = depthDisplay.unit;
		const shfByZone = projectData.shfParams?.fwlByZone ?? {};
		const shfFallback = projectData.shfParams?.fwl ?? null;
		const primaryGrp = chooShfCompartments.groups[0] ?? { name: 'ALL', zones: [] };
		const seededSingle = seedChooShfFwlM(
			primaryGrp.name,
			primaryGrp.zones,
			wellData.contacts ?? [],
			shfByZone,
			shfFallback
		);
		chooShfFwlInput = seededSingle !== null ? formatDepthInput(seededSingle, unit, 2) : '';
		const nextMap: Record<string, string> = {};
		for (const grp of chooShfCompartments.groups) {
			const val = seedChooShfFwlM(
				grp.name,
				grp.zones,
				wellData.contacts ?? [],
				shfByZone,
				shfFallback
			);
			nextMap[grp.name] = val !== null ? formatDepthInput(val, unit, 2) : '';
		}
		chooShfFwlByGroupInput = nextMap;
	}

	function resetChooShf() {
		applyChooShfFluidPreset('oil');
		chooShfB0 = 0.4;
		chooShfGroupByZone = false;
		seedChooShfInputsFromContext();
		chooShfResult = null;
		chooShfError = null;
		chooShfMessage = null;
	}

	function parseFwlInputToMeters(raw: string | undefined): number | null {
		const trimmed = String(raw ?? '').trim();
		if (!trimmed) return null;
		const num = toFiniteOrNull(Number(trimmed));
		if (num === null) return null;
		return depthToMeters(num, depthDisplay.unit);
	}

	async function runChooShfCrossCheck(options: { estimateFwl?: boolean; save?: boolean } = {}) {
		if (!workbench.projectId || !workbench.wellId) return;
		const estimateFwl = Boolean(options.estimateFwl);
		const save = Boolean(options.save);
		const unit = depthDisplay.unit;
		const singleFwlM = parseFwlInputToMeters(chooShfFwlInput);
		const usePerZone = Boolean(chooShfGroupByZone && hasMultiCompartments);
		const fwlByZoneM: Record<string, number> = {};
		if (usePerZone) {
			for (const grp of chooShfCompartments.groups) {
				const parsed = parseFwlInputToMeters(chooShfFwlByGroupInput[grp.name]);
				if (parsed !== null) fwlByZoneM[grp.name] = parsed;
			}
		}

		if (!estimateFwl && !usePerZone && singleFwlM === null) {
			chooShfError = `Enter FWL (${unit} TVDSS) or click "Estimate FWL from SWT".`;
			return;
		}
		if (!estimateFwl && usePerZone && Object.keys(fwlByZoneM).length === 0 && singleFwlM === null) {
			chooShfError = `Enter at least one compartment FWL (${unit} TVDSS) or click "Estimate from SWT".`;
			return;
		}

		chooShfLoading = true;
		chooShfError = null;
		chooShfMessage = null;
		const curves = wellData.curves;
		const clean = (arr: number[] | undefined) =>
			arr?.length ? arr.map((v) => (Number.isFinite(v) ? v : null)) : undefined;
		const tvdssKey = ['TVDSS', 'TVD_SS', 'DEPT_TVDSS', 'DEPTH_TVDSS'].find(
			(k) => Array.isArray(curves[k]) && curves[k].length > 0
		);
		try {
			const res = await postJson<ChooShfResponse>(
				`/api/v1/permeability/projects/${encodeURIComponent(String(workbench.projectId))}/wells/${encodeURIComponent(workbench.wellId)}/choo-shf`,
				{
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					zones: workbench.selectedZones.length ? [...workbench.selectedZones] : null,
					fwl_tvdss: singleFwlM,
					fwl_by_zone: usePerZone && Object.keys(fwlByZoneM).length > 0 ? fwlByZoneM : null,
					group_by_zone: usePerZone,
					estimate_fwl: estimateFwl,
					b0: chooShfB0,
					gw: chooShfGw,
					ghc: chooShfGhc,
					ift: chooShfIft,
					theta: chooShfTheta,
					perm_method: pp.method,
					depths: clean(curves['DEPT'] ?? curves['DEPTH']),
					perm_values: clean(curves['PERM']),
					phit_values: clean(curves['PHIT']),
					phie_values: clean(curves['PHIE']),
					swt_values: clean(curves['SWT']),
					tvdss_values: tvdssKey ? clean(curves[tvdssKey]) : undefined,
					save
				}
			);
			chooShfResult = res;
			if (estimateFwl) {
				if (res.fwl_used_m !== null && Number.isFinite(res.fwl_used_m)) {
					chooShfFwlInput = formatDepthInput(res.fwl_used_m, unit, 2);
				}
				if (usePerZone && res.fwl_by_group_m) {
					const updated = { ...chooShfFwlByGroupInput };
					for (const [g, val] of Object.entries(res.fwl_by_group_m)) {
						if (typeof val === 'number' && Number.isFinite(val)) {
							updated[g] = formatDepthInput(val, unit, 2);
						}
					}
					chooShfFwlByGroupInput = updated;
				}
			}
			if (res.data) {
				wellData.mergeComputedCurves(res.data, res.stats);
			}
			if (save) {
				chooShfMessage = `Saved SW_CHOO (${res.saved_rows} rows) — SWT and SW_SHF untouched.`;
			} else if (estimateFwl) {
				chooShfMessage = `Estimated FWL from SWT (b₀=${chooShfB0.toFixed(2)}) and plotted SW_CHOO preview.`;
			}
		} catch (e: unknown) {
			chooShfError = e instanceof Error ? e.message : String(e);
		} finally {
			chooShfLoading = false;
		}
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['perm']} />
		<ParameterSection title="Permeability Model" badge={pp.method.toUpperCase()}>
			<div class="grid grid-cols-[1fr_132px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Empirical Equation</span>
				<select
					bind:value={pp.method}
					onchange={() => {
						calMessage = null;
						calError = null;
					}}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="choo">Choo (Sand-Silt-Clay)</option>
					<option value="kozeny_carman">Kozeny-Carman</option>
					<option value="timur">Timur (1968)</option>
					<option value="tixier">Tixier (1949)</option>
					<option value="coates">Coates (1974)</option>
					<option value="morris_biggs">Morris-Biggs (1967)</option>
					<option value="morris_biggs_modified">Mod. Morris-Biggs (Shaly)</option>
				</select>
			</div>
			<div class="mt-1 flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-1 text-[9.5px]">
				<span class="text-[var(--text-muted)]">Porosity Input (Project SSOT)</span>
				<span class="mono-num font-semibold text-[var(--accent-primary)]">
					{pp.method === 'choo'
						? 'PHIT (Choo clay-explicit)'
						: pp.method === 'morris_biggs_modified'
							? 'PHIT + PHIE (Bound-water explicit)'
							: `${basisContract.phi} (${basisContract.basis})${isCarbonateModel && pp.useMatrixPorosity && hasPhiVugCurve ? ' − PHI_VUG' : ''}`}
				</span>
			</div>

			{#if isCarbonateModel}
				<div class="my-1.5 space-y-1 rounded-xs border border-amber-200 bg-amber-50/80 px-2 py-1.5 text-[10px] text-amber-950">
					<div class="font-semibold">Carbonate Applicability Notice</div>
					<p class="leading-snug text-[9.5px] text-amber-900">
						Empirical single-well equations were derived on intergranular sandstones; vuggy or fractured carbonates can deviate by 10–1000×. Calibrate to core plugs or use Multi-Well Lucia RFN / Winland / FZI Rock Typing + PERM_TRANS.
					</p>
					{#if hasPhiVugCurve}
						<label class="flex cursor-pointer items-center justify-between gap-2 pt-0.5 text-[10px] font-medium text-amber-950">
							<span title="Subtract separate-vug porosity (PHI_VUG) so non-touching vugs do not inflate matrix permeability">
								Evaluate on matrix porosity (φ − PHI_VUG)
							</span>
							<input
								type="checkbox"
								bind:checked={pp.useMatrixPorosity}
								onchange={() => executePerm(false)}
								class="h-3.5 w-3.5"
							/>
						</label>
					{/if}
				</div>
			{/if}

			{#if hasTsAvailable}
				<div class="my-1.5 rounded-xs border border-teal-200 bg-teal-50/70 px-2 py-1.5 text-[10.5px]">
					<label class="flex items-center justify-between gap-2 font-medium text-teal-950 cursor-pointer">
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								bind:checked={workbench.tsParams.useInPerm}
								onchange={() => executePerm(false)}
								class="h-3.5 w-3.5 rounded-xs border-teal-400 text-teal-700"
							/>
							<span>Use Thomas-Stieber Thin-Bed Inputs</span>
						</span>
						<span class="rounded-2xs bg-teal-100 px-1 py-0.5 font-mono text-[9px] font-bold text-teal-800">
							{workbench.tsParams.useInPerm ? 'TS Active' : 'Bulk'}
						</span>
					</label>
					<div class="mt-0.5 text-[9.5px] leading-snug text-teal-800">
						{#if workbench.tsParams.useInPerm}
							Evaluates sand lamina <span class="mono-num">k_sand(PHIT_SAND, VSH_DIS)</span> and weights horizontal permeability by <span class="mono-num">(1 − VSH_LAM)</span> while keeping bulk <span class="mono-num">PHIT</span> &amp; <span class="mono-num">VCLAY</span> intact.
						{:else}
							Using standard bulk <span class="mono-num">PHIT</span> and total <span class="mono-num">VCLAY</span>.
						{/if}
					</div>
				</div>
			{/if}

			{#if pp.method === 'choo'}
				<div class="grid grid-cols-[1fr_132px] items-center gap-x-2 py-0.5">
					<label
						for="choo-prefactor-source"
						class="text-[11px] font-medium text-[var(--text-primary)]"
						title="Choo (2010) eq. 9: A = 0.125·r_g²/10 (r_g = dominant grain radius, nm² converted to mD). Use a constant A, a constant r_g, or a depth-varying grain-size curve r_g(z)."
					>
						Prefactor Source
					</label>
					<select
						id="choo-prefactor-source"
						bind:value={pp.chooPrefactorSource}
						onchange={handleChooPrefactorSourceChange}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] text-[var(--text-primary)]"
					>
						<option value="A">Constant A (mD)</option>
						<option value="rg_constant">Constant r_g (µm)</option>
						<option value="rg_curve" disabled={availableGrainCurves.length === 0}>
							Grain-size curve r_g(z)
						</option>
					</select>
				</div>
				{#if pp.chooPrefactorSource === 'A'}
					<NumericScrubber
						label="Prefactor A"
						hint="Extrapolated clean-rock permeability scale at φt → 1 [mD]; A = 0.125·r_g² / (10 · 986.9233)."
						bind:value={pp.A}
						unit="mD"
						min={100}
						max={1e9}
						step={10000}
						decimals={0}
						onrun={() => executePerm(false)}
					/>
				{:else}
					<div class="my-1 space-y-0.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5 text-[10px]">
						{#if pp.chooPrefactorSource === 'rg_curve'}
							<div class="grid grid-cols-[1fr_110px] items-center gap-x-2">
								<label for="choo-rg-curve" class="text-[10.5px] font-medium text-[var(--text-secondary)]">
									Grain-size Curve
								</label>
								<select
									id="choo-rg-curve"
									bind:value={pp.rgCurve}
									onchange={() => {
										if (pp.rgCurve) void executePerm(false);
									}}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 font-mono text-[10.5px] text-[var(--text-primary)]"
								>
									<option value="">— Select curve —</option>
									{#each availableGrainCurves as cname (cname)}
										<option value={cname}>{cname}</option>
									{/each}
								</select>
							</div>
							<div class="grid grid-cols-[1fr_110px] items-center gap-x-2">
								<label
									for="choo-rg-unit"
									class="text-[10.5px] font-medium text-[var(--text-secondary)]"
									title="Used only when the curve has no stored unit; a stored LAS/DB unit always takes precedence"
								>
									Curve Unit
								</label>
								<select
									id="choo-rg-unit"
									bind:value={pp.rgCurveUnit}
									onchange={handleChooRgSubControlChange}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] text-[var(--text-primary)]"
								>
									<option value="um">µm</option>
									<option value="mm">mm</option>
									<option value="nm">nm</option>
								</select>
							</div>
							<label class="flex cursor-pointer items-center justify-between gap-2 py-0.5 text-[10.5px] font-medium text-[var(--text-secondary)]">
								<span title="Grain-size logs and sieve D50 usually report DIAMETER; Choo eq. 9 uses RADIUS (r = d/2)">
									Curve is grain diameter (r = d/2)
								</span>
								<input
									type="checkbox"
									bind:checked={pp.rgCurveIsDiameter}
									onchange={handleChooRgSubControlChange}
									class="h-3.5 w-3.5"
								/>
							</label>
							<div class="grid grid-cols-[1fr_110px] items-center gap-x-2">
								<label for="choo-rg-fallback" class="text-[10.5px] font-medium text-[var(--text-secondary)]">
									Null Gaps
								</label>
								<select
									id="choo-rg-fallback"
									bind:value={pp.rgFallback}
									onchange={handleChooRgSubControlChange}
									class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] text-[var(--text-primary)]"
								>
									<option value="constant">Fill w/ Constant r_g</option>
									<option value="null">Leave Null</option>
								</select>
							</div>
						{/if}
						{#if pp.chooPrefactorSource === 'rg_constant' || pp.rgFallback === 'constant'}
							<NumericScrubber
								label={pp.chooPrefactorSource === 'rg_curve' ? 'Fallback r_g (radius)' : 'Grain radius r_g'}
								bind:value={pp.rgUm}
								unit="µm"
								min={1}
								max={10000}
								step={5}
								decimals={1}
								onrun={handleChooRgSubControlChange}
							/>
						{/if}
						<div class="text-[9.5px] leading-snug text-[var(--text-muted)]">
							<span class="mono-num">A = 0.125·r_g²/10</span> (Choo 2010 eq. 9; nm² → mD).
							{#if lastChooRgInfo && lastChooRgInfo.source === pp.chooPrefactorSource}
								<span class="text-[var(--text-secondary)]">
									Applied A
									{lastChooRgInfo.source === 'rg_curve' ? 'P50' : ''}
									<span class="mono-num font-semibold">{fmtNum(lastChooRgInfo.a_md_p50 ?? null, 0)}</span> mD
									{#if lastChooRgInfo.source === 'rg_curve'}
										· r_g P10–P90
										<span class="mono-num font-semibold">
											{fmtNum(lastChooRgInfo.rg_um_p10 ?? null, 1)}–{fmtNum(lastChooRgInfo.rg_um_p90 ?? null, 1)}
										</span>
										µm · {fmtNum(lastChooRgInfo.coverage_pct ?? null, 0)}% valid · unit
										<span class="mono-num">{lastChooRgInfo.unit ?? '—'}</span>
										({lastChooRgInfo.unit_origin === 'stored' ? 'stored' : 'declared'})
									{/if}
								</span>
							{/if}
						</div>
					</div>
				{/if}
				<label class="mt-1 flex items-center justify-between gap-2 py-0.5 text-[11px] font-medium text-[var(--text-primary)] cursor-pointer">
					<span title="Compute porosity exponent B = m·((2/C) + 1) + 2 from cementation m and Choo geometry constant C">
						Auto-compute B from (m, C)
					</span>
					<input
						type="checkbox"
						bind:checked={pp.autoB}
						onchange={() => executePerm(false)}
						class="h-3.5 w-3.5"
					/>
				</label>
				{#if pp.autoB}
					{#if hasMCalcCurve && mCalcStats}
						<div class="my-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5 text-[10px]">
							<label class="flex cursor-pointer items-center justify-between gap-2 font-medium text-[var(--text-primary)]">
								<span
									class="flex items-center gap-1.5"
									title="Use depth-varying M_CALC curve from Step 4 Saturation to compute B(z) = M_CALC(z)·((2/C) + 1) + 2 (falls back to constant m on null rows)"
								>
									<input
										type="checkbox"
										bind:checked={pp.useContinuousM}
										onchange={() => executePerm(false)}
										class="h-3.5 w-3.5"
									/>
									<span>Use continuous M_CALC (Step 4)</span>
								</span>
								<span class="mono-num rounded-2xs bg-[var(--bg-surface)] px-1 py-0.5 text-[9px] font-semibold text-[var(--text-secondary)]">
									{mCalcStats.isVarying
										? `P50 ${fmtNum(mCalcStats.p50, 2)}`
										: fmtNum(mCalcStats.p50, 2)}
								</span>
							</label>
							{#if pp.useContinuousM}
								<div class="mt-0.5 text-[9.5px] leading-snug text-[var(--text-secondary)]">
									{#if mCalcStats.isVarying}
										<span class="mono-num">M_CALC</span> P10–P90: <span class="mono-num font-semibold">{fmtNum(mCalcStats.p10, 2)}–{fmtNum(mCalcStats.p90, 2)}</span>
									{:else}
										<span class="mono-num">M_CALC</span> is constant at <span class="mono-num font-semibold">{fmtNum(mCalcStats.p50, 2)}</span> in this interval
									{/if}
									{#if mCalcStats.coveragePct < 99.9}
										· {fmtNum(mCalcStats.coveragePct, 0)}% valid (nulls fall back to constant <span class="mono-num">m</span>)
									{/if}
								</div>
								{#if chooContinuousMCaution}
									<div
										class="mt-1 rounded-xs border px-1.5 py-1 text-[9.5px] leading-snug {chooContinuousMCaution.tone === 'amber'
											? 'border-amber-200 bg-amber-50/90 text-amber-950'
											: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-muted)]'}"
									>
										{chooContinuousMCaution.text}
									</div>
								{/if}
							{/if}
						</div>
					{/if}
					{#if !chooContinuousMActive || (mCalcStats && mCalcStats.coveragePct < 99.9)}
						<NumericScrubber
							label={chooContinuousMActive ? 'Fallback m (null rows)' : 'Cementation m'}
							bind:value={pp.m}
							min={1.0}
							max={4.0}
							step={0.05}
							onrun={() => executePerm(false)}
						/>
						{#if !chooContinuousMActive && Math.abs(pp.m - workbench.saturationParams.m) > 0.005}
							<div class="flex justify-end pb-0.5">
								<button
									type="button"
									onclick={() => {
										pp.m = Number(workbench.saturationParams.m.toFixed(3));
										void executePerm(false);
									}}
									class="text-[9.5px] font-medium text-[var(--accent-primary)] hover:underline"
								>
									Sync Step 4 scalar m ({fmtNum(workbench.saturationParams.m, 2)})
								</button>
							</div>
						{/if}
					{/if}
					<NumericScrubber
						label="Compaction Factor C"
						bind:value={pp.C}
						min={0.5}
						max={5.0}
						step={0.05}
						onrun={() => executePerm(false)}
					/>
					<div class="flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[10px]">
						<span class="text-[var(--text-muted)]">
							{chooDerivedBStats ? 'Derived Porosity Exp B (M_CALC)' : 'Derived Porosity Exp B'}
						</span>
						<span class="mono-num font-semibold text-[var(--text-primary)]">
							{#if chooDerivedBStats}
								{#if chooDerivedBStats.isVarying}
									{fmtNum(chooDerivedBStats.p50, 3)} <span class="font-normal text-[var(--text-muted)]">({fmtNum(chooDerivedBStats.p10, 2)}–{fmtNum(chooDerivedBStats.p90, 2)})</span>
								{:else}
									{fmtNum(chooDerivedBStats.p50, 3)}
								{/if}
							{:else}
								{fmtNum(chooDerivedB, 3)}
							{/if}
						</span>
					</div>
				{:else}
					<NumericScrubber
						label="Porosity Exponent B"
						bind:value={pp.B}
						min={0.5}
						max={8.0}
						step={0.1}
						onrun={() => executePerm(false)}
					/>
				{/if}
				<div class="mt-1 flex items-center justify-between text-[10px]">
					<button
						type="button"
						onclick={() => (showAdvancedCoeffs = !showAdvancedCoeffs)}
						class="font-medium text-[var(--text-secondary)] hover:text-[var(--accent-primary)]"
					>
						{showAdvancedCoeffs ? '▾ Hide' : '▸ Show'} Clay / Silt Attenuation ({pp.cClay} / {pp.cSilt})
					</button>
					<button
						type="button"
						onclick={resetMethodConstants}
						class="text-[9.5px] font-medium text-[var(--text-muted)] hover:text-[var(--accent-primary)]"
					>
						Textbook defaults
					</button>
				</div>
				{#if showAdvancedCoeffs}
					<NumericScrubber
						label="Clay Coeff (c_clay)"
						bind:value={pp.cClay}
						min={0.0}
						max={12.0}
						step={0.25}
						onrun={() => executePerm(false)}
					/>
					<NumericScrubber
						label="Silt Coeff (c_silt)"
						bind:value={pp.cSilt}
						min={0.0}
						max={10.0}
						step={0.25}
						onrun={() => executePerm(false)}
					/>
				{/if}
			{:else if pp.method === 'kozeny_carman'}
				<NumericScrubber
					label="Surface Area Factor S"
					bind:value={pp.s}
					min={0.0001}
					max={1.0}
					step={0.001}
					decimals={4}
					onrun={() => executePerm(false)}
				/>
			{:else if isSwirrMethod}
				<!-- Swirr Source Selector (Buckles primary, SWIRR Curve promoted when available, Constant fallback) -->
				<div class="mt-1.5 space-y-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
					<div class="flex items-center justify-between gap-1 text-[10px]">
						<span class="font-semibold text-[var(--text-primary)]">Irreducible Sw (Swirr) Source</span>
						<div class="flex items-center gap-1">
							{#if hasSwirrCurve && pp.swirrMode !== 'curve'}
								<button
									type="button"
									onclick={() => {
										pp.swirrMode = 'curve';
										pp.swirrCurve = availableSwirrCurves[0];
										void executePerm(false);
									}}
									class="rounded-2xs bg-amber-100 px-1.5 py-0.5 text-[9px] font-semibold text-amber-800 hover:bg-amber-200"
									title="Switch to depth-varying measured/SCAL SWIRR curve (preferred over Buckles when independent)"
								>
									Use {availableSwirrCurves[0]} →
								</button>
							{/if}
							<button
								type="button"
								onclick={() => (workbench.crossplotTemplateOverride = 'perm-buckles')}
								class="rounded-2xs border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[9px] font-semibold text-blue-700 hover:bg-blue-100"
								title="Open Buckles & Swirr Analysis plot in right pane"
							>
								Buckles Plot ↗
							</button>
						</div>
					</div>
					<div class="grid grid-cols-3 gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-[10px]">
						<button
							type="button"
							onclick={() => {
								pp.swirrMode = 'buckles';
								void executePerm(false);
							}}
							title="Primary single-well log-derived method: Swirr(z) = clip(BVW_irr / φ(z))"
							class="h-6 rounded-2xs font-medium transition-colors {pp.swirrMode === 'buckles'
								? 'bg-[var(--accent-primary)] font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							Buckles BVW
						</button>
						<button
							type="button"
							disabled={!hasSwirrCurve}
							title={hasSwirrCurve
								? `Use depth-aligned ${availableSwirrCurves.join('/')} curve`
								: 'No external SWIRR/SWI curve loaded on this well (compute in Multi-Well SCAL or import NMR SWIRR)'}
							onclick={() => {
								pp.swirrMode = 'curve';
								if (!pp.swirrCurve && availableSwirrCurves[0]) {
									pp.swirrCurve = availableSwirrCurves[0];
								}
								void executePerm(false);
							}}
							class="h-6 rounded-2xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 {pp.swirrMode === 'curve'
								? 'bg-[var(--accent-primary)] font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							SWIRR Curve
						</button>
						<button
							type="button"
							onclick={() => {
								pp.swirrMode = 'constant';
								void executePerm(false);
							}}
							title="Fallback constant Swirr (useful for wet wells, quick screening, or SCAL presets)"
							class="h-6 rounded-2xs font-medium transition-colors {pp.swirrMode === 'constant'
								? 'bg-[var(--accent-primary)] font-semibold text-white'
								: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							Constant
						</button>
					</div>

					{#if pp.swirrMode === 'buckles'}
						<NumericScrubber
							label="Buckles BVW_irr"
							bind:value={pp.bvwIrr}
							unit="v/v"
							min={0.005}
							max={0.25}
							step={0.005}
							decimals={3}
							onrun={() => executePerm(false)}
						/>
						<div class="grid grid-cols-[1fr_110px] items-center gap-x-2">
							<span class="text-[10.5px] font-medium text-[var(--text-secondary)]" title="Porosity basis of BVW_irr; Effective (PHIE×SWE) avoids clay-bound water inflation and converts to total basis automatically via SWB">
								BVW Basis
							</span>
							<select
								bind:value={pp.swirrBasis}
								onchange={() => executePerm(false)}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] text-[var(--text-primary)]"
							>
								<option value="auto">Auto ({basisContract.basis})</option>
								<option value="effective">Effective (PHIE)</option>
								<option value="total">Total (PHIT)</option>
							</select>
						</div>

						<!-- Inline Buckles Irreducibility & Wet-Well QC Banner -->
						<div
							class="rounded-2xs border px-1.5 py-1 text-[9.5px] leading-snug {liveBucklesQc.qcStatus === 'irreducible'
								? 'border-emerald-200 bg-emerald-50/80 text-emerald-950'
								: liveBucklesQc.qcStatus === 'water_bearing'
									? 'border-rose-200 bg-rose-50/90 text-rose-950'
									: liveBucklesQc.qcStatus === 'transition_or_multifacies'
										? 'border-amber-200 bg-amber-50/90 text-amber-950'
										: 'border-slate-200 bg-slate-50 text-slate-700'}"
						>
							<div class="flex items-center justify-between gap-1 font-semibold">
								<span>
									{liveBucklesQc.qcStatus === 'irreducible'
										? '✓ '
										: liveBucklesQc.qcStatus === 'water_bearing'
											? '✕ '
											: liveBucklesQc.qcStatus === 'transition_or_multifacies'
												? '⚠ '
												: 'ℹ '}{liveBucklesQc.qcLabel}
								</span>
								{#if liveBucklesQc.p15Bvw !== null}
									<span class="mono-num text-[9px] font-normal">
										P15 {liveBucklesQc.p15Bvw.toFixed(3)} · Med {fmtNum(liveBucklesQc.medianBvw, 3)}
									</span>
								{/if}
							</div>
							<div class="mt-0.5 text-[9px] opacity-90">{liveBucklesQc.qcDetail}</div>
						</div>

						<button
							type="button"
							disabled={!canEstimateBuckles}
							onclick={estimateBucklesFromPay}
							class="h-6 w-full rounded-xs border border-blue-200 bg-blue-50/80 px-2 text-[10px] font-semibold text-blue-700 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-45"
							title={canEstimateBuckles
								? `Estimate BVW_irr from the P15 lower envelope of ${liveBucklesQc.phiCurveLabel} × ${liveBucklesQc.swCurveLabel} in clean pay (Sw ≤ ${liveBucklesQc.swMaxUsed.toFixed(2)})`
								: liveBucklesQc.qcDetail}
						>
							{liveBucklesQc.p15Bvw !== null
								? `Estimate BVW_irr from Pay Logs (P15 = ${liveBucklesQc.p15Bvw.toFixed(3)})`
								: 'Estimate BVW_irr from Pay Logs (P15)'}
						</button>
						{#if bucklesQcHint}
							<div class="text-[9px] leading-snug text-[var(--status-ok)]">{bucklesQcHint}</div>
						{/if}
						<label class="flex cursor-pointer items-center justify-between gap-2 pt-0.5 text-[10px] text-[var(--text-secondary)]">
							<span title="Save SWIRR_BUCKLES curve (never overwrites measured NMR or SCAL SWIRR) to enable capillary-bound vs. free-water overlay on the Bulk Volumes log track">
								Emit SWIRR_BUCKLES curve (Bulk Vol QC)
							</span>
							<input
								type="checkbox"
								bind:checked={pp.saveSwirrCurve}
								onchange={() => executePerm(false)}
								class="h-3 w-3"
							/>
						</label>
					{:else if pp.swirrMode === 'curve'}
						<div class="grid grid-cols-[1fr_110px] items-center gap-x-2">
							<span class="text-[10.5px] font-medium text-[var(--text-secondary)]">Curve</span>
							<select
								bind:value={pp.swirrCurve}
								onchange={() => executePerm(false)}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] font-mono text-[var(--text-primary)]"
							>
								{#each availableSwirrCurves as cname (cname)}
									<option value={cname}>{cname}</option>
								{/each}
							</select>
						</div>
						<div class="grid grid-cols-[1fr_110px] items-center gap-x-2">
							<span class="text-[10.5px] font-medium text-[var(--text-secondary)]" title="Porosity basis of the input SWIRR curve; converted automatically if mismatched with the model porosity basis">
								Curve Basis
							</span>
							<select
								bind:value={pp.swirrBasis}
								onchange={() => executePerm(false)}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] text-[var(--text-primary)]"
							>
								<option value="auto">Auto (Provenance)</option>
								<option value="total">Total (PHIT)</option>
								<option value="effective">Effective (PHIE)</option>
							</select>
						</div>
						<div class="grid grid-cols-[1fr_110px] items-center gap-x-2">
							<span class="text-[10.5px] font-medium text-[var(--text-secondary)]">Null Gaps</span>
							<select
								bind:value={pp.swirrFallback}
								onchange={() => executePerm(false)}
								class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] text-[var(--text-primary)]"
							>
								<option value="constant">Fill w/ Constant</option>
								<option value="null">Leave Null</option>
							</select>
						</div>
						{#if pp.swirrFallback === 'constant'}
							<NumericScrubber
								label="Fallback Swirr"
								bind:value={pp.swirr}
								unit="v/v"
								min={0.02}
								max={0.85}
								step={0.01}
								onrun={() => executePerm(false)}
							/>
						{/if}
					{:else}
						<NumericScrubber
							label="Constant Swirr"
							bind:value={pp.swirr}
							unit="v/v"
							min={0.02}
							max={0.85}
							step={0.01}
							onrun={() => executePerm(false)}
						/>
						{#if scalSwirrPresets.length > 0}
							<div class="flex flex-wrap gap-1 pt-0.5">
								{#each scalSwirrPresets as preset (preset.key)}
									<button
										type="button"
										onclick={() => {
											pp.swirr = preset.value;
											void executePerm(false);
										}}
										class="mono-num rounded-2xs border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[9px] font-medium text-amber-900 hover:bg-amber-100"
									>
										{preset.label}
									</button>
								{/each}
							</div>
						{/if}
					{/if}

					{#if basisContract.basis === 'total'}
						<label class="flex cursor-pointer items-center justify-between gap-2 pt-0.5 text-[10px] text-[var(--text-secondary)]">
							<span title="Prevents shaly/clay-rich zones from receiving Swirr < SWB (1 − PHIE/PHIT) and unphysically high permeability">
								Enforce clay-bound water floor (Swirr_t ≥ SWB)
							</span>
							<input
								type="checkbox"
								bind:checked={pp.enforceSwbFloor}
								onchange={() => executePerm(false)}
								class="h-3 w-3"
							/>
						</label>
					{/if}

					{#if lastSwirrInfo}
						<div class="rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1 text-[9.5px] space-y-0.5">
							<div class="flex items-center justify-between gap-1">
								<span class="font-medium text-[var(--text-secondary)]">
									{#if lastSwirrInfo.mode_used === 'curve'}
										{lastSwirrInfo.curve_used ?? 'SWIRR'} ({fmtNum(lastSwirrInfo.coverage_pct, 0)}% cov)
									{:else if lastSwirrInfo.mode_used === 'buckles'}
										Buckles BVW/φ
									{:else}
										Constant Swirr
									{/if}
								</span>
								{#if lastSwirrInfo.median !== null}
									<span class="mono-num text-[var(--text-primary)]">
										med {fmtNum(lastSwirrInfo.median, 3)} [{fmtNum(lastSwirrInfo.min, 2)}–{fmtNum(lastSwirrInfo.max, 2)}]
									</span>
								{/if}
							</div>
							{#if lastSwirrInfo.basis_converted}
								<div class="text-[9px] text-blue-700">
									Basis aligned: {lastSwirrInfo.source_basis} → {lastSwirrInfo.target_basis}
								</div>
							{/if}
							{#if (lastSwirrInfo.swb_floored_rows ?? 0) > 0}
								<div class="text-[9px] text-slate-600">
									SWB floor applied on {lastSwirrInfo.swb_floored_rows} shaly row(s)
								</div>
							{/if}
							{#if lastSwirrInfo.warnings.length > 0}
								<div class="rounded-2xs border border-amber-200 bg-amber-50 px-1.5 py-1 text-[9px] leading-snug text-amber-900">
									{#each lastSwirrInfo.warnings as w}
										<div>⚠ {w}</div>
									{/each}
								</div>
							{/if}
						</div>
					{/if}
				</div>

				<!-- Model-Specific Calibration Constants -->
				{#if pp.method === 'morris_biggs'}
					<div class="mt-1.5 grid grid-cols-[1fr_132px] items-center gap-x-2 py-0.5">
						<span class="text-xs font-medium text-[var(--text-primary)]">Fluid Constant C</span>
						<select
							bind:value={pp.mbFluid}
							onchange={() => {
								if (pp.mbFluid === 'oil') pp.mbC = 250.0;
								else if (pp.mbFluid === 'gas') pp.mbC = 79.0;
								void executePerm(false);
							}}
							class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-xs font-medium text-[var(--text-primary)]"
						>
							<option value="oil">Oil (C = 250)</option>
							<option value="gas">Gas (C = 79)</option>
							<option value="auto">Auto (Gas Flag)</option>
							<option value="custom">Custom C</option>
						</select>
					</div>
					{#if pp.mbFluid === 'custom'}
						<NumericScrubber
							label="Morris-Biggs C"
							bind:value={pp.mbC}
							min={10}
							max={2000}
							step={5}
							decimals={1}
							onrun={() => executePerm(false)}
						/>
					{:else if lastMbFluidSummary}
						<div class="text-[9.5px] text-[var(--text-muted)]">Active C: {lastMbFluidSummary}</div>
					{/if}
				{:else if pp.method === 'morris_biggs_modified'}
					<NumericScrubber
						label="Mod. M-B Constant C"
						bind:value={pp.mbmC}
						min={5}
						max={2000}
						step={5}
						decimals={1}
						onrun={() => executePerm(false)}
					/>
					<div class="text-[9.5px] text-[var(--text-muted)]">
						k = (C · φₑ² · (φₜ − V_bwi) / V_bwi)², where V_bwi = CBW + φₑ·Swirrₑ
					</div>
				{:else if pp.method === 'tixier'}
					<NumericScrubber
						label="Tixier Constant C"
						bind:value={pp.tixierC}
						min={10}
						max={2000}
						step={5}
						decimals={1}
						onrun={() => executePerm(false)}
					/>
				{:else if pp.method === 'timur'}
					<NumericScrubber
						label="Timur Prefactor a"
						bind:value={pp.timurA}
						min={0.001}
						max={100}
						step={0.01}
						decimals={4}
						onrun={() => executePerm(false)}
					/>
					<div class="mt-0.5 flex items-center justify-between text-[10px]">
						<button
							type="button"
							onclick={() => (showAdvancedCoeffs = !showAdvancedCoeffs)}
							class="font-medium text-[var(--text-secondary)] hover:text-[var(--accent-primary)]"
						>
							{showAdvancedCoeffs ? '▾ Hide' : '▸ Show'} Exponents (b={pp.timurB}, c={pp.timurC})
						</button>
						<button
							type="button"
							onclick={resetMethodConstants}
							class="text-[9.5px] font-medium text-[var(--text-muted)] hover:text-[var(--accent-primary)]"
						>
							Textbook defaults
						</button>
					</div>
					{#if showAdvancedCoeffs}
						<NumericScrubber
							label="Porosity Exp b"
							bind:value={pp.timurB}
							min={1.5}
							max={7.0}
							step={0.1}
							decimals={2}
							onrun={() => executePerm(false)}
						/>
						<NumericScrubber
							label="Swirr Exp c"
							bind:value={pp.timurC}
							min={0.5}
							max={4.0}
							step={0.1}
							decimals={2}
							onrun={() => executePerm(false)}
						/>
					{/if}
				{:else if pp.method === 'coates'}
					<NumericScrubber
						label="Coates Constant a"
						bind:value={pp.coatesA}
						min={0.05}
						max={50.0}
						step={0.05}
						decimals={3}
						onrun={() => executePerm(false)}
					/>
					<div class="mt-0.5 flex items-center justify-between text-[10px]">
						<button
							type="button"
							onclick={() => (showAdvancedCoeffs = !showAdvancedCoeffs)}
							class="font-medium text-[var(--text-secondary)] hover:text-[var(--accent-primary)]"
						>
							{showAdvancedCoeffs ? '▾ Hide' : '▸ Show'} Exponents (b={pp.coatesB}, c={pp.coatesC})
						</button>
						<button
							type="button"
							onclick={resetMethodConstants}
							class="text-[9.5px] font-medium text-[var(--text-muted)] hover:text-[var(--accent-primary)]"
						>
							Textbook defaults
						</button>
					</div>
					{#if showAdvancedCoeffs}
						<NumericScrubber
							label="Inner Porosity Exp b"
							bind:value={pp.coatesB}
							min={1.0}
							max={4.0}
							step={0.1}
							decimals={2}
							onrun={() => executePerm(false)}
						/>
						<NumericScrubber
							label="Outer Ratio Exp c"
							bind:value={pp.coatesC}
							min={1.0}
							max={3.5}
							step={0.1}
							decimals={2}
							onrun={() => executePerm(false)}
						/>
					{/if}
				{/if}
			{/if}

			<!-- Physical Permeability Bounds (perm_min / perm_max) -->
			<div class="mt-2 border-t border-[var(--border-hairline)] pt-1.5">
				<button
					type="button"
					onclick={() => (showPhysicalBounds = !showPhysicalBounds)}
					class="flex w-full items-center justify-between text-[10px] font-medium text-[var(--text-secondary)] hover:text-[var(--accent-primary)]"
				>
					<span>{showPhysicalBounds ? '▾' : '▸'} Physical PERM Bounds</span>
					<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
						{pp.clampPerm ? `${pp.permMin}–${pp.permMax.toLocaleString()} mD` : 'Unclamped'}
					</span>
				</button>
				{#if showPhysicalBounds}
					<div class="mt-1 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
						<label class="flex cursor-pointer items-center justify-between gap-2 text-[10px] font-medium text-[var(--text-primary)]">
							<span>Clamp output PERM (prevents geometric-mean distortion)</span>
							<input
								type="checkbox"
								bind:checked={pp.clampPerm}
								onchange={() => executePerm(false)}
								class="h-3 w-3"
							/>
						</label>
						{#if pp.clampPerm}
							<NumericScrubber
								label="Min PERM"
								bind:value={pp.permMin}
								unit="mD"
								min={0.00001}
								max={1.0}
								step={0.0001}
								decimals={4}
								onrun={() => executePerm(false)}
							/>
							<NumericScrubber
								label="Max PERM"
								bind:value={pp.permMax}
								unit="mD"
								min={100}
								max={500000}
								step={1000}
								decimals={0}
								onrun={() => executePerm(false)}
							/>
						{/if}
					</div>
				{/if}
			</div>
		</ParameterSection>

		{#if wellData.coreComparison.perm.count > 0 || wellData.permCoreMetrics}
			{@const kStat = wellData.coreComparison.perm}
			{@const kCount = kStat.count || wellData.permCoreMetrics?.count || 0}
			{@const kExcl = kStat.excludedCount + kStat.belowFloorCount}
			{@const kRmse = kStat.log10_rmse ?? wellData.permCoreMetrics?.rmse ?? null}
			{@const kBias = kStat.log10_bias ?? (wellData.permCoreMetrics as any)?.log10_bias ?? null}
			{@const kCcc = kStat.ccc ?? (wellData.permCoreMetrics as any)?.ccc ?? null}
			{@const kR2 = kStat.r2 ?? wellData.permCoreMetrics?.r2 ?? null}
			<ParameterSection
				title="Core Permeability Calibration (PERM × CPERM)"
				badge={`n=${kCount}${kExcl > 0 ? ` · ${kExcl} excl` : ''}`}
			>
				<div class="grid grid-cols-4 gap-1 text-center" title={buildPermStatsTooltip(kStat)}>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">log₁₀ RMSE</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradePermLogRmse(kRmse))}">
							{fmtNum(kRmse, 3)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">log₁₀ Bias</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradePermLogBias(kBias))}">
							{kBias !== null && kBias >= 0 ? '+' : ''}{fmtNum(kBias, 2)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">Factor Err</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradePermFactor(kStat.factor_error))}">
							{fmtNum(kStat.factor_error, 2)}×
						</div>
					</div>
					<div
						class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1"
						title={kCcc !== null
							? `Lin's CCC=${fmtNum(kCcc, 3)} | Pearson r=${fmtNum(kStat.pearson_r, 3)} | 1:1 R²=${fmtNum(kR2, 3)}`
							: `1:1 R²=${fmtNum(kR2, 3)}`}
					>
						<div class="text-[9.5px] text-[var(--text-muted)]">{kCcc !== null ? 'CCC' : 'R²₁:₁'}</div>
						<div
							class="mono-num text-[11px] font-bold {metricCardToneClass(
								kCcc !== null ? gradeCcc(kCcc) : gradeR2Parity(kR2)
							)}"
						>
							{fmtNum(kCcc ?? kR2, 3)}
						</div>
					</div>
				</div>

				<!-- Core Stress & Klinkenberg QA/QC Reminder -->
				{#if !isCoreCorrected}
					<div class="mt-1.5 flex items-start justify-between gap-2 rounded-xs border border-amber-200 bg-amber-50/80 px-2 py-1 text-[9.5px] leading-snug text-amber-900">
						<span>
							⚠ Core plugs not overburden/Klinkenberg-corrected yet — ambient air CPERM biases empirical PERM high (2–5× in tight rock).
						</span>
						<button
							type="button"
							onclick={() => (workbench.singleWellStep = 'scal')}
							class="shrink-0 rounded-2xs border border-amber-300 bg-white px-1.5 py-0.5 text-[9px] font-semibold text-amber-900 hover:bg-amber-100"
						>
							Core Prep →
						</button>
					</div>
				{/if}

				<!-- 1-Click Core Calibration in log10(mD) space -->
				<div class="mt-1.5 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
					<div class="flex items-center justify-between gap-2 text-[10px]">
						<label class="flex items-center gap-1.5 font-medium text-[var(--text-secondary)] cursor-pointer" title="Fit physically bounded exponents in addition to scaling prefactor (requires ≥3–5 plugs with spread)">
							<input type="checkbox" bind:checked={calFitExponents} class="h-3 w-3" />
							<span>Fit exponents (bounded)</span>
						</label>
						<button
							type="button"
							onclick={resetMethodConstants}
							class="text-[9.5px] font-medium text-[var(--text-muted)] hover:text-[var(--accent-primary)]"
						>
							Reset
						</button>
					</div>
					<button
						type="button"
						disabled={isCalibrating ||
							wellData.isCalculating ||
							kCount === 0 ||
							(pp.method === 'choo' && pp.chooPrefactorSource === 'rg_curve')}
						title={pp.method === 'choo' && pp.chooPrefactorSource === 'rg_curve'
							? 'Calibration fits a constant prefactor A; switch Choo prefactor source to constant A or constant r_g'
							: undefined}
						onclick={calibrateToCore}
						class="h-6 w-full rounded-xs border border-emerald-300 bg-emerald-50 px-2 text-[10.5px] font-semibold text-emerald-800 hover:bg-emerald-100 disabled:cursor-not-allowed disabled:opacity-45"
					>
						{isCalibrating ? 'Calibrating...' : `Calibrate ${pp.method.toUpperCase()} to Core (log₁₀)`}
					</button>
					{#if calMessage}
						<div class="text-[9.5px] font-medium text-[var(--status-ok)]">{calMessage}</div>
					{/if}
					{#if calError}
						<div class="text-[9.5px] text-[var(--status-error)]">{calError}</div>
					{/if}
				</div>

				<div class="mt-1.5 grid grid-cols-2 gap-1">
					<button
						type="button"
						onclick={() => {
							workbench.crossplotTemplateOverride = 'core-qc';
							workbench.coreQcView = 'perm';
						}}
						class="h-6 rounded-xs border border-blue-200 bg-blue-50/80 px-1.5 text-[10px] font-semibold text-blue-700 hover:bg-blue-100"
					>
						PERM × CPERM + Depth →
					</button>
					<button
						type="button"
						onclick={() => {
							workbench.crossplotTemplateOverride = 'core-qc';
							workbench.coreQcView = 'dual';
						}}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 text-[10px] font-semibold text-[var(--text-primary)] hover:bg-slate-100"
					>
						Dual Φ &amp; K Parity →
					</button>
				</div>
			</ParameterSection>
		{/if}

		<ParameterSection
			title="DST kh Comparison (Perfs × PERM)"
			badge={dstRows.length ? `n=${dstRows.length}` : hasDstData ? 'ready' : 'no data'}
			defaultOpen={false}
		>
			{#if !hasDstData && dstRows.length === 0}
				<p class="text-[10px] text-[var(--text-muted)]">
					Add DST / well-test data in Ancillary &gt; Perfs (kh, or k and h, or oil rate with Pwf, P avg, μ, B, rw, re).
				</p>
			{/if}
			<label class="flex items-center justify-between gap-2 py-0.5 text-xs font-medium text-[var(--text-primary)]">
				<span>Net samples only ({basisContract.phi} ≥ cutoff, VSH ≤ cutoff)</span>
				<input type="checkbox" bind:checked={dstUseNet} class="h-3.5 w-3.5" />
			</label>
			{#if dstUseNet}
				<NumericScrubber label="{basisContract.phi} min" bind:value={dstPhieMin} min={0} max={0.4} step={0.01} decimals={2} />
				<NumericScrubber label="VSH max" bind:value={dstVshMax} min={0.05} max={1} step={0.05} decimals={2} />
				<label
					class="flex items-center justify-between gap-2 py-0.5 text-[11px] font-medium {hasSwCurve ? 'text-[var(--text-primary)]' : 'text-[var(--text-muted)]'}"
					title={hasSwCurve
						? `Restrict net samples to ${basisContract.sw} ≤ cutoff (net pay)`
						: 'Run Saturation first to enable Sw cutoff'}
				>
					<span>Apply {basisContract.sw} max cutoff (net pay)</span>
					<input
						type="checkbox"
						bind:checked={dstUseSw}
						disabled={!hasSwCurve}
						class="h-3.5 w-3.5 disabled:cursor-not-allowed"
					/>
				</label>
				{#if dstUseSw && hasSwCurve}
					<NumericScrubber label="{basisContract.sw} max" bind:value={dstSwMax} min={0.05} max={1} step={0.05} decimals={2} />
				{/if}
			{/if}
			<label
				class="flex items-center justify-between gap-2 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]"
				title="Use true vertical thickness (TVD/TVDSS) from directional survey when available; falls back to MD for vertical wells or missing surveys"
			>
				<span>Integrate along TVD (when survey exists)</span>
				<input type="checkbox" bind:checked={dstUseTvd} class="h-3.5 w-3.5" />
			</label>
			<button
				type="button"
				disabled={dstLoading || !hasDstData}
				onclick={() => runDstComparison(false)}
				class="mt-1 h-7 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
			>
				{dstLoading ? 'Comparing...' : 'Compare kh'}
			</button>
			<p class="mt-1 text-[9.5px] text-[var(--text-muted)]">
				Uses the current PERM curve; saving it first is not required.
			</p>
			{#if dstError}
				<div class="mt-1 rounded-sm border border-red-200 bg-red-50 p-1.5 text-[10px] text-[var(--status-error)]">{dstError}</div>
			{/if}
			{#if dstRows.length > 0}
				<div class="mt-1.5 overflow-x-auto">
					<table class="w-full border-collapse text-[10px]">
						<thead>
							<tr class="text-left text-[var(--text-muted)]">
								<th class="px-1 py-0.5">Apply</th>
								<th class="px-1 py-0.5">Test</th>
								<th class="px-1 py-0.5 text-right">kh DST [{khUnitLabel(depthDisplay.unit)}]</th>
								<th class="px-1 py-0.5 text-right">kh log [{khUnitLabel(depthDisplay.unit)}]</th>
								<th class="px-1 py-0.5 text-right">Ratio</th>
								<th class="px-1 py-0.5 text-right">NTG</th>
							</tr>
						</thead>
						<tbody>
							{#each dstRows as row (dstRowKey(row))}
								{@const isCommingled = Boolean(row.is_commingled && (row.intervals?.length ?? 0) > 1)}
								{@const isExpanded = Boolean(dstExpanded[dstRowKey(row)])}
								<tr class="border-t border-[var(--border-hairline)] align-top">
									<td class="px-1 py-0.5">
										<input
											type="checkbox"
											disabled={!row.usable}
											bind:checked={dstSelected[row.name]}
											title={row.usable
												? isCommingled
													? `Apply multiplier to PERM_DST across all ${row.interval_count} perforated intervals only (unperforated gaps untouched)`
													: 'Apply multiplier to PERM_DST inside this interval'
												: 'Not usable for calibration'}
										/>
									</td>
									<td class="px-1 py-0.5">
										<div class="flex items-center gap-1 font-semibold">
											{#if isCommingled}
												<button
													type="button"
													onclick={() => toggleDstExpand(row)}
													class="inline-flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-2xs text-[9px] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
													title={isExpanded ? 'Hide selective perforation breakdown' : 'Show selective perforation breakdown'}
													aria-label={isExpanded ? 'Collapse intervals' : 'Expand intervals'}
												>
													{isExpanded ? '▾' : '▸'}
												</button>
											{/if}
											<span>{row.name}</span>
											{#if isCommingled}
												<span
													class="rounded-2xs bg-blue-100 px-1 py-0 text-[8.5px] font-semibold text-blue-800"
													title={`Commingled DST across ${row.interval_count} selective perf intervals`}
												>
													{row.interval_count} perfs
												</span>
											{/if}
										</div>
										<div class="mono-num text-[var(--text-muted)]">
											{fmtDepth(row.top)}–{fmtDepth(row.bottom)} {depthDisplay.unit}
											{#if row.thickness_basis === 'TVD' && row.tvd_md_ratio !== null && row.tvd_md_ratio !== undefined && row.tvd_md_ratio < 0.995}
												<span
													class="text-blue-700/90"
													title={`True vertical perforated thickness (${fmtDepth(row.gross_thickness)} ${depthDisplay.unit} TVT vs ${fmtDepth(row.gross_thickness_md)} ${depthDisplay.unit} MD, cos θ = ${fmtNum(row.tvd_md_ratio, 2)})`}
												>
													· {fmtDepth(row.gross_thickness)} {depthDisplay.unit} TVT ({fmtDepth(row.gross_thickness_md)} MD)
												</span>
											{:else if isCommingled}
												<span class="text-blue-700/90">
													· {fmtDepth(row.gross_thickness)} {depthDisplay.unit} perf
												</span>
											{/if}
										</div>
									</td>
									<td class="mono-num px-1 py-0.5 text-right" title={row.kh_source ? KH_SOURCE_LABEL[row.kh_source] : ''}>
										{fmtKh(row.kh_dst)}
										{#if row.kh_source === 'ESTIMATED'}<span class="text-amber-700">*</span>{/if}
									</td>
									<td class="mono-num px-1 py-0.5 text-right" title={`${row.basis} basis`}>{fmtKh(row.kh_log)}</td>
									<td class="mono-num px-1 py-0.5 text-right font-semibold">
										{row.ratio === null ? '–' : `${fmtNum(row.ratio, 2)}×`}
									</td>
									<td class="mono-num px-1 py-0.5 text-right">
										{row.ntg === null ? '–' : fmtNum(row.ntg, 2)}
									</td>
								</tr>
								{#if isCommingled && isExpanded && row.intervals}
									<tr class="bg-[var(--bg-app)]">
										<td></td>
										<td colspan="5" class="px-1 py-1">
											<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1">
												<div class="mb-0.5 flex items-center justify-between text-[9px] font-semibold text-[var(--text-muted)]">
													<span>Selective perforation breakdown ({row.basis.toLowerCase()} kh, {khUnitLabel(depthDisplay.unit)})</span>
													<span>Share</span>
												</div>
												{#each row.intervals as iv (iv.top + '-' + iv.bottom)}
													<div class="mono-num flex items-center justify-between gap-2 border-t border-[var(--border-hairline)]/60 py-0.5 text-[9.5px]">
														<span class="text-[var(--text-secondary)]">
															{fmtDepth(iv.top)}–{fmtDepth(iv.bottom)} {depthDisplay.unit}
															<span class="text-[var(--text-muted)]">({fmtDepth(iv.gross_thickness)})</span>
														</span>
														<span class="flex items-center gap-2">
															<span class="text-[var(--text-primary)]">{fmtKh(iv.kh_log)}</span>
															<span class="w-8 text-right font-semibold text-blue-700">
																{iv.kh_share === null ? '–' : `${Math.round(iv.kh_share * 100)}%`}
															</span>
														</span>
													</div>
												{/each}
											</div>
										</td>
									</tr>
								{/if}
								{#if row.warnings.length}
									<tr>
										<td></td>
										<td colspan="5" class="px-1 pb-1 text-[9.5px] text-amber-800">{row.warnings.join('; ')}</td>
									</tr>
								{/if}
							{/each}
						</tbody>
					</table>
				</div>
				<p class="mt-1 text-[9.5px] text-[var(--text-muted)]">
					kh in {khUnitLabel(depthDisplay.unit)}, {dstBasis.toLowerCase()} basis{dstThicknessBasis ? `, ${dstThicknessBasis} thickness` : ''}. Rows sharing a Name are summed over the union of perforated intervals. Ratio = kh DST / kh log. * = screening estimate (skin and re assumed).
				</p>
				<button
					type="button"
					disabled={dstLoading || !Object.values(dstSelected).some(Boolean)}
					onclick={() => runDstComparison(true)}
					title="Writes PERM_DST (PERM × ratio inside selected perforated intervals only; unperforated gaps and PERM are untouched)."
					class="mt-1 h-7 w-full rounded-sm border border-blue-200 bg-blue-50/80 px-3 text-xs font-semibold text-blue-700 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-45"
				>
					Save PERM_DST for selected
				</button>
				{#if dstMessage}
					<div class="mt-1 text-[10px] text-[var(--status-ok)]">{dstMessage}</div>
				{/if}
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Capillary Sw Cross-Check (Choo SHF)"
			badge={chooShfResult?.metrics?.rmse !== null && chooShfResult?.metrics?.rmse !== undefined
				? `RMSE ${fmtNum(chooShfResult.metrics.rmse, 3)}`
				: !hasTvdssAvailable
					? 'no TVDSS'
					: hasPermForShf
						? 'ready'
						: 'need PERM'}
			defaultOpen={false}
		>
			{#if isCarbonateModel}
				<div class="mb-1.5 rounded-xs border border-amber-200 bg-amber-50/80 px-2 py-1 text-[9.5px] leading-snug text-amber-950">
					Choo (2010) SHF was developed for water-wet clastic rocks; results in carbonates or vuggy/fractured systems are screening-only.
				</div>
			{/if}
			{#if !hasTvdssAvailable}
				<div class="mb-1.5 rounded-xs border border-amber-200 bg-amber-50/80 px-2 py-1 text-[9.5px] leading-snug text-amber-950">
					Requires a <span class="mono-num font-semibold">TVDSS</span> curve (or directional survey / TVD with KB elevation). Measured depth (MD) is never substituted silently.
				</div>
			{/if}

			<div class="flex items-center justify-between gap-1 pb-1">
				<span class="text-[10.5px] font-medium text-[var(--text-secondary)]">Fluid Preset</span>
				<div class="flex items-center gap-1.5">
					<div class="grid grid-cols-2 gap-1">
						<button
							type="button"
							onclick={() => applyChooShfFluidPreset('oil')}
							class="h-5 rounded-2xs border px-2 text-[9.5px] font-semibold transition-colors {chooShfFluidPreset === 'oil'
								? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							Oil–Water
						</button>
						<button
							type="button"
							onclick={() => applyChooShfFluidPreset('gas')}
							class="h-5 rounded-2xs border px-2 text-[9.5px] font-semibold transition-colors {chooShfFluidPreset === 'gas'
								? 'border-[var(--accent-primary)] bg-[var(--accent-primary)] text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							Gas–Water
						</button>
					</div>
					<button
						type="button"
						onclick={resetChooShf}
						title="Reset fluid preset, b₀, and FWL inputs back to well contacts / defaults"
						class="text-[9.5px] font-medium text-[var(--text-muted)] hover:text-[var(--accent-primary)]"
					>
						Reset
					</button>
				</div>
			</div>

			<NumericScrubber
				label="Clean Exponent b₀"
				hint="Choo (2010) clean-rock desaturation exponent (paper range 0.3–0.5); held fixed during FWL fit."
				bind:value={chooShfB0}
				min={0.2}
				max={0.7}
				step={0.02}
				decimals={2}
			/>

			<div class="mt-1 grid grid-cols-2 gap-x-2 gap-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1.5 text-[10px]">
				<label class="flex items-center justify-between gap-1 text-[var(--text-secondary)]">
					<span>ρw (g/cm³)</span>
					<input
						type="number"
						step="0.01"
						min="0.8"
						max="1.4"
						bind:value={chooShfGw}
						oninput={() => (chooShfFluidPreset = 'custom')}
						class="mono-num h-5 w-16 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px] text-[var(--text-primary)]"
					/>
				</label>
				<label class="flex items-center justify-between gap-1 text-[var(--text-secondary)]">
					<span>ρhc (g/cm³)</span>
					<input
						type="number"
						step="0.01"
						min="0.05"
						max="1.2"
						bind:value={chooShfGhc}
						oninput={() => (chooShfFluidPreset = 'custom')}
						class="mono-num h-5 w-16 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px] text-[var(--text-primary)]"
					/>
				</label>
				<label class="flex items-center justify-between gap-1 text-[var(--text-secondary)]">
					<span>σ (dyne/cm)</span>
					<input
						type="number"
						step="1"
						min="1"
						max="90"
						bind:value={chooShfIft}
						oninput={() => (chooShfFluidPreset = 'custom')}
						class="mono-num h-5 w-16 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px] text-[var(--text-primary)]"
					/>
				</label>
				<label class="flex items-center justify-between gap-1 text-[var(--text-secondary)]">
					<span>θ (deg)</span>
					<input
						type="number"
						step="1"
						min="0"
						max="85"
						bind:value={chooShfTheta}
						oninput={() => (chooShfFluidPreset = 'custom')}
						class="mono-num h-5 w-16 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px] text-[var(--text-primary)]"
					/>
				</label>
			</div>

			{#if hasMultiCompartments}
				<label class="mt-1.5 flex cursor-pointer items-center justify-between gap-2 py-0.5 text-[10.5px] font-medium text-[var(--text-primary)]">
					<span title="Assign or estimate FWL separately per pressure system (when tagged on tops) or per zone">
						Per-{chooShfCompartments.mode === 'pressure_system' ? 'pressure-system' : 'zone'} FWL ({chooShfCompartments.groups.length})
					</span>
					<input type="checkbox" bind:checked={chooShfGroupByZone} class="h-3.5 w-3.5" />
				</label>
			{/if}

			{#if chooShfGroupByZone && hasMultiCompartments}
				<div class="mt-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
					<table class="w-full border-collapse text-[10px]">
						<thead>
							<tr class="text-left text-[var(--text-muted)]">
								<th class="px-1 py-0.5">{chooShfCompartments.mode === 'pressure_system' ? 'System' : 'Zone'}</th>
								<th class="px-1 py-0.5 text-right">FWL ({depthDisplay.unit} TVDSS)</th>
								<th class="px-1 py-0.5 text-right">RMSE</th>
							</tr>
						</thead>
						<tbody>
							{#each chooShfCompartments.groups as grp (grp.name)}
								{@const gRes = chooShfResult?.group_results?.find((r) => r.group === grp.name)}
								<tr class="border-t border-[var(--border-hairline)]/70">
									<td class="px-1 py-0.5 font-medium text-[var(--text-primary)]" title={grp.zones.join(', ')}>
										{grp.name}
									</td>
									<td class="px-1 py-0.5 text-right">
										<input
											type="number"
											step="0.5"
											aria-label={`FWL for ${grp.name} (${depthDisplay.unit} TVDSS)`}
											placeholder="—"
											bind:value={chooShfFwlByGroupInput[grp.name]}
											class="mono-num h-5 w-20 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[10px] text-[var(--text-primary)]"
										/>
									</td>
									<td class="mono-num px-1 py-0.5 text-right text-[var(--text-secondary)]">
										{gRes?.rmse !== null && gRes?.rmse !== undefined ? fmtNum(gRes.rmse, 3) : '—'}
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{:else}
				<div class="mt-1.5 grid grid-cols-[1fr_116px] items-center gap-x-2">
					<label
						for="choo-shf-fwl"
						class="text-[11px] font-medium text-[var(--text-primary)]"
						title="Free Water Level in positive-down TVDSS"
					>
						FWL ({depthDisplay.unit} TVDSS)
					</label>
					<input
						id="choo-shf-fwl"
						type="number"
						step="0.5"
						placeholder="e.g. 2500"
						bind:value={chooShfFwlInput}
						class="mono-num h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-right text-[10.5px] text-[var(--text-primary)]"
					/>
				</div>
			{/if}

			<div class="mt-1.5 grid grid-cols-2 gap-1">
				<button
					type="button"
					disabled={chooShfLoading || !hasPermForShf || !hasTvdssAvailable}
					onclick={() => runChooShfCrossCheck({ estimateFwl: false, save: false })}
					class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
				>
					{chooShfLoading ? 'Running...' : 'Evaluate SW_CHOO'}
				</button>
				<button
					type="button"
					disabled={chooShfLoading || !hasPermForShf || !hasSwtForShf || !hasTvdssAvailable}
					title={hasSwtForShf
						? '1D bounded fit of FWL to SWT holding b₀ fixed (never modifies stored contacts automatically)'
						: 'Run Saturation (Step 4) to produce SWT before estimating FWL'}
					onclick={() => runChooShfCrossCheck({ estimateFwl: true, save: false })}
					class="h-6 rounded-xs border border-blue-200 bg-blue-50/80 px-2 text-[10px] font-semibold text-blue-700 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-45"
				>
					{chooShfGroupByZone && hasMultiCompartments ? 'Estimate FWLs (SWT)' : 'Estimate FWL (SWT)'}
				</button>
			</div>

			{#if chooShfError}
				<div class="mt-1.5 rounded-xs border border-red-200 bg-red-50 px-2 py-1 text-[10px] text-[var(--status-error)]">
					{chooShfError}
				</div>
			{/if}

			{#if chooShfResult}
				<div class="mt-1.5 space-y-1.5">
					<div class="grid grid-cols-3 gap-1 text-center">
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 py-1">
							<div class="text-[8.5px] font-semibold uppercase text-[var(--text-muted)]">SWT RMSE</div>
							<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
								{chooShfResult.metrics.rmse !== null ? `${fmtNum(chooShfResult.metrics.rmse, 3)}` : '—'}
							</div>
							<div class="text-[8.5px] text-[var(--text-muted)]">v/v (n={chooShfResult.metrics.count})</div>
						</div>
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 py-1">
							<div class="text-[8.5px] font-semibold uppercase text-[var(--text-muted)]">Bias</div>
							<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
								{chooShfResult.metrics.bias !== null
									? `${chooShfResult.metrics.bias >= 0 ? '+' : ''}${fmtNum(chooShfResult.metrics.bias, 3)}`
									: '—'}
							</div>
							<div class="text-[8.5px] text-[var(--text-muted)]">CHOO − SWT</div>
						</div>
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 py-1">
							<div class="text-[8.5px] font-semibold uppercase text-[var(--text-muted)]">±10 s.u.</div>
							<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
								{chooShfResult.metrics.within_10su_pct !== null
									? `${fmtNum(chooShfResult.metrics.within_10su_pct, 0)}%`
									: '—'}
							</div>
							<div class="text-[8.5px] text-[var(--text-muted)]">Total basis</div>
						</div>
					</div>

					{#each chooShfResult.group_results as gr (gr.group)}
						{#if gr.delta_fwl_m !== null || gr.warnings.length > 0}
							<div class="rounded-xs border border-amber-200 bg-amber-50/80 px-1.5 py-1 text-[9.5px] leading-snug text-amber-950">
								<span class="font-semibold">{gr.group}:</span>
								{#if gr.delta_fwl_m !== null}
									<span class="mono-num">
										ΔFWL vs contact = {gr.delta_fwl_m >= 0 ? '+' : ''}{fmtNum(depthFromMeters(gr.delta_fwl_m, depthDisplay.unit), 1)} {depthDisplay.unit}
									</span>
									{#if gr.warnings.length > 0} · {/if}
								{/if}
								{gr.warnings.join(' ')}
							</div>
						{/if}
					{/each}

					{#if chooShfResult.warnings.length > 0}
						<div class="rounded-xs border border-amber-200 bg-amber-50/80 px-1.5 py-1 text-[9.5px] leading-snug text-amber-950">
							{chooShfResult.warnings.join(' ')}
						</div>
					{/if}

					<button
						type="button"
						disabled={chooShfLoading}
						onclick={() => runChooShfCrossCheck({ estimateFwl: false, save: true })}
						title="Save SW_CHOO curve to well data (never overwrites SWT or Multi-Well SW_SHF)"
						class="h-6 w-full rounded-xs border border-emerald-300 bg-emerald-50 px-2 text-[10px] font-semibold text-emerald-800 hover:bg-emerald-100 disabled:cursor-not-allowed disabled:opacity-45"
					>
						Save SW_CHOO Curve
					</button>
				</div>
			{/if}

			{#if chooShfMessage}
				<div class="mt-1 text-[9.5px] font-medium text-[var(--status-ok)]">{chooShfMessage}</div>
			{/if}

			<p class="mt-1 text-[9px] leading-snug text-[var(--text-muted)]">
				Choo (2010) eqs. 16–23 · water-wet clastics, primary drainage · total-porosity basis (compares against SWT; never overwrites SWT or SW_SHF).
			</p>
		</ParameterSection>

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={permProvenanceEnvelope}
				title="Permeability Equation & Provenance"
				draftParams={permDraftParams}
				runHistory={wellData.getModuleRunHistory(['permeability', 'perm'])}
				onRerun={() => void executePerm(true)}
			/>
		</div>

		{#if wellData.lastError}
			<div class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]">
				{wellData.lastError}
			</div>
		{/if}
	</div>

	<div
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving}
			onclick={() => executePerm(false)}
			class="h-7 flex-1 mr-1.5 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{wellData.isCalculating ? 'Running...' : 'Run (⌘+Enter)'}
		</button>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving || !wellData.hasPendingComputed('perm')}
			onclick={savePerm}
			title={wellData.hasPendingComputed('perm')
				? wellData.getPendingSaveTooltip('perm', 'Save computed Permeability curve directly to the well')
				: 'Run the calculation first to enable saving'}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
		>
			{wellData.isSaving ? 'Saving...' : 'Save'}
		</button>
	</div>
</div>
