<script lang="ts">
	import { tick, untrack } from 'svelte';
	import { api, getJson, postJson } from '$lib/api/client';
	import { authState } from '$lib/state/auth.svelte';
	import NumericScrubber from '$lib/components/workbench/NumericScrubber.svelte';
	import InputConditioningBar from '$lib/components/workbench/InputConditioningBar.svelte';
	import ParameterSection from '$lib/components/workbench/ParameterSection.svelte';
	import CalculationProvenanceDrawer, {
		type CalculationProvenanceEnvelope
	} from '$lib/components/workbench/CalculationProvenanceDrawer.svelte';
	import {
		computeClippingQc,
		splitStalenessForOutputs
	} from '$lib/utils/provenanceHelpers';
	import SavedParamsIndicator from '$lib/components/workbench/SavedParamsIndicator.svelte';
	import VshCalibrationPanel from '$lib/components/workbench/VshCalibrationPanel.svelte';
	import GammaSource from '$lib/components/workbench/GammaSource.svelte';
	import { moduleParams } from '$lib/state/moduleParams.svelte';
	import { depthDisplay } from '$lib/state/depthDisplay.svelte';
	import { THOMAS_STIEBER_CURVE_MNEMONICS, wellData } from '$lib/state/wellData.svelte';
	import {
		autoPickAllZonesThomasStieber,
		autoPickThomasStieberForIndices,
		detectTriaxialCurves,
		listWellZonesForTs,
		resolveRowZoneNames,
		type ThomasStieberZoneEntry
	} from '$lib/utils/thomasStieberZones';
	import { projectData } from '$lib/state/projectData.svelte';
	import {
		workbench,
		computeSiltIntersection,
		type LithoOverride,
		type ManualTightMineral
	} from '$lib/state/workbench.svelte';
	import { depthFromMeters, depthToMeters } from '$lib/utils/depthUnits';
	import {
		analyzeOverrides,
		findActiveOverrideAtDepth,
		findZoneForInterval,
		formatIntervalThickness,
		normalizeAndSortOverrides,
		normalizeOverrideInterval,
		splitBrushedIndicesToIntervals
	} from '$lib/utils/manualOverrides';
	import { fmtNum } from '$lib/utils/formatters';
	import { calculateMethodComparison } from '$lib/utils/methodComparison';
	import {
		carbonateParameters,
		gammaParameters,
		fluidDensityParameters,
		gammaEndpoints,
		gammaLabel,
		selectGamma,
		syncHeaderToLithoParams
	} from '$lib/utils/lithology';
	import { resolveHcQcFiltrate } from '$lib/utils/hcCorrQc';
	import {
		deepestSection,
		effectiveSectionFiltrate,
		filtrateWarnings,
		seedFiltrateFromSection
	} from '$lib/utils/filtrate';
	import {
		buildPoroStatsTooltip,
		buildVshStatsTooltip,
		gradeCcc,
		gradePoroBias,
		gradePoroRmse,
		gradeR2Parity,
		gradeVshBias,
		gradeVshRmse,
		metricCardToneClass
	} from '$lib/utils/coreParityMetrics';
	import { effectiveHcHydrogenIndex } from '$lib/utils/hcFluid';
	import {
		gorMetricToScfStb,
		gorScfStbToMetric,
		pressureGradientMpaKmToPsiFt,
		pressureGradientPsiFtToMpaKm,
		pressureMpaToPsi,
		pressurePsiToMpa,
		saturationTemperatureToMetric,
		salinityFromRmf
	} from '$lib/utils/fluidUnits';
	import {
		ALL_LITHOLOGY_CURVES,
		LITHOLOGY_TRACK_SPECS,
		MINERAL_TO_CURVE_MNEMONIC
	} from '$lib/utils/petrophysicsColors';

	/**
	 * Project-scoped grain density correlation payload for the porosity endpoint. Returns the
	 * calibrated coefficients only when the correlation has been fit and enabled (in the LAB:
	 * Core & Pc Prep step); otherwise undefined so the mineral-model rho_ma is used.
	 */
	function grainDensityCorrelationBody() {
		const sp = workbench.scalParams;
		if (!sp.gd_enabled || !sp.gd_calibrated) return undefined;
			if (sp.gd_mode === 'multivariate' && sp.gd_driver_cols.length > 0 && sp.gd_coef.length > 0) {
				return {
					enabled: true,
					driver_col: sp.gd_driver_col,
					driver_cols: sp.gd_driver_cols,
					coef: sp.gd_coef,
					center: sp.gd_center,
					scale: sp.gd_scale,
					intercept: sp.gd_intercept,
					rho_ma_clean: sp.gd_rho_ma_clean,
					rho_ma_min: sp.gd_rho_ma_min,
					rho_ma_max: sp.gd_rho_ma_max
				};
			}
		return {
			enabled: true,
			driver_col: sp.gd_driver_col,
			rho_ma_clean: sp.gd_rho_ma_clean,
			k: sp.gd_k,
			driver_clean: sp.gd_driver_clean,
			rho_ma_min: sp.gd_rho_ma_min,
			rho_ma_max: sp.gd_rho_ma_max
		};
	}

	const MINERAL_CATALOG_GROUPS: Array<{ label: string; minerals: string[] }> = [
		{ label: 'Matrix & Silicates', minerals: ['QUARTZ', 'KFELD', 'FELDSPAR', 'ALBITE', 'MUSCOVITE', 'BIOTITE', 'GLAUCONITE'] },
		{ label: 'Clays & Shale', minerals: ['SHALE', 'KAOLINITE', 'ILLITE', 'SMECTITE', 'CHLORITE'] },
		{ label: 'Carbonates & Cements', minerals: ['CALCITE', 'DOLOMITE', 'SIDERITE', 'ANKERITE', 'ANHYDRITE', 'GYPSUM', 'HALITE'] },
		{ label: 'Organics & Heavy', minerals: ['COAL', 'KEROGEN', 'PYRITE'] }
	];
	const DEFAULT_MINERAL_ENDPOINTS: Record<string, { RHOB: number; NPHI: number; DTC: number; GR: number }> = {
		QUARTZ: { RHOB: 2.64, NPHI: -0.02, DTC: 52.9, GR: 0 },
		CALCITE: { RHOB: 2.71, NPHI: 0.0, DTC: 49.7, GR: 0 },
		DOLOMITE: { RHOB: 2.85, NPHI: 0.01, DTC: 43.5, GR: 0 },
		SHALE: { RHOB: 2.7, NPHI: 0.3, DTC: 120.0, GR: 150 },
		KAOLINITE: { RHOB: 2.41, NPHI: 0.37, DTC: 143.0, GR: 35 },
		FELDSPAR: { RHOB: 2.56, NPHI: 0.02, DTC: 70.0, GR: 150 },
		ANHYDRITE: { RHOB: 2.98, NPHI: -0.02, DTC: 50.0, GR: 0 },
		GYPSUM: { RHOB: 2.35, NPHI: 0.6, DTC: 52.0, GR: 0 },
		HALITE: { RHOB: 2.04, NPHI: -0.03, DTC: 67.0, GR: 0 },
		PYRITE: { RHOB: 5.0, NPHI: -0.02, DTC: 65.0, GR: 0 },
		COAL: { RHOB: 1.3, NPHI: 0.5, DTC: 150.0, GR: 30 },
		ILLITE: { RHOB: 2.75, NPHI: 0.25, DTC: 110.0, GR: 200 },
		SMECTITE: { RHOB: 2.15, NPHI: 0.45, DTC: 140.0, GR: 80 },
		CHLORITE: { RHOB: 2.85, NPHI: 0.32, DTC: 105.0, GR: 15 },
		GLAUCONITE: { RHOB: 2.85, NPHI: 0.28, DTC: 95.0, GR: 220 },
		MUSCOVITE: { RHOB: 2.83, NPHI: 0.02, DTC: 68.0, GR: 180 },
		BIOTITE: { RHOB: 3.09, NPHI: 0.04, DTC: 70.0, GR: 180 },
		KFELD: { RHOB: 2.56, NPHI: -0.02, DTC: 68.0, GR: 220 },
		ALBITE: { RHOB: 2.62, NPHI: -0.01, DTC: 59.0, GR: 5 },
		SIDERITE: { RHOB: 3.96, NPHI: 0.04, DTC: 43.5, GR: 0 },
		ANKERITE: { RHOB: 3.05, NPHI: 0.02, DTC: 43.0, GR: 0 },
		KEROGEN: { RHOB: 1.2, NPHI: 0.65, DTC: 180.0, GR: 0 }
	};
	const DEFAULT_TOOL_SIGMA: Record<string, number> = {
		GR: 6.0,
		NPHI: 0.015,
		RHOB: 0.015,
		DTC: 3.0,
		PEF: 0.15,
		POTA: 0.25,
		THOR: 1.5,
		URAN: 1.0
	};
	const MINERAL_COLOR_MAP: Record<string, { fill: string; stroke: string; label: string }> =
		Object.fromEntries(
			LITHOLOGY_TRACK_SPECS.map((s) => [
				s.mineralName,
				{ fill: s.fillHex, stroke: s.strokeHex, label: s.shortLabel }
			])
		);

	// Canonical multi-mineral inversion logs. An empty selection means "use every curve
	// present in the well", preserving the historical default behaviour.
	const AVAILABLE_INPUT_LOGS = [
		{ mnemonic: 'GR', label: 'Gamma Ray', unit: 'GAPI', step: 0.5 },
		{ mnemonic: 'NPHI', label: 'Neutron Porosity', unit: 'v/v', step: 0.005 },
		{ mnemonic: 'RHOB', label: 'Bulk Density', unit: 'g/cc', step: 0.005 },
		{ mnemonic: 'PEF', label: 'Photoelectric Factor', unit: 'b/e', step: 0.05 },
		{ mnemonic: 'DTC', label: 'Sonic (DTC)', unit: 'µs/ft', step: 0.5 },
		{ mnemonic: 'RT', label: 'Deep Resistivity (Rt)', unit: 'Ω·m', step: 0.01 },
		{ mnemonic: 'POTA', label: 'Potassium', unit: '%', step: 0.05 },
		{ mnemonic: 'THOR', label: 'Thorium', unit: 'ppm', step: 0.5 },
		{ mnemonic: 'URAN', label: 'Uranium', unit: 'ppm', step: 0.5 }
	];

	let mmAddMenuOpen = $state(false);
	let mmAddSearch = $state('');
	let mmExpandedMinerals = $state<Record<string, boolean>>({});
	let mmShowUnavailableLogs = $state(false);

	interface MlModelSuiteOption {
		key: string;
		label: string;
		pretrained: boolean;
		sub_models?: string[];
		targets?: string[];
	}

	// Pre-Trained PIML & Conformal Prediction state
	let mlModelConfig = $state<string>('clastic');
	let conformalAlpha = $state<number>(0.2);
	let mlModelsStatus = $state<{
		pretrained_available: boolean;
		fallback_active: boolean;
		model_path: string | null;
		expected_path: string;
		suites: MlModelSuiteOption[];
		notice: string;
	} | null>(null);
	let mlSummary = $state<{
		confidence_level_pct: number;
		model_source: string;
		fallback_used: boolean;
		notice?: string;
		phit_mean_width_vv: number;
		sw_mean_width_vv: number;
		perm_median_p90_p10_factor: number;
	} | null>(null);

	let tsSummary = $state<{
		mean_vsh_lam: number;
		mean_vsh_dis: number;
		mean_vsh_str: number;
		mean_phit_sand: number;
		mean_phie_ts: number;
		mean_porosity_uplift_vv: number;
		rt_rmse_decade: number | null;
		valid_count?: number;
		excluded_flag_count?: number;
		excluded_coal_count?: number;
		excluded_tight_count?: number;
		excluded_badhole_count?: number;
		scoped_to_selection?: boolean;
		by_zone_mode?: boolean;
		by_zone?: Record<
			string,
			{
				enabled: boolean;
				valid_count: number;
				mean_vsh_lam?: number;
				mean_vsh_dis?: number;
				mean_vsh_str?: number;
				mean_phit_sand?: number;
				mean_phie_ts?: number;
				mean_porosity_uplift_vv?: number;
				rt_rmse_decade: number | null;
				oob_pct: number | null;
				oob_below_pct?: number;
				oob_above_pct?: number;
				singularity_pct?: number;
			}
		> | null;
		oob_count?: number;
		oob_pct?: number;
		oob_below_pct?: number;
		oob_above_pct?: number;
		singularity_count?: number;
		singularity_pct?: number;
		triaxial_used?: boolean;
		triaxial_rv_curve?: string | null;
		triaxial_rh_curve?: string | null;
		triaxial_valid_count?: number;
		vsh_source_requested?: string;
		vsh_source_used?: string;
		vclay_shale_endpoint_used?: number | null;
	} | null>(null);

	let hcSummary = $state<{
		correction_method?: string;
		mode?: 'constant' | 'dynamic';
		corr_angle: number;
		hc_flagged_count: number;
		hc_shifted_count?: number;
		valid_count: number;
		hc_flagged_pct: number;
		tvd_source?: string | null;
		tvd_unit?: string | null;
		tvd_valid_pct?: number | null;
		temp_source?: string | null;
		temp_curve_pct?: number | null;
		pres_source?: string | null;
		pres_curve_pct?: number | null;
		phase_source?: string | null;
		oil_pct?: number | null;
		gas_pct?: number | null;
		median_temp_c?: number | null;
		median_pres_mpa?: number | null;
		median_rho_w?: number | null;
		median_rho_w_app?: number | null;
		median_rho_mf?: number | null;
		median_hi_mf?: number | null;
		filtrate_source?: string | null;
		median_hi_w?: number | null;
		median_rho_h?: number | null;
		median_hi_h?: number | null;
		angle_to_sand_line_deg?: number | null;
		ray_conditioning_status?: 'good' | 'marginal' | 'ill_conditioned';
		shc_capped_count?: number;
		max_shc?: number;
		fluid_systems_applied?: {
			rows: number;
			systems: string[];
			fields_overridden?: string[];
			gas_rows?: number;
			oil_rows?: number;
		} | null;
		gr_clean: number | null;
		gr_clay: number | null;
		mean_vsh_gr_hc: number | null;
		mean_dnphi: number;
		mean_drhob: number;
		mean_invaded_hc_saturation?: number | null;
		qc_assertions?: {
			id: string;
			label: string;
			status: 'pass' | 'warn' | 'fail';
			detail: string;
		}[];
	} | null>(null);

	let porosityFrameMeta = $state<{
		method: string;
		fluid_density_mode: string;
		phit_uses_hc_corrected: boolean;
		rho_fl_pre_hc_rerouted: boolean;
		vclay_uses_hc_corrected: boolean;
		advisories: string[];
	} | null>(null);

	let coalSummary = $state<{
		candidates: number;
		rejected_washout: number;
		rejected_gr: number;
		rejected_rt: number;
		rescued_washout_coal: number;
		base_count: number;
		final_count: number;
		guards_active?: {
			washout?: boolean;
			gr?: boolean;
			rt?: boolean;
			dtc?: boolean;
			pef?: boolean;
		};
	} | null>(null);

	let tightSummary = $state<{
		candidates: number;
		sonic_candidates?: number;
		rescued_badhole_tight?: number;
		barite_pef_inferred?: boolean;
		rejected_badhole: number;
		rejected_gr: number;
		rejected_pef: number;
		rejected_rt: number;
		rejected_dtc: number;
		base_count: number;
		final_count: number;
		litho_mode?: string;
		mean_cement_fraction?: number | null;
		mineral_counts?: Record<string, number>;
		guards_active?: {
			badhole?: boolean;
			gr?: boolean;
			gr_shale_nphi?: boolean;
			pef?: boolean;
			rt?: boolean;
			dtc?: boolean;
			sonic_candidate?: boolean;
		};
	} | null>(null);

	let specialFlagTab = $state<'coal' | 'tight'>('coal');
	let quickTightMineral = $state<ManualTightMineral>('CALCITE');

	const MANUAL_TIGHT_MINERAL_OPTIONS: Array<{ value: ManualTightMineral; label: string }> = [
		{ value: 'CALCITE', label: 'Calcite (VCALC)' },
		{ value: 'DOLOMITE', label: 'Dolomite (VDOLO)' },
		{ value: 'ANHYDRITE', label: 'Anhydrite (VANHY)' },
		{ value: 'ANKERITE', label: 'Ankerite (VANKE)' },
		{ value: 'SIDERITE', label: 'Siderite (VSIDE)' },
		{ value: 'KEEP', label: 'Keep Litho (Tight)' }
	];

	function tightOverrideSelectValue(ov: LithoOverride): string {
		if (ov.tightMode === 'clear') return 'clear';
		if (ov.tightMode === 'flag') {
			return `flag:${ov.tightMineral ?? 'CALCITE'}`;
		}
		return 'keep';
	}

	function parseTightOverrideSelect(
		val: string
	): Pick<LithoOverride, 'tightMode' | 'tightMineral'> {
		if (val === 'clear') return { tightMode: 'clear', tightMineral: undefined };
		if (val.startsWith('flag:')) {
			return {
				tightMode: 'flag',
				tightMineral: (val.slice(5) || 'CALCITE') as ManualTightMineral
			};
		}
		return { tightMode: 'keep', tightMineral: undefined };
	}

	const loadedFlagCounts = $derived.by(() => {
		const idxs = wellData.visibleIndices;
		const coalFlag = wellData.curves['COAL_FLAG'];
		const vcoal = wellData.curves['VCOAL'];
		const tightFlag = wellData.curves['TIGHT_FLAG'];
		const hcFlag = wellData.curves['HC_FLAG'];
		let coal = 0;
		let tight = 0;
		let hc = 0;
		let hasCoalCurve = false;
		let hasTightCurve = false;
		let hasHcCurve = false;
		for (const i of idxs) {
			if (coalFlag && Number.isFinite(coalFlag[i])) {
				hasCoalCurve = true;
				if (coalFlag[i] >= 0.5) coal++;
			} else if (!coalFlag && vcoal && Number.isFinite(vcoal[i])) {
				hasCoalCurve = true;
				if (vcoal[i] > 1e-3) coal++;
			}
			if (tightFlag && Number.isFinite(tightFlag[i])) {
				hasTightCurve = true;
				if (tightFlag[i] >= 0.5) tight++;
			}
			if (hcFlag && Number.isFinite(hcFlag[i])) {
				hasHcCurve = true;
				if (hcFlag[i] >= 0.5) hc++;
			}
		}
		return { coal, tight, hc, hasCoalCurve, hasTightCurve, hasHcCurve };
	});

	const specialFlagsBadge = $derived.by(() => {
		const lp = workbench.lithoParams;
		const parts: string[] = [];
		const coalCount = coalSummary
			? coalSummary.final_count
			: loadedFlagCounts.hasCoalCurve
				? loadedFlagCounts.coal
				: null;
		const tightCount = tightSummary
			? tightSummary.final_count
			: loadedFlagCounts.hasTightCurve
				? loadedFlagCounts.tight
				: null;
		if (lp.enableCoalFlagging || (coalCount ?? 0) > 0) {
			parts.push(coalCount !== null ? `Coal ${coalCount}` : 'Coal');
		}
		if (lp.enableTightFlagging || (tightCount ?? 0) > 0) {
			parts.push(tightCount !== null ? `Tight ${tightCount}` : 'Tight');
		}
		return parts.length > 0 ? parts.join(' · ') : 'Off';
	});

	let badholeRhobSummary = $state<{
		source?: string;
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
	} | null>(null);

	let badholeNphiSummary = $state<{
		source?: string;
		enabled: boolean;
		scope: string;
		method_requested: string;
		method_used: string;
		joint_multivariate?: boolean;
		predictors_used: string[];
		reconstructed_count: number;
		severe_badhole_count: number;
		mild_badhole_count: number;
		mild_env_corr_count: number;
		valid_count: number;
		reconstructed_pct: number;
		good_hole_count: number;
		good_hole_rmse: number | null;
		good_hole_mae: number | null;
		good_hole_r2: number | null;
		good_hole_bias: number | null;
		mean_dnphi: number;
		mean_abs_dnphi: number;
		hc_risk_count: number;
		warnings: string[];
	} | null>(null);

	let badholeNdSummary = $state<{
		source?: string;
		nphi_scope: string;
		nphi_enabled: boolean;
		joint_multivariate: boolean;
		anti_circular_enforced: boolean;
		badhole_rhob_count: number;
		badhole_nphi_count: number;
		mild_badhole_count: number;
		mild_env_corr_count: number;
		vsh_dn_vs_gr_mae: number | null;
		vsh_dn_vs_gr_median_abs: number | null;
		phantom_crossover_count: number;
		warnings: string[];
	} | null>(null);

	let mmSummary = $state<{
		chi2_mean: number | null;
		chi2_p50: number | null;
		avg_error_mean: number | null;
		success_rate: number | null;
		rt_curve?: string | null;
		sw_mean?: number | null;
		voil_mean?: number | null;
		vgas_mean?: number | null;
		input_provenance?: Array<{
			log: string;
			column: string | null;
			source: 'raw' | 'hc_corrected' | 'enhanced' | 'alias' | 'missing';
			conditioning: string[];
			badhole_spliced_rows: number;
			barite_masked_rows: number;
			finite_rows: number;
			used: boolean;
		}> | null;
		warnings?: string[];
		linear_logs?: string[] | null;
		n_equations?: number | null;
		n_unknowns?: number | null;
		under_determined?: boolean | null;
		bad_hole_channel_weights?: Record<string, number> | null;
		badhole_deweighted_rows?: number;
		low_conf_rows?: number;
		low_conf_pct?: number | null;
		sw_curve?: string | null;
		misfit_rms_mean?: number | null;
		misfit_rms_p50?: number | null;
		chi2_dof?: number | null;
		chi2_rows?: number;
		sonic_model?: string | null;
		coal_flag_rows?: number;
		tight_flag_rows?: number;
		coal_submodel_rows?: number;
		tight_submodel_rows?: number;
		misfit_excluded_coal_rows?: number;
		misfit_excluded_badhole_rows?: number;
		per_log_misfit?: Array<{
			log: string;
			rms_sigma: number;
			bias_sigma: number;
			sigma: number | null;
			count: number;
			share_pct: number;
		}>;
		by_zone?: Record<
			string,
			{
				n_rows: number;
				custom_override: boolean;
				chi2_p50: number | null;
				chi2_mean: number | null;
				chi2_dof: number | null;
				n_equations: number | null;
				n_unknowns: number | null;
				misfit_rms_p50: number | null;
				success_rate: number | null;
				coal_flag_rows: number;
				tight_flag_rows: number;
				per_log_misfit: Array<{
					log: string;
					rms_sigma: number;
					bias_sigma: number;
					sigma: number | null;
					count: number;
					share_pct: number;
				}>;
			}
		>;
	} | null>(null);

	let carbSummary = $state<{
		carbonate_model: string;
		carbonate_type: string;
		method_requested: string;
		method_used: string;
		vclay_source: string;
		gamma_source_requested?: string;
		spectral_coverage_pct?: number | null;
		linearize_pef: boolean;
		pef_available: boolean;
		barite_fallback_count: number;
		mean_vcalc: number | null;
		mean_vdolo: number | null;
		mean_vclay: number | null;
		notice?: string | null;
	} | null>(null);

	let vugSummary = $state<{
		model: string;
		sonic_curve: string;
		mean_phis: number | null;
		mean_phi_vug: number | null;
		max_phi_vug: number | null;
		vuggy_pct: number;
	} | null>(null);

	/** Visible indices paired with finite NPHI and RHOB in the active depth/zone filter. */
	const activeLithoIndices = $derived.by(() => {
		const indices = wellData.visibleIndices;
		const useHc = workbench.lithoParams.logCorrectionMode === 'hc';
		const nphi = (useHc ? wellData.curves['NPHI_HC'] : undefined) ?? wellData.curves['NPHI'];
		const rhob = (useHc ? wellData.curves['RHOB_HC'] : undefined) ?? wellData.curves['RHOB'];
		if (!nphi || !rhob) return indices;
		const paired = indices.filter(
			(i) => Number.isFinite(nphi[i]) && Number.isFinite(rhob[i])
		);
		return paired.length > 0 ? paired : indices;
	});

	const hasPefCurve = $derived.by(() => {
		const arr = wellData.curves['PEF'];
		if (!arr) return false;
		return activeLithoIndices.some((i) => typeof arr[i] === 'number' && Number.isFinite(arr[i]));
	});

	const hasSonicCurve = $derived.by(() => {
		for (const k of ['DTC', 'DT']) {
			const arr = wellData.curves[k];
			if (arr && activeLithoIndices.some((i) => typeof arr[i] === 'number' && Number.isFinite(arr[i]) && arr[i] > 0)) {
				return true;
			}
		}
		return false;
	});

	const spectralGrStatus = $derived.by(() => {
		const indices = activeLithoIndices;
		const total = indices.length;
		if (total === 0) return null;

		const cgr = wellData.curves['CGR'];
		if (cgr) {
			let count = 0;
			for (const i of indices) {
				if (typeof cgr[i] === 'number' && Number.isFinite(cgr[i])) count++;
			}
			if (count > 0) {
				return {
					source: 'cgr' as const,
					curve: 'CGR',
					validCount: count,
					totalCount: total,
					coveragePct: Math.round((count / total) * 100)
				};
			}
		}

		const thName = workbench.lithoParams.thoriumCurve.toUpperCase();
		const kName = workbench.lithoParams.potassiumCurve.toUpperCase();
		const th = wellData.curves[thName] ?? wellData.curves['THOR'];
		const k = wellData.curves[kName] ?? wellData.curves['POTA'];
		if (th && k) {
			let count = 0;
			for (const i of indices) {
				if (
					typeof th[i] === 'number' &&
					Number.isFinite(th[i]) &&
					th[i] >= 0 &&
					typeof k[i] === 'number' &&
					Number.isFinite(k[i]) &&
					k[i] >= 0
				) {
					count++;
				}
			}
			if (count > 0) {
				return {
					source: 'derived_cgr' as const,
					curve: 'Derived CGR',
					validCount: count,
					totalCount: total,
					coveragePct: Math.round((count / total) * 100)
				};
			}
		}
		return null;
	});

	const activeSpectralCoveragePct = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (lp.gammaSource === 'gr') return null;
		const indices = activeLithoIndices;
		const total = indices.length;
		if (total === 0) return 0;
		let count = 0;
		if (lp.gammaSource === 'cgr') {
			const arr = wellData.curves[lp.gammaCurve.toUpperCase()];
			if (!arr) return 0;
			for (const i of indices) {
				if (typeof arr[i] === 'number' && Number.isFinite(arr[i])) count++;
			}
		} else if (lp.gammaSource === 'sp' || lp.gammaSource === 'min_gr_sp') {
			const arr = wellData.curves[(lp.spCurve || 'SP').toUpperCase()];
			if (!arr) return 0;
			for (const i of indices) {
				if (typeof arr[i] === 'number' && Number.isFinite(arr[i])) count++;
			}
		} else {
			const th = wellData.curves[lp.thoriumCurve.toUpperCase()];
			const k = wellData.curves[lp.potassiumCurve.toUpperCase()];
			if (!th || !k) return 0;
			for (const i of indices) {
				if (
					typeof th[i] === 'number' &&
					Number.isFinite(th[i]) &&
					th[i] >= 0 &&
					typeof k[i] === 'number' &&
					Number.isFinite(k[i]) &&
					k[i] >= 0
				) {
					count++;
				}
			}
		}
		return Math.round((count / total) * 100);
	});

	const isSandstoneNphiScale = $derived(workbench.envCorrParams.nphiMatrixTo === 'sandstone');

	function setLogCorrectionMode(mode: 'none' | 'hc') {
		workbench.lithoParams.logCorrectionMode = mode;
		workbench.lithoParams.enableHcCorrection = mode === 'hc';
		workbench.lithoParams.useHcCorrected = mode === 'hc';
		executeLithoPoro(false);
	}

	function syncFluidPtFromSaturation() {
		const temperature = saturationTemperatureToMetric(
			workbench.saturationParams.tempGradient,
			workbench.saturationParams.surfaceTemp,
			workbench.saturationParams.measSystem
		);
		workbench.lithoParams.fluidTempGrad = Number(temperature.gradient.toFixed(2));
		workbench.lithoParams.fluidSurfTemp = Number(temperature.surface.toFixed(2));
		workbench.lithoParams.fluidSalinityPpm = workbench.saturationParams.waterSalinity;
		executeLithoPoro(false);
	}

	function fluidUnitBinding(
		key: 'fluidPresGrad' | 'fluidSurfPres' | 'fluidGor',
		toDisplay: (value: number) => number,
		toMetric: (value: number) => number,
		decimals: number,
		min: number,
		max: number
	) {
		const get = () => Number(toDisplay(workbench.lithoParams[key]).toFixed(decimals));
		return {
			get,
			set: (value: number) => {
				if (value !== get()) {
					workbench.lithoParams[key] = Math.max(min, Math.min(max, toMetric(value)));
				}
			}
		};
	}

	const fluidPressureGradient = fluidUnitBinding(
		'fluidPresGrad', pressureGradientMpaKmToPsiFt, pressureGradientPsiFtToMpaKm, 4, 5, 25
	);
	const fluidSurfacePressure = fluidUnitBinding(
		'fluidSurfPres', pressureMpaToPsi, pressurePsiToMpa, 2, 0, 5
	);
	const fluidSolutionGor = fluidUnitBinding(
		'fluidGor', gorMetricToScfStb, gorScfStbToMetric, 1, 0, 5000
	);

	function medianVisibleCurve(mnemonic: string): number | null {
		const curve = wellData.curves[mnemonic];
		if (!curve) return null;
		const values = wellData.visibleIndices
			.map((index) => curve[index])
			.filter((value) => Number.isFinite(value))
			.sort((a, b) => a - b);
		if (values.length === 0) return null;
		const middle = Math.floor(values.length / 2);
		return values.length % 2 === 0
			? (values[middle - 1] + values[middle]) / 2
			: values[middle];
	}

	async function loadMlModelsStatus(projectId: string | number) {
		try {
			const status = await getJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(projectId)}/ml_models`
			);
			if (status && Array.isArray(status.suites)) {
				mlModelsStatus = status;
				if (
					status.suites.length > 0 &&
					!status.suites.some((s: MlModelSuiteOption) => s.key === mlModelConfig)
				) {
					mlModelConfig = status.suites[0].key;
				}
			}
		} catch {
			// Ignore status probe error; will surface on run if needed
		}
	}

	let lastLoadedModelsProjectId = '';

	let badholeStats = $derived.by(() => {
		const bh =
			wellData.curves['BADHOLE'] ??
			wellData.curves['BAD_HOLE'] ??
			wellData.curves['BAD_HOLE_FLAG'];
		const indices = wellData.visibleIndices;
		if (!bh || indices.length === 0) {
			return { present: false, count: 0, total: indices.length, pct: 0 };
		}
		let count = 0;
		for (const idx of indices) {
			if (Number.isFinite(bh[idx]) && bh[idx] >= 0.5) count++;
		}
		return {
			present: true,
			count,
			total: indices.length,
			pct: indices.length > 0 ? (count / indices.length) * 100 : 0
		};
	});

	const BADHOLE_TREATMENT_LABELS: Record<string, string> = {
		reconstruct: 'Reconstructed Logs',
		interpolate: 'Interpolate Results',
		ignore: 'Mask / Nullify',
		none: 'Raw Logs (Bypass)'
	};

	let qaqcReconCurvesPresent = $derived.by(() => {
		const present: string[] = [];
		if (wellData.curves['RHOB_DEN_CORR'] && wellData.curves['DEN_CORR_FLAG']) {
			present.push('RHOB_DEN_CORR');
		}
		if (wellData.curves['NPHI_NEU_CORR'] && wellData.curves['NEU_CORR_FLAG']) {
			present.push('NPHI_NEU_CORR');
		}
		if (wellData.curves['DTC_CORR']) present.push('DTC_CORR');
		if (wellData.curves['DTS_CORR']) present.push('DTS_CORR');
		return present;
	});

	function openStep2BadholeRecon() {
		workbench.singleWellStep = 'qaqc';
		workbench.triggerSectionFocus('Badhole Log Reconstruction');
	}

	let activeOverrideCount = $derived.by(() => {
		if (workbench.lithoParams.bypassManualOverrides) return 0;
		return (workbench.lithoParams.manualOverrides ?? []).filter((o) => o.enabled !== false).length;
	});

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

	$effect(() => {
		const pid = workbench.projectId ? String(workbench.projectId) : '';
		if (pid && pid !== lastLoadedModelsProjectId) {
			lastLoadedModelsProjectId = pid;
			loadMlModelsStatus(pid);
		}
	});

	$effect(() => {
		// Keep the dry silt point on the silt line at the fixed 2.68 g/cc RHOB.
		const [siltNphi, siltRhob] = computeSiltIntersection(
			[workbench.lithoParams.fluidNphi, workbench.lithoParams.fluidRhob],
			workbench.lithoParams.siltLineAngle
		);
		const roundedNphi = Number(siltNphi.toFixed(3));
		const roundedRhob = Number(siltRhob.toFixed(3));
		if (Math.abs(workbench.lithoParams.drySiltNphi - roundedNphi) > 1e-4) {
			workbench.lithoParams.drySiltNphi = roundedNphi;
		}
		if (Math.abs(workbench.lithoParams.drySiltRhob - roundedRhob) > 1e-4) {
			workbench.lithoParams.drySiltRhob = roundedRhob;
		}
	});

	const mmActiveScopeZone = $derived.by((): string | null => {
		const az = workbench.lithoParams.mmActiveZone;
		if (az && tsAvailableZones.includes(az)) return az;
		return null;
	});

	const mmIsCustomZone = $derived.by(() =>
		Boolean(mmActiveScopeZone && workbench.lithoParams.mmZoneConfigs?.[mmActiveScopeZone])
	);

	function ensureZoneConfig(zoneName: string) {
		const lp = workbench.lithoParams;
		const existing = lp.mmZoneConfigs?.[zoneName];
		if (existing) return existing;
		const cloned = {
			minerals: [...lp.minerals],
			mineralBounds: { ...(lp.mineralBounds ?? {}) },
			mineralGates: { ...(lp.mineralGates ?? {}) },
			mineralEndpoints: Object.fromEntries(
				Object.entries(lp.mineralEndpoints ?? {}).map(([k, v]) => [k, { ...v }])
			),
			inputLogs: [...lp.inputLogs],
			toolUncertainties: { ...(lp.toolUncertainties ?? {}) },
			sonicModel: lp.sonicModel,
			phiMax: lp.phiMax,
			gateCoalFlag: lp.gateCoalFlag,
			gateTightFlag: lp.gateTightFlag
		};
		workbench.lithoParams.mmZoneConfigs = {
			...(lp.mmZoneConfigs ?? {}),
			[zoneName]: cloned
		};
		return cloned;
	}

	function resetZoneConfig(zoneName: string) {
		const next = { ...(workbench.lithoParams.mmZoneConfigs ?? {}) };
		delete next[zoneName];
		workbench.lithoParams.mmZoneConfigs = next;
	}

	const mmScopeMinerals = $derived.by((): string[] => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.minerals) {
			return lp.mmZoneConfigs[mmActiveScopeZone].minerals!;
		}
		return lp.minerals;
	});

	const mmScopeInputLogs = $derived.by((): string[] => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.inputLogs) {
			return lp.mmZoneConfigs[mmActiveScopeZone].inputLogs!;
		}
		return lp.inputLogs;
	});

	const mmScopeBounds = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.mineralBounds) {
			return lp.mmZoneConfigs[mmActiveScopeZone].mineralBounds!;
		}
		return lp.mineralBounds ?? {};
	});

	const mmScopeGates = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.mineralGates) {
			return lp.mmZoneConfigs[mmActiveScopeZone].mineralGates!;
		}
		return lp.mineralGates ?? {};
	});

	const mmScopeEndpoints = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.mineralEndpoints) {
			return lp.mmZoneConfigs[mmActiveScopeZone].mineralEndpoints!;
		}
		return lp.mineralEndpoints ?? {};
	});

	const mmScopeUncertainties = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.toolUncertainties) {
			return lp.mmZoneConfigs[mmActiveScopeZone].toolUncertainties!;
		}
		return lp.toolUncertainties ?? {};
	});

	const mmScopeSonicModel = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.sonicModel) {
			return lp.mmZoneConfigs[mmActiveScopeZone].sonicModel!;
		}
		return lp.sonicModel ?? 'wyllie';
	});

	const mmScopeGateCoal = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.gateCoalFlag != null) {
			return Boolean(lp.mmZoneConfigs[mmActiveScopeZone].gateCoalFlag);
		}
		return Boolean(lp.gateCoalFlag);
	});

	const mmScopeGateTight = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.gateTightFlag != null) {
			return Boolean(lp.mmZoneConfigs[mmActiveScopeZone].gateTightFlag);
		}
		return Boolean(lp.gateTightFlag);
	});

	const mmScopePhiMax = $derived.by(() => {
		const lp = workbench.lithoParams;
		if (mmActiveScopeZone && lp.mmZoneConfigs?.[mmActiveScopeZone]?.phiMax != null) {
			return lp.mmZoneConfigs[mmActiveScopeZone].phiMax!;
		}
		return lp.phiMax;
	});

	function toggleMineral(m: string) {
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			const cur = zc.minerals ?? workbench.lithoParams.minerals;
			const next = cur.includes(m)
				? cur.length <= 1
					? cur
					: cur.filter((x) => x !== m)
				: [...cur, m];
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, minerals: next }
			};
			return;
		}
		workbench.lithoParams.mineralPreset = 'standard';
		if (workbench.lithoParams.minerals.includes(m)) {
			if (workbench.lithoParams.minerals.length <= 1) return;
			workbench.lithoParams.minerals = workbench.lithoParams.minerals.filter((x) => x !== m);
		} else {
			workbench.lithoParams.minerals = [...workbench.lithoParams.minerals, m];
		}
	}

	function applyMultiMineralPreset(preset: 'standard' | 'brent_subarkose_calcite_4log') {
		workbench.lithoParams.mineralPreset = preset;
		if (preset === 'brent_subarkose_calcite_4log') {
			workbench.lithoParams.minerals = ['QUARTZ', 'CALCITE', 'SHALE'];
			const logs4 = ['GR', 'NPHI', 'RHOB', 'DTC'].filter((k) => inputLogLoaded(k));
			workbench.lithoParams.inputLogs = logs4.length > 0 ? logs4 : ['GR', 'NPHI', 'RHOB', 'DTC'];
			workbench.lithoParams.drySandRhob = 2.64;
			workbench.lithoParams.drySandNphi = -0.02;
		}
		executeLithoPoro(false);
	}

	/** Mirrors the backend alias resolution: raw, hydrocarbon-corrected, or enhanced curve. */
	function inputLogLoaded(mnemonic: string): boolean {
		const keys = Object.keys(wellData.curves);
		if (mnemonic === 'RT') {
			return ['RT', 'RD', 'RDEP', 'RDEEP', 'LLD', 'RILD', 'RESD', 'ILD'].some((k) =>
				keys.includes(k)
			);
		}
		return [mnemonic, `${mnemonic}_HC`, `${mnemonic}_ENH`].some((k) => keys.includes(k));
	}

	/** Logs actually sent to the inversion for the active scope: explicit selection, or all loaded curves. */
	const effectiveInputLogs = $derived.by(() => {
		if (mmScopeInputLogs.length > 0) return mmScopeInputLogs;
		return AVAILABLE_INPUT_LOGS.map((l) => l.mnemonic).filter(inputLogLoaded);
	});

	function toggleInputLog(mnemonic: string) {
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			const cur = zc.inputLogs ?? [];
			const next =
				cur.length === 0
					? AVAILABLE_INPUT_LOGS.map((l) => l.mnemonic)
							.filter(inputLogLoaded)
							.filter((x) => x !== mnemonic)
					: cur.includes(mnemonic)
						? cur.filter((x) => x !== mnemonic)
						: [...cur, mnemonic];
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, inputLogs: next }
			};
			return;
		}
		workbench.lithoParams.mineralPreset = 'standard';
		const current = workbench.lithoParams.inputLogs;
		if (current.length === 0) {
			const loaded = AVAILABLE_INPUT_LOGS.map((l) => l.mnemonic).filter(inputLogLoaded);
			workbench.lithoParams.inputLogs = loaded.filter((x) => x !== mnemonic);
			return;
		}
		workbench.lithoParams.inputLogs = current.includes(mnemonic)
			? current.filter((x) => x !== mnemonic)
			: [...current, mnemonic];
	}

	function setMineralMaxPct(minName: string, rawPct: number) {
		if (!Number.isFinite(rawPct)) return;
		const clamped = Math.max(1, Math.min(100, rawPct));
		const next = { ...mmScopeBounds };
		if (clamped >= 100) {
			delete next[minName];
		} else {
			next[minName] = [0, Number((clamped / 100).toFixed(3))];
		}
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, mineralBounds: next }
			};
		} else {
			workbench.lithoParams.mineralBounds = next;
		}
	}

	function getMineralMaxPct(minName: string): number {
		const b = mmScopeBounds[minName];
		return b && Number.isFinite(b[1]) ? Math.round(b[1] * 100) : 100;
	}

	function setMineralGate(minName: string, gate: 'always' | 'tight_only' | 'coal_only') {
		const next = { ...mmScopeGates };
		if (gate === 'always') {
			delete next[minName];
		} else {
			next[minName] = gate;
			if (gate === 'tight_only' && !workbench.lithoParams.enableTightFlagging) {
				workbench.lithoParams.enableTightFlagging = true;
			}
			if (gate === 'coal_only' && !workbench.lithoParams.enableCoalFlagging) {
				workbench.lithoParams.enableCoalFlagging = true;
			}
		}
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, mineralGates: next }
			};
		} else {
			workbench.lithoParams.mineralGates = next;
		}
	}

	function getMineralGate(minName: string): 'always' | 'tight_only' | 'coal_only' {
		const explicit = mmScopeGates[minName];
		if (explicit) return explicit;
		if (mmScopeGateTight && minName === 'CALCITE') return 'tight_only';
		return 'always';
	}

	function setMineralEndpoint(
		minName: string,
		prop: 'RHOB' | 'NPHI' | 'DTC' | 'GR',
		rawVal: string
	) {
		const num = Number(rawVal);
		const next = { ...mmScopeEndpoints };
		const cur = { ...(next[minName] ?? {}) };
		if (rawVal.trim() === '' || !Number.isFinite(num)) {
			delete cur[prop];
		} else {
			cur[prop] = num;
		}
		if (Object.keys(cur).length === 0) {
			delete next[minName];
		} else {
			next[minName] = cur;
		}
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, mineralEndpoints: next }
			};
		} else {
			workbench.lithoParams.mineralEndpoints = next;
		}
	}

	function resetMineralEndpoint(minName: string) {
		const next = { ...mmScopeEndpoints };
		delete next[minName];
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, mineralEndpoints: next }
			};
		} else {
			workbench.lithoParams.mineralEndpoints = next;
		}
	}

	function hasCustomMineralEndpoint(minName: string): boolean {
		const cur = mmScopeEndpoints[minName];
		return Boolean(cur && Object.keys(cur).length > 0);
	}

	function setToolSigma(mnemonic: string, rawVal: string) {
		const num = Number(rawVal);
		const next = { ...mmScopeUncertainties };
		const defVal = DEFAULT_TOOL_SIGMA[mnemonic];
		if (
			rawVal.trim() === '' ||
			!Number.isFinite(num) ||
			num <= 0 ||
			(defVal != null && Math.abs(num - defVal) < 1e-6)
		) {
			delete next[mnemonic];
		} else {
			next[mnemonic] = num;
		}
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, toolUncertainties: next }
			};
		} else {
			workbench.lithoParams.toolUncertainties = next;
		}
	}

	function setScopeSonicModel(modelVal: 'wyllie' | 'rhg') {
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, sonicModel: modelVal }
			};
		} else {
			workbench.lithoParams.sonicModel = modelVal;
		}
	}

	function setScopeGateCoal(checked: boolean) {
		if (checked && !workbench.lithoParams.enableCoalFlagging) {
			workbench.lithoParams.enableCoalFlagging = true;
		}
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, gateCoalFlag: checked }
			};
		} else {
			workbench.lithoParams.gateCoalFlag = checked;
		}
	}

	function setScopeGateTight(checked: boolean) {
		if (checked && !workbench.lithoParams.enableTightFlagging) {
			workbench.lithoParams.enableTightFlagging = true;
		}
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, gateTightFlag: checked }
			};
		} else {
			workbench.lithoParams.gateTightFlag = checked;
		}
	}

	function setScopePhiMax(val: number) {
		if (!Number.isFinite(val)) return;
		const clamped = Math.max(0.01, Math.min(0.6, val));
		if (mmActiveScopeZone) {
			const zc = ensureZoneConfig(mmActiveScopeZone);
			workbench.lithoParams.mmZoneConfigs = {
				...workbench.lithoParams.mmZoneConfigs,
				[mmActiveScopeZone]: { ...zc, phiMax: clamped }
			};
		} else {
			workbench.lithoParams.phiMax = clamped;
		}
	}

	function toggleExpandMineral(minName: string) {
		mmExpandedMinerals = {
			...mmExpandedMinerals,
			[minName]: !mmExpandedMinerals[minName]
		};
	}

	const mmLinearSelectedLogs = $derived.by(() =>
		effectiveInputLogs.filter((k) => k !== 'RT')
	);

	const mmEffectiveDeterminacy = $derived.by(() => {
		const mainMinerals = mmScopeMinerals.filter((m) => getMineralGate(m) === 'always');
		const nMin = mainMinerals.length > 0 ? mainMinerals.length : mmScopeMinerals.length;
		const nEqs = mmLinearSelectedLogs.length + 1;
		const nUnk = nMin + 1;
		return { nEqs, nUnk, dof: nEqs - nUnk };
	});

	const mmLoadedInputLogs = $derived.by(() =>
		AVAILABLE_INPUT_LOGS.filter((l) => inputLogLoaded(l.mnemonic))
	);
	const mmUnavailableInputLogs = $derived.by(() =>
		AVAILABLE_INPUT_LOGS.filter((l) => !inputLogLoaded(l.mnemonic))
	);

	const mmActiveZoneQc = $derived.by(() => {
		if (!mmActiveScopeZone || !mmSummary?.by_zone) return null;
		return mmSummary.by_zone[mmActiveScopeZone] ?? null;
	});

	const mmPerLogMisfitList = $derived.by(() =>
		mmActiveZoneQc ? mmActiveZoneQc.per_log_misfit : (mmSummary?.per_log_misfit ?? [])
	);

	const mmPerLogMisfitMap = $derived.by(() => {
		const out: Record<
			string,
			{ rms_sigma: number; bias_sigma: number; share_pct: number; sigma: number | null }
		> = {};
		for (const pl of mmPerLogMisfitList) {
			out[pl.log] = pl;
		}
		return out;
	});

	const mmRemediationHints = $derived.by(() => {
		const hints: Array<{ id: string; label: string; apply: () => void }> = [];
		const dtcMisfit = mmPerLogMisfitMap['DTC'];
		const grMisfit = mmPerLogMisfitMap['GR'];
		if (dtcMisfit && dtcMisfit.bias_sigma <= -2.0) {
			if (mmScopeSonicModel !== 'rhg') {
				hints.push({
					id: 'rhg',
					label: `DTC ${fmtNum(dtcMisfit.bias_sigma, 1)}σ → Use RHG sonic`,
					apply: () => setScopeSonicModel('rhg')
				});
			}
			const curSig = mmScopeUncertainties['DTC'] ?? DEFAULT_TOOL_SIGMA['DTC'];
			if (curSig < 6.0) {
				hints.push({
					id: 'relax-dtc',
					label: 'Relax σ_DTC → 8 µs/ft',
					apply: () => setToolSigma('DTC', '8')
				});
			}
		}
		if (
			grMisfit &&
			grMisfit.bias_sigma >= 2.5 &&
			grMisfit.share_pct >= 35 &&
			!mmScopeMinerals.includes('KFELD')
		) {
			hints.push({
				id: 'add-kfeld',
				label: `GR +${fmtNum(grMisfit.bias_sigma, 1)}σ → Add KFELD (≤35%)`,
				apply: () => {
					toggleMineral('KFELD');
					setMineralMaxPct('KFELD', 35);
				}
			});
		}
		const coalPts = mmActiveZoneQc?.coal_flag_rows ?? mmSummary?.coal_flag_rows ?? 0;
		if (coalPts > 0 && !mmScopeGateCoal) {
			hints.push({
				id: 'gate-coal',
				label: `Enable Coal sub-model (${coalPts} pts)`,
				apply: () => setScopeGateCoal(true)
			});
		}
		return hints;
	});

	function collectZeroedUnselectedMineralCurves(): Record<string, number[]> {
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		if (dept.length === 0) return {};

		const lp = workbench.lithoParams;
		let activeMnemonics: Set<string>;
		if (lp.model === 'multi_mineral') {
			const allMins = new Set<string>(lp.minerals);
			for (const zc of Object.values(lp.mmZoneConfigs ?? {})) {
				for (const zm of zc.minerals ?? []) allMins.add(zm);
				if (zc.gateCoalFlag) allMins.add('COAL');
			}
			if (lp.gateCoalFlag) allMins.add('COAL');
			activeMnemonics = new Set(
				Array.from(allMins)
					.map((m) => MINERAL_TO_CURVE_MNEMONIC[m.toUpperCase()])
					.filter(Boolean)
			);
		} else if (lp.model === 'carbonate') {
			activeMnemonics = new Set(['VCALC', 'VDOLO', 'VCLAY']);
		} else if (lp.model === 'ssc') {
			activeMnemonics = new Set(['VSAND', 'VSILT', 'VCLAY']);
		} else {
			activeMnemonics = new Set(['VSAND', 'VCLAY']);
		}
		if (lp.enableCoalFlagging) {
			activeMnemonics.add('VCOAL');
		}
		const addTightMineralMnemonic = (m?: string) => {
			const up = String(m ?? '')
				.trim()
				.toUpperCase();
			if (up === 'AUTO') {
				for (const tc of ['VCALC', 'VDOLO', 'VANHY', 'VANKE', 'VSIDE']) {
					activeMnemonics.add(tc);
				}
				return;
			}
			const col = MINERAL_TO_CURVE_MNEMONIC[up];
			if (col) activeMnemonics.add(col);
		};
		if (lp.enableTightFlagging) {
			addTightMineralMnemonic(lp.tightMineral ?? 'CALCITE');
		}
		if (!lp.bypassManualOverrides) {
			for (const ov of lp.manualOverrides ?? []) {
				if (ov.enabled === false) continue;
				if (ov.coalMode === 'flag') activeMnemonics.add('VCOAL');
				if (ov.tightMode === 'flag') addTightMineralMnemonic(ov.tightMineral ?? 'CALCITE');
			}
		}

		const zeroedUpdates: Record<string, number[]> = {};
		for (const curveName of ALL_LITHOLOGY_CURVES) {
			const existing = wellData.curves[curveName];
			if (!activeMnemonics.has(curveName) && existing) {
				// Preserve NaN on unevaluated/no-log depths instead of writing synthetic 0.0 values
				zeroedUpdates[curveName] = existing.map((v) => (Number.isFinite(v) ? 0 : Number.NaN));
			}
		}
		return zeroedUpdates;
	}

	let lastLithoHeaderSyncGen = -1;
	$effect(() => {
		const gen = wellData.wellLoadGeneration;
		const hdr = wellData.header || {};
		if (gen !== lastLithoHeaderSyncGen && (Object.keys(hdr).length > 0 || wellData.holeSections.length > 0)) {
			lastLithoHeaderSyncGen = gen;
			if (!untrack(() => moduleParams.status['litho-poro']?.matched)) {
				syncHeaderToLithoParams(hdr, workbench.lithoParams);
				seedFiltrateFromSection(deepestSection(wellData.holeSections), workbench.lithoParams);
				markFiltrateProvenance();
			}
		}
	});

	const RXO_FLUID_DENSITY_CANDIDATES = [
		'RXO',
		'RXOZ',
		'MSFL',
		'RXO_EST',
		'RMLL',
		'MLL',
		'MCFL',
		'RS',
		'RSHA',
		'RSHAL',
		'LLS',
		'SFL',
		'RLA1'
	] as const;

	const availableRxoCurves = $derived.by(() =>
		RXO_FLUID_DENSITY_CANDIDATES.filter((c) => {
			const arr = wellData.curves[c];
			return Boolean(
				arr && arr.some((v) => typeof v === 'number' && Number.isFinite(v) && v > 0)
			);
		})
	);
	const autoRxoCurve = $derived(availableRxoCurves[0] ?? null);

	$effect(() => {
		const sel = workbench.lithoParams.fluidDensityRxoCurve;
		if (sel && sel !== 'NONE') {
			const arr = wellData.curves[sel];
			if (!arr || !arr.some((v) => typeof v === 'number' && Number.isFinite(v) && v > 0)) {
				workbench.lithoParams.fluidDensityRxoCurve = '';
			}
		}
	});

	const derivedFiltrateSalinity = $derived.by(() => {
		const r = Number(workbench.lithoParams.fluidDensityRmf);
		if (!Number.isFinite(r) || r <= 0) return null;
		const t = Number(workbench.lithoParams.fluidDensityRmfTempC);
		return salinityFromRmf(r, Number.isFinite(t) ? t : 20);
	});

	const filtratePrimary = $derived(workbench.lithoParams.fluidDensityFiltratePrimary ?? 'rmf');
	const filtrateIssues = $derived(
		filtrateWarnings(
			workbench.lithoParams,
			wellData.holeSections,
			workbench.lithoParams.fluidDensityUseHoleSections
		)
	);
	const effectiveSections = $derived(
		[...wellData.holeSections]
			.sort((a, b) => a.top - b.top)
			.map((s) => effectiveSectionFiltrate(s, workbench.lithoParams))
	);

	type FiltrateProv = 'default' | 'header' | 'section' | 'edited' | 'saved';
	let filtrateProv = $state<{ salinity: FiltrateProv; rmf: FiltrateProv; temp: FiltrateProv }>({
		salinity: 'default',
		rmf: 'default',
		temp: 'default'
	});
	function markFiltrateProvenance() {
		const hdr: Record<string, any> = wellData.header || {};
		const deepest = deepestSection(wellData.holeSections);
		const num = (v: unknown) => typeof v === 'number' && Number.isFinite(v);
		const pick = (secOk: boolean, hdrOk: boolean): FiltrateProv =>
			secOk ? 'section' : hdrOk ? 'header' : 'default';
		filtrateProv = {
			salinity: pick(
				num(deepest?.mud_salinity),
				num(hdr.mud_filtrate_salinity) || (num(hdr.rmf) && hdr.rmf > 0)
			),
			rmf: pick(num(deepest?.rmf) && (deepest?.rmf as number) > 0, num(hdr.rmf) && hdr.rmf > 0),
			temp: pick(num(deepest?.rmf_temp), num(hdr.rmf_temp) || num(hdr.surface_temp))
		};
		applyFiltratePrimaryFromProvenance();
	}
	/** Rmf when known, otherwise salinity (avoids silently using the 0.5 ohm.m default over a real salinity). */
	function applyFiltratePrimaryFromProvenance() {
		workbench.lithoParams.fluidDensityFiltratePrimary =
			filtrateProv.rmf === 'default' && filtrateProv.salinity !== 'default' ? 'salinity' : 'rmf';
	}
	const PROV_LABEL: Record<FiltrateProv, string> = {
		default: 'Default',
		header: 'Header',
		section: 'Section',
		edited: 'Edited',
		saved: 'Saved'
	};
	const PROV_CLASS: Record<FiltrateProv, string> = {
		default: 'bg-slate-100 text-slate-500',
		header: 'bg-sky-100 text-sky-800',
		section: 'bg-emerald-100 text-emerald-800',
		edited: 'bg-amber-100 text-amber-800',
		saved: 'bg-violet-100 text-violet-800'
	};

	// Debounced re-run for filtrate scrubbers: drag/typing fires onchange on every step,
	// so only the last value within the window triggers a solver run. Ctrl/Cmd+Enter
	// (the scrubber's onrun) flushes immediately.
	const FILTRATE_RUN_DEBOUNCE_MS = 600;
	let filtrateRunTimer: ReturnType<typeof setTimeout> | null = null;
	function cancelFiltrateRun() {
		if (filtrateRunTimer) {
			clearTimeout(filtrateRunTimer);
			filtrateRunTimer = null;
		}
	}
	function scheduleFiltrateRun(field?: 'salinity' | 'rmf' | 'temp') {
		if (field) filtrateProv[field] = 'edited';
		cancelFiltrateRun();
		filtrateRunTimer = setTimeout(() => {
			filtrateRunTimer = null;
			executeLithoPoro(false);
		}, FILTRATE_RUN_DEBOUNCE_MS);
	}
	function flushFiltrateRun() {
		cancelFiltrateRun();
		executeLithoPoro(false);
	}
	$effect(() => cancelFiltrateRun);

	// Debounced re-run for HC correction / Dynamic P-T scrubbers so drag/typing updates live.
	const HC_RUN_DEBOUNCE_MS = 600;
	let hcRunTimer: ReturnType<typeof setTimeout> | null = null;
	function cancelHcRun() {
		if (hcRunTimer) {
			clearTimeout(hcRunTimer);
			hcRunTimer = null;
		}
	}
	function scheduleHcRun() {
		cancelHcRun();
		hcRunTimer = setTimeout(() => {
			hcRunTimer = null;
			executeLithoPoro(false);
		}, HC_RUN_DEBOUNCE_MS);
	}
	function flushHcRun() {
		cancelHcRun();
		executeLithoPoro(false);
	}
	$effect(() => cancelHcRun);

	// Saved parameter snapshots restore the filtrate values verbatim: label them as such.
	$effect(() => {
		if (moduleParams.status['litho-poro']?.matched) {
			untrack(() => {
				filtrateProv = { salinity: 'saved', rmf: 'saved', temp: 'saved' };
			});
		}
	});

	// Refresh provenance when the well header is saved (not on well load, which is handled above).
	let lastHdrSig = '';
	let lastHdrGen = -1;
	$effect(() => {
		const gen = wellData.wellLoadGeneration;
		const h: Record<string, any> = wellData.header || {};
		const sig = JSON.stringify([
			h.mud_type,
			h.rmf,
			h.rmf_temp,
			h.surface_temp,
			h.mud_filtrate_salinity,
			h.mud_filtrate_density
		]);
		untrack(() => {
			if (gen !== lastHdrGen) {
				lastHdrGen = gen;
				lastHdrSig = sig;
				return;
			}
			if (sig === lastHdrSig) return;
			lastHdrSig = sig;
			// saveWellHeader has already pushed the header into lithoParams; reflect that origin.
			const lp = workbench.lithoParams;
			const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
			const next = { ...filtrateProv };
			if (num(h.rmf) && h.rmf > 0 && lp.fluidDensityRmf === h.rmf) next.rmf = 'header';
			const hdrTemp = h.rmf_temp ?? h.surface_temp;
			if (num(hdrTemp) && hdrTemp > 0 && lp.fluidDensityRmfTempC === hdrTemp) next.temp = 'header';
			if (
				(num(h.mud_filtrate_salinity) && lp.fluidDensitySalinityPpm === h.mud_filtrate_salinity) ||
				(!num(h.mud_filtrate_salinity) && num(h.rmf) && h.rmf > 0 && next.rmf === 'header')
			) {
				next.salinity = 'header';
			}
			const changed =
				next.rmf !== filtrateProv.rmf ||
				next.temp !== filtrateProv.temp ||
				next.salinity !== filtrateProv.salinity;
			if (!changed) return;
			filtrateProv = next;
			applyFiltratePrimaryFromProvenance();
			if (lp.fluidDensityMode !== 'static') scheduleFiltrateRun();
		});
	});

	/** Previous manual values, so the Manual Override seed can be undone. */
	let filtrateUndo = $state<null | {
		mudType: 'WBM' | 'OBM' | 'SBM';
		salinity: number;
		rmf: number;
		temp: number;
		obmBase: number;
		prov: { salinity: FiltrateProv; rmf: FiltrateProv; temp: FiltrateProv };
	}>(null);
	function enterManualOverride() {
		const lp = workbench.lithoParams;
		const isManual = (p: FiltrateProv) => p === 'edited' || p === 'saved';
		const hasEdits =
			isManual(filtrateProv.salinity) || isManual(filtrateProv.rmf) || isManual(filtrateProv.temp);
		// Manual edits are never overwritten. Otherwise seed from the deepest section,
		// keeping a snapshot so the seed can be undone.
		filtrateUndo = null;
		if (!hasEdits && deepestSection(wellData.holeSections)) {
			filtrateUndo = {
				mudType: lp.fluidDensityMudType,
				salinity: lp.fluidDensitySalinityPpm,
				rmf: lp.fluidDensityRmf,
				temp: lp.fluidDensityRmfTempC,
				obmBase: lp.fluidDensityObmBase,
				prov: { ...filtrateProv }
			};
			seedFiltrateFromSection(deepestSection(wellData.holeSections), lp);
			markFiltrateProvenance();
		}
		lp.fluidDensityUseHoleSections = false;
		executeLithoPoro(false);
	}
	function undoManualOverride() {
		const u = filtrateUndo;
		if (!u) return;
		const lp = workbench.lithoParams;
		lp.fluidDensityMudType = u.mudType;
		lp.fluidDensitySalinityPpm = u.salinity;
		lp.fluidDensityRmf = u.rmf;
		lp.fluidDensityRmfTempC = u.temp;
		lp.fluidDensityObmBase = u.obmBase;
		filtrateProv = { ...u.prov };
		filtrateUndo = null;
		executeLithoPoro(false);
	}
	function reseedFromSection() {
		seedFiltrateFromSection(deepestSection(wellData.holeSections), workbench.lithoParams);
		markFiltrateProvenance();
		executeLithoPoro(false);
	}

	let lithoPoroRunId = 0;
	let lithoPoroAbortCtrl: AbortController | null = null;

	$effect(() => {
		return () => {
			lithoPoroAbortCtrl?.abort();
		};
	});

	async function executeLithoPoro(persist: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		const selectionMode = selectionIndices !== null;
		const runId = ++lithoPoroRunId;
		lithoPoroAbortCtrl?.abort();
		const abortCtrl = new AbortController();
		lithoPoroAbortCtrl = abortCtrl;
		const signal = abortCtrl.signal;

		// Coalesce rapid non-persisted checkbox/select changes before firing backend POSTs.
		if (!persist) {
			await new Promise<void>((resolve) => {
				const timer = setTimeout(resolve, 180);
				signal.addEventListener(
					'abort',
					() => {
						clearTimeout(timer);
						resolve();
					},
					{ once: true }
				);
			});
			if (runId !== lithoPoroRunId || signal.aborted) return;
		}

		const wellGeneration = wellData.wellLoadGeneration;
		wellData.porosityComparison = null;
		wellData.porosityComparisonError = null;
		wellData.isCalculating = true;
		wellData.lastError = null;
		const lp = workbench.lithoParams;
		if (lp.logCorrectionMode === 'den') {
			// Migrate legacy 'den' logCorrectionMode cleanly into Badhole RHOB Reconstruction
			lp.logCorrectionMode = 'none';
		}
		if ((lp.badholeTreatment as string) === 'vsh_gr' || (lp.badholeTreatment as string) === 'gr') {
			lp.badholeTreatment = 'reconstruct';
		}
		const useCorrected = lp.logCorrectionMode === 'hc';
		lp.enableHcCorrection = useCorrected;
		lp.useHcCorrected = useCorrected;

		const batchedCurves: Record<string, any> = collectZeroedUnselectedMineralCurves();
		const batchedStats: Record<string, any> = {};

		const filterArgs = {
			min_depth: workbench.depthFilter?.min ?? null,
			max_depth: workbench.depthFilter?.max ?? null,
			zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
			...workbench.qcInputFlags,
			save: persist && !selectionMode
		};

		const activeOverrides = lp.bypassManualOverrides
			? []
			: (lp.manualOverrides ?? []).filter((o) => o.enabled !== false);

		const coalArgs = {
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
			enable_tight_flagging: lp.enableTightFlagging ?? false,
			tight_mineral: lp.tightMineral ?? 'CALCITE',
			tight_litho_mode: lp.tightLithoMode ?? 'replace_matrix',
			tight_cement_fraction: lp.tightCementFraction ?? 0.35,
			tight_cement_max_fraction: lp.tightCementMaxFraction ?? 0.45,
			tight_rhob_min: lp.tightRhobMin ?? 2.66,
			tight_nphi_max: lp.tightNphiMax ?? 0.1,
			tight_rhomaa_min: lp.tightRhomaaMin ?? 2.68,
			tight_exclude_badhole: lp.tightExcludeBadhole ?? true,
			tight_gr_max: lp.tightUseGrGuard ? (lp.tightGrMax ?? 75) : null,
			tight_gr_shale_nphi_min:
				lp.tightUseGrGuard && lp.tightUseGrShaleNphi ? (lp.tightGrShaleNphiMin ?? 0.12) : null,
			tight_pef_min: lp.tightUsePefGuard ? (lp.tightPefMin ?? 2.6) : null,
			tight_rt_min: lp.tightUseRtGuard ? (lp.tightRtMin ?? 5.0) : null,
			tight_dtc_max:
				lp.tightUseDtcGuard || lp.tightSonicCandidate ? (lp.tightDtcMax ?? 62) : null,
			tight_sonic_candidate: lp.tightSonicCandidate ?? false,
			tight_rhob_sonic_min: lp.tightRhobSonicMin ?? 2.52,
			tight_bridge_gap: Math.round(lp.tightBridgeGap ?? 1),
			tight_force_zero_phi: lp.tightForceZeroPhi ?? false,
			tight_sonic_poro_cap: lp.tightSonicPoroCap ?? false,
			badhole_treatment: lp.badholeTreatment,
			badhole_rhob_method: workbench.badholeRhobParams.method,
			badhole_rhob_include_nphi:
				(workbench.badholeRhobParams.nphiScope ?? 'severe_only') === 'rhob_only'
					? workbench.badholeRhobParams.includeNphi
					: false,
			badhole_nphi_scope: workbench.badholeRhobParams.nphiScope ?? 'severe_only',
			badhole_nphi_method: workbench.badholeRhobParams.nphiMethod ?? null,
			badhole_nphi_dcali_threshold: workbench.badholeRhobParams.nphiDcaliThreshold ?? 3.5,
			badhole_nphi_max_threshold: workbench.badholeRhobParams.nphiMaxThreshold ?? 0.45,
			badhole_use_env_corr_in_mild: workbench.badholeRhobParams.useEnvCorrInMild ?? true,
			badhole_splice_mode: workbench.badholeRhobParams.spliceMode ?? 'anchored_taper',
			badhole_taper_depth_ft: Number(workbench.badholeRhobParams.taperDepthFt ?? 3.0),
			badhole_infill_missing_nd: Boolean(workbench.badholeRhobParams.infillMissingNd ?? true),
			badhole_nphi_coupling: workbench.badholeRhobParams.nphiCoupling ?? 'physics_prior',
			badhole_exclude_hc_from_calibration: Boolean(
				workbench.badholeRhobParams.excludeHcFromCalibration ?? false
			),
			badhole_exclude_rt_in_hc: workbench.badholeRhobParams.excludeRtInHc ?? 'auto',
			badhole_fit_by_zone: Boolean(workbench.badholeRhobParams.fitByZone ?? false),
			use_imputed_logs: Boolean(lp.useImputedLogs ?? false),
			use_qaqc_rhob_recon: Boolean(lp.badholeRhobUseQaqc ?? true),
			manual_overrides: activeOverrides
		};
		const gammaArgs = gammaParameters(lp);
		const carbArgs = carbonateParameters(lp);
		const activeMin1Point: [number, number] =
			lp.model === 'carbonate'
				? lp.carbonateModel === 'single' && lp.carbonateType === 'dolostone'
					? [lp.dryDoloNphi, lp.dryDoloRhob]
					: [lp.dryCalcNphi, lp.dryCalcRhob]
				: [lp.drySandNphi, lp.drySandRhob];

		const resolveHcFiltrate = () => {
			const deepestHs = deepestSection(wellData.holeSections);
			const rawMud = (
				deepestHs?.mud_type ??
				wellData.header?.mud_type ??
				workbench.envCorrParams.mudType ??
				'WBM'
			)
				.toString()
				.toUpperCase();
			const mudType = rawMud === 'OBM' || rawMud === 'SBM' ? rawMud : 'WBM';
			const filtSal =
				deepestHs?.mud_salinity ??
				wellData.header?.mud_filtrate_salinity ??
				(mudType === 'WBM' ? workbench.envCorrParams.salinityPpm : 0);
			const salNum =
				filtSal != null && Number.isFinite(Number(filtSal)) ? Math.max(0, Number(filtSal)) : 0;
			const explicitDen = deepestHs?.filtrate_density ?? wellData.header?.mud_filtrate_density;
			const filtDen =
				explicitDen != null && Number.isFinite(Number(explicitDen))
					? Number(explicitDen)
					: mudType !== 'WBM'
						? 0.82
						: Math.max(lp.rhoWater, 1.0 + 0.73 * (salNum / 1_000_000));
			return {
				mudType: mudType as 'WBM' | 'OBM' | 'SBM',
				filtDen: Number.isFinite(filtDen) ? Number(filtDen.toFixed(4)) : null,
				filtSal: filtSal != null && Number.isFinite(Number(filtSal)) ? Number(filtSal) : null
			};
		};

		try {
			// 1. Optional Hydrocarbon Correction (independent of Badhole RHOB Reconstruction)
			if (lp.logCorrectionMode === 'hc') {
				const filt = resolveHcFiltrate();
				const hcData = await postJson<any>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/hc_correction`,
					{
						dry_sand_point: activeMin1Point,
						dry_silt_point: [lp.drySiltNphi, lp.drySiltRhob],
						dry_clay_point: [lp.dryClayNphi, lp.dryClayRhob],
						water_point: [lp.fluidNphi, lp.fluidRhob],
						model: lp.model,
						rho_water: lp.rhoWater,
						rho_hc: lp.rhoHc,
						hi_hc_override: lp.hcHiAuto === false ? lp.hiHc : null,
						hc_fluid_type: lp.hcFluidType ?? 'auto',
						mode: lp.hcFluidMode,
						use_apparent_elec_density: lp.hcUseApparentDensity,
						use_filtrate_in_crossplot: lp.hcUseFiltrateInCrossplot ?? true,
						allow_md_as_tvd: lp.hcAssumeVerticalMd ?? true,
						use_fluid_systems: lp.hcUseFluidSystems ?? true,
						correction_method: lp.hcCorrectionMethod,
						mud_type: filt.mudType,
						mud_filtrate_density: filt.filtDen,
						mud_filtrate_salinity: filt.filtSal,
						shale_cutoff: lp.hcShaleCutoff ?? 0.5,
						max_shc: lp.hcMaxShc ?? 0.85,
						use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
						fluid_density: fluidDensityParameters(lp, workbench.saturationParams),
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
						flag_mode: lp.hcFlagMode ?? 'strict',
						target_mode: 'bulk',
						vsh_tol: lp.hcVshTol ?? 0.05,
						gr_clean: lp.gammaSource === 'gr' ? lp.grClean : lp.gammaClean,
						gr_clay: lp.gammaSource === 'gr' ? lp.grClay : lp.gammaShale,
						...gammaArgs,
						...coalArgs,
						...filterArgs
					},
					{ signal }
				);
				if (runId !== lithoPoroRunId || signal.aborted) return;
				if (hcData) {
					if (hcData.data) Object.assign(batchedCurves, hcData.data);
					if (hcData.stats) Object.assign(batchedStats, hcData.stats);
					if ((hcData as any).hc_summary) {
						hcSummary = (hcData as any).hc_summary;
					}
					if ((hcData as any).provenance) {
						wellData.setModuleProvenance('hc_correction', (hcData as any).provenance);
					}
					if (lp.hcCorrectionMethod === 'crossplot' && wellData.curves['SHC_INV']) {
						const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
						if (dept.length > 0) {
							batchedCurves['SHC_INV'] = new Array(dept.length).fill(null);
						}
					}
				}
			} else {
				hcSummary = null;
				const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
				if (dept.length > 0 && wellData.curves['HC_FLAG']) {
					batchedCurves['HC_FLAG'] = new Array(dept.length).fill(0);
				}
			}

			// 2. Lithology Estimation
			const { data: lithData, error: lithErr } = await api.POST(
				'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/lithology',
				{
					signal,
					params: {
						path: { project_id: workbench.projectId, well_name: workbench.wellId }
					},
					body: {
						model: lp.model,
						use_hc_corrected: useCorrected,
						use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
						dry_sand_point: [lp.drySandNphi, lp.drySandRhob],
						dry_silt_point: [lp.drySiltNphi, lp.drySiltRhob],
						dry_clay_point: [lp.dryClayNphi, lp.dryClayRhob],
						fluid_point: [lp.fluidNphi, lp.fluidRhob],
						silt_line_angle: lp.siltLineAngle,
						gr_clean: lp.grClean,
						gr_clay: lp.grClay,
						minerals: lp.minerals,
						mineral_preset:
							lp.model === 'multi_mineral' ? (lp.mineralPreset ?? 'standard') : 'standard',
						input_logs: lp.model === 'multi_mineral' ? lp.inputLogs : undefined,
						phi_max: lp.model === 'multi_mineral' ? lp.phiMax : undefined,
						linearize_pef: lp.model === 'multi_mineral' ? lp.linearizePef : undefined,
						mineral_bounds:
							lp.model === 'multi_mineral' && Object.keys(lp.mineralBounds ?? {}).length > 0
								? lp.mineralBounds
								: undefined,
						mineral_gates:
							lp.model === 'multi_mineral' && Object.keys(lp.mineralGates ?? {}).length > 0
								? lp.mineralGates
								: undefined,
						mineral_endpoints:
							lp.model === 'multi_mineral' && Object.keys(lp.mineralEndpoints ?? {}).length > 0
								? lp.mineralEndpoints
								: undefined,
						tool_uncertainties:
							lp.model === 'multi_mineral' && Object.keys(lp.toolUncertainties ?? {}).length > 0
								? lp.toolUncertainties
								: undefined,
						sonic_model: lp.model === 'multi_mineral' ? (lp.sonicModel ?? 'wyllie') : undefined,
						gate_coal_flag: lp.model === 'multi_mineral' ? Boolean(lp.gateCoalFlag) : undefined,
						gate_tight_flag: lp.model === 'multi_mineral' ? Boolean(lp.gateTightFlag) : undefined,
						zone_configs:
							lp.model === 'multi_mineral' && Object.keys(lp.mmZoneConfigs ?? {}).length > 0
								? Object.fromEntries(
										Object.entries(lp.mmZoneConfigs).map(([zName, zc]) => [
											zName,
											{
												minerals: zc.minerals,
												mineral_bounds:
													zc.mineralBounds && Object.keys(zc.mineralBounds).length > 0
														? zc.mineralBounds
														: undefined,
												mineral_gates:
													zc.mineralGates && Object.keys(zc.mineralGates).length > 0
														? zc.mineralGates
														: undefined,
												mineral_endpoints:
													zc.mineralEndpoints && Object.keys(zc.mineralEndpoints).length > 0
														? zc.mineralEndpoints
														: undefined,
												input_logs:
													zc.inputLogs && zc.inputLogs.length > 0 ? zc.inputLogs : undefined,
												tool_uncertainties:
													zc.toolUncertainties && Object.keys(zc.toolUncertainties).length > 0
														? zc.toolUncertainties
														: undefined,
												sonic_model: zc.sonicModel,
												phi_max: zc.phiMax,
												gate_coal_flag: zc.gateCoalFlag,
												gate_tight_flag: zc.gateTightFlag
											}
										])
									)
								: undefined,
						porosity_method: lp.porosityMethod,
						...carbArgs,
						...gammaArgs,
						...coalArgs,
						...filterArgs
					} as any
				}
			);
			if (runId !== lithoPoroRunId) return;
			if (lithErr) throw new Error(String((lithErr as any)?.detail ?? 'Lithology failed'));
			if (lithData) {
				if (lithData.data) Object.assign(batchedCurves, lithData.data);
				if (lithData.stats) Object.assign(batchedStats, lithData.stats);
				if (lp.model === 'multi_mineral') {
					if ((lithData as any).multi_mineral_summary) {
						mmSummary = (lithData as any).multi_mineral_summary;
					} else if (lithData.stats?.['CHI2_ERROR']) {
						mmSummary = {
							chi2_mean: lithData.stats['CHI2_ERROR'].mean,
							chi2_p50: lithData.stats['CHI2_ERROR'].p50,
							avg_error_mean: lithData.stats['AVG_ERROR']?.mean,
							success_rate:
								lithData.stats['OPTIMIZER_SUCCESS']?.mean != null
									? lithData.stats['OPTIMIZER_SUCCESS'].mean * 100
									: null
						};
					}
				} else {
					mmSummary = null;
				}
				if (lp.model === 'carbonate') {
					carbSummary = (lithData as any).carbonate_summary ?? null;
				} else {
					carbSummary = null;
				}
				badholeRhobSummary = (lithData as any).badhole_rhob_summary ?? null;
				badholeNphiSummary = (lithData as any).badhole_nphi_summary ?? null;
				badholeNdSummary = (lithData as any).badhole_nd_summary ?? null;
				coalSummary = (lithData as any).coal_summary ?? null;
				if ((lithData as any).provenance) {
					wellData.setModuleProvenance('lithology', (lithData as any).provenance);
				}
				tightSummary = (lithData as any).tight_summary ?? null;
				if (badholeRhobSummary) {
					workbench.badholeRhobLastMeta = {
						wellId: workbench.wellId,
						methodUsed: badholeRhobSummary.method_used ?? workbench.badholeRhobParams.method,
						predictorsUsed: Array.isArray(badholeRhobSummary.predictors_used)
							? badholeRhobSummary.predictors_used
							: [],
						source: badholeRhobSummary.source ?? 'reconstructed',
						nphiMethodUsed: badholeNphiSummary?.method_used,
						nphiPredictorsUsed: Array.isArray(badholeNphiSummary?.predictors_used)
							? badholeNphiSummary!.predictors_used
							: [],
						nphiScope: (workbench.badholeRhobParams.nphiScope ?? 'severe_only') as any,
						jointMultivariate: Boolean(badholeNdSummary?.joint_multivariate)
					};
				}
			}

			// 3. Porosity Estimation
			const { data: poroData, error: poroErr } = await api.POST(
				'/quick_pp/workspace/projects/{project_id}/wells/{well_name}/porosity',
				{
					signal,
					params: {
						path: { project_id: workbench.projectId, well_name: workbench.wellId }
					},
					body: {
						method: lp.porosityMethod,
						phit_source: lp.model === 'multi_mineral' ? lp.phitSource : 'method',
						sonic_fluid_dt: lp.sonicFluidDt,
						lithology_model: lp.model,
						use_hc_corrected: useCorrected,
						use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
						dry_sand_point: [lp.drySandNphi, lp.drySandRhob],
						dry_silt_point: [lp.drySiltNphi, lp.drySiltRhob],
						dry_clay_point: [lp.dryClayNphi, lp.dryClayRhob],
						fluid_point: [lp.fluidNphi, lp.fluidRhob],
						fluid_density: fluidDensityParameters(lp, workbench.saturationParams),
						silt_line_angle: lp.siltLineAngle,
						gr_clean: lp.grClean,
						gr_clay: lp.grClay,
						grain_density_correlation: grainDensityCorrelationBody(),
						apply_kerogen_correction: lp.applyKerogenCorrection ?? true,
						...carbArgs,
						...gammaArgs,
						...coalArgs,
						...filterArgs
					} as any
				}
			);
			if (runId !== lithoPoroRunId) return;
			if (poroErr) throw new Error(String((poroErr as any)?.detail ?? 'Porosity failed'));
			if (poroData) {
				if (poroData.data) Object.assign(batchedCurves, poroData.data);
				if (poroData.stats) Object.assign(batchedStats, poroData.stats);
				wellData.poroCoreMetrics = poroData.core_metrics;
				if ((poroData as any).provenance) {
					wellData.setModuleProvenance('porosity', (poroData as any).provenance);
					wellData.setModuleProvenance('litho-poro', (poroData as any).provenance);
				}
				porosityFrameMeta = (poroData as any).porosity_frame_meta ?? null;
				wellData.poroGrainDensityProvenance =
					(poroData as any).grain_density_correlation ?? null;
				vugSummary = lp.model === 'carbonate' ? ((poroData as any).vug_summary ?? null) : null;
				if ((poroData as any).badhole_rhob_summary) {
					badholeRhobSummary = (poroData as any).badhole_rhob_summary;
					if ((poroData as any).badhole_nphi_summary) {
						badholeNphiSummary = (poroData as any).badhole_nphi_summary;
					}
					if ((poroData as any).badhole_nd_summary) {
						badholeNdSummary = (poroData as any).badhole_nd_summary;
					}
					workbench.badholeRhobLastMeta = {
						wellId: workbench.wellId,
						methodUsed: badholeRhobSummary?.method_used ?? workbench.badholeRhobParams.method,
						predictorsUsed: Array.isArray(badholeRhobSummary?.predictors_used)
							? badholeRhobSummary!.predictors_used
							: [],
						source: badholeRhobSummary?.source ?? 'reconstructed',
						nphiMethodUsed: badholeNphiSummary?.method_used,
						nphiPredictorsUsed: Array.isArray(badholeNphiSummary?.predictors_used)
							? badholeNphiSummary!.predictors_used
							: [],
						nphiScope: (workbench.badholeRhobParams.nphiScope ?? 'severe_only') as any,
						jointMultivariate: Boolean(badholeNdSummary?.joint_multivariate)
					};
				}
			}

			// 4. Optional Thomas-Stieber Laminated Shaly-Sand (clastic only; batched into same single merge)
			if (workbench.tsParams.enabled && lp.model !== 'carbonate') {
				const ts = workbench.tsParams;
				const selectedTsDepths = getSelectedCalculationDepths(selectionIndices);
				const clientOverrides = buildThomasStieberClientOverrides(batchedCurves);
				const zonePayload = buildThomasStieberZonePayload();
				const tsRes = await postJson<any>(
					`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/thomas_stieber`,
					{
						use_hc_corrected: lp.enableHcCorrection,
						use_existing_phit_vsh: true,
						vsh_source: ts.vshSource,
						vclay_shale_endpoint: ts.vshSource === 'vclay_norm' ? ts.vclayShaleEndpoint : null,
						dry_sand_poro: ts.drySandPoro,
						dry_shale_poro: ts.dryShalePoro,
						dry_sand_point: [lp.drySandNphi, lp.drySandRhob],
						dry_clay_point: [lp.dryClayNphi, lp.dryClayRhob],
						fluid_point: [lp.fluidNphi, lp.fluidRhob],
						rsand: ts.rsand,
						rv_shale: ts.rvShale,
						rh_shale: ts.rhShale,
						theta: ts.theta,
						exclude_coal_badhole: ts.excludeCoalBadhole,
						use_triaxial_rt: ts.useTriaxialRt,
						depths: selectedTsDepths,
						zone_params: zonePayload,
						...clientOverrides,
						use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
						...filterArgs
					},
					{ signal }
				);
				if (runId !== lithoPoroRunId || signal.aborted) return;
				if (tsRes?.data) Object.assign(batchedCurves, tsRes.data);
				if (tsRes?.stats) Object.assign(batchedStats, tsRes.stats);
				if (tsRes?.summary) tsSummary = tsRes.summary;
			}

			// Apply all computed curves from Steps 1–4 in a single atomic reactive update
			if (Object.keys(batchedCurves).length > 0) {
				const modifiedIdx = wellData.mergeComputedCurves(
					batchedCurves,
					batchedStats,
					selectionIndices
				);
				wellData.markModuleComputed('litho-poro', batchedCurves, modifiedIdx);
			}

			if (!selectionMode) {
				try {
					const comparison = await calculateMethodComparison('porosity');
					if (runId !== lithoPoroRunId || wellGeneration !== wellData.wellLoadGeneration) return;
					wellData.porosityComparison = comparison.data;
					wellData.porosityComparisonKey = comparison.key;
				} catch (e: unknown) {
					if (runId !== lithoPoroRunId || wellGeneration !== wellData.wellLoadGeneration) return;
					wellData.porosityComparisonError = `Porosity comparison failed: ${e instanceof Error ? e.message : String(e)}`;
					wellData.lastError = wellData.porosityComparisonError;
				}
			}

			if (persist) {
				if (selectionMode) {
					await wellData.saveModuleComputed('litho-poro', 'Litho & Poro Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Litho & Poro Saved ✓';
					void wellData.refreshStaleCurves();
					void wellData.refreshCalcRunHistory();
				}
			}
		} catch (e: any) {
			if (runId !== lithoPoroRunId || signal.aborted || e?.name === 'AbortError') return;
			if (Object.keys(batchedCurves).length > 0) {
				const modifiedIdx = wellData.mergeComputedCurves(
					batchedCurves,
					batchedStats,
					selectionIndices
				);
				wellData.markModuleComputed('litho-poro', batchedCurves, modifiedIdx);
			}
			wellData.lastError = e?.message || 'Lithology/Porosity error';
		} finally {
			if (runId === lithoPoroRunId) {
				wellData.isCalculating = false;
			}
		}
	}

	function getSelectedCalculationDepths(selectionIndices: Set<number> | null): number[] | null {
		if (!selectionIndices || selectionIndices.size === 0) return null;
		const deptArr = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		const out: number[] = [];
		for (const idx of selectionIndices) {
			const d = deptArr[idx];
			if (typeof d === 'number' && Number.isFinite(d)) out.push(d);
		}
		return out.length > 0 ? out : null;
	}

	let tsBrushedIndices = $derived(wellData.getBrushedCalculationIndices());
	let tsTriaxialInfo = $derived(detectTriaxialCurves(wellData.curves));
	let tsAvailableZones = $derived(
		listWellZonesForTs(wellData.curves, wellData.tops, wellData.visibleIndices)
	);
	let tsActiveZone = $derived.by(() => {
		const az = workbench.tsParams.activeZone;
		if (az && tsAvailableZones.includes(az)) return az;
		return tsAvailableZones[0] ?? null;
	});
	let tsActiveZoneEntry = $derived.by((): ThomasStieberZoneEntry | null => {
		if (!tsActiveZone) return null;
		return workbench.tsParams.zoneParams[tsActiveZone] ?? null;
	});
	let hasTsCurvesPresent = $derived(
		THOMAS_STIEBER_CURVE_MNEMONICS.some((c) =>
			Boolean(wellData.curves[c]?.some((v) => typeof v === 'number' && Number.isFinite(v)))
		)
	);

	function ensureTsZoneParamsPopulated(runAutoPick: boolean = false) {
		const ts = workbench.tsParams;
		if (tsAvailableZones.length === 0) return;
		if (runAutoPick || Object.keys(ts.zoneParams).length === 0) {
			const picked = autoPickAllZonesThomasStieber(
				wellData.curves,
				wellData.tops,
				wellData.survey as Array<Record<string, unknown>>,
				wellData.visibleIndices,
				ts.zoneParams,
				{
					drySandPoro: ts.drySandPoro,
					dryShalePoro: ts.dryShalePoro,
					rsand: ts.rsand,
					rvShale: ts.rvShale,
					rhShale: ts.rhShale,
					theta: ts.theta,
					excludeTightBadhole: ts.excludeCoalBadhole,
					vshSource: ts.vshSource,
					vclayShaleEndpoint: ts.vclayShaleEndpoint
				}
			);
			ts.zoneParams = { ...ts.zoneParams, ...picked };
		} else {
			const next = { ...ts.zoneParams };
			let changed = false;
			for (const z of tsAvailableZones) {
				if (!next[z]) {
					next[z] = {
						enabled: true,
						drySandPoro: ts.drySandPoro,
						dryShalePoro: ts.dryShalePoro,
						rsand: ts.rsand,
						rvShale: ts.rvShale,
						rhShale: ts.rhShale,
						theta: ts.theta
					};
					changed = true;
				}
			}
			if (changed) ts.zoneParams = next;
		}
		if (!ts.activeZone || !tsAvailableZones.includes(ts.activeZone)) {
			ts.activeZone = tsAvailableZones[0] ?? null;
		}
	}

	function setTsMode(nextMode: 'single' | 'by_zone') {
		workbench.tsParams.mode = nextMode;
		if (nextMode === 'by_zone') {
			ensureTsZoneParamsPopulated(Object.keys(workbench.tsParams.zoneParams).length === 0);
		}
	}

	function updateTsZoneField<K extends keyof ThomasStieberZoneEntry>(
		zoneName: string,
		field: K,
		value: ThomasStieberZoneEntry[K],
		reRun: boolean = false
	) {
		const ts = workbench.tsParams;
		const prev = ts.zoneParams[zoneName] ?? {
			enabled: true,
			drySandPoro: ts.drySandPoro,
			dryShalePoro: ts.dryShalePoro,
			rsand: ts.rsand,
			rvShale: ts.rvShale,
			rhShale: ts.rhShale,
			theta: ts.theta
		};
		const updated: ThomasStieberZoneEntry = { ...prev, [field]: value };
		if (field === 'drySandPoro') {
			updated.sandInherited = false;
			if (updated.dryShalePoro > updated.drySandPoro - 0.04) {
				updated.dryShalePoro = Number(Math.max(0.02, updated.drySandPoro - 0.04).toFixed(3));
			}
		} else if (field === 'dryShalePoro') {
			updated.shaleInherited = false;
		} else if (field === 'rhShale') {
			updated.rhInherited = false;
		}
		ts.zoneParams = { ...ts.zoneParams, [zoneName]: updated };
		if (reRun && ts.enabled) {
			void executeThomasStieber(false);
		}
	}

	function autoPickThomasStieberEndpoints() {
		const ts = workbench.tsParams;
		if (ts.mode === 'by_zone' && tsAvailableZones.length > 0) {
			ensureTsZoneParamsPopulated(true);
			if (ts.enabled) void executeThomasStieber(false);
			return;
		}
		const targetIdx =
			tsBrushedIndices && tsBrushedIndices.size > 0
				? Array.from(tsBrushedIndices)
				: wellData.visibleIndices;
		if (targetIdx.length === 0) {
			wellData.lastError = 'No depth rows available to auto-pick Thomas-Stieber endpoints.';
			return;
		}
		const pick = autoPickThomasStieberForIndices(
			wellData.curves,
			wellData.survey as Array<Record<string, unknown>>,
			targetIdx,
			{
				excludeTightBadhole: ts.excludeCoalBadhole,
				currentRvShale: ts.rvShale,
				vshSource: ts.vshSource,
				vclayShaleEndpoint: ts.vclayShaleEndpoint,
				minSamples: 3
			}
		);
		if (pick.drySandPoro !== null) ts.drySandPoro = pick.drySandPoro;
		if (pick.dryShalePoro !== null) ts.dryShalePoro = pick.dryShalePoro;
		if (pick.rhShale !== null) ts.rhShale = pick.rhShale;
		if (pick.rvShale !== null) ts.rvShale = pick.rvShale;
		if (pick.theta !== null) ts.theta = pick.theta;
		if (ts.enabled) {
			void executeThomasStieber(false);
		}
	}

	function autoPickSingleTsZone(zoneName: string) {
		const ts = workbench.tsParams;
		const rowZones = resolveRowZoneNames(wellData.curves, wellData.tops);
		const zIndices = wellData.visibleIndices.filter((i) => rowZones[i] === zoneName);
		if (zIndices.length === 0) return;

		const globalPick = autoPickThomasStieberForIndices(
			wellData.curves,
			wellData.survey as Array<Record<string, unknown>>,
			wellData.visibleIndices,
			{
				excludeTightBadhole: ts.excludeCoalBadhole,
				currentRvShale: ts.rvShale,
				vshSource: ts.vshSource,
				vclayShaleEndpoint: ts.vclayShaleEndpoint,
				minSamples: 3
			}
		);
		const prev = ts.zoneParams[zoneName];
		const pick = autoPickThomasStieberForIndices(
			wellData.curves,
			wellData.survey as Array<Record<string, unknown>>,
			zIndices,
			{
				excludeTightBadhole: ts.excludeCoalBadhole,
				currentRvShale: prev?.rvShale ?? ts.rvShale,
				vshSource: ts.vshSource,
				vclayShaleEndpoint: ts.vclayShaleEndpoint,
				fallback: {
					drySandPoro: globalPick.drySandPoro ?? ts.drySandPoro,
					dryShalePoro: globalPick.dryShalePoro ?? ts.dryShalePoro,
					rhShale: globalPick.rhShale ?? ts.rhShale,
					theta: globalPick.theta ?? ts.theta
				},
				minSamples: 5
			}
		);
		const sandP = pick.drySandPoro ?? prev?.drySandPoro ?? ts.drySandPoro;
		const shaleP = Math.min(
			pick.dryShalePoro ?? prev?.dryShalePoro ?? ts.dryShalePoro,
			Math.max(0.02, Number((sandP - 0.04).toFixed(3)))
		);
		ts.zoneParams = {
			...ts.zoneParams,
			[zoneName]: {
				enabled: prev?.enabled ?? true,
				drySandPoro: sandP,
				dryShalePoro: shaleP,
				rsand: prev?.rsand ?? ts.rsand,
				rvShale: pick.rvShale ?? prev?.rvShale ?? ts.rvShale,
				rhShale: pick.rhShale ?? prev?.rhShale ?? ts.rhShale,
				theta: pick.theta ?? prev?.theta ?? ts.theta,
				sandInherited: pick.sandInherited,
				shaleInherited: pick.shaleInherited,
				rhInherited: pick.rhInherited
			}
		};
		if (ts.enabled) void executeThomasStieber(false);
	}

	function buildThomasStieberZonePayload() {
		const ts = workbench.tsParams;
		if (ts.mode !== 'by_zone' || tsAvailableZones.length === 0) return null;
		const out: Record<string, Record<string, unknown>> = {};
		for (const z of tsAvailableZones) {
			const e = ts.zoneParams[z] ?? {
				enabled: true,
				drySandPoro: ts.drySandPoro,
				dryShalePoro: ts.dryShalePoro,
				rsand: ts.rsand,
				rvShale: ts.rvShale,
				rhShale: ts.rhShale,
				theta: ts.theta
			};
			out[z] = {
				enabled: Boolean(e.enabled),
				dry_sand_poro: e.drySandPoro,
				dry_shale_poro: e.dryShalePoro,
				rsand: e.rsand,
				rv_shale: e.rvShale,
				rh_shale: e.rhShale,
				theta: e.theta
			};
		}
		return out;
	}

	function buildThomasStieberClientOverrides(batched?: Record<string, any>) {
		const indices =
			wellData.visibleIndices.length > 0
				? wellData.visibleIndices
				: (wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? []).map((_, i) => i);
		const deptArr = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		if (indices.length === 0 || deptArr.length === 0) return {};
		const rowZones = resolveRowZoneNames(wellData.curves, wellData.tops);

		// If called inside executeLithoPoro before merge, overlay batched curves by depth first
		const batchedDepthIdx = new Map<number, number>();
		const batchedDepths = batched?.['DEPTH'] ?? batched?.['DEPT'];
		if (Array.isArray(batchedDepths)) {
			for (let j = 0; j < batchedDepths.length; j++) {
				const d = Number(batchedDepths[j]);
				if (Number.isFinite(d)) batchedDepthIdx.set(Number(d.toFixed(4)), j);
			}
		}
		const sampleVal = (names: string[], idx: number, depth: number): number | null => {
			if (batched) {
				const bj = batchedDepthIdx.get(Number(depth.toFixed(4)));
				if (bj !== undefined) {
					for (const name of names) {
						const arr = batched[name];
						if (Array.isArray(arr) && bj < arr.length) {
							const v = arr[bj];
							if (typeof v === 'number' && Number.isFinite(v)) return v;
						}
					}
				}
			}
			for (const name of names) {
				const arr = wellData.curves[name];
				if (Array.isArray(arr) && idx < arr.length) {
					const v = arr[idx];
					if (typeof v === 'number' && Number.isFinite(v)) return v;
				}
			}
			return null;
		};

		const clientDepths: (number | null)[] = [];
		const clientZones: (string | null)[] = [];
		const phitVals: (number | null)[] = [];
		const vclayVals: (number | null)[] = [];
		const vshaleVals: (number | null)[] = [];
		const vshGrVals: (number | null)[] = [];
		const coalVals: (number | null)[] = [];
		const tightVals: (number | null)[] = [];
		const badholeVals: (number | null)[] = [];
		let hasPhit = false;
		let hasVclay = false;
		let hasVshale = false;
		let hasVshGr = false;
		let hasCoal = false;
		let hasTight = false;
		let hasBadhole = false;
		let hasZones = false;

		for (const idx of indices) {
			const d = deptArr[idx];
			if (typeof d !== 'number' || !Number.isFinite(d)) continue;
			clientDepths.push(d);

			const zn = rowZones[idx] || null;
			if (zn) hasZones = true;
			clientZones.push(zn);

			const p = sampleVal(['PHIT'], idx, d);
			if (p !== null) hasPhit = true;
			phitVals.push(p);

			const vc = sampleVal(['VCLAY'], idx, d);
			if (vc !== null) hasVclay = true;
			vclayVals.push(vc);

			const vs = sampleVal(['VSHALE'], idx, d);
			if (vs !== null) hasVshale = true;
			vshaleVals.push(vs);

			const vgr = sampleVal(['VSH_GR'], idx, d);
			if (vgr !== null) hasVshGr = true;
			vshGrVals.push(vgr);

			const cf = sampleVal(['COAL_FLAG'], idx, d);
			const vcoal = sampleVal(['VCOAL'], idx, d);
			const isCoal =
				cf !== null || vcoal !== null
					? (cf !== null && cf >= 0.5) || (vcoal !== null && vcoal >= 0.5)
						? 1
						: 0
					: null;
			if (isCoal !== null) hasCoal = true;
			coalVals.push(isCoal);

			const tf = sampleVal(['TIGHT_FLAG'], idx, d);
			const isTight = tf !== null ? (tf >= 0.5 ? 1 : 0) : null;
			if (isTight !== null) hasTight = true;
			tightVals.push(isTight);

			const bh = sampleVal(['BADHOLE', 'BAD_HOLE', 'BAD_HOLE_FLAG'], idx, d);
			const isBh = bh !== null ? (bh >= 0.5 ? 1 : 0) : null;
			if (isBh !== null) hasBadhole = true;
			badholeVals.push(isBh);
		}

		if (clientDepths.length === 0) return {};
		return {
			client_depths: clientDepths,
			client_zones: hasZones ? clientZones : undefined,
			phit: hasPhit ? phitVals : undefined,
			vclay: hasVclay ? vclayVals : undefined,
			vshale: hasVshale ? vshaleVals : undefined,
			vsh_gr: hasVshGr ? vshGrVals : undefined,
			coal_flag: hasCoal ? coalVals : undefined,
			tight_flag: hasTight ? tightVals : undefined,
			badhole_flag: hasBadhole ? badholeVals : undefined
		};
	}

	async function executeThomasStieber(persist: boolean = false, chained: boolean = false) {
		if (!workbench.projectId || !workbench.wellId) return;
		const selectionIndices = wellData.getBrushedCalculationIndices();
		if (selectionIndices && selectionIndices.size === 0) {
			wellData.lastError = 'The selection contains no rows in the active depth/zone filter.';
			return;
		}
		if (workbench.tsParams.mode === 'by_zone') {
			ensureTsZoneParamsPopulated(false);
		}
		const selectionMode = selectionIndices !== null;
		const selectedDepths = getSelectedCalculationDepths(selectionIndices);
		const clientOverrides = buildThomasStieberClientOverrides();
		const zonePayload = buildThomasStieberZonePayload();
		if (!chained) {
			wellData.isCalculating = true;
			wellData.lastError = null;
		}
		const lp = workbench.lithoParams;
		const ts = workbench.tsParams;
		try {
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/thomas_stieber`,
				{
					use_hc_corrected: lp.enableHcCorrection,
					use_existing_phit_vsh: true,
					vsh_source: ts.vshSource,
					vclay_shale_endpoint: ts.vshSource === 'vclay_norm' ? ts.vclayShaleEndpoint : null,
					dry_sand_poro: ts.drySandPoro,
					dry_shale_poro: ts.dryShalePoro,
					dry_sand_point: [lp.drySandNphi, lp.drySandRhob],
					dry_clay_point: [lp.dryClayNphi, lp.dryClayRhob],
					fluid_point: [lp.fluidNphi, lp.fluidRhob],
					rsand: ts.rsand,
					rv_shale: ts.rvShale,
					rh_shale: ts.rhShale,
					theta: ts.theta,
					exclude_coal_badhole: ts.excludeCoalBadhole,
					use_triaxial_rt: ts.useTriaxialRt,
					depths: selectedDepths,
					zone_params: zonePayload,
					...clientOverrides,
					use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
					...workbench.qcInputFlags,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					save: persist && !selectionMode
				}
			);
			if (res.data) {
				const modifiedIdx = wellData.mergeComputedCurves(res.data, res.stats, selectionIndices);
				wellData.markModuleComputed('litho-poro', res.data, modifiedIdx);
			}
			workbench.tsParams.enabled = true;
			workbench.tsParams.showOverlay = true;
			if (res.summary) {
				tsSummary = res.summary;
			}
			if (persist && !chained) {
				if (selectionMode) {
					await wellData.saveModuleComputed('litho-poro', 'Thomas-Stieber Saved ✓');
				} else {
					wellData.lastSavedMessage = 'Thomas-Stieber Saved ✓';
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Thomas-Stieber estimation failed';
		} finally {
			if (!chained) {
				wellData.isCalculating = false;
			}
		}
	}

	function toggleThomasStieberOverlay() {
		workbench.tsParams.showOverlay = !workbench.tsParams.showOverlay;
	}

	async function resetThomasStieber(scope: 'full' | 'selection' = 'full') {
		const present = THOMAS_STIEBER_CURVE_MNEMONICS.filter((c) => Boolean(wellData.curves[c]));
		if (scope === 'selection') {
			const sel = wellData.getBrushedCalculationIndices();
			if (!sel || sel.size === 0) return;
			if (present.length > 0) {
				await wellData.clearCalculatedCurves({
					scope: 'selection',
					targetIndices: Array.from(sel),
					curves: present,
					persist: true
				});
			}
			tsSummary = null;
			return;
		}
		if (present.length > 0) {
			await wellData.clearCalculatedCurves({
				scope: 'full',
				curves: present,
				persist: true
			});
		}
		workbench.tsParams.enabled = false;
		workbench.tsParams.showOverlay = true;
		tsSummary = null;
		if (workbench.crossplotTemplateOverride === 'thomas-stieber') {
			workbench.crossplotTemplateOverride = 'auto';
		}
	}

	let lithoPoroDraftParams = $derived.by(() => {
		const lp = workbench.lithoParams;
		return {
			method: lp.porosityMethod,
			use_hc_corrected: Boolean(lp.useHcCorrected || lp.enableHcCorrection),
			badhole_treatment: lp.badholeTreatment ?? 'none'
		};
	});

	let lithoPoroProvenanceEnvelope = $derived.by((): CalculationProvenanceEnvelope => {
		const lp = workbench.lithoParams;
		const phitArr = wellData.curves['PHIT'] ?? [];
		const { staleUpstream, staleDownstream } = splitStalenessForOutputs(
			['VSHALE', 'VCLAY', 'PHIT', 'PHIE', 'PHID', 'RHOM'],
			wellData.staleCurvesMeta,
			wellData.staleCurveNames
		);
		const poroEnv = wellData.getModuleProvenance('porosity') ?? wellData.getModuleProvenance('litho-poro');
		const lithoEnv = wellData.getModuleProvenance('lithology');
		if (poroEnv) {
			const mergedInputs = [
				...(poroEnv.inputs_used ?? []),
				...(lithoEnv?.inputs_used ?? []).filter(
					(i) => !(poroEnv.inputs_used ?? []).some((p) => p.curve === i.curve)
				)
			];
			const mergedClosures = [
				...(lithoEnv?.closure_checks ?? []),
				...(poroEnv.closure_checks ?? [])
			];
			const mergedAnchors = Array.from(
				new Set([...(poroEnv.ssot_anchors ?? []), ...(lithoEnv?.ssot_anchors ?? [])])
			);
			return {
				...poroEnv,
				method: `${lp.model} / ${poroEnv.method ?? lp.porosityMethod}`,
				ssot_anchors: mergedAnchors,
				inputs_used: mergedInputs,
				closure_checks: mergedClosures,
				params_used: {
					lithology_model: { value: lithoEnv?.method ?? lp.model, origin: 'user' },
					...(poroEnv.params_used ?? {})
				},
				stale_upstream: staleUpstream,
				stale_downstream:
					poroEnv.stale_downstream && poroEnv.stale_downstream.length > 0
						? poroEnv.stale_downstream
						: staleDownstream
			};
		}
		const anchors = ['sw-step-3-litho-poro', 'method-lithology-models', 'method-shale-porosity-and-kerogen'];
		if (lp.model === 'multi_mineral') anchors.push('method-multi-mineral-solver');
		if (lp.useHcCorrected || lp.enableHcCorrection) anchors.push('method-hc-correction-modes');
		return {
			module: 'porosity',
			method: `${lp.model} / ${lp.porosityMethod}`,
			basis: projectData.poroSatBasis ?? 'total',
			ssot_anchor: anchors[0],
			ssot_anchors: anchors,
			triggered_by: 'ui',
			saved: null,
			params_used: {
				lithology_model: { value: lp.model, origin: 'user' },
				method: { value: lp.porosityMethod, origin: 'user' },
				use_hc_corrected: { value: Boolean(lp.useHcCorrected || lp.enableHcCorrection), origin: 'user' },
				badhole_treatment: { value: lp.badholeTreatment ?? 'none', origin: 'user' },
				fluid_density_mode: { value: lp.fluidDensityMode ?? 'static', origin: 'user' },
				grain_density_corr: {
					value: Boolean(wellData.poroGrainDensityProvenance?.applied),
					origin: wellData.poroGrainDensityProvenance?.applied ? 'calibrated' : 'default'
				}
			},
			qc: computeClippingQc(phitArr, 0.0, 0.5),
			core_parity:
				wellData.poroCoreMetrics?.count
					? {
							curve: 'CPORE',
							n: wellData.poroCoreMetrics.count,
							r2: wellData.poroCoreMetrics.r2,
							rmse: wellData.poroCoreMetrics.rmse
						}
					: null,
			stale_upstream: staleUpstream,
			stale_downstream: staleDownstream
		};
	});

	async function saveLithoPoro() {
		await wellData.saveModuleComputed('litho-poro', 'Litho & Poro Saved ✓');
	}

	let overrideTableContainer = $state<HTMLDivElement | null>(null);
	let recentlyMovedOverrideId = $state<string | null>(null);
	let confirmClearOverrides = $state(false);
	let flashOverrideTimer: ReturnType<typeof setTimeout> | null = null;
	let clearConfirmTimer: ReturnType<typeof setTimeout> | null = null;

	function flashAndScrollOverrideRow(id: string) {
		recentlyMovedOverrideId = id;
		if (flashOverrideTimer) clearTimeout(flashOverrideTimer);
		flashOverrideTimer = setTimeout(() => {
			if (recentlyMovedOverrideId === id) recentlyMovedOverrideId = null;
		}, 1400);
		void tick().then(() => {
			const row = overrideTableContainer?.querySelector<HTMLTableRowElement>(
				`tr[data-override-id="${id}"]`
			);
			row?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		});
	}

	function armConfirmClearOverrides() {
		confirmClearOverrides = true;
		if (clearConfirmTimer) clearTimeout(clearConfirmTimer);
		clearConfirmTimer = setTimeout(() => {
			confirmClearOverrides = false;
		}, 4000);
	}

	const brushedIntervals = $derived.by(() => {
		if (!workbench.brushedDepthIndices || workbench.brushedDepthIndices.size === 0) return [];
		const dept = wellData.curves['DEPT'] ?? wellData.curves['DEPTH'] ?? [];
		return splitBrushedIndicesToIntervals(Array.from(workbench.brushedDepthIndices), dept, 2);
	});

	const brushedDepthBounds = $derived.by(() => {
		if (brushedIntervals.length === 0) return null;
		const min = brushedIntervals[0].top;
		const max = brushedIntervals[brushedIntervals.length - 1].bottom;
		return { min: Number(min.toFixed(1)), max: Number(max.toFixed(1)) };
	});

	function addManualOverride(partial?: Partial<LithoOverride>) {
		const lp = workbench.lithoParams;
		const list = lp.manualOverrides ? [...lp.manualOverrides] : [];
		const hasExplicitBounds = partial?.top !== undefined || partial?.bottom !== undefined;

		let targets: Array<{ top: number; bottom: number }> = [];
		if (!hasExplicitBounds && brushedIntervals.length > 0) {
			targets = brushedIntervals.map((iv) => ({ top: iv.top, bottom: iv.bottom }));
		} else {
			let top = wellData.depthRange.min;
			let bottom = wellData.depthRange.max;
			if (brushedDepthBounds) {
				top = brushedDepthBounds.min;
				bottom = brushedDepthBounds.max;
			} else if (
				workbench.depthFilter &&
				Number.isFinite(workbench.depthFilter.min) &&
				Number.isFinite(workbench.depthFilter.max)
			) {
				top = Number(workbench.depthFilter.min.toFixed(1));
				bottom = Number(workbench.depthFilter.max.toFixed(1));
			}
			targets = [normalizeOverrideInterval(partial?.top ?? top, partial?.bottom ?? bottom)];
		}

		const now = Date.now();
		const created: LithoOverride[] = targets.map((bounds, idx) => ({
			id: `ov-${now}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
			top: bounds.top,
			bottom: bounds.bottom,
			coalMode: partial?.coalMode ?? 'keep',
			badholeMode: partial?.badholeMode ?? 'keep',
			tightMode: partial?.tightMode ?? 'keep',
			tightMineral:
				partial?.tightMode === 'flag'
					? (partial.tightMineral ??
						(lp.tightMineral && lp.tightMineral !== 'AUTO' ? lp.tightMineral : 'CALCITE'))
					: partial?.tightMineral,
			target: partial?.target,
			action: partial?.action,
			enabled: true,
			comment: partial?.comment ?? ''
		}));

		lp.manualOverrides = normalizeAndSortOverrides([...list, ...created]);
		confirmClearOverrides = false;
		syncOverridesToWell(lp.manualOverrides);
		if (created.length > 0) {
			flashAndScrollOverrideRow(created[0].id);
		}
		executeLithoPoro(false);
	}

	$effect(() => {
		const req = workbench.pendingLithoQuickFlag;
		if (!req) return;
		untrack(() => {
			workbench.clearPendingLithoQuickFlag();
			if (workbench.brushedDepthIndices.size === 0) return;
			addManualOverride({
				coalMode: req.coalMode ?? 'keep',
				badholeMode: req.badholeMode ?? 'keep',
				tightMode: req.tightMode ?? 'keep',
				tightMineral: req.tightMineral
			});
			if (req.clearSelectionAfter) {
				workbench.setBrushedIndices([]);
			}
		});
	});

	function syncOverridesToWell(overrides: LithoOverride[]) {
		if (workbench.wellId) {
			void wellData.saveWellManualOverrides(
				'litho',
				overrides,
				workbench.lithoParams.bypassManualOverrides
			);
		}
	}

	function removeManualOverride(id: string) {
		const lp = workbench.lithoParams;
		lp.manualOverrides = (lp.manualOverrides ?? []).filter((o) => o.id !== id);
		if (lp.manualOverrides.length === 0) confirmClearOverrides = false;
		syncOverridesToWell(lp.manualOverrides);
		executeLithoPoro(false);
	}

	function updateManualOverride(
		id: string,
		updates: Partial<LithoOverride>,
		options?: { recompute?: boolean }
	) {
		const lp = workbench.lithoParams;
		const currentList = lp.manualOverrides ?? [];
		const prevIdx = currentList.findIndex((o) => o.id === id);
		const depthChanged = updates.top !== undefined || updates.bottom !== undefined;
		const updated = currentList.map((o) => {
			if (o.id !== id) return o;
			const merged = { ...o, ...updates };
			if (depthChanged) {
				const norm = normalizeOverrideInterval(merged.top, merged.bottom);
				merged.top = norm.top;
				merged.bottom = norm.bottom;
			}
			return merged;
		});
		const nextList = depthChanged ? normalizeAndSortOverrides(updated) : updated;
		lp.manualOverrides = nextList;
		syncOverridesToWell(nextList);
		if (depthChanged) {
			const nextIdx = nextList.findIndex((o) => o.id === id);
			if (nextIdx !== -1 && nextIdx !== prevIdx) {
				flashAndScrollOverrideRow(id);
			}
		}
		if (options?.recompute !== false) {
			executeLithoPoro(false);
		}
	}

	function toggleManualOverride(id: string) {
		const lp = workbench.lithoParams;
		lp.manualOverrides = (lp.manualOverrides ?? []).map((o) =>
			o.id === id ? { ...o, enabled: o.enabled === false ? true : false } : o
		);
		syncOverridesToWell(lp.manualOverrides);
		executeLithoPoro(false);
	}

	function toggleAllOverrides(enabled: boolean) {
		const lp = workbench.lithoParams;
		lp.manualOverrides = (lp.manualOverrides ?? []).map((o) => ({ ...o, enabled }));
		syncOverridesToWell(lp.manualOverrides);
		executeLithoPoro(false);
	}

	function clearAllOverrides() {
		const lp = workbench.lithoParams;
		lp.manualOverrides = [];
		confirmClearOverrides = false;
		syncOverridesToWell([]);
		executeLithoPoro(false);
	}

	let expandedOverrideNotes = $state<Record<string, boolean>>({});
	function toggleNoteRow(id: string) {
		expandedOverrideNotes[id] = !expandedOverrideNotes[id];
	}

	const allOverridesActive = $derived.by(() => {
		const list = workbench.lithoParams.manualOverrides ?? [];
		return list.length > 0 && list.every((o) => o.enabled !== false);
	});

	const lithoOverrideDiagnostics = $derived(
		analyzeOverrides(workbench.lithoParams.manualOverrides, wellData.depthRange)
	);

	const cursorLithoOverrideId = $derived(
		findActiveOverrideAtDepth(
			workbench.lithoParams.manualOverrides,
			workbench.cursorDepth,
			workbench.lithoParams.bypassManualOverrides
		)?.id ?? null
	);

	async function executePretrainedMlInference(persist: boolean = false) {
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
			const res = await postJson<any>(
				`/quick_pp/workspace/projects/${encodeURIComponent(workbench.projectId)}/wells/${encodeURIComponent(workbench.wellId)}/ml_inference`,
				{
					model_config: mlModelConfig,
					alpha: conformalAlpha,
					water_salinity: workbench.saturationParams.waterSalinity,
					...workbench.qcInputFlags,
					min_depth: workbench.depthFilter?.min ?? null,
					max_depth: workbench.depthFilter?.max ?? null,
					zones: workbench.selectedZones.length > 0 ? workbench.selectedZones : null,
					save: persist && !selectionMode
				}
			);
			if (res.data) {
				const modifiedIdx = wellData.mergeComputedCurves(res.data, res.stats, selectionIndices);
				wellData.markModuleComputed('litho-poro', res.data, modifiedIdx);
			} else if (res.computed_curves) {
				const modifiedIdx = wellData.mergeComputedCurves(
					res.computed_curves,
					res.stats,
					selectionIndices
				);
				wellData.markModuleComputed('litho-poro', res.computed_curves, modifiedIdx);
			}
			mlSummary = {
				confidence_level_pct: res.confidence_level_pct ?? Math.round((1 - conformalAlpha) * 100),
				model_source: res.model_source ?? 'Pre-Trained PIML Ensemble',
				fallback_used: Boolean(res.fallback_used),
				notice: res.notice,
				phit_mean_width_vv: res.interval_width_summary?.phit_mean_width_vv ?? 0,
				sw_mean_width_vv: res.interval_width_summary?.sw_mean_width_vv ?? 0,
				perm_median_p90_p10_factor: res.interval_width_summary?.perm_median_p90_p10_factor ?? 1
			};
			if (persist) {
				if (selectionMode) {
					await wellData.saveModuleComputed(
						'litho-poro',
						'Pre-Trained Conformal Bounds Applied ✓'
					);
				} else {
					wellData.lastSavedMessage = 'Pre-Trained Conformal Bounds Applied ✓';
				}
			}
		} catch (e: any) {
			wellData.lastError = e?.message || 'Pre-trained ML inference failed';
		} finally {
			wellData.isCalculating = false;
		}
	}
	const ML_CONFORMAL_CURVES = [
		'PHIT_P10',
		'PHIT_P50',
		'PHIT_P90',
		'PHIE_P10',
		'PHIE_P50',
		'PHIE_P90',
		'VCLAY_P10',
		'VCLAY_P50',
		'VCLAY_P90',
		'PERM_P10',
		'PERM_P50',
		'PERM_P90',
		'SW_P10',
		'SW_P50',
		'SW_P90'
	];

	let hasMlCurves = $derived(
		mlSummary !== null || ML_CONFORMAL_CURVES.some((c) => Boolean(wellData.curves[c]))
	);

	async function revertMlInference() {
		const present = ML_CONFORMAL_CURVES.filter((c) => Boolean(wellData.curves[c]));
		if (present.length > 0) {
			await wellData.clearCalculatedCurves({
				scope: 'full',
				curves: present,
				persist: true
			});
		}
		mlSummary = null;
	}
</script>

<div class="flex h-full flex-col overflow-hidden bg-[var(--bg-surface)]">
	<div class="flex-1 overflow-y-auto">
		<SavedParamsIndicator modules={['litho-poro']} />
		<InputConditioningBar showCoreRhoMa={true} onchange={() => executeLithoPoro(false)} />
		<ParameterSection title="Lithology & Porosity Model" badge={workbench.lithoParams.model.toUpperCase()}>
			<div class="grid grid-cols-[1fr_118px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Lithology Model</span>
				<select
					bind:value={workbench.lithoParams.model}
					onchange={() => {
						// Multi-mineral should not invert raw washout pad data: default to reconstruct
						if (
							workbench.lithoParams.model === 'multi_mineral' &&
							workbench.lithoParams.badholeTreatment === 'none'
						) {
							workbench.lithoParams.badholeTreatment = 'reconstruct';
						}
						executeLithoPoro(false);
					}}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="ssc">Sand-Silt-Clay</option>
					<option value="sand_shale">Vsh from N-D</option>
					<option value="carbonate">Carbonate</option>
					<option value="multi_mineral">Multi-Mineral</option>
					<option value="vsh_gr">Vsh from GR</option>
				</select>
			</div>

			{#if workbench.lithoParams.model === 'carbonate'}
				<div class="mt-1.5 space-y-1.5 rounded-xs border border-sky-200/80 bg-sky-50/40 p-1.5">
					<div class="grid grid-cols-2 gap-1">
						{#each [
							['single', 'Single Mineral'],
							['double', 'Double (Calc + Dolo)']
						] as [subKey, subLabel]}
							<button
								type="button"
								onclick={() => {
									workbench.lithoParams.carbonateModel = subKey as 'single' | 'double';
									executeLithoPoro(false);
								}}
								class="h-6 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {workbench
									.lithoParams.carbonateModel === subKey
									? 'border-sky-700 bg-sky-700 text-white'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
							>
								{subLabel}
							</button>
						{/each}
					</div>

					{#if workbench.lithoParams.carbonateModel === 'single'}
						<div class="grid grid-cols-[1fr_118px] items-center gap-x-2">
							<span class="text-[11px] font-medium text-[var(--text-primary)]">Dominant Carbonate</span>
							<select
								bind:value={workbench.lithoParams.carbonateType}
								onchange={() => executeLithoPoro(false)}
								class="h-6.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
							>
								<option value="limestone">Limestone (Calcite)</option>
								<option value="dolostone">Dolostone (Dolomite)</option>
							</select>
						</div>
						<div class="grid grid-cols-[1fr_118px] items-center gap-x-2">
							<span class="text-[11px] font-medium text-[var(--text-primary)]">Clay Source (V<sub>cl</sub>)</span>
							<select
								bind:value={workbench.lithoParams.carbonateVclaySource}
								onchange={() => executeLithoPoro(false)}
								class="h-6.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
							>
								<option value="gamma">Gamma / CGR</option>
								<option value="neu_den">NPHI–RHOB Xplot</option>
							</select>
						</div>
					{:else}
						<div class="grid grid-cols-2 gap-1">
							{#each [
								['neu_den', 'NPHI–RHOB'],
								['den_pef', hasPefCurve ? 'RHOB–PEF' : 'RHOB–PEF (No PEF)']
							] as [mKey, mLbl]}
								<button
									type="button"
									onclick={() => {
										workbench.lithoParams.carbonateMethod = mKey as 'neu_den' | 'den_pef';
										if (mKey === 'den_pef' && hasPefCurve) {
											workbench.crossplotTemplateOverride = 'rhob-pef';
										}
										executeLithoPoro(false);
									}}
									class="h-6 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {workbench
										.lithoParams.carbonateMethod === mKey
										? 'border-sky-700 bg-sky-700 text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{mLbl}
								</button>
							{/each}
						</div>

						{#if workbench.lithoParams.carbonateMethod === 'den_pef'}
							<label class="flex items-center gap-1.5 cursor-pointer text-[10.5px] font-medium text-[var(--text-primary)]">
								<input
									type="checkbox"
									bind:checked={workbench.lithoParams.carbonateLinearizePef}
									onchange={() => executeLithoPoro(false)}
									class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
								/>
								<span>Linearize PEF (U = PEF × RHOB)</span>
							</label>
							<button
								type="button"
								onclick={() => {
									workbench.crossplotTemplateOverride = 'rhob-pef';
								}}
								class="h-6 w-full rounded-xs border border-sky-300 bg-sky-100/70 px-2 text-[10px] font-semibold text-sky-900 hover:bg-sky-100"
							>
								Open RHOB × {workbench.lithoParams.carbonateLinearizePef ? 'U (PEF·ρb)' : 'PEF'} Crossplot →
							</button>
						{/if}
					{/if}

					{#if !(workbench.lithoParams.carbonateModel === 'single' && workbench.lithoParams.carbonateVclaySource === 'neu_den')}
						{#if workbench.lithoParams.gammaSource === 'gr' && spectralGrStatus}
							<div class="flex items-center justify-between gap-1.5 rounded-xs border border-emerald-200 bg-emerald-50/80 px-1.5 py-1 text-[9.5px] text-emerald-950">
								<span>
									Uranium-free {spectralGrStatus.curve} covers <strong>{spectralGrStatus.coveragePct}%</strong> of active interval{spectralGrStatus.coveragePct < 100 ? ' (GR fills gaps)' : ''}.
								</span>
								<button
									type="button"
									onclick={() => {
										selectGamma(
											workbench.lithoParams,
											spectralGrStatus.source === 'cgr'
												? { gammaSource: 'cgr', gammaCurve: spectralGrStatus.curve }
												: { gammaSource: 'derived_cgr' }
										);
										wellData.applyLiveVshGr();
										executeLithoPoro(false);
									}}
									class="shrink-0 rounded-xs border border-emerald-300 bg-white px-1.5 py-0.5 font-semibold text-emerald-800 hover:bg-emerald-100"
								>
									Use {spectralGrStatus.source === 'cgr' ? 'CGR' : 'Th+K CGR'}
								</button>
							</div>
						{:else if workbench.lithoParams.gammaSource !== 'gr'}
							{@const covPct = activeSpectralCoveragePct ?? 0}
							<div
								class="flex items-center justify-between gap-1.5 rounded-xs border px-1.5 py-1 text-[9.5px] {covPct === 0
									? 'border-amber-300 bg-amber-50 text-amber-950'
									: covPct < 100
										? 'border-amber-200 bg-amber-50/70 text-amber-950'
										: 'border-emerald-200 bg-emerald-50/70 text-emerald-950'}"
							>
								<span>
									V<sub>cl</sub>: <strong>{gammaLabel(workbench.lithoParams)}</strong> · {covPct}% in active interval{covPct === 0 ? ' (using GR fallback)' : covPct < 100 ? ' (GR fills gaps)' : ''}
								</span>
								<button
									type="button"
									onclick={() => {
										selectGamma(workbench.lithoParams, { gammaSource: 'gr' });
										wellData.applyLiveVshGr();
										executeLithoPoro(false);
									}}
									class="shrink-0 rounded-xs border border-[var(--border-hairline)] bg-white px-1.5 py-0.5 font-semibold text-[var(--text-primary)] hover:bg-slate-100"
								>
									Use GR
								</button>
							</div>
						{/if}
					{/if}

					{#if isSandstoneNphiScale}
						<div class="rounded-xs border border-amber-300 bg-amber-50 px-1.5 py-1 text-[9.5px] text-amber-950">
							⚠️ Env. Corr. converted NPHI to <strong>sandstone</strong> scale; carbonate endpoints assume <strong>limestone</strong> matrix NPHI.
						</div>
					{/if}

					{#if carbSummary}
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5">
							<div class="grid grid-cols-3 gap-1 text-center text-[10px]">
								<div>
									<div class="text-[9px] text-[var(--text-muted)]">Calcite</div>
									<div class="mono-num font-bold text-sky-700">
										{carbSummary.mean_vcalc !== null ? `${fmtNum(carbSummary.mean_vcalc * 100, 1)}%` : '—'}
									</div>
								</div>
								<div>
									<div class="text-[9px] text-[var(--text-muted)]">Dolomite</div>
									<div class="mono-num font-bold text-purple-700">
										{carbSummary.mean_vdolo !== null ? `${fmtNum(carbSummary.mean_vdolo * 100, 1)}%` : '—'}
									</div>
								</div>
								<div>
									<div class="text-[9px] text-[var(--text-muted)]">Clay</div>
									<div class="mono-num font-bold text-slate-600">
										{carbSummary.mean_vclay !== null ? `${fmtNum(carbSummary.mean_vclay * 100, 1)}%` : '—'}
									</div>
								</div>
							</div>
							{#if carbSummary.notice}
								<div class="mt-1 rounded-xs border border-amber-200 bg-amber-50/80 px-1.5 py-0.5 text-[9.5px] text-amber-950">
									⚠️ {carbSummary.notice}
								</div>
							{/if}
						</div>
					{/if}

					{#if hasSonicCurve}
						<div class="border-t border-sky-200/80 pt-1.5">
							<label class="flex items-center gap-1.5 cursor-pointer text-[10.5px] font-semibold text-[var(--text-primary)]">
								<input
									type="checkbox"
									bind:checked={workbench.lithoParams.computeVugPorosity}
									onchange={() => executeLithoPoro(false)}
									class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-purple-700"
								/>
								<span>Separate-Vug Porosity (PHIS &amp; PHI_VUG)</span>
							</label>
							{#if workbench.lithoParams.computeVugPorosity}
								<div class="mt-1 grid grid-cols-[1fr_118px] items-center gap-x-2">
									<span class="text-[10.5px] text-[var(--text-secondary)]">Vug Model</span>
									<select
										bind:value={workbench.lithoParams.vugPoroModel}
										onchange={() => executeLithoPoro(false)}
										class="h-6 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 py-0 text-[10.5px] font-medium text-[var(--text-primary)]"
									>
										<option value="power">Wang–Lucia Power</option>
										<option value="quadratic">Wang–Lucia Quadratic</option>
										<option value="base">Lucia–Conti Base</option>
									</select>
								</div>
								{#if workbench.lithoParams.vugPoroModel === 'power'}
									<NumericScrubber
										label="Power Exponent (α)"
										bind:value={workbench.lithoParams.vugAlpha}
										min={0.5}
										max={4.0}
										step={0.1}
										decimals={1}
										onrun={() => executeLithoPoro(false)}
									/>
								{:else if workbench.lithoParams.vugPoroModel === 'quadratic'}
									<NumericScrubber
										label="Quadratic Coeff (p)"
										bind:value={workbench.lithoParams.vugP}
										min={0.0}
										max={1.0}
										step={0.05}
										decimals={2}
										onrun={() => executeLithoPoro(false)}
									/>
								{/if}
								{#if vugSummary}
									<div class="mt-1 grid grid-cols-3 gap-1 rounded-xs border border-purple-200/80 bg-purple-50/50 p-1 text-center text-[9.5px]">
										<div>
											<div class="text-[var(--text-muted)]">Mean φ<sub>s</sub></div>
											<div class="mono-num font-bold text-emerald-700">
												{vugSummary.mean_phis !== null ? fmtNum(vugSummary.mean_phis, 3) : '—'}
											</div>
										</div>
										<div>
											<div class="text-[var(--text-muted)]">Mean φ<sub>vug</sub></div>
											<div class="mono-num font-bold text-purple-700">
												{vugSummary.mean_phi_vug !== null ? fmtNum(vugSummary.mean_phi_vug, 3) : '—'}
											</div>
										</div>
										<div>
											<div class="text-[var(--text-muted)]">Vuggy ≥2%</div>
											<div class="mono-num font-bold text-purple-900">
												{fmtNum(vugSummary.vuggy_pct, 1)}%
											</div>
										</div>
									</div>
								{/if}
							{/if}
						</div>
					{/if}
				</div>
			{/if}

			<div class="grid grid-cols-[1fr_118px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Porosity Method</span>
				<select
					bind:value={workbench.lithoParams.porosityMethod}
					onchange={() => executeLithoPoro(false)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="den">Density (ρma from Litho)</option>
					<option value="neu_den">NPHI-RHOB Xplot</option>
					<option value="sonic_wyllie">Sonic Wyllie</option>
					<option value="sonic_hunt_raymer">Sonic Hunt-Raymer</option>
					<option value="avg_weighted">N-D Weighted</option>
					<option value="avg_arithmetic">N-D Arithmetic</option>
					<option value="avg_gaymard">N-D RMS (Gaymard/gas)</option>
				</select>
			</div>
			{#if workbench.lithoParams.model === 'multi_mineral'}
				<div class="grid grid-cols-[1fr_118px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">PHIT Source</span>
					<select
						bind:value={workbench.lithoParams.phitSource}
						onchange={() => executeLithoPoro(false)}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="method">Porosity Method</option>
						<option value="multi_mineral">Multi-Mineral Solver</option>
					</select>
				</div>
				{#if workbench.lithoParams.phitSource === 'multi_mineral'}
					<p class="text-[10px] text-[var(--text-secondary)]">
						PHIT uses the solver's PHIT_CONSTRUCTED; the Porosity Method fills any gaps.
					</p>
				{/if}
			{/if}
			{#if workbench.lithoParams.porosityMethod.startsWith('sonic_')}
				<NumericScrubber label="Fluid sonic transit time" bind:value={workbench.lithoParams.sonicFluidDt} unit="µs/ft" min={1} max={1000} step={1} onrun={() => executeLithoPoro(false)} />
				<p class="text-[10px] text-[var(--text-secondary)]">Matrix transit time is weighted by lithology; DTC or DT is required.</p>
			{/if}

			<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5">
				<div class="mb-1 flex items-center justify-between">
					<span class="text-xs font-medium text-[var(--text-primary)]">Fluid Density (ρ<sub>fl</sub>)</span>
					<span class="mono-num text-[10px] text-[var(--text-muted)]">
						{workbench.lithoParams.fluidDensityMode === 'static'
							? `${fmtNum(workbench.lithoParams.fluidRhob, 2)} g/cc`
							: workbench.lithoParams.fluidDensityMode === 'zonal_coupled'
								? 'Zonal'
								: 'Iterative'}
					</span>
				</div>
				<div class="grid grid-cols-3 gap-1">
					{#each [
						['static', 'Static'],
						['zonal_coupled', 'Mud & Zonal'],
						['iterative_sxo', 'Auto Iterative']
					] as [mode, label]}
						<button
							type="button"
							onclick={() => {
								workbench.lithoParams.fluidDensityMode = mode as
									| 'static'
									| 'zonal_coupled'
									| 'iterative_sxo';
								executeLithoPoro(false);
							}}
							class="h-6 rounded-xs border px-1 text-[10px] font-semibold transition-colors {workbench.lithoParams
								.fluidDensityMode === mode
								? 'border-emerald-700 bg-emerald-700 text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{label}
						</button>
					{/each}
				</div>

				{#if workbench.lithoParams.fluidDensityMode === 'static'}
					<p class="mt-1 text-[10px] text-[var(--text-secondary)]">
						Uses the scalar fluid density from the NPHI/RHOB fluid point ({fmtNum(
							workbench.lithoParams.fluidRhob,
							2
						)} g/cc).
					</p>
				{:else}
					{#snippet filtrateFields()}
						<div class="grid grid-cols-2 gap-1">
							{#each [
								['WBM', 'WBM'],
								['OBM', 'OBM / SBM']
							] as [mud, label]}
								<button
									type="button"
									onclick={() => {
										workbench.lithoParams.fluidDensityMudType = mud as 'WBM' | 'OBM' | 'SBM';
										executeLithoPoro(false);
									}}
									class="h-6 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {workbench
										.lithoParams.fluidDensityMudType === mud
										? 'border-emerald-700 bg-emerald-700 text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{label}
								</button>
							{/each}
						</div>
						{#if workbench.lithoParams.fluidDensityMudType === 'WBM'}
							<div class="mt-1 flex items-center justify-between gap-2 text-[10px]">
								<span class="font-medium text-[var(--text-primary)]">Define filtrate by</span>
								<div class="grid grid-cols-2 gap-0.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
									{#each [
										['rmf', 'Rmf @ T'],
										['salinity', 'Salinity']
									] as [p, label]}
										<button
											type="button"
											onclick={() => {
												workbench.lithoParams.fluidDensityFiltratePrimary = p as 'rmf' | 'salinity';
												executeLithoPoro(false);
											}}
											class="h-5 rounded-xs px-2 font-medium transition-colors {filtratePrimary === p
												? 'bg-[var(--bg-surface)] font-semibold text-emerald-700 shadow-2xs'
												: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
										>
											{label}
										</button>
									{/each}
								</div>
							</div>
							{#if filtratePrimary === 'rmf'}
								<NumericScrubber
									label="Rmf"
									bind:value={workbench.lithoParams.fluidDensityRmf}
									unit="ohm.m"
									min={0.001}
									max={10}
									step={0.001}
									decimals={3}
									onchange={() => scheduleFiltrateRun('rmf')}
									onrun={flushFiltrateRun}
								/>
								<NumericScrubber
									label="Measured at"
									bind:value={workbench.lithoParams.fluidDensityRmfTempC}
									unit="°C"
									min={0}
									max={200}
									step={1}
									onchange={() => scheduleFiltrateRun('temp')}
									onrun={flushFiltrateRun}
								/>
								<div class="px-0.5 text-[9.5px] text-[var(--text-muted)]">
									Salinity derived: ~{derivedFiltrateSalinity != null
										? derivedFiltrateSalinity.toLocaleString()
										: '—'} ppm (NaCl equivalent), used for filtrate density.
								</div>
							{:else}
								<NumericScrubber
									label="Mud Salinity"
									bind:value={workbench.lithoParams.fluidDensitySalinityPpm}
									unit="ppm"
									min={0}
									max={350000}
									step={1000}
									onchange={() => scheduleFiltrateRun('salinity')}
									onrun={flushFiltrateRun}
								/>
								<div class="px-0.5 text-[9.5px] text-[var(--text-muted)]">
									Rmf is derived from salinity at formation temperature; the Rmf and measurement temp
									fields are not used.
								</div>
							{/if}
							<div class="mt-0.5 flex flex-wrap items-center gap-1 px-0.5 text-[9px] text-[var(--text-muted)]">
								<span>Source:</span>
								{#if filtratePrimary === 'rmf'}
									<span class="rounded-xs px-1 {PROV_CLASS[filtrateProv.rmf]}">Rmf {PROV_LABEL[filtrateProv.rmf]}</span>
									<span class="rounded-xs px-1 {PROV_CLASS[filtrateProv.temp]}">Temp {PROV_LABEL[filtrateProv.temp]}</span>
								{:else}
									<span class="rounded-xs px-1 {PROV_CLASS[filtrateProv.salinity]}">Salinity {PROV_LABEL[filtrateProv.salinity]}</span>
								{/if}
							</div>
						{:else}
							<NumericScrubber
								label="Base Oil Density"
								bind:value={workbench.lithoParams.fluidDensityObmBase}
								unit="g/cc"
								min={0.65}
								max={0.95}
								step={0.01}
								onchange={() => scheduleFiltrateRun()}
								onrun={flushFiltrateRun}
							/>
						{/if}
					{/snippet}

					<div class="mt-1.5 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
						<div class="flex items-center justify-between text-[10px]">
							<span class="font-semibold text-[var(--text-primary)]">Mud Filtrate Source</span>
							<button
								type="button"
								onclick={() => {
									workbench.ancillarySubTab = 'hole_sections';
									workbench.singleWellStep = 'ancillary';
								}}
								class="font-semibold text-blue-700 hover:underline"
							>
								{wellData.holeSections.length > 0
									? `Edit Hole (${wellData.holeSections.length}) →`
									: 'Add Hole Sections →'}
							</button>
						</div>

						{#if wellData.holeSections.length > 0}
							<div class="grid grid-cols-2 gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 text-[10px]">
								<button
									type="button"
									onclick={() => {
										workbench.lithoParams.fluidDensityUseHoleSections = true;
										executeLithoPoro(false);
									}}
									class="h-5.5 rounded-xs font-medium transition-colors {workbench.lithoParams.fluidDensityUseHoleSections
										? 'bg-[var(--bg-surface)] font-semibold text-emerald-700 shadow-2xs'
										: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
								>
									Hole Sections ({wellData.holeSections.length})
								</button>
								<button
									type="button"
									onclick={enterManualOverride}
									class="h-5.5 rounded-xs font-medium transition-colors {!workbench.lithoParams.fluidDensityUseHoleSections
										? 'bg-[var(--bg-surface)] font-semibold text-emerald-700 shadow-2xs'
										: 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
								>
									Manual Override
								</button>
							</div>

							{#if workbench.lithoParams.fluidDensityUseHoleSections}
								<div class="text-[9.5px] text-emerald-900">
									Each depth uses its own hole section. Values shown are what the solver applies;
									<em>fb</em> = taken from the fallback below.
								</div>
								<div class="overflow-hidden rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[9.5px]">
									<div class="grid grid-cols-[1.4fr_0.5fr_0.9fr_1fr] gap-x-1 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-semibold text-[var(--text-secondary)]">
										<span>Section</span><span>Mud</span><span class="text-right">Salinity</span><span class="text-right">Rmf @ T</span>
									</div>
									{#each effectiveSections as es (es.id)}
										<div class="mono-num grid grid-cols-[1.4fr_0.5fr_0.9fr_1fr] gap-x-1 px-1.5 py-0.5 even:bg-[var(--bg-app)]">
											<span class="truncate" title="{es.name} {es.top}–{es.bottom}">
												{es.name || '—'}
												<span class="text-[var(--text-muted)]">{fmtNum(es.top, 0)}–{fmtNum(es.bottom, 0)}</span>
											</span>
											<span>{es.mudType}</span>
											{#if es.mudType === 'WBM'}
												<span class="text-right" class:italic={es.salinitySource === 'fallback'} title={es.salinitySource === 'derived' ? 'Derived from section Rmf' : es.salinitySource === 'fallback' ? 'From fallback' : 'From section'}>
													{es.salinityPpm != null ? (es.salinitySource === 'derived' ? '~' : '') + Math.round(es.salinityPpm).toLocaleString() : '—'}{es.salinitySource === 'fallback' ? ' fb' : ''}
												</span>
												<span class="text-right" class:italic={es.rmfSource === 'fallback'} title={es.rmfSource === 'derived' ? 'Derived from section salinity' : es.rmfSource === 'fallback' ? 'From fallback' : 'From section'}>
													{#if es.rmf != null}
														{fmtNum(es.rmf, 3)}{es.rmfTempC != null ? ` @ ${fmtNum(es.rmfTempC, 0)}°` : ''}{es.rmfSource === 'fallback' ? ' fb' : ''}
													{:else}
														from salinity
													{/if}
												</span>
											{:else}
												<span class="col-span-2 text-right text-[var(--text-muted)]">
													ρ<sub>base</sub> {fmtNum(es.filtrateDensity, 3)} g/cc
												</span>
											{/if}
										</div>
									{/each}
								</div>
								<details class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-1">
									<summary class="cursor-pointer text-[10px] font-semibold text-[var(--text-secondary)]">
										Fallback outside defined sections
									</summary>
									<div class="mt-1">
										{@render filtrateFields()}
									</div>
								</details>
							{:else}
								<div class="flex items-center justify-between text-[9.5px] text-amber-900">
									<span>Applies to the <strong>whole well</strong>; hole sections are ignored.</span>
									<span class="flex items-center gap-2">
										{#if filtrateUndo}
											<button type="button" onclick={undoManualOverride} class="font-semibold text-blue-600 hover:underline" title="Restore the values from before Manual Override">
												↶ Undo seed
											</button>
										{/if}
										<button type="button" onclick={reseedFromSection} class="font-semibold text-blue-600 hover:underline" title="Overwrite with the deepest hole section's values">
											↺ Re-seed from deepest section
										</button>
									</span>
								</div>
								{@render filtrateFields()}
							{/if}
						{:else}
							<div class="flex items-center justify-between text-[9.5px] text-[var(--text-secondary)]">
								<span>
									No hole sections: using
									{#if wellData.header?.mud_type || wellData.header?.rmf != null || wellData.header?.mud_filtrate_salinity != null || wellData.header?.mud_filtrate_density != null}
										<strong>well header</strong> values.
									{:else}
										<strong>defaults</strong> (set below).
									{/if}
								</span>
								{#if wellData.header && Object.keys(wellData.header).length > 0}
									<button
										type="button"
										onclick={() => {
											syncHeaderToLithoParams(wellData.header || {}, workbench.lithoParams);
											markFiltrateProvenance();
											executeLithoPoro(false);
										}}
										class="shrink-0 font-semibold text-blue-600 hover:underline"
										title="Reset filtrate parameters to well header metadata"
									>
										↺ Sync from Header
									</button>
								{/if}
							</div>
							{@render filtrateFields()}
						{/if}

						{#each filtrateIssues as issue}
							<div
								class="rounded-xs border px-2 py-0.5 text-[9.5px] {issue.level === 'warn'
									? 'border-amber-300 bg-amber-50 text-amber-900'
									: 'border-sky-200 bg-sky-50 text-sky-900'}"
							>
								{issue.level === 'warn' ? '⚠️' : 'ℹ️'} {issue.text}
							</div>
						{/each}
					</div>

					<div class="mt-1 grid grid-cols-[1fr_118px] items-center gap-x-2 py-0.5">
						<span class="text-xs font-medium text-[var(--text-primary)]">Rxo Curve</span>
						<select
							bind:value={workbench.lithoParams.fluidDensityRxoCurve}
							onchange={() => executeLithoPoro(false)}
							class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
						>
							<option value=""
								>Auto ({autoRxoCurve ? autoRxoCurve : 'Sw^c'})</option
							>
							<option value="NONE">None — use Sw^c</option>
							{#each availableRxoCurves as curve}
								<option value={curve}>{curve}</option>
							{/each}
						</select>
					</div>
					<NumericScrubber
						label="Flushing Exponent c"
						bind:value={workbench.lithoParams.fluidDensityFlushExponent}
						unit="Sxo = Sw^c"
						min={0.05}
						max={0.5}
						step={0.01}
						decimals={2}
						onrun={() => executeLithoPoro(false)}
					/>
					{#if workbench.lithoParams.fluidDensityMode === 'zonal_coupled'}
						<NumericScrubber
							label="Residual Gas Saturation"
							bind:value={workbench.lithoParams.fluidDensityShrGas}
							unit="v/v"
							min={0}
							max={1}
							step={0.01}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
						<NumericScrubber
							label="Residual Oil Saturation"
							bind:value={workbench.lithoParams.fluidDensityShrOil}
							unit="v/v"
							min={0}
							max={1}
							step={0.01}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
					{/if}
					<p class="mt-1 text-[10px] text-[var(--text-secondary)]">
						Emits <span class="mono-num">RHO_FL</span>, <span class="mono-num">RHO_MF</span>,
						<span class="mono-num">SXO_EST</span>, <span class="mono-num">PHID_RAW_100</span> and
						<span class="mono-num">RHO_FL_TIER</span> as QC curves in the Porosity Methods vs
						Core comparison plot. Fluid zones come from GOC/OWC/GWC contacts.
					</p>
				{/if}
			</div>

			{@const kerogenInMultiMin =
				workbench.lithoParams.model === 'multi_mineral' &&
				(workbench.lithoParams.minerals ?? []).includes('KEROGEN')}
			{@const hasTocOrVkero =
				(wellData.curves['TOC']?.length ?? 0) > 0 ||
				(wellData.curves['TOC_PASSEY']?.length ?? 0) > 0 ||
				(wellData.curves['VKERO']?.length ?? 0) > 0}
			<div class="mt-2 rounded-xs border border-slate-200 bg-slate-50/80 px-2 py-1.5 text-[10px]">
				<label
					class="flex cursor-pointer items-center justify-between gap-2 font-medium text-slate-800"
					title="Treats solid kerogen (VKERO from TOC in shales with Vsh >= 0.40) as part of the rock matrix rather than pore space, preventing inflated PHIT/PHIE in organic-rich source rocks while leaving clean reservoir sands untouched"
				>
					<span class="flex items-center gap-1.5">
						<input
							type="checkbox"
							bind:checked={workbench.lithoParams.applyKerogenCorrection}
							disabled={kerogenInMultiMin}
							onchange={() => executeLithoPoro(false)}
							class="h-3.5 w-3.5 rounded-xs border-slate-400 text-slate-700 disabled:opacity-50"
						/>
						<span>Kerogen Matrix Correction (TOC → VKERO)</span>
					</span>
					<span
						class="rounded-2xs px-1 py-0.5 font-mono text-[8.5px] font-bold {kerogenInMultiMin
							? 'bg-indigo-100 text-indigo-800'
							: hasTocOrVkero
								? 'bg-emerald-100 text-emerald-800'
								: 'bg-slate-200 text-slate-700'}"
					>
						{kerogenInMultiMin ? 'In Multi-Min' : hasTocOrVkero ? 'TOC Active' : 'Auto'}
					</span>
				</label>
			</div>
		</ParameterSection>

		<ParameterSection title="Endpoint Parameters (NPHI / RHOB / Vsh)" badge="Live Crossplot & Tracks">
			{#if workbench.lithoParams.model === 'multi_mineral'}
				<div class="mb-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
					<div class="mb-1 flex items-center justify-between text-[10.5px] font-medium text-[var(--text-secondary)]">
						<label for="mm-preset-select">Mineral Preset</label>
						<span
							class="mono-num rounded-2xs px-1 py-0.5 text-[9.5px] font-semibold {mmEffectiveDeterminacy.dof < 0
								? 'bg-rose-500/15 text-rose-600'
								: mmEffectiveDeterminacy.dof === 0
									? 'bg-amber-500/15 text-amber-600'
									: 'bg-emerald-500/15 text-emerald-600'}"
							title="Main porous-rock linear equations (logs + closure) vs unknowns (always-active minerals + porosity)."
						>
							{mmEffectiveDeterminacy.nEqs} eqs / {mmEffectiveDeterminacy.nUnk} unk (dof {mmEffectiveDeterminacy.dof})
						</span>
					</div>
					<select
						id="mm-preset-select"
						value={workbench.lithoParams.mineralPreset ?? 'standard'}
						onchange={(e) =>
							applyMultiMineralPreset(
								(e.currentTarget as HTMLSelectElement).value as
									| 'standard'
									| 'brent_subarkose_calcite_4log'
							)}
						class="h-6.5 w-full rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[11px] font-medium text-[var(--text-primary)]"
					>
						<option value="standard">Standard (Custom Minerals &amp; Logs)</option>
						<option value="brent_subarkose_calcite_4log">
							4-Log Sub-Arkose + Calcite (GR/NPHI/RHOB/DTC, No PEF)
						</option>
					</select>
					{#if workbench.lithoParams.mineralPreset === 'brent_subarkose_calcite_4log'}
						<p class="mt-1 text-[9.5px] leading-snug text-[var(--text-secondary)]">
							Parsimonious 3-solid + fluid model: Sub-Arkose host (2.64 g/cc, 57.5 µs/ft), Calcite (2.71 g/cc, 47.5 µs/ft), Shale. Excludes barite-prone PEF.
						</p>
					{/if}
				</div>

				<!-- Zone Scope Pill Strip -->
				{#if tsAvailableZones.length > 0}
					<div class="mb-2 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
						<div class="mb-1 flex items-center justify-between text-[10px] font-medium text-[var(--text-secondary)]">
							<span>Zone Scope</span>
							{#if Object.keys(workbench.lithoParams.mmZoneConfigs ?? {}).length > 0}
								<span class="mono-num text-[9px] text-[var(--accent-primary)]">
									{Object.keys(workbench.lithoParams.mmZoneConfigs).length} custom
								</span>
							{/if}
						</div>
						<div class="flex flex-wrap gap-1">
							<button
								type="button"
								onclick={() => (workbench.lithoParams.mmActiveZone = null)}
								class="rounded-2xs border px-1.5 py-0.5 text-[9.5px] font-medium transition-colors {mmActiveScopeZone === null
									? 'border-[var(--accent-primary)] bg-[var(--accent-primary)]/15 text-[var(--accent-primary)]'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
							>
								All
							</button>
							{#each tsAvailableZones as zName (zName)}
								{@const isSelected = mmActiveScopeZone === zName}
								{@const hasOverride = Boolean(workbench.lithoParams.mmZoneConfigs?.[zName])}
								<button
									type="button"
									onclick={() => (workbench.lithoParams.mmActiveZone = zName)}
									class="inline-flex items-center gap-1 rounded-2xs border px-1.5 py-0.5 text-[9.5px] font-medium transition-colors {isSelected
										? 'border-[var(--accent-primary)] bg-[var(--accent-primary)]/15 text-[var(--accent-primary)]'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
								>
									<span>{zName}</span>
									{#if hasOverride}
										<span
											class="inline-block h-1.5 w-1.5 rounded-full bg-[var(--accent-primary)]"
											title="{zName} has custom multi-mineral overrides"
										></span>
									{/if}
								</button>
							{/each}
						</div>
						{#if mmActiveScopeZone}
							<div class="mt-1.5 flex items-center justify-between gap-1 border-t border-[var(--border-hairline)] pt-1 text-[9.5px]">
								{#if mmIsCustomZone}
									<label class="flex items-center gap-1 text-[var(--text-secondary)]">
										<span>φ_max</span>
										<input
											type="number"
											min="0.01"
											max="0.6"
											step="0.02"
											aria-label="{mmActiveScopeZone} maximum porosity ceiling in v/v"
											value={mmScopePhiMax}
											onchange={(e) =>
												setScopePhiMax(Number((e.currentTarget as HTMLInputElement).value))}
											class="mono-num h-5 w-13 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[9.5px] text-[var(--text-primary)]"
										/>
										<span class="text-[8.5px] text-[var(--text-muted)]">v/v</span>
									</label>
									<button
										type="button"
										onclick={() => resetZoneConfig(mmActiveScopeZone)}
										class="rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9px] text-[var(--text-secondary)] hover:text-rose-600"
									>
										Reset to All
									</button>
								{:else}
									<span class="text-[var(--text-muted)]">Inheriting from All Zones</span>
									<button
										type="button"
										onclick={() => ensureZoneConfig(mmActiveScopeZone)}
										class="rounded-2xs border border-[var(--accent-primary)]/40 bg-[var(--accent-primary)]/10 px-1.5 py-0.5 text-[9px] font-medium text-[var(--accent-primary)] hover:bg-[var(--accent-primary)]/20"
									>
										Customize {mmActiveScopeZone}
									</button>
								{/if}
							</div>
						{/if}
					</div>
				{/if}

				<!-- Active Minerals Compact Table + Add Mineral Popover -->
				<div class="relative mb-2">
					<div class="mb-1 flex items-center justify-between text-[11px] font-medium text-[var(--text-secondary)]">
						<span>
							Active Minerals ({mmScopeMinerals.length})
							{#if mmActiveScopeZone}
								<span class="text-[9.5px] font-normal text-[var(--text-muted)]">· {mmActiveScopeZone}</span>
							{/if}
						</span>
						<button
							type="button"
							aria-expanded={mmAddMenuOpen}
							onclick={() => {
								mmAddMenuOpen = !mmAddMenuOpen;
								if (mmAddMenuOpen) mmAddSearch = '';
							}}
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-app)]"
						>
							{mmAddMenuOpen ? 'Done' : '+ Add Mineral'}
						</button>
					</div>

					{#if mmAddMenuOpen}
						<div class="mb-1.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5 shadow-sm">
							<input
								type="text"
								bind:value={mmAddSearch}
								aria-label="Filter available minerals"
								placeholder="Search mineral (e.g. KFELD, COAL, PYRITE)..."
								class="mb-1.5 h-6 w-full rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 text-[10.5px] text-[var(--text-primary)]"
							/>
							<div class="max-h-44 space-y-1.5 overflow-y-auto pr-0.5">
								{#each MINERAL_CATALOG_GROUPS as grp (grp.label)}
									{@const filtered = grp.minerals.filter(
										(m) =>
											!mmScopeMinerals.includes(m) &&
											m.toLowerCase().includes(mmAddSearch.trim().toLowerCase())
									)}
									{#if filtered.length > 0}
										<div>
											<div class="mb-0.5 text-[9px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
												{grp.label}
											</div>
											<div class="flex flex-wrap gap-1">
												{#each filtered as minName (minName)}
													{@const swatch = MINERAL_COLOR_MAP[minName]}
													{@const defEp = DEFAULT_MINERAL_ENDPOINTS[minName]}
													<button
														type="button"
														onclick={() => {
															toggleMineral(minName);
														}}
														title={defEp
															? `RHOB ${defEp.RHOB} g/cc | NPHI ${defEp.NPHI} v/v | DTC ${defEp.DTC} µs/ft | GR ${defEp.GR} GAPI`
															: minName}
														class="inline-flex items-center gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1.5 py-0.5 text-[10px] text-[var(--text-primary)] hover:border-[var(--accent-primary)]"
													>
														{#if swatch}
															<span
																class="inline-block h-2 w-2 shrink-0 rounded-[2px]"
																style="background:{swatch.fill}; border:1px solid {swatch.stroke};"
															></span>
														{/if}
														<span>{minName}</span>
													</button>
												{/each}
											</div>
										</div>
									{/if}
								{/each}
							</div>
						</div>
					{/if}

					<div class="space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						{#each mmScopeMinerals as minName (minName)}
							{@const swatch = MINERAL_COLOR_MAP[minName]}
							{@const isExpanded = Boolean(mmExpandedMinerals[minName])}
							{@const isCustomEp = hasCustomMineralEndpoint(minName)}
							{@const defEp = DEFAULT_MINERAL_ENDPOINTS[minName] ?? { RHOB: 2.65, NPHI: 0, DTC: 55.5, GR: 0 }}
							{@const curEp = mmScopeEndpoints[minName] ?? {}}
							{@const gateVal = getMineralGate(minName)}
							<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
								<div class="flex items-center gap-1 px-1 py-1 text-[10.5px]">
									<button
										type="button"
										aria-expanded={isExpanded}
										aria-label="Toggle {minName} endpoints"
										onclick={() => toggleExpandMineral(minName)}
										class="flex h-4 w-4 shrink-0 items-center justify-center rounded-2xs text-[9px] text-[var(--text-muted)] hover:bg-[var(--bg-app)] hover:text-[var(--text-primary)]"
									>
										{isExpanded ? '▾' : '▸'}
									</button>
									{#if swatch}
										<span
											class="inline-block h-2.5 w-2.5 shrink-0 rounded-[2px]"
											style="background:{swatch.fill}; border:1px solid {swatch.stroke};"
										></span>
									{/if}
									<span class="min-w-0 flex-1 truncate font-medium text-[var(--text-primary)]">
										{minName}
										{#if isCustomEp}
											<span class="ml-0.5 text-[9px] text-[var(--accent-primary)]" title="Custom endpoints applied">•</span>
										{/if}
									</span>
									<select
										aria-label="{minName} flag gate"
										value={gateVal}
										onchange={(e) =>
											setMineralGate(
												minName,
												(e.currentTarget as HTMLSelectElement).value as
													| 'always'
													| 'tight_only'
													| 'coal_only'
											)}
										class="h-5 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[9.5px] text-[var(--text-secondary)]"
									>
										<option value="always">Always</option>
										<option value="tight_only">Tight only</option>
										<option value="coal_only">Coal only</option>
									</select>
									<div class="flex items-center gap-0.5" title="Maximum volume cap (%)">
										<input
											type="number"
											min="1"
											max="100"
											step="5"
											aria-label="{minName} maximum volume percent"
											value={getMineralMaxPct(minName)}
											onchange={(e) =>
												setMineralMaxPct(
													minName,
													Number((e.currentTarget as HTMLInputElement).value)
												)}
											class="mono-num h-5 w-11 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-right text-[9.5px] text-[var(--text-primary)]"
										/>
										<span class="text-[9px] text-[var(--text-muted)]">%</span>
									</div>
									<button
										type="button"
										disabled={mmScopeMinerals.length <= 1}
										aria-label="Remove {minName}"
										onclick={() => toggleMineral(minName)}
										class="flex h-4 w-4 shrink-0 items-center justify-center rounded-2xs text-[11px] text-[var(--text-muted)] hover:bg-rose-500/10 hover:text-rose-600 disabled:opacity-30"
									>
										×
									</button>
								</div>
								{#if isExpanded}
									<div class="border-t border-[var(--border-hairline)] bg-[var(--bg-app)]/60 px-1.5 py-1.5">
										<div class="grid grid-cols-2 gap-1.5 text-[9.5px]">
											<label class="flex items-center justify-between gap-1 text-[var(--text-secondary)]">
												<span>RHOB <span class="text-[8.5px] text-[var(--text-muted)]">g/cc</span></span>
												<input
													type="number"
													step="0.01"
													placeholder={String(defEp.RHOB)}
													value={curEp.RHOB ?? ''}
													onchange={(e) =>
														setMineralEndpoint(
															minName,
															'RHOB',
															(e.currentTarget as HTMLInputElement).value
														)}
													class="mono-num h-5 w-14 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[9.5px] text-[var(--text-primary)]"
												/>
											</label>
											<label class="flex items-center justify-between gap-1 text-[var(--text-secondary)]">
												<span>NPHI <span class="text-[8.5px] text-[var(--text-muted)]">v/v</span></span>
												<input
													type="number"
													step="0.01"
													placeholder={String(defEp.NPHI)}
													value={curEp.NPHI ?? ''}
													onchange={(e) =>
														setMineralEndpoint(
															minName,
															'NPHI',
															(e.currentTarget as HTMLInputElement).value
														)}
													class="mono-num h-5 w-14 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[9.5px] text-[var(--text-primary)]"
												/>
											</label>
											<label class="flex items-center justify-between gap-1 text-[var(--text-secondary)]">
												<span>DTC <span class="text-[8.5px] text-[var(--text-muted)]">µs/ft</span></span>
												<input
													type="number"
													step="0.5"
													placeholder={String(defEp.DTC)}
													value={curEp.DTC ?? ''}
													onchange={(e) =>
														setMineralEndpoint(
															minName,
															'DTC',
															(e.currentTarget as HTMLInputElement).value
														)}
													class="mono-num h-5 w-14 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[9.5px] text-[var(--text-primary)]"
												/>
											</label>
											<label class="flex items-center justify-between gap-1 text-[var(--text-secondary)]">
												<span>GR <span class="text-[8.5px] text-[var(--text-muted)]">GAPI</span></span>
												<input
													type="number"
													step="5"
													placeholder={String(defEp.GR)}
													value={curEp.GR ?? ''}
													onchange={(e) =>
														setMineralEndpoint(
															minName,
															'GR',
															(e.currentTarget as HTMLInputElement).value
														)}
													class="mono-num h-5 w-14 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1 text-right text-[9.5px] text-[var(--text-primary)]"
												/>
											</label>
										</div>
										{#if isCustomEp}
											<div class="mt-1 flex justify-end">
												<button
													type="button"
													onclick={() => resetMineralEndpoint(minName)}
													class="text-[9px] font-medium text-[var(--accent-primary)] hover:underline"
												>
													Reset {minName} defaults
												</button>
											</div>
										{/if}
									</div>
								{/if}
							</div>
						{/each}
					</div>
				</div>

				<!-- Flag-Gated Sub-Models Strip -->
				<div class="mb-2 space-y-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5 text-[10px]">
					<div class="text-[9.5px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
						Flag-Gated Sub-Models
					</div>
					<label class="flex cursor-pointer items-center justify-between gap-1.5 text-[var(--text-primary)]">
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								checked={mmScopeGateCoal}
								onchange={(e) =>
									setScopeGateCoal((e.currentTarget as HTMLInputElement).checked)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Coal Flag → Coal sub-model (φ ≤ 0.02 v/v)</span>
						</span>
						{#if (mmActiveZoneQc?.coal_flag_rows ?? mmSummary?.coal_flag_rows) != null}
							<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
								{mmActiveZoneQc?.coal_flag_rows ?? mmSummary?.coal_flag_rows} pts
							</span>
						{/if}
					</label>
					<label class="flex cursor-pointer items-center justify-between gap-1.5 text-[var(--text-primary)]">
						<span class="flex items-center gap-1.5">
							<input
								type="checkbox"
								checked={mmScopeGateTight}
								onchange={(e) =>
									setScopeGateTight((e.currentTarget as HTMLInputElement).checked)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Tight Flag → Gate Calcite to tight streaks</span>
						</span>
						{#if (mmActiveZoneQc?.tight_flag_rows ?? mmSummary?.tight_flag_rows) != null}
							<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
								{mmActiveZoneQc?.tight_flag_rows ?? mmSummary?.tight_flag_rows} pts
							</span>
						{/if}
					</label>
				</div>

				<!-- Input Logs & Uncertainties Compact Table -->
				<div class="mb-2">
					<div class="mb-1 flex items-center justify-between text-[11px] font-medium text-[var(--text-secondary)]">
						<span>
							Input Logs &amp; Uncertainties
							<span class="mono-num text-[9.5px] text-[var(--text-muted)]">
								({mmScopeInputLogs.length === 0 ? `auto ${effectiveInputLogs.length}` : `${mmScopeInputLogs.length} active`})
							</span>
						</span>
						{#if mmScopeInputLogs.length > 0 || Object.keys(mmScopeUncertainties).length > 0}
							<button
								type="button"
								class="rounded-xs border border-[var(--border-hairline)] px-1.5 py-0.5 text-[9.5px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
								onclick={() => {
									if (mmActiveScopeZone) {
										const zc = ensureZoneConfig(mmActiveScopeZone);
										workbench.lithoParams.mmZoneConfigs = {
											...workbench.lithoParams.mmZoneConfigs,
											[mmActiveScopeZone]: { ...zc, inputLogs: [], toolUncertainties: {} }
										};
									} else {
										workbench.lithoParams.inputLogs = [];
										workbench.lithoParams.toolUncertainties = {};
									}
									executeLithoPoro(false);
								}}
							>
								Reset
							</button>
						{/if}
					</div>
					<div class="space-y-0.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1 text-[10px]">
						{#each mmLoadedInputLogs as log (log.mnemonic)}
							{@const isActive = effectiveInputLogs.includes(log.mnemonic)}
							{@const misfit = mmPerLogMisfitMap[log.mnemonic]}
							{@const defSig = DEFAULT_TOOL_SIGMA[log.mnemonic]}
							<div class="flex items-center gap-1.5 rounded-2xs px-1 py-0.5 {isActive ? 'bg-[var(--bg-surface)]' : 'opacity-60'}">
								<label class="flex min-w-[54px] cursor-pointer items-center gap-1 font-medium text-[var(--text-primary)]" title={log.label}>
									<input
										type="checkbox"
										checked={isActive}
										onchange={() => toggleInputLog(log.mnemonic)}
										class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
									/>
									<span>{log.mnemonic}</span>
								</label>
								{#if log.mnemonic === 'RT'}
									<span class="flex-1 text-[9.5px] text-[var(--text-muted)]">Stage 2 Sw (QC only)</span>
								{:else}
									<div class="flex items-center gap-0.5">
										<span class="text-[9px] text-[var(--text-muted)]">σ</span>
										<input
											type="number"
											step={log.step}
											min="0.001"
											aria-label="{log.mnemonic} uncertainty sigma in {log.unit}"
											placeholder={defSig != null ? String(defSig) : ''}
											value={mmScopeUncertainties[log.mnemonic] ?? ''}
											onchange={(e) =>
												setToolSigma(
													log.mnemonic,
													(e.currentTarget as HTMLInputElement).value
												)}
											class="mono-num h-5 w-13 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-right text-[9.5px] text-[var(--text-primary)]"
										/>
										<span class="text-[8.5px] text-[var(--text-muted)]">{log.unit}</span>
									</div>
									{#if log.mnemonic === 'DTC'}
										<select
											aria-label="Sonic forward model"
											value={mmScopeSonicModel}
											onchange={(e) =>
												setScopeSonicModel(
													(e.currentTarget as HTMLSelectElement).value as 'wyllie' | 'rhg'
												)}
											class="h-5 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[9px] text-[var(--text-secondary)]"
										>
											<option value="wyllie">Wyllie</option>
											<option value="rhg">RHG</option>
										</select>
									{/if}
									<span class="flex-1"></span>
									{#if misfit}
										<span
											class="mono-num text-[9.5px] font-semibold {Math.abs(misfit.bias_sigma) >= 3
												? 'text-rose-600'
												: Math.abs(misfit.bias_sigma) >= 1.5
													? 'text-amber-600'
													: 'text-emerald-600'}"
											title="Last-run signed bias (measured − model) / σ"
										>
											{misfit.bias_sigma > 0 ? '+' : ''}{fmtNum(misfit.bias_sigma, 1)}σ
										</span>
									{/if}
								{/if}
							</div>
						{/each}
					</div>
					{#if mmUnavailableInputLogs.length > 0}
						<button
							type="button"
							onclick={() => (mmShowUnavailableLogs = !mmShowUnavailableLogs)}
							class="mt-1 text-[9.5px] text-[var(--text-muted)] hover:text-[var(--text-secondary)]"
						>
							{mmShowUnavailableLogs ? '▾' : '▸'} {mmUnavailableInputLogs.length} unavailable logs ({mmUnavailableInputLogs.map((l) => l.mnemonic).join(', ')})
						</button>
					{/if}
				</div>

				{#if mmSummary}
					{@const qcChi2P50 = mmActiveZoneQc ? mmActiveZoneQc.chi2_p50 : mmSummary.chi2_p50}
					{@const qcChi2Mean = mmActiveZoneQc ? mmActiveZoneQc.chi2_mean : mmSummary.chi2_mean}
					{@const qcChi2Dof = mmActiveZoneQc ? mmActiveZoneQc.chi2_dof : mmSummary.chi2_dof}
					{@const qcRmsP50 = mmActiveZoneQc ? mmActiveZoneQc.misfit_rms_p50 : mmSummary.misfit_rms_p50}
					{@const qcSuccessRate = mmActiveZoneQc ? mmActiveZoneQc.success_rate : mmSummary.success_rate}
					<div class="mb-2.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-2">
						<div class="mb-1 flex items-center justify-between text-[11px] font-semibold text-[var(--text-primary)]">
							<span>
								Inversion Quality QC
								{#if mmActiveScopeZone && mmActiveZoneQc}
									<span class="font-normal text-[var(--accent-primary)]">
										· {mmActiveScopeZone} ({mmActiveZoneQc.n_rows} pts)
									</span>
								{/if}
							</span>
							{#if qcSuccessRate !== null && qcSuccessRate !== undefined}
								<span
									class="rounded-xs px-1 py-0.5 text-[9px] font-bold {qcSuccessRate >= 95
										? 'bg-emerald-500/15 text-emerald-600'
										: 'bg-amber-500/15 text-amber-600'}"
								>
									{fmtNum(qcSuccessRate, 0)}% converged
								</span>
							{/if}
						</div>
						<div class="grid grid-cols-2 gap-2 text-[10px]">
							<div
								class="flex flex-col"
								title="Σ(r/σ)² ÷ degrees of freedom (logs + closure − unknowns), using the solver's own weights. Median over depths; mean shown in brackets. Coal rows{(mmSummary.misfit_excluded_badhole_rows ?? 0) > 0 ? ' and interpolated/nulled badhole rows' : ''} are excluded. ~1 means residuals match tool precision; ≫1 usually means endpoint or model error."
							>
								<span class="text-[var(--text-muted)]">
									Reduced χ² (median{qcChi2Dof != null ? `, dof ${qcChi2Dof}` : ''})
								</span>
								<span
									class="mono-num text-xs font-semibold {qcChi2P50 == null
										? 'text-[var(--text-muted)]'
										: qcChi2P50 <= 1.5
											? 'text-emerald-600'
											: qcChi2P50 <= 3.0
												? 'text-amber-600'
												: 'text-rose-600'}"
								>
									{#if qcChi2P50 != null}
										{fmtNum(qcChi2P50, 2)}
										{#if qcChi2Mean != null}
											<span class="text-[9px] font-normal text-[var(--text-muted)]">(mean {fmtNum(qcChi2Mean, 1)})</span>
										{/if}
									{:else}
										— <span class="text-[9px] font-normal">(no redundancy)</span>
									{/if}
								</span>
							</div>
							<div
								class="flex flex-col"
								title="Root-mean-square of normalized residuals (measured − reconstructed) / σ over all finite logs. Median over depths."
							>
								<span class="text-[var(--text-muted)]">RMS Misfit (σ)</span>
								<span class="mono-num text-xs font-semibold text-[var(--text-primary)]">
									{qcRmsP50 != null ? `${fmtNum(qcRmsP50, 2)}σ` : '—'}
								</span>
							</div>
						</div>
						{#if mmPerLogMisfitList.length > 0}
							<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5 text-[10px]">
								<div class="mb-0.5 text-[var(--text-muted)]">
									Misfit by Log <span class="text-[9px]">(bias &gt; 0: measured reads higher than model)</span>
								</div>
								<table class="w-full">
									<thead>
										<tr class="text-left text-[9px] text-[var(--text-muted)]">
											<th class="font-medium">Log</th>
											<th class="text-right font-medium">σ</th>
											<th class="text-right font-medium">RMS</th>
											<th class="text-right font-medium">Bias</th>
											<th class="text-right font-medium">Share</th>
										</tr>
									</thead>
									<tbody>
										{#each mmPerLogMisfitList as pl (pl.log)}
											<tr class="mono-num">
												<td class="font-semibold text-[var(--text-primary)]">{pl.log}</td>
												<td class="text-right text-[var(--text-muted)]">{pl.sigma != null ? fmtNum(pl.sigma, pl.sigma < 1 ? 3 : 1) : '—'}</td>
												<td class="text-right {pl.rms_sigma > 3 ? 'text-rose-600' : pl.rms_sigma > 1.5 ? 'text-amber-600' : 'text-emerald-600'}">
													{fmtNum(pl.rms_sigma, 2)}σ
												</td>
												<td class="text-right text-[var(--text-primary)]">{pl.bias_sigma > 0 ? '+' : ''}{fmtNum(pl.bias_sigma, 2)}σ</td>
												<td class="text-right font-semibold {pl.share_pct >= 40 ? 'text-rose-600' : 'text-[var(--text-primary)]'}">{fmtNum(pl.share_pct, 0)}%</td>
											</tr>
										{/each}
									</tbody>
								</table>
							</div>
						{/if}
						{#if !mmActiveScopeZone && mmSummary.by_zone && Object.keys(mmSummary.by_zone).length > 1}
							<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5 text-[9.5px]">
								<div class="mb-0.5 text-[var(--text-muted)]">Misfit by Zone (click to inspect/override)</div>
								<div class="flex flex-wrap gap-1">
									{#each Object.entries(mmSummary.by_zone) as [zKey, zQc] (zKey)}
										<button
											type="button"
											onclick={() => (workbench.lithoParams.mmActiveZone = zKey)}
											class="mono-num inline-flex items-center gap-1 rounded-2xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 hover:border-[var(--accent-primary)]"
										>
											<span class="font-medium text-[var(--text-primary)]">{zKey}</span>
											<span
												class="font-semibold {zQc.misfit_rms_p50 == null
													? 'text-[var(--text-muted)]'
													: zQc.misfit_rms_p50 <= 1.2
														? 'text-emerald-600'
														: zQc.misfit_rms_p50 <= 2.5
															? 'text-amber-600'
															: 'text-rose-600'}"
											>
												{zQc.misfit_rms_p50 != null ? `${fmtNum(zQc.misfit_rms_p50, 1)}σ` : '—'}
											</span>
										</button>
									{/each}
								</div>
							</div>
						{/if}
						{#if mmSummary.rt_curve}
							<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5 grid grid-cols-3 gap-1 text-[10px]">
								<div class="flex flex-col">
									<span class="text-[var(--text-muted)]">Resistivity</span>
									<span class="mono-num text-[11px] font-semibold text-[var(--text-primary)]">
										{mmSummary.rt_curve}
									</span>
								</div>
								<div class="flex flex-col">
									<span
										class="text-[var(--text-muted)]"
										title="SWT_MM from the inversion's stage-2 partition with default Rw / a / m / n. QC only; the Saturation step owns SWT."
									>
										{mmSummary.sw_curve ?? 'SWT_MM'} (QC only)
									</span>
									<span class="mono-num text-[11px] font-semibold text-blue-600">
										{mmSummary.sw_mean != null ? `${fmtNum(mmSummary.sw_mean * 100, 1)}%` : '—'}
									</span>
								</div>
								<div class="flex flex-col">
									<span class="text-[var(--text-muted)]">Fluids (v/v)</span>
									<span class="mono-num text-[10px] font-semibold {(mmSummary.voil_mean ?? 0) > 0.001 || (mmSummary.vgas_mean ?? 0) > 0.001 ? 'text-emerald-600' : 'text-[var(--text-muted)]'}">
										{#if (mmSummary.vgas_mean ?? 0) > 0.005 && (mmSummary.voil_mean ?? 0) > 0.005}
											Oil {fmtNum(mmSummary.voil_mean ?? 0, 2)} | Gas {fmtNum(mmSummary.vgas_mean ?? 0, 2)}
										{:else if (mmSummary.vgas_mean ?? 0) > 0.005}
											Gas {fmtNum(mmSummary.vgas_mean ?? 0, 3)}
										{:else if (mmSummary.voil_mean ?? 0) > 0.005}
											Oil {fmtNum(mmSummary.voil_mean ?? 0, 3)}
										{:else}
											Water-filled
										{/if}
									</span>
								</div>
							</div>
						{/if}
						{#if mmSummary.n_equations != null && mmSummary.n_unknowns != null}
							<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5 grid grid-cols-3 gap-1 text-[10px]">
								<div class="flex flex-col">
									<span class="text-[var(--text-muted)]">Equations / Unknowns</span>
									<span
										class="mono-num text-[11px] font-semibold {mmSummary.n_equations < mmSummary.n_unknowns
											? 'text-rose-600'
											: mmSummary.n_equations === mmSummary.n_unknowns
												? 'text-amber-600'
												: 'text-emerald-600'}"
									>
										{mmSummary.n_equations} / {mmSummary.n_unknowns}
									</span>
								</div>
								<div class="flex flex-col">
									<span class="text-[var(--text-muted)]">Low-Confidence Rows</span>
									<span class="mono-num text-[11px] font-semibold {(mmSummary.low_conf_rows ?? 0) > 0 ? 'text-amber-600' : 'text-[var(--text-primary)]'}">
										{mmSummary.low_conf_rows ?? 0}{mmSummary.low_conf_pct != null ? ` (${fmtNum(mmSummary.low_conf_pct, 1)}%)` : ''}
									</span>
								</div>
								<div class="flex flex-col">
									<span class="text-[var(--text-muted)]">Badhole De-weighted</span>
									<span
										class="mono-num text-[11px] font-semibold text-[var(--text-primary)]"
										title={mmSummary.bad_hole_channel_weights
											? Object.entries(mmSummary.bad_hole_channel_weights)
													.map(([k, v]) => `${k} ×${v}`)
													.join(', ')
											: ''}
									>
										{mmSummary.badhole_deweighted_rows ?? 0} pts
									</span>
								</div>
							</div>
						{/if}
						{#if mmRemediationHints.length > 0}
							<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5">
								<div class="mb-1 text-[9px] font-medium text-[var(--text-muted)]">
									Quick Refinements (click to stage, then Run)
								</div>
								<div class="flex flex-wrap gap-1">
									{#each mmRemediationHints as hint (hint.id)}
										<button
											type="button"
											onclick={hint.apply}
											class="rounded-xs border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[9.5px] font-medium text-amber-700 hover:bg-amber-500/20 dark:text-amber-300"
										>
											{hint.label}
										</button>
									{/each}
								</div>
							</div>
						{/if}
						{#if mmSummary.input_provenance && mmSummary.input_provenance.length > 0}
							<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5 text-[10px]">
								<div class="mb-0.5 text-[var(--text-muted)]">Input Curves Used</div>
								<div class="flex flex-wrap gap-1">
									{#each mmSummary.input_provenance as p (p.log)}
										<span
											class="mono-num rounded-xs border px-1 py-0.5 text-[9.5px] {p.source === 'hc_corrected'
												? 'border-emerald-300 bg-emerald-50 text-emerald-700'
												: p.source === 'enhanced'
													? 'border-sky-300 bg-sky-50 text-sky-700'
													: p.used
														? 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
														: 'border-rose-300 bg-rose-50 text-rose-700 line-through'}"
											title={[
												`${p.log} ← ${p.column ?? 'missing'} (${p.source})`,
												p.conditioning.length ? `conditioning: ${p.conditioning.join(', ')}` : '',
												p.badhole_spliced_rows ? `badhole reconstructed: ${p.badhole_spliced_rows} pts` : '',
												p.barite_masked_rows ? `barite masked: ${p.barite_masked_rows} pts` : '',
												`finite: ${p.finite_rows} pts`
											]
												.filter(Boolean)
												.join('\n')}
										>
											{p.log}{p.column && p.column !== p.log ? `←${p.column}` : ''}{p.badhole_spliced_rows
												? ` ·BH ${p.badhole_spliced_rows}`
												: ''}{p.barite_masked_rows ? ` ·Ba ${p.barite_masked_rows}` : ''}
										</span>
									{/each}
								</div>
							</div>
						{/if}
						{#if mmSummary.warnings && mmSummary.warnings.length > 0}
							<ul class="mt-1.5 space-y-0.5 rounded-xs border border-amber-200 bg-amber-50/60 px-1.5 py-1 text-[10px] leading-snug text-amber-800">
								{#each mmSummary.warnings as w, wi (wi)}
									<li>⚠ {w}</li>
								{/each}
							</ul>
						{/if}
					</div>
				{/if}

				<NumericScrubber
					label="Porosity Ceiling (φ_max)"
					bind:value={workbench.lithoParams.phiMax}
					unit="v/v"
					min={0.05}
					max={0.60}
					step={0.01}
					decimals={2}
					onrun={() => executeLithoPoro(false)}
				/>
				<p class="mb-2 text-[10px] text-[var(--text-secondary)]">
					Simplex total porosity ceiling (default 0.40). Prevents porosity runaway in tight sands and carbonates.
				</p>

				<div class="mb-2.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1.5">
					<label class="flex items-center gap-2 cursor-pointer text-xs font-medium text-[var(--text-primary)]">
						<input
							type="checkbox"
							bind:checked={workbench.lithoParams.linearizePef}
							onchange={() => executeLithoPoro(false)}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Linearize PEF (U = PEF × RHOB)</span>
					</label>
					<p class="mt-1 text-[10px] text-[var(--text-secondary)]">
						Converts non-linear PEF (b/e) into volumetric cross-section U (b/cm³) for exact physical superposition.
					</p>
				</div>
			{/if}

			{#if workbench.lithoParams.model === 'vsh_gr' && workbench.lithoParams.gammaSource !== 'gr'}
				<p class="text-[10px] text-[var(--text-secondary)]">GR endpoints below are used for GR-based log corrections and badhole fallback, not the selected gamma calibration.</p>
			{/if}
			<NumericScrubber
				label="GR Clean (Vsh=0)"
				bind:value={workbench.lithoParams.grClean}
				unit="gAPI"
				min={0}
				max={80}
				step={1.0}
				onrun={() => executeLithoPoro(false)}
			/>
			<NumericScrubber
				label="GR Shale (Vsh=1)"
				bind:value={workbench.lithoParams.grClay}
				unit="gAPI"
				min={50}
				max={250}
				step={2.0}
				onrun={() => executeLithoPoro(false)}
			/>
			{#if workbench.lithoParams.model === 'carbonate'}
				{#if workbench.lithoParams.carbonateModel === 'double' || workbench.lithoParams.carbonateType === 'limestone'}
					<NumericScrubber
						label="NPHI Dry Calcite"
						bind:value={workbench.lithoParams.dryCalcNphi}
						unit="v/v"
						min={-0.08}
						max={0.15}
						step={0.005}
						onrun={() => executeLithoPoro(false)}
					/>
					<NumericScrubber
						label="RHOB Dry Calcite"
						bind:value={workbench.lithoParams.dryCalcRhob}
						unit="g/cc"
						min={2.6}
						max={2.85}
						step={0.01}
						onrun={() => executeLithoPoro(false)}
					/>
				{/if}
				{#if workbench.lithoParams.carbonateModel === 'double' || workbench.lithoParams.carbonateType === 'dolostone'}
					<NumericScrubber
						label="NPHI Dry Dolomite"
						bind:value={workbench.lithoParams.dryDoloNphi}
						unit="v/v"
						min={-0.05}
						max={0.15}
						step={0.005}
						onrun={() => executeLithoPoro(false)}
					/>
					<NumericScrubber
						label="RHOB Dry Dolomite"
						bind:value={workbench.lithoParams.dryDoloRhob}
						unit="g/cc"
						min={2.72}
						max={3.0}
						step={0.01}
						onrun={() => executeLithoPoro(false)}
					/>
				{/if}
				{#if workbench.lithoParams.carbonateModel === 'double' && workbench.lithoParams.carbonateMethod === 'den_pef'}
					<div class="mt-1 border-t border-[var(--border-hairline)] pt-1">
						<span class="text-[10.5px] font-semibold text-[var(--text-secondary)]">PEF Endpoints (b/e)</span>
						<NumericScrubber
							label="PEF Calcite"
							bind:value={workbench.lithoParams.pefCalc}
							unit="b/e"
							min={4.0}
							max={6.0}
							step={0.02}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
						<NumericScrubber
							label="PEF Dolomite"
							bind:value={workbench.lithoParams.pefDolo}
							unit="b/e"
							min={2.2}
							max={4.2}
							step={0.02}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
						<NumericScrubber
							label="PEF Clay"
							bind:value={workbench.lithoParams.pefClay}
							unit="b/e"
							min={1.0}
							max={5.0}
							step={0.05}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
						<NumericScrubber
							label="PEF Fluid"
							bind:value={workbench.lithoParams.pefFluid}
							unit="b/e"
							min={0.05}
							max={1.5}
							step={0.02}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
					</div>
				{/if}
			{:else}
				<NumericScrubber
					label="NPHI Clean Sand"
					bind:value={workbench.lithoParams.drySandNphi}
					unit="v/v"
					min={-0.1}
					max={0.3}
					step={0.005}
					onrun={() => executeLithoPoro(false)}
				/>
				<NumericScrubber
					label="RHOB Clean Sand"
					bind:value={workbench.lithoParams.drySandRhob}
					unit="g/cc"
					min={2.4}
					max={2.9}
					step={0.01}
					onrun={() => executeLithoPoro(false)}
				/>
			{/if}
			{#if workbench.lithoParams.model === 'ssc'}
				<NumericScrubber
					label="NPHI Dry Silt"
					bind:value={workbench.lithoParams.drySiltNphi}
					unit="v/v"
					disabled={true}
					min={-0.05}
					max={0.45}
					step={0.005}
					onrun={() => executeLithoPoro(false)}
				/>
				<NumericScrubber
					label="RHOB Dry Silt"
					bind:value={workbench.lithoParams.drySiltRhob}
					unit="g/cc"
					disabled={true}
					min={2.4}
					max={2.9}
					step={0.01}
					onrun={() => executeLithoPoro(false)}
				/>
			{/if}
			<NumericScrubber
				label="NPHI Dry Clay"
				bind:value={workbench.lithoParams.dryClayNphi}
				unit="v/v"
				min={0.1}
				max={0.65}
				step={0.005}
				onrun={() => executeLithoPoro(false)}
			/>
			<NumericScrubber
				label="RHOB Dry Clay"
				bind:value={workbench.lithoParams.dryClayRhob}
				unit="g/cc"
				min={2.4}
				max={2.95}
				step={0.01}
				onrun={() => executeLithoPoro(false)}
			/>
			{#if workbench.lithoParams.model === 'ssc'}
				<NumericScrubber
					label="Silt Line Angle"
					bind:value={workbench.lithoParams.siltLineAngle}
					unit="deg"
					min={95}
					max={160}
					step={0.5}
					onchange={() => workbench.updateSiltEndpointFromAngle()}
					onrun={() => executeLithoPoro(false)}
				/>
			{/if}
			<div class="mt-1.5 border-t border-[var(--border-hairline)] pt-1.5">
				<div class="mb-0.5 flex items-center justify-between gap-1">
					<span class="text-[10.5px] font-semibold text-[var(--text-secondary)]">
						Fluid Point (Saline WBM / OBM)
					</span>
					<div class="flex items-center gap-1">
						<button
							type="button"
							title="Reset Fluid Point to standard freshwater (NPHI = 1.00, RHOB = 1.00 g/cc)"
							onclick={() => {
								workbench.lithoParams.fluidNphi = 1.0;
								workbench.lithoParams.fluidRhob = 1.0;
								workbench.updateSiltEndpointFromAngle();
								executeLithoPoro(false);
							}}
							class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[9.5px] font-medium text-[var(--text-secondary)] hover:bg-slate-100"
						>
							Fresh
						</button>
						<button
							type="button"
							title="Set Fluid Point (HI_mf, ρ_mf) from active mud filtrate (Hole Sections / Header / Env Corr)"
							onclick={() => {
								const filt = resolveHcQcFiltrate(
									wellData.holeSections,
									wellData.header,
									workbench.envCorrParams,
									workbench.lithoParams.rhoWater
								);
								const rhoMf = filt.mudFiltrateDensity ?? 1.0;
								const salFrac =
									filt.mudType === 'WBM'
										? Math.max(0, Math.min(0.35, (filt.mudFiltrateSalinity ?? 0) / 1_000_000))
										: 0;
								const hiMf = filt.mudType === 'WBM' ? rhoMf * (1 - salFrac) : 1.0;
								workbench.lithoParams.fluidNphi = Number(hiMf.toFixed(2));
								workbench.lithoParams.fluidRhob = Number(rhoMf.toFixed(2));
								workbench.updateSiltEndpointFromAngle();
								executeLithoPoro(false);
							}}
							class="rounded-xs border border-blue-200 bg-blue-50/80 px-1.5 py-0.5 text-[9.5px] font-semibold text-blue-700 hover:bg-blue-100"
						>
							From Filtrate
						</button>
						{#if medianVisibleCurve('RHO_W') !== null && medianVisibleCurve('HI_W') !== null}
							<button
								type="button"
								title="Set Fluid Point to median in-situ brine (HI_W, RHO_W) from Dynamic P-T modeling"
								onclick={() => {
									const rw = medianVisibleCurve('RHO_W');
									const hw = medianVisibleCurve('HI_W');
									if (rw !== null && hw !== null) {
										workbench.lithoParams.fluidNphi = Number(hw.toFixed(2));
										workbench.lithoParams.fluidRhob = Number(rw.toFixed(2));
										workbench.updateSiltEndpointFromAngle();
										executeLithoPoro(false);
									}
								}}
								class="rounded-xs border border-emerald-200 bg-emerald-50/80 px-1.5 py-0.5 text-[9.5px] font-semibold text-emerald-800 hover:bg-emerald-100"
							>
								From Brine
							</button>
						{/if}
					</div>
				</div>
				<NumericScrubber
					label="NPHI Fluid (HI_fl)"
					bind:value={workbench.lithoParams.fluidNphi}
					unit="v/v"
					min={0.6}
					max={1.15}
					step={0.01}
					decimals={2}
					onchange={() => workbench.updateSiltEndpointFromAngle()}
					onrun={() => executeLithoPoro(false)}
				/>
				<NumericScrubber
					label="RHOB Fluid (ρ_fl)"
					bind:value={workbench.lithoParams.fluidRhob}
					unit="g/cc"
					min={0.6}
					max={1.35}
					step={0.01}
					decimals={2}
					onchange={() => workbench.updateSiltEndpointFromAngle()}
					onrun={() => executeLithoPoro(false)}
				/>
			</div>
		</ParameterSection>

		<ParameterSection
			title="Special Lithology Flags"
			badge={specialFlagsBadge}
		>
			<div class="mb-2 grid grid-cols-2 gap-1">
				<button
					type="button"
					onclick={() => (specialFlagTab = 'coal')}
					class="h-6 rounded-xs border px-1.5 text-[10.5px] font-semibold transition-colors {specialFlagTab ===
					'coal'
						? 'border-slate-700 bg-slate-800 text-white'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
				>
					Coal{workbench.lithoParams.enableCoalFlagging ? ' ●' : ''}
				</button>
				<button
					type="button"
					onclick={() => (specialFlagTab = 'tight')}
					class="h-6 rounded-xs border px-1.5 text-[10.5px] font-semibold transition-colors {specialFlagTab ===
					'tight'
						? 'border-sky-700 bg-sky-700 text-white'
						: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
				>
					Tight / Cement{workbench.lithoParams.enableTightFlagging ? ' ●' : ''}
				</button>
			</div>

			{#if specialFlagTab === 'coal'}
			<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
				<input
					type="checkbox"
					bind:checked={workbench.lithoParams.enableCoalFlagging}
					onchange={() => executeLithoPoro(false)}
					class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
				/>
				<span>Enable Coal Flagging (VCOAL / Φ=0)</span>
			</label>

			{#if workbench.lithoParams.enableCoalFlagging}
				<NumericScrubber
					label="Max Bulk Density (RHOB)"
					bind:value={workbench.lithoParams.coalRhobMax}
					unit="g/cc"
					min={1.2}
					max={2.3}
					step={0.02}
					onrun={() => executeLithoPoro(false)}
				/>
				<NumericScrubber
					label="Min Neutron (NPHI)"
					bind:value={workbench.lithoParams.coalNphiMin}
					unit="v/v"
					min={0.15}
					max={0.65}
					step={0.01}
					onrun={() => executeLithoPoro(false)}
				/>
				<NumericScrubber
					label="Trend Deviation Factor"
					bind:value={workbench.lithoParams.coalTrendFactor}
					min={0.0}
					max={0.25}
					step={0.01}
					decimals={2}
					onrun={() => executeLithoPoro(false)}
				/>
				<NumericScrubber
					label="Rolling Window"
					bind:value={workbench.lithoParams.coalWindowSize}
					unit="pts"
					min={5}
					max={101}
					step={2}
					decimals={0}
					onrun={() => executeLithoPoro(false)}
				/>
				<NumericScrubber
					label="Boundary Buffer"
					bind:value={workbench.lithoParams.coalBufferPts}
					unit="pts"
					min={0}
					max={5}
					step={1}
					decimals={0}
					onrun={() => executeLithoPoro(false)}
				/>
				<NumericScrubber
					label="Gap Bridging"
					bind:value={workbench.lithoParams.coalBridgeGap}
					unit="pts"
					min={0}
					max={6}
					step={1}
					decimals={0}
					onrun={() => executeLithoPoro(false)}
				/>
				<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
					<input
						type="checkbox"
						bind:checked={workbench.lithoParams.coalAdaptiveShoulder}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						onchange={() => executeLithoPoro(false)}
					/>
					<span>Adaptive Shoulder Recovery</span>
				</label>
				<div class="mt-1 space-y-1 border-t border-[var(--border-hairline)] pt-1.5">
					<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
						<input
							type="checkbox"
							bind:checked={workbench.lithoParams.coalExcludeWashout}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							onchange={() => executeLithoPoro(false)}
						/>
						<span>Exclude Washouts (DCALI / DRHO Guard)</span>
					</label>
					{#if workbench.lithoParams.coalExcludeWashout}
						<NumericScrubber
							label="Washout DCALI Cutoff"
							bind:value={workbench.lithoParams.coalWashoutDcali}
							unit="in"
							min={0.5}
							max={10.0}
							step={0.25}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
						<NumericScrubber
							label="Max |DRHO| Standoff"
							bind:value={workbench.lithoParams.coalDrhoMax}
							unit="g/cc"
							min={0.05}
							max={0.5}
							step={0.01}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
					{/if}
					<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
						<input
							type="checkbox"
							bind:checked={workbench.lithoParams.coalUseGrGuard}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							onchange={() => executeLithoPoro(false)}
						/>
						<span>Exclude High-GR Shales (Max GR/CGR Guard)</span>
					</label>
					{#if workbench.lithoParams.coalUseGrGuard}
						<NumericScrubber
							label="Max GR / CGR for Coal"
							bind:value={workbench.lithoParams.coalGrMax}
							unit="gAPI"
							min={30}
							max={180}
							step={5}
							decimals={0}
							onrun={() => executeLithoPoro(false)}
						/>
					{/if}
					<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
						<input
							type="checkbox"
							bind:checked={workbench.lithoParams.coalUseRtGuard}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							onchange={() => executeLithoPoro(false)}
						/>
						<span>Require High Resistivity (Min RT Guard)</span>
					</label>
					{#if workbench.lithoParams.coalUseRtGuard}
						<NumericScrubber
							label="Min Deep RT for Coal"
							bind:value={workbench.lithoParams.coalRtMin}
							unit="Ω·m"
							min={1.0}
							max={100.0}
							step={0.5}
							decimals={1}
							onrun={() => executeLithoPoro(false)}
						/>
						<NumericScrubber
							label="Thin-Bed RT Contrast"
							bind:value={workbench.lithoParams.coalRtContrastMin}
							unit="×"
							min={0.0}
							max={5.0}
							step={0.1}
							decimals={1}
							onrun={() => executeLithoPoro(false)}
						/>
					{/if}
					{#if coalSummary && (coalSummary.candidates > 0 || coalSummary.final_count > 0)}
						<div
							class="mt-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[10px] text-[var(--text-secondary)]"
						>
							<div class="flex items-center justify-between font-medium text-[var(--text-primary)]">
								<span>Coal QC Summary</span>
								<span class="mono-num">{coalSummary.final_count} pts flagged</span>
							</div>
							<div class="mono-num mt-0.5 flex flex-wrap gap-x-2 gap-y-0.5 text-[9.5px]">
								<span>Cand: {coalSummary.candidates}</span>
								{#if coalSummary.rejected_washout > 0}
									<span class="text-amber-700">-{coalSummary.rejected_washout} washout</span>
								{/if}
								{#if coalSummary.rejected_gr > 0}
									<span class="text-amber-700">-{coalSummary.rejected_gr} high-GR</span>
								{/if}
								{#if coalSummary.rejected_rt > 0}
									<span class="text-amber-700">-{coalSummary.rejected_rt} low-RT</span>
								{/if}
								{#if coalSummary.rescued_washout_coal > 0}
									<span class="text-emerald-700">+{coalSummary.rescued_washout_coal} confirmed WO coal</span>
								{/if}
							</div>
						</div>
					{/if}
				</div>
			{/if}
			{:else}
				<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
					<input
						type="checkbox"
						bind:checked={workbench.lithoParams.enableTightFlagging}
						onchange={() => executeLithoPoro(false)}
						class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
					/>
					<span>Enable Tight / Cement Flagging (TIGHT_FLAG)</span>
				</label>

				{#if workbench.lithoParams.enableTightFlagging}
					<div class="mt-1 grid grid-cols-[1fr_132px] items-center gap-x-2 py-0.5">
						<label for="tight-mineral-select" class="text-xs font-medium text-[var(--text-primary)]">Cement Mineral</label>
						<select
							id="tight-mineral-select"
							bind:value={workbench.lithoParams.tightMineral}
							onchange={() => executeLithoPoro(false)}
							class="h-6.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[11px] font-medium text-[var(--text-primary)]"
						>
							<option value="CALCITE">Calcite (VCALC)</option>
							<option value="DOLOMITE">Dolomite (VDOLO)</option>
							<option value="ANHYDRITE">Anhydrite (VANHY)</option>
							<option value="ANKERITE">Ankerite (VANKE)</option>
							<option value="SIDERITE">Siderite (VSIDE)</option>
							<option value="KEEP">Keep Model Litho</option>
							<option value="AUTO">Auto (RHOMAA + PEF)</option>
						</select>
					</div>
					<div class="mt-1 grid grid-cols-[1fr_132px] items-center gap-x-2 py-0.5">
						<label for="tight-litho-mode-select" class="text-xs font-medium text-[var(--text-primary)]">Matrix Partition</label>
						<select
							id="tight-litho-mode-select"
							bind:value={workbench.lithoParams.tightLithoMode}
							onchange={() => executeLithoPoro(false)}
							class="h-6.5 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-[11px] font-medium text-[var(--text-primary)]"
						>
							<option value="replace_matrix">Replace Matrix (100%)</option>
							<option value="pore_filling_fixed">Pore-Fill (Fixed IGV)</option>
							<option value="pore_filling_sonic_density">Pore-Fill (Sonic-Density)</option>
							<option value="keep">Flag Only (Keep Litho)</option>
						</select>
					</div>
					{#if workbench.lithoParams.tightLithoMode === 'pore_filling_fixed' || workbench.lithoParams.tightLithoMode === 'pore_filling_sonic_density'}
						<NumericScrubber
							label={workbench.lithoParams.tightLithoMode === 'pore_filling_sonic_density'
								? 'Fallback IGV Cement Frac'
								: 'Fixed IGV Cement Frac'}
							bind:value={workbench.lithoParams.tightCementFraction}
							unit="v/v"
							min={0.05}
							max={1.0}
							step={0.05}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
					{/if}
					{#if workbench.lithoParams.tightLithoMode === 'pore_filling_sonic_density'}
						<NumericScrubber
							label="Max Cement Frac (IGV Cap)"
							bind:value={workbench.lithoParams.tightCementMaxFraction}
							unit="v/v"
							min={0.15}
							max={1.0}
							step={0.05}
							decimals={2}
							onrun={() => executeLithoPoro(false)}
						/>
					{/if}
					<NumericScrubber
						label="Min Bulk Density (RHOB)"
						bind:value={workbench.lithoParams.tightRhobMin}
						unit="g/cc"
						min={2.4}
						max={3.5}
						step={0.01}
						decimals={2}
						onrun={() => executeLithoPoro(false)}
					/>
					<NumericScrubber
						label="Max Neutron (NPHI)"
						bind:value={workbench.lithoParams.tightNphiMax}
						unit="v/v"
						min={-0.02}
						max={0.25}
						step={0.01}
						decimals={2}
						onrun={() => executeLithoPoro(false)}
					/>
					<NumericScrubber
						label="Min App. Matrix (RHOMAA)"
						bind:value={workbench.lithoParams.tightRhomaaMin}
						unit="g/cc"
						min={2.6}
						max={3.5}
						step={0.01}
						decimals={2}
						onrun={() => executeLithoPoro(false)}
					/>
					<NumericScrubber
						label="Gap Bridging"
						bind:value={workbench.lithoParams.tightBridgeGap}
						unit="pts"
						min={0}
						max={5}
						step={1}
						decimals={0}
						onrun={() => executeLithoPoro(false)}
					/>

					<div class="mt-1 space-y-1 border-t border-[var(--border-hairline)] pt-1.5">
						<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.tightExcludeBadhole}
								onchange={() => executeLithoPoro(false)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
							/>
							<span>Exclude Badhole Intervals</span>
						</label>
						<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.tightUseGrGuard}
								onchange={() => executeLithoPoro(false)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
							/>
							<span>Exclude High-GR Shales (Max GR/CGR Guard)</span>
						</label>
						{#if workbench.lithoParams.tightUseGrGuard}
							<NumericScrubber
								label="Max GR / CGR for Tight"
								bind:value={workbench.lithoParams.tightGrMax}
								unit="gAPI"
								min={20}
								max={150}
								step={5}
								decimals={0}
								onrun={() => executeLithoPoro(false)}
							/>
							<label
								class="ml-4 flex items-center gap-2 py-0.5 text-[11px] font-medium cursor-pointer text-[var(--text-secondary)]"
								title="Reject high-GR rows only when NPHI confirms shale hydrogen content, preserving low-NPHI micaceous/arkosic cemented sandstones"
							>
								<input
									type="checkbox"
									bind:checked={workbench.lithoParams.tightUseGrShaleNphi}
									onchange={() => executeLithoPoro(false)}
									class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
								/>
								<span>Confirm Shale via NPHI (Micaceous-Safe)</span>
							</label>
							{#if workbench.lithoParams.tightUseGrShaleNphi}
								<NumericScrubber
									label="Min Shale NPHI for GR Guard"
									bind:value={workbench.lithoParams.tightGrShaleNphiMin}
									unit="v/v"
									min={0.05}
									max={0.3}
									step={0.01}
									decimals={2}
									onrun={() => executeLithoPoro(false)}
								/>
							{/if}
						{/if}
						<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.tightUsePefGuard}
								onchange={() => executeLithoPoro(false)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
							/>
							<span>Require High PEF (Auto-Skips Barite)</span>
						</label>
						{#if workbench.lithoParams.tightUsePefGuard}
							<NumericScrubber
								label="Min PEF"
								bind:value={workbench.lithoParams.tightPefMin}
								unit="b/e"
								min={1.5}
								max={8.0}
								step={0.1}
								decimals={1}
								onrun={() => executeLithoPoro(false)}
							/>
						{/if}
						<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.tightUseRtGuard}
								onchange={() => executeLithoPoro(false)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
							/>
							<span>Require High Resistivity (Pyrite Guard)</span>
						</label>
						{#if workbench.lithoParams.tightUseRtGuard}
							<NumericScrubber
								label="Min Deep RT"
								bind:value={workbench.lithoParams.tightRtMin}
								unit="Ω·m"
								min={1.0}
								max={100.0}
								step={0.5}
								decimals={1}
								onrun={() => executeLithoPoro(false)}
							/>
						{/if}
						<label class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer">
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.tightUseDtcGuard}
								onchange={() => executeLithoPoro(false)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
							/>
							<span>Require Fast Sonic (Max DTC Guard)</span>
						</label>
						<label
							class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer"
							title="Also promote fast-sonic dense beds (DTC ≤ Max DTC, NPHI ≤ Max NPHI, RHOB ≥ Min Sonic RHOB) to catch K-feldspar-bearing calcite doggers with RHOB < 2.66 g/cc"
						>
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.tightSonicCandidate}
								onchange={() => executeLithoPoro(false)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
							/>
							<span>Sonic-Density Cement Candidate (DTC + RHOB)</span>
						</label>
						{#if workbench.lithoParams.tightUseDtcGuard || workbench.lithoParams.tightSonicCandidate}
							<NumericScrubber
								label="Max DTC"
								bind:value={workbench.lithoParams.tightDtcMax}
								unit="µs/ft"
								min={40}
								max={90}
								step={1}
								decimals={0}
								onrun={() => executeLithoPoro(false)}
							/>
						{/if}
						{#if workbench.lithoParams.tightSonicCandidate}
							<NumericScrubber
								label="Min RHOB (Sonic Candidate)"
								bind:value={workbench.lithoParams.tightRhobSonicMin}
								unit="g/cc"
								min={2.3}
								max={2.8}
								step={0.01}
								decimals={2}
								onrun={() => executeLithoPoro(false)}
							/>
						{/if}
						<label
							class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer"
							title="Default recomputes PHID/PHIT naturally using the cement grain density (preserving VCLAY); check to force PHIT = PHIE = 0"
						>
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.tightForceZeroPhi}
								onchange={() => executeLithoPoro(false)}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
							/>
							<span>Force Φ = 0 in Tight Streaks</span>
						</label>
						{#if !workbench.lithoParams.tightForceZeroPhi}
							<label
								class="flex items-center gap-2 py-0.5 text-xs font-medium cursor-pointer"
								title="Cap tight-streak PHIT/PHIE by Raymer-Hunt-Gardner sonic porosity when DTC is available to prevent shoulder-averaged RHOB phantom porosity"
							>
								<input
									type="checkbox"
									bind:checked={workbench.lithoParams.tightSonicPoroCap}
									onchange={() => executeLithoPoro(false)}
									class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-sky-700"
								/>
								<span>Cap Tight Φ by Sonic Porosity (RHG)</span>
							</label>
						{/if}
					</div>
				{/if}

				{#if tightSummary && (tightSummary.candidates > 0 || tightSummary.final_count > 0)}
					<div
						class="mt-1.5 rounded-xs border border-sky-200 bg-sky-50/60 px-2 py-1 text-[10px] text-sky-950"
					>
						<div class="flex items-center justify-between font-medium">
							<span>Tight / Cement QC Summary</span>
							<span class="mono-num font-semibold">{tightSummary.final_count} pts flagged</span>
						</div>
						<div class="mono-num mt-0.5 flex flex-wrap gap-x-2 gap-y-0.5 text-[9.5px] text-sky-900">
							{#if tightSummary.candidates > 0}
								<span>Cand: {tightSummary.candidates}</span>
							{/if}
							{#if (tightSummary.sonic_candidates ?? 0) > 0}
								<span class="text-emerald-700">+{tightSummary.sonic_candidates} sonic</span>
							{/if}
							{#if (tightSummary.rescued_badhole_tight ?? 0) > 0}
								<span class="text-emerald-700">+{tightSummary.rescued_badhole_tight} rescued BH</span>
							{/if}
							{#if tightSummary.barite_pef_inferred}
								<span class="text-amber-700">barite PEF skipped</span>
							{/if}
							{#if tightSummary.rejected_badhole > 0}
								<span class="text-amber-700">-{tightSummary.rejected_badhole} badhole</span>
							{/if}
							{#if tightSummary.rejected_gr > 0}
								<span class="text-amber-700">-{tightSummary.rejected_gr} high-GR</span>
							{/if}
							{#if tightSummary.rejected_pef > 0}
								<span class="text-amber-700">-{tightSummary.rejected_pef} low-PEF</span>
							{/if}
							{#if tightSummary.rejected_rt > 0}
								<span class="text-amber-700">-{tightSummary.rejected_rt} low-RT</span>
							{/if}
							{#if tightSummary.rejected_dtc > 0}
								<span class="text-amber-700">-{tightSummary.rejected_dtc} slow-DTC</span>
							{/if}
						</div>
						{#if (tightSummary.mineral_counts && Object.keys(tightSummary.mineral_counts).length > 0) || tightSummary.mean_cement_fraction != null}
							<div class="mono-num mt-0.5 flex flex-wrap gap-x-2 text-[9px] text-sky-800">
								{#if tightSummary.mineral_counts}
									{#each Object.entries(tightSummary.mineral_counts) as [mName, mCnt]}
										<span>{mName}: {mCnt}</span>
									{/each}
								{/if}
								{#if tightSummary.mean_cement_fraction != null}
									<span>mean f_cem: {(tightSummary.mean_cement_fraction * 100).toFixed(0)}%</span>
								{/if}
							</div>
						{/if}
					</div>
				{/if}
			{/if}
		</ParameterSection>

		<ParameterSection
			title="Manual Overrides (Coal, Tight & Badhole)"
			badge={(workbench.lithoParams.manualOverrides?.length ?? 0) > 0
				? workbench.lithoParams.bypassManualOverrides
					? `Bypassed (${workbench.lithoParams.manualOverrides?.length ?? 0})`
					: `${(workbench.lithoParams.manualOverrides ?? []).filter((o) => o.enabled !== false).length} Active`
				: 'None'}
		>
			<div class="space-y-2">
				{#if brushedDepthBounds}
					<div
						class="flex items-center justify-between rounded-xs border border-indigo-200 bg-indigo-50/70 px-2 py-0.5 text-[9.5px] text-indigo-900"
					>
						<span class="font-medium">
							Brushed:
							<span class="mono-num font-semibold">
								{workbench.brushedDepthIndices.size} pts
								{#if brushedIntervals.length > 1}
									· {brushedIntervals.length} intervals
								{:else}
									({depthFromMeters(brushedDepthBounds.min, depthDisplay.unit).toFixed(1)}–{depthFromMeters(
										brushedDepthBounds.max,
										depthDisplay.unit
									).toFixed(1)}
									{depthDisplay.unit})
								{/if}
							</span>
						</span>
						<span class="text-[9px] text-indigo-700">
							{brushedIntervals.length > 1 ? 'Splits per bed' : 'Applies here'}
						</span>
					</div>
				{/if}

				<!-- Quick Actions Toolbar -->
				<div class="flex flex-wrap items-center gap-1">
					<button
						type="button"
						onclick={() => addManualOverride({ coalMode: 'flag', badholeMode: 'keep' })}
						title="Flag interval as Coal (VCOAL=1, other minerals=0, PHIT=0)"
						class="rounded-xs border border-slate-700 bg-slate-800 px-2 py-1 text-[10.5px] font-semibold text-white hover:bg-slate-900"
					>
						+ Flag Coal
					</button>

					<button
						type="button"
						onclick={() => addManualOverride({ coalMode: 'clear', badholeMode: 'keep' })}
						title="Clear / prevent coal flagging across interval"
						class="rounded-xs border border-slate-300 bg-slate-100 px-2 py-1 text-[10.5px] font-medium text-slate-700 hover:bg-slate-200"
					>
						+ Clear Coal
					</button>

					<span class="inline-flex items-center">
						<button
							type="button"
							onclick={() =>
								addManualOverride({
									tightMode: 'flag',
									tightMineral: quickTightMineral
								})}
							title="Flag interval(s) as Tight / Cement Streak (preserves VCLAY, updates RHOM)"
							class="rounded-l-xs border border-sky-700 bg-sky-700 px-2 py-1 text-[10.5px] font-semibold text-white hover:bg-sky-800"
						>
							+ Flag Tight
						</button>
						<select
							bind:value={quickTightMineral}
							title="Cement mineral assigned by + Flag Tight"
							class="h-[25px] rounded-r-xs border border-l-0 border-sky-700 bg-sky-50 px-1 text-[10px] font-semibold text-sky-900"
						>
							{#each MANUAL_TIGHT_MINERAL_OPTIONS as opt}
								<option value={opt.value}>{opt.label.split(' ')[0]}</option>
							{/each}
						</select>
					</span>

					<button
						type="button"
						onclick={() => addManualOverride({ tightMode: 'clear' })}
						title="Clear / prevent tight streak flagging across interval"
						class="rounded-xs border border-sky-300 bg-sky-50/70 px-2 py-1 text-[10.5px] font-medium text-sky-800 hover:bg-sky-100"
					>
						+ Clear Tight
					</button>

					<button
						type="button"
						onclick={() => addManualOverride({ coalMode: 'keep', badholeMode: 'flag' })}
						title="Flag interval as Badhole / Washout"
						class="rounded-xs border border-red-300 bg-red-50/80 px-2 py-1 text-[10.5px] font-semibold text-red-800 hover:bg-red-100/80"
					>
						+ Flag Badhole
					</button>

					<button
						type="button"
						onclick={() => addManualOverride({ coalMode: 'keep', badholeMode: 'clear' })}
						title="Clear / force good hole across interval"
						class="rounded-xs border border-emerald-300 bg-emerald-50/80 px-2 py-1 text-[10.5px] font-medium text-emerald-800 hover:bg-emerald-100/80"
					>
						+ Clear Badhole
					</button>

					<button
						type="button"
						onclick={() => addManualOverride({ coalMode: 'flag' })}
						title="Add a new custom depth interval override"
						class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10.5px] font-medium text-[var(--text-primary)] hover:border-[var(--border-focus)]"
					>
						+ Add Interval
					</button>

					{#if (workbench.lithoParams.manualOverrides?.length ?? 0) > 0}
						<button
							type="button"
							onclick={() => {
								workbench.lithoParams.bypassManualOverrides =
									!workbench.lithoParams.bypassManualOverrides;
								syncOverridesToWell(workbench.lithoParams.manualOverrides ?? []);
								executeLithoPoro(false);
							}}
							title={workbench.lithoParams.bypassManualOverrides
								? 'Manual overrides are bypassed (turned off). Click to re-enable.'
								: 'Temporarily turn off all manual overrides without deleting them'}
							class="rounded-xs border px-2 py-1 text-[10px] font-semibold transition-colors {workbench
								.lithoParams.bypassManualOverrides
								? 'border-amber-400 bg-amber-100 text-amber-900'
								: 'border-[var(--border-hairline)] bg-[var(--bg-app)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'}"
						>
							{workbench.lithoParams.bypassManualOverrides ? '○ Overrides Off' : '✓ Overrides On'}
						</button>
						{#if confirmClearOverrides}
							<span class="ml-auto inline-flex items-center gap-1">
								<button
									type="button"
									onclick={clearAllOverrides}
									class="rounded-xs border border-red-400 bg-red-600 px-1.5 py-0.5 text-[10px] font-semibold text-white hover:bg-red-700"
								>
									Confirm Clear?
								</button>
								<button
									type="button"
									onclick={() => (confirmClearOverrides = false)}
									title="Cancel"
									class="rounded-xs px-1 py-0.5 text-[10px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
								>
									✕
								</button>
							</span>
						{:else}
							<button
								type="button"
								onclick={armConfirmClearOverrides}
								title="Clear all manual overrides"
								class="ml-auto text-[10px] font-medium text-red-600 hover:underline"
							>
								Clear All
							</button>
						{/if}
					{/if}
				</div>

				{#if workbench.lithoParams.bypassManualOverrides && (workbench.lithoParams.manualOverrides?.length ?? 0) > 0}
					<div
						class="rounded-xs border border-amber-300 bg-amber-50 px-2 py-1 text-[9.5px] font-medium text-amber-900"
					>
						Overrides are currently bypassed — click <strong>Overrides Off</strong> above to re-apply them.
					</div>
				{:else if lithoOverrideDiagnostics.overlapCount > 0 || lithoOverrideDiagnostics.outOfRangeCount > 0}
					<div
						class="flex flex-wrap items-center gap-x-2 gap-y-0.5 rounded-xs border border-amber-300 bg-amber-50/80 px-2 py-1 text-[9.5px] text-amber-900"
					>
						{#if lithoOverrideDiagnostics.overlapCount > 0}
							<span>
								⚠ {lithoOverrideDiagnostics.overlapCount} overlapping intervals (lower/narrower row wins)
							</span>
						{/if}
						{#if lithoOverrideDiagnostics.outOfRangeCount > 0}
							<span>
								⚠ {lithoOverrideDiagnostics.outOfRangeCount} outside well depth range
							</span>
						{/if}
					</div>
				{/if}

				<!-- Overrides Table -->
				{#if (workbench.lithoParams.manualOverrides?.length ?? 0) === 0}
					<div
						class="rounded-xs border border-dashed border-[var(--border-hairline)] bg-[var(--bg-app)] p-2 text-center text-[10.5px] text-[var(--text-muted)]"
					>
						No manual overrides applied. Use buttons above to flag or clear coal seams and badhole intervals.
					</div>
				{:else}
					<div
						bind:this={overrideTableContainer}
						class="max-h-60 overflow-x-auto overflow-y-auto rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] transition-opacity {workbench
							.lithoParams.bypassManualOverrides
							? 'opacity-50'
							: ''}"
					>
						<table class="w-full border-collapse text-left text-[10px]">
							<thead
								class="sticky top-0 z-10 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] shadow-2xs"
							>
								<tr>
									<th class="w-6 px-1.5 py-1 text-center">
										<input
											type="checkbox"
											checked={allOverridesActive}
											onchange={(e) =>
												toggleAllOverrides(e.currentTarget.checked)}
											title="Toggle all overrides"
											class="rounded-2xs h-3 w-3 text-[var(--accent-primary)]"
										/>
									</th>
									<th
										class="px-1.5 py-1 font-semibold whitespace-nowrap"
										title="Automatically sorted shallow to deep (broader intervals first, narrower sub-intervals win)"
									>
										↑ Depth ({depthDisplay.unit})
									</th>
									<th class="px-1 py-1 font-semibold whitespace-nowrap"
										>Coal</th
									>
									<th class="px-1 py-1 font-semibold whitespace-nowrap"
										>Tight / Cement</th
									>
									<th class="px-1 py-1 font-semibold whitespace-nowrap"
										>Badhole</th
									>
									<th
										class="w-6 px-1 py-1 text-center font-semibold"
										title="Notes">💬</th
									>
									<th
										class="w-6 px-1 py-1 text-center font-semibold"
										title="Delete">×</th
									>
								</tr>
							</thead>
							<tbody class="divide-y divide-[var(--border-hairline)]">
								{#each workbench.lithoParams.manualOverrides ?? [] as ov (ov.id)}
									{@const isOverlap = lithoOverrideDiagnostics.overlappingIds.has(ov.id)}
									{@const isOutOfRange = lithoOverrideDiagnostics.outOfRangeIds.has(ov.id)}
									{@const isCursorMatch = cursorLithoOverrideId === ov.id}
									{@const isFlashed = recentlyMovedOverrideId === ov.id}
									{@const zoneName = findZoneForInterval(ov.top, ov.bottom, wellData.tops)}
									{@const thicknessLabel = formatIntervalThickness(ov.top, ov.bottom, depthDisplay.unit)}
									<tr
										data-override-id={ov.id}
										class="transition-colors hover:bg-slate-500/5 {ov.enabled ===
										false
											? 'bg-slate-100/50 line-through opacity-50'
											: isFlashed
												? 'bg-amber-100/70'
												: isCursorMatch
													? 'bg-indigo-50/75 shadow-[inset_2px_0_0_#4f46e5]'
													: 'bg-[var(--bg-surface)]'}"
									>
										<td class="px-1.5 py-1 text-center align-top">
											<input
												type="checkbox"
												checked={ov.enabled !== false}
												onchange={() => toggleManualOverride(ov.id)}
												title="Enable/disable override"
												class="rounded-2xs mt-0.5 h-3 w-3 text-[var(--accent-primary)]"
											/>
										</td>
										<td class="px-1 py-1 whitespace-nowrap">
											<div class="flex items-center gap-0.5">
												<input
													type="number"
													step="0.5"
													value={Number(
														depthFromMeters(
															ov.top,
															depthDisplay.unit
														).toFixed(2)
													)}
													onchange={(e) => {
														const v = Number(e.currentTarget.value);
														if (Number.isFinite(v)) {
															updateManualOverride(ov.id, {
																top: Number(
																	depthToMeters(
																		v,
																		depthDisplay.unit
																	).toFixed(3)
																)
															});
														}
													}}
													title="Top Depth ({depthDisplay.unit})"
													class="mono-num rounded-2xs h-5 w-14 border border-[var(--border-hairline)] bg-[var(--bg-app)] px-0.5 text-right text-[9.5px] font-semibold"
												/>
												<span class="text-[9px] text-[var(--text-muted)]"
													>-</span
												>
												<input
													type="number"
													step="0.5"
													value={Number(
														depthFromMeters(
															ov.bottom,
															depthDisplay.unit
														).toFixed(2)
													)}
													onchange={(e) => {
														const v = Number(e.currentTarget.value);
														if (Number.isFinite(v)) {
															updateManualOverride(ov.id, {
																bottom: Number(
																	depthToMeters(
																		v,
																		depthDisplay.unit
																	).toFixed(3)
																)
															});
														}
													}}
													title="Bottom Depth ({depthDisplay.unit})"
													class="mono-num rounded-2xs h-5 w-14 border border-[var(--border-hairline)] bg-[var(--bg-app)] px-0.5 text-right text-[9.5px] font-semibold"
												/>
												<button
													type="button"
													onclick={() => workbench.zoomToDepthInterval(ov.top, ov.bottom)}
													title="Zoom well log to this interval"
													class="rounded-2xs ml-0.5 px-0.5 text-[10px] leading-none text-[var(--text-muted)] hover:bg-indigo-100 hover:text-indigo-700"
												>
													⌖
												</button>
											</div>
											<div class="mt-0.5 flex items-center gap-1 text-[8.5px] text-[var(--text-muted)]">
												<span class="mono-num">{thicknessLabel}</span>
												{#if zoneName}
													<span class="max-w-[74px] truncate" title="Zone: {zoneName}">
														· {zoneName}
													</span>
												{/if}
												{#if isOverlap}
													<span
														class="rounded-2xs bg-amber-100 px-1 font-semibold text-amber-800"
														title="Overlaps another enabled override — lower/narrower row takes precedence"
													>
														⚠ overlap
													</span>
												{/if}
												{#if isOutOfRange}
													<span
														class="rounded-2xs bg-red-100 px-1 font-semibold text-red-700"
														title="Interval falls outside the well's logged depth range"
													>
														⚠ range
													</span>
												{/if}
											</div>
										</td>
										<td class="px-1 py-1 align-top">
											<select
												value={ov.coalMode ?? 'keep'}
												onchange={(e) =>
													updateManualOverride(ov.id, {
														coalMode: e.currentTarget.value as any
													})}
												class="rounded-2xs h-5.5 w-full border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[9.5px] font-semibold text-[var(--text-primary)]"
											>
												<option value="keep">Keep</option>
												<option value="flag">⬛ Coal</option>
												<option value="clear">⚪ Clear</option>
											</select>
										</td>
										<td class="px-1 py-1 align-top">
											<select
												value={tightOverrideSelectValue(ov)}
												onchange={(e) =>
													updateManualOverride(
														ov.id,
														parseTightOverrideSelect(e.currentTarget.value)
													)}
												class="rounded-2xs h-5.5 w-full border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[9.5px] font-semibold text-[var(--text-primary)]"
											>
												<option value="keep">Keep</option>
												<option value="flag:CALCITE">💎 Calcite</option>
												<option value="flag:DOLOMITE">💎 Dolomite</option>
												<option value="flag:ANHYDRITE">💎 Anhydrite</option>
												<option value="flag:ANKERITE">💎 Ankerite</option>
												<option value="flag:SIDERITE">💎 Siderite</option>
												<option value="flag:KEEP">💎 Tight (Keep)</option>
												<option value="clear">⚪ Clear</option>
											</select>
										</td>
										<td class="px-1 py-1 align-top">
											<select
												value={ov.badholeMode ?? 'keep'}
												onchange={(e) =>
													updateManualOverride(ov.id, {
														badholeMode: e.currentTarget.value as any
													})}
												class="rounded-2xs h-5.5 w-full border border-[var(--border-hairline)] bg-[var(--bg-app)] px-1 text-[9.5px] font-semibold text-[var(--text-primary)]"
											>
												<option value="keep">Keep</option>
												<option value="flag">🔴 Badhole</option>
												<option value="clear">🟢 Good</option>
											</select>
										</td>
										<td class="px-1 py-1 text-center align-top">
											<button
												type="button"
												onclick={() => toggleNoteRow(ov.id)}
												title={ov.comment
													? `Comment: ${ov.comment}`
													: 'Add note/reason'}
												class="rounded-2xs p-0.5 text-[10px] hover:bg-slate-200/60 {ov.comment
													? 'font-bold text-indigo-600'
													: 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'}"
											>
												{ov.comment ? '💬' : '✏️'}
											</button>
										</td>
										<td class="px-1 py-1 text-center align-top">
											<button
												type="button"
												onclick={() => removeManualOverride(ov.id)}
												title="Delete override"
												class="rounded-2xs p-0.5 text-xs font-bold text-[var(--text-muted)] hover:bg-red-50 hover:text-red-600"
											>
												×
											</button>
										</td>
									</tr>
									{#if expandedOverrideNotes[ov.id]}
										<tr
											class="border-b border-[var(--border-hairline)] bg-indigo-50/20"
										>
											<td colspan="7" class="px-2 py-1">
												<div class="flex items-center gap-1.5 text-[9.5px]">
													<span
														class="font-medium text-[var(--text-muted)]"
														>Reason:</span
													>
													<input
														type="text"
														placeholder="Optional comment/reason (e.g. false coal spike, caliper washout missed, core-verified seam)..."
														value={ov.comment ?? ''}
														onchange={(e) =>
															updateManualOverride(
																ov.id,
																{ comment: e.currentTarget.value },
																{ recompute: false }
															)}
														class="rounded-2xs h-5 flex-1 border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 text-[9.5px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
													/>
												</div>
											</td>
										</tr>
									{/if}
								{/each}
							</tbody>
						</table>
					</div>
				{/if}
			</div>
		</ParameterSection>

		{#if ['vsh_gr', 'ssc', 'sand_shale', 'vsh_nd', 'carbonate'].includes(workbench.lithoParams.model) || (workbench.lithoParams.model !== 'vsh_bulk' && wellData.vshComparison.allGood.count > 0)}
			{@const vStat = wellData.vshComparison.active}
			<ParameterSection
				title="Vshale Calibration (VSH_GR × VSH_DN)"
				badge={vStat.rmse !== null ? `RMSE=${fmtNum(vStat.rmse, 3)} · n=${vStat.count}` : `n=${vStat.count}`}
			>
				{#if ['vsh_gr', 'ssc', 'sand_shale', 'vsh_nd', 'carbonate'].includes(workbench.lithoParams.model)}
					<GammaSource onchange={() => {
						wellData.applyLiveVshGr();
						executeLithoPoro(false);
					}} />
				{/if}
				{#if wellData.vshComparison.allGood.count === 0}
					<p class="mb-1 text-[10px] text-amber-700">No paired gamma and NPHI/RHOB samples are available for calibration.</p>
				{/if}
				<div class="grid grid-cols-4 gap-1 text-center" title={buildVshStatsTooltip(vStat)}>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">RMSE</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradeVshRmse(vStat.rmse))}">
							{fmtNum(vStat.rmse, 3)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">MAE</div>
						<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
							{fmtNum(vStat.mae, 3)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">Bias</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradeVshBias(vStat.bias))}">
							{vStat.bias !== null && vStat.bias >= 0 ? '+' : ''}{fmtNum(vStat.bias, 3)}
						</div>
					</div>
					<div
						class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1"
						title={`Lin's CCC=${fmtNum(vStat.ccc, 3)} | Pearson r=${fmtNum(vStat.pearson_r, 3)} | 1:1 R² (NSE)=${fmtNum(vStat.r2, 3)}`}
					>
						<div class="text-[9.5px] text-[var(--text-muted)]">CCC</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradeCcc(vStat.ccc))}">
							{fmtNum(vStat.ccc, 3)}
						</div>
					</div>
				</div>
				<button
					type="button"
					onclick={() => {
						workbench.crossplotTemplateOverride = 'vsh-qc';
						workbench.vshQcView = 'dual';
					}}
					class="mt-1.5 h-6 w-full rounded-xs border border-emerald-200 bg-emerald-50/80 px-2 text-[10.5px] font-semibold text-emerald-800 hover:bg-emerald-100"
				>
					Open VSH_GR × VSH_DN Calibration &amp; Error Plot →
				</button>
				<div class="mt-2">
					<VshCalibrationPanel onapply={() => executeLithoPoro(false)} />
				</div>
			</ParameterSection>
		{/if}

		<ParameterSection
			title="Badhole Handling"
			badge={badholeStats.present && badholeStats.count > 0
				? `${badholeStats.count} pts · ${BADHOLE_TREATMENT_LABELS[workbench.lithoParams.badholeTreatment] ?? 'Active'}`
				: BADHOLE_TREATMENT_LABELS[workbench.lithoParams.badholeTreatment] ?? 'Reconstructed Logs'}
		>
			<div class="mb-1.5 flex items-center justify-between gap-1 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-app)] px-2 py-1 text-[10.5px]">
				<div class="flex flex-wrap items-center gap-1.5">
					<span
						class="inline-block h-2 w-2 rounded-full {badholeStats.count > 0
							? 'bg-red-600'
							: badholeStats.present
								? 'bg-emerald-500'
								: 'bg-slate-300'}"
					></span>
					{#if badholeStats.present}
						<span class="text-[var(--text-primary)]">
							BADHOLE: <strong class="mono-num text-red-700">{badholeStats.count}</strong> / {badholeStats.total} ({fmtNum(badholeStats.pct, 1)}%)
						</span>
					{:else}
						<span class="text-[var(--text-muted)]">No BADHOLE flag curve yet</span>
					{/if}
					{#if activeOverrideCount > 0}
						<span class="rounded-xs bg-indigo-100 px-1 py-0.25 text-[9px] font-semibold text-indigo-800">
							{activeOverrideCount} override{activeOverrideCount === 1 ? '' : 's'}
						</span>
					{/if}
				</div>
				<div class="flex shrink-0 items-center gap-1.5">
					{#if badholeStats.count > 0}
						<button
							type="button"
							onclick={selectFlaggedBadholeInLasso}
							title="Highlight all flagged badhole depths across log tracks and crossplot"
							class="rounded-xs border border-red-200 bg-red-50 px-1.5 py-0.5 text-[9.5px] font-semibold text-red-700 hover:bg-red-100"
						>
							Brush ({badholeStats.count})
						</button>
					{/if}
					<button
						type="button"
						onclick={() => {
							workbench.singleWellStep = 'qaqc';
							workbench.triggerSectionFocus('Badhole Flagging');
						}}
						class="text-[10px] font-semibold text-blue-700 hover:underline"
					>
						Flagging →
					</button>
				</div>
			</div>

			<div class="grid grid-cols-[1fr_164px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">Handling Policy</span>
				<select
					bind:value={workbench.lithoParams.badholeTreatment}
					onchange={() => executeLithoPoro(false)}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					<option value="reconstruct">Use Reconstructed Logs</option>
					<option value="interpolate">Interpolate Results</option>
					<option value="ignore">Mask / Nullify (Exclude)</option>
					<option value="none">Bypass Flag (Use Raw Logs)</option>
				</select>
			</div>

			{#if workbench.lithoParams.badholeTreatment === 'reconstruct'}
				<div class="mt-1.5 space-y-1.5 rounded-xs border border-amber-200 bg-amber-50/50 p-1.5">
					<div class="flex items-center justify-between gap-1 text-[10px]">
						<span class="font-semibold text-amber-950">
							{#if qaqcReconCurvesPresent.length > 0 && workbench.lithoParams.badholeRhobUseQaqc}
								Step-2 Reconstructed Logs Active
							{:else}
								Auto Reconstruction ({workbench.badholeRhobParams.method} · {workbench.badholeRhobParams.nphiScope})
							{/if}
						</span>
						<button
							type="button"
							onclick={openStep2BadholeRecon}
							class="shrink-0 font-semibold text-blue-700 hover:underline"
							title="Open Badhole Log Reconstruction in Step 2 (Data & QAQC) to tune RHOB, NPHI, DTC, and DTS repair settings"
						>
							Configure in QAQC →
						</button>
					</div>

					{#if qaqcReconCurvesPresent.length > 0}
						<div class="flex flex-wrap items-center gap-1 text-[9px]">
							{#each qaqcReconCurvesPresent as c}
								<span class="mono-num rounded-xs border border-amber-300 bg-white px-1 py-0.25 font-semibold text-amber-900">
									{c} ✓
								</span>
							{/each}
						</div>
					{:else}
						<div class="text-[9.5px] leading-snug text-[var(--text-secondary)]">
							No saved Step-2 repaired curves yet — Litho &amp; Porosity will auto-reconstruct using your Step-2 settings, or tune &amp; save in <strong>Data &amp; QAQC → Badhole Log Reconstruction</strong>.
						</div>
					{/if}

					{#if badholeRhobSummary}
						{@const rmseVal = badholeRhobSummary.good_hole_rmse}
						{@const r2Val = badholeRhobSummary.good_hole_r2}
						{@const activeWarnings = badholeNdSummary?.warnings?.length ? badholeNdSummary.warnings : badholeRhobSummary.warnings}
						<div class="space-y-1 rounded-xs border border-amber-200/80 bg-[var(--bg-surface)] p-1.5 text-[9.5px]">
							<div class="flex items-center justify-between text-[var(--text-secondary)]">
								<span>
									<strong class="text-amber-900">RHOB</strong> · {badholeRhobSummary.method_used}{#if badholeNdSummary?.joint_multivariate} (joint){/if}
									{#if badholeRhobSummary.predictors_used?.length}
										· <span class="mono-num">{badholeRhobSummary.predictors_used.join(', ')}</span>
									{/if}
								</span>
								<span class="mono-num font-semibold text-amber-800">
									{badholeRhobSummary.reconstructed_count} pts
								</span>
							</div>
							<div class="grid grid-cols-3 gap-1 text-center">
								<div class="rounded-xs bg-[var(--bg-app)] p-0.5">
									<div class="text-[8.5px] text-[var(--text-muted)]">Blind RMSE</div>
									<div class="mono-num font-bold {rmseVal === null ? 'text-slate-500' : rmseVal <= 0.06 ? 'text-emerald-700' : rmseVal <= 0.12 ? 'text-amber-700' : 'text-red-700'}">
										{rmseVal !== null ? fmtNum(rmseVal, 3) : '—'}
									</div>
								</div>
								<div
									class="rounded-xs bg-[var(--bg-app)] p-0.5"
									title={`Blind gauge-hole 1:1 R² (Nash-Sutcliffe = 1 − SS_res/SS_tot).${(badholeRhobSummary as any).good_hole_ccc != null ? ` CCC=${fmtNum((badholeRhobSummary as any).good_hole_ccc, 2)} | r=${fmtNum((badholeRhobSummary as any).good_hole_pearson_r, 2)}.` : ''}`}
								>
									<div class="text-[8.5px] text-[var(--text-muted)]">Blind R²₁:₁</div>
									<div class="mono-num font-bold {r2Val === null ? 'text-slate-500' : r2Val >= 0.6 ? 'text-emerald-700' : r2Val >= 0.3 ? 'text-amber-700' : 'text-red-700'}">
										{r2Val !== null ? fmtNum(r2Val, 2) : '—'}
									</div>
								</div>
								<div class="rounded-xs bg-[var(--bg-app)] p-0.5">
									<div class="text-[8.5px] text-[var(--text-muted)]">Mean Δρb</div>
									<div class="mono-num font-bold text-blue-800">
										{badholeRhobSummary.mean_drhob >= 0 ? '+' : ''}{fmtNum(badholeRhobSummary.mean_drhob, 2)}
									</div>
								</div>
							</div>

							{#if badholeNphiSummary?.enabled}
								{@const nRmse = badholeNphiSummary.good_hole_rmse}
								{@const nR2 = badholeNphiSummary.good_hole_r2}
								<div class="border-t border-amber-100 pt-1">
									<div class="mb-0.5 flex items-center justify-between text-[var(--text-secondary)]">
										<span>
											<strong class="text-sky-800">NPHI</strong> · {badholeNphiSummary.method_used}
											{#if badholeNphiSummary.mild_env_corr_count > 0}
												· <span class="text-teal-700">{badholeNphiSummary.mild_env_corr_count} env</span>
											{/if}
										</span>
										<span class="mono-num font-semibold text-sky-800">
											{badholeNphiSummary.reconstructed_count} pts
										</span>
									</div>
									<div class="grid grid-cols-3 gap-1 text-center">
										<div class="rounded-xs bg-[var(--bg-app)] p-0.5">
											<div class="text-[8.5px] text-[var(--text-muted)]">Blind RMSE</div>
											<div class="mono-num font-bold {nRmse === null ? 'text-slate-500' : nRmse <= 0.03 ? 'text-emerald-700' : nRmse <= 0.06 ? 'text-amber-700' : 'text-red-700'}">
												{nRmse !== null ? fmtNum(nRmse, 3) : '—'}
											</div>
										</div>
										<div class="rounded-xs bg-[var(--bg-app)] p-0.5">
											<div class="text-[8.5px] text-[var(--text-muted)]">Blind R²₁:₁</div>
											<div class="mono-num font-bold {nR2 === null ? 'text-slate-500' : nR2 >= 0.5 ? 'text-emerald-700' : nR2 >= 0.25 ? 'text-amber-700' : 'text-red-700'}">
												{nR2 !== null ? fmtNum(nR2, 2) : '—'}
											</div>
										</div>
										<div class="rounded-xs bg-[var(--bg-app)] p-0.5">
											<div class="text-[8.5px] text-[var(--text-muted)]">Mean ΔφN</div>
											<div class="mono-num font-bold text-sky-800">
												{badholeNphiSummary.mean_dnphi >= 0 ? '+' : ''}{fmtNum(badholeNphiSummary.mean_dnphi, 3)}
											</div>
										</div>
									</div>
								</div>
							{/if}

							{#if activeWarnings?.length > 0}
								<div class="mt-1 space-y-0.5">
									{#each activeWarnings as warn}
										<div class="rounded-xs border border-amber-300 bg-amber-50 px-1 py-0.5 text-[9px] leading-snug text-amber-950">
											⚠️ {warn}
										</div>
									{/each}
								</div>
							{/if}
						</div>
					{/if}

					<button
						type="button"
						onclick={() => {
							workbench.crossplotTemplateOverride = 'rhob-recon-qc';
							if (workbench.rightPaneTab === 'grid') {
								workbench.rightPaneTab = 'split';
							}
						}}
						title="Open the Badhole Log Reconstruction QC plot (Depth QC, Good-Hole Parity, Residuals, NPHI–RHOB Recovery) in the right pane"
						class="h-6 w-full rounded-xs border border-amber-300 bg-white px-2 text-[10px] font-semibold text-amber-900 hover:bg-amber-100/70"
					>
						Open Badhole Reconstruction QC Plot →
					</button>
				</div>
			{/if}

			<div class="mt-1 rounded-xs bg-[var(--bg-subtle)] px-2 py-1 text-[10px] leading-snug text-[var(--text-secondary)]">
				{#if workbench.lithoParams.badholeTreatment === 'reconstruct'}
					Splices reconstructed <span class="mono-num font-semibold">RHOB_DEN_CORR</span>{#if workbench.badholeRhobParams.nphiScope !== 'rhob_only'} and <span class="mono-num font-semibold">NPHI_NEU_CORR</span>{/if} into flagged badhole intervals (excluding coal) <strong>before</strong> running Lithology and Porosity.
					{#if wellData.curves['DTC_CORR'] || wellData.curves['DTS_CORR']}
						<span class="mt-0.5 block text-purple-800">
							QAQC sonic repair active:
							{#if wellData.curves['DTC_CORR']}<span class="mono-num font-semibold">DTC_CORR</span>{/if}{#if wellData.curves['DTC_CORR'] && wellData.curves['DTS_CORR']} &amp; {/if}{#if wellData.curves['DTS_CORR']}<span class="mono-num font-semibold">DTS_CORR</span>{/if}
							reused in sonic porosity, carbonate vugs, multi-mineral, and Vp/Vs fluid typing.
						</span>
					{/if}
				{:else if workbench.lithoParams.badholeTreatment === 'interpolate'}
					Linearly interpolates mineral volumes and porosity (<span class="mono-num">PHIT</span>, <span class="mono-num">PHIE</span>) across flagged washout intervals from adjacent good-hole depths.
				{:else if workbench.lithoParams.badholeTreatment === 'ignore'}
					Masks flagged badhole intervals: nullifies lithology volumes (<span class="mono-num">NaN</span>) and zeroes porosity (<span class="mono-num">PHIT</span>/<span class="mono-num">PHIE</span> = 0, <span class="mono-num">SWT</span> = 1), excluding them from Core QC.
				{:else}
					Bypasses the <span class="mono-num">BADHOLE</span> flag and evaluates raw NPHI/RHOB normally.
				{/if}
			</div>
		</ParameterSection>

		<ParameterSection
			title="Hydrocarbon Correction"
			badge={workbench.lithoParams.logCorrectionMode === 'hc'
				? hcSummary
					? `HC · ${hcSummary.hc_flagged_count} pts`
					: loadedFlagCounts.hasHcCurve
						? `HC · ${loadedFlagCounts.hc} pts`
						: `HC · ${gammaLabel(workbench.lithoParams)} (${fmtNum(gammaEndpoints(workbench.lithoParams).clean, 0)}–${fmtNum(gammaEndpoints(workbench.lithoParams).shale, 0)})`
				: 'Off'}
		>
			{#if !badholeStats.present}
				<div class="mb-1.5 flex items-center justify-between gap-1.5 rounded-xs border border-amber-200 bg-amber-50/75 px-2 py-1 text-[9.5px] leading-snug text-amber-950">
					<span>
						⚠️ No <span class="mono-num font-semibold">BADHOLE</span> curve flagged yet — unflagged washouts can mimic gas crossover and cause false HC shifts.
					</span>
					<button
						type="button"
						onclick={() => (workbench.singleWellStep = 'qaqc')}
						class="shrink-0 rounded-xs border border-amber-300 bg-white px-1.5 py-0.5 font-semibold text-amber-900 hover:bg-amber-100"
					>
						QAQC →
					</button>
				</div>
			{/if}
			<div class="mb-1.5 grid grid-cols-2 gap-1">
				{#each [
					['none', 'Off', 'Use raw/conditioned NPHI & RHOB without hydrocarbon correction'],
					['hc', 'HC Correction', 'Shift HC-flagged good-hole (NPHI, RHOB) for light hydrocarbon effects']
				] as [mKey, mLbl, mTip]}
					<button
						type="button"
						title={mTip}
						onclick={() => setLogCorrectionMode(mKey as 'none' | 'hc')}
						class="h-6 rounded-xs border px-1.5 text-[10.5px] font-semibold transition-colors {workbench.lithoParams.logCorrectionMode ===
						mKey
							? mKey === 'hc'
								? 'border-emerald-700 bg-emerald-700 text-white'
								: 'border-slate-700 bg-slate-700 text-white'
							: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
					>
						{mLbl}
					</button>
				{/each}
			</div>

			{#if workbench.lithoParams.logCorrectionMode === 'hc'}
				<div class="my-1.5 rounded-xs border border-emerald-200 bg-emerald-50/70 px-2 py-1 text-[10px] leading-snug text-emerald-950">
					{#if workbench.lithoParams.hcCorrectionMethod === 'sxo_flushed_zone'}
						Strips flushed-zone residual hydrocarbons <span class="mono-num font-semibold">(1 − S<sub>xo</sub>)</span> directly from NPHI and RHOB using <span class="mono-num">SXO</span> / <span class="mono-num">RXO_EST</span> without requiring GR anchoring (ideal for radioactive sands and carbonates).
					{:else if workbench.lithoParams.hcCorrectionMethod === 'invaded_zone_standard'}
						Applies the invaded-zone correction equations and selects S<sub>hi</sub> (0–1) in 0.01 increments to match the bulk clay volume to {gammaLabel(workbench.lithoParams)}.
					{:else if workbench.lithoParams.model === 'ssc'}
						Shifts HC-flagged <span class="mono-num font-semibold">(NPHI, RHOB)</span> points along the fluid correction angle toward SSC non-sand bulk volume matching calibrated <span class="mono-num font-semibold">{gammaLabel(workbench.lithoParams)}</span> (<span class="mono-num font-semibold">{fmtNum(gammaEndpoints(workbench.lithoParams).clean, 1)}–{fmtNum(gammaEndpoints(workbench.lithoParams).shale, 1)} gAPI</span>) spanning Sand to Silt line.
					{:else}
						Shifts HC-flagged <span class="mono-num font-semibold">(NPHI, RHOB)</span> points along the fluid correction angle toward a binary bulk clay volume matching calibrated <span class="mono-num font-semibold">{gammaLabel(workbench.lithoParams)}</span> (<span class="mono-num font-semibold">{fmtNum(gammaEndpoints(workbench.lithoParams).clean, 1)}–{fmtNum(gammaEndpoints(workbench.lithoParams).shale, 1)} gAPI</span>).
					{/if}
				</div>
				<div class="grid grid-cols-3 gap-1">
					{#each [
						['crossplot', 'Crossplot'],
						['invaded_zone_standard', 'Invaded Zone'],
						['sxo_flushed_zone', 'Flushed (Sxo)']
					] as [method, label]}
						<button
							type="button"
							onclick={() => {
								workbench.lithoParams.hcCorrectionMethod = method as
									| 'crossplot'
									| 'invaded_zone_standard'
									| 'sxo_flushed_zone';
								executeLithoPoro(false);
							}}
							class="h-6 rounded-xs border px-1 text-[10px] font-semibold transition-colors {workbench.lithoParams.hcCorrectionMethod ===
							method
								? 'border-emerald-700 bg-emerald-700 text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{label}
						</button>
					{/each}
				</div>
				{#if workbench.lithoParams.hcCorrectionMethod === 'invaded_zone_standard' || workbench.lithoParams.hcCorrectionMethod === 'sxo_flushed_zone'}
					{@const hasHsOrHdrFiltrate =
						wellData.holeSections.some((s) => s.filtrate_density != null || s.mud_salinity != null) ||
						(wellData.header?.mud_filtrate_density != null &&
							wellData.header?.mud_filtrate_salinity != null)}
					<div class="mt-1 rounded-xs border border-amber-200 bg-amber-50/70 px-2 py-1 text-[10px] leading-snug text-amber-950">
						{#if workbench.lithoParams.hcCorrectionMethod === 'sxo_flushed_zone'}
							Uses flushed-zone <span class="mono-num">SXO</span> (or <span class="mono-num">RXO_EST</span> + <span class="mono-num">ENV_RMF</span>) with mud filtrate from Hole Sections / Well Header.
						{:else}
							Uses mud-filtrate density/salinity from Hole Sections / Well Header and estimates invaded-zone HC saturation in 0.01 increments to match bulk clay volume to VSH_GR.
						{/if}
						{#if !hasHsOrHdrFiltrate}
							<span class="font-semibold"> Using fallback filtrate density/salinity (set Hole Sections or Well Header for exact filtrate).</span>
						{/if}
					</div>
					<div class="grid {workbench.lithoParams.hcCorrectionMethod === 'sxo_flushed_zone' ? 'grid-cols-2' : 'grid-cols-1'} gap-x-2">
						<NumericScrubber
							label="Lithology Coeff (K)"
							bind:value={workbench.lithoParams.hcLithologyCoeff}
							min={0}
							max={5}
							step={0.1}
							decimals={1}
							onchange={scheduleHcRun}
							onrun={flushHcRun}
						/>
						{#if workbench.lithoParams.hcCorrectionMethod === 'sxo_flushed_zone'}
							<NumericScrubber
								label="Shale Cutoff"
								bind:value={workbench.lithoParams.hcShaleCutoff}
								unit="v/v"
								min={0.1}
								max={1.0}
								step={0.05}
								decimals={2}
								onchange={scheduleHcRun}
								onrun={flushHcRun}
							/>
						{/if}
					</div>
				{/if}
				<div class="mb-1.5 grid grid-cols-2 gap-1">
					{#each [['constant', 'Constant'], ['dynamic', 'Dynamic (P-T)']] as [mode, label]}
						<button
							type="button"
							onclick={() => {
								workbench.lithoParams.hcFluidMode = mode as 'constant' | 'dynamic';
								flushHcRun();
							}}
							class="h-6 rounded-xs border px-1.5 text-[10.5px] font-semibold transition-colors {workbench.lithoParams.hcFluidMode ===
							mode
								? 'border-emerald-700 bg-emerald-700 text-white'
								: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
						>
							{label}
						</button>
					{/each}
				</div>
				{#if workbench.lithoParams.hcFluidMode === 'constant'}
					<NumericScrubber
						label="Water Density"
						bind:value={workbench.lithoParams.rhoWater}
						unit="g/cc"
						min={0.9}
						max={1.25}
						step={0.01}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<NumericScrubber
						label="HC Fluid Density"
						bind:value={workbench.lithoParams.rhoHc}
						unit="g/cc"
						min={0.1}
						max={0.95}
						step={0.01}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<div class="mb-1 grid grid-cols-3 gap-1" title="HC phase used to estimate the hydrogen index from density (Auto: gas ≤ 0.25 g/cc, else oil)">
						{#each [['auto', 'Auto'], ['gas', 'Gas'], ['oil', 'Oil']] as [ft, label]}
							<button
								type="button"
								disabled={workbench.lithoParams.hcHiAuto === false}
								onclick={() => {
									workbench.lithoParams.hcFluidType = ft as 'auto' | 'gas' | 'oil';
									flushHcRun();
								}}
								class="h-5 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors disabled:opacity-40 {(workbench.lithoParams.hcFluidType ?? 'auto') ===
								ft
									? 'border-emerald-700 bg-emerald-700 text-white'
									: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
							>
								{label}
							</button>
						{/each}
					</div>
					{#if workbench.lithoParams.hcHiAuto === false}
						<NumericScrubber
							label="HC Hydrogen Index (manual)"
							bind:value={workbench.lithoParams.hiHc}
							unit="v/v"
							min={0.1}
							max={1.1}
							step={0.02}
							onchange={scheduleHcRun}
							onrun={flushHcRun}
						/>
					{:else}
						<div class="mb-1 flex items-center justify-between rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] text-[var(--text-secondary)]">
							<span>HC Hydrogen Index (est.)</span>
							<span class="mono-num font-semibold">{effectiveHcHydrogenIndex(workbench.lithoParams).toFixed(2)} v/v</span>
						</div>
					{/if}
					<label class="mb-1 flex items-center gap-1.5 text-[10px] text-[var(--text-secondary)] cursor-pointer">
						<input
							type="checkbox"
							checked={workbench.lithoParams.hcHiAuto === false}
							onchange={(e) => {
								const manual = e.currentTarget.checked;
								if (manual && workbench.lithoParams.hcHiAuto !== false) {
									workbench.lithoParams.hiHc = Number(
										effectiveHcHydrogenIndex(workbench.lithoParams).toFixed(2)
									);
								}
								workbench.lithoParams.hcHiAuto = !manual;
								flushHcRun();
							}}
							class="h-3.5 w-3.5 rounded-xs"
						/>
						<span>Override hydrogen index manually</span>
					</label>
				{:else}
					{@const hasTvdCurveOrSurvey =
						['TVD', 'DEPT_TVD', 'DEPTH_TVD', 'TVDSS', 'DEPT_TVDSS', 'DEPTH_TVDSS', 'TVD_SS'].some(
							(c) => wellData.curves[c]?.some((v) => typeof v === 'number' && Number.isFinite(v))
						) || (wellData.survey && wellData.survey.length >= 2)}
					{@const fsApplied = hcSummary?.fluid_systems_applied ?? null}
					{@const fsOverridden = new Set(fsApplied?.fields_overridden ?? [])}
					{@const tempFromCurve = Boolean(hcSummary?.temp_source?.startsWith('curve:'))}
					{@const presFromCurve = Boolean(hcSummary?.pres_source?.startsWith('curve:'))}
					{#if !hasTvdCurveOrSurvey}
						<label class="mb-1 flex items-start gap-1.5 rounded-xs border border-amber-200 bg-amber-50/75 px-2 py-1 text-[10px] leading-snug text-amber-950 cursor-pointer">
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.hcAssumeVerticalMd}
								onchange={flushHcRun}
								class="mt-0.5 h-3.5 w-3.5 shrink-0 rounded-xs border-amber-300 text-amber-700"
							/>
							<span>
								No TVD/TVDSS curve or directional survey found — assume vertical well (<span class="mono-num font-semibold">TVD ≈ MD</span>).
							</span>
						</label>
					{/if}
					<div class="mb-1">
						<div class="mb-0.5 flex items-center justify-between text-[10px] text-[var(--text-secondary)]">
							<span class="font-semibold uppercase">HC Phase</span>
							{#if hcSummary?.oil_pct != null && hcSummary?.gas_pct != null}
								<span class="mono-num text-[9.5px] font-medium text-emerald-800">
									Oil {fmtNum(hcSummary.oil_pct, 0)}% · Gas {fmtNum(hcSummary.gas_pct, 0)}%
								</span>
							{/if}
						</div>
						<div class="grid grid-cols-3 gap-1" title="Auto uses Fluid Systems/Contacts → VOIL/VGAS flags → Oil fallback. Choose Oil or Gas to force that phase explicitly.">
							{#each [['auto', 'Auto'], ['oil', 'Oil'], ['gas', 'Gas']] as [ft, label]}
								<button
									type="button"
									onclick={() => {
										workbench.lithoParams.hcFluidType = ft as 'auto' | 'gas' | 'oil';
										flushHcRun();
									}}
									class="h-5 rounded-xs border px-1.5 text-[10px] font-semibold transition-colors {(workbench.lithoParams.hcFluidType ?? 'auto') ===
									ft
										? 'border-emerald-700 bg-emerald-700 text-white'
										: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-slate-100'}"
								>
									{label}
								</button>
							{/each}
						</div>
					</div>
					<label class="mb-1 flex items-center gap-1.5 text-[10px] font-medium text-[var(--text-primary)] cursor-pointer">
						<input
							type="checkbox"
							bind:checked={workbench.lithoParams.hcUseFluidSystems}
							onchange={flushHcRun}
							class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
						/>
						<span>Use Project Fluid Systems (per pressure system)</span>
					</label>
					{#if fsApplied}
						<div class="mb-1 rounded-xs border border-sky-200 bg-sky-50/80 px-2 py-1 text-[9.5px] leading-snug text-sky-950">
							<span class="font-semibold">Fluid Systems active</span> ({fsApplied.systems.join(', ')} · {fsApplied.rows} rows).
							{#if fsOverridden.size > 0}
								Overrides manual {Array.from(fsOverridden).join(', ')} on matched rows — uncheck above to edit manually.
							{/if}
						</div>
					{/if}
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[10px] font-semibold uppercase text-[var(--text-secondary)]">
						P-T Regime
					</div>
					{#if tempFromCurve || presFromCurve}
						<div class="rounded-xs border border-amber-200 bg-amber-50/75 px-2 py-1 text-[9.5px] leading-snug text-amber-950">
							{#if tempFromCurve}
								<div>Temperature driven by <span class="mono-num font-semibold">{hcSummary?.temp_source}</span> ({fmtNum(hcSummary?.temp_curve_pct, 0)}% coverage); gradient used only for gaps.</div>
							{/if}
							{#if presFromCurve}
								<div>Pressure driven by <span class="mono-num font-semibold">{hcSummary?.pres_source}</span> ({fmtNum(hcSummary?.pres_curve_pct, 0)}% coverage); gradient used only for gaps.</div>
							{/if}
						</div>
					{/if}
					<button
						type="button"
						onclick={syncFluidPtFromSaturation}
						class="h-6 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-[10px] font-semibold text-[var(--text-secondary)] hover:bg-slate-100"
					>
						Sync from Saturation
					</button>
					<NumericScrubber
						label="Temperature Gradient"
						bind:value={workbench.lithoParams.fluidTempGrad}
						unit="°C/km"
						min={5}
						max={100}
						step={1}
						hint={tempFromCurve ? `Overridden by ${hcSummary?.temp_source} where finite` : undefined}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<NumericScrubber
						label="Surface Temperature"
						bind:value={workbench.lithoParams.fluidSurfTemp}
						unit="°C"
						min={0}
						max={60}
						step={1}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<NumericScrubber
						label="Pressure Gradient"
						bind:value={fluidPressureGradient.get, fluidPressureGradient.set}
						unit="psi/ft"
						min={Number(pressureGradientMpaKmToPsiFt(5).toFixed(4))}
						max={Number(pressureGradientMpaKmToPsiFt(25).toFixed(4))}
						step={0.001}
						decimals={4}
						hint={presFromCurve ? `Overridden by ${hcSummary?.pres_source} where finite` : undefined}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<NumericScrubber
						label="Surface Pressure"
						bind:value={fluidSurfacePressure.get, fluidSurfacePressure.set}
						unit="psia"
						min={0}
						max={Number(pressureMpaToPsi(5).toFixed(2))}
						step={0.1}
						decimals={2}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[10px] font-semibold uppercase text-[var(--text-secondary)]">
						Fluid Composition
					</div>
					<NumericScrubber
						label="Gas Gravity"
						bind:value={workbench.lithoParams.fluidGasGravity}
						unit="air = 1"
						min={0.55}
						max={1.5}
						step={0.01}
						hint={fsOverridden.has('gas_gravity') ? 'Overridden by Project Fluid Systems on matched rows' : undefined}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<NumericScrubber
						label="Oil API"
						bind:value={workbench.lithoParams.fluidOilApi}
						unit="°API"
						min={5}
						max={70}
						step={1}
						hint={fsOverridden.has('oil_api') ? 'Overridden by Project Fluid Systems on matched rows' : undefined}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<NumericScrubber
						label="Solution GOR"
						bind:value={fluidSolutionGor.get, fluidSolutionGor.set}
						unit="scf/STB"
						min={0}
						max={Number(gorMetricToScfStb(5000).toFixed(1))}
						step={10}
						decimals={1}
						hint={fsOverridden.has('gor') ? 'Overridden by Project Fluid Systems on matched rows' : undefined}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					<NumericScrubber
						label="Brine Salinity"
						bind:value={workbench.lithoParams.fluidSalinityPpm}
						unit="ppm"
						min={0}
						max={350000}
						step={1000}
						hint={fsOverridden.has('salinity_ppm') ? 'Overridden by Project Fluid Systems on matched rows' : undefined}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
					{#if workbench.lithoParams.hcCorrectionMethod === 'crossplot'}
						<label class="flex items-center gap-2 py-0.5 text-[10px] font-medium">
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.hcUseFiltrateInCrossplot}
								onchange={flushHcRun}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Use mud filtrate (flushed zone) in correction angle</span>
						</label>
						<label class="flex items-center gap-2 py-0.5 text-[10px] font-medium">
							<input
								type="checkbox"
								bind:checked={workbench.lithoParams.hcUseApparentDensity}
								onchange={flushHcRun}
								class="h-3.5 w-3.5 rounded-xs border-[var(--border-hairline)] text-[var(--accent-primary)]"
							/>
							<span>Use apparent electron density in correction angle</span>
						</label>
					{/if}
					{#if hcSummary && hcSummary.mode === 'dynamic'}
						<div class="rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[9.5px] leading-snug text-[var(--text-secondary)]">
							<div class="flex items-center justify-between">
								<span>In-situ P–T (med):</span>
								<span class="mono-num font-semibold text-[var(--text-primary)]">
									{fmtNum(hcSummary.median_temp_c ?? medianVisibleCurve('TEMP_FL'), 1)} °C · {fmtNum(hcSummary.median_pres_mpa ?? medianVisibleCurve('PRES_FL'), 1)} MPa
								</span>
							</div>
							<div class="flex items-center justify-between">
								<span>
									{hcSummary.filtrate_source?.startsWith('mud_filtrate')
										? `Filtrate (${hcSummary.filtrate_source.split(':')[1] ?? 'MF'}):`
										: 'Ref Brine (ρ / HI):'}
								</span>
								<span class="mono-num font-semibold text-sky-800">
									{fmtNum(
										hcSummary.median_rho_mf ??
											(workbench.lithoParams.hcUseApparentDensity
												? hcSummary.median_rho_w_app ?? hcSummary.median_rho_w
												: hcSummary.median_rho_w),
										2
									)} g/cc · {fmtNum(hcSummary.median_hi_mf ?? hcSummary.median_hi_w, 2)} v/v
								</span>
							</div>
							<div class="flex items-center justify-between">
								<span>Active HC (ρ / HI):</span>
								<span class="mono-num font-semibold text-emerald-800">
									{fmtNum(hcSummary.median_rho_h, 2)} g/cc · {fmtNum(hcSummary.median_hi_h, 2)} v/v
								</span>
							</div>
							{#if hcSummary.tvd_source}
								<div class="flex items-center justify-between">
									<span>TVD: <span class="mono-num">{hcSummary.tvd_source}</span></span>
									{#if hcSummary.tvd_valid_pct != null && hcSummary.tvd_valid_pct < 99.5}
										<span class="mono-num font-semibold text-amber-700">{fmtNum(hcSummary.tvd_valid_pct, 1)}% valid</span>
									{:else if hcSummary.tvd_valid_pct != null}
										<span class="mono-num text-emerald-700">{fmtNum(hcSummary.tvd_valid_pct, 0)}%</span>
									{/if}
								</div>
							{/if}
						</div>
					{/if}
					<div class="grid grid-cols-3 gap-1 text-[10px]">
						{#each [
							['RHO_W', 'ρw'],
							['RHO_O', 'ρo'],
							['RHO_G', 'ρg']
						] as [curve, label]}
							<div class="rounded-xs border border-[var(--border-hairline)] px-1.5 py-1 text-center">
								<span class="text-[var(--text-secondary)]">{label}</span>
								<div class="mono-num font-semibold">
									{fmtNum(medianVisibleCurve(curve), 2)} g/cc
								</div>
							</div>
						{/each}
					</div>
					<div class="grid grid-cols-3 gap-1 text-[10px]">
						{#each [
							['HI_W', 'HIw'],
							['HI_O', 'HIo'],
							['HI_G', 'HIg']
						] as [curve, label]}
							<div class="rounded-xs border border-[var(--border-hairline)] px-1.5 py-1 text-center">
								<span class="text-[var(--text-secondary)]">{label}</span>
								<div class="mono-num font-semibold">
									{fmtNum(medianVisibleCurve(curve), 2)} v/v
								</div>
							</div>
						{/each}
					</div>
				{/if}
				<NumericScrubber
					label="HC Flag Buffer"
					bind:value={workbench.lithoParams.hcBuffer}
					unit="frac"
					min={-0.05}
					max={0.15}
					step={0.005}
					decimals={3}
					onchange={scheduleHcRun}
					onrun={flushHcRun}
				/>

				<div class="grid grid-cols-[1fr_148px] items-center gap-x-2 py-0.5">
					<span class="text-xs font-medium text-[var(--text-primary)]">HC Flag Mode</span>
					<select
						bind:value={workbench.lithoParams.hcFlagMode}
						onchange={flushHcRun}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
					>
						<option value="strict">Beyond Clean-Sand Line</option>
						<option value="vsh_gr">Bulk clay &lt; VSH_GR − Tol</option>
					</select>
				</div>
				{#if workbench.lithoParams.hcFlagMode === 'vsh_gr'}
					<NumericScrubber
						label="VSH Tolerance"
						bind:value={workbench.lithoParams.hcVshTol}
						unit="v/v"
						min={0.0}
						max={0.3}
						step={0.01}
						decimals={2}
						onchange={scheduleHcRun}
						onrun={flushHcRun}
					/>
				{/if}
				{#if workbench.lithoParams.hcCorrectionMethod !== 'sxo_flushed_zone'}
					<div class="grid grid-cols-2 gap-x-2">
						<NumericScrubber
							label="Max Flushed S_hi"
							bind:value={workbench.lithoParams.hcMaxShc}
							unit="v/v"
							min={0.1}
							max={1.0}
							step={0.05}
							decimals={2}
							onchange={scheduleHcRun}
							onrun={flushHcRun}
						/>
						<NumericScrubber
							label="Shale Cutoff"
							bind:value={workbench.lithoParams.hcShaleCutoff}
							unit="v/v"
							min={0.1}
							max={1.0}
							step={0.05}
							decimals={2}
							onchange={scheduleHcRun}
							onrun={flushHcRun}
						/>
					</div>
				{/if}
				{#if workbench.lithoParams.hcCorrectionMethod === 'crossplot' && hcSummary && (hcSummary.ray_conditioning_status === 'ill_conditioned' || hcSummary.ray_conditioning_status === 'marginal' || (hcSummary.shc_capped_count ?? 0) > 0)}
					<div class="mt-1 rounded-xs border border-amber-300 bg-amber-50/90 px-2 py-1 text-[9.5px] leading-snug text-amber-950">
						<div class="flex items-center justify-between gap-1">
							<span>
								{#if hcSummary.ray_conditioning_status === 'ill_conditioned'}
									<strong>Ill-conditioned oil ray</strong> ({fmtNum(hcSummary.angle_to_sand_line_deg, 1)}° from sand line).
								{:else if hcSummary.ray_conditioning_status === 'marginal'}
									<strong>Marginal ray angle</strong> ({fmtNum(hcSummary.angle_to_sand_line_deg, 1)}° from sand line).
								{:else}
									<strong>{hcSummary.shc_capped_count}</strong> samples capped at S<sub>hi</sub> ≤ {fmtNum(hcSummary.max_shc ?? 0.85, 2)}.
								{/if}
								Flushed (S<sub>xo</sub>) is recommended for oil or radioactive sands.
							</span>
							<button
								type="button"
								onclick={() => {
									workbench.lithoParams.hcCorrectionMethod = 'sxo_flushed_zone';
									executeLithoPoro(false);
								}}
								class="shrink-0 rounded-xs border border-amber-700 bg-amber-700 px-1.5 py-0.5 text-[9px] font-semibold text-white hover:bg-amber-800"
							>
								Use Sxo
							</button>
						</div>
					</div>
				{/if}
				{#if porosityFrameMeta?.advisories && porosityFrameMeta.advisories.length > 0}
					<div class="mt-1 rounded-xs border border-sky-200 bg-sky-50/80 px-2 py-1 text-[9.5px] leading-snug text-sky-950">
						{#each porosityFrameMeta.advisories as adv}
							<div>{adv}</div>
						{/each}
					</div>
				{/if}

				{#if hcSummary}
					<div class="mt-1.5 rounded-sm border border-emerald-200 bg-emerald-50/50 p-1.5 text-[10px]">
						<div class="grid grid-cols-4 gap-1 text-center">
							<div>
								<div class="text-[var(--text-muted)]">HC Flagged</div>
								<div class="mono-num font-bold text-slate-800">
									{hcSummary.hc_flagged_count} ({fmtNum(hcSummary.hc_flagged_pct, 1)}%)
								</div>
								{#if hcSummary.hc_shifted_count != null && hcSummary.hc_shifted_count < hcSummary.hc_flagged_count}
									<div class="mono-num text-[9px] font-semibold text-amber-700">
										{hcSummary.hc_shifted_count} shifted
									</div>
								{/if}
							</div>
							<div>
								<div class="text-[var(--text-muted)]">Corr Angle</div>
								<div class="mono-num font-bold text-slate-800">
									{fmtNum(hcSummary.corr_angle, 1)}°
								</div>
							</div>
							<div>
								<div class="text-[var(--text-muted)]">Target Vsh,GR</div>
								<div class="mono-num font-bold text-emerald-800">
									{hcSummary.mean_vsh_gr_hc !== null ? fmtNum(hcSummary.mean_vsh_gr_hc, 3) : '—'}
								</div>
							</div>
							<div>
								<div class="text-[var(--text-muted)]">ΔNPHI / Δρb</div>
								<div class="mono-num font-bold text-blue-800">
									{hcSummary.mean_dnphi >= 0 ? '+' : ''}{fmtNum(hcSummary.mean_dnphi, 3)} / {hcSummary.mean_drhob >= 0 ? '+' : ''}{fmtNum(hcSummary.mean_drhob, 2)}
								</div>
							</div>
						</div>
						{#if workbench.lithoParams.hcCorrectionMethod === 'invaded_zone_standard' || workbench.lithoParams.hcCorrectionMethod === 'sxo_flushed_zone'}
							<div class="mt-1 border-t border-emerald-100 pt-1 text-center">
								<span class="text-[var(--text-muted)]">Mean S<sub>hi</sub> (1 − S<sub>xo</sub>):</span>
								<strong class="mono-num ml-1 text-emerald-900">
									{hcSummary.mean_invaded_hc_saturation != null
										? fmtNum(hcSummary.mean_invaded_hc_saturation, 2)
										: '—'}
								</strong>
							</div>
						{/if}
						{#if hcSummary.qc_assertions && hcSummary.qc_assertions.length > 0}
							<div class="mt-1.5 space-y-0.5 border-t border-emerald-200 pt-1 text-[9.5px]">
								<div class="font-semibold text-emerald-950">HC QC Checks</div>
								{#each hcSummary.qc_assertions as chk (chk.id)}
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
											<span class="font-medium text-slate-800">{chk.label}</span>
											<div class="text-[9px] text-slate-600">{chk.detail}</div>
										</div>
									</div>
								{/each}
							</div>
						{/if}
					</div>
				{/if}
				<button
					type="button"
					onclick={() => {
						workbench.crossplotTemplateOverride = 'hc-corr-qc';
						if (workbench.rightPaneTab === 'grid') {
							workbench.rightPaneTab = 'split';
						}
					}}
					title="Open the NPHI–RHOB HC Correction QC plot (Crossover, Separate Tracks, Δ Shift, Shift Vectors) in the right pane"
					class="mt-1.5 h-6 w-full rounded-xs border border-emerald-200 bg-emerald-50/80 px-2 text-[10.5px] font-semibold text-emerald-800 hover:bg-emerald-100"
				>
					Open NPHI–RHOB HC Correction QC Plot →
				</button>
			{/if}
		</ParameterSection>

		{#if workbench.lithoParams.model !== 'carbonate'}
		<ParameterSection
			title="Thomas-Stieber Thin-Bed & Resistivity"
			badge={workbench.tsParams.enabled
				? workbench.tsParams.showOverlay
					? 'TS Active'
					: 'TS Hidden'
				: 'On-Demand'}
		>
			<div class="mb-1.5 flex items-center justify-between gap-1 rounded-xs border border-teal-200 bg-teal-50/70 px-2 py-1 text-[10px] text-teal-950">
				<div class="flex items-center gap-1">
					<button
						type="button"
						onclick={() => setTsMode('single')}
						class="rounded-xs border px-1.5 py-0.5 text-[9.5px] font-semibold transition-colors {workbench.tsParams.mode ===
						'single'
							? 'border-teal-700 bg-teal-700 text-white'
							: 'border-teal-300 bg-white text-teal-800 hover:bg-teal-100'}"
					>
						Single
					</button>
					<button
						type="button"
						disabled={tsAvailableZones.length === 0}
						title={tsAvailableZones.length > 0
							? `Configure per-zone endpoints across ${tsAvailableZones.length} zones`
							: 'No zones/formation tops available in the active filter'}
						onclick={() => setTsMode('by_zone')}
						class="rounded-xs border px-1.5 py-0.5 text-[9.5px] font-semibold transition-colors disabled:opacity-40 {workbench.tsParams.mode ===
						'by_zone'
							? 'border-teal-700 bg-teal-700 text-white'
							: 'border-teal-300 bg-white text-teal-800 hover:bg-teal-100'}"
					>
						By Zone ({tsAvailableZones.length})
					</button>
				</div>
				<div class="flex shrink-0 items-center gap-1">
					<button
						type="button"
						onclick={autoPickThomasStieberEndpoints}
						title={workbench.tsParams.mode === 'by_zone'
							? 'Auto-pick Φmax, Φsh, Rh,sh, Rv,sh & survey θ for all zones (inherits well baseline where sand/shale is sparse)'
							: tsBrushedIndices
								? `Auto-pick Φmax, Φsh, Rh,sh, Rv,sh & survey θ from brushed selection (${tsBrushedIndices.size} pts)`
								: 'Auto-pick Φmax, Φsh, Rh,sh, Rv,sh & survey θ from active filter'}
						class="rounded-xs border border-teal-300 bg-white px-1.5 py-0.5 text-[9.5px] font-semibold text-teal-800 hover:bg-teal-100"
					>
						{workbench.tsParams.mode === 'by_zone' ? 'Auto-Pick All' : 'Auto-Pick'}
					</button>
					<button
						type="button"
						onclick={() => {
							workbench.crossplotTemplateOverride =
								workbench.crossplotTemplateOverride === 'thomas-stieber'
									? 'auto'
									: 'thomas-stieber';
						}}
						class="rounded-xs border px-1.5 py-0.5 text-[9.5px] font-semibold transition-colors {workbench.crossplotTemplateOverride ===
						'thomas-stieber'
							? 'border-teal-700 bg-teal-700 text-white'
							: 'border-teal-300 bg-white text-teal-800 hover:bg-teal-100'}"
					>
						{workbench.crossplotTemplateOverride === 'thomas-stieber'
							? 'TS Xplot Active'
							: 'TS Xplot →'}
					</button>
				</div>
			</div>

			<div class="mb-1.5 rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5">
				<div class="flex items-center justify-between gap-2">
					<label
						for="ts-vsh-source"
						class="shrink-0 text-[10px] font-semibold text-[var(--text-secondary)]"
					>
						Vshale Basis
					</label>
					<select
						id="ts-vsh-source"
						bind:value={workbench.tsParams.vshSource}
						onchange={() => {
							if (workbench.tsParams.enabled) executeThomasStieber(false);
						}}
						class="h-6 min-w-0 flex-1 rounded-xs border border-[var(--border-strong)] bg-[var(--bg-surface)] px-1.5 text-[10.5px] font-medium text-[var(--text-primary)] focus:border-teal-600 focus:outline-none"
					>
						<option value="auto">Auto (VSH_GR → VSHALE → VCLAY)</option>
						<option value="vsh_gr">GR Wet Shale (VSH_GR)</option>
						<option value="vshale">SSC Bulk Shale (Vclay + Vsilt)</option>
						<option value="vclay_norm">Shale-Normalized Clay (VCLAY / Vcl,sh)</option>
						<option value="vclay">Raw Dry Clay (VCLAY)</option>
					</select>
				</div>
				{#if workbench.tsParams.vshSource === 'vclay_norm'}
					<div class="mt-1.5 flex items-center justify-between gap-2 text-[10px]">
						<label
							for="ts-vclay-sh-ep"
							class="text-[var(--text-muted)]"
							title="Pure-shale dry clay fraction (v/v). Leave blank to auto-estimate from P95 of valid VCLAY."
						>
							Pure-Shale Vclay (v/v)
						</label>
						<div class="flex items-center gap-1">
							<input
								id="ts-vclay-sh-ep"
								type="number"
								min="0.10"
								max="1.00"
								step="0.01"
								placeholder="Auto P95"
								value={workbench.tsParams.vclayShaleEndpoint ?? ''}
								onchange={(e) => {
									const raw = (e.currentTarget as HTMLInputElement).value.trim();
									if (!raw) {
										workbench.tsParams.vclayShaleEndpoint = null;
									} else {
										const parsed = Number(raw);
										if (Number.isFinite(parsed)) {
											workbench.tsParams.vclayShaleEndpoint = Number(
												Math.max(0.1, Math.min(1.0, parsed)).toFixed(3)
											);
										}
									}
									if (workbench.tsParams.enabled) executeThomasStieber(false);
								}}
								class="mono-num h-6 w-20 rounded-xs border border-[var(--border-strong)] bg-[var(--bg-surface)] px-1.5 text-right text-[10.5px] text-[var(--text-primary)]"
							/>
							{#if workbench.tsParams.vclayShaleEndpoint !== null}
								<button
									type="button"
									onclick={() => {
										workbench.tsParams.vclayShaleEndpoint = null;
										if (workbench.tsParams.enabled) executeThomasStieber(false);
									}}
									class="rounded-xs border border-[var(--border-hairline)] px-1 py-0.5 text-[9px] text-[var(--text-muted)] hover:bg-slate-100"
								>
									Auto
								</button>
							{/if}
						</div>
					</div>
				{/if}
				{#if tsSummary?.vsh_source_used}
					<div class="mt-1 flex items-center justify-between text-[9.5px] text-[var(--text-muted)]">
						<span>Active curve: <strong class="mono-num text-[var(--text-secondary)]">{tsSummary.vsh_source_used}</strong></span>
						{#if tsSummary.vclay_shale_endpoint_used !== null && tsSummary.vclay_shale_endpoint_used !== undefined}
							<span class="mono-num">Vcl,sh = {fmtNum(tsSummary.vclay_shale_endpoint_used, 3)} v/v</span>
						{/if}
					</div>
				{/if}
			</div>

			{#if workbench.tsParams.mode === 'by_zone' && tsAvailableZones.length > 0}
				<div class="mb-1.5 overflow-hidden rounded-xs border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
					<table class="w-full table-fixed border-collapse text-[10px]">
						<thead>
							<tr class="border-b border-[var(--border-hairline)] bg-slate-50 text-[9px] font-semibold text-[var(--text-muted)] uppercase">
								<th class="w-6 py-1 text-center">On</th>
								<th class="py-1 pl-1 text-left">Zone</th>
								<th class="w-[56px] py-1 text-right">Φmax</th>
								<th class="w-[56px] py-1 text-right">Φsh</th>
								<th class="w-[44px] py-1 pr-1 text-right">OOB</th>
							</tr>
						</thead>
						<tbody class="divide-y divide-[var(--border-hairline)]">
							{#each tsAvailableZones as zName (zName)}
								{@const entry = workbench.tsParams.zoneParams[zName]}
								{@const zStat = tsSummary?.by_zone?.[zName]}
								{@const isFocused = tsActiveZone === zName}
								<tr
									class="transition-colors {isFocused
										? 'bg-teal-50/90'
										: 'hover:bg-slate-50'} {entry && !entry.enabled ? 'opacity-55' : ''}"
								>
									<td class="py-0.5 text-center">
										<input
											type="checkbox"
											checked={entry?.enabled ?? true}
											aria-label={`Enable Thomas-Stieber for zone ${zName}`}
											onchange={(e) =>
												updateTsZoneField(
													zName,
													'enabled',
													(e.currentTarget as HTMLInputElement).checked,
													true
												)}
											class="h-3 w-3 rounded-xs border-slate-300 text-teal-700 focus:ring-teal-600"
										/>
									</td>
									<td class="truncate py-0.5 pl-1">
										<button
											type="button"
											onclick={() => (workbench.tsParams.activeZone = zName)}
											title={`Focus ${zName} on TS Crossplot & edit Hagiwara resistivity parameters`}
											class="w-full truncate text-left font-medium {isFocused
												? 'font-bold text-teal-900'
												: 'text-[var(--text-primary)]'}"
										>
											{zName}
										</button>
									</td>
									<td class="px-0.5 py-0.5 text-right">
										<input
											type="number"
											step="0.005"
											min="0.12"
											max="0.45"
											aria-label={`${zName} clean sand porosity Φmax (v/v)`}
											title={entry?.sandInherited
												? 'Inherited from well baseline (sparse clean sand in zone)'
												: 'Clean sand porosity Φmax (v/v)'}
											value={entry?.drySandPoro ?? workbench.tsParams.drySandPoro}
											onchange={(e) => {
												const v = Number((e.currentTarget as HTMLInputElement).value);
												if (Number.isFinite(v)) {
													updateTsZoneField(
														zName,
														'drySandPoro',
														Number(Math.max(0.12, Math.min(0.45, v)).toFixed(3)),
														true
													);
												}
											}}
											class="mono-num w-full rounded-xs border px-1 py-0 text-right text-[10px] {entry?.sandInherited
												? 'border-amber-300 bg-amber-50/70 italic'
												: 'border-[var(--border-hairline)] bg-white'}"
										/>
									</td>
									<td class="px-0.5 py-0.5 text-right">
										<input
											type="number"
											step="0.005"
											min="0.02"
											max="0.30"
											aria-label={`${zName} pure shale porosity Φsh (v/v)`}
											title={entry?.shaleInherited
												? 'Inherited from well baseline (sparse pure shale in zone)'
												: 'Pure shale porosity Φsh (v/v)'}
											value={entry?.dryShalePoro ?? workbench.tsParams.dryShalePoro}
											onchange={(e) => {
												const v = Number((e.currentTarget as HTMLInputElement).value);
												if (Number.isFinite(v)) {
													updateTsZoneField(
														zName,
														'dryShalePoro',
														Number(Math.max(0.02, Math.min(0.3, v)).toFixed(3)),
														true
													);
												}
											}}
											class="mono-num w-full rounded-xs border px-1 py-0 text-right text-[10px] {entry?.shaleInherited
												? 'border-amber-300 bg-amber-50/70 italic'
												: 'border-[var(--border-hairline)] bg-white'}"
										/>
									</td>
									<td class="py-0.5 pr-1 text-right">
										{#if entry && !entry.enabled}
											<span class="rounded-xs bg-slate-100 px-1 text-[8.5px] text-slate-500">
												Off
											</span>
										{:else if zStat && zStat.oob_pct !== null && zStat.oob_pct !== undefined}
											<span
												class="mono-num rounded-xs px-1 text-[8.5px] font-semibold {zStat.oob_pct >=
												25
													? 'bg-rose-100 text-rose-800'
													: zStat.oob_pct >= 15
														? 'bg-amber-100 text-amber-800'
														: 'bg-emerald-100 text-emerald-800'}"
											>
												{Math.round(zStat.oob_pct)}%
											</span>
										{:else}
											<span class="text-[9px] text-slate-400">—</span>
										{/if}
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>

				{#if tsActiveZone && tsActiveZoneEntry}
					<div class="mb-1.5 rounded-xs border border-teal-200/80 bg-teal-50/35 px-1.5 py-1">
						<div class="mb-1 flex items-center justify-between gap-1">
							<span class="truncate text-[10px] font-semibold text-teal-950">
								Hagiwara · {tsActiveZone}
								{#if !tsActiveZoneEntry.enabled}
									<span class="font-normal text-slate-500">(TS Off)</span>
								{/if}
							</span>
							<button
								type="button"
								onclick={() => autoPickSingleTsZone(tsActiveZone)}
								title={`Auto-pick Φmax, Φsh, Rh,sh, Rv,sh & survey θ for ${tsActiveZone}`}
								class="shrink-0 rounded-xs border border-teal-300 bg-white px-1.5 py-0.5 text-[9px] font-semibold text-teal-800 hover:bg-teal-100"
							>
								Pick {tsActiveZone}
							</button>
						</div>
						<NumericScrubber
							label="Sand Lamina Rt (Rsand)"
							value={tsActiveZoneEntry.rsand}
							unit="Ω·m"
							min={0.5}
							max={500}
							step={1.0}
							decimals={1}
							onchange={(v) => updateTsZoneField(tsActiveZone, 'rsand', v, false)}
							onrun={() => {
								if (workbench.tsParams.enabled) executeThomasStieber(false);
							}}
						/>
						<NumericScrubber
							label="Shale Vertical Rt (Rv,sh)"
							value={tsActiveZoneEntry.rvShale}
							unit="Ω·m"
							min={0.2}
							max={50}
							step={0.2}
							decimals={2}
							onchange={(v) => updateTsZoneField(tsActiveZone, 'rvShale', v, false)}
							onrun={() => {
								if (workbench.tsParams.enabled) executeThomasStieber(false);
							}}
						/>
						<NumericScrubber
							label="Shale Horizontal Rt (Rh,sh)"
							value={tsActiveZoneEntry.rhShale}
							unit="Ω·m"
							min={0.2}
							max={50}
							step={0.2}
							decimals={2}
							onchange={(v) => updateTsZoneField(tsActiveZone, 'rhShale', v, false)}
							onrun={() => {
								if (workbench.tsParams.enabled) executeThomasStieber(false);
							}}
						/>
						<NumericScrubber
							label="Relative Dip Angle (θ)"
							value={tsActiveZoneEntry.theta}
							unit="deg"
							min={0}
							max={85}
							step={1.0}
							decimals={1}
							onchange={(v) => updateTsZoneField(tsActiveZone, 'theta', v, false)}
							onrun={() => {
								if (workbench.tsParams.enabled) executeThomasStieber(false);
							}}
						/>
						{#if tsActiveZoneEntry.rvShale < tsActiveZoneEntry.rhShale}
							<div class="mt-0.5 text-[9px] text-amber-800">
								⚠ Rv,sh ({fmtNum(tsActiveZoneEntry.rvShale, 2)}) &lt; Rh,sh ({fmtNum(tsActiveZoneEntry.rhShale, 2)}) — shales typically have Rv,sh ≥ Rh,sh.
							</div>
						{/if}
					</div>
				{/if}
			{:else}
				<div class="mb-1 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
					Shale &amp; Sand Porosity Endpoints
				</div>
				<NumericScrubber
					label="Clean Sand Porosity (Φmax)"
					bind:value={workbench.tsParams.drySandPoro}
					unit="v/v"
					min={0.12}
					max={0.45}
					step={0.005}
					decimals={3}
					onrun={() => {
						if (workbench.tsParams.enabled) executeThomasStieber(false);
					}}
				/>
				<NumericScrubber
					label="Pure Shale Porosity (Φsh)"
					bind:value={workbench.tsParams.dryShalePoro}
					unit="v/v"
					min={0.02}
					max={0.30}
					step={0.005}
					decimals={3}
					onrun={() => {
						if (workbench.tsParams.enabled) executeThomasStieber(false);
					}}
				/>

				<div class="mt-2 mb-1 text-[10px] font-semibold tracking-wider text-[var(--text-muted)] uppercase">
					Hagiwara (1995) Resistivity Modelling (Track 2)
				</div>
				<NumericScrubber
					label="Sand Lamina Rt (Rsand)"
					bind:value={workbench.tsParams.rsand}
					unit="Ω·m"
					min={0.5}
					max={500}
					step={1.0}
					decimals={1}
					onrun={() => {
						if (workbench.tsParams.enabled) executeThomasStieber(false);
					}}
				/>
				<NumericScrubber
					label="Shale Vertical Rt (Rv,sh)"
					bind:value={workbench.tsParams.rvShale}
					unit="Ω·m"
					min={0.2}
					max={50}
					step={0.2}
					decimals={2}
					onrun={() => {
						if (workbench.tsParams.enabled) executeThomasStieber(false);
					}}
				/>
				<NumericScrubber
					label="Shale Horizontal Rt (Rh,sh)"
					bind:value={workbench.tsParams.rhShale}
					unit="Ω·m"
					min={0.2}
					max={50}
					step={0.2}
					decimals={2}
					onrun={() => {
						if (workbench.tsParams.enabled) executeThomasStieber(false);
					}}
				/>
				<NumericScrubber
					label="Relative Dip Angle (θ)"
					bind:value={workbench.tsParams.theta}
					unit="deg"
					min={0}
					max={85}
					step={1.0}
					decimals={1}
					onrun={() => {
						if (workbench.tsParams.enabled) executeThomasStieber(false);
					}}
				/>
				{#if workbench.tsParams.rvShale < workbench.tsParams.rhShale}
					<div class="mt-0.5 text-[9px] text-amber-800">
						⚠ Rv,sh ({fmtNum(workbench.tsParams.rvShale, 2)}) &lt; Rh,sh ({fmtNum(workbench.tsParams.rhShale, 2)}) — shales typically have Rv,sh ≥ Rh,sh.
					</div>
				{/if}
			{/if}

			<div class="mt-1.5 flex items-center justify-between gap-2 text-[10.5px] text-[var(--text-secondary)]">
				<label for="ts-exclude-coal-bh" class="flex cursor-pointer items-center gap-1.5 select-none">
					<input
						id="ts-exclude-coal-bh"
						type="checkbox"
						bind:checked={workbench.tsParams.excludeCoalBadhole}
						onchange={() => {
							if (workbench.tsParams.enabled) executeThomasStieber(false);
						}}
						class="h-3.5 w-3.5 rounded-xs border-slate-300 text-teal-700 focus:ring-teal-600"
					/>
					<span>Exclude tight &amp; badhole rows (coal always nullified)</span>
				</label>
				{#if tsBrushedIndices !== null}
					<span class="mono-num rounded-xs border border-amber-300 bg-amber-50 px-1 py-0.5 text-[9px] font-semibold text-amber-900">
						Sel: {tsBrushedIndices.size} pts
					</span>
				{/if}
			</div>

			{#if tsTriaxialInfo.hasPair}
				<div class="mt-1 flex items-center justify-between gap-1 rounded-xs border border-indigo-200 bg-indigo-50/60 px-1.5 py-1 text-[10px] text-indigo-950">
					<label for="ts-use-triaxial" class="flex cursor-pointer items-center gap-1.5 select-none">
						<input
							id="ts-use-triaxial"
							type="checkbox"
							bind:checked={workbench.tsParams.useTriaxialRt}
							onchange={() => {
								if (workbench.tsParams.enabled) executeThomasStieber(false);
							}}
							class="h-3.5 w-3.5 rounded-xs border-indigo-300 text-indigo-700 focus:ring-indigo-600"
						/>
						<span>
							Triaxial <span class="mono-num font-semibold">{tsTriaxialInfo.rvCurve}/{tsTriaxialInfo.rhCurve}</span> (Hagiwara 1997)
						</span>
					</label>
					<button
						type="button"
						onclick={() => {
							workbench.crossplotTemplateOverride = 'klein-anisotropy';
						}}
						class="shrink-0 rounded-xs border border-indigo-300 bg-white px-1.5 py-0.5 text-[9px] font-semibold text-indigo-800 hover:bg-indigo-100"
					>
						Klein Rv–Rh →
					</button>
				</div>
			{/if}

			<div class="mt-1.5 flex flex-wrap items-center gap-1.5">
				<button
					type="button"
					disabled={wellData.isCalculating || workbench.lithoParams.model === 'vsh_bulk'}
					onclick={() => executeThomasStieber(false)}
					class="h-7 min-w-[130px] flex-1 rounded-sm border border-teal-700 bg-teal-700 px-2 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
				>
					{wellData.isCalculating
						? 'Estimating TS...'
						: tsBrushedIndices !== null
							? workbench.tsParams.enabled
								? `Update TS (${tsBrushedIndices.size} pts)`
								: `Estimate TS (${tsBrushedIndices.size} pts)`
							: workbench.tsParams.mode === 'by_zone'
								? workbench.tsParams.enabled
									? 'Update TS (By Zone)'
									: 'Estimate TS (By Zone)'
								: workbench.tsParams.enabled
									? 'Update Thomas-Stieber'
									: 'Estimate Thomas-Stieber'}
				</button>
				{#if workbench.tsParams.enabled || hasTsCurvesPresent}
					<button
						type="button"
						onclick={toggleThomasStieberOverlay}
						title={workbench.tsParams.showOverlay
							? 'Hide Thomas-Stieber track overlay (keeps computed curves)'
							: 'Show Thomas-Stieber track overlay'}
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100"
					>
						{workbench.tsParams.showOverlay ? 'Hide' : 'Show'}
					</button>
					{#if tsBrushedIndices !== null && tsBrushedIndices.size > 0 && hasTsCurvesPresent}
						<button
							type="button"
							disabled={wellData.isCalculating}
							onclick={() => resetThomasStieber('selection')}
							title="Clear Thomas-Stieber curves only inside the brushed selection"
							class="h-7 rounded-sm border border-amber-300 bg-amber-50 px-2 text-xs font-medium text-amber-900 hover:bg-amber-100 disabled:opacity-50"
						>
							Clear Sel
						</button>
					{/if}
					<button
						type="button"
						disabled={wellData.isCalculating}
						onclick={() => resetThomasStieber('full')}
						title="Reset and delete all Thomas-Stieber curves from well tracks, cache, and database"
						class="h-7 rounded-sm border border-rose-300 bg-rose-50 px-2 text-xs font-semibold text-rose-800 hover:bg-rose-100 disabled:opacity-50"
					>
						Reset TS
					</button>
				{/if}
			</div>

			{#if workbench.tsParams.enabled && tsSummary}
				<div class="mt-1.5 space-y-1 rounded-sm border border-teal-200 bg-teal-50/50 p-1.5 text-[10px]">
					<div class="flex items-center justify-between text-[9px] text-slate-600">
						<span class="font-semibold text-teal-900">
							{tsSummary.scoped_to_selection
								? 'Brushed Selection'
								: tsSummary.by_zone_mode
									? 'By Zone'
									: 'Active Filter'}
							{#if tsSummary.valid_count !== undefined}
								· <span class="mono-num">{tsSummary.valid_count}</span> pts
							{/if}
						</span>
						{#if (tsSummary.excluded_flag_count ?? 0) > 0}
							<span class="mono-num text-slate-500">
								Nullified:
								{#if (tsSummary.excluded_coal_count ?? 0) > 0}
									{tsSummary.excluded_coal_count} coal
								{/if}
								{#if (tsSummary.excluded_tight_count ?? 0) > 0}
									{(tsSummary.excluded_coal_count ?? 0) > 0 ? ' · ' : ''}{tsSummary.excluded_tight_count} tight
								{/if}
								{#if (tsSummary.excluded_badhole_count ?? 0) > 0}
									{(tsSummary.excluded_coal_count ?? 0) > 0 || (tsSummary.excluded_tight_count ?? 0) > 0 ? ' · ' : ''}{tsSummary.excluded_badhole_count} bh
								{/if}
							</span>
						{/if}
					</div>
					<div class="grid grid-cols-6 gap-1 text-center">
						<div>
							<div class="text-[var(--text-muted)]">Vsh,lam</div>
							<div class="mono-num font-bold text-slate-800">
								{fmtNum(tsSummary.mean_vsh_lam, 3)}
							</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">Vsh,dis</div>
							<div class="mono-num font-bold text-slate-600">
								{fmtNum(tsSummary.mean_vsh_dis, 3)}
							</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">Vsh,str</div>
							<div class="mono-num font-bold text-red-800">
								{fmtNum(tsSummary.mean_vsh_str, 3)}
							</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">Φe (TS)</div>
							<div class="mono-num font-bold text-blue-800">
								{fmtNum(tsSummary.mean_phie_ts, 3)}
							</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">Φsand Uplift</div>
							<div class="mono-num font-bold text-teal-800">
								+{fmtNum(tsSummary.mean_porosity_uplift_vv, 3)}
							</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">Rt Log RMSE</div>
							<div class="mono-num font-bold text-purple-900">
								{tsSummary.rt_rmse_decade !== null
									? `${fmtNum(tsSummary.rt_rmse_decade, 2)} dec`
									: '—'}
							</div>
						</div>
					</div>
					{#if tsSummary.oob_pct !== undefined}
						<div
							class="flex flex-wrap items-center justify-between gap-1 rounded-xs border px-1.5 py-0.5 text-[9px] {(tsSummary.oob_pct ?? 0) >= 25
								? 'border-amber-300 bg-amber-50 text-amber-950'
								: 'border-teal-200/80 bg-white/70 text-slate-700'}"
						>
							<span class="mono-num font-semibold">
								Simplex OOB: {fmtNum(tsSummary.oob_pct, 1)}%
								<span class="font-normal text-slate-500">
									(↓{fmtNum(tsSummary.oob_below_pct, 1)}% · ↑{fmtNum(tsSummary.oob_above_pct, 1)}%)
								</span>
							</span>
							{#if (tsSummary.singularity_pct ?? 0) > 0}
								<span class="mono-num text-purple-900">
									Rt Singularity: {fmtNum(tsSummary.singularity_pct, 1)}%
								</span>
							{/if}
							{#if (tsSummary.oob_pct ?? 0) >= 25}
								<div class="w-full text-[8.5px] leading-tight text-amber-900">
									{(tsSummary.oob_below_pct ?? 0) >= (tsSummary.oob_above_pct ?? 0)
										? 'High OOB below dispersed envelope — try Auto-Pick or lower Φmax / check cementation.'
										: 'High OOB above structural envelope — check HC/gas effect or raise Φmax.'}
								</div>
							{/if}
						</div>
					{/if}
				</div>
			{/if}
		</ParameterSection>
		{/if}

		<ParameterSection
			title="Pre-Trained PIML & Conformal Prediction"
			badge={`CI=${Math.round((1 - conformalAlpha) * 100)}%`}
		>
			<div class="mb-1.5 flex items-center justify-between rounded-xs border border-indigo-200 bg-indigo-50/70 px-2 py-1 text-[10px] text-indigo-900">
				<span class="font-semibold">
					{mlModelsStatus?.pretrained_available
						? 'Pre-Trained Bundle Loaded'
						: mlModelsStatus
							? 'Synthetic Fallback Mode'
							: 'predict_pipeline.py Active'}
				</span>
				<span class="rounded-xs bg-indigo-100 px-1 py-0.5 font-mono text-[9px] font-bold text-indigo-800">
					{authState.isDemoMode ? 'Read-Only Training' : 'Conformal P10–P90'}
				</span>
			</div>

			{#if mlModelsStatus && !mlModelsStatus.pretrained_available}
				<div class="mb-2 rounded-xs border border-amber-300 bg-amber-50/80 px-2 py-1.5 text-[10px] leading-snug text-amber-950">
					<div class="font-semibold text-amber-900">No pre-trained model file found</div>
					<div class="mt-0.5 text-amber-800">
						Expected <span class="font-mono">{mlModelsStatus.expected_path}</span>. Running inference will fit an on-the-fly physics-guided synthetic conformal model on the current well's logs (<span class="font-mono">GR, RHOB, NPHI, RT</span>).
					</div>
				</div>
			{:else if mlModelsStatus?.pretrained_available && mlModelsStatus.model_path}
				<div class="mb-1.5 truncate rounded-xs border border-emerald-200 bg-emerald-50/60 px-2 py-1 text-[10px] text-emerald-900" title={mlModelsStatus.model_path}>
					Source: <span class="font-mono">{mlModelsStatus.model_path}</span>
				</div>
			{/if}

			<div class="grid grid-cols-[1fr_140px] items-center gap-x-2 py-0.5">
				<span class="text-xs font-medium text-[var(--text-primary)]">
					{mlModelsStatus && !mlModelsStatus.pretrained_available ? 'Fallback Suite' : 'Pre-Trained Suite'}
				</span>
				<select
					bind:value={mlModelConfig}
					class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0 text-xs font-medium text-[var(--text-primary)]"
				>
					{#if mlModelsStatus && mlModelsStatus.suites.length > 0}
						{#each mlModelsStatus.suites as suite (suite.key)}
							<option value={suite.key}>{suite.label}</option>
						{/each}
					{:else}
						<option value="clastic">Clastic</option>
						<option value="carbonate">Carbonate</option>
					{/if}
				</select>
			</div>

			<NumericScrubber
				label="Conformal Alpha (α)"
				bind:value={conformalAlpha}
				min={0.05}
				max={0.4}
				step={0.02}
				decimals={2}
			/>

			<div class="mt-1.5 flex items-center gap-1.5">
				<button
					type="button"
					disabled={wellData.isCalculating}
					onclick={() => executePretrainedMlInference(false)}
					class="h-7 flex-1 rounded-sm border border-indigo-600 bg-indigo-600 px-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
				>
					{#if wellData.isCalculating}
						Running Conformal Inference...
					{:else if mlModelsStatus && !mlModelsStatus.pretrained_available}
						Run Synthetic Conformal Inference
					{:else}
						Run Pre-Trained Conformal Inference
					{/if}
				</button>
				{#if hasMlCurves}
					<button
						type="button"
						disabled={wellData.isCalculating}
						onclick={revertMlInference}
						title="Clear conformal uncertainty curves (*_P10 / *_P50 / *_P90)"
						class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 text-xs font-medium text-[var(--text-secondary)] hover:bg-slate-100 disabled:opacity-50"
					>
						Reset
					</button>
				{/if}
			</div>

			{#if mlSummary}
				<div class="mt-1.5 rounded-sm border border-indigo-200 bg-indigo-50/50 p-1.5 text-[10px]">
					<div class="mb-1 flex items-center justify-between border-b border-indigo-100 pb-1 text-[9px] text-indigo-900">
						<span class="font-semibold truncate" title={mlSummary.model_source}>{mlSummary.model_source}</span>
						{#if mlSummary.fallback_used}
							<span class="rounded-xs bg-amber-100 px-1 py-0.2 font-mono text-[8px] font-bold text-amber-900">Fallback</span>
						{/if}
					</div>
					<div class="grid grid-cols-3 gap-1 text-center">
						<div>
							<div class="text-[var(--text-muted)]">Φ Band Width</div>
							<div class="mono-num font-bold text-indigo-900">
								±{fmtNum(mlSummary.phit_mean_width_vv / 2, 3)} v/v
							</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">Sw Band Width</div>
							<div class="mono-num font-bold text-purple-900">
								±{fmtNum(mlSummary.sw_mean_width_vv / 2, 3)} v/v
							</div>
						</div>
						<div>
							<div class="text-[var(--text-muted)]">K P90/P10</div>
							<div class="mono-num font-bold text-amber-900">
								{fmtNum(mlSummary.perm_median_p90_p10_factor, 1)}×
							</div>
						</div>
					</div>
				</div>
			{/if}
		</ParameterSection>

		{#if wellData.coreComparison.poro.count > 0 || (wellData.poroCoreMetrics && wellData.poroCoreMetrics.count > 0)}
			{@const cc = wellData.coreComparison}
			{@const activePoro = cc.activePoroCurve}
			{@const pStat = cc.poro}
			{@const backendFallback =
				activePoro === 'PHIE'
					? (wellData.poroCoreMetrics?.phie ?? wellData.poroCoreMetrics)
					: (wellData.poroCoreMetrics?.phit ?? wellData.poroCoreMetrics)}
			{@const pCount = pStat.count || backendFallback?.count || 0}
			{@const rmseVal = pStat.rmse ?? backendFallback?.rmse ?? null}
			{@const maeVal = pStat.mae ?? backendFallback?.mae ?? null}
			{@const biasVal = pStat.bias ?? backendFallback?.bias ?? null}
			{@const cccVal = pStat.ccc ?? (backendFallback as any)?.ccc ?? null}
			{@const r2Fallback = pStat.r2 ?? backendFallback?.r2 ?? null}
			<ParameterSection
				title={`Core Calibration QC (${activePoro} × CPORE)`}
				badge={`n=${pCount}${pStat.excludedCount > 0 ? ` · ${pStat.excludedCount} excl` : ''}`}
			>
				<div class="grid grid-cols-4 gap-1 text-center" title={buildPoroStatsTooltip(pStat)}>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">RMSE</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradePoroRmse(rmseVal))}">
							{fmtNum(rmseVal, 4)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">MAE</div>
						<div class="mono-num text-[11px] font-bold text-[var(--text-primary)]">
							{fmtNum(maeVal, 4)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[9.5px] text-[var(--text-muted)]">Bias</div>
						<div class="mono-num text-[11px] font-bold {metricCardToneClass(gradePoroBias(biasVal))}">
							{biasVal !== null && biasVal >= 0 ? '+' : ''}{fmtNum(biasVal, 4)}
						</div>
					</div>
					<div
						class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1"
						title={cccVal !== null
							? `Lin's CCC=${fmtNum(cccVal, 3)} | Pearson r=${fmtNum(pStat.pearson_r, 3)} | 1:1 R²=${fmtNum(r2Fallback, 3)}`
							: `1:1 R²=${fmtNum(r2Fallback, 3)}`}
					>
						<div class="text-[9.5px] text-[var(--text-muted)]">{cccVal !== null ? 'CCC' : 'R²₁:₁'}</div>
						<div
							class="mono-num text-[11px] font-bold {metricCardToneClass(
								cccVal !== null ? gradeCcc(cccVal) : gradeR2Parity(r2Fallback)
							)}"
						>
							{fmtNum(cccVal ?? r2Fallback, 3)}
						</div>
					</div>
				</div>
				<button
					type="button"
					onclick={() => {
						workbench.crossplotTemplateOverride = 'core-qc';
						workbench.coreQcView = 'poro';
					}}
					class="mt-1.5 h-6 w-full rounded-xs border border-blue-200 bg-blue-50/80 px-2 text-[10.5px] font-semibold text-blue-700 hover:bg-blue-100"
				>
					Open {activePoro} × CPORE Crossplot &amp; Depth Error →
				</button>
			</ParameterSection>
		{/if}
		<!--
			<ParameterSection title="Core Calibration QC" badge={`n=${wellData.poroCoreMetrics.count}`}>
				<div class="grid grid-cols-3 gap-1.5 text-center">
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[10px] text-[var(--text-muted)]">RMSE</div>
						<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
							{fmtNum(wellData.poroCoreMetrics.rmse, 4)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[10px] text-[var(--text-muted)]">MAE</div>
						<div class="mono-num text-xs font-bold text-[var(--text-primary)]">
							{fmtNum(wellData.poroCoreMetrics.mae, 4)}
						</div>
					</div>
					<div class="rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-app)] p-1">
						<div class="text-[10px] text-[var(--text-muted)]">R²</div>
						<div class="mono-num text-xs font-bold text-[var(--status-ok)]">
							{fmtNum(wellData.poroCoreMetrics.r2, 3)}
						</div>
					</div>
				</div>
			</ParameterSection>
		{/if}

		-->
		{#if wellData.poroGrainDensityProvenance?.applied}
			{@const gd = wellData.poroGrainDensityProvenance}
			<div
				class="mx-2 mt-1 rounded-sm border border-emerald-200 bg-emerald-50 px-2 py-1 text-[10px] text-emerald-900"
			>
				<div class="flex items-center justify-between font-semibold">
					<span>Grain-density correlation applied in Porosity</span>
					<span class="mono-num">ρ<sub>ma</sub> = {fmtNum(gd.rho_ma_mean, 4)} g/cc</span>
				</div>
				<div class="mt-0.5 text-[9.5px] text-emerald-800">
					{gd.mode === 'multivariate' ? 'Multi-log' : 'Single gamma'} ρ<sub>ma</sub> replaced the
					mineral-model value at
					<span class="mono-num">{gd.points_replaced}</span>/<span class="mono-num"
						>{gd.points_total}</span
					> points
					{#if Array.isArray(gd.drivers) && gd.drivers.length > 0}
						· drivers: <span class="mono-num">{gd.drivers.filter(Boolean).join(', ')}</span>
					{/if}
					· Δρ<sub>ma</sub> mean {gd.delta_mean >= 0 ? '+' : ''}{fmtNum(gd.delta_mean, 4)} g/cc
					(|Δ| {fmtNum(gd.delta_abs_mean, 4)})
				</div>
				<div class="mt-0.5 text-[9px] text-emerald-700/80">
					Saved as the <span class="mono-num">RHOM</span> curve — open the Porosity Methods
					comparison to plot it against the mineral-model matrix density.
				</div>
			</div>
		{/if}

		<div class="m-2">
			<CalculationProvenanceDrawer
				envelope={lithoPoroProvenanceEnvelope}
				title="Lithology & Porosity Equation & Provenance"
				draftParams={lithoPoroDraftParams}
				runHistory={wellData.getModuleRunHistory(['porosity', 'lithology', 'litho-poro', 'hc_correction'])}
				onRerun={() => void executeLithoPoro(true)}
			/>
		</div>

		{#if wellData.lastError}
			<div class="m-2 rounded-sm border border-red-200 bg-red-50 p-2 text-xs text-[var(--status-error)]">
				{wellData.lastError}
			</div>
		{/if}
	</div>

	<!-- Execution Bar -->
	<div
		class="flex h-9 shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-app)] px-2.5"
	>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving}
			onclick={() => executeLithoPoro(false)}
			class="h-7 flex-1 mr-1.5 rounded-sm bg-[var(--accent-primary)] px-3 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
		>
			{wellData.isCalculating ? 'Running...' : 'Run (⌘+Enter)'}
		</button>
		<button
			type="button"
			disabled={wellData.isCalculating || wellData.isSaving || !wellData.hasPendingComputed('litho-poro')}
			onclick={saveLithoPoro}
			title={wellData.hasPendingComputed('litho-poro')
				? wellData.getPendingSaveTooltip(
						'litho-poro',
						'Save computed Lithology & Porosity curves directly to the well'
					)
				: 'Run the calculation first to enable saving'}
			class="h-7 rounded-sm border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
		>
			{wellData.isSaving ? 'Saving...' : 'Save'}
		</button>
	</div>
</div>
