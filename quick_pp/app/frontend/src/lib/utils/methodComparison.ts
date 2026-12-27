import { postJson } from '$lib/api/client';
import { projectData } from '$lib/state/projectData.svelte';
import { wellData } from '$lib/state/wellData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { carbonateParameters, fluidDensityParameters, thomasStieberAvailable } from '$lib/utils/lithology';

export interface PermSwirrInfo {
	mode_requested: string;
	mode_used: string;
	curve_used: string | null;
	source_basis: string | null;
	target_basis: string | null;
	basis_converted: boolean;
	circularity_risk: boolean;
	coverage_pct: number;
	fallback_rows: number;
	swb_floored_rows?: number;
	min: number | null;
	median: number | null;
	max: number | null;
	warnings: string[];
	notes: string[];
}

export interface MethodComparison {
	/** Continuous rho_fl engine QC curves (RHO_FL, RHO_MF, SXO_EST, PHID_RAW_100, RHO_FL_TIER). */
	rho_fl_diagnostics?: Partial<Record<string, (number | null)[]>> | null;
	rho_fl_pre_hc_rerouted?: boolean | null;
	depth: number[];
	curves: Partial<Record<string, (number | null)[]>>;
	errors: Partial<Record<string, string>>;
	rhom?: (number | null)[] | null;
	rho_fluid?: number | null;
	rhob_raw?: (number | null)[] | null;
	rhob_used?: (number | null)[] | null;
	gr?: (number | null)[] | null;
	gr_source?: string | null;
	phit?: (number | null)[] | null;
	phie?: (number | null)[] | null;
	phit_sand?: (number | null)[] | null;
	coal_mask?: boolean[] | null;
	gas_mask?: boolean[] | null;
	vshale?: (number | null)[] | null;
	vclay?: (number | null)[] | null;
	vsilt?: (number | null)[] | null;
	vsh_lam?: (number | null)[] | null;
	swt?: (number | null)[] | null;
	swe?: (number | null)[] | null;
	swirr_used?: (number | null)[] | null;
	swirr_info?: PermSwirrInfo | null;
	porosity_curve?: string | null;
	sat_basis?: string | null;
	mb_fluid_summary?: string | null;
}

const SWIRR_CURVE_PRIORITY = ['SWIRR', 'SWI', 'SW_IRR', 'SWIR'];

import {
	detectGrainSizeCurves,
	isLikelyGrainSizeCurve,
	resolveChooRgCurve
} from '$lib/utils/chooGrainSize';

export { detectGrainSizeCurves, isLikelyGrainSizeCurve, resolveChooRgCurve };

export function detectSwirrCurves(curves: Record<string, number[]>): string[] {
	const found: string[] = [];
	for (const name of SWIRR_CURVE_PRIORITY) {
		const arr = curves[name];
		if (Array.isArray(arr) && arr.some((v) => Number.isFinite(v) && v > 0)) {
			found.push(name);
		}
	}
	for (const [name, arr] of Object.entries(curves)) {
		if (found.includes(name)) continue;
		// Exclude auto-generated SWIRR_BUCKLES so Buckles output doesn't masquerade as an external SWIRR log
		if (name.toUpperCase() === 'SWIRR_BUCKLES') continue;
		if (
			/^SWIRR/i.test(name) &&
			Array.isArray(arr) &&
			arr.some((v) => Number.isFinite(v) && v > 0)
		) {
			found.push(name);
		}
	}
	return found;
}

export function buildPermRequestPayload(options?: { save?: boolean }) {
	const lp = workbench.lithoParams;
	const pp = workbench.permParams;
	const curves = wellData.curves;
	const phitSand = curves['PHIT_SAND'] ?? [];
	const useTs =
		thomasStieberAvailable(
			lp.model,
			Boolean(workbench.tsParams.enabled && phitSand.some((v) => Number.isFinite(v)))
		) && workbench.tsParams.useInPerm;
	const clean = (arr: number[] | undefined) =>
		arr?.length ? arr.map((v) => (Number.isFinite(v) ? v : null)) : undefined;

	const availSwirr = detectSwirrCurves(curves);
	const resolvedSwirrCurve =
		pp.swirrCurve && availSwirr.includes(pp.swirrCurve)
			? pp.swirrCurve
			: (availSwirr[0] ?? pp.swirrCurve) || null;
	const swirrArr =
		pp.swirrMode === 'curve' && resolvedSwirrCurve ? clean(curves[resolvedSwirrCurve]) : undefined;
	const resolvedRgCurve =
		pp.chooPrefactorSource === 'rg_curve' ? resolveChooRgCurve(pp.rgCurve, curves) : null;

	return {
		method: pp.method,
		lithology_model: lp.model,
		m: pp.m,
		A: pp.A,
		B: pp.autoB ? null : pp.B,
		C: pp.C,
		auto_B: pp.autoB,
		use_continuous_m: pp.useContinuousM,
		choo_prefactor_source: pp.chooPrefactorSource,
		rg_um: pp.rgUm,
		rg_curve: resolvedRgCurve,
		rg_curve_unit: pp.rgCurveUnit,
		rg_curve_is_diameter: pp.rgCurveIsDiameter,
		rg_fallback: pp.rgFallback,
		rg_values: resolvedRgCurve ? clean(curves[resolvedRgCurve]) : undefined,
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
		swirr_curve: pp.swirrMode === 'curve' ? resolvedSwirrCurve : null,
		swirr_values: swirrArr,
		swirr_fallback: pp.swirrFallback,
		swirr_basis: pp.swirrBasis,
		bvw_irr: pp.bvwIrr,
		enforce_swb_floor: pp.enforceSwbFloor,
		save_swirr_curve: pp.saveSwirrCurve,
		use_matrix_porosity: pp.useMatrixPorosity,
		perm_min: pp.clampPerm ? pp.permMin : null,
		perm_max: pp.clampPerm ? pp.permMax : null,
		use_thomas_stieber: useTs,
		sat_basis: projectData.poroSatBasis,
		depths: clean(curves['DEPT'] ?? curves['DEPTH']),
		phit: clean(curves['PHIT']),
		phie: clean(curves['PHIE']),
		m_calc: pp.autoB && pp.useContinuousM ? clean(curves['M_CALC']) : undefined,
		vclay: clean(curves['VCLAY'] ?? curves['VSHALE']),
		vshale: clean(curves['VSHALE']),
		vsilt: clean(curves['VSILT']),
		phit_sand: useTs ? clean(phitSand) : undefined,
		vsh_lam: useTs ? clean(curves['VSH_LAM']) : undefined,
		vsh_dis: useTs ? clean(curves['VSH_DIS']) : undefined,
		vsh_str: useTs ? clean(curves['VSH_STR']) : undefined,
		min_depth: workbench.depthFilter?.min ?? null,
		max_depth: workbench.depthFilter?.max ?? null,
		zones: workbench.selectedZones.length ? [...workbench.selectedZones] : null,
		save: options?.save ?? false
	};
}

export function comparisonRequest(kind: 'porosity' | 'permeability') {
	const lp = workbench.lithoParams;
	const filter = {
		min_depth: workbench.depthFilter?.min ?? null,
		max_depth: workbench.depthFilter?.max ?? null,
		zones: workbench.selectedZones.length ? [...workbench.selectedZones] : null,
		save: false
	};
	if (kind === 'porosity') {
		const activeOverrides = lp.bypassManualOverrides
			? []
			: (lp.manualOverrides ?? []).filter((o) => o.enabled !== false);
		return {
			method: lp.porosityMethod,
			lithology_model: lp.model,
			use_hc_corrected: lp.logCorrectionMode === 'hc',
			use_enhanced_logs: workbench.enhanceParams.useEnhancedLogs,
			...workbench.qcInputFlags,
			dry_sand_point: [lp.drySandNphi, lp.drySandRhob],
			dry_silt_point: [lp.drySiltNphi, lp.drySiltRhob],
			dry_clay_point: [lp.dryClayNphi, lp.dryClayRhob],
			fluid_point: [lp.fluidNphi, lp.fluidRhob],
			fluid_density: fluidDensityParameters(lp, workbench.saturationParams),
			silt_line_angle: lp.siltLineAngle,
			sonic_fluid_dt: lp.sonicFluidDt,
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
			badhole_rhob_method: lp.badholeRhobMethod,
			badhole_rhob_include_nphi: lp.badholeRhobIncludeNphi,
			badhole_nphi_scope: lp.badholeNphiScope ?? 'severe_only',
			badhole_nphi_method: lp.badholeNphiMethod ?? null,
			badhole_nphi_dcali_threshold: lp.badholeNphiDcaliThreshold ?? 3.5,
			badhole_nphi_max_threshold: lp.badholeNphiMaxThreshold ?? 0.45,
			badhole_use_env_corr_in_mild: lp.badholeUseEnvCorrInMild ?? true,
			use_qaqc_rhob_recon: false,
			manual_overrides: activeOverrides.length ? activeOverrides : undefined,
			...carbonateParameters(lp),
			...filter
		};
	}
	return buildPermRequestPayload({ save: false });
}

export function comparisonKey(kind: 'porosity' | 'permeability') {
	const porosityInputs =
		kind === 'porosity'
			? Object.fromEntries(
					Object.entries(wellData.curves).filter(
						([name]) =>
							name.startsWith('V') ||
							name.endsWith('_ORI') ||
							name.endsWith('_IMP') ||
							name.endsWith('_IMP_FLAG') ||
							name.endsWith('_ENV_CORR') ||
							name.endsWith('_QC_CONF') ||
							name.endsWith('_NORM') ||
							name.endsWith('_ENH') ||
							[
								'DEPT',
								'DEPTH',
								'PHIT',
								'RHOM',
								'NPHI',
								'RHOB',
								'NPHI_HC',
								'RHOB_HC',
								'DTC',
								'DT',
								'GR',
								'BADHOLE',
								'BAD_HOLE',
								'BAD_HOLE_FLAG',
								'COAL_FLAG',
								'TIGHT_FLAG'
							].includes(name)
					)
				)
			: null;
	return JSON.stringify([
		workbench.projectId,
		workbench.wellId,
		wellData.wellLoadGeneration,
		comparisonRequest(kind),
		kind === 'porosity' ? workbench.lithoParams : null,
		porosityInputs
	]);
}

export async function calculateMethodComparison(kind: 'porosity' | 'permeability') {
	const key = comparisonKey(kind);
	const project = workbench.projectId;
	const well = workbench.wellId;
	if (!project || !well) throw new Error('Select a well before calculating a comparison.');
	const data = await postJson<MethodComparison>(
		`/quick_pp/workspace/projects/${encodeURIComponent(project)}/wells/${encodeURIComponent(well)}/${kind}_comparison`,
		comparisonRequest(kind)
	);
	return { key, data };
}
