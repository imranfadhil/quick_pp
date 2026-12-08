import { postJson } from '$lib/api/client';
import { wellData } from '$lib/state/wellData.svelte';
import { workbench } from '$lib/state/workbench.svelte';
import { carbonateParameters, fluidDensityParameters, thomasStieberAvailable } from '$lib/utils/lithology';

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
	coal_mask?: boolean[] | null;
	vshale?: (number | null)[] | null;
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
	const pp = workbench.permParams;
	const curves = wellData.curves;
	const phitSand = curves['PHIT_SAND'] ?? [];
	const useTs =
		thomasStieberAvailable(
			lp.model,
			Boolean(workbench.tsParams.enabled || phitSand.some((v) => Number.isFinite(v)))
		) && workbench.tsParams.useInPerm;
	const clean = (arr: number[] | undefined) =>
		arr?.length ? arr.map((v) => (Number.isFinite(v) ? v : null)) : undefined;
	return {
		method: pp.method,
		lithology_model: lp.model,
		m: pp.m,
		A: pp.A,
		B: pp.B,
		C: pp.C,
		s: pp.s,
		swirr: pp.swirr,
		use_thomas_stieber: useTs,
		depths: clean(curves['DEPT'] ?? curves['DEPTH']),
		phit: clean(curves['PHIT']),
		vclay: clean(curves['VCLAY'] ?? curves['VSHALE']),
		vsilt: clean(curves['VSILT']),
		phit_sand: useTs ? clean(phitSand) : undefined,
		vsh_lam: useTs ? clean(curves['VSH_LAM']) : undefined,
		vsh_dis: useTs ? clean(curves['VSH_DIS']) : undefined,
		vsh_str: useTs ? clean(curves['VSH_STR']) : undefined,
		...filter
	};
}

export function comparisonKey(kind: 'porosity' | 'permeability') {
	const porosityInputs =
		kind === 'porosity'
			? Object.fromEntries(
					Object.entries(wellData.curves).filter(
						([name]) =>
							name.startsWith('V') ||
							name.endsWith('_ORI') ||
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
								'COAL_FLAG'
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
