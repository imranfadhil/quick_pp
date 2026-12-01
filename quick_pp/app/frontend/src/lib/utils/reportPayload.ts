import { gammaParameters } from '$lib/utils/lithology';
import { effectiveHcHydrogenIndex } from '$lib/utils/hcFluid';
import { projectData } from '$lib/state/projectData.svelte';
import { wellData } from '$lib/state/wellData.svelte';
import { workbench } from '$lib/state/workbench.svelte';

/**
 * Shared builder for the report generation `model_params` payload so both
 * `InspectorReport` and `ReportPreviewCanvas` send an identical, up-to-date
 * petrophysical configuration without drifting.
 */
export function buildReportModelParams(): Record<string, unknown> {
	const lp = workbench.lithoParams;
	const bp = workbench.badholeParams;
	const sp = workbench.saturationParams;
	const sc = workbench.scalParams;
	const isSingleWell = workbench.scope === 'single-well';
	const drtMethod = projectData.drtMethod ?? 'fzi';

	const bulkShalePayload =
		lp.model === 'vsh_bulk'
			? {
					...gammaParameters(lp),
					shale_solid_density: lp.shaleSolidDensity,
					shale_porosity: lp.shalePorosity,
					shale_ineffective_fraction: lp.shaleIneffectiveFraction
				}
			: undefined;

	return {
		litho_model_key: lp.model,
		gamma: lp.model === 'vsh_gr' ? gammaParameters(lp) : undefined,
		bulk_shale: bulkShalePayload,
		litho_minerals: lp.minerals,
		litho_input_logs: lp.inputLogs,
		porosity_method_key: lp.porosityMethod,
		sonic_fluid_dt: lp.sonicFluidDt,
		use_hc_corrected: lp.useHcCorrected,
		hc_correction_method: lp.hcCorrectionMethod,
		hc_shale_cutoff: lp.hcShaleCutoff,
		rho_hc: lp.rhoHc,
		hi_hc: effectiveHcHydrogenIndex(lp),
		core_poro_curve: workbench.corePoroCurve,
		gr_clean: lp.grClean,
		gr_clay: lp.grClay,
		rho_ma: lp.drySandRhob,
		nphi_clay: lp.dryClayNphi,
		rho_clay: lp.dryClayRhob,
		rho_fl: lp.fluidRhob,
		dry_sand_point: [lp.drySandNphi ?? -0.02, lp.drySandRhob ?? 2.65],
		dry_clay_point: [lp.dryClayNphi ?? 0.33, lp.dryClayRhob ?? 2.7],
		dry_silt_point: (lp as any).drySiltPoint ?? undefined,
		silt_line_angle: (lp as any).siltLineAngle ?? 119.0,
		fluid_point: [lp.fluidNphi ?? 1.0, lp.fluidRhob ?? 1.0],
		// Rock typing method & method-matched cutoffs (avoid clobbering saved non-FZI cutoffs)
		drt_method: drtMethod,
		drt_log_poro_curve: projectData.drtLogPoroCurve,
		drt_vsh_curve: projectData.drtVshCurve,
		fzi_cutoffs: drtMethod === 'fzi' ? projectData.fziCutoffs : undefined,
		fziCutoffs: drtMethod === 'fzi' ? projectData.fziCutoffs : undefined,
		winland_cutoffs: drtMethod === 'winland' ? projectData.winlandCutoffs : undefined,
		lucia_cutoffs: drtMethod === 'lucia' ? projectData.luciaCutoffs : undefined,
		vshale_cutoffs: drtMethod === 'vshale' ? projectData.vshaleCutoffs : undefined,
		// Saturation & SHF (including Pseudo-J & global fit params)
		fwl: sp.fwl ?? projectData.shfParams.fwl ?? undefined,
		shf_params: { ...projectData.shfParams },
		shf_saved_fits: projectData.shfSavedFits ?? undefined,
		// Borehole environment, bad-hole & conditioning lineage
		badhole_treatment: lp.badholeTreatment,
		use_hole_sections: bp.useHoleSections,
		cali_threshold: bp.caliThreshold,
		cali_deriv_threshold: bp.caliDerivThreshold,
		bitsize_default: bp.bitsizeDefault,
		drho_threshold: bp.drhoThreshold,
		rhob_min: bp.rhobMin,
		env_corr_params: { ...workbench.envCorrParams },
		depth_align_params: { ...workbench.depthAlignParams },
		qc_input_flags: workbench.qcInputFlags,
		perm_source: isSingleWell
			? workbench.resSumParams.permSource
			: workbench.multiWellVolumetrics.permSource,
		sw_model_key: sp.method,
		sw_a: sp.a,
		sw_m: sp.m,
		sw_n: sp.n,
		water_salinity: sp.waterSalinity,
		rw_val: sp.rwPickett,
		sw_rsh: sp.rsh,
		sw_swb: sp.swb,
		sw_rwb: sp.rwb,
		scal_params: { ...sc },
		core_corrected: sc.core_corrected,
		core_lithology: sc.core_lithology,
		net_confining_stress: sc.net_confining_stress,
		mean_pore_pressure: sc.mean_pore_pressure,
		compaction_coeff: sc.compaction_coeff,
		perm_compaction_coeff: sc.perm_compaction_coeff,
		klinkenberg_method: sc.klinkenberg_method,
		core_poro_amb_mean: sc.core_poro_amb_mean,
		core_poro_res_mean: sc.core_poro_res_mean,
		core_perm_air_mean: sc.core_perm_air_mean,
		core_perm_liq_mean: sc.core_perm_liq_mean,
		ift_lab: sc.ift_lab,
		theta_lab: sc.theta_lab,
		ift_res: sc.ift_res,
		theta_res: sc.theta_res,
		ift: sc.ift_res,
		theta: sc.theta_res,
		pc_scaling_applied: sc.pc_scaling_applied,
		pc_scale_factor: sc.pc_scale_factor,
		pc_lab_input: sc.pc_lab_input,
		pc_res_output: sc.pc_res_output,
		volumetric_summary: projectData.volumetricResult,
		volumetric_params: { ...workbench.multiWellVolumetrics },
		...wellData.buildCoreShiftConfigExtra()
	};
}
