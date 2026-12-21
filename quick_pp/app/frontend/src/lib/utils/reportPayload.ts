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

	const carbonatePayload =
		lp.model === 'carbonate'
			? {
					carbonate_model: lp.carbonateModel,
					carbonate_type: lp.carbonateType,
					carbonate_method: lp.carbonateMethod,
					carbonate_vclay_source: lp.carbonateVclaySource,
					carbonate_linearize_pef: lp.carbonateLinearizePef,
					dry_calc_point: [lp.dryCalcNphi ?? 0.0, lp.dryCalcRhob ?? 2.71],
					dry_dolo_point: [lp.dryDoloNphi ?? 0.01, lp.dryDoloRhob ?? 2.87],
					pef_calc: lp.pefCalc,
					pef_dolo: lp.pefDolo,
					pef_clay: lp.pefClay,
					pef_fluid: lp.pefFluid
				}
			: undefined;

	const bqvIntervalLabel =
		sp.bqvIntervalMode === 'zone' && sp.bqvSelectedZone
			? `Zone: ${sp.bqvSelectedZone}`
			: sp.bqvIntervalMode === 'depth' && sp.bqvTopDepth != null && sp.bqvBottomDepth != null
				? `${sp.bqvTopDepth}–${sp.bqvBottomDepth}`
				: sp.bqvIntervalMode === 'selection'
					? 'Lasso / Interactive Selection'
					: undefined;

	return {
		litho_model_key: lp.model,
		gamma: lp.model !== 'multi_mineral' ? gammaParameters(lp) : undefined,
		bulk_shale: bulkShalePayload,
		carbonate: carbonatePayload,
		compute_vug_porosity: lp.computeVugPorosity,
		vug_poro_model: lp.vugPoroModel,
		vug_alpha: lp.vugAlpha,
		vug_p: lp.vugP,
		litho_minerals: lp.minerals,
		litho_input_logs: lp.inputLogs,
		porosity_method_key: lp.porosityMethod,
		phit_source: lp.model === 'multi_mineral' ? lp.phitSource : 'method',
		sonic_fluid_dt: lp.sonicFluidDt,
		use_hc_corrected: lp.useHcCorrected,
		hc_correction_method: lp.hcCorrectionMethod,
		hc_shale_cutoff: lp.hcShaleCutoff,
		rho_hc: lp.rhoHc,
		hi_hc_override: lp.hcHiAuto === false ? lp.hiHc : null,
		hc_fluid_type: lp.hcFluidType ?? 'auto',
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
		// Rock typing method, facies QC & method-matched cutoffs (avoid clobbering saved non-FZI cutoffs)
		drt_method: drtMethod,
		drt_log_poro_curve: projectData.drtLogPoroCurve,
		drt_vsh_curve: projectData.drtVshCurve,
		facies_rank_map: (projectData as any).faciesRankMap ?? undefined,
		facies_auto_rank_by: (projectData as any).faciesAutoRankBy ?? undefined,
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
		badhole_rhob_method: workbench.badholeRhobParams.method,
		badhole_rhob_include_nphi: workbench.badholeRhobParams.includeNphi,
		badhole_rhob_use_qaqc: lp.badholeRhobUseQaqc,
		badhole_nphi_scope: workbench.badholeRhobParams.nphiScope ?? 'severe_only',
		badhole_nphi_method: workbench.badholeRhobParams.nphiMethod ?? null,
		use_hole_sections: bp.useHoleSections,
		cali_threshold: bp.caliThreshold,
		undergauge_thold: bp.undergaugeThold,
		cali_deriv_threshold: bp.caliDerivThreshold,
		bitsize_default: bp.bitsizeDefault,
		drho_threshold: bp.drhoThreshold,
		drho_neg_threshold: bp.drhoNegThreshold,
		rhob_min: bp.rhobMin,
		use_rhob_dtc: bp.useRhobDtc,
		rhob_dtc_threshold: bp.rhobDtcThreshold,
		use_ovality: bp.useOvality,
		use_corroborated: bp.useCorroborated,
		env_corr_params: { ...workbench.envCorrParams },
		depth_align_params: { ...workbench.depthAlignParams },
		qc_input_flags: workbench.qcInputFlags,
		perm_source: isSingleWell
			? workbench.resSumParams.permSource
			: workbench.multiWellVolumetrics.permSource,
		perm_model_key: workbench.permParams.method,
		perm_params: {
			method: workbench.permParams.method,
			swirr_mode: workbench.permParams.swirrMode,
			swirr_curve: workbench.permParams.swirrCurve || null,
			swirr: workbench.permParams.swirr,
			bvw_irr: workbench.permParams.bvwIrr,
			enforce_swb_floor: workbench.permParams.enforceSwbFloor,
			use_matrix_porosity: workbench.permParams.useMatrixPorosity,
			perm_min: workbench.permParams.clampPerm ? workbench.permParams.permMin : null,
			perm_max: workbench.permParams.clampPerm ? workbench.permParams.permMax : null,
			auto_B: workbench.permParams.autoB,
			use_continuous_m: workbench.permParams.useContinuousM,
			choo_prefactor_source: workbench.permParams.chooPrefactorSource,
			rg_um: workbench.permParams.rgUm,
			rg_curve:
				workbench.permParams.chooPrefactorSource === 'rg_curve'
					? workbench.permParams.rgCurve || null
					: null,
			mb_fluid: workbench.permParams.mbFluid
		},
		sw_model_key: sp.method,
		sw_a: sp.a,
		sw_m: sp.m,
		sw_n: sp.n,
		apply_continuous_m: sp.applyContinuousM,
		continuous_m_model: sp.continuousMModel,
		water_leg_calibrated_m: sp.waterLegCalibratedM,
		water_salinity: sp.waterSalinity,
		use_fluid_systems: sp.useFluidSystems ?? true,
		fluid_fallback_mode: sp.fluidFallbackMode ?? 'default',
		rw_val: sp.rwPickett,
		qv_method: sp.qvMethod,
		cec: sp.cecClay,
		b_method: sp.bMethod,
		rho_dry_clay: sp.rhoDryClay,
		bqv_slope: sp.bqvAppliedSlope ?? (sp.bqvFitMode === 'manual' ? sp.bqvManualSlope : undefined),
		bqv_ref_depth: sp.bqvAppliedRefDepth ?? sp.bqvReferenceDepth ?? undefined,
		bqv_interval: bqvIntervalLabel,
		fluid_typing_method: sp.fluidTypingMethod,
		mud_gas_min_total: sp.mudGasMinTotal,
		mud_gas_source: sp.mudGasSource,
		mud_gas_peak_window_m: sp.mudGasPeakWindowM,
		sw_rsh: sp.rsh,
		sw_swb_mode: sp.swbMode,
		sw_swb: sp.swb,
		sw_rwb_mode: sp.rwbMode,
		sw_rwb: sp.rwb,
		scal_params: { ...sc },
		core_corrected: sc.core_corrected,
		core_lithology: sc.core_lithology,
		net_confining_stress: sc.net_confining_stress,
		use_log_stress_profile: sc.use_log_stress_profile,
		stress_tvd_curve: sc.stress_tvd_curve,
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
