"""Report service submodule: ai_commentary."""

import json
import os
import re
from typing import (
    Any,
    Dict,
    Optional,
)

import numpy as np
import requests

from quick_pp import logger

from ._common import (
    _pluralize,
    _safe_float,
)
from .data_loaders import (
    _build_rock_typing_narrative,
    _build_shf_reconciliation_sentence,
    _compute_field_summary,
)


def synthesize_domain_ai_commentary(
    context: Dict[str, Any],
    provider: str = "native_mcp",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    custom_instruction: Optional[str] = None,
    report_type: str = "FDP_FULL",
) -> Dict[str, str]:
    """Synthesize strictly grounded Lead Petrophysicist commentary for report sections."""
    proj_name = context.get("project_name", "Field Study")
    wells = context.get("wells", [])
    well_names = context.get("well_names", [])
    zonal = context.get("zonal_summary", [])
    qaqc_tbl = context.get("qaqc_table", [])
    env_s = context.get("env_corr_summary", {}) or {}
    da_s = context.get("depth_alignment_summary", {}) or {}
    poro_p = context.get("poro_params", {})
    sw_p = context.get("sw_params", {})
    shf_p = context.get("shf_params", {})
    scal_p = context.get("scal_params", {})
    rt_sum = context.get("rt_summary", {})
    unc_list = context.get("uncertainty_summary", [])
    cut = context.get("cutoffs", {"vsh": 0.40, "phie": 0.08, "sw": 0.65})

    eff_report_type = report_type or context.get("report_type", "FDP_FULL")
    is_single_well = eff_report_type == "SINGLE_WELL_CPI"
    focal_well = well_names[0] if well_names else "Active Well"
    well_meta = wells[0] if wells else {}
    top_d = well_meta.get("min_depth", well_meta.get("top_depth", 0.0))
    bot_d = well_meta.get("max_depth", well_meta.get("bottom_depth", 0.0))

    pay_zones = [z for z in zonal if float(z.get("net_pay", 0.0)) > 0]
    ref_zones = pay_zones if pay_zones else zonal
    top_zone = max(ref_zones, key=lambda z: z.get("hcpt", 0.0)) if ref_zones else {}

    # Field summary numbers come from the same helper as Section 8.4 so both always agree.
    field_sum = _compute_field_summary(zonal)
    if field_sum["phie"] is not None:
        mean_phie = field_sum["phie"]
        mean_sw = field_sum["sw"]
    else:
        mean_phie = (
            float(np.mean([z.get("phie_res", 0.0) for z in ref_zones]))
            if ref_zones
            else 0.0
        )
        mean_sw = 1.0

    total_hcpt = field_sum["column_hcpt"]
    mean_zone_hcpt = field_sum["mean_zone_hcpt"]
    n_eval_zones = field_sum["n_zones"]
    max_bh = max((q.get("badhole_pct", 0.0) for q in qaqc_tbl), default=0.0)
    if env_s.get("any_applied"):
        env_curves_txt = ", ".join(f"`{c}`" for c in env_s.get("corrected_curves", []))
        env_cf_val = env_s.get("mean_conf")
        env_cf_txt = (
            f"{env_cf_val:.2f}" if isinstance(env_cf_val, (int, float)) else "n/a"
        )
        env_regime_txt = (
            f"offshore ($WD = {env_s.get('water_depth_m', 0.0):.0f}\\text{{ m}}$)"
            if env_s.get("offshore")
            else "onshore"
        )
        inv_roll = env_s.get("invasion_rollup") or {}
        inv_clause = ""
        if env_s.get("has_invasion") and inv_roll:
            di_txt = (
                f", median $d_i = {inv_roll['median_di_in']:.1f}\\text{{ in}}$"
                if inv_roll.get("median_di_in") is not None
                else ""
            )
            inv_clause = (
                f" Step-profile radial resistivity inversion classifies **{inv_roll.get('hc_like_pct', 0.0):.1f}%** "
                f"of samples as movable-hydrocarbon invasion ($R_{{xo}}/R_t < R_{{mf}}/R_w$) and "
                f"**{inv_roll.get('water_like_pct', 0.0):.1f}%** as water-zone invasion{di_txt}."
            )
        env_narrative_suffix = (
            f" Generic **{env_s.get('tool_type', 'WL')}** borehole environmental corrections ({env_curves_txt}) were applied "
            f"for a **{env_s.get('mud_type', 'WBM')}** ({env_s.get('mud_weight_ppg', 9.0):.1f} ppg, {env_regime_txt}, "
            f"${env_s.get('gradient_c_per_km', 30.0):.1f}^\\circ\\text{{C/km}}$ geothermal gradient"
            + (
                f", {env_s.get('hole_section_count', 0)} mud-program hole {_pluralize(env_s.get('hole_section_count', 0), 'section')}"
                if env_s.get("hole_section_count")
                else ""
            )
            + f") logging environment, yielding a mean sensor confidence of **{env_cf_txt}** and "
            f"a maximum unreliable-sample rate of **{env_s.get('max_unreliable_pct', 0.0):.1f}%**."
            + inv_clause
        )
    else:
        hs_n = int(env_s.get("hole_section_count") or 0)
        env_narrative_suffix = (
            " Explicit `*_ENV_CORR` environmental corrections have not yet been saved on the project curves"
            + (
                f" ({hs_n} borehole mud-program {_pluralize(hs_n, 'section')} loaded in ancillary metadata)."
                if hs_n > 0
                else "."
            )
        )

    da_narrative_suffix = ""
    if da_s.get("evaluated"):
        da_ref = da_s.get("reference_curve", "GR")
        da_off = int(da_s.get("off_depth_count") or 0)
        da_min = int(da_s.get("minor_count") or 0)
        da_max = float(da_s.get("max_abs_shift_m") or 0.0)
        da_cond = da_s.get("conditioned_curves") or []
        cond_clause = (
            f" (previously depth-shifted curves with `*_ORI` lineage: {', '.join(f'`{c}`' for c in da_cond)})"
            if da_cond
            else ""
        )
        if da_off > 0:
            da_narrative_suffix = (
                f" Bed-boundary gradient (`|df/dz|`) cross-correlation against `{da_ref}` flags **{da_off} off-depth** "
                f"and **{da_min} minor-drift** curve(s) (maximum lag $|\\Delta z| = {da_max:.2f}\\text{{ m}}$){cond_clause}, "
                f"warranting run tie-in conditioning prior to thin-bed or invasion analysis."
            )
        elif da_min > 0:
            da_narrative_suffix = (
                f" Inter-log bed-boundary cross-correlation against `{da_ref}` confirms zero severe off-depth runs, "
                f"with **{da_min} minor micro-drift** curve(s) ($|\\Delta z|_{{\\max}} = {da_max:.2f}\\text{{ m}}$){cond_clause}."
            )
        else:
            da_narrative_suffix = (
                f" Inter-log bed-boundary cross-correlation against `{da_ref}` confirms all **{da_s.get('total_curves', 0)}** "
                f"evaluated curves are on-depth within sample tolerance ($|\\Delta z|_{{\\max}} = {da_max:.2f}\\text{{ m}}$){cond_clause}."
            )
    env_narrative_suffix = env_narrative_suffix + da_narrative_suffix

    # Spec 4.1: Threshold-driven calibration parity prose (never claim "strong parity" when R² is low)
    c_r2 = _safe_float(poro_p.get("core_r2"), 0.0)
    c_rmse = _safe_float(poro_p.get("core_rmse"), 0.0)
    c_cal_cnt = int(poro_p.get("core_count", 0))
    c_tot_cnt = int(poro_p.get("total_core_count", 0))
    c_pcurve = str(poro_p.get("core_poro_curve") or "PHIT").upper()
    c_pcurve_desc = (
        "effective porosity ($\\phi_e$)"
        if c_pcurve == "PHIE"
        else "total porosity ($\\phi_t$)"
    )
    if str(context.get("sat_basis") or "total") == "total":
        basis_phi_txt = "total porosity ($\\phi_t$)"
        basis_sw_txt = "$S_{wt}$, total basis"
    else:
        basis_phi_txt = "effective porosity ($\\phi_e$)"
        basis_sw_txt = "$S_{we}$, effective basis"
    hc_s = context.get("hc_corr_summary", {}) or {}
    hc_poro_phrase = (
        f"hydrocarbon-corrected ({hc_s.get('method_label', 'neutron-density')}) effective porosity ($\\phi_e$)"
        if poro_p.get("use_hc_corrected") and hc_s.get("applied")
        else "effective porosity ($\\phi_e$)"
    )
    sw_mkey = str(sw_p.get("model_key") or "archie").lower()
    if sw_mkey == "waxman_smits":
        sw_model_clause = "to account for clay-bound counter-ion conductivity ($B \\cdot Q_v$) in shaly-sand and heterolithic intervals"
    elif sw_mkey == "dual_water":
        sw_model_clause = "to partition clay-bound water ($S_{wb}, R_{wb}$) and free formation water conductivities"
    elif sw_mkey in ("simandoux", "indonesian"):
        sw_model_clause = "to account for excess shale conductivity ($V_{sh}, R_{sh}$) in laminated and dispersed shaly sands"
    else:
        sw_model_clause = "for clean to low-shale reservoir intervals"
    rt_method_phrase = str(rt_sum.get("method_label") or "Hydraulic Flow Unit ($FZI$)")
    shf_method_phrase = (
        "log-calibrated Pseudo-$J$ Saturation Height Modeling ($SHF$)"
        if str(shf_p.get("calibration_source") or "scal").lower() == "pseudo_j"
        else "Leverett-$J$ Saturation Height Modeling ($SHF$)"
    )
    if c_r2 >= 0.75 and c_rmse <= 0.030:
        parity_desc = "strong parity and acceptable calibration accuracy"
    elif c_r2 >= 0.50 and c_rmse <= 0.045:
        parity_desc = (
            "moderate agreement, though local facies/depth-shift scatter is present"
        )
    else:
        parity_desc = (
            "poor statistical correlation, indicating unresolved core depth-shifts, "
            "non-overlapping depth intervals, or variable matrix grain density that "
            "must be rectified prior to static model handover"
        )

    # Empirical P10/P90 ratio from Monte Carlo uncertainty table
    valid_spreads = [
        float(u["spread_ratio"])
        for u in unc_list
        if u.get("spread_ratio") is not None
        and str(u.get("metric", "")).startswith("Hydrocarbon Pore Thickness")
    ]
    median_spread_str = (
        f"{float(np.median(valid_spreads)):.2f}×"
        if valid_spreads
        else "N/A (Water-bearing)"
    )

    if is_single_well:
        if c_cal_cnt >= 3:
            core_clause = (
                f"calibrated against **{c_cal_cnt} target-zone core plug measurements** (`CPORE` vs `{c_pcurve}` "
                f"out of {c_tot_cnt} total loaded plugs; $R^2 = {c_r2:.2f}$, $\\text{{RMSE}} = {c_rmse:.3f}\\text{{ v/v}}$, showing {parity_desc})"
            )
            litho_core_sentence = (
                f"Comparison between log-derived {c_pcurve_desc} (`{c_pcurve}`) and overburden-corrected core plugs (`CPORE`) in **`{focal_well}`** "
                f"yields $R^2 = {c_r2:.2f}$ and $\\text{{RMSE}} = {c_rmse:.3f}\\text{{ v/v}}$ across **{c_cal_cnt} valid overlapping target-zone plugs** "
                f"(out of **{c_tot_cnt} total core plugs loaded**), exhibiting {parity_desc}."
            )
        elif c_tot_cnt > 0:
            core_clause = f"evaluated from environmentally conditioned wireline logs ({c_tot_cnt} core plugs loaded in deeper/non-overlapping intervals)"
            litho_core_sentence = (
                f"Although **{c_tot_cnt} core plugs** are loaded in **`{focal_well}`**, **{c_cal_cnt} plugs** overlap the log-evaluated target reservoir window; "
                f"effective porosity ($\\phi_e$) was therefore derived from neutron-density crossplot total porosity ($\\phi_t$) after subtracting clay-bound water ($CBW$)."
            )
        else:
            core_clause = (
                "evaluated from environmentally conditioned triple-combo wireline logs"
            )
            litho_core_sentence = "Effective porosity ($\\phi_e$) was derived from neutron-density total porosity ($\\phi_t$) after subtracting clay-bound water ($CBW$)."

        base_commentary = {
            "executive_summary": (
                f"This **Single-Well Petrophysical CPI & Formation Evaluation Dossier** documents the quantitative "
                f"wireline log interpretation for well **`{focal_well}`** (`{top_d:.1f}–{bot_d:.1f} m`, "
                f"**{context.get('total_logged_thickness', 0.0):.1f} m** logged interval) in **{proj_name}**. "
                f"The evaluation focuses on the target reservoir succession (`{', '.join(context.get('target_zones', []))}`), "
                f"integrating borehole washout conditioning, clay & mineralogy volume ($V_{{sh}}$), "
                f"{hc_poro_phrase}, and {sw_p.get('model_name', 'wireline')} water saturation ($S_w$), "
                f"{core_clause}. Across the evaluated target reservoir succession in **`{focal_well}`**, net-thickness-weighted mean "
                f"{basis_phi_txt} is **${mean_phie:.3f}\\text{{ v/v}}$** with a pore-volume weighted water "
                f"saturation ({basis_sw_txt}) of **${mean_sw:.3f}\\text{{ v/v}}$** and cumulative Hydrocarbon Pore Thickness "
                f"($HCPT$) across the **{n_eval_zones}** evaluated zones of **${total_hcpt:.2f}\\text{{ m}}$**. "
                + (
                    f"The primary pay interval is **{top_zone.get('zone')}**, delivering "
                    f"**${top_zone.get('net_pay', 0.0):.1f}\\text{{ m}}$** of Net Pay ($NTG_{{pay}} = {top_zone.get('ntg', 0.0):.2f}\\text{{ v/v}}$, "
                    f"Net Reservoir $= {top_zone.get('net_res', 0.0):.1f}\\text{{ m}}$, "
                    f"$\\phi_e = {top_zone.get('phie', 0.0):.3f}\\text{{ v/v}}$, $S_w = {top_zone.get('sw', 0.0):.3f}\\text{{ v/v}}$, "
                    f"$HCPT = {top_zone.get('hcpt', 0.0):.2f}\\text{{ m}}$)."
                    if top_zone and float(top_zone.get("net_pay", 0.0)) > 0
                    else (
                        f"In **`{focal_well}`**, the primary target reservoir (**{top_zone.get('zone')}**) contains "
                        f"**${top_zone.get('net_res', 0.0):.1f}\\text{{ m}}$** of clean Net Reservoir ($\\phi_{{e,res}} = {top_zone.get('phie_res', 0.0):.3f}\\text{{ v/v}}$, "
                        f"$K_{{geom,res}} = {top_zone.get('perm_geom_res', 0.0):.1f}\\text{{ mD}}$) but is water-bearing ($Net\\text{{ }}Pay = 0.0\\text{{ m}}$)."
                        if top_zone
                        else ""
                    )
                )
            ),
            "inventory_narrative": (
                f"Well **`{focal_well}`** penetrates **{context.get('total_logged_thickness', 0.0):.1f} m** of logged "
                f"section across **{len(context.get('target_zones', []))} target reservoir {_pluralize(len(context.get('target_zones', [])), 'zone')}** (`{', '.join(context.get('target_zones', []))}`)."
            ),
            "qaqc_narrative": (
                f"Borehole environmental quality control was performed on well **`{focal_well}`** prior to quantitative CPI "
                f"computation. Across the evaluated interval, caliper/density washout (`BADHOLE`) flagging is "
                f"**{max_bh:.1f}%** (using caliper washout $> {context['qaqc_params']['caliper_limit']}$ inch and "
                f"$\\Delta\\rho > {context['qaqc_params']['drho_limit']}$ g/cc criteria). "
                + (
                    f"Rugose intervals exceeding the washout threshold were mitigated using `{context['qaqc_params']['badhole_treatment']}` "
                    f"to prevent pad-standoff bulk density spikes from overestimating porosity."
                    if max_bh > 15.0
                    else f"Well **`{focal_well}`** exhibits good overall borehole stability (<15% washout flagging), providing reliable density-neutron porosity response across the target zones."
                )
                + env_narrative_suffix
            ),
            "litho_poro_narrative": (
                f"In well **`{focal_well}`**, shale volume ($V_{{sh}}$) and mineral fractions were solved using the "
                f"**{context['litho_params']['model_name']}** anchored by clean reservoir sand "
                f"($GR_{{clean}} = {context['litho_params']['gr_clean']}\\text{{ gAPI}}$, "
                f"$\\rho_{{ma}} = {poro_p.get('rho_ma', 2.65)}\\text{{ g/cc}}$) and intra-formational shale endpoints "
                f"($GR_{{shale}} = {context['litho_params']['gr_shale']}\\text{{ gAPI}}$, $\\rho_{{clay}} = {context['litho_params']['rho_clay']}\\text{{ g/cc}}$). "
                + litho_core_sentence
            ),
            "rock_typing_narrative": "",
            "saturation_narrative": (
                f"Water saturation ($S_w$) in well **`{focal_well}`** was evaluated using the **{sw_p.get('model_name')}** "
                f"{sw_model_clause}. "
                + (
                    "Formation water properties were resolved per pressure system from Project Fluids ("
                    + "; ".join(
                        f"**{s['name']}**: "
                        + (
                            f"$R_{{w,\\text{{ref}}}}={s['rw_ref']:.4f}\\text{{ }}\\Omega\\cdot\\text{{m}}$ @ {s.get('rw_ref_temp_c', 25):.0f}°C"
                            if s.get("rw_ref") is not None
                            else f"{int(round(float(s['salinity_ppm']))):,} ppm NaCl"
                            if s.get("salinity_ppm") is not None
                            else "fallback"
                        )
                        + (
                            f", $R_{{w,P50}}={s['rw_p50']:.4f}\\text{{ }}\\Omega\\cdot\\text{{m}}$"
                            if s.get("rw_p50") is not None
                            else ""
                        )
                        for s in (sw_p.get("fluid_systems_salinity") or [])
                    )
                    + ") "
                    if sw_p.get("fluid_systems_salinity")
                    else (
                        f"Formation water resistivity was parameterized at $R_w = {sw_p.get('rw', 0.08):.3f}\\text{{ }}\\Omega\\cdot\\text{{m}}$ "
                        f"at ${sw_p.get('temp', 75.0):.1f}^\\circ\\text{{C}}$ (${sw_p.get('salinity', 35000):,}\\text{{ ppm NaCl}}$) "
                    )
                )
                + f"with electrical exponents $a={sw_p.get('a', 1.0)}, m={sw_p.get('m', 2.0)}, n={sw_p.get('n', 2.0)}$ "
                f"and a target-reservoir Free Water Level at $FWL = {sw_p.get('fwl', 2943.0):.1f}\\text{{ m TVDss}}$."
            ),
            "shf_scal_narrative": "",
            "uncertainty_narrative": (
                f"Zonal summation for well **`{focal_well}`** decouples **Net Reservoir** ($V_{{sh}} \\le {cut['vsh']:.2f}\\text{{ v/v}}$, "
                f"$\\phi_e \\ge {cut['phie']:.2f}\\text{{ v/v}}$) from **Net Pay** (adding $S_w \\le {cut['sw']:.2f}\\text{{ v/v}}$) "
                f"so static geomodelers retain aquifer porosity and permeability in water-bearing penetrations. "
                f"Monte Carlo uncertainty propagation ($N = 1000$ realizations) yields a median P10/P90 $HCPT$ ratio of **{median_spread_str}**."
            ),
            "upscaling_narrative": "",
        }
    else:
        if c_cal_cnt >= 3:
            fdp_core_sentence = (
                f"Log-derived {c_pcurve_desc} (`{c_pcurve}`) compared against overburden-corrected core plug porosity (`CPORE`) exhibits "
                f"**{parity_desc}** ($R^2 = {c_r2:.2f}$, $\\text{{RMSE}} = {c_rmse:.3f}\\text{{ v/v}}$ across "
                f"**{c_cal_cnt} valid target-zone calibration plugs** out of **{c_tot_cnt} total core plugs loaded** across the field)."
            )
        elif c_tot_cnt > 0:
            fdp_core_sentence = (
                f"While **{c_tot_cnt} total RCA core plugs** are loaded across the field (Table 2.1), only **{c_cal_cnt} plugs** "
                f"overlap log-evaluated target reservoir intervals; depth-shift alignment and stratigraphic core-to-log matching "
                f"are flagged in the QA/QC audit prior to static model handover."
            )
        else:
            fdp_core_sentence = f"No Routine Core Analysis (RCA) plugs were available in the target zones; porosity was derived from {hc_poro_phrase} logs."

        base_commentary = {
            "executive_summary": (
                f"This Field Development Plan (FDP) Petrophysical Evaluation integrates wireline log conditioning, "
                f"{context['litho_params']['model_name']} lithology evaluation, Routine Core Analysis (RCA), "
                f"{rt_method_phrase} rock typing, and {shf_method_phrase} across "
                f"**{len(well_names)} evaluated {_pluralize(len(well_names), 'well')}** (`{', '.join(well_names)}`) in **{proj_name}**, focusing on the "
                f"target reservoir succession (`{', '.join(context.get('target_zones', []))}`). "
                f"Across the evaluated target zones, net-thickness-weighted mean effective porosity ($\\phi_e$) is "
                f"**${mean_phie:.3f}\\text{{ v/v}}$** with a pore-volume weighted water saturation ($S_w$) of "
                f"**${mean_sw:.3f}\\text{{ v/v}}$**. A well penetrating all **{n_eval_zones}** evaluated zones accumulates a "
                f"Hydrocarbon Pore Thickness ($HCPT$) of **${total_hcpt:.2f}\\text{{ m}}$** "
                f"(sum of per-zone means; average ${mean_zone_hcpt:.2f}\\text{{ m}}$ per zone). "
                + (
                    f"The primary pay container is **{top_zone.get('zone')}**, delivering a field-mean Net Pay of "
                    f"**${top_zone.get('net_pay', 0.0):.1f}\\text{{ m}}$** ($NTG_{{pay}} = {top_zone.get('ntg', 0.0):.2f}\\text{{ v/v}}$, "
                    f"Mean Net Reservoir $= {top_zone.get('net_res', 0.0):.1f}\\text{{ m}}$, "
                    f"$\\phi_e = {top_zone.get('phie', 0.0):.3f}\\text{{ v/v}}$, $S_w = {top_zone.get('sw', 0.0):.3f}\\text{{ v/v}}$, "
                    f"$HCPT = {top_zone.get('hcpt', 0.0):.2f}\\text{{ m}}$)."
                    if top_zone
                    else ""
                )
            ),
            "inventory_narrative": (
                f"The petrophysical database for **{proj_name}** comprises **{len(wells)} {_pluralize(len(wells), 'well')}** totaling "
                f"**{context.get('total_logged_thickness', 0.0):.1f} m** of logged borehole section across "
                f"**{len(context.get('all_zones', []))} mapped geological formations**, with volumetric and CPI reporting "
                f"filtered to the **{len(context.get('target_zones', []))} target reservoir {_pluralize(len(context.get('target_zones', [])), 'zone')}** (`{', '.join(context.get('target_zones', []))}`). "
                f"A total of **{c_tot_cnt} Routine Core Analysis (RCA) plug measurements** are loaded in the project inventory (Table 2.1), "
                f"of which **{c_cal_cnt} valid plugs** overlap log-evaluated target reservoir intervals for active porosity calibration."
            ),
            "qaqc_narrative": (
                f"Rigorous borehole environmental conditioning and multi-well normalization were executed prior to quantitative "
                f"interpretation. Across the {len(qaqc_tbl)} evaluated {_pluralize(len(qaqc_tbl), 'well')}, maximum washout/bad-hole flagging is "
                f"**{max_bh:.1f}%** (using caliper washout $> {context['qaqc_params']['caliper_limit']}$ in (inches) and "
                f"$\\Delta\\rho > {context['qaqc_params']['drho_limit']}$ g/cc criteria). "
                + (
                    f"Intervals exceeding the 15% washout threshold were automatically switched to `{context['qaqc_params']['badhole_treatment']}` "
                    f"to prevent pad-standoff density spikes from overestimating effective porosity."
                    if max_bh > 15.0
                    else "All evaluated reservoir intervals exhibit good borehole stability (<15% washout flagging), requiring minimal synthetic curve reconstruction."
                )
                + env_narrative_suffix
            ),
            "litho_poro_narrative": (
                f"Shale volume ($V_{{sh}}$) and mineral fractions were resolved using the **{context['litho_params']['model_name']}** "
                f"constrained by clean sand ($GR_{{clean}} = {context['litho_params']['gr_clean']}\\text{{ gAPI}}$, "
                f"$\\rho_{{ma}} = {poro_p.get('rho_ma', 2.65)}\\text{{ g/cc}}$) and intra-reservoir shale endpoints "
                f"($GR_{{shale}} = {context['litho_params']['gr_shale']}\\text{{ gAPI}}$, $\\rho_{{clay}} = {context['litho_params']['rho_clay']}\\text{{ g/cc}}$). "
                + fdp_core_sentence
            ),
            "rock_typing_narrative": _build_rock_typing_narrative(
                context.get("rock_types", []),
                rt_sum,
                context.get("fzi_cutoffs", []),
            ),
            "saturation_narrative": (
                f"Water saturation ($S_w$) was evaluated using the **{sw_p.get('model_name')}** {sw_model_clause}. "
                + (
                    "Formation water properties were resolved per pressure system from Project Fluids ("
                    + "; ".join(
                        f"**{s['name']}**: "
                        + (
                            f"$R_{{w,\\text{{ref}}}}={s['rw_ref']:.4f}\\text{{ }}\\Omega\\cdot\\text{{m}}$ @ {s.get('rw_ref_temp_c', 25):.0f}°C"
                            if s.get("rw_ref") is not None
                            else f"{int(round(float(s['salinity_ppm']))):,} ppm NaCl"
                            if s.get("salinity_ppm") is not None
                            else "fallback"
                        )
                        for s in (sw_p.get("fluid_systems_salinity") or [])
                    )
                    + ") "
                    if sw_p.get("fluid_systems_salinity")
                    else (
                        f"Formation water resistivity was anchored at "
                        f"$R_w = {sw_p.get('rw', 0.08):.3f}\\text{{ }}\\Omega\\cdot\\text{{m}}$ at ${sw_p.get('temp', 75.0):.1f}^\\circ\\text{{C}}$ "
                        f"(${sw_p.get('salinity', 35000):,}\\text{{ ppm NaCl}}$) "
                    )
                )
                + f"with electrical exponents $a={sw_p.get('a', 1.0)}, "
                f"m={sw_p.get('m', 2.0)}, n={sw_p.get('n', 2.0)}$ and a target-reservoir Free Water Level at "
                f"$FWL = {sw_p.get('fwl', 2943.0):.1f}\\text{{ m TVDss}}$."
            ),
            "shf_scal_narrative": (
                _build_shf_reconciliation_sentence(shf_p)
                + f"Dynamic simulation relative permeability "
                f"tables (`SWOF`, **{scal_p.get('source_label', 'Regional Analogue / Screening Parameterization')}**) "
                + (
                    f"were parameterized using LET exponents $L_w = {scal_p.get('lw', 2.0)}, E_w = {scal_p.get('ew', 1.5)}, T_w = {scal_p.get('tw', 2.0)}$ and "
                    f"$L_o = {scal_p.get('lo', 2.0)}, E_o = {scal_p.get('eo', 1.5)}, T_o = {scal_p.get('to', 2.0)}$ with "
                    if str(scal_p.get("model", "corey")).lower() == "let"
                    else f"were parameterized using Corey exponents $N_w = {scal_p.get('nw', 2.5)}, N_o = {scal_p.get('no', 2.5)}$ with "
                )
                + f"$S_{{wc}} = {scal_p.get('swirr', 0.15):.2f}\\text{{ v/v}}$ and $S_{{or}} = {scal_p.get('sor', 0.20):.2f}\\text{{ v/v}}$."
            ),
            "uncertainty_narrative": (
                f"Zonal summation decouples **Net Reservoir** ($V_{{sh}} \\le {cut['vsh']:.2f}\\text{{ v/v}}$, "
                f"$\\phi_e \\ge {cut['phie']:.2f}\\text{{ v/v}}$) from **Net Pay** ($S_w \\le {cut['sw']:.2f}\\text{{ v/v}}$) "
                f"so static geomodelers can populate 3D aquifer porosity and permeability in water-bearing penetrations. "
                f"Monte Carlo / Latin Hypercube ($N = 1000$ realizations) uncertainty propagation across the pay-bearing target zones "
                f"indicates a median P10/P90 $HCPT$ ratio of **{median_spread_str}**, driven by matrix density ($\\rho_{{ma}}$), "
                f"cementation exponent ($m$), and $R_w$ uncertainty."
            ),
            "upscaling_narrative": (
                f"Fine-scale evaluated CPI logs within the target reservoir succession were blocked to "
                f"${context['upscaling_params']['cell_size']:.1f}\\text{{ m}}$ cellular resolution honoring geological zone boundaries. "
                f"Cardwell-Parsons directional permeability bounds yield a field-mean vertical-to-horizontal anisotropy ratio of "
                f"**$K_v / K_h = {context.get('upscaling_summary', {}).get('mean_kv_kh', 0.0):.3f}$** "
                f"(range `{context.get('upscaling_summary', {}).get('min_kv_kh', 0.0):.3f}–{context.get('upscaling_summary', {}).get('max_kv_kh', 0.0):.3f}`) "
                f"across the evaluated {len(well_names)} {_pluralize(len(well_names), 'well')}, preserving thin-bed vertical baffles for Eclipse/Intersect dynamic simulation."
            ),
        }

    if custom_instruction:
        base_commentary["executive_summary"] += (
            f"\n\n**Focused Technical Synthesis:** {custom_instruction}"
        )

    prov = (provider or "native_mcp").lower().strip()
    if prov == "native_mcp":
        return base_commentary

    # Optional external LLM synthesis grounded strictly in compact context JSON
    try:
        compact_ctx = {
            "report_type": eff_report_type,
            "project_name": proj_name,
            "well_names": well_names,
            "cutoffs": cut,
            "zonal_summary": zonal,
            "qaqc_table": qaqc_tbl,
            "env_corr_summary": {
                k: v for k, v in env_s.items() if k not in ("hole_sections_table",)
            },
            "depth_alignment_summary": {
                k: v for k, v in da_s.items() if k not in ("focal_report",)
            },
            "poro_params": poro_p,
            "sw_params": sw_p,
            "shf_params": shf_p,
        }
        sys_prompt = (
            "You are a Senior Petrophysicist writing a Single-Well Computer-Processed Interpretation (CPI) & Formation Evaluation Dossier. "
            "Focus strictly on the single evaluated well (do not refer to it as a Field Development Plan or multi-well study). "
            "Strict Grounding Rule: Cite exact numbers from the provided JSON context and never hallucinate parameters. "
            "Return ONLY a valid JSON object with keys: executive_summary, qaqc_narrative, litho_poro_narrative, "
            "saturation_narrative, uncertainty_narrative."
            if is_single_well
            else "You are a Lead Petrophysicist writing an FDP Gate Review evaluation report. "
            "Strict Grounding Rule: Cite exact numbers from the provided JSON context and never hallucinate parameters. "
            "Return ONLY a valid JSON object with keys: executive_summary, inventory_narrative, qaqc_narrative, "
            "litho_poro_narrative, rock_typing_narrative, saturation_narrative, shf_scal_narrative, "
            "uncertainty_narrative, upscaling_narrative."
        )
        user_prompt = (
            f"Context JSON:\n{json.dumps(compact_ctx, default=str)}\n\n"
            + (
                f"Additional Instruction: {custom_instruction}\n\n"
                if custom_instruction
                else ""
            )
            + "Generate the JSON object of technical section narratives."
        )

        if prov in ("openrouter", "ollama", "openai"):
            from quick_pp.app.backend.services.demo_guard import (
                validate_external_llm_target,
            )

            b_url, key = validate_external_llm_target(
                provider=prov,
                caller_base_url=base_url,
                caller_api_key=api_key,
                env_openrouter_url=os.getenv(
                    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
                ),
                env_openrouter_key=os.getenv("OPENROUTER_API_KEY", ""),
            )
            mdl = model or (
                "qwen2.5:7b" if prov == "ollama" else "deepseek/deepseek-chat"
            )
            if key:
                resp = requests.post(
                    f"{b_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": mdl,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.2,
                    },
                    timeout=35,
                )
                if resp.ok:
                    txt = resp.json()["choices"][0]["message"]["content"]
                    m = re.search(r"\{.*\}", txt, re.DOTALL)
                    if m:
                        parsed = json.loads(m.group(0))
                        if isinstance(parsed, dict):
                            return {
                                **base_commentary,
                                **{k: str(v) for k, v in parsed.items() if v},
                            }
    except Exception as e:
        logger.warning(
            f"External AI commentary fallback to deterministic domain engine: {e}"
        )

    return base_commentary
