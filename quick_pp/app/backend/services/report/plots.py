"""Report service submodule: plots."""

from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
)

import pandas as pd

from quick_pp import logger
from quick_pp.app.backend.schemas.report import (
    DEFAULT_REPORT_SECTIONS,
    ReportSectionConfig,
)
from quick_pp.plotter import report_plots

from ._common import (
    REPORT_TYPE_PRESETS,
    REPORTS_STATIC_ROOT,
    _normalize_section_id,
    _resolve_perm_series,
    _safe_float,
    _sat_basis_names,
)

SINGLE_WELL_DEFAULT_SECTIONS: List[Dict[str, Any]] = [
    {
        "section_id": "01_executive_summary",
        "title": "1. Well Evaluation Summary",
        "include_ai_commentary": True,
    },
    {
        "section_id": "03_qaqc",
        "title": "2. Borehole & Curve QC",
        "include_ai_commentary": True,
    },
    {
        "section_id": "04_lithology_porosity",
        "title": "3. Clay Volume, Lithology & Porosity",
        "include_ai_commentary": True,
    },
    {
        "section_id": "06_saturation_contacts",
        "title": "4. Water Saturation & Fluid Contacts",
        "include_ai_commentary": True,
    },
    {
        "section_id": "08_ressum_uncertainty",
        "title": "5. Zonal Net Pay Summary & Cut-offs",
        "include_ai_commentary": True,
    },
    {
        "section_id": "11_appendix_cpi",
        "title": "6. Composite CPI Log Plot",
        "include_ai_commentary": False,
    },
    {
        "section_id": "10_gate_checks",
        "title": "7. QA/QC Gate-Check & Peer-Review Audit Log",
        "include_ai_commentary": False,
    },
]


def _build_sections_config(
    report_type: str,
    requested_sections: Optional[List[ReportSectionConfig]] = None,
    include_ai_commentary: bool = True,
) -> List[ReportSectionConfig]:
    preset_ids = set(
        REPORT_TYPE_PRESETS.get(report_type, REPORT_TYPE_PRESETS["FDP_FULL"])
    )
    if requested_sections:
        normalized_reqs: List[ReportSectionConfig] = []
        for s in requested_sections:
            norm_id = _normalize_section_id(s.section_id)
            normalized_reqs.append(
                ReportSectionConfig(
                    section_id=norm_id,
                    title=s.title,
                    enabled=s.enabled,
                    include_ai_commentary=s.include_ai_commentary,
                    custom_notes=s.custom_notes,
                )
            )
        return normalized_reqs

    if report_type == "SINGLE_WELL_CPI":
        return [
            ReportSectionConfig(
                section_id=item["section_id"],
                title=item["title"],
                enabled=True,
                include_ai_commentary=include_ai_commentary
                and item.get("include_ai_commentary", True),
                custom_notes=None,
            )
            for item in SINGLE_WELL_DEFAULT_SECTIONS
        ]

    configs: List[ReportSectionConfig] = []
    for item in DEFAULT_REPORT_SECTIONS:
        sid = item["section_id"]
        configs.append(
            ReportSectionConfig(
                section_id=sid,
                title=item["title"],
                enabled=(sid in preset_ids),
                include_ai_commentary=include_ai_commentary
                and item.get("include_ai_commentary", True),
                custom_notes=None,
            )
        )
    return configs


def _generate_all_report_plots(
    report_id: str,
    context: Dict[str, Any],
    enabled_section_ids: set[str],
    report_type: str = "FDP_FULL",
) -> Dict[str, Any]:
    """Generate high-DPI PNG assets for enabled sections and return URL dictionary."""
    out_dir = REPORTS_STATIC_ROOT / report_id
    out_dir.mkdir(parents=True, exist_ok=True)
    url_prefix = f"/static/reports/{report_id}"

    with report_plots.report_type_scope(report_type):
        return _generate_all_report_plots_scoped(
            out_dir=out_dir,
            url_prefix=url_prefix,
            context=context,
            enabled_section_ids=enabled_section_ids,
        )


def _generate_all_report_plots_scoped(
    out_dir: Path,
    url_prefix: str,
    context: Dict[str, Any],
    enabled_section_ids: set[str],
) -> Dict[str, Any]:

    full_df: pd.DataFrame = context.get("_full_df", pd.DataFrame())
    well_names: List[str] = context.get("well_names", [])
    wells_meta: List[Dict[str, Any]] = context.get("wells", [])
    sw_p = context.get("sw_params", {})
    # Plots receive the cut-offs together with the basis so they select PHIT/SWT or PHIE/SWE exactly.
    sat_basis = str(context.get("sat_basis") or "total").strip().lower()
    sat_phi_name, sat_sw_name = _sat_basis_names(sat_basis)
    cut = {
        **context.get("cutoffs", {"vsh": 0.40, "phie": 0.08, "sw": 0.60}),
        "sat_basis": sat_basis,
    }

    assets: Dict[str, Any] = {
        "inventory_heatmap": None,
        "norm_plot": None,
        "env_corr_plot": None,
        "depth_alignment_plot": None,
        "badhole_rhob_plot": None,
        "litho_poro_crossplot": None,
        "hc_corr_qc_plot": None,
        "core_calibration_plot": None,
        "perm_crossplot": None,
        "facies_drt_plot": None,
        "pickett_shf_plot": None,
        "fpt_pressure_plot": None,
        "mud_gas_plot": None,
        "shf_scal_plot": None,
        "uncertainty_plot": None,
        "upscaling_plot": None,
        "cpi_plots": [],
    }
    depth_u = str(context.get("depth_unit") or "m").strip().lower()

    target_zones: Optional[List[str]] = context.get("target_zones")
    scal_p = context.get("scal_params", {})
    poro_p = context.get("poro_params", {})
    env_s = context.get("env_corr_summary", {}) or {}
    is_analogue_scal = bool(scal_p.get("is_analogue", True))

    if "02_data_inventory" in enabled_section_ids:
        assets["inventory_heatmap"] = report_plots.generate_inventory_heatmap(
            context["project_id"], wells_meta, output_dir=out_dir, url_prefix=url_prefix
        )
    if "03_qaqc" in enabled_section_ids:
        assets["norm_plot"] = report_plots.generate_qaqc_norm_plot(
            full_df, well_names, output_dir=out_dir, url_prefix=url_prefix
        )
        has_env_cols = bool(env_s.get("any_applied")) or any(
            c in full_df.columns
            for c in ("ENV_TEMP_C", "HOLE_SEVERITY", "INVASION_PROFILE")
        )
        if has_env_cols and not full_df.empty:
            try:
                assets["env_corr_plot"] = report_plots.generate_env_corr_qc_plot(
                    full_df,
                    well_names=well_names,
                    env_corr_summary=env_s,
                    target_zones=target_zones,
                    output_dir=out_dir,
                    url_prefix=url_prefix,
                )
            except Exception as exc:
                logger.debug(f"Failed generating borehole env QC plot: {exc}")
        da_s = context.get("depth_alignment_summary", {}) or {}
        if da_s.get("evaluated") and not full_df.empty:
            try:
                da_fig_idx = (
                    1
                    + int(bool(assets.get("norm_plot")))
                    + int(bool(assets.get("env_corr_plot")))
                )
                assets["depth_alignment_plot"] = (
                    report_plots.generate_depth_alignment_qc_plot(
                        full_df,
                        well_names=well_names,
                        depth_alignment_summary=da_s,
                        target_zones=target_zones,
                        output_dir=out_dir,
                        url_prefix=url_prefix,
                        fig_index=da_fig_idx,
                    )
                )
            except Exception as exc:
                logger.debug(f"Failed generating depth alignment QC plot: {exc}")
        bh_rhob_s = context.get("badhole_rhob_summary", {}) or {}
        if bh_rhob_s.get("applied") and not full_df.empty:
            try:
                assets["badhole_rhob_plot"] = (
                    report_plots.generate_badhole_rhob_qc_plot(
                        full_df,
                        well_names=well_names,
                        badhole_rhob_summary=bh_rhob_s,
                        target_zones=target_zones,
                        depth_unit=depth_u,
                        output_dir=out_dir,
                        url_prefix=url_prefix,
                    )
                )
            except Exception as exc:
                logger.debug(f"Failed generating badhole RHOB QC plot: {exc}")
    litho_p = context.get("litho_params", {})
    hc_s = context.get("hc_corr_summary", {}) or {}
    if "04_lithology_porosity" in enabled_section_ids:
        assets["litho_poro_crossplot"] = report_plots.generate_nd_crossplot(
            full_df,
            well_names,
            color_by="GR",
            target_zones=target_zones,
            litho_model=litho_p.get("model_key", "ssc"),
            dry_sand_point=litho_p.get("dry_sand_point", (-0.02, 2.65)),
            dry_silt_point=litho_p.get("dry_silt_point"),
            dry_clay_point=litho_p.get("dry_clay_point", (0.33, 2.70)),
            fluid_point=litho_p.get("fluid_point", (1.0, 1.0)),
            silt_line_angle=_safe_float(litho_p.get("silt_line_angle"), 119.0),
            use_hc_corrected=bool(poro_p.get("use_hc_corrected", False)),
            core_poro_curve=str(poro_p.get("core_poro_curve") or "PHIE"),
            output_dir=out_dir,
            url_prefix=url_prefix,
        )
        if hc_s.get("applied") and not full_df.empty:
            try:
                assets["hc_corr_qc_plot"] = report_plots.generate_hc_corr_qc_plot(
                    full_df,
                    well_names=well_names,
                    hc_corr_summary=hc_s,
                    target_zones=target_zones,
                    output_dir=out_dir,
                    url_prefix=url_prefix,
                )
            except Exception as exc:
                logger.debug(f"Failed generating HC correction QC plot: {exc}")
    if "05_rock_typing_perm" in enabled_section_ids:
        assets["perm_crossplot"] = report_plots.generate_rock_typing_perm_plot(
            full_df,
            well_names,
            rock_types=context.get("rock_types"),
            fzi_cutoffs=context.get("fzi_cutoffs"),
            target_zones=target_zones,
            rt_summary=context.get("rt_summary"),
            perm_transform_summary=context.get("perm_transform_summary"),
            output_dir=out_dir,
            url_prefix=url_prefix,
        )
        fac_s = context.get("facies_drt_summary") or {}
        if fac_s.get("has_facies"):
            try:
                assets["facies_drt_plot"] = report_plots.generate_facies_drt_qc_plot(
                    fac_s,
                    output_dir=out_dir,
                    url_prefix=url_prefix,
                )
            except Exception as exc:
                logger.debug(f"Failed generating facies DRT QC plot: {exc}")
    if "06_saturation_contacts" in enabled_section_ids:
        assets["pickett_shf_plot"] = report_plots.generate_pickett_plot(
            full_df,
            well_names,
            rw=_safe_float(sw_p.get("rw"), 0.08),
            a=_safe_float(sw_p.get("a"), 1.0),
            m=_safe_float(sw_p.get("m"), 2.0),
            n=_safe_float(sw_p.get("n"), 2.0),
            fwl=_safe_float(sw_p.get("fwl"), 2500.0),
            fwl_basis=sw_p.get("fwl_basis"),
            target_zones=target_zones,
            sat_basis=sat_basis,
            depth_unit=depth_u,
            output_dir=out_dir,
            url_prefix=url_prefix,
        )
        if context.get("fpt_summary", {}).get("has_data") and context.get(
            "_fpt_points"
        ):
            try:
                assets["fpt_pressure_plot"] = report_plots.generate_fpt_pressure_plot(
                    fpt_points=context.get("_fpt_points", []),
                    fpt_summary=context.get("fpt_summary", {}),
                    output_dir=out_dir,
                    url_prefix=url_prefix,
                )
            except Exception as exc:
                logger.debug(f"Failed generating FPT pressure plot: {exc}")
        mg_s = context.get("mud_gas_summary") or {}
        if mg_s.get("has_data"):
            try:
                assets["mud_gas_plot"] = report_plots.generate_mud_gas_plot(
                    full_df,
                    well_names=well_names,
                    mud_gas_summary=mg_s,
                    target_zones=target_zones,
                    output_dir=out_dir,
                    url_prefix=url_prefix,
                )
            except Exception as exc:
                logger.debug(f"Failed generating mud gas plot: {exc}")
    if "07_shf_scal" in enabled_section_ids:
        assets["shf_scal_plot"] = report_plots.generate_shf_j_function_plot(
            full_df,
            rock_types=context.get("rock_types"),
            fwl=_safe_float(sw_p.get("fwl"), 2500.0),
            is_analogue_scal=is_analogue_scal,
            scal_params=scal_p,
            shf_params=context.get("shf_params", {}),
            target_zones=target_zones,
            output_dir=out_dir,
            url_prefix=url_prefix,
        )
    if "08_ressum_uncertainty" in enabled_section_ids:
        assets["uncertainty_plot"] = report_plots.generate_uncertainty_cutoff_plot(
            full_df,
            well_names,
            cutoffs=cut,
            target_zones=target_zones,
            output_dir=out_dir,
            url_prefix=url_prefix,
        )
    if "09_upscaling" in enabled_section_ids and well_names:
        up_cell_cfg = _safe_float(
            (context.get("upscaling_params") or {}).get("cell_size"), 2.0
        )
        assets["upscaling_plot"] = report_plots.generate_upscaling_comparison_plot(
            full_df,
            well_names[0],
            cell_size=up_cell_cfg,
            cutoffs=cut,
            target_zones=target_zones,
            output_dir=out_dir,
            url_prefix=url_prefix,
        )
    if (
        "11_appendix_cpi" in enabled_section_ids
        or "10_appendix_cpi" in enabled_section_ids
    ):
        cpi_list = []
        cpi_skipped = []
        cpi_candidate_wells = []
        candidate_scores = []
        if not full_df.empty and "WELL_NAME" in full_df.columns:
            for wn in well_names:
                w_sub = full_df[full_df["WELL_NAME"].astype(str) == str(wn)]
                if w_sub.empty or "DEPTH" not in w_sub.columns:
                    continue

                # Target reservoir interval subset
                d_min, d_max = report_plots._resolve_target_depth_window(
                    w_sub, target_zones=target_zones, max_span=480.0
                )
                d_col = pd.to_numeric(w_sub["DEPTH"], errors="coerce")
                w_win = w_sub[(d_col >= d_min) & (d_col <= d_max)]
                if w_win.empty:
                    w_win = w_sub

                # Count valid evaluated samples in target window
                phi_cnt = int(
                    pd.to_numeric(
                        w_win.get(sat_phi_name, pd.Series(dtype=float)),
                        errors="coerce",
                    )
                    .notna()
                    .sum()
                )
                swt_cnt = int(
                    pd.to_numeric(
                        w_win.get(sat_sw_name, pd.Series(dtype=float)), errors="coerce"
                    )
                    .notna()
                    .sum()
                )
                perm_s_win, _ = _resolve_perm_series(w_win, perm_source="auto")
                perm_cnt = int(perm_s_win.notna().sum())
                gr_cnt = int(
                    pd.to_numeric(
                        w_win.get("GR", pd.Series(dtype=float)), errors="coerce"
                    )
                    .notna()
                    .sum()
                )
                rt_cnt = int(
                    pd.to_numeric(
                        w_win.get("RT", pd.Series(dtype=float)), errors="coerce"
                    )
                    .notna()
                    .sum()
                )

                # Strict requirement: well must have evaluated porosity and at least one other key curve (RT, SWT, or PERM)
                if phi_cnt < 10 or (swt_cnt < 5 and perm_cnt < 5 and rt_cnt < 5):
                    # Uninterpreted in target window: record it so the report can state why it is absent.
                    cpi_skipped.append(
                        {
                            "well_name": wn,
                            "reason": (
                                f"insufficient evaluated data in target window "
                                f"({sat_phi_name}={phi_cnt}, {sat_sw_name}={swt_cnt}, PERM={perm_cnt}, RT={rt_cnt} samples)"
                            ),
                        }
                    )
                    continue

                has_core = (
                    "CPORE" in w_win.columns
                    and pd.to_numeric(w_win["CPORE"], errors="coerce").notna().sum() > 0
                ) or (
                    "PORO_CORE" in w_win.columns
                    and pd.to_numeric(w_win["PORO_CORE"], errors="coerce").notna().sum()
                    > 0
                )
                score = (
                    (10000 if has_core else 0)
                    + phi_cnt
                    + swt_cnt
                    + perm_cnt
                    + gr_cnt
                    + rt_cnt
                )
                candidate_scores.append((score, wn))

            candidate_scores.sort(key=lambda x: x[0], reverse=True)
            cpi_candidate_wells = [wn for _, wn in candidate_scores]

        for wn in cpi_candidate_wells:
            cpi_url = report_plots.generate_well_cpi_plot(
                full_df,
                wn,
                zones=target_zones,
                cutoffs=cut,
                use_hc_corrected=bool(poro_p.get("use_hc_corrected", False)),
                output_dir=out_dir,
                url_prefix=url_prefix,
            )
            if cpi_url:
                cpi_list.append({"well_name": wn, "plot_url": cpi_url, "url": cpi_url})
            else:
                cpi_skipped.append(
                    {"well_name": wn, "reason": "CPI plot rendering returned no output"}
                )
        assets["cpi_plots"] = cpi_list
        assets["cpi_skipped"] = cpi_skipped

    return assets
