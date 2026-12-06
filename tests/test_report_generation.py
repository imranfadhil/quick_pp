"""End-to-end tests for the FDP Petrophysical Report Generation Module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.app.backend.mcp_server import petro_mcp_server
from quick_pp.app.backend.schemas.report import (
    DEFAULT_REPORT_SECTIONS,
    ReportAiEnhanceRequest,
    ReportGenerationRequest,
)
from quick_pp.app.backend.services.report import (
    compile_report_to_pdf,
    enhance_report_with_ai_service,
    generate_petrophysical_report_service,
    get_compact_report_context,
    render_report_print_html,
    update_report_section_service,
)
from quick_pp.plotter import report_plots


@pytest.fixture
def synthetic_well_df() -> pd.DataFrame:
    """Create a realistic synthetic petrophysical well DataFrame across two zones."""
    n = 120
    depths = np.linspace(2000.0, 2060.0, n)
    zones = ["UPPER_SAND" if d < 2030.0 else "LOWER_SAND" for d in depths]
    vclay = np.clip(0.18 + 0.12 * np.sin(np.linspace(0, 4, n)), 0.05, 0.75)
    vsilt = np.clip(0.10 + 0.05 * np.cos(np.linspace(0, 3, n)), 0.02, 0.30)
    phit = np.clip(0.24 - 0.15 * vclay, 0.06, 0.30)
    phie = np.clip(phit * (1.0 - 0.4 * vclay), 0.03, 0.28)
    vsand = np.clip(1.0 - vclay - vsilt - phit, 0.05, 0.85)
    swt = np.clip(0.25 + 0.55 * ((depths - 2000.0) / 60.0), 0.12, 0.98)
    shf = np.clip(swt + 0.02 * np.sin(np.linspace(0, 6, n)), 0.10, 0.99)
    perm = np.clip(10.0 ** (-1.0 + 14.0 * phie), 0.05, 2500.0)

    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "WELL_NAME": ["WELL-A"] * n,
            "ZONES": zones,
            "GR": 25.0 + 95.0 * vclay,
            "GR_NORM": 24.0 + 92.0 * vclay,
            "RT": np.clip(1.5 / ((phit**2) * (swt**2)), 0.5, 250.0),
            "NPHI": phit + 0.12 * vclay,
            "RHOB": 2.65 * (1.0 - phit) + 1.0 * phit,
            "DTC": 55.0 + 130.0 * phit,
            "CALI": np.where((depths > 2022) & (depths < 2025), 11.2, 8.5),
            "BADHOLE": np.where((depths > 2022) & (depths < 2025), 1.0, 0.0),
            "VCLAY": vclay,
            "VSILT": vsilt,
            "VSAND": vsand,
            "PHIT": phit,
            "PHIE": phie,
            "PERM": perm,
            "SWT": swt,
            "SWE": np.clip(swt * 0.92, 0.05, 0.99),
            "SHF": shf,
            "ROCK_FLAG": np.where(phie >= 0.16, 1, np.where(phie >= 0.11, 2, 3)),
            "CPORE": np.where(np.arange(n) % 10 == 0, phit * 1.01, np.nan),
            "CPERM": np.where(np.arange(n) % 10 == 0, perm * 1.05, np.nan),
        }
    )
    return df


def test_report_schemas_default_sections():
    req = ReportGenerationRequest(project_id="1", report_type="FDP_FULL")
    assert len(DEFAULT_REPORT_SECTIONS) == 11
    assert req.cutoffs["vsh"] == 0.40
    assert req.cutoffs["phie"] == 0.08
    assert req.cutoffs["sw"] == 0.65


def test_headless_plot_exporters(tmp_path: Path, synthetic_well_df: pd.DataFrame):
    wells_meta = [
        {
            "name": "WELL-A",
            "curves": [
                "GR",
                "CALI",
                "RT",
                "NPHI",
                "RHOB",
                "DTC",
                "VCLAY",
                "PHIT",
                "PHIE",
                "PERM",
                "SWT",
                "SHF",
            ],
            "core_sample_count": 12,
            "formation_top_count": 2,
        }
    ]

    p1 = Path(
        report_plots.generate_inventory_heatmap("99", wells_meta, output_dir=tmp_path)
    )
    p2 = Path(
        report_plots.generate_qaqc_norm_plot(
            synthetic_well_df, ["WELL-A"], output_dir=tmp_path
        )
    )
    p3 = Path(
        report_plots.generate_nd_crossplot(
            synthetic_well_df, ["WELL-A"], output_dir=tmp_path
        )
    )
    p5 = Path(
        report_plots.generate_rock_typing_perm_plot(
            synthetic_well_df, ["WELL-A"], output_dir=tmp_path
        )
    )
    p6 = Path(
        report_plots.generate_pickett_plot(
            synthetic_well_df, ["WELL-A"], output_dir=tmp_path
        )
    )
    p7 = Path(
        report_plots.generate_shf_j_function_plot(
            synthetic_well_df, output_dir=tmp_path
        )
    )
    p8 = Path(
        report_plots.generate_uncertainty_cutoff_plot(
            synthetic_well_df,
            ["WELL-A"],
            cutoffs={"vsh": 0.4, "phie": 0.08, "sw": 0.65},
            output_dir=tmp_path,
        )
    )
    p9 = Path(
        report_plots.generate_upscaling_comparison_plot(
            synthetic_well_df,
            "WELL-A",
            cutoffs={"vsh": 0.4, "phie": 0.08, "sw": 0.65},
            output_dir=tmp_path,
        )
    )
    p10 = Path(
        report_plots.generate_well_cpi_plot(
            synthetic_well_df,
            "WELL-A",
            cutoffs={"vsh": 0.4, "phie": 0.08, "sw": 0.65},
            output_dir=tmp_path,
        )
    )

    for p in (p1, p2, p3, p5, p6, p7, p8, p9, p10):
        assert p.exists() and p.stat().st_size > 1000

    # Also test sparse DataFrame where SHF, CPORE, CPERM, BADHOLE are absent
    sparse_df = synthetic_well_df[
        ["DEPTH", "WELL_NAME", "GR", "RT", "NPHI", "RHOB"]
    ].copy()
    p6_sparse = Path(
        report_plots.generate_pickett_plot(sparse_df, ["WELL-A"], output_dir=tmp_path)
    )
    p10_sparse = Path(
        report_plots.generate_well_cpi_plot(sparse_df, "WELL-A", output_dir=tmp_path)
    )
    assert p6_sparse.exists() and p10_sparse.exists()


def test_bulk_shale_report_uses_correct_model_and_parameters(
    synthetic_well_df: pd.DataFrame,
):
    from jinja2 import Environment, FileSystemLoader

    from quick_pp.app.backend.services.report import (
        build_report_context,
        calc_reservoir_summary,
    )

    summary = {"project_id": 99, "name": "Synthetic", "wells": [{"name": "WELL-A"}]}
    synthetic_well_df["VSHALE"] = 0.8
    synthetic_well_df.loc[synthetic_well_df.index[0], "VSHALE"] = np.nan
    bulk = {
        "gamma_source": "derived_cgr",
        "thorium_curve": "THOR",
        "potassium_curve": "POTA",
        "gamma_clean": 12,
        "gamma_shale": 90,
        "cgr_th_coefficient": 4,
        "cgr_k_coefficient": 16,
        "shale_solid_density": 2.7,
        "shale_porosity": 0.2,
        "shale_ineffective_fraction": 0.6,
    }
    with (
        patch(
            "quick_pp.app.backend.services.report.db_objects.Project.load",
            side_effect=ValueError("Mocked project"),
        ),
        patch(
            "quick_pp.app.backend.services.report.get_project_summary",
            return_value=summary,
        ),
        patch(
            "quick_pp.app.backend.services.report._get_merged_dataframe_sync",
            return_value=synthetic_well_df,
        ),
        patch(
            "quick_pp.app.backend.services.report.calc_reservoir_summary",
            wraps=calc_reservoir_summary,
        ) as summary_calc,
    ):
        ctx = build_report_context(
            99,
            well_names=["WELL-A"],
            model_params={"litho_model_key": "vsh_bulk", "bulk_shale": bulk},
        )
    assert ctx["litho_params"]["model_key"] == "vsh_bulk"
    assert ctx["litho_params"]["bulk_shale"] == bulk
    assert ctx["poro_params"]["method_name"] == "Bulk Shale Density-Balance Porosity"
    assert summary_calc.called
    assert len(summary_calc.call_args.kwargs["vshale"]) == len(synthetic_well_df) - 1
    np.testing.assert_allclose(summary_calc.call_args.kwargs["vshale"], 0.8)
    directory = (
        Path(__file__).resolve().parents[1]
        / "quick_pp"
        / "app"
        / "backend"
        / "template"
        / "reports"
        / "sections"
    )
    template = Environment(loader=FileSystemLoader(directory)).get_template(
        "04_lithology_porosity.md.j2"
    )
    rendered = template.render(
        **ctx, report_type="SINGLE_WELL_CPI", include_ai_commentary=False, assets={}
    )
    assert "derived_cgr" in rendered
    assert "shale-solids proxy" in rendered
    assert "Ineffective shale pore fraction" in rendered
    assert "Clean GR Endpoint" not in rendered


def test_gamma_source_is_reported_for_vsh_gr(synthetic_well_df: pd.DataFrame):
    from jinja2 import Environment, FileSystemLoader

    from quick_pp.app.backend.services.report import build_report_context

    gamma = {
        "gamma_source": "derived_cgr",
        "thorium_curve": "THOR",
        "potassium_curve": "POTA",
        "gamma_clean": 12,
        "gamma_shale": 90,
        "cgr_th_coefficient": 4,
        "cgr_k_coefficient": 16,
    }
    summary = {"project_id": 99, "name": "Synthetic", "wells": [{"name": "WELL-A"}]}
    with (
        patch(
            "quick_pp.app.backend.services.report.db_objects.Project.load",
            side_effect=ValueError("Mocked project"),
        ),
        patch(
            "quick_pp.app.backend.services.report.get_project_summary",
            return_value=summary,
        ),
        patch(
            "quick_pp.app.backend.services.report._get_merged_dataframe_sync",
            return_value=synthetic_well_df,
        ),
    ):
        ctx = build_report_context(
            99,
            well_names=["WELL-A"],
            model_params={"litho_model_key": "vsh_gr", "gamma": gamma},
        )
    assert ctx["litho_params"]["gamma"] == gamma
    directory = (
        Path(__file__).resolve().parents[1]
        / "quick_pp"
        / "app"
        / "backend"
        / "template"
        / "reports"
        / "sections"
    )
    template = Environment(loader=FileSystemLoader(directory)).get_template(
        "04_lithology_porosity.md.j2"
    )
    rendered = template.render(
        **ctx, report_type="SINGLE_WELL_CPI", include_ai_commentary=False, assets={}
    )
    assert "derived_cgr" in rendered
    assert "THOR / POTA" in rendered


def test_end_to_end_report_service_and_mcp_tools(synthetic_well_df: pd.DataFrame):
    mock_summary = {
        "project_id": 99,
        "name": "Volve Synthetic Field",
        "wells": [
            {
                "name": "WELL-A",
                "tops": [
                    {"name": "UPPER_SAND", "depth": 2000.0},
                    {"name": "LOWER_SAND", "depth": 2030.0},
                ],
                "contacts": [{"name": "OWC", "depth": 2046.0}],
            }
        ],
    }

    with (
        patch(
            "quick_pp.app.backend.services.report.db_objects.Project.load",
            side_effect=ValueError("Mocked project"),
        ),
        patch(
            "quick_pp.app.backend.services.report.get_project_summary",
            return_value=mock_summary,
        ),
        patch(
            "quick_pp.app.backend.services.report._get_merged_dataframe_sync",
            return_value=synthetic_well_df,
        ),
    ):
        # 1. Test compact report context
        ctx = get_compact_report_context("99", well_names=["WELL-A"])
        assert ctx["project_name"] == "Volve Synthetic Field"
        assert len(ctx["well_names"]) == 1

        # 2. Test full FDP report generation
        req = ReportGenerationRequest(
            project_id="99",
            report_type="FDP_FULL",
            well_names=["WELL-A"],
            include_ai_summary=True,
        )
        res = generate_petrophysical_report_service(req)
        assert res.report_id
        assert "1. Executive Summary" in res.markdown_content
        assert "<table" in res.html_content
        assert len(res.asset_urls) >= 8

        # 3. Test section update (both short alias and canonical ID)
        updated = update_report_section_service(
            res.report_id,
            "exec_summary",
            "# 1. Executive Summary\n\nCustom updated executive summary text.",
        )
        assert "Custom updated executive summary text." in updated.markdown_content

        # 4. Test AI enhancement
        enhanced = enhance_report_with_ai_service(
            res.report_id, ReportAiEnhanceRequest(provider="native_mcp")
        )
        assert enhanced.report_id == res.report_id

        # 5. Test A4 print HTML & PDF export
        print_html = render_report_print_html(res.report_id)
        assert "<!DOCTYPE html>" in print_html
        assert "@page" in print_html

        pdf_path = compile_report_to_pdf(res.report_id)
        assert pdf_path.exists() and pdf_path.stat().st_size > 500

        # 6. Test MCP tools registration & execution
        mcp_out = petro_mcp_server.call_tool(
            "generate_petrophysical_report",
            {
                "project_id": 99,
                "report_type": "QAQC_SUMMARY",
                "include_ai_summary": True,
            },
        )
        assert mcp_out["tool"] == "generate_petrophysical_report"
        assert mcp_out["report_id"]

        # 7. Test FastAPI endpoints via TestClient
        client = TestClient(app)
        resp = client.post(
            "/quick_pp/projects/99/reports/generate",
            json={
                "project_id": "99",
                "report_type": "RESSUM_ONLY",
                "well_names": ["WELL-A"],
                "include_ai_summary": True,
            },
        )
        assert resp.status_code == 200
        # 8. Test Single-Well CPI Dossier context & numbering (not FDP)
        sw_req = ReportGenerationRequest(
            project_id="99",
            report_type="SINGLE_WELL_CPI",
            well_names=["WELL-A"],
            include_ai_summary=True,
        )
        sw_res = generate_petrophysical_report_service(sw_req)
        assert sw_res.report_type == "SINGLE_WELL_CPI"
        assert "Well WELL-A — Petrophysical CPI & Evaluation Dossier" in sw_res.title
        assert (
            "Single-Well Petrophysical CPI & Formation Evaluation Dossier"
            in sw_res.markdown_content
        )
        assert "Field Development Plan" not in sw_res.markdown_content
        assert "# 1. Well Petrophysical Evaluation Summary" in sw_res.markdown_content
        assert (
            "# 2. Borehole Environment & Log Curve Quality Control"
            in sw_res.markdown_content
        )
        assert (
            "# 6. Composite Petrophysical Evaluation Log (CPI)"
            in sw_res.markdown_content
        )
        sw_print_html = render_report_print_html(sw_res.report_id)
        assert "Target Well:" in sw_print_html


def test_borehole_env_correction_wired_to_fdp_and_single_well_reports(
    synthetic_well_df: pd.DataFrame,
):
    from quick_pp.borehole_corrections import (
        ENV_QC_REASON_BITS,
        apply_environmental_corrections,
    )
    from quick_pp.environment import environment_from_config

    df_in = synthetic_well_df.copy()
    # Unclip synthetic RT ceiling so top-of-zone samples do not trigger stuck-tool FLATLINE flags
    df_in["RT"] = np.clip(
        1.5 / ((df_in["PHIT"] ** 2) * (df_in["SWT"] ** 2)), 0.5, 2000.0
    )
    # Add physically consistent shallow & medium step-profile resistivity curves (di = 28 in)
    rxo_true = df_in["RT"] * 0.25
    j_med = 1.0 - np.exp(-((28.0 / 30.0) ** 2))
    j_sha = 1.0 - np.exp(-((28.0 / 10.0) ** 2))
    df_in["RM"] = 1.0 / ((1.0 - j_med) / df_in["RT"] + j_med / rxo_true)
    df_in["RXO"] = 1.0 / ((1.0 - j_sha) / df_in["RT"] + j_sha / rxo_true)
    # Inject an isolated sonic cycle-skip excursion
    df_in.loc[40, "DTC"] = df_in.loc[40, "DTC"] + 55.0

    hole_sections = [
        {
            "name": '12-1/4" Intermediate',
            "top": 1950.0,
            "bottom": 2005.0,
            "bit_size": 12.25,
            "mud_type": "WBM",
            "mud_weight": 9.8,
            "mud_salinity": 25000,
            "rmf": 0.18,
            "rmf_temp": 25.0,
        },
        {
            "name": '8-1/2" Production',
            "top": 2005.0,
            "bottom": 2100.0,
            "bit_size": 8.5,
            "mud_type": "WBM",
            "mud_weight": 10.4,
            "mud_salinity": 30000,
            "rmf": 0.15,
            "rmf_temp": 25.0,
        },
    ]
    df_in.loc[df_in["DEPTH"] <= 2005.0, "CALI"] = 12.25
    env = environment_from_config(
        {
            "water_depth": 120.0,
            "seabed_temp_c": 4.5,
            "bht_records": [{"depth_m": 2050.0, "temp_c": 78.0}],
            "formation_salinity_ppm": 38000.0,
            "mud_program": [
                {
                    "top": s["top"],
                    "bottom": s["bottom"],
                    "bit_size_in": s["bit_size"],
                    "mud_type": s["mud_type"],
                    "mud_weight_ppg": s["mud_weight"],
                    "salinity_ppm": s["mud_salinity"],
                    "rmf": s["rmf"],
                    "rmf_temp_c": s["rmf_temp"],
                }
                for s in hole_sections
            ],
        },
        depth_unit="m",
    )
    corr_df = apply_environmental_corrections(
        df_in,
        depth_unit="m",
        tool_type="WL",
        mud_type="WBM",
        environment=env,
    )

    mock_summary = {
        "project_id": 101,
        "name": "Offshore Env-Corrected Field",
        "wells": [
            {
                "name": "WELL-A",
                "tops": [
                    {"name": "UPPER_SAND", "depth": 2000.0},
                    {"name": "LOWER_SAND", "depth": 2030.0},
                ],
                "contacts": [{"name": "OWC", "depth": 2046.0}],
                "hole_section_count": len(hole_sections),
                "hole_sections": hole_sections,
            }
        ],
    }

    env_corr_params = {
        "useHoleSections": True,
        "bitsizeDefault": 8.5,
        "mudWeight": 10.4,
        "surfaceTemp": 75.0,
        "tempGrad": 1.8,
        "salinityPpm": 30000.0,
        "toolType": "WL",
        "mudType": "WBM",
        "resTool": "induction",
        "depthUnit": "m",
        "offshore": True,
        "waterDepth": 120.0,
        "seabedTempC": 4.5,
        "rmf": 0.15,
        "rmfTempC": 25.0,
        "formationSalinityPpm": 38000.0,
        "rhoMudcake": 1.5,
        "washoutThold": 2.0,
    }

    with (
        patch(
            "quick_pp.app.backend.services.report.db_objects.Project.load",
            side_effect=ValueError("Mocked project"),
        ),
        patch(
            "quick_pp.app.backend.services.report.get_project_summary",
            return_value=mock_summary,
        ),
        patch(
            "quick_pp.app.backend.services.report._get_merged_dataframe_sync",
            return_value=corr_df,
        ),
    ):
        req = ReportGenerationRequest(
            project_id="101",
            report_type="FDP_FULL",
            well_names=["WELL-A"],
            include_ai_summary=True,
            model_params={
                "use_hole_sections": True,
                "env_corr_params": env_corr_params,
            },
        )
        res = generate_petrophysical_report_service(req)

        # 1. Curve provenance: *_ENV_CORR in edited, zero QC/diagnostic columns leaked into raw_curves
        w_inv = res.context_summary["wells"][0]
        assert "GR_ENV_CORR" in w_inv["edited_curves"]
        assert "NPHI_ENV_CORR" in w_inv["edited_curves"]
        assert "RT_ENV_CORR" in w_inv["edited_curves"]
        leaked_qc = [
            c
            for c in w_inv["raw_curves"]
            if c.endswith(
                ("_ENV_CORR", "_SIGMA", "_QC_CONF", "_QC_STATUS", "_CORR_DELTA")
            )
            or c.startswith(("ENV_", "INVASION_"))
            or c in ("HOLE_SEVERITY", "RXO_EST", "DI_EST")
        ]
        assert leaked_qc == []

        # 2. Context summary & downstream propagation
        env_sum = res.context_summary["env_corr_summary"]
        assert env_sum["any_applied"] is True
        assert env_sum["wells_applied"] == 1
        assert env_sum["hole_section_count"] == 2
        assert env_sum["offshore"] is True
        assert env_sum["has_invasion"] is True
        assert env_sum["sigma_propagated"] is True
        assert env_sum["cycle_skip_count"] >= 1
        assert len(env_sum["curve_table"]) == 5
        assert "ENV_TEMP_C" in res.context_summary["sw_params"]["temp_basis"]

        # 3. Plot asset, Markdown sections, Gate Check CHK-12 / CHK-13 & PDF export
        assert "env_corr_plot" in res.asset_urls
        env_plot_name = Path(res.asset_urls["env_corr_plot"]).name
        assert env_plot_name == "fig_3_2_env_corr_qc_plot.png"
        assert "depth_alignment_plot" in res.asset_urls
        da_plot_name = Path(res.asset_urls["depth_alignment_plot"]).name
        assert da_plot_name == "fig_3_3_depth_alignment_qc_plot.png"

        da_sum = res.context_summary["depth_alignment_summary"]
        assert da_sum["evaluated"] is True
        assert da_sum["wells_evaluated"] == 1
        assert len(da_sum["curve_table"]) >= 3

        assert "Borehole Mud-Program & Casing / Hole Sections" in res.markdown_content
        assert "3.3 Borehole Environmental Correction" in res.markdown_content
        assert "3.4 Step-Profile Radial Resistivity Invasion" in res.markdown_content
        assert (
            "3.5 Inter-Log Depth Alignment & Run Tie-In Audit" in res.markdown_content
        )
        assert "NPHI_ENV_CORR" in res.markdown_content

        chk12 = next(
            c for c in res.context_summary["gate_checks"] if c["id"] == "CHK-12"
        )
        assert chk12["status"] in ("PASS", "REVIEW")
        chk13 = next(
            c for c in res.context_summary["gate_checks"] if c["id"] == "CHK-13"
        )
        assert chk13["status"] in ("PASS", "REVIEW")

        pdf_path = compile_report_to_pdf(res.report_id)
        assert pdf_path.exists() and pdf_path.stat().st_size > 500

        # 4. Single-Well CPI Dossier numbering (2.3 / 2.4 / 2.5 / 7. Gate-Check + dynamic figure header helper)
        sw_res = generate_petrophysical_report_service(
            ReportGenerationRequest(
                project_id="101",
                report_type="SINGLE_WELL_CPI",
                well_names=["WELL-A"],
                include_ai_summary=True,
                model_params={
                    "env_corr_params": env_corr_params,
                    "depth_align_params": {
                        "referenceCurve": "GR",
                        "maxShiftM": 3.0,
                        "windowSizeM": 30.0,
                        "excludeBadhole": True,
                    },
                },
            )
        )
        assert "2.3 Borehole Environmental Correction" in sw_res.markdown_content
        assert "2.4 Step-Profile Radial Resistivity Invasion" in sw_res.markdown_content
        assert (
            "2.5 Inter-Log Depth Alignment & Run Tie-In Audit"
            in sw_res.markdown_content
        )
        assert "depth_alignment_plot" in sw_res.asset_urls
        assert (
            "# 7. Petrophysical QA/QC Gate-Check & Peer-Review Audit Log"
            in sw_res.markdown_content
        )
        assert "| **CHK-12** |" in sw_res.markdown_content
        assert "| **CHK-13** |" in sw_res.markdown_content
        assert (
            report_plots._resolve_figure_header(
                "fig_3_2_env_corr_qc_plot.png", report_type="SINGLE_WELL_CPI"
            )
            == "Figure 2.2 · Borehole Environment, Sensor Corrections and Radial Invasion QC"
        )
        assert (
            report_plots._resolve_figure_header(
                "fig_3_3_depth_alignment_qc_plot.png", report_type="SINGLE_WELL_CPI"
            )
            == "Figure 2.3 · Inter-Log Depth Alignment, Correlogram and Run Tie-In QC"
        )
        assert (
            report_plots._resolve_figure_header(
                "fig_6_1_pickett_shf_plot.png", report_type="SINGLE_WELL_CPI"
            )
            == "Figure 4.1 · Pickett, Hingle and Saturation Profile"
        )
        assert (
            report_plots._resolve_figure_header(
                "cpi_WELL-A.png", report_type="SINGLE_WELL_CPI"
            )
            == "Figure 6.1 · Composite Petrophysical Evaluation Log (CPI)"
        )

    # 5. Verify CHK-12 blocks with QA ALERT on laterolog + OBM mismatch
    bad_df = corr_df.copy()
    bad_df["ENV_QC_REASON"] = (
        pd.to_numeric(bad_df["ENV_QC_REASON"], errors="coerce").fillna(0).astype(int)
        | ENV_QC_REASON_BITS["RES_MUD_MISMATCH"]
    )
    with (
        patch(
            "quick_pp.app.backend.services.report.db_objects.Project.load",
            side_effect=ValueError("Mocked project"),
        ),
        patch(
            "quick_pp.app.backend.services.report.get_project_summary",
            return_value=mock_summary,
        ),
        patch(
            "quick_pp.app.backend.services.report._get_merged_dataframe_sync",
            return_value=bad_df,
        ),
    ):
        bad_ctx = get_compact_report_context("101", well_names=["WELL-A"])
        chk12_bad = next(c for c in bad_ctx["gate_checks"] if c["id"] == "CHK-12")
        assert chk12_bad["status"] == "QA ALERT"
        assert any(
            a["category"] == "Resistivity Tool / Mud-Type Mismatch"
            for a in bad_ctx["anomaly_flags"]
        )

    # 6. Verify CHK-13 QA ALERT on off-depth log + *_ORI lineage tracking
    off_df = corr_df.copy()
    z_arr = off_df["DEPTH"].to_numpy(dtype=float)
    # Shift NPHI down by +0.9 m (recorded 0.9 m too deep relative to GR) and mark RHOB_ORI backup
    off_df["NPHI"] = np.interp(z_arr - 0.9, z_arr, off_df["NPHI"].to_numpy(dtype=float))
    off_df["RHOB_ORI"] = off_df["RHOB"].copy()
    with (
        patch(
            "quick_pp.app.backend.services.report.db_objects.Project.load",
            side_effect=ValueError("Mocked project"),
        ),
        patch(
            "quick_pp.app.backend.services.report.get_project_summary",
            return_value=mock_summary,
        ),
        patch(
            "quick_pp.app.backend.services.report._get_merged_dataframe_sync",
            return_value=off_df,
        ),
    ):
        off_ctx = get_compact_report_context("101", well_names=["WELL-A"])
        chk13_bad = next(c for c in off_ctx["gate_checks"] if c["id"] == "CHK-13")
        assert chk13_bad["status"] == "QA ALERT"
        assert "RHOB" in off_ctx["depth_alignment_summary"]["conditioned_curves"]
        assert "RHOB_ORI" in off_ctx["wells"][0]["edited_curves"]
        assert "RHOB_ORI" not in off_ctx["wells"][0]["raw_curves"]
        assert any(
            a["category"] == "Inter-Log Depth Mismatch"
            for a in off_ctx["anomaly_flags"]
        )


def test_cpore_phie_cperm_perm_trans_hc_qc_and_pseudo_j_report_wiring(
    synthetic_well_df: pd.DataFrame,
):
    """Verify wiring of CPORE vs PHIE parity, CPERM vs PERM_TRANS parity, HC correction QC plot,
    PEF barite & 9 hole-section columns, 4-channel Rxo, Pseudo-J SHF (height & leverett_pc),
    Vshale DRT, global semilog perm transform, and upscaling custom cutoffs."""
    from quick_pp.borehole_corrections import ENV_QC_REASON_BITS
    from quick_pp.core_analysis import sw_shf_pseudo_j

    df = synthetic_well_df.copy()
    n = len(df)
    depths = df["DEPTH"].to_numpy(dtype=float)
    df["TVDSS"] = depths - 25.0  # 1975..2035 m TVDss

    # 1. Distinguish PHIE vs PHIT and PERM_TRANS vs PERM so parity tests prove no silent fallback
    # Core plugs closely match PHIE (not PHIT) and PERM_TRANS (not PERM)
    df["PERM_TRANS"] = np.clip(10.0 ** (-0.8 + 13.5 * df["PHIE"]), 0.05, 3000.0)
    df["PERM"] = df["PERM_TRANS"] * 25.0  # intentionally biased single-well log PERM
    df["CPORE"] = np.nan
    df["CPERM"] = np.nan
    plug_idx = np.arange(10, 100, 5)  # 18 target-zone plugs
    df.loc[plug_idx, "CPORE"] = df.loc[plug_idx, "PHIE"] + 0.004
    df.loc[plug_idx, "CPERM"] = df.loc[plug_idx, "PERM_TRANS"] * 1.15

    # 2. Add 4-channel resistivity (RM, RS, RXO), PEF barite invalidation & HC correction curves
    df["RM"] = df["RT"] * 0.7
    df["RS"] = df["RT"] * 0.45
    df["RXO"] = df["RT"] * 0.3
    df["PEF"] = 14.5  # barite-corrupted
    df["PEF_ENV_CORR"] = np.nan
    df["PEF_QC_STATUS"] = 2
    df["PEF_QC_CONF"] = 0.0
    df["ENV_QC_REASON"] = ENV_QC_REASON_BITS["BARITE_PEF_INVALID"]

    # Light-HC correction curves (sxo_flushed_zone)
    hc_zone = depths < 2030.0
    df["HC_FLAG"] = np.where(hc_zone, 1.0, 0.0)
    df["SHC_INV"] = np.where(hc_zone, 0.35, 0.0)
    df["NPHI_HC"] = np.where(hc_zone, df["NPHI"] + 0.025, df["NPHI"])
    df["RHOB_HC"] = np.where(hc_zone, df["RHOB"] + 0.045, df["RHOB"])

    # 3. Synthesize SWE matching a known Pseudo-J height SHF above FWL=2040 m TVDss
    fwl_tvdss = 2040.0
    df["SWE"] = sw_shf_pseudo_j(
        perm=df["PERM_TRANS"].to_numpy(dtype=float),
        poro=df["PHIE"].to_numpy(dtype=float),
        depth=df["TVDSS"].to_numpy(dtype=float),
        fwl=fwl_tvdss,
        a=18.0,
        b=1.4,
        swirr=0.10,
        unit="metric",
        formulation="height",
        clip=True,
    )
    df["SWT"] = df["SWE"]

    hole_sections = [
        {
            "name": '8-1/2" Production',
            "top": 1980.0,
            "bottom": 2080.0,
            "bit_size": 8.5,
            "mud_type": "OBM",
            "mud_weight": 11.2,
            "mud_salinity": 120000,
            "rmf": 0.09,
            "rmf_temp": 25.0,
            "rm": 0.14,
            "rm_temp": 25.0,
            "bht": 88.5,
            "bht_depth": 2060.0,
            "filtrate_density": 0.82,
            "kcl_pct": 4.5,
            "barite": True,
        }
    ]
    mock_summary = {
        "project_id": 202,
        "name": "Parity & Pseudo-J Field",
        "wells": [
            {
                "name": "WELL-A",
                "core_sample_count": len(plug_idx),
                "tops": [
                    {"name": "UPPER_SAND", "depth": 2000.0},
                    {"name": "LOWER_SAND", "depth": 2030.0},
                ],
                "contacts": [{"name": "FWL", "depth": 2065.0, "tvdss": fwl_tvdss}],
                "hole_section_count": 1,
                "hole_sections": hole_sections,
            }
        ],
    }

    def _mock_saved_module(_pid, module, _zones):
        if module == "rock-typing":
            return {
                "label": "UPPER_SAND",
                "params": {
                    "drtMethod": "vshale",
                    "vshaleCutoffs": [0.15, 0.25],
                    "drtLogPoroCurve": "PHIE",
                    "drtVshCurve": "VCLAY",
                },
            }
        if module == "perm-transform":
            return {
                "label": "UPPER_SAND",
                "params": {
                    "permTransformFitScope": "global",
                    "permTransformEquationType": "semilog_exp",
                    "permTransformLogPoroCurve": "PHIE",
                    "manualEdits": True,
                    "fits": {"global": {"a": 0.158, "b": 13.5}},
                },
            }
        if module == "shf":
            return {
                "label": "UPPER_SAND",
                "params": {
                    "shfParams": {
                        "calibrationSource": "pseudo_j",
                        "pseudoJForm": "height",
                        "pseudoJPair": "phie_swe",
                        "fitScope": "global",
                        "fwl": fwl_tvdss,
                        "pseudoJUseBinning": True,
                        "pseudoJNBins": 20,
                    },
                    "fits": {
                        "model": "leverett_j",
                        "calibration_source": "pseudo_j",
                        "pseudo_j_form": "height",
                        "pseudo_j_pair": "phie_swe",
                        "fit_scope": "global",
                        "j_sat_mode": "swn",
                        "fits": {
                            "global": {
                                "a": 18.0,
                                "b": 1.4,
                                "swirr": 0.10,
                                "r2": 0.91,
                                "rmse": 0.04,
                                "count": 20,
                            }
                        },
                    },
                },
            }
        return None

    with (
        patch(
            "quick_pp.app.backend.services.report.db_objects.Project.load",
            side_effect=ValueError("Mocked project"),
        ),
        patch(
            "quick_pp.app.backend.services.report.get_project_summary",
            return_value=mock_summary,
        ),
        patch(
            "quick_pp.app.backend.services.report._get_merged_dataframe_sync",
            return_value=df,
        ),
        patch(
            "quick_pp.app.backend.services.report._load_saved_project_module_entry",
            side_effect=_mock_saved_module,
        ),
    ):
        req = ReportGenerationRequest(
            project_id="202",
            report_type="FDP_FULL",
            well_names=["WELL-A"],
            fwl_tvdss=fwl_tvdss,
            sat_basis="effective",
            cutoffs={"vsh": 0.25, "phie": 0.14, "sw": 0.65},
            model_params={
                "use_hc_corrected": True,
                "hc_correction_method": "sxo_flushed_zone",
                "core_poro_curve": "PHIE",
                "perm_source": "perm_trans",
                "upscaling_cell_size": 3.0,
            },
        )
        res = generate_petrophysical_report_service(req)
        ctx = res.context_summary

        # 1. CPORE vs PHIE primary parity & CPERM vs PERM_TRANS parity (no silent fallback to PERM!)
        # Note: 1 of the 18 plugs (idx 45 at ~2022.7 m) falls inside BADHOLE (2022-2025 m) and is excluded!
        poro_p = ctx["poro_params"]
        assert poro_p["core_poro_curve"] == "PHIE"
        assert poro_p["core_count"] == len(plug_idx) - 1
        assert poro_p["core_r2"] > 0.70
        assert poro_p["core_r2"] > poro_p["core_phit_stats"]["r2"]
        assert poro_p["core_rmse"] < 0.01
        assert poro_p["core_within_2pu_pct"] == 100.0
        assert poro_p["core_phit_stats"]["count"] == len(plug_idx) - 1

        assert poro_p["core_perm_curve"] == "PERM_TRANS"
        assert poro_p["core_perm_is_transform"] is True
        assert poro_p["core_perm_r2"] > 0.65
        assert poro_p["core_perm_r2"] > poro_p["core_perm_log_stats"]["r2"]
        assert poro_p["core_perm_factor_err"] < 1.3
        assert poro_p["core_perm_within_half_dec_pct"] == 100.0
        # Secondary PERM parity must accurately reflect the 25x-biased log PERM separately
        assert poro_p["core_perm_log_stats"]["factor_err"] > 10.0

        chk03 = next(c for c in ctx["gate_checks"] if c["id"] == "CHK-03")
        chk09 = next(c for c in ctx["gate_checks"] if c["id"] == "CHK-09")
        assert chk03["status"] == "PASS"
        assert "PHIE" in chk03["measured"]
        assert chk09["status"] == "PASS"
        assert "PERM_TRANS" in chk09["measured"]

        # 2. Curve provenance (RS raw, NPHI_HC/RHOB_HC edited), Hole Sections 9 cols, PEF barite, HC QC plot
        w_inv = ctx["wells"][0]
        assert "RS" in w_inv["raw_curves"]
        assert "NPHI_HC" in w_inv["edited_curves"]
        assert "RHOB_HC" in w_inv["edited_curves"]

        env_s = ctx["env_corr_summary"]
        assert env_s["barite_pef_invalid_count"] == n
        assert env_s["hole_sections_table"][0]["bht"] == 88.5
        assert env_s["hole_sections_table"][0]["kcl_pct"] == 4.5
        assert env_s["hole_sections_table"][0]["barite"] is True

        hc_s = ctx["hc_corr_summary"]
        assert hc_s["applied"] is True
        assert hc_s["method"] == "sxo_flushed_zone"
        assert hc_s["flagged_count"] > 0
        assert hc_s["mean_shc_inv"] == pytest.approx(0.35, abs=0.01)
        assert len(hc_s["qc_assertions"]) >= 4
        assert "hc_corr_qc_plot" in res.asset_urls
        assert (
            Path(res.asset_urls["hc_corr_qc_plot"]).name
            == "fig_4_2_hc_corr_qc_plot.png"
        )
        assert (
            "4.2 NPHI–RHOB Hydrocarbon Correction & Automated QC Audit"
            in res.markdown_content
        )

        # 3. Pseudo-J SHF (height formulation, continuous PERM_TRANS despite sparse CPERM!)
        shf_p = ctx["shf_params"]
        assert shf_p["calibration_source"] == "pseudo_j"
        assert shf_p["pseudo_j_form"] == "height"
        assert shf_p["pseudo_j_pair"] == "phie_swe"
        assert shf_p["fit_scope"] == "global"
        assert shf_p["perm_col"] == "PERM_TRANS"
        assert shf_p["reconciliation_n"] >= 50  # continuous, NOT sparse 18 plugs!
        assert shf_p["reconciliation_rmse"] < 0.02
        chk08 = next(c for c in ctx["gate_checks"] if c["id"] == "CHK-08")
        assert chk08["status"] == "PASS"
        assert (
            "Log-Calibrated Pseudo-$J$ Saturation-Height Function"
            in res.markdown_content
        )

        # 4. Vshale DRT & Global Semi-Log Perm Transform & CHK-10 PASS
        rt_s = ctx["rt_summary"]
        assert rt_s["method"] == "vshale"
        assert rt_s["indicator"] == "Vsh"
        assert rt_s["phi_k_separation"] is not None
        pt_s = ctx["perm_transform_summary"]
        assert pt_s["fit_scope"] == "global"
        assert pt_s["equation_type"] == "semilog_exp"
        assert "Semi-Log Exponential" in res.markdown_content
        chk10 = next(c for c in ctx["gate_checks"] if c["id"] == "CHK-10")
        assert chk10["status"] in ("PASS", "REVIEW")
        assert "Vsh" in chk10["measured"]

        # 5. Gate checks header range matches actual last check ID (not len)
        assert "`CHK-01` through `CHK-13`" in res.markdown_content


def test_v039_enhancements_report_wiring(
    tmp_path: Path, synthetic_well_df: pd.DataFrame
):
    """Verify v0.3.9 FDP report wiring: Carbonate/Vug, Badhole RHOB, Cloud Transform, Facies QC, Continuous m, CEC/BQv, Hingle, Mud-Gas, and depth_unit."""
    df = synthetic_well_df.copy()
    n = len(df)
    df["TVDSS"] = df["DEPTH"]
    df["COAL_FLAG"] = 0.0
    df.loc[df.index[:4], "COAL_FLAG"] = 1.0
    df["RHOB_SYN"] = df["RHOB"] + 0.005
    df["RHOB_DEN_CORR"] = np.where(df["BADHOLE"] >= 0.5, df["RHOB_SYN"], df["RHOB"])
    df["DEN_CORR_FLAG"] = df["BADHOLE"]
    df["PHI_VUG"] = np.clip(df["PHIT"] * 0.15, 0.0, 0.06)
    df["PHIS"] = np.clip(df["PHIT"] * 0.85, 0.02, 0.25)
    df["PERM_TRANS"] = df["PERM"] * 1.02
    df["PERM_CLOUD_P10"] = df["PERM_TRANS"] * 0.45
    df["PERM_CLOUD_P50"] = df["PERM_TRANS"]
    df["PERM_CLOUD_P90"] = df["PERM_TRANS"] * 2.1
    df["M_CALC"] = np.clip(1.85 + 0.25 * (1.0 - df["PHIT"]), 1.7, 2.2)
    df["GAS_WH"] = np.linspace(12.0, 26.0, n)
    df["GAS_BH"] = np.linspace(45.0, 12.0, n)
    df["GAS_CH"] = np.linspace(0.35, 0.85, n)
    df["GAS_C1_C2"] = np.linspace(18.0, 6.0, n)
    df["GAS_C1_C3"] = np.linspace(42.0, 14.0, n)
    df["HC_TYPE_FLAG"] = np.where(df["DEPTH"] < 2030.0, 3, 4)
    df["GQ_FLAG"] = 1
    facies_arr = np.full(n, None, dtype=object)
    for idx in range(0, n, 4):
        rf = int(df.loc[idx, "ROCK_FLAG"])
        facies_arr[idx] = {1: "Grainstone", 2: "Packstone", 3: "Wackestone"}.get(
            rf, "Wackestone"
        )
    df["CORE_FACIES"] = facies_arr

    mock_wells_meta = [
        {
            "id": 1,
            "name": "WELL-A",
            "uwi": "WELL-A",
            "depth_uom": "m",
            "core_sample_count": 12,
            "core_facies_count": 30,
            "pressure_test_count": 0,
            "formation_top_count": 2,
            "hole_section_count": 1,
            "hole_sections": [
                {
                    "name": "8.5 in Reservoir",
                    "top": 1990.0,
                    "bottom": 2070.0,
                    "bit_size": 8.5,
                    "mud_type": "OBM",
                    "mud_weight": 10.5,
                }
            ],
            "mud_gas_peak_count": 2,
            "mud_gas_peaks": [
                {
                    "depth": 2015.0,
                    "zone": "UPPER_SAND",
                    "tgas": 18500.0,
                    "c1": 15000.0,
                    "c2": 1800.0,
                    "c3": 900.0,
                    "c4": 450.0,
                    "c5": 200.0,
                },
                {
                    "depth": 2045.0,
                    "zone": "LOWER_SAND",
                    "tgas": 12400.0,
                    "c1": 8200.0,
                    "c2": 1900.0,
                    "c3": 1200.0,
                    "c4": 650.0,
                    "c5": 350.0,
                },
            ],
            "well_config": {
                "qaqc_badhole_rhob": {
                    "method_used": "multivariate",
                    "include_nphi": True,
                }
            },
        }
    ]

    def _mock_saved_entry(pid, module, target_zones):
        if module == "perm-transform":
            return {
                "params": {
                    "permTransformEquationType": "cloud_transform",
                    "permTransformFitScope": "per_rt",
                    "permTransformCloudEstimator": "kernel",
                    "permTransformCloudVariogramModel": "exponential",
                    "permTransformCloudVerticalRange": 6.0,
                    "permTransformCloudNugget": 0.12,
                    "permTransformCloudNRealizations": 30,
                    "permTransformCloudConditionToCore": True,
                }
            }
        return None

    req = ReportGenerationRequest(
        project_id=77,
        well_names=["WELL-A"],
        report_type="FDP_FULL",
        sat_basis="effective",
        depth_unit="ft",
        target_zones=["UPPER_SAND", "LOWER_SAND"],
        model_params={
            "litho_model_key": "carbonate",
            "carbonate": {
                "carbonate_model": "double",
                "carbonate_method": "den_pef",
                "carbonate_linearize_pef": True,
                "carbonate_vclay_source": "gamma",
                "pef_calc": 5.08,
                "pef_dolo": 3.14,
                "pef_clay": 3.5,
            },
            "badhole_treatment": "reconstruct",
            "sw_model_key": "waxman_smits",
            "qv_method": "crossplot",
            "cec": 16.5,
            "bqv_slope": 0.042,
            "bqv_ref_depth": 2025.0,
            "bqv_interval": "Zone: UPPER_SAND",
            "apply_continuous_m": True,
            "continuous_m_model": "sethi",
        },
        include_ai_commentary=False,
    )

    with (
        patch(
            "quick_pp.app.backend.services.report._load_project_wells_fast",
            return_value=("V039_TEST", mock_wells_meta),
        ),
        patch(
            "quick_pp.app.backend.services.report._get_merged_dataframe_sync",
            return_value=df,
        ),
        patch(
            "quick_pp.app.backend.services.report._load_saved_project_module_entry",
            side_effect=_mock_saved_entry,
        ),
        patch(
            "quick_pp.app.backend.services.report.REPORTS_STATIC_ROOT",
            tmp_path,
        ),
    ):
        res = generate_petrophysical_report_service(req)

    ctx = res.context_summary
    # Provenance: computed mud-gas & vug curves must not leak into raw_curves
    w_raw = set(ctx["wells"][0]["raw_curves"])
    assert "GAS_WH" not in w_raw
    assert "HC_TYPE_FLAG" not in w_raw
    assert "PHI_VUG" not in w_raw
    # Carbonate + Vug Porosity
    assert ctx["litho_params"]["model_key"] == "carbonate"
    assert "Double-Mineral Carbonate" in ctx["litho_params"]["model_name"]
    assert ctx["litho_params"]["vug_poro"]["computed"] is True
    assert "Separate-Vug Porosity" in res.markdown_content
    # Badhole RHOB Reconstruction + QC Plot
    assert ctx["badhole_rhob_summary"]["applied"] is True
    assert res.asset_urls.get("badhole_rhob_plot") is not None
    assert "Bad-Hole Bulk Density (`RHOB`) Reconstruction Audit" in res.markdown_content
    # Cloud Transform + QC metrics
    assert ctx["perm_transform_summary"]["equation_type"] == "cloud_transform"
    assert ctx["perm_transform_summary"]["cloud"]["qc_metrics"] is not None
    assert "Geostatistical Cloud Transform Configuration" in res.markdown_content
    # Core Facies vs DRT QC + heatmap
    assert ctx["facies_drt_summary"]["has_facies"] is True
    assert res.asset_urls.get("facies_drt_plot") is not None
    assert (
        "Geological Core Facies vs. Estimated DRT Concordance QC"
        in res.markdown_content
    )
    # Continuous m + Crossplot CEC/BQv + Pickett/Hingle
    assert ctx["sw_params"]["continuous_m_applied"] is True
    assert "Sethi" in res.markdown_content
    assert "Crossplot-Calibrated BQv" in res.markdown_content
    assert "Hingle" in res.markdown_content
    # Mud-Gas + OBM caveat + plot
    assert ctx["mud_gas_summary"]["has_data"] is True
    assert ctx["mud_gas_summary"]["obm_caveat"] is True
    assert res.asset_urls.get("mud_gas_plot") is not None
    assert "Mud-Gas Chromatograph" in res.markdown_content
    # Depth unit ft + Effective basis headers
    assert ctx["depth_unit"] == "ft"
    assert "Interval (ft MD)" in res.markdown_content
    assert "Effective (PHIE / SWE)" in res.markdown_content
