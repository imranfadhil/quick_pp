"""Tests for SHF-by-RT decoupling, saved k-phi transforms, dual-track Tornado, and SPE-PRMS Resource Assessment."""

import io
import json
import zipfile

import openpyxl
import pandas as pd
import pytest

from quick_pp.deliverables import (
    DeliverablesOptions,
    build_dynamic_model_deliverables,
    build_petrophysical_uncertainty_matrix,
    build_resource_assessment_deliverables,
    build_static_model_deliverables,
    resolve_deliverables_context,
)
from quick_pp.handover import build_handover_archive_bytes
from tests.test_deliverables_dynamic import (
    _make_rich_well_bundle,
    _make_shf_project_config,
)


def test_shf_parameters_by_rock_type_and_deduplicated_compartments():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()
    shf_p = proj_cfg["module_params"]["shf"]["all"]["params"]["shfParams"]
    # Multi-zone fwlByZone + hydraulic zone group should NOT multiply shf_table_df into N_zones x N_RTs
    shf_p["zoneGroups"] = [
        {"name": "Main_Block", "zones": ["Upper_Sand", "Middle_Sand"]}
    ]
    shf_p["fwlByZone"] = {
        "Main_Block": 2400.0,
        "Upper_Sand": 2400.0,
        "Middle_Sand": 2400.0,
        "Lower_Sand": 2480.0,
    }

    ctx = resolve_deliverables_context(
        "MultiZoneProj",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(unit_system="METRIC"),
    )
    st = build_static_model_deliverables(ctx)

    # Strictly 1 row per Rock Type (3 RTs), NOT 4 compartments * 3 RTs = 12 rows!
    assert len(st.shf_table_df) == 3
    assert set(st.shf_table_df["ROCK_TYPE"].tolist()) == {1, 2, 3}
    assert "BY_COMPARTMENT" in str(st.shf_table_df["FWL_SCOPE"].iloc[0])

    # Companion shf_compartments_df deduplicates Main_Block member zones -> 2 unique compartments
    assert len(st.shf_compartments_df) == 2
    assert set(st.shf_compartments_df["COMPARTMENT"].tolist()) == {
        "Main_Block",
        "Lower_Sand",
    }
    mb_row = st.shf_compartments_df[
        st.shf_compartments_df["COMPARTMENT"] == "Main_Block"
    ].iloc[0]
    assert "Upper_Sand" in mb_row["MEMBER_ZONES"]
    assert float(mb_row["FWL_TVDSS"]) == pytest.approx(2400.0, abs=0.05)


def test_saved_k_phi_transform_honored_over_refit():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()
    proj_cfg["module_params"]["perm-transform"] = {
        "all": {
            "params": {
                "permTransformEquationType": "semilog_exp",
                "fits": {
                    "1": {"a": 0.42, "b": 11.5, "r2": 0.94, "rmse": 0.18, "n": 24},
                    "2": {"a": 0.15, "b": 10.2, "r2": 0.89, "rmse": 0.22, "n": 18},
                },
            }
        }
    }
    ctx = resolve_deliverables_context(
        "SavedPermProj", "", [w], project_config=proj_cfg
    )
    st = build_static_model_deliverables(ctx)
    dyn = build_dynamic_model_deliverables(ctx, shf_df=st.shf_table_df)

    rt1 = dyn.k_phi_df[dyn.k_phi_df["STATIC_RT"] == 1].iloc[0]
    assert rt1["DATA_SOURCE"] == "SAVED_PERM_TRANSFORM"
    assert rt1["EQUATION_TYPE"] == "semilog_exp"
    assert float(rt1["A"]) == pytest.approx(0.42)
    assert float(rt1["B"]) == pytest.approx(11.5)
    assert float(rt1["R2"]) == pytest.approx(0.94)
    assert int(rt1["N_SAMPLES"]) == 24


def test_shf_tornado_fwl_recomputes_full_column():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()
    ctx = resolve_deliverables_context(
        "FwlSensProj",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(unit_system="METRIC"),
    )
    st = build_static_model_deliverables(ctx)
    dyn = build_dynamic_model_deliverables(ctx, shf_df=st.shf_table_df)
    unc = build_petrophysical_uncertainty_matrix(ctx, st, dyn)

    fwl_row = unc.shf_matrix_df[
        unc.shf_matrix_df["PARAMETER"].str.contains("FWL_TVDSS")
    ].iloc[0]
    # Shifting FWL by ±5 m across a 40 m column must produce a real > 5% HCPV swing (not 0.3% artifact!)
    assert float(fwl_row["SWING_PCT"]) > 5.0
    assert float(fwl_row["DELTA_HCPV_LOW_PCT"]) < 0.0
    assert float(fwl_row["DELTA_HCPV_HIGH_PCT"]) > 0.0

    # Verify Vsh and Cutoffs exist in both tracks
    assert (
        unc.log_matrix_df["PARAMETER"].str.contains("Vsh \\(Shale Volume Bias\\)").any()
    )
    assert (unc.log_matrix_df["CATEGORY"] == "CUTOFF_DEF").sum() == 3
    assert (unc.shf_matrix_df["CATEGORY"] == "CUTOFF_DEF").sum() == 3


def test_p0_swt_cutoff_label_sync_vsh_distinctness_and_crestal_plateau_diagnostics():
    """Regression test for P0/P1/P2 findings in petrophysical_uncertainty_debugging_enhancement_plan.md."""
    # 1. Test SWT=0.95 default cutoff label never duplicates Base==High, and Vsh Bias != Vsh Cutoff under TOTAL basis
    w = _make_rich_well_bundle()
    w["config"]["ressum_cutoffs"] = {
        "VSHALE": 0.40,
        "PHIT": 0.05,
        "PHIE": 0.05,
        "SWT": 0.95,
        "SWE": 0.95,
    }
    w["data"]["VSHALE"] = pd.Series(
        [0.10 + 0.01 * i for i in range(len(w["data"]))]
    ).clip(0.05, 0.50)

    proj_cfg = _make_shf_project_config()
    ctx = resolve_deliverables_context(
        "Bayan_Regression",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(unit_system="METRIC", poro_sat_basis="total"),
    )
    st = build_static_model_deliverables(ctx)
    dyn = build_dynamic_model_deliverables(ctx, shf_df=st.shf_table_df)
    unc = build_petrophysical_uncertainty_matrix(ctx, st, dyn)

    # P0 1.2: SWT Cutoff at base 0.95 must display HIGH_CASE = 1.0 (not 0.95!)
    swt_row = unc.log_matrix_df[
        unc.log_matrix_df["PARAMETER"].str.contains("SWT Cutoff")
    ].iloc[0]
    assert float(swt_row["LOW_CASE"]) == pytest.approx(0.90)
    assert float(swt_row["BASE_CASE"]) == pytest.approx(0.95)
    assert float(swt_row["HIGH_CASE"]) == pytest.approx(1.00)

    # P0 1.3: Vsh Bias (CBW & perm coupled) must NOT produce identical HCPV swing to Vsh Cutoff on SHF panel
    vsh_bias_shf = unc.shf_matrix_df[
        unc.shf_matrix_df["PARAMETER"].str.contains("Vsh \\(Shale Bias")
    ].iloc[0]
    vsh_cut_shf = unc.shf_matrix_df[
        unc.shf_matrix_df["PARAMETER"].str.contains("Vsh Cutoff")
    ].iloc[0]
    assert float(vsh_bias_shf["SWING_PCT"]) != pytest.approx(
        float(vsh_cut_shf["SWING_PCT"]), abs=0.05
    )

    # P1 2.1: Relaxed cutoff warning emitted
    assert any("CUTOFF_REALISM_NOTE" in n for n in unc.notes)

    # P1 2.2: Additional static-model uncertainties present
    assert unc.log_matrix_df["PARAMETER"].str.contains("rho_fl").any()
    assert unc.log_matrix_df["PARAMETER"].str.contains("rho_sh").any()
    assert unc.shf_matrix_df["PARAMETER"].str.contains("SHF Curve Fit").any()
    assert unc.shf_matrix_df["PARAMETER"].str.contains("Core-Log Porosity").any()

    # 2. Test Crestal-Well Swirr Plateau Detection + Synthetic Flank Benchmark (P0 1.1)
    w_crest = _make_rich_well_bundle("CREST-1")
    w_crest["data"]["TVDSS"] = w_crest["data"]["TVDSS"] - 400.0
    w_crest["data"]["PERM_TRANS"] = 800.0
    w_crest["data"]["ZONES"] = "Upper_Sand"
    cfg_crest = _make_shf_project_config()
    cfg_crest["module_params"]["shf"]["all"]["params"]["shfParams"]["fits"] = {
        "1": {"a": 0.15, "b": 0.50, "sw_min": 0.12, "rmse": 0.03},
        "2": {"a": 0.20, "b": 0.50, "sw_min": 0.16, "rmse": 0.04},
        "3": {"a": 0.25, "b": 0.50, "sw_min": 0.22, "rmse": 0.05},
    }
    ctx_c = resolve_deliverables_context(
        "CrestalProj",
        "",
        [w_crest],
        project_config=cfg_crest,
        options=DeliverablesOptions(unit_system="METRIC"),
    )
    st_c = build_static_model_deliverables(ctx_c)
    dyn_c = build_dynamic_model_deliverables(ctx_c, shf_df=st_c.shf_table_df)
    unc_c = build_petrophysical_uncertainty_matrix(ctx_c, st_c, dyn_c)

    assert not unc_c.shf_diagnostics_df.empty
    assert float(unc_c.shf_diagnostics_df["PCT_PAY_ON_SWIRR_PLATEAU"].iloc[0]) >= 90.0
    assert "CRESTAL_SWIRR_PLATEAU" in str(
        unc_c.shf_diagnostics_df["REGIME_DIAGNOSIS"].iloc[0]
    )
    assert any("CRESTAL_PLATEAU_WARNING" in n for n in unc_c.notes)


def test_prms_resource_assessment_deliverable_with_and_without_volumetrics():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()

    # 1. Without saved volumetrics -> graceful HCPT_ONLY audit mode
    ctx_hcpt = resolve_deliverables_context(
        "PRMS_HCPT_Only",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(
            profile="resource_assessment",
            prms_classification="CONTINGENT",
            prms_subclass="Development Pending",
        ),
    )
    st1 = build_static_model_deliverables(ctx_hcpt)
    dyn1 = build_dynamic_model_deliverables(ctx_hcpt, shf_df=st1.shf_table_df)
    ra1 = build_resource_assessment_deliverables(ctx_hcpt, st1, dyn1)

    assert ra1.has_volumetrics is False
    assert ra1.readiness_status == "HCPT_ONLY"
    assert ra1.recoverable_labels == ("1C", "2C", "3C")
    assert not ra1.well_hcpt_audit_df.empty
    assert "LKH_TVDSS" in ra1.well_hcpt_audit_df.columns
    assert not ra1.contacts_lkh_df.empty
    assert not ra1.cutoff_justification_df.empty
    assert (
        ra1.cutoff_sensitivity_png is not None
        and ra1.cutoff_sensitivity_png.startswith(b"\x89PNG")
    )

    # 2. With committed volumetrics -> full READY PRMS package with Reserves (1P/2P/3P)
    proj_cfg_vol = _make_shf_project_config()
    proj_cfg_vol["volumetric_params"] = {
        "mode": "grv",
        "n_samples": 5000,
    }
    proj_cfg_vol["volumetric_summary"] = {
        "field_totals": {
            "stoiip": {"p90": 42.5, "p50": 68.0, "p10": 102.0, "mean": 70.4},
            "rec_oil": {"p90": 12.1, "p50": 20.4, "p10": 32.8, "mean": 21.5},
            "giip": {"p90": 18.0, "p50": 30.5, "p10": 48.0, "mean": 31.8},
            "rec_gas": {"p90": 5.2, "p50": 9.1, "p10": 15.0, "mean": 9.6},
            "assoc_gas": {"p90": 18.0, "p50": 30.5, "p10": 48.0, "mean": 31.8},
            "exceedance_curve": [
                {"volume": 35.0, "prob": 0.99},
                {"volume": 42.5, "prob": 0.90},
                {"volume": 68.0, "prob": 0.50},
                {"volume": 102.0, "prob": 0.10},
                {"volume": 125.0, "prob": 0.01},
            ],
            "tornado": [
                {
                    "param": "grv",
                    "label": "Gross Rock Volume",
                    "unit": "10^6 m3",
                    "vol_at_low": 48.0,
                    "vol_at_high": 91.0,
                    "base_vol": 68.0,
                    "swing": 43.0,
                },
                {
                    "param": "porosity",
                    "label": "Porosity",
                    "unit": "v/v",
                    "vol_at_low": 58.0,
                    "vol_at_high": 79.0,
                    "base_vol": 68.0,
                    "swing": 21.0,
                },
            ],
            "input_distributions": {
                "grv": {
                    "label": "GRV",
                    "unit": "10^6 m3",
                    "p90": 32.0,
                    "p50": 50.0,
                    "p10": 72.0,
                    "mean": 51.0,
                    "std": 15.0,
                }
            },
        },
        "zonal_summaries": [
            {
                "zone": "Upper_Sand",
                "mode": "grv",
                "stoiip": {"p90": 42.5, "p50": 68.0, "p10": 102.0, "mean": 70.4},
                "rec_oil": {"p90": 12.1, "p50": 20.4, "p10": 32.8, "mean": 21.5},
                "giip": {"p90": 18.0, "p50": 30.5, "p10": 48.0, "mean": 31.8},
                "rec_gas": {"p90": 5.2, "p50": 9.1, "p10": 15.0, "mean": 9.6},
                "assoc_gas": {"p90": 18.0, "p50": 30.5, "p10": 48.0, "mean": 31.8},
            }
        ],
    }

    zip_prms = build_handover_archive_bytes(
        project_name="PRMS_Field",
        project_description="SPE-PRMS Audit",
        wells_bundle=[w],
        project_config=proj_cfg_vol,
        options=DeliverablesOptions(
            profile="resource_assessment",
            prms_classification="RESERVES",
            prms_subclass="Justified for Development",
            include_qc_plots=True,
        ),
    )

    with zipfile.ZipFile(io.BytesIO(zip_prms), "r") as zf:
        names = zf.namelist()
        # Raw logs ship with PRMS deliverables by default (include_raw_logs=True)
        assert any("01_well_logs_las/" in n for n in names)
        assert not any("07_static_model/" in n for n in names)
        assert not any("08_dynamic_model/" in n for n in names)
        for expected in (
            "10_resource_assessment_prms/PRMS_Resource_Assessment_Summary.md",
            "10_resource_assessment_prms/PRMS_Resource_Summary.csv",
            "10_resource_assessment_prms/PRMS_Well_Zone_HCPT_Inputs.csv",
            "10_resource_assessment_prms/PRMS_Contacts_and_LKH_Basis.csv",
            "10_resource_assessment_prms/PRMS_Input_Distributions.csv",
            "10_resource_assessment_prms/PRMS_Cutoff_Justification.csv",
            "10_resource_assessment_prms/plots/prms_exceedance_curve.png",
            "10_resource_assessment_prms/plots/prms_volumetric_tornado.png",
            "10_resource_assessment_prms/plots/prms_cutoff_sensitivity.png",
            "10_resource_assessment_prms/PRMS_Field_PRMS_Resource_Assessment.xlsx",
            "09_uncertainty_and_scenarios/Log_CPI_Uncertainty_Matrix.csv",
            "09_uncertainty_and_scenarios/SHF_Model_Uncertainty_Matrix.csv",
            "09_uncertainty_and_scenarios/Static_Model_3D_Handoff_Scenarios.csv",
            "09_uncertainty_and_scenarios/SHF_Transition_Diagnostics.csv",
        ):
            assert any(n.endswith(expected) for n in names), f"Missing {expected}"

        # Verify strict PRMS PIIP vs 1P/2P/3P nomenclature in CSV & Excel
        prms_csv = pd.read_csv(
            io.BytesIO(
                zf.read(
                    next(n for n in names if n.endswith("PRMS_Resource_Summary.csv"))
                )
            )
        )
        assert "STOIIP_LOW_P90_MMBBL" in prms_csv.columns
        assert "REC_OIL_1P_P90_MMBBL" in prms_csv.columns
        assert "REC_OIL_2P_P50_MMBBL" in prms_csv.columns
        assert "REC_OIL_3P_P10_MMBBL" in prms_csv.columns
        assert not any("1P" in c and "STOIIP" in c for c in prms_csv.columns)

        wb_bytes = zf.read(
            next(n for n in names if n.endswith("PRMS_Resource_Assessment.xlsx"))
        )
        wb = openpyxl.load_workbook(io.BytesIO(wb_bytes))
        assert wb.sheetnames[0] == "Cover_and_Contract"
        assert "PRMS_Resource_Summary" in wb.sheetnames
        assert "Contacts_and_LKH_Basis" in wb.sheetnames
        assert "Cutoff_Justification" in wb.sheetnames

        man = json.loads(
            zf.read(
                next(n for n in names if n.endswith("CPI_Parameters_Manifest.json"))
            ).decode("utf-8")
        )
        assert man["prms_resource_assessment"]["status"] == "READY"
        assert man["prms_resource_assessment"]["classification"] == "RESERVES"
