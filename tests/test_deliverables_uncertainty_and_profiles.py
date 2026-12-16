"""Unit tests for deliverables Uncertainty Matrix, Tornado, Styled Excel Workbooks, Core Audit, and Export Profiles."""

import io
import zipfile

import lasio
import openpyxl
import pytest

from quick_pp.deliverables import (
    DeliverablesOptions,
    build_core_calibration_audit,
    build_dynamic_model_deliverables,
    build_petrophysical_uncertainty_matrix,
    build_static_model_deliverables,
    resolve_deliverables_context,
)
from quick_pp.handover import build_handover_archive_bytes
from tests.test_deliverables_dynamic import (
    _make_rich_well_bundle,
    _make_shf_project_config,
)


def test_uncertainty_matrix_tornado_and_scenarios():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()
    ctx = resolve_deliverables_context(
        "UncProj",
        "",
        [w],
        project_config=proj_cfg,
        options=DeliverablesOptions(unit_system="FIELD"),
    )
    st = build_static_model_deliverables(ctx)
    dyn = build_dynamic_model_deliverables(ctx, shf_df=st.shf_table_df)
    unc = build_petrophysical_uncertainty_matrix(ctx, st, dyn)

    # Dual-track matrix: 10 LOG_CPI rows (7 model + 3 cutoffs) + 11 SHF_INITIALIZED rows (8 model + 3 cutoffs)
    assert len(unc.log_matrix_df) == 10
    assert len(unc.shf_matrix_df) == 11
    assert len(unc.matrix_df) == 21
    assert list(unc.log_matrix_df["TORNADO_RANK"]) == list(range(1, 11))
    assert list(unc.shf_matrix_df["TORNADO_RANK"]) == list(range(1, 12))
    assert {
        "LOW_CASE",
        "BASE_CASE",
        "HIGH_CASE",
        "CATEGORY",
        "EVALUATION_BASIS",
    }.issubset(unc.matrix_df.columns)

    # Each track sorted descending by SWING_PCT
    for track_df in (unc.log_matrix_df, unc.shf_matrix_df):
        swings = track_df["SWING_PCT"].to_numpy(dtype=float)
        assert all(swings[i] >= swings[i + 1] - 1e-9 for i in range(len(swings) - 1))
        assert swings[0] > 0.0

    # Sw cutoff sensitivity must NEVER leak into grid NTG_RES
    sw_cut_rows = unc.matrix_df[
        unc.matrix_df["PARAMETER"].str.contains("Cutoff \\(Net Pay Only\\)", regex=True)
    ]
    assert not sw_cut_rows.empty
    assert (sw_cut_rows["DELTA_NTG_RES_LOW_PCT"] == 0.0).all()
    assert (sw_cut_rows["DELTA_NTG_RES_HIGH_PCT"] == 0.0).all()

    # Probabilistic LHS scenarios (P90 Low < P50 Base < P10 High) + Mean + Deterministic Min/Max bounds
    assert len(unc.scenarios_df) == 6
    assert "CORRELATED_LHS_MC" in str(unc.scenarios_df.iloc[0]["METHOD"])
    low_h = float(unc.scenarios_df.iloc[0]["TOTAL_HCPV_THICKNESS"])
    base_h = float(unc.scenarios_df.iloc[1]["TOTAL_HCPV_THICKNESS"])
    high_h = float(unc.scenarios_df.iloc[2]["TOTAL_HCPV_THICKNESS"])
    det_min = float(unc.scenarios_df.iloc[4]["TOTAL_HCPV_THICKNESS"])
    det_max = float(unc.scenarios_df.iloc[5]["TOTAL_HCPV_THICKNESS"])
    assert det_min <= low_h < base_h < high_h <= det_max

    # 3D Handoff scenarios & SHF transition diagnostics populated
    assert not unc.handoff_3d_scenarios_df.empty
    assert len(unc.handoff_3d_scenarios_df) == 9  # 3 RTs x 3 scenarios
    assert not unc.shf_diagnostics_df.empty

    assert unc.tornado_png is not None
    assert unc.tornado_png.startswith(b"\x89PNG")


def test_core_calibration_audit_includes_exclusions_and_nobp_ratios():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()
    proj_cfg["core_exclusions"] = [
        {"well_name": "SIM-1", "depth": 2412.0, "tol": 0.02, "note": "Fractured plug"}
    ]
    ctx = resolve_deliverables_context("AuditProj", "", [w], project_config=proj_cfg)
    audit = build_core_calibration_audit(ctx)
    assert len(audit) == 1
    row = audit.iloc[0]
    assert row["MANUAL_EXCLUSIONS_COUNT"] == 1
    assert "Fractured plug" in row["EXCLUSION_NOTES"]
    assert row["PERM_NOBP_TO_AIR_RATIO"] == pytest.approx(0.80, abs=0.01)


def test_styled_workbooks_petrel_ascii_and_four_export_profiles():
    w = _make_rich_well_bundle()
    proj_cfg = _make_shf_project_config()
    proj_cfg["core_exclusions"] = [
        {"well_name": "SIM-1", "depth": 2412.0, "tol": 0.02, "note": "Damaged plug"}
    ]

    # 1. full_handover: includes Master + Static + Dynamic styled Excel, Petrel ASCII, Uncertainty, SATNUM in LAS
    zip_full = build_handover_archive_bytes(
        project_name="Phase3_Proj",
        project_description="Full profile test",
        wells_bundle=[w],
        project_config=proj_cfg,
        options=DeliverablesOptions(
            profile="full_handover",
            unit_system="METRIC",
            tvdss_sign="negative_down",
        ),
    )
    with zipfile.ZipFile(io.BytesIO(zip_full), "r") as zf:
        names = zf.namelist()
        for expected in (
            "06_summaries_and_audit/Phase3_Proj_Master_Workbook.xlsx",
            "06_summaries_and_audit/Core_Calibration_Audit.csv",
            "07_static_model/Phase3_Proj_Static_Model_Handover.xlsx",
            "07_static_model/petrel/Well_Heads_Petrel.txt",
            "07_static_model/petrel/Well_Tops_Petrel.txt",
            "07_static_model/petrel/Petrel_Import_Guide.md",
            "08_dynamic_model/Phase3_Proj_Dynamic_Model_Handover.xlsx",
            "09_uncertainty_and_scenarios/Petrophysical_Uncertainty_Matrix.csv",
            "09_uncertainty_and_scenarios/Low_Base_High_Scenarios.csv",
            "09_uncertainty_and_scenarios/tornado_sensitivity.png",
        ):
            assert any(n.endswith(expected) for n in names), f"Missing {expected}"

        # Verify SATNUM curve was embedded directly in 01_well_logs_las/SIM-1.las
        las_entry = next(n for n in names if n.endswith("01_well_logs_las/SIM-1.las"))
        parsed_las = lasio.read(io.StringIO(zf.read(las_entry).decode("utf-8")))
        assert "SATNUM" in {c.mnemonic for c in parsed_las.curves}

        # Verify Petrel tops file respected negative_down TVDSS sign
        petrel_tops = zf.read(
            next(n for n in names if n.endswith("Well_Tops_Petrel.txt"))
        ).decode("utf-8")
        assert "TVDSS Sign: negative_down" in petrel_tops
        assert "-2360.000" in petrel_tops

        # Verify styled Static & Dynamic workbooks contain Cover_and_Contract sheet with Basis Banner
        st_wb_bytes = zf.read(
            next(n for n in names if n.endswith("Static_Model_Handover.xlsx"))
        )
        st_wb = openpyxl.load_workbook(io.BytesIO(st_wb_bytes))
        assert st_wb.sheetnames[0] == "Cover_and_Contract"
        assert "Standardized Basis" in str(st_wb["Cover_and_Contract"]["A2"].value)
        assert "Uncertainty_Matrix" in st_wb.sheetnames

        dyn_wb_bytes = zf.read(
            next(n for n in names if n.endswith("Dynamic_Model_Handover.xlsx"))
        )
        dyn_wb = openpyxl.load_workbook(io.BytesIO(dyn_wb_bytes))
        assert dyn_wb.sheetnames[0] == "Cover_and_Contract"
        assert "SWOF_Tables" in dyn_wb.sheetnames
        assert "Fluid_Contacts_EQUIL" in dyn_wb.sheetnames

    # 2. static_model profile: includes 07_static_model & Static xlsx, excludes 08_dynamic_model folder
    zip_static = build_handover_archive_bytes(
        project_name="Phase3_Proj",
        project_description="Static profile",
        wells_bundle=[w],
        project_config=proj_cfg,
        options=DeliverablesOptions(profile="static_model"),
    )
    with zipfile.ZipFile(io.BytesIO(zip_static), "r") as zf:
        names = zf.namelist()
        assert any("07_static_model/" in n for n in names)
        assert not any("08_dynamic_model/" in n for n in names)
        assert any(n.endswith("Static_Model_Handover.xlsx") for n in names)

    # 3. dynamic_model profile: includes 08_dynamic_model & Dynamic xlsx and raw well LAS by default
    zip_dyn = build_handover_archive_bytes(
        project_name="Phase3_Proj",
        project_description="Dynamic profile",
        wells_bundle=[w],
        project_config=proj_cfg,
        options=DeliverablesOptions(profile="dynamic_model"),
    )
    with zipfile.ZipFile(io.BytesIO(zip_dyn), "r") as zf:
        names = zf.namelist()
        assert any("08_dynamic_model/eclipse/SWOF.inc" in n for n in names)
        assert not any("07_static_model/" in n for n in names)
        assert any("01_well_logs_las/" in n for n in names)
        assert any(n.endswith("Dynamic_Model_Handover.xlsx") for n in names)

    # 3b. include_raw_logs=False drops the LAS files again
    zip_dyn_no_raw = build_handover_archive_bytes(
        project_name="Phase3_Proj",
        project_description="Dynamic profile",
        wells_bundle=[w],
        project_config=proj_cfg,
        options=DeliverablesOptions(profile="dynamic_model", include_raw_logs=False),
    )
    with zipfile.ZipFile(io.BytesIO(zip_dyn_no_raw), "r") as zf:
        assert not any("01_well_logs_las/" in n for n in zf.namelist())

    # 4. petrophysics_archive profile: legacy folders + Master xlsx only
    zip_arch = build_handover_archive_bytes(
        project_name="Phase3_Proj",
        project_description="Archive profile",
        wells_bundle=[w],
        project_config=proj_cfg,
        options=DeliverablesOptions(profile="petrophysics_archive"),
    )
    with zipfile.ZipFile(io.BytesIO(zip_arch), "r") as zf:
        names = zf.namelist()
        assert any("01_well_logs_las/" in n for n in names)
        assert any(n.endswith("Master_Workbook.xlsx") for n in names)
        assert not any("07_static_model/" in n for n in names)
        assert not any("08_dynamic_model/" in n for n in names)
