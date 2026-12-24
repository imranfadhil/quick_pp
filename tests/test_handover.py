import io
import json
import zipfile

import lasio
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from quick_pp.database.models import Base
from quick_pp.database.objects import Project
from quick_pp.las_handler import export_to_las, export_to_las_string


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_export_to_las_preserves_df_and_embeds_parameters(tmp_path):
    df = pd.DataFrame(
        {
            "WELL_NAME": ["WELL-1", "WELL-1", "WELL-1"],
            "UWI": ["UWI-001", "UWI-001", "UWI-001"],
            "DEPTH": [2500.0, 2500.5, 2501.0],
            "GR": [45.0, 60.0, 110.0],
            "PHIT": [0.22, 0.18, 0.08],
            "SWT": [0.25, 0.35, 0.90],
            "PERM": [150.0, 45.0, 0.2],
            "ZONES": ["Zone_A", "Zone_A", "Zone_B"],
        }
    )
    orig_cols = list(df.columns)
    las_path = export_to_las(
        well_data=df,
        well_name="WELL-1",
        folder=str(tmp_path),
        uwi="UWI-001",
        depth_uom="m",
        parameters={"sw_m": 2.0, "sw_n": 2.0, "litho_model": "ssc"},
    )

    # Caller's DataFrame must not be mutated
    assert list(df.columns) == orig_cols
    assert "DEPTH" in df.columns

    parsed = lasio.read(las_path)
    assert parsed.well.WELL.value == "WELL-1"
    assert parsed.well.UWI.value == "UWI-001"
    assert float(parsed.well.STEP.value) == pytest.approx(0.5)
    curve_names = [c.mnemonic for c in parsed.curves]
    assert "DEPTH" in curve_names
    assert "GR" in curve_names
    assert "PHIT" in curve_names
    assert "ZONE_ID" in curve_names
    assert "WELL_NAME" not in curve_names

    # Check ~Parameter block
    assert float(parsed.params["SW_M"].value) == pytest.approx(2.0)
    assert parsed.params["LITHO_MODEL"].value == "ssc"
    assert parsed.params["ZONE_1"].value == "Zone_A"
    assert parsed.params["ZONE_2"].value == "Zone_B"

    # Also test in-memory LAS 2.0 string export
    las_str = export_to_las_string(
        well_data=df,
        well_name="WELL-1",
        uwi="UWI-001",
        depth_uom="m",
        parameters={"sw_m": 2.0, "sw_n": 2.0, "litho_model": "ssc"},
    )
    assert "~Params" in las_str
    assert "SW_M" in las_str
    assert "ZONE_ID" in las_str


def test_project_and_well_export_handover_package(db_session, tmp_path):
    proj = Project(
        db_session=db_session,
        name="Volve_Phase1",
        description="Handover unit test project",
    )
    depths = np.linspace(3000.0, 3010.0, 21)
    well_df = pd.DataFrame(
        {
            "WELL_NAME": "15-9-F-12",
            "DEPTH": depths,
            "GR": np.linspace(30.0, 95.0, 21),
            "NPHI": np.linspace(0.18, 0.26, 21),
            "RHOB": np.linspace(2.25, 2.50, 21),
            "RT": np.linspace(25.0, 2.0, 21),
            "VSHALE": np.linspace(0.10, 0.65, 21),
            "PHIT": np.linspace(0.24, 0.10, 21),
            "PHIE": np.linspace(0.22, 0.05, 21),
            "SWT": np.linspace(0.20, 0.90, 21),
            "PERM": np.logspace(2.5, -0.5, 21),
        }
    )
    proj._orm_project.config_data = {
        "shf": {"fwl_depth": 3005.5, "ift": 30.0},
        "fpt": {"water_gradient": 0.433},
    }
    proj.read_dataframe(well_df)
    w_obj = proj.get_well("15-9-F-12")
    w_obj.header_data = {
        "kb_elev": 54.0,
        "df_elev": 54.0,
        "field": "Volve",
        "company": "Equinor",
        "country": "Norway",
        "x_coord": 435000.0,
        "y_coord": 6478000.0,
    }
    w_obj.save()
    proj.update_ancillary_data(
        {
            "15-9-F-12": {
                "formation_tops": [
                    {"name": "Hugin_Top", "depth": 3000.0},
                    {"name": "Sleipner_Top", "depth": 3006.0},
                ],
                "fluid_contacts": [
                    {
                        "name": "Hugin_Top - OWC",
                        "depth": 3005.5,
                        "zone": "Hugin_Top",
                        "contact_type": "OWC",
                        "fault_block": "FB-North",
                        "source": "MDT+Log",
                        "remarks": "Confirmed by MDT gradient",
                    },
                ],
                "perforations": [
                    {
                        "name": "PERF-1",
                        "top_depth": 3001.0,
                        "bottom_depth": 3004.5,
                        "description": "Upper Hugin interval",
                    }
                ],
                "hole_sections": [
                    {
                        "name": '12.25" Intermediate',
                        "top": 2990.0,
                        "bottom": 3003.0,
                        "bit_size": 12.25,
                        "mud_type": "WBM",
                        "mud_weight": 10.2,
                        "mud_salinity": 28000.0,
                        "rmf": 0.18,
                        "rmf_temp": 25.0,
                    },
                    {
                        "name": '8.5" Reservoir',
                        "top": 3003.0,
                        "bottom": 3015.0,
                        "bit_size": 8.5,
                        "mud_type": "OBM",
                        "mud_weight": 11.4,
                        "mud_salinity": None,
                        "rmf": None,
                        "rmf_temp": None,
                    },
                ],
                "pressure_tests": [
                    {
                        "depth": 3002.0,
                        "pressure": 4450.0,
                        "pressure_uom": "psi",
                        "mobility": 125.0,
                        "permeability": 85.0,
                        "temperature": 98.5,
                        "fluid_type": "OIL",
                        "test_quality": "GOOD",
                        "zone": "Hugin_Top",
                    },
                    {
                        "depth": 3007.0,
                        "pressure": 4462.0,
                        "pressure_uom": "psi",
                        "fluid_type": "WATER",
                        "test_quality": "GOOD",
                        "zone": "Sleipner_Top",
                    },
                ],
                "well_surveys": [
                    {"md": 3000.0, "inc": 0.0, "azim": 0.0},
                    {"md": 3010.0, "inc": 5.0, "azim": 120.0},
                ],
                "core_data": [
                    {
                        "sample_name": "PLUG-1",
                        "depth": 3001.5,
                        "description": "Fine sandstone",
                        "remark": "Good plug",
                        "measurements": [
                            {"property_name": "CPORE", "value": 0.23, "unit": "v/v"},
                            {"property_name": "CPERM", "value": 280.0, "unit": "mD"},
                            {
                                "property_name": "CPORE_AMB",
                                "value": 0.245,
                                "unit": "v/v",
                            },
                            {
                                "property_name": "CPERM_AIR",
                                "value": 310.0,
                                "unit": "mD",
                            },
                            {
                                "property_name": "RAW_DEPTH",
                                "value": 3000.0,
                                "unit": "m",
                            },
                            {"property_name": "SHIFT_M", "value": 1.5, "unit": "m"},
                        ],
                        "relperm_data": [
                            {"saturation": 0.20, "kr": 0.0, "phase": "water"},
                            {"saturation": 0.20, "kr": 0.85, "phase": "oil"},
                            {"saturation": 0.80, "kr": 0.35, "phase": "water"},
                            {"saturation": 0.80, "kr": 0.0, "phase": "oil"},
                        ],
                        "pc_data": [
                            {
                                "saturation": 0.85,
                                "pressure": 2.5,
                                "experiment_type": "micp",
                                "cycle": "drainage",
                            },
                            {
                                "saturation": 0.25,
                                "pressure": 45.0,
                                "experiment_type": "micp",
                                "cycle": "drainage",
                            },
                        ],
                    }
                ],
            }
        }
    )
    db_session.commit()

    zip_out = tmp_path / "Volve_Handover.zip"
    written_path = proj.export_handover_package(output_zip_path=str(zip_out))
    assert zip_out.exists()
    assert written_path == str(zip_out)

    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
        prefix = "Volve_Phase1_Handover"
        assert f"{prefix}/01_well_logs_las/15-9-F-12.las" in names
        assert f"{prefix}/02_tops_and_contacts/formation_tops.csv" in names
        assert f"{prefix}/02_tops_and_contacts/fluid_contacts.csv" in names
        assert f"{prefix}/02_tops_and_contacts/perforations.csv" in names
        assert f"{prefix}/02_tops_and_contacts/hole_sections.csv" in names
        assert f"{prefix}/03_surveys/well_headers_and_datum.csv" in names
        assert f"{prefix}/03_surveys/well_surveys.csv" in names
        assert f"{prefix}/04_core_and_pressure/core_rca_points.csv" in names
        assert (
            f"{prefix}/04_core_and_pressure/las_point_sets/15-9-F-12_RCA.las" in names
        )
        assert (
            f"{prefix}/04_core_and_pressure/las_point_sets/15-9-F-12_MDT.las" in names
        )
        assert f"{prefix}/04_core_and_pressure/pressure_tests_mdt.csv" in names
        assert f"{prefix}/05_scal_and_sim/scal_capillary_pressure.csv" in names
        assert f"{prefix}/05_scal_and_sim/scal_relperm_tables.csv" in names
        assert f"{prefix}/05_scal_and_sim/eclipse_swof.inc" in names
        assert f"{prefix}/06_summaries_and_audit/reservoir_summary_by_zone.csv" in names
        assert f"{prefix}/06_summaries_and_audit/CPI_Parameters_Manifest.json" in names
        assert f"{prefix}/import_scripts/import_to_techlog.py" in names
        assert f"{prefix}/import_scripts/import_to_geolog.tcl" in names
        assert f"{prefix}/README_HANDOVER.md" in names

        # Verify manifest counts & project_parameters
        manifest = json.loads(
            zf.read(f"{prefix}/06_summaries_and_audit/CPI_Parameters_Manifest.json")
        )
        counts = manifest["inventory_counts"]
        assert counts["wells"] == 1
        assert counts["formation_tops"] == 2
        assert counts["fluid_contacts"] == 1
        assert counts["perforations"] == 1
        assert counts["hole_sections"] == 2
        assert counts["well_surveys"] == 2
        assert counts["core_rca_samples"] == 1
        assert counts["pressure_tests"] == 2
        assert counts["scal_pc_points"] == 2
        assert counts["scal_relperm_points"] == 2
        assert counts["reservoir_summary_rows"] > 0
        assert manifest["project_parameters"]["shf"]["fwl_depth"] == pytest.approx(
            3005.5
        )

        # Verify tops CSV has TVD and TVDSS columns
        tops_csv = pd.read_csv(
            io.BytesIO(zf.read(f"{prefix}/02_tops_and_contacts/formation_tops.csv"))
        )
        assert list(tops_csv["TOP_NAME"]) == ["Hugin_Top", "Sleipner_Top"]
        assert "TVD" in tops_csv.columns
        assert "TVDSS" in tops_csv.columns
        assert float(tops_csv["TVDSS"].iloc[0]) == pytest.approx(3000.0 - 54.0, abs=0.1)

        # Verify perforations & hole sections CSVs
        perfs_csv = pd.read_csv(
            io.BytesIO(zf.read(f"{prefix}/02_tops_and_contacts/perforations.csv"))
        )
        assert list(perfs_csv["PERF_NAME"]) == ["PERF-1"]
        assert "TOP_TVDSS" in perfs_csv.columns

        hs_csv = pd.read_csv(
            io.BytesIO(zf.read(f"{prefix}/02_tops_and_contacts/hole_sections.csv"))
        )
        assert len(hs_csv) == 2
        assert list(hs_csv["MUD_TYPE"]) == ["WBM", "OBM"]
        assert float(hs_csv["BIT_SIZE"].iloc[0]) == pytest.approx(12.25)
        assert "TOP_TVDSS" in hs_csv.columns

        contacts_csv = pd.read_csv(
            io.BytesIO(zf.read(f"{prefix}/02_tops_and_contacts/fluid_contacts.csv"))
        )
        assert contacts_csv["FAULT_BLOCK"].iloc[0] == "FB-North"
        assert contacts_csv["CONTACT_TYPE"].iloc[0] == "OWC"

        # Verify core RCA lineage columns
        rca_csv = pd.read_csv(
            io.BytesIO(zf.read(f"{prefix}/04_core_and_pressure/core_rca_points.csv"))
        )
        assert float(rca_csv["CPORE_AMB"].iloc[0]) == pytest.approx(0.245)
        assert float(rca_csv["CPERM_AIR"].iloc[0]) == pytest.approx(310.0)
        assert float(rca_csv["RAW_DEPTH"].iloc[0]) == pytest.approx(3000.0)
        assert float(rca_csv["SHIFT_M"].iloc[0]) == pytest.approx(1.5)

        # Verify pressure tests CSV has FPT columns
        mdt_csv = pd.read_csv(
            io.BytesIO(zf.read(f"{prefix}/04_core_and_pressure/pressure_tests_mdt.csv"))
        )
        assert list(mdt_csv["FLUID_TYPE"]) == ["OIL", "WATER"]
        assert "TVDSS" in mdt_csv.columns

    # Also test single-well export
    well_obj = proj.get_well("15-9-F-12")
    well_zip = tmp_path / "Well_Handover.zip"
    well_obj.export_handover_package(output_zip_path=str(well_zip))
    assert well_zip.exists()


def test_fastapi_handover_and_las_export_endpoints(db_session, monkeypatch):
    from quick_pp.app.backend.services import database as db_service

    proj = Project(db_session=db_session, name="API_Handover_Test")
    proj.read_dataframe(
        pd.DataFrame(
            {
                "WELL_NAME": ["Well-1", "Well-1"],
                "DEPTH": [2000.0, 2001.0],
                "GR": [40.0, 80.0],
                "PHIT": [0.21, 0.15],
                "SWT": [0.30, 0.55],
                "PERM": [120.0, 25.0],
            }
        )
    )
    proj.update_ancillary_data(
        {"Well-1": {"formation_tops": [{"name": "Top-A", "depth": 2000.0}]}}
    )
    db_session.commit()

    class DummyCtx:
        def __enter__(self):
            return db_session

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(db_service, "get_db", lambda: DummyCtx())

    # 1. Test full project handover .zip export
    res_zip = db_service.export_project_handover(
        project_id=proj.project_id,
        well_name=None,
        wells=None,
        include_las=True,
        include_excel=True,
    )
    assert res_zip.status_code == 200
    assert res_zip.media_type == "application/zip"
    with zipfile.ZipFile(io.BytesIO(res_zip.body), "r") as zf:
        assert "API_Handover_Test_Handover/01_well_logs_las/Well-1.las" in zf.namelist()
        assert (
            "API_Handover_Test_Handover/02_tops_and_contacts/formation_tops.csv"
            in zf.namelist()
        )

    # 2. Test single well LAS 2.0 export
    res_las = db_service.export_well_las_endpoint(
        project_id=proj.project_id,
        well_name="Well-1",
    )
    assert res_las.status_code == 200
    las_text = res_las.body.decode("utf-8")
    assert "~Params" in las_text
    assert "PHIT" in las_text

    # 3. Test inspect_handover_package_endpoint
    from starlette.datastructures import Headers

    class DummyUploadFile:
        def __init__(self, filename, data):
            self.filename = filename
            self.file = io.BytesIO(data)

    upload_f = DummyUploadFile("handover.zip", res_zip.body)
    preview_res = db_service.inspect_handover_package_endpoint(file=upload_f)
    assert preview_res["project_name"] == "API_Handover_Test"
    assert preview_res["wells_count"] == 1
    assert preview_res["well_names"] == ["Well-1"]

    # 4. Test commit_handover_package_endpoint
    class DummyReq:
        headers = Headers({})
        cookies = {}

    commit_upload_f = DummyUploadFile("handover.zip", res_zip.body)
    commit_res = db_service.commit_handover_package_endpoint(
        request=DummyReq(),
        file=commit_upload_f,
        project_name="API_Imported_Project",
        project_id=None,
        overwrite_existing=True,
    )
    assert commit_res["success"] is True
    assert commit_res["project_name"] == "API_Imported_Project"
    assert commit_res["wells_imported"] == 1


def test_roundtrip_inspect_and_import_handover_package(db_session, tmp_path):
    from quick_pp.handover import import_handover_archive, inspect_handover_archive

    # 1. Create a rich project with full ancillary data
    proj = Project(
        db_session=db_session,
        name="Original_Project",
        description="Original project description",
    )
    depths = np.linspace(2500.0, 2510.0, 11)
    df = pd.DataFrame(
        {
            "WELL_NAME": "WELL-ALPHA",
            "DEPTH": depths,
            "GR": np.linspace(40.0, 90.0, 11),
            "RHOB": np.linspace(2.2, 2.5, 11),
            "NPHI": np.linspace(0.25, 0.15, 11),
            "PHIT": np.linspace(0.22, 0.12, 11),
            "SWT": np.linspace(0.20, 0.85, 11),
        }
    )
    proj.read_dataframe(df)
    proj.update_ancillary_data(
        {
            "WELL-ALPHA": {
                "formation_tops": [
                    {"name": "Top_A", "depth": 2500.0},
                    {"name": "Top_B", "depth": 2505.0},
                ],
                "fluid_contacts": [
                    {
                        "name": "Top_A - OWC",
                        "depth": 2506.5,
                        "zone": "Top_A",
                        "contact_type": "OWC",
                        "fault_block": "Block-1",
                        "source": "FPT",
                        "remarks": "Primary contact",
                    },
                ],
                "perforations": [
                    {
                        "name": "PERF-A1",
                        "top": 2501.0,
                        "bottom": 2504.0,
                        "description": "Main pay perf",
                    },
                ],
                "hole_sections": [
                    {
                        "name": '8.5" Production',
                        "top": 2495.0,
                        "bottom": 2515.0,
                        "bit_size": 8.5,
                        "mud_type": "WBM",
                        "mud_weight": 10.5,
                        "mud_salinity": 32000.0,
                        "rmf": 0.15,
                        "rmf_temp": 24.0,
                    },
                ],
                "well_surveys": [
                    {"md": 2500.0, "inc": 0.0, "azim": 0.0},
                    {"md": 2510.0, "inc": 2.5, "azim": 90.0},
                ],
                "pressure_tests": [
                    {
                        "depth": 2502.0,
                        "pressure": 3500.0,
                        "pressure_uom": "psi",
                        "temperature": 95.0,
                        "temperature_uom": "degF",
                        "tvdss": 2448.0,
                        "fluid_type": "OIL",
                        "test_quality": "VALID",
                    },
                    {
                        "depth": 2508.0,
                        "pressure": 3510.0,
                        "pressure_uom": "psi",
                        "fluid_type": "WATER",
                        "test_quality": "VALID",
                    },
                ],
                "core_data": [
                    {
                        "sample_name": "CORE-1",
                        "depth": 2503.0,
                        "measurements": [
                            {"property_name": "CPORE", "value": 0.21, "unit": "v/v"},
                            {"property_name": "CPERM", "value": 150.0, "unit": "mD"},
                            {
                                "property_name": "CGRAIN_DENSITY",
                                "value": 2.65,
                                "unit": "g/cc",
                            },
                            {"property_name": "QV", "value": 0.18, "unit": "meq/mL"},
                        ],
                        "relperm_data": [
                            {"saturation": 0.25, "kr": 0.0, "phase": "water"},
                            {"saturation": 0.25, "kr": 0.82, "phase": "oil"},
                            {"saturation": 0.75, "kr": 0.38, "phase": "water"},
                            {"saturation": 0.75, "kr": 0.0, "phase": "oil"},
                        ],
                        "pc_data": [
                            {
                                "saturation": 0.90,
                                "pressure": 1.8,
                                "experiment_type": "micp",
                                "cycle": "drainage",
                            },
                            {
                                "saturation": 0.28,
                                "pressure": 38.0,
                                "experiment_type": "micp",
                                "cycle": "drainage",
                            },
                        ],
                    },
                ],
            }
        }
    )
    proj._orm_project.config_data = {"shf": {"fwl": 2506.5}}
    db_session.commit()

    # 2. Export handover package
    zip_path = tmp_path / "Exported_Handover.zip"
    proj.export_handover_package(output_zip_path=str(zip_path))
    assert zip_path.exists()

    with open(zip_path, "rb") as f:
        zip_bytes = f.read()

    # 3. Test inspect_handover_archive
    preview = inspect_handover_archive(zip_bytes)
    assert preview["project_name"] == "Original_Project"
    assert preview["wells_count"] == 1
    assert preview["well_names"] == ["WELL-ALPHA"]
    assert preview["inventory_counts"]["formation_tops"] == 2
    assert preview["inventory_counts"]["fluid_contacts"] == 1
    assert preview["inventory_counts"]["perforations"] == 1
    assert preview["inventory_counts"]["hole_sections"] == 1
    assert preview["inventory_counts"]["well_surveys"] == 2
    assert preview["inventory_counts"]["pressure_tests"] == 2
    assert preview["inventory_counts"]["core_rca_samples"] == 1
    assert preview["inventory_counts"]["scal_pc_points"] == 2
    assert preview["inventory_counts"]["scal_relperm_points"] == 2
    assert preview["has_hole_sections"] is True
    assert preview["has_scal"] is True

    # 4. Test import_handover_archive into a new project
    res = import_handover_archive(
        db_session, zip_bytes, target_project_name="Rehydrated_Project"
    )
    assert res["success"] is True
    assert res["wells_imported"] == 1
    assert res["project_name"] == "Rehydrated_Project"

    # 5. Verify rehydrated database entities
    imported_proj = Project.load(db_session, project_id=res["project_id"])
    assert "WELL-ALPHA" in imported_proj.get_well_names()

    rehydrated_well = imported_proj.get_well("WELL-ALPHA")
    assert rehydrated_well.name == "WELL-ALPHA"

    # Check curve data
    w_data = imported_proj.get_well_data("WELL-ALPHA")
    assert not w_data.empty
    assert "DEPTH" in w_data.columns
    assert "PHIT" in w_data.columns
    assert "SWT" in w_data.columns
    assert len(w_data) == 11

    # Check tops
    tops = rehydrated_well.get_formation_tops()
    assert len(tops) == 2
    assert set(tops["name"]) == {"Top_A", "Top_B"}

    # Check contacts (including extended lineage columns)
    contacts = rehydrated_well.get_fluid_contacts()
    assert len(contacts) == 1
    assert contacts.iloc[0]["depth"] == pytest.approx(2506.5)
    assert contacts.iloc[0]["zone"] == "Top_A"
    assert contacts.iloc[0]["contact_type"] == "OWC"
    assert contacts.iloc[0]["fault_block"] == "Block-1"
    assert contacts.iloc[0]["source"] == "FPT"
    assert contacts.iloc[0]["remarks"] == "Primary contact"

    # Check perforations & hole sections
    perfs = rehydrated_well.get_perforations()
    assert len(perfs) == 1
    assert perfs.iloc[0]["name"] == "PERF-A1"
    assert perfs.iloc[0]["top"] == pytest.approx(2501.0)
    assert perfs.iloc[0]["bottom"] == pytest.approx(2504.0)

    hole_secs = rehydrated_well.get_hole_sections()
    assert len(hole_secs) == 1
    assert hole_secs.iloc[0]["name"] == '8.5" Production'
    assert hole_secs.iloc[0]["top"] == pytest.approx(2495.0)
    assert hole_secs.iloc[0]["bottom"] == pytest.approx(2515.0)
    assert hole_secs.iloc[0]["bit_size"] == pytest.approx(8.5)
    assert hole_secs.iloc[0]["mud_type"] == "WBM"
    assert hole_secs.iloc[0]["mud_weight"] == pytest.approx(10.5)
    assert hole_secs.iloc[0]["mud_salinity"] == pytest.approx(32000.0)
    assert hole_secs.iloc[0]["rmf"] == pytest.approx(0.15)
    assert hole_secs.iloc[0]["rmf_temp"] == pytest.approx(24.0)

    # Check surveys
    surveys = rehydrated_well.get_well_surveys()
    assert len(surveys) == 2

    # Check pressure tests (including temperature_uom & tvdss override)
    p_tests = rehydrated_well.get_pressure_tests()
    assert len(p_tests) == 2
    assert p_tests.iloc[0]["temperature_uom"] == "degF"
    assert p_tests.iloc[0]["tvdss"] == pytest.approx(2448.0)

    # Check core samples, extended measurements, SCAL Pc & RelPerm
    core = rehydrated_well.get_core_data()
    assert "CORE-1" in core
    meas_df = core["CORE-1"]["measurements"]
    meas_props = {row["property"]: row["value"] for _, row in meas_df.iterrows()}
    assert meas_props["CGRAIN_DENSITY"] == pytest.approx(2.65)
    assert meas_props["QV"] == pytest.approx(0.18)

    scal_pc = rehydrated_well.get_scal_pc_data()
    assert len(scal_pc) == 2
    assert scal_pc[0]["pc"] == pytest.approx(1.8)

    relperm_df = core["CORE-1"]["relperm"]
    assert len(relperm_df) == 2
    assert "kr_oil" in relperm_df.columns
    assert "kr_water" in relperm_df.columns

    # Check project config data restored
    assert imported_proj._orm_project.config_data.get("shf", {}).get(
        "fwl"
    ) == pytest.approx(2506.5)


def test_handover_import_persists_in_list_projects_for_non_admin_and_preserves_well_config(
    db_session, tmp_path, monkeypatch
):

    from fastapi import Response
    from starlette.datastructures import Headers

    from quick_pp.app.backend.services import database as db_service
    from quick_pp.app.backend.utils import db as db_utils
    from quick_pp.database import models as db_models

    # 1. Verify PostgreSQL URLs never silently split-brain to local SQLite unless explicitly opted in
    monkeypatch.delenv("QPP_ALLOW_SQLITE_FALLBACK", raising=False)
    assert (
        db_utils._allow_sqlite_fallback(
            "postgresql+psycopg2://user:pw@postgres:5432/quick_pp"
        )
        is False
    )
    assert db_utils._allow_sqlite_fallback("sqlite:///./data/quick_pp.db") is True
    monkeypatch.setenv("QPP_ALLOW_SQLITE_FALLBACK", "true")
    assert (
        db_utils._allow_sqlite_fallback(
            "postgresql+psycopg2://user:pw@postgres:5432/quick_pp"
        )
        is True
    )
    monkeypatch.delenv("QPP_ALLOW_SQLITE_FALLBACK", raising=False)

    # 2. Build a handover package whose well has custom CPI parameters AND datum headers
    source_proj = Project(
        db_session=db_session, name="Guillemot_Source", description="Source pkg"
    )
    source_proj.read_dataframe(
        pd.DataFrame(
            {
                "WELL_NAME": ["G-1069", "G-1069", "G-1069"],
                "DEPTH": [2100.0, 2100.5, 2101.0],
                "GR": [35.0, 55.0, 85.0],
                "PHIT": [0.24, 0.19, 0.11],
                "SWT": [0.22, 0.40, 0.85],
            }
        )
    )
    src_well = source_proj.get_well("G-1069")
    src_well.header_data = {"kb_elev": 42.5, "field": "Guillemot", "well_num": 1069}
    src_well._config_instance.update(
        {
            "sw_m": 1.85,
            "sw_n": 2.15,
            "module_params": {"saturation": {"rw": 0.035}},
        }
    )
    src_well.save()
    db_session.commit()

    zip_path = tmp_path / "Guillemot_Handover.zip"
    source_proj.export_handover_package(output_zip_path=str(zip_path))
    zip_bytes = zip_path.read_bytes()

    # Create a non-admin user and an existing unowned project ("Legacy_Guillemot" with created_by=None)
    user = db_models.User(
        username="petro_user",
        email="petro@example.com",
        hashed_password="x",
        role="user",
        status="CONFIRMED",
        is_active=True,
    )
    db_session.add(user)
    unowned_proj = db_models.Project(
        name="Legacy_Guillemot", description="Legacy", created_by=None
    )
    db_session.add(unowned_proj)
    db_session.commit()

    class DummyCtx:
        def __enter__(self):
            return db_session

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(db_service, "get_db", lambda: DummyCtx())
    monkeypatch.setattr(
        db_service,
        "get_current_user_optional",
        lambda _req: {
            "user_id": user.user_id,
            "username": "petro_user",
            "role": "user",
        },
    )

    class DummyUploadFile:
        def __init__(self, filename, data):
            self.filename = filename
            self.file = io.BytesIO(data)

    class DummyReq:
        headers = Headers({})
        cookies = {}

    # Before import, non-admin user cannot see Legacy_Guillemot in list_projects
    resp = Response()
    initial_projects = db_service.list_projects(DummyReq(), resp)
    assert resp.headers.get("Cache-Control") == "no-store, no-cache, must-revalidate"
    assert [p["name"] for p in initial_projects] == []

    # Case-insensitive duplicate inspection & collision-free suggested_name
    dup_preview = db_service.inspect_handover_package_endpoint(
        file=DummyUploadFile("pkg.zip", zip_bytes)
    )
    assert dup_preview["is_duplicate_name"] is True
    assert dup_preview["suggested_name"] == "Guillemot_Source_Imported"

    # Import 1: into a brand-new project name for non-admin user
    res_new = db_service.commit_handover_package_endpoint(
        request=DummyReq(),
        file=DummyUploadFile("pkg.zip", zip_bytes),
        project_name="Guillemot_New",
        project_id=None,
        overwrite_existing=True,
    )
    assert res_new["success"] is True
    assert res_new["counts"]["wells"] == 1

    # Import 2: merge into existing unowned project (case-insensitive match) for non-admin user
    res_existing = db_service.commit_handover_package_endpoint(
        request=DummyReq(),
        file=DummyUploadFile("pkg.zip", zip_bytes),
        project_name="legacy_guillemot",
        project_id=None,
        overwrite_existing=True,
    )
    assert res_existing["success"] is True
    assert res_existing["project_id"] == unowned_proj.project_id

    # Both newly created AND merged projects must persist in list_projects for the non-admin user!
    after_projects = db_service.list_projects(DummyReq(), Response())
    listed_names = {p["name"] for p in after_projects}
    assert "Guillemot_New" in listed_names
    assert "Legacy_Guillemot" in listed_names

    # Verify well CPI config_data (including nested module_params) survived Step 3 header save
    reloaded_proj = Project.load(db_session, project_id=res_new["project_id"])
    reloaded_well = reloaded_proj.get_well("G-1069")
    assert reloaded_well._orm_well.config_data["sw_m"] == pytest.approx(1.85)
    assert reloaded_well._orm_well.config_data["module_params"]["saturation"][
        "rw"
    ] == pytest.approx(0.035)
    # Verify header values are JSON-serializable Python scalars (no raw numpy scalars)
    json.dumps(reloaded_well.header_data)


def test_complete_schema_roundtrip_handover_preserves_all_domain_fields(
    db_session, tmp_path
):
    """Validate lossless round-trip export -> inspect -> import for every petrophysical
    domain table and column, including DST/well-test perforation attributes, extended
    hole sections, mud gas peaks, fluid contact TVDSS overrides, manual MDT QC provenance,
    core drying_method, multi-fluid-system SCAL relperm + method, SCAL relperm conditions,
    project fluid systems & electrical zones, and curve-less ancillary-only wells.
    """
    from quick_pp.database.models import PERFORATION_TEST_COLUMNS
    from quick_pp.database.objects import Well as WellObj
    from quick_pp.handover import import_handover_archive, inspect_handover_archive

    proj = Project(
        db_session=db_session,
        name="Full_Schema_RoundTrip",
        description="Complete schema parity verification",
    )
    proj._orm_project.config_data = {
        "shf": {"fwl_depth": 2850.5, "ift": 28.0},
        "deliverables": {"unit_system": "METRIC", "poro_sat_basis": "total"},
    }
    proj.add_fluid_systems(
        [
            {
                "name": "Hydrostatic_A",
                "formation_water_salinity_ppm": 35000.0,
                "rw_ref": 0.145,
                "rw_ref_temp_c": 25.0,
                "salinity_source": "produced_water",
                "oil_api": 34.5,
                "gor_scf_stb": 620.0,
                "gas_sg": 0.72,
            }
        ],
        replace=True,
    )
    proj.add_electrical_zones(
        [
            {
                "zone_name": "Upper_Sand",
                "a": 1.0,
                "m_mode": "linear_phi",
                "m": 1.92,
                "m_slope": -0.45,
                "m_intercept": 2.05,
                "n": 2.12,
                "m_source": "SCAL_FF",
                "n_source": "SCAL_RI",
                "exponent_basis": "total",
                "wettability": "mixed_wet",
                "net_stress_psi": 3200.0,
                "remarks": "Overburden core plug regression",
            }
        ],
        replace=True,
    )

    depths = np.linspace(2800.0, 2810.0, 11)
    proj.read_dataframe(
        pd.DataFrame(
            {
                "WELL_NAME": "WELL-FULL-1",
                "DEPTH": depths,
                "GR": np.linspace(35.0, 88.0, 11),
                "RHOB": np.linspace(2.22, 2.52, 11),
                "NPHI": np.linspace(0.24, 0.14, 11),
                "RT": np.linspace(40.0, 2.5, 11),
                "PHIT": np.linspace(0.23, 0.11, 11),
                "SWT": np.linspace(0.18, 0.88, 11),
                "PERM": np.logspace(2.4, -0.2, 11),
            }
        )
    )
    w1 = proj.get_well("WELL-FULL-1")
    w1.header_data = {
        "kb_elev": 48.5,
        "df_elev": 48.5,
        "gl_elev": 12.0,
        "water_depth": 110.0,
        "field": "North_Star",
        "company": "Acme_Energy",
        "crs": "EPSG:32631",
    }
    w1.update_config({"sw_m": 1.92, "sw_n": 2.12, "sw_water_salinity": 35000})
    w1.save()

    w1.add_formation_tops(
        [
            {
                "name": "Upper_Sand",
                "depth": 2800.0,
                "fault_block": "FB-West",
                "pressure_system": "Hydrostatic_A",
            },
            {
                "name": "Lower_Shale",
                "depth": 2807.0,
                "fault_block": "FB-West",
                "pressure_system": "Hydrostatic_A",
            },
        ],
        replace=True,
    )
    w1.add_fluid_contacts(
        [
            {
                "name": "Upper_Sand - OWC",
                "depth": 2805.5,
                "tvdss": 2756.25,
                "zone": "Upper_Sand",
                "contact_type": "OWC",
                "fault_block": "FB-West",
                "source": "MDT Gradient",
                "remarks": "Explicit TVDSS override from pressure intersection",
            }
        ],
        replace=True,
    )
    dst_perf_input = {
        "name": "DST-1",
        "top": 2801.0,
        "bottom": 2804.5,
        "description": "Main oil pay DST",
        "test_type": "DST",
        "test_date": "2025-04-18",
        "test_quality": "GOOD",
        "fluid_type": "OIL",
        "q_oil": 2450.5,
        "q_gas": 1520.0,
        "q_water": 35.2,
        "pwf": 3120.4,
        "p_avg": 3890.8,
        "viscosity": 0.65,
        "fvf": 1.28,
        "rw": 0.108,
        "re": 350.0,
        "skin": -1.4,
        "kh_reported": 1850.0,
        "k_reported": 528.57,
        "h_reported": 3.5,
    }
    plain_perf_input = {
        "name": "PERF-2",
        "top": 2805.0,
        "bottom": 2806.0,
        "description": "Completion perf without DST",
    }
    w1.add_perforations([dst_perf_input, plain_perf_input], replace=True)

    w1.add_hole_sections(
        [
            {
                "name": '8.5" Reservoir',
                "top": 2780.0,
                "bottom": 2820.0,
                "bit_size": 8.5,
                "mud_type": "OBM",
                "mud_weight": 11.6,
                "mud_salinity": 180000.0,
                "rmf": 0.12,
                "rmf_temp": 25.0,
                "bht": 104.5,
                "bht_depth": 2815.0,
                "rm": 0.16,
                "rm_temp": 24.0,
                "rmc": 0.24,
                "rmc_temp": 24.5,
                "filtrate_density": 0.82,
                "kcl_pct": 5.5,
                "barite": True,
            }
        ],
        replace=True,
    )
    w1.add_mud_gas_peaks(
        [
            {
                "name": "Show-1",
                "depth": 2802.0,
                "depth_bottom": 2803.5,
                "tgas": 145.0,
                "c1": 82000.0,
                "c2": 11500.0,
                "c3": 4200.0,
                "ic4": 900.0,
                "nc4": 1200.0,
                "c4": 2100.0,
                "ic5": 350.0,
                "nc5": 410.0,
                "c5": 760.0,
                "remarks": "Strong oil show with fluorescence",
            }
        ],
        replace=True,
    )
    w1.add_well_surveys(
        [
            {"md": 2800.0, "inc": 0.0, "azim": 0.0},
            {"md": 2810.0, "inc": 4.0, "azim": 135.0},
        ],
        replace=True,
    )
    w1.add_pressure_tests(
        [
            {
                "depth": 2802.5,
                "pressure": 3890.0,
                "pressure_uom": "psi",
                "mobility": 45.2,
                "permeability": 32.1,
                "temperature": 102.0,
                "temperature_uom": "degC",
                "remarks": "Tight mobility initially, stabilized late",
                "tvdss": 2753.8,
                "fluid_type": "OIL",
                "test_quality": "VALID",
                "zone": "Upper_Sand",
                "qc_source": "manual",
                "qc_reason": "Reviewed: late-time buildup stabilized",
            }
        ],
        replace=True,
    )
    w1.add_core_sample_with_measurements(
        sample_name="PLUG-A1",
        depth=2803.0,
        facies="Clean_Channel_Sand",
        drying_method="humidity_oven",
        description="Medium-grained quartz arenite",
        remark="Preserved plug",
        measurements=[
            {"property_name": "CPORE", "value": 0.225, "unit": "v/v"},
            {"property_name": "CPERM", "value": 310.0, "unit": "mD"},
            {"property_name": "RAW_DEPTH", "value": 2801.8, "unit": "ft"},
        ],
        pc_data=[
            {
                "saturation": 0.90,
                "pressure": 1.5,
                "experiment_type": "porous_plate",
                "cycle": "drainage",
            },
            {
                "saturation": 0.22,
                "pressure": 65.0,
                "experiment_type": "porous_plate",
                "cycle": "drainage",
            },
        ],
        relperm_data=[
            {
                "fluid_system": "water_oil",
                "saturation": 0.22,
                "kr": 0.0,
                "phase": "water",
                "process": "imbibition",
                "method": "steady_state",
            },
            {
                "fluid_system": "water_oil",
                "saturation": 0.22,
                "kr": 0.88,
                "phase": "oil",
                "process": "imbibition",
                "method": "steady_state",
            },
            {
                "fluid_system": "gas_oil",
                "saturation": 0.15,
                "kr": 0.05,
                "phase": "gas",
                "process": "drainage",
                "method": "unsteady_state",
            },
            {
                "fluid_system": "gas_oil",
                "saturation": 0.15,
                "kr": 0.62,
                "phase": "oil",
                "process": "drainage",
                "method": "unsteady_state",
            },
            {
                "fluid_system": "gas_water",
                "saturation": 0.35,
                "kr": 0.12,
                "phase": "water",
                "process": "drainage",
                "method": "centrifuge",
            },
            {
                "fluid_system": "gas_water",
                "saturation": 0.35,
                "kr": 0.44,
                "phase": "gas",
                "process": "drainage",
                "method": "centrifuge",
            },
        ],
    )
    w1.replace_relperm_conditions(
        [
            {
                "sample_name": "PLUG-A1",
                "depth": 2803.0,
                "fluid_system": "water_oil",
                "base_perm_md": 285.0,
                "base_perm_type": "ko_swc",
                "mu_w_cp": 0.42,
                "mu_o_cp": 1.15,
                "mu_g_cp": 0.021,
                "swc_test": 0.22,
                "temperature_c": 95.0,
                "net_stress_psi": 3200.0,
                "amott_index": 0.35,
                "usbm_index": 0.28,
                "wettability": "mixed_wet",
                "remarks": "Native-state reservoir temperature flood",
            }
        ]
    )

    # Add a second well with NO continuous curves (ancillary-only well)
    w2 = WellObj(
        db_session,
        project_id=proj.project_id,
        name="WELL-ANC-ONLY",
        uwi="UWI-ANC-002",
        depth_uom="m",
        header_data={"kb_elev": 30.0, "field": "North_Star"},
    )
    w2.add_formation_tops([{"name": "Upper_Sand", "depth": 2810.0}], replace=True)
    w2.add_perforations(
        [
            {
                "name": "DST-ANC-1",
                "top": 2812.0,
                "bottom": 2816.0,
                "test_type": "DST",
                "fluid_type": "GAS",
                "q_gas": 9800.0,
                "kh_reported": 420.0,
            }
        ],
        replace=True,
    )
    db_session.commit()

    # Export -> Inspect -> Re-import into a brand-new project
    zip_path = tmp_path / "Full_Schema_Handover.zip"
    proj.export_handover_package(output_zip_path=str(zip_path))
    zip_bytes = zip_path.read_bytes()

    preview = inspect_handover_archive(zip_bytes)
    assert set(preview["well_names"]) == {"WELL-FULL-1", "WELL-ANC-ONLY"}
    assert preview["inventory_counts"]["perforations"] == 3
    assert preview["inventory_counts"]["mud_gas_peaks"] == 1
    assert preview["inventory_counts"]["scal_relperm_conditions"] == 1
    assert preview["inventory_counts"]["fluid_systems"] == 1
    assert preview["inventory_counts"]["electrical_zones"] == 1
    assert preview["has_mud_gas_peaks"] is True
    assert preview["has_fluid_systems"] is True
    assert preview["has_electrical_zones"] is True

    imp_res = import_handover_archive(
        db_session, zip_bytes, target_project_name="Full_Schema_Rehydrated"
    )
    assert imp_res["success"] is True
    assert imp_res["warnings"] == []
    assert set(imp_res["well_names"]) == {"WELL-FULL-1", "WELL-ANC-ONLY"}
    assert imp_res["counts"]["mud_gas_peaks"] == 1
    assert imp_res["counts"]["scal_relperm_conditions"] == 1
    assert imp_res["counts"]["fluid_systems"] == 1
    assert imp_res["counts"]["electrical_zones"] == 1

    imp_proj = Project.load(db_session, project_id=imp_res["project_id"])
    iw1 = imp_proj.get_well("WELL-FULL-1")
    iw2 = imp_proj.get_well("WELL-ANC-ONLY")

    # 1. Project fluid systems & electrical zones
    fs_df = imp_proj.get_fluid_systems(include_tops_systems=False)
    assert len(fs_df) == 1
    assert fs_df.iloc[0]["name"] == "Hydrostatic_A"
    assert fs_df.iloc[0]["formation_water_salinity_ppm"] == pytest.approx(35000.0)
    assert fs_df.iloc[0]["rw_ref"] == pytest.approx(0.145)
    assert fs_df.iloc[0]["salinity_source"] == "produced_water"
    assert fs_df.iloc[0]["oil_api"] == pytest.approx(34.5)
    assert fs_df.iloc[0]["gor_scf_stb"] == pytest.approx(620.0)
    assert fs_df.iloc[0]["gas_sg"] == pytest.approx(0.72)

    ez_df = imp_proj.get_electrical_zones(include_tops_zones=False)
    assert len(ez_df) == 1
    assert ez_df.iloc[0]["zone_name"] == "Upper_Sand"
    assert ez_df.iloc[0]["m_mode"] == "linear_phi"
    assert ez_df.iloc[0]["m_slope"] == pytest.approx(-0.45)
    assert ez_df.iloc[0]["m_intercept"] == pytest.approx(2.05)
    assert ez_df.iloc[0]["net_stress_psi"] == pytest.approx(3200.0)
    assert ez_df.iloc[0]["remarks"] == "Overburden core plug regression"

    # 2. Formation tops with fault_block & pressure_system
    tops_df = iw1.get_formation_tops()
    assert len(tops_df) == 2
    assert tops_df.iloc[0]["fault_block"] == "FB-West"
    assert tops_df.iloc[0]["pressure_system"] == "Hydrostatic_A"

    # 3. Fluid contacts with explicit TVDSS override
    contacts_df = iw1.get_fluid_contacts()
    assert len(contacts_df) == 1
    assert contacts_df.iloc[0]["tvdss"] == pytest.approx(2756.25)
    assert contacts_df.iloc[0]["fault_block"] == "FB-West"

    # 4. Perforations + ALL 17 DST / well-test columns
    perfs_df = iw1.get_perforations()
    assert len(perfs_df) == 2
    dst_row = perfs_df.loc[perfs_df["name"] == "DST-1"].iloc[0]
    for col_name, _col_def, is_text in PERFORATION_TEST_COLUMNS:
        expected = dst_perf_input[col_name]
        if is_text:
            assert dst_row[col_name] == expected, f"Mismatch on {col_name}"
        else:
            assert dst_row[col_name] == pytest.approx(expected), (
                f"Mismatch on {col_name}"
            )
    plain_row = perfs_df.loc[perfs_df["name"] == "PERF-2"].iloc[0]
    assert plain_row["test_type"] is None
    assert plain_row["kh_reported"] is None

    # 5. Hole sections + ALL 9 extended mud/temperature columns
    hs_df = iw1.get_hole_sections()
    assert len(hs_df) == 1
    hs0 = hs_df.iloc[0]
    assert hs0["bht"] == pytest.approx(104.5)
    assert hs0["bht_depth"] == pytest.approx(2815.0)
    assert hs0["rm"] == pytest.approx(0.16)
    assert hs0["rm_temp"] == pytest.approx(24.0)
    assert hs0["rmc"] == pytest.approx(0.24)
    assert hs0["rmc_temp"] == pytest.approx(24.5)
    assert hs0["filtrate_density"] == pytest.approx(0.82)
    assert hs0["kcl_pct"] == pytest.approx(5.5)
    assert bool(hs0["barite"]) is True

    # 6. Mud gas peaks (all 14 fields)
    mg_df = iw1.get_mud_gas_peaks()
    assert len(mg_df) == 1
    mg0 = mg_df.iloc[0]
    assert mg0["name"] == "Show-1"
    assert mg0["depth"] == pytest.approx(2802.0)
    assert mg0["depth_bottom"] == pytest.approx(2803.5)
    assert mg0["tgas"] == pytest.approx(145.0)
    assert mg0["c1"] == pytest.approx(82000.0)
    assert mg0["c2"] == pytest.approx(11500.0)
    assert mg0["c3"] == pytest.approx(4200.0)
    assert mg0["ic4"] == pytest.approx(900.0)
    assert mg0["nc4"] == pytest.approx(1200.0)
    assert mg0["c4"] == pytest.approx(2100.0)
    assert mg0["ic5"] == pytest.approx(350.0)
    assert mg0["nc5"] == pytest.approx(410.0)
    assert mg0["c5"] == pytest.approx(760.0)
    assert mg0["remarks"] == "Strong oil show with fluorescence"

    # 7. Pressure tests with manual QC provenance preserved (not reverted to TIGHT!)
    pt_df = iw1.get_pressure_tests()
    assert len(pt_df) == 1
    pt0 = pt_df.iloc[0]
    assert pt0["test_quality"] == "VALID"
    assert pt0["qc_source"] == "manual"
    assert pt0["qc_reason"] == "Reviewed: late-time buildup stabilized"
    assert pt0["tvdss"] == pytest.approx(2753.8)
    assert pt0["mobility"] == pytest.approx(45.2)
    assert pt0["permeability"] == pytest.approx(32.1)

    # 8. Core sample facies, drying_method & custom measurement unit
    core = iw1.get_core_data()
    assert "PLUG-A1" in core
    assert core["PLUG-A1"]["facies"] == "Clean_Channel_Sand"
    assert core["PLUG-A1"]["drying_method"] == "humidity_oven"
    assert core["PLUG-A1"]["description"] == "Medium-grained quartz arenite"
    assert core["PLUG-A1"]["remark"] == "Preserved plug"
    meas_units = {
        r["property"]: r["unit"] for _, r in core["PLUG-A1"]["measurements"].iterrows()
    }
    assert meas_units["RAW_DEPTH"] == "ft"

    # 9. SCAL RelPerm across all 3 fluid systems, process & method
    rp_rows = iw1.get_scal_relperm_data()
    rp_by_fs = {r["fluid_system"]: r for r in rp_rows}
    assert set(rp_by_fs.keys()) == {"water_oil", "gas_oil", "gas_water"}
    assert rp_by_fs["water_oil"]["process"] == "imbibition"
    assert rp_by_fs["water_oil"]["method"] == "steady_state"
    assert rp_by_fs["water_oil"]["kro"] == pytest.approx(0.88)
    assert rp_by_fs["gas_oil"]["process"] == "drainage"
    assert rp_by_fs["gas_oil"]["method"] == "unsteady_state"
    assert rp_by_fs["gas_oil"]["krog"] == pytest.approx(0.62)
    assert rp_by_fs["gas_oil"]["krg"] == pytest.approx(0.05)
    assert rp_by_fs["gas_water"]["method"] == "centrifuge"
    assert rp_by_fs["gas_water"]["krw"] == pytest.approx(0.12)
    assert rp_by_fs["gas_water"]["krg"] == pytest.approx(0.44)

    # 10. SCAL RelPerm Conditions (all 13 fields)
    conds = iw1.get_relperm_conditions()
    assert len(conds) == 1
    c0 = conds[0]
    assert c0["sample_name"] == "PLUG-A1"
    assert c0["fluid_system"] == "water_oil"
    assert c0["base_perm_md"] == pytest.approx(285.0)
    assert c0["base_perm_type"] == "ko_swc"
    assert c0["mu_w_cp"] == pytest.approx(0.42)
    assert c0["mu_o_cp"] == pytest.approx(1.15)
    assert c0["mu_g_cp"] == pytest.approx(0.021)
    assert c0["swc_test"] == pytest.approx(0.22)
    assert c0["temperature_c"] == pytest.approx(95.0)
    assert c0["net_stress_psi"] == pytest.approx(3200.0)
    assert c0["amott_index"] == pytest.approx(0.35)
    assert c0["usbm_index"] == pytest.approx(0.28)
    assert c0["wettability"] == "mixed_wet"
    assert c0["remarks"] == "Native-state reservoir temperature flood"

    # 11. Ancillary-only well without LAS curves survived round-trip with DST perf
    assert iw2.uwi == "UWI-ANC-002"
    assert len(iw2.get_formation_tops()) == 1
    w2_perfs = iw2.get_perforations()
    assert len(w2_perfs) == 1
    assert w2_perfs.iloc[0]["name"] == "DST-ANC-1"
    assert w2_perfs.iloc[0]["test_type"] == "DST"
    assert w2_perfs.iloc[0]["fluid_type"] == "GAS"
    assert w2_perfs.iloc[0]["q_gas"] == pytest.approx(9800.0)
    assert w2_perfs.iloc[0]["kh_reported"] == pytest.approx(420.0)


def test_handover_roundtrip_preserves_well_names_with_spaces_slashes_module_params_and_provenance(
    tmp_path,
):
    """Verify well names containing spaces/slashes keep their canonical name (no duplicate
    empty well), preserve nested `module_params.saturation` (non-Archie), and round-trip
    `CalcRun` + `ParameterSet` provenance ledgers including zonal/system parameters."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from quick_pp.app.backend.services.electrical_zones import (
        build_electrical_provenance_params,
    )
    from quick_pp.app.backend.services.fluid_systems import (
        build_fluid_salinity_provenance_params,
    )
    from quick_pp.database import models as db_models
    from quick_pp.database.models import Base
    from quick_pp.database.objects import Project, Well
    from quick_pp.handover import (
        build_handover_archive_bytes,
        collect_well_handover_dict,
        import_handover_archive,
    )

    src_engine = create_engine(f"sqlite:///{tmp_path / 'handover_prov.sqlite'}")
    Base.metadata.create_all(src_engine)
    SrcSession = sessionmaker(bind=src_engine)

    canonical_well = "15/9-19 A"
    sat_module_params = {
        "saturation": {
            "well": {
                "label": "Whole well",
                "saved_at": "2026-06-01T00:00:00Z",
                "selection": {"zones": [], "minDepth": None, "maxDepth": None},
                "params": {
                    "method": "waxman_smits",
                    "a": 1.0,
                    "m": 1.92,
                    "n": 2.05,
                    "waterSalinity": 42000,
                    "useFluidSystems": True,
                    "useZoneElectrical": True,
                },
            },
            "zones:Upper_Sand": {
                "label": "Upper_Sand",
                "saved_at": "2026-06-01T01:00:00Z",
                "selection": {
                    "zones": ["Upper_Sand"],
                    "minDepth": None,
                    "maxDepth": None,
                },
                "params": {"method": "dual_water", "m": 1.85, "n": 1.95},
            },
        }
    }

    zonal_elec_params = build_electrical_provenance_params(
        {
            "rows": 4,
            "total_rows": 5,
            "fallback_rows": 1,
            "fallback_mode": "constant",
            "fallback_m_mode": "constant",
            "zones": {
                "Upper_Sand": {"a": 1.0, "m_p50": 1.85, "n": 1.95, "rows": 2},
                "Lower_Sand": {"a": 1.0, "m_p50": 2.08, "n": 2.15, "rows": 2},
            },
        },
        a_values=[1.0, 1.0, 1.0, 1.0, 1.0],
        m_values=[1.85, 1.85, 2.08, 2.08, 2.0],
        n_values=[1.95, 1.95, 2.15, 2.15, 2.0],
        default_a=1.0,
        default_m=2.0,
        default_n=2.0,
    )
    zonal_sal_params = build_fluid_salinity_provenance_params(
        {
            "rows": 4,
            "total_rows": 5,
            "propagated_rows": 0,
            "fallback_rows": 1,
            "fallback_mode": "default",
            "systems": {
                "Shallow_Aquifer": {"value": 18000.0, "rw_p50": 0.145, "rows": 2},
                "Deep_HPHT": {"value": 95000.0, "rw_p50": 0.032, "rows": 2},
            },
        },
        rw_values=[0.145, 0.145, 0.032, 0.032, 0.08],
        salinity_ppm=42000.0,
        default_salinity=35000.0,
        use_pickett_rw=False,
    )

    assert zonal_elec_params["m_p50"]["value"]["zones"] == {
        "Upper_Sand": 1.85,
        "Lower_Sand": 2.08,
    }
    assert zonal_elec_params["m_p50"]["value"]["fallback"]["rows"] == 1
    assert zonal_sal_params["water_salinity_ppm"]["value"]["systems"] == {
        "Shallow_Aquifer": 18000.0,
        "Deep_HPHT": 95000.0,
    }
    assert (
        zonal_sal_params["water_salinity_ppm"]["value"]["fallback"]["value"] == 35000.0
    )
    assert zonal_sal_params["rw_p50"]["value"]["systems"] == {
        "Shallow_Aquifer": 0.145,
        "Deep_HPHT": 0.032,
    }

    sat_params_resolved = {
        "method": {"value": "waxman_smits", "origin": "user"},
        **zonal_elec_params,
        **zonal_sal_params,
    }

    with SrcSession() as session:
        proj = Project(session, name="Source_Handover_Prov")
        proj.save()
        session.flush()

        w = Well(
            session, project_id=proj.project_id, name=canonical_well, uwi="15/9-19 A"
        )
        w.update_data(
            pd.DataFrame(
                {
                    "DEPTH": [2500.0, 2500.5, 2501.0, 2501.5, 2502.0],
                    "GR": [40.0, 42.0, 85.0, 88.0, 45.0],
                    "RT": [15.0, 20.0, 2.5, 2.0, 12.0],
                    "PHIT": [0.22, 0.21, 0.12, 0.11, 0.19],
                    "SWT": [0.25, 0.22, 0.95, 0.96, 0.35],
                }
            )
        )
        w.update_config(
            {
                "sw_model_key": "waxman_smits",
                "sw_m": 1.92,
                "sw_n": 2.05,
                "module_params": sat_module_params,
            }
        )
        w.save()
        session.flush()

        run_id = "run-sat-zonal-001"
        session.add(
            db_models.CalcRun(
                run_id=run_id,
                project_id=proj.project_id,
                well_id=w.well_id,
                triggered_by="ui",
                module="saturation",
                method="waxman_smits",
                ssot_anchor="sw-step-4-saturation",
                params_resolved=sat_params_resolved,
                output_curve_names=["SWT"],
                code_version="1.0.0",
                qc_summary={"n_valid": 5, "n_clipped": 0},
                warnings=[],
            )
        )
        session.add(
            db_models.ParameterSet(
                project_id=proj.project_id,
                well_id=w.well_id,
                module="saturation",
                version=1,
                params_json=sat_params_resolved,
                origin="user",
                triggered_by="ui",
                calc_run_id=run_id,
            )
        )
        session.commit()

        bundle = collect_well_handover_dict(w)
        proj_cfg = {
            "calc_runs": [
                {
                    "run_id": run_id,
                    "well_name": canonical_well,
                    "triggered_by": "ui",
                    "ts_utc": "2026-06-01T00:00:00+00:00",
                    "module": "saturation",
                    "method": "waxman_smits",
                    "ssot_anchor": "sw-step-4-saturation",
                    "params_resolved": sat_params_resolved,
                    "output_curve_names": ["SWT"],
                    "code_version": "1.0.0",
                    "qc_summary": {"n_valid": 5, "n_clipped": 0},
                    "warnings": [],
                }
            ],
            "parameter_sets": [
                {
                    "well_name": canonical_well,
                    "module": "saturation",
                    "version": 1,
                    "params_json": sat_params_resolved,
                    "origin": "user",
                    "triggered_by": "ui",
                    "calc_run_id": run_id,
                    "ts_utc": "2026-06-01T00:00:00+00:00",
                }
            ],
        }
        zip_bytes = build_handover_archive_bytes(
            project_name="Source_Handover_Prov",
            project_description="Handover provenance round-trip",
            wells_bundle=[bundle],
            project_config=proj_cfg,
            include_las=True,
            include_excel=False,
        )

    # Import into a completely separate database (simulating a new instance)
    dst_engine = create_engine(f"sqlite:///{tmp_path / 'handover_prov_dst.sqlite'}")
    Base.metadata.create_all(dst_engine)
    DstSession = sessionmaker(bind=dst_engine)
    with DstSession() as dst_session:
        res = import_handover_archive(
            dst_session,
            zip_bytes,
            target_project_name="Imported_New_Instance",
        )
        assert res["success"] is True
        assert res["well_names"] == [canonical_well]
        assert res["counts"]["calc_runs"] == 1
        assert res["counts"]["parameter_sets"] == 1

        dst_proj = Project.load(dst_session, project_id=res["project_id"])
        # Must NOT create a duplicate hyphenated well ('15-9-19-A')
        assert dst_proj.get_well_names() == [canonical_well]
        dst_well = dst_proj.get_well(canonical_well)
        cfg = dst_well._orm_well.config_data or {}
        assert cfg["sw_model_key"] == "waxman_smits"
        assert (
            cfg["module_params"]["saturation"]["well"]["params"]["method"]
            == "waxman_smits"
        )
        assert (
            cfg["module_params"]["saturation"]["zones:Upper_Sand"]["params"]["method"]
            == "dual_water"
        )
        # Ensure calc_runs / parameter_sets did not leak into projects.config_data
        assert "calc_runs" not in (dst_proj._orm_project.config_data or {})
        assert "parameter_sets" not in (dst_proj._orm_project.config_data or {})

        # Verify CalcRun & ParameterSet provenance survived with zonal breakdowns
        runs = (
            dst_session.query(db_models.CalcRun)
            .filter(db_models.CalcRun.well_id == dst_well.well_id)
            .all()
        )
        assert len(runs) == 1
        assert runs[0].method == "waxman_smits"
        assert runs[0].params_resolved["water_salinity_ppm"]["value"]["systems"] == {
            "Shallow_Aquifer": 18000.0,
            "Deep_HPHT": 95000.0,
        }
        assert runs[0].params_resolved["m_p50"]["value"]["zones"] == {
            "Upper_Sand": 1.85,
            "Lower_Sand": 2.08,
        }
        psets = (
            dst_session.query(db_models.ParameterSet)
            .filter(db_models.ParameterSet.well_id == dst_well.well_id)
            .all()
        )
        assert len(psets) == 1
        assert psets[0].calc_run_id == runs[0].run_id

        # Second import into a different project on the same DB must not collide on run_id
        res2 = import_handover_archive(
            dst_session,
            zip_bytes,
            target_project_name="Imported_Second_Copy",
        )
        assert res2["counts"]["calc_runs"] == 1
        assert res2["counts"]["parameter_sets"] == 1
        runs2 = (
            dst_session.query(db_models.CalcRun)
            .filter(db_models.CalcRun.project_id == res2["project_id"])
            .all()
        )
        psets2 = (
            dst_session.query(db_models.ParameterSet)
            .filter(db_models.ParameterSet.project_id == res2["project_id"])
            .all()
        )
        assert len(runs2) == 1
        assert runs2[0].run_id != runs[0].run_id
        assert len(psets2) == 1
        assert psets2[0].calc_run_id == runs2[0].run_id
