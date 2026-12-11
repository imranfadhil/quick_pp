import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.services.las_handler import (
    _inspect_single_log_file_worker,
    _parse_single_log_file_worker,
)
from quick_pp.las_handler import mnemonic_mapper, standardize_curve_units


def test_c1_disambiguates_methane_vs_caliper_by_unit():
    """C1 in ppm stays C1 (methane); C1 in inches maps to CALI when CALI is absent."""
    gas_map = mnemonic_mapper(
        ["DEPT", "C1", "C2", "C3", "IC4", "NC4"],
        curve_units={"DEPT": "m", "C1": "ppm", "C2": "ppm", "C3": "ppm"},
    )
    assert gas_map["C1"] == "C1"
    assert gas_map["C2"] == "C2"

    caliper_map = mnemonic_mapper(
        ["DEPT", "C1", "GR"],
        curve_units={"DEPT": "m", "C1": "in", "GR": "gAPI"},
    )
    assert caliper_map["C1"] == "CALI"

    # When CALI already exists, C1 in inches stays C1 (doesn't clobber CALI)
    caliper_with_cali = mnemonic_mapper(
        ["DEPT", "CALI", "C1"],
        curve_units={"DEPT": "m", "CALI": "in", "C1": "in"},
    )
    assert caliper_with_cali["CALI"] == "CALI"
    assert caliper_with_cali["C1"] == "C1"


def test_standardize_curve_units_converts_mud_gas_percent_to_ppm():
    """Verify mixed % and ppm mud-gas curves are normalized uniformly to ppm."""
    df = pd.DataFrame(
        {
            "DEPT": [2000.0, 2001.0],
            "METH": [1.5, 2.0],  # 1.5% = 15,000 ppm
            "ETH": [500.0, 600.0],  # ppm
            "PROP": [200.0, 250.0],  # ppm
            "TG": [2.0, 2.5],  # % -> 20,000 ppm
        }
    )
    out, std_units, conversions = standardize_curve_units(
        df,
        curve_units={"DEPT": "m", "METH": "%", "ETH": "ppm", "PROP": "ppm", "TG": "%"},
    )
    assert "C1" in out.columns
    assert "C2" in out.columns
    assert "C3" in out.columns
    assert "TGAS" in out.columns
    assert out["C1"].tolist() == pytest.approx([15000.0, 20000.0])
    assert out["C2"].tolist() == pytest.approx([500.0, 600.0])
    assert out["TGAS"].tolist() == pytest.approx([20000.0, 25000.0])
    assert std_units["C1"] == "ppm"
    assert "C1" in conversions


def test_csv_mud_gas_log_inspect_and_parse_with_unit_row(tmp_path):
    """Verify CSV mud-log files with a unit row inspect and parse cleanly through log import."""
    csv_path = tmp_path / "mud_gas_well_a.csv"
    csv_path.write_text(
        "WELL_NAME,MD,TG,C1,C2,C3,C4,C5\n"
        ",ft,%,%,ppm,ppm,ppm,ppm\n"
        "WELL-A,6561.68,1.2,1.0,500,200,100,50\n"
        "WELL-A,6564.96,1.5,1.2,600,250,120,60\n"
    )

    inspected = _inspect_single_log_file_worker("fid1", str(csv_path), csv_path.name)
    assert inspected["format"] == "CSV"
    assert inspected["metadata"]["well_name"] == "WELL-A"
    curves_by_raw = {c["raw_mnemonic"]: c for c in inspected["curves"]}
    assert curves_by_raw["MD"]["target_mnemonic"] == "DEPTH"
    assert curves_by_raw["MD"]["auto_conversion"] == "ft -> m"
    assert curves_by_raw["C1"]["target_mnemonic"] == "C1"
    assert curves_by_raw["C1"]["auto_conversion"] == "% -> ppm"
    assert curves_by_raw["TG"]["target_mnemonic"] == "TGAS"

    parsed = _parse_single_log_file_worker(
        {
            "file_id": "fid1",
            "file_path": str(csv_path),
            "filename": csv_path.name,
            "target_depth_uom": "m",
        }
    )
    df_out = parsed["well_data"]
    assert parsed["well_name"] == "WELL-A"
    assert np.isclose(df_out["DEPTH"].iloc[0], 2000.0, atol=1e-2)
    assert df_out["C1"].tolist() == pytest.approx([10000.0, 12000.0])
    assert df_out["TGAS"].tolist() == pytest.approx([12000.0, 15000.0])
    assert df_out["C4"].tolist() == pytest.approx([100.0, 120.0])
    assert parsed["units"]["C1"] == "ppm"


def test_csv_mud_gas_log_embedded_header_units(tmp_path):
    """Verify CSV mud-log files with embedded units like 'C1 (ppm)' work cleanly."""
    csv_path = tmp_path / "mud_gas_inline.csv"
    csv_path.write_text(
        "DEPTH (m),Methane (ppm),Ethane (ppm),Propane (ppm)\n"
        "2000.0,9500,300,100\n"
        "2001.0,9600,250,90\n"
    )
    parsed = _parse_single_log_file_worker(
        {
            "file_id": "fid2",
            "file_path": str(csv_path),
            "filename": csv_path.name,
            "target_depth_uom": "m",
        }
    )
    df_out = parsed["well_data"]
    assert {"DEPTH", "C1", "C2", "C3"}.issubset(set(df_out.columns))
    assert df_out["C1"].tolist() == pytest.approx([9500.0, 9600.0])


def test_workspace_saturation_mud_gas_returns_haworth_curves_and_warnings(
    tmp_path, monkeypatch
):
    """Verify workspace /saturation with fluid_typing_method='mud_gas' returns Haworth curves & QC warnings."""
    from contextlib import contextmanager

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from quick_pp.app.backend.services import database as db_service
    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.database.models import Base
    from quick_pp.database.objects import Project, Well

    engine = create_engine(f"sqlite:///{(tmp_path / 'mudgas_ws.db').as_posix()}")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    @contextmanager
    def test_db():
        with session_factory() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    monkeypatch.setattr(ws_service, "get_db", test_db)
    monkeypatch.setattr(db_service, "get_db", test_db)
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    monkeypatch.setattr(db_service, "is_demo_mode", lambda: False)

    with test_db() as session:
        proj = Project(session, name="MudGasWsProj")
        pid = proj.project_id
        well_obj = Well(session, project_id=pid, name="Well-MG", uwi="WELL-MG-1")
        well_obj.save()
        well_df = pd.DataFrame(
            {
                "WELL_NAME": ["Well-MG"] * 4,
                "DEPTH": [2000.0, 2001.0, 2002.0, 2003.0],
                "GR": [30.0, 30.0, 30.0, 30.0],
                "RT": [40.0, 40.0, 35.0, 2.0],
                "RHOB": [2.25, 2.25, 2.28, 2.30],
                "NPHI": [0.22, 0.22, 0.23, 0.25],
                "PHIT": [0.22, 0.22, 0.22, 0.22],
                "PHIE": [0.20, 0.20, 0.20, 0.20],
                "VCLAY": [0.05, 0.05, 0.05, 0.05],
                "VSHALE": [0.05, 0.05, 0.05, 0.05],
                # C1-C4 only (no C5, no TGAS) -> triggers completeness & TGAS warnings
                # 2000-2001: Lean Gas (Wh ~ 3%, Bh ~ 99) -> GAS
                # 2002: Oil (Wh ~ 25%, Bh ~ 4) -> OIL
                # 2003: Water leg (RT=2 -> high Sw) -> WATER
                "C1": [9700.0, 9700.0, 7500.0, 50.0],
                "C2": [200.0, 200.0, 500.0, 5.0],
                "C3": [60.0, 60.0, 1000.0, 2.0],
                "C4": [40.0, 40.0, 1000.0, 1.0],
            }
        )
        proj.update_data(well_df)
        well_obj = proj.get_well("Well-MG")
        well_obj.add_hole_sections(
            [{"name": "8.5in OBM", "top": 1990.0, "bottom": 2050.0, "mud_type": "OBM"}]
        )

    app = FastAPI()
    app.include_router(ws_service.router, prefix="/quick_pp")
    client = TestClient(app)

    resp = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-MG/saturation",
        json={
            "method": "archie",
            "rw_mode": "pickett",
            "rw": 0.05,
            "fluid_typing_method": "mud_gas",
            "mud_gas_min_total": 200.0,
            "save": False,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    data = body["data"]
    assert "GAS_WH" in data
    assert "GAS_BH" in data
    assert "GAS_CH" in data
    assert "HC_TYPE_FLAG" in data
    assert data["FLUID_TYPE"][0] == "GAS"
    assert data["FLUID_TYPE"][2] == "OIL"
    warnings = body["warnings"]
    assert any("Pentanes" in w for w in warnings)
    assert any("Total Gas" in w for w in warnings)
    assert any("OBM/SBM" in w for w in warnings)


def test_mud_gas_peaks_ancillary_crud_bulk_import_and_legacy_well_saturation(
    tmp_path, monkeypatch
):
    """Verify mud_gas_peaks ORM/API CRUD, ancillary bulk column mapping, and legacy-well saturation fallback."""
    from contextlib import contextmanager

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from quick_pp.app.backend.services import ancillary as anc_service
    from quick_pp.app.backend.services import database as db_service
    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.database.models import Base
    from quick_pp.database.objects import Project, Well

    engine = create_engine(f"sqlite:///{(tmp_path / 'mudgas_anc.db').as_posix()}")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    @contextmanager
    def test_db():
        with session_factory() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    for mod in (ws_service, db_service, anc_service):
        monkeypatch.setattr(mod, "get_db", test_db)
        if hasattr(mod, "is_demo_mode"):
            monkeypatch.setattr(mod, "is_demo_mode", lambda: False)

    # 1. Verify ancillary schema column resolver & unit conversion (% -> ppm, ft -> m)
    mappings, detected = anc_service.resolve_ancillary_columns(
        [
            "Well",
            "Show",
            "Depth (ft)",
            "Base (ft)",
            "Total Gas (%)",
            "C1 (%)",
            "C2 (ppm)",
            "C3 (ppm)",
            "C4 (ppm)",
            "C5 (ppm)",
        ],
        "mud_gas",
    )
    assert detected["well_name"] == "Well"
    assert detected["depth"] == "Depth (ft)"
    assert detected["depth_bottom"] == "Base (ft)"
    assert detected["tgas"] == "Total Gas (%)"
    assert detected["c1"] == "C1 (%)"
    assert anc_service._convert_ancillary_numeric("1.5", "%", "C1") == pytest.approx(
        15000.0
    )
    assert anc_service._convert_ancillary_numeric(
        "6561.68", "ft", "DEPTH"
    ) == pytest.approx(2000.0, abs=1e-2)

    # 2. Create a legacy well with wireline logs ONLY (no continuous C1-C5 curves!)
    with test_db() as session:
        proj = Project(session, name="LegacyWellProj")
        pid = proj.project_id
        well_obj = Well(session, project_id=pid, name="Legacy-1", uwi="LEGACY-1")
        well_obj.save()
        well_df = pd.DataFrame(
            {
                "WELL_NAME": ["Legacy-1"] * 6,
                "DEPTH": [2000.0, 2002.0, 2004.0, 2020.0, 2022.0, 2024.0],
                "GR": [25.0] * 6,
                "RT": [50.0, 50.0, 50.0, 40.0, 40.0, 40.0],
                "RHOB": [2.25] * 6,
                "NPHI": [0.22] * 6,
                "PHIT": [0.22] * 6,
                "PHIE": [0.20] * 6,
                "VCLAY": [0.05] * 6,
                "VSHALE": [0.05] * 6,
            }
        )
        proj.update_data(well_df)

    app = FastAPI()
    app.include_router(ws_service.router, prefix="/quick_pp")
    app.include_router(anc_service.router, prefix="/quick_pp")
    client = TestClient(app)

    # 3. Save transcribed PDF mud-log peaks (1 interval show for gas, 1 point peak for oil)
    r_post = client.post(
        f"/quick_pp/database/projects/{pid}/wells/Legacy-1/mud_gas_peaks",
        json={
            "replace": True,
            "mud_gas_peaks": [
                {
                    "name": "PDF Show 1 (Gas Sand)",
                    "depth": 1999.0,
                    "depth_bottom": 2005.0,
                    "tgas": 10445.0,
                    "c1": 9700.0,
                    "c2": 200.0,
                    "c3": 60.0,
                    "c4": 30.0,
                    "c5": 10.0,
                    "remarks": "Mud log PDF p.12",
                },
                {
                    "name": "PDF Show 2 (Oil Peak)",
                    "depth": 2022.0,
                    "tgas": 16100.0,
                    "c1": 7500.0,
                    "c2": 500.0,
                    "c3": 800.0,
                    "ic4": 400.0,
                    "nc4": 400.0,
                    "ic5": 200.0,
                    "nc5": 200.0,
                    "remarks": "Bright yellow fluorescence",
                },
            ],
        },
    )
    assert r_post.status_code == 200, r_post.text

    # 4. List peaks and verify well bundle exposes mud_gas_peaks
    r_list = client.get(
        f"/quick_pp/database/projects/{pid}/wells/Legacy-1/mud_gas_peaks"
    )
    assert r_list.status_code == 200
    listed = r_list.json()["mud_gas_peaks"]
    assert len(listed) == 2
    assert listed[0]["name"] == "PDF Show 1 (Gas Sand)"

    # 5. Run saturation with fluid_typing_method='mud_gas' and mud_gas_source='auto'
    # Should automatically fall back to the 2 discrete ancillary peaks!
    r_sat = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Legacy-1/saturation",
        json={
            "method": "archie",
            "rw_mode": "pickett",
            "rw": 0.05,
            "fluid_typing_method": "mud_gas",
            "mud_gas_source": "auto",
            "mud_gas_peak_window_m": 4.0,
            "enforce_fluid_segregation": False,
            "save": False,
        },
    )
    assert r_sat.status_code == 200, r_sat.text
    sat_body = r_sat.json()
    data = sat_body["data"]
    # 2000-2004 inside gas interval -> GAS; 2020-2024 within ±4m of 2022 oil peak -> OIL
    assert data["FLUID_TYPE"][:3] == ["GAS", "GAS", "GAS"]
    assert data["FLUID_TYPE"][3:] == ["OIL", "OIL", "OIL"]
    assert "GAS_WH" in data
    assert "GAS_GQR" in data
    assert any("discrete ancillary mud-gas peak" in w for w in sat_body["warnings"])

    # 6. Delete one peak via DELETE endpoint
    peak_id_0 = listed[0]["peak_id"]
    r_del = client.delete(
        f"/quick_pp/database/projects/{pid}/wells/Legacy-1/mud_gas_peaks/{peak_id_0}?well_name=Legacy-1"
    )
    assert r_del.status_code == 200
    r_list2 = client.get(
        f"/quick_pp/database/projects/{pid}/wells/Legacy-1/mud_gas_peaks"
    )
    assert len(r_list2.json()["mud_gas_peaks"]) == 1
