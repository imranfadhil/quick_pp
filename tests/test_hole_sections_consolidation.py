from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from quick_pp.app.backend.router import api_router
from quick_pp.app.backend.services.las_handler import import_logs_router
from quick_pp.borehole_corrections import apply_environmental_corrections
from quick_pp.environment import MudInterval, environment_from_config
from quick_pp.fluid_type import obm_filtrate_density
from quick_pp.las_handler import (
    build_default_hole_section_from_metadata,
    build_default_hole_sections_from_runs,
)

app = FastAPI()
app.include_router(api_router)
app.include_router(import_logs_router, prefix="/api/v1")
client = TestClient(app)


def test_hole_section_extended_columns_roundtrip_api():
    pid = client.post(
        "/quick_pp/database/projects",
        json={"name": f"HoleSecExt-{uuid4().hex[:8]}"},
    ).json()["project_id"]
    well_name = f"W-HS-{uuid4().hex[:6]}"
    assert (
        client.post(
            f"/quick_pp/database/projects/{pid}/wells",
            json={"name": well_name, "uwi": well_name},
        ).status_code
        == 200
    )

    sections_in = [
        {
            "name": '12.25" Interm',
            "top": 500.0,
            "bottom": 1800.0,
            "bit_size": 12.25,
            "mud_type": "WBM",
            "mud_weight": 10.2,
            "mud_salinity": 45000.0,
            "rmf": 0.14,
            "rmf_temp": 22.0,
            "bht": 68.5,
            "bht_depth": 1790.0,
            "rm": 0.18,
            "rm_temp": 22.0,
            "rmc": 0.25,
            "rmc_temp": 22.0,
            "filtrate_density": 1.03,
            "kcl_pct": 5.0,
            "barite": False,
        },
        {
            "name": '8.5" Reservoir',
            "top": 1800.0,
            "bottom": 3200.0,
            "bit_size": 8.5,
            "mud_type": "OBM",
            "mud_weight": 12.6,
            "bht": 112.0,
            "bht_depth": 3180.0,
            "filtrate_density": 0.81,
            "barite": True,
        },
    ]

    post_res = client.post(
        f"/quick_pp/database/projects/{pid}/wells/{well_name}/hole_sections",
        json={"hole_sections": sections_in, "replace": True},
    )
    assert post_res.status_code == 200

    get_res = client.get(
        f"/quick_pp/database/projects/{pid}/wells/{well_name}/hole_sections"
    )
    assert get_res.status_code == 200
    rows = get_res.json()["hole_sections"]
    assert len(rows) == 2

    s0, s1 = rows[0], rows[1]
    assert s0["name"] == '12.25" Interm'
    assert np.isclose(s0["bht"], 68.5)
    assert np.isclose(s0["bht_depth"], 1790.0)
    assert np.isclose(s0["rm"], 0.18)
    assert np.isclose(s0["rm_temp"], 22.0)
    assert np.isclose(s0["rmc"], 0.25)
    assert np.isclose(s0["rmc_temp"], 22.0)
    assert np.isclose(s0["filtrate_density"], 1.03)
    assert np.isclose(s0["kcl_pct"], 5.0)
    assert s0["barite"] is False

    assert s1["mud_type"] == "OBM"
    assert np.isclose(s1["bht"], 112.0)
    assert np.isclose(s1["filtrate_density"], 0.81)
    assert s1["barite"] is True


def test_build_default_hole_section_normalizes_units_and_multi_run():
    meta = {
        "start_depth": 1000.0,
        "stop_depth": 2500.0,
        "bit_size": 8.5,
        "mud_type": "WBM",
        "mud_density": 1.2,  # g/cc -> ~10.01 ppg
        "bht": 194.0,
        "bht_unit": "degF",  # -> 90.0 degC
        "rmf": 0.20,
        "rmf_temp": 77.0,  # degF (>60) -> 25.0 degC
        "rm": 0.26,
        "rm_temp": 25.0,
        "kcl_pct": 3.5,
        "barite": True,
    }
    sec = build_default_hole_section_from_metadata(meta)
    assert sec is not None
    assert sec["name"] == '8.5" Section'
    assert sec["top"] == 1000.0
    assert sec["bottom"] == 2500.0
    assert np.isclose(sec["mud_weight"], 1.2 * 8.3454, atol=0.05)
    assert np.isclose(sec["bht"], 90.0, atol=0.1)
    assert sec["bht_depth"] == 2500.0
    assert np.isclose(sec["rmf_temp"], 25.0, atol=0.1)
    assert sec["mud_salinity"] is not None and sec["mud_salinity"] > 10000
    assert sec["kcl_pct"] == 3.5
    assert sec["barite"] is True

    # Multi-run with distinct sections produces 2 hole sections
    runs = [
        {
            "metadata": {"bit_size": 12.25, "mud_type": "WBM", "bht": 60.0},
            "well_data": pd.DataFrame({"DEPTH": [500.0, 1500.0]}),
        },
        {
            "metadata": {"bit_size": 8.5, "mud_type": "OBM", "bht": 105.0},
            "well_data": pd.DataFrame({"DEPTH": [1500.0, 3000.0]}),
        },
    ]
    secs = build_default_hole_sections_from_runs(runs)
    assert len(secs) == 2
    assert secs[0]["bit_size"] == 12.25
    assert secs[1]["bit_size"] == 8.5 and secs[1]["mud_type"] == "OBM"


def test_las_commit_auto_seeds_default_hole_section_and_preserves_edits(tmp_path):
    pid = client.post(
        "/quick_pp/database/projects",
        json={"name": f"LasAutoSeed-{uuid4().hex[:8]}"},
    ).json()["project_id"]

    well_name = f"SEED-WELL-{uuid4().hex[:6]}"
    las_text = f"""~Version
VERS. 2.0 : VERSION
WRAP. NO : WRAPPED
~Well
STRT.M 2000.0 : START
STOP.M 2002.0 : STOP
STEP.M 1.0 : STEP
NULL. -999.25 : NULL
WELL. {well_name} : WELL
UWI. {well_name} : UWI
~Parameter
BS.IN 8.5 : BIT SIZE
MW.PPG 11.4 : MUD WEIGHT
BHT.DEGC 95.0 : BOTTOM HOLE TEMP
RMF.OHMM 0.15 : RMF
RMFT.DEGC 24.0 : RMF TEMP
RM.OHMM 0.21 : RM
RMT.DEGC 24.0 : RM TEMP
KCL.PCT 4.0 : KCL MUD
BARITE. YES : BARITE WEIGHTED
~Curve
DEPTH.M : DEPTH
GR.GAPI : GAMMA RAY
RHOB.G/CC : BULK DENSITY
~A
2000.0 65.0 2.35
2001.0 70.0 2.38
2002.0 68.0 2.36
"""
    las_file = tmp_path / f"{well_name}.las"
    las_file.write_text(las_text)

    with open(las_file, "rb") as fh:
        inspect_res = client.post(
            "/api/v1/import/logs/inspect",
            files=[("files", (las_file.name, fh, "application/octet-stream"))],
        )
    assert inspect_res.status_code == 200
    file_id = inspect_res.json()["files"][0]["file_id"]

    commit_res = client.post(
        "/api/v1/import/logs/commit",
        json={
            "project_id": pid,
            "target_depth_uom": "m",
            "files": [{"file_id": file_id, "filename": las_file.name}],
        },
    )
    assert commit_res.status_code == 200

    hs_res = client.get(
        f"/quick_pp/database/projects/{pid}/wells/{well_name}/hole_sections"
    )
    assert hs_res.status_code == 200
    secs = hs_res.json()["hole_sections"]
    assert len(secs) == 1
    s = secs[0]
    assert np.isclose(s["top"], 2000.0)
    assert np.isclose(s["bottom"], 2002.0)
    assert np.isclose(s["bit_size"], 8.5)
    assert np.isclose(s["mud_weight"], 11.4)
    assert np.isclose(s["bht"], 95.0)
    assert np.isclose(s["bht_depth"], 2002.0)
    assert np.isclose(s["rmf"], 0.15)
    assert np.isclose(s["rmf_temp"], 24.0)
    assert np.isclose(s["rm"], 0.21)
    assert np.isclose(s["kcl_pct"], 4.0)
    assert s["barite"] is True

    # User edits hole section; re-importing another pass must NOT overwrite it
    edited = [{**s, "name": "User Custom Section", "bht": 99.0}]
    assert (
        client.post(
            f"/quick_pp/database/projects/{pid}/wells/{well_name}/hole_sections",
            json={"hole_sections": edited, "replace": True},
        ).status_code
        == 200
    )
    with open(las_file, "rb") as fh:
        inspect2 = client.post(
            "/api/v1/import/logs/inspect",
            files=[("files", (las_file.name, fh, "application/octet-stream"))],
        )
    fid2 = inspect2.json()["files"][0]["file_id"]
    assert (
        client.post(
            "/api/v1/import/logs/commit",
            json={
                "project_id": pid,
                "target_depth_uom": "m",
                "files": [{"file_id": fid2, "filename": las_file.name}],
            },
        ).status_code
        == 200
    )
    secs_after = client.get(
        f"/quick_pp/database/projects/{pid}/wells/{well_name}/hole_sections"
    ).json()["hole_sections"]
    assert len(secs_after) == 1
    assert secs_after[0]["name"] == "User Custom Section"
    assert np.isclose(secs_after[0]["bht"], 99.0)


def test_environment_and_borehole_corrections_use_kcl_barite_and_section_bht():
    depths = np.linspace(1000.0, 2000.0, 21)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "GR": np.full_like(depths, 80.0),
            "CALI": np.full_like(depths, 10.5),
            "RHOB": np.full_like(depths, 2.45),
        }
    )

    env_plain = environment_from_config(
        {
            "surface_temp": 20.0,
            "bht_records": [{"depth_m": 2000.0, "temp_c": 100.0}],
            "mud_program": [
                MudInterval(
                    top=1000.0,
                    bottom=2000.0,
                    bit_size_in=8.5,
                    mud_type="WBM",
                    mud_weight_ppg=10.5,
                    kcl_pct=0.0,
                    barite=False,
                )
            ],
        },
        depth_unit="m",
    )
    env_kcl_barite = environment_from_config(
        {
            "surface_temp": 20.0,
            "bht_records": [{"depth_m": 2000.0, "temp_c": 100.0}],
            "mud_program": [
                MudInterval(
                    top=1000.0,
                    bottom=2000.0,
                    bit_size_in=8.5,
                    mud_type="WBM",
                    mud_weight_ppg=10.5,
                    kcl_pct=6.0,
                    barite=True,
                )
            ],
        },
        depth_unit="m",
    )

    res_plain = apply_environmental_corrections(
        df, depth_unit="m", environment=env_plain
    )
    res_kb = apply_environmental_corrections(
        df, depth_unit="m", environment=env_kcl_barite
    )

    # BHT calibration: (100 - 20) / 2 km = 40 degC/km => at 2000 m, ENV_TEMP_C ≈ 100 degC
    assert np.isclose(res_kb["ENV_TEMP_C"].iloc[-1], 100.0, atol=0.5)
    # KCl potassium correction reduces GR relative to non-KCl mud
    assert float(res_kb["GR_ENV_CORR"].mean()) < float(res_plain["GR_ENV_CORR"].mean())
    # Barite elevates effective mudcake density (reduces positive wall-gap RHOB shift for uncompensated density)
    assert float(res_kb["RHOB_ENV_CORR"].mean()) < float(
        res_plain["RHOB_ENV_CORR"].mean()
    )
    assumptions = res_kb.attrs.get("env_assumptions", [])
    assert any("Barite-weighted mud" in a for a in assumptions)
    assert any("KCl mud potassium" in a for a in assumptions)

    # Array base_oil_density support for multi-section OBM wells
    rho_arr = obm_filtrate_density(
        np.array([80.0, 110.0]),
        np.array([20.0, 35.0]),
        np.array([0.80, 0.85]),
    )
    assert rho_arr.shape == (2,)
    assert rho_arr[1] > rho_arr[0]
