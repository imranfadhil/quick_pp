"""Project-level Fluids (per pressure system) storage, resolver and calculation wiring."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import ancillary as anc_service
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import fluid_systems as fs_service
from quick_pp.app.backend.services import fpt as fpt_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.borehole_corrections import apply_environmental_corrections
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well

UPPER = {"name": "Upper", "formation_water_salinity_ppm": 10000.0, "oil_api": 30.0}
LOWER = {"name": "Lower", "formation_water_salinity_ppm": 150000.0, "gas_sg": 0.7}


class _Ctx:
    def __init__(self, s):
        self._s = s

    def __enter__(self):
        return self._s

    def __exit__(self, exc_type, exc, tb):
        return False


@pytest.fixture
def client_and_project(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()

    proj = Project(db_session=session, name="fluid_systems_test_proj")
    proj.save()
    depths = np.linspace(1000.0, 1009.0, 10)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "WELL_NAME": ["Well-F"] * 10,
            "GR": np.linspace(30.0, 60.0, 10),
            "NPHI": np.linspace(0.18, 0.24, 10),
            "RHOB": np.linspace(2.25, 2.35, 10),
            "RT": np.linspace(25.0, 4.0, 10),
        }
    )
    well = Well(
        db_session=session, project_id=proj.project_id, name="Well-F", uwi="WELL-F-1"
    )
    well.save()
    proj.update_data(df)
    proj.save()
    well.add_formation_tops(
        [
            {"name": "Zone-1", "depth": 1000.0, "pressure_system": "Upper"},
            {"name": "Zone-2", "depth": 1005.0, "pressure_system": "Lower"},
        ]
    )
    proj.add_fluid_systems([UPPER, LOWER])
    session.commit()

    for mod in (db_service, ws_service, fpt_service, anc_service):
        monkeypatch.setattr(mod, "get_db", lambda: _Ctx(session))
    from quick_pp.app.backend.utils import auth as auth_mod
    from quick_pp.app.backend.utils import db as utils_db

    monkeypatch.setattr(auth_mod, "get_db", lambda: _Ctx(session))
    monkeypatch.setattr(auth_mod, "bootstrap_default_admin", lambda: None)
    monkeypatch.setattr(utils_db, "get_db", lambda: _Ctx(session))
    db_service.invalidate_well_cache()

    with TestClient(app) as client:
        yield client, proj.project_id

    db_service.invalidate_well_cache()
    session.close()


def _upper_lower_masks(depths):
    d = np.asarray(depths, dtype=float)
    return d < 1005.0, d >= 1005.0


def test_resolver_maps_systems_per_row_and_infers_phase():
    df = pd.DataFrame({"PRESSURE_SYSTEM": ["Upper", "upper ", None, "Lower", "Other"]})
    systems = {
        "upper": {
            "name": "Upper",
            "formation_water_salinity_ppm": 1e4,
            "oil_api": 30.0,
            "gor_scf_stb": None,
            "gas_sg": None,
        },
        "lower": {
            "name": "Lower",
            "formation_water_salinity_ppm": None,
            "oil_api": None,
            "gor_scf_stb": None,
            "gas_sg": 0.7,
        },
    }
    rows = fs_service.resolve_fluid_system_rows(df, systems)
    sal, n = rows.with_default("formation_water_salinity_ppm", 35000.0)
    assert n == 2
    np.testing.assert_allclose(sal, [1e4, 1e4, 35000.0, 35000.0, 35000.0])

    # No contacts: single-phase systems decide; contacts override when present
    phase = fs_service.infer_hc_phase(rows, np.full(5, "", dtype=object))
    assert list(phase) == ["OIL", "OIL", "", "GAS", ""]
    contact = np.array(["GAS", "WATER", "", "", ""], dtype=object)
    phase_c = fs_service.infer_hc_phase(rows, contact)
    assert list(phase_c) == ["GAS", "", "", "GAS", ""]


def test_fluid_systems_api_lists_tops_systems_and_upserts(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/database/projects/{pid}/fluid_systems"
    rows = {r["name"]: r for r in client.get(base).json()["fluid_systems"]}
    assert rows["Upper"]["oil_api"] == 30.0
    assert rows["Lower"]["gas_sg"] == 0.7

    r = client.post(base, json={"systems": [{"name": "upper", "gor_scf_stb": "400"}]})
    assert r.status_code == 200
    rows = {r["name"].lower(): r for r in client.get(base).json()["fluid_systems"]}
    # Upsert replaces the row's values (blank -> null)
    assert rows["upper"]["gor_scf_stb"] == 400.0
    assert rows["upper"]["oil_api"] is None
    assert client.delete(f"{base}/nope").status_code == 404


def test_saturation_uses_salinity_per_pressure_system(client_and_project):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-F/saturation"
    payload = {
        "phit": np.full(10, 0.2).tolist(),
        "phie": np.full(10, 0.2).tolist(),
        "vclay": np.full(10, 0.1).tolist(),
        "water_salinity": 35000.0,
        "save": False,
    }
    on = client.post(endpoint, json=payload)
    off = client.post(endpoint, json={**payload, "use_fluid_systems": False})
    assert on.status_code == 200, on.text
    assert off.status_code == 200, off.text
    rw_on = np.asarray(on.json()["data"]["RW"], dtype=float)
    rw_off = np.asarray(off.json()["data"]["RW"], dtype=float)
    up, lo = _upper_lower_masks(on.json()["data"]["DEPTH"])

    # Rw ~ (1/salinity)^0.88 at equal temperature
    np.testing.assert_allclose(
        rw_on[up] / rw_off[up], (35000 / 10000) ** 0.88, rtol=1e-6
    )
    np.testing.assert_allclose(
        rw_on[lo] / rw_off[lo], (35000 / 150000) ** 0.88, rtol=1e-6
    )
    applied = on.json()["fluid_systems_applied"]["water_salinity"]
    assert set(applied["systems"]) == {"Upper", "Lower"}
    assert off.json()["fluid_systems_applied"] is None


def test_pickett_rw_override_still_wins(client_and_project):
    client, pid = client_and_project
    r = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-F/saturation",
        json={
            "phit": np.full(10, 0.2).tolist(),
            "rw_mode": "pickett",
            "rw": 0.05,
            "save": False,
        },
    )
    assert r.status_code == 200, r.text
    np.testing.assert_allclose(r.json()["data"]["RW"], 0.05)
    assert r.json()["fluid_systems_applied"]["rw_overridden_by_pickett"] is True


def test_dynamic_hc_correction_uses_system_fluids_and_phase(client_and_project):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-F/hc_correction"
    req = {"mode": "dynamic", "oil_api": 40.0, "salinity_ppm": 30000.0, "save": False}
    on = client.post(endpoint, json=req)
    off = client.post(endpoint, json={**req, "use_fluid_systems": False})
    assert on.status_code == 200, on.text
    assert off.status_code == 200, off.text
    d_on, d_off = on.json()["data"], off.json()["data"]
    up, lo = _upper_lower_masks(d_on["DEPTH"])
    rho_h = np.asarray(d_on["RHO_H"], dtype=float)
    rho_o = np.asarray(d_on["RHO_O"], dtype=float)
    rho_g = np.asarray(d_on["RHO_G"], dtype=float)

    # Upper defines oil only -> oil; Lower defines gas only -> gas
    np.testing.assert_allclose(rho_h[up], rho_o[up])
    np.testing.assert_allclose(rho_h[lo], rho_g[lo])
    # Heavier oil (API 30 vs request 40) and saltier brine in Lower
    assert np.all(rho_o[up] > np.asarray(d_off["RHO_O"], dtype=float)[up])
    assert np.all(
        np.asarray(d_on["RHO_W"], dtype=float)[lo]
        > np.asarray(d_off["RHO_W"], dtype=float)[lo]
    )
    # Without fluid systems the default all-oil blend is unchanged
    np.testing.assert_allclose(d_off["RHO_H"], d_off["RHO_O"])
    meta = on.json()["hc_summary"]["fluid_systems_applied"]
    assert meta["gas_rows"] == int(lo.sum()) and meta["oil_rows"] == int(up.sum())


def test_env_corrections_accept_per_row_formation_salinity():
    depths = np.linspace(1000.0, 1009.0, 10)
    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "NPHI": np.full(10, 0.25),
            "CALI": np.full(10, 8.5),
            "RT": np.full(10, 10.0),
        }
    )
    fsal = np.array([10000.0] * 5 + [np.nan] * 5)
    base = apply_environmental_corrections(df, formation_salinity_ppm=150000.0)
    per_row = apply_environmental_corrections(
        df, formation_salinity_ppm=150000.0, formation_salinity_curve=fsal
    )
    # Lower formation salinity -> smaller negative Cl term -> higher corrected NPHI
    col = "NPHI_ENV_CORR"
    assert np.all(per_row[col].to_numpy()[:5] > base[col].to_numpy()[:5])
    np.testing.assert_allclose(per_row[col].to_numpy()[5:], base[col].to_numpy()[5:])
    if "ENV_RW" in per_row.columns:
        assert np.all(per_row["ENV_RW"].to_numpy()[:5] > base["ENV_RW"].to_numpy()[:5])


def test_expected_phase_densities_are_physical():
    exp = fs_service.expected_phase_densities(
        {
            "formation_water_salinity_ppm": 80000.0,
            "oil_api": 35.0,
            "gor_scf_stb": 500.0,
            "gas_sg": 0.7,
        },
        tvdss_m=2500.0,
        pressure_psi=3600.0,
    )
    assert 1.0 < exp["WATER"] < 1.1
    assert 0.55 < exp["OIL"] < 0.85
    assert 0.1 < exp["GAS"] < 0.35
    only_water = fs_service.expected_phase_densities(
        {
            "formation_water_salinity_ppm": 80000.0,
            "oil_api": None,
            "gor_scf_stb": None,
            "gas_sg": None,
        },
        tvdss_m=2500.0,
    )
    assert only_water["OIL"] is None and only_water["GAS"] is None
