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

    # Bateman-Konen Gen-9 + Arps ratio at equal temperature:
    # Rw_75(sal) = 0.0123 + 3647.5 / sal^0.955
    rw75 = lambda s: 0.0123 + 3647.5 / (s**0.955)  # noqa: E731
    np.testing.assert_allclose(
        rw_on[up] / rw_off[up], rw75(10000.0) / rw75(35000.0), rtol=1e-6
    )
    np.testing.assert_allclose(
        rw_on[lo] / rw_off[lo], rw75(150000.0) / rw75(35000.0), rtol=1e-6
    )
    # Emits RW_SAL, RWA, TEMP_C, temp_source, and per_system_qc
    assert "RW_SAL" in on.json()["data"]
    assert "RWA" in on.json()["data"]
    assert "TEMP_C" in on.json()["data"]
    assert on.json()["temp_source"] is not None
    assert len(on.json()["per_system_qc"]) == 2
    np.testing.assert_allclose(np.asarray(on.json()["data"]["RW_SAL"])[up], 10000.0)
    np.testing.assert_allclose(np.asarray(on.json()["data"]["RW_SAL"])[lo], 150000.0)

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


def test_rw_gen9_and_salinity_roundtrip():
    from quick_pp.saturation import estimate_rw_temperature_salinity, salinity_from_rw

    for sal in (1_500.0, 10_000.0, 35_000.0, 150_000.0, 260_000.0):
        for temp_c in (25.0, 60.0, 110.0, 165.0):
            rw = estimate_rw_temperature_salinity(temp_c, sal)
            sal_back = salinity_from_rw(rw, temp_c=temp_c)
            assert sal_back == pytest.approx(sal, rel=1e-4)


def test_direct_rw_ref_and_provenance_in_fluid_systems(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/database/projects/{pid}/fluid_systems"
    r_save = client.post(
        base,
        json={
            "systems": [
                {
                    "name": "Upper",
                    "rw_ref": 0.20,
                    "rw_ref_temp_c": 25.0,
                    "salinity_source": "water_sample",
                    "oil_api": 30.0,
                },
                {
                    "name": "Lower",
                    "formation_water_salinity_ppm": 275000.0,
                    "salinity_source": "regional_analog",
                    "gas_sg": 0.7,
                },
            ],
            "replace": True,
        },
    )
    assert r_save.status_code == 200, r_save.text

    listed = {r["name"]: r for r in client.get(base).json()["fluid_systems"]}
    assert listed["Upper"]["rw_ref"] == pytest.approx(0.20)
    assert listed["Upper"]["rw_ref_temp_c"] == pytest.approx(25.0)
    assert listed["Upper"]["salinity_source"] == "water_sample"

    sat_ep = f"/quick_pp/workspace/projects/{pid}/wells/Well-F/saturation"
    res = client.post(
        sat_ep,
        json={
            "phit": np.full(10, 0.2).tolist(),
            "phie": np.full(10, 0.2).tolist(),
            "vclay": np.full(10, 0.1).tolist(),
            "surface_temp": 25.0,
            "temp_gradient": 30.0,
            "save": False,
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    up, lo = _upper_lower_masks(body["data"]["DEPTH"])
    rw_arr = np.asarray(body["data"]["RW"], dtype=float)
    temp_arr = np.asarray(body["data"]["TEMP_C"], dtype=float)

    # Upper should match Arps shift of rw_ref=0.20 @ 25 degC directly
    t_ref_f = 25.0 * 9.0 / 5.0 + 32.0
    t_f_up = temp_arr[up] * 9.0 / 5.0 + 32.0
    expected_rw_up = 0.20 * (t_ref_f + 6.77) / (t_f_up + 6.77)
    np.testing.assert_allclose(rw_arr[up], expected_rw_up, rtol=1e-5)

    # Lower (>260k ppm) triggers halite-saturation QC warning and per_system_qc flag
    qc_by_sys = {q["system"]: q for q in body["per_system_qc"]}
    assert qc_by_sys["Lower"]["above_halite_sat"] is True
    assert any("halite saturation" in w.lower() for w in body["warnings"])


def test_water_chemistry_dunlap_gen6_endpoint(client_and_project):
    client, _ = client_and_project
    # Synthetic seawater-like analysis in mg/L (~35,000 ppm TDS)
    r = client.post(
        "/quick_pp/saturation/water_chemistry",
        json={
            "ions": {
                "Na": 10800,
                "K": 390,
                "Ca": 410,
                "Mg": 1290,
                "Cl": 19400,
                "SO4": 2700,
                "HCO3": 140,
            },
            "unit": "mg_l",
            "temp_c": 25.0,
        },
    )
    assert r.status_code == 200, r.text
    res = r.json()
    assert 30_000.0 < res["nacl_eq_ppm_wt"] < 38_000.0
    assert 1.01 < res["brine_density_gcc"] < 1.04
    assert 0.15 < res["rw_25c"] < 0.25
    assert abs(res["charge_balance_error_pct"]) < 5.0

    # Imbalanced analysis should trigger API RP 45 charge-balance warning
    r_bad = client.post(
        "/quick_pp/saturation/water_chemistry",
        json={"ions": {"Na": 20000, "Cl": 5000}, "unit": "ppm_wt"},
    )
    assert r_bad.status_code == 200
    assert any("charge balance" in w.lower() for w in r_bad.json()["warnings"])


def test_vectorized_byrnes_cluff_and_uncertainty_rw_propagation():
    from quick_pp.saturation import compute_continuous_m
    from quick_pp.uncertainty import run_log_uncertainty

    phi = np.array([0.06, 0.06, 0.06, 0.06])
    sal_arr = np.array([20_000.0, 20_000.0, 200_000.0, 200_000.0])
    m_vec = compute_continuous_m(phi, method="byrnes_cluff", salinity_ppm=sal_arr)
    assert m_vec.shape == (4,)
    # Higher salinity increases Byrnes-Cluff apparent m at low porosity
    assert np.all(m_vec[2:] > m_vec[:2])

    n = 12
    df = pd.DataFrame(
        {
            "DEPTH": np.linspace(2000.0, 2011.0, n),
            "TVD": np.linspace(2000.0, 2011.0, n),
            "GR": np.full(n, 35.0),
            "NPHI": np.full(n, 0.20),
            "RHOB": np.full(n, 2.32),
            "RT": np.full(n, 20.0),
            "PHIT": np.full(n, 0.20),
            "VCLAY": np.full(n, 0.10),
        }
    )
    rw_base = np.array([0.25] * 6 + [0.03] * 6)
    rel_unc = np.array([0.05] * 6 + [0.25] * 6)
    out = run_log_uncertainty(
        df,
        saturation_method="archie",
        n_samples=30,
        rw_baseline=rw_base,
        rw_rel_uncertainty=rel_unc,
        seed=7,
    )
    # Upper (higher Rw=0.25) has much higher P50 Sw than Lower (Rw=0.03) at equal Rt/PHIT
    assert float(out["SW_P50"].iloc[:6].mean()) > float(out["SW_P50"].iloc[6:].mean())


def test_salinity_only_nearest_propagation_never_leaks_hc_pvt():
    """Opt-in fallback_mode='nearest_salinity' propagates salinity/Rw_ref (ffill/bfill) to untagged
    overburden/underburden while keeping hydrocarbon PVT (oil_api/gas_sg) strictly untagged."""
    df = pd.DataFrame(
        {
            "PRESSURE_SYSTEM": [None, None, "Brent_Upper", "Brent_Lower", None],
            "ZONES": ["Shetland", "Shetland", "Tarbert", "Broom", "Drake"],
        }
    )
    systems = {
        "brent_upper": {
            "name": "Brent_Upper",
            "formation_water_salinity_ppm": 18000.0,
            "rw_ref": None,
            "rw_ref_temp_c": None,
            "oil_api": 34.0,
            "gor_scf_stb": 600.0,
            "gas_sg": None,
            "salinity_source": "water_sample",
        },
        "brent_lower": {
            "name": "Brent_Lower",
            "formation_water_salinity_ppm": 22000.0,
            "rw_ref": None,
            "rw_ref_temp_c": None,
            "oil_api": 32.0,
            "gor_scf_stb": 500.0,
            "gas_sg": None,
            "salinity_source": "pickett",
        },
    }
    rows = fs_service.resolve_fluid_system_rows(df, systems)
    temp_c = np.full(5, 100.0)

    # Default mode leaves Shetland & Drake on 35,000 ppm fallback
    sal_def, _, unc_def, meta_def = fs_service.resolve_water_salinity_and_rw(
        rows, temp_c, default_salinity=35000.0, fallback_mode="default"
    )
    np.testing.assert_allclose(sal_def, [35000.0, 35000.0, 18000.0, 22000.0, 35000.0])
    assert meta_def["fallback_rows"] == 3
    assert meta_def["propagated_rows"] == 0

    # Nearest salinity mode bfills Shetland from Brent_Upper (18k) and ffills Drake from Brent_Lower (22k)
    sal_prop, _, unc_prop, meta_prop = fs_service.resolve_water_salinity_and_rw(
        rows, temp_c, default_salinity=35000.0, fallback_mode="nearest_salinity"
    )
    np.testing.assert_allclose(sal_prop, [18000.0, 18000.0, 18000.0, 22000.0, 22000.0])
    assert meta_prop["propagated_rows"] == 3
    assert meta_prop["fallback_rows"] == 0
    # Propagated rows carry elevated Rw uncertainty (>= 0.20)
    assert unc_prop[0] >= 0.20 and unc_prop[4] >= 0.20
    assert unc_prop[2] == pytest.approx(0.05)

    # Hydrocarbon PVT (oil_api / phase inference) is NEVER leaked to untagged Shetland/Drake
    assert np.isnan(rows.array("oil_api")[0])
    assert np.isnan(rows.array("oil_api")[4])
    phase = fs_service.infer_hc_phase(rows, np.full(5, "", dtype=object))
    assert list(phase) == ["", "", "OIL", "OIL", ""]
