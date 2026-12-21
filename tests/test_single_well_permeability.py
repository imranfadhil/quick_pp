"""Comprehensive tests for enhanced single-well permeability equations, Swirr modes,
basis alignment, circularity provenance, core calibration, and standalone endpoints.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.constants import NM2_PER_MD
from quick_pp.core.errors import PhysicalBoundsError
from quick_pp.core.units import UnrecognizedUnitError
from quick_pp.permeability import (
    buckles_swirr,
    calibrate_empirical_permeability,
    choo_compaction_factor,
    choo_grain_radius_from_prefactor,
    choo_permeability,
    choo_prefactor_from_grain_radius,
    coates_permeability,
    convert_swirr_basis,
    grain_radius_to_nm,
    kozeny_carman_permeability,
    morris_biggs_modified_permeability,
    morris_biggs_permeability,
    timur_permeability,
)

# ---------------------------------------------------------------------------
# 1. Core petrophysical equations & numerical guards
# ---------------------------------------------------------------------------


def test_choo_auto_b_and_custom_attenuation():
    phi = np.array([0.15, 0.20, 0.25])
    vcl = np.array([0.10, 0.05, 0.02])
    vsi = np.array([0.05, 0.05, 0.03])

    k_m2 = choo_permeability(vcl, vsi, phi, B=None, A=1e6, C=1.78, m=2.0)
    k_m25 = choo_permeability(vcl, vsi, phi, B=None, A=1e6, C=1.78, m=2.5)
    # Higher m increases B -> lower phi^B (since phi < 1) -> strictly lower permeability
    assert np.all(k_m25 < k_m2)

    k_c2 = choo_permeability(vcl, vsi, phi, B=None, A=1e6, C=2.5, m=2.0)
    # Higher C lowers B -> strictly higher permeability
    assert np.all(k_c2 > k_m2)

    # Custom clay attenuation lowers permeability when c_clay increases
    k_high_clay = choo_permeability(vcl, vsi, phi, B=3.0, A=1e6, c_clay=8.0, c_silt=3.0)
    k_def_clay = choo_permeability(vcl, vsi, phi, B=3.0, A=1e6, c_clay=6.0, c_silt=3.0)
    assert np.all(k_high_clay < k_def_clay)


def test_choo_prefactor_matches_paper_eq9_with_si_unit_conversion():
    # Choo (2010) example: rg = 200,000 nm -> 0.125 * rg^2 / 10 = 5e8 nm^2
    a_md = choo_prefactor_from_grain_radius(200_000.0)
    assert a_md == pytest.approx(5e8 / 986.9233, rel=1e-12)
    assert NM2_PER_MD == pytest.approx(9.869233e-16 / 1e-18, rel=1e-12)
    with pytest.raises(PhysicalBoundsError):
        choo_prefactor_from_grain_radius(0.0)


def test_choo_compaction_factor_satisfies_eq7():
    m, phi_ref, rg, reff = 2.0, 0.25, 200_000.0, 6_000.0
    c = choo_compaction_factor(m, phi_ref, rg, reff)
    # Eq. 7: phi^-m = (rg / reff)^c
    assert phi_ref**-m == pytest.approx((rg / reff) ** c, rel=1e-12)
    with pytest.raises(PhysicalBoundsError):
        choo_compaction_factor(m, phi_ref, 6_000.0, 200_000.0)
    with pytest.raises(PhysicalBoundsError):
        choo_compaction_factor(m, 1.0, rg, reff)


def test_choo_permeability_reproduces_paper_eq9_and_eq5_limit():
    m, phi_ref, rg, reff = 2.0, 0.25, 200_000.0, 6_000.0
    c = choo_compaction_factor(m, phi_ref, rg, reff)
    a_md = choo_prefactor_from_grain_radius(rg)

    phi = np.array([0.12, 0.25, 0.32])
    vcl = np.array([0.20, 0.05, 0.0])
    vsi = np.array([0.30, 0.10, 0.0])
    k = choo_permeability(vcl, vsi, phi, A=a_md, C=c, m=m)

    # Independent evaluation of Choo (2010) eq. 9, nm^2 -> mD
    expected = (
        0.125
        * rg**2
        * phi ** (m * (2.0 / c + 1.0) + 2.0)
        / 10.0 ** (6.0 * vcl + 3.0 * vsi + 1.0)
        / NM2_PER_MD
    )
    np.testing.assert_allclose(k, expected, rtol=1e-12)

    # Clean rock at the reference porosity: eq. 9 * 10 collapses to eq. 5 with r = reff
    k_clean = choo_permeability(0.0, 0.0, phi_ref, A=a_md, C=c, m=m)
    eq5 = reff**2 / 8.0 * phi_ref ** (m + 2.0) / NM2_PER_MD
    assert k_clean * 10.0 == pytest.approx(eq5, rel=1e-12)


def test_choo_permeability_continuous_grain_radius():
    phi = np.array([0.15, 0.22, 0.28, 0.25])
    vcl = np.array([0.10, 0.05, 0.02, 0.05])
    vsi = np.array([0.10, 0.05, 0.02, 0.05])
    rg_nm = np.array([60_000.0, 150_000.0, 300_000.0, np.nan])
    k = choo_permeability(vcl, vsi, phi, B=None, C=1.78, m=2.0, rg_nm=rg_nm)
    for i in range(3):
        k_scalar = choo_permeability(
            vcl[i],
            vsi[i],
            phi[i],
            B=None,
            C=1.78,
            m=2.0,
            A=choo_prefactor_from_grain_radius(rg_nm[i]),
        )
        assert k[i] == pytest.approx(k_scalar, rel=1e-12)
    assert np.isnan(k[3])  # null rg -> null k, never a silent default
    # k scales with rg^2 (eq. 9) at fixed rock
    k_a = choo_permeability(0.05, 0.05, 0.22, B=3.0, rg_nm=100_000.0)
    k_b = choo_permeability(0.05, 0.05, 0.22, B=3.0, rg_nm=200_000.0)
    assert k_b / k_a == pytest.approx(4.0, rel=1e-12)
    with pytest.raises(ValueError):
        choo_permeability(0.05, 0.05, 0.22, A=1e6, rg_nm=100_000.0)


def test_grain_radius_unit_and_diameter_conversion():
    np.testing.assert_allclose(grain_radius_to_nm([200.0], "um"), [200_000.0])
    np.testing.assert_allclose(
        grain_radius_to_nm([0.4], "MM", is_diameter=True), [200_000.0]
    )
    np.testing.assert_allclose(grain_radius_to_nm([5e5], "µm") / 1e3, [5e5])
    with pytest.raises(UnrecognizedUnitError):
        grain_radius_to_nm([1.0], "phi")
    a = choo_prefactor_from_grain_radius(123_000.0)
    assert choo_grain_radius_from_prefactor(a) == pytest.approx(123.0, rel=1e-12)


def test_choo_permeability_out_of_bounds_inputs_are_nan():
    k = choo_permeability(
        np.array([0.05, 1.2, -0.1, 0.05, np.nan]),
        np.array([0.10, 0.10, 0.10, 0.10, 0.10]),
        np.array([0.25, 0.25, 0.25, 1.0, 0.25]),
    )
    assert np.isfinite(k[0]) and k[0] > 0.0
    assert np.all(np.isnan(k[1:]))
    assert np.isnan(choo_permeability(0.05, 0.10, 0.25, A=-100.0))
    assert np.isnan(choo_permeability(0.05, 0.10, 0.25, A=0.0))
    with pytest.raises(ValueError):
        choo_permeability(0.05, 0.10, 0.25, C=float("nan"))
    with pytest.raises(ValueError):
        choo_permeability(0.05, 0.10, 0.25, C=float("inf"))


def test_kozeny_carman_scalar_and_bounds():
    # Scalar input must not crash on logging (.min()/.max())
    val = kozeny_carman_permeability(0.20, S=0.01)
    assert isinstance(val, float)
    assert math.isfinite(val) and val > 0.0

    # Invalid porosities (<=0 or >=1) produce NaN instead of Inf/divide-by-zero
    arr = kozeny_carman_permeability(np.array([-0.05, 0.0, 0.2, 1.0, 1.2]), S=0.01)
    assert np.isnan(arr[0]) and np.isnan(arr[1])
    assert np.isfinite(arr[2]) and arr[2] > 0.0
    assert np.isnan(arr[3]) and np.isnan(arr[4])


def test_coates_and_modified_mb_guard_high_swirr():
    # Swirr >= 1 must yield 0 permeability (no free fluid), never negative squared positive
    k_coates = coates_permeability(np.array([0.2, 0.2, 0.2]), np.array([0.2, 1.0, 1.2]))
    assert k_coates[0] > 0.0
    assert k_coates[1] == pytest.approx(0.0)
    assert k_coates[2] == pytest.approx(0.0)

    # Vbwi >= phit must yield 0 permeability in modified Morris-Biggs
    k_mbm = morris_biggs_modified_permeability(
        np.array([0.2, 0.2]), np.array([0.15, 0.15]), np.array([0.05, 0.25])
    )
    assert k_mbm[0] > 0.0
    assert k_mbm[1] == pytest.approx(0.0)


def test_buckles_swirr_and_basis_conversion_roundtrip():
    phi = np.array([0.05, 0.10, 0.20, 0.30])
    sw = buckles_swirr(phi, bvw_irr=0.04, swirr_min=0.05, swirr_max=0.90)
    assert sw == pytest.approx([0.80, 0.40, 0.20, 0.04 / 0.30], rel=1e-4)

    # Total <-> Effective Swirr identity: Swirr_t = Swb + (1 - Swb) * Swirr_e
    phit = np.array([0.25, 0.22, 0.18])
    phie = np.array([0.20, 0.15, 0.10])
    sw_eff = np.array([0.15, 0.25, 0.35])
    sw_tot = convert_swirr_basis(
        sw_eff, phit, phie, from_basis="effective", to_basis="total"
    )
    # Total Swirr includes clay-bound water, so strictly > effective Swirr where phie < phit
    assert np.all(sw_tot > sw_eff)
    sw_eff_rt = convert_swirr_basis(
        sw_tot, phit, phie, from_basis="total", to_basis="effective"
    )
    assert sw_eff_rt == pytest.approx(sw_eff, abs=1e-4)


def test_calibrate_empirical_permeability_recovers_truth():
    rng = np.random.default_rng(42)
    phi = np.linspace(0.10, 0.30, 12)
    swirr = np.linspace(0.45, 0.12, 12)
    vcl = np.linspace(0.25, 0.02, 12)
    vsi = np.full_like(phi, 0.05)

    # 1. Timur prefactor + full exponent recovery
    true_k_timur = timur_permeability(phi, swirr, a=0.45, b=4.1, c=1.8)
    cal_t = calibrate_empirical_permeability(
        "timur", true_k_timur, phi, swirr=swirr, fit_exponents=True
    )
    assert cal_t["calibrated_params"]["timur_a"] == pytest.approx(0.45, rel=1e-2)
    assert cal_t["calibrated_params"]["timur_b"] == pytest.approx(4.1, rel=1e-2)
    assert cal_t["calibrated_params"]["timur_c"] == pytest.approx(1.8, rel=1e-2)
    assert cal_t["after"]["log10_rmse"] < 0.01

    # 2. Coates constant a recovery
    true_k_coates = coates_permeability(phi, swirr, a=2.5)
    cal_c = calibrate_empirical_permeability(
        "coates", true_k_coates, phi, swirr=swirr, fit_exponents=False
    )
    assert cal_c["calibrated_params"]["coates_a"] == pytest.approx(2.5, rel=1e-3)
    assert cal_c["after"]["log10_rmse"] < 1e-3

    # 3. Kozeny-Carman S recovery
    true_k_kc = kozeny_carman_permeability(phi, S=0.035)
    cal_kc = calibrate_empirical_permeability("kozeny_carman", true_k_kc, phi)
    assert cal_kc["calibrated_params"]["s"] == pytest.approx(0.035, rel=1e-3)
    assert cal_kc["after"]["log10_rmse"] < 1e-3

    # 4. Morris-Biggs C recovery (gas-like C=95)
    true_k_mb = morris_biggs_permeability(phi, 95.0, swirr)
    cal_mb = calibrate_empirical_permeability(
        "morris_biggs", true_k_mb, phi, swirr=swirr
    )
    assert cal_mb["calibrated_params"]["mb_c"] == pytest.approx(95.0, rel=1e-3)
    assert cal_mb["after"]["log10_rmse"] < 1e-3

    # 5. Choo A and B recovery
    true_k_choo = choo_permeability(vcl, vsi, phi, B=3.8, A=5e6)
    cal_ch = calibrate_empirical_permeability(
        "choo", true_k_choo, phi, vclay=vcl, vsilt=vsi, fit_exponents=True
    )
    assert cal_ch["calibrated_params"]["A"] == pytest.approx(5e6, rel=2e-2)
    assert cal_ch["calibrated_params"]["B"] == pytest.approx(3.8, rel=1e-2)
    assert cal_ch["calibrated_params"]["auto_B"] is False
    assert cal_ch["after"]["log10_rmse"] < 0.01
    _ = rng


# ---------------------------------------------------------------------------
# 2. Standalone /quick_pp/permeability/* API endpoints
# ---------------------------------------------------------------------------


def test_standalone_permeability_endpoints_fixes():
    client = TestClient(app)

    # Kozeny-Carman uses S (not swirr) and handles vectorized inputs
    r_kc = client.post(
        "/quick_pp/permeability/kozeny_carman",
        json={"S": 0.02, "data": [{"phit": 0.2}, {"phit": 0.25}]},
    )
    assert r_kc.status_code == 200, r_kc.text
    expected_kc = kozeny_carman_permeability(np.array([0.2, 0.25]), S=0.02)
    assert [row["PERM"] for row in r_kc.json()] == pytest.approx(expected_kc.tolist())

    # Choo schema preserves m, A, B, C (when B is None, m & C take effect)
    r_ch1 = client.post(
        "/quick_pp/permeability/choo",
        json={
            "m": 2.0,
            "A": 1e6,
            "C": 1.78,
            "data": [{"vclay": 0.1, "vsilt": 0.05, "phit": 0.2}],
        },
    )
    r_ch2 = client.post(
        "/quick_pp/permeability/choo",
        json={
            "m": 2.6,
            "A": 1e6,
            "C": 1.78,
            "data": [{"vclay": 0.1, "vsilt": 0.05, "phit": 0.2}],
        },
    )
    assert r_ch1.status_code == 200 and r_ch2.status_code == 200
    assert r_ch2.json()[0]["PERM"] < r_ch1.json()[0]["PERM"]

    # Coates honors phie & a
    r_co = client.post(
        "/quick_pp/permeability/coates",
        json={"a": 2.0, "data": [{"phit": 0.25, "phie": 0.18, "swirr": 0.2}]},
    )
    assert r_co.status_code == 200, r_co.text
    assert r_co.json()[0]["PERM"] == pytest.approx(
        coates_permeability(0.18, 0.2, a=2.0)
    )

    # Morris-Biggs endpoint
    r_mb = client.post(
        "/quick_pp/permeability/morris_biggs",
        json={"C": 79.0, "data": [{"phit": 0.22, "swirr": 0.18}]},
    )
    assert r_mb.status_code == 200, r_mb.text
    assert r_mb.json()[0]["PERM"] == pytest.approx(
        morris_biggs_permeability(0.22, 79.0, 0.18)
    )


# ---------------------------------------------------------------------------
# 3. Workspace single-well permeability Swirr modes, circularity & calibration
# ---------------------------------------------------------------------------


@pytest.fixture
def perm_workspace(monkeypatch):
    from contextlib import contextmanager

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from quick_pp.app.backend.services import database as db_service
    from quick_pp.database import models as db_models
    from quick_pp.database import objects as db_objects

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    db_models.Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    @contextmanager
    def _test_get_db():
        session = SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr(db_service, "get_db", _test_get_db)
    monkeypatch.setattr(ws_service, "get_db", _test_get_db)
    monkeypatch.setattr(db_service, "is_demo_mode", lambda: False)
    monkeypatch.setattr(ws_service, "is_demo_mode", lambda: False)
    monkeypatch.setattr(ws_service, "write_shared_well_cache", lambda *a, **k: None)
    db_service._merged_data_cache.clear()
    ws_service._ephemeral_well_configs.clear()

    depths = np.linspace(2000.0, 2009.0, 10)
    phit = np.linspace(0.14, 0.26, 10)
    phie = np.linspace(0.10, 0.23, 10)
    vclay = np.linspace(0.20, 0.04, 10)
    vsilt = np.full(10, 0.05)
    swirr_true = np.linspace(0.42, 0.12, 10)
    cperm = timur_permeability(phit, swirr_true, a=0.32, b=4.4, c=2.0)
    gas_flag = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)

    df = pd.DataFrame(
        {
            "WELL_NAME": ["W-PERM-1"] * 10,
            "DEPTH": depths,
            "PHIT": phit,
            "PHIE": phie,
            "VCLAY": vclay,
            "VSILT": vsilt,
            "VSHALE": vclay,
            "SWIRR": swirr_true,
            "SWI": swirr_true * 100.0,  # percent-unit NMR/log alias
            "CPERM": cperm,
            "GAS_FLAG": gas_flag,
        }
    )

    client = TestClient(app)
    created = client.post(
        "/quick_pp/database/projects",
        json={"name": "PermSwirrTest", "description": "Single well perm"},
    )
    assert created.status_code == 200, created.text
    pid = created.json()["project_id"]

    with _test_get_db() as session:
        w_obj = db_objects.Well(
            session, project_id=pid, name="W-PERM-1", uwi="W-PERM-1"
        )
        w_obj.save()
        proj = db_objects.Project.load(session, project_id=pid)
        proj.update_data(df)
        proj.save()

    yield client, pid, df
    db_service._merged_data_cache.clear()
    ws_service._ephemeral_well_configs.clear()
    engine.dispose()


def test_workspace_perm_swirr_curve_buckles_and_pct_conversion(perm_workspace):
    client, pid, df = perm_workspace
    base = f"/quick_pp/workspace/projects/{pid}/wells/W-PERM-1"

    # 1. Curve mode using fraction SWIRR
    r_curve = client.post(
        f"{base}/permeability",
        json={"method": "timur", "swirr_mode": "curve", "swirr_curve": "SWIRR"},
    )
    assert r_curve.status_code == 200, r_curve.text
    body = r_curve.json()
    assert body["swirr_info"]["mode_used"] == "curve"
    assert body["swirr_info"]["curve_used"] == "SWIRR"
    assert body["swirr_info"]["coverage_pct"] == pytest.approx(100.0)
    assert body["swirr_info"]["circularity_risk"] is False
    expected = timur_permeability(df["PHIT"].to_numpy(), df["SWIRR"].to_numpy())
    assert body["data"]["PERM"] == pytest.approx(expected.tolist(), rel=1e-4)

    # 2. Curve mode using percent-unit SWI auto-converts to fraction and matches SWIRR
    r_swi = client.post(
        f"{base}/permeability",
        json={"method": "timur", "swirr_mode": "curve", "swirr_curve": "SWI"},
    )
    assert r_swi.status_code == 200, r_swi.text
    assert r_swi.json()["data"]["PERM"] == pytest.approx(expected.tolist(), rel=1e-4)
    assert any("%" in n for n in r_swi.json()["swirr_info"]["notes"])

    # 3. Null gaps filled by constant fallback vs left null (with SWB floor on vs off)
    sw_with_nulls = df["SWIRR"].tolist()
    sw_with_nulls[0] = None
    sw_with_nulls[1] = None
    r_fill = client.post(
        f"{base}/permeability",
        json={
            "method": "timur",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
            "swirr_values": sw_with_nulls,
            "swirr_fallback": "constant",
            "swirr": 0.25,
            "depths": df["DEPTH"].tolist(),
        },
    )
    assert r_fill.status_code == 200, r_fill.text
    assert r_fill.json()["swirr_info"]["fallback_rows"] == 2
    assert r_fill.json()["swirr_info"]["coverage_pct"] == pytest.approx(80.0)
    # Row 0 has SWB = 1 - 0.10/0.14 = 0.2857 > 0.25 -> enforce_swb_floor=True clamps Swirr_t to SWB
    swb0 = 1.0 - df["PHIE"].iloc[0] / df["PHIT"].iloc[0]
    assert r_fill.json()["swirr_info"]["swb_floored_rows"] >= 1
    assert r_fill.json()["data"]["PERM"][0] == pytest.approx(
        timur_permeability(df["PHIT"].iloc[0], swb0), rel=1e-4
    )

    r_fill_raw = client.post(
        f"{base}/permeability",
        json={
            "method": "timur",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
            "swirr_values": sw_with_nulls,
            "swirr_fallback": "constant",
            "swirr": 0.25,
            "enforce_swb_floor": False,
            "depths": df["DEPTH"].tolist(),
        },
    )
    assert r_fill_raw.status_code == 200, r_fill_raw.text
    assert r_fill_raw.json()["data"]["PERM"][0] == pytest.approx(
        timur_permeability(df["PHIT"].iloc[0], 0.25), rel=1e-4
    )

    r_null = client.post(
        f"{base}/permeability",
        json={
            "method": "timur",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
            "swirr_values": sw_with_nulls,
            "swirr_fallback": "null",
            "depths": df["DEPTH"].tolist(),
        },
    )
    assert r_null.status_code == 200, r_null.text
    assert r_null.json()["data"]["PERM"][0] is None
    assert r_null.json()["data"]["PERM"][2] is not None

    # 4. Buckles mode
    r_buckles = client.post(
        f"{base}/permeability",
        json={"method": "coates", "swirr_mode": "buckles", "bvw_irr": 0.04},
    )
    assert r_buckles.status_code == 200, r_buckles.text
    assert r_buckles.json()["swirr_info"]["mode_used"] == "buckles"
    exp_sw_b = buckles_swirr(df["PHIT"].to_numpy(), 0.04)
    exp_k_b = coates_permeability(df["PHIT"].to_numpy(), exp_sw_b)
    assert r_buckles.json()["data"]["PERM"] == pytest.approx(exp_k_b.tolist(), rel=1e-4)


def test_workspace_perm_swirr_circularity_and_basis_alignment(perm_workspace):
    client, pid, df = perm_workspace
    base = f"/quick_pp/workspace/projects/{pid}/wells/W-PERM-1"

    # Simulate SWIRR having been generated from empirical PERM -> circularity_risk=True
    ws_service._record_well_model_config(
        pid,
        "W-PERM-1",
        {
            "swirr_provenance": {
                "source": "scal_swirr_apply",
                "perm_col_used": "PERM",
                "sat_basis": "total",
            }
        },
        persist_db=False,
    )
    r_circ = client.post(
        f"{base}/permeability",
        json={
            "method": "timur",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
            "sat_basis": "effective",
        },
    )
    assert r_circ.status_code == 200, r_circ.text
    si = r_circ.json()["swirr_info"]
    assert si["circularity_risk"] is True
    assert any("Circularity" in w for w in si["warnings"])
    # Provenance sat_basis='total' vs active sat_basis='effective' triggers automatic basis alignment
    assert si["basis_converted"] is True
    assert si["source_basis"] == "total"
    assert si["target_basis"] == "effective"

    # When provenance perm_col_used is core-calibrated PERM_TRANS -> circularity_risk=False
    ws_service._record_well_model_config(
        pid,
        "W-PERM-1",
        {
            "swirr_provenance": {
                "source": "scal_swirr_apply",
                "perm_col_used": "PERM_TRANS",
                "sat_basis": "effective",
            }
        },
        persist_db=False,
    )
    r_clean = client.post(
        f"{base}/permeability",
        json={
            "method": "timur",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
            "sat_basis": "effective",
        },
    )
    assert r_clean.status_code == 200, r_clean.text
    assert r_clean.json()["swirr_info"]["circularity_risk"] is False
    assert r_clean.json()["swirr_info"]["basis_converted"] is False


def test_workspace_perm_morris_biggs_auto_and_core_calibration(perm_workspace):
    client, pid, df = perm_workspace
    base = f"/quick_pp/workspace/projects/{pid}/wells/W-PERM-1"

    # Morris-Biggs auto fluid switches C=250 (oil, first 5 rows) vs C=79 (gas, last 5 rows)
    r_mb = client.post(
        f"{base}/permeability",
        json={
            "method": "morris_biggs",
            "mb_fluid": "auto",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
        },
    )
    assert r_mb.status_code == 200, r_mb.text
    body = r_mb.json()
    assert "5/10 gas" in body["mb_fluid_summary"]
    exp_oil = morris_biggs_permeability(df["PHIT"].iloc[0], 250.0, df["SWIRR"].iloc[0])
    exp_gas = morris_biggs_permeability(df["PHIT"].iloc[9], 79.0, df["SWIRR"].iloc[9])
    assert body["data"]["PERM"][0] == pytest.approx(exp_oil, rel=1e-4)
    assert body["data"]["PERM"][9] == pytest.approx(exp_gas, rel=1e-4)

    # Core calibration endpoint recovers Timur prefactor a = 0.32 from CPERM
    r_cal = client.post(
        f"{base}/permeability/calibrate",
        json={
            "method": "timur",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
            "fit_exponents": False,
        },
    )
    assert r_cal.status_code == 200, r_cal.text
    cal_body = r_cal.json()
    assert cal_body["count"] == 10
    assert cal_body["calibrated_params"]["timur_a"] == pytest.approx(0.32, rel=1e-3)
    assert cal_body["after"]["log10_rmse"] < 1e-3
    assert abs(cal_body["after"]["log10_bias"]) < 1e-3

    # Permeability comparison returns aligned driver curves (swirr_used, vclay, vsilt, gas_mask)
    r_comp = client.post(
        f"{base}/permeability_comparison",
        json={
            "method": "morris_biggs",
            "mb_fluid": "auto",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
        },
    )
    assert r_comp.status_code == 200, r_comp.text
    cb = r_comp.json()
    assert cb["swirr_used"] == pytest.approx(df["SWIRR"].tolist(), rel=1e-4)
    assert cb["vclay"] == pytest.approx(df["VCLAY"].tolist(), rel=1e-4)
    assert cb["vsilt"] == pytest.approx(df["VSILT"].tolist(), rel=1e-4)
    assert cb["gas_mask"] == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        True,
        True,
    ]
    assert cb["porosity_curve"] == "PHIT"
    assert cb["sat_basis"] == "total"
    assert "5/10 gas" in (cb["mb_fluid_summary"] or "")
    assert "morris_biggs_modified" in cb["curves"]


def test_buckles_effective_basis_conversion_and_shale_swb_floor(perm_workspace):
    """P0 #1: Effective Buckles BVW_irr converts properly to total basis and never explodes in shale."""
    client, pid, df = perm_workspace
    base = f"/quick_pp/workspace/projects/{pid}/wells/W-PERM-1"

    # Inject a pure-shale row (PHIT=0.25, PHIE=0.01 -> SWB=0.96) via fallback arrays
    phit_s = df["PHIT"].tolist()
    phie_s = df["PHIE"].tolist()
    phit_s[0] = 0.25
    phie_s[0] = 0.01

    # 1. Buckles calibrated on effective PHIE*SWE (swirr_basis='effective') evaluated on total PHIT
    r_eff_b = client.post(
        f"{base}/permeability",
        json={
            "method": "coates",
            "swirr_mode": "buckles",
            "swirr_basis": "effective",
            "bvw_irr": 0.035,
            "sat_basis": "total",
            "save_swirr_curve": True,
            "depths": df["DEPTH"].tolist(),
            "phit": phit_s,
            "phie": phie_s,
        },
    )
    assert r_eff_b.status_code == 200, r_eff_b.text
    body = r_eff_b.json()
    si = body["swirr_info"]
    assert si["basis_converted"] is True
    assert si["source_basis"] == "effective"
    assert si["target_basis"] == "total"
    # Pure shale row 0 must have Swirr_t >= 0.96 -> near-zero Coates perm (< 0.1 mD, never 10,000+ mD)
    assert body["swirr_used"][0] >= 0.96
    assert body["data"]["PERM"][0] < 0.1
    # P1 #5: SWIRR_BUCKLES curve emitted cleanly without touching SWIRR
    assert body["swirr_buckles_emitted"] is True
    assert "SWIRR_BUCKLES" in body["data"]
    assert body["data"]["SWIRR_BUCKLES"][0] == pytest.approx(
        body["swirr_used"][0], rel=1e-4
    )

    # 2. Even when Buckles runs directly on total basis, enforce_swb_floor protects pure shale
    r_tot_b = client.post(
        f"{base}/permeability",
        json={
            "method": "timur",
            "swirr_mode": "buckles",
            "swirr_basis": "total",
            "bvw_irr": 0.04,
            "sat_basis": "total",
            "enforce_swb_floor": True,
            "depths": df["DEPTH"].tolist(),
            "phit": phit_s,
            "phie": phie_s,
        },
    )
    assert r_tot_b.status_code == 200, r_tot_b.text
    tb = r_tot_b.json()
    assert tb["swirr_info"]["swb_floored_rows"] >= 1
    assert tb["swirr_used"][0] >= 0.96
    # Without SWB floor, timur(0.25, 0.04/0.25=0.16) would be ~752 mD; with SWB floor (~0.96) it's ~21 mD
    assert tb["data"]["PERM"][0] < 30.0


def test_calibrate_collinearity_guard_under_buckles_and_mb_auto():
    """P0 #2 & #3: Collinear Buckles Swirr holds c fixed; Morris-Biggs auto notes mixed gas/oil plugs."""
    phi = np.linspace(0.10, 0.30, 12)
    # Pure Buckles hyperbola: log(Swirr) is perfectly collinear with -log(phi)
    swirr_buckles = buckles_swirr(phi, bvw_irr=0.03, swirr_min=0.02, swirr_max=0.99)

    true_k_t = timur_permeability(phi, swirr_buckles, a=0.25, b=4.0, c=2.0)
    cal_t = calibrate_empirical_permeability(
        "timur", true_k_t, phi, swirr=swirr_buckles, fit_exponents=True
    )
    assert (
        "timur_c" not in cal_t["calibrated_params"]
    )  # c held fixed due to collinearity
    assert any("collinear" in n.lower() for n in cal_t["notes"])
    assert cal_t["after"]["log10_rmse"] < 0.01

    true_k_c = coates_permeability(phi, swirr_buckles, a=1.8, b=2.2, c=2.0)
    cal_c = calibrate_empirical_permeability(
        "coates", true_k_c, phi, swirr=swirr_buckles, fit_exponents=True
    )
    assert "coates_c" not in cal_c["calibrated_params"]
    assert any("collinear" in n.lower() for n in cal_c["notes"])
    assert cal_c["after"]["log10_rmse"] < 0.02

    # Morris-Biggs auto with mixed oil/gas plugs records truthful before RMSE and emits a note
    mb_c_arr = np.array([250.0] * 6 + [79.0] * 6)
    true_k_mb = morris_biggs_permeability(phi, mb_c_arr, swirr_buckles)
    cal_mb = calibrate_empirical_permeability(
        "morris_biggs", true_k_mb, phi, swirr=swirr_buckles, mb_c_array=mb_c_arr
    )
    assert cal_mb["before"]["log10_rmse"] < 1e-3
    assert any("mixed oil/gas" in n.lower() for n in cal_mb["notes"])


def test_modified_morris_biggs_bounds_and_carbonate_matrix_porosity(perm_workspace):
    """P1 #6, P2 #8, P2 #9: Modified Morris-Biggs, physical PERM clamping, and carbonate PHI_VUG guard."""
    client, pid, df = perm_workspace
    base = f"/quick_pp/workspace/projects/{pid}/wells/W-PERM-1"

    # 1. Modified Morris-Biggs endpoint + calibration
    r_mbm = client.post(
        f"{base}/permeability",
        json={
            "method": "morris_biggs_modified",
            "mbm_c": 120.0,
            "swirr_mode": "buckles",
            "bvw_irr": 0.04,
            "perm_min": 0.01,
            "perm_max": 5000.0,
        },
    )
    assert r_mbm.status_code == 200, r_mbm.text
    perms = [v for v in r_mbm.json()["data"]["PERM"] if v is not None]
    assert perms and min(perms) >= 0.01 - 1e-9 and max(perms) <= 5000.0 + 1e-9

    r_mbm_cal = client.post(
        f"{base}/permeability/calibrate",
        json={
            "method": "morris_biggs_modified",
            "swirr_mode": "curve",
            "swirr_curve": "SWIRR",
        },
    )
    assert r_mbm_cal.status_code == 200, r_mbm_cal.text
    assert "mbm_c" in r_mbm_cal.json()["calibrated_params"]

    # 2. Carbonate matrix porosity (PHIT - PHI_VUG) reduces predicted permeability vs total PHIT
    from quick_pp.app.backend.services import database as db_service

    with ws_service.get_db() as session:
        from quick_pp.database import objects as db_objects

        proj = db_objects.Project.load(session, project_id=pid)
        df_vug = df.copy()
        df_vug["PHI_VUG"] = 0.05
        proj.update_data(df_vug)
        proj.save()
    db_service._merged_data_cache.clear()

    r_tot = client.post(
        f"{base}/permeability",
        json={
            "method": "timur",
            "lithology_model": "carbonate",
            "use_matrix_porosity": False,
            "swirr_mode": "constant",
            "swirr": 0.2,
            "enforce_swb_floor": False,
        },
    )
    r_mat = client.post(
        f"{base}/permeability",
        json={
            "method": "timur",
            "lithology_model": "carbonate",
            "use_matrix_porosity": True,
            "swirr_mode": "constant",
            "swirr": 0.2,
            "enforce_swb_floor": False,
        },
    )
    assert r_tot.status_code == 200 and r_mat.status_code == 200
    assert r_mat.json()["matrix_porosity_used"] is True
    assert r_mat.json()["data"]["PERM"][5] < r_tot.json()["data"]["PERM"][5]


def test_choo_continuous_m_core_and_calibration():
    """choo_permeability and calibrate_empirical_permeability support depth-varying m(z) arrays."""
    phi = np.array([0.12, 0.18, 0.24, 0.28])
    vcl = np.array([0.12, 0.08, 0.05, 0.02])
    vsi = np.array([0.06, 0.05, 0.04, 0.02])
    m_arr = np.array([2.15, 1.95, 1.80, 1.70])

    k_vec = choo_permeability(vcl, vsi, phi, B=None, A=2.5e6, C=1.78, m=m_arr)
    k_expected = np.array(
        [
            choo_permeability(
                vcl[i], vsi[i], phi[i], B=None, A=2.5e6, C=1.78, m=m_arr[i]
            )
            for i in range(len(phi))
        ]
    )
    assert k_vec == pytest.approx(k_expected, rel=1e-9)

    # Scalar inputs still return float
    k_scalar = choo_permeability(0.05, 0.05, 0.20, B=None, A=1e6, C=1.78, m=2.0)
    assert isinstance(k_scalar, float)

    # NaN in m yields NaN permeability on that row without corrupting valid rows
    m_with_nan = np.array([2.15, np.nan, 1.80, 1.70])
    k_nan = choo_permeability(vcl, vsi, phi, B=None, A=2.5e6, C=1.78, m=m_with_nan)
    assert np.isnan(k_nan[1])
    assert np.all(np.isfinite(k_nan[[0, 2, 3]]))

    # Calibration with fit_exponents=False recovers A exactly under continuous m(z)
    cal = calibrate_empirical_permeability(
        "choo",
        k_vec,
        phi,
        vclay=vcl,
        vsilt=vsi,
        m_array=m_arr,
        fit_exponents=False,
        current_params={"A": 1e6, "m": 2.0, "C": 1.78, "auto_B": True},
    )
    assert cal["calibrated_params"]["A"] == pytest.approx(2.5e6, rel=1e-3)
    assert cal["after"]["log10_rmse"] < 1e-3


def test_workspace_choo_continuous_m_opt_in_and_fallback(perm_workspace):
    """Workspace Choo permeability wires Step 4 M_CALC only when opt-in use_continuous_m=True and auto_B=True."""
    client, pid, df = perm_workspace
    base = f"/quick_pp/workspace/projects/{pid}/wells/W-PERM-1"

    n = len(df)
    m_vals = np.linspace(1.75, 2.25, n)
    m_list: list[float | None] = [round(float(v), 4) for v in m_vals]
    # Leave row 3 null to verify scalar-m fallback on missing M_CALC rows
    m_list[3] = None

    # 1. Opt-in disabled (default): constant m=2.0 is used even if m_calc is provided
    r_const = client.post(
        f"{base}/permeability",
        json={
            "method": "choo",
            "auto_B": True,
            "use_continuous_m": False,
            "m": 2.0,
            "C": 1.78,
            "A": 1e6,
            "depths": df["DEPTH"].tolist(),
            "m_calc": m_list,
        },
    )
    assert r_const.status_code == 200, r_const.text
    body_const = r_const.json()
    assert body_const["choo_continuous_m_used"] is False
    assert body_const["choo_b_p10"] is None
    assert body_const["choo_b_effective"] == pytest.approx(
        2.0 * ((2.0 / 1.78) + 1.0) + 2.0, abs=1e-3
    )

    # 2. Opt-in enabled: M_CALC drives per-sample B(z), with row 3 falling back to scalar m=2.0
    r_cont = client.post(
        f"{base}/permeability",
        json={
            "method": "choo",
            "auto_B": True,
            "use_continuous_m": True,
            "m": 2.0,
            "C": 1.78,
            "A": 1e6,
            "depths": df["DEPTH"].tolist(),
            "m_calc": m_list,
        },
    )
    assert r_cont.status_code == 200, r_cont.text
    body_cont = r_cont.json()
    assert body_cont["choo_continuous_m_used"] is True
    assert body_cont["choo_b_p10"] is not None
    assert body_cont["choo_b_p90"] is not None
    assert (
        body_cont["choo_b_p10"]
        < body_cont["choo_b_effective"]
        < body_cont["choo_b_p90"]
    )

    p_const = body_const["data"]["PERM"]
    p_cont = body_cont["data"]["PERM"]
    # Shallow row (m=1.75 < 2.0) -> lower B -> higher perm; deep row (m=2.25 > 2.0) -> higher B -> lower perm
    assert p_cont[0] > p_const[0]
    assert p_cont[-1] < p_const[-1]
    # Null M_CALC row falls back exactly to constant m=2.0
    assert p_cont[3] == pytest.approx(p_const[3], rel=1e-6)

    # 3. Explicit B (auto_B=False) ignores use_continuous_m
    r_manual_b = client.post(
        f"{base}/permeability",
        json={
            "method": "choo",
            "auto_B": False,
            "use_continuous_m": True,
            "m": 2.0,
            "B": 3.5,
            "C": 1.78,
            "A": 1e6,
            "depths": df["DEPTH"].tolist(),
            "m_calc": m_list,
        },
    )
    assert r_manual_b.status_code == 200, r_manual_b.text
    assert r_manual_b.json()["choo_continuous_m_used"] is False
    assert r_manual_b.json()["choo_b_effective"] == pytest.approx(3.5, abs=1e-4)

    # 4. Comparison endpoint respects use_continuous_m for Choo
    r_cmp = client.post(
        f"{base}/permeability_comparison",
        json={
            "method": "choo",
            "auto_B": True,
            "use_continuous_m": True,
            "m": 2.0,
            "C": 1.78,
            "A": 1e6,
            "depths": df["DEPTH"].tolist(),
            "m_calc": m_list,
        },
    )
    assert r_cmp.status_code == 200, r_cmp.text
    assert r_cmp.json()["curves"]["choo"] == pytest.approx(p_cont, rel=1e-6)

    # 5. Calibration endpoint respects use_continuous_m when fit_exponents=False
    r_cal = client.post(
        f"{base}/permeability/calibrate",
        json={
            "method": "choo",
            "auto_B": True,
            "use_continuous_m": True,
            "m": 2.0,
            "C": 1.78,
            "A": 1e6,
            "fit_exponents": False,
            "depths": df["DEPTH"].tolist(),
            "m_calc": m_list,
        },
    )
    assert r_cal.status_code == 200, r_cal.text
    assert "A" in r_cal.json()["calibrated_params"]
