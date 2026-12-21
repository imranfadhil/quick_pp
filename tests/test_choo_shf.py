"""Choo (2010) dual-water saturation-height function (SPWLA-2010-68417, eqs. 16-23)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quick_pp.constants import LEVERETT_J_CONST
from quick_pp.core.errors import InsufficientDataError, PhysicalBoundsError
from quick_pp.core_analysis import (
    CHOO_SWB_MIN,
    estimate_choo_fwl_from_swt,
    sw_shf_choo,
)

GAS = {"ift": 26.0, "theta": 0.0, "gw": 1.0, "ghc": 0.25}
FWL_FT = 10_000.0


def _paper_sw(perm, phit, phie, h_ft, b0, ift, theta, gw, ghc):
    """Independent evaluation of Choo (2010) eqs. 16-23 in field units."""
    swb = min(max(1.0 - phie / phit, 0.001), 1.0)
    pc = h_ft * (gw - ghc) * 0.433
    j = (
        LEVERETT_J_CONST
        * pc
        / (ift * math.cos(math.radians(theta)))
        * math.sqrt(perm / phit)
    )
    log_je = (2 * b0 - 1) * math.log10(1 + 1 / swb) + math.log10(1 + swb)
    b = b0 * math.log10(1 + 1 / swb) / 3
    return min(10**log_je / j**b, 1.0)


@pytest.mark.parametrize("swb", [0.001, 0.05, 0.2, 0.6])
def test_matches_paper_equations(swb):
    phit = 0.25
    phie = phit * (1 - swb)
    sw = sw_shf_choo(500.0, phit, phie, FWL_FT - 200.0, FWL_FT, b0=0.4, **GAS)
    assert sw == pytest.approx(
        _paper_sw(500.0, phit, phie, 200.0, 0.4, **GAS), rel=1e-9
    )


def test_clean_rock_uses_baseline_exponent_b0():
    # Eq. 22 floor: Swb = 0.001 gives log10(1 + 1/Swb) ~= 3, so b == b0 (eq. 20).
    assert CHOO_SWB_MIN == 0.001
    assert 0.4 * math.log10(1 + 1 / CHOO_SWB_MIN) / 3 == pytest.approx(0.4, abs=1e-4)
    clean = sw_shf_choo(500.0, 0.25, 0.25, FWL_FT - 200.0, FWL_FT, **GAS)
    floor = sw_shf_choo(500.0, 0.25, 0.25 * (1 - 0.001), FWL_FT - 200.0, FWL_FT, **GAS)
    assert clean == pytest.approx(floor, rel=1e-9)
    # Regression: the former 1e-6 floor doubled b and gave Sw ~0.005 here.
    assert clean == pytest.approx(0.0703, abs=5e-4)


def test_at_and_below_fwl_is_fully_water_saturated():
    sw = sw_shf_choo(
        np.full(3, 500.0),
        np.full(3, 0.25),
        np.full(3, 0.22),
        np.array([FWL_FT, FWL_FT + 10.0, FWL_FT - 0.01]),
        FWL_FT,
        **GAS,
    )
    assert sw[0] == 1.0 and sw[1] == 1.0
    assert sw[2] == 1.0  # just above FWL: below entry height, Je/J^b > 1


def test_monotonic_with_height_and_clay_bound_water():
    depths = FWL_FT - np.array([20.0, 50.0, 100.0, 300.0, 800.0])
    sw = sw_shf_choo(
        np.full(5, 300.0), np.full(5, 0.22), np.full(5, 0.20), depths, FWL_FT, **GAS
    )
    assert np.all(np.diff(sw) <= 0.0)
    clean = sw_shf_choo(300.0, 0.22, 0.22, FWL_FT - 300.0, FWL_FT, **GAS)
    shaly = sw_shf_choo(300.0, 0.22, 0.15, FWL_FT - 300.0, FWL_FT, **GAS)
    assert shaly > clean


def test_metric_depths_match_imperial():
    h_m = 60.0
    sw_m = sw_shf_choo(300.0, 0.22, 0.20, 3000.0 - h_m, 3000.0, unit="metric", **GAS)
    sw_ft = sw_shf_choo(300.0, 0.22, 0.20, FWL_FT - h_m * 3.28084, FWL_FT, **GAS)
    assert sw_m == pytest.approx(sw_ft, rel=1e-9)


def test_nan_and_invalid_inputs_propagate_as_nan():
    sw = sw_shf_choo(
        np.array([300.0, np.nan, 0.0, 300.0, 300.0, 300.0]),
        np.array([0.22, 0.22, 0.22, np.nan, 0.22, 1.2]),
        np.array([0.20, 0.20, 0.20, 0.20, 0.30, 0.20]),
        np.array([FWL_FT - 100.0] * 5 + [FWL_FT - 100.0]),
        FWL_FT,
        **GAS,
    )
    assert np.isfinite(sw[0])
    assert np.all(np.isnan(sw[1:]))
    depth_nan = sw_shf_choo(300.0, 0.22, 0.20, np.nan, FWL_FT, **GAS)
    assert math.isnan(depth_nan)


@pytest.mark.parametrize(
    "override",
    [
        {"ift": 0.0},
        {"theta": 90.0},
        {"theta": -5.0},
        {"ghc": 1.0},
        {"gw": float("inf")},
        {"ghc": float("-inf")},
        {"b0": 0.0},
    ],
)
def test_invalid_parameters_raise(override):
    params = {**GAS, "b0": 0.4, **override}
    with pytest.raises(PhysicalBoundsError):
        sw_shf_choo(300.0, 0.22, 0.20, FWL_FT - 100.0, FWL_FT, **params)


def test_estimate_choo_fwl_from_swt_recovers_transition_and_hdt_fwl():
    tvdss_m = np.linspace(2350.0, 2520.0, 60)
    perm = np.full(60, 150.0)
    phit = np.full(60, 0.22)
    phie = np.full(60, 0.19)
    true_fwl_m = 2500.0
    swt = sw_shf_choo(
        perm,
        phit,
        phie,
        tvdss_m,
        true_fwl_m,
        ift=30.0,
        theta=0.0,
        gw=1.02,
        ghc=0.75,
        b0=0.4,
        unit="metric",
    )

    est = estimate_choo_fwl_from_swt(
        perm,
        phit,
        phie,
        tvdss_m,
        swt,
        ift=30.0,
        theta=0.0,
        gw=1.02,
        ghc=0.75,
        b0=0.4,
        unit="metric",
    )
    assert est["fwl"] == pytest.approx(true_fwl_m, abs=0.2)
    assert est["rmse"] < 0.002
    assert est["n_transition"] >= 3
    assert not est["poorly_constrained"]

    # High-column HDT interval with no transition points flags poorly_constrained
    hdt_z = np.linspace(1900.0, 1930.0, 20)
    hdt_k = np.full(20, 500.0)
    hdt_pt = np.full(20, 0.25)
    hdt_pe = np.full(20, 0.245)
    hdt_sw = sw_shf_choo(
        hdt_k,
        hdt_pt,
        hdt_pe,
        hdt_z,
        2300.0,
        ift=26.0,
        theta=0.0,
        gw=1.0,
        ghc=0.25,
        b0=0.4,
        unit="metric",
    )
    est_hdt = estimate_choo_fwl_from_swt(
        hdt_k,
        hdt_pt,
        hdt_pe,
        hdt_z,
        hdt_sw,
        ift=26.0,
        theta=0.0,
        gw=1.0,
        ghc=0.25,
        b0=0.4,
        unit="metric",
    )
    assert est_hdt["poorly_constrained"] is True
    assert est_hdt["warnings"]


def test_estimate_choo_fwl_rejects_fully_wet_interval():
    z = np.linspace(2400.0, 2450.0, 15)
    with pytest.raises(InsufficientDataError):
        estimate_choo_fwl_from_swt(
            np.full(15, 200.0),
            np.full(15, 0.22),
            np.full(15, 0.20),
            z,
            np.full(15, 0.99),
            ift=30.0,
            theta=0.0,
            gw=1.0,
            ghc=0.75,
        )


def test_v1_choo_shf_crosscheck_endpoint_fixed_estimated_zonal_and_strict_tvdss(
    monkeypatch,
):
    import pandas as pd
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from quick_pp.app.backend.api.v1 import deps as v1_deps
    from quick_pp.app.backend.api.v1.routers import choo_shf as choo_shf_router
    from quick_pp.app.backend.main import app
    from quick_pp.app.backend.services import database as db_service
    from quick_pp.app.backend.services import workspace as ws_service
    from quick_pp.app.backend.utils import auth as auth_mod
    from quick_pp.app.backend.utils import db as utils_db
    from quick_pp.database.models import Base
    from quick_pp.database.objects import Project, Well

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    class _DummyCtx:
        def __enter__(self):
            return session

        def __exit__(self, exc_type, exc, tb):
            return False

    for mod in (db_service, ws_service, v1_deps, choo_shf_router, auth_mod, utils_db):
        monkeypatch.setattr(mod, "get_db", lambda: _DummyCtx())
    monkeypatch.setattr(auth_mod, "bootstrap_default_admin", lambda: None)
    db_service.invalidate_well_cache()

    # Build a synthetic two-zone well with distinct FWLs in two pressure systems
    n = 40
    depth = np.linspace(2000.0, 2195.0, n)
    tvdss = depth - 25.0
    perm = np.full(n, 180.0)
    phit = np.full(n, 0.22)
    phie = np.full(n, 0.19)
    fwl_a = 2075.0
    fwl_b = 2165.0
    swt = np.concatenate(
        [
            sw_shf_choo(
                perm[:20],
                phit[:20],
                phie[:20],
                tvdss[:20],
                fwl_a,
                ift=30.0,
                theta=0.0,
                gw=1.02,
                ghc=0.75,
                b0=0.4,
                unit="metric",
            ),
            sw_shf_choo(
                perm[20:],
                phit[20:],
                phie[20:],
                tvdss[20:],
                fwl_b,
                ift=30.0,
                theta=0.0,
                gw=1.02,
                ghc=0.75,
                b0=0.4,
                unit="metric",
            ),
        ]
    )

    proj = Project(db_session=session, name="choo_shf_v1_test")
    proj.save()
    pid = proj.project_id

    well_a = Well(db_session=session, project_id=pid, name="Well-ChooShf", uwi="CHOO-1")
    well_a.save()
    well_no_tvd = Well(
        db_session=session, project_id=pid, name="Well-NoTvdss", uwi="CHOO-2"
    )
    well_no_tvd.save()

    df_all = pd.concat(
        [
            pd.DataFrame(
                {
                    "WELL_NAME": ["Well-ChooShf"] * n,
                    "DEPTH": depth,
                    "TVDSS": tvdss,
                    "PERM": perm,
                    "PHIT": phit,
                    "PHIE": phie,
                    "SWT": swt,
                }
            ),
            pd.DataFrame(
                {
                    "WELL_NAME": ["Well-NoTvdss"] * n,
                    "DEPTH": depth,
                    "PERM": perm,
                    "PHIT": phit,
                    "PHIE": phie,
                    "SWT": swt,
                }
            ),
        ],
        ignore_index=True,
    )
    proj.update_data(df_all)
    proj.save()
    well_a.add_formation_tops(
        [
            {"name": "Zone-A", "depth": 2000.0, "pressure_system": "Sys-A"},
            {"name": "Zone-B", "depth": 2100.0, "pressure_system": "Sys-B"},
        ]
    )
    well_a.add_fluid_contacts(
        [
            {
                "contact_type": "FWL",
                "name": "Sys-A FWL",
                "depth": fwl_a + 25.0,
                "tvdss": fwl_a,
                "zone": "Zone-A",
            }
        ]
    )
    session.commit()
    db_service.invalidate_well_cache()

    try:
        client = TestClient(app)
        url = f"/api/v1/permeability/projects/{pid}/wells/Well-ChooShf/choo-shf"

        # 1. Fixed per-system FWL reproduces SWT exactly and saves SW_CHOO without touching SWT
        r_fixed = client.post(
            url,
            json={
                "group_by_zone": True,
                "fwl_by_zone": {"Sys-A": fwl_a, "Sys-B": fwl_b},
                "b0": 0.4,
                "gw": 1.02,
                "ghc": 0.75,
                "ift": 30.0,
                "theta": 0.0,
                "perm_method": "timur",
                "save": True,
            },
        )
        assert r_fixed.status_code == 200, r_fixed.text
        body = r_fixed.json()
        assert body["group_mode"] == "pressure_system"
        assert body["metrics"]["rmse"] < 1e-3
        assert body["metrics"]["within_10su_pct"] == 100.0
        assert body["saved"] is True and body["saved_rows"] == n
        assert any("circular" in w.lower() for w in body["warnings"])

        # 2. Per-system FWL estimation from SWT recovers both FWLs and reports delta vs stored contact
        r_est = client.post(
            url,
            json={
                "group_by_zone": True,
                "estimate_fwl": True,
                "b0": 0.4,
                "gw": 1.02,
                "ghc": 0.75,
                "ift": 30.0,
                "theta": 0.0,
            },
        )
        assert r_est.status_code == 200, r_est.text
        est_body = r_est.json()
        assert est_body["fwl_by_group_m"]["Sys-A"] == pytest.approx(fwl_a, abs=0.5)
        assert est_body["fwl_by_group_m"]["Sys-B"] == pytest.approx(fwl_b, abs=0.5)
        sys_a_res = next(g for g in est_body["group_results"] if g["group"] == "Sys-A")
        assert sys_a_res["contact_fwl_m"] == pytest.approx(fwl_a)
        assert abs(sys_a_res["delta_fwl_m"]) <= 0.5

        # 3. Missing TVDSS strictly fails with RFC 7807 MissingDatumError (HTTP 422), never uses MD
        r_no_tvd = client.post(
            f"/api/v1/permeability/projects/{pid}/wells/Well-NoTvdss/choo-shf",
            json={"fwl_tvdss": 2100.0},
        )
        assert r_no_tvd.status_code == 422
        assert r_no_tvd.json()["error_code"] == "MISSING_TVDSS_DATUM"
    finally:
        session.close()
