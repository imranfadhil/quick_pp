"""Unit and backend API tests for log-derived Pseudo-J SHF calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import rock_typing as rt_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.core_analysis import (
    calc_pseudo_j,
    fit_pseudo_j_params,
    leverett_j,
    sw_shf_pseudo_j,
)
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well


def test_calc_pseudo_j_both_formulations_and_units():
    """Verify buoyancy-Leverett and simplified-height Pseudo-J formulations and metric/imperial scaling."""
    fwl = 2500.0
    tvdss = np.array([2450.0, 2480.0, 2500.0, 2510.0])  # h = 50, 20, 0, -10
    perm = np.array([100.0, 25.0, 50.0, 50.0])
    poro = np.array([0.25, 0.20, 0.20, 0.20])

    j_metric = calc_pseudo_j(
        tvdss,
        fwl,
        perm,
        poro,
        gw=1.05,
        ghc=0.80,
        ift=30.0,
        theta=30.0,
        unit="metric",
        formulation="leverett_pc",
    )
    j_imperial = calc_pseudo_j(
        tvdss,
        fwl,
        perm,
        poro,
        gw=1.05,
        ghc=0.80,
        ift=30.0,
        theta=30.0,
        unit="imperial",
        formulation="leverett_pc",
    )

    assert np.isfinite(j_metric[0]) and np.isfinite(j_metric[1])
    assert np.isnan(j_metric[2]) and np.isnan(j_metric[3])

    # Metric Pc = 3.28084 * Imperial Pc for same numerical height
    np.testing.assert_allclose(j_metric[:2] / j_imperial[:2], 3.28084, rtol=1e-5)

    # Cross-check directly against leverett_j
    pc_0 = 50.0 * (1.05 - 0.80) * 0.433 * 3.28084
    expected_j0 = leverett_j(pc_0, 30.0, 30.0, 100.0, 0.25)
    np.testing.assert_allclose(j_metric[0], expected_j0, rtol=1e-6)

    # Simplified height formulation: J_pseudo = h * sqrt(k / phi)
    j_height = calc_pseudo_j(
        tvdss, fwl, perm, poro, unit="metric", formulation="height"
    )
    np.testing.assert_allclose(j_height[0], 50.0 * np.sqrt(100.0 / 0.25), rtol=1e-6)
    np.testing.assert_allclose(j_height[1], 20.0 * np.sqrt(25.0 / 0.20), rtol=1e-6)
    assert np.isnan(j_height[2]) and np.isnan(j_height[3])


@pytest.mark.parametrize("formulation", ["leverett_pc", "height"])
def test_fit_and_invert_pseudo_j_recovery(formulation: str):
    """Verify fit_pseudo_j_params recovers synthetic power-law (a, b) and sw_shf_pseudo_j inverts it accurately."""
    rng = np.random.default_rng(42)
    fwl = 2200.0
    depths = np.linspace(2140.0, 2198.0, 140)
    poro = np.clip(rng.normal(0.18, 0.02, size=len(depths)), 0.12, 0.24)
    perm = 10.0 ** (
        10.0 * poro - 0.8
    )  # ~10-40 mD so transition zone spans Sw in [0.1, 0.9]

    true_a = 0.28 if formulation == "leverett_pc" else 180.0
    true_b = 0.65

    j_true = calc_pseudo_j(
        depths,
        fwl,
        perm,
        poro,
        gw=1.05,
        ghc=0.78,
        ift=30.0,
        theta=30.0,
        unit="metric",
        formulation=formulation,
    )
    sw_true = sw_shf_pseudo_j(
        perm=perm,
        poro=poro,
        depth=depths,
        fwl=fwl,
        a=true_a,
        b=true_b,
        gw=1.05,
        ghc=0.78,
        ift=30.0,
        theta=30.0,
        unit="metric",
        formulation=formulation,
        clip=True,
    )

    mask = (sw_true > 0.05) & (sw_true < 0.90) & np.isfinite(j_true)
    df = pd.DataFrame(
        {
            "ROCK_FLAG": np.ones(int(mask.sum()), dtype=int),
            "SW": sw_true[mask],
            "J_PSEUDO": j_true[mask],
        }
    )

    fit_out = fit_pseudo_j_params(
        df,
        sat_col="SW",
        j_col="J_PSEUDO",
        rock_flag_col="ROCK_FLAG",
        fit_scope="per_rt",
        formulation=formulation,
        use_binning=True,
        n_bins=20,
    )
    assert "1" in fit_out["fits"]
    f1 = fit_out["fits"]["1"]
    np.testing.assert_allclose(f1["a"], true_a, rtol=0.12)
    np.testing.assert_allclose(f1["b"], true_b, rtol=0.12)
    assert f1["sw_rmse"] < 0.03
    assert f1["r2"] > 0.95
    assert len(fit_out["binned_points"]) >= 5


@pytest.fixture
def pseudo_j_client(monkeypatch):
    """Isolated in-memory SQLite project with TVDSS, PHIE/SWE, PHIT/SWT, PERM (without PERM_TRANS initially)."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    proj = Project(db_session=session, name="pseudo_j_test_proj")
    proj.save()

    fwl = 2100.0
    depths = np.linspace(2020.0, 2110.0, 90)
    phit = np.full_like(depths, 0.22)
    phie = np.full_like(depths, 0.18)
    perm_trans = np.full_like(depths, 35.0)
    vsh = np.full_like(depths, 0.12)

    swe = sw_shf_pseudo_j(
        perm=perm_trans,
        poro=phie,
        depth=depths,
        fwl=fwl,
        a=0.25,
        b=0.55,
        gw=1.05,
        ghc=0.80,
        ift=30.0,
        theta=30.0,
        unit="metric",
        formulation="leverett_pc",
    )
    swt = np.clip(swe * (phie / phit) + (1.0 - phie / phit), 0.02, 1.0)

    df = pd.DataFrame(
        {
            "DEPTH": depths,
            "TVD": depths,
            "TVDSS": depths,
            "WELL_NAME": ["PJ-1"] * len(depths),
            "PHIT": phit,
            "PHIE": phie,
            "SWE": swe,
            "SWT": swt,
            "PERM": np.full_like(
                depths, 50.0
            ),  # Resistivity/other PERM — must NOT be used by Pseudo-J
            "VSHALE": vsh,
            "ROCK_FLAG": np.ones(len(depths), dtype=int),
            "ZONES": ["Reservoir-A"] * len(depths),
        }
    )

    well = Well(
        db_session=session, project_id=proj.project_id, name="PJ-1", uwi="PJ-1-UWI"
    )
    well.save()
    proj.update_data(df)
    proj.save()
    session.commit()

    class DummyCtx:
        def __init__(self, s):
            self._s = s

        def __enter__(self):
            return self._s

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(db_service, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(ws_service, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(rt_service, "get_db", lambda: DummyCtx(session))
    from quick_pp.app.backend.utils import auth as auth_mod
    from quick_pp.app.backend.utils import db as utils_db

    monkeypatch.setattr(auth_mod, "get_db", lambda: DummyCtx(session))
    monkeypatch.setattr(auth_mod, "bootstrap_default_admin", lambda: None)
    monkeypatch.setattr(utils_db, "get_db", lambda: DummyCtx(session))
    db_service.invalidate_well_cache()
    ws_service._batch_previews.clear()

    client = TestClient(app)
    yield client, proj.project_id, depths, perm_trans, fwl, well, session
    session.close()


def test_workspace_shf_pseudo_j_endpoint_and_perm_trans_guard(pseudo_j_client):
    """End-to-end API test: strict PERM_TRANS requirement, PHIE-SWE default, PHIT-SWT toggle, both forms, and unit fix."""
    client, pid, depths, perm_trans, fwl, well, session = pseudo_j_client

    # 1. Calling Pseudo-J without PERM_TRANS MUST fail with 400 (even though PERM exists)
    r_fail = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "well_names": ["PJ-1"],
            "calibration_source": "pseudo_j",
            "pseudo_j_form": "leverett_pc",
            "pseudo_j_pair": "phie_swe",
            "fwl": fwl,
            "unit": "metric",
            "j_sat_mode": "sw",
            "save": False,
        },
    )
    assert r_fail.status_code == 400
    assert "PERM_TRANS" in r_fail.json()["detail"]

    # 2. Save PERM_TRANS to well PJ-1
    ws_service._save_curves_to_well(
        pid,
        "PJ-1",
        pd.DataFrame({"DEPTH": depths, "PERM_TRANS": perm_trans}),
    )

    # 3. Pseudo-J (Buoyancy Leverett form, default PHIE-SWE)
    r_pj = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "well_names": ["PJ-1"],
            "calibration_source": "pseudo_j",
            "pseudo_j_form": "leverett_pc",
            "pseudo_j_pair": "phie_swe",
            "fwl": fwl,
            "unit": "metric",
            "j_sat_mode": "sw",
            "fit_scope": "per_rt",
            "save": False,
        },
    )
    assert r_pj.status_code == 200, r_pj.text
    body = r_pj.json()
    assert body["calibration_source"] == "pseudo_j"
    assert body["pseudo_j_form"] == "leverett_pc"
    assert body["pseudo_j_pair"] == "phie_swe"
    assert body["has_real_scal"] is False
    # Must NOT fabricate synthetic SCAL curves in Pseudo-J mode
    assert len(body["scal_data"]["pc"]) == 0
    assert body["pseudo_j_data"]["perm_col"] == "PERM_TRANS"
    assert body["pseudo_j_data"]["poro_col"] == "PHIE"
    assert body["pseudo_j_data"]["sw_col"] == "SWE"
    assert "1" in body["fits"]
    np.testing.assert_allclose(body["fits"]["1"]["a"], 0.25, rtol=0.15)
    np.testing.assert_allclose(body["fits"]["1"]["b"], 0.55, rtol=0.15)

    # 4. Toggle to Simplified Height formulation + PHIT-SWT pair
    r_pj_h = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "well_names": ["PJ-1"],
            "calibration_source": "pseudo_j",
            "pseudo_j_form": "height",
            "pseudo_j_pair": "phit_swt",
            "fwl": fwl,
            "unit": "metric",
            "j_sat_mode": "sw",
            "fit_scope": "global",
            "save": False,
        },
    )
    assert r_pj_h.status_code == 200, r_pj_h.text
    body_h = r_pj_h.json()
    assert body_h["pseudo_j_form"] == "height"
    assert body_h["pseudo_j_pair"] == "phit_swt"
    assert body_h["pseudo_j_data"]["poro_col"] == "PHIT"
    assert body_h["pseudo_j_data"]["sw_col"] == "SWT"
    assert (
        body_h["fits"]["1"]["a"] > body["fits"]["1"]["a"] * 10.0
    )  # h * sqrt(k/phi) scale > dimensionless J
    assert len(body_h["data"]["shf"]) == len(depths)

    # 5. Add a real Lab SCAL Pc plug and verify overlay payload (has_real_scal=True, j & j_height present)
    well.add_core_sample_with_measurements(
        sample_name="SCAL-1",
        depth=2050.0,
        measurements=[
            {"property_name": "CPORE", "value": 0.19, "unit": "v/v"},
            {"property_name": "CPERM", "value": 40.0, "unit": "mD"},
        ],
        pc_data=[
            {"pressure": 2.0, "saturation": 0.85, "experiment_type": "air_brine"},
            {"pressure": 10.0, "saturation": 0.45, "experiment_type": "air_brine"},
            {"pressure": 40.0, "saturation": 0.22, "experiment_type": "air_brine"},
            {"pressure": 120.0, "saturation": 0.14, "experiment_type": "air_brine"},
        ],
    )
    session.commit()

    r_pj_ov = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "well_names": ["PJ-1"],
            "calibration_source": "pseudo_j",
            "pseudo_j_form": "leverett_pc",
            "pseudo_j_pair": "phie_swe",
            "fwl": fwl,
            "unit": "metric",
            "j_sat_mode": "sw",
            "save": False,
        },
    )
    assert r_pj_ov.status_code == 200, r_pj_ov.text
    ov_body = r_pj_ov.json()
    assert ov_body["has_real_scal"] is True
    assert len(ov_body["scal_data"]["j"]) == 4
    assert len(ov_body["scal_data"]["j_height"]) == 4
    assert all(v > 0 for v in ov_body["scal_data"]["j_height"])

    # 6. Verify metric vs imperial unit fix on Lab SCAL Leverett-J evaluation
    r_metric = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "well_names": ["PJ-1"],
            "calibration_source": "scal",
            "model": "leverett_j",
            "leverett_a": 0.25,
            "leverett_b": 0.55,
            "fwl": fwl,
            "unit": "metric",
            "j_sat_mode": "sw",
            "save": False,
        },
    )
    r_imp = client.post(
        f"/quick_pp/workspace/projects/{pid}/shf/compute",
        json={
            "well_names": ["PJ-1"],
            "calibration_source": "scal",
            "model": "leverett_j",
            "leverett_a": 0.25,
            "leverett_b": 0.55,
            "fwl": fwl,
            "unit": "imperial",
            "j_sat_mode": "sw",
            "save": False,
        },
    )
    assert r_metric.status_code == 200 and r_imp.status_code == 200
    # At the same numerical height (e.g. 80m vs 80ft), metric Pc is 3.28x higher -> lower Sw!
    shf_m = np.array(r_metric.json()["data"]["shf"][:10], dtype=float)
    shf_i = np.array(r_imp.json()["data"]["shf"][:10], dtype=float)
    assert np.all(shf_m < shf_i)
