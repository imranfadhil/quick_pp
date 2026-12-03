"""Unit and backend API tests for geostatistical Cloud Transform permeability modeling."""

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
from quick_pp.database.models import Base
from quick_pp.database.objects import Project, Well
from quick_pp.geostatistics import (
    compute_cloud_qc_metrics,
    fit_cloud_transform,
    fit_vertical_variogram,
    normal_score_transform,
    simulate_pfield_1d,
)


def _synthetic_poroperm_cloud(n: int = 180, seed: int = 123):
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.06, 0.30, size=n)
    # Realistic heteroscedastic scatter around semilog trend
    sigma = 0.35 + 0.6 * (0.30 - phi)
    log_k = -1.2 + 15.0 * phi + rng.normal(0.0, sigma)
    perm = 10.0**log_k
    return phi, perm


@pytest.mark.parametrize("estimator", ["power_law", "kernel", "binned"])
def test_fit_cloud_transform_monotonic_envelope_and_roundtrip(estimator):
    phi, perm = _synthetic_poroperm_cloud(n=200, seed=7)
    model = fit_cloud_transform(phi, perm, estimator=estimator, n_bins=8)

    assert model.n_samples == 200
    assert model.trend_type == "power_law"
    assert model.trend_slope > 0
    assert model.r2_p50 is not None and model.r2_p50 > 0.4

    env = model.compute_envelope(n_points=25)
    p10 = np.asarray(env["p10"])
    p25 = np.asarray(env["p25"])
    p50 = np.asarray(env["p50"])
    p75 = np.asarray(env["p75"])
    p90 = np.asarray(env["p90"])
    # Quantile ordering at every porosity
    assert np.all(p10 <= p25 + 1e-9)
    assert np.all(p25 <= p50 + 1e-9)
    assert np.all(p50 <= p75 + 1e-9)
    assert np.all(p75 <= p90 + 1e-9)
    # Monotonic non-decreasing along porosity (no backward dips)
    assert np.all(np.diff(p10) >= -1e-6)
    assert np.all(np.diff(p50) >= -1e-6)
    assert np.all(np.diff(p90) >= -1e-6)
    # P50 should increase overall from low to high porosity
    assert p50[-1] > p50[0] * 5.0

    # Round-trip score_to_uniform -> sample stays close to original permeability
    u = model.score_to_uniform(phi, perm)
    assert np.all((u > 0.0) & (u < 1.0))
    k_rec = model.sample(phi, u)
    log_err = np.abs(np.log10(k_rec) - np.log10(perm))
    assert float(np.median(log_err)) < 0.15

    # Variance scaling < 1 contracts P10-P90 spread around P50
    env_scaled = model.compute_envelope(n_points=25, variance_scale=0.5)
    spread_full = np.mean(np.log10(env["p90"]) - np.log10(env["p10"]))
    spread_half = np.mean(np.log10(env_scaled["p90"]) - np.log10(env_scaled["p10"]))
    assert spread_half < spread_full * 0.75


def test_power_law_cloud_flattens_at_high_porosity_and_anchors_outliers():
    rng = np.random.default_rng(101)
    phi_base = rng.uniform(0.05, 0.29, size=180)
    log_k_base = 5.0 + 4.2 * np.log10(phi_base) + rng.normal(0, 0.35, size=180)
    # Inject a single isolated high-porosity outlier plug at phi=0.38
    phi = np.append(phi_base, [0.38])
    perm = np.append(10.0**log_k_base, [180.0])

    model = fit_cloud_transform(phi, perm, estimator="power_law")
    env = model.compute_envelope(n_points=30)
    phi_env = np.asarray(env["phi"])
    log_p50 = np.log10(np.asarray(env["p50"]))

    # Envelope should be anchored to P01..P99, not stretched across empty gap to 0.38
    assert phi_env[-1] < 0.32
    # Power-law slope in (phi, log10(K)) is steeper at low phi and flattens at high phi
    slope_low = (log_p50[4] - log_p50[0]) / (phi_env[4] - phi_env[0])
    slope_high = (log_p50[-1] - log_p50[-5]) / (phi_env[-1] - phi_env[-5])
    assert slope_low > slope_high * 1.5


def test_fit_vertical_variogram_recovers_correlation():
    rng = np.random.default_rng(42)
    depths = np.arange(0.0, 60.0, 0.25)
    true_range = 6.0
    phi_ar = np.exp(-3.0 * 0.25 / true_range)
    # Pool 4 synthetic wells so empirical variogram has low finite-sample variance
    wells = []
    for _ in range(4):
        y = np.zeros_like(depths)
        y[0] = rng.standard_normal()
        for i in range(1, depths.size):
            y[i] = phi_ar * y[i - 1] + np.sqrt(1.0 - phi_ar**2) * rng.standard_normal()
        wells.append((depths, y))

    var_res = fit_vertical_variogram(wells, model="exponential")
    assert var_res["auto_fitted"] is True
    assert var_res["pair_count"] > 500
    assert 3.0 <= var_res["vertical_range"] <= 10.5
    assert 0.0 <= var_res["nugget"] <= 0.3
    assert len(var_res["lags"]) >= 3
    assert len(var_res["model_lags"]) == len(var_res["model_gamma"])


@pytest.mark.parametrize("var_model", ["exponential", "spherical", "gaussian"])
def test_simulate_pfield_1d_correlation_reproducibility_and_conditioning(var_model):
    depths = np.linspace(1000.0, 1050.0, 201)  # 0.25 m step
    p1, y1 = simulate_pfield_1d(
        depths,
        variogram_model=var_model,
        vertical_range=5.0,
        nugget=0.05,
        n_realizations=15,
        seed=99,
    )
    p2, y2 = simulate_pfield_1d(
        depths,
        variogram_model=var_model,
        vertical_range=5.0,
        nugget=0.05,
        n_realizations=15,
        seed=99,
    )
    assert p1.shape == (15, 201)
    assert np.allclose(p1, p2)
    assert np.all((p1 > 0.0) & (p1 < 1.0))

    # Adjacent samples should exhibit strong positive vertical autocorrelation
    lag1_corrs = [float(np.corrcoef(y1[r, :-1], y1[r, 1:])[0, 1]) for r in range(15)]
    assert float(np.mean(lag1_corrs)) > 0.65

    # Exact core conditioning: simulated normal scores should closely match cond_scores at cond_depths
    cond_idx = np.array([20, 80, 140])
    cond_depths = depths[cond_idx]
    cond_scores = np.array([1.8, -1.6, 1.2])
    _, y_cond = simulate_pfield_1d(
        depths,
        variogram_model=var_model,
        vertical_range=5.0,
        nugget=0.0,
        n_realizations=10,
        seed=99,
        cond_depths=cond_depths,
        cond_scores=cond_scores,
    )
    for r in range(10):
        assert np.allclose(y_cond[r, cond_idx], cond_scores, atol=0.05)


def test_simulate_pfield_1d_auxiliary_cosimulation():
    depths = np.linspace(2000.0, 2100.0, 401)
    vsh = np.clip(0.25 + 0.2 * np.sin(depths / 6.0), 0.0, 0.9)
    aux_z = normal_score_transform(vsh)

    _, y_guided = simulate_pfield_1d(
        depths,
        variogram_model="exponential",
        vertical_range=4.0,
        nugget=0.05,
        n_realizations=12,
        seed=17,
        aux_scores=aux_z,
        aux_rho=-0.75,
    )
    corrs = [float(np.corrcoef(aux_z, y_guided[r])[0, 1]) for r in range(12)]
    assert float(np.mean(corrs)) < -0.5


def test_compute_cloud_qc_metrics_variance_and_lorenz():
    phi, perm = _synthetic_poroperm_cloud(n=240, seed=55)
    model = fit_cloud_transform(phi, perm, estimator="kernel")
    depths = np.linspace(1500.0, 1560.0, 240)
    p_sim, _ = simulate_pfield_1d(
        depths,
        variogram_model="exponential",
        vertical_range=2.0,
        nugget=0.1,
        n_realizations=30,
        seed=11,
    )
    k_reals = model.sample(phi, p_sim)
    k_sel = k_reals[0]
    k_p10 = np.percentile(k_reals, 10, axis=0)
    k_p50 = np.percentile(k_reals, 50, axis=0)
    k_p90 = np.percentile(k_reals, 90, axis=0)

    qc = compute_cloud_qc_metrics(
        phi_core=phi,
        k_core=perm,
        k_sim=k_sel,
        phi_sim=phi,
        k_p10_at_core=k_p10,
        k_p50_at_core=k_p50,
        k_p90_at_core=k_p90,
    )
    assert qc["variance_ratio"] is not None
    assert 0.65 <= qc["variance_ratio"] <= 1.35
    assert qc["p10_p90_coverage"] is not None
    assert 0.65 <= qc["p10_p90_coverage"] <= 0.95
    assert qc["lorenz_core"] is not None and qc["lorenz_sim"] is not None
    assert abs(qc["lorenz_core"] - qc["lorenz_sim"]) < 0.2
    assert len(qc["histogram"]["log_k_centers"]) == 24


@pytest.fixture
def cloud_api_client(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    proj = Project(db_session=session, name="cloud_transform_test_proj")
    proj.save()

    rng = np.random.default_rng(2026)
    depths_a = np.linspace(1000.0, 1029.5, 60)
    phie_a = np.clip(
        0.18 + 0.06 * np.sin(depths_a / 4.0) + rng.normal(0, 0.015, 60), 0.06, 0.30
    )
    vsh_a = np.clip(0.35 - 0.8 * phie_a + rng.normal(0, 0.04, 60), 0.02, 0.60)
    log_k_a = -1.0 + 14.0 * phie_a - 1.2 * vsh_a + rng.normal(0, 0.45, 60)
    cperm_a = np.where(np.arange(60) % 2 == 0, 10.0**log_k_a, np.nan)
    cpore_a = np.where(np.arange(60) % 2 == 0, phie_a, np.nan)
    rf_a = np.where(phie_a >= 0.18, 1, 2)

    df_a = pd.DataFrame(
        {
            "DEPTH": depths_a,
            "TVD": depths_a,
            "WELL_NAME": ["Well-Cored"] * 60,
            "PHIE": phie_a,
            "PHIT": phie_a + 0.02,
            "VSHALE": vsh_a,
            "CPORE": cpore_a,
            "CPERM": cperm_a,
            "ROCK_FLAG": rf_a,
            "ZONES": ["Res-A"] * 60,
        }
    )

    depths_b = np.linspace(1100.0, 1119.5, 40)
    phie_b = np.clip(0.16 + 0.05 * np.cos(depths_b / 3.5), 0.07, 0.28)
    vsh_b = np.clip(0.32 - 0.7 * phie_b, 0.03, 0.55)
    rf_b = np.where(phie_b >= 0.18, 1, 2)
    df_b = pd.DataFrame(
        {
            "DEPTH": depths_b,
            "TVD": depths_b,
            "WELL_NAME": ["Well-Uncored"] * 40,
            "PHIE": phie_b,
            "PHIT": phie_b + 0.02,
            "VSHALE": vsh_b,
            "ROCK_FLAG": rf_b,
            "ZONES": ["Res-A"] * 40,
        }
    )

    for wname, uwi in [("Well-Cored", "WC-1"), ("Well-Uncored", "WU-1")]:
        w = Well(db_session=session, project_id=proj.project_id, name=wname, uwi=uwi)
        w.save()
    proj.update_data(pd.concat([df_a, df_b], ignore_index=True))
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
    yield client, proj.project_id
    session.close()


def test_workspace_perm_transform_cloud_global_per_rt_and_save(cloud_api_client):
    client, pid = cloud_api_client
    url = f"/quick_pp/workspace/projects/{pid}/perm_transform/compute"

    # 1. Global Cloud Transform (power_law estimator, VSHALE co-sim, core conditioning)
    payload_global = {
        "data_source": "core",
        "log_poro_curve": "PHIE",
        "fit_scope": "global",
        "equation_type": "cloud_transform",
        "cloud_estimator": "power_law",
        "cloud_variogram_model": "exponential",
        "cloud_auto_variogram": True,
        "cloud_n_realizations": 20,
        "cloud_realization_index": 0,
        "cloud_seed": 42,
        "cloud_condition_to_core": True,
        "cloud_variance_scale": 1.0,
        "cloud_co_variable": "VSHALE",
        "save": False,
    }
    res1 = client.post(url, json=payload_global)
    assert res1.status_code == 200, res1.text
    body1 = res1.json()
    assert body1["equation_type"] == "cloud_transform"
    assert body1["fit_scope"] == "global"
    diag1 = body1["cloud_diagnostics"]
    assert diag1 is not None
    assert diag1["estimator"] == "power_law"
    assert diag1["co_variable"] == "VSHALE"
    assert diag1["aux_rho"] <= 0.0  # physical sign bound enforced for VSHALE
    assert len(diag1["global_envelope"]["phi"]) >= 20
    assert diag1["qc"]["variance_ratio"] is not None
    assert diag1["qc"]["p10_p90_coverage"] is not None

    d1 = body1["data"]
    assert len(d1["perm_pred"]) == 100
    assert len(d1["perm_p10"]) == 100
    assert len(d1["perm_p50"]) == 100
    assert len(d1["perm_p90"]) == 100
    # Verify both cored and uncored wells received positive stochastic predictions
    for w_check in ("Well-Cored", "Well-Uncored"):
        w_vals = [
            k
            for wn, k in zip(d1["well_names"], d1["perm_pred"], strict=True)
            if wn == w_check and k is not None
        ]
        assert len(w_vals) > 10
        assert all(v > 0 for v in w_vals)

    # Deterministic reproducibility: identical seed yields identical PERM_TRANS
    res1_rep = client.post(url, json=payload_global)
    assert res1_rep.status_code == 200
    assert res1_rep.json()["data"]["perm_pred"] == d1["perm_pred"]

    # Different seed changes stochastic realization in uncored well
    res_seed = client.post(url, json={**payload_global, "cloud_seed": 999})
    assert res_seed.status_code == 200
    uncored_1 = [
        k
        for wn, k in zip(d1["well_names"], d1["perm_pred"], strict=True)
        if wn == "Well-Uncored"
    ]
    uncored_2 = [
        k
        for wn, k in zip(
            res_seed.json()["data"]["well_names"],
            res_seed.json()["data"]["perm_pred"],
            strict=True,
        )
        if wn == "Well-Uncored"
    ]
    assert uncored_1 != uncored_2

    # 2. Per-RT Cloud Transform (binned estimator, spherical variogram, P50 output, save=True)
    payload_rt = {
        "data_source": "core",
        "log_poro_curve": "PHIE",
        "fit_scope": "per_rt",
        "equation_type": "cloud_transform",
        "cloud_estimator": "binned",
        "cloud_n_bins": 6,
        "cloud_variogram_model": "spherical",
        "cloud_auto_variogram": False,
        "cloud_vertical_range": 4.0,
        "cloud_nugget": 0.1,
        "cloud_n_realizations": 15,
        "cloud_realization_index": -1,
        "cloud_seed": 77,
        "cloud_condition_to_core": False,
        "save": True,
    }
    res2 = client.post(url, json=payload_rt)
    assert res2.status_code == 200, res2.text
    body2 = res2.json()
    assert body2["saved"] is True
    assert body2["saved_wells"] == 2
    assert "1" in body2["fits"] and "2" in body2["fits"]
    assert "1" in body2["cloud_diagnostics"]["envelopes"]
    assert "2" in body2["cloud_diagnostics"]["envelopes"]
    # When realization_index == -1, perm_pred equals perm_p50
    assert body2["data"]["perm_pred"] == body2["data"]["perm_p50"]

    # Verify PERM_TRANS and PERM_CLOUD_P10/P50/P90 were saved to Well-Uncored
    df_saved = db_service._get_merged_dataframe_sync(pid, "Well-Uncored")
    for col in ("PERM_TRANS", "PERM_CLOUD_P10", "PERM_CLOUD_P50", "PERM_CLOUD_P90"):
        assert col in df_saved.columns
        assert df_saved[col].notna().any()
