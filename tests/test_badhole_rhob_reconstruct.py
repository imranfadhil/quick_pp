"""Tests for badhole RHOB reconstruction (qaqc.py + workspace QAQC & Litho/Poro integration)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.qaqc import reconstruct_badhole_rhob

# ---------------------------------------------------------------------------
# 1. Core qaqc.reconstruct_badhole_rhob unit tests
# ---------------------------------------------------------------------------


def _make_synthetic_well(n: int = 80, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    depth = np.linspace(2000.0, 2000.0 + 0.5 * (n - 1), n)
    vsh = np.clip(0.5 + 0.4 * np.sin(np.linspace(0, 4 * np.pi, n)), 0.05, 0.95)
    gr = 20.0 + 100.0 * vsh + rng.normal(0.0, 1.5, n)
    phi_true = np.clip(0.28 * (1.0 - vsh) + 0.08 * vsh, 0.04, 0.32)
    rho_ma = 2.65 * (1.0 - vsh) + 2.70 * vsh
    rhob_true = rho_ma * (1.0 - phi_true) + 1.0 * phi_true + rng.normal(0.0, 0.01, n)
    # Realistic compressional slowness correlated with porosity & lithology
    dtc = (
        55.5 * (1.0 - phi_true)
        + 189.0 * phi_true
        + 15.0 * vsh
        + rng.normal(0.0, 0.8, n)
    )
    nphi = np.clip(phi_true + 0.30 * vsh + rng.normal(0.0, 0.008, n), 0.02, 0.48)
    rt = np.exp(np.log(2.0) + 1.5 * (1.0 - vsh) + rng.normal(0.0, 0.1, n))

    # Inject badhole washout interval (indices 25..32) and a coal seam (indices 55..58)
    badhole = np.zeros(n, dtype=bool)
    badhole[25:33] = True
    coal = np.zeros(n, dtype=bool)
    coal[55:59] = True
    badhole[55:59] = True  # Even if badhole overlaps coal, coal must stay protected

    rhob_meas = rhob_true.copy()
    rhob_meas[25:33] = 1.72  # Severe washout pad standoff
    rhob_meas[55:59] = 1.45  # Coal seam

    dcali = np.zeros(n, dtype=float)
    dcali[25:33] = 5.5

    return {
        "depth": depth,
        "vsh": vsh,
        "gr": gr,
        "phi_true": phi_true,
        "rhob_true": rhob_true,
        "rhob_meas": rhob_meas,
        "dtc": dtc,
        "nphi": nphi,
        "rt": rt,
        "badhole": badhole,
        "coal": coal,
        "dcali": dcali,
    }


def test_reconstruct_badhole_rhob_multivariate_and_coal_protection():
    w = _make_synthetic_well()
    rhob_corr, rhob_syn, flag, summary = reconstruct_badhole_rhob(
        rhob=w["rhob_meas"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        nphi=w["nphi"],
        vsh_gr=w["vsh"],
        gr=w["gr"],
        dtc=w["dtc"],
        rt=w["rt"],
        depth=w["depth"],
        method="multivariate",
        include_nphi=False,
    )

    assert summary["method_used"] == "multivariate"
    assert "DTC" in summary["predictors_used"]
    assert "NPHI" not in summary["predictors_used"]
    assert (
        summary["reconstructed_count"] == 8
    )  # indices 25..32 only (coal 55..58 protected)
    assert summary["good_hole_rmse"] is not None and summary["good_hole_rmse"] < 0.05
    assert summary["good_hole_r2"] is not None and summary["good_hole_r2"] > 0.85

    # Washout indices closely recover true RHOB
    err_bh = np.abs(rhob_corr[25:33] - w["rhob_true"][25:33])
    assert float(np.mean(err_bh)) < 0.05
    assert np.all(flag[25:33] == 1.0)

    # Coal seam is NOT overwritten even though badhole_mask overlapped coal_mask
    assert np.all(flag[55:59] == 0.0)
    np.testing.assert_allclose(rhob_corr[55:59], w["rhob_meas"][55:59])

    # Good-hole samples keep original measured RHOB while rhob_syn is continuous
    good_idx = (~w["badhole"]) & (~w["coal"])
    np.testing.assert_allclose(rhob_corr[good_idx], w["rhob_meas"][good_idx])
    assert np.all(np.isfinite(rhob_syn[good_idx]))


def test_reconstruct_badhole_rhob_gardner_local_calibration_and_cycle_skip_guard():
    w = _make_synthetic_well()
    dtc_with_skip = w["dtc"].copy()
    dtc_with_skip[10] = 195.0  # Good-hole cycle skip outlier

    rhob_corr, rhob_syn, flag, summary = reconstruct_badhole_rhob(
        rhob=w["rhob_meas"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        dtc=dtc_with_skip,
        method="gardner",
    )

    assert summary["method_used"] == "gardner"
    assert summary["gardner_calibrated"] is True
    assert 0.05 <= summary["gardner_b"] <= 0.50
    assert summary["good_hole_rmse"] is not None and summary["good_hole_rmse"] < 0.08
    # Washout error was ~0.51 g/cc; locally calibrated Gardner reduces error to <0.10 g/cc
    assert float(np.mean(np.abs(rhob_corr[25:33] - w["rhob_true"][25:33]))) < 0.10


def test_reconstruct_badhole_rhob_den_correction_emits_hc_and_washout_warnings():
    w = _make_synthetic_well()
    # Make badhole interval look like a washed-out gas sand (high RT, low NPHI, large DCALI)
    rt_gas = w["rt"].copy()
    rt_gas[25:29] = 150.0
    nphi_mod = w["nphi"].copy()
    nphi_mod[25:27] = 0.05  # gas depressed
    nphi_mod[29:33] = 0.46  # washout inflated

    rhob_corr, _, flag, summary = reconstruct_badhole_rhob(
        rhob=w["rhob_meas"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        nphi=nphi_mod,
        vsh_gr=w["vsh"],
        rt=rt_gas,
        dcali=w["dcali"],
        method="den_correction",
        rho_ma=2.65,
        phin_sh=0.33,
        phid_sh=0.05,
        rho_water=1.0,
    )

    assert summary["method_used"] == "den_correction"
    assert summary["hc_risk_count"] > 0
    assert summary["nphi_washout_risk_count"] > 0
    assert len(summary["warnings"]) >= 2
    assert np.all(flag[25:33] == 1.0)
    assert np.all(np.isfinite(rhob_corr[25:33]))


def test_reconstruct_badhole_rhob_auto_hierarchy():
    w = _make_synthetic_well()

    # With DTC + GR + RT -> auto picks multivariate
    _, _, _, s_mv = reconstruct_badhole_rhob(
        rhob=w["rhob_meas"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        gr=w["gr"],
        dtc=w["dtc"],
        rt=w["rt"],
        nphi=w["nphi"],
        vsh_gr=w["vsh"],
        method="auto",
    )
    assert s_mv["method_used"] == "multivariate"

    # With only NPHI + VSH_GR (no DTC, no RT) -> auto falls back to den_correction
    _, _, _, s_dc = reconstruct_badhole_rhob(
        rhob=w["rhob_meas"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        nphi=w["nphi"],
        vsh_gr=w["vsh"],
        method="auto",
    )
    assert s_dc["method_used"] == "den_correction"


# ---------------------------------------------------------------------------
# 2. FastAPI Workspace Integration Tests (QAQC + Litho/Poro coexistence)
# ---------------------------------------------------------------------------


@pytest.fixture
def patched_well_client(monkeypatch):
    w = _make_synthetic_well(n=60, seed=7)
    # Inject a clean gas zone in good hole (indices 40..46) where NPHI drops and RHOB drops
    nphi = w["nphi"].copy()
    rhob = w["rhob_meas"].copy()
    gr = w["gr"].copy()
    # Keep washout (25..32) as a clean/shaly sand washout (NPHI < 0.30) and coal (55..58) as true coal
    nphi[25:33] = 0.22
    nphi[55:59] = 0.46
    gr[40:47] = 22.0
    nphi[40:47] = 0.08
    rhob[40:47] = 2.08  # Strong gas crossover in good hole!

    df = pd.DataFrame(
        {
            "DEPTH": w["depth"],
            "GR": gr,
            "NPHI": nphi,
            "RHOB": rhob,
            "DTC": w["dtc"],
            "RT": w["rt"],
            "BADHOLE": w["badhole"].astype(float),
            "DCALI": w["dcali"],
            "COAL_FLAG": w["coal"].astype(float),
        }
    )
    state = {"df": df.copy()}

    monkeypatch.setattr(
        ws_service,
        "_get_filtered_well_df",
        lambda project_id, well_name, min_depth=None, max_depth=None, zones=None: state[
            "df"
        ].copy(),
    )

    def _merge_save(project_id, well_name, save_df, clear_nulls=False):
        cur = state["df"].set_index("DEPTH")
        upd = save_df.set_index("DEPTH")
        for col in upd.columns:
            if col not in cur.columns:
                cur[col] = np.nan
            if clear_nulls:
                cur.loc[upd.index, col] = upd[col]
            else:
                non_null = upd[col].notna()
                cur.loc[upd.index[non_null], col] = upd.loc[non_null, col]
        state["df"] = cur.reset_index()
        return len(save_df)

    monkeypatch.setattr(ws_service, "_save_curves_to_well", _merge_save)
    monkeypatch.setattr(ws_service, "_update_in_memory_well_cache", _merge_save)
    monkeypatch.setattr(ws_service, "_record_well_model_config", lambda *a, **kw: None)

    return TestClient(app), state, w


def test_qaqc_badhole_rhob_and_hc_correction_coexist_cleanly(patched_well_client):
    client, state, w = patched_well_client
    root = "/quick_pp/workspace/projects/1/wells/W1"

    # 1. Run QAQC Badhole RHOB Reconstruction
    r_rec = client.post(
        f"{root}/badhole_rhob_reconstruct",
        json={"method": "auto", "enable_coal_flagging": True, "save": True},
    )
    assert r_rec.status_code == 200, r_rec.text
    rec_body = r_rec.json()
    assert rec_body["reconstruct_summary"]["method_used"] == "multivariate"
    assert rec_body["reconstruct_summary"]["reconstructed_count"] == 8
    assert rec_body["reconstruct_summary"]["good_hole_rmse"] < 0.05
    assert "RHOB_DEN_CORR" in rec_body["data"]
    assert "RHOB_SYN" in rec_body["data"]
    assert "DEN_CORR_FLAG" in rec_body["data"]
    # Must NOT touch RHOB_HC or HC_FLAG
    assert "RHOB_HC" not in rec_body["data"]
    assert "HC_FLAG" not in rec_body["data"]

    # 2. Run HC Correction in Litho step — must NOT clobber DEN_CORR_FLAG or RHOB_DEN_CORR
    r_hc = client.post(
        f"{root}/hc_correction",
        json={
            "model": "ssc",
            "rho_water": 1.0,
            "rho_hc": 0.25,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "enable_coal_flagging": True,
            "badhole_treatment": "reconstruct",
            "save": True,
        },
    )
    assert r_hc.status_code == 200, r_hc.text
    hc_body = r_hc.json()
    assert "DEN_CORR_FLAG" not in hc_body["data"]
    assert hc_body["hc_summary"]["hc_flagged_count"] >= 5
    # Verify QAQC DEN_CORR_FLAG is still intact in well state
    assert float(state["df"]["DEN_CORR_FLAG"].sum()) == 8.0

    # 3. Run Lithology + Porosity with BOTH use_hc_corrected=True AND badhole_treatment="reconstruct"
    r_lith = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "use_hc_corrected": True,
            "badhole_treatment": "reconstruct",
            "use_qaqc_rhob_recon": True,
            "enable_coal_flagging": True,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": True,
        },
    )
    assert r_lith.status_code == 200, r_lith.text
    lith_body = r_lith.json()
    assert lith_body["badhole_rhob_summary"]["source"] == "qaqc"
    assert lith_body["badhole_rhob_summary"]["reconstructed_count"] == 8

    r_poro = client.post(
        f"{root}/porosity",
        json={
            "method": "den",
            "lithology_model": "ssc",
            "use_hc_corrected": True,
            "badhole_treatment": "reconstruct",
            "use_qaqc_rhob_recon": True,
            "enable_coal_flagging": True,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": True,
        },
    )
    assert r_poro.status_code == 200, r_poro.text
    poro_body = r_poro.json()
    phit = np.asarray(poro_body["data"]["PHIT"], dtype=float)
    # Washout indices 25..32 had RHOB=1.72 (would give PHIT > 0.55 raw); reconstructed PHIT matches truth!
    assert np.all((phit[25:33] > 0.04) & (phit[25:33] < 0.35))
    assert float(np.mean(np.abs(phit[25:33] - w["phi_true"][25:33]))) < 0.06
    # Coal seam stays zeroed
    np.testing.assert_allclose(phit[55:59], 0.0)


def test_carbonate_badhole_vsh_gr_uses_carbonate_endpoints(patched_well_client):
    client, state, _ = patched_well_client
    # Shift well densities to carbonate range (~2.71 calcite / ~2.87 dolomite)
    state["df"]["RHOB"] = np.where(state["df"]["BADHOLE"] >= 0.5, 1.70, 2.55)
    state["df"]["NPHI"] = 0.12
    state["df"]["GR"] = 20.0  # Clean carbonate (vsh ~ 0)
    state["df"]["COAL_FLAG"] = 0.0
    root = "/quick_pp/workspace/projects/1/wells/W1"

    r_poro = client.post(
        f"{root}/porosity",
        json={
            "method": "den",
            "lithology_model": "carbonate",
            "carbonate_model": "single",
            "carbonate_type": "dolostone",
            "dry_dolo_point": [0.01, 2.87],
            "dry_sand_point": [-0.02, 2.65],
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "badhole_treatment": "vsh_gr",
            "enable_coal_flagging": False,
            "save": False,
        },
    )
    assert r_poro.status_code == 200, r_poro.text
    data = r_poro.json()["data"]
    assert "RHOB_DEN_CORR" in data
    assert "DEN_CORR_FLAG" in data
    # For clean dolostone (2.87 g/cc, NPHI_ma=0.01) at NPHI=0.12, reconstructed RHOB must be ~2.66 g/cc,
    # NOT ~2.45 g/cc (which the old dry_sand_point=2.65 bug produced).
    rhob_bh = float(data["RHOB_DEN_CORR"][26])
    assert rhob_bh > 2.60


def test_coal_washout_and_gr_guards_prevent_washed_out_shale_misclassification(
    patched_well_client,
):
    client, state, _ = patched_well_client
    # Simulate a severe washed-out shale at indices 25..32: RHOB=1.72, NPHI=0.38, DCALI=5.5, GR=115 API
    # and a genuine gauge-hole low-GR coal seam at indices 55..58: RHOB=1.45, NPHI=0.46, DCALI=0.0, GR=25 API
    state["df"]["NPHI"] = state["df"]["NPHI"].copy()
    state["df"].loc[25:32, "NPHI"] = 0.38
    state["df"].loc[25:32, "RHOB"] = 1.72
    state["df"].loc[25:32, "DCALI"] = 5.5
    state["df"].loc[25:32, "GR"] = 115.0
    state["df"].loc[55:58, "NPHI"] = 0.46
    state["df"].loc[55:58, "RHOB"] = 1.45
    state["df"].loc[55:58, "DCALI"] = 0.0
    state["df"].loc[55:58, "GR"] = 25.0
    root = "/quick_pp/workspace/projects/1/wells/W1"

    # With coal_exclude_washout=True, washed-out shale is NOT misclassified as coal and IS reconstructed,
    # while the true coal seam at 55..58 remains protected as coal!
    r_rec = client.post(
        f"{root}/badhole_rhob_reconstruct",
        json={
            "method": "auto",
            "enable_coal_flagging": True,
            "coal_exclude_washout": True,
            "coal_washout_dcali": 2.5,
            "coal_gr_max": 90.0,
            "save": False,
        },
    )
    assert r_rec.status_code == 200, r_rec.text
    body = r_rec.json()
    flag = np.asarray(body["data"]["DEN_CORR_FLAG"], dtype=float)
    assert body["reconstruct_summary"]["reconstructed_count"] == 8
    assert np.all(flag[25:33] == 1.0)
    assert np.all(flag[55:59] == 0.0)


def test_den_correction_blind_qc_excludes_hc_pay_rows():
    w = _make_synthetic_well(n=80, seed=13)
    # Inject a strong good-hole gas zone at indices 40..50 where NPHI+VSH_GR overpredicts RHOB
    nphi_hc = w["nphi"].copy()
    rhob_hc = w["rhob_meas"].copy()
    hc_flag = np.zeros(len(nphi_hc), dtype=float)
    hc_flag[40:51] = 1.0
    nphi_hc[40:51] = 0.05
    rhob_hc[40:51] = 1.98

    _, _, _, s_with_hc = reconstruct_badhole_rhob(
        rhob=rhob_hc,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        nphi=nphi_hc,
        vsh_gr=w["vsh"],
        hc_flag=hc_flag,
        method="den_correction",
        rho_ma=2.65,
        phin_sh=0.33,
        phid_sh=0.05,
        rho_water=1.0,
    )
    _, _, _, s_no_hc_mask = reconstruct_badhole_rhob(
        rhob=rhob_hc,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        nphi=nphi_hc,
        vsh_gr=w["vsh"],
        hc_flag=None,
        method="den_correction",
        rho_ma=2.65,
        phin_sh=0.33,
        phid_sh=0.05,
        rho_water=1.0,
    )

    assert s_with_hc["good_hole_rmse"] is not None
    assert s_no_hc_mask["good_hole_rmse"] is not None
    assert s_with_hc["good_hole_rmse"] < s_no_hc_mask["good_hole_rmse"] - 0.05


def test_manual_badhole_override_recomputes_fresh_and_matches_rhob_syn(
    patched_well_client,
):
    client, state, w = patched_well_client
    root = "/quick_pp/workspace/projects/1/wells/W1"

    # Inject an initially unflagged non-coal washout at indices 10..15 (raw RHOB=1.75, NPHI=0.22)
    state["df"].loc[10:15, "RHOB"] = 1.75
    state["df"].loc[10:15, "NPHI"] = 0.22

    # 1. Run QAQC reconstruction (only covers original BADHOLE 25..32)
    r_rec = client.post(
        f"{root}/badhole_rhob_reconstruct",
        json={"method": "auto", "enable_coal_flagging": True, "save": True},
    )
    assert r_rec.status_code == 200, r_rec.text
    assert r_rec.json()["reconstruct_summary"]["reconstructed_count"] == 8

    # Snapshot well state right after 8-point QAQC run so both sub-checks test partial coverage
    df_after_qaqc = state["df"].copy()

    # 2. Add a manual badhole override covering indices 10..15 in Litho/Poro
    override = {
        "top": float(w["depth"][10]),
        "bottom": float(w["depth"][15]),
        "badholeMode": "flag",
        "coalMode": "keep",
        "enabled": True,
    }

    # 2a. Default request (use_qaqc_rhob_recon defaults to False) must recompute fresh
    r_lith_default = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_rhob_method": "auto",
            "enable_coal_flagging": True,
            "manual_overrides": [override],
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_lith_default.status_code == 200, r_lith_default.text
    body_default = r_lith_default.json()
    assert body_default["badhole_rhob_summary"]["source"] == "inline"
    assert body_default["badhole_rhob_summary"]["reconstructed_count"] == 14
    rhob_corr_d = np.asarray(body_default["data"]["RHOB_DEN_CORR"], dtype=float)
    rhob_syn_d = np.asarray(body_default["data"]["RHOB_SYN"], dtype=float)
    den_flag_d = np.asarray(body_default["data"]["DEN_CORR_FLAG"], dtype=float) >= 0.5
    assert int(den_flag_d.sum()) == 14
    # Reconstructed RHOB must follow RHOB_SYN across ALL flagged badhole depths (including new override 10..15)
    np.testing.assert_allclose(
        rhob_corr_d[den_flag_d], rhob_syn_d[den_flag_d], atol=1e-6
    )
    assert np.all(rhob_corr_d[10:16] > 2.05)

    # Restore 8-point QAQC state before testing partial-coverage guard with use_qaqc_rhob_recon=True
    state["df"] = df_after_qaqc.copy()

    # 2b. Even with explicit use_qaqc_rhob_recon=True, partial coverage must force fresh recomputation
    r_lith_reuse = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "use_qaqc_rhob_recon": True,
            "enable_coal_flagging": True,
            "manual_overrides": [override],
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_lith_reuse.status_code == 200, r_lith_reuse.text
    body_reuse = r_lith_reuse.json()
    assert body_reuse["badhole_rhob_summary"]["source"] == "inline"
    assert body_reuse["badhole_rhob_summary"]["reconstructed_count"] == 14
    rhob_corr_r = np.asarray(body_reuse["data"]["RHOB_DEN_CORR"], dtype=float)
    rhob_syn_r = np.asarray(body_reuse["data"]["RHOB_SYN"], dtype=float)
    den_flag_r = np.asarray(body_reuse["data"]["DEN_CORR_FLAG"], dtype=float) >= 0.5
    np.testing.assert_allclose(
        rhob_corr_r[den_flag_r], rhob_syn_r[den_flag_r], atol=1e-6
    )
    assert np.all(rhob_corr_r[10:16] > 2.05)
