"""Tests for badhole RHOB reconstruction (qaqc.py + workspace QAQC & Litho/Poro integration)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.qaqc import (
    anchor_and_splice_curve,
    badhole_flagging,
    den_correction,
    neu_correction,
    reconstruct_badhole_dtc,
    reconstruct_badhole_dts,
    reconstruct_badhole_nd,
    reconstruct_badhole_rhob,
    resolve_badhole_dtc_mask,
    resolve_badhole_dts_mask,
    resolve_badhole_nphi_mask,
)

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
    # Reconstructed RHOB must follow RHOB_SYN (with smooth anchored tie-in) across ALL flagged badhole depths
    np.testing.assert_allclose(
        rhob_corr_d[den_flag_d], rhob_syn_d[den_flag_d], atol=0.04
    )
    assert body_default["badhole_rhob_summary"]["max_edge_step"] is not None
    assert body_default["badhole_rhob_summary"]["max_edge_step"] < 0.03
    assert np.all(rhob_corr_d[10:16] > 2.05)

    # Hard-splice audit mode matches RHOB_SYN identically on all flagged depths
    r_lith_hard = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_rhob_method": "auto",
            "badhole_splice_mode": "hard_splice",
            "enable_coal_flagging": True,
            "manual_overrides": [override],
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_lith_hard.status_code == 200, r_lith_hard.text
    b_hard = r_lith_hard.json()
    rc_h = np.asarray(b_hard["data"]["RHOB_DEN_CORR"], dtype=float)
    rs_h = np.asarray(b_hard["data"]["RHOB_SYN"], dtype=float)
    df_h = np.asarray(b_hard["data"]["DEN_CORR_FLAG"], dtype=float) >= 0.5
    np.testing.assert_allclose(rc_h[df_h], rs_h[df_h], atol=1e-6)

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
        rhob_corr_r[den_flag_r], rhob_syn_r[den_flag_r], atol=0.04
    )
    assert np.all(rhob_corr_r[10:16] > 2.05)


# ---------------------------------------------------------------------------
# 3. Joint RHOB + NPHI Badhole Reconstruction unit & API tests
# ---------------------------------------------------------------------------


def test_neu_correction_is_exact_inverse_of_den_correction():
    nphi = np.array([0.05, 0.18, 0.28, 0.35])
    vsh = np.array([0.0, 0.25, 0.60, 1.0])
    rhob_rec = den_correction(
        nphi, vsh_gr=vsh, phin_sh=0.33, phid_sh=0.05, rho_ma=2.65, rho_water=1.0
    )
    nphi_back = neu_correction(
        rhob_rec, vsh_gr=vsh, phin_sh=0.33, phid_sh=0.05, rho_ma=2.65, rho_water=1.0
    )
    np.testing.assert_allclose(nphi_back, nphi, atol=1e-12)


def test_resolve_badhole_nphi_mask_tiered_severity_and_coal_exclusion():
    n = 12
    bh = np.zeros(n, dtype=bool)
    bh[2:10] = True
    coal = np.zeros(n, dtype=bool)
    coal[9] = True  # Overlaps badhole -> must never be selected

    dcali = np.zeros(n, dtype=float)
    dcali[2:4] = 2.0  # Mild washout (< 3.5 in)
    dcali[4:6] = 4.5  # Severe washout (>= 3.5 in)
    dcali[6:9] = 1.5  # Mild caliper, tested by NPHI bounds / conf / NaN

    nphi = np.full(n, 0.22, dtype=float)
    nphi[6] = 0.52  # Borehole-inflated NPHI (> 0.45)
    nphi[7] = np.nan  # Missing NPHI in badhole
    nphi[8] = 0.24  # Normal NPHI, but low environmental QC confidence

    conf = np.full(n, 0.90, dtype=float)
    conf[8] = 0.30  # Low confidence (< 0.50)

    sev, mild = resolve_badhole_nphi_mask(
        bh,
        coal_mask=coal,
        scope="severe_only",
        nphi=nphi,
        dcali=dcali,
        nphi_qc_conf=conf,
        dcali_threshold=3.5,
        nphi_max=0.45,
        conf_threshold=0.50,
    )
    assert np.flatnonzero(sev).tolist() == [4, 5, 6, 7, 8]
    assert np.flatnonzero(mild).tolist() == [2, 3]
    assert not sev[9] and not mild[9]

    all_n, all_mild = resolve_badhole_nphi_mask(bh, coal_mask=coal, scope="all_badhole")
    assert np.flatnonzero(all_n).tolist() == [2, 3, 4, 5, 6, 7, 8]
    assert not all_mild.any()

    none_n, none_mild = resolve_badhole_nphi_mask(bh, coal_mask=coal, scope="rhob_only")
    assert not none_n.any()
    assert np.flatnonzero(none_mild).tolist() == [2, 3, 4, 5, 6, 7, 8]


def test_reconstruct_badhole_nd_joint_multivariate_recovers_both_and_enforces_anticircularity():
    w = _make_synthetic_well(n=80, seed=99)
    nphi_true = w["nphi"].copy()
    nphi_meas = nphi_true.copy()
    rhob_meas = w["rhob_meas"].copy()
    badhole = w["badhole"].copy()
    dcali = w["dcali"].copy()

    # Severe washout (25..32): RHOB drops to 1.72, NPHI inflates to 0.54, DCALI = 5.5 in
    nphi_meas[25:33] = 0.54
    # Mild badhole (12..15): DRHO/rugosity only (DCALI = 1.8 in), RHOB drops, NPHI valid
    badhole[12:16] = True
    rhob_meas[12:16] = 1.92
    dcali[12:16] = 1.8
    # Provide environmentally corrected NPHI for mild badhole
    nphi_env = nphi_meas.copy()
    nphi_env[12:16] = nphi_true[12:16] - 0.015

    res = reconstruct_badhole_nd(
        rhob=rhob_meas,
        nphi=nphi_meas,
        badhole_mask=badhole,
        coal_mask=w["coal"],
        vsh_gr=w["vsh"],
        gr=w["gr"],
        dtc=w["dtc"],
        rt=w["rt"],
        depth=w["depth"],
        dcali=dcali,
        nphi_env_corr=nphi_env,
        method="auto",
        nphi_scope="severe_only",
        include_nphi_for_rhob=True,  # Must be overridden for anti-circularity!
        rho_ma=2.65,
        phin_sh=0.33,
        phid_sh=0.05,
        rho_water=1.0,
    )

    js = res["joint_summary"]
    rs = res["rhob_summary"]
    ns = res["nphi_summary"]

    assert js["joint_multivariate"] is True
    assert js["anti_circular_enforced"] is True
    assert rs["method_used"] == "multivariate"
    assert ns["method_used"] == "multivariate"
    assert "NPHI" not in rs["predictors_used"]
    assert "RHOB" not in ns["predictors_used"]

    # RHOB repaired on both mild (12..15) and severe (25..32) = 12 pts
    assert rs["reconstructed_count"] == 12
    assert (
        float(np.mean(np.abs(res["rhob_corr"][25:33] - w["rhob_true"][25:33]))) < 0.05
    )
    assert (
        float(np.mean(np.abs(res["rhob_corr"][12:16] - w["rhob_true"][12:16]))) < 0.05
    )

    # NPHI synthetically reconstructed ONLY on severe (25..32) = 8 pts;
    # mild (12..15) uses NPHI_ENV_CORR without setting synthetic flag!
    assert ns["reconstructed_count"] == 8
    assert ns["mild_env_corr_count"] == 4
    assert np.all(res["nphi_flag"][25:33] == 1.0)
    assert np.all(res["nphi_flag"][12:16] == 0.0)
    assert float(np.mean(np.abs(res["nphi_corr"][25:33] - nphi_true[25:33]))) < 0.03
    np.testing.assert_allclose(res["nphi_corr"][12:16], nphi_env[12:16], atol=1e-6)

    # Coal (55..58) strictly protected for BOTH RHOB and NPHI
    assert np.all(res["rhob_flag"][55:59] == 0.0)
    assert np.all(res["nphi_flag"][55:59] == 0.0)
    np.testing.assert_allclose(res["rhob_corr"][55:59], rhob_meas[55:59])
    np.testing.assert_allclose(res["nphi_corr"][55:59], nphi_meas[55:59])

    # Joint crossplot consistency check passes cleanly
    assert js["vsh_dn_vs_gr_median_abs"] is not None
    assert js["vsh_dn_vs_gr_median_abs"] < 0.15
    assert js["phantom_crossover_count"] == 0


def test_reconstruct_badhole_nd_sonic_vsh_and_neu_from_rhob_methods():
    w = _make_synthetic_well(n=80, seed=17)
    nphi_true = w["nphi"].copy()
    nphi_meas = nphi_true.copy()
    nphi_meas[25:33] = 0.56
    dtc_skip = w["dtc"].copy()
    dtc_skip[10] = 200.0  # Good-hole sonic cycle skip

    # 1. Gardner RHOB + auto-paired Sonic+VSH_GR NPHI
    res_sonic = reconstruct_badhole_nd(
        rhob=w["rhob_meas"],
        nphi=nphi_meas,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        vsh_gr=w["vsh"],
        dtc=dtc_skip,
        dcali=w["dcali"],
        method="gardner",
        nphi_scope="severe_only",
    )
    assert res_sonic["rhob_summary"]["method_used"] == "gardner"
    assert res_sonic["nphi_summary"]["method_used"] == "sonic_vsh"
    assert res_sonic["nphi_summary"]["sonic_calibrated"] is True
    assert (
        float(np.mean(np.abs(res_sonic["nphi_corr"][25:33] - nphi_true[25:33]))) < 0.04
    )

    # 2. Gardner RHOB + Crossplot-consistent neu_from_rhob NPHI
    res_xplot = reconstruct_badhole_nd(
        rhob=w["rhob_meas"],
        nphi=nphi_meas,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        vsh_gr=w["vsh"],
        dtc=w["dtc"],
        dcali=w["dcali"],
        method="gardner",
        nphi_method="neu_from_rhob",
        nphi_scope="severe_only",
        rho_ma=2.65,
        phin_sh=0.33,
        phid_sh=0.05,
        rho_water=1.0,
    )
    assert res_xplot["nphi_summary"]["method_used"] == "neu_from_rhob"
    # By construction, neu_from_rhob enforces VSH_DN == VSH_GR on reconstructed badhole rows
    assert res_xplot["joint_summary"]["vsh_dn_vs_gr_mae"] is not None
    assert res_xplot["joint_summary"]["vsh_dn_vs_gr_mae"] < 0.02


def test_reconstruct_badhole_nd_rhob_only_scope_leaves_nphi_untouched():
    w = _make_synthetic_well(n=80, seed=21)
    nphi_meas = w["nphi"].copy()
    nphi_meas[25:33] = 0.55

    res = reconstruct_badhole_nd(
        rhob=w["rhob_meas"],
        nphi=nphi_meas,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        gr=w["gr"],
        dtc=w["dtc"],
        rt=w["rt"],
        dcali=w["dcali"],
        method="auto",
        nphi_scope="rhob_only",
    )
    assert res["nphi_summary"]["enabled"] is False
    assert res["nphi_summary"]["reconstructed_count"] == 0
    assert np.all(res["nphi_flag"] == 0.0)
    np.testing.assert_allclose(res["nphi_corr"], nphi_meas)


def test_workspace_litho_poro_joint_nd_eliminates_false_clay_bias_in_severe_washout(
    patched_well_client,
):
    client, state, w = patched_well_client
    root = "/quick_pp/workspace/projects/1/wells/W1"

    # Simulate a severe sand washout at 25..32: low RHOB (1.72) AND borehole-inflated NPHI (0.55)
    state["df"].loc[25:32, "NPHI"] = 0.55
    state["df"].loc[25:32, "RHOB"] = 1.72
    state["df"].loc[25:32, "DCALI"] = 5.5
    # Also inject a mild badhole interval at 12..14 (DCALI = 1.8, NPHI unaffected)
    state["df"].loc[12:14, "BADHOLE"] = 1.0
    state["df"].loc[12:14, "RHOB"] = 1.92
    state["df"].loc[12:14, "DCALI"] = 1.8

    # 1. RHOB-only treatment leaves NPHI=0.55 inflated -> severe clay/porosity bias in SSC + neu_den
    coal_opts = {
        "enable_coal_flagging": True,
        "coal_exclude_washout": True,
        "coal_washout_dcali": 2.5,
    }
    r_lith_rhob_only = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_rhob_method": "auto",
            "badhole_nphi_scope": "rhob_only",
            **coal_opts,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_lith_rhob_only.status_code == 200, r_lith_rhob_only.text
    b_ro = r_lith_rhob_only.json()
    assert b_ro["badhole_nphi_summary"]["enabled"] is False
    assert "NPHI_NEU_CORR" not in b_ro["data"]
    vclay_rhob_only = np.asarray(b_ro["data"]["VCLAY"], dtype=float)[25:33]

    r_poro_rhob_only = client.post(
        f"{root}/porosity",
        json={
            "method": "neu_den",
            "lithology_model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_nphi_scope": "rhob_only",
            **coal_opts,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_poro_rhob_only.status_code == 200, r_poro_rhob_only.text
    p_ro = r_poro_rhob_only.json()
    phit_rhob_only = np.asarray(p_ro["data"]["PHIT"], dtype=float)[25:33]
    phie_rhob_only = np.asarray(p_ro["data"]["PHIE"], dtype=float)[25:33]

    # 2. Joint RHOB + NPHI (severe_only) via QAQC /badhole_nd_reconstruct alias, then Litho + Poro
    r_qaqc_nd = client.post(
        f"{root}/badhole_nd_reconstruct",
        json={
            "method": "auto",
            "nphi_scope": "severe_only",
            **coal_opts,
            "save": True,
        },
    )
    assert r_qaqc_nd.status_code == 200, r_qaqc_nd.text
    q_body = r_qaqc_nd.json()
    assert (
        q_body["reconstruct_summary"]["reconstructed_count"] == 11
    )  # 8 severe + 3 mild
    assert q_body["nphi_reconstruct_summary"]["enabled"] is True
    assert (
        q_body["nphi_reconstruct_summary"]["reconstructed_count"] == 8
    )  # severe only!
    assert q_body["joint_summary"]["joint_multivariate"] is True
    assert "NPHI_NEU_CORR" in q_body["data"]
    assert "NPHI_SYN" in q_body["data"]
    assert "NEU_CORR_FLAG" in q_body["data"]

    # Reuse QAQC curves in Lithology & Porosity (severe_only matches saved coverage -> source='qaqc')
    r_lith_nd = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_nphi_scope": "severe_only",
            "use_qaqc_rhob_recon": True,
            **coal_opts,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": True,
        },
    )
    assert r_lith_nd.status_code == 200, r_lith_nd.text
    b_nd = r_lith_nd.json()
    assert b_nd["badhole_rhob_summary"]["source"] == "qaqc"
    assert b_nd["badhole_nphi_summary"]["source"] == "qaqc"
    assert b_nd["badhole_nphi_summary"]["reconstructed_count"] == 8
    vclay_nd = np.asarray(b_nd["data"]["VCLAY"], dtype=float)[25:33]

    r_poro_nd = client.post(
        f"{root}/porosity",
        json={
            "method": "neu_den",
            "lithology_model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_nphi_scope": "severe_only",
            "use_qaqc_rhob_recon": True,
            **coal_opts,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_poro_nd.status_code == 200, r_poro_nd.text
    p_nd = r_poro_nd.json()
    phit_nd = np.asarray(p_nd["data"]["PHIT"], dtype=float)[25:33]
    phie_nd = np.asarray(p_nd["data"]["PHIE"], dtype=float)[25:33]
    assert "nphi_used" in p_nd
    assert p_nd["badhole_nphi_summary"]["reconstructed_count"] == 8

    # Joint RHOB+NPHI repair eliminates false VCLAY inflation, rescues collapsed PHIE
    # in sand/shaly-sand beds (pure shale stays cleanly at PHIE = 0), and reduces PHIT error!
    assert float(np.mean(vclay_nd)) < float(np.mean(vclay_rhob_only)) - 0.15
    assert np.all(phie_nd >= phie_rhob_only)
    assert np.any(phie_nd > phie_rhob_only + 0.02)
    assert float(np.mean(phie_nd)) > float(np.mean(phie_rhob_only)) + 0.01
    err_phit_ro = float(np.mean(np.abs(phit_rhob_only - w["phi_true"][25:33])))
    err_phit_nd = float(np.mean(np.abs(phit_nd - w["phi_true"][25:33])))
    assert err_phit_nd < err_phit_ro
    assert err_phit_nd < 0.03

    # 3. Switching scope to 'all_badhole' with use_qaqc_rhob_recon=True detects uncovered mild rows
    #    (12..14) and automatically recomputes fresh inline!
    r_lith_all = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_nphi_scope": "all_badhole",
            "use_qaqc_rhob_recon": True,
            **coal_opts,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_lith_all.status_code == 200, r_lith_all.text
    b_all = r_lith_all.json()
    assert b_all["badhole_nphi_summary"]["source"] == "inline"
    assert b_all["badhole_nphi_summary"]["reconstructed_count"] == 11


# ---------------------------------------------------------------------------
# 3. DTC & DTS reconstruction, metric sonic units, cascade, and edge guards
# ---------------------------------------------------------------------------


def test_reconstruct_badhole_rhob_handles_metric_us_per_m_dtc():
    w = _make_synthetic_well()
    dtc_metric = w["dtc"] * 3.28084  # us/ft -> us/m (~220..420 us/m)

    rhob_corr, _, flag, summary = reconstruct_badhole_rhob(
        rhob=w["rhob_meas"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        dtc=dtc_metric,
        method="gardner",
    )
    assert summary["method_used"] == "gardner"
    assert summary["gardner_calibrated"] is True
    assert summary["reconstructed_count"] == 8
    assert float(np.mean(np.abs(rhob_corr[25:33] - w["rhob_true"][25:33]))) < 0.10


def test_reconstruct_badhole_dtc_cycle_skip_faust_and_coal_protection():
    w = _make_synthetic_well()
    dtc_meas = w["dtc"].copy()
    # Mild DRHO-only badhole at 12..14 where DTC is still valid (must NOT be overwritten in sonic_qc)
    bh = w["badhole"].copy()
    bh[12:15] = True
    # Cycle skip & mud arrival inside badhole (26..29) + isolated gauge-hole cycle skip at 42
    dtc_meas[26:30] = 195.0
    dtc_meas[42] = 175.0
    # Coal seam genuinely has slow DTC (125 us/ft) and must stay protected
    dtc_meas[55:59] = 125.0

    active_mask, cs_mask = resolve_badhole_dtc_mask(
        dtc=dtc_meas,
        badhole_mask=bh,
        coal_mask=w["coal"],
        rhob=w["rhob_meas"],
        dcali=w["dcali"],
        scope="sonic_qc",
    )
    assert np.all(active_mask[26:30])
    assert active_mask[42]
    assert not np.any(active_mask[12:15])  # Mild DRHO-only badhole untouched!
    assert not np.any(active_mask[55:59])  # Coal protected!
    assert cs_mask.sum() >= 5

    dtc_corr, dtc_syn, flag, summary = reconstruct_badhole_dtc(
        dtc=dtc_meas,
        badhole_mask=bh,
        coal_mask=w["coal"],
        gr=w["gr"],
        vsh_gr=w["vsh"],
        rt=w["rt"],
        rhob=w["rhob_meas"],
        depth=w["depth"],
        dcali=w["dcali"],
        scope="sonic_qc",
        method="auto",
    )
    assert summary["enabled"] is True
    assert summary["reconstructed_count"] >= 5
    assert np.all(flag[26:30] == 1.0)
    assert flag[42] == 1.0
    assert np.all(flag[12:15] == 0.0)
    assert np.all(flag[55:59] == 0.0)
    np.testing.assert_allclose(dtc_corr[55:59], 125.0)
    assert float(np.mean(np.abs(dtc_corr[26:30] - w["dtc"][26:30]))) < 10.0

    # Faust mode with elevated RT inside repaired zone emits HC guardrail warning
    rt_hc = w["rt"].copy()
    rt_hc[26:30] = 120.0
    _, _, _, f_summary = reconstruct_badhole_dtc(
        dtc=dtc_meas,
        badhole_mask=bh,
        coal_mask=w["coal"],
        rt=rt_hc,
        depth=w["depth"],
        dcali=w["dcali"],
        scope="sonic_qc",
        method="faust",
    )
    assert f_summary["method_used"] == "faust"
    assert f_summary["hc_risk_count"] > 0
    assert any("RT-driven" in msg for msg in f_summary["warnings"])


def test_reconstruct_badhole_dts_castagna_and_vp_vs_bounds():
    w = _make_synthetic_well()
    # Realistic wet Castagna shear slowness (Vp/Vs ~ 1.7 - 2.0)
    vp_ms = 304800.0 / w["dtc"]
    vs_true_ms = 0.8042 * vp_ms - 855.9
    dts_true = 304800.0 / vs_true_ms

    dts_meas = dts_true.copy()
    # Inject badhole dipole washout blowout (25..32) + unphysical Vp/Vs < 1.42 at index 40
    dts_meas[25:33] = 420.0
    dts_meas[40] = w["dtc"][40] * 1.15  # unphysical negative Poisson's ratio

    active_dts, vp_vs_bad = resolve_badhole_dts_mask(
        dts=dts_meas,
        dtc=w["dtc"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        dcali=w["dcali"],
        scope="sonic_qc",
    )
    assert np.all(active_dts[25:33])
    assert active_dts[40]
    assert vp_vs_bad[40]
    assert not np.any(active_dts[55:59])  # Coal protected

    dts_corr, dts_syn, flag, summary = reconstruct_badhole_dts(
        dts=dts_meas,
        dtc=w["dtc"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        rhob=w["rhob_true"],
        gr=w["gr"],
        vsh_gr=w["vsh"],
        rt=w["rt"],
        depth=w["depth"],
        dcali=w["dcali"],
        scope="sonic_qc",
        method="castagna",
    )
    assert summary["enabled"] is True
    assert summary["method_used"] == "castagna"
    assert summary["castagna_calibrated"] is True
    assert summary["vp_vs_fixed_count"] >= 1
    assert np.all(flag[25:33] == 1.0)
    assert flag[40] == 1.0
    # Verify physical Vp/Vs bounds on all repaired samples
    repaired_idx = flag >= 0.5
    vp_vs_after = dts_corr[repaired_idx] / w["dtc"][repaired_idx]
    assert np.all((vp_vs_after >= 1.419) & (vp_vs_after <= 3.001))
    assert float(np.mean(np.abs(dts_corr[25:33] - dts_true[25:33]))) < 10.0


def test_reconstruct_badhole_nd_three_stage_dtc_rhob_dts_cascade():
    w = _make_synthetic_well()
    vp_ms = 304800.0 / w["dtc"]
    dts_true = 304800.0 / (0.8042 * vp_ms - 855.9)

    dtc_meas = w["dtc"].copy()
    dtc_meas[26:30] = 195.0  # Badhole cycle skip / mud arrival
    nphi_meas = w["nphi"].copy()
    nphi_meas[25:33] = 0.54  # Severe washout NPHI inflation
    dts_meas = dts_true.copy()
    dts_meas[25:33] = 430.0  # Washout DTS blowout

    res = reconstruct_badhole_nd(
        rhob=w["rhob_meas"],
        nphi=nphi_meas,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        vsh_gr=w["vsh"],
        gr=w["gr"],
        dtc=dtc_meas,
        dts=dts_meas,
        rt=w["rt"],
        depth=w["depth"],
        dcali=w["dcali"],
        method="auto",
        nphi_scope="severe_only",
        dtc_scope="sonic_qc",
        dts_scope="sonic_qc",
        feather_pts=1,
    )
    assert res["dtc_summary"]["enabled"] is True
    assert res["dts_summary"]["enabled"] is True
    assert res["dtc_summary"]["reconstructed_count"] >= 4
    assert res["dts_summary"]["reconstructed_count"] >= 8
    # Because Stage 1 repaired DTC before Stage 2, RHOB and NPHI recovery remain accurate
    assert (
        float(np.mean(np.abs(res["rhob_corr"][25:33] - w["rhob_true"][25:33]))) < 0.08
    )
    assert float(np.mean(np.abs(res["nphi_corr"][25:33] - w["nphi"][25:33]))) < 0.05
    assert float(np.mean(np.abs(res["dts_corr"][25:33] - dts_true[25:33]))) < 15.0
    assert res["joint_summary"]["dtc_enabled"] is True
    assert res["joint_summary"]["dts_enabled"] is True


def test_badhole_flagging_buffer_and_bridge_gap():
    n = 40
    df = pd.DataFrame(
        {
            "DEPTH": np.linspace(1000.0, 1020.0, n),
            "CALI": np.full(n, 8.5),
            "BS": np.full(n, 8.5),
            "RHOB": np.full(n, 2.45),
            "NPHI": np.full(n, 0.18),
        }
    )
    # Two washouts separated by a 2-sample gap (indices 10..12 and 15..17; gap = 13, 14)
    df.loc[10:12, "CALI"] = 13.0
    df.loc[15:17, "CALI"] = 13.0

    base = badhole_flagging(
        df, thold=2.0, auto_bitsize=False, buffer_pts=0, bridge_gap=0
    )
    assert int(base["BADHOLE"].sum()) == 6
    assert base.loc[13, "BADHOLE"] == 0 and base.loc[14, "BADHOLE"] == 0

    bridged = badhole_flagging(
        df, thold=2.0, auto_bitsize=False, buffer_pts=1, bridge_gap=2
    )
    # Gap (13, 14) bridged + 1-sample shoulders at 9 and 18 -> 10 samples total (9..18)
    assert np.all(bridged.loc[9:18, "BADHOLE"].to_numpy() == 1)
    assert int(bridged["BADHOLE"].sum()) == 10


def test_workspace_endpoint_dtc_dts_cascade_and_sonic_porosity(patched_well_client):
    client, state, w = patched_well_client
    root = "/quick_pp/workspace/projects/1/wells/W1"
    vp_ms = 304800.0 / w["dtc"]
    dts_true = 304800.0 / (0.8042 * vp_ms - 855.9)
    dtc_meas = w["dtc"].copy()
    dtc_meas[26:30] = 195.0
    dts_meas = dts_true.copy()
    dts_meas[25:33] = 430.0
    nphi_meas = w["nphi"].copy()
    nphi_meas[25:33] = 0.54

    state["df"]["DTC"] = dtc_meas
    state["df"]["DTS"] = dts_meas
    state["df"]["NPHI"] = nphi_meas
    state["df"]["COAL_FLAG"] = w["coal"].astype(float)

    r = client.post(
        f"{root}/badhole_nd_reconstruct",
        json={
            "method": "auto",
            "nphi_scope": "severe_only",
            "dtc_scope": "sonic_qc",
            "dtc_method": "auto",
            "dts_scope": "sonic_qc",
            "dts_method": "castagna",
            "feather_pts": 1,
            "enable_coal_flagging": True,
            "save": True,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dtc_reconstruct_summary"]["enabled"] is True
    assert body["dts_reconstruct_summary"]["enabled"] is True
    assert "DTC_CORR" in body["data"]
    assert "DTC_SYN" in body["data"]
    assert "DTS_CORR" in body["data"]
    assert "DTS_SYN" in body["data"]
    assert "DTC_CORR" in state["df"].columns
    assert "DTS_CORR" in state["df"].columns

    # Downstream sonic porosity in reconstruct mode consumes DTC_CORR instead of raw cycle-skipped DTC
    r_lith = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "use_qaqc_rhob_recon": True,
            "enable_coal_flagging": True,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": True,
        },
    )
    assert r_lith.status_code == 200, r_lith.text
    r_poro = client.post(
        f"{root}/porosity",
        json={
            "method": "sonic_wyllie",
            "lithology_model": "ssc",
            "badhole_treatment": "reconstruct",
            "use_qaqc_rhob_recon": True,
            "enable_coal_flagging": True,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_poro.status_code == 200, r_poro.text
    phit_sonic = np.asarray(r_poro.json()["data"]["PHIT"], dtype=float)[26:30]
    # Raw DTC=195 us/ft would have yielded PHIT ~ 1.0; repaired DTC_CORR yields realistic porosity < 0.40
    assert np.all(np.isfinite(phit_sonic))
    assert float(np.mean(phit_sonic)) < 0.40


# ---------------------------------------------------------------------------
# 4. Soundness revisit tests (anti-circularity, true OOF CV, Huber, OOD,
#    exclude_rt_in_hc, Greenberg-Castagna carbonate, fit_by_zone)
# ---------------------------------------------------------------------------


def test_den_correction_prevents_circular_nphi_identity():
    w = _make_synthetic_well()
    nphi_meas = w["nphi"].copy()
    nphi_meas[25:33] = 0.54

    # 1. Without washout-tolerant sonic/RT, NPHI must NOT be circularly spliced with ΔφN = 0
    res_no_wt = reconstruct_badhole_nd(
        rhob=w["rhob_meas"],
        nphi=nphi_meas,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        vsh_gr=w["vsh"],
        dcali=w["dcali"],
        method="den_correction",
        nphi_scope="all_badhole",
    )
    assert res_no_wt["rhob_summary"]["method_used"] == "den_correction"
    assert res_no_wt["nphi_summary"]["method_used"] == "skipped_circular"
    assert res_no_wt["nphi_summary"]["reconstructed_count"] == 0
    assert np.all(res_no_wt["nphi_flag"] == 0.0)
    assert any(
        "circular" in msg.lower() for msg in res_no_wt["nphi_summary"]["warnings"]
    )

    # 2. When washout-tolerant DTC+GR+RT exist, NPHI automatically pivots to Ridge instead of circular identity
    res_with_wt = reconstruct_badhole_nd(
        rhob=w["rhob_meas"],
        nphi=nphi_meas,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        vsh_gr=w["vsh"],
        gr=w["gr"],
        dtc=w["dtc"],
        rt=w["rt"],
        depth=w["depth"],
        dcali=w["dcali"],
        method="den_correction",
        nphi_scope="severe_only",
    )
    assert res_with_wt["nphi_summary"]["method_used"] == "multivariate"
    assert res_with_wt["nphi_summary"]["reconstructed_count"] == 8
    assert abs(res_with_wt["nphi_summary"]["mean_dnphi"]) > 0.15


def test_rhob_syn_on_good_hole_is_true_out_of_fold_cv():
    w = _make_synthetic_well(n=90, seed=11)
    _, rhob_syn, _, summary = reconstruct_badhole_rhob(
        rhob=w["rhob_meas"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        gr=w["gr"],
        dtc=w["dtc"],
        rt=w["rt"],
        depth=w["depth"],
        method="multivariate",
    )
    gh = (~w["badhole"]) & (~w["coal"]) & np.isfinite(rhob_syn)
    rmse_from_syn = float(np.sqrt(np.mean((rhob_syn[gh] - w["rhob_meas"][gh]) ** 2)))
    # Because rhob_syn on good-hole train_idx holds true out-of-fold CV predictions,
    # RMSE recomputed from rhob_syn matches backend 5-block CV RMSE exactly!
    assert abs(rmse_from_syn - summary["good_hole_rmse"]) < 1e-3


def test_huber_irls_resists_unflagged_outliers_and_reports_ood():
    w = _make_synthetic_well(n=90, seed=19)
    rhob_noisy = w["rhob_meas"].copy()
    # Inject 3 unflagged severe washout spikes inside "good hole"
    rhob_noisy[[5, 12, 48]] = 1.75
    # Push GR out-of-domain inside badhole so OOD extrapolation guard triggers
    gr_ood = w["gr"].copy()
    gr_ood[25:28] = 260.0

    rhob_corr, _, _, summary = reconstruct_badhole_rhob(
        rhob=rhob_noisy,
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        gr=gr_ood,
        dtc=w["dtc"],
        rt=w["rt"],
        depth=w["depth"],
        method="multivariate",
    )
    assert summary["ood_count"] >= 3
    assert any("extrapolation" in msg.lower() for msg in summary["warnings"])
    # In-domain badhole rows (28..32) still closely recover true density despite unflagged spikes
    assert float(np.mean(np.abs(rhob_corr[28:33] - w["rhob_true"][28:33]))) < 0.06


def test_exclude_rt_in_hc_drops_rt_and_avoids_pay_bias():
    w = _make_synthetic_well(n=80, seed=23)
    rt_pay = w["rt"].copy()
    rt_pay[25:33] = 500.0  # Strong HC pay resistivity inside washout

    rhob_corr, _, _, summary = reconstruct_badhole_rhob(
        rhob=w["rhob_meas"],
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        gr=w["gr"],
        dtc=w["dtc"],
        rt=rt_pay,
        depth=w["depth"],
        method="multivariate",
        exclude_rt_in_hc=True,
    )
    assert "log10(RT)" not in summary["predictors_used"]
    assert float(np.mean(np.abs(rhob_corr[25:33] - w["rhob_true"][25:33]))) < 0.05


def test_greenberg_castagna_carbonate_fallback_and_fit_by_zone():
    # 1. Uncalibrated Greenberg-Castagna fallback differentiates dolomite vs sandstone
    dtc_const = np.full(15, 60.0)  # Vp = 5080 m/s
    dts_missing = np.full(15, np.nan)
    bh_all = np.ones(15, dtype=bool)
    dts_sand, _, _, _ = reconstruct_badhole_dts(
        dts=dts_missing,
        dtc=dtc_const,
        badhole_mask=bh_all,
        scope="all_badhole",
        method="castagna",
        lith_model="ssc",
    )
    dts_dolo, _, _, _ = reconstruct_badhole_dts(
        dts=dts_missing,
        dtc=dtc_const,
        badhole_mask=bh_all,
        scope="all_badhole",
        method="castagna",
        lith_model="dolostone",
    )
    # Dolomite has higher Vp/Vs (~1.8) than clean quartz sandstone (~1.6) -> slower DTS (higher us/ft)
    assert float(np.mean(dts_dolo)) > float(np.mean(dts_sand)) + 5.0

    # 2. Zone-stratified fitting reduces blind RMSE across contrasting clastic + carbonate formations
    rng = np.random.default_rng(101)
    n = 120
    depth = np.linspace(2000.0, 2060.0, n)
    zones = np.array(["CLASTIC"] * 60 + ["CARBONATE"] * 60, dtype=object)
    gr = np.concatenate([rng.uniform(25, 110, 60), rng.uniform(10, 45, 60)])
    dtc = np.concatenate([rng.uniform(70, 105, 60), rng.uniform(48, 72, 60)])
    # Contrasting density-sonic slopes/offsets in clastic vs carbonate
    rhob_true = np.concatenate(
        [
            2.75 - 0.0055 * dtc[:60] + 0.0015 * gr[:60] + rng.normal(0, 0.01, 60),
            3.12 - 0.0075 * dtc[60:] - 0.001 * gr[60:] + rng.normal(0, 0.01, 60),
        ]
    )
    nphi = np.clip((2.70 - rhob_true) / 1.7 + 0.002 * gr, 0.01, 0.45)
    bh = np.zeros(n, dtype=bool)
    bh[20:25] = True
    bh[85:90] = True
    rhob_meas = rhob_true.copy()
    rhob_meas[bh] = 1.75

    res_global = reconstruct_badhole_nd(
        rhob=rhob_meas,
        nphi=nphi,
        badhole_mask=bh,
        gr=gr,
        dtc=dtc,
        depth=depth,
        method="multivariate",
        nphi_scope="rhob_only",
        zones=zones,
        fit_by_zone=False,
    )
    res_zoned = reconstruct_badhole_nd(
        rhob=rhob_meas,
        nphi=nphi,
        badhole_mask=bh,
        gr=gr,
        dtc=dtc,
        depth=depth,
        method="multivariate",
        nphi_scope="rhob_only",
        zones=zones,
        fit_by_zone=True,
    )
    assert res_zoned["joint_summary"]["fit_by_zone"] is True
    assert set(res_zoned["joint_summary"]["zones_calibrated"]) == {
        "CLASTIC",
        "CARBONATE",
    }
    assert (
        res_zoned["rhob_summary"]["good_hole_rmse"]
        < res_global["rhob_summary"]["good_hole_rmse"]
    )
    assert float(np.mean(np.abs(res_zoned["rhob_corr"][bh] - rhob_true[bh]))) < 0.04


def test_anchor_and_splice_curve_ties_boundaries_preserves_gauge_and_guards_bed_boundary():
    n = 60
    depth = np.linspace(11000.0, 11029.5, n)  # 0.5 ft step
    true_curve = 2.40 + 0.04 * np.sin(np.linspace(0, 3 * np.pi, n))
    # Synthetic model has a +0.14 g/cc local offset bias (typical bottom-boundary cliff)
    syn_curve = true_curve - 0.14
    splice = np.zeros(n, dtype=bool)
    splice[20:36] = True  # 8 ft washout interval (> 2 * 3 ft taper)
    raw = true_curve.copy()
    raw[splice] = 1.70
    gr = np.full(n, 45.0)
    dtc = np.full(n, 82.0)

    out_hard, qc_hard = anchor_and_splice_curve(
        raw, syn_curve, splice, depth=depth, gr=gr, dtc=dtc, splice_mode="hard_splice"
    )
    out_tied, qc_tied = anchor_and_splice_curve(
        raw,
        syn_curve,
        splice,
        depth=depth,
        gr=gr,
        dtc=dtc,
        splice_mode="anchored_taper",
        taper_depth_ft=3.0,
        cv_rmse=0.075,
    )

    # Good-hole samples outside splice_mask are 100% untouched
    np.testing.assert_array_equal(out_tied[~splice], raw[~splice])
    # Hard splice leaves the 0.14 g/cc cliff; anchored_taper collapses it smoothly
    assert qc_hard["max_edge_step"] is not None and qc_hard["max_edge_step"] > 0.12
    assert qc_tied["max_edge_step"] is not None and qc_tied["max_edge_step"] < 0.02
    assert qc_tied["anchored_edges_count"] == 2
    assert qc_tied["discontinuous_edges_count"] == 0

    # Bed-boundary guard: a sharp 80 API GR jump at the bottom shoulder attenuates smear
    gr_bed = gr.copy()
    gr_bed[36:] = 125.0
    out_bed, _ = anchor_and_splice_curve(
        raw,
        syn_curve,
        splice,
        depth=depth,
        gr=gr_bed,
        dtc=dtc,
        splice_mode="anchored_taper",
        taper_depth_ft=3.0,
        cv_rmse=0.075,
    )
    # Bottom interior sample should shift much less across a sharp bed boundary than within a uniform bed
    assert abs(out_bed[35] - syn_curve[35]) < 0.4 * abs(out_tied[35] - syn_curve[35])


def test_missing_both_rhob_and_nphi_reconstructed_from_dtc_and_gr_with_missing_rt(
    patched_well_client,
):
    client, state, w = patched_well_client
    root = "/quick_pp/workspace/projects/1/wells/W1"

    # 1. Both RHOB and NPHI missing OUTSIDE BADHOLE (indices 14..18) while DTC & GR are valid
    # 2. Inside BADHOLE (indices 28..30), RT is ALSO missing (NaN) while DTC & GR are valid!
    state["df"].loc[14:18, "RHOB"] = np.nan
    state["df"].loc[14:18, "NPHI"] = np.nan
    state["df"].loc[14:18, "BADHOLE"] = 0.0
    state["df"].loc[28:30, "RHOB"] = np.nan
    state["df"].loc[28:30, "NPHI"] = np.nan
    state["df"].loc[28:30, "RT"] = np.nan

    r_lith = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_rhob_method": "auto",
            "badhole_nphi_scope": "all_badhole",
            "badhole_infill_missing_nd": True,
            "enable_coal_flagging": True,
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "save": False,
        },
    )
    assert r_lith.status_code == 200, r_lith.text
    body = r_lith.json()
    rhob_corr = np.asarray(body["data"]["RHOB_DEN_CORR"], dtype=float)
    nphi_corr = np.asarray(body["data"]["NPHI_NEU_CORR"], dtype=float)
    den_flag = np.asarray(body["data"]["DEN_CORR_FLAG"], dtype=float)
    neu_flag = np.asarray(body["data"]["NEU_CORR_FLAG"], dtype=float)
    vsand = np.asarray(body["data"]["VSAND"], dtype=float)

    # Every missing RHOB/NPHI row (14..18) AND RT-null badhole row (28..30) is recovered cleanly
    assert np.all(np.isfinite(rhob_corr[14:19]))
    assert np.all(np.isfinite(nphi_corr[14:19]))
    assert np.all(np.isfinite(rhob_corr[28:31]))
    assert np.all(np.isfinite(nphi_corr[28:31]))
    assert np.all(np.isfinite(vsand[14:19]))
    assert np.all(np.isfinite(vsand[28:31]))
    # Missing-data infill carries provenance code 2.0; RT-null subset fallback in badhole carries 3.0
    assert np.all(den_flag[14:19] == 2.0)
    assert np.all(neu_flag[14:19] == 2.0)
    assert np.all(den_flag[28:31] == 3.0)
    assert body["badhole_rhob_summary"]["missing_infilled_count"] == 5
    assert body["badhole_rhob_summary"]["subset_fallback_count"] >= 3


def test_heidrun_like_hc_tight_coal_washout_and_uncertainty_sigma():
    from quick_pp.uncertainty import run_log_uncertainty

    rng = np.random.default_rng(123)
    n = 160
    depth = np.linspace(
        11040.0, 11040.0 + 0.5 * (n - 1), n
    )  # 80 ft short reservoir window
    vsh = np.clip(0.45 + 0.4 * np.sin(np.linspace(0, 5 * np.pi, n)), 0.05, 0.95)
    gr = 20.0 + 100.0 * vsh + rng.normal(0.0, 2.0, n)
    phi_true = np.clip(0.26 * (1.0 - vsh) + 0.07 * vsh, 0.04, 0.30)
    rhob_wet = (
        (2.65 * (1.0 - vsh) + 2.70 * vsh) * (1.0 - phi_true)
        + 1.0 * phi_true
        + rng.normal(0.0, 0.012, n)
    )
    nphi_wet = np.clip(phi_true + 0.30 * vsh + rng.normal(0.0, 0.008, n), 0.02, 0.48)
    dtc = (
        55.5 * (1.0 - phi_true)
        + 189.0 * phi_true
        + 14.0 * vsh
        + rng.normal(0.0, 1.0, n)
    )

    # 60% HC pay with wildly high RT (decoupled from porosity)
    hc_flag = (vsh < 0.55).astype(float)
    rt = np.where(hc_flag >= 0.5, rng.uniform(40.0, 500.0, n), rng.uniform(1.0, 3.0, n))

    # Tight cemented streaks (20 pts) + Coal (4 pts) + Badhole washout (12 pts) + Missing gap (5 pts)
    tight = np.zeros(n, dtype=bool)
    tight[10:25] = True
    rhob_wet[tight] = 2.74
    nphi_wet[tight] = 0.02
    coal = np.zeros(n, dtype=bool)
    coal[40:44] = True
    rhob_wet[coal] = 1.42
    nphi_wet[coal] = 0.48
    bh = np.zeros(n, dtype=bool)
    bh[60:72] = True
    rhob_meas = rhob_wet.copy()
    nphi_meas = nphi_wet.copy()
    rhob_meas[bh] = 1.75
    nphi_meas[bh] = 0.55
    rhob_meas[90:95] = np.nan
    nphi_meas[90:95] = np.nan

    res = reconstruct_badhole_nd(
        rhob=rhob_meas,
        nphi=nphi_meas,
        badhole_mask=bh,
        coal_mask=coal,
        tight_mask=tight,
        vsh_gr=vsh,
        gr=gr,
        dtc=dtc,
        rt=rt,
        depth=depth,
        hc_flag=hc_flag,
        method="auto",
        nphi_scope="all_badhole",
        exclude_rt_in_hc="auto",
        infill_missing_nd=True,
        splice_mode="anchored_taper",
        rho_ma=2.65,
        phin_sh=0.35,
        phid_sh=0.05,
        rho_water=1.0,
    )
    js = res["joint_summary"]
    assert js["rt_auto_dropped"] is True
    assert js["depth_omitted_short_span"] is True
    assert js["calibration_hygiene"]["tight_excluded"] >= 10
    assert "log10(RT)" not in res["rhob_summary"]["predictors_used"]
    assert "DEPTH" not in res["rhob_summary"]["predictors_used"]
    assert js["max_edge_drhob"] is not None and js["max_edge_drhob"] < 0.04
    assert np.all(np.isfinite(res["rhob_corr"][90:95]))
    assert np.all(np.isfinite(res["nphi_corr"][90:95]))
    assert np.all(np.isfinite(res["rhob_sigma"][bh]))
    assert np.all(np.isnan(res["rhob_sigma"][(~bh) & (~res["missing_rhob_mask"])]))

    # Uncertainty engine widens P90-P10 porosity spread where RHOB_RECON_SIGMA is present
    unc_df = pd.DataFrame(
        {
            "DEPTH": depth,
            "GR": gr,
            "RT": rt,
            "RHOB": res["rhob_corr"],
            "NPHI": res["nphi_corr"],
            "BADHOLE": bh.astype(float),
            "COAL_FLAG": coal.astype(float),
            "DEN_CORR_FLAG": res["rhob_flag"],
            "RHOB_DEN_CORR": res["rhob_corr"],
            "NPHI_NEU_CORR": res["nphi_corr"],
            "RHOB_RECON_SIGMA": res["rhob_sigma"],
            "NPHI_RECON_SIGMA": res["nphi_sigma"],
        }
    )
    unc_res = run_log_uncertainty(unc_df, n_samples=40, seed=7)
    p10 = np.asarray(unc_res["PHIT_P10"], dtype=float)
    p90 = np.asarray(unc_res["PHIT_P90"], dtype=float)
    assert float(np.nanmean(p90[bh] - p10[bh])) > float(
        np.nanmean(p90[100:130] - p10[100:130])
    )


def test_step2_imputation_wires_imp_flag_excludes_badhole_and_ties_boundaries(
    monkeypatch,
):
    from quick_pp.app.backend.services.workspace import (
        WorkspaceImputationRequest,
        workspace_impute,
    )

    w = _make_synthetic_well(n=80, seed=55)
    df = pd.DataFrame(
        {
            "DEPTH": w["depth"],
            "GR": w["gr"],
            "DTC": w["dtc"],
            "RT": w["rt"],
            "RHOB": w["rhob_meas"],
            "NPHI": w["nphi"],
            "BADHOLE": w["badhole"].astype(float),
            "COAL_FLAG": w["coal"].astype(float),
        }
    )
    # Inject a 5-point missing RHOB+NPHI gap at 42..46
    df.loc[42:46, "RHOB"] = np.nan
    df.loc[42:46, "NPHI"] = np.nan
    saved_frames: list[pd.DataFrame] = []

    monkeypatch.setattr(
        ws_service,
        "_load_multi_well_dfs",
        lambda *args, **kwargs: [df.assign(WELL_NAME="W1")],
    )
    monkeypatch.setattr(
        ws_service,
        "_save_curves_to_well",
        lambda project_id, wn, out_df: (
            saved_frames.append(out_df.copy()) or len(out_df)
        ),
    )

    resp = workspace_impute(
        1,
        WorkspaceImputationRequest(
            well_names=["W1"],
            curves=["RHOB", "NPHI", "DTC", "GR", "RT"],
            method="iterative",
            replace_original=False,
            exclude_badhole_coal=True,
            log_transform_resistivity=True,
            tie_boundaries=True,
            taper_depth_ft=3.0,
        ),
    )
    assert resp["saved"] is True
    assert len(saved_frames) == 1
    out = saved_frames[0]
    assert "RHOB_IMP" in out.columns and "RHOB_IMP_FLAG" in out.columns
    assert "NPHI_IMP" in out.columns and "NPHI_IMP_FLAG" in out.columns
    assert np.all(np.isfinite(out.loc[42:46, "RHOB_IMP"]))
    assert np.all(out.loc[42:46, "RHOB_IMP_FLAG"] == 1.0)
    assert np.all(out.loc[0:41, "RHOB_IMP_FLAG"] == 0.0)
    # Downstream badhole reconstruction must exclude RHOB_IMP_FLAG == 1 rows from good-hole training
    nd = reconstruct_badhole_nd(
        rhob=out["RHOB_IMP"].to_numpy(),
        nphi=out["NPHI_IMP"].to_numpy(),
        badhole_mask=w["badhole"],
        coal_mask=w["coal"],
        gr=w["gr"],
        dtc=w["dtc"],
        rt=w["rt"],
        depth=w["depth"],
        imputed_rhob_mask=out["RHOB_IMP_FLAG"].to_numpy() >= 0.5,
        imputed_nphi_mask=out["NPHI_IMP_FLAG"].to_numpy() >= 0.5,
    )
    assert nd["joint_summary"]["calibration_hygiene"]["imputed_excluded"] == 5


def test_workspace_lithology_and_porosity_sanitize_rhob_provenance_arrays(
    patched_well_client,
):
    """Non-joint RHOB reconstruction attaches NumPy provenance arrays in qaqc.py;
    workspace endpoints must strip/sanitize them so FastAPI/Pydantic serialization succeeds.
    """
    client, _, _ = patched_well_client
    root = "/quick_pp/workspace/projects/1/wells/TEST_WELL"

    r_rec = client.post(
        f"{root}/badhole_rhob_reconstruct",
        json={
            "method": "multivariate",
            "nphi_scope": "rhob_only",
            "save": False,
        },
    )
    assert r_rec.status_code == 200, r_rec.text
    rec_body = r_rec.json()
    assert "RHOB_PROVENANCE_MASK" not in rec_body["reconstruct_summary"]
    assert "RHOB_RECON_UNCERTAINTY" not in rec_body["reconstruct_summary"]
    assert "RHOB_PROVENANCE_MASK" not in rec_body["joint_summary"]["rhob"]
    assert "RHOB_RECON_UNCERTAINTY" not in rec_body["joint_summary"]["rhob"]
    assert rec_body["reconstruct_summary"]["physical_clamped_count"] >= 0

    r_lith = client.post(
        f"{root}/lithology",
        json={
            "model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_nphi_scope": "rhob_only",
            "use_qaqc_rhob_recon": False,
            "save": False,
        },
    )
    assert r_lith.status_code == 200, r_lith.text
    lith_body = r_lith.json()
    assert "RHOB_PROVENANCE_MASK" not in lith_body["badhole_rhob_summary"]
    assert "RHOB_RECON_UNCERTAINTY" not in lith_body["badhole_rhob_summary"]
    assert "RHOB_PROVENANCE_MASK" not in lith_body["badhole_nd_summary"]["rhob"]
    assert "RHOB_RECON_UNCERTAINTY" not in lith_body["badhole_nd_summary"]["rhob"]

    r_poro = client.post(
        f"{root}/porosity",
        json={
            "method": "den",
            "lithology_model": "ssc",
            "badhole_treatment": "reconstruct",
            "badhole_nphi_scope": "rhob_only",
            "use_qaqc_rhob_recon": False,
            "save": False,
        },
    )
    assert r_poro.status_code == 200, r_poro.text
    poro_body = r_poro.json()
    assert "RHOB_PROVENANCE_MASK" not in poro_body["badhole_rhob_summary"]
    assert "RHOB_RECON_UNCERTAINTY" not in poro_body["badhole_rhob_summary"]
    assert "RHOB_PROVENANCE_MASK" not in poro_body["badhole_nd_summary"]["rhob"]
    assert "RHOB_RECON_UNCERTAINTY" not in poro_body["badhole_nd_summary"]["rhob"]

