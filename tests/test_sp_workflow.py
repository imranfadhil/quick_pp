"""Tests for the lightweight legacy-well SP log workflow:

1. Track 1 plotting (Plotly `plotly_log` and matplotlib CPI `report_plots`).
2. SP shale-baseline detrending (`sp_baseline_shift`) and QC applicability guard (`assess_sp_qc`).
3. Formation water resistivity from SP (`estimate_rw_from_sp` + `/saturation/rw_from_sp`).
4. Shale volume from SP (`shale_volume_sp` + workspace `gamma_source='sp'` / `'min_gr_sp'`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import quick_pp
from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import workspace
from quick_pp.lithology import shale_volume_sp
from quick_pp.plotter.well_log import plotly_log
from quick_pp.qaqc import assess_sp_qc, is_conductive_mud, sp_baseline_shift
from quick_pp.saturation import estimate_rw_from_sp

# ---------------------------------------------------------------------------
# 1. Baseline detrending & SP QC applicability guard
# ---------------------------------------------------------------------------


def test_top_level_sp_exports():
    assert quick_pp.sp_baseline_shift is sp_baseline_shift
    assert quick_pp.assess_sp_qc is assess_sp_qc
    assert quick_pp.estimate_rw_from_sp is estimate_rw_from_sp
    assert quick_pp.shale_volume_sp is shale_volume_sp


def test_sp_baseline_shift_removes_linear_drift_normal_and_reversed():
    depth = np.linspace(1500.0, 2000.0, 250)
    # Linear shale baseline drift from +10 mV at 1500 m to +40 mV at 2000 m
    true_baseline = 10.0 + 0.06 * (depth - 1500.0)
    sand_mask = ((depth >= 1600) & (depth <= 1650)) | (
        (depth >= 1820) & (depth <= 1870)
    )
    true_deflection = np.where(sand_mask, -75.0, 0.0)
    sp_raw = true_baseline + true_deflection

    # Automatic envelope mode (no shale_mask)
    sp_norm, base_est = sp_baseline_shift(sp_raw, depth=depth, method="linear")
    np.testing.assert_allclose(base_est, true_baseline, atol=2.0)
    np.testing.assert_allclose(sp_norm[~sand_mask], 0.0, atol=2.0)
    np.testing.assert_allclose(sp_norm[sand_mask], -75.0, atol=2.0)

    # Explicit shale_mask works identically for reversed SP (salt-saturated mud)
    sp_rev = true_baseline + np.where(sand_mask, +55.0, 0.0)
    sp_norm_rev, base_rev = sp_baseline_shift(
        sp_rev, depth=depth, shale_mask=~sand_mask, method="linear"
    )
    np.testing.assert_allclose(base_rev, true_baseline, atol=1e-6)
    np.testing.assert_allclose(sp_norm_rev[sand_mask], +55.0, atol=1e-6)

    # Piecewise mode tracks a run-to-run step shift
    sp_step = np.where(depth < 1750.0, 0.0, 35.0) + true_deflection
    sp_norm_pw, _ = sp_baseline_shift(
        sp_step, depth=depth, shale_mask=~sand_mask, method="piecewise", window=31
    )
    assert (
        abs(float(np.median(sp_norm_pw[depth < 1700][~sand_mask[depth < 1700]]))) < 1.0
    )
    assert (
        abs(float(np.median(sp_norm_pw[depth > 1800][~sand_mask[depth > 1800]]))) < 1.0
    )


def test_assess_sp_qc_flags_obm_flatline_weak_contrast_and_spikes():
    depth = np.linspace(2000.0, 2200.0, 200)
    sand = (depth >= 2050) & (depth <= 2110)
    sp_good = np.where(sand, -70.0, 0.0)

    # Healthy WBM well with RMF
    qc_ok = assess_sp_qc(sp_good, depth=depth, mud_type="WBM", rmf=0.8)
    assert qc_ok["usable"] is True
    assert qc_ok["usable_for_vsh"] is True
    assert qc_ok["usable_for_rw"] is True
    assert qc_ok["mud_compatible"] is True
    assert qc_ok["weak_salinity_contrast"] is False
    assert qc_ok["estimated_ssp_mv"] < -50.0
    assert qc_ok["warnings"] == []

    # Missing RMF: usable for Vsh, not for Rw
    qc_no_rmf = assess_sp_qc(sp_good, depth=depth, mud_type="WBM", rmf=None)
    assert qc_no_rmf["usable_for_vsh"] is True
    assert qc_no_rmf["usable_for_rw"] is False
    assert any("RMF" in w for w in qc_no_rmf["warnings"])

    # Oil-based mud -> unusable
    assert is_conductive_mud("OBM") is False
    assert is_conductive_mud("SBM") is False
    assert is_conductive_mud("Air") is False
    assert is_conductive_mud("Fresh WBM") is True
    qc_obm = assess_sp_qc(sp_good, depth=depth, mud_type="OBM", rmf=0.8)
    assert qc_obm["usable"] is False
    assert qc_obm["usable_for_rw"] is False
    assert qc_obm["mud_compatible"] is False
    assert any("Non-conductive" in w for w in qc_obm["warnings"])

    # Weak salinity contrast (Rmf ≈ Rw -> flat SP)
    rng = np.random.default_rng(7)
    sp_weak = rng.normal(0.0, 1.5, size=200)
    qc_weak = assess_sp_qc(sp_weak, depth=depth, mud_type="WBM", rmf=0.25)
    assert qc_weak["usable"] is False
    assert qc_weak["weak_salinity_contrast"] is True
    assert any("salinity contrast" in w for w in qc_weak["warnings"])

    # Rig electrical spikes detected
    sp_spiky = sp_good.copy()
    sp_spiky[20] = 180.0
    sp_spiky[150] = -260.0
    qc_spike = assess_sp_qc(sp_spiky, depth=depth, mud_type="WBM", rmf=0.8)
    assert qc_spike["spike_count"] >= 2
    assert any("spike" in w.lower() for w in qc_spike["warnings"])


# ---------------------------------------------------------------------------
# 2. Formation water resistivity (Rw) from SP
# ---------------------------------------------------------------------------


def test_estimate_rw_from_sp_schlumberger_textbook_benchmark():
    """Verify classic Schlumberger SP-2 benchmark: Tf=200F, Rmf=0.75@75F, SSP=-70mV -> Rw≈0.04 ohm.m."""
    tf_c = (200.0 - 32.0) * 5.0 / 9.0
    tmf_c = (75.0 - 32.0) * 5.0 / 9.0

    details = estimate_rw_from_sp(
        ssp=-70.0,
        rmf=0.75,
        rmf_temp_c=tmf_c,
        formation_temp_c=tf_c,
        mud_type="WBM",
        return_details=True,
    )
    assert details["kc"] == pytest.approx(87.6, rel=1e-3)
    assert details["rmfe"] == pytest.approx(0.252, rel=0.02)
    assert details["rwe"] == pytest.approx(0.040, rel=0.03)
    assert details["rw"] == pytest.approx(0.0395, rel=0.05)
    assert 60_000.0 <= details["salinity_ppm"] <= 95_000.0
    assert details["warnings"] == []

    # Scalar default return matches details["rw"]
    rw_scalar = estimate_rw_from_sp(
        ssp=-70.0, rmf=0.75, rmf_temp_c=tmf_c, formation_temp_c=tf_c
    )
    assert isinstance(rw_scalar, float)
    assert rw_scalar == pytest.approx(details["rw"])


def test_estimate_rw_from_sp_monotonicity_saline_mud_and_guards():
    # Deeper negative SSP -> saltier formation water -> lower Rw
    rws = estimate_rw_from_sp(
        ssp=np.array([-100.0, -60.0, -20.0, 0.0, +40.0]),
        rmf=0.8,
        rmf_temp_c=25.0,
        formation_temp_c=85.0,
    )
    assert np.all(np.isfinite(rws))
    assert np.all(np.diff(rws) > 0.0)

    # Saline mud branch (Rmf@75F <= 0.1 ohm.m) with reversed SP (+35 mV) stays finite and positive
    rw_saline_mud = estimate_rw_from_sp(
        ssp=+35.0, rmf=0.06, rmf_temp_c=24.0, formation_temp_c=80.0
    )
    assert np.isfinite(rw_saline_mud) and rw_saline_mud > 0.03

    # OBM raises ValueError
    with pytest.raises(ValueError, match="non-conductive"):
        estimate_rw_from_sp(ssp=-60.0, rmf=0.8, mud_type="OBM")

    # Non-positive RMF raises ValueError
    with pytest.raises(ValueError, match="rmf"):
        estimate_rw_from_sp(ssp=-60.0, rmf=0.0)

    # Weak deflection emits a warning
    det_weak = estimate_rw_from_sp(
        ssp=-4.0, rmf=0.8, rmf_temp_c=25.0, formation_temp_c=80.0, return_details=True
    )
    assert len(det_weak["warnings"]) == 1
    assert "Weak SP deflection" in det_weak["warnings"][0]


def test_backend_rw_from_sp_endpoint():
    client = TestClient(app)
    resp = client.post(
        "/quick_pp/saturation/rw_from_sp",
        json={
            "ssp": -70.0,
            "rmf": 0.75,
            "rmf_temp_c": 23.89,
            "formation_temp_c": 93.33,
            "mud_type": "WBM",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["RW"] == pytest.approx(0.0395, rel=0.05)
    assert body["SALINITY_PPM"] > 50_000.0
    assert body["warnings"] == []

    bad = client.post(
        "/quick_pp/saturation/rw_from_sp",
        json={"ssp": -70.0, "rmf": 0.75, "mud_type": "OBM"},
    )
    assert bad.status_code == 400


# ---------------------------------------------------------------------------
# 3. Shale volume from SP (core + workspace lithology integration)
# ---------------------------------------------------------------------------


def test_shale_volume_sp_normal_reversed_and_detrended():
    # Normal polarity: SP_clean = -80 mV, SP_shale = 0 mV
    sp = np.array([-80.0, -40.0, 0.0, np.nan])
    vsh = shale_volume_sp(sp, sp_clean=-80.0, sp_shale=0.0)
    np.testing.assert_allclose(vsh, [0.0, 0.5, 1.0, np.nan], equal_nan=True)

    # Reversed polarity: SP_clean = +60 mV, SP_shale = 0 mV
    sp_rev = np.array([+60.0, +30.0, 0.0])
    vsh_rev = shale_volume_sp(sp_rev, sp_clean=+60.0, sp_shale=0.0, polarity="reversed")
    np.testing.assert_allclose(vsh_rev, [0.0, 0.5, 1.0])

    # With linear drift removal
    depth = np.linspace(1000.0, 1200.0, 100)
    sand = (depth >= 1060) & (depth <= 1120)
    sp_drifted = (5.0 + 0.1 * (depth - 1000.0)) + np.where(sand, -80.0, 0.0)
    vsh_det = shale_volume_sp(
        sp_drifted, sp_clean=-80.0, sp_shale=0.0, detrend_baseline=True, depth=depth
    )
    assert float(np.median(vsh_det[sand])) < 0.05
    assert float(np.median(vsh_det[~sand])) > 0.95


def test_workspace_lithology_supports_sp_and_min_gr_sp(monkeypatch):
    # Hot / arkosic sand at row 1: high GR (90 API -> VSH_GR=0.7) but clean SP (-80 mV -> VSH_SP=0.0)
    state = {
        "df": pd.DataFrame(
            {
                "DEPTH": [1000.0, 1001.0, 1002.0],
                "GR": [20.0, 90.0, 120.0],
                "SP": [-80.0, -80.0, 0.0],
                "RHOB": [2.32, 2.33, 2.55],
                "NPHI": [0.22, 0.22, 0.34],
                "BADHOLE": [0.0, 0.0, 0.0],
            }
        )
    }

    def update(_pid, _well, output):
        state["df"] = state["df"].copy()
        for col in output:
            if col != "DEPTH":
                state["df"][col] = output[col].to_numpy()

    monkeypatch.setattr(
        workspace, "_get_filtered_well_df", lambda *args, **kwargs: state["df"].copy()
    )
    monkeypatch.setattr(workspace, "_update_in_memory_well_cache", update)
    monkeypatch.setattr(
        workspace, "_record_well_model_config", lambda *args, **kwargs: None
    )

    client = TestClient(app)
    path = "/quick_pp/workspace/projects/1/wells/LEGACY-1/lithology"

    # Pure SP Vsh mode
    resp_sp = client.post(
        path,
        json={
            "model": "vsh_gr",
            "gamma_source": "sp",
            "sp_clean": -80.0,
            "sp_shale": 0.0,
            "sp_detrend": False,
        },
    )
    assert resp_sp.status_code == 200, resp_sp.text
    np.testing.assert_allclose(resp_sp.json()["data"]["VCLAY"], [0.0, 0.0, 1.0])

    # min(GR, SP) rescues the radioactive sand at depth 1001 m without losing shale at 1002 m
    resp_min = client.post(
        path,
        json={
            "model": "vsh_gr",
            "gamma_source": "min_gr_sp",
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "sp_clean": -80.0,
            "sp_shale": 0.0,
            "sp_detrend": False,
        },
    )
    assert resp_min.status_code == 200, resp_min.text
    np.testing.assert_allclose(resp_min.json()["data"]["VCLAY"], [0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# 4. Track 1 SP plotting in plotly_log
# ---------------------------------------------------------------------------


def test_plotly_log_displays_sp_on_track1_only_when_present():
    n = 30
    base_df = pd.DataFrame(
        {
            "DEPTH": np.linspace(2000.0, 2029.0, n),
            "GR": np.linspace(25.0, 115.0, n),
            "RT": np.geomspace(1.0, 50.0, n),
            "NPHI": np.linspace(0.25, 0.12, n),
            "RHOB": np.linspace(2.25, 2.55, n),
            "PHIT": np.linspace(0.22, 0.08, n),
            "SWT": np.linspace(0.25, 0.95, n),
            "VCLAY": np.linspace(0.10, 0.80, n),
            "VSAND": np.linspace(0.90, 0.20, n),
        }
    )

    # Without SP column: SP trace is NOT injected
    fig_no_sp = plotly_log(base_df, well_name="NO-SP", depth_uom="m")
    names_no_sp = {t.name for t in fig_no_sp.data if t.name}
    assert "SP" not in names_no_sp

    # With negative & positive SP values (shifted baseline around +120 mV): SP appears on Track 1
    df_with_sp = base_df.copy()
    df_with_sp["SP"] = np.linspace(60.0, 140.0, n)
    fig_sp = plotly_log(df_with_sp, well_name="LEGACY-SP", depth_uom="m")
    fd = fig_sp.to_dict()
    trace_map = {t["name"]: t for t in fd["data"] if t.get("name")}
    assert "SP" in trace_map

    sp_ax = trace_map["SP"]["xaxis"]
    assert (
        sp_ax != "x"
    )  # Must overlay Track 1 rather than replacing GR's primary x-axis
    sp_layout = fd["layout"][f"xaxis{sp_ax[1:]}"]
    assert sp_layout["overlaying"] == "x"
    # Auto-range accommodates the shifted +60..+140 mV baseline
    assert sp_layout["range"][0] <= 60.0
    assert sp_layout["range"][1] >= 140.0
    # GR remains intact as Track 1 primary axis
    assert trace_map["GR"].get("xaxis", "x") == "x"
    assert fd["layout"]["xaxis"].get("overlaying") is None


def test_generate_well_cpi_plot_renders_with_sp(tmp_path):
    from quick_pp.plotter.report_plots import generate_well_cpi_plot

    n = 40
    df = pd.DataFrame(
        {
            "WELL_NAME": ["LEGACY-SP"] * n,
            "DEPTH": np.linspace(2000.0, 2039.0, n),
            "GR": np.linspace(25.0, 115.0, n),
            "SP": np.linspace(-75.0, 5.0, n),
            "RT": np.geomspace(1.0, 50.0, n),
            "NPHI": np.linspace(0.25, 0.12, n),
            "RHOB": np.linspace(2.25, 2.55, n),
            "PHIT": np.linspace(0.22, 0.08, n),
            "PERM": np.geomspace(200.0, 0.5, n),
            "SWT": np.linspace(0.25, 0.95, n),
            "VCLAY": np.linspace(0.10, 0.80, n),
        }
    )
    out_path = generate_well_cpi_plot(df, well_name="LEGACY-SP", output_dir=tmp_path)
    assert (tmp_path / "cpi_LEGACY-SP.png").exists()
    assert out_path.endswith("cpi_LEGACY-SP.png")
