import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quick_pp.app.backend.main import app
from quick_pp.app.backend.services import workspace
from quick_pp.lithology import spectral_cgr


@pytest.fixture
def client_and_state(monkeypatch):
    state = {
        "df": pd.DataFrame(
            {
                "DEPTH": [1000.0, 1001.0, 1002.0],
                "GR": [20.0, 70.0, 120.0],
                "CGR": [10.0, 40.0, 70.0],
                "THOR": [1.0, 4.0, 7.0],
                "POTA": [0.5, 1.5, 2.0],
                "RHOB": [2.32, 2.325, 2.36],
                "NPHI": [0.2, 0.2, 0.2],
                "PEF": [2.5, np.nan, 3.0],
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
    return TestClient(app), state


def test_spectral_cgr_invalid_inputs():
    np.testing.assert_allclose(
        spectral_cgr([10, -1, 5, np.nan], [2, 3, 0, 1], 4, 16),
        [72, np.nan, 20, np.nan],
        equal_nan=True,
    )
    with pytest.raises(ValueError, match="coefficients"):
        spectral_cgr([10], [2], 0, 16)


@pytest.mark.parametrize(
    "source,extra,expected",
    [
        ("gr", {"gr_clean": 20, "gr_clay": 120}, [0, 0.5, 1]),
        (
            "cgr",
            {"gamma_curve": "CGR", "gamma_clean": 10, "gamma_shale": 70},
            [0, 0.5, 1],
        ),
        ("derived_cgr", {"gamma_clean": 12, "gamma_shale": 60}, [0, 28 / 48, 1]),
    ],
)
def test_gamma_lithology_is_independent_of_porosity(
    client_and_state, source, extra, expected
):
    client, state = client_and_state
    root = "/quick_pp/workspace/projects/1/wells/W"
    payload = {"model": "vsh_gr", "gamma_source": source, **extra}
    lith = client.post(root + "/lithology", json=payload)
    assert lith.status_code == 200, lith.text
    data = lith.json()["data"]
    np.testing.assert_allclose(data["VCLAY"], expected)
    np.testing.assert_allclose(np.array(data["VSAND"]) + data["VCLAY"], 1)
    if source == "derived_cgr":
        assert data["CGR_SYN"] == [12, 40, 60]
    original = state["df"][["VCLAY", "VSAND"]].copy()
    poro = client.post(
        root + "/porosity", json={"lithology_model": "vsh_gr", "method": "den"}
    )
    assert poro.status_code == 200, poro.text
    pd.testing.assert_frame_equal(state["df"][["VCLAY", "VSAND"]], original)
    state["df"]["RHOB"] = [2.5, 2.5, 2.5]
    again = client.post(root + "/lithology", json=payload)
    assert again.status_code == 200, again.text
    np.testing.assert_allclose(again.json()["data"]["VCLAY"], expected)


def test_gamma_missing_curve_and_invalid_endpoints(client_and_state):
    client, _ = client_and_state
    path = "/quick_pp/workspace/projects/1/wells/W/lithology"
    response = client.post(
        path, json={"model": "vsh_gr", "gamma_source": "cgr", "gamma_curve": "MISSING"}
    )
    assert response.status_code == 400
    response = client.post(
        path,
        json={
            "model": "vsh_gr",
            "gamma_source": "derived_cgr",
            "gamma_clean": 20,
            "gamma_shale": 20,
        },
    )
    assert response.status_code == 400


def test_derived_gamma_missing_sample_clears_previous_lithology(client_and_state):
    client, state = client_and_state
    path = "/quick_pp/workspace/projects/1/wells/W/lithology"
    payload = {
        "model": "vsh_gr",
        "gamma_source": "derived_cgr",
        "gamma_clean": 12,
        "gamma_shale": 60,
    }
    assert client.post(path, json=payload).status_code == 200
    state["df"].loc[1, "THOR"] = np.nan
    response = client.post(path, json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["data"]["VCLAY"][1] is None
    assert pd.isna(state["df"].loc[1, "VCLAY"])
    assert pd.isna(state["df"].loc[1, "CGR_SYN"])


def test_ssc_lithology_survives_porosity_calculation(client_and_state):
    client, state = client_and_state
    root = "/quick_pp/workspace/projects/1/wells/W"
    lith = client.post(root + "/lithology", json={"model": "ssc"})
    assert lith.status_code == 200, lith.text
    cols = ["VSAND", "VSILT", "VCLAY"]
    original = state["df"][cols].copy()
    np.testing.assert_allclose(original.sum(axis=1), 1)
    poro = client.post(
        root + "/porosity", json={"lithology_model": "ssc", "method": "neu_den"}
    )
    assert poro.status_code == 200, poro.text
    pd.testing.assert_frame_equal(state["df"][cols], original)


def test_ssc_and_ss_support_cgr_gamma_source_for_vsh_gr(client_and_state):
    client, state = client_and_state
    root = "/quick_pp/workspace/projects/1/wells/W"

    # SSC with CGR
    payload_ssc_cgr = {
        "model": "ssc",
        "gamma_source": "cgr",
        "gamma_curve": "CGR",
        "gamma_clean": 10.0,
        "gamma_shale": 70.0,
    }
    res_ssc = client.post(root + "/lithology", json=payload_ssc_cgr)
    assert res_ssc.status_code == 200, res_ssc.text
    data_ssc = res_ssc.json()["data"]
    assert "VSH_GR" in data_ssc
    assert "VSH_DN" in data_ssc
    np.testing.assert_allclose(data_ssc["VSH_GR"], [0.0, 0.5, 1.0])

    # SSC with Derived CGR
    payload_ssc_derived = {
        "model": "ssc",
        "gamma_source": "derived_cgr",
        "gamma_clean": 12.0,
        "gamma_shale": 60.0,
    }
    res_derived = client.post(root + "/lithology", json=payload_ssc_derived)
    assert res_derived.status_code == 200, res_derived.text
    data_derived = res_derived.json()["data"]
    assert "CGR_SYN" in data_derived
    np.testing.assert_allclose(data_derived["CGR_SYN"], [12.0, 40.0, 60.0])
    np.testing.assert_allclose(data_derived["VSH_GR"], [0.0, 28.0 / 48.0, 1.0])

    # Sand-Shale with CGR
    payload_ss_cgr = {
        "model": "sand_shale",
        "gamma_source": "cgr",
        "gamma_curve": "CGR",
        "gamma_clean": 10.0,
        "gamma_shale": 70.0,
    }
    res_ss = client.post(root + "/lithology", json=payload_ss_cgr)
    assert res_ss.status_code == 200, res_ss.text
    data_ss = res_ss.json()["data"]
    assert "VSH_GR" in data_ss
    assert "VSH_DN" in data_ss
    np.testing.assert_allclose(data_ss["VSH_GR"], [0.0, 0.5, 1.0])


def test_hc_and_den_correction_support_cgr_gamma_source(client_and_state):
    client, state = client_and_state
    root = "/quick_pp/workspace/projects/1/wells/W"

    # HC correction with CGR
    hc_payload = {
        "model": "ssc",
        "flag_mode": "vsh_gr",
        "gamma_source": "cgr",
        "gamma_curve": "CGR",
        "gamma_clean": 10.0,
        "gamma_shale": 70.0,
    }
    res_hc = client.post(root + "/hc_correction", json=hc_payload)
    assert res_hc.status_code == 200, res_hc.text

    # Den correction with CGR
    den_payload = {
        "scope": "vsh_mismatch",
        "gamma_source": "cgr",
        "gamma_curve": "CGR",
        "gamma_clean": 10.0,
        "gamma_shale": 70.0,
    }
    res_den = client.post(root + "/den_correction", json=den_payload)
    assert res_den.status_code == 200, res_den.text


def test_multi_mineral_reports_matrix_relative_volumes(client_and_state, monkeypatch):
    client, state = client_and_state
    monkeypatch.setattr(
        workspace.MultiMineral,
        "estimate_lithology",
        lambda *args, **kwargs: pd.DataFrame(
            {
                "VSAND": [0.4, 0.6, 0.0],
                "VCLAY": [0.4, 0.2, 0.0],
                "PHIT_CONSTRUCTED": [0.2, 0.2, 1.0],
            }
        ),
    )
    root = "/quick_pp/workspace/projects/1/wells/W"
    lith = client.post(root + "/lithology", json={"model": "multi_mineral"})
    assert lith.status_code == 200, lith.text
    data = lith.json()["data"]
    assert data["VSAND"] == pytest.approx([0.5, 0.75, None], nan_ok=True)
    assert data["VCLAY"] == pytest.approx([0.5, 0.25, None], nan_ok=True)
    assert data["PHIT_CONSTRUCTED"] == [0.2, 0.2, 1.0]
    original = state["df"][["VSAND", "VCLAY"]].copy()
    poro = client.post(
        root + "/porosity", json={"lithology_model": "multi_mineral", "method": "den"}
    )
    assert poro.status_code == 200, poro.text
    pd.testing.assert_frame_equal(state["df"][["VSAND", "VCLAY"]], original)


def test_multi_mineral_uses_only_selected_input_logs(client_and_state, monkeypatch):
    """Explicit input_logs must be the only curves handed to the inversion."""
    client, _ = client_and_state
    captured = {}

    def capture(*args, **kwargs):
        captured.update(kwargs)
        n_rows = len(next(iter(kwargs["logs"].values())))
        return pd.DataFrame(
            {
                "VSAND": [0.5] * n_rows,
                "PHIT_CONSTRUCTED": [0.2] * n_rows,
            }
        )

    monkeypatch.setattr(workspace.MultiMineral, "estimate_lithology", capture)
    root = "/quick_pp/workspace/projects/1/wells/W"
    response = client.post(
        root + "/lithology",
        json={"model": "multi_mineral", "input_logs": ["PEF", "THOR", "POTA"]},
    )
    assert response.status_code == 200, response.text
    assert set(captured["logs"]) == {"PEF", "THOR", "POTA"}
    # Row 1 has a null PEF, so only the two fully-measured rows are inverted.
    assert captured["logs"]["THOR"] == pytest.approx([1.0, 7.0])
    assert captured["logs"]["POTA"] == pytest.approx([0.5, 2.0])


def test_multi_mineral_defaults_to_all_available_logs(client_and_state, monkeypatch):
    """Omitting input_logs keeps the historical behaviour of using every loaded curve."""
    client, _ = client_and_state
    captured = {}

    def capture(*args, **kwargs):
        captured.update(kwargs)
        n_rows = len(next(iter(kwargs["logs"].values())))
        return pd.DataFrame(
            {
                "VSAND": [0.5] * n_rows,
                "PHIT_CONSTRUCTED": [0.2] * n_rows,
            }
        )

    monkeypatch.setattr(workspace.MultiMineral, "estimate_lithology", capture)
    root = "/quick_pp/workspace/projects/1/wells/W"
    response = client.post(root + "/lithology", json={"model": "multi_mineral"})
    assert response.status_code == 200, response.text
    assert set(captured["logs"]) == {"GR", "NPHI", "RHOB", "PEF", "THOR", "POTA"}


def test_multi_mineral_rejects_unknown_input_log(client_and_state):
    client, _ = client_and_state
    root = "/quick_pp/workspace/projects/1/wells/W"
    response = client.post(
        root + "/lithology",
        json={"model": "multi_mineral", "input_logs": ["PEF", "MISSING"]},
    )
    assert response.status_code == 400
    assert "MISSING" in response.json()["detail"]


def test_multi_mineral_rejects_insufficient_input_logs(client_and_state):
    """A single selected curve cannot constrain the inversion."""
    client, _ = client_and_state
    root = "/quick_pp/workspace/projects/1/wells/W"
    response = client.post(
        root + "/lithology", json={"model": "multi_mineral", "input_logs": ["PEF"]}
    )
    assert response.status_code == 400
    assert "At least two input logs" in response.json()["detail"]


def test_multi_mineral_rejects_rows_without_enough_measurements(client_and_state):
    """Rows lacking enough finite measurements must not be inverted."""
    client, state = client_and_state
    state["df"]["PEF"] = np.nan
    state["df"]["THOR"] = np.nan
    root = "/quick_pp/workspace/projects/1/wells/W"
    response = client.post(
        root + "/lithology",
        json={"model": "multi_mineral", "input_logs": ["PEF", "THOR", "POTA"]},
    )
    assert response.status_code == 400
    assert "enough valid measurements" in response.json()["detail"]


def test_vsh_nonlinear_transforms_and_nan_safety():
    from quick_pp.lithology import (
        apply_vsh_gr_transform,
        gr_index,
        shale_volume_clavier,
        shale_volume_density_ratio,
        shale_volume_larinov_older,
        shale_volume_larinov_tertiary,
        shale_volume_steiber,
    )

    igr = np.array([0.0, 0.5, 1.0, np.nan])
    # Endpoints 0 and 1 map to ~0 and ~1, NaN stays NaN, and at IGR=0.5:
    # Larionov Tertiary (~0.216) < Steiber (0.250) < Clavier (~0.307) < Larionov Older (0.330) < Linear (0.500)
    v_lin = apply_vsh_gr_transform(igr, "linear")
    v_lt = apply_vsh_gr_transform(igr, "larionov_tertiary")
    v_lo = apply_vsh_gr_transform(igr, "larionov_older")
    v_cl = apply_vsh_gr_transform(igr, "clavier")
    v_st = apply_vsh_gr_transform(igr, "steiber")

    assert np.isnan(v_lt[3]) and np.isnan(v_cl[3]) and np.isnan(v_st[3])
    assert v_lt[1] < v_st[1] < v_cl[1] < v_lo[1] < v_lin[1]
    np.testing.assert_allclose(v_lt[1], shale_volume_larinov_tertiary(0.5))
    np.testing.assert_allclose(v_lo[1], shale_volume_larinov_older(0.5))
    np.testing.assert_allclose(v_cl[1], shale_volume_clavier(0.5))
    np.testing.assert_allclose(v_st[1], shale_volume_steiber(0.5))

    # Density-ratio transform scales IGR by RHOB / rho_shale
    rhob = np.array([2.2, 2.385, 2.65, 2.4])
    v_dr = shale_volume_density_ratio(igr, rhob=rhob, rho_shale=2.65)
    np.testing.assert_allclose(v_dr[1], 0.5 * (2.385 / 2.65), rtol=1e-6)
    assert np.isnan(v_dr[3])

    # gr_index preserves NaNs instead of propagating all-NaN
    gr_with_nan = np.array([20.0, np.nan, 70.0, 120.0])
    out_igr = gr_index(gr_with_nan)
    assert np.isnan(out_igr[1])
    assert (
        np.isfinite(out_igr[0]) and np.isfinite(out_igr[2]) and np.isfinite(out_igr[3])
    )
    np.testing.assert_allclose(out_igr[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(out_igr[3], 1.0, atol=1e-6)

    # Percentile-based robust gr_index ignores single extreme spike
    gr_spike = np.concatenate([np.linspace(20.0, 120.0, 20), np.array([900.0])])
    out_rob = gr_index(gr_spike, p_low=5.0, p_high=95.0)
    assert (
        out_rob[10] > 0.4
    )  # Midpoint (~72.6 gAPI) stays near 0.5 despite 900 gAPI spike


def test_vsh_gr_workspace_nonlinear_and_top_bottom_baselines(client_and_state):
    client, state = client_and_state
    state["df"] = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1050.0, 1100.0],
            "TVD": [1000.0, 1020.0, 1100.0],
            "GR": [70.0, 80.0, 90.0],
            "RHOB": [2.35, 2.40, 2.45],
            "NPHI": [0.20, 0.22, 0.24],
            "BADHOLE": [0.0, 0.0, 0.0],
        }
    )
    root = "/quick_pp/workspace/projects/1/wells/W"

    # Top->bottom sloped baselines along MD:
    # Clean: 20 -> 40 (at 1050 -> 30); Shale: 120 -> 140 (at 1050 -> 130)
    # So GR=[70, 80, 90] has constant IGR = [0.5, 0.5, 0.5]!
    res = client.post(
        root + "/lithology",
        json={
            "model": "vsh_gr",
            "gamma_source": "gr",
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "gr_clean_bottom": 40.0,
            "gr_shale_bottom": 140.0,
            "vsh_gr_baseline_mode": "top_bottom",
            "vsh_gr_depth_basis": "md",
            "vsh_gr_transform": "larionov_tertiary",
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()["data"]
    assert "VSH_GR" in data
    assert "IGR" in data
    assert "GR_CLEAN_LINE" in data
    assert "GR_SHALE_LINE" in data
    np.testing.assert_allclose(data["GR_CLEAN_LINE"], [20.0, 30.0, 40.0])
    np.testing.assert_allclose(data["GR_SHALE_LINE"], [120.0, 130.0, 140.0])
    np.testing.assert_allclose(data["IGR"], [0.5, 0.5, 0.5])
    expected_lar = 0.083 * (2.0 ** (3.7 * 0.5) - 1.0)
    np.testing.assert_allclose(data["VSH_GR"], [expected_lar] * 3, rtol=1e-5)
    np.testing.assert_allclose(data["VCLAY"], [expected_lar] * 3, rtol=1e-5)

    # Same baselines interpolated along TVD (1020 is 20% of 1000->1100, so clean=24, shale=124)
    res_tvd = client.post(
        root + "/lithology",
        json={
            "model": "vsh_gr",
            "gamma_source": "gr",
            "gr_clean": 20.0,
            "gr_clay": 120.0,
            "gr_clean_bottom": 40.0,
            "gr_shale_bottom": 140.0,
            "vsh_gr_baseline_mode": "top_bottom",
            "vsh_gr_depth_basis": "tvd",
            "vsh_gr_transform": "linear",
        },
    )
    assert res_tvd.status_code == 200, res_tvd.text
    tvd_data = res_tvd.json()["data"]
    np.testing.assert_allclose(tvd_data["GR_CLEAN_LINE"], [20.0, 24.0, 40.0])
    np.testing.assert_allclose(tvd_data["GR_SHALE_LINE"], [120.0, 124.0, 140.0])


def test_vsh_gr_interval_baselines_and_guarded_composite(client_and_state):
    client, state = client_and_state
    state["df"] = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1050.0, 1100.0, 1150.0],
            "GR": [70.0, 70.0, 100.0, 100.0],
            # Row 0: clean water sand (VSH_DN low, good hole) -> composite min(GR, DN) applies
            # Row 1: badhole -> composite must keep VSH_GR
            # Row 2: gas crossover (RHOB=2.10 -> PHID=0.333, NPHI=0.10 -> diff=0.233 > 0.06) -> composite must keep VSH_GR
            # Row 3: good hole -> composite applies
            "RHOB": [2.35, 2.35, 2.10, 2.40],
            "NPHI": [0.18, 0.18, 0.10, 0.22],
            "BADHOLE": [0.0, 1.0, 0.0, 0.0],
            "VSH_DN": [0.10, 0.10, 0.05, 0.20],
        }
    )
    root = "/quick_pp/workspace/projects/1/wells/W"

    # Two distinct intervals with step jump at 1100m and per-interval transform override
    res = client.post(
        root + "/lithology",
        json={
            "model": "vsh_gr",
            "gamma_source": "gr",
            "vsh_gr_baseline_mode": "intervals",
            "vsh_gr_transform": "linear",
            "vsh_gr_composite_mode": "min_gr_dn",
            "vsh_gr_intervals": [
                {
                    "top_depth": 1000.0,
                    "bottom_depth": 1100.0,
                    "gr_clean_top": 20.0,
                    "gr_clean_bottom": 20.0,
                    "gr_shale_top": 120.0,
                    "gr_shale_bottom": 120.0,
                    "zone": "Zone A",
                },
                {
                    "top_depth": 1100.0,
                    "bottom_depth": 1150.0,
                    "gr_clean_top": 50.0,
                    "gr_clean_bottom": 50.0,
                    "gr_shale_top": 150.0,
                    "gr_shale_bottom": 150.0,
                    "zone": "Zone B",
                    "transform": "steiber",
                },
            ],
        },
    )
    assert res.status_code == 200, res.text
    vsh = res.json()["data"]["VSH_GR"]
    # Row 0: IGR=0.5 (linear), good-hole -> min(0.5, 0.10) = 0.10
    np.testing.assert_allclose(vsh[0], 0.10, atol=1e-4)
    # Row 1: BADHOLE=1 -> guarded, keeps VSH_GR = 0.50
    np.testing.assert_allclose(vsh[1], 0.50, atol=1e-4)
    # Row 2: Zone B steiber(0.5) = 0.25, gas crossover -> guarded, keeps 0.25 (not pulled to 0.05!)
    np.testing.assert_allclose(vsh[2], 0.25, atol=1e-4)
    # Row 3: Zone B steiber(0.5) = 0.25, good-hole -> min(0.25, 0.20) = 0.20
    np.testing.assert_allclose(vsh[3], 0.20, atol=1e-4)


def test_deliverables_core_curves_include_vsh_gr():
    from quick_pp.deliverables.static_model import CLEAN_CPI_CORE_CURVES

    assert "VSH_GR" in CLEAN_CPI_CORE_CURVES
