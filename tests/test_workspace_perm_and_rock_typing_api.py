import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.services import database as db_service
from quick_pp.app.backend.services import workspace as ws_service
from quick_pp.database.objects import Project
from tests._workspace_api_fixtures import build_workspace_client_and_project


@pytest.fixture
def client_and_project(monkeypatch):
    yield from build_workspace_client_and_project(monkeypatch)


def test_workspace_perm_transform_global_and_semilog(client_and_project):
    """Verify perm_transform/compute supports global vs per_rt scopes and power_law vs semilog_exp."""
    client, pid = client_and_project

    # First compute porosity and rock typing so multiple ROCK_FLAG bins exist
    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "density", "save": True},
    )
    assert r_poro.status_code == 200

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "fzi", "cutoffs": [1.5, 3.0], "save": True},
    )
    assert r_rt.status_code == 200

    # 1. Global fit with Semi-Log Exponential: K = a * 10^(b * Phi)
    r_glob_semi = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "fit_scope": "global",
            "equation_type": "semilog_exp",
            "save": False,
        },
    )
    assert r_glob_semi.status_code == 200, r_glob_semi.text
    b_semi = r_glob_semi.json()
    assert b_semi["fit_scope"] == "global"
    assert b_semi["equation_type"] == "semilog_exp"
    assert "global_fit" in b_semi
    gf_semi = b_semi["global_fit"]
    assert gf_semi["count"] >= 4
    assert gf_semi["a"] > 0
    assert gf_semi["b"] > 0
    assert gf_semi["r2"] is not None and gf_semi["r2"] > 0.85
    assert gf_semi["rmse"] is not None and gf_semi["rmse"] >= 0.0
    # In global scope, all RT entries in fits mirror the shared global fit
    for fit_entry in b_semi["fits"].values():
        assert fit_entry["a"] == gf_semi["a"]
        assert fit_entry["b"] == gf_semi["b"]
    # Predicted PERM_TRANS matches a * 10^(b * log_phit)
    log_phit_arr = b_semi["data"]["log_phit"]
    perm_pred_arr = b_semi["data"]["perm_pred"]
    rf_arr = b_semi["data"]["rock_flags"]
    checked = 0
    for p_v, pt_v, rf_v in zip(log_phit_arr, perm_pred_arr, rf_arr, strict=False):
        if rf_v != 0 and p_v is not None and p_v > 0 and pt_v is not None:
            expected = gf_semi["a"] * (10.0 ** (gf_semi["b"] * p_v))
            assert np.isclose(pt_v, expected, rtol=1e-4)
            checked += 1
    assert checked >= 5

    # 2. Global fit with Power-Law and custom manual global override
    r_glob_pow_custom = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "fit_scope": "global",
            "equation_type": "power_law",
            "fits": {"global": {"a": 12000.0, "b": 3.2}},
            "save": False,
        },
    )
    assert r_glob_pow_custom.status_code == 200, r_glob_pow_custom.text
    b_pow = r_glob_pow_custom.json()
    assert b_pow["fit_scope"] == "global"
    assert b_pow["equation_type"] == "power_law"
    assert b_pow["global_fit"]["a"] == 12000.0
    assert b_pow["global_fit"]["b"] == 3.2
    for p_v, pt_v, rf_v in zip(
        b_pow["data"]["log_phit"],
        b_pow["data"]["perm_pred"],
        b_pow["data"]["rock_flags"],
        strict=False,
    ):
        if rf_v != 0 and p_v is not None and p_v > 0 and pt_v is not None:
            assert np.isclose(pt_v, 12000.0 * (p_v**3.2), rtol=1e-4)

    # 3. Per-RT fit with Semi-Log Exponential also returns global_fit for Copy-from-Global support
    r_rt_semi = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "fit_scope": "per_rt",
            "equation_type": "semilog_exp",
            "save": True,
        },
    )
    assert r_rt_semi.status_code == 200, r_rt_semi.text
    b_rt_semi = r_rt_semi.json()
    assert b_rt_semi["fit_scope"] == "per_rt"
    assert b_rt_semi["equation_type"] == "semilog_exp"
    assert b_rt_semi["global_fit"]["count"] >= 4
    assert b_rt_semi["saved_wells"] == 1



def test_perm_transform_returns_core_curves_for_parity(client_and_project):
    """Verify the perm-transform payload exposes raw CPORE/CPERM for the Core Parity plot
    even when the transform is fitted on calculated logs."""
    client, pid = client_and_project

    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "density", "save": True},
    )
    assert r_poro.status_code == 200

    r_perm = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={"method": "choo", "save": True},
    )
    assert r_perm.status_code == 200, r_perm.text

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={"method": "fzi", "cutoffs": [1.5, 3.0], "save": True},
    )
    assert r_rt.status_code == 200

    # Fit on calculated logs; the raw core curves must still be returned for parity.
    r_pt = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "log",
            "fit_scope": "per_rt",
            "equation_type": "power_law",
        },
    )
    assert r_pt.status_code == 200, r_pt.text
    data = r_pt.json()["data"]
    assert "perm_core" in data and "phit_core" in data
    assert len(data["perm_core"]) == len(data["well_names"])
    assert len(data["perm_core"]) == len(data["perm"])

    # Core curve is populated at the cored rows, null elsewhere, and independent of the
    # log-series perm used for fitting.
    core_vals = [v for v in data["perm_core"] if v is not None]
    assert len(core_vals) == 5
    assert max(core_vals) == pytest.approx(150.0)
    assert min(core_vals) == pytest.approx(5.0)
    core_phit = [v for v in data["phit_core"] if v is not None]
    assert len(core_phit) == 5
    assert all(0 < v < 1 for v in core_phit)

    # A paired (CPERM, PERM_TRANS) sample exists so the parity plot has data to draw.
    paired = [
        (kc, kp)
        for kc, kp in zip(data["perm_core"], data["perm_pred"], strict=False)
        if kc is not None and kp is not None
    ]
    assert len(paired) >= 2



def test_rock_typing_vshale_edge_cases_and_perm_trans_exclusion(client_and_project):
    """Verify Vshale DRT excludes PERM_TRANS, handles 0/1 spikes & coal, and returns litho_endpoints."""
    client, pid = client_and_project

    # Save lithology (SSC) + porosity + PERM (with NaN on shaly/coal rows) + PERM_TRANS leak candidate
    r_lith = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={
            "model": "ssc",
            "dry_sand_point": [-0.03, 2.65],
            "dry_silt_point": [0.25, 2.66],
            "dry_clay_point": [0.45, 2.55],
            "fluid_point": [1.0, 1.0],
            "save": True,
        },
    )
    assert r_lith.status_code == 200, r_lith.text

    depths = np.linspace(1000.0, 1009.0, 10)
    # Construct boundary spikes at VSHALE=0.0 and VSHALE=1.0, plus a coal row (VSHALE=0.0, COAL_FLAG=1),
    # and a row where PERM is NaN while PERM_TRANS is 999.0 (must NOT leak into rock typing!).
    custom_df = pd.DataFrame(
        {
            "DEPTH": depths,
            "PHIT": [0.24, 0.23, 0.21, 0.19, 0.17, 0.15, 0.13, 0.11, 0.25, 0.18],
            "PERM": [350.0, 280.0, 90.0, 45.0, 12.0, 3.0, 0.4, 0.05, 100.0, np.nan],
            "PERM_TRANS": [
                350.0,
                280.0,
                90.0,
                45.0,
                12.0,
                3.0,
                0.4,
                0.05,
                100.0,
                999.0,
            ],
            "VSHALE": [0.0, 0.0, 0.12, 0.22, 0.38, 0.55, 0.78, 1.0, 0.0, 0.65],
            "COAL_FLAG": [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            "NPHI_HC": [0.19, 0.20, 0.22, 0.24, 0.26, 0.29, 0.33, 0.42, 0.35, 0.31],
            "RHOB_HC": [2.25, 2.27, 2.31, 2.35, 2.40, 2.45, 2.50, 2.54, 1.45, 2.48],
        }
    )
    ws_service._save_curves_to_well(pid, "Well-A", custom_df)
    db_service.invalidate_well_cache()

    r_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "cutoff_method": "gmm",
            "auto_find_cutoffs": True,
            "auto_k": False,
            "no_of_cutoffs": 2,
            "data_source": "log",
            "vsh_curve": "VSHALE",
            "include_non_reservoir": True,
            "non_res_vsh_cutoff": 0.70,
            "lucia_vuggy_override": True,  # Must be ignored for vshale method
            "propagate_vsh_cutoff_to_logs": True,
            "save": True,
        },
    )
    assert r_rt.status_code == 200, r_rt.text
    body = r_rt.json()
    assert body["method"] == "vshale"
    cutoffs = body["cutoffs"]
    assert len(cutoffs) == 2
    assert all(0.02 <= c <= 0.69 for c in cutoffs), cutoffs

    data = body["data"]
    # Depth 1009.0 had PERM=NaN and PERM_TRANS=999.0 -> must be excluded (only 9 valid PERM rows)
    assert len(data["depths"]) == 9
    assert 1009.0 not in data["depths"]
    assert 999.0 not in data["perm"]

    # Check litho_endpoints and HC-corrected NPHI/RHOB preference
    assert data["litho_endpoints"] is not None
    assert data["litho_endpoints"]["model"] == "ssc"
    assert data["litho_endpoints"]["dry_sand_point"] == [-0.03, 2.65]
    assert np.isclose(data["nphi"][0], 0.19)
    assert np.isclose(data["rhob"][0], 2.25)

    depth_to_rf = dict(zip(data["depths"], data["rock_flags"], strict=False))
    # Boundary VSHALE = 0.0 (non-coal) -> strictly DRT 1
    assert depth_to_rf[1000.0] == 1
    assert depth_to_rf[1001.0] == 1
    # Boundary VSHALE = 1.0 (>= 0.70 non-reservoir cutoff) -> DRT 0 (never DRT 1)
    assert depth_to_rf[1007.0] == 0
    # Coal row (depth 1008.0, VSHALE = 0.0, COAL_FLAG = 1) -> DRT 0 (never DRT 1)
    assert depth_to_rf[1008.0] == 0

    # Direct full-log propagation also guards coal and classifies depth 1009.0 (VSHALE=0.65)
    db_service.invalidate_well_cache()
    saved_df = db_service._get_merged_dataframe_sync(pid, "Well-A").set_index("DEPTH")
    assert int(saved_df.loc[1000.0, "ROCK_FLAG"]) == 1
    assert int(saved_df.loc[1007.0, "ROCK_FLAG"]) == 0
    assert int(saved_df.loc[1008.0, "ROCK_FLAG"]) == 0
    assert int(saved_df.loc[1009.0, "ROCK_FLAG"]) in (2, 3)



def test_workspace_rock_typing_and_perm_transform_phie_default_and_phit_toggle(
    client_and_project,
):
    """Verify multi-well rock typing & perm transform default to log PHIE and toggle to PHIT."""
    client, pid = client_and_project

    # Save distinct PHIE and PHIT + PERM curves on Well-A
    r_lith = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "save": True},
    )
    assert r_lith.status_code == 200
    r_poro = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "save": True},
    )
    assert r_poro.status_code == 200
    r_perm = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={"method": "choo", "save": True},
    )
    assert r_perm.status_code == 200

    # Rock typing in log mode defaults to PHIT (project SSOT)
    r_rt_phit = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "data_source": "log",
            "method": "fzi",
            "cutoffs": [1.0, 2.5],
            "save": False,
        },
    )
    assert r_rt_phit.status_code == 200, r_rt_phit.text
    b_rt_phit = r_rt_phit.json()
    assert b_rt_phit["log_poro_curve"] == "PHIT"
    assert b_rt_phit["poro_label"] == "PHIT"

    # Rock typing in log mode toggled to PHIE
    r_rt_phie = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "data_source": "log",
            "log_poro_curve": "PHIE",
            "method": "fzi",
            "cutoffs": [1.0, 2.5],
            "save": False,
        },
    )
    assert r_rt_phie.status_code == 200, r_rt_phie.text
    b_rt_phie = r_rt_phie.json()
    assert b_rt_phie["log_poro_curve"] == "PHIE"
    assert b_rt_phie["poro_label"] == "PHIE"

    # Perm transform in log mode defaults to PHIT (project SSOT) and toggles to PHIE
    r_pt_phit = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={"data_source": "log", "fit_scope": "global", "save": False},
    )
    assert r_pt_phit.status_code == 200, r_pt_phit.text
    b_pt_phit = r_pt_phit.json()
    assert b_pt_phit["log_poro_curve"] == "PHIT"
    assert b_pt_phit["poro_label"] == "PHIT"

    r_pt_phie = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "log",
            "log_poro_curve": "PHIE",
            "fit_scope": "global",
            "save": False,
        },
    )
    assert r_pt_phie.status_code == 200, r_pt_phie.text
    b_pt_phie = r_pt_phie.json()
    assert b_pt_phie["log_poro_curve"] == "PHIE"
    assert b_pt_phie["poro_label"] == "PHIE"
    assert b_pt_phie["data"]["log_phit"] != b_pt_phit["data"]["log_phit"]



def test_multivariate_perm_transform_core_vs_log_and_constraints(client_and_project):
    """Verify multivariate log-linear perm transform for both equation forms, VSHALE/SWIRR/DT,
    physical bounds (on by default), CPERM vs log at core depths, and manual coeff overrides."""
    from quick_pp.core_analysis import (
        eval_multivariate_poroperm,
        fit_multivariate_poroperm,
    )

    # 1. Core library math: exact recovery for both power_law and semilog_exp forms
    rng = np.random.default_rng(42)
    n = 40
    phi = rng.uniform(0.08, 0.30, n)
    vsh = rng.uniform(0.0, 0.45, n)
    swirr = rng.uniform(0.08, 0.55, n)
    dt = rng.uniform(55.0, 95.0, n)

    k_power = 2500.0 * (phi**3.2) * (10.0 ** (-2.4 * vsh + 0.01 * dt)) * (swirr**-1.5)
    fit_p = fit_multivariate_poroperm(
        phi,
        k_power,
        equation_type="power_law",
        extra_values={"VSHALE": vsh, "SWIRR": swirr, "DT": dt},
        constrain_physical=True,
    )
    assert fit_p["r2"] > 0.999
    assert fit_p["b"] == pytest.approx(3.2, abs=0.05)
    assert fit_p["extra_coeffs"]["VSHALE"] == pytest.approx(-2.4, abs=0.05)
    assert fit_p["extra_coeffs"]["SWIRR"] == pytest.approx(-1.5, abs=0.05)
    assert fit_p["extra_coeffs"]["DT"] == pytest.approx(0.01, abs=0.002)
    assert fit_p["physical_warning"] is False

    k_semi = 0.08 * (10.0 ** (14.5 * phi - 3.1 * vsh))
    fit_s = fit_multivariate_poroperm(
        phi,
        k_semi,
        equation_type="semilog_exp",
        extra_values={"VSHALE": vsh},
        constrain_physical=True,
    )
    assert fit_s["r2"] > 0.999
    assert fit_s["b"] == pytest.approx(14.5, abs=0.1)
    assert fit_s["extra_coeffs"]["VSHALE"] == pytest.approx(-3.1, abs=0.05)
    assert fit_s["c"] == pytest.approx(-3.1, abs=0.05)

    # Physical constraint prevents inverted positive VSHALE slope by default
    k_inverted = 10.0 * (10.0 ** (10.0 * phi + 2.0 * vsh))
    fit_constrained = fit_multivariate_poroperm(
        phi,
        k_inverted,
        equation_type="semilog_exp",
        extra_values={"VSHALE": vsh},
        constrain_physical=True,
    )
    assert fit_constrained["extra_coeffs"]["VSHALE"] <= 0.0
    assert fit_constrained["physical_warning"] is False

    fit_unconstrained = fit_multivariate_poroperm(
        phi,
        k_inverted,
        equation_type="semilog_exp",
        extra_values={"VSHALE": vsh},
        constrain_physical=False,
    )
    assert fit_unconstrained["extra_coeffs"]["VSHALE"] > 0.5
    assert fit_unconstrained["physical_warning"] is True

    # Scalar & array eval consistency
    k_eval = eval_multivariate_poroperm(
        0.2,
        fit_s["a"],
        fit_s["b"],
        equation_type="semilog_exp",
        extra_values={"VSHALE": 0.1},
        extra_coeffs=fit_s["extra_coeffs"],
    )
    assert k_eval == pytest.approx(0.08 * (10.0 ** (14.5 * 0.2 - 3.1 * 0.1)), rel=0.03)

    # 2. Backend API test: CPERM vs log (PHIE + VSHALE + SWIRR + DT) at core depths + Calculated Logs mode
    client, pid = client_and_project
    depths = np.linspace(1000.0, 1009.0, 10)
    phie_vals = np.array([0.24, 0.22, 0.20, 0.18, 0.17, 0.16, 0.14, 0.13, 0.11, 0.10])
    phit_vals = phie_vals + 0.03
    vsh_vals = np.array([0.05, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40])
    swirr_vals = np.array([0.12, 0.15, 0.18, 0.22, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    dt_vals = np.linspace(60.0, 78.0, 10)
    # Synthetic ground-truth log-linear permeability in semilog form
    perm_true = 1.2 * (10.0 ** (12.0 * phie_vals - 2.5 * vsh_vals)) * (swirr_vals**-1.2)
    cperm_vals = np.array([perm_true[i] if i % 2 == 0 else np.nan for i in range(10)])

    with ws_service.get_db() as session:
        proj = Project.load(session, project_id=pid)
        w_obj = proj.get_well("Well-A")
        w_obj.update_data(
            pd.DataFrame(
                {
                    "DEPTH": depths,
                    "PHIE": phie_vals,
                    "PHIT": phit_vals,
                    "VSHALE": vsh_vals,
                    "SWIRR": swirr_vals,
                    "DT": dt_vals,
                    "PERM": perm_true,
                    "CPERM": cperm_vals,
                    "ROCK_FLAG": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
                }
            )
        )
        w_obj.save()
        proj.save()
    db_service.invalidate_well_cache()

    # Core mode + multivariate fits CPERM against log PHIE + VSHALE at core depths
    r_core_mv = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "core",
            "log_poro_curve": "PHIE",
            "fit_scope": "global",
            "equation_type": "semilog_exp",
            "extra_predictors": ["VSHALE"],
            "constrain_physical": True,
            "save": False,
        },
    )
    assert r_core_mv.status_code == 200, r_core_mv.text
    b_core = r_core_mv.json()
    assert b_core["poro_label"] == "PHIE"
    assert b_core["perm_label"] == "CPERM"
    assert b_core["extra_predictors"] == ["VSHALE"]
    assert b_core["constrain_physical"] is True
    gf_core = b_core["global_fit"]
    assert gf_core["count"] == 5
    assert gf_core["b"] >= 0.0
    assert gf_core["extra_coeffs"]["VSHALE"] <= 0.0
    assert gf_core["r2"] > 0.98
    # Continuous predictions generated across all 10 depths
    assert sum(v is not None for v in b_core["data"]["perm_pred"]) == 10
    assert len(b_core["data"]["log_vsh"]) == 10

    # Calculated logs mode + power_law + VSHALE + SWIRR + DT
    r_log_mv = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "log",
            "log_poro_curve": "PHIE",
            "fit_scope": "global",
            "equation_type": "power_law",
            "extra_predictors": ["VSHALE", "SWIRR", "DT"],
            "constrain_physical": True,
            "save": False,
        },
    )
    assert r_log_mv.status_code == 200, r_log_mv.text
    b_log = r_log_mv.json()
    assert b_log["extra_predictors"] == ["VSHALE", "SWIRR", "DT"]
    gf_log = b_log["global_fit"]
    assert gf_log["count"] == 10
    assert gf_log["b"] >= 0.0
    assert gf_log["extra_coeffs"]["VSHALE"] <= 0.0
    assert gf_log["extra_coeffs"]["SWIRR"] <= 0.0
    assert "DT" in gf_log["extra_coeffs"]
    assert gf_log["r2"] > 0.99

    # Manual custom fits with extra_coeffs round-trip cleanly
    r_manual = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "data_source": "log",
            "log_poro_curve": "PHIE",
            "fit_scope": "global",
            "equation_type": "semilog_exp",
            "extra_predictors": ["VSHALE", "SWIRR"],
            "fits": {
                "global": {
                    "a": 1.2,
                    "b": 12.0,
                    "extra_coeffs": {"VSHALE": -2.5, "SWIRR": -1.2},
                }
            },
            "save": False,
        },
    )
    assert r_manual.status_code == 200, r_manual.text
    b_man = r_manual.json()
    assert b_man["global_fit"]["r2"] == pytest.approx(1.0, abs=1e-3)
    assert b_man["data"]["perm_pred"][0] == pytest.approx(perm_true[0], rel=1e-3)



def test_perm_transform_apply_fits_nullifies_newly_defined_non_reservoir(
    client_and_project,
):
    """Apply Fits and Save All Wells must nullify PERM_TRANS at newly defined non-reservoir depths
    in the response, in-memory well cache, and persisted DB (no remnants from prior runs)."""
    client, pid = client_and_project
    well_base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"

    # 1. Compute Vshale (ramps 0.1 -> 0.9 with depth) and porosity (ramps high -> low with depth)
    assert (
        client.post(
            f"{well_base}/lithology",
            json={
                "model": "vsh_gr",
                "badhole_treatment": "none",
                "gr_clean": 20.0,
                "gr_clay": 120.0,
                "save": True,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"{well_base}/porosity",
            json={"method": "density", "save": True},
        ).status_code
        == 200
    )

    # 2. Initial Rock Typing WITHOUT non-reservoir gate -> all 10 depths are reservoir (ROCK_FLAG >= 1)
    r_rt1 = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "propagate_vsh_cutoff_to_logs": True,
            "include_non_reservoir": False,
            "save": True,
        },
    )
    assert r_rt1.status_code == 200, r_rt1.text

    # Initial Perm Transform run -> populates PERM_TRANS across all depths and saves to DB
    r_pt1 = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "fit_scope": "per_rt",
            "equation_type": "power_law",
            "include_non_reservoir": False,
            "rock_flag_source": "cutoff_only",
            "save": True,
        },
    )
    assert r_pt1.status_code == 200, r_pt1.text
    b_pt1 = r_pt1.json()
    prior_fits = {
        k: {"a": v["a"], "b": v["b"]}
        for k, v in b_pt1["fits"].items()
        if str(k).isdigit() and int(k) >= 1
    }
    assert len(prior_fits) >= 2

    db_service.invalidate_well_cache()
    df_initial = db_service._get_merged_dataframe_sync(pid, "Well-A")
    assert df_initial["PERM_TRANS"].notna().sum() >= 8

    # Identify depths that originally had PERM_TRANS and will become newly defined non-reservoir (VSHALE > 0.50)
    vsh_cut = 0.50
    nr_depths = {
        round(float(d), 4)
        for d, v in zip(df_initial["DEPTH"], df_initial["VSHALE"], strict=False)
        if pd.notna(v) and float(v) > vsh_cut
    }
    nr_previously_populated = {
        round(float(d), 4)
        for d, v, k in zip(
            df_initial["DEPTH"],
            df_initial["VSHALE"],
            df_initial["PERM_TRANS"],
            strict=False,
        )
        if pd.notna(v) and float(v) > vsh_cut and pd.notna(k)
    }
    res_depths = {
        round(float(d), 4)
        for d, v in zip(df_initial["DEPTH"], df_initial["VSHALE"], strict=False)
        if pd.notna(v) and float(v) <= vsh_cut
    }
    assert len(nr_previously_populated) >= 3
    assert len(res_depths) >= 4

    # 3. Apply Fits with newly tightened non-reservoir gate (even BEFORE re-running Rock Typing)
    r_apply_direct = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "fit_scope": "per_rt",
            "equation_type": "power_law",
            "include_non_reservoir": True,
            "non_res_phit_cutoff": 0.05,
            "non_res_vsh_cutoff": vsh_cut,
            "non_res_perm_cutoff": 0.01,
            "rock_flag_source": "cutoff_only",
            "fits": prior_fits,
            "save": False,
        },
    )
    assert r_apply_direct.status_code == 200, r_apply_direct.text
    d_direct = r_apply_direct.json()["data"]
    for depth_v, rf_v, pt_v in zip(
        d_direct["depths"], d_direct["rock_flags"], d_direct["perm_pred"], strict=False
    ):
        dk = round(float(depth_v), 4)
        if dk in nr_depths:
            assert rf_v == 0, f"Expected DRT 0 at non-res depth {dk}, got {rf_v}"
            assert pt_v is None, (
                f"Expected null PERM_TRANS at non-res depth {dk}, got {pt_v}"
            )
        elif dk in res_depths:
            assert pt_v is not None and pt_v > 0

    # In-memory cache must immediately have NaN (not remnants from run 1) at non-res depths
    df_cached = db_service._get_merged_dataframe_sync(pid, "Well-A")
    for depth_v, pt_v in zip(df_cached["DEPTH"], df_cached["PERM_TRANS"], strict=False):
        dk = round(float(depth_v), 4)
        if dk in nr_depths:
            assert pd.isna(pt_v), f"Stale cached PERM_TRANS={pt_v} persisted at {dk}"
        elif dk in res_depths:
            assert pd.notna(pt_v) and float(pt_v) > 0

    # 4. Re-run Rock Typing with non-reservoir enabled, then Apply Fits + Save All Wells (/save_multi_well_computed)
    r_rt2 = client.post(
        f"/quick_pp/workspace/projects/{pid}/rock_typing/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "propagate_vsh_cutoff_to_logs": True,
            "include_non_reservoir": True,
            "non_res_phit_cutoff": 0.05,
            "non_res_vsh_cutoff": vsh_cut,
            "non_res_perm_cutoff": 0.01,
            "save": True,
        },
    )
    assert r_rt2.status_code == 200, r_rt2.text

    r_apply_after_rt = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "fit_scope": "per_rt",
            "equation_type": "power_law",
            "include_non_reservoir": True,
            "non_res_phit_cutoff": 0.05,
            "non_res_vsh_cutoff": vsh_cut,
            "non_res_perm_cutoff": 0.01,
            "rock_flag_source": "cutoff_only",
            "fits": prior_fits,
            "save": False,
        },
    )
    assert r_apply_after_rt.status_code == 200, r_apply_after_rt.text
    d_after = r_apply_after_rt.json()["data"]

    r_save_mw = client.post(
        f"/quick_pp/workspace/projects/{pid}/save_multi_well_computed",
        json={
            "module": "perm-transform",
            "well_names": d_after["well_names"],
            "depths": d_after["depths"],
            "curves": {"PERM_TRANS": d_after["perm_pred"]},
        },
    )
    assert r_save_mw.status_code == 200, r_save_mw.text

    # Invalidate cache to force reload from DB -> old PERM_TRANS remnants must be deleted from DB
    db_service.invalidate_well_cache()
    df_db = db_service._get_merged_dataframe_sync(pid, "Well-A")
    for depth_v, pt_v in zip(df_db["DEPTH"], df_db["PERM_TRANS"], strict=False):
        dk = round(float(depth_v), 4)
        if dk in nr_depths:
            assert pd.isna(pt_v), f"Stale DB PERM_TRANS={pt_v} persisted at {dk}"
        elif dk in res_depths:
            assert pd.notna(pt_v) and float(pt_v) > 0

    # 5. Global scope Apply Fits with save=True must also nullify non-reservoir in response, cache, and DB
    r_glob_apply = client.post(
        f"/quick_pp/workspace/projects/{pid}/perm_transform/compute",
        json={
            "method": "vshale",
            "cutoffs": [0.2, 0.5, 0.75],
            "fit_scope": "global",
            "equation_type": "power_law",
            "include_non_reservoir": True,
            "non_res_phit_cutoff": 0.05,
            "non_res_vsh_cutoff": vsh_cut,
            "non_res_perm_cutoff": 0.01,
            "rock_flag_source": "cutoff_only",
            "fits": {"global": {"a": 10000.0, "b": 3.0}},
            "save": True,
        },
    )
    assert r_glob_apply.status_code == 200, r_glob_apply.text
    db_service.invalidate_well_cache()
    df_db_glob = db_service._get_merged_dataframe_sync(pid, "Well-A")
    for depth_v, pt_v in zip(
        df_db_glob["DEPTH"], df_db_glob["PERM_TRANS"], strict=False
    ):
        dk = round(float(depth_v), 4)
        if dk in nr_depths:
            assert pd.isna(pt_v), f"Global Apply Fits left DB PERM_TRANS={pt_v} at {dk}"
        elif dk in res_depths:
            assert pd.notna(pt_v) and float(pt_v) > 0

