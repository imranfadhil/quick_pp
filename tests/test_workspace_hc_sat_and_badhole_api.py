import numpy as np
import pandas as pd
import pytest

from quick_pp.app.backend.services import workspace as ws_service
from tests._workspace_api_fixtures import build_workspace_client_and_project


@pytest.fixture
def client_and_project(monkeypatch):
    yield from build_workspace_client_and_project(monkeypatch)


def test_dynamic_hc_correction_returns_depth_aligned_fluid_curves(client_and_project):
    client, pid = client_and_project
    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={
            "mode": "dynamic",
            "temp_grad": 35.0,
            "pres_grad": 12.0,
            "gas_gravity": 0.7,
            "oil_api": 32.0,
            "gor": 250.0,
            "salinity_ppm": 45000.0,
        },
    )

    assert response.status_code == 200
    curves = response.json()["data"]
    for curve in (
        "TEMP_FL",
        "PRES_FL",
        "RHO_W",
        "RHO_O",
        "RHO_G",
        "HI_W",
        "HI_O",
        "HI_G",
        "RHO_H",
        "HI_H",
        "Z_FACTOR",
    ):
        assert len(curves[curve]) == 10
    np.testing.assert_allclose(curves["RHO_H"], curves["RHO_O"])
    np.testing.assert_allclose(curves["HI_H"], curves["HI_O"])
    assert response.json()["stats"]["RHO_H"]["count"] == 10



def test_dynamic_hc_correction_rejects_measured_depth_without_tvd(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    well_df = ws_service._get_filtered_well_df(
        pid, "Well-A", min_depth=None, max_depth=None, zones=None
    )
    well_df = well_df.drop(
        columns=[
            "DEPT_TVD",
            "DEPTH_TVD",
            "TVDSS",
            "DEPT_TVDSS",
            "DEPTH_TVDSS",
            "TVD_SS",
        ],
        errors="ignore",
    )
    well_df["TVD"] = np.nan
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: well_df
    )

    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={"mode": "dynamic"},
    )

    assert response.status_code == 400
    assert "TVD or TVDSS curve" in response.json()["detail"]
    assert "Measured depth" in response.json()["detail"]

    # Explicit vertical-well opt-in (allow_md_as_tvd=True) succeeds and reports tvd_source
    r_vert = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={"mode": "dynamic", "allow_md_as_tvd": True},
    )
    assert r_vert.status_code == 200
    assert r_vert.json()["hc_summary"]["tvd_source"] == "md_vertical_fallback"
    assert len(r_vert.json()["data"]["RHO_H"]) == len(well_df)



def test_dynamic_hc_correction_accepts_tvdss(client_and_project, monkeypatch):
    client, pid = client_and_project
    well_df = ws_service._get_filtered_well_df(
        pid, "Well-A", min_depth=None, max_depth=None, zones=None
    )
    well_df = well_df.drop(columns=["TVD"])
    well_df["TVDSS"] = np.linspace(900.0, 909.0, len(well_df))
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: well_df
    )

    response = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction",
        json={"mode": "dynamic"},
    )

    assert response.status_code == 200
    assert len(response.json()["data"]["RHO_H"]) == len(well_df)



@pytest.mark.parametrize("method", ["crossplot", "invaded_zone_standard"])
def test_hc_correction_defaults_to_bulk_target(client_and_project, method):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction"
    params = {
        "correction_method": method,
        "mud_filtrate_density": 1.0,
        "mud_filtrate_salinity": 0.0,
        "rho_hc": 0.1,
        "hi_hc": 0.22,
        "gr_clean": 30.0,
        "gr_clay": 110.0,
        "flag_mode": "vsh_gr",
        "vsh_tol": 0.0,
    }
    results = []
    for mode in (None, "solid", "bulk"):
        payload = dict(params)
        if mode is not None:
            payload["target_mode"] = mode
        response = client.post(endpoint, json=payload)
        assert response.status_code == 200, response.text
        results.append(response.json()["data"])

    default, solid, bulk = results
    for curve in ("NPHI_HC", "RHOB_HC", "HC_FLAG"):
        np.testing.assert_allclose(default[curve], bulk[curve])
    assert not np.allclose(default["RHOB_HC"], solid["RHOB_HC"])



def test_standard_invaded_zone_correction_returns_saturation_curve(client_and_project):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction"
    missing_metadata = client.post(
        endpoint,
        json={"correction_method": "invaded_zone_standard"},
    )
    assert missing_metadata.status_code == 400
    assert "mud-filtrate density" in missing_metadata.json()["detail"]

    response = client.post(
        endpoint,
        json={
            "mode": "dynamic",
            "correction_method": "invaded_zone_standard",
            "mud_filtrate_density": 1.0,
            "mud_filtrate_salinity": 200000.0,
            "lithology_coeff": 1.0,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["hc_summary"]["correction_method"] == "invaded_zone_standard"
    assert len(body["data"]["SHC_INV"]) == 10
    assert body["stats"]["SHC_INV"]["count"] > 0



def test_dynamic_hc_correction_phase_override_tvd_gap_fill_and_provenance(
    client_and_project, monkeypatch
):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/hc_correction"

    # 1. Explicit gas vs oil phase override in Dynamic (P-T) mode
    r_oil = client.post(
        endpoint,
        json={
            "mode": "dynamic",
            "hc_fluid_type": "oil",
            "use_apparent_elec_density": True,
            "salinity_ppm": 35000.0,
            "oil_api": 35.0,
            "gor": 160.3,
        },
    )
    r_gas = client.post(
        endpoint,
        json={
            "mode": "dynamic",
            "hc_fluid_type": "gas",
            "use_apparent_elec_density": True,
            "salinity_ppm": 35000.0,
            "gas_gravity": 0.65,
        },
    )
    assert r_oil.status_code == 200, r_oil.text
    assert r_gas.status_code == 200, r_gas.text
    s_oil, s_gas = r_oil.json()["hc_summary"], r_gas.json()["hc_summary"]
    assert s_oil["phase_source"] == "manual:oil"
    assert s_oil["oil_pct"] == 100.0 and s_oil["gas_pct"] == 0.0
    assert s_gas["phase_source"] == "manual:gas"
    assert s_gas["gas_pct"] == 100.0 and s_gas["oil_pct"] == 0.0
    assert s_gas["corr_angle"] < s_oil["corr_angle"]
    # Backend uses HI_W - HI_H matching frontend theoretical angle
    expected_oil_ang = np.degrees(
        np.arctan2(
            s_oil["median_rho_w"] - s_oil["median_rho_h"],
            s_oil["median_hi_w"] - s_oil["median_hi_h"],
        )
    )
    assert s_oil["corr_angle"] == pytest.approx(expected_oil_ang, abs=0.5)

    # 2. Row-wise TVD NaN gap filling from TVDSS so flagged points are still shifted
    well_df = ws_service._get_filtered_well_df(
        pid, "Well-A", min_depth=None, max_depth=None, zones=None
    ).copy()
    tvd_partial = well_df["TVD"].to_numpy(dtype=float).copy()
    tvd_partial[:5] = np.nan
    well_df["TVD"] = tvd_partial
    well_df["TVDSS"] = np.linspace(1500.0, 1509.0, len(well_df))
    monkeypatch.setattr(
        ws_service, "_get_filtered_well_df", lambda *args, **kwargs: well_df
    )
    r_gap = client.post(
        endpoint,
        json={
            "mode": "dynamic",
            "hc_fluid_type": "gas",
            "flag_mode": "vsh_gr",
            "vsh_tol": 0.0,
        },
    )
    assert r_gap.status_code == 200, r_gap.text
    s_gap = r_gap.json()["hc_summary"]
    assert s_gap["tvd_valid_pct"] == 100.0
    assert "curve:TVD" in s_gap["tvd_source"] and "curve:TVDSS" in s_gap["tvd_source"]



def test_hc_qc_assertion_warns_on_zero_shift_and_standalone_invaded_zone(
    client_and_project,
):
    # Zero shift over flagged samples must WARN rather than PASS
    zero_checks = ws_service._evaluate_hc_qc_assertions(
        nphi_raw=pd.Series([0.22, 0.10, 0.34]),
        rhob_raw=pd.Series([2.35, 2.15, 2.55]),
        nphi_hc=pd.Series([0.22, 0.10, 0.34]),
        rhob_hc=pd.Series([2.35, 2.15, 2.55]),
        hc_flag=pd.Series([0.0, 1.0, 0.0]),
        vsh_gr=pd.Series([0.05, 0.25, 0.80]),
        correction_method="crossplot",
    )
    by_id = {c["id"]: c for c in zero_checks}
    assert by_id["hc_shift_direction"]["status"] == "warn"
    assert "0/1 flagged samples shifted" in by_id["hc_shift_direction"]["detail"]

    # Standalone /qaqc/hc_correction invaded_zone_standard unpacks 4-tuple cleanly
    client, _ = client_and_project
    r_inv = client.post(
        "/quick_pp/qaqc/hc_correction",
        json={
            "correction_method": "invaded_zone_standard",
            "mud_type": "WBM",
            "mud_filtrate_density": 1.0,
            "mud_filtrate_salinity": 0.0,
            "rho_hc": 0.15,
            "data": [
                {"nphi": 0.10, "rhob": 2.20, "vsh_gr": 0.05},
                {"nphi": 0.32, "rhob": 2.55, "vsh_gr": 0.85},
            ],
        },
    )
    assert r_inv.status_code == 200, r_inv.text
    rows = r_inv.json()
    assert len(rows) == 2
    assert rows[0]["rhob"] > 2.20
    assert rows[0]["shc_inv"] > 0.0



def test_saturation_model_comparison_curves_and_archie_default(client_and_project):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation"
    fallback = {
        "depths": np.linspace(1000.0, 1009.0, 10).tolist(),
        "phit": np.linspace(0.12, 0.25, 10).tolist(),
        "phie": np.full(10, 0.01).tolist(),
        "vclay": np.linspace(0.1, 0.4, 10).tolist(),
        "save": False,
    }

    default_response = client.post(endpoint, json=fallback)
    assert default_response.status_code == 200, default_response.text
    default_body = default_response.json()
    assert default_body["method"] == "archie"
    assert default_body["data"]["SWT"] == default_body["data"]["SWT_ARCHIE"]
    expected_archie = np.sqrt(
        np.asarray(default_body["data"]["RW"], dtype=float)
        / (
            np.asarray(default_body["data"]["RT"], dtype=float)
            * np.asarray(fallback["phit"], dtype=float) ** 2
        )
    ).clip(0.0, 1.0)
    np.testing.assert_allclose(
        default_body["data"]["SWT_ARCHIE"], expected_archie, equal_nan=True
    )

    model_curves = {
        "waxman_smits": "SWT_WAXMAN",
        "simandoux": "SWT_SIMANDOUX",
        "indonesian": "SWT_INDONESIAN",
        "dual_water": "SWT_DUAL_WATER",
    }
    for method, curve in model_curves.items():
        response = client.post(endpoint, json={**fallback, "method": method})
        assert response.status_code == 200
        body = response.json()
        assert body["method"] == method
        assert len(body["data"][curve]) == 10
        assert any(value is not None for value in body["data"][curve])
        assert body["data"]["SWT"] == body["data"][curve]
        assert len(body["data"]["SWT_ARCHIE"]) == 10



def test_saturation_continuous_sandstone_m_and_unit_a_guard(client_and_project):
    """Verify sandstone empirical continuous m(phi) models and automatic a=1.0 guard."""
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation"
    phit = np.linspace(0.05, 0.30, 10)
    base_payload = {
        "depths": np.linspace(1000.0, 1009.0, 10).tolist(),
        "phit": phit.tolist(),
        "phie": (phit * 0.85).tolist(),
        "vclay": np.full(10, 0.10).tolist(),
        "rt": np.full(10, 12.0).tolist(),
        "rw_mode": "pickett",
        "rw": 0.05,
        "apply_continuous_m": True,
        "continuous_m_model": "sethi",
        "save": False,
    }

    # With a = 1.0: no unit-a warning, M_CALC matches Sethi (2.05 - phit)
    resp_unit_a = client.post(endpoint, json={**base_payload, "a": 1.0})
    assert resp_unit_a.status_code == 200, resp_unit_a.text
    body_unit_a = resp_unit_a.json()
    np.testing.assert_allclose(body_unit_a["data"]["M_CALC"], 2.05 - phit, atol=1e-4)
    assert not any("double-counting" in w for w in body_unit_a.get("warnings", []))

    # With a = 0.62: backend enforces a = 1.0 to prevent double-counting and emits a warning
    resp_non_unit_a = client.post(endpoint, json={**base_payload, "a": 0.62})
    assert resp_non_unit_a.status_code == 200, resp_non_unit_a.text
    body_non_unit_a = resp_non_unit_a.json()
    np.testing.assert_allclose(
        body_non_unit_a["data"]["SWT_ARCHIE"],
        body_unit_a["data"]["SWT_ARCHIE"],
        atol=1e-6,
    )
    assert any("a = 1.0" in w for w in body_non_unit_a.get("warnings", []))

    # Byrnes & Cluff tight gas sandstone model responds to water_salinity
    resp_bc = client.post(
        endpoint,
        json={
            **base_payload,
            "a": 1.0,
            "continuous_m_model": "byrnes_cluff",
            "water_salinity": 200000.0,
        },
    )
    assert resp_bc.status_code == 200, resp_bc.text
    m_bc = np.asarray(resp_bc.json()["data"]["M_CALC"], dtype=float)
    assert m_bc[0] < m_bc[-1] <= 1.9501



def test_saturation_manual_overrides_fluid_type_and_swt(client_and_project):
    """Verify manual interval overrides update FLUID_TYPE, flags, SWT, and coupled volumetrics."""
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation"
    depths = [1000.0, 1001.0, 1002.0, 1003.0, 1004.0]
    rt = [50.0, 50.0, 50.0, 50.0, 50.0]
    phit = [0.25, 0.25, 0.25, 0.25, 0.25]
    vclay = [0.10, 0.10, 0.10, 0.10, 0.10]

    # Baseline request without overrides
    res_base = client.post(
        endpoint,
        json={
            "depths": depths,
            "rt": rt,
            "phit": phit,
            "vclay": vclay,
            "method": "archie",
        },
    )
    assert res_base.status_code == 200
    base_data = res_base.json()["data"]
    assert "FLUID_TYPE" in base_data

    # Now request with manual overrides:
    # 1. Force water leg below 1003m
    # 2. Force Gas at 1000m-1001m with fixed Swt 0.15
    res_ov = client.post(
        endpoint,
        json={
            "depths": depths,
            "rt": rt,
            "phit": phit,
            "vclay": vclay,
            "method": "archie",
            "manual_overrides": [
                {
                    "id": "ov-gas",
                    "top": 1000.0,
                    "bottom": 1001.0,
                    "fluid_type": "GAS",
                    "swt_mode": "fixed_value",
                    "swt_value": 0.15,
                },
                {
                    "id": "ov-water",
                    "top": 1003.0,
                    "bottom": 1004.0,
                    "fluid_type": "WATER",
                    "swt_mode": "force_water_leg",
                },
            ],
        },
    )
    assert res_ov.status_code == 200
    ov_data = res_ov.json()["data"]

    # At 1000m and 1001m: GAS, Swt=0.15, GAS_FLAG=1, OIL_FLAG=0, VOIL=0
    assert ov_data["FLUID_TYPE"][0] == "GAS"
    assert ov_data["FLUID_TYPE"][1] == "GAS"
    assert ov_data["GAS_FLAG"][0] == 1
    assert ov_data["GAS_FLAG"][1] == 1
    np.testing.assert_allclose(ov_data["SWT"][0], 0.15, atol=1e-3)
    np.testing.assert_allclose(ov_data["VGAS"][0], 0.25 * (1.0 - 0.15), atol=1e-3)
    assert ov_data["VOIL"][0] == 0.0

    # At 1003m and 1004m: WATER, Swt=1.0, HC_FLAG=0, GAS_FLAG=0, OIL_FLAG=0, BVHC=0
    assert ov_data["FLUID_TYPE"][3] == "WATER"
    assert ov_data["FLUID_TYPE"][4] == "WATER"
    assert ov_data["HC_FLAG"][3] == 0
    assert ov_data["GAS_FLAG"][3] == 0
    assert ov_data["OIL_FLAG"][3] == 0
    np.testing.assert_allclose(ov_data["SWT"][3], 1.0, atol=1e-3)
    np.testing.assert_allclose(ov_data["BVHC"][3], 0.0, atol=1e-3)
    np.testing.assert_allclose(ov_data["BVW"][3], 0.25 * 1.0, atol=1e-3)



def test_saturation_with_rdeep_alias_curve(client_and_project, monkeypatch):
    client, pid = client_and_project
    endpoint = f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation"

    import quick_pp.app.backend.services.workspace as ws

    orig_get = ws._get_filtered_well_df

    def mock_filtered(*args, **kwargs):
        df = orig_get(*args, **kwargs)
        # Simulate a well having RDEEP, RMED, and VSHALE, but NO RT or VCLAY
        if "RT" in df.columns:
            df["RDEEP"] = df["RT"]
            df = df.drop(columns=["RT"])
        if "VCLAY" in df.columns:
            df["VSHALE"] = df["VCLAY"]
            df = df.drop(columns=["VCLAY"])
        return df

    monkeypatch.setattr(ws, "_get_filtered_well_df", mock_filtered)

    fallback = {
        "depths": np.linspace(1000.0, 1009.0, 10).tolist(),
        "phit": np.linspace(0.12, 0.25, 10).tolist(),
        "save": False,
    }

    res = client.post(endpoint, json=fallback)
    assert res.status_code == 200, res.text
    body = res.json()
    assert "SWT" in body["data"]
    assert "RT" in body["data"]
    assert any(v is not None for v in body["data"]["RT"])



def test_badhole_flagging_and_litho_poro_badhole_treatments(client_and_project):
    """Verify /badhole_flagging endpoint and all 4 badhole_treatment modes in /lithology and /porosity."""
    client, pid = client_and_project

    # Inject CALI, DRHO, and a washout spike at depth index 2 (1002.0 m) on Well-A
    cali_vals = [8.5, 8.5, 13.0, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5]
    drho_vals = [0.01, 0.01, 0.25, 0.02, 0.01, 0.01, 0.02, 0.01, 0.01, 0.01]
    rhob_vals = [2.25, 2.28, 1.65, 2.34, 2.38, 2.41, 2.45, 2.48, 2.52, 2.55]
    r_put = client.put(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/data",
        json={
            "data": {
                "DEPTH": list(np.linspace(1000.0, 1009.0, 10)),
                "CALI": cali_vals,
                "DRHO": drho_vals,
                "RHOB": rhob_vals,
            }
        },
    )
    assert r_put.status_code == 200

    # 1. Run /badhole_flagging
    r_bh = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_flagging",
        json={
            "use_cali": True,
            "cali_threshold": 2.5,
            "auto_bitsize": False,
            "bitsize_default": 8.5,
            "use_drho": True,
            "drho_threshold": 0.15,
            "use_rhob_nphi": True,
            "rhob_min": 1.95,
            "rhob_max": 2.95,
            "nphi_max": 0.45,
            "exclude_coal": True,
            "use_rugosity": False,
            "save": True,
        },
    )
    assert r_bh.status_code == 200
    bh_body = r_bh.json()
    assert bh_body["badhole_summary"]["flagged_count"] == 1
    assert bh_body["data"]["BADHOLE"][2] == 1.0
    assert bh_body["data"]["BADHOLE"][0] == 0.0
    assert np.isclose(bh_body["data"]["DCALI"][2], 4.5)

    # 2. Treatment = 'ignore': index 2 nullifies lithology (None) and zeroes porosity (0.0, emulating coal)
    r_lith_ign = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "badhole_treatment": "ignore", "save": False},
    )
    assert r_lith_ign.status_code == 200
    lith_ign = r_lith_ign.json()["data"]
    assert lith_ign["VCLAY"][2] is None
    assert lith_ign["VSAND"][2] is None
    assert lith_ign["VSHALE"][2] is None
    assert lith_ign["VCLAY"][1] is not None

    r_poro_ign = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "badhole_treatment": "ignore", "save": False},
    )
    assert r_poro_ign.status_code == 200
    poro_ign = r_poro_ign.json()
    assert poro_ign["data"]["PHIT"][2] == 0.0
    assert poro_ign["data"]["PHIE"][2] == 0.0
    assert poro_ign["data"]["PHID"][2] == 0.0
    # Index 2 had a core sample (CPORE=0.19), so excluding badhole leaves 4 core comparison points
    assert poro_ign["core_metrics"]["count"] == 4

    # 3. Treatment = 'interpolate': index 2 is linearly interpolated between index 1 and index 3
    r_lith_interp = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "badhole_treatment": "interpolate", "save": False},
    )
    assert r_lith_interp.status_code == 200
    lith_interp = r_lith_interp.json()["data"]
    assert np.isclose(
        lith_interp["VCLAY"][2],
        0.5 * (lith_interp["VCLAY"][1] + lith_interp["VCLAY"][3]),
        atol=1e-4,
    )
    assert np.isclose(
        lith_interp["VSHALE"][2],
        lith_interp["VCLAY"][2] + lith_interp["VSILT"][2],
        atol=1e-6,
    )

    r_poro_interp = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "badhole_treatment": "interpolate", "save": False},
    )
    assert r_poro_interp.status_code == 200
    poro_interp = r_poro_interp.json()["data"]
    assert np.isclose(
        poro_interp["PHIT"][2],
        0.5 * (poro_interp["PHIT"][1] + poro_interp["PHIT"][3]),
        atol=1e-4,
    )

    # 4. Treatment = 'vsh_gr': index 2 uses GR-based VCLAY, VSILT=0, and reconstructed porosity
    r_lith_gr = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={
            "model": "ssc",
            "gr_clean": 30.0,
            "gr_clay": 110.0,
            "badhole_treatment": "vsh_gr",
            "save": True,
        },
    )
    assert r_lith_gr.status_code == 200
    lith_gr = r_lith_gr.json()["data"]
    assert lith_gr["VSILT"][2] == 0.0
    assert lith_gr["VCLAY"][2] is not None and 0.0 <= lith_gr["VCLAY"][2] <= 1.0
    assert np.isclose(lith_gr["VSHALE"][2], lith_gr["VCLAY"][2])

    r_lith_vsh_gr = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={
            "model": "vsh_gr",
            "gr_clean": 30.0,
            "gr_clay": 110.0,
            "save": False,
        },
    )
    assert r_lith_vsh_gr.status_code == 200
    lith_vsh_gr = r_lith_vsh_gr.json()["data"]
    assert np.allclose(lith_vsh_gr["VSHALE"], lith_vsh_gr["VCLAY"])

    r_poro_gr = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={
            "method": "neu_den",
            "gr_clean": 30.0,
            "gr_clay": 110.0,
            "badhole_treatment": "vsh_gr",
            "save": True,
        },
    )
    assert r_poro_gr.status_code == 200
    poro_gr = r_poro_gr.json()["data"]
    # Without vsh_gr reconstruction, RHOB=1.65 at index 2 would yield anomalously high porosity (>0.40)
    # With vsh_gr reconstruction via den_correction, PHIT[2] is realistic (~0.10 - 0.30)
    assert poro_gr["PHIT"][2] is not None
    assert 0.05 < poro_gr["PHIT"][2] < 0.35

    # 5. Switching from saved vsh_gr to 'ignore' (nullify) must persist through Perm & Saturation
    #    without reverting PHIT to stale DB/cache values, and must emulate coal:
    #    PHIT=0, PHIE=0, PERM=0.001, SWT=1.0, SWE=1.0, BVW=0, BVHC=0, FLUID_TYPE='NON_RESERVOIR'.
    r_lith_ign_live = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "badhole_treatment": "ignore", "save": False},
    )
    assert r_lith_ign_live.status_code == 200
    lith_live = r_lith_ign_live.json()["data"]
    assert lith_live["VCLAY"][2] is None

    r_poro_ign_live = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "badhole_treatment": "ignore", "save": False},
    )
    assert r_poro_ign_live.status_code == 200
    poro_live = r_poro_ign_live.json()["data"]
    assert poro_live["PHIT"][2] == 0.0
    assert poro_live["PHIE"][2] == 0.0

    # Run Permeability right after live preview (sending live curves just like InspectorPerm)
    r_perm_ign = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={
            "method": "choo",
            "depths": poro_live["DEPTH"],
            "phit": poro_live["PHIT"],
            "vclay": lith_live["VCLAY"],
            "vsilt": lith_live["VSILT"],
            "vshale": lith_live["VSHALE"],
            "save": False,
        },
    )
    assert r_perm_ign.status_code == 200, r_perm_ign.text
    perm_ign = r_perm_ign.json()["data"]
    assert perm_ign["PHIT"][2] == 0.0
    assert np.isclose(perm_ign["PERM"][2], 0.001)
    assert perm_ign["PERM"][1] is not None and perm_ign["PERM"][1] > 0.001

    # Run Saturation right after live preview (sending live curves just like InspectorSaturation)
    r_sat_ign = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation",
        json={
            "method": "waxman_smits",
            "water_salinity": 35000.0,
            "depths": poro_live["DEPTH"],
            "phit": poro_live["PHIT"],
            "phie": poro_live["PHIE"],
            "vclay": lith_live["VCLAY"],
            "vshale": lith_live["VSHALE"],
            "save": False,
        },
    )
    assert r_sat_ign.status_code == 200, r_sat_ign.text
    sat_ign = r_sat_ign.json()["data"]
    assert sat_ign["PHIT"][2] == 0.0
    assert sat_ign["PHIE"][2] == 0.0
    for sw_col in (
        "SWT",
        "SWT_ARCHIE",
        "SWT_WAXMAN",
        "SWT_SIMANDOUX",
        "SWT_INDONESIAN",
        "SWT_DUAL_WATER",
        "SWE",
    ):
        assert sat_ign[sw_col][2] == 1.0, (
            f"{sw_col}[2] should be 1.0 in nullified badhole"
        )
    assert sat_ign["BVW"][2] == 0.0
    assert sat_ign["BVHC"][2] == 0.0
    assert sat_ign["HC_FLAG"][2] == 0
    assert sat_ign["FLUID_TYPE"][2] == "NON_RESERVOIR"

    # 6. Persist 'ignore' to DB, invalidate cache completely, and verify DB reload + Perm/Sat preserve it
    r_lith_save = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/lithology",
        json={"model": "ssc", "badhole_treatment": "ignore", "save": True},
    )
    assert r_lith_save.status_code == 200
    r_poro_save = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/porosity",
        json={"method": "neu_den", "badhole_treatment": "ignore", "save": True},
    )
    assert r_poro_save.status_code == 200

    ws_service.invalidate_well_cache(project_id=pid, well_name="Well-A")
    reloaded = ws_service._get_filtered_well_df(pid, "Well-A", None, None, None)
    assert pd.isna(reloaded.loc[2, "VCLAY"])
    assert pd.isna(reloaded.loc[2, "VSAND"])
    assert reloaded.loc[2, "PHIT"] == 0.0
    assert reloaded.loc[2, "PHIE"] == 0.0

    # Perm & Saturation without client fallback arrays read directly from persisted DB
    r_perm_db = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/permeability",
        json={"method": "choo", "save": True},
    )
    assert r_perm_db.status_code == 200, r_perm_db.text
    assert r_perm_db.json()["data"]["PHIT"][2] == 0.0
    assert np.isclose(r_perm_db.json()["data"]["PERM"][2], 0.001)

    r_sat_db = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/saturation",
        json={"method": "waxman_smits", "water_salinity": 35000.0, "save": True},
    )
    assert r_sat_db.status_code == 200, r_sat_db.text
    assert r_sat_db.json()["data"]["PHIT"][2] == 0.0
    assert r_sat_db.json()["data"]["SWT"][2] == 1.0
    assert r_sat_db.json()["data"]["SWE"][2] == 1.0



def test_hc_correction_angle_and_den_correction_protects_hc_rows(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"

    r_hc = client.post(
        f"{base}/hc_correction",
        json={
            "rho_water": 1.0,
            "rho_hc": 0.3,
            "hi_hc": 0.66,
            "gr_clean": 30.0,
            "gr_clay": 110.0,
            "save": True,
        },
    )
    assert r_hc.status_code == 200
    hc_body = r_hc.json()
    # Angle measured from the NPHI axis: atan2(0.7, 0.34) ~= 64.09 deg
    assert hc_body["corr_angle"] == pytest.approx(64.09, abs=0.01)
    hc_flag = np.asarray(hc_body["data"]["HC_FLAG"], dtype=float)
    assert hc_flag.sum() >= 1
    nphi_hc = np.asarray(hc_body["data"]["NPHI_HC"], dtype=float)
    rhob_hc = np.asarray(hc_body["data"]["RHOB_HC"], dtype=float)

    r_bad_mode = client.post(f"{base}/hc_correction", json={"flag_mode": "bogus"})
    assert r_bad_mode.status_code == 400

    r_den = client.post(
        f"{base}/den_correction",
        json={"scope": "full", "gr_clean": 30.0, "gr_clay": 110.0, "save": False},
    )
    assert r_den.status_code == 200
    den_body = r_den.json()
    den_data = den_body["data"]
    assert "RHOB_DEN_CORR" in den_data
    assert "RHOB_CORR" not in den_data
    np.testing.assert_allclose(
        np.asarray(den_data["RHOB_DEN_CORR"], dtype=float),
        np.asarray(den_data["RHOB_HC"], dtype=float),
    )
    hc_rows = hc_flag >= 0.5
    np.testing.assert_allclose(
        np.asarray(den_data["HC_FLAG"], dtype=float)[hc_rows], 1.0
    )
    np.testing.assert_allclose(
        np.asarray(den_data["DEN_CORR_FLAG"], dtype=float)[hc_rows], 0.0
    )
    np.testing.assert_allclose(
        np.asarray(den_data["NPHI_HC"], dtype=float)[hc_rows], nphi_hc[hc_rows]
    )
    np.testing.assert_allclose(
        np.asarray(den_data["RHOB_HC"], dtype=float)[hc_rows], rhob_hc[hc_rows]
    )
    assert den_body["den_summary"]["hc_protected_count"] == int(hc_rows.sum())



def test_workspace_multi_mineral_phi_max_and_pef_linearization(client_and_project):
    client, pid = client_and_project
    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"

    payload = {
        "model": "multi_mineral",
        "minerals": ["QUARTZ", "CALCITE", "SHALE"],
        "phi_max": 0.35,
        "linearize_pef": True,
        "save": False,
    }
    r = client.post(f"{base}/lithology", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "multi_mineral"
    assert "data" in body
    data = body["data"]
    assert "PHIT_CONSTRUCTED" in data
    assert "VSAND" in data
    assert "VCALC" in data
    assert "VCLAY" in data

    # Verify phi_max ceiling was honoured
    phit_c = [v for v in data["PHIT_CONSTRUCTED"] if v is not None and not np.isnan(v)]
    assert len(phit_c) > 0
    assert all(v <= 0.35001 for v in phit_c)

    # Stage 2 fluid partition is QC-only and must not shadow the Saturation step's curves
    for qc_col in ("VOIL_MM", "VGAS_MM", "VWATER_MM", "SWT_MM", "BVW_MM"):
        assert qc_col in data
    for sat_col in ("VOIL", "VGAS", "VWATER", "SWT", "BVW"):
        assert sat_col not in data

    # Verify quality metrics & summary
    assert "multi_mineral_summary" in body
    mm_sum = body["multi_mineral_summary"]
    assert mm_sum is not None
    assert "chi2_mean" in mm_sum
    assert "avg_error_mean" in mm_sum
    assert "success_rate" in mm_sum
    assert mm_sum.get("rt_curve") == "RT"
    assert mm_sum.get("sw_mean") is not None
    assert "CHI2_ERROR" in body["stats"]
    assert "AVG_ERROR" in body["stats"]
    assert "MISFIT_RMS" in body["stats"]
    assert "SWT_MM" in body["stats"]
    assert "SWT" not in body["stats"]
    assert isinstance(mm_sum.get("per_log_misfit"), list)
    assert mm_sum["per_log_misfit"], "per-log misfit breakdown should not be empty"



def test_environmental_corrections_endpoint_returns_qc_and_weights_inputs(
    client_and_project,
):
    """Env corrections return QC/sigma/assumptions; downstream porosity uses weighted inputs."""
    client, pid = client_and_project
    cali_vals = [8.5, 8.5, 14.0, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5]
    drho_vals = [0.01, 0.01, 0.30, 0.02, 0.01, 0.01, 0.02, 0.01, 0.01, 0.01]
    r_put = client.put(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/data",
        json={
            "data": {
                "DEPTH": list(np.linspace(1000.0, 1009.0, 10)),
                "BS": [8.5] * 10,
                "CALI": cali_vals,
                "DRHO": drho_vals,
            }
        },
    )
    assert r_put.status_code == 200

    base = f"/quick_pp/workspace/projects/{pid}/wells/Well-A"
    r0 = client.post(f"{base}/porosity", json={"method": "density", "save": False})
    assert r0.status_code == 200, r0.text

    r = client.post(
        f"{base}/environmental_corrections",
        json={
            "tool_type": "LWD",
            "mud_type": "OBM",
            "depth_unit": "m",
            "water_depth": 300.0,
            "save": True,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    data = body["data"]
    for col in (
        "RHOB_ENV_CORR",
        "RHOB_QC_CONF",
        "RHOB_SIGMA",
        "RHOB_QC_STATUS",
        "ENV_QC_REASON",
        "HOLE_SEVERITY",
        "ENV_TEMP_C",
        "RT_ENV_CORR",
    ):
        assert col in data, col
    assert data["RHOB_QC_CONF"][2] < data["RHOB_QC_CONF"][0]
    assert body["environment"]["offshore"] is True
    assert body["environment"]["mud_type"] == "OBM"
    assert body["qc_summary"]["RHOB"]["samples"] == 10
    assert isinstance(body["assumptions"], list) and body["assumptions"]

    # Downstream: weighted density at the washout differs from the raw-input result
    r1 = client.post(f"{base}/porosity", json={"method": "density", "save": False})
    r2 = client.post(
        f"{base}/porosity",
        json={
            "method": "density",
            "save": False,
            "confidence_weighting": False,
            "use_env_corrected": False,
        },
    )
    assert r1.status_code == 200 and r2.status_code == 200, (r1.text, r2.text)
    phit_w = r1.json()["data"].get("PHIT")
    phit_raw = r2.json()["data"].get("PHIT")
    assert phit_w is not None and phit_raw is not None
    assert phit_raw == r0.json()["data"].get("PHIT")
    assert phit_w[2] != phit_raw[2]
    assert np.isclose(phit_w[0], phit_raw[0], atol=1e-6)



def test_env_and_hc_qc_assertions():
    """Automated env & HC QC assertions detect bounds, barite PEF, vendor double-corr, and water-zone null."""
    import quick_pp.app.backend.services.workspace as ws_service

    df_raw = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1001.0, 1002.0],
            "CALI": [8.5, 10.5, 10.5],
            "GR": [50.0, 60.0, 70.0],
            "NPHI": [0.22, 0.25, 0.26],
            "RHOB": [2.35, 2.30, 2.28],
        }
    )
    corr_df = pd.DataFrame(
        {
            "BS": [8.5, 8.5, 8.5],
            "GR_ENV_CORR": [50.0, 65.0, 75.0],
            "GR_CORR_DELTA": [0.0, 5.0, 5.0],
            "NPHI_ENV_CORR": [0.22, 0.22, 0.23],
            "NPHI_CORR_DELTA": [0.0, -0.03, -0.03],
            "RHOB_ENV_CORR": [2.35, 2.32, 2.30],
            "PEF_ENV_CORR": [np.nan, np.nan, 2.1],
            "ENV_QC_REASON": [2048, 2048, 0],
        }
    )

    checks = ws_service._evaluate_env_qc_assertions(
        df_raw,
        corr_df,
        vendor_detected={"GR": ["HCGR"], "NPHI": ["TNPH"]},
        skip_curves=["GR"],
    )
    by_id = {c["id"]: c for c in checks}
    assert by_id["rhob_bounds"]["status"] == "pass"
    assert by_id["nphi_bounds"]["status"] == "pass"
    assert by_id["nphi_enlarged_dir"]["status"] == "pass"
    assert by_id["barite_pef"]["status"] == "warn"
    assert by_id["vendor_double_corr"]["status"] == "warn"
    assert "NPHI" in by_id["vendor_double_corr"]["detail"]
    assert "GR" not in by_id["vendor_double_corr"]["detail"]

    # Skipping all detected vendor curves clears the vendor warning
    checks_skipped = ws_service._evaluate_env_qc_assertions(
        df_raw,
        corr_df,
        vendor_detected={"GR": ["HCGR"], "NPHI": ["TNPH"]},
        skip_curves=["GR", "NPHI"],
    )
    assert {c["id"]: c["status"] for c in checks_skipped}[
        "vendor_double_corr"
    ] == "pass"

    # HC QC assertions: water-zone unchanged, HC density restored, shale protected, SHC_INV in [0, 1]
    hc_checks = ws_service._evaluate_hc_qc_assertions(
        nphi_raw=pd.Series([0.22, 0.08, 0.34]),
        rhob_raw=pd.Series([2.35, 2.02, 2.55]),
        nphi_hc=pd.Series([0.22, 0.22, 0.34]),
        rhob_hc=pd.Series([2.35, 2.26, 2.55]),
        hc_flag=pd.Series([0.0, 1.0, 0.0]),
        shc_inv=pd.Series([0.0, 0.45, 0.0]),
        vsh_gr=pd.Series([0.05, 0.05, 0.80]),
        correction_method="sxo_flushed_zone",
    )
    hc_by_id = {c["id"]: c for c in hc_checks}
    assert hc_by_id["hc_physical_bounds"]["status"] == "pass"
    assert hc_by_id["water_zone_null"]["status"] == "pass"
    assert hc_by_id["hc_shift_direction"]["status"] == "pass"
    assert hc_by_id["shale_protection"]["status"] == "pass"
    assert hc_by_id["sxo_bounds"]["status"] == "pass"



def test_badhole_detection_and_brush_override_api(client_and_project):
    """Verify /badhole_flagging Phase 1-3 curves and /badhole_brush manual mark/clear/reset preserving BADHOLE_BASE."""
    client, pid = client_and_project
    depths = list(np.linspace(1000.0, 1009.0, 10))
    r_put = client.put(
        f"/quick_pp/database/projects/{pid}/wells/Well-A/data",
        json={
            "data": {
                "DEPTH": depths,
                "CALI": [8.5, 8.5, 12.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5],
                "DRHO": [0.01, 0.01, 0.25, 0.01, -0.12, 0.01, 0.01, 0.01, 0.01, 0.01],
                "RHOB": [2.35, 2.36, 1.75, 2.37, 2.35, 2.38, 2.39, 2.40, 2.41, 2.42],
                "DTC": [82.0, 81.5, 82.0, 81.0, 81.5, 80.5, 80.0, 79.5, 79.0, 78.5],
            }
        },
    )
    assert r_put.status_code == 200

    # 1. Run /badhole_flagging with asymmetric DRHO (-0.10) + RHOB-DTC
    r_bh = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_flagging",
        json={
            "use_cali": True,
            "cali_threshold": 2.0,
            "undergauge_thold": 0.0,
            "auto_bitsize": False,
            "bitsize_default": 8.5,
            "use_drho": True,
            "drho_threshold": 0.15,
            "drho_neg_threshold": 0.10,
            "use_rhob_dtc": True,
            "rhob_dtc_threshold": 0.15,
            "rhob_dtc_min_run": 1,
            "save": True,
        },
    )
    assert r_bh.status_code == 200, r_bh.text
    body = r_bh.json()
    assert body["data"]["BADHOLE"][2] == 1.0
    assert body["data"]["BADHOLE"][4] == 1.0  # negative DRHO -0.12 < -0.10
    assert body["data"]["BADHOLE_SEV"][2] == 2.0
    assert "BADHOLE_REASON" in body["data"]
    assert "RHOB_DTC_PRED" in body["data"]
    assert "RHOB_DTC_RESID" in body["data"]

    # 2. Manual brush mark on index 6 (1006.0 m)
    r_mark = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_brush",
        json={"action": "mark", "depths": [1006.0], "save": True},
    )
    assert r_mark.status_code == 200, r_mark.text
    mark_body = r_mark.json()
    assert mark_body["modified_count"] == 1
    assert mark_body["data"]["BADHOLE"][6] == 1.0
    assert mark_body["data"]["BADHOLE_BASE"][6] == 0.0  # base preserved!

    # 3. Manual brush clear on index 4 (1004.0 m)
    r_clear = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_brush",
        json={"action": "clear", "depths": [1004.0], "save": True},
    )
    assert r_clear.status_code == 200, r_clear.text
    clear_body = r_clear.json()
    assert clear_body["data"]["BADHOLE"][4] == 0.0
    assert clear_body["data"]["BADHOLE_BASE"][4] == 1.0

    # 4. Reset back to auto BADHOLE_BASE
    r_reset = client.post(
        f"/quick_pp/workspace/projects/{pid}/wells/Well-A/badhole_brush",
        json={"action": "reset_to_base", "depths": [], "save": True},
    )
    assert r_reset.status_code == 200, r_reset.text
    reset_body = r_reset.json()
    assert reset_body["data"]["BADHOLE"][6] == 0.0
    assert reset_body["data"]["BADHOLE"][4] == 1.0
    assert reset_body["data"]["BADHOLE"][2] == 1.0

